//! Typed reads and raw element copies.
//!
//! Elements are read one at a time, so a count in the file never decides how
//! much memory we ask for.

use serde_json::Value;

use crate::{OpenError, broken, damaged};

/// An index or size: absent, or a whole number that fits.
pub(crate) fn optional(value: &Value, key: &str) -> Result<Option<usize>, OpenError> {
    match value.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(damaged),
    }
}

pub(crate) fn required(value: &Value, key: &str) -> Result<usize, OpenError> {
    optional(value, key)?.ok_or_else(damaged)
}

/// `N` numbers, or `default` if absent.
pub(crate) fn numbers<const N: usize>(
    value: &Value,
    key: &str,
    default: [f64; N],
) -> Result<[f64; N], OpenError> {
    let Some(list) = value.get(key) else {
        return Ok(default);
    };
    let list = list
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or_else(damaged)?;
    let mut out = default;
    for (out, v) in out.iter_mut().zip(list) {
        *out = v.as_f64().ok_or_else(damaged)?;
    }
    Ok(out)
}

/// The bytes of a buffer view, and its stride if it gives one.
pub(crate) fn view<'a>(
    json: &Value,
    buffers: &'a [Vec<u8>],
    index: usize,
) -> Result<(&'a [u8], Option<usize>), OpenError> {
    let view = &json["bufferViews"][index];
    let buffer = buffers.get(required(view, "buffer")?).ok_or_else(damaged)?;
    if buffer.is_empty() {
        return Err(broken("Part of this model's data is missing."));
    }
    let start = optional(view, "byteOffset")?.unwrap_or(0);
    let end = start
        .checked_add(required(view, "byteLength")?)
        .ok_or_else(damaged)?;
    let bytes = buffer.get(start..end).ok_or_else(damaged)?;
    Ok((bytes, optional(view, "byteStride")?))
}

/// `count` elements of `size` bytes, `stride` apart, checked to lie inside.
#[derive(Clone, Copy)]
struct Elements<'a> {
    bytes: &'a [u8],
    stride: usize,
    size: usize,
}

impl<'a> Elements<'a> {
    fn new(
        bytes: &'a [u8],
        offset: usize,
        stride: usize,
        size: usize,
        count: usize,
    ) -> Result<Self, OpenError> {
        let bytes = bytes.get(offset..).ok_or_else(damaged)?;
        if stride < size {
            return Err(damaged());
        }
        if count > 0 {
            let end = (count - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(size))
                .ok_or_else(damaged)?;
            if end > bytes.len() {
                return Err(damaged());
            }
        }
        Ok(Elements {
            bytes,
            stride,
            size,
        })
    }

    /// `i` must be below the count given to `new`.
    fn get(&self, i: usize) -> &'a [u8] {
        &self.bytes[i * self.stride..][..self.size]
    }
}

#[derive(Clone, Copy)]
enum Component {
    I8,
    U8,
    I16,
    U16,
    U32,
    F32,
}

impl Component {
    fn from_code(code: usize) -> Result<Self, OpenError> {
        Ok(match code {
            5120 => Component::I8,
            5121 => Component::U8,
            5122 => Component::I16,
            5123 => Component::U16,
            5125 => Component::U32,
            5126 => Component::F32,
            _ => return Err(damaged()),
        })
    }

    fn size(self) -> usize {
        match self {
            Component::I8 | Component::U8 => 1,
            Component::I16 | Component::U16 => 2,
            Component::U32 | Component::F32 => 4,
        }
    }

    /// `b` is `size()` long.
    fn value(self, b: &[u8], normalised: bool) -> f64 {
        let (value, one) = match self {
            Component::I8 => (f64::from(b[0] as i8), 127.0),
            Component::U8 => (f64::from(b[0]), 255.0),
            Component::I16 => (f64::from(i16::from_le_bytes([b[0], b[1]])), 32767.0),
            Component::U16 => (f64::from(u16::from_le_bytes([b[0], b[1]])), 65535.0),
            Component::U32 => (f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])), 1.0),
            Component::F32 => (f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])), 1.0),
        };
        if normalised {
            (value / one).max(-1.0)
        } else {
            value
        }
    }
}

pub(crate) struct Accessor<'a> {
    pub count: usize,
    /// Numbers in each element.
    pub width: usize,
    component: Component,
    normalised: bool,
    /// `None` means all zeros.
    dense: Option<Elements<'a>>,
    /// Elements replaced, sorted by the index they replace.
    sparse: Vec<(usize, &'a [u8])>,
}

impl<'a> Accessor<'a> {
    pub fn new(json: &Value, buffers: &'a [Vec<u8>], index: usize) -> Result<Self, OpenError> {
        let accessor = &json["accessors"][index];
        let count = required(accessor, "count")?;
        let component = Component::from_code(required(accessor, "componentType")?)?;
        let width = match accessor["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            Some("MAT4") => 16,
            // MAT2 and MAT3 hold nothing we read.
            _ => return Err(damaged()),
        };
        let size = width * component.size();
        let offset = optional(accessor, "byteOffset")?.unwrap_or(0);
        let dense = match optional(accessor, "bufferView")? {
            Some(i) => {
                let (bytes, stride) = view(json, buffers, i)?;
                let stride = stride.unwrap_or(size);
                Some(Elements::new(bytes, offset, stride, size, count)?)
            }
            None => None,
        };

        let mut sparse = Vec::new();
        if let Some(s) = accessor.get("sparse") {
            let changed = required(s, "count")?;
            if changed > count {
                return Err(damaged());
            }
            // Both lists are tightly packed.
            let packed = |part: &Value, size: usize| -> Result<Elements<'a>, OpenError> {
                let (bytes, _) = view(json, buffers, required(part, "bufferView")?)?;
                let offset = optional(part, "byteOffset")?.unwrap_or(0);
                Elements::new(bytes, offset, size, size, changed)
            };
            let kind = Component::from_code(required(&s["indices"], "componentType")?)?;
            let indices = packed(&s["indices"], kind.size())?;
            let values = packed(&s["values"], size)?;
            // `changed` is backed by bytes in the file, so this is bounded.
            for i in 0..changed {
                let at = kind.value(indices.get(i), false);
                if !(0.0..count as f64).contains(&at) {
                    return Err(damaged());
                }
                sparse.push((at as usize, values.get(i)));
            }
            sparse.sort_by_key(|&(at, _)| at);
        }

        Ok(Accessor {
            count,
            width,
            component,
            normalised: accessor["normalized"].as_bool().unwrap_or(false),
            dense,
            sparse,
        })
    }

    /// How many elements are replaced.
    pub fn sparse_len(&self) -> usize {
        self.sparse.len()
    }

    /// The bytes of element `i`, or `None` if it is all zeros.
    pub fn raw(&self, i: usize) -> Result<Option<&'a [u8]>, OpenError> {
        if i >= self.count {
            return Err(damaged());
        }
        Ok(match self.sparse.binary_search_by_key(&i, |&(at, _)| at) {
            Ok(found) => Some(self.sparse[found].1),
            Err(_) => self.dense.map(|d| d.get(i)),
        })
    }

    /// The first `N` numbers of element `i`, zero past its width.
    pub fn read<const N: usize>(&self, i: usize) -> Result<[f64; N], OpenError> {
        let mut out = [0.0; N];
        if let Some(bytes) = self.raw(i)? {
            let parts = bytes.chunks_exact(self.component.size());
            for (out, part) in out.iter_mut().zip(parts) {
                *out = self.component.value(part, self.normalised);
            }
        }
        Ok(out)
    }

    /// Element `i` of a list of indices.
    pub fn index(&self, i: usize) -> Result<usize, OpenError> {
        let unsigned = matches!(
            self.component,
            Component::U8 | Component::U16 | Component::U32
        );
        if !unsigned || self.normalised || self.width != 1 {
            return Err(damaged());
        }
        let [value] = self.read(i)?;
        Ok(value as usize)
    }
}
