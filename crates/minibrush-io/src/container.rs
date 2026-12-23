//! `.glb` and `.gltf` bytes to JSON plus buffers.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::{OpenError, broken, damaged, read_file};

pub(crate) const GLB_MAGIC: &[u8] = b"glTF";
/// The most read from disk for one model, all its files together.
pub(crate) const MAX_BYTES: u64 = 1 << 29;

const JSON_CHUNK: u32 = 0x4E4F_534A;
const BIN_CHUNK: u32 = 0x004E_4942;

pub(crate) struct Container {
    pub json: Value,
    /// One per entry of `buffers`, cut to its `byteLength`.
    pub buffers: Vec<Vec<u8>>,
    /// One per entry of `images`: the bytes behind its `uri`, if it has one
    /// if we may follow it and they could be read.
    pub images: Vec<Option<Vec<u8>>>,
}

pub(crate) fn parse(bytes: &[u8], folder: Option<&Path>) -> Result<Container, OpenError> {
    let (text, mut bin) = if bytes.starts_with(GLB_MAGIC) {
        chunks(bytes)?
    } else {
        let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
        if text.trim_ascii_start().first() != Some(&b'{') {
            return Err(OpenError::NotAModel);
        }
        (text, None)
    };
    let json: Value = serde_json::from_slice(text).map_err(|_| damaged())?;
    check_version(&json)?;
    check_extensions(&json)?;

    let mut uris = Uris {
        folder,
        budget: MAX_BYTES,
    };
    let mut buffers = Vec::new();
    for (i, buffer) in list(&json, "buffers").iter().enumerate() {
        let mut data = match buffer.get("uri") {
            Some(uri) => uris.load(uri.as_str().ok_or_else(damaged)?)?,
            None if i == 0 => bin.take().map(<[u8]>::to_vec),
            None => None,
        };
        let length = buffer["byteLength"].as_u64().ok_or_else(damaged)?;
        // Saving writes every buffer back, so each must be whole, whether or
        // not we read from it.
        let length = usize::try_from(length).ok();
        match (&mut data, length) {
            (Some(data), Some(length)) if length <= data.len() => data.truncate(length),
            _ => return Err(broken("Part of this model's data is missing.")),
        }
        buffers.extend(data);
    }
    let mut images = Vec::new();
    for image in list(&json, "images") {
        images.push(match image.get("uri").and_then(Value::as_str) {
            // A picture we won't or can't read doesn't stop the model.
            Some(uri) => uris.load(uri).ok().flatten(),
            None => None,
        });
    }
    Ok(Container {
        json,
        buffers,
        images,
    })
}

/// The entries of a top-level array, or none.
pub(crate) fn list<'a>(json: &'a Value, key: &str) -> &'a [Value] {
    json[key].as_array().map_or(&[], Vec::as_slice)
}

/// The JSON and binary chunks of a `.glb`.
fn chunks(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), OpenError> {
    let word = |at: usize| -> Result<u32, OpenError> {
        let four = bytes.get(at..).and_then(|b| b.first_chunk());
        Ok(u32::from_le_bytes(*four.ok_or_else(damaged)?))
    };
    if word(4)? != 2 {
        return Err(broken("Only glTF 2.0 files can be opened."));
    }
    let bytes_in_file = bytes.get(..word(8)? as usize).ok_or_else(damaged)?;
    let chunk = |at: usize| -> Result<(u32, &[u8]), OpenError> {
        let end = (word(at)? as usize)
            .checked_add(at + 8)
            .ok_or_else(damaged)?;
        let data = bytes_in_file.get(at + 8..end).ok_or_else(damaged)?;
        Ok((word(at + 4)?, data))
    };
    let (kind, json) = chunk(12)?;
    if kind != JSON_CHUNK {
        return Err(damaged());
    }
    let mut at = 20 + json.len();
    while at < bytes_in_file.len() {
        let (kind, data) = chunk(at)?;
        if kind == BIN_CHUNK {
            return Ok((json, Some(data)));
        }
        at += 8 + data.len();
    }
    Ok((json, None))
}

fn check_version(json: &Value) -> Result<(), OpenError> {
    let version = json["asset"]["version"]
        .as_str()
        .ok_or(OpenError::NotAModel)?;
    if version.split('.').next() != Some("2") {
        return Err(broken("Only glTF 2.0 files can be opened."));
    }
    Ok(())
}

fn check_extensions(json: &Value) -> Result<(), OpenError> {
    for name in list(json, "extensionsRequired") {
        let name = name.as_str().ok_or_else(damaged)?;
        match name {
            "KHR_texture_transform" | "KHR_mesh_quantization" => {}
            "KHR_draco_mesh_compression" => return Err(OpenError::Compressed("Draco".into())),
            "EXT_meshopt_compression" | "KHR_meshopt_compression" => {
                return Err(OpenError::Compressed("meshopt".into()));
            }
            _ if name.starts_with("KHR_materials_") => {}
            _ => return Err(OpenError::NeedsExtension(name.to_owned())),
        }
    }
    Ok(())
}

/// Reads what `uri`s point to.
struct Uris<'a> {
    /// Where relative paths start. `None` if there are no files to read.
    folder: Option<&'a Path>,
    /// Bytes still allowed from disk, so that naming one file many times
    /// can't use up memory.
    budget: u64,
}

impl Uris<'_> {
    /// `Ok(None)` if the data is missing or unreadable, and an error if the
    /// address is one we won't follow.
    fn load(&mut self, uri: &str) -> Result<Option<Vec<u8>>, OpenError> {
        if let Some(rest) = strip_scheme(uri, "data:") {
            return Ok(data_uri(rest));
        }
        let path = relative_path(uri)?;
        Ok(self
            .folder
            .and_then(|folder| read_file(&folder.join(path), &mut self.budget).ok()))
    }
}

pub(crate) fn strip_scheme<'a>(uri: &'a str, scheme: &str) -> Option<&'a str> {
    let head = uri.get(..scheme.len())?;
    head.eq_ignore_ascii_case(scheme)
        .then(|| &uri[scheme.len()..])
}

/// The path a relative `uri` names, which never leaves the folder.
fn relative_path(uri: &str) -> Result<PathBuf, OpenError> {
    let refused = || broken("This model points to a file outside its own folder.");
    // A colon before the first slash makes it a scheme.
    if uri.split('/').next().is_some_and(|s| s.contains(':')) {
        return Err(refused());
    }
    let decoded = String::from_utf8(percent_decode(uri)).map_err(|_| damaged())?;
    if decoded.starts_with(['/', '\\']) || decoded.contains('\0') {
        return Err(refused());
    }
    let mut parts = Vec::new();
    // A backslash separates folders on Windows.
    for part in decoded.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop().ok_or_else(refused)?;
            }
            // On Windows a drive letter in any part starts the path afresh.
            _ if part.contains(':') => return Err(refused()),
            _ => parts.push(part),
        }
    }
    Ok(parts.iter().collect())
}

/// `%20` and the like to bytes. A `%` without two hex digits stays.
fn percent_decode(text: &str) -> Vec<u8> {
    let hex = |b: Option<&u8>| b.and_then(|&b| char::from(b).to_digit(16));
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.as_bytes();
    while let Some((&first, rest)) = bytes.split_first() {
        bytes = rest;
        if first == b'%'
            && let (Some(high), Some(low)) = (hex(rest.first()), hex(rest.get(1)))
        {
            out.push((high * 16 + low) as u8);
            bytes = &rest[2..];
        } else {
            out.push(first);
        }
    }
    out
}

/// The bytes of a data URI, from just after the `data:`.
fn data_uri(rest: &str) -> Option<Vec<u8>> {
    let (kind, payload) = rest.split_once(',')?;
    if kind.ends_with(";base64") {
        base64(payload)
    } else {
        Some(percent_decode(payload))
    }
}

fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0);
    for byte in text.trim_end_matches('=').bytes() {
        let digit = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ if byte.is_ascii_whitespace() => continue,
            _ => return None,
        };
        bits = bits << 6 | u32::from(digit);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}
