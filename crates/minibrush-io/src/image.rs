//! PNG and JPEG decoding.

use std::io::Cursor;

use minibrush_core::glam::uvec2;
use minibrush_core::{Image, Indexed};
use serde_json::Value;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// The longest side of a picture we will decode.
const MAX_SIDE: usize = 8192;
/// The most pixels decoded for one model, so small files can't fill memory.
pub(crate) const MAX_PIXELS: usize = 1 << 26;
const PNG_MAGIC: &[u8] = b"\x89PNG";
const JPEG_MAGIC: &[u8] = &[0xFF, 0xD8];
/// The text chunk that marks a picture as ours.
const KEYWORD: &str = "minibrush";
/// The longest text we will unpack from a chunk.
const MAX_TEXT: usize = 1 << 16;

/// `None` if the picture can't be read, or is larger than `pixels` allows.
pub(crate) fn decode(bytes: &[u8], pixels: &mut usize) -> Option<Image> {
    if bytes.starts_with(PNG_MAGIC) {
        png(bytes, pixels)
    } else if bytes.starts_with(JPEG_MAGIC) {
        jpeg(bytes, pixels)
    } else {
        None
    }
}

/// Takes a picture of this size out of the pixels left.
fn claim(width: usize, height: usize, pixels: &mut usize) -> Option<usize> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return None;
    }
    let area = width * height;
    *pixels = pixels.checked_sub(area)?;
    Some(area)
}

fn png(bytes: &[u8], pixels: &mut usize) -> Option<Image> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    let header = decoder.read_header_info().ok()?;
    let (width, height) = (header.width as usize, header.height as usize);
    let indexed = header.color_type == png::ColorType::Indexed;
    let area = claim(width, height, pixels)?;
    if !indexed {
        decoder.set_transformations(png::Transformations::normalize_to_color8());
    }
    let mut reader = decoder.read_info().ok()?;
    let mut data = vec![0; reader.output_buffer_size()?];
    let frame = reader.next_frame(&mut data).ok()?;
    // Text may follow the pixels. Damage there costs only the text.
    let _ = reader.finish();

    let (rgba, ours) = if indexed {
        let depth = frame.bit_depth as usize;
        let mut px = Vec::with_capacity(area);
        for row in data.chunks_exact(frame.line_size).take(height) {
            // Narrow indices are packed from the high bits down.
            px.extend((0..width).map(|x| {
                let shift = 8 - depth - (x * depth) % 8;
                row[x * depth / 8] >> shift & (0xFF >> (8 - depth))
            }));
        }
        expand(reader.info(), px)?
    } else {
        let rgba = data.chunks_exact(frame.color_type.samples());
        let rgba = rgba.map(|p| match *p {
            [g] => [g, g, g, 255],
            [g, a] => [g, g, g, a],
            [r, g, b] => [r, g, b, 255],
            [r, g, b, a, ..] => [r, g, b, a],
            [] => [0; 4],
        });
        (rgba.collect(), None)
    };
    Some(Image {
        size: uvec2(width as u32, height as u32),
        rgba,
        ours,
    })
}

/// Palette indices to colours, and the palette form if the picture is ours.
fn expand(info: &png::Info, px: Vec<u8>) -> Option<(Vec<[u8; 4]>, Option<Indexed>)> {
    let palette = info.palette.as_deref()?;
    let alpha = info.trns.as_deref().unwrap_or_default();
    let entries: Vec<[u8; 4]> = palette
        .as_chunks::<3>()
        .0
        .iter()
        .take(256)
        .enumerate()
        .map(|(i, c)| [c[0], c[1], c[2], alpha.get(i).copied().unwrap_or(255)])
        .collect();
    let rgba = px
        .iter()
        .map(|&i| entries.get(usize::from(i)).copied().unwrap_or_default())
        .collect();
    let in_palette = px.iter().all(|&i| usize::from(i) < entries.len());
    let ours = our_text(info)
        .filter(|_| in_palette)
        .and_then(|text| ramps(&text, entries.len()))
        .map(|ramps| Indexed { px, entries, ramps });
    Some((rgba, ours))
}

/// The text of our chunk, in any of the three kinds PNG has.
fn our_text(info: &png::Info) -> Option<String> {
    let mut plain = info.uncompressed_latin1_text.iter();
    if let Some(chunk) = plain.find(|c| c.keyword == KEYWORD) {
        return Some(chunk.text.clone());
    }
    let mut packed = info.compressed_latin1_text.iter();
    if let Some(chunk) = packed.find(|c| c.keyword == KEYWORD) {
        let mut chunk = chunk.clone();
        chunk.decompress_text_with_limit(MAX_TEXT).ok()?;
        return chunk.get_text().ok();
    }
    let mut chunk = info
        .utf8_text
        .iter()
        .find(|c| c.keyword == KEYWORD)?
        .clone();
    chunk.decompress_text_with_limit(MAX_TEXT).ok()?;
    chunk.get_text().ok()
}

/// The ramps from `{"version":1,"ramps":[[first,length],...]}`, if every one
/// lies inside a palette of `entries` colours.
fn ramps(text: &str, entries: usize) -> Option<Vec<(u8, u8)>> {
    let json: Value = serde_json::from_str(text).ok()?;
    if json["version"].as_u64() != Some(1) {
        return None;
    }
    json["ramps"]
        .as_array()?
        .iter()
        .map(|ramp| {
            let [first, length] = ramp.as_array()?.as_slice() else {
                return None;
            };
            let first = u8::try_from(first.as_u64()?).ok()?;
            let length = u8::try_from(length.as_u64()?).ok()?;
            let inside = usize::from(first) + usize::from(length) <= entries;
            (length > 0 && inside).then_some((first, length))
        })
        .collect()
}

fn jpeg(bytes: &[u8], pixels: &mut usize) -> Option<Image> {
    let options = DecoderOptions::default()
        .set_max_width(MAX_SIDE)
        .set_max_height(MAX_SIDE)
        .jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().ok()?;
    let (width, height) = decoder.dimensions()?;
    let area = claim(width, height, pixels)?;
    let data = decoder.decode().ok()?;
    let rgba: Vec<[u8; 4]> = data.as_chunks().0.to_vec();
    (rgba.len() == area).then(|| Image {
        size: uvec2(width as u32, height as u32),
        rgba,
        ours: None,
    })
}
