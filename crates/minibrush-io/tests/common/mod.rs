//! Builds small glTF files in memory.
#![allow(dead_code)] // each test file uses only some of these

use serde_json::{Value, json};

/// A `.glb` from a document and byte chunks. Chunk `i` becomes buffer view `i`
/// of the binary buffer, unless the document brings its own `bufferViews`.
pub fn glb(mut doc: Value, chunks: &[&[u8]]) -> Vec<u8> {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    for chunk in chunks {
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": chunk.len()}));
        bin.extend_from_slice(chunk);
        bin.resize(bin.len().next_multiple_of(4), 0);
    }
    if !chunks.is_empty() {
        if doc.get("bufferViews").is_none() {
            doc["bufferViews"] = views.into();
        }
        if doc.get("buffers").is_none() {
            doc["buffers"] = json!([{"byteLength": bin.len()}]);
        }
    }
    let mut text = serde_json::to_vec(&doc).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');

    let mut out = b"glTF".to_vec();
    out.extend(2u32.to_le_bytes());
    let bin_chunk = if bin.is_empty() { 0 } else { 8 + bin.len() };
    out.extend(((12 + 8 + text.len() + bin_chunk) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    if !bin.is_empty() {
        out.extend((bin.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
    }
    out
}

pub fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The corners of a unit square facing +Z, counter-clockwise.
pub const SQUARE: [f32; 12] = [0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
pub const SQUARE_UV: [f32; 8] = [0., 1., 1., 1., 1., 0., 0., 0.];
pub const SQUARE_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

/// One node, one mesh, one textureless quad. Use with [`quad_chunks`].
pub fn quad_doc() -> Value {
    json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}
        ]}],
        "materials": [{}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ]
    })
}

pub fn quad_chunks() -> [Vec<u8>; 3] {
    [f32s(&SQUARE), f32s(&SQUARE_UV), u16s(&SQUARE_INDICES)]
}

/// The quad with any changes `edit` makes to its document.
pub fn quad_with(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut doc = quad_doc();
    edit(&mut doc);
    let [a, b, c] = quad_chunks();
    glb(doc, &[&a, &b, &c])
}

/// A PNG of the given form. `text` becomes a `minibrush` chunk.
pub fn png(
    (width, height): (u32, u32),
    colour: png::ColorType,
    depth: png::BitDepth,
    palette: Option<(&[u8], &[u8])>,
    text: Option<&str>,
    data: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(colour);
    encoder.set_depth(depth);
    if let Some((rgb, alpha)) = palette {
        encoder.set_palette(rgb.to_vec());
        encoder.set_trns(alpha.to_vec());
    }
    if let Some(text) = text {
        encoder
            .add_text_chunk("minibrush".into(), text.into())
            .unwrap();
    }
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}
