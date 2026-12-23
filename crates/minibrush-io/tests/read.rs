mod common;

use std::fs;
use std::path::PathBuf;

use common::*;
use minibrush_core::glam::{Vec3, uvec2, vec2, vec3};
use minibrush_io::{OpenError, Opened, open, open_bytes};
use serde_json::{Value, json};

fn opened(bytes: &[u8]) -> Opened {
    open_bytes(bytes).unwrap_or_else(|e| panic!("{e:?}"))
}

fn error(bytes: &[u8]) -> OpenError {
    match open_bytes(bytes) {
        Ok(_) => panic!("opened"),
        Err(e) => e,
    }
}

fn close(a: Vec3, b: Vec3) -> bool {
    a.abs_diff_eq(b, 1e-5)
}

#[test]
fn reads_a_quad() {
    let o = opened(&quad_with(|d| {
        d["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 0.5]}});
    }));
    assert_eq!(o.model.tris.len(), 2);
    assert_eq!(o.model.faces.len(), 1);
    assert_eq!(o.model.positions.len(), 4);
    let uv = o.start.uv.unwrap();
    assert_eq!(uv[0], [vec2(0., 1.), vec2(1., 1.), vec2(1., 0.)]);
    assert_eq!(o.start.surfaces.len(), 1);
    assert_eq!(o.start.surfaces[0].colour, [255, 0, 0, 128]);
    assert!(o.start.surfaces[0].image.is_none());
    assert!(o.start.vertex_colours.is_none());
    assert!(o.missing_images.is_empty());
    assert!(!o.made_by_us);
}

#[test]
fn linear_factor_becomes_srgb() {
    let o = opened(&quad_with(|d| {
        d["materials"][0] = json!({"pbrMetallicRoughness":
            {"baseColorFactor": [0.2140411, 0.2140411, 0.2140411, 1.0]}});
    }));
    let [r, g, b, a] = o.start.surfaces[0].colour;
    for c in [r, g, b] {
        assert!(c == 127 || c == 128, "{c}");
    }
    assert_eq!(a, 255);
}

#[test]
fn world_scale_is_applied() {
    let o = opened(&quad_with(|d| {
        d["nodes"] =
            json!([{"children": [1], "scale": [2, 1, 1]}, {"mesh": 0, "translation": [1, 0, 0]}]);
    }));
    assert!(close(o.model.bounds.0, vec3(2., 0., 0.)));
    assert!(close(o.model.bounds.1, vec3(4., 1., 0.)));
}

#[test]
fn negative_scale_keeps_outward_normals() {
    let p = |i: u32| [(i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32];
    let positions: Vec<f32> = (0..8).flat_map(p).collect();
    let indices: Vec<u16> = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .iter()
    .flat_map(|&[a, b, c, d]| [a, b, c, a, c, d])
    .collect();
    let doc = json!({
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "scale": [-1, 1, 1]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}
        ]
    });
    let o = opened(&glb(doc, &[&f32s(&positions), &u16s(&indices)]));
    let centre = (o.model.bounds.0 + o.model.bounds.1) / 2.0;
    assert_eq!(o.model.tris.len(), 12);
    for t in &o.model.tris {
        let out = o.model.positions[t.v[0] as usize] - centre;
        assert!(t.normal.dot(out) > 0.0);
    }
    assert!(o.start.uv.is_none());
}

#[test]
fn materials_share_weld_group() {
    // Two triangles with vertices of their own, meeting along one edge.
    let a = f32s(&[0., 0., 0., 1., 0., 0., 1., 1., 0.]);
    let b = f32s(&[0., 0., 0., 1., 1., 0., 0., 1., 0.]);
    let doc = json!({
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "material": 0},
            {"attributes": {"POSITION": 1, "TEXCOORD_0": 2}, "material": 1}
        ]}],
        "materials": [{}, {}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}
        ]
    });
    let o = opened(&glb(doc, &[&a, &b, &f32s(&[0.; 6])]));
    assert_eq!(o.model.part_count, 1);
    assert_eq!(o.model.positions.len(), 4);
    assert_eq!(o.start.surfaces.len(), 2);
    assert_eq!([o.model.tris[0].surface, o.model.tris[1].surface], [0, 1]);
    // One surface has no UVs.
    assert!(o.start.uv.is_none());
}

#[test]
fn second_node_of_a_mesh_is_a_copy() {
    let o = opened(&quad_with(|d| {
        d["scenes"][0]["nodes"] = json!([0, 1]);
        d["nodes"] =
            json!([{"mesh": 0, "translation": [1, 0, 0]}, {"mesh": 0, "translation": [5, 2, 0]}]);
    }));
    assert_eq!(o.model.tris.len(), 2);
    assert_eq!(o.model.copies.len(), 1);
    let copy = &o.model.copies[0];
    assert_eq!(copy.surfaces, 0..1);
    assert!(close(
        copy.transform.transform_point3(vec3(1., 0., 0.)),
        vec3(5., 2., 0.)
    ));
}

#[test]
fn node_cycles_and_unreachable_nodes_are_ignored() {
    let o = opened(&quad_with(|d| {
        d["nodes"] = json!([
            {"mesh": 0, "children": [1]},
            {"children": [0, 1]},
            {"mesh": 0, "translation": [9, 0, 0]}
        ]);
    }));
    assert_eq!(o.model.tris.len(), 2);
    assert!(o.model.copies.is_empty());
}

/// The quad bound wholly to one joint, which is node 1.
fn skinned(nodes: Value, scene: Value, skins: Value) -> Vec<u8> {
    let joints: Vec<u8> = [0u8; 16].to_vec();
    let weights = f32s(&[1., 0., 0., 0.].repeat(4));
    // Inverse bind: move by -1 along X.
    let ibm = f32s(&[
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -1., 0., 0., 1.,
    ]);
    let mut doc = quad_doc();
    doc["nodes"] = nodes;
    doc["scenes"][0]["nodes"] = scene;
    doc["skins"] = skins;
    let attributes = &mut doc["meshes"][0]["primitives"][0]["attributes"];
    attributes["JOINTS_0"] = 3.into();
    attributes["WEIGHTS_0"] = 4.into();
    doc["accessors"].as_array_mut().unwrap().extend([
        json!({"bufferView": 3, "componentType": 5121, "count": 4, "type": "VEC4"}),
        json!({"bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC4"}),
        json!({"bufferView": 5, "componentType": 5126, "count": 1, "type": "MAT4"}),
    ]);
    let [a, b, c] = quad_chunks();
    glb(doc, &[&a, &b, &c, &joints, &weights, &ibm])
}

#[test]
fn skinned_mesh_opens_in_rest_pose() {
    let o = opened(&skinned(
        json!([{"mesh": 0, "skin": 0, "translation": [100, 0, 0]}, {"translation": [0, 3, 0]}]),
        json!([0, 1]),
        json!([{"joints": [1], "inverseBindMatrices": 5}]),
    ));
    assert!(close(o.model.bounds.0, vec3(-1., 3., 0.)));
    assert!(close(o.model.bounds.1, vec3(0., 4., 0.)));
}

#[test]
fn skinned_uses_become_copies() {
    let o = opened(&skinned(
        json!([
            {"mesh": 0, "skin": 0},
            {"translation": [0, 3, 0]},
            {"mesh": 0, "skin": 1},
            {"translation": [0, 7, 0]}
        ]),
        json!([0, 2]),
        json!([
            {"joints": [1], "inverseBindMatrices": 5},
            {"joints": [3], "inverseBindMatrices": 5}
        ]),
    ));
    assert_eq!(o.model.copies.len(), 1);
    let moved = o.model.copies[0]
        .transform
        .transform_point3(vec3(-1., 3., 0.));
    assert!(close(moved, vec3(-1., 7., 0.)));
}

#[test]
fn strips_and_fans_become_triangles() {
    for (mode, order) in [(5, [0u16, 1, 3, 2]), (6, [0, 1, 2, 3])] {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": mode}]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 4, "type": "SCALAR"}
            ]
        });
        let o = opened(&glb(doc, &[&f32s(&SQUARE), &u16s(&order)]));
        assert_eq!(o.model.tris.len(), 2, "mode {mode}");
        assert_eq!(o.model.faces.len(), 1, "mode {mode}");
        assert!(
            o.model.tris.iter().all(|t| t.normal == Vec3::Z),
            "mode {mode}"
        );
    }
}

#[test]
fn interleaved_normalised_and_sparse_accessors_read() {
    // Position (3 floats) then UV (2 normalised shorts), 16 bytes a vertex.
    let mut vertices = Vec::new();
    for i in 0..4 {
        vertices.extend(f32s(&SQUARE[i * 3..i * 3 + 3]));
        vertices.extend(u16s(&[
            (SQUARE_UV[i * 2] * 65535.0) as u16,
            (SQUARE_UV[i * 2 + 1] * 65535.0) as u16,
        ]));
    }
    // Vertex 2 is moved out to (2, 2, 0).
    let moved_at = u16s(&[2]);
    let moved_to = f32s(&[2., 2., 0.]);
    let indices: Vec<u8> = vec![0, 1, 2, 0, 2, 3];
    let colours: Vec<u8> = [255, 0, 128, 255].repeat(4);
    let mut doc = quad_doc();
    doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 3.into();
    doc["accessors"] = json!([
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "sparse": {
            "count": 1,
            "indices": {"bufferView": 1, "componentType": 5123},
            "values": {"bufferView": 2}
        }},
        {"bufferView": 0, "byteOffset": 12, "componentType": 5123, "normalized": true,
         "count": 4, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5121, "count": 6, "type": "SCALAR"},
        {"bufferView": 4, "componentType": 5121, "normalized": true, "count": 4, "type": "VEC4"}
    ]);
    doc["bufferViews"] = json!([
        {"buffer": 0, "byteOffset": 0, "byteLength": 64, "byteStride": 16},
        {"buffer": 0, "byteOffset": 64, "byteLength": 2},
        {"buffer": 0, "byteOffset": 68, "byteLength": 12},
        {"buffer": 0, "byteOffset": 80, "byteLength": 6},
        {"buffer": 0, "byteOffset": 88, "byteLength": 16}
    ]);
    doc["buffers"] = json!([{"byteLength": 104}]);
    let o = opened(&glb(
        doc,
        &[&vertices, &moved_at, &moved_to, &indices, &colours],
    ));
    assert!(close(o.model.bounds.1, vec3(2., 2., 0.)));
    assert_eq!(
        o.start.uv.unwrap()[1],
        [vec2(0., 1.), vec2(1., 0.), vec2(0., 0.)]
    );
    // Linear 128/255 is 188 in sRGB.
    assert_eq!(o.start.vertex_colours.unwrap()[0], [[255, 0, 188, 255]; 3]);
}

#[test]
fn texture_transform_moves_uvs() {
    let o = opened(&quad_with(|d| {
        d["extensionsRequired"] = json!(["KHR_texture_transform"]);
        d["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorTexture": {
            "index": 0,
            "extensions": {"KHR_texture_transform": {
                "offset": [0.5, 0.25], "scale": [2, 3], "rotation": std::f32::consts::FRAC_PI_2
            }}
        }}});
    }));
    // (1, 0) scales to (2, 0), turns counter-clockwise to (0, -2), then moves.
    let uv = o.start.uv.unwrap()[0][2];
    assert!(uv.abs_diff_eq(vec2(0.5, -1.75), 1e-5), "{uv}");
}

/// The first example in the extension's README.
#[test]
fn a_turned_texture_lands_in_the_lower_left_quadrant() {
    let o = opened(&quad_with(|d| {
        d["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorTexture": {
            "index": 0,
            "extensions": {"KHR_texture_transform": {
                "offset": [0, 1], "rotation": std::f32::consts::FRAC_PI_2, "scale": [0.5, 0.5]
            }}
        }}});
    }));
    for uv in o.start.uv.unwrap().into_iter().flatten() {
        assert!((-1e-5..=0.50001).contains(&uv.x), "{uv}");
        assert!((0.49999..=1.00001).contains(&uv.y), "{uv}");
    }
}

#[test]
fn uvs_are_always_finite() {
    let uvs = [
        f32::NAN,
        1.,
        1.,
        f32::INFINITY,
        1.,
        f32::NEG_INFINITY,
        0.,
        0.,
    ];
    let [positions, _, indices] = quad_chunks();
    let o = opened(&glb(quad_doc(), &[&positions, &f32s(&uvs), &indices]));
    let uv = o.start.uv.unwrap();
    assert_eq!(uv[0], [vec2(0., 1.), vec2(1., 0.), vec2(1., 0.)]);

    // A transform too large for the numbers we keep.
    let o = opened(&quad_with(|d| {
        d["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorTexture": {
            "index": 0,
            "extensions": {"KHR_texture_transform": {"scale": [1e300, 1e300]}}
        }}});
    }));
    assert!(
        o.start
            .uv
            .unwrap()
            .into_iter()
            .flatten()
            .all(|uv| uv.is_finite())
    );
}

/// The quad textured with `image`, held in the binary chunk.
fn textured(image: &[u8]) -> Vec<u8> {
    let mut doc = quad_doc();
    doc["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}});
    doc["textures"] = json!([{"source": 0}]);
    doc["images"] = json!([{"bufferView": 3, "mimeType": "image/png"}]);
    let [a, b, c] = quad_chunks();
    glb(doc, &[&a, &b, &c, image])
}

const RAMPS: &str = r#"{"version":1,"ramps":[[2,4]]}"#;

/// A 2 x 1 indexed PNG of entries 1 and 2, in a palette of six.
fn indexed(depth: png::BitDepth, data: &[u8], text: Option<&str>) -> Vec<u8> {
    let rgb = [
        200, 200, 208, 0, 0, 0, 10, 0, 0, 20, 0, 0, 30, 0, 0, 40, 0, 0,
    ];
    png(
        (2, 1),
        png::ColorType::Indexed,
        depth,
        Some((&rgb, &[255, 0])),
        text,
        data,
    )
}

#[test]
fn our_png_keeps_its_palette() {
    for (depth, data) in [
        (png::BitDepth::Eight, &[1u8, 2][..]),
        (png::BitDepth::Four, &[0x12]),
    ] {
        let o = opened(&textured(&indexed(depth, data, Some(RAMPS))));
        assert!(o.made_by_us);
        let image = o.start.surfaces[0].image.clone().unwrap();
        assert_eq!(image.size, uvec2(2, 1));
        assert_eq!(image.rgba, [[0, 0, 0, 0], [10, 0, 0, 255]]);
        let ours = image.ours.clone().unwrap();
        assert_eq!(ours.px, [1, 2]);
        assert_eq!(ours.entries.len(), 6);
        assert_eq!(ours.entries[1], [0, 0, 0, 0]);
        assert_eq!(ours.ramps, [(2, 4)]);
    }
}

#[test]
fn damaged_ramps_are_not_ours() {
    for text in [
        None,
        Some("{"),
        Some(r#"{"version":2,"ramps":[[2,4]]}"#),
        Some(r#"{"version":1,"ramps":[[3,4]]}"#),
        Some(r#"{"version":1,"ramps":[[2,0]]}"#),
        Some(r#"{"version":1,"ramps":[[2]]}"#),
        Some(r#"{"version":1,"ramps":[[-1,2]]}"#),
    ] {
        let o = opened(&textured(&indexed(png::BitDepth::Eight, &[1, 2], text)));
        let image = o.start.surfaces[0].image.clone().unwrap();
        assert!(image.ours.is_none(), "{text:?}");
        assert!(!o.made_by_us);
    }
}

#[test]
fn other_pictures_become_eight_bit_rgba() {
    use png::{BitDepth, ColorType};
    let cases: [(ColorType, BitDepth, &[u8], [u8; 4]); 4] = [
        (
            ColorType::Grayscale,
            BitDepth::Eight,
            &[90],
            [90, 90, 90, 255],
        ),
        (
            ColorType::GrayscaleAlpha,
            BitDepth::Eight,
            &[90, 7],
            [90, 90, 90, 7],
        ),
        (
            ColorType::Rgb,
            BitDepth::Sixteen,
            &[1, 0, 2, 0, 3, 0],
            [1, 2, 3, 255],
        ),
        (
            ColorType::Rgba,
            BitDepth::Eight,
            &[1, 2, 3, 4],
            [1, 2, 3, 4],
        ),
    ];
    for (colour, depth, data, want) in cases {
        let o = opened(&textured(&png((1, 1), colour, depth, None, None, data)));
        let image = o.start.surfaces[0].image.clone().unwrap();
        assert_eq!(image.rgba, [want], "{colour:?}");
        assert!(image.ours.is_none());
    }
}

#[test]
fn jpegs_are_read() {
    const COLOUR: &[u8] = &[
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67,
        0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 255, 219, 0, 67, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 255, 192, 0, 17, 8, 0, 2, 0, 2, 3, 1, 17, 0,
        2, 17, 1, 3, 17, 1, 255, 196, 0, 20, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6,
        255, 196, 0, 20, 16, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 196, 0, 20, 1,
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 255, 196, 0, 20, 17, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 62, 43,
        205, 131, 255, 217,
    ];
    const GREY: &[u8] = &[
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67,
        0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 255, 192, 0, 11, 8, 0, 2, 0, 2, 1, 1, 17, 0, 255, 196, 0, 20, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 255, 196, 0, 20, 16, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 255, 218, 0, 8, 1, 1, 0, 0, 63, 0, 15, 191, 255, 217,
    ];
    for (bytes, want) in [(COLOUR, [200, 100, 50]), (GREY, [100, 100, 100])] {
        let o = opened(&textured(bytes));
        let image = o.start.surfaces[0].image.clone().unwrap();
        assert_eq!(image.size, uvec2(2, 2));
        let [r, g, b, a] = image.rgba[3];
        for (got, want) in [r, g, b].into_iter().zip(want) {
            assert!(got.abs_diff(want) <= 3, "{got} {want}");
        }
        assert_eq!(a, 255);
    }
}

#[test]
fn a_bad_image_does_not_stop_the_model() {
    let huge = {
        // A tiny file that claims to be 100000 pixels across.
        let mut bytes = indexed(png::BitDepth::Eight, &[1, 2], None);
        bytes[16..20].copy_from_slice(&100_000u32.to_be_bytes());
        bytes
    };
    for image in [&b"not a picture"[..], &huge, &[0xFF, 0xD8, 0xFF, 0x00]] {
        let o = opened(&textured(image));
        assert!(o.start.surfaces[0].image.is_none());
        assert_eq!(o.missing_images, ["image 0"]);
    }
}

#[test]
fn missing_images_are_listed_once_in_file_order() {
    let mut doc = quad_doc();
    let base = |t: u32| json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": t}}});
    // Image 2 is used first, twice, and image 0 is not a base colour.
    doc["materials"] = json!([base(2), base(1), base(3)]);
    doc["materials"][0]["normalTexture"] = json!({"index": 0});
    doc["textures"] = json!([{"source": 0}, {"source": 1}, {"source": 2}, {"source": 2}]);
    doc["images"] = json!([
        {"uri": "normal.png"},
        {"uri": "data:image/png;base64,AAAA", "name": "Painted skin"},
        {"uri": "my%20skin.png", "name": "unused name"}
    ]);
    let primitive = doc["meshes"][0]["primitives"][0].clone();
    doc["meshes"][0]["primitives"] = (0..3)
        .map(|material| {
            let mut p = primitive.clone();
            p["material"] = material.into();
            p
        })
        .collect();
    let [a, b, c] = quad_chunks();
    let o = opened(&glb(doc, &[&a, &b, &c]));
    assert_eq!(o.missing_images, ["Painted skin", "my%20skin.png"]);
}

/// A folder of its own under the system's temporary one, removed on drop.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The quad as a `.gltf`, with its buffer and picture at the given addresses.
fn loose(buffer: &str, image: &str) -> Value {
    let mut doc = quad_doc();
    let [a, b, c] = quad_chunks();
    let length = a.len() + b.len() + c.len();
    doc["buffers"] = json!([{"uri": buffer, "byteLength": length}]);
    doc["bufferViews"] = json!([
        {"buffer": 0, "byteOffset": 0, "byteLength": a.len()},
        {"buffer": 0, "byteOffset": a.len(), "byteLength": b.len()},
        {"buffer": 0, "byteOffset": a.len() + b.len(), "byteLength": c.len()}
    ]);
    doc["materials"][0] = json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}});
    doc["textures"] = json!([{"source": 0}]);
    doc["images"] = json!([{"uri": image}]);
    doc
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let mut n = 0;
        for i in 0..3 {
            n = n << 8 | u32::from(*chunk.get(i).unwrap_or(&0));
        }
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                DIGITS[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

#[test]
fn gltf_with_outside_files_opens() {
    let folder = Folder::new("outside");
    let bin = quad_chunks().concat();
    let picture = png(
        (1, 1),
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        None,
        None,
        &[1, 2, 3],
    );
    fs::create_dir(folder.0.join("art")).unwrap();
    fs::write(folder.0.join("my mesh.bin"), &bin).unwrap();
    fs::write(folder.0.join("art/skin.png"), &picture).unwrap();
    let data_buffer = format!("data:application/octet-stream;base64,{}", base64(&bin));
    let data_picture = format!("data:image/png;base64,{}", base64(&picture));
    let path = folder.0.join("quad.gltf");
    for (buffer, image) in [
        ("my%20mesh.bin", "art/../art/skin.png"),
        (data_buffer.as_str(), data_picture.as_str()),
    ] {
        fs::write(&path, loose(buffer, image).to_string()).unwrap();
        let o = open(&path).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(o.model.tris.len(), 2);
        assert_eq!(
            o.start.surfaces[0].image.clone().unwrap().rgba,
            [[1, 2, 3, 255]]
        );
    }

    fs::write(&path, loose("my%20mesh.bin", "gone.png").to_string()).unwrap();
    let o = open(&path).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(o.start.surfaces[0].image.is_none());
    assert_eq!(o.missing_images, ["gone.png"]);

    fs::write(&path, loose("gone.bin", "gone.png").to_string()).unwrap();
    assert!(matches!(open(&path), Err(OpenError::Broken(_))));
}

#[test]
fn files_outside_the_folder_are_refused() {
    let folder = Folder::new("refused");
    let inner = folder.0.join("inner");
    fs::create_dir(&inner).unwrap();
    let bin = quad_chunks().concat();
    fs::write(folder.0.join("mesh.bin"), &bin).unwrap();
    fs::write(inner.join("mesh.bin"), &bin).unwrap();
    let absolute = inner.join("mesh.bin");
    let path = inner.join("quad.gltf");
    for uri in [
        "../mesh.bin",
        "%2e%2e/mesh.bin",
        "..%2Fmesh.bin",
        "a/../../mesh.bin",
        "..\\mesh.bin",
        "%2Fetc%2Fpasswd",
        "file:///etc/passwd",
        "http://example.com/mesh.bin",
        "C:\\mesh.bin",
        "art/C:/mesh.bin",
        "./C:/mesh.bin",
        "art/C%3A/mesh.bin",
        absolute.to_str().unwrap(),
    ] {
        fs::write(&path, loose(uri, "gone.png").to_string()).unwrap();
        match open(&path) {
            Err(e) => assert_eq!(
                e.to_string(),
                "This model points to a file outside its own folder.",
                "{uri}"
            ),
            Ok(_) => panic!("{uri} opened"),
        }

        fs::write(&path, loose("mesh.bin", uri).to_string()).unwrap();
        let o = open(&path).unwrap_or_else(|e| panic!("{uri}: {e:?}"));
        assert!(o.start.surfaces[0].image.is_none(), "{uri}");
        assert_eq!(o.missing_images, [uri]);
    }
}

#[test]
fn a_picture_outside_the_folder_is_not_read() {
    let folder = Folder::new("unread");
    let model = folder.0.join("model");
    fs::create_dir(&model).unwrap();
    fs::create_dir(folder.0.join("textures")).unwrap();
    let picture = png(
        (1, 1),
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        None,
        None,
        &[1, 2, 3],
    );
    fs::write(folder.0.join("textures/x.png"), picture).unwrap();
    fs::write(model.join("mesh.bin"), quad_chunks().concat()).unwrap();
    let path = model.join("quad.gltf");
    fs::write(&path, loose("mesh.bin", "../textures/x.png").to_string()).unwrap();
    let o = open(&path).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(o.start.surfaces[0].image.is_none());
    assert_eq!(o.missing_images, ["../textures/x.png"]);
}

/// Saving writes every buffer back, so none may be lost on the way in.
#[test]
fn every_buffer_must_be_whole() {
    let folder = Folder::new("buffers");
    fs::write(folder.0.join("mesh.bin"), quad_chunks().concat()).unwrap();
    fs::write(folder.0.join("art.png"), b"").unwrap();
    let mut doc = loose("mesh.bin", "art.png");
    doc["buffers"]
        .as_array_mut()
        .unwrap()
        .push(json!({"uri": "anim.bin", "byteLength": 16}));
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer": 1, "byteOffset": 0, "byteLength": 16}));
    doc["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView": 3, "componentType": 5126, "count": 1, "type": "VEC4"}));
    doc["animations"] = json!([{
        "samplers": [{"input": 3, "output": 3}],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]
    }]);
    let path = folder.0.join("quad.gltf");
    fs::write(&path, doc.to_string()).unwrap();

    let missing = |when: &str| match open(&path) {
        Err(OpenError::Broken(why)) => assert_eq!(why, "Part of this model's data is missing."),
        Err(e) => panic!("{when}: {e:?}"),
        Ok(_) => panic!("{when}: opened"),
    };
    missing("no file");
    fs::write(folder.0.join("anim.bin"), [0; 15]).unwrap();
    missing("short file");
    fs::write(folder.0.join("anim.bin"), [0; 16]).unwrap();
    assert!(open(&path).is_ok());
}

#[test]
fn missing_files_and_other_files() {
    assert!(matches!(
        open("/nowhere/at/all.glb".as_ref()),
        Err(OpenError::NotFound)
    ));
    for bytes in [&b""[..], b"hello", b"{}", b"[1]"] {
        assert!(matches!(error(bytes), OpenError::NotAModel));
    }
}

#[test]
fn draco_gives_a_plain_message() {
    let e = error(&quad_with(|d| {
        d["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
    }));
    assert!(matches!(e, OpenError::Compressed(_)));
    assert_eq!(
        e.to_string(),
        "This file uses Draco compression, which minibrush can't read yet. \
         Try exporting again with compression turned off."
    );
}

#[test]
fn other_required_extensions_are_named() {
    let e = error(&quad_with(|d| {
        d["extensionsRequired"] = json!(["KHR_texture_basisu"]);
    }));
    assert!(matches!(e, OpenError::NeedsExtension(ref n) if n == "KHR_texture_basisu"));
    opened(&quad_with(|d| {
        d["extensionsRequired"] = json!([
            "KHR_materials_unlit",
            "KHR_materials_ior",
            "KHR_mesh_quantization"
        ]);
    }));
}

#[test]
fn cut_short_file_is_an_error() {
    let whole = textured(&indexed(png::BitDepth::Eight, &[1, 2], Some(RAMPS)));
    opened(&whole);
    for n in 0..whole.len() {
        assert!(open_bytes(&whole[..n]).is_err(), "{n}");
    }
}

#[test]
fn damaged_files_never_panic() {
    let whole = textured(&indexed(png::BitDepth::Eight, &[1, 2], Some(RAMPS)));
    for i in 0..whole.len() {
        for value in [0, 1, b'9', b'-', 0x7F, 0xFF] {
            let mut bytes = whole.clone();
            bytes[i] = value;
            let _ = open_bytes(&bytes);
        }
    }
}

/// Every value in the document, swapped in turn for hostile ones.
#[test]
fn hostile_values_never_panic() {
    fn paths(v: &Value, at: &str, out: &mut Vec<String>) {
        out.push(at.to_owned());
        match v {
            Value::Object(o) => o
                .iter()
                .for_each(|(k, v)| paths(v, &format!("{at}/{k}"), out)),
            Value::Array(a) => a
                .iter()
                .enumerate()
                .for_each(|(i, v)| paths(v, &format!("{at}/{i}"), out)),
            _ => {}
        }
    }
    let mut doc = quad_doc();
    doc["nodes"] = json!([
        {"mesh": 0, "skin": 0, "children": [1], "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]},
        {"mesh": 0, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}
    ]);
    doc["skins"] = json!([{"joints": [1], "inverseBindMatrices": 2}]);
    doc["accessors"][0]["sparse"] = json!({
        "count": 1,
        "indices": {"bufferView": 2, "componentType": 5123},
        "values": {"bufferView": 0}
    });
    let mut all = Vec::new();
    paths(&doc, "", &mut all);
    let hostile = [
        json!(null),
        json!(-1),
        json!(0),
        json!(3),
        json!(4294967295u32),
        json!(u64::MAX),
        json!(1e308),
        json!("x"),
        json!([]),
        json!({}),
    ];
    let [a, b, c] = quad_chunks();
    for path in all.iter().skip(1) {
        for value in &hostile {
            let mut doc = doc.clone();
            *doc.pointer_mut(path).unwrap() = value.clone();
            let _ = open_bytes(&glb(doc, &[&a, &b, &c]));
        }
    }
}

#[test]
fn huge_counts_are_refused() {
    // No buffer view, so nothing in the file backs the count.
    let e = error(&quad_with(|d| {
        d["accessors"][0] = json!({"componentType": 5126, "count": 4000000000u32, "type": "VEC3"});
        d["meshes"][0]["primitives"][0] = json!({"attributes": {"POSITION": 0}});
    }));
    assert!(matches!(e, OpenError::Broken(_)), "{e:?}");
}

#[test]
fn points_only_file_is_empty() {
    for mode in [0, 1, 2, 3] {
        let e = error(&quad_with(|d| {
            d["meshes"][0]["primitives"][0]["mode"] = mode.into()
        }));
        assert!(matches!(e, OpenError::Empty), "{e:?}");
    }
}

/// Each would take minutes if the shared part were worked out every time.
#[test]
fn shared_data_is_not_worked_out_again_and_again() {
    let many = 20_000;
    // Many nodes using one skinned mesh under two large skins.
    let nodes: Vec<Value> = (0..many)
        .map(|i| json!({"mesh": 0, "skin": i % 2}))
        .chain([json!({})])
        .collect();
    let scene: Vec<usize> = (0..many).collect();
    let skin = json!({"joints": vec![many; many]});
    let o = opened(&skinned(nodes.into(), json!(scene), json!([skin, skin])));
    assert_eq!(o.model.copies.len(), many - 1);

    // Many accessors sparse over the same bytes.
    let count = 100_000;
    let sparse = json!({"componentType": 5126, "count": count, "type": "VEC3", "sparse": {
        "count": count,
        "indices": {"bufferView": 0, "componentType": 5121},
        "values": {"bufferView": 0}
    }});
    let primitives: Vec<Value> = (0..2000)
        .map(|i| json!({"attributes": {"POSITION": i}, "mode": 4}))
        .collect();
    let doc = json!({
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "accessors": vec![sparse; 2000]
    });
    let e = error(&glb(doc, &[&vec![0; count * 12]]));
    assert!(matches!(e, OpenError::Broken(_)), "{e:?}");
}
