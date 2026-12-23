//! Checks the sample model, `assets/snelly.glb`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use minibrush_core::glam::{Vec3, vec2, vec3};
use minibrush_core::{Face, Model};
use minibrush_io::{Opened, open};
use serde_json::Value;

fn asset(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets")
        .join(name)
}

fn snelly() -> Model {
    open(&asset("snelly.glb")).unwrap().model
}

/// The document and binary chunk of `snelly.glb`.
fn contents() -> (Value, Vec<u8>) {
    let bytes = fs::read(asset("snelly.glb")).unwrap();
    let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json = serde_json::from_slice(&bytes[20..20 + length]).unwrap();
    (json, bytes[28 + length..].to_vec())
}

fn names(list: &Value) -> Vec<&str> {
    let list = list.as_array().unwrap();
    list.iter().map(|v| v["name"].as_str().unwrap()).collect()
}

/// The bytes behind an accessor, split into its elements.
fn elements<'a>(json: &Value, bin: &'a [u8], accessor: &Value) -> Vec<&'a [u8]> {
    let accessor = &json["accessors"][accessor.as_u64().unwrap() as usize];
    let view = &json["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let length = view["byteLength"].as_u64().unwrap() as usize;
    bin[start..start + length]
        .chunks(length / accessor["count"].as_u64().unwrap() as usize)
        .collect()
}

/// The mesh and material behind each surface. Surfaces come in the order of
/// the meshes, and within a mesh, one for each of its materials.
fn surfaces(json: &Value) -> Vec<(&str, &str)> {
    let materials = names(&json["materials"]);
    let mut out = Vec::new();
    for mesh in json["meshes"].as_array().unwrap() {
        for prim in mesh["primitives"].as_array().unwrap() {
            let material = prim["material"].as_u64().unwrap() as usize;
            out.push((mesh["name"].as_str().unwrap(), materials[material]));
        }
    }
    out
}

/// Whole numbers that are equal for points less than a hair apart.
fn key(p: Vec3) -> [i32; 3] {
    (p * 1e3).round().to_array().map(|c| c as i32)
}

#[test]
fn snelly_is_what_we_expect() {
    let o = open(&asset("snelly.glb")).unwrap();
    assert!((150..=600).contains(&o.model.tris.len()));
    assert!(o.model.part_count >= 7); // body, shell, 2 eyes, 2 tanks, strap at least
    let quads = o
        .model
        .faces
        .iter()
        .filter(|f| f.corners.len() == 4)
        .count();
    assert!(quads * 2 > o.model.faces.len());
    let (lo, hi) = o.model.bounds;
    assert!((lo.x + hi.x).abs() < 1e-3); // symmetrical left to right, for Mirror later
}

#[test]
fn only_plain_materials_give_it_colour() {
    let o = open(&asset("snelly.glb")).unwrap();
    assert!(o.start.uv.is_none());
    assert!(o.start.vertex_colours.is_none());
    assert!(o.start.surfaces.iter().all(|s| s.image.is_none()));

    // The main shades of the mockup, and its darkest ink for the pupils.
    let expected = BTreeSet::from([
        ("Body", [0x7c, 0xc4, 0x51, 255]),
        ("Eye", [0xff, 0xff, 0xff, 255]),
        ("Flame", [0xff, 0xc9, 0x3c, 255]),
        ("Jetpack", [0x9b, 0xa8, 0xbf, 255]),
        ("Pupil", [0x1a, 0x18, 0x30, 255]),
        ("Shell", [0xf2, 0x8b, 0x3c, 255]),
        ("Strap", [0x2f, 0x2b, 0x52, 255]),
    ]);
    let (json, _) = contents();
    let used = surfaces(&json);
    assert_eq!(used.len(), o.start.surfaces.len());
    let colours: BTreeSet<_> = used
        .iter()
        .zip(&o.start.surfaces)
        .map(|((_, material), s)| (*material, s.colour))
        .collect();
    assert_eq!(colours, expected);
}

#[test]
fn its_sides_mirror_each_other() {
    let Opened { model, start, .. } = open(&asset("snelly.glb")).unwrap();
    // Where a face is, and its colour.
    let corners = |face: usize, flip: f32| -> (BTreeSet<[i32; 3]>, [u8; 4]) {
        let Face { tris, corners, .. } = &model.faces[face];
        let surface = model.tris[tris[0] as usize].surface;
        let points = corners
            .iter()
            .map(|&v| key(model.positions[v as usize] * vec3(flip, 1., 1.)));
        (points.collect(), start.surfaces[surface as usize].colour)
    };
    let faces: BTreeSet<_> = (0..model.faces.len()).map(|f| corners(f, 1.)).collect();
    assert_eq!(faces.len(), model.faces.len(), "doubled faces");
    for f in 0..model.faces.len() {
        assert!(faces.contains(&corners(f, -1.)), "{:?}", corners(f, 1.));
    }

    // Quads split the same way too, unless they cross the middle. Those are
    // flat, so the split doesn't show.
    let tri = |t: usize, flip: f32| {
        let mut points = model.tris[t]
            .v
            .map(|v| key(model.positions[v as usize] * vec3(flip, 1., 1.)));
        points.sort();
        points
    };
    let tris: BTreeSet<_> = (0..model.tris.len()).map(|t| tri(t, 1.)).collect();
    for t in 0..model.tris.len() {
        let face = model.tris[t].face as usize;
        if corners(face, 1.) == corners(face, -1.) {
            let normal = model.faces[face].normal;
            assert!(model.tris[t].normal.angle_between(normal) < 1e-2);
        } else {
            assert!(tris.contains(&tri(t, -1.)), "{:?}", tri(t, 1.));
        }
    }
}

#[test]
fn every_part_is_closed_and_faces_out() {
    let model = snelly();
    assert!(model.tris.iter().all(|t| !t.degenerate));
    // An angle of PI means anything but two triangles that agree.
    // Edges are shared across materials, so this is the whole of each part.
    assert!(model.edges.iter().all(|e| e.angle < 3.1));
    let meshes = contents().0["meshes"].as_array().unwrap().len();
    assert_eq!(model.part_count as usize, meshes, "a mesh is in pieces");
    let mut volumes = vec![0.0; model.part_count as usize];
    for t in &model.tris {
        let [a, b, c] = t.v.map(|v| model.positions[v as usize]);
        volumes[model.faces[t.face as usize].part as usize] += a.dot(b.cross(c));
    }
    assert!(volumes.iter().all(|&v| v > 0.0), "{volumes:?}");

    // No face is too thin for a pixel at a middling size.
    let (lo, hi) = model.bounds;
    let least = (hi - lo).max_element() / 45.0;
    for e in &model.edges {
        let [a, b] = e.v.map(|v| model.positions[v as usize]);
        assert!(a.distance(b) > least, "{a} {b}");
    }
}

/// Whether the line from `a` to `b` goes through a triangle.
fn pierces([a, b]: [Vec3; 2], [p, q, r]: [Vec3; 3]) -> bool {
    let volume = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| (b - a).cross(c - a).dot(d - a);
    let round = [(p, q), (q, r), (r, p)].map(|(s, t)| volume(a, b, s, t));
    volume(p, q, r, a) * volume(p, q, r, b) < 0.0
        && (round.iter().all(|&v| v > 0.0) || round.iter().all(|&v| v < 0.0))
}

#[test]
fn the_jetpack_is_held_to_the_shell() {
    let model = snelly();
    let (json, _) = contents();
    let surfaces = surfaces(&json);
    let tris = |name: &str| -> Vec<[Vec3; 3]> {
        let tris = model.tris.iter();
        let tris: Vec<_> = tris
            .filter(|t| surfaces[t.surface as usize].0 == name)
            .map(|t| t.v.map(|v| model.positions[v as usize]))
            .collect();
        assert!(!tris.is_empty(), "no {name}");
        tris
    };
    let goes_into = |one: &[[Vec3; 3]], other: &[[Vec3; 3]]| {
        one.iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
            .any(|edge| other.iter().any(|&t| pierces(edge, t)))
    };
    let mut apart = Vec::new();
    for holder in ["Pack", "Strap"] {
        for held in ["Shell", "Tank.L", "Tank.R"] {
            let (one, other) = (tris(holder), tris(held));
            if !goes_into(&one, &other) && !goes_into(&other, &one) {
                apart.push((holder, held));
            }
        }
    }
    assert!(apart.is_empty(), "not touching: {apart:?}");
}

#[test]
fn its_eyes_have_pupils() {
    let model = snelly();
    let (json, bin) = contents();
    let surfaces = surfaces(&json);
    let mut pupils = Vec::new();
    for side in ["L", "R"] {
        let eye = format!("Eyeball.{side}");
        let faces = |material: Option<&str>| -> Vec<&Face> {
            let faces = model.faces.iter();
            faces
                .filter(|f| {
                    let (mesh, m) = surfaces[model.tris[f.tris[0] as usize].surface as usize];
                    mesh == eye && material.is_none_or(|material| material == m)
                })
                .collect()
        };
        let bounds = |faces: &[&Face]| {
            let points = faces.iter().flat_map(|f| &f.corners);
            let points = points.map(|&v| model.positions[v as usize]);
            points.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p), hi.max(p))
            })
        };

        let pupil = faces(Some("Pupil"));
        assert_eq!(pupil.len(), 1, "{eye}");
        assert_eq!(pupil[0].corners.len(), 4);
        // Snelly faces +Z. The pupil is level with the front of the eye.
        assert!(pupil[0].normal.abs_diff_eq(Vec3::Z, 1e-4));
        let ((lo, hi), (eye_lo, eye_hi)) = (bounds(&pupil), bounds(&faces(None)));
        assert!((lo.z - eye_hi.z).abs() < 1e-4 && (hi.z - eye_hi.z).abs() < 1e-4);
        assert!((hi - lo).abs_diff_eq(vec3(0.18, 0.2, 0.0), 1e-4));
        // In the middle, and a little lower.
        let off = (lo + hi - eye_lo - eye_hi) / 2.0;
        assert!(off.truncate().abs_diff_eq(vec2(0.0, -0.02), 1e-4), "{off}");
        // Five plain sides, and the front as a pupil with four faces around it.
        let whole = faces(None);
        assert_eq!(whole.len(), 10);
        assert!(whole.iter().all(|f| f.corners.len() == 4));
        pupils.push(bounds(&pupil));

        // All of the eye, pupil included, follows its own bone.
        let mut meshes = json["meshes"].as_array().unwrap().iter();
        let mesh = meshes.find(|m| m["name"] == eye).unwrap();
        for prim in mesh["primitives"].as_array().unwrap() {
            let attributes = &prim["attributes"];
            let joints = elements(&json, &bin, &attributes["JOINTS_0"]);
            let weights = elements(&json, &bin, &attributes["WEIGHTS_0"]);
            for (joints, weights) in joints.iter().zip(weights) {
                assert_eq!(joints.len(), 4, "a byte for each joint");
                assert_eq!(weights[..4], 1f32.to_le_bytes());
                let node = json["skins"][0]["joints"][joints[0] as usize].as_u64();
                let bone = &json["nodes"][node.unwrap() as usize]["name"];
                assert_eq!(*bone, format!("Eye.{side}"));
            }
        }
    }
    let flip = vec3(-1., 1., 1.);
    let [(lo, hi), (other_lo, other_hi)] = pupils[..] else {
        panic!("two pupils");
    };
    assert!((lo * flip).abs_diff_eq(vec3(other_hi.x, other_lo.y, other_lo.z), 1e-4));
    assert!((hi * flip).abs_diff_eq(vec3(other_lo.x, other_hi.y, other_hi.z), 1e-4));
}

#[test]
fn it_has_a_rig_and_a_looping_bob() {
    let (json, bin) = contents();
    let joints = json["skins"][0]["joints"].as_array().unwrap();
    let mut bones: Vec<_> = joints
        .iter()
        .map(|j| json["nodes"][j.as_u64().unwrap() as usize]["name"].as_str())
        .map(Option::unwrap)
        .collect();
    bones.sort();
    assert_eq!(bones, ["Eye.L", "Eye.R", "Head", "Jetpack", "Root"]);
    let meshes = json["nodes"].as_array().unwrap().iter();
    assert!(
        meshes
            .filter(|n| n.get("mesh").is_some())
            .all(|n| n["skin"] == 0)
    );
    assert!(json.get("extensionsRequired").is_none());

    assert_eq!(names(&json["animations"]), ["Bob"]);
    let bob = &json["animations"][0];
    let mut moving = BTreeSet::new();
    for channel in bob["channels"].as_array().unwrap() {
        let sampler = &bob["samplers"][channel["sampler"].as_u64().unwrap() as usize];
        let times = &json["accessors"][sampler["input"].as_u64().unwrap() as usize];
        assert_eq!((&times["min"][0], &times["max"][0]), (&0.into(), &1.into()));

        let frames = elements(&json, &bin, &sampler["output"]);
        assert_eq!(frames.first(), frames.last());
        if frames.iter().any(|f| *f != frames[0]) {
            let node = channel["target"]["node"].as_u64().unwrap() as usize;
            moving.insert(json["nodes"][node]["name"].as_str().unwrap());
        }
    }
    assert_eq!(
        moving,
        BTreeSet::from(["Eye.L", "Eye.R", "Jetpack", "Root"])
    );
}
