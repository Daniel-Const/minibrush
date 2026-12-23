//! Checks the sample model, `assets/snelly.glb`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use minibrush_core::Model;
use minibrush_core::glam::{Vec3, vec3};
use minibrush_io::open;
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

    // The main shades of the mockup.
    let expected = BTreeMap::from([
        ("Body", [0x7c, 0xc4, 0x51, 255]),
        ("Eye", [0xff, 0xff, 0xff, 255]),
        ("Flame", [0xff, 0xc9, 0x3c, 255]),
        ("Jetpack", [0x9b, 0xa8, 0xbf, 255]),
        ("Shell", [0xf2, 0x8b, 0x3c, 255]),
        ("Strap", [0x2f, 0x2b, 0x52, 255]),
    ]);
    let (json, _) = contents();
    // Surfaces come in the order of the meshes, which have one material each.
    let used = json["meshes"].as_array().unwrap().iter().map(|m| {
        let material = m["primitives"][0]["material"].as_u64().unwrap();
        json["materials"][material as usize]["name"]
            .as_str()
            .unwrap()
    });
    assert_eq!(used.clone().count(), o.start.surfaces.len());
    let colours: BTreeMap<_, _> = used
        .zip(o.start.surfaces.iter().map(|s| s.colour))
        .collect();
    assert_eq!(colours, expected);
}

#[test]
fn its_sides_mirror_each_other() {
    let model = snelly();
    let corners = |face: usize, flip: f32| -> BTreeSet<[i32; 3]> {
        let points = model.faces[face].corners.iter();
        points
            .map(|&v| key(model.positions[v as usize] * vec3(flip, 1., 1.)))
            .collect()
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
    assert!(model.edges.iter().all(|e| e.angle < 3.1));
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
    let meshes = names(&json["meshes"]);
    // Each mesh has one material, so it makes one surface.
    let tris = |name: &str| -> Vec<[Vec3; 3]> {
        let surface = meshes.iter().position(|m| *m == name).unwrap() as u32;
        let tris = model.tris.iter().filter(|t| t.surface == surface);
        tris.map(|t| t.v.map(|v| model.positions[v as usize]))
            .collect()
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

        let values = &json["accessors"][sampler["output"].as_u64().unwrap() as usize];
        let view = &json["bufferViews"][values["bufferView"].as_u64().unwrap() as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64().unwrap() as usize;
        let frames: Vec<_> = bin[start..start + length]
            .chunks(length / values["count"].as_u64().unwrap() as usize)
            .collect();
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
