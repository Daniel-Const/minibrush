//! Small test meshes, about one unit across, wound counter-clockwise seen from
//! outside, and ways to lay them out.
#![allow(dead_code)] // each test file uses only some of these

use std::f32::consts::{PI, TAU};
use std::path::Path;

use minibrush_core::glam::{Vec3, vec3};
use minibrush_core::{
    Layout, Model, PixelSizes, Seams, SourceTri, auto_unfold, lay_out, pixel_sizes,
};

pub fn tri(a: Vec3, b: Vec3, c: Vec3) -> SourceTri {
    SourceTri {
        pos: [a, b, c],
        surface: 0,
        weld_group: 0,
    }
}

/// Corners in winding order, split along the first to third corner.
pub fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> [SourceTri; 2] {
    [tri(a, b, c), tri(a, c, d)]
}

/// A unit cube from the origin, two triangles a side.
pub fn cube() -> Vec<SourceTri> {
    let p = |i: u32| vec3((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32);
    [
        [0, 4, 6, 2], // -X
        [1, 3, 7, 5], // +X
        [0, 1, 5, 4], // -Y
        [2, 6, 7, 3], // +Y
        [0, 2, 3, 1], // -Z
        [4, 5, 7, 6], // +Z
    ]
    .into_iter()
    .flat_map(|[a, b, c, d]| quad(p(a), p(b), p(c), p(d)))
    .collect()
}

/// A closed cylinder along Y with fan caps.
pub fn cylinder(sides: u32) -> Vec<SourceTri> {
    let ring = |i: u32, y: f32| {
        let a = TAU * (i % sides) as f32 / sides as f32;
        vec3(0.5 * a.cos(), y, -0.5 * a.sin())
    };
    let (bottom, top) = (vec3(0.0, -0.5, 0.0), vec3(0.0, 0.5, 0.0));
    let mut tris = Vec::new();
    for i in 0..sides {
        let (a, b) = (ring(i, -0.5), ring(i + 1, -0.5));
        let (c, d) = (ring(i + 1, 0.5), ring(i, 0.5));
        tris.extend(quad(a, b, c, d));
        tris.push(tri(top, d, c));
        tris.push(tri(bottom, b, a));
    }
    tris
}

/// A sphere of `rings` bands from pole to pole, with triangles at the poles.
pub fn ball(rings: u32, sides: u32) -> Vec<SourceTri> {
    let point = |r: u32, s: u32| {
        // The poles are one exact point each, whatever the side.
        if r == 0 {
            return vec3(0.0, -0.5, 0.0);
        }
        if r == rings {
            return vec3(0.0, 0.5, 0.0);
        }
        let lat = PI * (r as f32 / rings as f32 - 0.5);
        let lon = TAU * (s % sides) as f32 / sides as f32;
        0.5 * vec3(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
    };
    let mut tris = Vec::new();
    for r in 0..rings {
        for s in 0..sides {
            let (a, b) = (point(r, s), point(r, s + 1));
            let (c, d) = (point(r + 1, s + 1), point(r + 1, s));
            if r == 0 {
                tris.push(tri(a, c, d));
            } else if r == rings - 1 {
                tris.push(tri(a, b, d));
            } else {
                tris.extend(quad(a, b, c, d));
            }
        }
    }
    tris
}

/// A flat `w` by `h` grid of square cells facing +Z, one unit along its longer side.
pub fn open_grid(w: u32, h: u32) -> Vec<SourceTri> {
    let cell = 1.0 / w.max(h) as f32;
    let p = |x: u32, y: u32| vec3(x as f32 * cell, y as f32 * cell, 0.0);
    let mut tris = Vec::new();
    for y in 0..h {
        for x in 0..w {
            tris.extend(quad(p(x, y), p(x + 1, y), p(x + 1, y + 1), p(x, y + 1)));
        }
    }
    tris
}

/// Where a spot on a flat sheet goes.
pub type Bend = fn(f32, f32) -> Vec3;

/// Ways to bend a sheet that is one unit wide: flat, rolled up, and
/// two ways in which no cell is flat.
pub fn bends() -> [(&'static str, Bend); 4] {
    [
        ("flat", |x, y| vec3(x, y, 0.0)),
        ("rolled", |x, y| {
            let (sin, cos) = (x * 2.5).sin_cos();
            vec3(sin * 0.4, y, cos * 0.4)
        }),
        ("twisted", |x, y| {
            let (sin, cos) = (y * 1.5).sin_cos();
            let x = x - 0.5;
            vec3(x * cos, y, x * sin + 0.15 * (x * 9.0).sin())
        }),
        ("crumpled", |x, y| {
            vec3(
                x,
                y,
                0.17 * ((x * 8.0).round() * 1.7 + (y * 8.0).round() * 2.9).sin(),
            )
        }),
    ]
}

/// Which way the quads of the back of a sheet are split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Back {
    /// Each triangle has one of the front right behind it.
    Same,
    /// Along the other diagonal.
    Other,
}

/// One side of a sheet of `n` by `n` cells, or the other.
pub fn sheet(n: u32, bend: Bend, back: Option<Back>) -> Vec<SourceTri> {
    let p = |x: u32, y: u32| bend(x as f32 / n as f32, y as f32 / n as f32);
    let mut tris = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let [a, b, c, d] = [p(x, y), p(x + 1, y), p(x + 1, y + 1), p(x, y + 1)];
            tris.extend(match back {
                None => quad(a, b, c, d),
                Some(Back::Same) => quad(a, d, c, b),
                Some(Back::Other) => quad(b, a, d, c),
            });
        }
    }
    tris
}

/// Sheets of 4 by 4 cells with a front and a back, like capes and leaves. The
/// front has the first 32 triangles, unless they take turns.
pub fn double_sided() -> Vec<(String, Vec<SourceTri>)> {
    let mut out = Vec::new();
    for (name, bend) in bends() {
        for back in [Back::Same, Back::Other] {
            let mut tris = sheet(4, bend, None);
            tris.extend(sheet(4, bend, Some(back)));
            out.push((format!("{name}, back {back:?}"), tris));
        }
    }
    out
}

/// Broken input: a zero-area triangle (0), a doubled triangle (1 and 2), and
/// three triangles on one edge (3, 4 and 5).
pub fn messy() -> Vec<SourceTri> {
    let (o, x, y) = (Vec3::ZERO, Vec3::X, Vec3::Y);
    let doubled = tri(
        vec3(0.0, 0.0, 1.0),
        vec3(1.0, 0.0, 1.0),
        vec3(0.0, 1.0, 1.0),
    );
    vec![
        tri(o, x * 0.5, x),
        doubled,
        doubled,
        tri(o, x, y),
        tri(x, o, -y),
        tri(o, x, -Vec3::Z),
    ]
}

pub fn build(tris: Vec<SourceTri>) -> Model {
    Model::build(tris, vec![])
}

pub fn scaled(mut tris: Vec<SourceTri>, scale: Vec3) -> Vec<SourceTri> {
    for t in &mut tris {
        t.pos = t.pos.map(|p| p * scale);
    }
    tris
}

pub fn snelly() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/snelly.glb");
    minibrush_io::open(&path).unwrap().model
}

pub fn models() -> Vec<(String, Model)> {
    let mut out: Vec<(String, Model)> = vec![
        ("cube".into(), build(cube())),
        ("cylinder".into(), build(cylinder(8))),
        ("ball".into(), build(ball(6, 8))),
        ("open grid".into(), build(open_grid(4, 4))),
        ("messy".into(), build(messy())),
        ("Snelly".into(), snelly()),
    ];
    for scale in [0.001, 10_000.0] {
        for (i, shape) in [cube(), cylinder(8), ball(6, 8)].into_iter().enumerate() {
            let model = build(scaled(shape, Vec3::splat(scale)));
            out.push((format!("shape {i} at {scale}"), model));
        }
    }
    out
}

pub struct Case {
    pub name: String,
    pub m: Model,
    pub seams: Seams,
    pub l: Layout,
}

/// A model at its default pixel size and at both ends of the slider.
pub fn laid_out(name: &str, m: &Model) -> Vec<Case> {
    at_steps(name, m, |sizes| {
        vec![0, sizes.default, sizes.texels.len() - 1]
    })
}

pub fn at_every_step(name: &str, m: &Model) -> Vec<Case> {
    at_steps(name, m, |sizes| (0..sizes.texels.len()).collect())
}

pub fn at_steps(name: &str, m: &Model, steps: impl Fn(&PixelSizes) -> Vec<usize>) -> Vec<Case> {
    let (seams, islands) = auto_unfold(m);
    let sizes = pixel_sizes(m, &islands).unwrap();
    let mut steps = steps(&sizes);
    steps.dedup();
    let texels = sizes.texels;
    let case = |&step: &usize| Case {
        name: format!("{name}, step {step} of {}", texels.len()),
        m: m.clone(),
        seams: seams.clone(),
        l: lay_out(m, &islands, texels[step]).unwrap(),
    };
    steps.iter().map(case).collect()
}

pub fn cases() -> Vec<Case> {
    let models = models();
    models.iter().flat_map(|(n, m)| laid_out(n, m)).collect()
}

pub fn real_tris(m: &Model) -> impl Iterator<Item = usize> {
    (0..m.tris.len()).filter(|&t| !m.tris[t].degenerate)
}
