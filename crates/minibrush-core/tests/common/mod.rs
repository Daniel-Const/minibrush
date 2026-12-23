//! Small test meshes, about one unit across, wound counter-clockwise seen from outside.
#![allow(dead_code)] // each test file uses only some of these

use std::f32::consts::{PI, TAU};

use minibrush_core::SourceTri;
use minibrush_core::glam::{Vec3, vec3};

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
