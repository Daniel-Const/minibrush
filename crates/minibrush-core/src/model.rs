//! The welded model: shared vertices, triangles paired back into quads,
//! edges and connected parts.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};
use std::ops::Range;

use glam::{DVec3, Mat4, Vec3};

/// Positions closer than this share of the bounds diagonal become one vertex.
const WELD_STEP: f64 = 1e-5;
/// Triangles with less area than this share of the diagonal squared are degenerate.
const MIN_AREA: f64 = 1e-10;
/// The sharpest fold, in degrees, that two triangles of a quad may have.
const MAX_QUAD_FOLD: f32 = 20.0;

/// A triangle as read from a file, counter-clockwise seen from the front.
#[derive(Clone, Copy, Debug)]
pub struct SourceTri {
    pub pos: [Vec3; 3],
    pub surface: u32,
    /// Only triangles of the same group can share vertices.
    pub weld_group: u32,
}

/// An extra instance of a mesh, drawn from the same triangles.
#[derive(Clone, Debug)]
pub struct MeshCopy {
    pub surfaces: Range<u32>,
    pub transform: Mat4,
}

impl MeshCopy {
    /// Whether it is a mirror image. Triangles wind the other way in one, but
    /// their fronts are still their fronts.
    pub fn mirrored(&self) -> bool {
        self.transform.as_dmat4().determinant() < 0.0
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    /// Welded vertices.
    pub positions: Vec<Vec3>,
    /// In the order they were given to [`Model::build`].
    pub tris: Vec<Tri>,
    pub faces: Vec<Face>,
    pub edges: Vec<Edge>,
    /// Indices into `edges`; edge `k` joins corners `k` and `k + 1`.
    pub tri_edges: Vec<[u32; 3]>,
    pub part_count: u32,
    /// Lowest and highest corner of `positions`, so without the copies.
    pub bounds: (Vec3, Vec3),
    pub copies: Vec<MeshCopy>,
}

#[derive(Clone, Copy, Debug)]
pub struct Tri {
    /// Indices into [`Model::positions`].
    pub v: [u32; 3],
    pub face: u32,
    pub surface: u32,
    /// Zero for a degenerate triangle.
    pub normal: Vec3,
    /// Too small or thin to have a direction. It gets a face to itself.
    pub degenerate: bool,
}

/// A quad or a single triangle.
#[derive(Clone, Debug)]
pub struct Face {
    pub tris: Vec<u32>,
    /// The outline as vertex indices, in winding order. A degenerate
    /// triangle's face can repeat an index here, and its normal is zero.
    pub corners: Vec<u32>,
    pub normal: Vec3,
    pub part: u32,
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub v: [u32; 2],
    /// The sound triangles on this edge, in ascending order. Degenerate ones
    /// are left out, so this is empty if only they touch it.
    pub tris: Vec<u32>,
    /// The diagonal of a quad.
    pub inside_face: bool,
    /// The fold in radians, 0 when flat. PI unless exactly two sound triangles
    /// meet here with matching winding.
    pub angle: f32,
}

impl Model {
    pub fn build(source: Vec<SourceTri>, copies: Vec<MeshCopy>) -> Model {
        let diagonal = diagonal(&source);
        let (positions, verts) = weld(&source, diagonal);
        let mut tris = make_tris(&source, &positions, verts, diagonal);
        let (mut edges, tri_edges) = make_edges(&tris);
        let faces = make_faces(&positions, &mut tris, &mut edges);
        let mut model = Model {
            bounds: bounds(positions.iter().copied()),
            positions,
            tris,
            faces,
            edges,
            tri_edges,
            part_count: 0,
            copies,
        };
        model.number_parts();
        model
    }

    /// Like [`Model::bounds`], with every copy included.
    pub fn bounds_with_copies(&self) -> (Vec3, Vec3) {
        let copied = self.copies.iter().flat_map(|copy| {
            let tris = self.tris.iter();
            tris.filter(|t| copy.surfaces.contains(&t.surface))
                .flat_map(|t| t.v)
                .map(|v| copy.transform.transform_point3(self.positions[v as usize]))
        });
        bounds(self.positions.iter().copied().chain(copied))
    }

    /// Numbers the groups of faces joined by edges, in triangle order.
    fn number_parts(&mut self) {
        let mut parent: Vec<usize> = (0..self.tris.len()).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        // Every triangle counts here, degenerate ones included.
        let mut first = vec![None; self.edges.len()];
        for (i, edges) in self.tri_edges.iter().enumerate() {
            for &e in edges {
                let j = *first[e as usize].get_or_insert(i);
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
        // Each root is the lowest triangle of its part, so it is met first.
        let mut part = vec![0; self.tris.len()];
        for i in 0..self.tris.len() {
            let r = root(&mut parent, i);
            if r == i {
                part[i] = self.part_count;
                self.part_count += 1;
            } else {
                part[i] = part[r];
            }
        }
        for face in &mut self.faces {
            face.part = part[face.tris[0] as usize];
        }
    }
}

/// The lowest and highest corner, ignoring points that are not finite.
fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points
        .filter(|p| p.is_finite())
        .fold(None, |b: Option<(Vec3, Vec3)>, p| {
            Some(b.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))))
        })
        .unwrap_or_default()
}

fn diagonal(source: &[SourceTri]) -> f64 {
    let (lo, hi) = bounds(source.iter().flat_map(|t| t.pos));
    (hi.as_dvec3() - lo.as_dvec3()).length()
}

/// Returns the welded positions and each triangle's indices into them.
fn weld(source: &[SourceTri], diagonal: f64) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let step = if diagonal > 0.0 {
        diagonal * WELD_STEP
    } else {
        1.0
    };
    let mut positions = Vec::new();
    let mut add = |p| {
        positions.push(p);
        positions.len() as u32 - 1
    };
    let mut found = HashMap::new();
    let verts = source
        .iter()
        .map(|t| {
            t.pos.map(|p| {
                // Broken numbers have no cell, so they never weld.
                if !p.is_finite() {
                    return add(p);
                }
                let cell = (p.as_dvec3() / step).round().to_array().map(|c| c as i64);
                *found.entry((t.weld_group, cell)).or_insert_with(|| add(p))
            })
        })
        .collect();
    (positions, verts)
}

/// Twice the area, along the front face direction.
fn area_vector(positions: &[Vec3], v: [u32; 3]) -> DVec3 {
    let [a, b, c] = v.map(|i| positions[i as usize].as_dvec3());
    (b - a).cross(c - a)
}

fn make_tris(
    source: &[SourceTri],
    positions: &[Vec3],
    verts: Vec<[u32; 3]>,
    diagonal: f64,
) -> Vec<Tri> {
    source
        .iter()
        .zip(verts)
        .map(|(s, v)| {
            let cross = area_vector(positions, v);
            let area = cross.length() / 2.0;
            // A sliver can have some area and still have two corners welded.
            let repeated = v[0] == v[1] || v[1] == v[2] || v[2] == v[0];
            let sound = !repeated && area.is_finite() && area > MIN_AREA * diagonal * diagonal;
            Tri {
                v,
                face: 0,
                surface: s.surface,
                normal: if sound {
                    cross.normalize().as_vec3()
                } else {
                    Vec3::ZERO
                },
                degenerate: !sound,
            }
        })
        .collect()
}

fn make_edges(tris: &[Tri]) -> (Vec<Edge>, Vec<[u32; 3]>) {
    let mut edges: Vec<Edge> = Vec::new();
    let mut found = HashMap::new();
    let tri_edges = tris
        .iter()
        .enumerate()
        .map(|(i, t)| {
            [0, 1, 2].map(|k| {
                let (a, b) = (t.v[k], t.v[(k + 1) % 3]);
                let e = *found.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    edges.push(Edge {
                        v: [a, b],
                        tris: Vec::new(),
                        inside_face: false,
                        angle: PI,
                    });
                    edges.len() as u32 - 1
                });
                if !t.degenerate {
                    edges[e as usize].tris.push(i as u32);
                }
                e
            })
        })
        .collect();
    for edge in &mut edges {
        edge.angle = fold(tris, edge);
    }
    (edges, tri_edges)
}

/// Whether the triangle goes from `a` straight to `b`.
fn runs(t: &Tri, a: u32, b: u32) -> bool {
    (0..3).any(|k| t.v[k] == a && t.v[(k + 1) % 3] == b)
}

fn fold(tris: &[Tri], edge: &Edge) -> f32 {
    let [i, j] = edge.tris[..] else { return PI };
    let (s, t) = (&tris[i as usize], &tris[j as usize]);
    let [a, b] = edge.v;
    // Matching winding means the two cross the edge in opposite directions.
    if runs(s, a, b) == runs(t, a, b) {
        return PI;
    }
    s.normal.angle_between(t.normal)
}

struct Pair {
    /// Lower is squarer and flatter. Rounded, so that float noise between
    /// equally good pairs leaves the triangle order to decide.
    score: u32,
    tris: [u32; 2],
    edge: usize,
    corners: [u32; 4],
}

/// The quad made by the two triangles on `edge`, if they can make one.
fn pair(positions: &[Vec3], tris: &[Tri], edge: &Edge, index: usize) -> Option<Pair> {
    let [i, j] = edge.tris[..] else { return None };
    let (s, t) = (&tris[i as usize], &tris[j as usize]);
    if edge.angle > MAX_QUAD_FOLD.to_radians() || s.surface != t.surface {
        return None;
    }
    // Turn the shared edge the way the first triangle runs it, a to b.
    let [mut a, mut b] = edge.v;
    if !runs(s, a, b) {
        (a, b) = (b, a);
    }
    let c = s.v.into_iter().find(|&v| v != a && v != b)?;
    let d = t.v.into_iter().find(|&v| v != a && v != b)?;
    let corners = [c, a, d, b];

    let normal = (s.normal + t.normal).normalize();
    let mut skew = 0.0;
    for k in 0..4 {
        let [before, here, after] = [3, 0, 1].map(|o| positions[corners[(k + o) % 4] as usize]);
        let (into, out) = (here - before, after - here);
        // Every corner must turn the same way as the triangles wind.
        let turn = into.normalize().cross(out.normalize()).dot(normal);
        if turn <= 1e-3 {
            return None;
        }
        skew += ((-into).angle_between(out) - FRAC_PI_2).abs();
    }
    Some(Pair {
        score: ((skew + edge.angle) * 1000.0).round() as u32,
        tris: [i, j],
        edge: index,
        corners,
    })
}

/// Pairs triangles into quads, best first, and gives every triangle a face.
fn make_faces(positions: &[Vec3], tris: &mut [Tri], edges: &mut [Edge]) -> Vec<Face> {
    let mut pairs: Vec<Pair> = edges
        .iter()
        .enumerate()
        .filter_map(|(i, e)| pair(positions, tris, e, i))
        .collect();
    pairs.sort_by_key(|p| (p.score, p.tris));

    let mut partner: Vec<Option<&Pair>> = vec![None; tris.len()];
    for p in &pairs {
        let [i, j] = p.tris.map(|t| t as usize);
        if partner[i].is_none() && partner[j].is_none() {
            partner[i] = Some(p);
            partner[j] = Some(p);
            edges[p.edge].inside_face = true;
        }
    }

    // Faces are numbered by their first triangle.
    let mut faces = Vec::new();
    for i in 0..tris.len() {
        let (members, corners) = match partner[i] {
            Some(p) if p.tris[0] as usize != i => continue,
            Some(p) => (p.tris.to_vec(), p.corners.to_vec()),
            None => (vec![i as u32], tris[i].v.to_vec()),
        };
        let sum: DVec3 = members
            .iter()
            .map(|&t| &tris[t as usize])
            .filter(|t| !t.degenerate)
            .map(|t| area_vector(positions, t.v))
            .sum();
        for &t in &members {
            tris[t as usize].face = faces.len() as u32;
        }
        faces.push(Face {
            tris: members,
            corners,
            normal: sum.normalize_or_zero().as_vec3(),
            part: 0,
        });
    }
    faces
}
