//! The welded model: shared vertices, triangles paired back into quads,
//! edges and connected parts.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};
use std::f64::consts::TAU;
use std::ops::Range;

use glam::{DVec3, Mat4, Vec3};

/// Positions closer than this share of the bounds diagonal become one vertex.
const WELD_STEP: f64 = 1e-5;
/// Triangles with less area than this share of the diagonal squared are degenerate.
const MIN_AREA: f64 = 1e-10;
/// The sharpest fold, in degrees, that two triangles of a quad may have.
const MAX_QUAD_FOLD: f32 = 20.0;
/// Two triangles on an edge that face each other across less than this many
/// degrees can be the front and the back of a sheet. They cross each other a bit
/// where the two sides of a bent quad are split along different diagonals.
///
/// Which of these fits is not certain, so all are tried. The one that leaves
/// the fewest triangles over wins, and the first one of those.
const BACK_TO_BACK: [f64; 3] = [60.0, 120.0, 0.0];
/// Triangles on an edge that are turned around it by the same angle, give or
/// take this many radians, are at the same place.
const SAME_TURN: f64 = 1e-3;
/// How many triangles further around an edge to look for the back of one. There
/// are only more than a few between them where the model is broken.
const MOST_BETWEEN: usize = 16;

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
    /// Indices into `edges`; edge `k` joins corners `k` and `k + 1`. Degenerate
    /// triangles have the first edge at each place.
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

/// Where a surface goes on from one triangle to the next, or ends.
///
/// There is normally one between two vertices. But where more than two sound
/// triangles meet there, as on a sheet with a front and a back, there are
/// several: one for each two that are next to each other as seen from outside,
/// and one for each triangle that is left over.
#[derive(Clone, Debug)]
pub struct Edge {
    pub v: [u32; 2],
    /// The sound triangles on this edge, in ascending order. There are two at
    /// most. Degenerate ones are left out, so this is empty if only they touch
    /// it.
    pub tris: Vec<u32>,
    /// The diagonal of a quad.
    pub inside_face: bool,
    /// The fold in radians, 0 when flat. PI unless exactly two sound triangles
    /// meet here with matching winding.
    pub angle: f32,
    /// An index into [`Model::edges`]: the first one between the same two
    /// vertices, which is nearly always this one itself.
    pub place: u32,
}

impl Model {
    pub fn build(source: Vec<SourceTri>, copies: Vec<MeshCopy>) -> Model {
        let diagonal = diagonal(&source);
        let (positions, verts) = weld(&source, diagonal);
        let mut tris = make_tris(&source, &positions, verts, diagonal);
        let (mut edges, tri_edges) = make_edges(&positions, &tris);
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

    /// Numbers the groups of faces that share edges, in triangle order. All that
    /// meet between two vertices are in one group, whatever is joined there.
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
                let place = self.edges[e as usize].place;
                let j = *first[place as usize].get_or_insert(i);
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

fn make_edges(positions: &[Vec3], tris: &[Tri]) -> (Vec<Edge>, Vec<[u32; 3]>) {
    let mut edges: Vec<Edge> = Vec::new();
    let mut found = HashMap::new();
    let mut tri_edges: Vec<[u32; 3]> = tris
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
                        place: edges.len() as u32,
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
    // Edges that are added here come last, so the others keep their numbers.
    for e in 0..edges.len() {
        if edges[e].tris.len() <= 2 {
            continue;
        }
        let v = edges[e].v;
        let mut surfaces = surfaces_at(positions, tris, v, &edges[e].tris).into_iter();
        edges[e].tris = surfaces.next().unwrap_or_default();
        for surface in surfaces {
            for &t in &surface {
                for of_tri in &mut tri_edges[t as usize] {
                    if *of_tri == e as u32 {
                        *of_tri = edges.len() as u32;
                    }
                }
            }
            edges.push(Edge {
                v,
                tris: surface,
                inside_face: false,
                angle: PI,
                place: e as u32,
            });
        }
    }
    for edge in &mut edges {
        edge.angle = fold(tris, edge);
    }
    (edges, tri_edges)
}

/// A triangle on an edge.
#[derive(Clone)]
struct Leaf {
    tri: u32,
    /// How far it is turned around the edge, in radians, from 0 to a full turn.
    turn: f64,
    /// Whether its front is on the side where `turn` grows.
    forward: bool,
}

/// Splits the many triangles that meet between two vertices into surfaces, each
/// with two triangles or one. They are in ascending order.
///
/// Turning around the edge from the front of a triangle, the next one there is
/// where its surface goes on, if that one faces back. On a sheet with a front
/// and a back this joins front with front, and back with back.
fn surfaces_at(positions: &[Vec3], tris: &[Tri], v: [u32; 2], on: &[u32]) -> Vec<Vec<u32>> {
    let leaves = leaves(positions, tris, v, on);
    let all = BACK_TO_BACK.map(|degrees| join_leaves(leaves.clone(), degrees.to_radians()));
    let fewest = all.into_iter().min_by_key(Vec::len);
    fewest.unwrap_or_default()
}

fn join_leaves(mut leaves: Vec<Leaf>, back_to_back: f64) -> Vec<Vec<u32>> {
    // The front and the back of a sheet are at one place, and neither is in
    // front of the other. Nobody can see into the crack between them.
    for [front, back] in sheets(&leaves, back_to_back) {
        if turn_between(leaves[front].turn, leaves[back].turn) < back_to_back {
            leaves[back].turn = leaves[front].turn;
        }
    }
    leaves.sort_by(|a, b| a.turn.total_cmp(&b.turn).then(a.tri.cmp(&b.tri)));
    // Start behind a gap, so that no place is split between start and end.
    let gap = |i: usize| {
        let before = &leaves[(i + leaves.len() - 1) % leaves.len()];
        turn_between(before.turn, leaves[i].turn) > SAME_TURN
    };
    let start = (0..leaves.len()).find(|&i| gap(i)).unwrap_or(0);
    leaves.rotate_left(start);

    let places: Vec<&[Leaf]> = leaves
        .chunk_by(|a, b| turn_between(a.turn, b.turn) <= SAME_TURN)
        .collect();
    let facing = |place: &[Leaf], forward: bool| -> Vec<u32> {
        let some = place.iter().filter(|leaf| leaf.forward == forward);
        let mut some: Vec<u32> = some.map(|leaf| leaf.tri).collect();
        some.sort_unstable();
        some
    };
    let mut surfaces = Vec::new();
    for (i, place) in places.iter().enumerate() {
        // If there is only one place, that is a full turn away.
        let next = places[(i + 1) % places.len()];
        // Of doubled triangles, the first goes with the first.
        for (s, t) in facing(place, true).into_iter().zip(facing(next, false)) {
            surfaces.push(vec![s.min(t), s.max(t)]);
        }
    }
    let mut joined = surfaces.concat();
    joined.sort_unstable();
    let all = leaves.iter().map(|leaf| leaf.tri);
    surfaces.extend(
        all.filter(|t| joined.binary_search(t).is_err())
            .map(|t| vec![t]),
    );
    surfaces.sort_unstable();
    surfaces
}

/// The triangles on an edge, seen along it.
fn leaves(positions: &[Vec3], tris: &[Tri], v: [u32; 2], on: &[u32]) -> Vec<Leaf> {
    let [a, b] = v.map(|v| positions[v as usize].as_dvec3());
    let along = (b - a).normalize_or_zero();
    // From the edge to the third corner, straight away from the edge.
    let out = |t: u32| {
        let third = tris[t as usize].v.into_iter().find(|w| !v.contains(w));
        let way = third.map_or(DVec3::ZERO, |w| positions[w as usize].as_dvec3() - a);
        way - along * way.dot(along)
    };
    let zero = out(on[0]).normalize_or_zero();
    let quarter = along.cross(zero);
    on.iter()
        .map(|&t| {
            let way = out(t);
            Leaf {
                tri: t,
                turn: way.dot(quarter).atan2(way.dot(zero)).rem_euclid(TAU),
                forward: runs(&tris[t as usize], v[0], v[1]),
            }
        })
        .collect()
}

/// The way from one turn on to another, from 0 to a full turn.
fn turn_between(from: f64, to: f64) -> f64 {
    (to - from).rem_euclid(TAU)
}

/// Which triangles are the front and the back of one sheet, or of something
/// solid with a sharp edge, as indices: first those that face forward. The
/// closest are taken first.
fn sheets(leaves: &[Leaf], back_to_back: f64) -> Vec<[usize; 2]> {
    let mut order: Vec<usize> = (0..leaves.len()).collect();
    order.sort_by(|&i, &j| leaves[i].turn.total_cmp(&leaves[j].turn).then(i.cmp(&j)));
    let mut pairs = Vec::new();
    for (i, &s) in order.iter().enumerate() {
        for step in 1..=MOST_BETWEEN.min(order.len() - 1) {
            let t = order[(i + step) % order.len()];
            let apart = turn_between(leaves[s].turn, leaves[t].turn);
            if apart < back_to_back && leaves[s].forward != leaves[t].forward {
                let pair = if leaves[s].forward { [s, t] } else { [t, s] };
                pairs.push((apart, pair));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; leaves.len()];
    pairs.retain(|(_, pair)| {
        let free = pair.iter().all(|&i| !taken[i]);
        if free {
            pair.iter().for_each(|&i| taken[i] = true);
        }
        free
    });
    pairs.into_iter().map(|(_, pair)| pair).collect()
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
