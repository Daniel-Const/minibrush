//! Finding what a ray hits, with a tree of boxes over the triangles.

use std::collections::HashMap;
use std::iter;
use std::ops::Range;

use glam::{DMat3, DMat4, DVec3, Vec3};

use crate::Model;

/// Triangles a box may hold before it is split.
const LEAF: usize = 4;
/// Hits this close together, as a share of the distance, are at the same spot.
const SAME_SPOT: f64 = 1e-6;
/// How far rounding may move a box's sides, as a share of the numbers involved.
const BOX_MARGIN: f64 = 1e-12;
/// How far off the ray a hit may be, as a share of the distance.
const MAX_MISS: f64 = 1e-7;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Index into [`Model::tris`], also when a copy was hit.
    pub tri: u32,
    /// The weight of each of the triangle's corners.
    pub bary: [f32; 3],
    /// In the units of the model, whatever the length of the ray's direction.
    pub distance: f32,
}

/// Boxes around a model's triangles. It keeps no positions, so it only works
/// with the model it was built from.
#[derive(Clone, Debug)]
pub struct Bvh {
    /// The whole mesh first, then a tree for each part of it that has copies.
    trees: Vec<Tree>,
    /// The tree of each of [`Model::copies`].
    copies: Vec<usize>,
}

#[derive(Clone, Debug)]
struct Tree {
    /// The root comes first. Empty if there is nothing to hit.
    nodes: Vec<Node>,
    tris: Vec<u32>,
}

#[derive(Clone, Debug)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    inside: Inside,
}

#[derive(Clone, Debug)]
enum Inside {
    /// The first of two nodes that sit side by side.
    Nodes(usize),
    /// Into [`Tree::tris`].
    Tris(Range<usize>),
}

struct Ray {
    origin: DVec3,
    /// One unit long, so that steps along it are distances.
    dir: DVec3,
}

/// A hit on one triangle, before choosing between them.
struct Found {
    distance: f64,
    bary: DVec3,
    /// Whether it is the back of the triangle.
    behind: bool,
    /// 0 for the mesh itself, then the copies.
    place: usize,
    tri: u32,
}

impl Bvh {
    pub fn build(m: &Model) -> Bvh {
        let mut trees = vec![Tree::build(m, 0..u32::MAX)];
        let mut found = HashMap::new();
        let copies = m
            .copies
            .iter()
            .map(|copy| {
                let surfaces = &copy.surfaces;
                *found
                    .entry((surfaces.start, surfaces.end))
                    .or_insert_with(|| {
                        trees.push(Tree::build(m, surfaces.clone()));
                        trees.len() - 1
                    })
            })
            .collect();
        Bvh { trees, copies }
    }

    /// The nearest triangle along the ray, seen from either side, on the mesh
    /// or any of its copies. Where a front and a back are at the same spot, it
    /// is the front.
    pub fn cast(&self, m: &Model, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let ray = Ray {
            origin: origin.is_finite().then_some(origin.as_dvec3())?,
            dir: dir.as_dvec3().try_normalize()?,
        };
        let mut nearest = f64::INFINITY;
        self.visit(m, &ray, nearest, |found| {
            nearest = nearest.min(found.distance);
            nearest
        });
        if nearest.is_infinite() {
            return None;
        }

        // Then choose between everything at that spot.
        let reach = nearest * (1.0 + SAME_SPOT);
        let mut best: Option<Found> = None;
        self.visit(m, &ray, reach, |found| {
            let rank = |f: &Found| (f.behind, f.place, f.tri);
            if best.as_ref().is_none_or(|b| rank(&found) < rank(b)) {
                best = Some(found);
            }
            reach
        });
        best.map(|found| Hit {
            tri: found.tri,
            bary: found.bary.as_vec3().to_array(),
            distance: found.distance as f32,
        })
    }

    /// Calls `on_hit` for every hit within `reach`. It returns the new reach.
    fn visit(&self, m: &Model, ray: &Ray, mut reach: f64, mut on_hit: impl FnMut(Found) -> f64) {
        // Everything is compared where it is drawn, and not in the space of
        // each copy, so distances need no care and flattened copies work too.
        let mesh = (0, DMat4::IDENTITY, false);
        let copies = m.copies.iter().zip(&self.copies);
        let copies = copies.map(|(c, &tree)| (tree, c.transform.as_dmat4(), c.mirrored()));
        let mut stack = Vec::new();
        for (place, (tree, to_world, mirrored)) in iter::once(mesh).chain(copies).enumerate() {
            let Tree { nodes, tris } = &self.trees[tree];
            let [x, y, z] = [to_world.x_axis, to_world.y_axis, to_world.z_axis];
            let stretch =
                DMat3::from_cols(x.truncate().abs(), y.truncate().abs(), z.truncate().abs());
            let enter = |node: usize| {
                let (lo, hi) = (nodes[node].lo.as_dvec3(), nodes[node].hi.as_dvec3());
                let centre = to_world.transform_point3((lo + hi) / 2.0);
                Some((ray.enters(centre, stretch * ((hi - lo) / 2.0))?, node))
            };

            if !nodes.is_empty() {
                stack.extend(enter(0));
            }
            while let Some((distance, node)) = stack.pop() {
                if distance > reach {
                    continue;
                }
                match &nodes[node].inside {
                    &Inside::Nodes(first) => {
                        let [a, b] = [enter(first), enter(first + 1)];
                        // The nearer one goes on top.
                        let swap = matches!((a, b), (Some(a), Some(b)) if a.0 < b.0);
                        let [far, near] = if swap { [b, a] } else { [a, b] };
                        stack.extend(far);
                        stack.extend(near);
                    }
                    Inside::Tris(range) => {
                        for &tri in &tris[range.clone()] {
                            let corners = m.tris[tri as usize].v.map(|v| {
                                to_world.transform_point3(m.positions[v as usize].as_dvec3())
                            });
                            let Some((distance, bary, clockwise)) = ray.hits(corners) else {
                                continue;
                            };
                            if distance <= reach {
                                reach = on_hit(Found {
                                    distance,
                                    bary,
                                    behind: clockwise != mirrored,
                                    place,
                                    tri,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Tree {
    fn build(m: &Model, surfaces: Range<u32>) -> Tree {
        let corners = |tri: u32| m.tris[tri as usize].v.map(|v| m.positions[v as usize]);
        let centre = |tri: u32| corners(tri).map(|p| p / 3.0).iter().sum::<Vec3>();
        let bounds = |points: &mut dyn Iterator<Item = Vec3>| {
            points.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p), hi.max(p))
            })
        };

        let mut tris: Vec<u32> = (0..m.tris.len() as u32)
            .filter(|&t| {
                let t = &m.tris[t as usize];
                !t.degenerate && surfaces.contains(&t.surface)
            })
            .collect();
        let mut nodes = Vec::new();
        let node = |tris: &[u32], range: Range<usize>| {
            let (lo, hi) = bounds(&mut tris[range.clone()].iter().flat_map(|&t| corners(t)));
            Node {
                lo,
                hi,
                inside: Inside::Tris(range),
            }
        };
        if !tris.is_empty() {
            nodes.push(node(&tris, 0..tris.len()));
        }
        // New nodes go on the end, and are split when it is their turn.
        let mut next = 0;
        while let Some(Node { inside, .. }) = nodes.get(next) {
            if let Inside::Tris(range) = inside.clone()
                && range.len() > LEAF
            {
                let (lo, hi) = bounds(&mut tris[range.clone()].iter().map(|&t| centre(t)));
                let axis = (hi - lo).max_position();
                let half = range.len() / 2;
                tris[range.clone()].select_nth_unstable_by(half, |&a, &b| {
                    let order = centre(a)[axis].total_cmp(&centre(b)[axis]);
                    order.then(a.cmp(&b))
                });
                nodes[next].inside = Inside::Nodes(nodes.len());
                let middle = range.start + half;
                nodes.push(node(&tris, range.start..middle));
                nodes.push(node(&tris, middle..range.end));
            }
            next += 1;
        }
        Tree { nodes, tris }
    }
}

impl Ray {
    /// How far along it enters a box, which is 0 from inside.
    fn enters(&self, centre: DVec3, half: DVec3) -> Option<f64> {
        let size = [centre, half, self.origin].map(|v| v.abs().max_element());
        let half = half + BOX_MARGIN * size.iter().sum::<f64>();
        let (lo, hi) = (centre - half - self.origin, centre + half - self.origin);
        let (mut near, mut far) = (0.0f64, f64::INFINITY);
        for axis in 0..3 {
            if self.dir[axis] == 0.0 {
                if lo[axis] > 0.0 || hi[axis] < 0.0 {
                    return None;
                }
                continue;
            }
            let (a, b) = (lo[axis] / self.dir[axis], hi[axis] / self.dir[axis]);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near <= far).then_some(near)
    }

    /// The distance to a triangle, the weights of its corners there, and
    /// whether they run clockwise seen along the ray.
    fn hits(&self, corners: [DVec3; 3]) -> Option<(f64, DVec3, bool)> {
        let [a, b, c] = corners.map(|p| p - self.origin);
        // Which side of each edge the ray passes. Triangles that share an edge
        // get exactly opposite numbers for it, so nothing slips between them.
        let sides = DVec3::new(
            self.dir.dot(b.cross(c)),
            self.dir.dot(c.cross(a)),
            self.dir.dot(a.cross(b)),
        );
        let total = sides.element_sum();
        let inside = sides.cmpge(DVec3::ZERO).all() || sides.cmple(DVec3::ZERO).all();
        if !inside || total == 0.0 {
            return None;
        }
        let bary = sides / total;
        let point = a * bary.x + b * bary.y + c * bary.z;
        let distance = point.dot(self.dir);
        // Seen edge-on, all three are only rounding, and the point can be
        // anywhere on the triangle.
        let miss = (point - self.dir * distance).length();
        (distance >= 0.0 && distance.is_finite() && miss <= MAX_MISS * point.length()).then_some((
            distance,
            bary,
            total > 0.0,
        ))
    }
}
