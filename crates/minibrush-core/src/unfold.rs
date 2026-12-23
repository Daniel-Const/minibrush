//! Cuts a model into flat pieces that don't overlap.
//!
//! Every triangle starts as a piece of its own, laid flat at its true size.
//! Edges are then visited, flat ones first, then long and gentle ones before
//! short and sharp ones. The two pieces at each are moved together and joined
//! if they fit. Pieces are only ever turned and moved, so sizes stay true and
//! nothing is mirrored.
//!
//! All pixels of a piece lie in the same rows. So two pieces that need rows in
//! different directions are better off apart, see [`grain`].

use std::mem;

use glam::{DVec2, DVec3, Vec2};

use crate::Model;

/// Two sides of an edge this close lie on each other, as a share of the
/// smallest height of the triangles there. Joining them moves corners by that
/// much, after overlaps were looked for and also in smaller triangles nearby,
/// so it has to be tiny.
const SAME_PLACE: f64 = 1e-5;
/// Triangles may share this much of the smaller one's area. It has to cover
/// the noise in a flat surface, and no more than that.
const MAX_OVERLAP: f64 = 5e-5;
/// Corners of an outline closer than this share of its size are one.
const SAME_CORNER: f64 = 1e-9;
/// How much of the smallest rectangle around it a piece must fill. A hair
/// under half, because single triangles and an unfolded cube fill exactly half.
const MIN_FILL: f64 = 0.5 - 1e-6;
/// Folds up to this many degrees count as flat. They are joined first, however
/// ragged the piece gets.
const FLAT: u32 = 1;
/// Over folds up to this many degrees, two sides look like one surface. Rows
/// that carry on across it matter more there than those along its edges.
const SMOOTH: u32 = 40;
/// How strongly two grains must disagree to keep pieces apart. That goes from
/// 0, where they are 22.5 degrees apart or have no clear direction, to 4. It is
/// more than 0 so that noise hardly ever decides.
const CROSSED: f64 = 0.1;
/// Triangles with a height below this share of their longest side face
/// anywhere, for rounding. The folds beside them mean nothing.
const HAIRLINE: f64 = 1e-4;

/// Which edges the surface is cut along.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seams {
    /// One for each of [`Model::edges`].
    pub cut: Vec<bool>,
}

/// A flat piece of the surface, at its true size.
///
/// It is seen from the front: with x to the right and y up, triangles are
/// counter-clockwise, as they are on the model. The lowest x and y are zero.
/// Which way it is turned means nothing.
///
/// Slivers are the exception. A triangle thinner than about a millionth of the
/// model is lost in the rounding of `points`, and may come out flat or
/// mirrored. It covers no area worth painting, but don't rely on its direction.
#[derive(Clone, Debug)]
pub struct Island {
    /// Indices into [`Model::tris`], ascending. Never degenerate ones.
    pub tris: Vec<u32>,
    /// For each of `tris`, where its three corners are, as indices into
    /// `points`. They are in the triangle's own order, so `corners[i][k]` is
    /// where the vertex `v[k]` of triangle `tris[i]` went.
    pub corners: Vec<[u32; 3]>,
    /// In model units. This is not one point for each vertex. Triangles around
    /// a vertex share a point if you can get from one to the other around it
    /// without crossing a seam. So a vertex on a seam can have several points
    /// in one island, sometimes at the same place.
    pub points: Vec<Vec2>,
}

/// Chooses seams and unfolds along them, into few pieces with compact shapes.
///
/// The seams mean the same as those of [`unfold`]. Unfolding along them nearly
/// always gives the same islands again, but on uneven ground it can add a seam
/// or two. The islands are in the order of their first triangles.
pub fn auto_unfold(m: &Model) -> (Seams, Vec<Island>) {
    Unfolding::new(m, &[], true).finish()
}

/// Unfolds along the given seams.
///
/// What is cut stays cut, even where the two sides end up against each other.
/// More is cut where the surface can't lie flat otherwise, and at every edge
/// that isn't between exactly two sound triangles with matching winding.
/// Edges that `seams` is too short for are not cut, and extra ones are ignored.
pub fn unfold(m: &Model, seams: &Seams) -> (Seams, Vec<Island>) {
    Unfolding::new(m, &seams.cut, false).finish()
}

type Triangle = [DVec2; 3];

/// A turn, then a shift.
#[derive(Clone, Copy)]
struct Motion {
    turn: DVec2,
    shift: DVec2,
}

impl Motion {
    /// Takes the line `from` onto `to`. They are equally long.
    fn between(from: [DVec2; 2], to: [DVec2; 2]) -> Motion {
        let (f, t) = (from[1] - from[0], to[1] - to[0]);
        let turn = DVec2::new(f.x, -f.y).rotate(t).normalize();
        let middle = |[a, b]: [DVec2; 2]| (a + b) / 2.0;
        Motion {
            turn,
            shift: middle(to) - turn.rotate(middle(from)),
        }
    }

    fn apply(self, p: DVec2) -> DVec2 {
        self.turn.rotate(p) + self.shift
    }
}

/// Triangles that have been joined so far.
#[derive(Default)]
struct Piece {
    tris: Vec<u32>,
    area: f64,
    /// The convex outline, counter-clockwise.
    hull: Vec<DVec2>,
    /// The sum of the [`grain`] of its triangles.
    grain: DVec2,
}

/// An edge that could be joined.
struct Hinge {
    edge: usize,
    /// The triangles on both sides, with the corner of each where the edge
    /// starts, seen from the first.
    sides: [(u32, usize); 2],
    inside_face: bool,
    /// In whole degrees.
    fold: u32,
}

struct Unfolding<'a> {
    m: &'a Model,
    hinges: Vec<Hinge>,
    /// Where each triangle's corners are, in the frame of its piece.
    flat: Vec<Triangle>,
    /// The piece of each triangle. Means nothing for degenerate ones.
    piece: Vec<u32>,
    /// Empty once joined to another.
    pieces: Vec<Piece>,
}

impl<'a> Unfolding<'a> {
    fn new(m: &'a Model, cut: &[bool], compact: bool) -> Self {
        let mut flat = vec![Triangle::default(); m.tris.len()];
        let mut pieces = Vec::new();
        for (i, t) in m.tris.iter().enumerate() {
            let mut piece = Piece::default();
            if !t.degenerate {
                flat[i] = lay_flat(m, i);
                piece = Piece {
                    tris: vec![i as u32],
                    area: area(flat[i]),
                    hull: flat[i].to_vec(),
                    grain: grain(m, i, flat[i]),
                };
            }
            pieces.push(piece);
        }
        let mut unfolding = Unfolding {
            m,
            hinges: hinges(m, cut),
            flat,
            piece: (0..m.tris.len() as u32).collect(),
            pieces,
        };
        for h in 0..unfolding.hinges.len() {
            unfolding.join(h, compact);
        }
        unfolding
    }

    /// Joins the pieces at a hinge if they fit together. With `compact`, they
    /// must also make a good shape.
    fn join(&mut self, hinge: usize, compact: bool) {
        let Hinge { sides, fold, .. } = self.hinges[hinge];
        let mut ends = [self.side(sides[0]), self.side(sides[1])];
        ends[1].reverse();
        let [mut still, mut moved] = sides.map(|(t, _)| self.piece[t as usize] as usize);
        if still == moved {
            return;
        }
        // Moving the smaller one keeps this quick, and rounding errors tiny.
        if self.pieces[still].tris.len() < self.pieces[moved].tris.len() {
            (still, moved) = (moved, still);
            ends.reverse();
        }
        let motion = Motion::between(ends[1], ends[0]);
        let [a, b] = [&self.pieces[still], &self.pieces[moved]];
        let moved_hull: Vec<DVec2> = b.hull.iter().map(|&p| motion.apply(p)).collect();
        let area = a.area + b.area;
        let b_grain = turned_by_four(b.grain, motion.turn);
        let has_fold = |(t, _): (u32, usize)| !is_hairline(self.flat[t as usize]);
        let crossed = a.grain.dot(b_grain) < -CROSSED * a.area * b.area;
        if compact && crossed && fold > SMOOTH && sides.into_iter().all(has_fold) {
            return;
        }
        let grain = a.grain + b_grain;
        let hull = hull(a.hull.iter().chain(&moved_hull).copied().collect());
        if compact && fold > FLAT && area < MIN_FILL * smallest_rectangle(&hull) {
            return;
        }
        if self.overlap(a, b, &moved_hull, motion) {
            return;
        }

        let gone = mem::take(&mut self.pieces[moved]);
        for &t in &gone.tris {
            let t = t as usize;
            self.flat[t] = self.flat[t].map(|p| motion.apply(p));
            self.piece[t] = still as u32;
        }
        let whole = &mut self.pieces[still];
        whole.tris.extend(gone.tris);
        whole.area = area;
        whole.hull = hull;
        whole.grain = grain;
    }

    /// Where the edge that starts at corner `k` of a triangle is.
    fn side(&self, (t, k): (u32, usize)) -> [DVec2; 2] {
        let flat = self.flat[t as usize];
        [flat[k], flat[(k + 1) % 3]]
    }

    /// The triangles of a piece that are within reach once placed, with the
    /// boxes around them, from left to right.
    fn near(
        &self,
        piece: &Piece,
        reach: Box2,
        place: impl Fn(DVec2) -> DVec2,
    ) -> Vec<(Box2, Triangle)> {
        let mut near = Vec::new();
        for &t in &piece.tris {
            let flat = self.flat[t as usize].map(&place);
            let bounds = Box2::around(&flat);
            if bounds.meets(&reach) {
                near.push((bounds, flat));
            }
        }
        near.sort_by(|s, t| s.0.lo.x.total_cmp(&t.0.lo.x));
        near
    }

    /// Whether any triangles of `a` and the moved `b` lie over each other.
    fn overlap(&self, a: &Piece, b: &Piece, moved_hull: &[DVec2], motion: Motion) -> bool {
        let a_near = self.near(a, Box2::around(moved_hull), |p| p);
        let b_near = self.near(b, Box2::around(&a.hull), |p| motion.apply(p));

        let hits = |(bounds, s): &(Box2, Triangle), others: &[(Box2, Triangle)]| {
            others
                .iter()
                .take_while(|(other, _)| other.lo.x < bounds.hi.x)
                .filter(|(other, _)| other.meets(bounds))
                .any(|(_, t)| shared_area(*s, *t) > MAX_OVERLAP * area(*s).min(area(*t)))
        };
        // From left to right through both, each meets only those of the other
        // piece that start after it does and before it ends.
        let (mut a_rest, mut b_rest) = (&a_near[..], &b_near[..]);
        while let ([s, a_after @ ..], [t, b_after @ ..]) = (a_rest, b_rest) {
            if s.0.lo.x <= t.0.lo.x {
                if hits(s, b_rest) {
                    return true;
                }
                a_rest = a_after;
            } else {
                if hits(t, a_rest) {
                    return true;
                }
                b_rest = b_after;
            }
        }
        false
    }

    /// Whether the two sides of a hinge lie on each other.
    fn closed(&self, hinge: &Hinge) -> bool {
        let [s, t] = hinge.sides;
        if self.piece[s.0 as usize] != self.piece[t.0 as usize] {
            return false;
        }
        let ([a, b], [d, c]) = (self.side(s), self.side(t));
        let height = height(self.flat[s.0 as usize]).min(height(self.flat[t.0 as usize]));
        a.distance(c).max(b.distance(d)) <= SAME_PLACE * height
    }

    fn finish(self) -> (Seams, Vec<Island>) {
        let mut cut = vec![true; self.m.edges.len()];
        // Corners of triangles that are one point, linked to the lowest.
        let mut corners = Links::new(self.m.tris.len() * 3);
        for hinge in self.hinges.iter().filter(|h| self.closed(h)) {
            cut[hinge.edge] = false;
            let [(s, j), (t, k)] = hinge.sides.map(|(t, k)| (t as usize, k));
            corners.link(s * 3 + j, t * 3 + (k + 1) % 3);
            corners.link(s * 3 + (j + 1) % 3, t * 3 + k);
        }

        let mut pieces = self.pieces;
        pieces.retain(|p| !p.tris.is_empty());
        for piece in &mut pieces {
            piece.tris.sort_unstable();
        }
        pieces.sort_unstable_by_key(|p| p.tris[0]);
        let mut point = vec![u32::MAX; self.m.tris.len() * 3];
        let islands = pieces
            .into_iter()
            .map(|piece| {
                let lowest = Box2::around(&piece.hull).lo;
                let mut points = Vec::new();
                let place = |t: &u32| {
                    [0, 1, 2].map(|k| {
                        let first = corners.first(*t as usize * 3 + k);
                        if point[first] == u32::MAX {
                            point[first] = points.len() as u32;
                            let p = self.flat[first / 3][first % 3] - lowest;
                            points.push(p.max(DVec2::ZERO).as_vec2());
                        }
                        point[first]
                    })
                };
                Island {
                    corners: piece.tris.iter().map(place).collect(),
                    tris: piece.tris,
                    points,
                }
            })
            .collect();
        (Seams { cut }, islands)
    }
}

/// The edges that may be joined, best first: those inside faces, then flat
/// ones, then the rest, long before short and gentle before sharp.
///
/// Going by the fold alone would join the narrow ends of a tank before its long
/// sides, which then can't lie side by side.
fn hinges(m: &Model, cut: &[bool]) -> Vec<Hinge> {
    let length = |v: [u32; 2]| {
        let [a, b] = v.map(|v| m.positions[v as usize].as_dvec3());
        a.distance(b)
    };
    let mut hinges: Vec<(Hinge, u64)> = m
        .edges
        .iter()
        .enumerate()
        .filter(|(i, _)| !cut.get(*i).copied().unwrap_or(false))
        .filter_map(|(i, edge)| {
            let [s, t] = edge.tris[..] else { return None };
            let start = |t: u32| {
                m.tri_edges[t as usize]
                    .iter()
                    .position(|&e| e as usize == i)
            };
            let sides = [(s, start(s)?), (t, start(t)?)];
            // Matching winding means that each starts at a different end.
            let [a, b] = sides.map(|(t, k)| m.tris[t as usize].v[k]);
            if a == b {
                return None;
            }
            let hinge = Hinge {
                edge: i,
                sides,
                inside_face: edge.inside_face,
                fold: degrees(edge.angle),
            };
            // From 2 when flat to 0 when folded right over, where only noise
            // would be left without a limit.
            let [s, t] = [s, t].map(|t| m.tris[t as usize].normal.as_dvec3());
            let flatness = (1.0 + s.dot(t)).max(1e-3);
            Some((hinge, rounded(length(edge.v) * flatness * flatness)))
        })
        .collect();
    hinges.sort_by_key(|(h, worth)| (!h.inside_face, h.fold > FLAT, u64::MAX - worth, h.edge));
    hinges.into_iter().map(|(h, _)| h).collect()
}

/// A whole number that grows with `x`, which is positive, and is the same for
/// numbers within about a thousandth of each other. So noise doesn't decide
/// between equals, and small parts are told apart as well as big ones.
fn rounded(x: f64) -> u64 {
    // The bits of a positive number are in order. This keeps the top ten of
    // the fraction, rounded to the nearest.
    const DROPPED: u32 = f64::MANTISSA_DIGITS - 1 - 10;
    (x.to_bits() + (1 << (DROPPED - 1))) >> DROPPED
}

/// A triangle at its true size, counter-clockwise, with corner 0 at zero.
fn lay_flat(m: &Model, t: usize) -> Triangle {
    let [a, b, c] = m.tris[t].v.map(|v| m.positions[v as usize].as_dvec3());
    let (side, other) = (b - a, c - a);
    let length = side.length();
    [
        DVec2::ZERO,
        DVec2::new(length, 0.0),
        DVec2::new(side.dot(other), side.cross(other).length()) / length,
    ]
}

/// The direction along a triangle that is level when Y is up, given where the
/// triangle is laid flat. As long as the triangle is steep: 1 on a wall, and 0
/// on a floor, where every direction is level.
pub(crate) fn level(m: &Model, t: usize, flat: Triangle) -> DVec2 {
    let normal = m.tris[t].normal.as_dvec3();
    let [a, b] = [0, 1].map(|k| m.positions[m.tris[t].v[k] as usize].as_dvec3());
    let along = (b - a).normalize_or_zero();
    let way = DVec3::Y.cross(normal);
    let way = DVec2::new(way.dot(along), way.dot(normal.cross(along)));
    (flat[1] - flat[0]).normalize_or_zero().rotate(way)
}

/// Which way the pixel rows on a triangle should run, times its area.
///
/// Rows look best along edges, and level where the edges don't agree. On an
/// octagon, half of the edges want rows that are 45 degrees off the others.
///
/// Rows and columns are the same here, so directions a quarter turn apart have
/// to be one. That is what taking four times the angle does. Then those that
/// agree add up, and those that are 45 degrees apart cancel out. So the grain
/// of a piece is the sum of those of its triangles, and is short where they
/// want different things.
fn grain(m: &Model, t: usize, flat: Triangle) -> DVec2 {
    let (mut sum, mut length) = (DVec2::ZERO, 0.0);
    for k in 0..3 {
        let edge = &m.edges[m.tri_edges[t][k] as usize];
        // Nobody sees the lines within a flat surface.
        if edge.inside_face || edge.tris.len() == 2 && degrees(edge.angle) <= FLAT {
            continue;
        }
        let side = flat[(k + 1) % 3] - flat[k];
        sum += times_four(side) * side.length();
        length += side.length();
    }
    let edges = if length > 0.0 { sum / length } else { sum };
    let level = level(m, t, flat);
    area(flat) * (edges + times_four(level) * level.length())
}

/// The direction at four times the angle, with a length of one.
fn times_four(way: DVec2) -> DVec2 {
    let way = way.normalize_or_zero();
    let twice = way.rotate(way);
    twice.rotate(twice)
}

/// A grain, after what it belongs to was turned.
fn turned_by_four(grain: DVec2, turn: DVec2) -> DVec2 {
    times_four(turn).rotate(grain)
}

fn degrees(angle: f32) -> u32 {
    angle.to_degrees().round() as u32
}

/// Positive when counter-clockwise.
pub(crate) fn area([a, b, c]: Triangle) -> f64 {
    (b - a).perp_dot(c - a) / 2.0
}

/// The smallest of the three heights.
pub(crate) fn height(t: Triangle) -> f64 {
    2.0 * area(t) / longest_side(t)
}

pub(crate) fn longest_side([a, b, c]: Triangle) -> f64 {
    a.distance(b).max(b.distance(c)).max(c.distance(a))
}

fn is_hairline(t: Triangle) -> bool {
    height(t) < HAIRLINE * longest_side(t)
}

/// The area that two counter-clockwise triangles have in common.
pub(crate) fn shared_area(s: Triangle, t: Triangle) -> f64 {
    // What is left of `s`, close to zero to lose no precision. Each side of
    // `t` cuts off a part and adds at most one corner.
    let mut shape = [DVec2::ZERO; 6];
    let mut count = 3;
    for (to, p) in shape.iter_mut().zip(s) {
        *to = p - t[0];
    }
    let t = t.map(|p| p - t[0]);
    for k in 0..3 {
        let (a, side) = (t[k], t[(k + 1) % 3] - t[k]);
        let (before, corners) = (shape, count);
        count = 0;
        for i in 0..corners {
            let (p, q) = (before[i], before[(i + 1) % corners]);
            let (dp, dq) = (side.perp_dot(p - a), side.perp_dot(q - a));
            let crossing = (dp > 0.0) != (dq > 0.0);
            let kept = [
                (dp > 0.0).then_some(p),
                crossing.then(|| p + (q - p) * (dp / (dp - dq))),
            ];
            for p in kept.into_iter().flatten() {
                // Rounding could bend the shape and cross it once too often.
                if count < shape.len() {
                    shape[count] = p;
                    count += 1;
                }
            }
        }
        if count < 3 {
            return 0.0;
        }
    }
    (2..count)
        .map(|i| area([shape[0], shape[i - 1], shape[i]]))
        .sum()
}

/// The convex outline, counter-clockwise, with no two corners at one place.
fn hull(mut points: Vec<DVec2>) -> Vec<DVec2> {
    // Adding zero turns -0 into 0. They are one place, but would sort apart.
    let order = |p: &DVec2| (p.x + 0.0, p.y + 0.0);
    points.sort_by(|a, b| {
        let (a, b) = (order(a), order(b));
        a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
    });
    let mut hull: Vec<DVec2> = Vec::new();
    // The lower half from left to right, then the upper half back.
    for upper in [false, true] {
        let start = hull.len();
        for i in 0..points.len() {
            let p = points[if upper { points.len() - 1 - i } else { i }];
            while hull.len() >= start + 2 {
                let [a, b] = [hull[hull.len() - 2], hull[hull.len() - 1]];
                if (b - a).perp_dot(p - b) > 0.0 {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        // The other half starts with this one.
        hull.pop();
    }
    // Joined pieces share corners, but for rounding. The line between two such
    // copies points anywhere, which would mislead the search for a rectangle.
    let bounds = Box2::around(&hull);
    let same = SAME_CORNER * (bounds.hi - bounds.lo).max_element();
    hull.dedup_by(|b, a| a.distance(*b) <= same);
    while hull.len() > 1 && hull[0].distance(hull[hull.len() - 1]) <= same {
        hull.pop();
    }
    hull
}

/// The area of the smallest rectangle around a convex outline. One of its
/// sides always lies along a side of the outline.
fn smallest_rectangle(hull: &[DVec2]) -> f64 {
    let n = hull.len();
    let mut smallest = f64::INFINITY;
    // The furthest corners ahead, across and behind. They only ever go
    // around the outline in the same direction as the side does.
    let mut far = [0; 3];
    for i in 0..n {
        let Some(along) = (hull[(i + 1) % n] - hull[i]).try_normalize() else {
            continue;
        };
        let ways = [along, along.perp(), -along];
        let mut reach = [0.0; 3];
        for k in 0..3 {
            // Each search starts no earlier than where the last one ended.
            far[k] = far[k].max(if k == 0 { i } else { far[k - 1] });
            let ahead = |j: usize| (hull[j % n] - hull[i]).dot(ways[k]);
            while far[k] < i + n && ahead(far[k] + 1) >= ahead(far[k]) {
                far[k] += 1;
            }
            reach[k] = ahead(far[k]);
        }
        smallest = smallest.min((reach[0] + reach[2]) * reach[1]);
    }
    smallest
}

#[derive(Clone, Copy)]
pub(crate) struct Box2 {
    pub(crate) lo: DVec2,
    pub(crate) hi: DVec2,
}

impl Box2 {
    pub(crate) fn around(points: &[DVec2]) -> Box2 {
        let nothing = Box2 {
            lo: DVec2::INFINITY,
            hi: DVec2::NEG_INFINITY,
        };
        points.iter().fold(nothing, |b, &p| Box2 {
            lo: b.lo.min(p),
            hi: b.hi.max(p),
        })
    }

    pub(crate) fn meets(&self, other: &Box2) -> bool {
        self.lo.cmplt(other.hi).all() && other.lo.cmplt(self.hi).all()
    }
}

/// Things linked into groups. Each group is known by its lowest member.
pub(crate) struct Links(Vec<usize>);

impl Links {
    pub(crate) fn new(count: usize) -> Links {
        Links((0..count).collect())
    }

    pub(crate) fn first(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }

    pub(crate) fn link(&mut self, i: usize, j: usize) {
        let (i, j) = (self.first(i), self.first(j));
        self.0[i.max(j)] = i.min(j);
    }
}
