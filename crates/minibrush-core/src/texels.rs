//! Which triangle owns which pixel, and which pixels are next to each other on
//! the model.
//!
//! The map says nothing about what is close: far apart places can be side by
//! side there, and the two sides of a seam far apart. So everything here
//! follows the surface. Two pixels are neighbours if you can step from one to
//! the other on the model, within a triangle or over one of its edges.
//!
//! Neighbours share a side, never just a corner, so there are four on a flat
//! surface. A fill then stops at a diagonal line that is one pixel wide, and
//! still gets everywhere. A brush reaches a diagonal pixel in two steps.

use std::cmp::Ordering;
use std::mem;
use std::ops::{Range, RangeInclusive};

use glam::{DVec2, DVec3, UVec2, Vec2, Vec3};

use crate::unfold::{Box2, Links, area, height};
use crate::{Layout, Model, Seams, Tri};

/// No triangle, or no pixel.
pub const NONE: u32 = u32::MAX;

/// Corners this close to the side of a pixel, in pixels, count as being on it.
const ON_SIDE: f32 = 1e-3;
/// How far off a spot can be, in pixels, after rounding.
const ROUNDING: f64 = 1e-4;
/// Centres this close to the side of a triangle are on it. Many are right on
/// the diagonal of a quad, where rounding shouldn't decide.
const ON_EDGE: f64 = 1e-4;
/// Triangles may lie over each other by this much and not share pixels.
const HAIR: f64 = 1.0 / 32.0;
/// Pixels on both sides of a seam that share less than this, in pixels, look
/// as if only their corners touch.
const CORNER: f64 = 1.0 / 8.0;
/// Each surface that touches others along an edge can be linked with this many
/// of them. There are only more where the model is broken.
const MOST_AT_EDGE: usize = 8;
/// Edges this close are at the same place, as a share of the model's size.
const SAME_PLACE: f64 = 1e-5;

/// The pixels a triangle shows: a rectangle around them.
///
/// Drawing and clicking both choose pixels by this, so they always agree.
/// `model.wgsl` does the same as [`PixelArea::pixel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelArea {
    pub first: UVec2,
    /// The last pixel, not the one after it.
    pub last: UVec2,
}

impl PixelArea {
    /// `uv` is in pixels. What is outside the texture shows the pixels at its
    /// edge.
    pub fn new(uv: [Vec2; 3], size: UVec2) -> PixelArea {
        let end = size.as_vec2() - 1.0;
        let lo = uv[0].min(uv[1]).min(uv[2]) + ON_SIDE;
        let hi = uv[0].max(uv[1]).max(uv[2]) - ON_SIDE;
        let first = lo.floor().min(end).max(Vec2::ZERO);
        let last = (hi.ceil() - 1.0).min(end).max(first);
        PixelArea {
            first: first.as_uvec2(),
            last: last.as_uvec2(),
        }
    }

    /// The pixel that shows at a point of the triangle. On its very edge,
    /// rounding could otherwise end up next door.
    pub fn pixel(&self, uv: DVec2) -> UVec2 {
        let (first, last) = (self.first.as_dvec2(), self.last.as_dvec2());
        uv.floor().min(last).max(first).as_uvec2()
    }
}

/// What each pixel shows. A pixel's index is `y * width + x`.
#[derive(Clone, Debug, PartialEq)]
pub struct Texels {
    pub size: UVec2,
    /// The triangle that owns each pixel, or [`NONE`] if it shows nowhere. That
    /// is the one at its centre, or else the one that covers most of it. Others
    /// can show parts of it too.
    pub tri: Vec<u32>,
    /// The weights of the corners of `tri` at the spot closest to the pixel's
    /// centre that still shows this pixel. Zero if nobody owns it.
    pub bary: Vec<[f32; 3]>,
    /// Whether faces lie over the same pixel centre, so that some pixels show in
    /// several places. Overlaps too small to see don't count, and neither do
    /// faces too small to have a pixel's centre, or the two triangles of one
    /// quad on the same pixels.
    pub shared: bool,
    /// The neighbours of all pixels, one pixel after the other.
    neighbours: Vec<u32>,
    /// Where those of each pixel start, and the end.
    starts: Vec<u32>,
}

impl Texels {
    /// Works for any layout, also one that came with the model.
    ///
    /// If two far apart places show the same pixel, it belongs to one of them,
    /// and has no neighbours around the other.
    ///
    /// Every pixel of a part can be reached from every other, except in two
    /// cases. Surfaces that only meet back to back are kept apart, so the inside
    /// of a closed box whose walls have two sides can't be reached from outside.
    /// And triangles without any area may be all that holds a part together.
    pub fn build(m: &Model, seams: &Seams, l: &Layout) -> Texels {
        if l.size.min_element() == 0 {
            return Texels {
                size: l.size,
                tri: vec![],
                bary: vec![],
                shared: false,
                neighbours: vec![],
                starts: vec![0],
            };
        }
        let map = Map::new(m, l);
        let (tri, shared) = map.owners(m);
        let mut bary = vec![[0.0; 3]; tri.len()];
        for (px, &t) in tri.iter().enumerate() {
            if t != NONE {
                bary[px] = map.placed(t).spot(map.at(px as u32));
            }
        }

        let mut steps = Steps::default();
        for (e, edge) in m.edges.iter().enumerate() {
            if let [a, b] = edge.tris[..] {
                let on_map = !seams.cut.get(e).copied().unwrap_or(true);
                let kind = if on_map { Kind::OnMap } else { Kind::Seam };
                let sides = [a, b].map(|t| map.side(m, t, edge.v));
                map.step_along(sides, kind, &mut steps);
            }
        }
        for sides in across_flat_triangles(m, &map) {
            map.step_along(sides, Kind::Seam, &mut steps);
        }
        for sides in touching(m, &map) {
            map.step_along(sides, Kind::Spare, &mut steps);
        }

        let showing = Showing::new(&tri, steps.inside, m.tris.len());
        let hidden = hidden_steps(m, seams, &tri, &showing, &steps.over);
        let links = links(&map, &showing, steps.over, hidden);
        let (starts, neighbours) = by_pixel(&links, tri.len());
        Texels {
            size: l.size,
            tri,
            bary,
            shared,
            neighbours,
            starts,
        }
    }

    /// The pixel that is drawn at a spot on a triangle. [`NONE`] if nobody owns
    /// it, which is only so for triangles that can't be seen.
    pub fn at(&self, l: &Layout, hit_tri: u32, bary: [f32; 3]) -> u32 {
        let uv = l.uv[hit_tri as usize];
        let [a, b, c] = uv.map(|p| p.as_dvec2());
        let spot = a + (b - a) * bary[1] as f64 + (c - a) * bary[2] as f64;
        let pixel = PixelArea::new(uv, self.size).pixel(spot);
        let px = pixel.y * self.size.x + pixel.x;
        match self.tri.get(px as usize) {
            Some(&owner) if owner != NONE => px,
            _ => NONE,
        }
    }

    /// The pixels that share a side with this one on the model, also across
    /// seams, in ascending order. It goes both ways.
    pub fn neighbours(&self, px: u32) -> &[u32] {
        let [from, to] = [px, px + 1].map(|px| self.starts[px as usize] as usize);
        &self.neighbours[from..to]
    }

    /// Where a pixel is on the model. It has to be one that is owned.
    pub fn position(&self, m: &Model, px: u32) -> Vec3 {
        let (t, bary) = (self.tri[px as usize], self.bary[px as usize]);
        let corners = m.tris[t as usize].v.map(|v| m.positions[v as usize]);
        corners[0] * bary[0] + corners[1] * bary[1] + corners[2] * bary[2]
    }
}

/// A triangle in the texture.
#[derive(Clone, Copy)]
struct Placed {
    uv: [DVec2; 3],
    area: PixelArea,
}

impl Placed {
    fn rows(&self) -> RangeInclusive<u32> {
        self.area.first.y..=self.area.last.y
    }

    /// From one side of a pixel to the other, along `axis`. The first and last
    /// ones also show everything beyond them, see [`PixelArea::pixel`].
    fn reach(&self, at: u32, axis: usize, margin: f64) -> [f64; 2] {
        let at_first = at == self.area.first[axis];
        let at_last = at == self.area.last[axis];
        [
            if at_first {
                f64::NEG_INFINITY
            } else {
                at as f64 - margin
            },
            if at_last {
                f64::INFINITY
            } else {
                at as f64 + 1.0 + margin
            },
        ]
    }

    /// The pixels in a row that show any of it.
    fn columns(&self, row: Shape) -> Range<u32> {
        if row.count == 0 {
            return 0..0;
        }
        let Box2 { lo, hi } = Box2::around(row.points());
        let (first, last) = (self.area.first.x, self.area.last.x);
        // Going from decimals to whole numbers stops at 0.
        let from = ((lo.x - ROUNDING) as u32).clamp(first, last);
        let to = ((hi.x + ROUNDING) as u32).clamp(first, last);
        from..to + 1
    }

    /// What there is of it in a row of pixels.
    fn row(&self, y: u32, margin: f64) -> Shape {
        let [lo, hi] = self.reach(y, 1, margin);
        Shape::from(self.uv)
            .above(DVec2::Y, lo)
            .above(-DVec2::Y, -hi)
    }

    /// What there is of a row in one of its pixels.
    fn cell(&self, row: Shape, x: u32, margin: f64) -> Shape {
        let [lo, hi] = self.reach(x, 0, margin);
        row.above(DVec2::X, lo).above(-DVec2::X, -hi)
    }

    /// The pixels in a row whose centres are inside, by at least `depth`.
    fn centres(&self, y: u32, depth: f64) -> Range<u32> {
        let mut lo = self.area.first.x as f64;
        let mut hi = self.area.last.x as f64;
        let way = area(self.uv).signum();
        for k in 0..3 {
            let a = self.uv[k];
            let inwards = (self.uv[(k + 1) % 3] - a).perp().normalize_or_zero() * way;
            // How far inside this side the centre of the first pixel is. It
            // grows by `inwards.x` with each pixel.
            let start = inwards.dot(DVec2::new(0.5, y as f64 + 0.5) - a) - depth;
            if inwards.x > 0.0 {
                lo = lo.max(-start / inwards.x);
            } else if inwards.x < 0.0 {
                hi = hi.min(-start / inwards.x);
            } else if start < 0.0 {
                return 0..0;
            }
        }
        let (from, to) = (lo.ceil(), hi.floor() + 1.0);
        if from < to {
            from as u32..to as u32
        } else {
            0..0
        }
    }

    /// Whether it is thick enough to have an inside.
    fn is_thick(&self) -> bool {
        height(self.uv).abs() > ON_SIDE as f64
    }

    /// The weights of the corners where it is closest to the centre of a
    /// pixel, without leaving that.
    fn spot(&self, pixel: UVec2) -> [f32; 3] {
        let centre = pixel.as_dvec2() + 0.5;
        let weights = self.weights(centre);
        if self.is_thick() && weights.iter().all(|&w| w >= 0.0) {
            return weights.map(|w| w as f32);
        }
        // Well inside the pixel, so that rounding can't move it out. Where only
        // a hair of the triangle shows, there is nothing that far in.
        for margin in [-ROUNDING, 0.0, ROUNDING] {
            let shape = self.cell(self.row(pixel.y, margin), pixel.x, margin);
            if let Some(spot) = shape.closest(centre) {
                // Rounding can take them a hair past the corners.
                let weights = self.weights(spot).map(|w| w.max(0.0));
                let sum: f64 = weights.iter().sum();
                return weights.map(|w| (w / sum) as f32);
            }
        }
        [1.0, 0.0, 0.0]
    }

    /// The weights of the corners at a point. Some are negative outside.
    fn weights(&self, p: DVec2) -> [f64; 3] {
        let [a, b, c] = self.uv;
        if self.is_thick() {
            let whole = area(self.uv);
            let [b, c] = [area([a, p, c]) / whole, area([a, b, p]) / whole];
            return [1.0 - b - c, b, c];
        }
        // As good as a line, along its longest side.
        let long = |k: &usize| self.uv[*k].distance_squared(self.uv[(k + 1) % 3]);
        let k = (0..3).fold(0, |best, k| if long(&k) > long(&best) { k } else { best });
        let next = (k + 1) % 3;
        let mut weights = [0.0; 3];
        weights[next] = along([self.uv[k], self.uv[next]], p);
        weights[k] = 1.0 - weights[next];
        weights
    }
}

/// How far along a line the closest point is, from 0 to 1.
fn along([from, to]: [DVec2; 2], p: DVec2) -> f64 {
    let way = to - from;
    let share = (p - from).dot(way) / way.length_squared();
    // A line without a length has only one point.
    if share.is_finite() {
        share.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// A convex shape. Cutting a triangle four times leaves at most seven corners.
#[derive(Clone, Copy)]
struct Shape {
    corners: [DVec2; 7],
    count: usize,
}

impl From<[DVec2; 3]> for Shape {
    fn from([a, b, c]: [DVec2; 3]) -> Shape {
        let mut corners = [DVec2::ZERO; 7];
        corners[..3].copy_from_slice(&[a, b, c]);
        Shape { corners, count: 3 }
    }
}

impl Shape {
    fn points(&self) -> &[DVec2] {
        &self.corners[..self.count]
    }

    /// The part that is at least `limit` along `way`. It can be flat, a line
    /// or a point, and still counts.
    fn above(&self, way: DVec2, limit: f64) -> Shape {
        let mut kept = Shape { count: 0, ..*self };
        for (i, &p) in self.points().iter().enumerate() {
            let q = self.corners[(i + 1) % self.count];
            let (dp, dq) = (p.dot(way) - limit, q.dot(way) - limit);
            let crossing = (dp >= 0.0) != (dq >= 0.0);
            let points = [
                (dp >= 0.0).then_some(p),
                crossing.then(|| p + (q - p) * (dp / (dp - dq))),
            ];
            for p in points.into_iter().flatten() {
                // Rounding could bend the shape and cross it once too often.
                if kept.count < kept.corners.len() {
                    kept.corners[kept.count] = p;
                    kept.count += 1;
                }
            }
        }
        kept
    }

    fn area(&self) -> f64 {
        let p = self.points();
        let parts = (2..self.count).map(|i| area([p[0], p[i - 1], p[i]]));
        parts.sum::<f64>().abs()
    }

    /// The point on its outline closest to one outside.
    fn closest(&self, to: DVec2) -> Option<DVec2> {
        let on_side = |i: usize| {
            let (a, b) = (self.corners[i], self.corners[(i + 1) % self.count]);
            a.lerp(b, along([a, b], to))
        };
        (0..self.count)
            .map(on_side)
            .min_by(|a, b| a.distance(to).total_cmp(&b.distance(to)))
    }
}

/// An edge as one of its triangles shows it, from one end to the other.
#[derive(Clone, Copy)]
struct Side {
    tri: u32,
    ends: [DVec2; 2],
}

/// What was found while stepping along edges.
#[derive(Default)]
struct Steps {
    /// Pixels in which one triangle carries on into another, with both of them,
    /// both ways round.
    inside: Vec<(u32, [u32; 2])>,
    over: Vec<Over>,
    /// Where to stop along an edge, kept only to not ask for memory each time.
    cuts: Vec<f64>,
}

/// A step over an edge from one pixel into another.
struct Over {
    px: [u32; 2],
    tris: [u32; 2],
    /// How much of a side they share, in pixels.
    length: f64,
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The surface carries on here on the map too.
    OnMap,
    Seam,
    /// Two surfaces only touch here. This only counts if there is no other way.
    Spare,
}

/// A layout, ready to be looked at pixel by pixel.
struct Map {
    size: UVec2,
    /// `None` for degenerate triangles.
    placed: Vec<Option<Placed>>,
}

impl Map {
    fn new(m: &Model, l: &Layout) -> Map {
        let place = |(t, &uv): (&Tri, &[Vec2; 3])| {
            (!t.degenerate).then(|| Placed {
                uv: uv.map(|p| p.as_dvec2()),
                area: PixelArea::new(uv, l.size),
            })
        };
        Map {
            size: l.size,
            placed: m.tris.iter().zip(&l.uv).map(place).collect(),
        }
    }

    /// Only for triangles that aren't degenerate.
    fn placed(&self, t: u32) -> &Placed {
        self.placed[t as usize].as_ref().expect("a sound triangle")
    }

    fn shown(&self) -> impl Iterator<Item = (u32, &Placed)> {
        let all = self.placed.iter().enumerate();
        all.filter_map(|(t, p)| Some((t as u32, p.as_ref()?)))
    }

    fn at(&self, px: u32) -> UVec2 {
        UVec2::new(px % self.size.x, px / self.size.x)
    }

    fn index(&self, x: u32, y: u32) -> usize {
        (y * self.size.x + x) as usize
    }

    fn row(&self, y: u32, columns: Range<u32>) -> Range<usize> {
        self.index(columns.start, y)..self.index(columns.end, y)
    }

    /// The triangle that owns each pixel, and whether faces share any.
    fn owners(&self, m: &Model) -> (Vec<u32>, bool) {
        let count = self.size.element_product() as usize;
        let mut owner = vec![NONE; count];
        // How much of the pixel that covers. All of it, if it has the centre.
        let mut covered = vec![-1.0; count];
        // The first face that is well over the centre.
        let mut over = vec![NONE; count];
        let mut shared = false;
        for (t, placed) in self.shown().filter(|(_, p)| p.is_thick()) {
            let face = m.tris[t as usize].face;
            for y in placed.rows() {
                for px in self.row(y, placed.centres(y, -ON_EDGE)) {
                    if owner[px] == NONE {
                        (owner[px], covered[px]) = (t, f64::INFINITY);
                    }
                }
                for over in &mut over[self.row(y, placed.centres(y, HAIR))] {
                    if *over == NONE {
                        *over = face;
                    }
                    shared |= *over != face;
                }
            }
        }
        // Then those with a centre outside of everything.
        for (t, placed) in self.shown() {
            for y in placed.rows() {
                let exact = placed.row(y, 0.0);
                for x in placed.columns(placed.row(y, ROUNDING)) {
                    let px = self.index(x, y);
                    if covered[px] == f64::INFINITY {
                        continue;
                    }
                    let area = placed.cell(exact, x, 0.0).area();
                    // Noise shouldn't decide between equals.
                    if area > covered[px] + 1e-6 {
                        (owner[px], covered[px]) = (t, area);
                    }
                }
            }
        }
        (owner, shared)
    }

    fn side(&self, m: &Model, tri: u32, edge: [u32; 2]) -> Side {
        let corners = m.tris[tri as usize].v;
        let ends = edge.map(|v| {
            let k = corners.iter().position(|&c| c == v);
            self.placed(tri).uv[k.expect("a corner of its own edge")]
        });
        Side { tri, ends }
    }

    /// Goes along an edge on both sides at once and notes which pixels meet.
    /// It stops once between any two lines of the grid, so it can't miss any.
    fn step_along(&self, sides: [Side; 2], kind: Kind, steps: &mut Steps) {
        let mut cuts = mem::take(&mut steps.cuts);
        cuts.clear();
        cuts.extend([0.0, 1.0]);
        for Side { ends: [a, b], .. } in sides {
            for axis in 0..2 {
                let (from, way) = (a[axis], b[axis] - a[axis]);
                let first = from.min(b[axis]).ceil().max(1.0) as u32;
                let last = from.max(b[axis]).floor().min(self.size[axis] as f64 - 1.0) as u32;
                let lines = (first..=last).map(|line| (line as f64 - from) / way);
                cuts.extend(lines.filter(|&s| s > 0.0 && s < 1.0));
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);

        let long = sides.map(|s| s.ends[0].distance(s.ends[1]));
        let long = (long[0] + long[1]) / 2.0;
        let tris = sides.map(|s| s.tri);
        let areas = tris.map(|t| self.placed(t).area);
        for s in cuts.windows(2).filter(|s| s[0] < s[1]) {
            let middle = (s[0] + s[1]) / 2.0;
            let [p, q] = [0, 1].map(|i| {
                let [a, b] = sides[i].ends;
                let pixel = areas[i].pixel(a.lerp(b, middle));
                self.index(pixel.x, pixel.y) as u32
            });
            let [t, u] = tris;
            if p == q && kind == Kind::Spare {
                continue;
            } else if p == q {
                steps.inside.extend([(p, [t, u]), (p, [u, t])]);
            } else {
                let (px, tris) = if p < q {
                    ([p, q], [t, u])
                } else {
                    ([q, p], [u, t])
                };
                steps.over.push(Over {
                    px,
                    tris,
                    length: (s[1] - s[0]) * long,
                    kind,
                });
            }
        }
        steps.cuts = cuts;
    }
}

/// Pairs of sides that lie on each other, with only degenerate triangles
/// between them. Exporters put those where one long edge meets several short
/// ones. Nobody can see them, so paint has to cross.
fn across_flat_triangles(m: &Model, map: &Map) -> Vec<[Side; 2]> {
    let mut groups = Links::new(m.edges.len());
    let mut flat = vec![false; m.edges.len()];
    for (tri, edges) in m.tris.iter().zip(&m.tri_edges) {
        if tri.degenerate {
            let [a, b, c] = edges.map(|e| e as usize);
            groups.link(a, b);
            groups.link(b, c);
            for e in [a, b, c] {
                flat[e] = true;
            }
        }
    }
    let mut beside = Vec::new();
    for (e, edge) in m.edges.iter().enumerate() {
        let place = edge.place as usize;
        if flat[place] && !edge.tris.is_empty() {
            beside.push((groups.first(place), e));
        }
    }
    beside.sort_unstable();

    let near = SAME_PLACE * m.bounds.0.as_dvec3().distance(m.bounds.1.as_dvec3());
    let line = |e: usize| m.edges[e].v.map(|v| m.positions[v as usize].as_dvec3());
    let mut pairs = Vec::new();
    for group in beside.chunk_by(|a, b| a.0 == b.0) {
        for (i, &(_, e)) in group.iter().enumerate() {
            for &(_, f) in &group[i + 1..] {
                if m.edges[e].place == m.edges[f].place {
                    continue;
                }
                let Some([on_e, on_f]) = overlap(line(e), line(f), near) else {
                    continue;
                };
                for &t in &m.edges[e].tris {
                    for &u in &m.edges[f].tris {
                        let part = |t, e: usize, on: [f64; 2]| {
                            let Side { tri, ends: [a, b] } = map.side(m, t, m.edges[e].v);
                            Side {
                                tri,
                                ends: on.map(|s| a.lerp(b, s)),
                            }
                        };
                        pairs.push([part(t, e, on_e), part(u, f, on_f)]);
                    }
                }
            }
        }
    }
    pairs
}

/// Surfaces that touch along an edge but don't go on into each other, like the
/// half of a floor behind a wall and the other half. Never the front and the
/// back of one sheet.
fn touching(m: &Model, map: &Map) -> Vec<[Side; 2]> {
    let mut busy: Vec<[u32; 2]> = Vec::new();
    for (e, edge) in m.edges.iter().enumerate() {
        if edge.place as usize != e {
            busy.extend([[edge.place; 2], [edge.place, e as u32]]);
        }
    }
    busy.sort_unstable();
    busy.dedup();

    let mut pairs = Vec::new();
    for group in busy.chunk_by(|a, b| a[0] == b[0]) {
        let v = m.edges[group[0][0] as usize].v;
        let on = |i: usize| &m.edges[group[i][1] as usize].tris;
        let back_to_back = |s: u32, t: u32| {
            let [s, t] = [s, t].map(|t| &m.tris[t as usize]);
            let way = |t: &Tri| (0..3).any(|k| [t.v[k], t.v[(k + 1) % 3]] == v);
            way(s) != way(t) && s.normal.dot(t.normal) < -0.5
        };
        let has_back = |s: u32, on: &[u32]| on.iter().any(|&t| back_to_back(s, t));
        for i in 0..group.len() {
            for j in (i + 1..group.len()).take(MOST_AT_EDGE) {
                let (a, b) = (on(i), on(j));
                if a.iter().all(|&s| has_back(s, b)) && b.iter().all(|&t| has_back(t, a)) {
                    continue;
                }
                let both = a.iter().flat_map(|&s| b.iter().map(move |&t| [s, t]));
                let both = both.filter(|&[s, t]| !back_to_back(s, t));
                pairs.extend(both.map(|pair| pair.map(|t| map.side(m, t, v))));
            }
        }
    }
    pairs
}

/// Where two lines lie on each other, as shares of the way along each.
fn overlap(a: [DVec3; 2], b: [DVec3; 2], near: f64) -> Option<[[f64; 2]; 2]> {
    let along = |[from, to]: [DVec3; 2], p: DVec3| {
        let way = to - from;
        ((p - from).dot(way) / way.length_squared()).clamp(0.0, 1.0)
    };
    let point = |[from, to]: [DVec3; 2], s: f64| from.lerp(to, s);
    let on_a = b.map(|p| along(a, p));
    let ends = on_a.map(|s| point(a, s));
    let on_b = ends.map(|p| along(b, p));
    let close = (0..2).all(|i| point(b, on_b[i]).distance(ends[i]) <= near);
    (close && ends[0].distance(ends[1]) > near).then_some([on_a, on_b])
}

/// The triangles that show in each pixel at the place where its owner is. If
/// others show in it too, that is somewhere else on the model.
///
/// It has to be reached from the owner without leaving the pixel. Going around
/// a corner right beside it would find a bit more, but then fills could get
/// past a line that goes through there.
struct Showing {
    tris: Vec<u32>,
    starts: Vec<u32>,
}

impl Showing {
    /// `inside` is that of [`Steps`], and `count` the number of triangles.
    fn new(owner: &[u32], mut inside: Vec<(u32, [u32; 2])>, count: usize) -> Showing {
        inside.sort_unstable();
        inside.dedup();
        let mut rest = &inside[..];
        let mut tris = Vec::with_capacity(owner.len());
        let mut starts = vec![0];
        // The last pixel that each triangle was found in.
        let mut found = vec![NONE; count];
        for (px, &owner) in owner.iter().enumerate() {
            let px = px as u32;
            let count = rest.iter().take_while(|m| m.0 == px).count();
            let (here, after) = rest.split_at(count);
            rest = after;
            let first = tris.len();
            if owner != NONE {
                found[owner as usize] = px;
                tris.push(owner);
            }
            let mut next = first;
            while next < tris.len() {
                let t = tris[next];
                next += 1;
                let from = here.partition_point(|(_, [a, _])| *a < t);
                for &(_, [_, u]) in here[from..].iter().take_while(|(_, [a, _])| *a == t) {
                    if found[u as usize] != px {
                        found[u as usize] = px;
                        tris.push(u);
                    }
                }
            }
            tris[first..].sort_unstable();
            starts.push(tris.len() as u32);
        }
        Showing { tris, starts }
    }

    fn of(&self, px: u32) -> &[u32] {
        let [from, to] = [px, px + 1].map(|px| self.starts[px as usize] as usize);
        &self.tris[from..to]
    }

    /// Whether both triangles of a step show in their pixels.
    fn both(&self, o: &Over) -> bool {
        (0..2).all(|i| self.of(o.px[i]).binary_search(&o.tris[i]).is_ok())
    }

    /// Whether one triangle shows in both pixels.
    fn meet(&self, px: u32, other: u32) -> bool {
        let (mut a, mut b) = (self.of(px), self.of(other));
        while let ([s, a_rest @ ..], [t, b_rest @ ..]) = (a, b) {
            match s.cmp(t) {
                Ordering::Equal => return true,
                Ordering::Less => a = a_rest,
                Ordering::Greater => b = b_rest,
            }
        }
        false
    }
}

/// Where the map goes on from one pixel to another, but only by way of triangles
/// that don't show there. That is so where many thin ones fold back and forth
/// over the side of a pixel. Only for owners on the same piece of the map.
fn hidden_steps(
    m: &Model,
    seams: &Seams,
    owner: &[u32],
    showing: &Showing,
    over: &[Over],
) -> Vec<[u32; 2]> {
    let owners = |o: &Over| o.px.map(|px| owner[px as usize]);
    let hides = |o: &&Over| o.kind == Kind::OnMap && !owners(o).contains(&NONE) && !showing.both(o);
    let mut hidden: Vec<&Over> = over.iter().filter(hides).collect();
    if hidden.is_empty() {
        return vec![];
    }
    let mut pieces = Links::new(m.tris.len());
    for (edge, _) in m.edges.iter().zip(&seams.cut).filter(|(_, cut)| !**cut) {
        if let [s, t] = edge.tris[..] {
            pieces.link(s as usize, t as usize);
        }
    }
    hidden.retain(|o| {
        let [s, t] = owners(o).map(|t| pieces.first(t as usize));
        s == t && s == pieces.first(o.tris[0] as usize)
    });
    let mut hidden: Vec<_> = hidden.into_iter().map(|o| o.px).collect();
    hidden.sort_unstable();
    hidden.dedup();
    hidden
}

/// All pairs of neighbours, the lower one first, in ascending order.
fn links(
    map: &Map,
    showing: &Showing,
    mut over: Vec<Over>,
    hidden: Vec<[u32; 2]>,
) -> Vec<[u32; 2]> {
    let mut links = Vec::new();
    let size = map.size;
    for px in 0..size.element_product() {
        let at = map.at(px);
        // A triangle in both of them always crosses the side between them,
        // because it is convex.
        if at.x + 1 < size.x && showing.meet(px, px + 1) {
            links.push([px, px + 1]);
        }
        if at.y + 1 < size.y && showing.meet(px, px + size.x) {
            links.push([px, px + size.x]);
        }
    }

    over.retain(|o| showing.both(o));
    over.sort_by_key(|o| o.px);
    let mut corners = Vec::new();
    for same in over.chunk_by(|a, b| a.px == b.px) {
        // Surfaces that only touch come last, with a length of 0.
        let counts = same.iter().filter(|o| o.kind != Kind::Spare);
        let length: f64 = counts.map(|o| o.length).sum();
        if same.iter().any(|o| o.kind == Kind::OnMap) || length >= CORNER {
            links.push(same[0].px);
        } else {
            corners.push((length, same[0].px));
        }
    }
    // Sometimes only a corner holds two parts together, or an edge that is
    // tiny, or one where surfaces touch, or triangles too thin to see. Then it
    // has to do. As there is just one such link between them, paint can't use
    // it to get around a line.
    if !corners.is_empty() || !hidden.is_empty() {
        let mut groups = Links::new(size.element_product() as usize);
        for link in &links {
            groups.link(link[0] as usize, link[1] as usize);
        }
        corners.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for link in corners.into_iter().map(|(_, link)| link).chain(hidden) {
            let [a, b] = link.map(|px| px as usize);
            if groups.first(a) != groups.first(b) {
                groups.link(a, b);
                links.push(link);
            }
        }
    }
    // Quick, because they are nearly in order.
    links.sort();
    links.dedup();
    links
}

/// The neighbours of each pixel, one pixel after the other and in ascending
/// order, and where those of each start.
fn by_pixel(links: &[[u32; 2]], pixels: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0; pixels + 1];
    for &px in links.as_flattened() {
        starts[px as usize + 1] += 1;
    }
    for px in 0..pixels {
        starts[px + 1] += starts[px];
    }
    // Links are in order, so each pixel gets its lower neighbours first.
    let mut next = starts.clone();
    let mut neighbours = vec![0; 2 * links.len()];
    for &[a, b] in links {
        for [px, other] in [[a, b], [b, a]] {
            let next = &mut next[px as usize];
            neighbours[*next as usize] = other;
            *next += 1;
        }
    }
    (starts, neighbours)
}
