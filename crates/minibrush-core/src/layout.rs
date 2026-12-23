//! Lines flat pieces up with the pixel grid and packs them into a texture.
//!
//! What counts is how the pixels look on the model: square, all of one size,
//! and in rows that run along the faces. So a piece is turned to match the
//! grid, and edges that nearly run along it are moved to whole pixels. A corner
//! where that would bend something too far stays where it was.
//!
//! Everything here has y pointing up, like an [`Island`]. A texture has it
//! pointing down. Only [`to_picture`] knows about that.

use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::fmt;

use glam::{DVec2, UVec2, Vec2};

use crate::unfold::{Box2, Links, area, height, level, shared_area};
use crate::{Island, Model};

/// The sides that a texture can have. They are square.
const SIZES: [u32; 5] = [16, 32, 64, 128, 256];
const MAX_SIZE: usize = 256;
/// The tangent of 5 degrees. Edges this close to the grid belong on it.
const NEARLY: f64 = 0.0874886635;
/// How much longer or shorter a side may get, as a share of its length, and of
/// this many pixels if it is shorter.
const MAX_STRETCH: f64 = 0.2;
const SHORT: f64 = 4.0;
/// Nobody can see less than this, in pixels.
const TINY: f64 = 1.0 / 64.0;
/// How far outlines are moved inwards, in pixels.
const INSET: f64 = 1.0 / 32.0;
/// Pixels count as touched from this close by, for rounding.
const NEAR: f64 = 1e-3;
const NONE: u32 = u32::MAX;

/// Where each triangle is in the texture.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub size: UVec2,
    /// For each of [`Model::tris`], in pixels from the top left. Seen as a
    /// picture, triangles are the same way round as on the model, so text
    /// isn't mirrored.
    pub uv: Vec<[Vec2; 3]>,
    /// For each of [`Model::tris`], an index into the islands. 0 for
    /// degenerate ones, which borrow a spot there.
    pub island: Vec<u32>,
    /// Model units per pixel.
    pub texel: f32,
}

/// The steps of the pixel size slider.
#[derive(Clone, Debug, PartialEq)]
pub struct PixelSizes {
    /// Model units per pixel, from chunky to fine.
    pub texels: Vec<f32>,
    /// An index into `texels`.
    pub default: usize,
}

/// Not even one pixel for each piece would fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooDetailed;

impl fmt::Display for TooDetailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "This model has too many faces for a pixel art texture. \
             Try a simpler version of it."
        )
    }
}

impl std::error::Error for TooDetailed {}

/// Lays the islands out in the smallest texture they fit in, at `texel` model
/// units per pixel. `None` if that is more than 256 pixels.
pub fn lay_out(m: &Model, islands: &[Island], texel: f32) -> Option<Layout> {
    let pieces = pieces(m, islands);
    let shapes = shapes(&pieces, texel)?;
    let (size, spots) = SIZES
        .iter()
        .find_map(|&size| Some((size, pack(&shapes, size)?)))?;

    let mut layout = Layout {
        size: UVec2::splat(size),
        uv: vec![[Vec2::splat(0.5); 3]; m.tris.len()],
        island: vec![0; m.tris.len()],
        texel,
    };
    for (i, (island, (shape, spot))) in islands.iter().zip(shapes.iter().zip(spots)).enumerate() {
        for (&t, corners) in island.tris.iter().zip(&island.corners) {
            layout.uv[t as usize] =
                corners.map(|p| to_picture(spot.place(shape, shape.points[p as usize]), size));
            layout.island[t as usize] = i as u32;
        }
    }
    if let Some(first) = islands.first() {
        let spare = layout.uv[first.tris[0] as usize][0];
        for (uv, t) in layout.uv.iter_mut().zip(&m.tris) {
            if t.degenerate {
                *uv = [spare; 3];
            }
        }
    }
    Some(layout)
}

/// From y up to y down. Turning the whole texture over, and not the pieces,
/// is what keeps them from being mirrored.
fn to_picture(p: DVec2, size: u32) -> Vec2 {
    DVec2::new(p.x, size as f64 - p.y).as_vec2()
}

/// Chooses the finest pixels that fit a 64 x 64 texture, or a larger one if
/// none do, and steps to both sides of that.
pub fn pixel_sizes(m: &Model, islands: &[Island]) -> Result<PixelSizes, TooDetailed> {
    let pieces = pieces(m, islands);
    if pieces.is_empty() {
        return Ok(PixelSizes {
            texels: vec![1.0],
            default: 0,
        });
    }
    let area: f64 = pieces.iter().map(|p| p.area).sum();
    let longest = pieces.iter().map(|p| p.longest).fold(0.0, f64::max);
    for size in SIZES.into_iter().filter(|&s| s >= 64) {
        let fits = |texel: f64| {
            shapes(&pieces, texel as f32).is_some_and(|shapes| pack(&shapes, size).is_some())
        };
        // From pixels that would have to fill the texture without a gap, to
        // pixels as large as the largest piece.
        let (mut too_fine, mut finest) = (area.sqrt() / size as f64, longest);
        if !fits(finest) {
            continue;
        }
        for _ in 0..12 {
            let middle = (too_fine * finest).sqrt();
            if fits(middle) {
                finest = middle;
            } else {
                too_fine = middle;
            }
        }
        let steps = (-4..=4).map(|k| (k, (finest * SQRT_2.powi(-k)) as f32));
        let fitting: Vec<(i32, f32)> = steps
            .filter(|&(k, texel)| {
                let fits = |shapes: Vec<Shape>| SIZES.iter().any(|&s| pack(&shapes, s).is_some());
                k == 0 || shapes(&pieces, texel).is_some_and(fits)
            })
            .collect();
        return Ok(PixelSizes {
            default: fitting.iter().take_while(|(k, _)| *k < 0).count(),
            texels: fitting.into_iter().map(|(_, texel)| texel).collect(),
        });
    }
    Err(TooDetailed)
}

fn pieces(m: &Model, islands: &[Island]) -> Vec<Piece> {
    islands.iter().map(|island| Piece::new(m, island)).collect()
}

/// Every piece at a pixel size, unless they can't possibly fit.
fn shapes(pieces: &[Piece], texel: f32) -> Option<Vec<Shape>> {
    let texel = texel as f64;
    let area: f64 = pieces.iter().map(|p| p.area).sum();
    let longest = pieces.iter().map(|p| p.longest).fold(0.0, f64::max);
    let room = MAX_SIZE as f64;
    // Snapping can make things a little smaller. This is also false for sizes
    // that aren't numbers.
    let possible =
        texel > 0.0 && longest / texel <= room + 1.0 && area / texel / texel <= 2.0 * room * room;
    if !possible {
        return None;
    }
    pieces
        .iter()
        .map(|p| Shape::new(p.inset(p.snap(texel)), &p.corners))
        .collect()
}

/// An island, turned to match the grid.
struct Piece {
    /// In model units.
    points: Vec<DVec2>,
    corners: Vec<[u32; 3]>,
    /// The triangles with a side on the outline.
    outer: Vec<u32>,
    /// The points on the outline, each between the ones before and after it.
    outline: Vec<[u32; 3]>,
    /// The upright lines, then the level ones.
    lines: [Lines; 2],
    area: f64,
    /// The longer side of the box around it.
    longest: f64,
}

/// Groups of points that belong on one line of the grid.
struct Lines {
    /// The line of each point, or [`NONE`].
    of: Vec<u32>,
    /// Where each line is, across it and in model units.
    at: Vec<f64>,
}

impl Piece {
    fn new(m: &Model, island: &Island) -> Piece {
        let mut points: Vec<DVec2> = island.points.iter().map(|p| p.as_dvec2()).collect();
        // The sides of triangles, without the diagonals of quads.
        let mut sides = Vec::new();
        for (&t, c) in island.tris.iter().zip(&island.corners) {
            for k in 0..3 {
                if !m.edges[m.tri_edges[t as usize][k] as usize].inside_face {
                    sides.push([c[k], c[(k + 1) % 3]]);
                }
            }
        }
        let along_sides = sides.iter().map(|s| {
            let [a, b] = s.map(|p| points[p as usize]);
            b - a
        });
        // Rows that are level on the model count too, as much as a side of a
        // square that size. On an octagon the sides alone can't decide.
        let level = island.tris.iter().zip(&island.corners).map(|(&t, c)| {
            let flat = c.map(|p| points[p as usize]);
            level(m, t as usize, flat) * (2.0 * area(flat)).max(0.0).sqrt()
        });
        let way = main_direction(along_sides.chain(level));
        for p in &mut points {
            *p = DVec2::new(way.x, -way.y).rotate(*p);
        }

        let (outer, outline) = outline(&island.corners);
        let bounds = Box2::around(&points);
        Piece {
            lines: [0, 1].map(|axis| Lines::new(&points, &sides, axis)),
            area: island
                .corners
                .iter()
                .map(|c| area(c.map(|p| points[p as usize])))
                .sum(),
            longest: (bounds.hi - bounds.lo).max_element(),
            corners: island.corners.clone(),
            points,
            outer,
            outline,
        }
    }

    /// The points in pixels, with as many as possible on the lines they belong
    /// on, and those on whole pixels.
    fn snap(&self, texel: f64) -> Vec<DVec2> {
        let mut from: Vec<DVec2> = self.points.iter().map(|&p| p / texel).collect();
        let to = [0, 1].map(|axis| self.round(&mut from, texel, axis));
        let mut now = from.clone();
        for axis in 0..2 {
            for (p, &line) in now.iter_mut().zip(&self.lines[axis].of) {
                if line != NONE {
                    p[axis] = to[axis][line as usize];
                }
            }
        }
        // Every round puts at least one point back, so this ends.
        loop {
            let undo = self.spoiled(&from, &now);
            if undo.is_empty() {
                return now;
            }
            for (p, axis) in undo {
                now[p][axis] = from[p][axis];
            }
        }
    }

    /// Chooses a whole pixel for each line across `axis`, after moving the
    /// whole piece to where that changes the sizes of faces least.
    fn round(&self, points: &mut [DVec2], texel: f64, axis: usize) -> Vec<f64> {
        const TRIES: u32 = 8;
        let lines = &self.lines[axis];
        if lines.at.is_empty() {
            return Vec::new();
        }
        let at = |p: u32, shift: f64| match lines.of[p as usize] {
            NONE => points[p as usize][axis] + shift,
            line => (lines.at[line as usize] / texel + shift).round(),
        };
        let mut best = (f64::INFINITY, 0.0);
        for shift in (0..TRIES).map(|i| i as f64 / TRIES as f64) {
            let mut cost = 0.0;
            for c in &self.corners {
                let flat = c.map(|p| points[p as usize]);
                let width = |k: usize| flat[(k + 1) % 3][axis] - flat[k][axis];
                let widest = (0..3).map(|k| width(k).abs()).fold(1.0, f64::max);
                // The change of each side as a share, over the area it shows on.
                let worth = area(flat) / (widest * widest);
                for k in 0..3 {
                    let change = at(c[(k + 1) % 3], shift) - at(c[k], shift) - width(k);
                    cost += worth * change * change;
                }
            }
            if cost < best.0 - 1e-9 {
                best = (cost, shift);
            }
        }
        let shift = best.1;
        for p in points {
            p[axis] += shift;
        }
        let at = lines.at.iter();
        at.map(|at| (at / texel + shift).round()).collect()
    }

    /// What has to go back to where it was, as points and axes: of those that
    /// bend a triangle too far or push parts over each other, the furthest
    /// moved. Its neighbours can then stay on the line.
    fn spoiled(&self, from: &[DVec2], now: &[DVec2]) -> Vec<(usize, usize)> {
        let furthest = |points: &[u32]| {
            let mut best = (0.0, None);
            for p in points.iter().map(|&p| p as usize) {
                for axis in 0..2 {
                    let moved = (now[p][axis] - from[p][axis]).abs();
                    if moved > best.0 {
                        best = (moved, Some((p, axis)));
                    }
                }
            }
            best.1
        };
        let mut undo = Vec::new();
        for c in &self.corners {
            let [old, new] = [from, now].map(|all| c.map(|p| all[p as usize]));
            let stretched = (0..3).any(|k| {
                let [old, new] = [old, new].map(|t| t[k].distance(t[(k + 1) % 3]));
                (new - old).abs() > MAX_STRETCH * old.max(SHORT)
            });
            // The height of a single point is not a number.
            let thinner = height(old) / 2.0 - height(new);
            if stretched || thinner.is_nan() || thinner > TINY {
                undo.extend(furthest(c));
            }
        }
        if !undo.is_empty() {
            return undo;
        }

        // Parts can only be over each other if their outlines cross, so
        // triangles further inside don't matter.
        let mut outer: Vec<_> = self
            .outer
            .iter()
            .map(|&i| {
                let c = self.corners[i as usize];
                let flat = c.map(|p| now[p as usize]);
                (Box2::around(&flat), flat, c)
            })
            .filter(|(_, flat, _)| height(*flat) > TINY)
            .collect();
        outer.sort_by(|a, b| a.0.lo.x.total_cmp(&b.0.lo.x));
        for (i, (bounds, s, c)) in outer.iter().enumerate() {
            let after = outer[i + 1..].iter();
            for (other, t, d) in after.take_while(|(other, ..)| other.lo.x < bounds.hi.x) {
                if !other.meets(bounds) {
                    continue;
                }
                let Some(point) = furthest(&[*c, *d].concat()) else {
                    continue;
                };
                let long = longest_side(*s).min(longest_side(*t));
                if shared_area(*s, *t) > TINY * long {
                    undo.push(point);
                }
            }
        }
        undo
    }

    /// Moves the outline inwards a little, so that edges right on the line
    /// between two pixels never show the one outside.
    fn inset(&self, mut points: Vec<DVec2>) -> Vec<DVec2> {
        // Less in thin places, to not turn them inside out. Those too thin to
        // see don't count.
        let mut room = vec![INSET; points.len()];
        for c in &self.corners {
            let height = height(c.map(|p| points[p as usize]));
            if height > TINY / 4.0 {
                for &p in c {
                    let room = &mut room[p as usize];
                    *room = room.min(height / 8.0);
                }
            }
        }
        let inwards: Vec<DVec2> = self
            .outline
            .iter()
            .map(|c| {
                let [before, here, after] = c.map(|p| points[p as usize]);
                let normal = |side: DVec2| side.normalize_or_zero().perp();
                let (a, b) = (normal(here - before), normal(after - here));
                // Moves both sides by the same, unless the corner is sharp.
                let way = (a + b) / (1.0 + a.dot(b)).max(1e-6);
                way.clamp_length_max(2.0) * room[c[1] as usize]
            })
            .collect();
        for (c, by) in self.outline.iter().zip(inwards) {
            points[c[1] as usize] += by;
        }
        points
    }
}

impl Lines {
    /// Links the points along sides that run nearly straight across `axis`.
    fn new(points: &[DVec2], sides: &[[u32; 2]], axis: usize) -> Lines {
        let mut links = Links::new(points.len());
        let mut weight = vec![0.0; points.len()];
        for side in sides {
            let [a, b] = side.map(|p| points[p as usize]);
            let way = (b - a).abs();
            if way[axis] <= NEARLY * way[1 - axis] {
                links.link(side[0] as usize, side[1] as usize);
                for p in side {
                    weight[*p as usize] += way[1 - axis];
                }
            }
        }
        let mut of = vec![NONE; points.len()];
        let mut sums = Vec::new();
        for (p, &weight) in weight.iter().enumerate() {
            if weight > 0.0 {
                // The first is the lowest, so it comes before the others.
                let first = links.first(p);
                if first == p {
                    of[p] = sums.len() as u32;
                    sums.push((0.0, 0.0));
                }
                of[p] = of[first];
                let sum = &mut sums[of[p] as usize];
                sum.0 += weight * points[p][axis];
                sum.1 += weight;
            }
        }
        Lines {
            of,
            at: sums.into_iter().map(|(sum, weight)| sum / weight).collect(),
        }
    }
}

/// The direction that the greatest length of these runs along or across.
fn main_direction(sides: impl Iterator<Item = DVec2>) -> DVec2 {
    // All turned to between right and up, in order from right to up.
    let mut sides: Vec<DVec2> = sides
        .filter(|&s| s != DVec2::ZERO)
        .map(|s| {
            let s = if s.x * s.y < 0.0 { s.perp() } else { s }.abs();
            if s.x == 0.0 { DVec2::new(s.y, 0.0) } else { s }
        })
        .collect();
    let slope = |s: &DVec2| s.y / s.x;
    sides.sort_by(|a, b| slope(a).total_cmp(&slope(b)));
    // A second time round, as up is next to right.
    let count = sides.len();
    sides.extend_from_within(..);
    for s in &mut sides[count..] {
        *s = s.perp();
    }
    let mut best = (0.0, DVec2::X);
    let (mut end, mut length, mut sum) = (0, 0.0, DVec2::ZERO);
    for start in 0..count {
        let first = sides[start];
        while end < start + count && first.perp_dot(sides[end]) <= NEARLY * first.dot(sides[end]) {
            length += sides[end].length();
            sum += sides[end];
            end += 1;
        }
        // Noise shouldn't decide between equals.
        if length > best.0 * (1.0 + 1e-6) {
            best = (length, sum);
        }
        length -= first.length();
        sum -= first;
    }
    best.1.normalize()
}

/// The triangles with a side that no other one shares, and the points along
/// those sides, each between the ones before and after it.
fn outline(corners: &[[u32; 3]]) -> (Vec<u32>, Vec<[u32; 3]>) {
    let mut sides: Vec<[u32; 2]> = corners
        .iter()
        .flat_map(|c| [0, 1, 2].map(|k| [c[k], c[(k + 1) % 3]]))
        .collect();
    sides.sort_unstable();
    let is_outer = |[a, b]: [u32; 2]| sides.binary_search(&[b, a]).is_err();
    let has_outer = |c: &[u32; 3]| (0..3).any(|k| is_outer([c[k], c[(k + 1) % 3]]));
    let outer = (0..corners.len())
        .filter(|&i| has_outer(&corners[i]))
        .map(|i| i as u32)
        .collect();

    let mut before = HashMap::new();
    for &[a, b] in sides.iter().filter(|&&s| is_outer(s)) {
        before.insert(b, a);
    }
    let outline = sides
        .iter()
        .filter(|&&s| is_outer(s))
        .filter_map(|&[here, after]| Some([*before.get(&here)?, here, after]))
        .collect();
    (outer, outline)
}

fn longest_side([a, b, c]: [DVec2; 3]) -> f64 {
    a.distance(b).max(b.distance(c)).max(c.distance(a))
}

/// A row of pixels, the leftmost in the lowest bit.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Row([u64; MAX_SIZE / 64]);

impl Row {
    /// Pixels from `from` up to `to`.
    fn span(from: usize, to: usize) -> Row {
        let mut row = Row::default();
        for (i, word) in row.0.iter_mut().enumerate() {
            let below = |x: usize| match x.saturating_sub(i * 64) {
                n @ 0..64 => (1 << n) - 1,
                _ => u64::MAX,
            };
            *word = below(to) & !below(from);
        }
        row
    }

    fn or(self, other: Row) -> Row {
        let mut row = self;
        for (a, b) in row.0.iter_mut().zip(other.0) {
            *a |= b;
        }
        row
    }

    /// Moves the pixels to the right. Those past the end are lost.
    fn right(self, by: usize) -> Row {
        let mut row = Row::default();
        let (words, bits) = (by / 64, by % 64);
        for i in words..row.0.len() {
            row.0[i] = self.0[i - words] << bits;
            if bits > 0 && i > words {
                row.0[i] |= self.0[i - words - 1] >> (64 - bits);
            }
        }
        row
    }

    fn left(self, by: usize) -> Row {
        let mut row = Row::default();
        let (words, bits) = (by / 64, by % 64);
        for i in 0..row.0.len().saturating_sub(words) {
            row.0[i] = self.0[i + words] >> bits;
            if bits > 0 && i + words + 1 < self.0.len() {
                row.0[i] |= self.0[i + words + 1] << (64 - bits);
            }
        }
        row
    }

    /// The first pixel that isn't in it.
    fn first_gap(self) -> usize {
        let word = self.0.iter().position(|&w| w != u64::MAX);
        word.map_or(MAX_SIZE, |i| i * 64 + self.0[i].trailing_ones() as usize)
    }

    fn count(self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// The pixels that a shape touches.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Mask {
    width: usize,
    rows: Vec<Row>,
}

impl Mask {
    /// `None` if it is larger than any texture.
    fn new(points: &[DVec2], corners: &[[u32; 3]]) -> Option<Mask> {
        let bounds = Box2::around(points);
        let size = (bounds.hi + NEAR).ceil();
        if size.max_element() > MAX_SIZE as f64 {
            return None;
        }
        let mut rows = vec![Row::default(); size.y as usize];
        for c in corners {
            let t = c.map(|p| points[p as usize]);
            let Box2 { lo, hi } = Box2::around(&t);
            let (first, end) = ((lo.y - NEAR) as usize, (hi.y + NEAR).ceil() as usize);
            for (y, row) in rows.iter_mut().enumerate().take(end).skip(first) {
                // The part of the triangle in this row.
                let [low, high] = [y as f64 - NEAR, (y + 1) as f64 + NEAR];
                let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
                let mut reach = |x: f64| (left, right) = (left.min(x), right.max(x));
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if (low..=high).contains(&a.y) {
                        reach(a.x);
                    }
                    for line in [low, high] {
                        if (a.y < line) != (b.y < line) {
                            reach(a.x + (b.x - a.x) * ((line - a.y) / (b.y - a.y)));
                        }
                    }
                }
                let span = Row::span((left - NEAR) as usize, (right + NEAR).ceil() as usize);
                *row = row.or(span);
            }
        }
        Some(Mask {
            width: size.x as usize,
            rows,
        })
    }

    /// The lowest, then leftmost place where none of its pixels are taken.
    fn find_room(&self, taken: &[Row], from: usize) -> Option<[usize; 2]> {
        let (size, height) = (taken.len(), self.rows.len());
        if self.width > size || height > size {
            return None;
        }
        let beyond = Row::span(size - self.width + 1, MAX_SIZE);
        let runs = self.runs();
        (from..=size - height).find_map(|y| {
            let mut blocked = beyond;
            for &(row, start, length) in &runs {
                // Blocked where any pixel of the run would land on a taken one.
                let mut hits = taken[y + row].left(start);
                let mut done = 1;
                while done < length {
                    let more = done.min(length - done);
                    hits = hits.or(hits.left(more));
                    done += more;
                }
                blocked = blocked.or(hits);
            }
            let x = blocked.first_gap();
            (x < MAX_SIZE).then_some([x, y])
        })
    }

    /// Pixels in a line, as the row, the first one and how many there are.
    fn runs(&self) -> Vec<(usize, usize, usize)> {
        let mut runs = Vec::new();
        for (y, &row) in self.rows.iter().enumerate() {
            let mut x = 0;
            while x < self.width {
                let is_in = |x: usize| row.0[x / 64] >> (x % 64) & 1 == 1;
                let start = x;
                while x < self.width && is_in(x) {
                    x += 1;
                }
                if x > start {
                    runs.push((y, start, x - start));
                }
                x += 1;
            }
        }
        runs
    }

    /// Takes its pixels and those around them.
    fn take(&self, taken: &mut [Row], [x, y]: [usize; 2]) {
        for (i, row) in self.rows.iter().enumerate() {
            let row = row.right(x);
            let wide = row.or(row.left(1)).or(row.right(1));
            let near = (y + i).saturating_sub(1)..=(y + i + 1).min(taken.len() - 1);
            for to in &mut taken[near] {
                *to = to.or(wide);
            }
        }
    }
}

/// A piece in pixels, ready to be moved by whole ones.
struct Shape {
    points: Vec<DVec2>,
    /// As it is, and after a quarter turn.
    masks: [Mask; 2],
    height: f64,
    pixels: usize,
}

impl Shape {
    fn new(mut points: Vec<DVec2>, corners: &[[u32; 3]]) -> Option<Shape> {
        let lowest = (Box2::around(&points).lo - NEAR).floor();
        for p in &mut points {
            *p -= lowest;
        }
        let height = (Box2::around(&points).hi.y + NEAR).ceil();
        let turned: Vec<DVec2> = points.iter().map(|&p| quarter_turn(p, height)).collect();
        let upright = Mask::new(&points, corners)?;
        Some(Shape {
            pixels: upright.rows.iter().map(|row| row.count()).sum(),
            masks: [upright, Mask::new(&turned, corners)?],
            points,
            height,
        })
    }
}

/// Counter-clockwise, for something of this height from 0 up.
fn quarter_turn(p: DVec2, height: f64) -> DVec2 {
    DVec2::new(height - p.y, p.x)
}

/// Where a shape goes in the texture.
#[derive(Clone, Copy, Default)]
struct Spot {
    turned: bool,
    at: [usize; 2],
}

impl Spot {
    fn place(self, shape: &Shape, p: DVec2) -> DVec2 {
        let p = if self.turned {
            quarter_turn(p, shape.height)
        } else {
            p
        };
        p + DVec2::from(self.at.map(|x| x as f64))
    }
}

/// Finds a place for every shape, with an empty pixel between them.
fn pack(shapes: &[Shape], size: u32) -> Option<Vec<Spot>> {
    let size = size as usize;
    if shapes.iter().map(|s| s.pixels).sum::<usize>() > size * size {
        return None;
    }
    let mut order: Vec<usize> = (0..shapes.len()).collect();
    // Largest first, by the box around it: a ring has few pixels, but has to be
    // there before what goes inside it.
    let box_area = |i: usize| shapes[i].masks[0].width * shapes[i].masks[0].rows.len();
    order.sort_by_key(|&i| (usize::MAX - box_area(i), i));
    let mut taken = vec![Row::default(); size];
    let mut spots = vec![Spot::default(); shapes.len()];
    // There is no room for a mask below where the last one like it went.
    let mut below: HashMap<&Mask, usize> = HashMap::new();
    for i in order {
        let mut best: Option<Spot> = None;
        for (mask, turned) in shapes[i].masks.iter().zip([false, true]) {
            let from = below.get(mask).copied().unwrap_or(0);
            let Some(at) = mask.find_room(&taken, from) else {
                continue;
            };
            below.insert(mask, at[1]);
            if best.is_none_or(|b| (at[1], at[0]) < (b.at[1], b.at[0])) {
                best = Some(Spot { turned, at });
            }
        }
        let spot = best?;
        shapes[i].masks[spot.turned as usize].take(&mut taken, spot.at);
        spots[i] = spot;
    }
    Some(spots)
}
