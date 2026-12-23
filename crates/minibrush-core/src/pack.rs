//! Packs pieces into a texture by the exact pixels that they touch.

use std::collections::HashMap;

use glam::DVec2;

use crate::unfold::Box2;

/// The longest side that a texture can have.
pub(crate) const MAX_SIZE: usize = 256;
/// Pixels count as touched from this close by, for rounding.
pub(crate) const NEAR: f64 = 1e-3;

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
pub(crate) struct Shape {
    pub(crate) points: Vec<DVec2>,
    /// As it is, and after a quarter turn.
    masks: [Mask; 2],
    height: f64,
    pixels: usize,
}

impl Shape {
    pub(crate) fn new(mut points: Vec<DVec2>, corners: &[[u32; 3]]) -> Option<Shape> {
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
pub(crate) struct Spot {
    turned: bool,
    at: [usize; 2],
}

impl Spot {
    pub(crate) fn place(self, shape: &Shape, p: DVec2) -> DVec2 {
        let p = if self.turned {
            quarter_turn(p, shape.height)
        } else {
            p
        };
        p + DVec2::from(self.at.map(|x| x as f64))
    }
}

/// Finds a place for every shape, with an empty pixel between them.
pub(crate) fn pack(shapes: &[Shape], size: u32) -> Option<Vec<Spot>> {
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
