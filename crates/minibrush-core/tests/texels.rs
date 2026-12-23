mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use common::*;
use minibrush_core::glam::{DVec2, UVec2, Vec2, Vec3, dvec2, uvec2, vec2, vec3};
use minibrush_core::texels::NONE;
use minibrush_core::{Layout, Model, Seams, SourceTri, Texels, auto_unfold, lay_out, pixel_sizes};

/// Weights of 20 spots on a triangle: its corners, spots on its sides, and
/// some inside, down to a hair from the edge.
fn spots() -> Vec<[f32; 3]> {
    let mut out = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for x in [0.5, 0.123] {
        out.extend([[x, 1.0 - x, 0.0], [0.0, x, 1.0 - x], [1.0 - x, 0.0, x]]);
    }
    for (x, y) in [
        (0.333, 0.333),
        (0.6, 0.2),
        (0.2, 0.6),
        (0.2, 0.2),
        (0.45, 0.45),
        (0.1, 0.45),
        (0.45, 0.1),
        (0.98, 0.01),
        (0.01, 0.98),
        (0.01, 0.01),
        (0.7, 1e-5),
    ] {
        out.push([x, y, 1.0 - x - y]);
    }
    assert_eq!(out.len(), 20);
    out
}

fn texels(case: &Case) -> Texels {
    Texels::build(&case.m, &case.seams, &case.l)
}

fn owned(t: &Texels) -> impl Iterator<Item = u32> {
    (0..t.tri.len() as u32).filter(|&px| t.tri[px as usize] != NONE)
}

fn part(m: &Model, tri: u32) -> u32 {
    m.faces[m.tris[tri as usize].face as usize].part
}

/// Everything that can be reached from a pixel through those that `allow`.
fn flood(t: &Texels, start: u32, allow: impl Fn(u32) -> bool) -> BTreeSet<u32> {
    let mut seen = BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(px) = stack.pop() {
        for &next in t.neighbours(px) {
            if allow(next) && seen.insert(next) {
                stack.push(next);
            }
        }
    }
    seen
}

/// How far apart two pixels are on the model, in pixels.
fn distance(case: &Case, t: &Texels, a: u32, b: u32) -> f64 {
    let [a, b] = [a, b].map(|px| t.position(&case.m, px).as_dvec3());
    a.distance(b) / case.l.texel as f64
}

fn every_step() -> Vec<Case> {
    let models = models();
    let all = models.iter().flat_map(|(n, m)| at_every_step(n, m));
    all.collect()
}

#[test]
fn every_visible_spot_has_an_owned_pixel() {
    for case in every_step() {
        let Case { name, m, l, .. } = &case;
        let texels = texels(&case);
        for t in real_tris(m) {
            for bary in spots() {
                let px = texels.at(l, t as u32, bary);
                assert_ne!(px, NONE, "{name}: triangle {t} at {bary:?}");
                let owner = texels.tri[px as usize];
                assert_ne!(owner, NONE, "{name}: triangle {t} at {bary:?}");
                assert_eq!(l.island[owner as usize], l.island[t], "{name}");
            }
        }
    }
}

/// The spot of a pixel is in that pixel. Otherwise painting could move when it
/// is copied from one layout to the same one.
#[test]
fn the_spot_of_a_pixel_shows_that_pixel() {
    let (mut hairs, mut all) = (0, 0);
    for case in every_step() {
        let t = texels(&case);
        for px in owned(&t) {
            let (tri, bary) = (t.tri[px as usize], t.bary[px as usize]);
            assert!(!case.m.tris[tri as usize].degenerate, "{}", case.name);
            let sum: f32 = bary.iter().sum();
            let inside = bary.iter().all(|&w| (0.0..=1.0).contains(&w));
            assert!(inside && (sum - 1.0).abs() < 1e-5, "{}", case.name);
            all += 1;
            if t.at(&case.l, tri, bary) != px {
                // Where a triangle only just reaches a corner of the pixel, and
                // rounding decides whether that ever shows.
                hairs += 1;
                let width = case.l.size.x;
                let corner = vec2((px % width) as f32, (px / width) as f32);
                let spot = uv_at(&case.l, tri, bary);
                let off = spot.distance(spot.clamp(corner, corner + 1.0));
                assert!(off < 2e-4, "{}: {off} off {px}", case.name);
            }
        }
    }
    assert!(all > 500_000 && hairs < 10, "{hairs} of {all}");
}

#[test]
fn a_pixel_belongs_to_the_triangle_at_its_centre() {
    for case in cases() {
        let t = texels(&case);
        for i in real_tris(&case.m) {
            let [a, b, c] = case.l.uv[i].map(|p| p.as_dvec2());
            let whole = (b - a).perp_dot(c - a);
            for px in owned(&t) {
                let size = case.l.size.x;
                let p = dvec2((px % size) as f64 + 0.5, (px / size) as f64 + 0.5);
                let weights = [
                    (b - p).perp_dot(c - p),
                    (c - p).perp_dot(a - p),
                    (a - p).perp_dot(b - p),
                ];
                if whole.abs() < 0.1 || weights.iter().any(|w| w / whole < 1e-3) {
                    continue;
                }
                // The owner has it too, if two triangles overlap by a hair.
                let there = case.l.uv[t.tri[px as usize] as usize].map(|p| p.as_dvec2());
                let bary = t.bary[px as usize];
                let spot = (0..3).map(|k| there[k] * bary[k] as f64).sum::<DVec2>();
                assert!(spot.distance(p) < 1e-3, "{}: {px}", case.name);
            }
        }
    }
}

#[test]
fn neighbours_go_both_ways() {
    for case in every_step() {
        let t = texels(&case);
        for px in 0..t.tri.len() as u32 {
            let all = t.neighbours(px);
            assert!(all.is_sorted_by(|a, b| a < b), "{}", case.name);
            assert!(t.tri[px as usize] != NONE || all.is_empty());
            for &other in all {
                assert_ne!(other, px, "{}", case.name);
                assert!(t.neighbours(other).contains(&px), "{}", case.name);
                assert_ne!(t.tri[other as usize], NONE, "{}", case.name);
            }
        }
    }
}

#[test]
fn neighbours_are_close_on_the_model() {
    for case in every_step() {
        let t = texels(&case);
        for px in owned(&t) {
            for &other in t.neighbours(px) {
                let far = distance(&case, &t, px, other);
                assert!(far <= 2.5, "{}: {px} and {other}, {far}", case.name);
            }
        }
    }
}

#[test]
fn you_can_walk_the_whole_part() {
    let mut models = models();
    models.push(("fine tube".into(), build(cylinder(40))));
    models.push(("fine ball".into(), build(ball(16, 24))));
    models.push(("fine grid".into(), build(open_grid(40, 40))));
    for case in models.iter().flat_map(|(n, m)| at_every_step(n, m)) {
        let t = texels(&case);
        let mut parts: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for px in owned(&t) {
            let part = part(&case.m, t.tri[px as usize]);
            parts.entry(part).or_default().insert(px);
        }
        for pixels in parts.values() {
            let first = *pixels.first().unwrap();
            let reached = flood(&t, first, |_| true);
            assert_eq!(reached.len(), pixels.len(), "{}", case.name);
            assert!(reached == *pixels, "{}", case.name);
        }
    }
}

/// The weights of the corners of a triangle at both ends of an edge.
fn ends(m: &Model, tri: u32, edge: [u32; 2]) -> [[f32; 3]; 2] {
    let corners = m.tris[tri as usize].v;
    edge.map(|v| corners.map(|c| (c == v) as u32 as f32))
}

fn mix(a: [f32; 3], b: [f32; 3], s: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] * (1.0 - s) + b[k] * s)
}

fn uv_at(l: &Layout, tri: u32, bary: [f32; 3]) -> Vec2 {
    let uv = l.uv[tri as usize];
    uv[0] * bary[0] + uv[1] * bary[1] + uv[2] * bary[2]
}

/// Goes along every edge in tiny steps and looks at the pixels on both sides.
/// Returns how much of a side each two of them share, in pixels. The first
/// number only counts where the triangles there own them.
fn across_edges(m: &Model, l: &Layout, t: &Texels) -> BTreeMap<[u32; 2], [f64; 2]> {
    let mut shared: BTreeMap<_, [f64; 2]> = BTreeMap::new();
    for edge in &m.edges {
        for (i, &a) in edge.tris.iter().enumerate() {
            for &b in &edge.tris[i + 1..] {
                let sides = [a, b].map(|tri| (tri, ends(m, tri, edge.v)));
                let [p, q] = sides.map(|(tri, [from, to])| {
                    uv_at(l, tri, from).distance(uv_at(l, tri, to)) as f64
                });
                let steps = (p.max(q) * 100.0).ceil().max(1.0);
                for step in 0..steps as u32 {
                    let s = (step as f32 + 0.5) / steps as f32;
                    let px = sides.map(|(tri, [from, to])| t.at(l, tri, mix(from, to, s)));
                    if px[0] != px[1] {
                        let owned = px.map(|px| t.tri[px as usize]) == [a, b];
                        let key = [px[0].min(px[1]), px[0].max(px[1])];
                        let sum = shared.entry(key).or_default();
                        let step = (p + q) / 2.0 / steps;
                        sum[0] += if owned { step } else { 0.0 };
                        sum[1] += step;
                    }
                }
            }
        }
    }
    shared
}

#[test]
fn pixels_on_both_sides_of_a_seam_are_neighbours() {
    let (mut links, mut missing) = (0, 0);
    for case in every_step() {
        let t = texels(&case);
        for ([a, b], [owned, length]) in across_edges(&case.m, &case.l, &t) {
            // Anything shorter is a corner.
            if length > 0.15 {
                links += 1;
                let linked = t.neighbours(a).contains(&b);
                assert!(linked || owned < 0.15, "{}: {a} and {b}", case.name);
                // Sometimes a pixel goes around a notch, and shows on both
                // sides of it. Only one of them counts.
                missing += !linked as u32;
            }
        }
    }
    println!("{missing} of {links}");
    assert!(
        links > 10_000 && missing * 100 < links,
        "{missing} of {links}"
    );
}

/// Pixels that only have a corner in common are not neighbours, or a fill would
/// slip through a diagonal line.
#[test]
fn a_diagonal_line_stops_a_flood() {
    let m = build(open_grid(4, 4));
    let (seams, islands) = auto_unfold(&m);
    let l = lay_out(&m, &islands, 1.0 / 12.0).unwrap();
    let t = Texels::build(&m, &seams, &l);
    let all: Vec<u32> = owned(&t).collect();
    assert_eq!(all.len(), 144);
    let at = |px: u32| uvec2(px % l.size.x, px / l.size.x);
    let corner = at(all[0]);
    let line = |px: u32| {
        let p = at(px) - corner;
        p.x + p.y == 11
    };
    let reached = flood(&t, all[0], |px| !line(px));
    assert_eq!(reached.len(), 66);
    assert_eq!(flood(&t, all[0], |_| true).len(), 144);
}

/// Two plates with a seam between them, where the pixels of the second are off
/// by a little. Nobody can see that some touch by more than a corner.
#[test]
fn a_diagonal_line_across_a_seam_stops_a_flood() {
    let size = vec2(8.0, 4.0);
    for off in [-0.06, 0.0, 0.06] {
        let up = Vec3::Y * 4.0;
        let mut tris = plate(up, size, vec2(1.0, 1.0), size).to_vec();
        tris.extend(plate(Vec3::ZERO, size, vec2(1.0 + off, 6.0), size));
        let (m, seams, l) = kept(uvec2(10, 11), &tris);
        let t = Texels::build(&m, &seams, &l);
        for x in 1..9 {
            // From the last row of the first to the first row of the second.
            let (above, below) = (40 + x, 60 + x);
            let across: Vec<u32> = t
                .neighbours(above)
                .iter()
                .copied()
                .filter(|&px| px > 49)
                .collect();
            assert_eq!(across, [below], "{off}");
        }
    }
}

/// Then it has to do, or the rest could never be reached.
#[test]
fn a_tiny_edge_is_enough_if_there_is_no_other() {
    let at = |x: f32, y: f32| vec3(x, y, 0.0);
    // Two big triangles that meet at an edge a twentieth of a pixel long.
    let (a, b) = (at(0.0, 0.0), at(0.05, 0.0));
    let tris = [
        (
            [a, b, at(4.0, 4.0)],
            [vec2(1.0, 5.0), vec2(1.05, 5.0), vec2(5.0, 1.0)],
        ),
        (
            [b, a, at(0.0, -4.0)],
            [vec2(8.05, 1.0), vec2(8.0, 1.0), vec2(8.0, 5.0)],
        ),
    ];
    let (m, seams, l) = kept(uvec2(10, 6), &tris);
    let t = Texels::build(&m, &seams, &l);
    let all: BTreeSet<u32> = owned(&t).collect();
    assert!(all.len() > 8);
    assert_eq!(flood(&t, *all.first().unwrap(), |_| true), all);
}

/// Paints a line all the way around a model, like a stroke would. The two
/// sides must not touch, also where it crosses seams and at any angle.
#[test]
fn a_stroke_right_around_separates_the_sides() {
    let (mut borders, mut crossed) = (0, 0);
    let mut models = models();
    models.retain(|(name, _)| !name.contains(" at "));
    models.push(("fine tube".into(), build(cylinder(40))));
    for case in models.iter().flat_map(|(n, m)| laid_out(n, m)) {
        let Case { name, m, l, .. } = &case;
        let t = texels(&case);
        let (lo, hi) = m.bounds;
        for i in 0..12 {
            let [x, y, z] = [0.9, 1.7, 2.3].map(|f| (i as f32 * f + 0.4).sin());
            let normal = vec3(x, y, z).normalize();
            let from = lo.lerp(hi, 0.35 + 0.027 * i as f32);
            let above = |p: Vec3| normal.dot(p - from) as f64;

            let mut line = vec![false; t.tri.len()];
            for tri in real_tris(m) {
                let heights = m.tris[tri].v.map(|v| above(m.positions[v as usize]));
                let cuts: Vec<[f32; 3]> = (0..3)
                    .filter(|&k| (heights[k] > 0.0) != (heights[(k + 1) % 3] > 0.0))
                    .map(|k| {
                        let j = (k + 1) % 3;
                        let mut bary = [0.0; 3];
                        bary[j] = (heights[k] / (heights[k] - heights[j])) as f32;
                        bary[k] = 1.0 - bary[j];
                        bary
                    })
                    .collect();
                let [a, b] = cuts[..] else { continue };
                let tri = tri as u32;
                let steps = (uv_at(l, tri, a).distance(uv_at(l, tri, b)) * 200.0).ceil();
                for step in 0..=steps as u32 {
                    let s = step as f32 / steps.max(1.0);
                    line[t.at(l, tri, mix(a, b, s)) as usize] = true;
                }
            }

            borders += line.iter().filter(|&&on| on).count();
            for px in owned(&t).filter(|&px| !line[px as usize]) {
                for &other in t.neighbours(px).iter().filter(|&&px| !line[px as usize]) {
                    let [p, q] = [px, other].map(|px| above(t.position(m, px)));
                    let same = (p > 0.0) == (q > 0.0);
                    assert!(same, "{name}, line {i}: from {px} to {other}");
                    let [p, q] = [px, other].map(|px| t.tri[px as usize]);
                    crossed += (l.island[p as usize] != l.island[q as usize]) as u32;
                }
            }
        }
    }
    assert!(borders > 5_000 && crossed > 5_000, "{borders} {crossed}");
}

/// A model with the coordinates it came with, cut everywhere.
fn kept(size: UVec2, tris: &[([Vec3; 3], [Vec2; 3])]) -> (Model, Seams, Layout) {
    let m = build(tris.iter().map(|(p, _)| tri(p[0], p[1], p[2])).collect());
    let l = Layout {
        size,
        uv: tris.iter().map(|t| t.1).collect(),
        island: vec![0; tris.len()],
        texel: 1.0,
    };
    let cut = vec![true; m.edges.len()];
    (m, Seams { cut }, l)
}

/// A rectangle facing +Z, and where it is in the texture.
fn plate(lo: Vec3, size: Vec2, uv: Vec2, uv_size: Vec2) -> [([Vec3; 3], [Vec2; 3]); 2] {
    let at = |x: f32, y: f32| {
        let p = lo + vec3(x * size.x, y * size.y, 0.0);
        (p, uv + vec2(x, 1.0 - y) * uv_size)
    };
    let [a, b, c, d] = [at(0., 0.), at(1., 0.), at(1., 1.), at(0., 1.)];
    [[a, b, c], [a, c, d]].map(|t| (t.map(|p| p.0), t.map(|p| p.1)))
}

#[test]
fn touching_strips_are_not_neighbours() {
    let long = vec2(8.0, 2.0);
    let far = vec3(0.0, 20.0, 3.0);
    let mut tris = plate(Vec3::ZERO, long, vec2(0.0, 0.0), long).to_vec();
    tris.extend(plate(far, long, vec2(0.0, 2.0), long));
    let (m, seams, l) = kept(uvec2(8, 4), &tris);
    let t = Texels::build(&m, &seams, &l);
    assert_eq!(owned(&t).count(), 32);
    assert!(!t.shared);
    // Those in one strip, and nothing in the other.
    assert_eq!(flood(&t, 0, |_| true), (0..16).collect());
    assert_eq!(t.neighbours(8), [0, 9]);
    assert_eq!(t.neighbours(16), [17, 24]);
}

/// Two strips that share one corner of the model, but are next to each other on
/// the map all the way.
#[test]
fn one_corner_in_common_is_not_enough() {
    let long = vec2(8.0, 1.0);
    let mut tris = plate(Vec3::ZERO, long, vec2(0.0, 0.0), long).to_vec();
    tris.extend(plate(vec3(8.0, 1.0, 0.0), long, vec2(0.0, 1.0), long));
    let (m, seams, l) = kept(uvec2(8, 2), &tris);
    assert_eq!(m.positions.len(), 7);
    let t = Texels::build(&m, &seams, &l);
    assert_eq!(flood(&t, 0, |_| true), (0..8).collect());
}

/// Both plates show the third pixel. It can only be next to those around one of
/// its two places.
#[test]
fn a_pixel_in_two_places_has_one_owner() {
    let far = vec3(0.0, 20.0, 0.0);
    for (width, neighbours) in [(2.6, [1, 1]), (2.4, [3, 3])] {
        let (first, second) = (vec2(width, 1.0), vec2(5.0 - width, 1.0));
        let mut tris = plate(Vec3::ZERO, first, Vec2::ZERO, first).to_vec();
        tris.extend(plate(far, second, vec2(width, 0.0), second));
        let (m, seams, l) = kept(uvec2(5, 1), &tris);
        let t = Texels::build(&m, &seams, &l);
        assert!(t.tri.iter().all(|&tri| tri != NONE));
        assert_eq!(t.neighbours(2), &neighbours[..1], "{width}");
        assert_eq!((t.tri[2] < 2), width > 2.5);
        assert!(!t.shared);
        // A click on either shows the one they share.
        for tri in [0, 3] {
            let hits: BTreeSet<u32> = spots().iter().map(|&b| t.at(&l, tri, b)).collect();
            assert!(hits.contains(&2), "{tri} of {width}: {hits:?}");
        }
    }
}

#[test]
fn stacked_uvs_are_reported() {
    let size = vec2(4.0, 4.0);
    let up = Vec3::Z * 5.0;
    let first = plate(Vec3::ZERO, size, Vec2::ZERO, size);
    let shared = |second: [([Vec3; 3], [Vec2; 3]); 2]| {
        let (m, seams, l) = kept(uvec2(8, 4), &[first, second].concat());
        Texels::build(&m, &seams, &l).shared
    };
    assert!(shared(plate(up, size, Vec2::ZERO, size)));
    // Mirrored, and only partly.
    assert!(shared(plate(up, size, vec2(4.0, 0.0), vec2(-4.0, 4.0))));
    assert!(shared(plate(up, size, vec2(3.0, 0.0), size)));
    // Side by side, and over each other by less than anyone can see.
    assert!(!shared(plate(up, size, vec2(4.0, 0.0), size)));
    let half = first.map(|(p, uv)| (p, uv.map(|p| p + 0.5)));
    for over in [0.0, 0.01, -0.01] {
        let beside = plate(up, size, vec2(4.5 - over, 0.5), size);
        let (m, seams, l) = kept(uvec2(9, 5), &[half, beside].concat());
        assert!(!Texels::build(&m, &seams, &l).shared, "{over}");
    }

    for case in every_step() {
        assert!(!texels(&case).shared, "{}", case.name);
    }
}

/// Halves of a mirrored model often use the same pixels.
#[test]
fn stacked_halves_can_be_walked() {
    let size = vec2(3.0, 3.0);
    let mut tris = plate(Vec3::ZERO, size, Vec2::ZERO, size).to_vec();
    let mirrored = plate(vec3(3.0, 0.0, 0.0), size, vec2(3.0, 0.0), vec2(-3.0, 3.0));
    tris.extend(mirrored);
    let (m, seams, l) = kept(uvec2(3, 3), &tris);
    let t = Texels::build(&m, &seams, &l);
    assert!(t.shared);
    assert_eq!(flood(&t, 0, |_| true).len(), 9);
    assert!(owned(&t).all(|px| t.tri[px as usize] < 2));
}

/// Capes, leaves and wings have a front and a back. A closed line on the front
/// keeps paint inside it, and off the back.
#[test]
fn a_ring_on_a_sheet_with_a_back_stops_a_flood() {
    let mut filled = 0;
    for (name, tris) in double_sided() {
        // The same sheet lying flat, to tell what is inside.
        let flat = build(sheet(4, bends()[0].1, None));
        let middle = vec3(0.5, 0.5, 0.0);
        for case in at_every_step(&name, &build(tris)) {
            let t = texels(&case);
            for radius in [0.2, 0.3, 0.4] {
                let mut line = vec![false; t.tri.len()];
                let mut inside = vec![false; t.tri.len()];
                for tri in 0..32 {
                    let [a, b, c] = flat.tris[tri].v.map(|v| flat.positions[v as usize]);
                    let whole = (b - a).cross(c - a).z;
                    for i in 0..4000 {
                        let turn = i as f32 / 4000.0 * std::f32::consts::TAU;
                        let p = middle + vec3(turn.cos(), turn.sin(), 0.0) * radius;
                        let v = (p - a).cross(c - a).z / whole;
                        let w = (b - a).cross(p - a).z / whole;
                        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
                            let px = t.at(&case.l, tri as u32, [1.0 - v - w, v, w]);
                            line[px as usize] = true;
                        }
                    }
                }
                for px in owned(&t) {
                    let tri = t.tri[px as usize] as usize;
                    if tri < 32 {
                        let corners = flat.tris[tri].v.map(|v| flat.positions[v as usize]);
                        let p: Vec3 = (0..3).map(|k| corners[k] * t.bary[px as usize][k]).sum();
                        inside[px as usize] = p.distance(middle) < radius;
                    }
                }
                let free = |px: u32| !line[px as usize];
                let starts = owned(&t).filter(|&px| free(px) && inside[px as usize]);
                for start in starts.step_by(50) {
                    let reached = flood(&t, start, free);
                    filled += reached.len();
                    let out = reached.iter().find(|&&px| !inside[px as usize]);
                    assert_eq!(out, None, "{}, ring of {radius}", case.name);
                }
            }
        }
    }
    assert!(filled > 10_000, "only {filled}");
}

/// Nothing leads around a rim here, so a link would be a hole in the wall.
#[test]
fn walls_with_two_sides_keep_paint_out_of_a_closed_box() {
    let mut tris = cube();
    tris.extend(cube().iter().map(|t| tri(t.pos[0], t.pos[2], t.pos[1])));
    for case in at_every_step("box", &build(tris)) {
        let t = texels(&case);
        let outside = |px: u32| t.tri[px as usize] < 12;
        let all: BTreeSet<u32> = owned(&t).filter(|&px| outside(px)).collect();
        let reached = flood(&t, *all.first().unwrap(), |_| true);
        assert!(reached == all, "{}", case.name);
    }
}

/// A strip far thinner than a pixel, whose triangles fold back and forth over
/// the sides of pixels.
#[test]
fn thin_strips_with_a_back_can_be_walked() {
    let up = Vec3::Y * 1.1;
    let (mut here, mut angle) = (Vec3::ZERO, 0.0f32);
    let (mut tris, mut back) = (Vec::new(), Vec::new());
    for i in 0..202 {
        let next = here + vec3(angle.cos(), 0.0, angle.sin());
        tris.extend(quad(here, next, next + up, here + up));
        back.extend(quad(next, here, here + up, next + up));
        here = next;
        angle += (i % 7) as f32 * 0.2 - 0.6;
    }
    tris.extend(back);
    // In no order, so that front and back get mixed on the map.
    let tris = (0..808).map(|i| tris[i * 211 % 808]).collect();
    for case in at_every_step("strip", &build(tris)) {
        let t = texels(&case);
        let all: BTreeSet<u32> = owned(&t).collect();
        let reached = flood(&t, *all.first().unwrap(), |_| true);
        assert!(reached == all, "{}", case.name);
    }
}

/// Four sheets that meet like the lines of an X. The first two are one surface
/// and the others are another, and these two only touch.
fn touching() -> Vec<SourceTri> {
    let (o, x) = (Vec3::ZERO, Vec3::X);
    let mut tris = Vec::new();
    for (i, [a, b]) in [[o, x], [x, o], [o, x], [x, o]].into_iter().enumerate() {
        let (sin, cos) = (i as f32 * std::f32::consts::FRAC_PI_2).sin_cos();
        let out = vec3(0.0, cos, sin);
        tris.extend(quad(a, b, b + out, a + out));
    }
    tris
}

/// With more than one, paint could get around a line on one surface by way of
/// the other.
#[test]
fn surfaces_that_touch_have_one_link() {
    for case in at_every_step("touching", &build(touching())) {
        let t = texels(&case);
        let first = |px: u32| t.tri[px as usize] < 4;
        let to_other = |px: u32| {
            t.neighbours(px)
                .iter()
                .filter(|&&other| !first(other))
                .count()
        };
        let links: usize = owned(&t).filter(|&px| first(px)).map(to_other).sum();
        assert_eq!(links, 1, "{}", case.name);
    }
}

/// Busy edges still hang together, so that a part can be walked in full.
#[test]
fn parts_with_busy_edges_can_be_walked() {
    let mut shapes = double_sided();
    let moved = |tris: Vec<SourceTri>, by: Vec3| -> Vec<SourceTri> {
        let mut tris = tris;
        for t in &mut tris {
            t.pos = t.pos.map(|p| p + by);
        }
        tris
    };
    let two = [cube(), moved(cube(), vec3(1.0, 1.0, 0.0))].concat();
    shapes.push(("two boxes on one edge".into(), two));
    // On the line in the middle of a floor.
    let up = |x: f32, y: f32| vec3(0.5, x, y);
    for sides in 1..4 {
        let mut tris = open_grid(4, 4);
        for i in 0..4 {
            let (from, to) = (i as f32 / 4.0, (i + 1) as f32 / 4.0);
            let [a, b, c, d] = [up(from, 0.0), up(to, 0.0), up(to, 1.0), up(from, 1.0)];
            if sides & 1 > 0 {
                tris.extend(quad(a, b, c, d));
            }
            if sides & 2 > 0 {
                tris.extend(quad(b, a, d, c));
            }
        }
        shapes.push((format!("wall on a floor, sides {sides}"), tris));
    }
    shapes.push(("two surfaces that touch".into(), touching()));
    // A wall inside a box that nobody can see.
    let mut tris = [cube(), moved(cube(), Vec3::X)].concat();
    tris.retain(|t| !t.pos.iter().all(|p| p.x == 1.0));
    let inside = |y: f32, z: f32| vec3(1.0, y, z);
    let [a, b, c, d] = [
        inside(0., 0.),
        inside(1., 0.),
        inside(1., 1.),
        inside(0., 1.),
    ];
    tris.extend(quad(a, b, c, d));
    tris.extend(quad(d, c, b, a));
    shapes.push(("wall inside a box".into(), tris));
    for count in [3, 5] {
        let page = |i: u32| {
            let (sin, cos) = (i as f32 * 1.1).sin_cos();
            tri(Vec3::ZERO, Vec3::X, vec3(0.3, cos, sin))
        };
        shapes.push((format!("{count} pages"), (0..count).map(page).collect()));
    }

    for (name, tris) in shapes {
        for case in at_every_step(&name, &build(tris)) {
            let t = texels(&case);
            assert_eq!(case.m.part_count, 1);
            let all: BTreeSet<u32> = owned(&t).collect();
            let reached = flood(&t, *all.first().unwrap(), |_| true);
            assert!(reached == all, "{}", case.name);
            for &px in &all {
                for &other in t.neighbours(px) {
                    let far = distance(&case, &t, px, other);
                    assert!(far <= 2.5, "{}: {far}", case.name);
                }
            }
        }
    }
}

/// Exporters fill the gap between one long edge and two short ones with a
/// triangle that has no area. Nobody can see it, so paint has to cross it.
#[test]
fn paint_crosses_triangles_without_area() {
    let p = |x: f32, y: f32| vec3(x, y, 0.0);
    let mut tris = quad(p(0., 0.), p(8., 0.), p(8., 8.), p(0., 8.)).to_vec();
    tris.extend(quad(p(0., -8.), p(3., -8.), p(3., 0.), p(0., 0.)));
    tris.extend(quad(p(3., -8.), p(8., -8.), p(8., 0.), p(3., 0.)));
    tris.push(tri(p(0., 0.), p(3., 0.), p(8., 0.)));
    let m = build(tris);
    assert!(m.tris[6].degenerate && m.part_count == 1);
    let (seams, islands) = auto_unfold(&m);
    for texel in [1.0, 0.5, 0.3, 2.0] {
        let case = Case {
            name: format!("texel {texel}"),
            m: m.clone(),
            seams: seams.clone(),
            l: lay_out(&m, &islands, texel).unwrap(),
        };
        let t = texels(&case);
        let all: BTreeSet<u32> = owned(&t).collect();
        assert_eq!(flood(&t, all.first().copied().unwrap(), |_| true), all);
        for &px in &all {
            for &other in t.neighbours(px) {
                let far = distance(&case, &t, px, other);
                assert!(far <= 2.5, "{}: {far}", case.name);
            }
        }
    }
}

/// Coordinates from a file can be anything.
#[test]
fn odd_coordinates_are_fine() {
    let up = |i: usize| Vec3::Z * i as f32;
    let one = Vec2::ONE;
    let mut tris = Vec::new();
    for (i, (uv, size)) in [
        (vec2(0.0, 0.0), vec2(100.0, 7.0)),
        (vec2(-50.0, -3.0), vec2(300.0, 20.0)),
        (vec2(1000.0, 1000.0), one),
        (vec2(-9.0, 3.0), one),
        (vec2(3.0, 3.0), Vec2::ZERO),
        (vec2(5.0, 5.0), vec2(0.0, 1.0)),
        (vec2(99.9999, 6.9999), vec2(0.001, 0.001)),
        (vec2(-1e30, 2.0), vec2(2e30, 1e30)),
        (vec2(f32::MAX, f32::MIN), vec2(-f32::MAX, f32::MAX)),
        (vec2(f32::NAN, 1.0), one),
        (vec2(f32::INFINITY, 1.0), one),
        (vec2(1.0, f32::NEG_INFINITY), one),
    ]
    .into_iter()
    .enumerate()
    {
        tris.extend(plate(up(i), one, uv, size));
    }
    let real = 2 * 8;
    for size in [uvec2(100, 7), uvec2(1, 1), uvec2(256, 3), uvec2(1, 256)] {
        let (m, seams, l) = kept(size, &tris);
        let t = Texels::build(&m, &seams, &l);
        assert_eq!(t.tri.len() as u32, size.element_product());
        for tri in 0..tris.len() as u32 {
            for bary in spots() {
                let px = t.at(&l, tri, bary);
                if tri < real {
                    assert_ne!(t.tri[px as usize], NONE, "{size}: {tri} at {bary:?}");
                }
            }
        }
        for px in owned(&t) {
            assert!(t.position(&m, px).is_finite());
        }
    }
    let (m, seams, l) = kept(UVec2::ZERO, &tris);
    let t = Texels::build(&m, &seams, &l);
    assert_eq!(t.at(&l, 0, [1.0, 0.0, 0.0]), NONE);

    // Alone, each owns exactly the pixels it shows.
    let outside = plate(Vec3::ZERO, one, vec2(-9.0, 3.0), one);
    let (m, seams, l) = kept(uvec2(8, 8), &outside);
    let t = Texels::build(&m, &seams, &l);
    assert_eq!(owned(&t).collect::<Vec<_>>(), [24]);
}

#[test]
fn a_spot_that_nobody_owns_is_none() {
    let flat = tri(Vec3::ZERO, Vec3::X * 0.5, Vec3::X);
    let m = build(vec![flat]);
    let (seams, islands) = auto_unfold(&m);
    let l = lay_out(&m, &islands, 1.0).unwrap();
    let t = Texels::build(&m, &seams, &l);
    assert_eq!(owned(&t).count(), 0);
    assert_eq!(t.at(&l, 0, [1.0, 0.0, 0.0]), NONE);
}

#[test]
fn same_input_same_texels() {
    for case in cases() {
        assert!(texels(&case) == texels(&case), "{}", case.name);
    }
}

/// Run with `cargo test --release -- --ignored`.
#[test]
#[ignore = "timed, so only meaningful in release"]
fn sliding_with_pixels_feels_instant() {
    let shapes = [
        ("Snelly", snelly(), 16),
        ("ball", build(ball(51, 50)), 50),
        ("flat", build(open_grid(50, 50)), 50),
        ("cylinder", build(cylinder(1250)), 100),
    ];
    for (name, m, limit) in shapes {
        let (seams, islands) = auto_unfold(&m);
        let sizes = pixel_sizes(&m, &islands).unwrap();
        for (step, &texel) in sizes.texels.iter().enumerate() {
            // Whatever else the computer does can only make it slower.
            let times = (0..5).map(|_| {
                let start = Instant::now();
                let l = lay_out(&m, &islands, texel).unwrap();
                let laid_out = start.elapsed();
                let t = Texels::build(&m, &seams, &l);
                (start.elapsed(), laid_out, l.size.x, owned(&t).count())
            });
            let (both, laid_out, size, pixels) = times.min().unwrap();
            let build = both - laid_out;
            println!(
                "{name}, step {step}, {size} wide, {pixels} pixels: lay_out {laid_out:?}, build {build:?}"
            );
            assert!(both < Duration::from_millis(limit), "{name}: {both:?}");
        }
    }
}
