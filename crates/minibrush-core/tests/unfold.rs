mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::time::{Duration, Instant};

use common::*;
use minibrush_core::glam::{DVec2, EulerRot, Quat, Vec3, vec3};
use minibrush_core::{Island, Model, Seams, SourceTri, auto_unfold, unfold};

fn build(tris: Vec<SourceTri>) -> Model {
    Model::build(tris, vec![])
}

fn scaled(mut tris: Vec<SourceTri>, scale: f32) -> Vec<SourceTri> {
    for t in &mut tris {
        t.pos = t.pos.map(|p| p * scale);
    }
    tris
}

fn snelly() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/snelly.glb");
    minibrush_io::open(&path).unwrap().model
}

/// A strip of `n` square cells, each turned by `fold` radians from the last.
fn ribbon(n: u32, fold: impl Fn(u32) -> f32) -> Vec<SourceTri> {
    let (mut here, mut angle) = (Vec3::ZERO, 0.0f32);
    let mut tris = Vec::new();
    for i in 0..n {
        let next = here + vec3(angle.cos(), 0.0, angle.sin());
        tris.extend(quad(here, next, next + Vec3::Y, here + Vec3::Y));
        here = next;
        angle += fold(i);
    }
    tris
}

/// Numbers no model should have, next to a sound triangle.
fn broken_numbers() -> Vec<SourceTri> {
    let (o, x, y) = (Vec3::ZERO, Vec3::X, Vec3::Y);
    vec![
        tri(o, x, vec3(f32::NAN, 0.0, 0.0)),
        tri(x, o, Vec3::INFINITY),
        tri(o, x, y),
    ]
}

/// A closed six-sided tube along Y that gets narrower towards both ends.
fn tank() -> Vec<SourceTri> {
    let rings = [(-0.75, 0.3), (-0.5, 0.5), (0.5, 0.5), (0.75, 0.3)];
    let point = |(y, r): (f32, f32), i: u32| {
        let a = std::f32::consts::TAU * (i % 6) as f32 / 6.0;
        vec3(r * a.cos(), y, -r * a.sin())
    };
    let mut tris = Vec::new();
    for i in 0..6 {
        for ends in rings.windows(2) {
            let [low, high] = [ends[0], ends[1]];
            let (a, b) = (point(low, i), point(low, i + 1));
            tris.extend(quad(a, b, point(high, i + 1), point(high, i)));
        }
        let [bottom, top] = [rings[0], rings[3]];
        tris.push(tri(
            vec3(0.0, bottom.0, 0.0),
            point(bottom, i + 1),
            point(bottom, i),
        ));
        tris.push(tri(vec3(0.0, top.0, 0.0), point(top, i), point(top, i + 1)));
    }
    tris
}

/// Two triangles back to back.
fn leaf() -> Vec<SourceTri> {
    let (a, b, c) = (Vec3::ZERO, vec3(1.0, 0.2, 0.3), vec3(0.4, 1.0, 0.1));
    vec![tri(a, b, c), tri(b, a, c)]
}

/// A flat disc of `n` triangles around its middle, which is raised by `height`.
fn fan(n: u32, height: f32) -> Vec<SourceTri> {
    let rim = |i: u32| {
        let a = std::f32::consts::TAU * (i % n) as f32 / n as f32;
        vec3(a.cos(), a.sin(), 0.0)
    };
    let middle = Vec3::Z * height;
    (0..n).map(|i| tri(middle, rim(i), rim(i + 1))).collect()
}

/// A cone so shallow that it nearly closes when flat, with a thin triangle
/// on its rim, beside where the gap is.
fn shallow_cone() -> Vec<SourceTri> {
    let mut tris = fan(6, 0.004);
    let [_, from, to] = tris[5].pos;
    tris.push(tri(to, from, from.lerp(to, 0.02) * 1.02));
    tris
}

/// A flat face with an extra corner in the middle of its lower side, and a
/// triangle below that. The third triangle fills the space along the side,
/// which is nothing but rounding once the face is turned.
fn face_with_a_sliver(turn: Quat) -> Vec<SourceTri> {
    let p = |x: f32, y: f32| turn * vec3(x, y, 0.3);
    let (a, b, c, d) = (p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0));
    let (middle, below) = (p(0.4, 0.0), p(0.5, -1.0));
    vec![
        tri(a, b, c),
        tri(a, c, d),
        tri(a, middle, b),
        tri(middle, a, below),
        tri(b, middle, below),
    ]
}

/// The first `count` triangles of a model, as if read from a file.
fn sources(m: &Model, count: usize) -> Vec<SourceTri> {
    let tris = m.tris[..count].iter().map(|t| SourceTri {
        pos: t.v.map(|v| m.positions[v as usize]),
        surface: t.surface,
        weld_group: m.faces[t.face as usize].part + 1,
    });
    tris.collect()
}

/// A model above a flat square of `size`, whose two triangles come last.
fn on_ground(m: &Model, size: f32) -> Model {
    let mut tris = sources(m, m.tris.len());
    let corner = |x: f32, z: f32| vec3(x * size, -2.0, z * size);
    tris.extend(quad(
        corner(-0.5, -0.5),
        corner(-0.5, 0.5),
        corner(0.5, 0.5),
        corner(0.5, -0.5),
    ));
    build(tris)
}

/// A grid whose corners go up and down by `height`.
fn hills(w: u32, h: u32, height: f32) -> Vec<SourceTri> {
    let mut tris = open_grid(w, h);
    let size = w.max(h) as f32;
    for t in &mut tris {
        t.pos = t.pos.map(|p| {
            let (x, y) = ((p.x * size).round(), (p.y * size).round());
            p + Vec3::Z * height * ((x * 1.3).sin() + (y * 0.9).cos()) / size
        });
    }
    tris
}

/// Triangles around one point, more of them than fit in a full turn.
fn saddle() -> Vec<SourceTri> {
    let rim = |i: u32| {
        let a = std::f32::consts::TAU * (i % 8) as f32 / 8.0;
        vec3(a.cos(), a.sin(), [1.0, -1.0][i as usize % 2])
    };
    (0..8)
        .map(|i| tri(Vec3::ZERO, rim(i), rim(i + 1)))
        .collect()
}

/// A band with half a twist, so its winding can't agree all the way round.
fn twisted_band() -> Vec<SourceTri> {
    let n = 12;
    let side = |i: u32, s: f32| {
        let a = std::f32::consts::TAU * (i % n) as f32 / n as f32;
        let s = if i == n { -s } else { s };
        let r = 1.0 + 0.3 * s * (a / 2.0).cos();
        vec3(r * a.cos(), r * a.sin(), 0.3 * s * (a / 2.0).sin())
    };
    (0..n)
        .flat_map(|i| {
            quad(
                side(i, -1.0),
                side(i + 1, -1.0),
                side(i + 1, 1.0),
                side(i, 1.0),
            )
        })
        .collect()
}

/// Triangles between random points of a small lattice: folded over, doubled,
/// flat, crossing, and many to an edge.
fn jumble(count: u32, mut seed: u32) -> Vec<SourceTri> {
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    let mut point = || vec3(next(4) as f32, next(4) as f32, next(3) as f32);
    (0..count).map(|_| tri(point(), point(), point())).collect()
}

fn models() -> Vec<(&'static str, Model)> {
    vec![
        ("cube", build(cube())),
        ("cylinder", build(cylinder(8))),
        ("ball", build(ball(6, 8))),
        ("open grid", build(open_grid(4, 4))),
        ("messy", build(messy())),
        ("Snelly", snelly()),
    ]
}

/// More models, and the usual ones at both ends of the sizes people use.
fn awkward_models() -> Vec<(String, Model)> {
    let mut out = vec![
        ("empty".into(), build(vec![])),
        ("broken numbers".into(), build(broken_numbers())),
        ("huge".into(), build(scaled(ball(6, 8), 1e30))),
        ("tiny".into(), build(scaled(ball(6, 8), 1e-30))),
        ("tank".into(), build(tank())),
        ("shallow cone".into(), build(shallow_cone())),
        ("leaf".into(), build(leaf())),
        ("saddle".into(), build(saddle())),
        ("twisted band".into(), build(twisted_band())),
        ("hills".into(), build(hills(12, 12, 0.3))),
        ("nearly flat hills".into(), build(hills(12, 12, 0.003))),
        ("long".into(), build(ribbon(1000, |_| 0.0))),
        (
            "long and folded".into(),
            build(ribbon(1000, |i| [0.7, -0.7][i as usize % 2])),
        ),
        ("long and rolled up".into(), build(ribbon(1000, |_| 0.02))),
    ];
    // In the last one, a corner lands on -0 beside one on 0.
    for seed in (0..12).chain([1624]) {
        out.push((format!("jumble {seed}"), build(jumble(80, seed))));
    }
    let shapes = [cube(), cylinder(8), ball(6, 8), open_grid(4, 4), messy()];
    for (i, shape) in shapes.into_iter().enumerate() {
        for scale in [0.001, 10_000.0] {
            let model = build(scaled(shape.clone(), scale));
            out.push((format!("shape {i} at {scale}"), model));
        }
    }
    out
}

/// Every model unfolded both ways: by itself, and with nothing cut beforehand.
fn unfolded() -> Vec<(String, Model, Seams, Vec<Island>)> {
    let usual = models().into_iter().map(|(name, m)| (name.to_string(), m));
    usual
        .chain(awkward_models())
        .flat_map(|(name, m)| {
            let (seams, islands) = auto_unfold(&m);
            let none = Seams {
                cut: vec![false; m.edges.len()],
            };
            let (free_seams, free_islands) = unfold(&m, &none);
            [
                (format!("{name}, auto"), m.clone(), seams, islands),
                (format!("{name}, unfold"), m, free_seams, free_islands),
            ]
        })
        .collect()
}

fn corners(island: &Island, i: usize) -> [DVec2; 3] {
    island.corners[i].map(|p| island.points[p as usize].as_dvec2())
}

/// Twice the area, positive when counter-clockwise.
fn turn([a, b, c]: [DVec2; 3]) -> f64 {
    (b - a).perp_dot(c - a)
}

/// The area two counter-clockwise triangles share.
fn shared_area(s: [DVec2; 3], t: [DVec2; 3]) -> f64 {
    let mut shape: Vec<DVec2> = s.iter().map(|&p| p - t[0]).collect();
    let t = t.map(|p| p - t[0]);
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        let inside = |p: DVec2| (b - a).perp_dot(p - a);
        let mut kept = Vec::new();
        for i in 0..shape.len() {
            let (p, q) = (shape[i], shape[(i + 1) % shape.len()]);
            let (dp, dq) = (inside(p), inside(q));
            if dp >= 0.0 {
                kept.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                kept.push(p + (q - p) * (dp / (dp - dq)));
            }
        }
        shape = kept;
    }
    let ends = 1..shape.len().max(2) - 1;
    ends.map(|i| turn([shape[0], shape[i], shape[i + 1]]))
        .sum::<f64>()
        / 2.0
}

fn check_no_overlaps(name: &str, islands: &[Island]) {
    for island in islands {
        // Sorted by left side, so that each only meets those that start before it ends.
        let mut tris: Vec<_> = (0..island.tris.len())
            .map(|i| {
                let t = corners(island, i);
                let xs = t.map(|p| p.x);
                (xs[0].min(xs[1]).min(xs[2]), xs[0].max(xs[1]).max(xs[2]), t)
            })
            .collect();
        tris.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (i, &(_, right, s)) in tris.iter().enumerate() {
            for &(_, _, t) in tris[i + 1..].iter().take_while(|t| t.0 < right) {
                let smaller = turn(s).min(turn(t)) / 2.0;
                let share = shared_area(s, t) / smaller;
                assert!(share <= 1e-4, "{name}: {s:?} and {t:?} share {share}");
            }
        }
    }
}

#[test]
fn every_real_triangle_is_in_one_island() {
    for (name, m, _, islands) in unfolded() {
        let mut found: Vec<u32> = islands.iter().flat_map(|i| i.tris.clone()).collect();
        found.sort();
        let real = (0..m.tris.len() as u32).filter(|&t| !m.tris[t as usize].degenerate);
        assert_eq!(found, real.collect::<Vec<_>>(), "{name}");
        // In a fixed order, and with nothing left over.
        assert!(islands.is_sorted_by_key(|i| i.tris[0]), "{name}");
        for island in &islands {
            assert!(island.tris.is_sorted(), "{name}");
            assert_eq!(island.tris.len(), island.corners.len(), "{name}");
            let used: BTreeSet<u32> = island.corners.iter().flatten().copied().collect();
            let all: BTreeSet<u32> = (0..island.points.len() as u32).collect();
            assert_eq!(used, all, "{name}");
        }
    }
}

#[test]
fn nothing_overlaps() {
    for (name, _, _, islands) in unfolded() {
        check_no_overlaps(&name, &islands);
    }
}

#[test]
fn sizes_are_true() {
    for (name, m, _, islands) in unfolded() {
        for island in &islands {
            for (i, &t) in island.tris.iter().enumerate() {
                let flat = corners(island, i);
                let real = m.tris[t as usize]
                    .v
                    .map(|v| m.positions[v as usize].as_dvec3());
                for k in 0..3 {
                    let flat = flat[k].distance(flat[(k + 1) % 3]);
                    let real = real[k].distance(real[(k + 1) % 3]);
                    assert!((flat / real - 1.0).abs() < 1e-3, "{name}: {flat} {real}");
                }
            }
        }
    }
}

#[test]
fn nothing_is_mirrored() {
    for (name, _, _, islands) in unfolded() {
        for island in &islands {
            for i in 0..island.tris.len() {
                assert!(turn(corners(island, i)) > 0.0, "{name}");
            }
        }
    }
}

#[test]
fn slivers_of_rounding_do_no_harm() {
    let mut slivers = 0;
    for i in 0..200 {
        let [x, y, z] = [0.7, 1.1, 1.9].map(|step| i as f32 * step);
        let m = build(face_with_a_sliver(Quat::from_euler(EulerRot::XYZ, x, y, z)));
        // They can come out flat or mirrored themselves, but nothing else does.
        slivers += !m.tris[2].degenerate as u32;
        let none = Seams { cut: vec![] };
        for (_, mut islands) in [auto_unfold(&m), unfold(&m, &none)] {
            if m.tris[2].degenerate {
                continue;
            }
            assert_eq!(islands.len(), 1, "{i}");
            islands[0].tris.remove(2);
            islands[0].corners.remove(2);
            for k in 0..4 {
                assert!(turn(corners(&islands[0], k)) > 0.1, "{i}");
            }
            check_no_overlaps("sliver", &islands);
        }
    }
    assert!(slivers > 100, "only {slivers} count as sound");
}

#[test]
fn seams_say_which_corners_share_a_point() {
    for (name, m, seams, islands) in unfolded() {
        assert_eq!(seams.cut.len(), m.edges.len(), "{name}");
        let mut place = vec![None; m.tris.len()];
        for (i, island) in islands.iter().enumerate() {
            for (t, corners) in island.tris.iter().zip(&island.corners) {
                place[*t as usize] = Some((i, *corners));
            }
        }
        // Groups of triangles reached without crossing a seam.
        let mut group: Vec<usize> = (0..m.tris.len()).collect();
        for (edge, cut) in m.edges.iter().zip(&seams.cut) {
            if *cut {
                continue;
            }
            let [s, t] = edge.tris[..] else {
                panic!("{name}: joined without two triangles");
            };
            let point = |t: u32, v: u32| {
                let (island, corners) = place[t as usize].unwrap();
                let k = m.tris[t as usize].v.iter().position(|&w| w == v).unwrap();
                (island, corners[k])
            };
            for v in edge.v {
                assert_eq!(point(s, v), point(t, v), "{name}");
            }
            let (from, to) = (group[s as usize], group[t as usize]);
            for g in &mut group {
                if *g == from {
                    *g = to;
                }
            }
        }
        for island in &islands {
            let groups: BTreeSet<_> = island.tris.iter().map(|&t| group[t as usize]).collect();
            assert_eq!(groups.len(), 1, "{name}: an island in pieces");
        }
        let groups: BTreeSet<_> = islands.iter().map(|i| group[i.tris[0] as usize]).collect();
        assert_eq!(groups.len(), islands.len(), "{name}: joined islands");
    }
}

#[test]
fn few_pieces() {
    let pieces = |tris| auto_unfold(&build(tris)).1.len();
    for scale in [0.001, 1.0, 10_000.0] {
        assert!(pieces(scaled(cube(), scale)) <= 2);
        assert!(pieces(scaled(cylinder(8), scale)) <= 3);
        // The lines on its ends are not edges to follow.
        assert_eq!(pieces(scaled(cylinder(4), scale)), 1);
        assert_eq!(pieces(scaled(open_grid(4, 4), scale)), 1);
    }
    assert_eq!(pieces(ribbon(1000, |_| 0.0)), 1);
    assert_eq!(pieces(ribbon(1000, |_| 0.02)), 1);
    assert_eq!(pieces(vec![]), 0);
}

/// The front and the back are each as good as a sheet of their own.
#[test]
fn a_sheet_with_a_back_is_in_few_pieces() {
    for (name, tris) in double_sided() {
        let alone = auto_unfold(&build(tris[..32].to_vec())).1.len();
        for scale in [0.001, 1.0, 10_000.0] {
            let pieces = auto_unfold(&build(scaled(tris.clone(), scale))).1.len();
            assert!(pieces <= 2 * alone, "{name}: {pieces}, not {alone} each");
            let lies_flat = name.starts_with("flat") || name.starts_with("rolled");
            assert!(pieces <= 2 || !lies_flat, "{name}: {pieces}");
        }
    }
}

/// How much of the smallest rectangle around it an island fills.
fn fill(island: &Island) -> f64 {
    let points: Vec<DVec2> = island.points.iter().map(|p| p.as_dvec2()).collect();
    let size = |way: DVec2| {
        let across = points.iter().map(|p| p.dot(way));
        across.clone().fold(f64::MIN, f64::max) - across.fold(f64::MAX, f64::min)
    };
    // Around the outline from its leftmost point, always to the point furthest
    // to the right. The smallest rectangle lies along one of these lines.
    let mut here = points[0];
    for &p in &points {
        if (p.x, p.y) < (here.x, here.y) {
            here = p;
        }
    }
    let (start, mut smallest) = (here, f64::MAX);
    for _ in 0..points.len() {
        let mut next = here;
        for &p in &points {
            let side = (next - here).perp_dot(p - here);
            let further = here.distance(p) > here.distance(next);
            if next == here || side < 0.0 || side == 0.0 && further {
                next = p;
            }
        }
        let along = (next - here).normalize();
        smallest = smallest.min(size(along) * size(along.perp()));
        here = next;
        if here == start {
            break;
        }
    }
    let area = (0..island.tris.len()).map(|i| turn(corners(island, i)) / 2.0);
    area.sum::<f64>() / smallest
}

#[test]
fn pieces_joined_over_a_fold_are_compact() {
    let mut all = models();
    all.push(("saddle", build(saddle())));
    // Rounding once made the rectangle around a piece of this look too small.
    all.push(("ball", build(ball(11, 14))));
    all.push(("hills", build(hills(12, 12, 0.3))));
    for sides in 3..40 {
        all.push(("cylinder", build(cylinder(sides))));
        all.push(("ball", build(ball(sides / 2 + 2, sides))));
    }
    for (name, m) in all {
        let (seams, islands) = auto_unfold(&m);
        let mut folded = BTreeSet::new();
        for (e, cut) in m.edges.iter().zip(&seams.cut) {
            if !cut && !e.inside_face && e.angle.to_degrees() > 2.0 {
                folded.insert(e.tris[0]);
            }
        }
        for island in &islands {
            // Flat neighbours are joined whatever the shape, but before any others.
            if island.tris.iter().any(|t| folded.contains(t)) {
                let fill = fill(island);
                assert!(fill > 0.4999, "{name}, {} triangles: {fill}", m.tris.len());
            }
        }
    }
}

#[test]
fn seams_prefer_sharp_edges() {
    let m = build(cylinder(8));
    let (seams, _) = auto_unfold(&m);
    let is_cap = |t: u32| m.tris[t as usize].normal.y.abs() > 0.5;
    for up in [1.0, -1.0] {
        let joined = m.edges.iter().zip(&seams.cut).filter(|(e, cut)| {
            let caps = e.tris.iter().filter(|&&t| is_cap(t));
            let caps: Vec<_> = caps.map(|&t| m.tris[t as usize].normal.y * up).collect();
            !**cut && caps.len() == 1 && caps[0] > 0.0
        });
        assert!(joined.count() <= 1);
    }
    // The caps themselves are whole.
    for (e, cut) in m.edges.iter().zip(&seams.cut) {
        assert!(!cut || !e.tris.iter().all(|&t| is_cap(t)));
    }
}

/// How many pairs of neighbouring long sides of [`tank`] are joined.
fn joined_sides(m: &Model, seams: &Seams) -> usize {
    let is_side = |&t: &u32| m.tris[t as usize].normal.y.abs() < 1e-3;
    let edges = m.edges.iter().zip(&seams.cut);
    let between = edges.filter(|(e, _)| e.angle > 0.1 && e.tris.iter().all(is_side));
    between.filter(|(_, cut)| !**cut).count()
}

#[test]
fn the_long_sides_of_a_tank_stay_side_by_side() {
    for scale in [1e-30, 0.001, 1.0, 10_000.0, 1e30] {
        let m = build(scaled(tank(), scale));
        let (seams, islands) = auto_unfold(&m);
        assert_eq!(islands.len(), 1, "at {scale}");
        // The sixth pair is where the ring opens.
        assert_eq!(joined_sides(&m, &seams), 5, "at {scale}");
    }
}

#[test]
fn snelly_has_few_pieces() {
    let m = snelly();
    let (_, islands) = auto_unfold(&m);
    let part = |t: u32| m.faces[m.tris[t as usize].face as usize].part as usize;
    let mut pieces = vec![0; m.part_count as usize];
    for island in &islands {
        pieces[part(island.tris[0])] += 1;
    }
    let mut tris = vec![0; m.part_count as usize];
    for t in 0..m.tris.len() as u32 {
        tris[part(t)] += 1;
    }
    // Parts have no names here, but only the tanks have 44 triangles, and only
    // the flames 14.
    for size in [44, 14] {
        let parts = tris.iter().zip(&pieces).filter(|(n, _)| **n == size);
        let pieces: Vec<i32> = parts.map(|(_, &pieces)| pieces).collect();
        assert_eq!(pieces, [1, 1], "of {size} triangles");
    }
    assert!(islands.len() <= 27, "{} pieces", islands.len());
}

/// A square wall, and a long strip on the ground that leaves it at 45 degrees.
/// In one piece, either the wall or the strip would have diagonal rows.
fn wall_and_slanted_strip() -> Vec<SourceTri> {
    let p = |x: f32, y: f32, z: f32| vec3(x, y, z);
    let (a, b) = (p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0));
    let wall = quad(a, b, p(1.0, 1.0, 0.0), p(0.0, 1.0, 0.0));
    let strip = quad(b, a, p(3.0, 0.0, 3.0), p(4.0, 0.0, 3.0));
    wall.into_iter().chain(strip).collect()
}

#[test]
fn faces_that_need_other_rows_are_cut_apart() {
    for scale in [1e-30, 0.001, 1.0, 10_000.0, 1e30] {
        let m = build(scaled(wall_and_slanted_strip(), scale));
        assert_eq!(auto_unfold(&m).1.len(), 2, "at {scale}");
        // Joining them is up to the user, though.
        let none = Seams { cut: vec![] };
        assert_eq!(unfold(&m, &none).1.len(), 1, "at {scale}");
    }
}

#[test]
fn size_changes_nothing() {
    let m = snelly();
    let seams = |scale: f32| auto_unfold(&build(scaled(sources(&m, m.tris.len()), scale))).0;
    let as_it_is = seams(1.0);
    for scale in [0.001, 0.37, 10_000.0] {
        assert!(seams(scale) == as_it_is, "at {scale}");
    }
}

#[test]
fn something_big_nearby_changes_nothing() {
    for size in [10.0, 100.0, 400.0] {
        let beside = on_ground(&snelly(), size);
        // Corners weld further apart in a bigger model, so take them from there.
        let alone = build(sources(&beside, beside.tris.len() - 2));
        let (seams, _) = auto_unfold(&alone);
        let (seams_beside, _) = auto_unfold(&beside);
        let edges = seams.cut.len();
        assert!(seams.cut == seams_beside.cut[..edges], "ground of {size}");
    }
}

#[test]
fn flat_faces_of_two_materials_stay_together() {
    let mut tris = open_grid(3, 3);
    for t in &mut tris[8..10] {
        t.surface = 1; // the middle cell
    }
    let (seams, islands) = auto_unfold(&build(tris));
    assert_eq!(islands.len(), 1);
    assert_eq!(seams.cut.iter().filter(|&&c| c).count(), 12, "only the rim");

    // The front of Snelly's eyes, with the pupil in the middle.
    let m = snelly();
    let (_, islands) = auto_unfold(&m);
    let island_of = |t: u32| islands.iter().position(|i| i.tris.contains(&t));
    let mut across = 0;
    for e in m.edges.iter().filter(|e| e.angle < 1e-3) {
        let surfaces = [0, 1].map(|k| m.tris[e.tris[k] as usize].surface);
        if surfaces[0] != surfaces[1] {
            across += 1;
            assert_eq!(island_of(e.tris[0]), island_of(e.tris[1]));
        }
    }
    assert_eq!(across, 8, "four sides of each pupil");
}

#[test]
fn same_input_same_result() {
    let result = |m: &Model| {
        let (seams, islands) = auto_unfold(m);
        let islands: Vec<_> = islands
            .into_iter()
            .map(|i| (i.tris, i.corners, i.points))
            .collect();
        (seams.cut, islands)
    };
    for (name, m) in models() {
        assert!(result(&m) == result(&m), "{name}");
    }
    assert!(result(&snelly()) == result(&snelly()));
}

/// The edges of `m` along the line halfway up a grid, left to right.
fn middle_line(m: &Model) -> Vec<usize> {
    let at = |e: usize, k: usize| m.positions[m.edges[e].v[k] as usize];
    let mut line: Vec<usize> = (0..m.edges.len())
        .filter(|&e| (0..2).all(|k| (at(e, k).y - 0.5).abs() < 1e-5))
        .collect();
    line.sort_by(|&a, &b| at(a, 0).x.total_cmp(&at(b, 0).x));
    line
}

#[test]
fn unfold_respects_cuts() {
    let m = build(open_grid(4, 4));
    let (whole, _) = auto_unfold(&m);
    let line = middle_line(&m);
    assert_eq!(line.len(), 4);
    let count = |s: &Seams| s.cut.iter().filter(|&&c| c).count();

    // One cut in the middle. Its sides still lie against each other, because
    // everything around it is joined, and it is a seam all the same.
    let mut seams = whole.clone();
    seams.cut[line[1]] = true;
    let (after, islands) = unfold(&m, &seams);
    assert_eq!(after.cut, seams.cut);
    assert_eq!(count(&after), count(&whole) + 1);
    assert_eq!(islands.len(), 1);
    assert_eq!(islands[0].points.len(), 25, "both ends are still joined");
    check_no_overlaps("one cut", &islands);

    // Two in a row: the corner between them comes apart into two points.
    seams.cut[line[2]] = true;
    let (after, islands) = unfold(&m, &seams);
    assert_eq!(after.cut, seams.cut);
    assert_eq!(islands.len(), 1);
    assert_eq!(islands[0].points.len(), 26);

    // The whole line: two pieces.
    for &e in &line {
        seams.cut[e] = true;
    }
    let (after, islands) = unfold(&m, &seams);
    assert_eq!(after.cut, seams.cut);
    assert_eq!(islands.len(), 2);
    check_no_overlaps("two halves", &islands);

    // On every model, what was cut stays cut.
    for (name, m) in models() {
        let cut: Vec<bool> = (0..m.edges.len()).map(|e| e % 3 == 0).collect();
        let (after, islands) = unfold(&m, &Seams { cut: cut.clone() });
        assert!(cut.iter().zip(&after.cut).all(|(b, a)| a >= b), "{name}");
        check_no_overlaps(name, &islands);
    }
}

#[test]
fn unfolding_its_own_seams_changes_nothing() {
    for (name, m, seams, islands) in unfolded() {
        let (again, islands_again) = unfold(&m, &seams);
        assert_eq!(seams.cut, again.cut, "{name}");
        let tris =
            |islands: &[Island]| -> Vec<_> { islands.iter().map(|i| i.tris.clone()).collect() };
        assert_eq!(tris(&islands), tris(&islands_again), "{name}");
    }
}

#[test]
fn loops_that_cannot_lie_flat_get_seams() {
    for tris in [cube(), saddle(), ball(6, 8)] {
        let m = build(tris);
        let none = Seams {
            cut: vec![false; m.edges.len()],
        };
        let (seams, islands) = unfold(&m, &none);
        let extra = m.edges.iter().zip(&seams.cut);
        assert!(extra.filter(|(e, cut)| **cut && e.tris.len() == 2).count() > 0);
        check_no_overlaps("loop", &islands);
    }
}

#[test]
fn seams_of_the_wrong_length_are_fine() {
    let m = build(open_grid(4, 4));
    let (whole, _) = auto_unfold(&m);
    // Edges with nothing said about them are not cut.
    let (seams, islands) = unfold(&m, &Seams { cut: vec![] });
    assert_eq!((seams.cut, islands.len()), (whole.cut.clone(), 1));
    let mut long = whole.clone();
    long.cut.extend([true; 50]);
    let (seams, islands) = unfold(&m, &long);
    assert_eq!((seams.cut, islands.len()), (whole.cut, 1));
}

/// Run with `cargo test --release -- --ignored`.
#[test]
#[ignore = "timed, so only meaningful in release"]
fn five_thousand_triangles_in_time() {
    let shapes = [
        ("ball", ball(51, 50)),
        ("flat", open_grid(50, 50)),
        ("hills", hills(50, 50, 0.3)),
        ("nearly flat hills", hills(50, 50, 0.003)),
        ("cylinder", cylinder(1250)),
        ("fan", fan(5000, 0.0)),
        ("jumble", jumble(5000, 1)),
    ];
    for (name, tris) in shapes {
        let m = build(tris);
        assert!(m.tris.len() >= 5000);
        let start = Instant::now();
        let (seams, islands) = auto_unfold(&m);
        let auto = start.elapsed();
        let start = Instant::now();
        let _ = unfold(&m, &seams);
        let again = start.elapsed();
        println!(
            "{name}: {} pieces, auto {auto:?}, again {again:?}",
            islands.len()
        );
        assert!(auto.max(again) < Duration::from_secs(1), "{name}");
        check_no_overlaps(name, &islands);
    }
    let m = snelly();
    let start = Instant::now();
    auto_unfold(&m);
    println!("Snelly: {:?}", start.elapsed());
}
