mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use common::*;
use minibrush_core::glam::{DMat2, DVec2, DVec3, EulerRot, Quat, Vec3, uvec2, vec2, vec3};
use minibrush_core::{Layout, Model, PixelSizes, SourceTri, auto_unfold, lay_out, pixel_sizes};

fn build(tris: Vec<SourceTri>) -> Model {
    Model::build(tris, vec![])
}

fn scaled(mut tris: Vec<SourceTri>, scale: Vec3) -> Vec<SourceTri> {
    for t in &mut tris {
        t.pos = t.pos.map(|p| p * scale);
    }
    tris
}

fn snelly() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/snelly.glb");
    minibrush_io::open(&path).unwrap().model
}

fn models() -> Vec<(String, Model)> {
    let mut out: Vec<(String, Model)> = vec![
        ("cube".into(), build(cube())),
        ("cylinder".into(), build(cylinder(8))),
        ("ball".into(), build(ball(6, 8))),
        ("open grid".into(), build(open_grid(4, 4))),
        ("messy".into(), build(messy())),
        ("Snelly".into(), snelly()),
    ];
    for scale in [0.001, 10_000.0] {
        for (i, shape) in [cube(), cylinder(8), ball(6, 8)].into_iter().enumerate() {
            let model = build(scaled(shape, Vec3::splat(scale)));
            out.push((format!("shape {i} at {scale}"), model));
        }
    }
    out
}

struct Case {
    name: String,
    m: Model,
    l: Layout,
}

/// A model at its default pixel size and at both ends of the slider.
fn laid_out(name: &str, m: &Model) -> Vec<Case> {
    at_steps(name, m, |sizes| {
        vec![0, sizes.default, sizes.texels.len() - 1]
    })
}

fn at_every_step(name: &str, m: &Model) -> Vec<Case> {
    at_steps(name, m, |sizes| (0..sizes.texels.len()).collect())
}

fn at_steps(name: &str, m: &Model, steps: impl Fn(&PixelSizes) -> Vec<usize>) -> Vec<Case> {
    let (_, islands) = auto_unfold(m);
    let sizes = pixel_sizes(m, &islands).unwrap();
    let mut steps = steps(&sizes);
    steps.dedup();
    let texels = sizes.texels;
    let case = |&step: &usize| Case {
        name: format!("{name}, step {step} of {}", texels.len()),
        m: m.clone(),
        l: lay_out(m, &islands, texels[step]).unwrap(),
    };
    steps.iter().map(case).collect()
}

fn cases() -> Vec<Case> {
    let models = models();
    models.iter().flat_map(|(n, m)| laid_out(n, m)).collect()
}

fn real_tris(m: &Model) -> impl Iterator<Item = usize> {
    (0..m.tris.len()).filter(|&t| !m.tris[t].degenerate)
}

/// The part of a triangle inside a pixel, as a polygon with no area if they
/// only touch.
fn inside_pixel(tri: [DVec2; 3], x: i32, y: i32) -> Vec<DVec2> {
    let mut shape = tri.to_vec();
    let (lo, hi) = (DVec2::new(x as f64, y as f64), DVec2::splat(1.0));
    for (way, limit) in [
        (DVec2::X, lo.x),
        (DVec2::Y, lo.y),
        (-DVec2::X, -lo.x - hi.x),
        (-DVec2::Y, -lo.y - hi.y),
    ] {
        let depth = |p: DVec2| p.dot(way) - limit;
        let mut kept = Vec::new();
        for i in 0..shape.len() {
            let (p, q) = (shape[i], shape[(i + 1) % shape.len()]);
            let (dp, dq) = (depth(p), depth(q));
            if dp > 0.0 {
                kept.push(p);
            }
            if (dp > 0.0) != (dq > 0.0) {
                kept.push(p + (q - p) * (dp / (dp - dq)));
            }
        }
        shape = kept;
    }
    shape
}

/// Every pixel a triangle shows any of, with that part of it.
fn touched(l: &Layout, t: usize) -> Vec<([i32; 2], Vec<DVec2>)> {
    let tri = l.uv[t].map(|p| p.as_dvec2());
    let lo = tri[0].min(tri[1]).min(tri[2]).floor().as_ivec2();
    let hi = tri[0].max(tri[1]).max(tri[2]).ceil().as_ivec2();
    let all = (lo.y..hi.y).flat_map(|y| (lo.x..hi.x).map(move |x| [x, y]));
    all.map(|[x, y]| ([x, y], inside_pixel(tri, x, y)))
        .filter(|(_, shape)| !shape.is_empty())
        .collect()
}

#[test]
fn pieces_never_touch() {
    let mut models = models();
    models.push(("tiny pieces".into(), build(big_and_tiny(500, 1.0, 1.0))));
    let all = models.iter().flat_map(|(n, m)| at_every_step(n, m));
    for Case { name, m, l } in all {
        let mut owner = BTreeMap::new();
        for t in real_tris(&m) {
            for (pixel, _) in touched(&l, t) {
                let [x, y] = pixel;
                let inside = x >= 0 && y >= 0 && x < l.size.x as i32 && y < l.size.y as i32;
                assert!(inside, "{name}: outside at {pixel:?}");
                let before = *owner.entry(pixel).or_insert(l.island[t]);
                assert_eq!(before, l.island[t], "{name}: both at {pixel:?}");
            }
        }
        for (&[x, y], island) in &owner {
            for (dx, dy) in [(1, 0), (-1, 1), (0, 1), (1, 1)] {
                let beside = owner.get(&[x + dx, y + dy]).unwrap_or(island);
                assert_eq!(beside, island, "{name}: no gap at {x}, {y}");
            }
        }
    }
}

/// Edges are drawn a hair inside the pixels they end at. Right on the line,
/// rounding could show the empty pixel next door.
#[test]
fn edges_stay_off_the_line() {
    let m = build(open_grid(1, 1));
    let (_, islands) = auto_unfold(&m);
    let l = lay_out(&m, &islands, 1.0 / 8.0).unwrap();
    for p in l.uv.iter().flatten().flat_map(|p| p.to_array()) {
        assert!((p - p.round()).abs() == 1.0 / 32.0, "{p}");
    }
}

#[test]
fn every_face_gets_a_pixel() {
    for Case { name, m, l } in cases() {
        for t in real_tris(&m) {
            let [a, b, c] = l.uv[t];
            let (lo, hi) = (a.min(b).min(c).floor(), a.max(b).max(c).ceil());
            assert!((hi - lo).min_element() >= 1.0, "{name}: triangle {t}");
        }
    }
}

/// The real length of a side of a triangle or face, in pixels.
fn length(m: &Model, l: &Layout, a: u32, b: u32) -> f64 {
    let [a, b] = [a, b].map(|v| m.positions[v as usize].as_dvec3());
    a.distance(b) / l.texel as f64
}

/// Where the corners of a face are in the layout.
fn face_uv(m: &Model, l: &Layout, f: usize) -> Vec<DVec2> {
    let face = &m.faces[f];
    let find = |&v: &u32| {
        face.tris.iter().find_map(|&t| {
            let k = m.tris[t as usize].v.iter().position(|&w| w == v)?;
            Some(l.uv[t as usize][k].as_dvec2())
        })
    };
    face.corners.iter().map(|v| find(v).unwrap()).collect()
}

/// The faces whose sides are all at least 4 pixels long.
fn big_faces(m: &Model, l: &Layout) -> Vec<usize> {
    let big = |f: &usize| {
        let (tris, c) = (&m.faces[*f].tris, &m.faces[*f].corners);
        !m.tris[tris[0] as usize].degenerate
            && (0..c.len()).all(|k| length(m, l, c[k], c[(k + 1) % c.len()]) >= 4.0)
    };
    (0..m.faces.len()).filter(big).collect()
}

fn is_squarish(m: &Model, f: usize) -> bool {
    let c: Vec<DVec3> = m.faces[f]
        .corners
        .iter()
        .map(|&v| m.positions[v as usize].as_dvec3())
        .collect();
    let square = |k: usize| {
        let (before, after) = (c[(k + 3) % 4] - c[k], c[(k + 1) % 4] - c[k]);
        (before.angle_between(after).to_degrees() - 90.0).abs() <= 5.0
    };
    c.len() == 4 && (0..4).all(square)
}

/// How many squarish faces at least 4 pixels wide have all sides along rows
/// and columns, and how many don't. Those turned by more than 5 degrees from
/// the grid come last. Pieces can't be stretched, so when one bends round a
/// corner, not all of its faces can lie along the grid.
fn squares(m: &Model, l: &Layout) -> [usize; 3] {
    let mut counts = [0; 3];
    for f in big_faces(m, l) {
        if !is_squarish(m, f) {
            continue;
        }
        let uv = face_uv(m, l, f);
        let sides = [0, 1, 2, 3].map(|k| (uv[(k + 1) % 4] - uv[k]).abs());
        let slope = |s: &DVec2| s.min_element() / s.max_element();
        counts[if sides.iter().all(|s| s.min_element() < 0.1) {
            0
        } else if sides.iter().all(|s| slope(s) < 5f64.to_radians().tan()) {
            1
        } else {
            2
        }] += 1;
    }
    counts
}

#[test]
fn straight_edges_follow_the_grid() {
    let mut on_grid = 0;
    for Case { name, m, l } in cases() {
        let counts = squares(&m, &l);
        if name.contains("Snelly") {
            // A corner stays off the grid where moving it would stretch a face
            // too far.
            let [_, off, turned] = counts;
            assert!(off <= 1 && turned == 0, "{name}: {counts:?}");
        } else {
            assert_eq!(counts[1..], [0, 0], "{name}");
        }
        on_grid += counts[0];
    }
    assert!(on_grid > 100, "only {on_grid}");
}

/// How many degrees the pixel rows on a triangle are off `way`, which lies
/// along it. Rows and columns are the same here, so this is at most 45.
fn off_grid(m: &Model, l: &Layout, t: usize, way: DVec3) -> f64 {
    let [a, b, c] = m.tris[t].v.map(|v| m.positions[v as usize].as_dvec3());
    let [p, q, r] = l.uv[t].map(|p| p.as_dvec2());
    let (s, t) = (b - a, c - a);
    // `way` as a mix of two sides, and the same mix in the texture.
    let mix = DMat2::from_cols_array(&[s.dot(s), s.dot(t), s.dot(t), t.dot(t)]).inverse()
        * DVec2::new(s.dot(way), t.dot(way));
    let there = ((q - p) * mix.x + (r - p) * mix.y).abs();
    let turned = there.min_element().atan2(there.max_element());
    turned.to_degrees()
}

#[test]
fn rows_follow_the_ends_of_a_tube() {
    for Case { name, m, l } in laid_out("tube", &build(cylinder(8))) {
        for up in [1.0, -1.0] {
            let rim = m.edges.iter().filter_map(|e| {
                let is_end = |&&t: &&u32| m.tris[t as usize].normal.y * up > 0.5;
                let ends: Vec<_> = e.tris.iter().filter(is_end).collect();
                let [&t] = ends[..] else { return None };
                let [a, b] = e.v.map(|v| m.positions[v as usize].as_dvec3());
                Some(off_grid(&m, &l, t as usize, b - a))
            });
            // An octagon has sides every 45 degrees, so rows can only follow
            // every other one.
            let along = rim.filter(|&off| off <= 5.0).count();
            assert_eq!(along, 4, "{name}");
        }
    }
}

/// The sides of the shell are octagons with a spiral on them. A stripe across
/// one has to be straight, and look the same from the left and the right.
#[test]
fn rows_are_level_on_the_sides_of_the_shell() {
    let m = snelly();
    let part = |t: usize| m.faces[m.tris[t].face as usize].part as usize;
    let mut tris = vec![0; m.part_count as usize];
    for t in 0..m.tris.len() {
        tris[part(t)] += 1;
    }
    let area = |t: usize| {
        let [a, b, c] = m.tris[t].v.map(|v| m.positions[v as usize].as_dvec3());
        (b - a).cross(c - a).length() / 2.0
    };
    for Case { name, m, l } in laid_out("Snelly", &m).into_iter().skip(1) {
        for side in [1.0, -1.0] {
            let (mut level, mut all) = (0.0, 0.0);
            for t in real_tris(&m) {
                let normal = m.tris[t].normal.as_dvec3();
                // Parts have no names here, but only the shell has 152 triangles.
                if tris[part(t)] == 152 && normal.x * side > 0.95 {
                    all += area(t);
                    if off_grid(&m, &l, t, DVec3::Y.cross(normal)) <= 10.0 {
                        level += area(t);
                    }
                }
            }
            assert!(level > 0.95 * all, "{name}: {level:.2} of {all:.2}");
        }
    }
}

/// A sliver between a face and its neighbour, far too thin to see, can turn
/// over when its corners are moved. That has to be fine.
#[test]
fn slivers_do_not_stop_the_rest() {
    let mut slivers = 0;
    for i in 0..50 {
        let [x, y, z] = [0.7, 1.1, 1.9].map(|step| i as f32 * step);
        let turn = Quat::from_euler(EulerRot::XYZ, x, y, z);
        let p = |x: f32, y: f32| turn * vec3(x, y, 0.3);
        let (a, b, c, d) = (p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0));
        let (middle, below) = (p(0.4, 0.0), p(0.5, -1.0));
        let mut tris = quad(a, b, c, d).to_vec();
        tris.push(tri(a, middle, b));
        tris.push(tri(middle, a, below));
        tris.push(tri(b, middle, below));
        let m = build(tris);
        slivers += !m.tris[2].degenerate as u32;
        for Case { name, m, l } in laid_out("sliver", &m) {
            assert_eq!(squares(&m, &l), [1, 0, 0], "{name}, turn {i}");
        }
    }
    assert!(slivers > 20, "only {slivers} count as sound");
}

/// Faces narrower than a pixel must not be squeezed to nothing.
#[test]
fn small_faces_are_not_lost() {
    let one = scaled(open_grid(1, 1), Vec3::splat(1.0 / 40.0));
    for tris in [open_grid(40, 40), one] {
        let m = build(tris);
        let (_, islands) = auto_unfold(&m);
        for cells in [0.3, 0.5, 0.8, 1.3] {
            let l = lay_out(&m, &islands, 1.0 / 40.0 / cells).unwrap();
            for (t, uv) in l.uv.iter().enumerate() {
                let [a, b, c] = uv.map(|p| p.as_dvec2());
                let share = -(b - a).perp_dot(c - a) / (cells * cells) as f64;
                assert!(share > 0.2, "{cells}: triangle {t}, {share}");
            }
        }
    }
}

#[test]
fn small_pieces_go_inside_rings() {
    let at = |x: f32, y: f32| vec3(x, y, 0.0);
    let mut tris = Vec::new();
    // A frame 14 pixels wide, and a square of 8 that fits in its hole.
    for k in 0..4 {
        let turn = Quat::from_rotation_z(k as f32 * std::f32::consts::FRAC_PI_2);
        let [a, b, c, d] = [at(-7.0, -7.0), at(7.0, -7.0), at(6.0, -6.0), at(-6.0, -6.0)];
        tris.extend(quad(turn * a, turn * b, turn * c, turn * d));
    }
    let up = Vec3::Z * 5.0;
    let [a, b, c, d] = [at(0.0, 0.0), at(8.0, 0.0), at(8.0, 8.0), at(0.0, 8.0)].map(|p| p + up);
    tris.extend(quad(a, b, c, d));
    let m = build(tris);
    let (_, islands) = auto_unfold(&m);
    assert_eq!(islands.len(), 2);
    let l = lay_out(&m, &islands, 1.0).unwrap();
    assert_eq!(l.size, uvec2(16, 16));
}

/// If two parts of a piece that are far apart on the model share a pixel, one
/// click colours both.
#[test]
fn a_pixel_shows_only_one_place() {
    for Case { name, m, l } in cases() {
        let mut places: BTreeMap<[i32; 2], Vec<DVec3>> = BTreeMap::new();
        for t in real_tris(&m) {
            let [a, b, c] = l.uv[t].map(|p| p.as_dvec2());
            let real = m.tris[t].v.map(|v| m.positions[v as usize].as_dvec3());
            let whole = (b - a).perp_dot(c - a);
            for (pixel, shape) in touched(&l, t) {
                places
                    .entry(pixel)
                    .or_default()
                    .extend(shape.iter().map(|&p| {
                        let (v, w) = ((p - a).perp_dot(c - a), (b - a).perp_dot(p - a));
                        real[0] + ((real[1] - real[0]) * v + (real[2] - real[0]) * w) / whole
                    }));
            }
        }
        // Across a flat pixel it is 1.4. One on Snelly's shell has 5 at the
        // finest size, which is still next to nothing there.
        let limit = if name.contains("step 8") { 6.0 } else { 2.5 };
        for (pixel, places) in places {
            let far = |p: &DVec3| places.iter().map(|q| p.distance(*q)).fold(0.0, f64::max);
            let far = places.iter().map(far).fold(0.0, f64::max) / l.texel as f64;
            assert!(far < limit, "{name}: {far} at {pixel:?}");
        }
    }
}

/// Returns how many faces there were to check.
fn check_even(name: &str, m: &Model, l: &Layout) -> usize {
    let faces = big_faces(m, l);
    for &f in &faces {
        let uv = face_uv(m, l, f);
        let c = &m.faces[f].corners;
        for k in 0..c.len() {
            let j = (k + 1) % c.len();
            let share = uv[k].distance(uv[j]) / length(m, l, c[k], c[j]);
            assert!((share - 1.0).abs() < 0.25, "{name}: face {f}, {share}");
        }
    }
    faces.len()
}

#[test]
fn pixels_are_even() {
    for Case { name, m, l } in cases() {
        check_even(&name, &m, &l);
    }
}

/// How far the pixels on a triangle are from the size they should have, in the
/// direction where that is most, as a share. With it, how thick the triangle
/// is, in pixels.
fn stretch(m: &Model, l: &Layout, t: usize) -> [f64; 2] {
    let [a, b, c] = m.tris[t].v.map(|v| m.positions[v as usize].as_dvec3());
    let (s, u) = ((b - a) / l.texel as f64, (c - a) / l.texel as f64);
    let along = s.normalize();
    let flat = DMat2::from_cols(
        DVec2::new(s.length(), 0.0),
        DVec2::new(u.dot(along), u.cross(along).length()),
    );
    let [p, q, r] = l.uv[t].map(|p| p.as_dvec2());
    let to = DMat2::from_cols(q - p, r - p) * flat.inverse();
    // The squares of the most and the least that any direction is stretched.
    let square = to.transpose() * to;
    let middle = (square.x_axis.x + square.y_axis.y) / 2.0;
    let spread = (middle * middle - square.determinant()).max(0.0).sqrt();
    let most = (middle + spread).sqrt() - 1.0;
    let least = 1.0 - (middle - spread).max(0.0).sqrt();
    let longest = s.length().max(u.length()).max(s.distance(u));
    [most.max(least), flat.determinant() / longest]
}

/// Sides can keep their length while a triangle leans over or gets flatter.
#[test]
fn thick_triangles_are_not_stretched() {
    let mut models = models();
    for scale in [
        vec3(0.3, 1.0, 2.0),
        vec3(2.0, 0.4, 1.0),
        vec3(1.0, 3.0, 0.5),
    ] {
        let m = build(scaled(ball(7, 9), scale));
        models.push((format!("ball stretched by {scale}"), m));
    }
    let mut seen = 0;
    for (name, m) in models {
        for Case { name, m, l } in at_every_step(&name, &m) {
            for t in real_tris(&m) {
                let [stretch, thickness] = stretch(&m, &l, t);
                if thickness >= 4.0 {
                    seen += 1;
                    assert!(stretch <= 0.25, "{name}: triangle {t}, {stretch}");
                }
            }
        }
    }
    assert!(seen > 3000, "only {seen}");
}

#[test]
fn uneven_object_scale_is_even() {
    let m = build(scaled(cube(), vec3(3.0, 1.0, 1.0)));
    for Case { name, m, l } in laid_out("long cube", &m) {
        let checked = check_even(&name, &m, &l);
        assert!(checked == 6 || name.contains("step 0"), "{name}");
    }
}

#[test]
fn default_is_64() {
    let m = snelly();
    let (_, islands) = auto_unfold(&m);
    let sizes = pixel_sizes(&m, &islands).unwrap();
    let l = lay_out(&m, &islands, sizes.texels[sizes.default]).unwrap();
    assert_eq!(l.size, uvec2(64, 64));
}

#[test]
fn sliding_finer_never_shrinks() {
    for (name, m) in models() {
        let (_, islands) = auto_unfold(&m);
        let sizes = pixel_sizes(&m, &islands).unwrap();
        assert!(sizes.texels.is_sorted_by(|a, b| a > b), "{name}");
        let size = |&texel: &f32| lay_out(&m, &islands, texel).unwrap().size;
        let sides: Vec<_> = sizes.texels.iter().map(size).collect();
        assert!(sides.is_sorted_by_key(|s| s.x), "{name}: {sides:?}");
        for s in sides {
            assert_eq!(s.x, s.y, "{name}");
            assert!([16, 32, 64, 128, 256].contains(&s.x), "{name}: {s}");
        }
    }
}

/// A large square, and tiny loose triangles above it.
fn big_and_tiny(count: u32, wide: f32, high: f32) -> Vec<SourceTri> {
    let at = |x: f32, y: f32| vec3(x, y, 0.0);
    let mut tris = quad(at(0., 0.), at(100., 0.), at(100., 100.), at(0., 100.)).to_vec();
    for i in 0..count {
        let a = vec3((i % 100) as f32 * wide, (i / 100) as f32 * high, 5.0) * 1.5;
        tris.push(tri(a, a + Vec3::X * wide, a + Vec3::Y * high));
    }
    tris
}

/// At chunky sizes, each of them needs one pixel and no more.
#[test]
fn tiny_pieces_take_little_room() {
    for (count, wide, high, side, finest) in [
        (500, 1.0, 1.0, 64, 3.0),
        (900, 1.0, 1.0, 64, 5.0),
        (400, 0.3, 8.0, 64, 7.0),
        (3000, 1.0, 1.0, 128, 5.0),
        (7500, 0.3, 0.3, 256, 5.0),
    ] {
        let name = format!("{count} of {wide} x {high}");
        let m = build(big_and_tiny(count, wide, high));
        let (_, islands) = auto_unfold(&m);
        assert_eq!(islands.len(), count as usize + 1);
        let sizes = pixel_sizes(&m, &islands).expect(&name);
        let texel = sizes.texels[sizes.default];
        let l = lay_out(&m, &islands, texel).unwrap();
        println!("{name}: {texel} on {}", l.size);
        assert_eq!(l.size.x, side, "{name}");
        assert!(texel <= finest, "{name}: {texel}");
    }
}

/// With a gap around each, 128 x 128 pixels fit into 256 x 256.
#[test]
fn too_detailed_only_when_it_is() {
    for (count, fits) in [(16_383, true), (16_384, false)] {
        let m = build(big_and_tiny(count, 0.5, 0.5));
        let (_, islands) = auto_unfold(&m);
        let sizes = pixel_sizes(&m, &islands);
        assert_eq!(sizes.is_ok(), fits, "{count}");
        if let Ok(sizes) = sizes {
            for texel in sizes.texels {
                assert!(lay_out(&m, &islands, texel).is_some(), "{texel}");
            }
        }
    }
}

#[test]
fn too_detailed_is_an_error() {
    let apart = |i: u32| {
        let at = vec3((i % 300) as f32, (i / 300) as f32, 0.0) * 2.0;
        tri(at, at + Vec3::X, at + Vec3::Y)
    };
    let m = build((0..70_000).map(apart).collect());
    let (_, islands) = auto_unfold(&m);
    assert_eq!(islands.len(), 70_000);
    let error = pixel_sizes(&m, &islands).expect_err("no room");
    assert_eq!(
        error.to_string(),
        "This model has too many faces for a pixel art texture. Try a simpler version of it."
    );
}

#[test]
fn same_input_same_result() {
    for (name, m) in models() {
        let result = || {
            let (_, islands) = auto_unfold(&m);
            let sizes = pixel_sizes(&m, &islands).unwrap();
            let each = sizes.texels.iter().map(|&t| lay_out(&m, &islands, t));
            let each: Vec<_> = each.map(|l| l.unwrap()).collect();
            (sizes.default, sizes.texels, each)
        };
        assert!(result() == result(), "{name}");
    }
}

/// Text painted on a model has to read the right way round on the map, where y
/// points down.
#[test]
fn nothing_is_mirrored() {
    let mut seen = 0;
    for Case { name, m, l } in cases() {
        for t in real_tris(&m) {
            let [a, b, c] = l.uv[t].map(|p| p.as_dvec2());
            let longest = a.distance(b).max(b.distance(c)).max(c.distance(a));
            // Seen as a picture, with y down, counter-clockwise is negative.
            let height = -(b - a).perp_dot(c - a) / longest;
            assert!(height > -0.05, "{name}: triangle {t}, {height}");
            seen += (height > 0.1) as u32;
        }
    }
    assert!(seen > 1000);
}

#[test]
fn nothing_to_paint_is_fine() {
    let flat = tri(Vec3::ZERO, Vec3::X * 0.5, Vec3::X);
    for tris in [vec![], vec![flat]] {
        let m = build(tris);
        let (_, islands) = auto_unfold(&m);
        let sizes = pixel_sizes(&m, &islands).unwrap();
        let l = lay_out(&m, &islands, sizes.texels[sizes.default]).unwrap();
        assert_eq!(l.uv.len(), m.tris.len());
        let inside = |p: &minibrush_core::glam::Vec2| {
            p.cmpge(vec2(0.0, 0.0)).all() && p.cmplt(l.size.as_vec2()).all()
        };
        assert!(l.uv.iter().flatten().all(inside));
    }
}

#[test]
fn pixel_sizes_that_make_no_sense_do_not_fit() {
    let m = build(cube());
    let (_, islands) = auto_unfold(&m);
    for texel in [0.0, -1.0, f32::NAN, 1e-6, 1e-30] {
        assert!(lay_out(&m, &islands, texel).is_none(), "{texel}");
    }
}

/// Run with `cargo test --release -- --ignored`.
#[test]
#[ignore = "timed, so only meaningful in release"]
fn sliding_feels_instant() {
    let shapes = [
        ("Snelly", snelly()),
        ("ball", build(ball(51, 50))),
        ("flat", build(open_grid(50, 50))),
        ("cylinder", build(cylinder(1250))),
    ];
    for (name, m) in shapes {
        let (_, islands) = auto_unfold(&m);
        let start = Instant::now();
        let sizes = pixel_sizes(&m, &islands).unwrap();
        let choosing = start.elapsed();
        let mut slowest = Duration::ZERO;
        for &texel in &sizes.texels {
            let start = Instant::now();
            lay_out(&m, &islands, texel).unwrap();
            slowest = slowest.max(start.elapsed());
        }
        println!("{name}: pixel_sizes {choosing:?}, lay_out up to {slowest:?}");
        assert!(slowest < Duration::from_millis(100), "{name}");
        assert!(choosing < Duration::from_secs(1), "{name}");
    }
}
