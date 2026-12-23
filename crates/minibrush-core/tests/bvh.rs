mod common;

use std::f32::consts::FRAC_PI_2;

use common::*;
use minibrush_core::bvh::{Bvh, Hit};
use minibrush_core::glam::{DMat4, DVec3, Mat4, Quat, Vec3, vec3};
use minibrush_core::{MeshCopy, Model};

/// Rays from around the origin towards points near it, always the same ones.
fn rays(count: usize, reach: f32) -> Vec<(Vec3, Vec3)> {
    let mut state = 1u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let mut point = |size: f32| (vec3(next(), next(), next()) * 2.0 - 1.0) * size;
    (0..count)
        .map(|_| {
            let origin = point(1.0).normalize() * 3.0 * reach;
            (origin, point(reach) - origin)
        })
        .collect()
}

/// Where the mesh is drawn: once as it is, and once for each copy.
fn places(m: &Model) -> Vec<MeshCopy> {
    let mut all = vec![MeshCopy {
        surfaces: 0..u32::MAX,
        transform: Mat4::IDENTITY,
    }];
    all.extend(m.copies.iter().cloned());
    all
}

/// The nearest hit found the slow way: its triangle, distance and place.
fn check_everything(m: &Model, origin: Vec3, dir: Vec3) -> Option<(u32, f64, DMat4)> {
    let (o, d) = (origin.as_dvec3(), dir.as_dvec3().normalize());
    let mut best: Option<(u32, f64, DMat4)> = None;
    for place in places(m) {
        let to_world = place.transform.as_dmat4();
        for (i, t) in m.tris.iter().enumerate() {
            if t.degenerate || !place.surfaces.contains(&t.surface) {
                continue;
            }
            let [a, b, c] =
                t.v.map(|v| to_world.transform_point3(m.positions[v as usize].as_dvec3()));
            let (ab, ac) = (b - a, c - a);
            let n = ab.cross(ac);
            let distance = n.dot(a - o) / n.dot(d);
            let p = o + d * distance - a;
            let u = p.cross(ac).dot(n) / n.dot(n);
            let v = ab.cross(p).dot(n) / n.dot(n);
            let nearer = best.is_none_or(|(_, least, _)| distance < least);
            if distance >= 0.0 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && nearer {
                best = Some((i as u32, distance, to_world));
            }
        }
    }
    best
}

/// The point on the base triangle that a hit names.
fn point(m: &Model, hit: &Hit) -> DVec3 {
    let v = m.tris[hit.tri as usize].v;
    (0..3)
        .map(|k| m.positions[v[k] as usize].as_dvec3() * hit.bary[k] as f64)
        .sum()
}

/// Casts every ray both ways, and returns how many of them hit.
fn compare(m: &Model, rays: &[(Vec3, Vec3)]) -> usize {
    let bvh = Bvh::build(m);
    let mut hits = 0;
    for &(origin, dir) in rays {
        let hit = bvh.cast(m, origin, dir);
        let expected = check_everything(m, origin, dir);
        assert_eq!(hit.is_some(), expected.is_some(), "{origin} {dir}");
        let (Some(hit), Some((tri, distance, to_world))) = (hit, expected) else {
            continue;
        };
        hits += 1;
        assert_eq!(hit.tri, tri);
        assert!((hit.distance as f64 - distance).abs() < 1e-5 * distance);
        // The place on the base triangle, moved to the copy, is on the ray.
        let there = to_world.transform_point3(point(m, &hit));
        let on_ray = origin.as_dvec3() + dir.as_dvec3().normalize() * distance;
        assert!(there.abs_diff_eq(on_ray, 1e-5), "{there} {on_ray}");
    }
    hits
}

fn copy(transform: Mat4) -> MeshCopy {
    MeshCopy {
        surfaces: 0..1,
        transform,
    }
}

#[test]
fn cast_agrees_with_checking_every_triangle() {
    let m = Model::build(ball(12, 16), vec![]);
    let hits = compare(&m, &rays(500, 0.7));
    assert!((150..450).contains(&hits), "{hits}");
}

#[test]
fn copies_are_hit_too() {
    let turn = Quat::from_euler(Default::default(), 0.4, 1.1, -0.7);
    let copies = vec![
        copy(Mat4::from_translation(vec3(1.5, 0.0, 0.0))),
        // Mirrored.
        copy(Mat4::from_scale_rotation_translation(
            vec3(-1.0, 1.0, 1.0),
            turn,
            vec3(-1.5, 0.2, 0.0),
        )),
        // Uneven, big and mirrored.
        copy(Mat4::from_scale_rotation_translation(
            vec3(0.3, -2.0, 1.4),
            turn,
            vec3(0.0, 0.5, 1.8),
        )),
        // Tiny.
        copy(Mat4::from_scale_rotation_translation(
            Vec3::splat(0.2),
            turn,
            vec3(0.0, -1.2, 0.0),
        )),
    ];
    let m = Model::build(ball(6, 8), copies);
    let hits = compare(&m, &rays(2000, 2.0));
    assert!(hits > 300, "{hits}");

    // Each place is hit on its own.
    let bvh = Bvh::build(&m);
    for place in places(&m) {
        let centre = place.transform.transform_point3(Vec3::ZERO);
        let origin = centre + vec3(0.0, 0.0, 20.0);
        let hit = bvh.cast(&m, origin, centre + vec3(0.01, 0.02, 0.0) - origin);
        assert!(hit.unwrap().distance < 20.0);
    }
}

#[test]
fn a_copy_has_only_its_own_surfaces() {
    let mut tris = cube();
    let mut other = cube();
    for t in &mut other {
        t.pos = t.pos.map(|p| p + vec3(0.0, 5.0, 0.0));
        t.surface = 1;
    }
    tris.extend(other);
    let copies = vec![MeshCopy {
        surfaces: 1..2,
        transform: Mat4::from_translation(vec3(10.0, 0.0, 0.0)),
    }];
    let m = Model::build(tris, copies);
    let bvh = Bvh::build(&m);
    let down = |x: f32, y: f32| bvh.cast(&m, vec3(x, y, 9.0), Vec3::NEG_Z);
    assert!(down(0.4, 0.3).unwrap().tri < 12);
    let base = down(0.4, 5.3).unwrap();
    assert!(base.tri >= 12);
    assert_eq!(down(10.4, 5.3).unwrap().tri, base.tri);
    assert!(down(10.4, 0.3).is_none());
}

#[test]
fn doubled_faces_hit_the_side_facing_you() {
    // The same three corners, starting from each of them, both ways round.
    let (a, b, c) = (
        vec3(0.1, 0.2, 0.3),
        vec3(1.3, 0.1, -0.2),
        vec3(0.2, 0.9, 0.4),
    );
    let fronts = [tri(a, b, c), tri(b, c, a), tri(c, a, b)];
    let backs = [tri(a, c, b), tri(c, b, a), tri(b, a, c)];
    let turn = Quat::from_euler(Default::default(), 0.4, 1.1, -0.7);
    let transforms = [
        Mat4::IDENTITY,
        Mat4::from_rotation_translation(turn, vec3(5.0, 0.0, 0.0)),
        // Mirrored: these swap the winding, but not which side is the front.
        Mat4::from_scale(vec3(-1.0, 1.0, 1.0)) * Mat4::from_translation(vec3(5.0, 0.0, 0.0)),
        Mat4::from_scale_rotation_translation(vec3(1.0, -3.0, 0.5), turn, vec3(0.0, 9.0, 0.0)),
    ];
    for front in fronts {
        for back in backs {
            for doubled in [vec![front, back], vec![back, front]] {
                let copies = transforms[1..].iter().map(|&t| copy(t)).collect();
                let m = Model::build(doubled, copies);
                let bvh = Bvh::build(&m);
                for transform in transforms {
                    for origin in [vec3(0.3, 0.6, 7.0), vec3(0.7, 0.1, -6.0)] {
                        for share in [0.2, 0.45, 0.7] {
                            // Aimed from the mesh's own space, where normals are plain.
                            let target = a.lerp(b, share).lerp(c, 0.3);
                            let [from, to] =
                                [origin, target].map(|p| transform.transform_point3(p));
                            let hit = bvh.cast(&m, from, to - from).unwrap();
                            let normal = m.tris[hit.tri as usize].normal;
                            assert!(normal.dot(target - origin) < 0.0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_single_face_is_hit_from_behind() {
    let m = Model::build(vec![tri(Vec3::ZERO, Vec3::X, Vec3::Y)], vec![]);
    let bvh = Bvh::build(&m);
    for z in [2.0, -2.0] {
        let hit = bvh.cast(&m, vec3(0.2, 0.3, z), vec3(0.0, 0.0, -z)).unwrap();
        assert_eq!(hit.distance, 2.0);
        for (got, expected) in hit.bary.iter().zip([0.5, 0.2, 0.3]) {
            assert!((got - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn rays_never_slip_between_triangles() {
    let turned = Mat4::from_rotation_translation(
        Quat::from_euler(Default::default(), 0.4, 1.1, -0.7),
        vec3(0.0, 0.0, 5.0),
    );
    // The model is flat, and so are its boxes.
    let m = Model::build(open_grid(6, 6), vec![copy(turned)]);
    let bvh = Bvh::build(&m);
    // Corners, edges and diagonals, away from the outline.
    for y in 2..=10 {
        for x in 2..=10 {
            let p = vec3(x as f32 / 12.0, y as f32 / 12.0, 0.0);
            let straight = bvh.cast(&m, p + Vec3::NEG_Z, Vec3::Z).unwrap();
            assert_eq!(straight.distance, 1.0);
            let from = vec3(0.3, 0.7, -2.0);
            assert!(bvh.cast(&m, from, p - from).is_some());
            let [from, p] = [from, p].map(|p| turned.transform_point3(p));
            assert!(bvh.cast(&m, from, p - from).is_some());
        }
    }
}

#[test]
fn a_face_seen_edge_on_is_not_hit_from_beside_it() {
    // Whole numbers, so that rays in its plane are there exactly.
    let (a, u, v) = (Vec3::X * 6.0, vec3(-6.0, 3.0, 0.0), vec3(-6.0, 0.0, 2.0));
    // Two far off, to make the box around it bigger.
    let speck = |p: Vec3| tri(p, p + Vec3::X, p + Vec3::Y);
    let tris = vec![
        tri(a, a + u, a + v),
        speck(Vec3::splat(-30.0)),
        speck(Vec3::splat(30.0)),
    ];
    let m = Model::build(tris, vec![]);
    let bvh = Bvh::build(&m);
    for i in 0..60 {
        for along in [v - u, u + v, u, v * 3.0 - u] {
            // Outside each side of it, by a little or a lot.
            let past = 0.25 + i as f32 * 0.125;
            for beside in [(1.0 + past, 0.0), (0.0, 1.0 + past), (-past, -past)] {
                let from = a + u * beside.0 + v * beside.1;
                for dir in [along, -along] {
                    let hit = bvh.cast(&m, from, dir);
                    let Some(hit) = hit else { continue };
                    // Then it runs into the triangle's side.
                    let there = from + dir.normalize() * hit.distance;
                    let named = point(&m, &hit).as_vec3();
                    assert!(named.abs_diff_eq(there, 1e-3), "{from} {dir} {hit:?}");
                }
            }
        }
    }
}

#[test]
fn distance_is_in_world_units() {
    let copies = vec![copy(Mat4::from_scale_rotation_translation(
        vec3(4.0, 0.5, -3.0),
        Quat::from_rotation_y(FRAC_PI_2),
        vec3(20.0, 0.0, 0.0),
    ))];
    // The cube reaches from 17 to 20 along X there.
    let m = Model::build(cube(), copies);
    let bvh = Bvh::build(&m);
    for length in [0.001, 1.0, 50.0] {
        let hit = bvh.cast(&m, vec3(30.0, 0.2, -1.0), Vec3::NEG_X * length);
        assert!((hit.unwrap().distance - 10.0).abs() < 1e-4);
    }
}

#[test]
fn only_what_is_ahead_is_hit() {
    let m = Model::build(cube(), vec![]);
    let bvh = Bvh::build(&m);
    assert!(bvh.cast(&m, vec3(0.4, 0.3, 2.0), Vec3::Z).is_none());
    // From inside, the far side.
    let hit = bvh.cast(&m, vec3(0.4, 0.3, 0.75), Vec3::Z).unwrap();
    assert_eq!(hit.distance, 0.25);
}

#[test]
fn broken_input_is_never_hit() {
    let messy = Model::build(messy(), vec![]);
    assert!(messy.tris[0].degenerate);
    let bvh = Bvh::build(&messy);
    // Straight at the zero-area triangle, which is also an edge of others.
    for i in 0..20 {
        let p = vec3(i as f32 / 19.0, 0.0, 0.0);
        for from in [vec3(0.3, 2.0, 0.4), vec3(0.3, -2.0, -0.4)] {
            if let Some(hit) = bvh.cast(&messy, from, p - from) {
                assert_ne!(hit.tri, 0);
            }
        }
    }
    let hit = bvh.cast(&messy, vec3(0.2, 0.2, 2.0), Vec3::NEG_Z).unwrap();
    assert_eq!(hit.tri, 1, "the first of two equal faces");

    let nan = Vec3::splat(f32::NAN);
    let inf = Vec3::splat(f32::INFINITY);
    let mut tris = cube();
    tris.push(tri(nan, Vec3::X, Vec3::Y));
    tris.push(tri(inf, Vec3::X, Vec3::Y));
    let copies = vec![copy(Mat4::from_scale(nan)), copy(Mat4::from_scale(inf))];
    let m = Model::build(tris, copies);
    let bvh = Bvh::build(&m);
    let (origin, dir) = (vec3(0.4, 0.3, 2.0), Vec3::NEG_Z);
    assert_eq!(bvh.cast(&m, origin, dir).unwrap().distance, 1.0);
    for bad in [Vec3::ZERO, nan, inf] {
        assert!(bvh.cast(&m, origin, bad).is_none());
    }
    assert!(bvh.cast(&m, nan, dir).is_none());
    assert!(bvh.cast(&m, inf, dir).is_none());
}

#[test]
fn an_empty_model_is_never_hit() {
    let only_bad = vec![tri(Vec3::ZERO, Vec3::X, Vec3::X * 2.0)];
    for tris in [vec![], only_bad] {
        let m = Model::build(tris, vec![copy(Mat4::IDENTITY)]);
        let bvh = Bvh::build(&m);
        assert!(bvh.cast(&m, Vec3::Z, Vec3::NEG_Z).is_none());
        assert!(bvh.cast(&m, vec3(1.5, 0.0, 1.0), Vec3::NEG_Z).is_none());
    }
}

#[test]
fn a_copy_squashed_flat_can_still_be_hit() {
    let squash = Mat4::from_scale_rotation_translation(
        vec3(1.0, 1.0, 0.0),
        Quat::IDENTITY,
        vec3(3.0, 0.0, 0.0),
    );
    let m = Model::build(cube(), vec![copy(squash)]);
    let hit = Bvh::build(&m).cast(&m, vec3(3.4, 0.3, 2.0), Vec3::NEG_Z);
    assert_eq!(hit.unwrap().distance, 2.0);
}

#[test]
fn bounds_can_take_in_copies() {
    let mut tris = cube();
    tris.push(minibrush_core::SourceTri {
        pos: [Vec3::ZERO, Vec3::X, Vec3::Y * 7.0],
        surface: 1,
        weld_group: 1,
    });
    let turn = Mat4::from_translation(vec3(4.0, 0.0, 0.0))
        * Mat4::from_rotation_z(FRAC_PI_2)
        * Mat4::from_scale(vec3(1.0, 1.0, -2.0));
    let m = Model::build(tris, vec![copy(turn)]);
    assert_eq!(m.bounds, (Vec3::ZERO, vec3(1.0, 7.0, 1.0)));
    let (lo, hi) = m.bounds_with_copies();
    // The copy has surface 0 only, so it adds a cube and not the tall triangle.
    assert!(lo.abs_diff_eq(vec3(0.0, 0.0, -2.0), 1e-5), "{lo}");
    assert!(hi.abs_diff_eq(vec3(4.0, 7.0, 1.0), 1e-5), "{hi}");

    let plain = Model::build(ball(4, 6), vec![]);
    assert_eq!(plain.bounds_with_copies(), plain.bounds);
    let empty = Model::build(vec![], vec![copy(turn)]);
    assert_eq!(empty.bounds_with_copies(), (Vec3::ZERO, Vec3::ZERO));
}
