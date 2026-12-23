mod common;

use std::f32::consts::{FRAC_PI_2, PI};

use common::*;
use minibrush_core::glam::{EulerRot, Mat4, Quat, Vec3, vec3};
use minibrush_core::{MeshCopy, Model, SourceTri, auto_unfold};

fn build(tris: Vec<SourceTri>) -> Model {
    Model::build(tris, vec![])
}

#[test]
fn cube_becomes_six_quads() {
    let m = build(cube());
    assert_eq!(
        (m.positions.len(), m.tris.len(), m.faces.len(), m.part_count),
        (8, 12, 6, 1)
    );
    assert!(m.faces.iter().all(|f| f.corners.len() == 4));
    assert_eq!(m.edges.iter().filter(|e| e.inside_face).count(), 6);
}

#[test]
fn triangle_order_is_kept() {
    for input in [messy(), cube(), ball(4, 8)] {
        let m = build(input.clone());
        assert_eq!(m.tris.len(), input.len());
        for (t, source) in m.tris.iter().zip(&input) {
            assert_eq!(t.v.map(|v| m.positions[v as usize]), source.pos);
        }
    }
}

#[test]
fn separate_weld_groups_never_join() {
    let mut tris = cube();
    let mut other = cube();
    for t in &mut other {
        t.pos = t.pos.map(|p| p + Vec3::X);
        t.weld_group = 1;
    }
    tris.extend(other);

    let m = build(tris.clone());
    assert_eq!((m.positions.len(), m.part_count), (16, 2));
    assert!(
        m.faces[..6].iter().all(|f| f.part == 0) && m.faces[6..].iter().all(|f| f.part == 1),
        "parts are numbered in triangle order"
    );

    for t in &mut tris {
        t.weld_group = 0;
    }
    let m = build(tris);
    assert_eq!((m.positions.len(), m.part_count), (12, 1));
}

/// A unit square split along a diagonal, one half folded up by `degrees`.
fn bent_quad(degrees: f32) -> Vec<SourceTri> {
    let (a, c) = (Vec3::ZERO, vec3(1.0, 1.0, 0.0));
    let (b, d) = (vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
    let axis = (c - a).normalize();
    let turn = Mat4::from_axis_angle(axis, -degrees.to_radians());
    vec![tri(a, b, c), tri(a, c, turn.transform_point3(d))]
}

#[test]
fn bent_quad_joins_up_to_20_degrees() {
    assert_eq!(build(bent_quad(15.0)).faces.len(), 1);
    assert_eq!(build(bent_quad(30.0)).faces.len(), 2);
}

#[test]
fn edge_angle_is_the_fold() {
    let m = build(bent_quad(15.0));
    let shared = m.edges.iter().find(|e| e.tris.len() == 2).unwrap();
    assert!((shared.angle - 15f32.to_radians()).abs() < 1e-4);
    assert!(
        m.edges
            .iter()
            .filter(|e| e.tris.len() == 1)
            .all(|e| e.angle == PI && !e.inside_face)
    );

    let m = build(cube());
    for e in &m.edges {
        let want = if e.inside_face { 0.0 } else { FRAC_PI_2 };
        assert!((e.angle - want).abs() < 1e-4, "{e:?}");
    }
}

#[test]
fn inconsistent_winding_never_joins() {
    let mut tris = bent_quad(0.0);
    tris[1].pos.swap(1, 2);
    let m = build(tris);
    assert_eq!(m.faces.len(), 2);
    let shared = m.edges.iter().find(|e| e.tris.len() == 2).unwrap();
    assert_eq!(shared.angle, PI);
}

#[test]
fn surfaces_never_share_a_face() {
    let mut tris = bent_quad(0.0);
    tris[1].surface = 7;
    let m = build(tris);
    assert_eq!((m.faces.len(), m.part_count), (2, 1));
    assert_eq!((m.tris[0].surface, m.tris[1].surface), (0, 7));
}

#[test]
fn dents_are_not_quads() {
    // An arrow head: the corner at `dent` turns inwards.
    let (a, b, c) = (Vec3::ZERO, vec3(1.0, 1.0, 0.0), vec3(0.0, 2.0, 0.0));
    let dent = vec3(0.25, 1.0, 0.0);
    let m = build(vec![tri(a, b, dent), tri(dent, b, c)]);
    assert_eq!(m.edges.iter().filter(|e| e.tris.len() == 2).count(), 1);
    assert_eq!(m.faces.len(), 2);
}

#[test]
fn squarest_pairs_are_taken_first() {
    let m = build(open_grid(4, 3));
    assert_eq!(m.faces.len(), 12);
    for (i, f) in m.faces.iter().enumerate() {
        assert_eq!(f.tris, [2 * i as u32, 2 * i as u32 + 1]);
    }
}

#[test]
fn a_better_partner_beats_an_earlier_one() {
    let grid = open_grid(2, 1);
    // Triangle 0 now meets a skewed partner (1) before its square one (2).
    let m = build([0, 3, 1, 2].map(|i| grid[i]).to_vec());
    let faces: Vec<&[u32]> = m.faces.iter().map(|f| f.tris.as_slice()).collect();
    assert_eq!(faces, [[0, 2], [1, 3]]);
}

#[test]
fn outlines_and_normals_follow_the_winding() {
    for m in [build(cube()), build(cylinder(8)), build(ball(6, 10))] {
        for f in &m.faces {
            let p: Vec<Vec3> = f.corners.iter().map(|&v| m.positions[v as usize]).collect();
            // Newell's method: the outline's own normal.
            let around: Vec3 = (0..p.len()).map(|i| p[i].cross(p[(i + 1) % p.len()])).sum();
            assert!(around.normalize().dot(f.normal) > 0.99, "{f:?}");
            for &t in &f.tris {
                assert!(m.tris[t as usize].v.iter().all(|v| f.corners.contains(v)));
            }
        }
    }
}

#[test]
fn edges_and_triangles_agree() {
    for m in [build(messy()), build(cylinder(8))] {
        assert_eq!(m.tri_edges.len(), m.tris.len());
        for (i, (t, edges)) in m.tris.iter().zip(&m.tri_edges).enumerate() {
            for (k, &e) in edges.iter().enumerate() {
                let edge = &m.edges[e as usize];
                let mut ends = [t.v[k], t.v[(k + 1) % 3]];
                ends.sort();
                let mut got = edge.v;
                got.sort();
                assert_eq!(got, ends);
                assert_eq!(edge.tris.contains(&(i as u32)), !t.degenerate);
            }
        }
        for (i, f) in m.faces.iter().enumerate() {
            assert!(f.tris.iter().all(|&t| m.tris[t as usize].face == i as u32));
        }
        assert_eq!(
            m.faces.iter().map(|f| f.tris.len()).sum::<usize>(),
            m.tris.len()
        );
    }
}

#[test]
fn messy_input_is_safe() {
    let m = build(messy());
    assert_eq!(m.tris.len(), messy().len());

    let degenerate: Vec<bool> = m.tris.iter().map(|t| t.degenerate).collect();
    assert_eq!(degenerate, [true, false, false, false, false, false]);
    assert_eq!(m.faces.len(), 6, "nothing here may pair");
    assert_eq!(m.tris[0].normal, Vec3::ZERO);

    // The doubled triangle: each of its edges holds both copies.
    for &e in &m.tri_edges[1] {
        assert_eq!(m.edges[e as usize].tris, [1, 2]);
        assert_eq!(m.edges[e as usize].angle, PI);
    }
    // Triangles 3, 4 and 5 meet between the origin and X. The first two are
    // one flat surface, seen from the front. The zero-area triangle 0 lies
    // there too, but is not listed.
    let busy = &m.edges[m.tri_edges[3][0] as usize];
    assert!(m.tri_edges[0].contains(&m.tri_edges[3][0]));
    assert_eq!(busy.tris, [3, 4]);
    assert_eq!((busy.angle, busy.inside_face), (0.0, false));
    let alone = &m.edges[m.tri_edges[5][0] as usize];
    assert_eq!((&alone.tris[..], alone.angle), (&[5][..], PI));
    assert_eq!(alone.place, busy.place);
}

/// The groups of triangles that are joined between two spots, as sources.
fn joined_at(m: &Model, a: Vec3, b: Vec3) -> Vec<Vec<u32>> {
    let here = |e: &&minibrush_core::Edge| {
        let [p, q] = e.v.map(|v| m.positions[v as usize]);
        let same = |p: Vec3, q: Vec3| p.distance(q) < 1e-3 * a.distance(b);
        same(p, a) && same(q, b) || same(p, b) && same(q, a)
    };
    let mut groups: Vec<_> = m
        .edges
        .iter()
        .filter(here)
        .map(|e| e.tris.clone())
        .collect();
    groups.sort();
    groups
}

/// Every way to turn and size a model that is tried here.
fn placed(tris: &[SourceTri]) -> Vec<(f32, Quat, Model)> {
    let mut out = Vec::new();
    for size in [0.001, 1.0, 10_000.0] {
        for i in 0..8 {
            let [x, y, z] = [0.7, 1.1, 1.9].map(|step| i as f32 * step);
            let turn = Quat::from_euler(EulerRot::XYZ, x, y, z);
            let mut tris = tris.to_vec();
            for t in &mut tris {
                t.pos = t.pos.map(|p| turn * p * size);
            }
            out.push((size, turn, build(tris)));
        }
    }
    out
}

#[test]
fn the_front_and_the_back_of_a_sheet_are_two_surfaces() {
    for (name, tris) in double_sided() {
        // Also with the front last, and with both taking turns.
        let (front, back) = tris.split_at(32);
        let turns = (0..32).flat_map(|i| [front[i], back[i]]).collect();
        let orders = [
            (tris.clone(), (0..64).map(|i| i < 32).collect::<Vec<_>>()),
            ([back, front].concat(), (0..64).map(|i| i >= 32).collect()),
            (turns, (0..64).map(|i| i % 2 == 0).collect()),
        ];
        for (tris, is_front) in orders {
            for (size, _, m) in placed(&tris) {
                assert_eq!(m.part_count, 1);
                let mut rim = 0;
                for e in &m.edges {
                    let [s, t] = e.tris[..] else {
                        panic!("{name} at {size}: {e:?}");
                    };
                    let both = is_front[s as usize] != is_front[t as usize];
                    rim += both as u32;
                    // Neither side folds that far anywhere but at the rim.
                    assert!(both || e.angle < 2.0, "{name} at {size}: {e:?}");
                }
                assert_eq!(rim, 16, "{name} at {size}");
                if name.starts_with("flat") || name.starts_with("rolled") {
                    assert_eq!(m.faces.len(), 32, "{name} at {size}");
                    assert!(m.faces.iter().all(|f| f.corners.len() == 4));
                }
            }
        }
    }
}

/// Meshes that were made apart, with corners at nearly the same place.
#[test]
fn sheets_that_weld_are_a_front_and_a_back() {
    let (_, bend) = bends()[1];
    for back in [Back::Same, Back::Other] {
        let mut tris = sheet(4, bend, None);
        for mut t in sheet(4, bend, Some(back)) {
            t.surface = 1;
            t.pos = t.pos.map(|p| p + Vec3::splat(1e-7));
            tris.push(t);
        }
        let m = build(tris);
        assert_eq!((m.faces.len(), m.part_count), (32, 1), "{back:?}");
        // They only meet at the rim.
        let mut rim = 0;
        for e in &m.edges {
            let [s, t] = e.tris[..] else {
                panic!("{back:?}: {e:?}");
            };
            rim += (m.tris[s as usize].surface != m.tris[t as usize].surface) as u32;
        }
        assert_eq!(rim, 16, "{back:?}");
        assert!(auto_unfold(&m).1.len() <= 2, "{back:?}");
    }
}

#[test]
fn busy_edges_join_what_is_next_to_each_other_from_outside() {
    let p = |x: f32, y: f32, z: f32| vec3(x, y, z);
    let (o, x) = (Vec3::ZERO, Vec3::X);
    // Triangles on the edge from 0 to X, at some angle around it. They face the
    // way the angle grows, or the other way.
    let at = |degrees: f32, forward: bool| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let out = p(0.4, cos, sin);
        if forward {
            tri(o, x, out)
        } else {
            tri(x, o, out)
        }
    };
    type Groups = &'static [&'static [u32]];
    let cases: [(&str, Vec<SourceTri>, Groups); 12] = [
        // A floor, with a wall on it that faces its first half.
        (
            "wall",
            vec![at(0., true), at(180., false), at(90., false)],
            &[&[0, 2], &[1]],
        ),
        (
            "wall with a back",
            vec![at(0., true), at(180., false), at(90., false), at(90., true)],
            &[&[0, 2], &[1, 3]],
        ),
        // The inside of a box is between 0 and 90, and that of another between
        // 180 and 270.
        (
            "two boxes",
            vec![
                at(0., false),
                at(90., true),
                at(180., false),
                at(270., true),
            ],
            &[&[0, 3], &[1, 2]],
        ),
        // The same, with only a narrow gap between them on one side.
        (
            "two close boxes",
            vec![
                at(0., false),
                at(90., true),
                at(110., false),
                at(200., true),
            ],
            &[&[0, 3], &[1, 2]],
        ),
        // The wall is inside of something solid, so nobody sees it.
        (
            "wall inside",
            vec![at(0., false), at(180., true), at(90., true), at(90., false)],
            &[&[0, 1], &[2], &[3]],
        ),
        (
            "sharp, and a wall inside",
            vec![at(0., false), at(40., true), at(20., true), at(20., false)],
            &[&[0, 1], &[2], &[3]],
        ),
        (
            "three pages",
            vec![at(0., true), at(120., true), at(240., true)],
            &[&[0], &[1], &[2]],
        ),
        (
            "five",
            vec![
                at(0., true),
                at(70., false),
                at(140., true),
                at(210., false),
                at(300., false),
            ],
            &[&[0, 1], &[2, 3], &[4]],
        ),
        // Doubled, each copy keeps to itself.
        (
            "doubled",
            vec![at(0., true), at(180., false), at(0., true), at(180., false)],
            &[&[0, 1], &[2, 3]],
        ),
        // One copy is a hair off, on the other side of where turning starts.
        (
            "nearly doubled",
            vec![
                at(0., true),
                at(180., false),
                at(-0.01, true),
                at(180., false),
            ],
            &[&[0, 1], &[2, 3]],
        ),
        // A sheet with a sharp fold, whose back is split along other diagonals.
        (
            "far from its back",
            vec![
                at(0., true),
                at(64., false),
                at(243., true),
                at(243., false),
            ],
            &[&[0, 3], &[1, 2]],
        ),
        (
            "crossed leaves",
            (0..4)
                .flat_map(|i| [at(i as f32 * 90., true), at(i as f32 * 90., false)])
                .collect(),
            &[&[0, 3], &[1, 6], &[2, 5], &[4, 7]],
        ),
    ];
    for (name, tris, want) in cases {
        for (size, turn, m) in placed(&tris) {
            let got = joined_at(&m, Vec3::ZERO, turn * x * size);
            assert_eq!(got, want, "{name} at {size}, {turn}");
            assert_eq!(m.part_count, 1);
            for (t, edges) in m.tri_edges.iter().enumerate() {
                assert!(m.edges[edges[0] as usize].tris.contains(&(t as u32)));
            }
        }
    }
}

#[test]
fn slivers_with_welded_corners_are_degenerate() {
    // Far too thin for two of its corners to stay apart, yet with some area.
    let mut tris = cube();
    tris.push(tri(Vec3::ZERO, vec3(1e-6, 0.0, 0.0), vec3(0.0, 0.0, -1.0)));
    let m = build(tris);
    let sliver = m.tris[12];
    assert!(sliver.degenerate);
    assert_eq!(sliver.v[0], sliver.v[1]);
    for e in &m.edges {
        assert!(e.tris.windows(2).all(|w| w[0] < w[1]), "no repeats: {e:?}");
    }
}

#[test]
fn slivers_do_not_block_a_quad() {
    let mut tris = bent_quad(0.0);
    let (a, c) = (tris[0].pos[0], tris[0].pos[2]);
    // Zero area, lying along the shared diagonal and on to a point of its own.
    let beyond = c + (c - a);
    tris.push(tri(a, c, beyond));
    let m = build(tris);

    assert_eq!(m.faces.len(), 2);
    assert_eq!(m.faces[0].tris, [0, 1]);
    let diagonal = &m.edges[m.tri_edges[2][0] as usize];
    assert_eq!(diagonal.tris, [0, 1]);
    assert!(diagonal.inside_face && diagonal.angle == 0.0);
    // Edges only the sliver touches are still named, with nothing on them.
    for &e in &m.tri_edges[2][1..] {
        let e = &m.edges[e as usize];
        assert!(e.tris.is_empty() && e.angle == PI && !e.inside_face);
    }
    assert_eq!(m.part_count, 1, "the sliver stays with what it touches");
}

#[test]
fn close_positions_weld_relative_to_size() {
    for size in [0.001, 1.0, 1000.0] {
        let mut tris = cube();
        for t in &mut tris {
            t.pos = t.pos.map(|p| p * size);
        }
        tris[0].pos[0] += Vec3::splat(size * 1e-7);
        assert_eq!(build(tris).positions.len(), 8, "size {size}");
    }
}

#[test]
fn bounds_and_copies_are_kept() {
    let copy = MeshCopy {
        surfaces: 0..1,
        transform: Mat4::from_translation(Vec3::X * 5.0),
    };
    let m = Model::build(cube(), vec![copy]);
    assert_eq!(m.bounds, (Vec3::ZERO, Vec3::ONE));
    assert_eq!(m.copies.len(), 1);
    assert_eq!(m.copies[0].surfaces, 0..1);
}

#[test]
fn empty_and_broken_numbers_do_not_panic() {
    let m = build(vec![]);
    assert_eq!((m.tris.len(), m.part_count), (0, 0));
    assert_eq!(m.bounds, (Vec3::ZERO, Vec3::ZERO));

    let mut tris = cube();
    tris.push(tri(Vec3::NAN, Vec3::X, Vec3::Y));
    tris.push(tri(Vec3::INFINITY, Vec3::X, Vec3::Y));
    let m = build(tris);
    assert!(m.tris[12].degenerate && m.tris[13].degenerate);
    assert_eq!(m.bounds, (Vec3::ZERO, Vec3::ONE));
}

#[test]
fn test_shapes_are_closed_and_face_outwards() {
    for tris in [cube(), cylinder(8), ball(6, 10)] {
        let volume: f32 = tris
            .iter()
            .map(|t| t.pos[0].dot(t.pos[1].cross(t.pos[2])) / 6.0)
            .sum();
        assert!(volume > 0.3);
        let m = build(tris);
        assert!(m.tris.iter().all(|t| !t.degenerate));
        assert!(m.edges.iter().all(|e| e.tris.len() == 2 && e.angle < PI));
        assert_eq!(m.part_count, 1);
    }
}

#[test]
fn building_twice_gives_the_same_model() {
    for tris in [messy(), ball(6, 10)] {
        assert_eq!(
            format!("{:?}", build(tris.clone())),
            format!("{:?}", build(tris))
        );
    }
}
