mod common;

use std::f32::consts::{FRAC_PI_2, PI};

use common::*;
use minibrush_core::glam::{Mat4, Vec3, vec3};
use minibrush_core::{MeshCopy, Model, SourceTri};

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
    // Triangles 3, 4 and 5 share the edge from the origin to X. The zero-area
    // triangle 0 lies on it too, but is not listed.
    let busy = &m.edges[m.tri_edges[3][0] as usize];
    assert!(m.tri_edges[0].contains(&m.tri_edges[3][0]));
    assert_eq!(busy.tris, [3, 4, 5]);
    assert_eq!((busy.angle, busy.inside_face), (PI, false));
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
