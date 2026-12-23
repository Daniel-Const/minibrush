//! Draws small scenes offscreen and checks the pixels.

use std::f32::consts::TAU;

use minibrush::{Camera, Gpu, GpuError, ModelView, Picture, render_to_rgba};
use minibrush_core::glam::{Mat4, Quat, UVec2, Vec2, Vec3, uvec2, vec2, vec3};
use minibrush_core::{
    Bvh, Layout, MeshCopy, Model, Seams, SourceTri, Texels, URect, auto_unfold, lay_out,
    pixel_sizes,
};
use wgpu::TextureFormat;

const BLACK: [u8; 4] = [0, 0, 0, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

fn gpu() -> Gpu {
    pollster::block_on(Gpu::headless()).unwrap()
}

/// A mesh, and the pixels each triangle is painted with.
#[derive(Default)]
struct Scene {
    tris: Vec<SourceTri>,
    uv: Vec<[Vec2; 3]>,
    copies: Vec<MeshCopy>,
}

impl Scene {
    fn tri(&mut self, pos: [Vec3; 3], uv: [Vec2; 3]) {
        self.tris.push(SourceTri {
            pos,
            surface: 0,
            weld_group: 0,
        });
        self.uv.push(uv);
    }

    /// A triangle that is all one pixel.
    fn plain(&mut self, pos: [Vec3; 3], x: usize) {
        self.tri(pos, [vec2(x as f32 + 0.5, 0.5); 3]);
    }

    /// The unit square facing +Z, with pixels from `lo` to `hi`.
    fn square(&mut self, lo: Vec2, hi: Vec2) {
        let at = |x: f32, y: f32| (vec3(x, y, 0.0), vec2(x, 1.0 - y));
        let [a, b, c, d] = [at(0., 0.), at(1., 0.), at(1., 1.), at(0., 1.)];
        for t in [[a, b, c], [a, c, d]] {
            self.tri(t.map(|t| t.0), t.map(|t| lo + (hi - lo) * t.1));
        }
    }

    fn copy(&mut self, transform: Mat4) {
        self.copies.push(MeshCopy {
            surfaces: 0..1,
            transform,
        });
    }

    fn model(&self) -> Model {
        Model::build(self.tris.clone(), self.copies.clone())
    }

    fn view(&self, gpu: &Gpu, size: UVec2, px: &[u8], entries: &[[u8; 4]]) -> ModelView {
        let mut view = ModelView::new(gpu);
        view.set_model(
            gpu,
            &Picture {
                model: &self.model(),
                uv: &self.uv,
                size,
                px,
                entries,
            },
        )
        .unwrap();
        view
    }
}

fn draw(gpu: &Gpu, view: &ModelView, size: UVec2, clear: [u8; 4], matrix: Mat4) -> Image {
    let px = render_to_rgba(gpu, size, clear, |pass| view.draw(pass, gpu, matrix)).unwrap();
    assert_eq!(px.len() as u32, size.element_product());
    Image { size, px }
}

struct Image {
    size: UVec2,
    px: Vec<[u8; 4]>,
}

impl Image {
    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        self.px[(y * self.size.x + x) as usize]
    }

    /// The colour at a share of the way across and down.
    fn share(&self, x: f32, y: f32) -> [u8; 4] {
        let p = (vec2(x, y) * self.size.as_vec2()).as_uvec2();
        self.at(p.x, p.y)
    }
}

/// Shows x from 0 to `width` and y from 0 to 1, seen from +Z.
fn flat(width: f32) -> Mat4 {
    Mat4::from_translation(vec3(-1.0, -1.0, 0.5)) * Mat4::from_scale(vec3(2.0 / width, 2.0, -0.1))
}

#[test]
fn the_device_has_only_what_old_machines_have() {
    let gpu = gpu();
    let info = gpu.device.adapter_info();
    println!(
        "adapter: {} ({:?}, {:?}, {}), {} samples",
        info.name, info.backend, info.device_type, info.driver_info, gpu.samples
    );
    // wgpu adds this one by itself, where the machine has it.
    let added = wgpu::Features::CORE_FEATURES_AND_LIMITS;
    assert_eq!(gpu.device.features() - added, wgpu::Features::empty());
    let limits = gpu.device.limits();
    let expected = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(limits.clone());
    assert_eq!(limits, expected);
    assert_eq!(gpu.software, info.device_type == wgpu::DeviceType::Cpu);
    assert_eq!(gpu.samples, if gpu.software { 1 } else { 4 });
}

#[test]
fn colours_come_out_exactly() {
    let gpu = gpu();
    let entries = [
        [0xf2, 0x8b, 0x3c, 255],
        [0x7c, 0xc4, 0x51, 255],
        [0x1a, 0x18, 0x30, 255],
        [0xff, 0xbb, 0x5e, 255],
    ];
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, Vec2::splat(2.0));
    let view = scene.view(&gpu, uvec2(2, 2), &[0, 1, 2, 3], &entries);
    // Not a multiple of 256 bytes wide.
    let image = draw(&gpu, &view, uvec2(100, 60), BLACK, flat(1.0));
    // The first row of pixels is at the top.
    assert_eq!(image.share(0.25, 0.25), entries[0]);
    assert_eq!(image.share(0.75, 0.25), entries[1]);
    assert_eq!(image.share(0.25, 0.75), entries[2]);
    assert_eq!(image.share(0.75, 0.75), entries[3]);
}

#[test]
fn every_shade_survives_every_format() {
    let mut gpu = gpu();
    // Every value of each channel, in different company.
    let entries: Vec<[u8; 4]> = (0..=255u8)
        .map(|i| [i, 255 - i, i.wrapping_mul(7), 255])
        .collect();
    let px: Vec<u8> = (0..=255).collect();
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, Vec2::splat(16.0));
    for format in [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8UnormSrgb,
    ] {
        gpu.format = format;
        let view = scene.view(&gpu, uvec2(16, 16), &px, &entries);
        let size = uvec2(80, 80);
        let image = draw(&gpu, &view, size, BLACK, flat(1.0));
        for (i, entry) in entries.iter().enumerate() {
            let (x, y) = (i as u32 % 16 * 5 + 2, i as u32 / 16 * 5 + 2);
            assert_eq!(image.at(x, y), *entry, "{format:?}");
        }
        for clear in entries.iter().step_by(15) {
            let blank = render_to_rgba(&gpu, uvec2(3, 2), *clear, |_| {}).unwrap();
            assert_eq!(blank, [*clear; 6], "{format:?}");
        }
    }
}

#[test]
fn clear_pixels_show_the_background() {
    let gpu = gpu();
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, vec2(2.0, 1.0));
    // Something behind the clear half.
    let behind = |x: f32, y: f32| vec3(x, y, -1.0);
    scene.plain([behind(0.6, 0.6), behind(0.9, 0.6), behind(0.9, 0.95)], 0);
    let entries = [RED, [9, 9, 9, 0]];
    let view = scene.view(&gpu, uvec2(2, 1), &[0, 1], &entries);
    let background = [0x3a, 0x34, 0x68, 255];
    let image = draw(&gpu, &view, uvec2(64, 64), background, flat(1.0));
    assert_eq!(image.share(0.25, 0.5), RED);
    assert_eq!(image.share(0.75, 0.75), background);
    assert_eq!(image.share(0.85, 0.3), RED);
}

#[test]
fn copies_are_drawn() {
    let gpu = gpu();
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, vec2(2.0, 1.0));
    let shift = |x: f32| Mat4::from_translation(vec3(x, 0.0, 0.0));
    scene.copy(shift(1.5));
    // And one that is mirrored.
    scene.copy(shift(4.0) * Mat4::from_scale(vec3(-1.0, 1.0, 1.0)));
    let view = scene.view(&gpu, uvec2(2, 1), &[0, 1], &[RED, GREEN]);
    let image = draw(&gpu, &view, uvec2(160, 40), BLACK, flat(4.0));
    let seen = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75].map(|x| image.share(x / 4.0, 0.5));
    assert_eq!(seen, [RED, GREEN, BLACK, RED, GREEN, BLACK, GREEN, RED]);
}

#[test]
fn a_copy_shows_only_its_own_surfaces() {
    let gpu = gpu();
    let mut scene = Scene::default();
    // Surfaces out of order, each a square of its own colour.
    for (x, surface) in [(2.0, 2), (0.0, 0), (1.0, 1)] {
        let first = scene.tris.len();
        let middle = vec2(surface as f32 + 0.5, 0.5);
        scene.square(middle, middle);
        for t in &mut scene.tris[first..] {
            t.pos = t.pos.map(|p| p + Vec3::X * x);
            t.surface = surface;
        }
    }
    let shift = |x: f32| Mat4::from_translation(vec3(x, 0.0, 0.0));
    for (surfaces, x) in [(1..3, 3.0), (0..1, 6.0), (0..1, 7.0)] {
        scene.copies.push(MeshCopy {
            surfaces,
            transform: shift(x),
        });
    }
    let view = scene.view(&gpu, uvec2(3, 1), &[0, 1, 2], &[RED, GREEN, BLUE]);
    let image = draw(&gpu, &view, uvec2(160, 20), BLACK, flat(8.0));
    let seen = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5].map(|x| image.share(x / 8.0, 0.5));
    assert_eq!(seen, [RED, GREEN, BLUE, BLACK, GREEN, BLUE, RED, RED]);
}

#[test]
fn edges_never_show_the_pixels_next_door() {
    let gpu = gpu();
    // A 4 x 3 red piece, with green all around it.
    let size = uvec2(9, 8);
    let px: Vec<u8> = (0..size.element_product())
        .map(|i| {
            let (x, y) = (i % size.x, i / size.x);
            !((3..7).contains(&x) && (2..5).contains(&y)) as u8
        })
        .collect();
    // Corners read from a file are rarely whole numbers, so try both sides.
    for nudge in [0.0, 3e-5, -3e-5] {
        let mut scene = Scene::default();
        scene.square(vec2(3.0, 2.0) - nudge, vec2(7.0, 5.0) + nudge);
        let view = scene.view(&gpu, size, &px, &[RED, GREEN]);
        let mut camera = Camera::fit((Vec3::ZERO, vec3(1.0, 1.0, 0.0)));
        let canvas = uvec2(120, 90);
        for i in 0..60 {
            // Dead straight at first, where edges land right on pixels.
            camera.yaw = if i < 20 { 0.0 } else { i as f32 * 0.11 };
            camera.pitch = if i < 20 { 0.0 } else { (i as f32 * 0.7).sin() };
            camera.zoom(if i % 7 == 6 { 0.77 } else { -0.13 });
            let matrix = camera.matrix(canvas.as_vec2());
            let image = draw(&gpu, &view, canvas, BLACK, matrix);
            assert!(i >= 20 || image.px.iter().any(|p| p[0] == 255));
            assert!(image.px.iter().all(|p| p[1] == 0), "{nudge} {i}");
        }
        // A pixel of the canvas for each quarter of a texture pixel.
        let image = draw(&gpu, &view, uvec2(16, 12), BLACK, flat(1.0));
        assert!(image.px.iter().all(|&p| p == RED), "{nudge}");
    }
}

#[test]
fn slanted_edges_never_show_the_pixels_next_door() {
    let gpu = gpu();
    // Red wherever this triangle has a part of the pixel, and green elsewhere.
    let (width, height) = (8.5, 7.3);
    let size = uvec2(9, 8);
    let px: Vec<u8> = (0..size.element_product())
        .map(|i| {
            let (x, y) = ((i % size.x) as f32, (i / size.x) as f32);
            (x / width + y / height > 1.0) as u8
        })
        .collect();
    let mut scene = Scene::default();
    scene.tri(
        [Vec3::ZERO, Vec3::X, Vec3::Y],
        [Vec2::ZERO, vec2(width, 0.0), vec2(0.0, height)],
    );
    let view = scene.view(&gpu, size, &px, &[RED, GREEN]);
    let mut camera = Camera::fit((Vec3::ZERO, vec3(1.0, 1.0, 0.0)));
    let canvas = uvec2(40, 30);
    for i in 0..60 {
        camera.yaw = i as f32 * 0.11;
        camera.pitch = (i as f32 * 0.7).sin();
        let image = draw(&gpu, &view, canvas, BLACK, camera.matrix(canvas.as_vec2()));
        assert!(image.px.iter().all(|p| p[1] == 0), "{i}");
    }
}

#[test]
fn coordinates_outside_the_texture_use_its_edge() {
    let gpu = gpu();
    let mut scene = Scene::default();
    scene.square(vec2(-3.0, 0.0), vec2(5.0, 1.0));
    let view = scene.view(&gpu, uvec2(2, 1), &[0, 1], &[RED, GREEN]);
    let image = draw(&gpu, &view, uvec2(80, 20), BLACK, flat(1.0));
    assert_eq!([0.02, 0.45].map(|x| image.share(x, 0.5)), [RED; 2]);
    assert_eq!([0.55, 0.98].map(|x| image.share(x, 0.5)), [GREEN; 2]);
}

#[test]
fn what_is_drawn_is_what_a_click_hits() {
    let gpu = gpu();
    // A leaf doubled back to back, a lone triangle, and a messy one with no area.
    let mut scene = Scene::default();
    let [a, b, c] = [
        vec3(-1.0, -0.6, 0.1),
        vec3(0.9, -0.3, 0.4),
        vec3(0.1, 1.0, -0.3),
    ];
    scene.plain([a, b, c], 0);
    scene.plain([c, b, a], 1);
    scene.plain([a * 0.7 + Vec3::Z, b * 0.8 - Vec3::Z, c * 0.6], 2);
    scene.plain([a, b, b], 3);
    let turn = Quat::from_euler(Default::default(), 0.4, 1.1, -0.7);
    for (scale, x) in [
        (vec3(1.0, 1.0, 1.0), 1.4),
        (vec3(-1.0, 1.0, 1.0), -1.3),
        (vec3(0.6, 1.5, -0.8), 2.8),
    ] {
        scene.copy(Mat4::from_scale_rotation_translation(
            scale,
            turn,
            vec3(x, 0.2, 0.3),
        ));
    }
    let entries = [RED, GREEN, BLUE, [255; 4]];
    let view = scene.view(&gpu, uvec2(4, 1), &[0, 1, 2, 3], &entries);
    let model = scene.model();
    let bvh = Bvh::build(&model);
    let canvas = uvec2(72, 48);
    let size = canvas.as_vec2();
    let mut camera = Camera::fit(model.bounds_with_copies());
    camera.zoom(3.0);
    let (mut checked, mut mixed) = (0, 0);
    for i in 0..10 {
        camera.yaw = TAU * i as f32 / 10.0;
        camera.pitch = (i as f32).sin();
        let image = draw(&gpu, &view, canvas, BLACK, camera.matrix(size));
        for y in 0..canvas.y {
            for x in 0..canvas.x {
                // Pixels with an edge in them are a mix, so leave those out.
                let hit = |i: u32| {
                    let within = vec2((i % 5) as f32, (i / 5) as f32) / 4.0;
                    let cursor = vec2(x as f32, y as f32) + within;
                    let (origin, dir) = camera.ray(cursor, size);
                    bvh.cast(&model, origin, dir).map(|hit| hit.tri)
                };
                let middle = hit(12);
                if (0..25).all(|i| hit(i) == middle) {
                    let expected = middle.map_or(BLACK, |tri| entries[tri as usize]);
                    let seen = image.at(x, y);
                    // Something thinner than the gaps between the rays can
                    // still mix in, but nothing else may be seen instead.
                    let whole = seen == BLACK || entries.contains(&seen);
                    assert!(seen == expected || !whole, "{seen:?} {expected:?}");
                    mixed += (seen != expected) as u32;
                    checked += middle.is_some() as u32;
                }
            }
        }
    }
    assert!(checked > 1_000 && mixed < 10, "{checked} {mixed}");
}

/// Draws a model with a number in each pixel, and clicks on every spot of the
/// picture to see if that finds the same pixel. Returns how many it found.
fn check_clicks(m: &Model, l: &Layout, seams: &Seams, zoom: f32) -> u32 {
    let mut gpu = gpu();
    // One spot each, so that no two colours are mixed.
    gpu.samples = 1;
    let texels = Texels::build(m, seams, l);
    let bvh = Bvh::build(m);
    let entries: Vec<[u8; 4]> = (0..=255).map(|i| [i, 255 - i, 77, 255]).collect();
    let canvas = uvec2(210, 140);
    let size = canvas.as_vec2();
    let mut camera = Camera::fit(m.bounds_with_copies());
    camera.zoom(zoom);
    let (mut found, mut rounded) = (0, 0);
    for i in 0..4 {
        camera.yaw = TAU * i as f32 / 4.0 + 0.1;
        camera.pitch = (i as f32).sin();
        // The low half of the number, then the high half.
        let [low, high] = [0, 8].map(|shift| {
            let px: Vec<u8> = (0..texels.tri.len())
                .map(|px| (px >> shift) as u8)
                .collect();
            let mut view = ModelView::new(&gpu);
            let picture = Picture {
                model: m,
                uv: &l.uv,
                size: l.size,
                px: &px,
                entries: &entries,
            };
            view.set_model(&gpu, &picture).unwrap();
            draw(&gpu, &view, canvas, BLACK, camera.matrix(size))
        });
        for y in 0..canvas.y {
            for x in 0..canvas.x {
                let [low, high] = [&low, &high].map(|image| image.at(x, y));
                let seen = (low != BLACK).then(|| low[0] as u32 + 256 * high[0] as u32);
                let click = |dx: f32, dy: f32| {
                    let cursor = vec2(x as f32 + 0.5 + dx, y as f32 + 0.5 + dy);
                    let (origin, dir) = camera.ray(cursor, size);
                    let hit = bvh.cast(m, origin, dir)?;
                    Some(texels.at(l, hit.tri, hit.bary))
                };
                if click(0.0, 0.0) == seen {
                    found += seen.is_some() as u32;
                    continue;
                }
                // Right between two pixels, rounding decides.
                rounded += 1;
                let near: Vec<_> = (0..16)
                    .map(|i| {
                        let way = Vec2::from_angle(TAU * i as f32 / 8.0 + 0.2);
                        let way = way * if i < 8 { 0.02 } else { 0.004 };
                        click(way.x, way.y)
                    })
                    .collect();
                assert!(near.contains(&seen), "{x}, {y}: {seen:?}, not {near:?}");
            }
        }
    }
    assert!(rounded * 200 < found, "{rounded} of {found}");
    found
}

#[test]
fn a_click_finds_the_pixel_that_is_drawn() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/snelly.glb");
    let m = minibrush_io::open(path.as_ref()).unwrap().model;
    let (seams, islands) = auto_unfold(&m);
    let sizes = pixel_sizes(&m, &islands).unwrap();
    for step in [0, sizes.default, sizes.texels.len() - 1] {
        let l = lay_out(&m, &islands, sizes.texels[step]).unwrap();
        for zoom in [1.0, 6.0] {
            assert!(check_clicks(&m, &l, &seams, zoom) > 5_000);
        }
    }
}

/// Slivers, corners right on the grid and coordinates outside the texture.
#[test]
fn a_click_finds_the_pixel_that_is_drawn_on_odd_triangles() {
    let mut scene = Scene::default();
    let corners = |y: f32| [vec3(0., y, 0.), vec3(6., y, 0.), vec3(3., y + 0.8, 0.)];
    for (i, uv) in [
        [vec2(1.0, 1.0), vec2(9.0, 1.0), vec2(5.0, 4.0)],
        [vec2(1.0, 6.0), vec2(9.0, 6.0), vec2(5.0, 6.04)],
        [vec2(9.0, 7.0), vec2(1.0, 7.0), vec2(5.0, 7.0)],
        [vec2(3.9995, 0.0), vec2(4.0005, 9.0), vec2(4.0, 5.0)],
        [vec2(0.3, 8.7), vec2(9.6, 0.2), vec2(5.1, 4.9)],
        [vec2(-4.0, 2.5), vec2(15.0, 3.5), vec2(5.0, 14.0)],
        [vec2(-4.0, -2.5), vec2(-3.0, -3.5), vec2(-5.0, -1.0)],
    ]
    .into_iter()
    .enumerate()
    {
        scene.tri(corners(i as f32), uv);
    }
    let m = scene.model();
    let l = Layout {
        size: uvec2(10, 9),
        island: vec![0; m.tris.len()],
        uv: scene.uv,
        texel: 1.0,
    };
    let cut = vec![true; m.edges.len()];
    assert!(check_clicks(&m, &l, &Seams { cut }, 0.0) > 5_000);
}

#[test]
fn painting_changes_only_its_area() {
    let gpu = gpu();
    let size = uvec2(5, 4);
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, size.as_vec2());
    let mut view = scene.view(&gpu, size, &[0; 20], &[RED, GREEN, BLUE]);
    let area = |x0, y0, x1, y1| URect {
        min: uvec2(x0, y0),
        max: uvec2(x1, y1),
    };
    let shown = |view: &ModelView| -> Vec<[u8; 4]> {
        let image = draw(&gpu, view, size * 6, BLACK, flat(1.0));
        let cells = (0..size.y).flat_map(|y| (0..size.x).map(move |x| (x, y)));
        cells.map(|(x, y)| image.at(x * 6 + 3, y * 6 + 3)).collect()
    };

    // All of these are green, but only some are sent.
    view.update_pixels(&gpu, size, &[1; 20], area(1, 1, 4, 3));
    let expected: Vec<_> = (0..20)
        .map(|i| match (i % 5, i / 5) {
            (1..4, 1..3) => GREEN,
            _ => RED,
        })
        .collect();
    assert_eq!(shown(&view), expected);

    // Nothing to do, or partly outside.
    view.update_pixels(&gpu, size, &[2; 20], area(2, 2, 2, 4));
    view.update_pixels(&gpu, size, &[2; 20], area(7, 7, 9, 9));
    assert_eq!(shown(&view), expected);
    view.update_pixels(&gpu, size, &[2; 20], area(4, 3, 9, 9));
    assert_eq!(shown(&view)[19], BLUE);
    assert_eq!(shown(&view)[18], RED);

    view.update_palette(&gpu, &[GREEN, BLACK]);
    let after = shown(&view);
    assert_eq!((after[0], after[6]), (GREEN, BLACK));
    assert_eq!(after[19], BLACK, "colours that are gone are clear");
}

#[test]
fn a_new_model_replaces_the_old_one() {
    let gpu = gpu();
    let mut view = ModelView::new(&gpu);
    let show = |view: &ModelView| draw(&gpu, view, uvec2(8, 8), BLUE, flat(1.0)).share(0.5, 0.5);
    assert_eq!(show(&view), BLUE);

    let mut set = |scene: &Scene, size, px: &[u8], entries: &[[u8; 4]]| {
        let model = scene.model();
        let (uv, model) = (&scene.uv[..], &model);
        view.set_model(
            &gpu,
            &Picture {
                model,
                uv,
                size,
                px,
                entries,
            },
        )
        .unwrap();
        show(&view)
    };
    let mut square = Scene::default();
    square.square(Vec2::ZERO, Vec2::ONE);
    assert_eq!(set(&square, uvec2(1, 1), &[0], &[RED]), RED);
    assert_eq!(set(&square, uvec2(2, 2), &[1; 4], &[RED, GREEN]), GREEN);
    // Nothing at all, with a copy of it.
    let mut empty = Scene::default();
    empty.copy(Mat4::IDENTITY);
    assert_eq!(set(&empty, UVec2::ZERO, &[], &[]), BLUE);
    // Only a triangle with no area, and one that isn't anywhere.
    let mut broken = Scene::default();
    broken.plain([Vec3::ZERO, Vec3::X, Vec3::X], 0);
    broken.plain([Vec3::splat(f32::NAN), Vec3::X, Vec3::Y], 0);
    assert_eq!(set(&broken, uvec2(1, 1), &[0], &[RED]), BLUE);
}

#[test]
fn a_model_that_does_not_fit_leaves_the_old_one() {
    let gpu = gpu();
    let mut scene = Scene::default();
    scene.square(Vec2::ZERO, Vec2::ONE);
    let mut view = scene.view(&gpu, uvec2(1, 1), &[0], &[RED]);
    let wide = gpu.device.limits().max_texture_dimension_2d + 1;
    let set = view.set_model(
        &gpu,
        &Picture {
            model: &scene.model(),
            uv: &scene.uv,
            size: uvec2(wide, 1),
            px: &vec![0; wide as usize],
            entries: &[GREEN],
        },
    );
    assert!(matches!(set, Err(GpuError::NoMemory)));
    let image = draw(&gpu, &view, uvec2(8, 8), BLUE, flat(1.0));
    assert_eq!(image.share(0.5, 0.5), RED);
}

#[test]
fn a_lost_graphics_card_is_an_error_and_not_a_crash() {
    // wgpu either knows already or finds out while something is tried.
    for known in [true, false] {
        for first in 0..4 {
            let gpu = gpu();
            let mut scene = Scene::default();
            scene.square(Vec2::ZERO, Vec2::ONE);
            let mut view = scene.view(&gpu, uvec2(1, 1), &[0], &[RED]);
            gpu.device.destroy();
            if known {
                gpu.device.poll(wgpu::PollType::Poll).unwrap();
            }
            for step in 0..4 {
                match (first + step) % 4 {
                    0 => {
                        let set = view.set_model(
                            &gpu,
                            &Picture {
                                model: &scene.model(),
                                uv: &scene.uv,
                                size: uvec2(1, 1),
                                px: &[0],
                                entries: &[GREEN],
                            },
                        );
                        assert!(matches!(set, Err(GpuError::Lost)));
                    }
                    1 => {
                        let all = URect {
                            min: UVec2::ZERO,
                            max: UVec2::ONE,
                        };
                        view.update_pixels(&gpu, uvec2(1, 1), &[0], all);
                    }
                    2 => view.update_palette(&gpu, &[BLUE]),
                    _ => {
                        let drawn = render_to_rgba(&gpu, uvec2(8, 8), BLACK, |pass| {
                            view.draw(pass, &gpu, flat(1.0))
                        });
                        assert!(matches!(drawn, Err(GpuError::Lost)));
                    }
                }
            }
        }
    }
}
