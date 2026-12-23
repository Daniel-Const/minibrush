//! A camera that circles around a point on the model.

use std::f32::consts::{FRAC_PI_2, TAU};

use minibrush_core::glam::dcamera::rh::proj::directx::perspective;
use minibrush_core::glam::{DMat3, DMat4, DVec2, DVec3, Mat4, Vec2, Vec3, dvec3};

/// Half the angle seen across the shorter side of the view, in radians.
const HALF_VIEW: f64 = 0.3;
/// Radians turned for each pixel dragged.
const SPIN_SPEED: f32 = 0.008;
/// How much closer one step of zoom gets.
const ZOOM_STEP: f32 = 0.88;
/// The nearest and furthest distance, as a share of the one that shows it all.
const ZOOM_RANGE: (f32, f32) = (0.02, 20.0);
/// The nearest thing drawn, as a share of the furthest. Smaller loses depth
/// precision.
const NEAREST: f64 = 1e-3;

/// Positions on screen are in pixels from the top left.
#[derive(Clone, Debug)]
pub struct Camera {
    /// 0 looks at the front of the model, which faces +Z. Turning it up moves
    /// the camera towards +X.
    pub yaw: f32,
    /// Up to a quarter turn either way. Above 0 looks down on the model.
    pub pitch: f32,
    /// From `target` to the camera.
    pub distance: f32,
    /// The point in the middle of the view.
    pub target: Vec3,
    /// A ball around the model.
    centre: Vec3,
    radius: f32,
}

impl Camera {
    /// Shows everything between two corners, from the front and a little to
    /// the side.
    pub fn fit((lo, hi): (Vec3, Vec3)) -> Camera {
        let (lo, hi) = (lo.as_dvec3(), hi.as_dvec3());
        let radius = ((hi - lo).length() / 2.0) as f32;
        // A model with no size still needs a view.
        let radius = if radius > 0.0 { radius } else { 1.0 };
        let centre = ((lo + hi) / 2.0).as_vec3();
        Camera {
            yaw: 0.7,
            pitch: 0.25,
            distance: fit_distance(radius),
            target: centre,
            centre,
            radius,
        }
    }

    /// From the model's space to wgpu's clip space.
    pub fn matrix(&self, viewport: Vec2) -> Mat4 {
        let turn = self.turn();
        let eye = self.eye();
        // The planes hold the model with a little to spare, so that it is
        // never cut off and depth is as precise as it can be at any size.
        let depth = (eye - self.centre.as_dvec3()).dot(turn.z_axis);
        let reach = self.radius as f64 * 1.01;
        let far = (depth + reach).max(reach);
        let near = (depth - reach).max(far * NEAREST);
        let half = half_extent(viewport);
        let project = perspective(2.0 * half.y.atan(), half.x / half.y, near, far);
        let view = DMat4::from_mat3(turn.transpose()) * DMat4::from_translation(-eye);
        (project * view).as_mat4()
    }

    /// Where the ray under the cursor starts, and its direction.
    pub fn ray(&self, cursor: Vec2, viewport: Vec2) -> (Vec3, Vec3) {
        let across = cursor.as_dvec2() / viewport.as_dvec2().max(DVec2::ONE) * 2.0 - 1.0;
        let slope = across * half_extent(viewport);
        let dir = self.turn() * dvec3(slope.x, -slope.y, -1.0);
        (self.eye().as_vec3(), dir.normalize().as_vec3())
    }

    /// Turns the model as if the cursor dragged its near side by `delta`.
    pub fn spin(&mut self, delta: Vec2) {
        self.yaw = (self.yaw - delta.x * SPIN_SPEED) % TAU;
        self.pitch = (self.pitch + delta.y * SPIN_SPEED).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// Slides the view so that what is at `target` follows the cursor.
    pub fn pan(&mut self, delta: Vec2, viewport: Vec2) {
        let shorter = viewport.min_element().max(1.0) as f64;
        let pixel = 2.0 * HALF_VIEW.tan() * self.distance as f64 / shorter;
        let slide = self.turn() * dvec3(-delta.x as f64, delta.y as f64, 0.0) * pixel;
        self.target += slide.as_vec3();
        self.keep_in_view();
    }

    /// Moves closer by `steps`, or away if they are negative.
    pub fn zoom(&mut self, steps: f32) {
        let fit = fit_distance(self.radius);
        self.distance =
            (self.distance * ZOOM_STEP.powf(steps)).clamp(fit * ZOOM_RANGE.0, fit * ZOOM_RANGE.1);
        self.keep_in_view();
    }

    /// Keeps the model from getting lost: at the furthest, the ball around it
    /// touches the edge of the view.
    fn keep_in_view(&mut self) {
        let furthest = self.radius + self.distance * HALF_VIEW.tan() as f32;
        let offset = self.target - self.centre;
        self.target = self.centre + offset.clamp_length_max(furthest);
    }

    /// The directions right, up and back, as columns.
    fn turn(&self) -> DMat3 {
        DMat3::from_rotation_y(self.yaw as f64) * DMat3::from_rotation_x(-self.pitch as f64)
    }

    fn eye(&self) -> DVec3 {
        self.target.as_dvec3() + self.turn().z_axis * self.distance as f64
    }
}

/// How far from a ball the camera must be to see all of it.
fn fit_distance(radius: f32) -> f32 {
    radius / HALF_VIEW.sin() as f32
}

/// How far the view reaches sideways and up, one unit in front of the camera.
fn half_extent(viewport: Vec2) -> DVec2 {
    let viewport = viewport.as_dvec2().max(DVec2::ONE);
    HALF_VIEW.tan() * viewport / viewport.min_element()
}

#[cfg(test)]
mod tests {
    use minibrush_core::glam::{Vec4, vec2, vec3};
    use minibrush_core::{Bvh, Model, SourceTri};

    use super::*;

    const VIEW: Vec2 = vec2(1280.0, 720.0);
    const VIEWS: [Vec2; 3] = [VIEW, vec2(300.0, 1100.0), vec2(500.0, 500.0)];

    /// Bounds from tiny to huge, around the origin and away from it.
    fn sizes() -> Vec<(Vec3, Vec3)> {
        let mut all = Vec::new();
        for size in [0.001, 1.0, 10_000.0] {
            let half = vec3(0.5, 0.2, 0.4) * size;
            for centre in [Vec3::ZERO, vec3(-3.0, 8.0, 5.0) * size] {
                all.push((centre - half, centre + half));
            }
        }
        all
    }

    fn corners((lo, hi): (Vec3, Vec3)) -> impl Iterator<Item = Vec3> {
        (0..8).map(move |i| {
            let pick = |bit: u32| (i >> bit & 1) as f32;
            lo + (hi - lo) * vec3(pick(0), pick(1), pick(2))
        })
    }

    /// The pixel that a point is drawn at.
    fn pixel(camera: &Camera, p: Vec3, view: Vec2) -> Vec2 {
        let at = camera.matrix(view).project_point3(p);
        (vec2(at.x, -at.y) + 1.0) / 2.0 * view
    }

    /// Whether the near and far planes leave all of the model.
    fn assert_whole(camera: &Camera, bounds: (Vec3, Vec3)) {
        for view in VIEWS {
            for p in corners(bounds) {
                let at: Vec4 = camera.matrix(view) * p.extend(1.0);
                assert!(
                    at.is_finite() && at.z > 0.0 && at.z < at.w,
                    "{at} {camera:?}"
                );
            }
        }
    }

    #[test]
    fn ray_through_centre_hits_the_target() {
        for (lo, hi) in sizes() {
            // A box around the bounds, two triangles a side.
            let p = |i: usize| corners((lo, hi)).nth(i).unwrap();
            let sides = [
                [0, 4, 6, 2],
                [1, 3, 7, 5],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 2, 3, 1],
                [4, 5, 7, 6],
            ];
            let tris = sides.iter().flat_map(|&[a, b, c, d]| {
                [[a, b, c], [a, c, d]].map(|t| SourceTri {
                    pos: t.map(p),
                    surface: 0,
                    weld_group: 0,
                })
            });
            let m = Model::build(tris.collect(), vec![]);
            let bvh = Bvh::build(&m);
            let mut camera = Camera::fit(m.bounds_with_copies());
            let size = (hi - lo).length();
            for view in VIEWS {
                for _ in 0..12 {
                    camera.spin(vec2(70.0, 31.0));
                    let (origin, dir) = camera.ray(view / 2.0, view);
                    let hit = bvh.cast(&m, origin, dir).unwrap();
                    // On the box, between the camera and the target.
                    let there = origin + dir * hit.distance;
                    assert!(there.distance(camera.target) < size / 2.0);
                    assert!(hit.distance < camera.distance);
                    // And the target is straight behind it.
                    let past = origin + dir * camera.distance;
                    assert!(past.distance(camera.target) < size * 1e-4);
                    camera.zoom(-0.5);
                }
            }
        }
    }

    #[test]
    fn rays_go_where_things_are_drawn() {
        for bounds in sizes() {
            let mut camera = Camera::fit(bounds);
            camera.spin(vec2(200.0, -90.0));
            camera.pan(vec2(40.0, 25.0), VIEW);
            for view in VIEWS {
                for share in [vec2(0.5, 0.5), vec2(0.1, 0.8), vec2(0.93, 0.04)] {
                    let cursor = share * view;
                    let (origin, dir) = camera.ray(cursor, view);
                    let p = origin + dir * camera.distance * 1.1;
                    let at = pixel(&camera, p, view);
                    assert!(at.distance(cursor) < 0.1, "{at} {cursor}");
                }
            }
        }
    }

    #[test]
    fn fitting_shows_the_whole_model_from_the_front() {
        for bounds in sizes() {
            let mut camera = Camera::fit(bounds);
            let (origin, dir) = camera.ray(VIEW / 2.0, VIEW);
            assert!(dir.z < -0.5 && dir.x.abs() > 0.2 && dir.y < -0.1);
            assert!(origin.is_finite());
            for _ in 0..20 {
                assert_whole(&camera, bounds);
                for view in VIEWS {
                    for p in corners(bounds) {
                        let at = pixel(&camera, p, view);
                        assert!(at.cmpge(Vec2::ZERO).all() && at.cmple(view).all());
                    }
                }
                camera.spin(vec2(37.0, 50.0));
            }
        }
    }

    #[test]
    fn going_far_away_never_cuts_the_model() {
        for bounds in sizes() {
            let mut camera = Camera::fit(bounds);
            camera.zoom(-4.0);
            for i in 0..200 {
                camera.pan(vec2(400.0, -300.0), VIEW);
                assert_whole(&camera, bounds);
                camera.zoom(-1.0);
                camera.pan(vec2(-250.0, 1000.0 * (i % 3) as f32), VIEW);
                assert_whole(&camera, bounds);
            }
        }
    }

    #[test]
    fn close_up_nothing_in_front_is_cut() {
        for bounds in sizes() {
            let mut camera = Camera::fit(bounds);
            camera.zoom(1000.0);
            for i in 0..20 {
                camera.spin(vec2(40.0, 25.0 * (i % 5) as f32));
                let (origin, dir) = camera.ray(VIEW / 2.0, VIEW);
                let mut last = 0.0;
                for share in [0.2, 0.5, 1.0, 3.0] {
                    let p = origin + dir * camera.distance * share;
                    let at = camera.matrix(VIEW) * p.extend(1.0);
                    let depth = at.z / at.w;
                    assert!(at.w > 0.0 && depth > last && depth < 1.0, "{at}");
                    last = depth;
                }
            }
        }
    }

    #[test]
    fn any_target_and_distance_can_be_set() {
        for bounds in sizes() {
            let mut camera = Camera::fit(bounds);
            // The model is behind the camera.
            camera.target -= (camera.eye().as_vec3() - camera.target) * 3.0;
            // What is ahead would still be drawn.
            let (origin, dir) = camera.ray(VIEW / 2.0, VIEW);
            let ahead = origin + dir * (bounds.1 - bounds.0).length() / 4.0;
            let at = camera.matrix(VIEW) * ahead.extend(1.0);
            assert!(at.z > 0.0 && at.z < at.w, "{at}");
        }
    }

    #[test]
    fn the_matrix_is_never_broken() {
        let nothing = (Vec3::ZERO, Vec3::ZERO);
        let point = (Vec3::splat(5.0), Vec3::splat(5.0));
        for bounds in sizes().into_iter().chain([nothing, point]) {
            let mut camera = Camera::fit(bounds);
            let check = |camera: &Camera| {
                for view in [VIEW, Vec2::ZERO, vec2(1.0, 4000.0)] {
                    let m = camera.matrix(view);
                    assert!(m.is_finite() && m.determinant() != 0.0, "{camera:?}");
                    let (origin, dir) = camera.ray(view / 3.0, view);
                    assert!(origin.is_finite() && dir.is_normalized());
                }
            };
            check(&camera);
            for steps in [1.0, 500.0, -3.0, -500.0, 1e30, -1e30, 12.0] {
                camera.zoom(steps);
                check(&camera);
                camera.pan(vec2(1e9, -1e9), VIEW);
                check(&camera);
                // The camera may now face away from the model.
                camera.spin(vec2(393.0, 1e6));
                check(&camera);
                camera.pan(vec2(5.0, 5.0), Vec2::ZERO);
                camera.spin(vec2(0.0, -300.0));
                check(&camera);
            }
        }
    }

    #[test]
    fn dragging_moves_what_is_under_the_cursor() {
        for bounds in sizes() {
            for view in VIEWS {
                let mut camera = Camera::fit(bounds);
                let target = camera.target;
                camera.pan(vec2(30.0, -20.0), view);
                let at = pixel(&camera, target, view);
                assert!(at.distance(view / 2.0 + vec2(30.0, -20.0)) < 0.1, "{at}");

                let mut camera = Camera::fit(bounds);
                let near = target + (camera.eye().as_vec3() - target) * 0.1;
                camera.spin(vec2(10.0, 0.0));
                assert!(pixel(&camera, near, view).x > view.x / 2.0 + 1.0);
                let mut camera = Camera::fit(bounds);
                camera.spin(vec2(0.0, 10.0));
                assert!(pixel(&camera, near, view).y > view.y / 2.0 + 1.0);
            }
        }
    }

    #[test]
    fn zooming_in_and_back_out_returns() {
        let mut camera = Camera::fit(sizes()[2]);
        let start = camera.distance;
        camera.zoom(3.0);
        assert!(camera.distance < start * 0.8);
        camera.zoom(-3.0);
        assert!((camera.distance - start).abs() < start * 1e-4);
    }
}
