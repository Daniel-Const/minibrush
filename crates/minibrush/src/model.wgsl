// More than one uniform buffer or texture wouldn't work everywhere. On OpenGL
// 3.3 with compute shaders, which is what NVIDIA's driver gives, wgpu 31 never
// says which is which, and the driver takes the first one for them all.
struct Scene {
    camera: mat4x4f,
    palette: array<vec4f, 256>,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var pixels: texture_2d<u32>;

struct Corner {
    @location(0) position: vec3f,
    // In pixels.
    @location(1) uv: vec2f,
    // The first and last pixel of the triangle, across and down.
    @location(2) area: vec4u,
    @location(3) place_x: vec4f,
    @location(4) place_y: vec4f,
    @location(5) place_z: vec4f,
    @location(6) place_w: vec4f,
}

struct Point {
    @builtin(position) position: vec4f,
    // Taken inside the triangle, also where only a part of a screen pixel is.
    @location(0) @interpolate(perspective, centroid) uv: vec2f,
    @location(1) @interpolate(flat, either) area: vec4u,
}

@vertex
fn vertex(corner: Corner) -> Point {
    let place = mat4x4f(corner.place_x, corner.place_y, corner.place_z, corner.place_w);
    var point: Point;
    point.position = scene.camera * (place * vec4f(corner.position, 1.0));
    point.uv = corner.uv;
    point.area = corner.area;
    return point;
}

@fragment
fn fragment(point: Point) -> @location(0) vec4f {
    // On the very edge of a triangle, rounding can still end up next door. A
    // click finds its pixel the same way, in PixelArea::pixel.
    let area = vec4i(point.area);
    let pixel = clamp(vec2i(floor(point.uv)), area.xy, area.zw);
    let entry = textureLoad(pixels, pixel, 0).r;
    let colour = scene.palette[entry];
    if colour.a == 0.0 {
        discard;
    }
    return vec4f(colour.rgb, 1.0);
}
