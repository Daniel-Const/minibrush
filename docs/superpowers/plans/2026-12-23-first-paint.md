# minibrush: First Paint Implementation Plan (build steps 1 and 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Open a `.glb`, have it unwrapped automatically, choose the pixel size, paint it with a pencil and fill, undo, and save a `.glb` that works in Godot and Blender.

**Architecture:** A Rust workspace. `minibrush-core` holds all geometry, unwrapping and painting with no graphics. `minibrush-io` reads and writes files. `minibrush-ui` is our own small pixel UI that only produces a list of quads. `minibrush` is the app, drawing with wgpu. The texture is an array of palette numbers on the CPU, and the GPU only looks colours up.

**Tech Stack:** Rust 1.100, edition 2024, wgpu 31, winit 0.30.13, glam 0.34, bytemuck 1.25, serde_json 1, png 0.18, zune-jpeg 0.5, rfd 0.18, pollster 1. Blender 5.3 and Godot 4.8 for round-trip checks.

**Spec:** `docs/superpowers/specs/2026-12-23-minibrush-design.md`. Look and icon source: `docs/superpowers/specs/assets/minibrush-mockup.html`.

**Not in this plan:** build steps 3 to 7 (windows, colour picker, shading tools, mirror, line, brush sizes, map painting, cut/join/move, Reload, lighting switch, OBJ, recovery copy). Each gets its own plan. Where a choice here exists to support them, it says so.

## Global Constraints

- `minibrush-core` has no graphics, window or file dependencies. `minibrush-ui` knows nothing about models.
- wgpu devices are requested with `Limits::downlevel_webgl2_defaults()` (plus the adapter's texture resolution) and no optional features, so OpenGL ES 3.0 machines work.
- Draw only when something changes. winit runs with `ControlFlow::Wait`. No idle animation.
- 4x anti-aliasing on real graphics cards, none when `AdapterInfo::device_type == Cpu`. Measured on this machine under the potato limits, full screen 1280 x 720: p95 10 ms without, 28 ms with.
- Texture sizes minibrush creates: 16, 32, 64, 128, 256, square. Kept textures may be any size up to 256 x 256.
- Palette: at most 256 entries. Entry 0 is blank `#c8c8d0`, entry 1 is clear (alpha 0). Ramps made by minibrush have 4 shades, dark to light, and the main colour is the third.
- Colours are sRGB bytes end to end. A palette colour must reach the screen and the PNG unchanged.
- Results are deterministic: no iteration over `HashMap` order, no time or randomness in core.
- Text shown to people is short, plain and friendly. UK spelling ("Colours").
- Work on a branch `first-paint`. Commit after each task. Do not push unless Daniel asks.
- Library APIs move: check docs.rs for the pinned version before using wgpu, winit or rfd calls from memory.

## Review Focus

1. **A model with other textures (normal map, glow) on the same UVs.** They must still line up after saving. (Test in Task 12)
2. **Blender objects with unapplied, uneven or negative scale.** Pixels stay the same size on the model, and picking hits the visible side. (Tasks 2, 4 and 7)
3. **Messy faces: zero-area, doubled, or three faces on one edge.** Opening works, nothing panics, and the triangle count is unchanged on save. (Tasks 1, 6 and 12)
4. **A model too detailed for a 256 texture.** A clear message appears and the model already open stays open. (Tasks 7 and 14)
5. **Saving to a place that can't be written.** An error is shown, the painting is untouched and still counts as unsaved, and any existing file is not damaged. (Tasks 12 and 14)

## File Map

```
Cargo.toml                      workspace, shared versions, release profile
crates/minibrush-core/src/
  model.rs      welded triangles, quads, edges, parts
  bvh.rs        ray casting
  unfold.rs     group triangles into flat islands
  layout.rs     snap to grid, pack, choose pixel size
  texels.rs     which triangle owns which pixel, neighbours across seams
  palette.rs    entries, ramps, building from an image
  carry.rs      move colours from an old layout to a new one
  document.rs   painting operations, state, undo
  start.rs      what a file brings with it, and turning that into a document
crates/minibrush-io/src/
  container.rs  .glb/.gltf bytes to JSON plus buffers, and back
  accessor.rs   typed reads and raw element copies
  read.rs       open
  image.rs      PNG/JPEG decode, indexed PNG encode with ramp data
  write.rs      save
crates/minibrush-ui/src/
  font.rs icons.rs atlas.rs    data from the mockup, packed in one texture
  draw.rs ui.rs                quads and widgets
crates/minibrush/src/
  main.rs app.rs               window, input, commands
  camera.rs gpu.rs model_view.rs ui_view.rs offscreen.rs bench.rs
xtask/src/main.rs              snelly, roundtrip, bench
tools/                         Blender and Godot scripts
assets/snelly.glb
.github/workflows/ci.yml
```

---

### Task 1: Workspace and welded model

**Files:**
- Modify: `Cargo.toml` (becomes the workspace root; the old package and `src/main.rs` go away)
- Create: `crates/minibrush-core/{Cargo.toml,src/lib.rs,src/model.rs}`
- Test: `crates/minibrush-core/tests/model.rs`, `crates/minibrush-core/tests/common/mod.rs`

**Interfaces:**
- Produces (re-exports `glam`):

```rust
pub struct SourceTri { pub pos: [Vec3; 3], pub surface: u32, pub weld_group: u32 }
pub struct MeshCopy { pub surfaces: std::ops::Range<u32>, pub transform: Mat4 } // extra instances of a mesh
pub struct Model {
    pub positions: Vec<Vec3>, pub tris: Vec<Tri>, pub faces: Vec<Face>, pub edges: Vec<Edge>,
    pub tri_edges: Vec<[u32; 3]>,        // edge k joins corner k and k+1
    pub part_count: u32, pub bounds: (Vec3, Vec3), pub copies: Vec<MeshCopy>,
}
pub struct Tri { pub v: [u32; 3], pub face: u32, pub surface: u32, pub normal: Vec3, pub degenerate: bool }
pub struct Face { pub tris: Vec<u32>, pub corners: Vec<u32>, pub normal: Vec3, pub part: u32 }
pub struct Edge { pub v: [u32; 2], pub tris: Vec<u32>, pub inside_face: bool, pub angle: f32 } // radians, 0 = flat
impl Model { pub fn build(tris: Vec<SourceTri>, copies: Vec<MeshCopy>) -> Model }
```

- `common/mod.rs` produces `cube()`, `cylinder(sides)`, `ball(rings, sides)`, `open_grid(w, h)`, `messy()` as `Vec<SourceTri>`, all unit-ish size with outward counter-clockwise winding.

- [ ] **Step 1: Create the workspace.** Members `crates/*` and `xtask`, resolver 3, versions from Tech Stack in `[workspace.dependencies]`, and a release profile with `lto = "thin"`, `codegen-units = 1`, `strip = true`. Set `[profile.dev.package."*"] opt-level = 2` so tests run fast.

- [ ] **Step 2: Write the failing tests**

```rust
#[test] fn cube_becomes_six_quads() {
    let m = Model::build(cube(), vec![]);
    assert_eq!((m.positions.len(), m.tris.len(), m.faces.len(), m.part_count), (8, 12, 6, 1));
    assert!(m.faces.iter().all(|f| f.corners.len() == 4));
    assert_eq!(m.edges.iter().filter(|e| e.inside_face).count(), 6);
}
#[test] fn triangle_order_is_kept() // tris[i] has the same three positions as input i, for messy()
#[test] fn separate_weld_groups_never_join() // two cubes sharing a wall, groups 0 and 1 => part_count 2
#[test] fn bent_quad_joins_up_to_20_degrees() // 15 degree fold => 1 face; 30 degree fold => 2 faces
#[test] fn messy_input_is_safe() {
    // messy(): one zero-area tri, one duplicated tri, three tris on one edge
    let m = Model::build(messy(), vec![]);
    assert_eq!(m.tris.len(), messy().len());
    assert!(m.tris.iter().any(|t| t.degenerate));
}
```

- [ ] **Step 3: Run** `cargo test -p minibrush-core`. Expected: fails to compile, `Model` not found.

- [ ] **Step 4: Implement `Model::build`.** Weld positions within a weld group that match after rounding to `1e-5 x` the bounds diagonal. Quad pairing: collect triangle pairs sharing an edge with fold up to 20 degrees, same surface, consistent winding, and a convex result. Score by how far the four corners are from 90 degrees plus the fold, then take pairs greedily by (score, lower triangle index). Parts are connected through shared welded edges. Degenerate means area below `1e-10 x` diagonal squared; those get their own face and never pair.

- [ ] **Step 5: Run** `cargo test -p minibrush-core`. Expected: all pass.

- [ ] **Step 6: Commit** `feat: workspace and welded model`

---

### Task 2: Read glTF

**Files:**
- Create: `crates/minibrush-io/{Cargo.toml,src/lib.rs,src/container.rs,src/accessor.rs,src/read.rs,src/image.rs}`, `crates/minibrush-core/src/start.rs`
- Test: `crates/minibrush-io/tests/read.rs`, `crates/minibrush-io/tests/common/mod.rs`

**Interfaces:**
- Consumes: `SourceTri`, `MeshCopy`, `Model::build`.
- Produces in core `start.rs`:

```rust
pub struct StartPaint {
    pub surfaces: Vec<SurfacePaint>,                 // indexed by Tri::surface
    pub uv: Option<Vec<[Vec2; 3]>>,                  // per tri, 0..1, y down; None if any surface lacks UVs
    pub vertex_colours: Option<Vec<[[u8; 4]; 3]>>,   // per tri, sRGB
}
pub struct SurfacePaint { pub colour: [u8; 4], pub image: Option<Arc<Image>> }
pub struct Image { pub size: UVec2, pub rgba: Vec<[u8; 4]>, pub ours: Option<Indexed> }
pub struct Indexed { pub px: Vec<u8>, pub entries: Vec<[u8; 4]>, pub ramps: Vec<(u8, u8)> } // (first, len)
```

- Produces in io:

```rust
pub struct Opened { pub model: Model, pub start: StartPaint, pub source: GltfSource, pub made_by_us: bool }
pub fn open(path: &Path) -> Result<Opened, OpenError>
pub fn open_bytes(bytes: &[u8]) -> Result<Opened, OpenError>      // .glb only
pub struct GltfSource { pub(crate) json: serde_json::Value, pub(crate) buffers: Vec<Vec<u8>>, pub(crate) prims: Vec<PrimRef> }
pub(crate) struct PrimRef { mesh: usize, prim: usize, corners: Vec<u32> } // source vertex per corner, 3 per tri, in Model order
pub enum OpenError { NotFound, NotAModel, Compressed(String), NeedsExtension(String), Broken(String), Empty }
```

`OpenError` implements `Display` with the text shown to people. Use for `Compressed`: "This file uses Draco compression, which minibrush can't read yet. Try exporting again with compression turned off."

We keep raw JSON, not a typed glTF library, because saving must preserve parts of the file we don't understand.

- [ ] **Step 1: Write a small glb builder in `common/mod.rs`** that takes JSON plus byte chunks and returns bytes, so each test shows the file it uses.

- [ ] **Step 2: Write the failing tests**

```rust
#[test] fn reads_a_quad()                        // 2 tris, 1 face, uv present, colour from baseColorFactor
#[test] fn linear_factor_becomes_srgb()          // factor 0.2140411 => 127 or 128 per channel
#[test] fn world_scale_is_applied()              // node scale [2,1,1] => bounds width doubles
#[test] fn negative_scale_keeps_outward_normals()// node scale [-1,1,1] on a cube: every normal points away from the centre
#[test] fn materials_share_weld_group()          // one mesh, two primitives sharing an edge => part_count 1
#[test] fn second_node_of_a_mesh_is_a_copy()     // tris not repeated, copies.len() == 1
#[test] fn skinned_mesh_opens_in_rest_pose()     // node transform ignored, joint x inverse bind applied
#[test] fn strips_and_fans_become_triangles()
#[test] fn interleaved_normalised_and_sparse_accessors_read()
#[test] fn gltf_with_outside_files_opens()       // .bin and .png beside it, a %20 in the name, and a data: URI
#[test] fn draco_gives_a_plain_message()         // Err(Compressed(_))
#[test] fn cut_short_file_is_an_error()          // every prefix of a valid file returns Err, never panics
#[test] fn points_only_file_is_empty()           // Err(Empty)
```

- [ ] **Step 3: Run** `cargo test -p minibrush-io`. Expected: fails to compile.

- [ ] **Step 4: Implement.** Bounds-check every offset and index. Refuse any `extensionsRequired` entry other than `KHR_materials_unlit`, `KHR_texture_transform`, `KHR_mesh_quantization`, `KHR_materials_*`. Apply `KHR_texture_transform` to the UVs of the base colour texture. Read only meshes reachable from the scene; leave the rest alone. Each glTF mesh is one weld group and each primitive is one surface. Swap two corners when the world transform has a negative determinant, and record `PrimRef::corners` in the file's own order. Decode JPEG with zune-jpeg and PNG with png. `Image::ours` is set only when the PNG is indexed and has a `minibrush` text chunk.

- [ ] **Step 5: Run** `cargo test -p minibrush-io`. Expected: all pass.

- [ ] **Step 6: Commit** `feat: read glTF files`

---

### Task 3: A first Snelly

**Files:**
- Create: `tools/make_snelly.py`, `assets/snelly.glb`, `xtask/{Cargo.toml,src/main.rs}`
- Test: `crates/minibrush-io/tests/snelly.rs`

**Interfaces:**
- Consumes: `minibrush_io::open`.
- Produces: `cargo xtask snelly` (alias in `.cargo/config.toml`), which runs `blender -b --factory-startup -P tools/make_snelly.py -- assets/snelly.glb`.

- [ ] **Step 1: Write the failing test**

```rust
#[test] fn snelly_is_what_we_expect() {
    let o = open(&asset("snelly.glb")).unwrap();
    assert!((150..=600).contains(&o.model.tris.len()));
    assert!(o.model.part_count >= 7); // body, shell, 2 eyes, 2 tanks, strap at least
    let quads = o.model.faces.iter().filter(|f| f.corners.len() == 4).count();
    assert!(quads * 2 > o.model.faces.len());
    let (lo, hi) = o.model.bounds;
    assert!((lo.x + hi.x).abs() < 1e-3); // symmetrical left to right, for Mirror later
}
```

- [ ] **Step 2: Run it.** Expected: FAIL, file missing.

- [ ] **Step 3: Write the Blender script.** Take the shape and proportions from `parts()` in the mockup, turned so the snail is symmetrical across X and faces -Y in Blender. Real quads. Plain materials named Body, Shell, Eye, Jetpack, Flame, Strap using the mockup's main ramp colours. An armature with bones Root, Head, Eye.L, Eye.R and Jetpack, and one 24-frame action named `Bob`. Export with animations and skins, without compression.

- [ ] **Step 4: Run** `cargo xtask snelly && cargo test -p minibrush-io --test snelly`. Expected: PASS. Render one frame in Blender from the front three-quarter view and look at it: it must read as a snail with a jetpack.

- [ ] **Step 5: Commit** `feat: first Snelly model`

---

### Task 4: Ray casting, camera and offscreen drawing

**Files:**
- Create: `crates/minibrush-core/src/bvh.rs`, `crates/minibrush/{Cargo.toml,src/lib.rs,src/camera.rs,src/gpu.rs,src/model_view.rs,src/offscreen.rs,src/model.wgsl}`
- Test: `crates/minibrush-core/tests/bvh.rs`, `crates/minibrush/tests/draw.rs`, unit tests in `camera.rs`

**Interfaces:**
- Produces:

```rust
// core
pub struct Hit { pub tri: u32, pub bary: [f32; 3], pub distance: f32 }
impl Bvh { pub fn build(m: &Model) -> Bvh; pub fn cast(&self, m: &Model, origin: Vec3, dir: Vec3) -> Option<Hit> }
// app
pub struct Camera { pub yaw: f32, pub pitch: f32, pub distance: f32, pub target: Vec3 }
impl Camera {
    pub fn fit(bounds: (Vec3, Vec3)) -> Camera;                     // front three-quarter view
    pub fn matrix(&self, viewport: Vec2) -> Mat4;
    pub fn ray(&self, cursor: Vec2, viewport: Vec2) -> (Vec3, Vec3);
    pub fn spin(&mut self, delta: Vec2); pub fn pan(&mut self, delta: Vec2, viewport: Vec2); pub fn zoom(&mut self, steps: f32);
}
pub struct Gpu { pub device: wgpu::Device, pub queue: wgpu::Queue, pub format: wgpu::TextureFormat, pub samples: u32, pub software: bool }
impl Gpu { pub async fn headless() -> Result<Gpu, GpuError>; pub async fn for_window(window: Arc<Window>) -> Result<(Gpu, wgpu::Surface<'static>), GpuError> }
pub struct Picture<'a> { pub model: &'a Model, pub uv: &'a [[Vec2; 3]], pub size: UVec2, pub px: &'a [u8], pub entries: &'a [[u8; 4]] } // uv in pixels
impl ModelView {
    pub fn new(gpu: &Gpu) -> Self;
    pub fn set_model(&mut self, gpu: &Gpu, p: &Picture);
    pub fn update_pixels(&mut self, gpu: &Gpu, size: UVec2, px: &[u8], area: URect);
    pub fn update_palette(&mut self, gpu: &Gpu, entries: &[[u8; 4]]);
    pub fn draw(&self, pass: &mut wgpu::RenderPass, gpu: &Gpu, matrix: Mat4);
}
pub fn render_to_rgba(gpu: &Gpu, size: UVec2, clear: [u8; 4], draw: impl FnOnce(&mut wgpu::RenderPass)) -> Vec<[u8; 4]>
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn cast_agrees_with_checking_every_triangle() // ball(12, 16), 500 fixed rays
#[test] fn doubled_faces_hit_the_side_facing_you()    // two tris back to back: normal . dir < 0
#[test] fn ray_through_centre_hits_the_target()       // camera, also for models 0.001 and 10_000 units wide
#[test] fn colours_come_out_exactly() {
    // unit quad filling the view, 2 x 2 texture, entries #f28b3c #7cc451 #1a1830 #ffbb5e
    // the centre of each quarter is exactly that colour, byte for byte
}
#[test] fn clear_pixels_show_the_background()         // entry with alpha 0
#[test] fn copies_are_drawn()                         // model with one MeshCopy shifted right shows in both places
```

- [ ] **Step 2: Run** `cargo test -p minibrush -p minibrush-core`. Expected: fails to compile.

- [ ] **Step 3: Implement.** Backends come from `Backends::from_env()`, else `PRIMARY | GL`. Prefer a surface format without sRGB conversion; if only sRGB formats exist, convert palette entries to linear on upload. The index texture is `R8Uint` and the palette is a 256 x 1 `Rgba8Unorm` texture, both read with `textureLoad`. Discard alpha 0. No back-face culling. Depth is `Depth24Plus`. Near and far planes come from the bounds, so tiny and huge models both work.

- [ ] **Step 4: Run the tests twice**, normally and on the software renderer:

```bash
cargo test -p minibrush -p minibrush-core
WGPU_BACKEND=gl LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json cargo test -p minibrush
```

Expected: all pass both times.

- [ ] **Step 5: Commit** `feat: draw a model offscreen`

---

### Task 5: The window

**Files:** Create `crates/minibrush/src/{main.rs,app.rs}`, `.github/workflows/ci.yml`. Test: unit tests in `app.rs`.

**Interfaces:**
- Produces: `App` holding the window, `Gpu`, `Camera`, `ModelView` and the open file; `enum Command { Open(PathBuf), Save, SaveAs(PathBuf), Undo, Redo }`; `App::run(&mut self, Command)`; `App::message: Option<String>` for text shown to people.

- [ ] **Step 1:** Write `fn starting_layout(tris: usize) -> (Vec<[Vec2; 3]>, UVec2)`, a placeholder giving every triangle a pixel coloured by its surface's material, so Snelly shows before unwrapping exists. Test: every UV lies inside the returned size.
- [ ] **Step 2:** Build the window: title `minibrush`, background `#3a3468`, `assets/snelly.glb` embedded with `include_bytes!` and shown on launch, spin, pan and zoom from the spec's controls table (left drag spins everywhere for now), `Ctrl+O` through `rfd::AsyncFileDialog` on a thread that reports back by `EventLoopProxy`, dropped files, and a path as the first command-line argument. If opening fails, keep the current model and set `message`, shown in the window title until Task 14.
- [ ] **Step 3:** Request a redraw only on input, resize or a finished command. Handle lost and outdated surfaces by reconfiguring, and skip drawing at zero size.
- [ ] **Step 4:** Run `cargo run --release`, spin Snelly, open another `.glb`, minimise and restore. Then leave it alone and run `top -b -d 5 -n 3 -p $(pgrep -x minibrush)`. Expected: 0.0% CPU in the last sample.
- [ ] **Step 5:** Add CI: on Linux `cargo test --workspace` with Mesa's software renderer, `cargo clippy --workspace -- -D warnings`, `cargo fmt --check`; on Windows `cargo build --workspace`.
- [ ] **Step 6: Commit** `feat: window that shows Snelly`

---

### Task 6: Unfold into flat pieces

**Files:** Create `crates/minibrush-core/src/unfold.rs`. Test: `crates/minibrush-core/tests/unfold.rs`.

**Interfaces:**
- Produces:

```rust
pub struct Seams { pub cut: Vec<bool> }                     // per Model::edges
pub struct Island { pub tris: Vec<u32>, pub corners: Vec<[u32; 3]>, pub points: Vec<Vec2> } // points in model units
pub fn auto_unfold(m: &Model) -> (Seams, Vec<Island>)
pub fn unfold(m: &Model, seams: &Seams) -> (Seams, Vec<Island>)  // never joins across a cut; may cut more if it can't lie flat
```

- [ ] **Step 1: Write the failing tests**, run over cube, cylinder(8), ball(6, 8), open_grid(4, 4), messy and Snelly unless noted:

```rust
#[test] fn every_real_triangle_is_in_one_island()  // degenerate ones are in none
#[test] fn nothing_overlaps()                      // no two triangles of an island share more than 1e-4 of the smaller area
#[test] fn sizes_are_true()                        // every 2D edge length equals its 3D length within 0.1%
#[test] fn few_pieces() // cube <= 2, cylinder(8) <= 3, open_grid == 1
#[test] fn seams_prefer_sharp_edges()              // cylinder(8): every edge between a side and a cap that is joined <= 1 per cap
#[test] fn same_input_same_result()
#[test] fn unfold_respects_cuts()                  // cut one edge of open_grid's middle row line: more seams, still flat
#[test] fn five_thousand_triangles_in_time()       // #[ignore] in debug; release under 1 s
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test unfold`. Expected: fails to compile.

- [ ] **Step 3: Implement one shared routine used by both functions.** Start with every non-degenerate triangle as its own island. Visit candidate edges in this order: inside a face first, then smallest fold angle rounded to whole degrees, then longest, then lowest index. For each, move the second island rigidly so the edge lines up and join them if no triangles overlap. `auto_unfold` also requires that the joined island fills at least half of its smallest enclosing rectangle (tried along each edge direction), except when the fold is 1 degree or less. `unfold` skips that rule and only considers edges that aren't cut. Edges with more or fewer than two triangles, or with inconsistent winding, are always cut. After joining, an edge whose two sides coincide counts as joined, and everything else is cut. Use bounding boxes to skip most overlap tests.

- [ ] **Step 4: Run** `cargo test -p minibrush-core --test unfold && cargo test --release -p minibrush-core --test unfold -- --ignored`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: unfold models into flat pieces`

---

### Task 7: Snap, pack and choose pixel size

**Files:**
- Create: `crates/minibrush-core/src/layout.rs`
- Test: `crates/minibrush-core/tests/layout.rs`

**Interfaces:**
- Consumes: `Island`, `Model`.
- Produces:

```rust
pub struct Layout { pub size: UVec2, pub uv: Vec<[Vec2; 3]>, pub island: Vec<u32>, pub texel: f32 } // uv in pixels; texel = model units per pixel
pub fn lay_out(m: &Model, islands: &[Island], texel: f32) -> Option<Layout>   // None if it needs more than 256
pub struct PixelSizes { pub texels: Vec<f32>, pub default: usize }             // chunky to fine
pub fn pixel_sizes(m: &Model, islands: &[Island]) -> Result<PixelSizes, TooDetailed>
pub struct TooDetailed;
```

- `TooDetailed` displays: "This model has too many faces for a pixel art texture. Try a simpler version of it."

- [ ] **Step 1: Write the failing tests**, over the same models as Task 6, at the default pixel size and at both ends of the slider:

```rust
#[test] fn pieces_never_touch()            // mark every pixel each island touches: no pixel twice, and one empty pixel between islands
#[test] fn every_face_gets_a_pixel()       // each non-degenerate tri's UV box touches at least one pixel
#[test] fn straight_edges_follow_the_grid()// four-cornered faces within 5 degrees of square, sides >= 4 px: |dx| or |dy| < 0.1 px
#[test] fn pixels_are_even()               // faces with every side >= 4 px: each side within 25% of its true length / texel
#[test] fn uneven_object_scale_is_even()   // cube built with scale [3, 1, 1]: same check passes
#[test] fn default_is_64()                 // Snelly: size == 64 x 64
#[test] fn sliding_finer_never_shrinks()   // texture size is non-decreasing along texels
#[test] fn too_detailed_is_an_error()      // 70_000 separate triangles
#[test] fn same_input_same_result()
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test layout`. Expected: fails to compile.

- [ ] **Step 3: Implement `lay_out`:**
  1. **Turn** each island so its main edge direction (edge directions modulo 90 degrees, weighted by length, ignoring edges inside faces) is level.
  2. **Snap** in pixel units. Points linked by an upright edge (within 5 degrees) share a column line, and points linked by a level edge share a row line. Round each line to a whole pixel, keeping their order and at least one pixel between lines joined by an edge. Leave other points where they are. If any triangle flips, or triangles overlap, use the unsnapped island.
  3. **Grow** any triangle's island by the smallest uniform amount if it would otherwise be under a tenth of a pixel wide. (This satisfies "every face gets a pixel".)
  4. **Pack** by the exact pixels each island touches, largest area first, trying 0 and 90 degrees at the lowest then leftmost free spot, in the smallest size from 16 to 256 that fits. Keep one empty pixel between islands. Store each row as four `u64`s so tests are shifts and ANDs.
  5. **Inset** the outline points by 1/32 pixel along the inward direction, so edges exactly on a pixel line never pick up the gap. This is stored in the layout, so reopening and saving never shifts it again.

  Degenerate triangles get the UV of any corner of island 0.

- [ ] **Step 4: Implement `pixel_sizes`.** Find by 12-step bisection the finest texel that fits 64. If none fits, try 128, then 256, else `TooDetailed`. Steps are `default x 2^(-k/2)` for k from -4 to 4, keeping those that fit.

- [ ] **Step 5: Run** `cargo test -p minibrush-core --test layout`. Expected: all pass. Write Snelly's layout to a PNG in the target folder and look at it: body and shell should be large connected pieces.

- [ ] **Step 6: Commit** `feat: pixel-aligned layout and packing`

---

### Task 8: Which pixel is where

**Files:**
- Create: `crates/minibrush-core/src/texels.rs`
- Test: `crates/minibrush-core/tests/texels.rs`

**Interfaces:**
- Consumes: `Model`, `Seams`, `Layout`.
- Produces (a pixel index is `y * width + x`):

```rust
pub const NONE: u32 = u32::MAX;
pub struct Texels { pub size: UVec2, pub tri: Vec<u32>, pub bary: Vec<[f32; 3]>, pub shared: bool }
impl Texels {
    pub fn build(m: &Model, seams: &Seams, l: &Layout) -> Texels;
    pub fn at(&self, l: &Layout, hit_tri: u32, bary: [f32; 3]) -> u32;
    pub fn neighbours(&self, px: u32) -> &[u32];      // includes pixels across seams, sorted
    pub fn position(&self, m: &Model, px: u32) -> Vec3;
}
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn every_visible_spot_has_an_owned_pixel()  // 20 fixed points per triangle: at() is owned, by the same island
#[test] fn neighbours_go_both_ways()
#[test] fn neighbours_are_close_on_the_model()      // distance <= 2.5 x texel, for every pair
#[test] fn you_can_walk_the_whole_part()            // flood from any pixel of cylinder(8) reaches all its pixels despite seams
#[test] fn touching_strips_are_not_neighbours()     // island pixels next to each other on the map but far apart on the model
#[test] fn stacked_uvs_are_reported()               // two faces on the same UVs: shared == true; Snelly: false
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test texels`. Expected: fails to compile.

- [ ] **Step 3: Implement.** A pixel belongs to the triangle containing its centre, else to the one covering most of it. `bary` is the closest point on that triangle to the pixel centre. Pixels next to each other on the map are neighbours when their triangles are the same or share a welded vertex. Across a cut edge, step along it in half pixels and link the pixels on both sides. `shared` means triangles from different faces cover the same pixel centre by more than their common edge.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat: pixel ownership and neighbours`

---

### Task 9: Palette, painting and undo

**Files:**
- Create: `crates/minibrush-core/src/palette.rs`, `crates/minibrush-core/src/document.rs`
- Test: `crates/minibrush-core/tests/painting.rs`

**Interfaces:**
- Consumes: everything from Tasks 1 to 8.
- Produces:

```rust
pub const BLANK: u8 = 0; pub const CLEAR: u8 = 1;
pub struct Palette { pub entries: Vec<[u8; 4]>, pub ramps: Vec<(u8, u8)> }
impl Palette {
    pub fn starter() -> Palette;                                     // blank, clear, then the mockup's 8 SHOW ramps in order
    pub fn add_ramp(&mut self, main: [u8; 3]) -> Option<u8>;         // index of the main shade; reuses a ramp whose main matches
}
pub struct State { pub seams: Seams, pub islands: Arc<Vec<Island>>, pub layout: Layout, pub texels: Texels, pub px: Vec<u8>, pub palette: Palette, pub sizes: Arc<PixelSizes>, pub size_step: Option<usize> }
pub enum FillMode { Face, Part, Patch, Everything }
pub struct Changes { pub pixels: Option<URect>, pub palette: bool, pub layout: bool }
pub struct Document { pub model: Arc<Model>, pub bvh: Arc<Bvh>, /* private: state, history */ }
impl Document {
    pub fn from_state(model: Arc<Model>, state: State) -> Document;
    pub fn state(&self) -> &State;
    pub fn pencil(&mut self, hit: &Hit, colour: u8);                 // joins the current stroke
    pub fn end_stroke(&mut self);
    pub fn fill(&mut self, hit: &Hit, mode: FillMode, colour: u8);   // one undo step
    pub fn undo(&mut self) -> bool; pub fn redo(&mut self) -> bool;
    pub fn take_changes(&mut self) -> Changes;
    pub fn unsaved(&self) -> bool; pub fn mark_saved(&mut self);
}
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn one_click_changes_one_pixel()
#[test] fn a_stroke_is_one_undo()                 // 30 pencil calls, end_stroke, undo => original pixels
#[test] fn painting_the_same_colour_adds_no_undo()
#[test] fn fill_face_part_patch_everything()      // two-part model: exact pixel sets for each mode
#[test] fn patch_crosses_seams()                  // cylinder(8) side painted one colour: Patch from one pixel recolours it all
#[test] fn clear_pixels_are_left_alone()          // pencil and every fill mode
#[test] fn redo_goes_away_after_new_paint()
#[test] fn undo_keeps_200_steps()
#[test] fn unsaved_follows_undo()                 // save, paint, undo => unsaved() == false
#[test] fn changes_report_the_painted_area()
#[test] fn add_ramp_puts_main_third_and_orders_dark_to_light()
#[test] fn add_ramp_when_full_returns_none()
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test painting`. Expected: fails to compile.

- [ ] **Step 3: Implement.** Pixel edits are stored in history as `(pixel, before, after)` lists. Layout and palette changes are stored as a whole `State`. New ramp shades are made in OKLab: darker shades lean slightly towards purple and lighter ones towards yellow, like the mockup's ramps.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat: pencil, fill and undo`

---

### Task 10: Painting survives a pixel size change

**Files:**
- Create: `crates/minibrush-core/src/carry.rs`
- Modify: `crates/minibrush-core/src/document.rs`
- Test: `crates/minibrush-core/tests/carry.rs`

**Interfaces:**
- Produces:

```rust
pub struct Spot { pub tri: u32, pub bary: [f32; 3], pub position: Vec3, pub normal: Vec3 }
pub trait Before<C> { fn colour(&self, spot: &Spot) -> Option<C>; }   // "where was this spot before?" Reload will add its own
pub struct SameModel<'a> { pub layout: &'a Layout, pub texels: &'a Texels, pub px: &'a [u8] }  // Before<u8>
pub fn carry<C: Copy + Eq>(m: &Model, l: &Layout, t: &Texels, before: &dyn Before<C>) -> Vec<Option<C>>
impl Document {
    pub fn set_size_step(&mut self, step: usize);   // always computed from the state before sliding began
    pub fn finish_resize(&mut self);                // makes it one undo step; also called by any paint or undo
}
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn sliding_away_and_back_loses_nothing()  // random-looking fixed paint; steps d, d-4, d+3, d => identical px
#[test] fn face_colours_survive_every_step()      // each cube face its own colour: after any step, every pixel matches its face
#[test] fn finer_keeps_the_picture()              // step d => d+2: 200 fixed spots on the model keep their colour in >= 95% of cases
#[test] fn one_undo_undoes_the_whole_slide()
#[test] fn seams_are_kept()                       // state().seams unchanged after resize
#[test] fn painting_mid_slide_starts_from_what_you_see()
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test carry`. Expected: fails to compile.

- [ ] **Step 3: Implement.** For each owned pixel, sample five spots: its centre and four points a quarter pixel away, each moved to the nearest point on its triangle. The most common colour wins, and the centre breaks ties. `None` becomes blank.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat: painting survives pixel size changes`

---

### Task 11: Start from what the file already has

**Files:**
- Modify: `crates/minibrush-core/src/start.rs`, `crates/minibrush-core/src/palette.rs`
- Test: `crates/minibrush-core/tests/start.rs`

**Interfaces:**
- Consumes: `StartPaint`, `carry`, `Before`.
- Produces:

```rust
pub enum Notice { Unwrapped, Merged, Reduced }
pub fn start(model: Model, paint: &StartPaint) -> Result<(Document, Vec<Notice>), TooDetailed>
impl Palette { pub fn from_colours(px: &[Option<[u8; 4]>]) -> (Palette, Vec<u8>, bool) }  // bool: colours were reduced
```

- Notice text: `Unwrapped` "Some faces shared the same pixels, so I unwrapped this model again. Undo brings the old layout back." `Merged` "This model had several textures. I combined them into one." `Reduced` "This texture was too big or had too many colours for pixel art, so I simplified it. Your original file hasn't changed."

- [ ] **Step 1: Write the failing tests**, one per row of the spec's table:

```rust
#[test] fn our_own_file_reopens_exactly()         // Image::ours set: px, entries and ramps identical, layout uv == file uv x size, no notices
#[test] fn plain_texture_reopens_exactly()        // 32 x 16 RGBA, 20 colours: drawn colour of every owned pixel unchanged
#[test] fn stacked_uvs_are_unwrapped_again()      // [Unwrapped]; colour at the centre of each face kept; one undo restores the file's UVs
#[test] fn uvs_outside_the_texture_are_unwrapped()// repeats are followed when reading colours; undo is not offered
#[test] fn several_textures_become_one()          // [Merged]
#[test] fn uvs_without_texture_are_ignored()      // unwrapped, no notice, undo restores the file's UVs
#[test] fn material_colours_become_ramps()        // Snelly: 6 ramps first, each face filled with its material's main shade
#[test] fn vertex_colours_become_paint()
#[test] fn many_colours_are_reduced()             // 512 x 512 gradient => size <= 256, <= 256 entries, [Reduced]
#[test] fn cut_outs_stay_clear()                  // alpha 0 => CLEAR; alpha 128 and above => solid
#[test] fn colour_order_is_stable()               // from_colours twice gives equal palettes; each ramp has 1 to 4 shades, dark to light
```

- [ ] **Step 2: Run** `cargo test -p minibrush-core --test start`. Expected: fails to compile.

- [ ] **Step 3: Implement.** Read seams from kept UVs: an edge is joined when both sides have the same UVs within 1/1000 of the texture. A kept layout's `size_step` is `None`, and `sizes` comes from unfolding with those seams. When baking a texture, pick the slider step closest to the texture's own average pixel size. `from_colours`: exact up to 254 colours, otherwise median cut to 254. Group into ramps by hue (24 buckets plus grey), sort by lightness, and split into fours. After material colours, add the starter ramps while they fit.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat: keep colours and textures from opened files`

---

### Task 12: Save

**Files:**
- Create: `crates/minibrush-io/src/write.rs`
- Modify: `crates/minibrush-io/src/image.rs`
- Test: `crates/minibrush-io/tests/write.rs`

**Interfaces:**
- Consumes: `GltfSource`, `State`, `Model`.
- Produces:

```rust
pub fn save_glb(source: &GltfSource, model: &Model, state: &State, path: &Path) -> Result<(), SaveError>
pub fn glb_bytes(source: &GltfSource, model: &Model, state: &State) -> Vec<u8>
pub enum SaveError { CantWrite(String), DiskFull, Other(String) }   // Display is the text shown
```

- PNG text chunk, keyword `minibrush`: `{"version":1,"ramps":[[2,4],[6,4]]}`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn save_then_open_is_identical()          // Snelly, painted: px, entries, ramps and uv equal; made_by_us; no notices
#[test] fn saving_five_times_changes_nothing()    // open and save in a loop: uv bit-identical, file size stops growing
#[test] fn the_rest_of_the_file_is_untouched()    // nodes, skins, animations, extras, unknown extensions, cameras: equal JSON and equal accessor values
#[test] fn every_attribute_follows_its_corner()   // normals, tangents, joints, weights, _CUSTOM, morph targets: per corner values equal before and after
#[test] fn triangle_count_and_order_kept()        // including messy()
#[test] fn material_shows_the_paint()             // baseColorTexture set, factor rgb 1 with alpha kept, nearest sampler, clamp, COLOR_0 gone
#[test] fn other_textures_still_line_up()         // normalTexture on TEXCOORD_0: old UVs move to TEXCOORD_1 and its texCoord says 1
#[test] fn mesh_without_material_gets_one()       // metallic 0, roughness 1
#[test] fn gaps_are_filled()                      // every unowned pixel next to an owned one takes a neighbour's colour in the PNG
#[test] fn failed_save_keeps_the_old_file()       // read-only folder: Err(CantWrite), old bytes unchanged, no stray temporary file
```

- [ ] **Step 2: Run** `cargo test -p minibrush-io --test write`. Expected: fails to compile.

- [ ] **Step 3: Implement.** For each primitive, make one new vertex per distinct (source vertex, UV) pair in first-use order, and copy every attribute's raw bytes. Write indices as u16 when they fit, else u32. Add one image, sampler and texture for all painted materials. Then drop accessors, buffer views and images nothing uses any more, renumbering the known references (primitives, morph targets, skins, animations, images, sparse data, `EXT_mesh_gpu_instancing`). If an unknown extension contains a key named `bufferView` or `accessor`, skip that clean-up. Write to a temporary file in the same folder, flush it to disk, then rename.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat: save painted models`

---

### Task 13: The pixel UI pieces

**Files:**
- Create: `crates/minibrush-ui/{Cargo.toml,src/lib.rs,src/font.rs,src/icons.rs,src/atlas.rs,src/draw.rs,src/ui.rs}`, `crates/minibrush/src/{ui_view.rs,ui.wgsl}`
- Test: `crates/minibrush-ui/tests/ui.rs`, additions to `crates/minibrush/tests/draw.rs`

**Interfaces:**
- Produces (all positions in whole UI pixels; the app multiplies by a whole-number scale):

```rust
pub struct Quad { pub rect: [i16; 4], pub atlas: [u16; 4], pub colour: [u8; 4] }      // x, y, w, h
pub enum Icon { Fill, Pencil, Pick, Undo, Redo, Open, Save /* and the mockup's others */ }
pub fn atlas() -> (UVec2, Vec<[u8; 4]>)
pub fn text_width(s: &str) -> i16
pub struct Input { pub pointer: Option<IVec2>, pub down: bool, pub pressed: bool, pub released: bool, pub key_next: bool, pub key_use: bool, pub key_step: i32 }
pub enum Slide { None, Moving, Done }
impl Ui {
    pub fn begin(&mut self, input: Input, size: IVec2);
    pub fn panel(&mut self, r: IRect);
    pub fn label(&mut self, at: IVec2, text: &str, colour: [u8; 4]);
    pub fn button(&mut self, id: &'static str, r: IRect, icon: Option<Icon>, text: &str, on: bool) -> bool;
    pub fn swatch(&mut self, id: u32, r: IRect, colour: [u8; 4], on: bool) -> bool;
    pub fn slider(&mut self, id: &'static str, r: IRect, steps: usize, value: &mut usize) -> Slide;
    pub fn end(&mut self) -> Output;
}
pub struct Output { pub quads: Vec<Quad>, pub over_ui: bool, pub redraw: bool }
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn button_fires_on_release_inside()       // and not when released outside, or pressed outside
#[test] fn dragging_the_slider_off_it_still_slides()  // Moving while held, Done on release
#[test] fn pressing_ui_never_reaches_the_model()  // over_ui stays true until release
#[test] fn keyboard_reaches_every_widget()        // key_next cycles through, key_use presses, key_step moves the slider
#[test] fn every_label_character_has_a_shape()    // A-Z a-z 0-9 space . , ' ? ! x - : /
#[test] fn hover_asks_for_one_redraw()            // redraw only when the hovered widget changes
```

- [ ] **Step 2: Run** `cargo test -p minibrush-ui`. Expected: fails to compile.

- [ ] **Step 3: Implement.** Move the font table `F`, `ICONS`, `IC` colours and panel style from the mockup, and draw the missing characters in the same 5 x 7 style. Letters j and q are missing from the mockup's font too. A focused widget gets a white outline. The app maps `key_next` to `F6`, because `Tab` becomes Hide all in build step 3.

- [ ] **Step 4: Implement `UiView`** in the app: one pipeline, one instance buffer of `Quad`, atlas read with `textureLoad`. Scale is `max(1, floor(min(width / 640, height / 360)))`, which gives 2x at 1280 x 720 and 3x at 1920 x 1080. Add a drawing test with a saved image for a panel holding one button and one slider.

- [ ] **Step 5: Run** `cargo test -p minibrush-ui -p minibrush`. Expected: all pass.

- [ ] **Step 6: Commit** `feat: pixel UI pieces`

---

### Task 14: Put it together: paint Snelly

**Files:**
- Modify: `crates/minibrush/src/app.rs`, `crates/minibrush/src/main.rs`
- Create: `crates/minibrush/src/screen.rs`
- Test: `crates/minibrush/tests/session.rs`

**Interfaces:**
- Consumes: `start`, `Document`, `save_glb`, `Ui`, `Camera::ray`, `Bvh::cast`.
- Produces: `Session`, everything in the app except the window and GPU, so tests and the benchmark can drive it:

```rust
pub enum Tool { Fill(FillMode), Pick, Pencil }
pub struct Session { pub doc: Document, pub source: GltfSource, pub path: Option<PathBuf>, pub made_by_us: bool, pub tool: Tool, pub colour: u8, pub camera: Camera, pub message: Option<String> }
impl Session {
    pub fn snelly() -> Session;
    pub fn open(&mut self, path: &Path);                          // on failure: only message changes
    pub fn pointer(&mut self, e: PointerEvent, viewport: Vec2);   // Down/Move/Up with position, button and shift
    pub fn screen(&mut self, ui: &mut Ui) -> Vec<Command>;
    pub fn save_target(&self) -> SaveTarget;                      // Here(path) or Ask { suggested: "snelly-painted.glb" }
    pub fn save_to(&mut self, path: &Path) -> bool;
}
```

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn a_fast_stroke_has_no_gaps()            // two Move events 300 px apart: painted pixels form one connected chain
#[test] fn drag_off_the_model_spins()             // Down on empty space, then Move: camera turns, no pixel changes
#[test] fn a_stroke_that_leaves_the_model_keeps_painting_when_it_returns()
#[test] fn right_drag_on_the_model_spins()
#[test] fn pick_selects_the_colour_under_it()
#[test] fn failed_open_keeps_your_work()          // missing file, and a too-detailed model: doc unchanged, message set
#[test] fn failed_save_stays_unsaved()            // save_to returns false, unsaved() still true, message set
#[test] fn first_save_asks_then_saves_in_place()
#[test] fn paint_save_open_paint_again()          // full loop through a temporary folder
```

- [ ] **Step 2: Run** `cargo test -p minibrush --test session`. Expected: fails to compile.

- [ ] **Step 3: Implement `Session`.** Between pointer events, cast a ray at every logical pixel along the line. A gap in the hits ends the chain but not the stroke.

- [ ] **Step 4: Lay out the screen** with fixed panels in the mockup's places: Pixel size (slider, "Chunky", "Fine", texture size) top left; Undo, Redo, Open, Save top right; Colours above Tools bottom left. Tools are Fill, Pick and Pencil, plus Face / Part / Patch / Everything while Fill is on. Messages appear in a panel at the top centre with a close button. Keys: `Ctrl+Z`, `Ctrl+Shift+Z`, `Ctrl+O`, `Ctrl+S`, `1` Fill, `2` Pick, `7` Pencil, as in the mockup.

- [ ] **Step 5: Connect it to the window.** Upload only what `take_changes` reports. Before closing or opening another file with unsaved work, ask with `rfd::MessageDialog`: "Save your painting first?" with Save, Don't save and Cancel.

- [ ] **Step 6: Run** `cargo test --workspace`. Expected: all pass. Then run `cargo run --release` and do the whole loop by hand: fill the shell, slide the pixel size, pencil a smile, undo twice, save, reopen. Update `README.md` with what works today and how to run it.

- [ ] **Step 7: Commit** `feat: paint and save Snelly`

---

### Task 15: Prove it in Blender and Godot

**Files:**
- Create: `tools/check_blender.py`, `tools/check_godot.gd`, `tools/godot/project.godot`
- Modify: `xtask/src/main.rs`

**Interfaces:**
- Produces: `cargo xtask roundtrip`, which exits non-zero on any difference and prints `SKIPPED: blender not found` or `SKIPPED: godot not found` when an app is missing.

- [ ] **Step 1: Write the check.** Export Snelly fresh from Blender, open it with `minibrush-io`, fill each face with a palette number derived from its index, and save. Then have Blender and Godot each load the original and the painted file and print JSON: object names, triangle count, bone names, animation names and lengths, the position of 20 vertices at animation frames 0 and 12, the texture filter, and the texture colour at the centre of each triangle. `xtask` compares original with painted, and texture colours with what minibrush painted.
- [ ] **Step 2: Prove it can fail.** Temporarily swap two triangles' UVs in the writer and run it. Expected: a reported colour difference. Put it back.
- [ ] **Step 3: Check Blender's own re-export.** Import the painted file into Blender, export it, open it in minibrush. Expected: the palette, ramps and pixels are identical. (A hand-made file already survived this, including the hidden text chunk.)
- [ ] **Step 4: Run** `cargo xtask roundtrip`. Expected: `blender ok`, `godot ok`, `blender re-export ok`. Godot prints leak warnings when a script quits; ignore those and rely on the JSON.
- [ ] **Step 5: Commit** `test: round trips through Blender and Godot`

---

### Task 16: The benchmark

**Files:**
- Create: `crates/minibrush/src/bench.rs`
- Modify: `crates/minibrush/src/main.rs`, `xtask/src/main.rs`

**Interfaces:**
- Produces: `minibrush --bench <out.json>` (same build, draws offscreen at 1280 x 720 through the same `Session` and views), and `cargo xtask bench [--potato]`.

- [ ] **Step 1: Write the session.** Launch to first picture; open and unwrap Snelly from bytes; 120 frames of spinning; 240 frames of long pencil strokes; 40 undos; one full slide of the pixel size; save to a temporary file. Wait for the GPU each frame. Record each time, p95 per section, peak memory from `VmHWM`, and the program's size.
- [ ] **Step 2: Add the potato profile.** Exactly:

```bash
systemd-run --user --scope -q -p CPUQuota=100% -p CPUQuotaPeriodSec=10ms \
  -p MemoryMax=512M -p MemorySwapMax=0 \
  env WGPU_BACKEND=gl LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  taskset -c 0,1 target/release/minibrush --bench <out.json>
```

  `CPUQuota=100%` over two cores is half speed each. The 10 ms period matters: at the usual 100 ms, p95 measured 52 ms instead of 10 ms from pauses alone. If a needed tool is missing, say which one and stop.

- [ ] **Step 3: Print a table** of measured against the spec's targets. Misses are marked `over` and the exit code stays 0 until Daniel confirms the targets; `--strict` makes misses fail.
- [ ] **Step 4: Run** `cargo xtask bench` and `cargo xtask bench --potato`, three times each. Expected: p95 varies by less than 25% between runs. If not, lengthen the noisy section. The whole command should take under a minute.
- [ ] **Step 5: Bring the numbers to Daniel** with any suggested target changes. Note that the normal profile can't meet a memory target: the NVIDIA driver alone used about 440 MB in a bare test, which is why the spec sets none.
- [ ] **Step 6: Commit** `feat: benchmark with a potato profile`

---

## Done When

- `cargo test --workspace`, `cargo xtask roundtrip` and `cargo xtask bench --potato` have all been run, and their results reported.
- Daniel has opened one of their own Blender models, painted it, and seen it in Godot.
