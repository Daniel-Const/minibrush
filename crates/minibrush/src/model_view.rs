//! Draws a painted model.

use std::mem::{offset_of, size_of};
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use minibrush_core::glam::{Mat4, UVec2, Vec2};
use minibrush_core::{Model, URect};

use crate::gpu::{DEPTH_FORMAT, extent};
use crate::{Gpu, GpuError};

/// A palette can't have more, as a pixel is one byte.
const MAX_ENTRIES: usize = 256;
/// Corners this close to the side of a pixel, in pixels, count as being on it.
const ON_SIDE: f32 = 1e-3;

/// A painted model.
pub struct Picture<'a> {
    pub model: &'a Model,
    /// For each of the model's triangles, in pixels from the top left.
    pub uv: &'a [[Vec2; 3]],
    pub size: UVec2,
    /// Indices into `entries`, row by row from the top.
    pub px: &'a [u8],
    /// sRGB. Alpha 0 is clear, and anything else is solid.
    pub entries: &'a [[u8; 4]],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Corner {
    position: [f32; 3],
    uv: [f32; 2],
    area: [u16; 4],
}

/// The uniform buffer.
#[repr(C)]
struct Scene {
    camera: [f32; 16],
    palette: [[f32; 4]; MAX_ENTRIES],
}

pub struct ModelView {
    pipelines: Pipelines,
    layout: wgpu::BindGroupLayout,
    /// Holds a [`Scene`].
    scene: wgpu::Buffer,
    shown: Option<Shown>,
}

struct Pipelines {
    /// Draw the sides that face the camera, of the mesh and of mirror images.
    fronts: [wgpu::RenderPipeline; 2],
    /// The same for the sides that face away.
    backs: [wgpu::RenderPipeline; 2],
}

struct Shown {
    pixels: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    corners: wgpu::Buffer,
    places: wgpu::Buffer,
    batches: Vec<Batch>,
}

/// Triangles to draw at some places.
struct Batch {
    corners: Range<u32>,
    places: Range<u32>,
    mirrored: bool,
}

impl ModelView {
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        ModelView {
            pipelines: Pipelines::new(gpu, &layout),
            layout,
            scene: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("camera and palette"),
                size: size_of::<Scene>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            shown: None,
        }
    }

    /// Whether the graphics card can hold a model with this many triangles and
    /// copies, painted with a picture of this size, if it has the memory.
    pub fn has_room(limits: &wgpu::Limits, tris: usize, copies: usize, size: UVec2) -> bool {
        let fits =
            |count: usize, each: usize| count.saturating_mul(each) as u64 <= limits.max_buffer_size;
        size.max_element() <= limits.max_texture_dimension_2d
            && fits(tris, 3 * size_of::<Corner>())
            && fits(copies.saturating_add(1), size_of::<Mat4>())
    }

    /// Shows another model, or the same one laid out differently. The old one
    /// stays if this fails, though a lost card won't draw it either.
    pub fn set_model(&mut self, gpu: &Gpu, p: &Picture) -> Result<(), GpuError> {
        assert_eq!(p.uv.len(), p.model.tris.len());
        let (tris, copies) = (p.uv.len(), p.model.copies.len());
        if !ModelView::has_room(&gpu.device.limits(), tris, copies, p.size) {
            return Err(GpuError::NoMemory);
        }
        self.shown = gpu.attempt(|| self.prepare(gpu, p))?;
        self.update_palette(gpu, p.entries);
        Ok(())
    }

    /// Sends a model to the graphics card. Nothing comes back if there is
    /// nothing in it to see.
    fn prepare(&self, gpu: &Gpu, p: &Picture) -> Option<Shown> {
        // Copies draw a range of surfaces, so those have to be together.
        // The sort is stable, so equal faces stay in the order picking uses.
        let mut order: Vec<usize> = (0..p.uv.len())
            .filter(|&t| !p.model.tris[t].degenerate)
            .collect();
        order.sort_by_key(|&t| p.model.tris[t].surface);
        if order.is_empty() || p.size.min_element() == 0 {
            return None;
        }
        let corners: Vec<Corner> = order.iter().flat_map(|&t| corners(p, t)).collect();

        let first_of =
            |surface| 3 * order.partition_point(|&t| p.model.tris[t].surface < surface) as u32;
        let mut places = vec![Mat4::IDENTITY];
        let mut batches = vec![Batch {
            corners: 0..corners.len() as u32,
            places: 0..1,
            mirrored: false,
        }];
        let copies = &p.model.copies;
        for alike in
            copies.chunk_by(|a, b| a.surfaces == b.surfaces && a.mirrored() == b.mirrored())
        {
            let first = places.len() as u32;
            places.extend(alike.iter().map(|copy| copy.transform));
            let surfaces = &alike[0].surfaces;
            batches.push(Batch {
                corners: first_of(surfaces.start)..first_of(surfaces.end),
                places: first..places.len() as u32,
                mirrored: alike[0].mirrored(),
            });
        }
        batches.retain(|b| !b.corners.is_empty());

        let buffer = |label, contents: &[u8]| {
            // wgpu's own way of filling a new buffer panics if the card is lost
            // or out of memory.
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: contents.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(&buffer, 0, contents);
            buffer
        };
        let places: Vec<[f32; 16]> = places.iter().map(Mat4::to_cols_array).collect();
        let pixels = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pixels"),
            size: extent(p.size),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = pixels.create_view(&Default::default());
        let shown = Shown {
            bind_group: gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.scene.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            }),
            pixels,
            corners: buffer("corners", bytemuck::cast_slice(&corners)),
            places: buffer("places", bytemuck::cast_slice(&places)),
            batches,
        };
        let all = URect {
            min: UVec2::ZERO,
            max: p.size,
        };
        shown.update_pixels(gpu, p.size, p.px, all);
        Some(shown)
    }

    /// Sends the pixels inside `area`. `px` is the whole picture, and has to
    /// be as large as the one the model came with.
    pub fn update_pixels(&mut self, gpu: &Gpu, size: UVec2, px: &[u8], area: URect) {
        if let Some(shown) = &self.shown {
            shown.update_pixels(gpu, size, px, area);
        }
    }

    /// Replaces the whole palette. Pixels beyond the end of it are clear.
    pub fn update_palette(&mut self, gpu: &Gpu, entries: &[[u8; 4]]) {
        let mut palette = [[0.0; 4]; MAX_ENTRIES];
        for (to, &entry) in palette.iter_mut().zip(entries) {
            *to = gpu.shader_colour(entry);
        }
        gpu.queue.write_buffer(
            &self.scene,
            offset_of!(Scene, palette) as u64,
            bytemuck::cast_slice(&palette),
        );
    }

    /// Draws the model in a pass with [`Gpu::format`], [`Gpu::samples`] and
    /// [`DEPTH_FORMAT`]. A view has one camera for everything that is submitted
    /// together, so draw it only once in that.
    pub fn draw(&self, pass: &mut wgpu::RenderPass, gpu: &Gpu, matrix: Mat4) {
        let Some(shown) = &self.shown else { return };
        let camera = matrix.to_cols_array();
        let offset = offset_of!(Scene, camera) as u64;
        gpu.queue
            .write_buffer(&self.scene, offset, bytemuck::cast_slice(&camera));
        pass.set_bind_group(0, &shown.bind_group, &[]);
        pass.set_vertex_buffer(0, shown.corners.slice(..));
        // Fronts go first, so they win where a face is doubled.
        for pipelines in [&self.pipelines.fronts, &self.pipelines.backs] {
            for batch in &shown.batches {
                pass.set_pipeline(&pipelines[batch.mirrored as usize]);
                // Not every OpenGL can start at a later instance.
                let place = size_of::<Mat4>() as u64;
                let first = batch.places.start as u64 * place;
                pass.set_vertex_buffer(1, shown.places.slice(first..));
                pass.draw(batch.corners.clone(), 0..batch.places.len() as u32);
            }
        }
    }
}

impl Shown {
    fn update_pixels(&self, gpu: &Gpu, size: UVec2, px: &[u8], area: URect) {
        let full = self.pixels.size();
        assert_eq!(size, UVec2::new(full.width, full.height));
        assert_eq!(px.len(), size.element_product() as usize);
        let (min, max) = (area.min, area.max.min(size));
        if min.cmpge(max).any() {
            return;
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: min.x,
                    y: min.y,
                    z: 0,
                },
                ..self.pixels.as_image_copy()
            },
            &px[(min.y * size.x + min.x) as usize..],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.x),
                rows_per_image: None,
            },
            extent(max - min),
        );
    }
}

impl Pipelines {
    fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Pipelines {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("model.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = |cull, bias| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("model"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Corner>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![
                                0 => Float32x3, 1 => Float32x2, 2 => Uint16x4
                            ],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Mat4>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![
                                3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4
                            ],
                        }),
                    ],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(cull),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: wgpu::MultisampleState {
                    count: gpu.samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(gpu.format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // Both sides are drawn, but a back that shares its spot with a front
        // must lose. A hair further away settles what rounding would decide:
        // 2 steps are too few on the software renderer, and 8 are enough. A
        // slope would move the lines where fronts and backs cross.
        let further = wgpu::DepthBiasState {
            constant: 16,
            ..Default::default()
        };
        let (front, back) = (wgpu::Face::Front, wgpu::Face::Back);
        Pipelines {
            fronts: [back, front].map(|cull| pipeline(cull, Default::default())),
            backs: [front, back].map(|cull| pipeline(cull, further)),
        }
    }
}

fn corners(p: &Picture, tri: usize) -> [Corner; 3] {
    let uv = p.uv[tri];
    let last = p.size.as_vec2() - 1.0;
    let min = uv[0].min(uv[1]).min(uv[2]) + ON_SIDE;
    let max = uv[0].max(uv[1]).max(uv[2]) - ON_SIDE;
    let min = min.floor().clamp(Vec2::ZERO, last);
    let max = (max.ceil() - 1.0).clamp(min, last);
    let area = [min.x, min.y, max.x, max.y].map(|side| side as u16);
    [0, 1, 2].map(|k| Corner {
        position: p.model.positions[p.model.tris[tri].v[k] as usize].to_array(),
        uv: uv[k].to_array(),
        area,
    })
}

#[cfg(test)]
mod tests {
    use minibrush_core::SourceTri;
    use minibrush_core::glam::{vec2, vec3};

    use super::*;
    use crate::render_to_rgba;

    #[test]
    fn without_memory_for_another_model_the_old_one_stays() {
        let mut gpu = pollster::block_on(Gpu::headless()).unwrap();
        let mut view = ModelView::new(&gpu);
        let tri = SourceTri {
            pos: [
                vec3(-1.0, -1.0, 0.0),
                vec3(4.0, -1.0, 0.0),
                vec3(-1.0, 4.0, 0.0),
            ],
            surface: 0,
            weld_group: 0,
        };
        let model = Model::build(vec![tri], vec![]);
        let red = Picture {
            model: &model,
            uv: &[[vec2(0.5, 0.5); 3]],
            size: UVec2::ONE,
            px: &[0],
            entries: &[[255, 0, 0, 255]],
        };
        let shown = |gpu: &Gpu, view: &ModelView| {
            render_to_rgba(gpu, UVec2::ONE, [0, 0, 0, 255], |pass| {
                view.draw(pass, gpu, Mat4::from_scale(vec3(1.0, 1.0, 0.0)))
            })
            .unwrap()[0]
        };
        view.set_model(&gpu, &red).unwrap();
        assert_eq!(shown(&gpu, &view), [255, 0, 0, 255]);

        let green = Picture {
            entries: &[[0, 255, 0, 255]],
            ..red
        };
        gpu.starved = true;
        let set = view.set_model(&gpu, &green);
        assert!(matches!(set, Err(GpuError::NoMemory)));
        gpu.starved = false;
        assert_eq!(shown(&gpu, &view), [255, 0, 0, 255]);
        view.set_model(&gpu, &green).unwrap();
        assert_eq!(shown(&gpu, &view), [0, 255, 0, 255]);
    }
}
