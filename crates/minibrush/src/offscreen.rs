//! Drawing to a picture in memory.

use minibrush_core::glam::UVec2;
use wgpu::TextureFormat;

use crate::Gpu;
use crate::gpu::DEPTH_FORMAT;

/// Draws one pass over the colour `clear`, and returns the sRGB pixels row by
/// row from the top. It waits for the graphics card. `size` must not be zero.
pub fn render_to_rgba(
    gpu: &Gpu,
    size: UVec2,
    clear: [u8; 4],
    draw: impl FnOnce(&mut wgpu::RenderPass),
) -> Vec<[u8; 4]> {
    let attachment = |format, sample_count, usage| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let nothing_else = wgpu::TextureUsages::empty();
    let picture = attachment(gpu.format, 1, wgpu::TextureUsages::COPY_SRC);
    let depth = attachment(DEPTH_FORMAT, gpu.samples, nothing_else);
    let smooth = (gpu.samples > 1).then(|| attachment(gpu.format, gpu.samples, nothing_else));
    let [picture_view, depth_view] = [&picture, &depth].map(|t| t.create_view(&Default::default()));
    let smooth_view = smooth.map(|t| t.create_view(&Default::default()));

    let [r, g, b, a] = gpu.shader_colour(clear).map(f64::from);
    let clear = wgpu::Color { r, g, b, a };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("offscreen"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: smooth_view.as_ref().unwrap_or(&picture_view),
            depth_slice: None,
            resolve_target: smooth_view.as_ref().map(|_| &picture_view),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store: match smooth_view {
                    Some(_) => wgpu::StoreOp::Discard,
                    None => wgpu::StoreOp::Store,
                },
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    draw(&mut pass);
    drop(pass);

    // Rows in a buffer have to start at round numbers.
    let row = (size.x * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen"),
        size: row as u64 * size.y as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        picture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        picture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |mapped| mapped.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the graphics card stopped");
    let bytes = buffer.get_mapped_range(..).expect("just mapped");

    let blue_first = match gpu.format.remove_srgb_suffix() {
        TextureFormat::Rgba8Unorm => false,
        TextureFormat::Bgra8Unorm => true,
        other => panic!("can't read back {other:?}"),
    };
    bytes
        .chunks(row as usize)
        .flat_map(|row| row[..size.x as usize * 4].as_chunks::<4>().0)
        .map(|&[r, g, b, a]| {
            if blue_first {
                [b, g, r, a]
            } else {
                [r, g, b, a]
            }
        })
        .collect()
}
