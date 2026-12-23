//! Drawing to a picture in memory.

use minibrush_core::glam::UVec2;
use wgpu::TextureFormat;

use crate::gpu::{Layers, extent};
use crate::{Gpu, GpuError};

/// Draws one pass over the colour `clear`, and returns the sRGB pixels row by
/// row from the top. It waits for the graphics card, and wgpu panics if that is
/// lost during the wait. The app itself doesn't use this. `size` must not be
/// zero.
pub fn render_to_rgba(
    gpu: &Gpu,
    size: UVec2,
    clear: [u8; 4],
    draw: impl FnOnce(&mut wgpu::RenderPass),
) -> Result<Vec<[u8; 4]>, GpuError> {
    let layers = Layers::new(gpu, size)?;
    // Rows in a buffer have to start at round numbers.
    let row = (size.x * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.attempt(|| {
        let picture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: extent(size),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = picture.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        layers.draw(gpu, &mut encoder, &view, clear, draw);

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
        // It's looked at below, whatever this says.
        buffer.map_async(wgpu::MapMode::Read, .., |_| {});
        buffer
    })?;
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("there is no time limit");
    let bytes = buffer.get_mapped_range(..).map_err(|_| GpuError::Lost)?;

    let blue_first = match gpu.format.remove_srgb_suffix() {
        TextureFormat::Rgba8Unorm => false,
        TextureFormat::Bgra8Unorm => true,
        other => panic!("can't read back {other:?}"),
    };
    let px = bytes
        .chunks(row as usize)
        .flat_map(|row| row[..size.x as usize * 4].as_chunks::<4>().0)
        .map(|&[r, g, b, a]| {
            if blue_first {
                [b, g, r, a]
            } else {
                [r, g, b, a]
            }
        })
        .collect();
    Ok(px)
}
