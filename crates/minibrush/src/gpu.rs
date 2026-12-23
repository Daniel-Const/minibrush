//! Getting hold of the graphics card.

use std::fmt;
use std::sync::Arc;

use wgpu::{Backends, TextureFormat};
use winit::window::Window;

/// For the depth attachment of every pass that draws a model.
pub const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth24Plus;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// What everything is drawn to. Offscreen pictures have it too.
    pub format: TextureFormat,
    /// For anti-aliasing. 1 is none.
    pub samples: u32,
    /// Whether the processor does the drawing.
    pub software: bool,
}

/// Why nothing can be drawn. `Display` gives the text to show.
#[derive(Debug)]
pub enum GpuError {
    NoAdapter(wgpu::RequestAdapterError),
    NoDevice(wgpu::RequestDeviceError),
    NoSurface(wgpu::CreateSurfaceError),
    NoFormat,
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(_) => write!(
                f,
                "minibrush couldn't find a way to draw on this computer. \
                 Updating the graphics driver may help."
            ),
            GpuError::NoDevice(_) => write!(
                f,
                "The graphics driver wouldn't start. Updating it may help."
            ),
            GpuError::NoSurface(_) | GpuError::NoFormat => {
                write!(f, "The graphics driver can't draw in this window.")
            }
        }
    }
}

impl std::error::Error for GpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GpuError::NoAdapter(e) => Some(e),
            GpuError::NoDevice(e) => Some(e),
            GpuError::NoSurface(e) => Some(e),
            GpuError::NoFormat => None,
        }
    }
}

impl Gpu {
    /// For drawing without a window.
    pub async fn headless() -> Result<Gpu, GpuError> {
        let instance = instance(None);
        let adapter = adapter(&instance, None).await?;
        Gpu::new(&adapter, TextureFormat::Rgba8Unorm).await
    }

    /// For drawing in a window. The surface still has to be configured, with
    /// [`Gpu::format`] and the window's size.
    pub async fn for_window(
        window: Arc<Window>,
    ) -> Result<(Gpu, wgpu::Surface<'static>), GpuError> {
        let instance = instance(Some(window.clone()));
        let surface = instance
            .create_surface(window)
            .map_err(GpuError::NoSurface)?;
        let adapter = adapter(&instance, Some(&surface)).await?;
        let formats = surface.get_capabilities(&adapter).formats;
        let format = pick_format(&formats).ok_or(GpuError::NoFormat)?;
        Ok((Gpu::new(&adapter, format).await?, surface))
    }

    async fn new(adapter: &wgpu::Adapter, format: TextureFormat) -> Result<Gpu, GpuError> {
        // No more than OpenGL ES 3.0 has, whatever this machine can do, so
        // that nothing works here and fails on an older one.
        let limits = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            })
            .await
            .map_err(GpuError::NoDevice)?;
        let software = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        Ok(Gpu {
            device,
            queue,
            format,
            samples: if software { 1 } else { 4 },
            software,
        })
    }

    /// What to draw or clear with, so that `srgb` is what ends up in
    /// [`Gpu::format`]. Its alpha is not changed.
    pub fn shader_colour(&self, srgb: [u8; 4]) -> [f32; 4] {
        let [r, g, b, a] = srgb.map(|c| c as f32 / 255.0);
        if !self.format.has_srgb_suffix() {
            return [r, g, b, a];
        }
        // The format turns linear numbers into sRGB, so undo that first.
        let [r, g, b] = [r, g, b].map(|c| {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        [r, g, b, a]
    }
}

fn instance(window: Option<Arc<Window>>) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = Backends::from_env()
        .filter(|chosen| !chosen.is_empty())
        .unwrap_or(Backends::PRIMARY | Backends::GL);
    // This checks a kind of drawing that minibrush doesn't use, with a compute
    // shader that OpenGL 3 can't run. No device would start there.
    desc.flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    if let Some(window) = window {
        // OpenGL needs it to show anything on Wayland.
        desc = desc.with_display_handle(Box::new(window));
    }
    wgpu::Instance::new(desc)
}

async fn adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, GpuError> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            // Without a preference, Vulkan drawn by the processor would win
            // over a graphics card that only has OpenGL.
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(GpuError::NoAdapter)
}

/// Colours are sRGB bytes already, so a format that leaves them alone is best.
fn pick_format(formats: &[TextureFormat]) -> Option<TextureFormat> {
    use TextureFormat::*;
    [Rgba8Unorm, Bgra8Unorm, Rgba8UnormSrgb, Bgra8UnormSrgb]
        .into_iter()
        .find(|f| formats.contains(f))
}

#[cfg(test)]
mod tests {
    use super::TextureFormat::*;
    use super::*;

    #[test]
    fn formats_that_keep_colours_as_they_are_come_first() {
        let pick = pick_format;
        assert_eq!(pick(&[Bgra8UnormSrgb, Bgra8Unorm]), Some(Bgra8Unorm));
        assert_eq!(pick(&[Rgba16Float, Rgba8UnormSrgb]), Some(Rgba8UnormSrgb));
        assert_eq!(pick(&[Rgba16Float]), None);
        assert_eq!(pick(&[]), None);
    }
}
