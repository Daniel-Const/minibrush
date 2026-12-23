//! Getting hold of the graphics card.

use std::error::Error;
use std::fmt;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use minibrush_core::glam::UVec2;
use wgpu::wgc::present::{ConfigureSurfaceError, SurfaceError};
use wgpu::{Backends, ErrorFilter, TextureFormat};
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
    /// Set for good once nothing more can be drawn.
    lost: Arc<AtomicBool>,
    /// Makes everything run out of memory.
    #[cfg(test)]
    pub(crate) starved: bool,
}

/// Why nothing can be drawn. `Display` gives the text to show.
#[derive(Debug)]
pub enum GpuError {
    NoAdapter(wgpu::RequestAdapterError),
    NoDevice(wgpu::RequestDeviceError),
    NoSurface(wgpu::CreateSurfaceError),
    NoFormat,
    /// The graphics card or its driver stopped, so everything has to be made
    /// again with a new [`Gpu`].
    Lost,
    /// The rest still works.
    NoMemory,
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
            GpuError::Lost => write!(f, "The graphics driver stopped working."),
            GpuError::NoMemory => write!(
                f,
                "There isn't enough graphics memory. Closing other programs may help."
            ),
        }
    }
}

impl Error for GpuError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            GpuError::NoAdapter(e) => Some(e),
            GpuError::NoDevice(e) => Some(e),
            GpuError::NoSurface(e) => Some(e),
            GpuError::NoFormat | GpuError::Lost | GpuError::NoMemory => None,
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
        // Before anything else, as wgpu tells only once.
        let lost = Arc::new(AtomicBool::new(false));
        let flag = lost.clone();
        device.set_device_lost_callback(move |_, why| {
            log(&format!("The graphics card is lost: {why}"));
            flag.store(true, Ordering::Relaxed);
        });
        // For what happens outside of an attempt. Without this, wgpu panics.
        let flag = lost.clone();
        device.on_uncaptured_error(Arc::new(move |error| {
            if !flag.load(Ordering::Relaxed) {
                report(&error);
                flag.store(true, Ordering::Relaxed);
            }
        }));
        let software = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        Ok(Gpu {
            device,
            queue,
            format,
            samples: if software { 1 } else { 4 },
            software,
            lost,
            #[cfg(test)]
            starved: false,
        })
    }

    /// Does something with the graphics card that it may not survive or have
    /// memory for. All drawing belongs in one of these, because wgpu reports
    /// most errors on the side and carries on with things that don't work.
    ///
    /// After [`GpuError::Lost`], this never does anything again. A mistake in
    /// our own code panics in debug builds, and counts as lost in others.
    pub fn attempt<T>(&self, work: impl FnOnce() -> T) -> Result<T, GpuError> {
        if self.is_lost() {
            return Err(GpuError::Lost);
        }
        let internal = self.device.push_error_scope(ErrorFilter::Internal);
        let invalid = self.device.push_error_scope(ErrorFilter::Validation);
        let memory = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let done = work();
        // These are ready at once, except in a browser.
        let memory = pollster::block_on(memory.pop());
        let invalid = pollster::block_on(invalid.pop());
        let internal = pollster::block_on(internal.pop());

        #[cfg(test)]
        if self.starved {
            return Err(GpuError::NoMemory);
        }
        if self.is_lost() {
            return Err(GpuError::Lost);
        }
        // What couldn't be made is invalid too, so this comes first.
        if memory.is_some() {
            return Err(GpuError::NoMemory);
        }
        let Some(error) = invalid.or(internal) else {
            return Ok(done);
        };
        if self.still_works() {
            report(&error);
        }
        self.lost.store(true, Ordering::Relaxed);
        Err(GpuError::Lost)
    }

    fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    /// Asks the device itself, as it can be gone before wgpu tells.
    fn still_works(&self) -> bool {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        buffer.get_mapped_range_mut(..).is_ok()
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

/// What drawing a picture needs besides the picture itself. It fits one size.
pub struct Layers {
    depth: wgpu::TextureView,
    /// Drawn to first, where there is anti-aliasing.
    smooth: Option<wgpu::TextureView>,
}

impl Layers {
    /// `size` must not be zero.
    pub fn new(gpu: &Gpu, size: UVec2) -> Result<Layers, GpuError> {
        let layer = |format| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("layer"),
                size: extent(size),
                mip_level_count: 1,
                sample_count: gpu.samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            texture.create_view(&Default::default())
        };
        gpu.attempt(|| Layers {
            depth: layer(DEPTH_FORMAT),
            smooth: (gpu.samples > 1).then(|| layer(gpu.format)),
        })
    }

    /// Draws one pass to `picture`, over the sRGB colour `clear`.
    pub fn draw(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        picture: &wgpu::TextureView,
        clear: [u8; 4],
        draw: impl FnOnce(&mut wgpu::RenderPass),
    ) {
        let [r, g, b, a] = gpu.shader_colour(clear).map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("picture"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self.smooth.as_ref().unwrap_or(picture),
                depth_slice: None,
                resolve_target: self.smooth.as_ref().map(|_| picture),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                    store: match self.smooth {
                        Some(_) => wgpu::StoreOp::Discard,
                        None => wgpu::StoreOp::Store,
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        draw(&mut pass);
    }
}

pub(crate) fn extent(size: UVec2) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: size.x,
        height: size.y,
        depth_or_array_layers: 1,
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

/// Makes sure that somebody sees an error that shouldn't happen.
fn report(error: &wgpu::Error) {
    if cfg!(debug_assertions)
        && !matches!(error, wgpu::Error::OutOfMemory { .. })
        && !surface_is_gone(error)
    {
        panic!("{error}");
    }
    log(&error.to_string());
}

/// Unlike `eprintln`, it's fine if the terminal is gone.
fn log(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

/// Whether this is about a window that can't be drawn in any more. wgpu calls
/// that a mistake in our code.
fn surface_is_gone(error: &wgpu::Error) -> bool {
    let causes = std::iter::successors(Some(error as &dyn Error), |&e| e.source());
    causes.into_iter().any(|cause| {
        use ConfigureSurfaceError::*;
        matches!(
            cause.downcast_ref(),
            // The formats change with the screen that the window is on.
            Some(
                InvalidSurface | UnsupportedQueueFamily | UnsupportedFormat { .. } | GpuWaitTimeout
            )
        ) || matches!(cause.downcast_ref(), Some(SurfaceError::Invalid))
    })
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

    /// Nothing may be this large, so asking for it is a mistake.
    fn mistake(gpu: &Gpu) -> wgpu::Buffer {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::MAX,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        })
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic = "greater than the maximum buffer size"]
    fn our_own_mistakes_are_loud() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let _ = gpu.attempt(|| mistake(&gpu));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic = "greater than the maximum buffer size"]
    fn our_own_mistakes_are_loud_outside_an_attempt_too() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        mistake(&gpu);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic = "parsing error"]
    fn a_broken_shader_is_loud() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let _ = gpu.attempt(|| {
            gpu.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl("nonsense".into()),
                })
        });
    }

    #[test]
    fn nothing_is_tried_once_the_card_is_gone() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        assert_eq!(gpu.attempt(|| 5).unwrap(), 5);
        gpu.device.destroy();
        // It says so at the next chance.
        gpu.device.poll(wgpu::PollType::Poll).unwrap();
        let tried = gpu.attempt(|| panic!("the card is gone"));
        assert!(matches!(tried, Err::<(), _>(GpuError::Lost)));
        // Things made before can still be used by mistake after that.
        mistake(&gpu);
    }

    #[test]
    fn a_window_that_stops_working_is_not_our_mistake() {
        use wgpu::wgc::{error::ContextError, present};
        let error = |source: Box<dyn std::error::Error + Send + Sync>| wgpu::Error::Validation {
            source: Box::new(ContextError {
                fn_ident: "",
                source,
                label: String::new(),
            }),
            description: String::new(),
        };
        use present::ConfigureSurfaceError::*;
        assert!(surface_is_gone(&error(Box::new(InvalidSurface))));
        assert!(surface_is_gone(&error(Box::new(UnsupportedQueueFamily))));
        assert!(!surface_is_gone(&error(Box::new(ZeroArea))));
        assert!(!surface_is_gone(&error(Box::new(PreviousOutputExists))));
        use present::SurfaceError::*;
        assert!(surface_is_gone(&error(Box::new(Invalid))));
        assert!(!surface_is_gone(&error(Box::new(NotConfigured))));
    }
}
