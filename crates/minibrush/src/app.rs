//! The window: what input does, opening files, and when to draw.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use minibrush_core::SurfacePaint;
use minibrush_core::glam::{UVec2, Vec2, uvec2, vec2};
use minibrush_io::Opened;
use wgpu::CurrentSurfaceTexture;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState};
use winit::window::{Window, WindowId};

use crate::gpu::Layers;
use crate::{Camera, Gpu, GpuError, ModelView, Picture};

const SNELLY: &[u8] = include_bytes!("../../../assets/snelly.glb");
const TITLE: &str = "minibrush";
const BACKGROUND: [u8; 4] = [0x3a, 0x34, 0x68, 255];
const BLANK: [u8; 4] = [0xc8, 0xc8, 0xd0, 255];
const CLEAR: [u8; 4] = [0, 0, 0, 0];
/// How far a touchpad scrolls for one step of zoom, in pixels at a scale of 1.
const SCROLL_STEP: f32 = 50.0;

/// How long after the last drawing to draw once more.
const LAST_LOOK: Duration = Duration::from_secs(1);

/// Something for the app to do.
#[derive(Debug)]
pub enum Command {
    Open(PathBuf),
}

/// News from another thread.
enum News {
    /// The file window was closed, with or without choosing a file.
    Chosen(Option<PathBuf>),
    /// An open is over. The number says which.
    Opened(u64, Result<Box<OpenModel>, String>),
}

type Tell = Arc<dyn Fn(News) + Send + Sync>;

/// A model and everything needed to show it.
struct OpenModel {
    file: Opened,
    paint: Paint,
}

/// Where each triangle is on the texture, and what is painted there.
struct Paint {
    uv: Vec<[Vec2; 3]>,
    size: UVec2,
    px: Vec<u8>,
    entries: Vec<[u8; 4]>,
}

/// What input does to the view. Distances are in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Motion {
    /// At a scale of 1, so that it feels the same on every screen.
    Spin(Vec2),
    /// On the screen itself, so that the model stays under the cursor.
    Pan(Vec2),
    /// In steps. Above 0 is closer.
    Zoom(f32),
}

/// The mouse or touchpad.
#[derive(Default)]
struct Pointer {
    at: Option<Vec2>,
    drag: Option<Drag>,
}

struct Drag {
    button: MouseButton,
    pans: bool,
}

pub struct App {
    /// Something to tell the person using it. It's shown in the window title.
    pub message: Option<String>,
    model: Box<OpenModel>,
    camera: Camera,
    pointer: Pointer,
    modifiers: ModifiersState,
    /// Of the inside of the window, in pixels.
    size: UVec2,
    /// What the graphics card can hold.
    limits: wgpu::Limits,
    /// Whether the window shows something older than this.
    stale: bool,
    /// When to draw once more, though nothing has changed.
    last_look: Option<Instant>,
    /// The number of the last open that was asked for.
    last_open: u64,
    /// Whether the file window is showing.
    choosing: bool,
    /// Opened once there is a window.
    first: Option<PathBuf>,
    tell: Tell,
    /// It can go at any time, and is made again from the model and camera
    /// here. So nothing may be only on the graphics card.
    screen: Option<Screen>,
    restarts: Restarts,
    /// Why the app can't go on.
    stopped: Option<String>,
}

/// Runs the app until its window closes. It starts with Snelly, or with
/// `first` if that opens. An error is the text to show.
pub fn run(first: Option<PathBuf>) -> Result<(), String> {
    let no_window = |_| "minibrush couldn't open a window.".to_owned();
    let events = EventLoop::with_user_event().build().map_err(no_window)?;
    let proxy = Mutex::new(events.create_proxy());
    let mut app = App::new(Arc::new(move |news| {
        // It only fails once the app is closing.
        let _ = proxy.lock().unwrap().send_event(news);
    }));
    app.first = first;
    events.run_app(&mut app).map_err(no_window)?;
    app.stopped.map_or(Ok(()), Err)
}

impl App {
    fn new(tell: Tell) -> App {
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        let model = ready(minibrush_io::open_bytes(SNELLY), &limits).expect("Snelly always opens");
        App {
            message: None,
            camera: Camera::fit(model.file.model.bounds_with_copies()),
            model,
            pointer: Pointer::default(),
            modifiers: ModifiersState::empty(),
            size: UVec2::ZERO,
            limits,
            stale: true,
            last_look: None,
            last_open: 0,
            choosing: false,
            first: None,
            tell,
            screen: None,
            restarts: Restarts::default(),
            stopped: None,
        }
    }

    pub fn run(&mut self, command: Command) {
        match command {
            Command::Open(path) => {
                self.last_open += 1;
                let number = self.last_open;
                let name = path.file_name().unwrap_or(path.as_os_str());
                self.message = Some(format!("Opening {}…", name.display()));
                let (tell, limits) = (self.tell.clone(), self.limits.clone());
                thread::spawn(move || {
                    let model = ready(minibrush_io::open(&path), &limits);
                    tell(News::Opened(number, model));
                });
            }
        }
    }

    fn hear(&mut self, news: News) {
        match news {
            News::Chosen(path) => {
                self.choosing = false;
                if let Some(path) = path {
                    self.run(Command::Open(path));
                }
            }
            // Something else was asked for since.
            News::Opened(number, _) if number != self.last_open => {}
            News::Opened(_, Err(why)) => self.message = Some(why),
            News::Opened(_, Ok(model)) => {
                let shown = self.show(&model);
                self.opened(model, shown);
            }
        }
    }

    /// Tries to show a model. If it fails, the old one is still there.
    fn show(&mut self, model: &OpenModel) -> Result<(), GpuError> {
        if self.screen.is_none() {
            // The first screen will show it.
            return Ok(());
        }
        // The card may have been lost before, and this is the first to notice.
        // So a new screen gets to try too, before the model gets the blame.
        for _ in 0..2 {
            let Some(screen) = &mut self.screen else {
                break;
            };
            match screen.show(model) {
                Err(GpuError::Lost) => self.restart(GpuError::Lost),
                shown => return shown,
            }
        }
        Err(GpuError::Lost)
    }

    /// Goes over to a model that was opened, if it could be shown.
    fn opened(&mut self, model: Box<OpenModel>, shown: Result<(), GpuError>) {
        self.message = match shown {
            Ok(()) => {
                self.camera = Camera::fit(model.file.model.bounds_with_copies());
                self.model = model;
                self.stale = true;
                None
            }
            Err(GpuError::NoMemory) => Some(
                "There isn't enough graphics memory to show this model. \
                 Closing other programs may help."
                    .to_owned(),
            ),
            Err(_) => Some("The graphics driver couldn't show this model.".to_owned()),
        };
    }

    /// Everything from the window that changes the app. `scale` is how many
    /// pixels the screen has for each one at a normal size.
    fn input(&mut self, event: WindowEvent, scale: f32) {
        let motion = match event {
            WindowEvent::Resized(size) => {
                self.size = uvec2(size.width, size.height);
                self.stale = true;
                None
            }
            // It can be seen again.
            WindowEvent::Occluded(false) => {
                self.stale = true;
                None
            }
            WindowEvent::Focused(false) => {
                // The button may be let go where we can't see it.
                self.pointer.drag = None;
                None
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                None
            }
            WindowEvent::DroppedFile(path) => {
                self.run(Command::Open(path));
                None
            }
            WindowEvent::CursorMoved { position, .. } => self
                .pointer
                .moved(vec2(position.x as f32, position.y as f32), scale),
            WindowEvent::MouseInput { state, button, .. } => {
                match state {
                    ElementState::Pressed => {
                        self.pointer.pressed(button, self.modifiers.shift_key())
                    }
                    ElementState::Released => self.pointer.released(button),
                }
                None
            }
            WindowEvent::MouseWheel { delta, .. } => zoom(delta, scale),
            _ => None,
        };
        if let Some(motion) = motion {
            match motion {
                Motion::Spin(by) => self.camera.spin(by),
                Motion::Pan(by) => self.camera.pan(by, self.size.as_vec2()),
                Motion::Zoom(steps) => self.camera.zoom(steps),
            }
            self.stale = true;
        }
    }

    fn key(&mut self, event: &KeyEvent) {
        if event.state == ElementState::Pressed
            && !event.repeat
            && opens_file(&event.logical_key, self.modifiers)
        {
            self.choose_file();
        }
    }

    /// Asks for a file to open, unless that is already happening.
    fn choose_file(&mut self) {
        let Some(screen) = &self.screen else { return };
        if self.choosing {
            return;
        }
        self.choosing = true;
        let window = screen.window.clone();
        let file = rfd::AsyncFileDialog::new()
            .set_title("Open a model")
            .add_filter("3D models", &["glb", "gltf"])
            .add_filter("All files", &["*"])
            .set_parent(&window)
            .pick_file();
        let tell = self.tell.clone();
        thread::spawn(move || {
            let file = pollster::block_on(file);
            // The file window needs it until here.
            drop(window);
            tell(News::Chosen(file.map(|f| f.path().to_owned())));
        });
    }

    fn title(&self) -> String {
        match &self.message {
            Some(message) => format!("{TITLE} - {message}"),
            None => TITLE.to_owned(),
        }
    }

    /// Gets ready to draw in a window that nothing else draws in.
    fn start_drawing(&mut self, window: Arc<Window>) -> Result<(), GpuError> {
        let size = window.inner_size();
        self.size = uvec2(size.width, size.height);
        let mut screen = Screen::new(window)?;
        screen.show(&self.model)?;
        self.limits = screen.gpu.device.limits();
        self.screen = Some(screen);
        self.stale = true;
        Ok(())
    }

    /// Makes a new screen for the same window, after the graphics card or its
    /// driver stopped. It shows the same as the old one.
    fn restart(&mut self, mut why: GpuError) {
        let Some(screen) = self.screen.take() else {
            return;
        };
        let window = screen.window.clone();
        // A window can only have one of these at a time.
        drop(screen);
        while let Some(pause) = self.restarts.next(Instant::now()) {
            // Nothing can be drawn anyway, and the driver may need the time.
            thread::sleep(pause);
            match self.start_drawing(window.clone()) {
                Ok(()) => return,
                Err(again) => why = again,
            }
        }
        self.give_up(&why);
    }

    /// Ends the app because nothing can be drawn any more. Everything else
    /// still works here, so this is the place to offer to save first.
    fn give_up(&mut self, why: &dyn std::fmt::Display) {
        self.stopped = Some(why.to_string());
    }

    /// Whether to draw once more, a while after the last drawing. A picture can
    /// get lost on its way to the window, or the card right after it, and only
    /// another drawing notices.
    fn last_look_due(&mut self, now: Instant) -> bool {
        self.last_look.take_if(|at| *at <= now).is_some()
    }

    fn draw(&mut self) {
        while let Some(screen) = &mut self.screen {
            match screen.draw(self.size, &self.camera) {
                Ok(Frame::Shown) => {
                    self.last_look = Some(Instant::now() + LAST_LOOK);
                    return;
                }
                Ok(Frame::Skipped) => return,
                Ok(Frame::Late) => {
                    self.stale = true;
                    return;
                }
                // In the end there is a screen that works, or none.
                Err(why) => self.restart(why),
            }
        }
    }
}

impl ApplicationHandler<News> for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.screen.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title(self.title())
            .with_inner_size(LogicalSize::new(1280, 720));
        // Desktops use it to tell apps apart. It's for X11 too.
        #[cfg(target_os = "linux")]
        let attributes = winit::platform::wayland::WindowAttributesExtWayland::with_name(
            attributes, TITLE, TITLE,
        );
        match events.create_window(attributes) {
            Ok(window) => {
                if let Err(why) = self.start_drawing(Arc::new(window)) {
                    self.give_up(&why);
                }
            }
            Err(_) => self.give_up(&"minibrush couldn't open a window."),
        }
        if let Some(path) = self.first.take() {
            self.run(Command::Open(path));
        }
    }

    fn user_event(&mut self, _: &ActiveEventLoop, news: News) {
        self.hear(news);
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::RedrawRequested => self.draw(),
            WindowEvent::KeyboardInput { event, .. } => self.key(&event),
            event => {
                let window = self.screen.as_ref().map(|s| &s.window);
                let scale = window.map_or(1.0, |w| w.scale_factor() as f32);
                self.input(event, scale);
            }
        }
    }

    /// Comes after each batch of events, so many of them cost one drawing.
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if self.last_look_due(Instant::now()) {
            // This doesn't ask for a redraw first. After a picture that got
            // lost, Wayland would never say that it's time for the next.
            self.draw();
            // One is enough, or a hidden window would keep on trying.
            self.last_look = None;
            if let Some(screen) = &self.screen
                && std::mem::take(&mut self.stale)
            {
                screen.window.request_redraw();
            }
        }
        if self.stopped.is_some() {
            events.exit();
        }
        let title = self.title();
        let Some(screen) = &mut self.screen else {
            return;
        };
        if screen.title != title {
            screen.window.set_title(&title);
            screen.title = title;
        }
        if std::mem::take(&mut self.stale) {
            screen.window.request_redraw();
            self.last_look
                .get_or_insert_with(|| Instant::now() + LAST_LOOK);
        }
        events.set_control_flow(match self.last_look {
            Some(at) => ControlFlow::WaitUntil(at),
            None => ControlFlow::Wait,
        });
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        // Drivers can crash if the connection to the desktop goes first.
        self.screen = None;
    }
}

/// Counts how often drawing had to start again lately, so that a driver that
/// keeps failing doesn't keep the app busy forever.
#[derive(Default)]
struct Restarts {
    recent: Vec<Instant>,
}

impl Restarts {
    const MOST: usize = 5;
    const LATELY: Duration = Duration::from_secs(60);

    /// How long to wait before starting again. There is no next time if the
    /// last ones were too close together.
    fn next(&mut self, now: Instant) -> Option<Duration> {
        self.recent.retain(|&at| now - at < Restarts::LATELY);
        let before = self.recent.len();
        if before == Restarts::MOST {
            return None;
        }
        self.recent.push(now);
        Some(Duration::from_millis(500) * before as u32)
    }
}

impl Pointer {
    /// Also gets called while a drag is outside the window.
    fn moved(&mut self, to: Vec2, scale: f32) -> Option<Motion> {
        let by = to - self.at.replace(to)?;
        let drag = self.drag.as_ref()?;
        if by == Vec2::ZERO {
            return None;
        }
        Some(if drag.pans {
            Motion::Pan(by)
        } else {
            Motion::Spin(by / scale)
        })
    }

    /// Shift only counts here, so letting go of it doesn't change a drag.
    fn pressed(&mut self, button: MouseButton, shift: bool) {
        // Another button doesn't disturb a drag. The same one means we missed
        // it being let go.
        if self.drag.as_ref().is_some_and(|d| d.button != button) {
            return;
        }
        let pans = match button {
            MouseButton::Left => false,
            MouseButton::Right => shift,
            MouseButton::Middle => true,
            _ => return,
        };
        self.drag = Some(Drag { button, pans });
    }

    fn released(&mut self, button: MouseButton) {
        self.drag.take_if(|d| d.button == button);
    }
}

fn zoom(delta: MouseScrollDelta, scale: f32) -> Option<Motion> {
    let steps = match delta {
        MouseScrollDelta::LineDelta(_, lines) => lines,
        MouseScrollDelta::PixelDelta(by) => by.y as f32 / scale / SCROLL_STEP,
    };
    (steps != 0.0).then_some(Motion::Zoom(steps))
}

fn opens_file(key: &Key, modifiers: ModifiersState) -> bool {
    // Caps Lock makes it a capital.
    modifiers == ModifiersState::CONTROL
        && matches!(key, Key::Character(c) if c.eq_ignore_ascii_case("o"))
}

/// Gets a file that was read ready to show, or says why that can't be done.
fn ready(
    file: Result<Opened, minibrush_io::OpenError>,
    limits: &wgpu::Limits,
) -> Result<Box<OpenModel>, String> {
    let file = file.map_err(|why| why.to_string())?;
    let paint = starting_paint(&file);
    let (tris, copies) = (file.model.tris.len(), file.model.copies.len());
    if !ModelView::has_room(limits, tris, copies, paint.size) {
        return Err("This model is too big to show. Try a simpler version of it.".to_owned());
    }
    Ok(Box::new(OpenModel { file, paint }))
}

/// Paints each triangle in the plain colour of its material.
fn starting_paint(file: &Opened) -> Paint {
    let (entries, colours) = starting_palette(&file.start.surfaces);
    let tris = &file.model.tris;
    let (uv, size) = starting_layout(tris.len());
    let mut px = vec![0; size.element_product() as usize];
    for (px, tri) in px.iter_mut().zip(tris) {
        *px = colours[tri.surface as usize];
    }
    Paint {
        uv,
        size,
        px,
        entries,
    }
}

/// A pixel for each triangle, row by row, until there is real unwrapping.
fn starting_layout(tris: usize) -> (Vec<[Vec2; 3]>, UVec2) {
    let width = tris.isqrt().max(1);
    let width = width + usize::from(width * width < tris);
    let height = tris.div_ceil(width).max(1);
    let uv = (0..tris)
        .map(|t| [vec2((t % width) as f32, (t / width) as f32) + 0.5; 3])
        .collect();
    (uv, uvec2(width as u32, height as u32))
}

/// Palette entries, and which one each surface has. Once the palette is full,
/// surfaces share the nearest colour in it.
fn starting_palette(surfaces: &[SurfacePaint]) -> (Vec<[u8; 4]>, Vec<u8>) {
    let mut entries = vec![BLANK, CLEAR];
    let colours = surfaces.iter().map(|surface| {
        // A see-through material still has to be seen to be painted.
        let [r, g, b, _] = surface.colour;
        let colour = [r, g, b, 255];
        let found = entries.iter().position(|&e| e == colour);
        let entry = found.unwrap_or_else(|| {
            if entries.len() < 256 {
                entries.push(colour);
                return entries.len() - 1;
            }
            let solid = (0..entries.len()).filter(|&e| entries[e] != CLEAR);
            solid
                .min_by_key(|&e| difference(entries[e], colour))
                .expect("the palette is full")
        });
        entry as u8
    });
    let colours = colours.collect();
    (entries, colours)
}

fn difference(a: [u8; 4], b: [u8; 4]) -> u32 {
    let square = |(a, b): (u8, u8)| (a.abs_diff(b) as u32).pow(2);
    a.into_iter().zip(b).map(square).sum()
}

/// A window and what draws in it.
struct Screen {
    window: Arc<Window>,
    title: String,
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    /// They fit the size the surface is set up for.
    layers: Option<(UVec2, Layers)>,
    view: ModelView,
}

/// How drawing in the window went, if the screen still works.
enum Frame {
    Shown,
    /// The window can't be seen or is about to change size. Either ends with
    /// an event that asks for a new drawing.
    Skipped,
    /// Worth another try.
    Late,
}

impl Screen {
    fn new(window: Arc<Window>) -> Result<Screen, GpuError> {
        let (gpu, surface) = pollster::block_on(Gpu::for_window(window.clone()))?;
        Ok(Screen {
            view: gpu.attempt(|| ModelView::new(&gpu))?,
            title: String::new(),
            window,
            gpu,
            surface,
            layers: None,
        })
    }

    fn show(&mut self, model: &OpenModel) -> Result<(), GpuError> {
        let paint = &model.paint;
        self.view.set_model(
            &self.gpu,
            &Picture {
                model: &model.file.model,
                uv: &paint.uv,
                size: paint.size,
                px: &paint.px,
                entries: &paint.entries,
            },
        )
    }

    fn draw(&mut self, size: UVec2, camera: &Camera) -> Result<Frame, GpuError> {
        // A window with no size is minimised.
        if size.min_element() == 0 {
            return Ok(Frame::Skipped);
        }
        let most = self.gpu.device.limits().max_texture_dimension_2d;
        let fits = size.min(UVec2::splat(most));
        if self.layers.as_ref().is_none_or(|(old, _)| *old != fits) {
            self.set_size(fits)?;
        }
        let mut frame = self.next_frame()?;
        if let CurrentSurfaceTexture::Outdated = frame {
            self.set_size(fits)?;
            frame = self.next_frame()?;
        }
        let frame = match frame {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => {
                frame
            }
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Occluded => {
                return Ok(Frame::Skipped);
            }
            CurrentSurfaceTexture::Timeout => return Ok(Frame::Late),
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Validation => {
                return Err(GpuError::Lost);
            }
        };
        let (_, layers) = self.layers.as_ref().expect("just made");
        let gpu = &self.gpu;
        gpu.attempt(|| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let picture = frame.texture.create_view(&Default::default());
            let matrix = camera.matrix(size.as_vec2());
            layers.draw(gpu, &mut encoder, &picture, BACKGROUND, |pass| {
                self.view.draw(pass, gpu, matrix)
            });
            gpu.queue.submit([encoder.finish()]);
            // On Wayland, this holds back the next drawing until it can be seen.
            self.window.pre_present_notify();
            gpu.queue.present(frame);
        })?;
        Ok(Frame::Shown)
    }

    /// Only for a surface that has a size, as wgpu panics without one.
    fn next_frame(&self) -> Result<CurrentSurfaceTexture, GpuError> {
        self.gpu.attempt(|| self.surface.get_current_texture())
    }

    fn set_size(&mut self, size: UVec2) -> Result<(), GpuError> {
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self.gpu.format,
            color_space: Default::default(),
            width: size.x,
            height: size.y,
            // Waits for the screen, so fast mice can't cause extra work.
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
        };
        // Frees the old ones first, as they can be large.
        self.layers = None;
        self.gpu
            .attempt(|| self.surface.configure(&self.gpu.device, &config))?;
        self.layers = Some((size, Layers::new(&self.gpu, size)?));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, channel};

    use minibrush_core::glam::Vec3;
    use winit::dpi::{PhysicalPosition, PhysicalSize};
    use winit::event::{DeviceId, TouchPhase};

    use super::*;

    /// An app with no window, and the news it would hear.
    fn app() -> (App, Receiver<News>) {
        let (send, receive) = channel();
        let send = Mutex::new(send);
        let mut app = App::new(Arc::new(move |news| {
            send.lock().unwrap().send(news).unwrap();
        }));
        app.input(WindowEvent::Resized(PhysicalSize::new(800, 600)), 1.0);
        app.stale = false;
        (app, receive)
    }

    fn next(news: &Receiver<News>) -> News {
        news.recv_timeout(Duration::from_secs(20)).unwrap()
    }

    /// Writes a file that is deleted at the end of the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, contents: &str) -> TempFile {
            let name = format!("minibrush-{}-{name}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, contents).unwrap();
            TempFile(path)
        }

        /// One triangle, `size` units wide.
        fn triangle(name: &str, size: f32) -> TempFile {
            let corners = [[0.0; 3], [size, 0.0, 0.0], [0.0, size, 0.0]];
            let bytes = corners.iter().flatten().flat_map(|c: &f32| c.to_le_bytes());
            let hex: String = bytes.map(|b| format!("%{b:02x}")).collect();
            TempFile::new(
                name,
                &format!(
                    r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
                    "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
                    "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                    "min":[0,0,0],"max":[{size},{size},0]}}],
                    "bufferViews":[{{"buffer":0,"byteLength":36}}],
                    "buffers":[{{"byteLength":36,"uri":"data:application/octet-stream,{hex}"}}]}}"#
                ),
            )
        }

        fn open(&self) -> Command {
            Command::Open(self.0.clone())
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn width(app: &App) -> f32 {
        let (lo, hi) = app.model.file.model.bounds;
        hi.x - lo.x
    }

    fn view(app: &App) -> (f32, f32, f32, Vec3) {
        let c = &app.camera;
        (c.yaw, c.pitch, c.distance, c.target)
    }

    fn surface(colour: [u8; 4]) -> SurfacePaint {
        SurfacePaint {
            colour,
            image: None,
        }
    }

    fn move_to(app: &mut App, x: f64, y: f64, scale: f32) {
        let event = WindowEvent::CursorMoved {
            device_id: DeviceId::dummy(),
            position: PhysicalPosition::new(x, y),
        };
        app.input(event, scale);
    }

    fn button(app: &mut App, button: MouseButton, state: ElementState) {
        let event = WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button,
        };
        app.input(event, 1.0);
    }

    fn scroll(app: &mut App, delta: MouseScrollDelta, scale: f32) {
        let event = WindowEvent::MouseWheel {
            device_id: DeviceId::dummy(),
            delta,
            phase: TouchPhase::Moved,
        };
        app.input(event, scale);
    }

    #[test]
    fn every_triangle_starts_with_its_own_pixel() {
        for tris in [1, 2, 3, 5, 16, 17, 300, 99_999] {
            let (uv, size) = starting_layout(tris);
            assert_eq!(uv.len(), tris);
            let mut taken = vec![false; size.element_product() as usize];
            for corners in uv {
                assert!(corners.iter().all(|&c| c == corners[0]));
                let at = corners[0];
                assert!(at.cmpgt(Vec2::ZERO).all() && at.cmplt(size.as_vec2()).all());
                assert_eq!(at.fract(), Vec2::splat(0.5));
                let pixel = at.as_uvec2();
                let pixel = &mut taken[(pixel.y * size.x + pixel.x) as usize];
                assert!(!std::mem::replace(pixel, true));
            }
            // As small as it can be, so that big models fit.
            assert!(size.x.abs_diff(size.y) <= 1, "{size}");
        }
    }

    #[test]
    fn triangles_start_in_the_colour_of_their_material() {
        let OpenModel { file, paint } = *app().0.model;
        assert_eq!(paint.entries[..2], [BLANK, CLEAR]);
        assert_eq!(paint.px.len(), paint.size.element_product() as usize);
        for (tri, uv) in file.model.tris.iter().zip(&paint.uv) {
            let at = uv[0].as_uvec2();
            let entry = paint.px[(at.y * paint.size.x + at.x) as usize];
            let expected = file.start.surfaces[tri.surface as usize].colour;
            assert_eq!(paint.entries[entry as usize], expected);
        }
    }

    #[test]
    fn a_full_palette_shares_the_nearest_colours() {
        let surfaces: Vec<_> = (0..1000u32)
            .map(|i| surface([(i % 250) as u8, (i / 250) as u8, 0, 255]))
            .collect();
        let (entries, colours) = starting_palette(&surfaces);
        assert_eq!(entries.len(), 256);
        assert_eq!(colours.len(), 1000);
        for (surface, &entry) in surfaces.iter().zip(&colours) {
            assert_ne!(entry, 1, "that one is clear");
            // The first 250 have places of their own, and the others differ
            // from one of those by 3 at most.
            assert!(difference(entries[entry as usize], surface.colour) <= 9);
        }
        assert_eq!(entries[colours[0] as usize], [0, 0, 0, 255]);
    }

    #[test]
    fn surfaces_share_entries_and_are_never_clear() {
        let colours = [[1, 2, 3, 255], BLANK, [1, 2, 3, 0], [0, 0, 0, 0]];
        let (entries, used) = starting_palette(&colours.map(surface));
        assert_eq!(entries, [BLANK, CLEAR, [1, 2, 3, 255], [0, 0, 0, 255]]);
        assert_eq!(used, [2, 0, 2, 3]);
    }

    #[test]
    fn opening_shows_the_new_model() {
        let (mut app, news) = app();
        let file = TempFile::triangle("shown.gltf", 40.0);
        app.camera.spin(vec2(50.0, 5.0));
        app.run(file.open());
        assert!(app.message.as_ref().unwrap().starts_with("Opening "));
        assert!(app.title().ends_with("shown.gltf…"));
        assert!(!app.stale, "nothing to draw yet");
        app.hear(next(&news));
        assert_eq!(app.message, None);
        assert_eq!(app.title(), "minibrush");
        assert_eq!(width(&app), 40.0);
        assert_eq!(app.model.paint.uv.len(), 1);
        assert!(app.stale);
        // The camera starts again, at a distance that suits it.
        assert_eq!(view(&app).0, Camera::fit((Vec3::ZERO, Vec3::ONE)).yaw);
        assert!(app.camera.distance > 40.0);
    }

    #[test]
    fn a_file_that_fails_changes_only_the_message() {
        let broken = TempFile::new("broken.glb", "nothing like a model");
        let missing = Command::Open("/nowhere/at-all.glb".into());
        for (command, message) in [
            (missing, "That file isn't there."),
            (
                broken.open(),
                "That doesn't look like a .glb or .gltf model.",
            ),
        ] {
            let (mut app, news) = app();
            app.camera.spin(vec2(50.0, 5.0));
            let before = (width(&app), view(&app));
            app.run(command);
            app.hear(next(&news));
            assert_eq!(app.message.as_deref(), Some(message));
            assert_eq!(app.title(), format!("minibrush - {message}"));
            assert_eq!((width(&app), view(&app)), before);
            assert!(!app.stale);
        }
    }

    #[test]
    fn a_model_the_graphics_card_cannot_hold_is_refused() {
        let roomy = wgpu::Limits::downlevel_webgl2_defaults();
        let snelly =
            |limits: &wgpu::Limits| ready(minibrush_io::open_bytes(SNELLY), limits).map(|_| ());
        assert_eq!(snelly(&roomy), Ok(()));
        let small_textures = wgpu::Limits {
            max_texture_dimension_2d: 4,
            ..roomy.clone()
        };
        let small_buffers = wgpu::Limits {
            max_buffer_size: 1000,
            ..roomy.clone()
        };
        for limits in [small_textures, small_buffers] {
            let why = "This model is too big to show. Try a simpler version of it.";
            assert_eq!(snelly(&limits), Err(why.to_owned()));
        }
        // The most triangles a file can have.
        let (_, size) = starting_layout(1_000_000);
        assert!(ModelView::has_room(&roomy, 1_000_000, 0, size));
        assert!(!ModelView::has_room(&roomy, 1, usize::MAX, size));
    }

    #[test]
    fn a_model_the_graphics_card_would_not_take_leaves_the_old_one() {
        for (why, message) in [
            (
                GpuError::NoMemory,
                "There isn't enough graphics memory to show this model. \
                 Closing other programs may help.",
            ),
            (
                GpuError::Lost,
                "The graphics driver couldn't show this model.",
            ),
        ] {
            let (mut app, news) = app();
            let file = TempFile::triangle("refused.gltf", 40.0);
            app.camera.spin(vec2(50.0, 5.0));
            let before = (width(&app), view(&app));
            app.run(file.open());
            let News::Opened(_, Ok(model)) = next(&news) else {
                panic!("it opens");
            };
            app.opened(model, Err(why));
            assert_eq!(app.message.as_deref(), Some(message));
            assert_eq!((width(&app), view(&app)), before);
            assert!(app.stopped.is_none());
        }
    }

    #[test]
    fn new_starts_run_out_when_they_come_too_fast() {
        let start = Instant::now();
        let after = |ms: u64| start + Duration::from_millis(ms);
        let mut restarts = Restarts::default();
        // The first is at once, and then the driver gets more and more time.
        let pauses: Vec<_> = (0..5).map(|i| restarts.next(after(i)).unwrap()).collect();
        assert_eq!(pauses[0], Duration::ZERO);
        assert!(pauses.is_sorted_by(|a, b| a < b));
        assert!(pauses.iter().sum::<Duration>() <= Duration::from_secs(5));
        assert_eq!(restarts.next(after(5)), None);
        assert_eq!(restarts.next(after(30_000)), None);
        // It has been fine for long enough.
        assert_eq!(restarts.next(after(60_005)), Some(Duration::ZERO));

        // Now and then can go on forever.
        let mut restarts = Restarts::default();
        for i in 0..100 {
            assert!(restarts.next(after(i * 15_000)).is_some());
        }
    }

    #[test]
    fn a_last_look_follows_the_last_drawing() {
        let (mut app, _) = app();
        let now = Instant::now();
        assert!(!app.last_look_due(now));
        app.last_look = Some(now + LAST_LOOK);
        assert!(!app.last_look_due(now));
        assert!(app.last_look_due(now + LAST_LOOK));
        // Then the app rests.
        assert!(!app.last_look_due(now + 100 * LAST_LOOK));
    }

    #[test]
    fn the_last_file_asked_for_wins() {
        let small = TempFile::triangle("small.gltf", 7.0);
        let large = TempFile::triangle("large.gltf", 90.0);
        for swap in [false, true] {
            let (mut app, news) = app();
            app.run(small.open());
            app.run(large.open());
            let mut both = [next(&news), next(&news)];
            both.sort_by_key(|n| match n {
                News::Opened(number, _) => *number,
                News::Chosen(_) => panic!("nothing was chosen"),
            });
            if swap {
                both.reverse();
            }
            for news in both {
                app.hear(news);
            }
            assert_eq!(width(&app), 90.0);
            assert_eq!(app.message, None);
        }
    }

    #[test]
    fn an_earlier_file_does_not_replace_a_later_failure() {
        let (mut app, news) = app();
        let before = width(&app);
        let small = TempFile::triangle("early.gltf", 7.0);
        app.run(small.open());
        let early = next(&news);
        app.run(Command::Open("/nowhere/at-all.glb".into()));
        app.hear(early);
        assert!(app.message.as_ref().unwrap().starts_with("Opening "));
        app.hear(next(&news));
        assert_eq!(app.message.as_deref(), Some("That file isn't there."));
        assert_eq!(width(&app), before);
    }

    #[test]
    fn choosing_no_file_changes_nothing() {
        let (mut app, news) = app();
        app.choosing = true;
        app.hear(News::Chosen(None));
        assert!(!app.choosing && !app.stale);
        assert_eq!((app.message.as_ref(), app.last_open), (None, 0));

        let file = TempFile::triangle("chosen.gltf", 3.0);
        app.choosing = true;
        app.hear(News::Chosen(Some(file.0.clone())));
        app.hear(next(&news));
        assert!(!app.choosing);
        assert_eq!(width(&app), 3.0);
    }

    #[test]
    fn dropping_a_file_opens_it() {
        let (mut app, news) = app();
        let file = TempFile::triangle("dropped.gltf", 5.0);
        app.input(WindowEvent::DroppedFile(file.0.clone()), 1.0);
        app.hear(next(&news));
        assert_eq!(width(&app), 5.0);
    }

    #[test]
    fn each_button_does_what_the_design_says() {
        use MouseButton::*;
        let by = vec2(3.0, -4.0);
        for (button, shift, expected) in [
            (Left, false, Some(Motion::Spin(by))),
            (Left, true, Some(Motion::Spin(by))),
            (Right, false, Some(Motion::Spin(by))),
            (Right, true, Some(Motion::Pan(by))),
            (Middle, false, Some(Motion::Pan(by))),
            (Middle, true, Some(Motion::Pan(by))),
            (Back, false, None),
        ] {
            let mut pointer = Pointer::default();
            assert_eq!(pointer.moved(vec2(10.0, 10.0), 1.0), None);
            pointer.pressed(button, shift);
            assert_eq!(pointer.moved(vec2(13.0, 6.0), 1.0), expected);
            assert_eq!(pointer.moved(vec2(13.0, 6.0), 1.0), None, "didn't move");
            pointer.released(button);
            assert_eq!(pointer.moved(vec2(20.0, 20.0), 1.0), None);
        }
    }

    #[test]
    fn a_drag_belongs_to_the_button_that_began_it() {
        let mut pointer = Pointer::default();
        pointer.moved(Vec2::ZERO, 1.0);
        pointer.pressed(MouseButton::Left, false);
        pointer.pressed(MouseButton::Middle, false);
        assert_eq!(pointer.moved(Vec2::X, 1.0), Some(Motion::Spin(Vec2::X)));
        pointer.released(MouseButton::Middle);
        assert_eq!(pointer.moved(Vec2::ZERO, 1.0), Some(Motion::Spin(-Vec2::X)));
        pointer.released(MouseButton::Left);
        assert_eq!(pointer.moved(Vec2::X, 1.0), None);
    }

    #[test]
    fn a_press_after_a_missed_release_starts_again() {
        let mut pointer = Pointer::default();
        pointer.moved(Vec2::ZERO, 1.0);
        pointer.pressed(MouseButton::Right, false);
        pointer.pressed(MouseButton::Right, true);
        assert_eq!(pointer.moved(Vec2::X, 1.0), Some(Motion::Pan(Vec2::X)));
    }

    #[test]
    fn drags_go_on_outside_the_window_and_end_there() {
        let (mut app, _) = app();
        let id = DeviceId::dummy();
        move_to(&mut app, 5.0, 5.0, 1.0);
        button(&mut app, MouseButton::Left, ElementState::Pressed);
        app.input(WindowEvent::CursorLeft { device_id: id }, 1.0);
        let before = view(&app);
        move_to(&mut app, -300.0, 5.0, 1.0);
        assert_ne!(view(&app), before);
        button(&mut app, MouseButton::Left, ElementState::Released);
        let after = view(&app);
        app.stale = false;
        app.input(WindowEvent::CursorEntered { device_id: id }, 1.0);
        move_to(&mut app, 200.0, 100.0, 1.0);
        assert_eq!(view(&app), after);
        assert!(!app.stale);
    }

    #[test]
    fn losing_focus_ends_a_drag() {
        let (mut app, _) = app();
        move_to(&mut app, 5.0, 5.0, 1.0);
        button(&mut app, MouseButton::Left, ElementState::Pressed);
        move_to(&mut app, 9.0, 5.0, 1.0);
        assert!(std::mem::take(&mut app.stale));
        app.input(WindowEvent::Focused(false), 1.0);
        let before = view(&app);
        move_to(&mut app, 50.0, 50.0, 1.0);
        assert_eq!(view(&app), before);
        assert!(!app.stale);
    }

    #[test]
    fn dragging_feels_the_same_at_any_scale() {
        let spun = |scale: f32| {
            let (mut app, _) = app();
            move_to(&mut app, 0.0, 0.0, scale);
            button(&mut app, MouseButton::Left, ElementState::Pressed);
            move_to(&mut app, 60.0 * scale as f64, 0.0, scale);
            app.camera.yaw
        };
        assert_eq!(spun(1.0), spun(2.0));
        assert_eq!(spun(1.0), spun(1.5));

        // Panning follows the cursor on the screen itself.
        let mut pointer = Pointer::default();
        pointer.moved(Vec2::ZERO, 2.0);
        pointer.pressed(MouseButton::Middle, false);
        assert_eq!(pointer.moved(Vec2::X, 2.0), Some(Motion::Pan(Vec2::X)));
    }

    #[test]
    fn scrolling_zooms() {
        use MouseScrollDelta::*;
        let pixels = |x: f64, y: f64| PixelDelta(PhysicalPosition::new(x, y));
        assert_eq!(zoom(LineDelta(0.0, 1.0), 1.0), Some(Motion::Zoom(1.0)));
        assert_eq!(zoom(LineDelta(0.0, -2.0), 2.0), Some(Motion::Zoom(-2.0)));
        assert_eq!(zoom(pixels(0.0, 25.0), 1.0), Some(Motion::Zoom(0.5)));
        assert_eq!(zoom(pixels(0.0, 50.0), 2.0), Some(Motion::Zoom(0.5)));
        // Sideways, and the end of a touchpad scroll.
        assert_eq!(zoom(LineDelta(3.0, 0.0), 1.0), None);
        assert_eq!(zoom(pixels(9.0, 0.0), 1.0), None);

        let (mut app, _) = app();
        let far = app.camera.distance;
        scroll(&mut app, LineDelta(0.0, 1.0), 1.0);
        assert!(app.camera.distance < far);
        assert!(app.stale);
        let near = app.camera.distance;
        scroll(&mut app, pixels(0.0, -10.0), 1.0);
        assert!(app.camera.distance > near);
    }

    #[test]
    fn only_changes_are_drawn() {
        let (mut app, _) = app();
        move_to(&mut app, 5.0, 5.0, 1.0);
        move_to(&mut app, 9.0, 9.0, 1.0);
        button(&mut app, MouseButton::Left, ElementState::Pressed);
        move_to(&mut app, 9.0, 9.0, 1.0);
        app.input(WindowEvent::Focused(true), 1.0);
        app.input(WindowEvent::Occluded(true), 1.0);
        scroll(&mut app, MouseScrollDelta::LineDelta(0.0, 0.0), 1.0);
        assert!(!app.stale);

        move_to(&mut app, 10.0, 9.0, 1.0);
        assert!(std::mem::take(&mut app.stale));
        app.input(WindowEvent::Resized(PhysicalSize::new(640, 480)), 1.0);
        assert!(std::mem::take(&mut app.stale));
        assert_eq!(app.size, uvec2(640, 480));
        app.input(WindowEvent::Occluded(false), 1.0);
        assert!(app.stale);
    }

    #[test]
    fn ctrl_o_asks_for_a_file() {
        let key = |c: &str| Key::Character(c.into());
        let (ctrl, shift) = (ModifiersState::CONTROL, ModifiersState::SHIFT);
        assert!(opens_file(&key("o"), ctrl));
        assert!(opens_file(&key("O"), ctrl));
        assert!(!opens_file(&key("o"), ModifiersState::empty()));
        assert!(!opens_file(&key("O"), ctrl | shift));
        assert!(!opens_file(&key("p"), ctrl));
    }
}
