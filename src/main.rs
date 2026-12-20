mod batches;
mod grid;
mod render;
mod structures;
mod ui;
#[cfg(target_os = "linux")]
mod watch;

use std::{
    path::PathBuf,
    sync::{Arc, mpsc::Receiver},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use gds_fly::{gds::Library, geometry::PhysicalScene, scene::Scene, technology::Technology};
use glam::{Mat4, Vec3};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, DeviceEvents, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use render::Renderer;

struct Camera {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    speed: f32,
}

impl Camera {
    fn overview(scene: &PhysicalScene, viewport: PhysicalSize<u32>) -> Self {
        let (xy_low, xy_high) = scene.world_bounds;
        let mut low = Vec3::new(xy_low.x as f32, xy_low.y as f32, f32::INFINITY);
        let mut high = Vec3::new(xy_high.x as f32, xy_high.y as f32, f32::NEG_INFINITY);
        for style in &scene.structures {
            low.z = low.z.min(style.bottom);
            high.z = high.z.max(style.top);
        }
        if !low.z.is_finite() {
            low.z = 0.0;
            high.z = 0.0;
        }
        let target = (low + high) * 0.5;
        let forward = Vec3::new(-0.65, 0.82, -0.8).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward).normalize();
        let tan_half_v = 31_f32.to_radians().tan();
        let aspect = viewport.width.max(1) as f32 / viewport.height.max(1) as f32;
        let mut distance = 0.1_f32;
        for x in [low.x, high.x] {
            for y in [low.y, high.y] {
                for z in [low.z, high.z] {
                    let offset = Vec3::new(x, y, z) - target;
                    let depth = offset.dot(forward);
                    distance = distance
                        .max(offset.dot(right).abs() / (tan_half_v * aspect * 0.72) - depth)
                        .max(offset.dot(up).abs() / (tan_half_v * 0.72) - depth);
                }
            }
        }
        distance *= 1.02;
        let position = target - forward * distance;
        let direction = forward;
        Self {
            position,
            yaw: direction.y.atan2(direction.x),
            pitch: direction.z.asin(),
            speed: (distance * 0.14).clamp(0.00005, 240.0),
        }
    }

    fn heading(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
        )
    }

    fn look(&mut self, delta: (f64, f64)) {
        const SENSITIVITY: f32 = 0.001875;
        self.yaw = (self.yaw - delta.0 as f32 * SENSITIVITY).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch - delta.1 as f32 * SENSITIVITY).clamp(-1.55, 1.55);
    }

    fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_to_mat4(self.position, self.heading(), Vec3::Z)
    }

    fn fly(&mut self, keys: Keys, seconds: f32) {
        let heading = self.heading();
        let right = heading.cross(Vec3::Z).normalize();
        let motion = heading * (i32::from(keys.forward) - i32::from(keys.back)) as f32
            + right * (i32::from(keys.right) - i32::from(keys.left)) as f32
            + Vec3::Z * (i32::from(keys.up) - i32::from(keys.down)) as f32;
        let boost = if keys.shift_left || keys.shift_right {
            5.0
        } else {
            1.0
        };
        self.position += motion.normalize_or_zero() * self.speed * boost * seconds;
    }
}

#[derive(Clone, Copy, Default)]
struct Keys {
    forward: bool,
    back: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
    shift_left: bool,
    shift_right: bool,
}

impl Keys {
    fn set(&mut self, code: PhysicalKey, pressed: bool) {
        match code {
            PhysicalKey::Code(KeyCode::KeyW) => self.forward = pressed,
            PhysicalKey::Code(KeyCode::KeyS) => self.back = pressed,
            PhysicalKey::Code(KeyCode::KeyA) => self.left = pressed,
            PhysicalKey::Code(KeyCode::KeyD) => self.right = pressed,
            PhysicalKey::Code(KeyCode::Space) => self.up = pressed,
            PhysicalKey::Code(KeyCode::ControlLeft) => self.down = pressed,
            PhysicalKey::Code(KeyCode::ShiftLeft) => self.shift_left = pressed,
            PhysicalKey::Code(KeyCode::ShiftRight) => self.shift_right = pressed,
            _ => {}
        }
    }
}

struct Viewer {
    window: Arc<Window>,
    renderer: Renderer,
    camera: Camera,
    captured: bool,
    keys: Keys,
    last_frame: Instant,
    occluded: bool,
}

impl Viewer {
    fn capture(&mut self, enabled: bool) {
        if enabled {
            // X11 supports confinement with raw mouse motion. Wayland also
            // supports a compositor-managed cursor lock.
            match self.window.set_cursor_grab(CursorGrabMode::Locked) {
                Ok(()) => {
                    let size = self.window.inner_size();
                    let center = PhysicalPosition::new(
                        f64::from(size.width) * 0.5,
                        f64::from(size.height) * 0.5,
                    );
                    if let Err(error) = self.window.set_cursor_position(center) {
                        eprintln!("Centering locked cursor failed: {error}");
                    }
                }
                Err(_) => {
                    if let Err(error) = self.window.set_cursor_grab(CursorGrabMode::Confined) {
                        eprintln!("Mouse capture failed: {error}");
                        return;
                    }
                }
            }
        } else if let Err(error) = self.window.set_cursor_grab(CursorGrabMode::None) {
            eprintln!("Releasing mouse grab failed: {error}");
        }
        self.window.set_cursor_visible(!enabled);
        self.captured = enabled;
        self.keys = Keys::default();
        self.last_frame = Instant::now();
    }
}

struct App {
    scene: Option<PhysicalScene>,
    title: String,
    viewer: Option<Viewer>,
    error: Option<anyhow::Error>,
    reloads: Option<Receiver<Result<PhysicalScene>>>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let Some(scene) = self.scene.take() else {
            return;
        };
        let start = || -> Result<Viewer> {
            let window = Arc::new(
                event_loop.create_window(
                    Window::default_attributes()
                        .with_title(&self.title)
                        .with_inner_size(LogicalSize::new(1280, 800)),
                )?,
            );
            let camera = Camera::overview(&scene, window.inner_size());
            let renderer = Renderer::new(window.clone(), scene)?;
            event_loop.listen_device_events(DeviceEvents::WhenFocused);
            Ok(Viewer {
                window,
                renderer,
                camera,
                captured: false,
                keys: Keys::default(),
                last_frame: Instant::now(),
                occluded: false,
            })
        };
        match start() {
            Ok(viewer) => self.viewer = Some(viewer),
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(viewer) = &mut self.viewer else {
            return;
        };
        if viewer.window.id() != id {
            return;
        }
        if let Err(error) = viewer.renderer.ui_event(&event) {
            self.error = Some(error);
            event_loop.exit();
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => viewer.capture(false),
            WindowEvent::Occluded(occluded) => {
                viewer.occluded = occluded;
                viewer.last_frame = Instant::now();
                viewer.renderer.reset_fps();
            }
            WindowEvent::Resized(size) => {
                viewer.renderer.resize(size);
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                let pressed = event.state == ElementState::Pressed;
                if event.physical_key == PhysicalKey::Code(KeyCode::Tab) && pressed && !event.repeat
                {
                    viewer.capture(!viewer.captured);
                } else if viewer.captured {
                    viewer.keys.set(event.physical_key, pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(delta) => delta.y as f32 / 40.0,
                };
                if viewer.captured {
                    viewer.camera.speed =
                        (viewer.camera.speed * 1.3_f32.powf(lines)).clamp(0.00005, 240.0);
                }
            }
            WindowEvent::RedrawRequested if !viewer.occluded => {
                let now = Instant::now();
                if viewer.captured {
                    viewer.camera.fly(
                        viewer.keys,
                        (now - viewer.last_frame).as_secs_f32().min(0.05),
                    );
                }
                viewer.last_frame = now;
                if let Err(error) = viewer.renderer.draw(
                    viewer.camera.view(),
                    viewer.camera.position,
                    viewer.captured,
                ) {
                    self.error = Some(error);
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let Some(viewer) = &mut self.viewer
            && viewer.captured
            && let DeviceEvent::MouseMotion { delta } = event
        {
            viewer.camera.look(delta);
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(reloads) = &self.reloads
            && let Some(viewer) = &mut self.viewer
        {
            let mut latest = None;
            while let Ok(update) = reloads.try_recv() {
                latest = Some(update);
            }
            if let Some(update) = latest {
                match update.and_then(|scene| viewer.renderer.replace_scene(scene)) {
                    Ok(()) => viewer.renderer.set_technology_error(None),
                    Err(error) => viewer
                        .renderer
                        .set_technology_error(Some(format!("{error:#}"))),
                }
            }
        }
        if let Some(viewer) = &self.viewer
            && !viewer.occluded
            && viewer.renderer.has_surface_size()
        {
            viewer.window.request_redraw();
        }
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut path = None;
    let mut technology_path = None;
    let mut save_technology = None;
    while let Some(argument) = args.next() {
        if argument == std::ffi::OsStr::new("--tech") {
            ensure!(
                technology_path.is_none(),
                "Technology specified more than once"
            );
            technology_path = Some(PathBuf::from(
                args.next().context("--tech needs a TOML file")?,
            ));
        } else if argument == std::ffi::OsStr::new("--save-tech") {
            ensure!(
                save_technology.is_none(),
                "Output technology specified more than once"
            );
            save_technology = Some(PathBuf::from(
                args.next().context("--save-tech needs a TOML file")?,
            ));
        } else {
            ensure!(
                path.is_none(),
                "Usage: gds-fly <layout.gds> [--tech process.toml] [--save-tech generated.toml]"
            );
            path = Some(PathBuf::from(argument));
        }
    }
    let path = path.context(
        "Usage: gds-fly <layout.gds> [--tech process.toml] [--save-tech generated.toml]",
    )?;
    let filename = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    let library = Library::open(&path)?;
    let root = *library.roots().last().context("Layout has no root cell")?;
    let raw = Arc::new(Scene::build(&library, root)?);
    let generated = technology_path.is_none();
    let tech = if let Some(path) = &technology_path {
        Technology::load(path)?
    } else {
        Technology::synthetic(&raw.layers, raw.bounds_microns.max_element())?
    };
    if let Some(path) = &save_technology {
        ensure!(
            generated,
            "--save-tech only applies to generated technology"
        );
        tech.definition.save(path)?;
    }
    let scene = PhysicalScene::build(&raw, &tech, generated)?;
    #[cfg(target_os = "linux")]
    let reloads = technology_path
        .map(|path| watch::start(path, raw))
        .transpose()?;
    #[cfg(not(target_os = "linux"))]
    let reloads = None;
    let process_name = &tech.definition.name;
    let mut app = App {
        title: format!("GDS Fly — {filename} / {} / {process_name}", scene.top_name),
        scene: Some(scene),
        viewer: None,
        error: None,
        reloads,
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.error.map_or(Ok(()), Err)
}

fn main() -> std::process::ExitCode {
    if let Err(error) = run() {
        eprintln!("gds-fly: {error:#}");
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_scene() -> PhysicalScene {
        let library = Library::open(std::path::Path::new("tests/fixtures/layout.gds")).unwrap();
        let raw = Scene::build(&library, *library.roots().last().unwrap()).unwrap();
        let tech = Technology::synthetic(&raw.layers, raw.bounds_microns.max_element()).unwrap();
        PhysicalScene::build(&raw, &tech, true).unwrap()
    }

    #[test]
    fn vertical_keys_move_along_world_up_and_respect_boost() {
        let mut camera = Camera::overview(&fixture_scene(), PhysicalSize::new(1280, 800));
        let start = camera.position;
        let mut keys = Keys::default();
        keys.set(PhysicalKey::Code(KeyCode::Space), true);
        camera.fly(keys, 1.0);
        assert_eq!(camera.position, start + Vec3::Z * camera.speed);
        keys.set(PhysicalKey::Code(KeyCode::Space), false);
        keys.set(PhysicalKey::Code(KeyCode::ControlLeft), true);
        keys.set(PhysicalKey::Code(KeyCode::ShiftLeft), true);
        camera.fly(keys, 1.0);
        assert_eq!(camera.position, start - Vec3::Z * camera.speed * 4.0);
    }

    #[test]
    fn opening_camera_frames_the_visible_layout() {
        let scene = fixture_scene();
        let viewport = PhysicalSize::new(1280, 800);
        let camera = Camera::overview(&scene, viewport);
        let (low, high) = scene.world_bounds;
        let bottom = scene
            .structures
            .iter()
            .map(|s| s.bottom)
            .fold(f32::INFINITY, f32::min);
        let top = scene
            .structures
            .iter()
            .map(|s| s.top)
            .fold(f32::NEG_INFINITY, f32::max);
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            62_f32.to_radians(),
            1280.0 / 800.0,
            0.00005,
        );
        for x in [low.x as f32, high.x as f32] {
            for y in [low.y as f32, high.y as f32] {
                for z in [bottom, top] {
                    let clip = projection * camera.view() * Vec3::new(x, y, z).extend(1.0);
                    assert!(clip.x.abs() / clip.w < 0.75);
                    assert!(clip.y.abs() / clip.w < 0.75);
                }
            }
        }
    }
}
