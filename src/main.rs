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
use glam::{Mat4, Quat, Vec3};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, DeviceEvents, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use render::{ProjectionMode, Renderer};

#[derive(Clone, Copy)]
struct Camera {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    speed: f32,
}

impl Camera {
    fn top_down(position: Vec3, speed: f32) -> Self {
        Self {
            position,
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -std::f32::consts::FRAC_PI_2,
            speed,
        }
    }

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
        if self.pitch == -std::f32::consts::FRAC_PI_2 {
            return Vec3::NEG_Z;
        }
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

    fn ground_pivot(&self, ground_z: f32) -> Vec3 {
        let heading = self.heading();
        let distance = (ground_z - self.position.z) / heading.z;
        if distance.is_finite() && distance > 0.0 {
            self.position + heading * distance
        } else {
            self.position + heading * (self.speed * 7.0).max(0.01)
        }
    }

    fn orbit(&mut self, pivot: Vec3, delta: (f64, f64)) {
        let distance = self.position.distance(pivot);
        self.look(delta);
        self.position = pivot - self.heading() * distance;
    }

    fn pan(&mut self, delta: (f64, f64), ground_z: f32, viewport_height: u32) {
        let distance = self.position.distance(self.ground_pivot(ground_z));
        let units_per_pixel =
            2.0 * distance * 31_f32.to_radians().tan() / viewport_height.max(1) as f32;
        let (right, forward) = if self.pitch == -std::f32::consts::FRAC_PI_2 {
            (Vec3::X, Vec3::Y)
        } else {
            (
                self.heading().cross(Vec3::Z).normalize_or_zero(),
                (self.heading() * Vec3::new(1.0, 1.0, 0.0)).normalize_or_zero(),
            )
        };
        self.position += (-right * delta.0 as f32 + forward * delta.1 as f32) * units_per_pixel;
    }

    fn pan_top(&mut self, delta: (f64, f64), scale: f32, viewport_height: u32) {
        let units_per_pixel =
            2.0 * scale * 31_f32.to_radians().tan() / viewport_height.max(1) as f32;
        self.position += Vec3::new(-delta.0 as f32, delta.1 as f32, 0.0) * units_per_pixel;
    }

    fn view(&self) -> Mat4 {
        let up = if self.pitch == -std::f32::consts::FRAC_PI_2 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        glam::camera::rh::view::look_to_mat4(self.position, self.heading(), up)
    }

    fn fly(&mut self, keys: Keys, seconds: f32) {
        let heading = self.heading();
        let right = if self.pitch == -std::f32::consts::FRAC_PI_2 {
            Vec3::X
        } else {
            heading.cross(Vec3::Z).normalize()
        };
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
    ground_z: f32,
    cursor: Option<PhysicalPosition<f64>>,
    drag: Option<Drag>,
    click_start: Option<PhysicalPosition<f64>>,
    click_moved: bool,
    zoom: Option<Zoom>,
    top_view: Option<TopView>,
    ctrl_down: bool,
    keys: Keys,
    last_frame: Instant,
    occluded: bool,
}

#[derive(Clone, Copy)]
enum Drag {
    Orbit { pivot: Vec3 },
    Pan,
}

struct TopView {
    saved: Camera,
    ground_z: f32,
    height_side: f32,
    orientation: Quat,
    scale: f32,
    zoom_target: Option<f32>,
    blend: f32,
    transition: Option<ViewTransition>,
}

struct ViewTransition {
    started: Instant,
    from_blend: f32,
    to_blend: f32,
    from_scale: f32,
    to_scale: f32,
    from_orientation: Quat,
    to_orientation: Quat,
}

impl TopView {
    fn is_exiting(&self) -> bool {
        self.transition
            .as_ref()
            .is_some_and(|transition| transition.to_blend == 0.0)
    }

    fn new(camera: Camera, ground_z: f32, now: Instant) -> Self {
        let height = camera.position.z - ground_z;
        let scale = height.abs().max(0.00005);
        let orientation = Quat::from_mat4(&camera.view().inverse());
        Self {
            saved: camera,
            ground_z,
            height_side: if height < 0.0 { -1.0 } else { 1.0 },
            orientation,
            scale,
            zoom_target: None,
            blend: 0.0,
            transition: Some(ViewTransition {
                started: now,
                from_blend: 0.0,
                to_blend: 1.0,
                from_scale: scale,
                to_scale: scale,
                from_orientation: orientation,
                to_orientation: Quat::IDENTITY,
            }),
        }
    }

    fn toggle(&mut self, now: Instant) {
        let target = if self.transition.as_ref().map_or(self.blend, |t| t.to_blend) > 0.5 {
            0.0
        } else {
            1.0
        };
        self.set_target(target, now);
    }

    fn set_target(&mut self, target: f32, now: Instant) {
        let pending_zoom = self.zoom_target.take();
        let target_scale = if target == 0.0 {
            self.scale
        } else {
            pending_zoom.unwrap_or(self.scale)
        };
        self.transition = Some(ViewTransition {
            started: now,
            from_blend: self.blend,
            to_blend: target,
            from_scale: self.scale,
            to_scale: target_scale,
            from_orientation: self.orientation,
            to_orientation: Quat::IDENTITY,
        });
    }

    fn step(&mut self, camera: &mut Camera, now: Instant, seconds: f32) -> bool {
        if let Some(transition) = &self.transition {
            let duration = 0.5 * (transition.to_blend - transition.from_blend).abs();
            let progress =
                ((now - transition.started).as_secs_f32() / duration.max(0.001)).min(1.0);
            let eased = progress * progress * (3.0 - 2.0 * progress);
            self.blend =
                transition.from_blend + (transition.to_blend - transition.from_blend) * eased;
            self.scale =
                transition.from_scale + (transition.to_scale - transition.from_scale) * eased;
            if transition.to_blend == 1.0 {
                camera.position.z = self.ground_z + self.height_side * self.scale;
            }
            self.orientation = transition
                .from_orientation
                .slerp(transition.to_orientation, eased);
            if progress >= 1.0 {
                self.transition = None;
                return self.blend == 0.0;
            }
        } else if let Some(target) = self.zoom_target {
            let blend = 1.0 - (-14.0 * seconds).exp();
            self.scale += (target - self.scale) * blend;
            camera.position.z = self.ground_z + self.height_side * self.scale;
            if (self.scale - target).abs() <= target * 0.0005 {
                self.scale = target;
                self.zoom_target = None;
            }
        }
        false
    }

    fn orientation(&self) -> Quat {
        self.orientation
    }

    fn view(&self, camera: &Camera) -> Mat4 {
        if self.is_exiting() {
            camera.view()
        } else {
            Mat4::from_rotation_translation(self.orientation(), camera.position).inverse()
        }
    }

    fn scroll(&mut self, lines: f32) {
        let target = self.zoom_target.unwrap_or(self.scale);
        self.zoom_target = Some((target * 1.16_f32.powf(-lines)).clamp(0.00005, 1.0e9));
    }
}

struct Zoom {
    pivot: Vec3,
    target_distance: f32,
}

impl Zoom {
    fn new(camera: &Camera, ground_z: f32) -> Self {
        let pivot = camera.ground_pivot(ground_z);
        Self {
            pivot,
            target_distance: camera.position.distance(pivot),
        }
    }

    fn scroll(&mut self, lines: f32) {
        self.target_distance = (self.target_distance * 1.16_f32.powf(-lines)).clamp(0.00005, 1.0e9);
    }

    fn step(&self, camera: &mut Camera, seconds: f32) -> bool {
        let distance = camera.position.distance(self.pivot);
        let blend = 1.0 - (-14.0 * seconds).exp();
        let next = distance + (self.target_distance - distance) * blend;
        let finished = (next - self.target_distance).abs() <= self.target_distance * 0.0005;
        camera.position =
            self.pivot - camera.heading() * if finished { self.target_distance } else { next };
        finished
    }
}

impl Viewer {
    fn three_d_controls(&self) -> bool {
        self.top_view.as_ref().is_none_or(TopView::is_exiting)
    }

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
        self.drag = None;
        self.click_start = None;
        self.zoom = None;
        self.cursor = None;
        self.ctrl_down = false;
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
            let ground_z = scene.grid_z as f32;
            let renderer = Renderer::new(window.clone(), scene)?;
            event_loop.listen_device_events(DeviceEvents::WhenFocused);
            Ok(Viewer {
                window,
                renderer,
                camera,
                captured: false,
                ground_z,
                cursor: None,
                drag: None,
                click_start: None,
                click_moved: false,
                zoom: None,
                top_view: None,
                ctrl_down: false,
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
            WindowEvent::ModifiersChanged(modifiers) => {
                viewer.ctrl_down = modifiers.state().control_key();
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                let pressed = event.state == ElementState::Pressed;
                if event.physical_key == PhysicalKey::Code(KeyCode::Escape) && pressed {
                    let _ = viewer.renderer.set_focus(None);
                } else if event.physical_key == PhysicalKey::Code(KeyCode::KeyH)
                    && pressed
                    && !event.repeat
                {
                    let _ = viewer.renderer.hide_selected_net();
                } else if event.physical_key == PhysicalKey::Code(KeyCode::KeyR)
                    && pressed
                    && !event.repeat
                {
                    let _ = viewer.renderer.restore_hidden_nets();
                } else if event.physical_key == PhysicalKey::Code(KeyCode::KeyT)
                    && pressed
                    && !event.repeat
                {
                    viewer.drag = None;
                    viewer.zoom = None;
                    if let Some(top) = &mut viewer.top_view {
                        if top.is_exiting() {
                            top.orientation = Quat::from_mat4(&viewer.camera.view().inverse());
                        }
                        top.toggle(Instant::now());
                        if top.is_exiting() {
                            viewer.camera =
                                Camera::top_down(viewer.camera.position, top.saved.speed);
                        } else if viewer.captured {
                            viewer.capture(false);
                        }
                    } else {
                        let camera = viewer.camera;
                        let captured = viewer.captured;
                        if captured {
                            viewer.capture(false);
                        }
                        viewer.top_view =
                            Some(TopView::new(camera, viewer.ground_z, Instant::now()));
                    }
                } else if event.physical_key == PhysicalKey::Code(KeyCode::Tab)
                    && pressed
                    && !event.repeat
                {
                    if viewer.three_d_controls() {
                        viewer.capture(!viewer.captured);
                    }
                } else {
                    if viewer.captured {
                        viewer.keys.set(event.physical_key, pressed);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } if !viewer.captured => {
                if let Some(start) = viewer.click_start {
                    if position.x != start.x || position.y != start.y {
                        viewer.click_moved = true;
                    }
                }
                if let (Some(previous), Some(drag)) = (viewer.cursor, viewer.drag) {
                    let delta = (position.x - previous.x, position.y - previous.y);
                    match drag {
                        Drag::Orbit { pivot } => viewer.camera.orbit(pivot, delta),
                        Drag::Pan => {
                            let height = viewer.window.inner_size().height;
                            if viewer.three_d_controls() {
                                viewer.camera.pan(delta, viewer.ground_z, height);
                            } else if let Some(top) = &viewer.top_view
                                && top.transition.is_none()
                            {
                                viewer.camera.pan_top(delta, top.scale, height);
                            } else {
                                // Keep the 2D view still until its entry animation finishes.
                            }
                        }
                    }
                }
                viewer.cursor = Some(position);
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if !viewer.captured => {
                if state == ElementState::Released {
                    viewer.drag = None;
                    if viewer.click_start.take().is_some()
                        && !viewer.click_moved
                        && !viewer.renderer.ui_wants_mouse()
                    {
                        if let Some(p) = viewer.cursor {
                            viewer.renderer.pick(p.x, p.y);
                        }
                    }
                } else if !viewer.renderer.ui_wants_mouse() {
                    viewer.click_start = viewer.cursor;
                    viewer.click_moved = false;
                    viewer.zoom = None;
                    viewer.drag = Some(if !viewer.three_d_controls() || viewer.ctrl_down {
                        Drag::Pan
                    } else {
                        Drag::Orbit {
                            pivot: viewer.camera.ground_pivot(viewer.ground_z),
                        }
                    });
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
                } else if !viewer.renderer.ui_wants_mouse() {
                    if viewer.three_d_controls() {
                        let zoom = viewer
                            .zoom
                            .get_or_insert_with(|| Zoom::new(&viewer.camera, viewer.ground_z));
                        zoom.scroll(lines);
                    } else if let Some(top) = &mut viewer.top_view {
                        top.scroll(lines);
                    }
                }
            }
            WindowEvent::RedrawRequested if !viewer.occluded => {
                let now = Instant::now();
                let seconds = (now - viewer.last_frame).as_secs_f32();
                if let Some(top) = &mut viewer.top_view
                    && top.step(&mut viewer.camera, now, seconds)
                {
                    viewer.top_view = None;
                }
                if viewer.three_d_controls() {
                    if viewer.captured {
                        viewer.camera.fly(viewer.keys, seconds.min(0.05));
                    } else if let Some(zoom) = &viewer.zoom
                        && zoom.step(&mut viewer.camera, seconds)
                    {
                        viewer.zoom = None;
                    }
                    if let Some(top) = &mut viewer.top_view {
                        top.scale = (viewer.camera.position.z - viewer.ground_z)
                            .abs()
                            .max(0.00005);
                    }
                }
                viewer.last_frame = now;
                let (view, mode) = if let Some(top) = &viewer.top_view {
                    (
                        top.view(&viewer.camera),
                        ProjectionMode {
                            blend: top.blend,
                            scale: top.scale,
                        },
                    )
                } else {
                    (
                        viewer.camera.view(),
                        ProjectionMode {
                            blend: 0.0,
                            scale: 1.0,
                        },
                    )
                };
                if let Err(error) =
                    viewer
                        .renderer
                        .draw(view, viewer.camera.position, viewer.captured, mode)
                {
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
                let update = update.and_then(|scene| {
                    let ground_z = scene.grid_z as f32;
                    viewer.renderer.replace_scene(scene)?;
                    Ok(ground_z)
                });
                match update {
                    Ok(ground_z) => {
                        viewer.ground_z = ground_z;
                        viewer.zoom = None;
                        viewer.renderer.set_technology_error(None);
                    }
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
    use std::time::Duration;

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
    fn unlocked_camera_orbits_pans_and_zooms_around_grid() {
        let scene = fixture_scene();
        let mut camera = Camera::overview(&scene, PhysicalSize::new(1280, 800));
        let ground_z = scene.grid_z as f32;
        let pivot = camera.ground_pivot(ground_z);
        let distance = camera.position.distance(pivot);

        camera.orbit(pivot, (120.0, -50.0));
        assert!((camera.position.distance(pivot) - distance).abs() < 0.0001);
        assert!((camera.ground_pivot(ground_z) - pivot).length() < 0.0001);

        let before_pan = camera.position;
        camera.pan((40.0, 20.0), ground_z, 800);
        assert!((camera.position.z - before_pan.z).abs() < 0.0001);
        assert!(camera.position.distance(before_pan) > 0.0);

        let pivot = camera.ground_pivot(ground_z);
        let distance = camera.position.distance(pivot);
        let heading = camera.heading();
        let mut zoom = Zoom::new(&camera, ground_z);
        zoom.scroll(1.0);
        let mut finished = false;
        for _ in 0..60 {
            finished = zoom.step(&mut camera, 1.0 / 60.0);
            if finished {
                break;
            }
        }
        assert!(finished);
        assert!((camera.position.distance(pivot) - distance / 1.16).abs() < 0.0001);
        assert_eq!(camera.heading(), heading);
    }

    #[test]
    fn top_view_keeps_panned_position_and_zoom_in_perspective() {
        let scene = fixture_scene();
        let mut camera = Camera::overview(&scene, PhysicalSize::new(1280, 800));
        let saved = camera;
        let now = Instant::now();
        let mut top = TopView::new(camera, scene.grid_z as f32, now);
        assert!(!top.step(&mut camera, now + Duration::from_millis(500), 0.5));
        assert_eq!(top.blend, 1.0);
        assert!((top.orientation().dot(Quat::IDENTITY) - 1.0).abs() < 0.00001);

        camera.pan_top((60.0, -30.0), top.scale, 800);
        assert_eq!(camera.position.z, saved.position.z);
        let height = camera.position.z;
        let initial_scale = top.scale;
        top.scroll(1.0);
        top.step(&mut camera, now + Duration::from_secs(1), 0.5);
        assert!(top.scale < initial_scale);
        assert!(camera.position.z < height);

        let exit = now + Duration::from_secs(2);
        let panned_position = camera.position;
        let expected_z = camera.position.z;
        top.toggle(exit);
        assert!(top.step(&mut camera, exit + Duration::from_millis(500), 0.5));
        camera = Camera::top_down(camera.position, top.saved.speed);
        assert_eq!(camera.position.x, panned_position.x);
        assert_eq!(camera.position.y, panned_position.y);
        assert!((camera.position.z - expected_z).abs() < 0.0001);
        assert!(camera.position.z <= panned_position.z);
        assert_ne!(camera.position, saved.position);
        assert_eq!(camera.yaw, std::f32::consts::FRAC_PI_2);
        assert_eq!(camera.pitch, -std::f32::consts::FRAC_PI_2);
        assert_eq!(camera.heading(), Vec3::NEG_Z);
        assert!(
            (top.orientation()
                .dot(Quat::from_mat4(&camera.view().inverse()))
                .abs()
                - 1.0)
                .abs()
                < 0.00001
        );
    }

    #[test]
    fn top_view_without_zoom_keeps_camera_height_on_exit() {
        let scene = fixture_scene();
        let mut camera = Camera::overview(&scene, PhysicalSize::new(1280, 800));
        let original_height = camera.position.z;
        let now = Instant::now();
        let mut top = TopView::new(camera, scene.grid_z as f32, now);
        top.step(&mut camera, now + Duration::from_millis(500), 0.5);
        top.toggle(now + Duration::from_secs(1));
        top.step(&mut camera, now + Duration::from_millis(1500), 0.5);
        assert_eq!(camera.position.z, original_height);
    }

    #[test]
    fn exiting_2d_accepts_orbit_before_projection_finishes() {
        let scene = fixture_scene();
        let mut camera = Camera::overview(&scene, PhysicalSize::new(1280, 800));
        let now = Instant::now();
        let mut top = TopView::new(camera, scene.grid_z as f32, now);
        top.step(&mut camera, now + Duration::from_millis(500), 0.5);
        let exit = now + Duration::from_secs(1);
        top.toggle(exit);
        camera = Camera::top_down(camera.position, top.saved.speed);

        let pivot = camera.ground_pivot(scene.grid_z as f32);
        camera.orbit(pivot, (80.0, -40.0));
        let interacted_position = camera.position;
        let interacted_heading = camera.heading();
        assert_eq!(top.view(&camera), camera.view());

        assert!(!top.step(&mut camera, exit + Duration::from_millis(250), 0.25));
        assert_eq!(camera.position, interacted_position);
        assert_eq!(camera.heading(), interacted_heading);
        assert!(top.step(&mut camera, exit + Duration::from_millis(500), 0.25));
        assert_eq!(camera.position, interacted_position);
        assert_eq!(camera.heading(), interacted_heading);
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
