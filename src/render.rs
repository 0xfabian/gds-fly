use std::{
    mem::{size_of, size_of_val},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use gds_fly::{
    geometry::PhysicalScene,
    net::{HiddenNets, HighlightMesh, NetScene},
    scene::{Draw, Instance, Vertex},
};
use glam::{Mat4, Vec2, Vec3, Vec4};
use wgpu::{CurrentSurfaceTexture, util::DeviceExt};
use winit::{dpi::PhysicalSize, window::Window};

use crate::{
    batches::Batches,
    grid::Grid,
    structures::StructureSet,
    ui::{Interface, InterfaceFrame},
};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub struct Renderer {
    instance: wgpu::Instance,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    attachments: Option<SceneAttachments>,
    fps: FrameRate,
    ui: Interface,
    scene_bottom: f32,
    focus: FocusState,
    pick_result: Option<std::sync::mpsc::Receiver<Option<HighlightMesh>>>,
    pick_matrix: Option<Mat4>,
}

struct FocusState {
    value: f32,
    start: f32,
    target: f32,
    last: Instant,
}

impl Default for FocusState {
    fn default() -> Self {
        Self {
            value: 0.0,
            start: 0.0,
            target: 0.0,
            last: Instant::now(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ProjectionMode {
    pub blend: f32,
    pub scale: f32,
}

impl ProjectionMode {
    fn matrix(self, aspect: f32, far: f32) -> Mat4 {
        let focal = 31_f32.to_radians().tan().recip();
        let near = 0.00005;
        let blend = self.blend;
        let scale = self.scale;
        Mat4::from_cols(
            Vec4::new(focal / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, focal, 0.0, 0.0),
            Vec4::new(0.0, 0.0, blend * scale / (far - near), blend - 1.0),
            Vec4::new(
                0.0,
                0.0,
                (1.0 - blend) * near + blend * scale * far / (far - near),
                blend * scale,
            ),
        )
    }
}

impl Renderer {
    pub fn new(window: Arc<Window>, scene: PhysicalScene) -> Result<Self> {
        let scene_bottom = scene
            .structures
            .iter()
            .map(|s| s.bottom)
            .fold(0.0_f32, f32::min);
        let instance = vulkan_instance();
        let surface = instance
            .create_surface(window.clone())
            .context("Creating Vulkan window surface")?;
        let (adapter, device, queue) = connect(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("Vulkan adapter cannot present frames on this window")?;
        config.present_mode = wgpu::PresentMode::AutoNoVsync;
        // Vulkan Mailbox can render beyond refresh rate with this swapchain depth.
        config.desired_maximum_frame_latency = 3;
        let srgb = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(|f| f.is_srgb());
        if let Some(srgb) = srgb {
            config.format = srgb;
        }
        let target = config.format.add_srgb_suffix();
        if target != config.format {
            config.view_formats = vec![target];
        }
        let ui = Interface::new(
            window.clone(),
            &device,
            &queue,
            target,
            scene.instances.len(),
            scene.structures.len(),
        )?;
        let samples = scene_sample_count(&adapter, &device, target);
        let gpu = Gpu::new(device, queue, target, samples, scene)?;
        let mut renderer = Self {
            instance,
            window,
            surface,
            config,
            gpu,
            attachments: None,
            fps: FrameRate::default(),
            ui,
            scene_bottom,
            focus: FocusState::default(),
            pick_result: None,
            pick_matrix: None,
        };
        renderer.resize(size);
        Ok(renderer)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            self.attachments = None;
            self.reset_fps();
            return;
        }
        let max = self.gpu.device.limits().max_texture_dimension_2d;
        self.config.width = size.width.min(max);
        self.config.height = size.height.min(max);
        self.surface.configure(&self.gpu.device, &self.config);
        self.attachments = Some(self.gpu.attachments(wgpu::Extent3d {
            width: self.config.width,
            height: self.config.height,
            depth_or_array_layers: 1,
        }));
    }

    pub fn has_surface_size(&self) -> bool {
        self.attachments.is_some()
    }

    pub fn reset_fps(&mut self) {
        self.fps = FrameRate::default();
    }

    pub fn set_technology_error(&mut self, error: Option<String>) {
        self.ui.set_error(error);
    }

    pub fn replace_scene(&mut self, mut scene: PhysicalScene) -> Result<()> {
        let scene_bottom = scene
            .structures
            .iter()
            .map(|s| s.bottom)
            .fold(0.0_f32, f32::min);
        let visible: std::collections::HashMap<_, _> = self
            .gpu
            .structures
            .styles
            .iter()
            .map(|style| (style.id.as_str(), style.visible))
            .collect();
        for style in &mut scene.structures {
            if let Some(&state) = visible.get(style.id.as_str()) {
                style.visible = state;
            }
        }
        let placements = scene.instances.len();
        let mut gpu = Gpu::new(
            self.gpu.device.clone(),
            self.gpu.queue.clone(),
            self.gpu.target,
            self.gpu.samples,
            scene,
        )?;
        gpu.structures.explode = self.gpu.structures.explode;
        gpu.structures.dirty = true;
        self.gpu = gpu;
        self.scene_bottom = scene_bottom;
        self.focus = FocusState::default();
        self.pick_result = None;
        self.pick_matrix = None;
        self.ui.set_placements(placements);
        self.ui.set_error(None);
        Ok(())
    }

    pub fn ui_event(&mut self, event: &winit::event::WindowEvent) -> Result<()> {
        self.ui.event(&self.window, event)
    }

    pub fn ui_wants_mouse(&self) -> bool {
        self.ui.wants_mouse()
    }

    pub fn pick(&mut self, x: f64, y: f64) {
        let Some(matrix) = self.pick_matrix else { return; };
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 { return; }
        let x = (2.0*x/size.width as f64-1.0) as f32;
        let y = (1.0-2.0*y/size.height as f64) as f32;
        let inverse = matrix.inverse();
        let unproject = |z| { let p = inverse * Vec4::new(x,y,z,1.0); p.truncate()/p.w };
        let near = unproject(1.0);
        let direction = (unproject(0.0001)-near).normalize_or_zero();
        if !near.is_finite() || !direction.is_finite() || direction.length_squared()==0.0 { return; }
        let bottoms = self.gpu.structures.display_bottoms();
        let styles: Vec<_> = self.gpu.structures.styles.iter().enumerate().map(|(i,s)| (bottoms[i],s.top-s.bottom,s.visible && s.opacity>0.0)).collect();
        let net = self.gpu.net.clone();
        let hidden = self.gpu.hidden.clone();
        let (tx,rx) = std::sync::mpsc::channel();
        self.pick_result = Some(rx);
        std::thread::spawn(move || { let _ = tx.send(net.select_excluding(near, near+direction*100000.0, &styles, &hidden)); });
    }

    pub fn set_focus(&mut self, mesh: Option<HighlightMesh>) -> Result<()> {
        self.pick_result = None;
        self.advance_focus(Instant::now());
        self.focus.start = self.focus.value;
        self.focus.target = if mesh.is_some() { 1.0 } else { 0.0 };
        self.gpu.set_highlight(mesh);
        self.focus.last = Instant::now();
        Ok(())
    }

    pub fn hide_selected_net(&mut self) -> Result<()> {
        if self.focus.target == 0.0 { return Ok(()); }
        // The target identifies the current selection even during a crossfade.
        let Some(index) = self.gpu.highlights.iter().position(|h| h.target == 1.0) else {
            return Ok(());
        };
        let highlight = self.gpu.highlights.swap_remove(index);
        self.gpu.hide_net(&highlight.mesh);
        // No stale outgoing highlight may redraw geometry that was just hidden.
        self.gpu.highlights.clear();
        self.set_focus(None)
    }

    pub fn restore_hidden_nets(&mut self) -> Result<()> {
        self.gpu.restore_hidden_nets();
        self.set_focus(None)
    }

    fn advance_focus(&mut self, now: Instant) {
        let t = ((now - self.focus.last).as_secs_f32() / 0.1).clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t);
        self.focus.value = self.focus.start + (self.focus.target - self.focus.start) * t;
        self.gpu.set_focus_fade(self.focus.value);
        self.gpu.advance_highlights(t);
        if t == 1.0 && self.focus.target == 0.0 {
            self.gpu.highlights.clear();
        }
    }

    pub fn draw(
        &mut self,
        view: Mat4,
        eye: Vec3,
        captured: bool,
        mode: ProjectionMode,
    ) -> Result<()> {
        if let Some(result) = self.pick_result.as_ref().and_then(|r| r.try_recv().ok()) {
            self.pick_result = None;
            // A missed pick must not clear the current selection.
            if let Some(mesh) = result {
                self.set_focus(Some(mesh))?;
            }
        }
        self.advance_focus(Instant::now());
        let Some(attachments) = self.attachments.as_ref() else {
            return Ok(());
        };
        let (frame, suboptimal) = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) => (frame, false),
            CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            CurrentSurfaceTexture::Occluded => {
                self.reset_fps();
                return Ok(());
            }
            CurrentSurfaceTexture::Timeout => return Ok(()),
            CurrentSurfaceTexture::Outdated => {
                self.resize(self.window.inner_size());
                self.window.request_redraw();
                return Ok(());
            }
            CurrentSurfaceTexture::Lost => {
                self.surface = self
                    .instance
                    .create_surface(self.window.clone())
                    .context("Recreating Vulkan surface")?;
                self.resize(self.window.inner_size());
                self.window.request_redraw();
                return Ok(());
            }
            CurrentSurfaceTexture::Validation => bail!("Vulkan surface validation failed"),
        };
        let target = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.gpu.target),
            ..Default::default()
        });
        let mut commands = self.gpu.device.create_command_encoder(&Default::default());
        let aspect = self.config.width as f32 / self.config.height as f32;
        let far = (eye.z - self.scene_bottom).max(0.0) + mode.scale * 4.0 + 10.0;
        let projection = mode.matrix(aspect, far);
        self.pick_matrix = Some(projection * view);
        self.gpu.update_structures();
        self.gpu.grid.update(
            &self.gpu.queue,
            eye,
            projection,
            view,
            [self.config.width, self.config.height],
            mode,
        );
        self.gpu.encode(
            &mut commands,
            &target,
            attachments,
            projection * view,
            eye.z,
        );
        self.ui.draw(
            &mut commands,
            &mut self.gpu.structures,
            InterfaceFrame {
                window: &self.window,
                texture: &frame.texture,
                target: &target,
                captured,
                fps: self.fps.value,
                grid: &self.gpu.grid.label(),
                illustrative: self.gpu.illustrative,
            },
        )?;
        self.gpu.queue.submit([commands.finish()]);
        // Wayland frame callbacks would pace redraws to the compositor.
        self.gpu.queue.present(frame);
        self.fps.presented(Instant::now());
        if suboptimal {
            self.resize(self.window.inner_size());
            self.window.request_redraw();
        }
        Ok(())
    }
}

#[derive(Default)]
struct FrameRate {
    since: Option<Instant>,
    frames: u32,
    value: Option<u32>,
}

impl FrameRate {
    fn presented(&mut self, now: Instant) {
        let Some(since) = self.since else {
            self.since = Some(now);
            return;
        };
        self.frames += 1;
        let seconds = (now - since).as_secs_f64();
        if seconds >= 0.5 {
            self.value = Some((f64::from(self.frames) / seconds).round() as u32);
            self.since = Some(now);
            self.frames = 0;
        }
    }
}

fn vulkan_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn connect(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: surface,
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("No compatible Vulkan adapter")?;
        let limits = wgpu::Limits {
            max_buffer_size: adapter.limits().max_buffer_size,
            ..wgpu::Limits::default().using_resolution(adapter.limits())
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: limits,
                required_features: adapter.features()
                    & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
                ..Default::default()
            })
            .await
            .context("Creating Vulkan device")?;
        Ok((adapter, device, queue))
    })
}

fn scene_sample_count(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> u32 {
    let flags = |format: wgpu::TextureFormat| {
        let available = adapter.get_texture_format_features(format).flags;
        if device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            available
        } else {
            available & format.guaranteed_format_features(device.features()).flags
        }
    };
    let color = flags(format);
    let depth = flags(DEPTH_FORMAT);
    if color.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
        for count in [4, 2] {
            if color.sample_count_supported(count) && depth.sample_count_supported(count) {
                return count;
            }
        }
    }
    1
}

struct SceneAttachments {
    depth: wgpu::TextureView,
    color: Option<wgpu::TextureView>,
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: wgpu::TextureFormat,
    samples: u32,
    pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    reflected_pipeline: wgpu::RenderPipeline,
    reflected_translucent_pipeline: wgpu::RenderPipeline,
    highlight_pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    highlight_layout: wgpu::BindGroupLayout,
    reflected_highlight_pipeline: wgpu::RenderPipeline,
    highlights: Vec<NetHighlight>,
    net: Arc<NetScene>,
    hidden: Arc<HiddenNets>,
    original_draws: Option<Vec<Draw>>,
    focus_fade: f32,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    instances: wgpu::Buffer,
    culled_instances: wgpu::Buffer,
    source_instances: Vec<Instance>,
    visible_instances: Vec<Instance>,
    use_culled: bool,
    world_bounds: (Vec2, Vec2),
    draws: Vec<Draw>,
    culled_draws: Vec<Draw>,
    batches: Batches,
    last_cull_matrix: Option<Mat4>,
    grid: Grid,
    structures: StructureSet,
    structure_buffer: wgpu::Buffer,
    illustrative: bool,
}

struct NetHighlight {
    mesh: HighlightMesh,
    styles: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    start: f32,
    weight: f32,
    target: f32,
}

struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    fn new(matrix: Mat4) -> Self {
        let columns = matrix.to_cols_array_2d();
        let row = |i| Vec4::new(columns[0][i], columns[1][i], columns[2][i], columns[3][i]);
        let (x, y, z, w) = (row(0), row(1), row(2), row(3));
        Self {
            planes: [w + x, w - x, w + y, w - y, z, w - z],
        }
    }

    fn outside(&self, center: Vec3, extent: Vec3) -> bool {
        self.planes.iter().any(|plane| {
            plane.truncate().dot(center) + plane.w < -plane.truncate().abs().dot(extent) - 0.001
        })
    }

    fn contains(&self, center: Vec3, extent: Vec3) -> bool {
        self.planes.iter().all(|plane| {
            plane.truncate().dot(center) + plane.w >= plane.truncate().abs().dot(extent) + 0.001
        })
    }
}

fn instance_bounds(instance: &Instance, bottom: f32, top: f32) -> (Vec3, Vec3) {
    let [a, b, c, d] = instance.basis;
    let [x0, y0, x1, y1] = instance.bounds;
    let local_center = Vec2::new((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    let local_extent = Vec2::new((x1 - x0) * 0.5, (y1 - y0) * 0.5);
    let center = Vec3::new(
        a * local_center.x + c * local_center.y + instance.offset[0],
        b * local_center.x + d * local_center.y + instance.offset[1],
        (bottom + top) * 0.5,
    );
    let extent = Vec3::new(
        a.abs() * local_extent.x + c.abs() * local_extent.y,
        b.abs() * local_extent.x + d.abs() * local_extent.y,
        (top - bottom) * 0.5,
    );
    (center, extent)
}

impl Gpu {
    fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target: wgpu::TextureFormat,
        samples: u32,
        mut scene: PhysicalScene,
    ) -> Result<Self> {
        let net = Arc::new(NetScene::new(&scene));
        let mut structures = StructureSet::from_scene(&mut scene);
        for bytes in [
            size_of_val(scene.vertices.as_slice()),
            size_of_val(scene.indices.as_slice()),
            size_of_val(scene.instances.as_slice()),
        ] {
            ensure!(
                bytes as u64 <= device.limits().max_buffer_size,
                "Layout exceeds the Vulkan GPU buffer limit"
            );
        }
        let shader = device.create_shader_module(wgpu::include_wgsl!("chip.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Chip uniforms"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Chip pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |transparent: bool, reflected: bool, highlight: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Chip geometry"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Uint32],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Instance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x2, 5 => Float32x4],
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), front_face: if reflected { wgpu::FrontFace::Cw } else { wgpu::FrontFace::Ccw }, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(!transparent),
                depth_compare: Some(if highlight { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Greater }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: (transparent || highlight).then_some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
        };
        let translucent_pipeline = pipeline(true, false, false);
        let reflected_translucent_pipeline = pipeline(true, true, false);
        let reflected_pipeline = pipeline(false, true, false);
        let highlight_pipeline = pipeline(false, false, true);
        let reflected_highlight_pipeline = pipeline(false, true, true);
        let pipeline = pipeline(false, false, false);
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera matrix"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let entries = structures.upload_data();
        ensure!(!entries.is_empty(), "Scene has no renderable structures");
        ensure!(
            size_of_val(entries.as_slice()) as u64
                <= device.limits().max_storage_buffer_binding_size,
            "Layout exceeds the Vulkan layer buffer limit"
        );
        let structure_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Structure styles"),
            contents: bytemuck::cast_slice(&entries),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        structures.dirty = false;
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera and layer styles"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: structure_buffer.as_entire_binding(),
                },
            ],
        });
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cell meshes"),
            contents: bytemuck::cast_slice(&scene.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Mesh triangle indices"),
            contents: bytemuck::cast_slice(&scene.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let instances = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cell placements"),
            contents: bytemuck::cast_slice(&scene.instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let maximum_visible: usize = scene
            .draws
            .iter()
            .map(|draw| (draw.instances.end - draw.instances.start) as usize)
            .sum();
        ensure!(
            maximum_visible <= u32::MAX as usize,
            "Too many visible cell placements"
        );
        ensure!(
            maximum_visible * size_of::<Instance>() <= device.limits().max_buffer_size as usize,
            "Visible placements exceed the Vulkan GPU buffer limit"
        );
        let culled_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Visible cell placements"),
            size: (maximum_visible * size_of::<Instance>()).max(4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grid = Grid::new(
            &device,
            target,
            DEPTH_FORMAT,
            samples,
            scene.bounds_microns.max_element(),
            scene.grid_z,
        );
        Ok(Self {
            device,
            queue,
            target,
            samples,
            pipeline,
            translucent_pipeline,
            reflected_pipeline,
            reflected_translucent_pipeline,
            highlight_pipeline,
            camera,
            bindings,
            highlight_layout: layout,
            reflected_highlight_pipeline,
            net,
            hidden: Arc::new(HiddenNets::default()),
            original_draws: None,
            highlights: Vec::new(),
            focus_fade: 0.0,
            vertices,
            indices,
            instances,
            culled_instances,
            source_instances: scene.instances,
            visible_instances: Vec::with_capacity(maximum_visible),
            use_culled: false,
            world_bounds: (
                scene.world_bounds.0.as_vec2(),
                scene.world_bounds.1.as_vec2(),
            ),
            batches: Batches::from_draws(&scene.draws, &structures),
            culled_draws: scene.draws.clone(),
            draws: scene.draws,
            last_cull_matrix: None,
            grid,
            structures,
            structure_buffer,
            illustrative: scene.illustrative,
        })
    }

    fn hide_net(&mut self, mesh: &HighlightMesh) {
        Arc::make_mut(&mut self.hidden).hide(mesh);
        if self.original_draws.is_none() {
            self.original_draws = Some(std::mem::take(&mut self.draws));
        }
        self.draws = self.hidden.filter_draws(self.original_draws.as_ref().unwrap());
        self.rebuild_visible_draws();
    }

    fn restore_hidden_nets(&mut self) {
        if let Some(draws) = self.original_draws.take() {
            self.hidden = Arc::new(HiddenNets::default());
            self.draws = draws;
            self.rebuild_visible_draws();
        }
    }

    fn rebuild_visible_draws(&mut self) {
        self.culled_draws = self.draws.clone();
        self.use_culled = false;
        self.last_cull_matrix = None;
        self.batches = Batches::from_draws_focused(
            &self.draws, &self.structures, self.focus_fade > 0.0,
        );
    }

    fn update_structures(&mut self) {
        if self.structures.dirty {
            self.upload_highlights();
            let faded = self.structures.upload_data_faded(self.focus_fade);
            self.queue
                .write_buffer(&self.structure_buffer, 0, bytemuck::cast_slice(&faded));
            let draws = if self.use_culled { &self.culled_draws } else { &self.draws };
            self.batches = Batches::from_draws_focused(draws, &self.structures, self.focus_fade > 0.0);
            self.last_cull_matrix = None;
            self.structures.dirty = false;
        }
    }

    fn set_focus_fade(&mut self, fade: f32) {
        if self.focus_fade == fade {
            return;
        }
        let changed_pass = (self.focus_fade > 0.0) != (fade > 0.0);
        self.focus_fade = fade;
        if changed_pass {
            let draws = if self.use_culled { &self.culled_draws } else { &self.draws };
            self.batches = Batches::from_draws_focused(draws, &self.structures, fade > 0.0);
        }
        let entries = self.structures.upload_data_faded(fade);
        self.queue
            .write_buffer(&self.structure_buffer, 0, bytemuck::cast_slice(&entries));
    }

    fn set_highlight(&mut self, mesh: Option<HighlightMesh>) {
        for highlight in &mut self.highlights {
            highlight.start = highlight.weight;
            highlight.target = if mesh.is_none() { highlight.weight } else { 0.0 };
        }
        if let Some(mesh) = mesh {
            if let Some(existing) = self.highlights.iter_mut().find(|h| h.mesh == mesh) {
                existing.target = 1.0;
                return;
            }
            let entries = self.structures.upload_data_faded(self.focus_fade);
            let styles = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Net transition styles"),
                contents: bytemuck::cast_slice(&entries),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Net transition bindings"),
                layout: &self.highlight_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.camera.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: styles.as_entire_binding() },
                ],
            });
            self.highlights.push(NetHighlight { mesh, styles, bindings, start: if self.focus_fade == 0.0 { 1.0 } else { 0.0 }, weight: if self.focus_fade == 0.0 { 1.0 } else { 0.0 }, target: 1.0 });
        }
    }

    fn advance_highlights(&mut self, t: f32) {
        for highlight in &mut self.highlights {
            highlight.weight = highlight.start + (highlight.target - highlight.start) * t;
        }
        self.highlights.retain(|h| h.weight > 0.0 || h.target > 0.0);
        self.upload_highlights();
    }

    fn upload_highlights(&self) {
        for highlight in &self.highlights {
            let fade = self.focus_fade * (1.0 - highlight.weight);
            let entries = self.structures.upload_data_faded(fade);
            self.queue.write_buffer(&highlight.styles, 0, bytemuck::cast_slice(&entries));
        }
    }

    fn cull_instances(&mut self, view_projection: Mat4) {
        if self.last_cull_matrix == Some(view_projection) {
            return;
        }
        self.last_cull_matrix = Some(view_projection);
        let frustum = Frustum::new(view_projection);
        let bottoms = self.structures.display_bottoms();
        let lowest = bottoms.iter().copied().fold(f32::INFINITY, f32::min);
        let highest = self
            .structures
            .styles
            .iter()
            .enumerate()
            .map(|(i, style)| bottoms[i] + style.top - style.bottom)
            .fold(f32::NEG_INFINITY, f32::max);
        let (xy_low, xy_high) = self.world_bounds;
        let scene_center = Vec3::new(
            (xy_low.x + xy_high.x) * 0.5,
            (xy_low.y + xy_high.y) * 0.5,
            (lowest + highest) * 0.5,
        );
        let scene_extent = Vec3::new(
            (xy_high.x - xy_low.x) * 0.5,
            (xy_high.y - xy_low.y) * 0.5,
            (highest - lowest) * 0.5,
        );
        if frustum.contains(scene_center, scene_extent) {
            self.restore_full_instances();
            return;
        }

        self.visible_instances.clear();
        let mut removed = false;
        for (draw, target) in self.draws.iter().zip(&mut self.culled_draws) {
            let mut bottom = f32::INFINITY;
            let mut top = f32::NEG_INFINITY;
            for part in &draw.layers {
                let style = &self.structures.styles[part.layer];
                if style.visible && style.opacity > 0.0 {
                    bottom = bottom.min(bottoms[part.layer]);
                    top = top.max(bottoms[part.layer] + style.top - style.bottom);
                }
            }
            if !bottom.is_finite() {
                removed = true;
                target.instances = 0..0;
                continue;
            }
            let first = self.visible_instances.len() as u32;
            for instance in
                &self.source_instances[draw.instances.start as usize..draw.instances.end as usize]
            {
                let (center, extent) = instance_bounds(instance, bottom, top);
                if !frustum.outside(center, extent) {
                    self.visible_instances.push(*instance);
                } else {
                    removed = true;
                }
            }
            let end = self.visible_instances.len() as u32;
            target.instances = first..end;
        }
        if !removed {
            self.restore_full_instances();
            return;
        }
        if !self.visible_instances.is_empty() {
            self.queue.write_buffer(
                &self.culled_instances,
                0,
                bytemuck::cast_slice(&self.visible_instances),
            );
        }
        self.batches = Batches::from_draws_focused(&self.culled_draws, &self.structures, self.focus_fade > 0.0);
        self.use_culled = true;
    }

    fn restore_full_instances(&mut self) {
        if self.use_culled {
            self.batches = Batches::from_draws_focused(&self.draws, &self.structures, self.focus_fade > 0.0);
            self.use_culled = false;
        }
    }

    fn attachments(&self, size: wgpu::Extent3d) -> SceneAttachments {
        let attachment = |label, format| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: self.samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        SceneAttachments {
            depth: attachment("Scene depth", DEPTH_FORMAT),
            color: (self.samples > 1).then(|| attachment("Multisampled scene color", self.target)),
        }
    }

    fn encode(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        attachments: &SceneAttachments,
        view_projection: Mat4,
        camera_z: f32,
    ) {
        self.cull_instances(view_projection);
        self.queue.write_buffer(
            &self.camera,
            0,
            bytemuck::cast_slice(&view_projection.to_cols_array()),
        );
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Chip"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: attachments.color.as_ref().unwrap_or(target),
                resolve_target: attachments.color.as_ref().map(|_| target),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0015,
                        g: 0.0024,
                        b: 0.0040,
                        a: 1.0,
                    }),
                    store: if attachments.color.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &attachments.depth,
                stencil_ops: None,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(
            1,
            if self.use_culled {
                self.culled_instances.slice(..)
            } else {
                self.instances.slice(..)
            },
        );
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        let mut reflected = false;
        for batch in &self.batches.opaque {
            if reflected != batch.reflected {
                reflected = batch.reflected;
                pass.set_pipeline(if reflected {
                    &self.reflected_pipeline
                } else {
                    &self.pipeline
                });
            }
            pass.draw_indexed(batch.indices.clone(), 0, batch.instances.clone());
        }
        for highlight in &self.highlights {
            if self.focus_fade <= 0.0 || highlight.weight <= 0.0 { continue; }
            pass.set_bind_group(0, &highlight.bindings, &[]);
            pass.set_vertex_buffer(1, self.instances.slice(..));
            for part in &highlight.mesh.parts {
                let style = &self.structures.styles[part.layer];
                if !style.visible || style.opacity <= 0.0 { continue; }
                pass.set_pipeline(if part.reflected { &self.reflected_highlight_pipeline } else { &self.highlight_pipeline });
                pass.draw_indexed(part.indices.clone(), 0, part.instance..part.instance+1);
            }
            pass.set_vertex_buffer(1, if self.use_culled { self.culled_instances.slice(..) } else { self.instances.slice(..) });
        }
        self.grid.draw(&mut pass);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        if !self.batches.translucent.is_empty() {
            pass.set_pipeline(&self.translucent_pipeline);
            let mut reflected = false;
            let mut sorted: Vec<_> = self.batches.translucent.iter().collect();
            let distance = |layer: &&crate::batches::TranslucentStructure| {
                if camera_z > layer.top {
                    camera_z - layer.top
                } else if camera_z < layer.bottom {
                    layer.bottom - camera_z
                } else {
                    0.0
                }
            };
            sorted.sort_unstable_by(|a, b| distance(b).total_cmp(&distance(a)));
            for layer in sorted {
                for batch in &layer.batches {
                    if reflected != batch.reflected {
                        reflected = batch.reflected;
                        pass.set_pipeline(if reflected {
                            &self.reflected_translucent_pipeline
                        } else {
                            &self.translucent_pipeline
                        });
                    }
                    pass.draw_indexed(batch.indices.clone(), 0, batch.instances.clone());
                }
            }
        }

    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gds_fly::{scene::Scene, technology::Technology};

    #[test]
    fn projection_blends_to_axis_aligned_orthographic_view() {
        let perspective = ProjectionMode {
            blend: 0.0,
            scale: 12.0,
        }
        .matrix(1.5, 100.0);
        let expected = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            62_f32.to_radians(),
            1.5,
            0.00005,
        );
        assert!(
            (perspective - expected)
                .to_cols_array()
                .iter()
                .all(|v| v.abs() < 0.00001)
        );

        let ortho = ProjectionMode {
            blend: 1.0,
            scale: 12.0,
        }
        .matrix(1.5, 100.0);
        let near = ortho * Vec3::new(1.0, 2.0, -3.0).extend(1.0);
        let far = ortho * Vec3::new(1.0, 2.0, -30.0).extend(1.0);
        assert!((near.x / near.w - far.x / far.w).abs() < 0.00001);
        assert!((near.y / near.w - far.y / far.w).abs() < 0.00001);
        assert!(near.z / near.w > far.z / far.w);

        // When the camera is one orthographic scale above the grid, a point
        // on that grid keeps its screen position as perspective is introduced.
        let grid_point = Vec3::new(1.0, 2.0, -12.0).extend(1.0);
        let ortho_point = ortho * grid_point;
        for blend in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let clip = ProjectionMode { blend, scale: 12.0 }.matrix(1.5, 100.0) * grid_point;
            assert!((clip.x / clip.w - ortho_point.x / ortho_point.w).abs() < 0.00001);
            assert!((clip.y / clip.w - ortho_point.y / ortho_point.w).abs() < 0.00001);
        }
    }
    #[test]
    fn frustum_test_handles_transformed_instance_bounds() {
        let frustum = Frustum::new(Mat4::IDENTITY);
        assert!(frustum.contains(Vec3::new(0.0, 0.0, 0.5), Vec3::splat(0.2)));
        let instance = Instance {
            basis: [-1.0, 0.0, 0.0, 1.0],
            offset: [0.0, 0.0],
            bounds: [0.0, 0.0, 1.0, 1.0],
        };
        let (center, extent) = instance_bounds(&instance, 0.2, 0.8);
        assert!(!frustum.outside(center, extent));
        let shifted = Instance {
            offset: [3.0, 0.0],
            ..instance
        };
        let (center, extent) = instance_bounds(&shifted, 0.2, 0.8);
        assert!(frustum.outside(center, extent));

        let projection =
            glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.00005);
        let view =
            glam::camera::rh::view::look_to_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z, Vec3::Y);
        let frustum = Frustum::new(projection * view);
        assert!(!frustum.outside(Vec3::ZERO, Vec3::splat(0.1)));
        assert!(frustum.outside(Vec3::new(100.0, 0.0, 0.0), Vec3::splat(0.1)));
        assert!(frustum.outside(Vec3::new(0.0, 0.0, 4.0), Vec3::splat(0.1)));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn renders_chip_and_grid_to_a_vulkan_texture() -> Result<()> {
        let instance = vulkan_instance();
        let (adapter, device, queue) = connect(&instance, None)?;
        assert_eq!(adapter.get_info().backend, wgpu::Backend::Vulkan);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = wgpu::Extent3d {
            width: 768,
            height: 480,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(size.width * size.height * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let scene = Scene {
            vertices: [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
                .into_iter()
                .map(|position| Vertex {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    layer: 0,
                })
                .collect(),
            indices: vec![0, 1, 2],
            instances: vec![Instance {
                basis: [1.0, 0.0, 0.0, 1.0],
                offset: [0.0, 0.0],
                bounds: [-1.0, -1.0, 1.0, 1.0],
            }],
            draws: vec![Draw {
                layers: vec![gds_fly::scene::LayerDraw {
                    layer: 0,
                    indices: 0..3,
                }],
                instances: 0..1,
                reflected: false,
            }],
            shapes: vec![],
            layers: vec![gds_fly::gds::Layer {
                number: 10,
                datatype: 0,
            }],
            top: String::new(),
            bounds_microns: glam::DVec2::splat(100.0),
        };
        let samples = scene_sample_count(&adapter, &device, format);
        let tech = Technology::synthetic(&scene.layers, scene.bounds_microns.max_element())?;
        let physical = PhysicalScene::build(&scene, &tech, true)?;
        let mut gpu = Gpu::new(device, queue, format, samples, physical)?;
        gpu.structures.styles[0].color = [0.9, 0.2, 0.1];
        gpu.structures.styles[0].opacity = 0.5;
        gpu.structures.dirty = true;
        gpu.update_structures();
        let attachments = gpu.attachments(size);
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            1.0,
            size.width as f32 / size.height as f32,
            0.00005,
        );
        let render = |gpu: &mut Gpu, eye: Vec3| -> Result<Vec<u8>> {
            let view_matrix = glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Z, Vec3::Y);
            let mut commands = gpu.device.create_command_encoder(&Default::default());
            gpu.grid.update(
                &gpu.queue,
                eye,
                projection,
                view_matrix,
                [size.width, size.height],
                ProjectionMode {
                    blend: 0.0,
                    scale: 1.0,
                },
            );
            gpu.encode(
                &mut commands,
                &view,
                &attachments,
                projection * view_matrix,
                eye.z,
            );
            commands.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size.width * 4),
                        rows_per_image: Some(size.height),
                    },
                },
                size,
            );
            let submission = gpu.queue.submit([commands.finish()]);
            let slice = readback.slice(..);
            let (send, receive) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
            gpu.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(10)),
            })?;
            receive.recv_timeout(std::time::Duration::from_secs(1))??;
            let pixels = slice.get_mapped_range()?.to_vec();
            readback.unmap();
            Ok(pixels)
        };
        let pixel = |x, y| ((y * size.width + x) * 4) as usize;
        let pixels = render(&mut gpu, Vec3::new(0.0, 0.0, 3.0))?;
        let center = pixel(size.width / 2, size.height / 2);
        assert!((120..185).contains(&pixels[center]) && pixels[center] > pixels[center + 1] * 2);
        let grid_row = size.height / 2;
        let contrast = |pixels: &[u8], x| {
            let sample = |row| pixels[pixel(x, row) + 2];
            let line = sample(grid_row).max(sample(grid_row - 1));
            let gaps = sample(grid_row - 2).max(sample(grid_row + 1));
            i16::from(line) - i16::from(gaps)
        };
        assert!(contrast(&pixels, 227) > 9);
        let far_eye = Vec3::new(12_000.0, 0.0, -0.1498);
        let near_pixels = render(&mut gpu, far_eye)?;
        assert!(contrast(&near_pixels, 227) > 9);
        let subpixel_offset = 0.0002 * 1.0_f32.sin() / size.height as f32;
        let shifted_pixels = render(&mut gpu, far_eye + Vec3::Y * subpixel_offset)?;
        assert!(contrast(&shifted_pixels, 227) > 9);

        // A shared line stays steady. An inserted midline appears only during
        // the final half of the band, then becomes part of the full grid.
        let mut coarse = Vec::new();
        let mut detail = Vec::new();
        let span = (crate::grid::COARSEST_HEIGHT - crate::grid::FINEST_HEIGHT) as f32;
        for progress in [2.25_f32, 2.49, 2.75, 3.01] {
            let fine_pitch = 1.25_f32;
            let height =
                crate::grid::COARSEST_HEIGHT as f32 - span * progress / crate::grid::MAX_LOD as f32;
            let world_per_pixel = 2.0 * height / (projection.y_axis.y * size.height as f32);
            let image = render(&mut gpu, Vec3::new(12_000.0, 0.0, height - 0.15))?;
            let level_row = (grid_row as f32 + fine_pitch / world_per_pixel).floor() as u32;
            let line_brightness = |row: u32| {
                let mut values: Vec<_> = (250..500)
                    .map(|x| {
                        (row - 1..=row + 1)
                            .map(|y| image[pixel(x, y) + 2])
                            .max()
                            .unwrap()
                    })
                    .collect();
                values.sort_unstable();
                values[values.len() / 2]
            };
            coarse.push(line_brightness(grid_row));
            detail.push(line_brightness(level_row));
        }
        assert!(
            detail[0] == detail[1] && detail[1] < detail[2] && detail[2] < detail[3],
            "{detail:?}"
        );
        assert!(
            coarse.iter().max().unwrap() - coarse.iter().min().unwrap() <= 2,
            "{coarse:?}"
        );
        let height = 310.0;
        let fogged = render(&mut gpu, Vec3::new(12_000.0, 0.0, height - 0.15))?;
        let pixels_per_unit = projection.y_axis.y * size.height as f32 * 0.5 / height;
        let offset = (120.0 * pixels_per_unit).round() as u32;
        let away_from_vertical_line = (3.0 * pixels_per_unit).round() as u32;
        let x = size.width / 2;
        let strength = |x, y| {
            (y - 1..=y + 1)
                .map(|row| fogged[pixel(x, row) + 2])
                .max()
                .unwrap()
        };
        let inside = strength(x + away_from_vertical_line, grid_row + offset);
        let outside = strength(x + offset, grid_row + offset);
        assert!(inside > outside + 5, "inside={inside}, outside={outside}");

        // A fully opaque synthetic substrate must depth-occlude a buried shape.
        let process = Technology::from_toml(
            r#"
name = "Render test"
[[masks]]
id = "buried_mask"
gds = [10, 0]
[[materials]]
id = "red"
color = [1.0, 0.0, 0.0]
opacity = 1.0
[[materials]]
id = "silicon"
color = [0.1, 0.1, 0.1]
opacity = 0.25
[[structures]]
id = "buried"
name = "Buried"
material = "red"
footprint = { op = "mask", mask = "buried_mask" }
height = { kind = "fixed", bottom_um = 0.0, top_um = 0.5 }
[[structures]]
id = "substrate"
name = "Silicon"
material = "silicon"
footprint = { op = "blanket", margin_fraction = 0.0 }
height = { kind = "fixed", bottom_um = -1.0, top_um = 1.0 }
"#,
        )?;
        let scene = Scene {
            vertices: [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
                .into_iter()
                .map(|position| Vertex {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    layer: 0,
                })
                .collect(),
            indices: vec![0, 1, 2],
            instances: vec![Instance {
                basis: [1.0, 0.0, 0.0, 1.0],
                offset: [0.0, 0.0],
                bounds: [-1.0, -1.0, 1.0, 1.0],
            }],
            draws: vec![Draw {
                layers: vec![gds_fly::scene::LayerDraw {
                    layer: 0,
                    indices: 0..3,
                }],
                instances: 0..1,
                reflected: false,
            }],
            shapes: vec![],
            layers: vec![gds_fly::gds::Layer {
                number: 10,
                datatype: 0,
            }],
            top: String::new(),
            bounds_microns: glam::DVec2::splat(100.0),
        };
        let physical = PhysicalScene::build(&scene, &process, false)?;
        let mut gpu = Gpu::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            format,
            samples,
            physical,
        )?;
        let eye = Vec3::new(0.0, 0.0, 3.0);
        let transparent = render(&mut gpu, eye)?;
        gpu.structures.styles[1].opacity = 1.0;
        gpu.structures.dirty = true;
        gpu.update_structures();
        let opaque = render(&mut gpu, eye)?;
        assert!(
            transparent[center] > opaque[center] + 30,
            "buried red channel: transparent={}, opaque={}",
            transparent[center],
            opaque[center]
        );
        Ok(())
    }
}
