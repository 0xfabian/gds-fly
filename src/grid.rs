use bytemuck::{Pod, Zeroable};
use gds_fly::scene::WORLD_SPAN;
use glam::{Mat4, Vec3, Vec4};
use wgpu::{Device, RenderPass, TextureFormat};

use crate::render::ProjectionMode;

const FOG_DISTANCE: f32 = WORLD_SPAN as f32 * 1.55;
pub(crate) const FINEST_HEIGHT: f64 = 1.5;
pub(crate) const COARSEST_HEIGHT: f64 = 68.0;
pub(crate) const MAX_LOD: u32 = 5;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GridUniform {
    view_projection: [[f32; 4]; 4],
    camera_to_world: [[f32; 4]; 4],
    viewport: [f32; 4],
    floor: [f32; 4],
    cell: [f32; 4],
}

pub struct Grid {
    pipeline: wgpu::RenderPipeline,
    bindings: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    microns_per_unit: f64,
    base_pitch: f64,
    floor_z: f64,
    lod: GridLod,
    visible: bool,
}

impl Grid {
    pub fn new(
        device: &Device,
        target: TextureFormat,
        depth: TextureFormat,
        samples: u32,
        span_microns: f64,
        floor_z: f64,
    ) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Grid uniforms"),
            size: size_of::<GridUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("grid.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Layout floor grid"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Grid bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            bindings,
            uniform,
            microns_per_unit: span_microns / WORLD_SPAN,
            base_pitch: grid_spacing(span_microns) / (span_microns / WORLD_SPAN),
            floor_z,
            lod: GridLod::default(),
            visible: false,
        }
    }

    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        eye: Vec3,
        projection: Mat4,
        mut view: Mat4,
        viewport: [u32; 2],
        mode: ProjectionMode,
    ) {
        let height = f64::from(eye.z) - self.floor_z;
        // A camera on the grid plane has no useful view of the grid.
        self.visible = height.abs() >= 0.00005;
        if !self.visible {
            return;
        }

        let focal = projection.y_axis.y;
        self.lod = grid_lod(height.abs());
        let pitch = self.lod.pitch(self.base_pitch);
        // Keep the grid anchored to the layout while passing camera-relative coordinates.
        let cell = [
            (f64::from(eye.x).rem_euclid(pitch) / pitch) as f32,
            (f64::from(eye.y).rem_euclid(pitch) / pitch) as f32,
            pitch as f32,
            self.lod.detail,
        ];
        view.w_axis = Vec4::W;
        let uniform = GridUniform {
            view_projection: (projection * view).to_cols_array_2d(),
            camera_to_world: view.transpose().to_cols_array_2d(),
            viewport: [
                2.0 / viewport[0] as f32,
                2.0 / viewport[1] as f32,
                projection.x_axis.x.recip(),
                focal.recip(),
            ],
            floor: [-height as f32, FOG_DISTANCE, mode.blend, mode.scale],
            cell,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    pub fn label(&self) -> String {
        if !self.visible {
            return "—".into();
        }
        let pitch = self.lod.pitch(self.base_pitch) * self.microns_per_unit;
        format_pitch(pitch)
    }

    pub fn draw(&self, pass: &mut RenderPass<'_>) {
        if !self.visible {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[derive(Debug, Default, PartialEq)]
struct GridLod {
    level: u32,
    detail: f32,
}

impl GridLod {
    fn pitch(&self, base: f64) -> f64 {
        base * 2.0_f64.powi(-(self.level as i32))
    }
}

fn grid_lod(height: f64) -> GridLod {
    let progress = ((COARSEST_HEIGHT - height) / (COARSEST_HEIGHT - FINEST_HEIGHT)).clamp(0.0, 1.0)
        * f64::from(MAX_LOD);
    let level = progress.floor() as u32;
    // The finer midlines stay off for the first half of each height band.
    let t = ((progress.fract() - 0.5) * 2.0).clamp(0.0, 1.0) as f32;
    GridLod {
        level,
        detail: t * t * (3.0 - 2.0 * t),
    }
}

fn format_pitch(microns: f64) -> String {
    let (value, units) = if microns < 1.0 {
        (microns * 1000.0, "nm")
    } else {
        (microns, "µm")
    };
    if (0.001..1_000_000.0).contains(&value) {
        format!(
            "{} {units}",
            format!("{value:.3}")
                .trim_end_matches('0')
                .trim_end_matches('.')
        )
    } else {
        format!("{value:.2e} {units}")
    }
}

fn grid_spacing(span_microns: f64) -> f64 {
    let approximate = span_microns / 10.0;
    let decade = 10.0_f64.powf(approximate.log10().floor());
    let fraction = approximate / decade;
    let multiplier = match fraction {
        n if n < std::f64::consts::SQRT_2 => 1.0,
        n if n < 10.0_f64.sqrt() => 2.0,
        n if n < 50.0_f64.sqrt() => 5.0,
        _ => 10.0,
    };
    multiplier * decade
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chooses_readable_physical_spacing_for_different_layout_sizes() {
        assert_eq!(grid_spacing(34.5), 5.0);
        assert_eq!(grid_spacing(8_000.0), 1_000.0);
        assert!((grid_spacing(0.18) - 0.02).abs() < 1e-12);
    }

    #[test]
    fn height_bands_are_equal_and_refine_only_in_the_last_half() {
        let span = COARSEST_HEIGHT - FINEST_HEIGHT;
        let height = |progress| COARSEST_HEIGHT - span * progress / f64::from(MAX_LOD);
        assert_eq!(grid_lod(COARSEST_HEIGHT * 2.0), GridLod::default());
        assert_eq!(
            grid_lod(0.0),
            GridLod {
                level: MAX_LOD,
                detail: 0.0
            }
        );
        for level in 0..MAX_LOD {
            let at = |fraction| grid_lod(height(f64::from(level) + fraction));
            assert_eq!(at(0.49), GridLod { level, detail: 0.0 });
            assert!(at(0.50).detail < 1e-6);
            assert!((at(0.75).detail - 0.5).abs() < 1e-6);
            assert!(at(0.999).detail > 0.999);
            assert_eq!(at(1.001).pitch(32.0), at(0.999).pitch(32.0) * 0.5);
            assert_eq!(at(1.001).detail, 0.0);
        }
    }
}
