use bytemuck::{Pod, Zeroable};
use gds_fly::geometry::{PhysicalScene, PhysicalStyle};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuStructure {
    color: [f32; 4],
    elevation: [f32; 4],
}

pub struct StructureSet {
    pub styles: Vec<PhysicalStyle>,
    pub dirty: bool,
    pub explode: f32,
}

impl StructureSet {
    pub fn from_scene(scene: &mut PhysicalScene) -> Self {
        Self {
            styles: std::mem::take(&mut scene.structures),
            dirty: false,
            explode: 0.0,
        }
    }

    pub fn display_bottoms(&self) -> Vec<f32> {
        let low = self
            .styles
            .iter()
            .map(|s| s.bottom)
            .fold(f32::INFINITY, f32::min);
        let high = self
            .styles
            .iter()
            .map(|s| s.top)
            .fold(f32::NEG_INFINITY, f32::max);
        let step = (high - low).max(0.01) / self.styles.len().max(1) as f32;
        let mut order: Vec<_> = (0..self.styles.len()).collect();
        order.sort_unstable_by(|&a, &b| self.styles[a].bottom.total_cmp(&self.styles[b].bottom));
        let mut result = vec![0.0; order.len()];
        let mut rank = 0;
        let mut previous_bottom = f32::NEG_INFINITY;
        for (position, index) in order.into_iter().enumerate() {
            if self.styles[index].bottom > previous_bottom {
                rank = position;
                previous_bottom = self.styles[index].bottom;
            }
            result[index] = self.styles[index].bottom + self.explode * rank as f32 * step;
        }
        result
    }

    pub fn upload_data(&self) -> Vec<GpuStructure> {
        self.upload_data_faded(0.0)
    }

    pub fn upload_data_faded(&self, fade: f32) -> Vec<GpuStructure> {
        let bottoms = self.display_bottoms();
        self.styles
            .iter()
            .enumerate()
            .map(|(index, style)| {
                let rgb = style.color.map(|c| c.powf(2.2));
                let gray = rgb[0]*0.2126 + rgb[1]*0.7152 + rgb[2]*0.0722;
                let color = if fade == 0.0 { style.color } else { rgb.map(|c| (c + (gray-c)*fade).max(0.0).powf(1.0/2.2)) };
                GpuStructure {
                color: [color[0], color[1], color[2], style.opacity * (1.0 - 0.7 * fade)],
                elevation: [
                    bottoms[index],
                    style.top - style.bottom,
                    if style.visible { 1.0 } else { 0.0 },
                    0.0,
                ],
            }})
            .collect()
    }
}
