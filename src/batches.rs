use std::ops::Range;

use gds_fly::scene::Draw;

use crate::structures::StructureSet;

#[derive(Clone, Debug)]
pub struct Batch {
    pub indices: Range<u32>,
    pub instances: Range<u32>,
    pub reflected: bool,
}

pub struct TranslucentStructure {
    pub bottom: f32,
    pub top: f32,
    pub batches: Vec<Batch>,
}

#[derive(Default)]
pub struct Batches {
    pub opaque: Vec<Batch>,
    pub translucent: Vec<TranslucentStructure>,
}

impl Batches {
    pub fn from_draws(draws: &[Draw], structures: &StructureSet) -> Self {
        Self::from_draws_focused(draws, structures, false)
    }

    pub fn from_draws_focused(draws: &[Draw], structures: &StructureSet, focused: bool) -> Self {
        let mut opaque: Vec<Batch> = Vec::new();
        let mut translucent: Vec<Vec<Batch>> = vec![Vec::new(); structures.styles.len()];
        for draw in draws {
            if draw.instances.is_empty() {
                continue;
            }
            let from = opaque.len();
            for part in &draw.layers {
                let style = &structures.styles[part.layer];
                if !style.visible || style.opacity <= 0.0 {
                    continue;
                }
                let batch = Batch {
                    indices: part.indices.clone(),
                    instances: draw.instances.clone(),
                    reflected: draw.reflected,
                };
                if focused || style.opacity < 1.0 {
                    let batches = &mut translucent[part.layer];
                    if let Some(last) = batches.last_mut().filter(|last|
                        last.indices.end == batch.indices.start
                        && last.instances == batch.instances
                        && last.reflected == batch.reflected)
                    {
                        last.indices.end = batch.indices.end;
                    } else {
                        batches.push(batch);
                    }
                } else if opaque.len() > from
                    && opaque.last().unwrap().indices.end == batch.indices.start
                {
                    opaque.last_mut().unwrap().indices.end = batch.indices.end;
                } else {
                    opaque.push(batch);
                }
            }
        }
        let bottoms = structures.display_bottoms();
        let translucent = translucent
            .into_iter()
            .enumerate()
            .filter_map(|(index, batches)| {
                let style = &structures.styles[index];
                (!batches.is_empty()).then_some(TranslucentStructure {
                    bottom: bottoms[index],
                    top: bottoms[index] + style.top - style.bottom,
                    batches,
                })
            })
            .collect();
        Self {
            opaque,
            translucent,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gds_fly::{gds::Library, geometry::PhysicalScene, scene::Scene, technology::Technology};

    #[test]
    fn simple_mask_structures_share_the_original_instanced_draws() {
        let layout = Library::open(std::path::Path::new("tests/fixtures/layout.gds")).unwrap();
        let raw = Scene::build(&layout, *layout.roots().last().unwrap()).unwrap();
        let tech = Technology::synthetic(&raw.layers, raw.bounds_microns.max_element()).unwrap();
        let mut scene = PhysicalScene::build(&raw, &tech, true).unwrap();
        let structures = StructureSet::from_scene(&mut scene);
        let batches = Batches::from_draws(&scene.draws, &structures);
        assert_eq!(batches.opaque.len(), raw.draws.len());
        scene.draws[0].instances = 0..0;
        let culled = Batches::from_draws(&scene.draws, &structures);
        assert_eq!(culled.opaque.len(), batches.opaque.len() - 1);
    }
}
