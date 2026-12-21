//! Declarative process geometry, independent of the renderer.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::gds::Layer;

const GENERATED_COLORS: [[f32; 3]; 8] = [
    [0.46, 0.64, 0.75],
    [0.48, 0.70, 0.60],
    [0.72, 0.62, 0.48],
    [0.64, 0.58, 0.75],
    [0.76, 0.56, 0.58],
    [0.67, 0.72, 0.51],
    [0.53, 0.61, 0.78],
    [0.72, 0.59, 0.67],
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Technology {
    pub name: String,
    #[serde(default)]
    pub masks: Vec<Mask>,
    #[serde(default)]
    pub connections: Vec<[String; 2]>,
    pub materials: Vec<Material>,
    pub structures: Vec<Structure>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mask {
    pub id: String,
    pub gds: [u16; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub id: String,
    pub color: [f32; 3],
    pub opacity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub id: String,
    pub name: String,
    pub material: String,
    pub footprint: Footprint,
    pub height: Height,
    #[serde(default = "visible_by_default")]
    pub visible: bool,
}

fn visible_by_default() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Footprint {
    Mask {
        mask: String,
    },
    Structure {
        structure: String,
    },
    Union {
        inputs: Vec<Footprint>,
    },
    Intersection {
        inputs: Vec<Footprint>,
    },
    Subtract {
        from: Box<Footprint>,
        remove: Box<Footprint>,
    },
    Blanket {
        margin_fraction: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Height {
    Fixed {
        bottom_um: f32,
        top_um: f32,
    },
    Thickness {
        bottom: Surface,
        thickness_um: f32,
    },
    Between {
        bottom: Surface,
        top: Surface,
    },
    Contact {
        top: Surface,
        land_on: Vec<String>,
        fallback_bottom_um: Option<f32>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Surface {
    Absolute { z_um: f32 },
    Structure { structure: String, face: Face },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Face {
    Bottom,
    Top,
}

#[derive(Debug)]
pub struct ValidatedTechnology {
    pub definition: Technology,
    pub order: Vec<usize>,
}

impl Technology {
    pub fn from_toml(source: &str) -> Result<ValidatedTechnology> {
        toml::from_str::<Self>(source)
            .context("Parsing technology TOML")?
            .validate()
    }

    pub fn load(path: &Path) -> Result<ValidatedTechnology> {
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("Reading technology {}", path.display()))?;
        Self::from_toml(&source).with_context(|| format!("Validating {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, toml::to_string_pretty(self)?)
            .with_context(|| format!("Saving technology {}", path.display()))
    }

    pub fn synthetic(layers: &[Layer], span_um: f64) -> Result<ValidatedTechnology> {
        let pitch = (span_um / 100.0 * 0.7).max(0.001) as f32;
        let mut tech = Self {
            name: "Illustrative generated geometry".into(),
            masks: vec![],
            connections: vec![],
            materials: vec![],
            structures: vec![],
        };
        for (i, layer) in layers.iter().enumerate() {
            let id = format!("gds_{}_{}", layer.number, layer.datatype);
            tech.masks.push(Mask {
                id: id.clone(),
                gds: [layer.number, layer.datatype],
            });
            tech.materials.push(Material {
                id: id.clone(),
                color: GENERATED_COLORS[i % GENERATED_COLORS.len()],
                opacity: 1.0,
            });
            tech.structures.push(Structure {
                id: id.clone(),
                name: format!("GDS {}/{}", layer.number, layer.datatype),
                material: id.clone(),
                footprint: Footprint::Mask { mask: id },
                height: Height::Fixed {
                    bottom_um: i as f32 * pitch,
                    top_um: i as f32 * pitch + pitch * 0.48,
                },
                visible: true,
            });
        }
        tech.validate()
    }

    pub fn validate(self) -> Result<ValidatedTechnology> {
        ensure!(!self.name.trim().is_empty(), "Technology name is empty");
        let masks: BTreeMap<_, _> = self.masks.iter().map(|m| (&m.id, m)).collect();
        let materials: BTreeMap<_, _> = self.materials.iter().map(|m| (&m.id, m)).collect();
        let ids: BTreeMap<_, _> = self
            .structures
            .iter()
            .enumerate()
            .map(|(i, s)| (&s.id, i))
            .collect();
        ensure!(masks.len() == self.masks.len(), "Duplicate mask ID");
        ensure!(
            materials.len() == self.materials.len(),
            "Duplicate material ID"
        );
        ensure!(ids.len() == self.structures.len(), "Duplicate structure ID");
        for mask in &self.masks {
            ensure!(!mask.id.is_empty(), "Empty mask ID");
        }
        let mut gds = BTreeSet::new();
        for mask in &self.masks {
            ensure!(
                gds.insert(mask.gds),
                "Duplicate GDS mask mapping {:?}",
                mask.gds
            );
        }
        for material in &self.materials {
            ensure!(
                !material.id.is_empty()
                    && material
                        .color
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && material.opacity.is_finite()
                    && (0.0..=1.0).contains(&material.opacity),
                "Invalid material {}",
                material.id
            );
        }
        for [a, b] in &self.connections {
            ensure!(ids.contains_key(a) && ids.contains_key(b), "Unknown connection: {a} / {b}");
        }
        let mut dependencies = vec![vec![]; self.structures.len()];
        for (i, structure) in self.structures.iter().enumerate() {
            ensure!(
                !structure.id.is_empty() && !structure.name.is_empty(),
                "Structure needs stable ID and name"
            );
            ensure!(
                materials.contains_key(&structure.material),
                "Unknown material {}",
                structure.material
            );
            let mut refs = vec![];
            validate_footprint(&structure.footprint, &masks, &mut refs)?;
            validate_height(&structure.height, &mut refs)?;
            for name in refs {
                let &dep = ids.get(&name).with_context(|| {
                    format!("Unknown structure reference {name} in {}", structure.id)
                })?;
                dependencies[i].push(dep);
            }
        }
        let mut state = vec![0_u8; self.structures.len()];
        let mut order = vec![];
        fn visit(
            i: usize,
            state: &mut [u8],
            deps: &[Vec<usize>],
            order: &mut Vec<usize>,
            names: &[Structure],
        ) -> Result<()> {
            ensure!(
                state[i] != 1,
                "Circular structure dependency at {}",
                names[i].id
            );
            if state[i] == 2 {
                return Ok(());
            }
            state[i] = 1;
            for &dep in &deps[i] {
                visit(dep, state, deps, order, names)?;
            }
            state[i] = 2;
            order.push(i);
            Ok(())
        }
        for i in 0..self.structures.len() {
            visit(i, &mut state, &dependencies, &mut order, &self.structures)?;
        }
        Ok(ValidatedTechnology {
            definition: self,
            order,
        })
    }
}

fn validate_footprint<'a>(
    expr: &'a Footprint,
    masks: &BTreeMap<&String, &Mask>,
    refs: &mut Vec<&'a String>,
) -> Result<()> {
    match expr {
        Footprint::Mask { mask } => ensure!(masks.contains_key(mask), "Unknown mask {mask}"),
        Footprint::Structure { structure } => refs.push(structure),
        Footprint::Union { inputs } | Footprint::Intersection { inputs } => {
            ensure!(!inputs.is_empty(), "Boolean operation needs inputs");
            for input in inputs {
                validate_footprint(input, masks, refs)?;
            }
        }
        Footprint::Subtract { from, remove } => {
            validate_footprint(from, masks, refs)?;
            validate_footprint(remove, masks, refs)?;
        }
        Footprint::Blanket { margin_fraction } => ensure!(
            margin_fraction.is_finite() && *margin_fraction >= 0.0,
            "Invalid blanket margin"
        ),
    }
    Ok(())
}

fn validate_surface<'a>(surface: &'a Surface, refs: &mut Vec<&'a String>) -> Result<()> {
    match surface {
        Surface::Absolute { z_um } => ensure!(z_um.is_finite(), "Invalid surface coordinate"),
        Surface::Structure { structure, .. } => refs.push(structure),
    }
    Ok(())
}

fn validate_height<'a>(height: &'a Height, refs: &mut Vec<&'a String>) -> Result<()> {
    match height {
        Height::Fixed { bottom_um, top_um } => ensure!(
            bottom_um.is_finite() && top_um.is_finite() && top_um > bottom_um,
            "Invalid fixed extrusion"
        ),
        Height::Thickness {
            bottom,
            thickness_um,
        } => {
            validate_surface(bottom, refs)?;
            ensure!(
                thickness_um.is_finite() && *thickness_um > 0.0,
                "Invalid thickness"
            );
        }
        Height::Between { bottom, top } => {
            validate_surface(bottom, refs)?;
            validate_surface(top, refs)?;
        }
        Height::Contact {
            top,
            land_on,
            fallback_bottom_um,
        } => {
            validate_surface(top, refs)?;
            ensure!(!land_on.is_empty(), "Contact needs landing structures");
            for name in land_on {
                refs.push(name);
            }
            if let Some(z) = fallback_bottom_um {
                ensure!(z.is_finite(), "Invalid contact fallback");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_technology_resolves_contact_dependencies() {
        let tech = Technology::load(Path::new("pdk/sky130.toml")).unwrap();
        let id = |name: &str| {
            tech.definition
                .structures
                .iter()
                .position(|s| s.id == name)
                .unwrap()
        };
        let position = |name: &str| tech.order.iter().position(|&i| i == id(name)).unwrap();
        assert!(position("poly") < position("licon"));
        assert!(position("li1") < position("licon"));
        assert!(position("diff") < position("licon"));
    }

    #[test]
    fn cycles_and_unknown_references_are_rejected() {
        let mut tech = Technology::synthetic(
            &[Layer {
                number: 1,
                datatype: 0,
            }],
            100.0,
        )
        .unwrap()
        .definition;
        tech.structures[0].footprint = Footprint::Structure {
            structure: tech.structures[0].id.clone(),
        };
        assert!(
            tech.clone()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("Circular")
        );
        tech.structures[0].footprint = Footprint::Mask {
            mask: "missing".into(),
        };
        assert!(
            tech.validate()
                .unwrap_err()
                .to_string()
                .contains("Unknown mask")
        );
    }

    #[test]
    fn generated_definition_round_trips_through_toml() {
        let generated = Technology::synthetic(
            &[Layer {
                number: 12,
                datatype: 3,
            }],
            100.0,
        )
        .unwrap()
        .definition;
        let encoded = toml::to_string_pretty(&generated).unwrap();
        let decoded = Technology::from_toml(&encoded).unwrap();
        assert_eq!(decoded.definition.masks[0].gds, [12, 3]);
        assert_eq!(decoded.definition.structures[0].id, "gds_12_3");
    }
}
