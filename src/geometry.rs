//! Evaluates technology rules against a cached layout mesh.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
};

use anyhow::{Context, Result, ensure};
use glam::DVec2;

use crate::{
    gds::Layer,
    scene::{Draw, Instance, LayerDraw, Scene, Vertex, WORLD_SPAN},
    technology::{Face, Footprint, Height, Surface, ValidatedTechnology},
    tessellator::{FaceVertex, Tessellator, extrude_triangles},
};

type Triangle = [DVec2; 3];

pub struct PhysicalStyle {
    pub id: String,
    pub name: String,
    pub color: [f32; 3],
    pub opacity: f32,
    pub visible: bool,
    pub bottom: f32,
    pub top: f32,
}

pub struct PhysicalScene {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub instances: Vec<Instance>,
    pub draws: Vec<Draw>,
    pub structures: Vec<PhysicalStyle>,
    pub bounds_microns: DVec2,
    pub world_bounds: (DVec2, DVec2),
    pub top_name: String,
    pub illustrative: bool,
    pub grid_z: f64,
    pub connections: Vec<[usize; 2]>,
}

struct Volume {
    footprint: Vec<Triangle>,
    bottom: f32,
    top: f32,
}

struct Built {
    footprint: Vec<Triangle>,
    bottom: f32,
    top: f32,
}

impl PhysicalScene {
    pub fn build(raw: &Scene, tech: &ValidatedTechnology, illustrative: bool) -> Result<Self> {
        let definition = &tech.definition;
        let micron = (raw.bounds_microns.max_element() / WORLD_SPAN) as f32;
        ensure!(micron.is_finite() && micron > 0.0, "Invalid layout scale");
        let material: HashMap<_, _> = definition
            .materials
            .iter()
            .map(|m| (m.id.as_str(), m))
            .collect();
        let mask: HashMap<_, _> = definition
            .masks
            .iter()
            .map(|m| {
                (
                    m.id.as_str(),
                    Layer {
                        number: m.gds[0],
                        datatype: m.gds[1],
                    },
                )
            })
            .collect();
        let names: HashMap<_, _> = definition
            .structures
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id.as_str(), i))
            .collect();
        let mut used = vec![false; raw.layers.len()];
        for structure in &definition.structures {
            collect_masks(&structure.footprint, &mask, raw, &mut used);
        }
        let blanket = raw.visible_bounds(&used).unwrap_or_else(|| {
            let half = raw.bounds_microns * (WORLD_SPAN / raw.bounds_microns.max_element() * 0.5);
            (-half, half)
        });
        let mut result = Self {
            vertices: vec![],
            indices: vec![],
            instances: raw.instances.clone(),
            draws: vec![],
            structures: definition
                .structures
                .iter()
                .map(|s| {
                    let m = material[s.material.as_str()];
                    PhysicalStyle {
                        id: s.id.clone(),
                        name: s.name.clone(),
                        color: m.color,
                        opacity: m.opacity,
                        visible: s.visible,
                        bottom: 0.0,
                        top: 1.0,
                    }
                })
                .collect(),
            bounds_microns: raw.bounds_microns,
            world_bounds: blanket,
            top_name: raw.top.clone(),
            illustrative,
            grid_z: 0.0,
            connections: definition.connections.iter().map(|[a,b]| [names[a.as_str()], names[b.as_str()]]).collect(),
        };
        let mut built: Vec<Option<Built>> =
            (0..definition.structures.len()).map(|_| None).collect();
        let mut instanced_masks = Vec::new();
        let mut masks = HashMap::new();
        let mut needed = HashSet::new();
        for structure in &definition.structures {
            collect_spatial_references(&structure.footprint, &names, &mut needed);
            if let Height::Contact { land_on, .. } = &structure.height {
                for id in land_on {
                    needed.insert(names[id.as_str()]);
                }
            }
        }
        for &index in &tech.order {
            let structure = &definition.structures[index];
            let uniform = match &structure.height {
                Height::Fixed { bottom_um, top_um } => {
                    Some((*bottom_um / micron, *top_um / micron))
                }
                Height::Thickness {
                    bottom,
                    thickness_um,
                } => {
                    let z = surface(bottom, &built, &names, micron)?;
                    Some((z, z + thickness_um / micron))
                }
                Height::Between { bottom, top } => Some((
                    surface(bottom, &built, &names, micron)?,
                    surface(top, &built, &names, micron)?,
                )),
                Height::Contact { .. } => None,
            };
            if let Some((bottom, top)) = uniform {
                ensure!(
                    top > bottom,
                    "Structure {} has nonpositive height",
                    structure.id
                );
                result.structures[index].bottom = bottom;
                result.structures[index].top = top;
                if let Footprint::Mask { mask: id } = &structure.footprint {
                    instanced_masks.push((mask[id.as_str()], index));
                    let footprint = if needed.contains(&index) {
                        get_mask(id, &mask, raw, &mut masks)?.clone()
                    } else {
                        vec![]
                    };
                    built[index] = Some(Built {
                        footprint,
                        bottom,
                        top,
                    });
                    continue;
                }
            }
            if let (
                Footprint::Mask { mask: contact_mask },
                Height::Contact {
                    top,
                    land_on,
                    fallback_bottom_um,
                },
            ) = (&structure.footprint, &structure.height)
                && !needed.contains(&index)
            {
                let landing_masks: Option<Vec<_>> = land_on
                    .iter()
                    .map(|name| {
                        let landing_index = names[name.as_str()];
                        let landing = &definition.structures[landing_index];
                        match &landing.footprint {
                            Footprint::Mask { mask: id }
                                if !matches!(landing.height, Height::Contact { .. }) =>
                            {
                                Some((mask[id.as_str()], landing_index))
                            }
                            _ => None,
                        }
                    })
                    .collect();
                if let Some(landing_masks) = landing_masks {
                    let spec = ContactSpec {
                        mask: mask[contact_mask.as_str()],
                        landing_masks: &landing_masks,
                        top: surface(top, &built, &names, micron)?,
                        land_on,
                        fallback: *fallback_bottom_um,
                        micron,
                    };
                    if let Some((bottom, highest)) =
                        append_instanced_contact(&mut result, raw, index, &spec, &built, &names)?
                    {
                        built[index] = Some(Built {
                            footprint: vec![],
                            bottom,
                            top: highest,
                        });
                        continue;
                    }
                }
            }
            let footprint = evaluate_footprint(
                &structure.footprint,
                &mask,
                raw,
                &mut masks,
                &built,
                &names,
                blanket,
            )?;
            let volumes = if let Some((bottom, top)) = uniform {
                vec![Volume {
                    footprint: footprint.clone(),
                    bottom,
                    top,
                }]
            } else if let Height::Contact {
                top,
                land_on,
                fallback_bottom_um,
            } = &structure.height
            {
                let top = surface(top, &built, &names, micron)?;
                contact_volumes(
                    &footprint,
                    top,
                    land_on,
                    *fallback_bottom_um,
                    micron,
                    &built,
                    &names,
                )?
            } else {
                unreachable!()
            };
            if !volumes.is_empty() {
                result.structures[index].bottom = volumes
                    .iter()
                    .map(|v| v.bottom)
                    .fold(f32::INFINITY, f32::min);
                result.structures[index].top = volumes
                    .iter()
                    .map(|v| v.top)
                    .fold(f32::NEG_INFINITY, f32::max);
                append_volumes(&mut result, index, volumes, matches!(structure.height, Height::Contact { .. }))?;
            }
            if matches!(structure.footprint, Footprint::Blanket { .. }) {
                result.grid_z = f64::from(result.structures[index].top) + 0.001;
            }
            built[index] = Some(Built {
                footprint,
                bottom: result.structures[index].bottom,
                top: result.structures[index].top,
            });
        }
        // Keep all fast-path masks for a cell in one instanced draw. Splitting
        // them by structure multiplies GPU draw submissions on large layouts.
        append_instanced_masks(&mut result, raw, &instanced_masks)?;
        coalesce_draws(&mut result)?;
        Ok(result)
    }
}

fn coalesce_draws(scene: &mut PhysicalScene) -> Result<()> {
    let mut groups = Vec::<Draw>::new();
    let mut positions: HashMap<(u32, u32, bool), usize> = HashMap::new();
    let mut merged = false;
    for mut draw in std::mem::take(&mut scene.draws) {
        let key = (draw.instances.start, draw.instances.end, draw.reflected);
        if let Some(&index) = positions.get(&key) {
            groups[index].layers.append(&mut draw.layers);
            merged = true;
        } else {
            positions.insert(key, groups.len());
            groups.push(draw);
        }
    }
    if !merged {
        scene.draws = groups;
        return Ok(());
    }
    let old_indices = std::mem::take(&mut scene.indices);
    scene.indices = Vec::with_capacity(old_indices.len());
    for draw in &mut groups {
        for part in &mut draw.layers {
            let start = u32::try_from(scene.indices.len())?;
            scene.indices.extend_from_slice(
                &old_indices[part.indices.start as usize..part.indices.end as usize],
            );
            part.indices = start..u32::try_from(scene.indices.len())?;
        }
    }
    scene.draws = groups;
    Ok(())
}

fn collect_masks(expr: &Footprint, masks: &HashMap<&str, Layer>, raw: &Scene, used: &mut [bool]) {
    match expr {
        Footprint::Mask { mask } => {
            if let Some(&layer) = masks.get(mask.as_str())
                && let Ok(index) = raw.layers.binary_search(&layer)
            {
                used[index] = true;
            }
        }
        Footprint::Union { inputs } | Footprint::Intersection { inputs } => {
            for input in inputs {
                collect_masks(input, masks, raw, used);
            }
        }
        Footprint::Subtract { from, remove } => {
            collect_masks(from, masks, raw, used);
            collect_masks(remove, masks, raw, used);
        }
        Footprint::Structure { .. } | Footprint::Blanket { .. } => {}
    }
}

fn collect_spatial_references(
    expr: &Footprint,
    ids: &HashMap<&str, usize>,
    needed: &mut HashSet<usize>,
) {
    match expr {
        Footprint::Structure { structure } => {
            needed.insert(ids[structure.as_str()]);
        }
        Footprint::Union { inputs } | Footprint::Intersection { inputs } => {
            for input in inputs {
                collect_spatial_references(input, ids, needed);
            }
        }
        Footprint::Subtract { from, remove } => {
            collect_spatial_references(from, ids, needed);
            collect_spatial_references(remove, ids, needed);
        }
        Footprint::Mask { .. } | Footprint::Blanket { .. } => {}
    }
}

fn surface(
    surface: &Surface,
    built: &[Option<Built>],
    names: &HashMap<&str, usize>,
    micron: f32,
) -> Result<f32> {
    match surface {
        Surface::Absolute { z_um } => Ok(*z_um / micron),
        Surface::Structure { structure, face } => {
            let value = built[names[structure.as_str()]]
                .as_ref()
                .context("Unbuilt surface reference")?;
            // Built coordinates are world units; callers convert from microns.
            Ok(match face {
                Face::Bottom => value.bottom,
                Face::Top => value.top,
            })
        }
    }
}

fn append_instanced_masks(
    out: &mut PhysicalScene,
    raw: &Scene,
    masks: &[(Layer, usize)],
) -> Result<()> {
    let mut by_layer = vec![Vec::new(); raw.layers.len()];
    for &(layer, structure) in masks {
        if let Ok(index) = raw.layers.binary_search(&layer) {
            by_layer[index].push(structure);
        }
    }
    let mut remap = vec![u32::MAX; raw.vertices.len()];
    let mut shared_masks = HashMap::new();
    for draw in &raw.draws {
        let mut physical_parts = Vec::new();
        for part in &draw.layers {
            let single_structure = by_layer[part.layer].len() == 1;
            for &structure in &by_layer[part.layer] {
                let start = u32::try_from(out.indices.len())?;
                for &old in &raw.indices[part.indices.start as usize..part.indices.end as usize] {
                    let new = if single_structure {
                        let slot = &mut remap[old as usize];
                        if *slot == u32::MAX {
                            *slot = copy_vertex(out, raw, old, structure)?;
                        }
                        *slot
                    } else if let Some(&mapped) = shared_masks.get(&(old, structure)) {
                        mapped
                    } else {
                        let mapped = copy_vertex(out, raw, old, structure)?;
                        shared_masks.insert((old, structure), mapped);
                        mapped
                    };
                    out.indices.push(new);
                }
                physical_parts.push(LayerDraw {
                    layer: structure,
                    indices: start..u32::try_from(out.indices.len())?,
                });
            }
        }
        if !physical_parts.is_empty() {
            out.draws.push(Draw {
                layers: physical_parts,
                instances: draw.instances.clone(),
                reflected: draw.reflected,
            });
        }
    }
    Ok(())
}

fn copy_vertex(out: &mut PhysicalScene, raw: &Scene, old: u32, structure: usize) -> Result<u32> {
    let mut vertex = raw.vertices[old as usize];
    vertex.layer = u32::try_from(structure)?;
    let index = u32::try_from(out.vertices.len())?;
    out.vertices.push(vertex);
    Ok(index)
}

fn get_mask<'a>(
    id: &str,
    masks: &HashMap<&str, Layer>,
    raw: &Scene,
    cache: &'a mut HashMap<String, Vec<Triangle>>,
) -> Result<&'a Vec<Triangle>> {
    if !cache.contains_key(id) {
        let layer = masks[id];
        let mut triangles = vec![];
        if let Ok(layer_index) = raw.layers.binary_search(&layer) {
            for draw in &raw.draws {
                for part in draw.layers.iter().filter(|part| part.layer == layer_index) {
                    for instance in
                        &raw.instances[draw.instances.start as usize..draw.instances.end as usize]
                    {
                        let [a, b, c, d] = instance.basis;
                        let [ox, oy] = instance.offset;
                        for indices in raw.indices
                            [part.indices.start as usize..part.indices.end as usize]
                            .chunks_exact(3)
                        {
                            let vertices = [
                                raw.vertices[indices[0] as usize],
                                raw.vertices[indices[1] as usize],
                                raw.vertices[indices[2] as usize],
                            ];
                            if vertices[0].normal[2] < 0.5 {
                                continue;
                            }
                            let triangle = vertices.map(|v| {
                                let [x, y, _] = v.position;
                                DVec2::new(
                                    f64::from(a) * f64::from(x)
                                        + f64::from(c) * f64::from(y)
                                        + f64::from(ox),
                                    f64::from(b) * f64::from(x)
                                        + f64::from(d) * f64::from(y)
                                        + f64::from(oy),
                                )
                            });
                            if area(triangle).abs() > 1e-12 {
                                triangles.push(triangle);
                            }
                        }
                    }
                }
            }
        }
        cache.insert(id.into(), triangles);
    }
    Ok(&cache[id])
}

fn evaluate_footprint(
    expr: &Footprint,
    masks: &HashMap<&str, Layer>,
    raw: &Scene,
    cache: &mut HashMap<String, Vec<Triangle>>,
    built: &[Option<Built>],
    names: &HashMap<&str, usize>,
    blanket: (DVec2, DVec2),
) -> Result<Vec<Triangle>> {
    Ok(match expr {
        Footprint::Mask { mask } => get_mask(mask, masks, raw, cache)?.clone(),
        Footprint::Structure { structure } => built[names[structure.as_str()]]
            .as_ref()
            .context("Unbuilt structure footprint")?
            .footprint
            .clone(),
        Footprint::Blanket { margin_fraction } => {
            let (low, high) = blanket;
            let margin = (high - low) * f64::from(*margin_fraction);
            let low = low - margin;
            let high = high + margin;
            vec![
                [low, DVec2::new(high.x, low.y), high],
                [low, high, DVec2::new(low.x, high.y)],
            ]
        }
        Footprint::Union { inputs } => {
            let mut out = vec![];
            for input in inputs {
                out = union(
                    out,
                    evaluate_footprint(input, masks, raw, cache, built, names, blanket)?,
                );
            }
            out
        }
        Footprint::Intersection { inputs } => {
            let mut iter = inputs.iter();
            let mut out = evaluate_footprint(
                iter.next().unwrap(),
                masks,
                raw,
                cache,
                built,
                names,
                blanket,
            )?;
            for input in iter {
                out = intersection(
                    out,
                    evaluate_footprint(input, masks, raw, cache, built, names, blanket)?,
                );
            }
            out
        }
        Footprint::Subtract { from, remove } => difference(
            evaluate_footprint(from, masks, raw, cache, built, names, blanket)?,
            evaluate_footprint(remove, masks, raw, cache, built, names, blanket)?,
        ),
    })
}

fn area(t: Triangle) -> f64 {
    (t[1] - t[0]).perp_dot(t[2] - t[0]) * 0.5
}

fn split(poly: &[DVec2], a: DVec2, b: DVec2, sign: f64) -> (Vec<DVec2>, Vec<DVec2>) {
    let mut inside = vec![];
    let mut outside = vec![];
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        let dp = sign * (b - a).perp_dot(p - a);
        let dq = sign * (b - a).perp_dot(q - a);
        if dp >= -1e-10 {
            inside.push(p);
        }
        if dp <= 1e-10 {
            outside.push(p);
        }
        if (dp < -1e-10 && dq > 1e-10) || (dp > 1e-10 && dq < -1e-10) {
            let t = dp / (dp - dq);
            let cross = p + (q - p) * t;
            inside.push(cross);
            outside.push(cross);
        }
    }
    (inside, outside)
}

fn intersection_poly(subject: &[DVec2], clip: Triangle) -> Vec<DVec2> {
    let mut inside = subject.to_vec();
    let sign = area(clip).signum();
    for i in 0..3 {
        inside = split(&inside, clip[i], clip[(i + 1) % 3], sign).0;
        if inside.len() < 3 {
            break;
        }
    }
    inside
}

fn difference_poly(subject: &[DVec2], clip: Triangle) -> Vec<Vec<DVec2>> {
    let mut remaining = subject.to_vec();
    let mut outside = vec![];
    let sign = area(clip).signum();
    for i in 0..3 {
        let (inside, part) = split(&remaining, clip[i], clip[(i + 1) % 3], sign);
        if part.len() >= 3 {
            outside.push(part);
        }
        remaining = inside;
        if remaining.len() < 3 {
            break;
        }
    }
    outside
}

fn triangulate(poly: &[DVec2]) -> Vec<Triangle> {
    if poly.len() < 3 {
        return vec![];
    }
    (1..poly.len() - 1)
        .filter_map(|i| {
            let t = [poly[0], poly[i], poly[i + 1]];
            (area(t).abs() > 1e-12).then_some(t)
        })
        .collect()
}

fn overlaps(a: Triangle, b: Triangle) -> bool {
    let min = |t: Triangle| t.into_iter().reduce(DVec2::min).unwrap();
    let max = |t: Triangle| t.into_iter().reduce(DVec2::max).unwrap();
    let (a0, a1, b0, b1) = (min(a), max(a), min(b), max(b));
    a0.x <= b1.x && b0.x <= a1.x && a0.y <= b1.y && b0.y <= a1.y
}

fn difference(a: Vec<Triangle>, b: Vec<Triangle>) -> Vec<Triangle> {
    let mut out = vec![];
    for t in a {
        let mut parts = vec![t.to_vec()];
        for &clip in &b {
            if !overlaps(t, clip) {
                continue;
            }
            parts = parts
                .into_iter()
                .flat_map(|p| difference_poly(&p, clip))
                .collect();
            if parts.is_empty() {
                break;
            }
        }
        out.extend(parts.into_iter().flat_map(|p| triangulate(&p)));
    }
    out
}

fn intersection(a: Vec<Triangle>, b: Vec<Triangle>) -> Vec<Triangle> {
    let mut out = vec![];
    for t in a {
        for &clip in &b {
            if overlaps(t, clip) {
                out.extend(triangulate(&intersection_poly(&t, clip)));
            }
        }
    }
    out
}

fn union(mut a: Vec<Triangle>, b: Vec<Triangle>) -> Vec<Triangle> {
    for t in b {
        a.extend(difference(vec![t], a.clone()));
    }
    a
}

struct TriangleIndex<'a> {
    triangles: &'a [Triangle],
    cells: HashMap<(i32, i32), Vec<usize>>,
    large: Vec<usize>,
    size: f64,
}

impl<'a> TriangleIndex<'a> {
    fn new(triangles: &'a [Triangle]) -> Self {
        let mut low = DVec2::splat(f64::INFINITY);
        let mut high = DVec2::splat(f64::NEG_INFINITY);
        for triangle in triangles {
            for &point in triangle {
                low = low.min(point);
                high = high.max(point);
            }
        }
        let size = if triangles.is_empty() {
            1.0
        } else {
            ((high - low).max_element() / (triangles.len() as f64).sqrt()).max(1e-4)
        };
        let mut index = Self {
            triangles,
            cells: HashMap::new(),
            large: vec![],
            size,
        };
        for (i, &triangle) in triangles.iter().enumerate() {
            let (x0, y0, x1, y1) = index.cells_for(triangle);
            if (i64::from(x1) - i64::from(x0) + 1) * (i64::from(y1) - i64::from(y0) + 1) > 64 {
                index.large.push(i);
            } else {
                for x in x0..=x1 {
                    for y in y0..=y1 {
                        index.cells.entry((x, y)).or_default().push(i);
                    }
                }
            }
        }
        index
    }

    fn cells_for(&self, triangle: Triangle) -> (i32, i32, i32, i32) {
        let low = triangle.into_iter().reduce(DVec2::min).unwrap();
        let high = triangle.into_iter().reduce(DVec2::max).unwrap();
        (
            (low.x / self.size).floor() as i32,
            (low.y / self.size).floor() as i32,
            (high.x / self.size).floor() as i32,
            (high.y / self.size).floor() as i32,
        )
    }

    fn query(&self, triangle: Triangle) -> Vec<usize> {
        let (x0, y0, x1, y1) = self.cells_for(triangle);
        if (i64::from(x1) - i64::from(x0) + 1) * (i64::from(y1) - i64::from(y0) + 1) > 256 {
            return (0..self.triangles.len())
                .filter(|&i| overlaps(triangle, self.triangles[i]))
                .collect();
        }
        let mut seen = HashSet::new();
        let mut indices = vec![];
        for &i in &self.large {
            if seen.insert(i) && overlaps(triangle, self.triangles[i]) {
                indices.push(i);
            }
        }
        for x in x0..=x1 {
            for y in y0..=y1 {
                if let Some(bin) = self.cells.get(&(x, y)) {
                    for &i in bin {
                        if seen.insert(i) && overlaps(triangle, self.triangles[i]) {
                            indices.push(i);
                        }
                    }
                }
            }
        }
        indices.sort_unstable();
        indices
    }
}

fn contact_volumes(
    footprint: &[Triangle],
    top: f32,
    land_on: &[String],
    fallback: Option<f32>,
    micron: f32,
    built: &[Option<Built>],
    names: &HashMap<&str, usize>,
) -> Result<Vec<Volume>> {
    let mut landings: Vec<_> = land_on
        .iter()
        .map(|name| built[names[name.as_str()]].as_ref().unwrap())
        .collect();
    landings.sort_by(|a, b| b.top.total_cmp(&a.top));
    let candidates: Vec<_> = landings
        .iter()
        .map(|landing| TriangleIndex::new(&landing.footprint))
        .collect();
    let mut volumes = vec![];
    for &contact in footprint {
        let mut remaining = vec![contact.to_vec()];
        for (landing, index) in landings.iter().zip(&candidates) {
            let nearby = index.query(contact);
            let mut next = vec![];
            for piece in remaining {
                let mut residual = vec![piece];
                for &land_index in &nearby {
                    let land = landing.footprint[land_index];
                    let mut after = vec![];
                    for part in residual {
                        let covered = intersection_poly(&part, land);
                        let covered = triangulate(&covered);
                        if !covered.is_empty() {
                            ensure!(top > landing.top, "Contact top must exceed landing surface");
                            volumes.push(Volume {
                                footprint: covered,
                                bottom: landing.top,
                                top,
                            });
                        }
                        after.extend(difference_poly(&part, land));
                    }
                    residual = after;
                    if residual.is_empty() {
                        break;
                    }
                }
                next.extend(residual);
            }
            remaining = next;
            if remaining.is_empty() {
                break;
            }
        }
        if !remaining.is_empty() {
            let bottom = fallback
                .context("Contact has no eligible landing surface and no fallback")?
                / micron;
            ensure!(top > bottom, "Contact top must exceed fallback bottom");
            for piece in remaining {
                volumes.push(Volume {
                    footprint: triangulate(&piece),
                    bottom,
                    top,
                });
            }
        }
    }
    Ok(volumes)
}

fn local_top_triangles(raw: &Scene, draw: &Draw, layer: Layer) -> Vec<Triangle> {
    let mut triangles = Vec::new();
    for part in &draw.layers {
        if raw.layers[part.layer] != layer {
            continue;
        }
        for indices in
            raw.indices[part.indices.start as usize..part.indices.end as usize].chunks_exact(3)
        {
            let a = raw.vertices[indices[0] as usize];
            if a.normal[2] < 0.5 {
                continue;
            }
            let b = raw.vertices[indices[1] as usize];
            let c = raw.vertices[indices[2] as usize];
            let point = |vertex: Vertex| {
                DVec2::new(f64::from(vertex.position[0]), f64::from(vertex.position[1]))
            };
            triangles.push([point(a), point(b), point(c)]);
        }
    }
    triangles
}

struct HeightMesh {
    bottom: f32,
    top: f32,
    faces: Vec<FaceVertex>,
}

enum Placement {
    Instances { range: Range<u32>, reflected: bool },
    Identity,
}

struct PreparedDraw {
    meshes: Vec<HeightMesh>,
    placement: Placement,
}

struct ContactSpec<'a> {
    mask: Layer,
    landing_masks: &'a [(Layer, usize)],
    top: f32,
    land_on: &'a [String],
    fallback: Option<f32>,
    micron: f32,
}

fn append_instanced_contact(
    out: &mut PhysicalScene,
    raw: &Scene,
    structure: usize,
    spec: &ContactSpec<'_>,
    built: &[Option<Built>],
    names: &HashMap<&str, usize>,
) -> Result<Option<(f32, f32)>> {
    // Build everything before changing the scene. If a cell cannot be meshed
    // locally, construct that small cell in world coordinates instead.
    let mut prepared = Vec::new();
    let mut lowest = f32::INFINITY;
    for draw in &raw.draws {
        let contact = local_top_triangles(raw, draw, spec.mask);
        if contact.is_empty() {
            continue;
        }
        let mut local: Vec<Option<Built>> = (0..built.len()).map(|_| None).collect();
        for &(layer, index) in spec.landing_masks {
            let source = built[index].as_ref().context("Unbuilt contact landing")?;
            local[index] = Some(Built {
                footprint: local_top_triangles(raw, draw, layer),
                bottom: source.bottom,
                top: source.top,
            });
        }
        let volumes = match contact_volumes(
            &contact,
            spec.top,
            spec.land_on,
            spec.fallback,
            spec.micron,
            &local,
            names,
        ) {
            Ok(volumes) => volumes,
            Err(_) => return Ok(None),
        };
        lowest = volumes
            .iter()
            .fold(lowest, |z, volume| z.min(volume.bottom));
        let local_meshes = mesh_volumes(&volumes, true);
        let draw_mesh = match local_meshes {
            Ok(meshes) => PreparedDraw {
                meshes,
                placement: Placement::Instances {
                    range: draw.instances.clone(),
                    reflected: draw.reflected,
                },
            },
            Err(_) => {
                let world = transform_volumes(
                    &volumes,
                    &raw.instances[draw.instances.start as usize..draw.instances.end as usize],
                );
                let Ok(meshes) = mesh_volumes(&world, false) else {
                    return Ok(None);
                };
                PreparedDraw {
                    meshes,
                    placement: Placement::Identity,
                }
            }
        };
        prepared.push(draw_mesh);
    }
    if prepared.iter().all(|draw| draw.meshes.is_empty()) {
        return Ok(Some((0.0, 1.0)));
    }
    out.structures[structure].bottom = lowest;
    out.structures[structure].top = spec.top;
    for draw in prepared {
        append_meshes(out, structure, draw, true)?;
    }
    Ok(Some((lowest, spec.top)))
}

fn transform_volumes(volumes: &[Volume], instances: &[Instance]) -> Vec<Volume> {
    let mut transformed = Vec::with_capacity(volumes.len() * instances.len());
    for instance in instances {
        let [a, b, c, d] = instance.basis.map(f64::from);
        let [ox, oy] = instance.offset.map(f64::from);
        for volume in volumes {
            transformed.push(Volume {
                footprint: volume
                    .footprint
                    .iter()
                    .map(|triangle| {
                        triangle.map(|p| DVec2::new(a * p.x + c * p.y + ox, b * p.x + d * p.y + oy))
                    })
                    .collect(),
                bottom: volume.bottom,
                top: volume.top,
            });
        }
    }
    transformed
}

fn mesh_volumes(volumes: &[Volume], repair_overlaps: bool) -> Result<Vec<HeightMesh>> {
    let mut grouped: BTreeMap<(u32, u32), Vec<Triangle>> = BTreeMap::new();
    for volume in volumes {
        grouped
            .entry((volume.bottom.to_bits(), volume.top.to_bits()))
            .or_default()
            .extend_from_slice(&volume.footprint);
    }
    let mut meshes = Vec::with_capacity(grouped.len());
    for ((bottom, top), triangles) in grouped {
        if triangles.is_empty() {
            continue;
        }
        let faces = if repair_overlaps {
            extrude_triangles(triangles.iter().copied()).or_else(|_| {
                let contours: Vec<_> = triangles.into_iter().map(|t| t.to_vec()).collect();
                Tessellator::new()?.extrude(&contours, DVec2::ZERO, true)
            })?
        } else {
            extrude_triangles(triangles)?
        };
        if faces.is_empty() {
            continue;
        }
        meshes.push(HeightMesh {
            bottom: f32::from_bits(bottom),
            top: f32::from_bits(top),
            faces,
        });
    }
    Ok(meshes)
}

fn append_volumes(out: &mut PhysicalScene, structure: usize, volumes: Vec<Volume>, contact: bool) -> Result<()> {
    let meshes = mesh_volumes(&volumes, false)?;
    append_meshes(
        out,
        structure,
        PreparedDraw {
            meshes,
            placement: Placement::Identity,
        },
        contact,
    )
}

// Keep the expensive extrusion batched by height. Partition its triangle
// soup into electrically independent ranges only after meshing. XY identity
// intentionally ignores Z: all faces of a vertical contact share a footprint.
fn contact_components(faces: Vec<FaceVertex>) -> Vec<Vec<FaceVertex>> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let count = faces.len() / 3;
    debug_assert_eq!(faces.len() % 3, 0);
    let mut parent: Vec<_> = (0..count).collect();
    let mut points = HashMap::new();
    for (i, triangle) in faces.chunks_exact(3).enumerate() {
        for face in triangle {
            let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
            let key = (bits(face.point.x), bits(face.point.y));
            if let Some(&j) = points.get(&key) {
                let a = root(&mut parent, i);
                let b = root(&mut parent, j);
                parent[a] = b;
            } else {
                points.insert(key, i);
            }
        }
    }
    let mut groups = BTreeMap::<usize, Vec<FaceVertex>>::new();
    for (i, face) in faces.into_iter().enumerate() {
        groups.entry(root(&mut parent, i / 3)).or_default().push(face);
    }
    groups.into_values().collect()
}

fn append_meshes(out: &mut PhysicalScene, structure: usize, draw: PreparedDraw, contact: bool) -> Result<()> {
    let style = &out.structures[structure];
    let bottom = style.bottom;
    let height = style.top - bottom;
    let mut placed_parts = Vec::new();
    for mesh in draw.meshes {
        let mut parts = Vec::new();
        let mut low = DVec2::splat(f64::INFINITY);
        let mut high = DVec2::splat(f64::NEG_INFINITY);
        let components = if contact && out.connections.iter().any(|p| p.contains(&structure)) {
            contact_components(mesh.faces)
        } else { vec![mesh.faces] };
        for component in components {
            let start = u32::try_from(out.indices.len())?;
            for face in component {
            if matches!(draw.placement, Placement::Identity) {
                low = low.min(face.point);
                high = high.max(face.point);
            }
            out.vertices.push(Vertex {
                position: [
                    face.point.x as f32,
                    face.point.y as f32,
                    ((if face.top { mesh.top } else { mesh.bottom }) - bottom) / height,
                ],
                normal: face.normal.to_array(),
                layer: structure as u32,
            });
            out.indices.push(u32::try_from(out.vertices.len() - 1)?);
        }
            parts.push(LayerDraw {
                layer: structure,
                indices: start..u32::try_from(out.indices.len())?,
            });
        }
        match &draw.placement {
            Placement::Instances { .. } => placed_parts.extend(parts),
            Placement::Identity => {
                let first = u32::try_from(out.instances.len())?;
                out.instances.push(Instance {
                    basis: [1.0, 0.0, 0.0, 1.0],
                    offset: [0.0, 0.0],
                    bounds: [low.x as f32, low.y as f32, high.x as f32, high.y as f32],
                });
                out.draws.push(Draw {
                    layers: parts,
                    instances: first..first + 1,
                    reflected: false,
                });
            }
        }
    }
    if let Placement::Instances { range, reflected } = draw.placement
        && !placed_parts.is_empty()
    {
        out.draws.push(Draw {
            layers: placed_parts,
            instances: range,
            reflected,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky130_definition_constructs_fixture() {
        let library =
            crate::gds::Library::open(std::path::Path::new("tests/fixtures/layout.gds")).unwrap();
        let raw = Scene::build(&library, *library.roots().last().unwrap()).unwrap();
        let tech =
            crate::technology::Technology::load(std::path::Path::new("pdk/sky130.toml")).unwrap();
        let physical = PhysicalScene::build(&raw, &tech, false).unwrap();
        assert!(physical.structures.iter().any(|s| s.id == "substrate"));
        assert!(!physical.draws.is_empty());
        for draw in &physical.draws {
            for instance in
                &physical.instances[draw.instances.start as usize..draw.instances.end as usize]
            {
                let [a, b, c, d] = instance.basis;
                let [ox, oy] = instance.offset;
                for part in &draw.layers {
                    let style = &physical.structures[part.layer];
                    for indices in physical.indices
                        [part.indices.start as usize..part.indices.end as usize]
                        .chunks_exact(3)
                    {
                        let vertices = [
                            physical.vertices[indices[0] as usize],
                            physical.vertices[indices[1] as usize],
                            physical.vertices[indices[2] as usize],
                        ];
                        let point = |v: Vertex| {
                            glam::Vec3::new(
                                a * v.position[0] + c * v.position[1] + ox,
                                b * v.position[0] + d * v.position[1] + oy,
                                style.bottom + v.position[2] * (style.top - style.bottom),
                            )
                        };
                        let p = vertices.map(point);
                        let cross = (p[1] - p[0]).cross(p[2] - p[0]);
                        if cross.length_squared() < 1e-12 {
                            continue;
                        }
                        let normal = vertices[0].normal;
                        let transformed = glam::Vec3::new(
                            a * normal[0] + c * normal[1],
                            b * normal[0] + d * normal[1],
                            normal[2],
                        );
                        let facing = if draw.reflected { -1.0 } else { 1.0 };
                        assert!(
                            cross.dot(transformed) * facing > 0.0,
                            "Inward triangle in structure {}",
                            style.id
                        );
                    }
                }
            }
        }
    }
    use crate::{gds::Library, technology::Technology};

    #[test]
    fn generated_definition_uses_the_physical_geometry_pipeline() {
        let library = Library::open(std::path::Path::new("tests/fixtures/layout.gds")).unwrap();
        let raw = Scene::build(&library, *library.roots().last().unwrap()).unwrap();
        let technology =
            Technology::synthetic(&raw.layers, raw.bounds_microns.max_element()).unwrap();
        let physical = PhysicalScene::build(&raw, &technology, true).unwrap();
        assert_eq!(physical.structures.len(), raw.layers.len());
        assert_eq!(physical.draws.len(), raw.draws.len());
        assert_eq!(physical.instances.len(), raw.instances.len());
        assert!(physical.draws.iter().all(|draw| !draw.layers.is_empty()));
        assert!(physical.illustrative);

        let mut definition = technology.definition;
        let mut duplicate = definition.structures[0].clone();
        duplicate.id = "another_structure_from_the_same_mask".into();
        definition.structures.push(duplicate);
        let doubled = PhysicalScene::build(&raw, &definition.validate().unwrap(), true).unwrap();
        assert!(
            doubled
                .draws
                .iter()
                .flat_map(|draw| &draw.layers)
                .any(|part| {
                    part.layer == doubled.structures.len() - 1
                        && part.indices.start < part.indices.end
                })
        );
    }

    #[test]
    fn repeated_contacts_share_cell_geometry() {
        let triangle = |layer| {
            [
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 0.0, 1.0],
                    layer,
                },
                Vertex {
                    position: [1.0, 0.0, 1.0],
                    normal: [0.0, 0.0, 1.0],
                    layer,
                },
                Vertex {
                    position: [0.0, 1.0, 1.0],
                    normal: [0.0, 0.0, 1.0],
                    layer,
                },
            ]
        };
        let raw = Scene {
            vertices: triangle(0).into_iter().chain(triangle(1)).collect(),
            indices: vec![0, 1, 2, 3, 4, 5],
            instances: [0.0, 4.0]
                .map(|x| Instance {
                    basis: [1.0, 0.0, 0.0, 1.0],
                    offset: [x, 0.0],
                    bounds: [x, 0.0, x + 1.0, 1.0],
                })
                .to_vec(),
            draws: vec![Draw {
                layers: vec![
                    LayerDraw {
                        layer: 0,
                        indices: 0..3,
                    },
                    LayerDraw {
                        layer: 1,
                        indices: 3..6,
                    },
                ],
                instances: 0..2,
                reflected: false,
            }],
            layers: vec![
                Layer {
                    number: 1,
                    datatype: 0,
                },
                Layer {
                    number: 2,
                    datatype: 0,
                },
            ],
            top: "test".into(),
            bounds_microns: DVec2::splat(100.0),
        };
        let tech = Technology::from_toml(
            r#"
name = "test"
[[masks]]
id = "landing"
gds = [1, 0]
[[masks]]
id = "contact"
gds = [2, 0]
[[materials]]
id = "solid"
color = [1.0, 1.0, 1.0]
opacity = 1.0
[[structures]]
id = "landing"
name = "Landing"
material = "solid"
footprint = { op = "mask", mask = "landing" }
height = { kind = "fixed", bottom_um = 0.0, top_um = 1.0 }
[[structures]]
id = "contact"
name = "Contact"
material = "solid"
footprint = { op = "mask", mask = "contact" }
height = { kind = "contact", top = { kind = "absolute", z_um = 2.0 }, land_on = ["landing"] }
"#,
        )
        .unwrap();
        let physical = PhysicalScene::build(&raw, &tech, false).unwrap();
        assert_eq!(physical.instances.len(), 2);
        assert_eq!(physical.draws.len(), 1);
        assert_eq!(physical.draws[0].layers.len(), 2);
        let contact_draw = physical
            .draws
            .iter()
            .find(|draw| draw.layers[0].layer == 1)
            .unwrap();
        assert_eq!(contact_draw.instances, 0..2);
        assert_eq!(physical.structures[1].bottom, 1.0);
        assert_eq!(physical.structures[1].top, 2.0);
    }

    #[test]
    fn boolean_triangles_have_expected_areas() {
        let a = vec![[DVec2::ZERO, DVec2::new(2.0, 0.0), DVec2::new(0.0, 2.0)]];
        let b = vec![[
            DVec2::new(1.0, 0.0),
            DVec2::new(3.0, 0.0),
            DVec2::new(1.0, 2.0),
        ]];
        let sum =
            |triangles: Vec<Triangle>| triangles.into_iter().map(|t| area(t).abs()).sum::<f64>();
        assert!((sum(intersection(a.clone(), b.clone())) - 0.5).abs() < 1e-8);
        assert!((sum(difference(a.clone(), b.clone())) - 1.5).abs() < 1e-8);
        assert!((sum(union(a, b)) - 3.5).abs() < 1e-8);
    }

    #[test]
    fn contacts_land_on_the_surface_under_each_region() {
        let rectangle = |x0: f64, x1: f64| {
            vec![
                [
                    DVec2::new(x0, 0.0),
                    DVec2::new(x1, 0.0),
                    DVec2::new(x1, 1.0),
                ],
                [
                    DVec2::new(x0, 0.0),
                    DVec2::new(x1, 1.0),
                    DVec2::new(x0, 1.0),
                ],
            ]
        };
        let built = vec![
            Some(Built {
                footprint: rectangle(0.0, 1.0),
                bottom: 0.0,
                top: 1.0,
            }),
            Some(Built {
                footprint: rectangle(1.0, 2.0),
                bottom: 0.0,
                top: 2.0,
            }),
        ];
        let names = HashMap::from([("diff", 0), ("poly", 1)]);
        let volumes = contact_volumes(
            &rectangle(0.0, 2.0),
            3.0,
            &["poly".into(), "diff".into()],
            None,
            1.0,
            &built,
            &names,
        )
        .unwrap();
        let covered = |bottom: f32| {
            volumes
                .iter()
                .filter(|v| v.bottom == bottom)
                .flat_map(|v| &v.footprint)
                .map(|&t| area(t).abs())
                .sum::<f64>()
        };
        assert!(
            (covered(1.0) - 1.0).abs() < 1e-8,
            "diff area {}",
            covered(1.0)
        );
        assert!(
            (covered(2.0) - 1.0).abs() < 1e-8,
            "poly area {}",
            covered(2.0)
        );
    }
}
