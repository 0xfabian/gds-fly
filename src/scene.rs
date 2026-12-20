//! Convert a layout hierarchy into instanced render geometry.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    hash::{Hash, Hasher},
    ops::Range,
};

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat2, DVec2, I64Vec2};

use crate::{
    gds::{Geometry, Layer, Library, PathEnds, Reference},
    tessellator::Tessellator,
};

pub const WORLD_SPAN: f64 = 100.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
    pub basis: [f32; 4],
    pub offset: [f32; 2],
    pub bounds: [f32; 4],
}

#[derive(Clone)]
pub struct LayerDraw {
    pub layer: usize,
    pub indices: Range<u32>,
}

#[derive(Clone)]
pub struct Draw {
    pub layers: Vec<LayerDraw>,
    pub instances: Range<u32>,
    pub reflected: bool,
}

pub struct Scene {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub instances: Vec<Instance>,
    pub draws: Vec<Draw>,
    pub layers: Vec<Layer>,
    pub top: String,
    pub bounds_microns: DVec2,
}

struct Bounds {
    low: DVec2,
    high: DVec2,
}

impl Bounds {
    fn empty() -> Self {
        Self {
            low: DVec2::splat(f64::INFINITY),
            high: DVec2::splat(f64::NEG_INFINITY),
        }
    }

    fn include(&mut self, point: DVec2) {
        self.low = self.low.min(point);
        self.high = self.high.max(point);
    }
}

#[derive(Clone, Copy)]
struct Placement {
    offset: DVec2,
    angle: f64,
    scale: f64,
    reflected: bool,
}

impl Placement {
    fn basis(self) -> DMat2 {
        let (s, c) = self.angle.sin_cos();
        let y = if self.reflected {
            DVec2::new(s, -c)
        } else {
            DVec2::new(-s, c)
        };
        DMat2::from_cols(DVec2::new(c, s), y) * self.scale
    }

    fn child(self, reference: &Reference) -> Self {
        let transform = reference.transform;
        let angle = transform.angle_degrees.rem_euclid(360.0).to_radians();
        // Reflection reverses a relative child rotation. An absolute angle
        // supplies the final rotation independently of the containing cell.
        let angle = if transform.absolute_angle {
            angle
        } else {
            self.angle + if self.reflected { -angle } else { angle }
        };
        Self {
            offset: self.offset + self.basis() * point(reference.origin),
            angle,
            scale: transform.magnification
                * if transform.absolute_magnification {
                    1.0
                } else {
                    self.scale
                },
            reflected: self.reflected ^ transform.reflected,
        }
    }
}

fn point(value: I64Vec2) -> DVec2 {
    DVec2::new(value.x as f64, value.y as f64)
}

fn raw_points(geometry: &Geometry) -> &[I64Vec2] {
    match geometry {
        Geometry::Boundary(points) | Geometry::Box(points) | Geometry::Path { points, .. } => {
            points
        }
    }
}

struct Hierarchy<'a> {
    library: &'a Library,
    absolute_width: Vec<bool>,
    visiting: Vec<bool>,
    groups: BTreeMap<(usize, u64), Vec<Placement>>,
    placements: usize,
}

impl Hierarchy<'_> {
    fn visit(&mut self, index: usize, placement: Placement, depth: usize) -> Result<()> {
        ensure!(
            depth <= 256 && !self.visiting[index],
            "Cyclic or excessively deep cell hierarchy"
        );
        ensure!(
            (1e-30..=1e30).contains(&placement.scale) && placement.offset.is_finite(),
            "Cell transform exceeds the supported numeric range"
        );
        self.placements += 1;
        ensure!(
            self.placements <= 4_000_000,
            "Layout exceeds four million cell placements"
        );
        self.visiting[index] = true;
        let cell = &self.library.cells()[index];
        if !cell.shapes.is_empty() {
            let mesh_scale = if self.absolute_width[index] {
                placement.scale
            } else {
                1.0
            };
            self.groups
                .entry((index, mesh_scale.to_bits()))
                .or_default()
                .push(placement);
        }
        let basis = placement.basis();
        for reference in &cell.references {
            let target = self
                .library
                .cell_index(&reference.target)
                .context("Unresolved cell reference")?;
            let child = placement.child(reference);
            if let Some(array) = &reference.array {
                let origin = point(reference.origin);
                let column =
                    basis * (point(array.column_endpoint) - origin) / f64::from(array.columns);
                let row = basis * (point(array.row_endpoint) - origin) / f64::from(array.rows);
                for y in 0..array.rows {
                    for x in 0..array.columns {
                        self.visit(
                            target,
                            Placement {
                                offset: child.offset + f64::from(x) * column + f64::from(y) * row,
                                ..child
                            },
                            depth + 1,
                        )?;
                    }
                }
            } else {
                self.visit(target, child, depth + 1)?;
            }
        }
        self.visiting[index] = false;
        Ok(())
    }
}

fn contours(geometry: &Geometry, scale: f64) -> Vec<Vec<DVec2>> {
    let mut points: Vec<_> = raw_points(geometry).iter().copied().map(point).collect();
    points.dedup();
    let Geometry::Path { width, ends, .. } = geometry else {
        if points.first() == points.last() {
            points.pop();
        }
        return vec![points];
    };
    let radius = f64::from(*width).abs() / if *width < 0 { 2.0 * scale } else { 2.0 };
    if points.len() < 2 || radius == 0.0 {
        return Vec::new();
    }
    let dirs: Vec<_> = points
        .windows(2)
        .map(|p| (p[1] - p[0]).normalize())
        .collect();
    let (begin, end) = match *ends {
        PathEnds::Square => (radius, radius),
        PathEnds::Custom { start, end } => (f64::from(start), f64::from(end)),
        _ => (0.0, 0.0),
    };
    points[0] -= dirs[0] * begin;
    let last = points.len() - 1;
    points[last] += dirs[last - 1] * end;
    let mut rings = Vec::new();
    for (segment, direction) in points.windows(2).zip(&dirs) {
        let n = direction.perp() * radius;
        let [a, b] = [segment[0], segment[1]];
        rings.push(vec![a - n, b - n, b + n, a + n]);
    }
    for (i, pair) in dirs.windows(2).enumerate() {
        let turn = pair[0].perp_dot(pair[1]);
        if turn.abs() < 1e-10 {
            continue;
        }
        let side = -turn.signum();
        let a = pair[0].perp() * side * radius;
        let b = pair[1].perp() * side * radius;
        let p = points[i + 1];
        let mut ring = vec![p, p + a];
        let denominator = 1.0 + pair[0].dot(pair[1]);
        if denominator > 0.02 {
            ring.push(p + (a + b) / denominator);
        }
        ring.push(p + b);
        if turn < 0.0 {
            ring.reverse();
        }
        rings.push(ring);
    }
    if matches!(ends, PathEnds::Round) {
        for center in [points[0], points[last]] {
            rings.push(
                (0..32)
                    .map(|i| {
                        let angle = std::f64::consts::TAU * f64::from(i) / 32.0;
                        center + DVec2::from_angle(angle) * radius
                    })
                    .collect(),
            );
        }
    }
    rings
}

fn rectangle(geometry: &Geometry) -> Option<(DVec2, DVec2)> {
    let (Geometry::Boundary(points) | Geometry::Box(points)) = geometry else {
        return None;
    };
    let &[a, b, c, d, end] = points.as_slice() else {
        return None;
    };
    if end != a || a.x == c.x || a.y == c.y {
        return None;
    }
    let horizontal = b == I64Vec2::new(c.x, a.y) && d == I64Vec2::new(a.x, c.y);
    let vertical = d == I64Vec2::new(c.x, a.y) && b == I64Vec2::new(a.x, c.y);
    (horizontal || vertical).then(|| (point(a.min(c)), point(a.max(c))))
}

fn append_box(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    a: DVec2,
    b: DVec2,
    layer: usize,
) -> Result<()> {
    let start = u32::try_from(vertices.len())?;
    ensure!(start <= u32::MAX - 24, "Layout mesh exceeds index range");
    let [x0, y0] = a.as_vec2().to_array();
    let [x1, y1] = b.as_vec2().to_array();
    let corners = [
        [x0, y0, 0.0],
        [x1, y0, 0.0],
        [x1, y1, 0.0],
        [x0, y1, 0.0],
        [x0, y0, 1.0],
        [x1, y0, 1.0],
        [x1, y1, 1.0],
        [x0, y1, 1.0],
    ];
    let faces = [
        ([0, 3, 2, 1], [0.0, 0.0, -1.0]),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0]),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0]),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0]),
    ];
    for (i, (face, normal)) in faces.into_iter().enumerate() {
        vertices.extend(face.map(|corner| Vertex {
            position: corners[corner],
            normal,
            layer: layer as u32,
        }));
        let base = start + i as u32 * 4;
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Ok(())
}

struct Mesh {
    anchor: DVec2,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    layer_draws: Vec<LayerDraw>,
    placements: Vec<Placement>,
}

impl Scene {
    /// Bounds of currently visible GDS geometry after all cell placements.
    pub fn visible_bounds(&self, visible: &[bool]) -> Option<(DVec2, DVec2)> {
        let mut footprint = Bounds::empty();
        for draw in &self.draws {
            for part in &draw.layers {
                if !visible.get(part.layer).copied().unwrap_or(false) {
                    continue;
                }
                let mut local = Bounds::empty();
                for &index in &self.indices[part.indices.start as usize..part.indices.end as usize]
                {
                    let [x, y, _] = self.vertices[index as usize].position;
                    local.include(DVec2::new(f64::from(x), f64::from(y)));
                }
                if !local.low.x.is_finite() {
                    continue;
                }
                for instance in
                    &self.instances[draw.instances.start as usize..draw.instances.end as usize]
                {
                    let [a, b, c, d] = instance.basis;
                    let [ox, oy] = instance.offset;
                    for x in [local.low.x, local.high.x] {
                        for y in [local.low.y, local.high.y] {
                            footprint.include(DVec2::new(
                                f64::from(a) * x + f64::from(c) * y + f64::from(ox),
                                f64::from(b) * x + f64::from(d) * y + f64::from(oy),
                            ));
                        }
                    }
                }
            }
        }
        if !footprint.low.x.is_finite() {
            None
        } else {
            Some((footprint.low, footprint.high))
        }
    }

    pub fn build(library: &Library, top: usize) -> Result<Self> {
        let top_name = library
            .cells()
            .get(top)
            .context("Invalid root cell index")?
            .name
            .clone();
        let mut hierarchy = Hierarchy {
            library,
            absolute_width: library
                .cells()
                .iter()
                .map(|cell| {
                    cell.shapes.iter().any(
                        |shape| matches!(shape.geometry, Geometry::Path { width, .. } if width < 0),
                    )
                })
                .collect(),
            visiting: vec![false; library.cells().len()],
            groups: BTreeMap::new(),
            placements: 0,
        };
        hierarchy.visit(
            top,
            Placement {
                offset: DVec2::ZERO,
                angle: 0.0,
                scale: 1.0,
                reflected: false,
            },
            0,
        )?;
        let layers: Vec<_> = hierarchy
            .groups
            .keys()
            .flat_map(|&(cell, _)| {
                library.cells()[cell]
                    .shapes
                    .iter()
                    .filter(|s| !matches!(s.geometry, Geometry::Path { width: 0, .. }))
                    .map(|s| s.layer)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        ensure!(!layers.is_empty(), "Selected cell has no drawable geometry");

        let mut tessellator = Tessellator::new()?;
        let mut world = Bounds::empty();
        let mut meshes = Vec::new();
        for ((index, scale), placements) in hierarchy.groups {
            let cell = &library.cells()[index];
            let mut original = Bounds::empty();
            for shape in &cell.shapes {
                for &p in raw_points(&shape.geometry) {
                    original.include(point(p));
                }
            }
            let anchor = (original.low + original.high) * 0.5;
            let mut local = Bounds::empty();
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut layer_draws: Vec<LayerDraw> = Vec::new();
            let mut remap = HashMap::new();
            let mut shapes: Vec<_> = cell.shapes.iter().collect();
            shapes.sort_unstable_by_key(|shape| shape.layer);
            for shape in shapes {
                if matches!(shape.geometry, Geometry::Path { width: 0, .. }) {
                    continue;
                }
                let layer = layers
                    .binary_search(&shape.layer)
                    .expect("layer gathered from all meshes");
                let start = u32::try_from(indices.len())?;
                if let Some((low, high)) = rectangle(&shape.geometry) {
                    let low = low - anchor;
                    let high = high - anchor;
                    local.include(low);
                    local.include(high);
                    append_box(&mut vertices, &mut indices, low, high, layer)?;
                } else {
                    let rings = contours(&shape.geometry, f64::from_bits(scale));
                    if rings.is_empty() {
                        continue;
                    }
                    let faces = tessellator
                        .extrude(
                            &rings,
                            anchor,
                            matches!(shape.geometry, Geometry::Path { .. }),
                        )
                        .with_context(|| {
                            format!(
                                "Cell {}, layer {}/{}",
                                cell.name, shape.layer.number, shape.layer.datatype
                            )
                        })?;
                    remap.clear();
                    for v in faces {
                        local.include(v.point);
                        let vertex = Vertex {
                            position: [
                                v.point.x as f32,
                                v.point.y as f32,
                                if v.top { 1.0 } else { 0.0 },
                            ],
                            normal: v.normal.to_array(),
                            layer: layer as u32,
                        };
                        let key = [vertex.position, vertex.normal]
                            .map(|vec| vec.map(|v| if v == 0.0 { 0 } else { v.to_bits() }));
                        let vertex_index = match remap.entry(key) {
                            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                let index = u32::try_from(vertices.len())?;
                                vertices.push(vertex);
                                *entry.insert(index)
                            }
                        };
                        indices.push(vertex_index);
                    }
                    if indices.len() == start as usize {
                        eprintln!(
                            "Empty extrusion: cell {}, layer {}/{}",
                            cell.name, shape.layer.number, shape.layer.datatype
                        );
                        continue;
                    }
                }
                let end = u32::try_from(indices.len())?;
                if let Some(draw) = layer_draws.last_mut().filter(|draw| draw.layer == layer) {
                    draw.indices.end = end;
                } else {
                    layer_draws.push(LayerDraw {
                        layer,
                        indices: start..end,
                    });
                }
            }
            if vertices.is_empty() {
                continue;
            }
            for placement in &placements {
                let basis = placement.basis();
                for y in [local.low.y, local.high.y] {
                    for x in [local.low.x, local.high.x] {
                        world.include(placement.offset + basis * (anchor + DVec2::new(x, y)));
                    }
                }
            }
            meshes.push(Mesh {
                anchor,
                vertices,
                indices,
                layer_draws,
                placements,
            });
        }
        // Cells can contain identical geometry even when the GDS hierarchy names differ.
        // Group those meshes so the GPU draws each unique mesh with one instance range.
        let mut unique: Vec<Mesh> = Vec::new();
        let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
        for mesh in meshes {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            bytemuck::cast_slice::<Vertex, u8>(&mesh.vertices).hash(&mut hasher);
            mesh.indices.hash(&mut hasher);
            for draw in &mesh.layer_draws {
                draw.layer.hash(&mut hasher);
                draw.indices.start.hash(&mut hasher);
                draw.indices.end.hash(&mut hasher);
            }
            let hash = hasher.finish();
            let match_index = buckets.get(&hash).and_then(|candidates| {
                candidates.iter().copied().find(|&index| {
                    let other = &unique[index];
                    bytemuck::cast_slice::<Vertex, u8>(&mesh.vertices)
                        == bytemuck::cast_slice::<Vertex, u8>(&other.vertices)
                        && mesh.indices == other.indices
                        && mesh
                            .layer_draws
                            .iter()
                            .map(|d| (d.layer, d.indices.clone()))
                            .eq(other
                                .layer_draws
                                .iter()
                                .map(|d| (d.layer, d.indices.clone())))
                })
            });
            if let Some(index) = match_index {
                let anchor = unique[index].anchor;
                unique[index]
                    .placements
                    .extend(mesh.placements.into_iter().map(|mut placement| {
                        placement.offset += placement.basis() * (mesh.anchor - anchor);
                        placement
                    }));
            } else {
                buckets.entry(hash).or_default().push(unique.len());
                unique.push(mesh);
            }
        }
        let meshes = unique;
        let dimensions = world.high - world.low;
        let span = dimensions.max_element();
        ensure!(
            span.is_finite() && span > 0.0,
            "Selected cell has no drawable geometry"
        );
        let center = world.low + dimensions * 0.5;
        let unit = WORLD_SPAN / span;
        let mut scene = Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            instances: Vec::new(),
            draws: Vec::new(),
            layers,
            top: top_name,
            bounds_microns: dimensions * library.units.meters_per_database * 1e6,
        };
        for mesh in meshes {
            let from_vertex = u32::try_from(scene.vertices.len())?;
            let from_index = u32::try_from(scene.indices.len())?;
            u32::try_from(scene.vertices.len() + mesh.vertices.len())?;
            u32::try_from(scene.indices.len() + mesh.indices.len())?;
            let bounds = mesh.vertices.iter().fold(
                [
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ],
                |mut b, vertex| {
                    b[0] = b[0].min(vertex.position[0]);
                    b[1] = b[1].min(vertex.position[1]);
                    b[2] = b[2].max(vertex.position[0]);
                    b[3] = b[3].max(vertex.position[1]);
                    b
                },
            );
            scene.vertices.extend(mesh.vertices);
            scene
                .indices
                .extend(mesh.indices.into_iter().map(|index| index + from_vertex));
            let layers_for_draw: Vec<_> = mesh
                .layer_draws
                .into_iter()
                .map(|draw| LayerDraw {
                    layer: draw.layer,
                    indices: draw.indices.start + from_index..draw.indices.end + from_index,
                })
                .collect();
            for reflected in [false, true] {
                let from_instance = u32::try_from(scene.instances.len())?;
                for placement in mesh.placements.iter().filter(|p| p.reflected == reflected) {
                    let basis = placement.basis();
                    scene.instances.push(Instance {
                        basis: (basis * unit).as_mat2().to_cols_array(),
                        bounds,
                        offset: ((placement.offset + basis * mesh.anchor - center) * unit)
                            .as_vec2()
                            .to_array(),
                    });
                }
                if from_instance < scene.instances.len() as u32 {
                    scene.draws.push(Draw {
                        layers: layers_for_draw.clone(),
                        instances: from_instance..u32::try_from(scene.instances.len())?,
                        reflected,
                    });
                }
            }
        }
        Ok(scene)
    }
}
