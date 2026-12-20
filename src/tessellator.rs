//! The GLU tessellator runs on the CPU and needs no OpenGL context.

use std::{collections::HashMap, ffi::c_void, ptr::NonNull};

use anyhow::{Context, Result, ensure};
use glam::{DVec2, Vec3};

const BEGIN_DATA: u32 = 100106;
const VERTEX_DATA: u32 = 100107;
const END_DATA: u32 = 100108;
const ERROR_DATA: u32 = 100109;
const COMBINE_DATA: u32 = 100111;
const WINDING_RULE: u32 = 100140;
const WINDING_ODD: f64 = 100130.0;
const WINDING_NONZERO: f64 = 100131.0;

const TRIANGLES: u32 = 0x0004;
const TRIANGLE_STRIP: u32 = 0x0005;
const TRIANGLE_FAN: u32 = 0x0006;

type Callback = unsafe extern "system" fn();

#[link(name = "GLU")]
unsafe extern "system" {
    fn gluNewTess() -> *mut c_void;
    fn gluDeleteTess(tess: *mut c_void);
    fn gluTessNormal(tess: *mut c_void, x: f64, y: f64, z: f64);
    fn gluTessProperty(tess: *mut c_void, name: u32, value: f64);
    fn gluTessCallback(tess: *mut c_void, event: u32, callback: Callback);
    fn gluTessBeginPolygon(tess: *mut c_void, user: *mut c_void);
    fn gluTessEndPolygon(tess: *mut c_void);
    fn gluTessBeginContour(tess: *mut c_void);
    fn gluTessEndContour(tess: *mut c_void);
    fn gluTessVertex(tess: *mut c_void, coords: *const f64, data: *mut c_void);
}

pub struct FaceVertex {
    pub point: DVec2,
    pub top: bool,
    pub normal: Vec3,
}

pub struct Tessellator(NonNull<c_void>);

struct Output {
    // GLU borrows the coordinates until gluTessEndPolygon returns. Moving Box
    // handles during a Vec reallocation leaves their contents in place.
    #[allow(clippy::vec_box)]
    combined: Vec<Box<[f64; 3]>>,
    triangles: Vec<[DVec2; 3]>,
    primitive: Vec<DVec2>,
    mode: u32,
    invalid_primitive: bool,
    error: Option<u32>,
}

unsafe extern "system" fn begin(mode: u32, data: *mut Output) {
    let output = unsafe { &mut *data };
    output.mode = mode;
    output.primitive.clear();
}

unsafe extern "system" fn end(data: *mut Output) {
    let output = unsafe { &mut *data };
    let points = &output.primitive;
    match output.mode {
        TRIANGLES => {
            if points.len() % 3 != 0 {
                output.invalid_primitive = true;
            }
            for p in points.chunks_exact(3) {
                output.triangles.push([p[0], p[1], p[2]]);
            }
        }
        TRIANGLE_STRIP => {
            for (i, p) in points.windows(3).enumerate() {
                // A strip reverses winding every other triangle.
                // Preserve this winding even for collinear triangles.
                output.triangles.push(if i % 2 == 0 {
                    [p[0], p[1], p[2]]
                } else {
                    [p[1], p[0], p[2]]
                });
            }
        }
        TRIANGLE_FAN => {
            if let Some((&first, rest)) = points.split_first() {
                for p in rest.windows(2) {
                    output.triangles.push([first, p[0], p[1]]);
                }
            }
        }
        _ => output.invalid_primitive = true,
    }
    output.primitive.clear();
}

unsafe extern "system" fn error(code: u32, data: *mut Output) {
    unsafe { (*data).error = Some(code) };
}

unsafe extern "system" fn combine(
    coords: *const [f64; 3],
    _: *const *mut c_void,
    _: *const f32,
    vertex: *mut *mut c_void,
    data: *mut Output,
) {
    let output = unsafe { &mut *data };
    let mut point = Box::new(unsafe { *coords });
    unsafe { *vertex = point.as_mut_ptr().cast() };
    output.combined.push(point);
}

unsafe extern "system" fn vertex(coords: *const [f64; 3], data: *mut Output) {
    let output = unsafe { &mut *data };
    let [x, y, _] = unsafe { *coords };
    output.primitive.push(DVec2::new(x, y));
}

// Exact coordinate keys, not epsilon welding: different GDS features may be
// very close together. Canonicalize signed zero so +0 and -0 match.
type PointKey = [u64; 2];
type EdgeKey = (PointKey, PointKey);

fn point_key(p: DVec2) -> PointKey {
    p.to_array().map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}

struct Edge {
    from: DVec2,
    to: DVec2,
    balance: i32,
}

fn emit_triangle(vertices: &mut Vec<FaceVertex>, points: [DVec2; 3], top: bool, normal: Vec3) {
    vertices.extend(points.map(|point| FaceVertex { point, top, normal }));
}

/// Extrude a triangulated region, independent of GLU and GDS layers.
/// Keep the original winding of collinear triangles for boundary topology.
pub(crate) fn extrude_triangles(
    triangles: impl IntoIterator<Item = [DVec2; 3]>,
) -> Result<Vec<FaceVertex>> {
    let triangles = triangles.into_iter();
    let count = triangles.size_hint().0;
    let mut vertices = Vec::with_capacity(count * 6);
    let mut lookup: HashMap<EdgeKey, usize> = HashMap::with_capacity(count);
    // Keep insertion order so identical meshes produce identical vertex/index
    // buffers, regardless of HashMap's randomized iteration order.
    let mut edges: Vec<Edge> = Vec::new();

    for mut triangle in triangles {
        ensure!(
            triangle.iter().all(|p| p.is_finite()),
            "Non-finite tessellated vertex"
        );
        let [a, b, c] = triangle;
        let orientation = (b - a).perp_dot(c - a);
        ensure!(orientation.is_finite(), "Non-finite triangle orientation");
        // GLU may emit clockwise triangles. Boundary edge direction must
        // match the corrected cap winding or the side walls face inward.
        if orientation < 0.0 {
            triangle.swap(1, 2);
        }
        // Do NOT discard collinear triangles before recording their edges.
        // GLU may use one to connect a short edge to a longer collinear edge.
        // Such triangles need no cap geometry but carry boundary topology.
        for i in 0..3 {
            let from = triangle[i];
            let to = triangle[(i + 1) % 3];
            let a = point_key(from);
            let b = point_key(to);
            if a == b {
                continue;
            }

            let (key, from, to, direction) = if a < b {
                ((a, b), from, to, 1)
            } else {
                ((b, a), to, from, -1)
            };
            let index = *lookup.entry(key).or_insert_with(|| {
                let index = edges.len();
                edges.push(Edge {
                    from,
                    to,
                    balance: 0,
                });
                index
            });
            edges[index].balance += direction;
        }

        if orientation != 0.0 {
            emit_triangle(&mut vertices, triangle, true, Vec3::Z);
            let [a, b, c] = triangle;
            emit_triangle(&mut vertices, [c, b, a], false, Vec3::NEG_Z);
        }
    }

    if vertices.is_empty() {
        return Ok(vertices);
    }

    // Oppositely directed internal edges cancel. The surviving directed
    // boundary edges have solid material on their left, including hole rims.
    for edge in edges {
        let (from, to) = match edge.balance {
            0 => continue,
            1 => (edge.from, edge.to),
            -1 => (edge.to, edge.from),
            _ => anyhow::bail!("Non-manifold tessellation: overlapping directed edges"),
        };
        let direction = to - from;
        let normal = (-direction.perp().normalize()).as_vec2().extend(0.0);
        ensure!(normal.is_finite(), "Invalid side wall normal");

        // One boundary edge = one outward-facing quad = two triangles.
        vertices.extend(
            [
                (from, false),
                (to, false),
                (to, true),
                (from, false),
                (to, true),
                (from, true),
            ]
            .map(|(point, top)| FaceVertex { point, top, normal }),
        );
    }

    debug_assert_eq!(vertices.len() % 3, 0);
    Ok(vertices)
}

impl Tessellator {
    pub fn new() -> Result<Self> {
        let tess =
            Self(NonNull::new(unsafe { gluNewTess() }).context("Allocating GLU tessellator")?);
        let handle = tess.0.as_ptr();
        // GLU exposes an erased function pointer. These signatures match the
        // *_DATA events. GLU may emit triangle lists, strips, or fans;
        // the callbacks only assemble 2D triangles.
        unsafe {
            use std::mem::transmute;
            gluTessNormal(handle, 0.0, 0.0, 1.0);
            gluTessCallback(
                handle,
                BEGIN_DATA,
                transmute::<unsafe extern "system" fn(u32, *mut Output), Callback>(begin),
            );
            gluTessCallback(
                handle,
                END_DATA,
                transmute::<unsafe extern "system" fn(*mut Output), Callback>(end),
            );
            gluTessCallback(
                handle,
                COMBINE_DATA,
                transmute::<
                    unsafe extern "system" fn(
                        *const [f64; 3],
                        *const *mut c_void,
                        *const f32,
                        *mut *mut c_void,
                        *mut Output,
                    ),
                    Callback,
                >(combine),
            );
            gluTessCallback(
                handle,
                ERROR_DATA,
                transmute::<unsafe extern "system" fn(u32, *mut Output), Callback>(error),
            );
            gluTessCallback(
                handle,
                VERTEX_DATA,
                transmute::<unsafe extern "system" fn(*const [f64; 3], *mut Output), Callback>(
                    vertex,
                ),
            );
        }
        Ok(tess)
    }

    pub fn extrude(
        &mut self,
        contours: &[Vec<DVec2>],
        anchor: DVec2,
        stroke: bool,
    ) -> Result<Vec<FaceVertex>> {
        let mut output = Output {
            combined: Vec::new(),
            triangles: Vec::new(),
            primitive: Vec::new(),
            mode: 0,
            invalid_primitive: false,
            error: None,
        };
        let mut points: Vec<_> = contours
            .iter()
            .flatten()
            .map(|&point| {
                let p = point - anchor;
                [p.x, p.y, 0.0]
            })
            .collect();
        ensure!(
            points.iter().flatten().all(|x| x.is_finite()),
            "Non-finite contour coordinate"
        );
        let handle = self.0.as_ptr();
        let mut offset = 0;
        // The contour storage and callback state outlive the GLU polygon call.
        unsafe {
            gluTessProperty(
                handle,
                WINDING_RULE,
                if stroke { WINDING_NONZERO } else { WINDING_ODD },
            );
            gluTessBeginPolygon(handle, (&mut output as *mut Output).cast());
            for contour in contours {
                let range = offset..offset + contour.len();
                offset = range.end;
                if contour.len() < 3 {
                    continue;
                }
                gluTessBeginContour(handle);
                for point in &mut points[range] {
                    let ptr = point.as_mut_ptr();
                    gluTessVertex(handle, ptr, ptr.cast());
                }
                gluTessEndContour(handle);
            }
            gluTessEndPolygon(handle);
        }
        ensure!(
            output.error.is_none(),
            "Tessellating polygon failed with GLU error {:?}",
            output.error
        );
        ensure!(!output.invalid_primitive, "Invalid GLU primitive output");
        extrude_triangles(output.triangles)
    }
}

impl Drop for Tessellator {
    fn drop(&mut self) {
        unsafe { gluDeleteTess(self.0.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(points: &[(f64, f64)]) -> Vec<DVec2> {
        points.iter().map(|&(x, y)| DVec2::new(x, y)).collect()
    }

    fn top_area(faces: &[FaceVertex]) -> f64 {
        faces
            .chunks_exact(3)
            .filter(|t| t[0].normal == Vec3::Z)
            .map(|t| (t[1].point - t[0].point).perp_dot(t[2].point - t[0].point) * 0.5)
            .sum()
    }

    fn wall_edges(faces: &[FaceVertex]) -> Vec<(DVec2, DVec2, Vec3)> {
        faces
            .chunks_exact(3)
            .filter(|t| t[0].normal.z == 0.0 && !t[0].top && !t[1].top && t[2].top)
            .map(|t| (t[0].point, t[1].point, t[0].normal))
            .collect()
    }

    #[test]
    fn square_has_twelve_triangles_and_outward_winding() -> Result<()> {
        let faces = extrude_triangles(vec![
            [DVec2::ZERO, DVec2::X, DVec2::ONE],
            [DVec2::ZERO, DVec2::ONE, DVec2::Y],
        ])?;
        assert_eq!(faces.len(), 36);
        assert_eq!(wall_edges(&faces).len(), 4);
        for triangle in faces.chunks_exact(3) {
            let position = |v: &FaceVertex| {
                Vec3::new(
                    v.point.x as f32,
                    v.point.y as f32,
                    if v.top { 1.0 } else { 0.0 },
                )
            };
            let a = position(&triangle[0]);
            let b = position(&triangle[1]);
            let c = position(&triangle[2]);
            assert!((b - a).cross(c - a).dot(triangle[0].normal) > 0.0);
        }
        Ok(())
    }

    #[test]
    fn clockwise_input_still_produces_outward_walls() -> Result<()> {
        let faces = extrude_triangles(vec![
            [DVec2::ZERO, DVec2::ONE, DVec2::X],
            [DVec2::ZERO, DVec2::Y, DVec2::ONE],
        ])?;
        assert_eq!(wall_edges(&faces).len(), 4);
        for triangle in faces.chunks_exact(3) {
            let position = |v: &FaceVertex| {
                Vec3::new(
                    v.point.x as f32,
                    v.point.y as f32,
                    if v.top { 1.0 } else { 0.0 },
                )
            };
            let a = position(&triangle[0]);
            let b = position(&triangle[1]);
            let c = position(&triangle[2]);
            assert!((b - a).cross(c - a).dot(triangle[0].normal) > 0.0);
        }
        Ok(())
    }

    #[test]
    fn collinear_triangle_must_contribute_boundary_edges() -> Result<()> {
        // The narrow edge (1,3)-(1,5) is shared by the two rectangles.
        // GLU may connect it to (1,3)-(1,8) via a zero-area triangle.
        let contours = [
            ring(&[(0.0, 3.0), (1.0, 3.0), (1.0, 8.0), (0.0, 8.0)]),
            ring(&[(1.0, 1.0), (2.0, 1.0), (2.0, 5.0), (1.0, 5.0)]),
        ];
        let faces = Tessellator::new()?.extrude(&contours, DVec2::ZERO, true)?;
        assert!((top_area(&faces) - 9.0).abs() < 1e-8);
        let walls = wall_edges(&faces);
        let mut recovered_length = 0.0;
        for (a, b, normal) in walls {
            if a.x == 1.0 && b.x == 1.0 {
                let low = a.y.min(b.y);
                let high = a.y.max(b.y);
                assert!(high <= 3.0 || low >= 5.0, "wall on shared interior edge");
                if low >= 5.0 {
                    assert_eq!(normal, Vec3::X);
                    recovered_length += high - low;
                }
            }
        }
        assert!((recovered_length - 3.0).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn hole_has_inner_and_outer_walls() -> Result<()> {
        let contours = [
            ring(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]),
            ring(&[(2.0, 2.0), (2.0, 8.0), (8.0, 8.0), (8.0, 2.0)]),
        ];
        let faces = Tessellator::new()?.extrude(&contours, DVec2::ZERO, false)?;
        assert!((top_area(&faces) - 64.0).abs() < 1e-8);
        let walls = wall_edges(&faces);
        assert_eq!(walls.len(), 8);
        for (a, b, normal) in walls {
            let midpoint = (a + b) * 0.5;
            if midpoint.x >= 2.0 && midpoint.x <= 8.0 && midpoint.y >= 2.0 && midpoint.y <= 8.0 {
                let toward_hole = (DVec2::splat(5.0) - midpoint).as_vec2().extend(0.0);
                assert!(normal.dot(toward_hole) > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn concave_comb_has_all_exterior_walls() -> Result<()> {
        let contour = ring(&[
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (8.0, 10.0),
            (8.0, 2.0),
            (7.0, 2.0),
            (7.0, 10.0),
            (5.0, 10.0),
            (5.0, 2.0),
            (4.0, 2.0),
            (4.0, 10.0),
            (0.0, 10.0),
        ]);
        let faces = Tessellator::new()?.extrude(&[contour], DVec2::ZERO, false)?;
        assert!((top_area(&faces) - 84.0).abs() < 1e-8);
        assert_eq!(wall_edges(&faces).len(), 12);
        Ok(())
    }
}
