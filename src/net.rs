//! Physical metal connectivity. Geometry remains instanced; the CPU index stores
//! only a shape range, placement, and world-space bounds per conductor.
use std::{collections::BTreeMap, ops::Range, sync::OnceLock};
use glam::{Vec2, Vec3};
use crate::{geometry::PhysicalScene, scene::{Vertex, Instance, Draw, LayerDraw}};

#[derive(PartialEq, Eq)]
pub struct HighlightMesh { pub parts: Vec<HighlightPart> }
#[derive(PartialEq, Eq)]
pub struct HighlightPart { pub layer: usize, pub indices: Range<u32>, pub instance: u32, pub reflected: bool }
/// Hidden index ranges keyed by original placement, not by shared cell mesh.
#[derive(Clone, Default)]
pub struct HiddenNets {
    ranges: BTreeMap<u32, Vec<Range<u32>>>,
}

impl HiddenNets {
    pub fn hide(&mut self, mesh: &HighlightMesh) {
        for part in &mesh.parts {
            let ranges = self.ranges.entry(part.instance).or_default();
            ranges.push(part.indices.clone());
        }
        for ranges in self.ranges.values_mut() {
            ranges.sort_unstable_by_key(|r| r.start);
            let mut merged: Vec<Range<u32>> = Vec::new();
            for range in ranges.drain(..) {
                if let Some(last) = merged.last_mut().filter(|last| range.start <= last.end) {
                    last.end = last.end.max(range.end);
                } else {
                    merged.push(range);
                }
            }
            *ranges = merged;
        }
    }

    fn contains(&self, instance: u32, indices: &Range<u32>) -> bool {
        self.ranges.get(&instance).is_some_and(|ranges| {
            let i = ranges.partition_point(|r| r.end <= indices.start);
            ranges.get(i).is_some_and(|r| r.start < indices.end)
        })
    }

    /// Keep unaffected placement runs instanced; split only affected placements.
    /// Each placement appears at most once per input draw, so the existing
    /// frustum-culling instance buffer remains large enough.
    pub fn filter_draws(&self, draws: &[Draw]) -> Vec<Draw> {
        let mut result = Vec::new();
        for draw in draws {
            let mut start = draw.instances.start;
            for (&instance, hidden) in self.ranges.range(draw.instances.clone()) {
                if start < instance {
                    result.push(Draw { instances: start..instance, ..draw.clone() });
                }
                let mut layers = Vec::new();
                for part in &draw.layers {
                    let mut first = part.indices.start;
                    let first_hidden = hidden.partition_point(|r| r.end <= first);
                    for range in &hidden[first_hidden..] {
                        if range.end <= first { continue; }
                        if range.start >= part.indices.end { break; }
                        if first < range.start {
                            layers.push(LayerDraw { layer: part.layer, indices: first..range.start });
                        }
                        first = first.max(range.end);
                        if first >= part.indices.end { break; }
                    }
                    if first < part.indices.end {
                        layers.push(LayerDraw { layer: part.layer, indices: first..part.indices.end });
                    }
                }
                if !layers.is_empty() {
                    result.push(Draw { layers, instances: instance..instance+1, reflected: draw.reflected });
                }
                start = instance + 1;
            }
            if start < draw.instances.end {
                result.push(Draw { instances: start..draw.instances.end, ..draw.clone() });
            }
        }
        result
    }
}

#[derive(Clone, Copy)]
struct Bounds { lo: Vec2, hi: Vec2 }
impl Bounds {
    fn empty() -> Self { Self { lo: Vec2::splat(f32::INFINITY), hi: Vec2::splat(f32::NEG_INFINITY) } }
    fn add(self, p: Vec2) -> Self { Self { lo: self.lo.min(p), hi: self.hi.max(p) } }
    fn union(self, b: Self) -> Self { self.add(b.lo).add(b.hi) }
    fn overlaps(self, b: Self) -> bool { self.lo.cmple(b.hi).all() && b.lo.cmple(self.hi).all() }
    fn expanded(self) -> Self { let e = Vec2::splat(1e-6); Self { lo: self.lo-e, hi: self.hi+e } }
}
struct Shape { layer: usize, indices: Range<u32>, instance: usize, bounds: Bounds }
struct Node { bounds: Bounds, range: Range<usize>, children: Option<[usize;2]> }
struct Index { shapes: Vec<Shape>, nodes: Vec<Node> }
impl Index {
    fn build_node(&mut self, range: Range<usize>) -> usize {
        let bounds = self.shapes[range.clone()].iter().fold(Bounds::empty(), |b,s| b.union(s.bounds));
        let id = self.nodes.len();
        self.nodes.push(Node { bounds, range: range.clone(), children: None });
        if range.len() > 16 {
            let extent = bounds.hi-bounds.lo;
            let axis = usize::from(extent.y > extent.x);
            let mid = range.start + range.len()/2;
            self.shapes[range.clone()].select_nth_unstable_by(mid-range.start, |a,b| (a.bounds.lo[axis]+a.bounds.hi[axis]).total_cmp(&(b.bounds.lo[axis]+b.bounds.hi[axis])));
            let left = self.build_node(range.start..mid);
            let right = self.build_node(mid..range.end);
            self.nodes[id].children = Some([left,right]);
        }
        id
    }
    fn query(&self, bounds: Bounds, out: &mut Vec<usize>) {
        if self.nodes.is_empty() { return; }
        let mut stack = vec![0];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            if !n.bounds.overlaps(bounds) { continue; }
            if let Some(c) = n.children { stack.extend(c); }
            else { out.extend(n.range.clone().filter(|&j| self.shapes[j].bounds.overlaps(bounds))); }
        }
    }
}
pub struct NetScene {
    vertices: Vec<Vertex>, indices: Vec<u32>, instances: Vec<Instance>, draws: Vec<Draw>,
    links: Vec<[usize;2]>, index: OnceLock<Index>,
}
fn xy(v: Vertex, i: Instance) -> Vec2 {
    let [a,b,c,d] = i.basis; let [x,y,_] = v.position;
    Vec2::new(a*x+c*y+i.offset[0], b*x+d*y+i.offset[1])
}
impl NetScene {
    pub fn new(s: &PhysicalScene) -> Self {
        Self { vertices: s.vertices.clone(), indices: s.indices.clone(), instances: s.instances.clone(), draws: s.draws.clone(), links: s.connections.clone(), index: OnceLock::new() }
    }
    fn index(&self) -> &Index {
        self.index.get_or_init(|| {
            let mut index = Index { shapes: vec![], nodes: vec![] };
            for draw in &self.draws { for part in &draw.layers {
                if !self.links.iter().any(|p| p.contains(&part.layer)) { continue; }
                let local = self.indices[part.indices.start as usize..part.indices.end as usize].iter().fold(Bounds::empty(), |b,&i| b.add(Vec2::from_array([self.vertices[i as usize].position[0],self.vertices[i as usize].position[1]])));
                for instance in draw.instances.clone() {
                    let placement = self.instances[instance as usize];
                    let mut bounds = Bounds::empty();
                    for x in [local.lo.x,local.hi.x] { for y in [local.lo.y,local.hi.y] {
                        bounds = bounds.add(xy(Vertex { position:[x,y,0.0],normal:[0.0;3],layer:0 },placement));
                    }}
                    index.shapes.push(Shape { layer:part.layer, indices:part.indices.clone(), instance:instance as usize,bounds });
                }
            }}
            if !index.shapes.is_empty() { let len=index.shapes.len(); index.build_node(0..len); }
            index
        })
    }
    fn faces<'a>(&'a self, s: &'a Shape) -> impl Iterator<Item=[Vertex;3]> + 'a {
        self.indices[s.indices.start as usize..s.indices.end as usize].chunks_exact(3).map(|f| [self.vertices[f[0] as usize],self.vertices[f[1] as usize],self.vertices[f[2] as usize]])
    }
    fn footprint(&self, s: &Shape) -> Vec<[Vec2;3]> {
        self.faces(s).filter(|f| f[0].normal[2]>0.5).map(|f| f.map(|v| xy(v,self.instances[s.instance]))).collect()
    }
    pub fn select(&self, near: Vec3, far: Vec3, styles: &[(f32,f32,bool)]) -> Option<HighlightMesh> {
        self.select_excluding(near, far, styles, &HiddenNets::default())
    }

    pub fn select_excluding(&self, near: Vec3, far: Vec3, styles: &[(f32,f32,bool)], hidden: &HiddenNets) -> Option<HighlightMesh> {
        let index = self.index();
        let root = index.nodes.first()?;
        let direction = far-near;
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let zlo = styles.iter().map(|s| s.0).fold(f32::INFINITY,f32::min);
        let zhi = styles.iter().map(|s| s.0+s.1).fold(f32::NEG_INFINITY,f32::max);
        let low = root.bounds.lo.extend(zlo)-Vec3::splat(1e-5);
        let high = root.bounds.hi.extend(zhi)+Vec3::splat(1e-5);
        for axis in 0..3 {
            if direction[axis].abs() < 1e-10 {
                if near[axis]<low[axis] || near[axis]>high[axis] { return None; }
            } else {
                let a=(low[axis]-near[axis])/direction[axis];
                let b=(high[axis]-near[axis])/direction[axis];
                lo=lo.max(a.min(b)); hi=hi.min(a.max(b));
                if lo>hi { return None; }
            }
        }
        let far = near+direction*hi;
        let near = near+direction*lo;
        let mut candidates=vec![];
        index.query(Bounds::empty().add(near.truncate()).add(far.truncate()).expanded(), &mut candidates);
        let mut best=f32::INFINITY; let mut seed=None;
        for id in candidates.drain(..) {
            let s=&index.shapes[id]; let (bottom,thickness,visible)=styles[s.layer];
            if !visible || hidden.contains(s.instance as u32, &s.indices) { continue; }
            for face in self.faces(s) {
                let triangle=face.map(|v| xy(v,self.instances[s.instance]).extend(bottom+v.position[2]*thickness));
                if let Some(t)=ray_triangle(near,far-near,triangle) { if t<best { best=t; seed=Some(id); } }
            }
        }
        let seed=seed?;
        let mut seen=vec![false;index.shapes.len()]; let mut queue=vec![seed]; seen[seed]=true;
        let mut cursor=0;
        while cursor<queue.len() {
            let s=&index.shapes[queue[cursor]]; cursor+=1;
            let footprint=self.footprint(s);
            index.query(s.bounds.expanded(), &mut candidates);
            for id in candidates.drain(..) {
                let other=&index.shapes[id];
                if seen[id] || hidden.contains(other.instance as u32, &other.indices) || !(s.layer==other.layer || self.links.iter().any(|p| p.contains(&s.layer)&&p.contains(&other.layer))) { continue; }
                let b=self.footprint(other);
                if footprint.iter().any(|a| b.iter().any(|b| touches(*a,*b))) { seen[id]=true; queue.push(id); }
            }
        }
        let mut parts: Vec<_> = queue.into_iter().map(|id| {
            let s=&index.shapes[id]; let [a,b,c,d]=self.instances[s.instance].basis;
            HighlightPart { layer:s.layer, indices:s.indices.clone(), instance:s.instance as u32, reflected:a*d-b*c<0.0 }
        }).collect();
        parts.sort_unstable_by_key(|p| (p.instance,p.layer,p.indices.start));
        let mut merged: Vec<HighlightPart> = Vec::new();
        for p in parts {
            if let Some(last)=merged.last_mut().filter(|l| l.instance==p.instance && l.layer==p.layer && l.indices.end==p.indices.start) { last.indices.end=p.indices.end; }
            else { merged.push(p); }
        }
        let mesh=HighlightMesh { parts:merged };
        Some(mesh)
    }
}
fn ray_triangle(o:Vec3,d:Vec3,[a,b,c]:[Vec3;3])->Option<f32> {
    let (o,d,a,b,c)=(o.as_dvec3(),d.as_dvec3(),a.as_dvec3(),b.as_dvec3(),c.as_dvec3());
    let e=b-a; let f=c-a; let p=d.cross(f); let det=e.dot(p);
    if det.abs() <= 1e-24 { return None; }
    let v=o-a; let u=v.dot(p)/det; let q=v.cross(e); let w=d.dot(q)/det; let t=f.dot(q)/det;
    (u>=0.0 && w>=0.0 && u+w<=1.0 && t>=0.0 && t<=1.0).then_some(t as f32)
}
// Separating-axis test on the actual tessellated footprints, not bounding boxes.
fn touches(a:[Vec2;3],b:[Vec2;3])->bool {
    for t in [a,b] { for i in 0..3 {
        let edge=t[(i+1)%3]-t[i]; let axis=Vec2::new(-edge.y,edge.x).normalize_or_zero();
        if axis.length_squared()==0.0 { continue; }
        let project=|p:[Vec2;3]| { let v=p.map(|x| (x-a[0]).dot(axis)); (v[0].min(v[1]).min(v[2]),v[0].max(v[1]).max(v[2])) };
        let (al,ah)=project(a); let (bl,bh)=project(b);
        if ah+1e-6<bl || bh+1e-6<al { return false; }
    }} true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hiding_is_per_placement_and_preserves_unaffected_ranges() {
        let mut hidden = HiddenNets::default();
        for indices in [3..6, 6..9] {
            hidden.hide(&HighlightMesh { parts: vec![HighlightPart {
                layer: 0, indices, instance: 5, reflected: true,
            }] });
        }
        let draws = vec![Draw {
            layers: vec![
                LayerDraw { layer: 0, indices: 0..12 },
                LayerDraw { layer: 1, indices: 12..18 },
            ],
            instances: 4..7,
            reflected: true,
        }];
        let filtered = hidden.filter_draws(&draws);
        assert_eq!(filtered.len(), 3);
        assert_eq!(filtered[0].instances, 4..5);
        assert_eq!(filtered[1].instances, 5..6);
        assert_eq!(filtered[2].instances, 6..7);
        let ranges: Vec<_> = filtered[1].layers.iter().map(|p| p.indices.clone()).collect();
        assert_eq!(ranges, vec![0..3, 9..12, 12..18]);
        assert!(filtered.iter().all(|d| d.reflected));
        assert!(hidden.contains(5, &(3..9)));
        assert!(!hidden.contains(4, &(3..9)));
        assert!(!hidden.contains(5, &(9..12)));
        assert!(!hidden.contains(5, &(0..3)));
    }

    #[test]
    fn hiding_a_whole_placement_drops_its_draw() {
        let mut hidden = HiddenNets::default();
        hidden.hide(&HighlightMesh { parts: vec![HighlightPart {
            layer: 0, indices: 0..6, instance: 0, reflected: false,
        }] });
        let draws = vec![Draw {
            layers: vec![LayerDraw { layer: 0, indices: 0..6 }],
            instances: 0..2,
            reflected: false,
        }];
        let filtered = hidden.filter_draws(&draws);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].instances, 1..2);
        let restored = HiddenNets::default().filter_draws(&draws);
        assert_eq!(restored[0].instances, 0..2);
    }

    #[test]
    fn footprint_contacts_are_not_just_bounding_boxes() {
        let a=[Vec2::ZERO,Vec2::X,Vec2::Y];
        assert!(touches(a,[Vec2::X,Vec2::new(2.0,0.0),Vec2::new(1.0,1.0)]));
        assert!(!touches(a,[Vec2::ONE,Vec2::new(0.8,1.0),Vec2::new(1.0,0.8)]));
    }
    #[test]
    fn ray_hits_triangle() {
        let t=ray_triangle(Vec3::new(0.2,0.2,1.0),Vec3::NEG_Z*2.0,[Vec3::ZERO,Vec3::X,Vec3::Y]);
        assert_eq!(t,Some(0.5));
    }
}
