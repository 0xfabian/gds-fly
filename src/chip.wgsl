@group(0) @binding(0) var<uniform> view_projection: mat4x4<f32>;

struct LayerStyle {
    color: vec4<f32>,
    elevation: vec4<f32>,
}
@group(0) @binding(1) var<storage, read> layers: array<LayerStyle>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) layer: u32,
    @location(3) basis: vec4<f32>,
    @location(4) offset: vec2<f32>,
) -> VertexOut {
    let transform = mat2x2<f32>(basis.xy, basis.zw);
    let direction = normalize(vec3<f32>(transform * normal.xy, normal.z * length(basis.xy)));
    let light = 0.68 + 0.32 * max(dot(direction, normalize(vec3<f32>(-0.4, -0.5, 0.85))), 0.0);
    var out: VertexOut;
    let style = layers[layer];
    let z = style.elevation.x + position.z * style.elevation.y;
    out.position = view_projection * vec4<f32>(transform * position.xy + offset, z, 1.0);
    out.color = vec4<f32>(pow(style.color.rgb * light, vec3<f32>(2.2)), style.color.a);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
