struct Grid {
    view_projection: mat4x4<f32>,
    camera_to_world: mat4x4<f32>,
    viewport: vec4<f32>,
    floor: vec4<f32>,
    cell: vec4<f32>,
}

@group(0) @binding(0) var<uniform> grid: Grid;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let point = corners[vertex] * grid.floor.y;
    return grid.view_projection * vec4<f32>(point, grid.floor.x, 1.0);
}

fn stroke(point: vec2<f32>, cell: vec4<f32>, pixel: vec2<f32>, offset: f32) -> f32 {
    let distance = abs(fract(point / cell.z + cell.xy + 0.5 + offset) - 0.5) * cell.z;
    let coverage = max(vec2<f32>(0.0), 1.0 - distance / pixel);
    return max(coverage.x, coverage.y);
}

@fragment
fn fs_main(@builtin(position) pixel_position: vec4<f32>) -> @location(0) vec4<f32> {
    let ndc = pixel_position.xy * grid.viewport.xy - vec2<f32>(1.0);
    let screen = vec2<f32>(ndc.x * grid.viewport.z, -ndc.y * grid.viewport.w);
    let origin = (grid.camera_to_world *
        vec4<f32>(screen * grid.floor.z * grid.floor.w, 0.0, 0.0)).xyz;
    let direction = (grid.camera_to_world *
        vec4<f32>(screen * (1.0 - grid.floor.z), -1.0, 0.0)).xyz;
    let sign_z = select(-1.0, 1.0, direction.z >= 0.0);
    let depth = (grid.floor.x - origin.z) / (sign_z * max(abs(direction.z), 1e-8));
    let point = origin.xy + direction.xy * depth;

    // Derivatives measure the floor coordinates covered by one screen pixel.
    let dx = dpdx(point);
    let dy = dpdy(point);
    let pixel = max(sqrt(dx * dx + dy * dy), vec2<f32>(1e-12));
    var strength = stroke(point, grid.cell, pixel, 0.0);
    // Offset by half a cell to sample only the new lines between coarse ones.
    if grid.cell.w > 0.0 {
        strength = max(strength, stroke(point, grid.cell, pixel, 0.5) * grid.cell.w);
    }
    let fog = 1.0 - smoothstep(grid.floor.y * 0.38, grid.floor.y, length(point));
    let alpha = select(0.0, 0.023 * strength * fog, depth > 0.0);
    return vec4<f32>(vec3<f32>(1.0), alpha);
}
