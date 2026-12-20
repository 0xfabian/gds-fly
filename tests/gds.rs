use gds_fly::{
    gds::{Annotation, Geometry, Library},
    scene::Scene,
};
use glam::DVec2;

fn record(stream: &mut Vec<u8>, kind: u8, data_type: u8, bytes: &[u8]) {
    let len = bytes.len().next_multiple_of(2);
    stream.extend_from_slice(&((len + 4) as u16).to_be_bytes());
    stream.extend_from_slice(&[kind, data_type]);
    stream.extend_from_slice(bytes);
    if len != bytes.len() {
        stream.push(0);
    }
}

fn word(stream: &mut Vec<u8>, kind: u8, value: u16) {
    record(stream, kind, 2, &value.to_be_bytes());
}

fn begin() -> Vec<u8> {
    let mut stream = Vec::new();
    word(&mut stream, 0, 600);
    record(&mut stream, 1, 2, &[0; 24]);
    record(&mut stream, 2, 6, b"FIXTURE");
    // 1/256 user units and 1/2^32 meters per database unit.
    record(
        &mut stream,
        3,
        5,
        &[0x3f, 0x10, 0, 0, 0, 0, 0, 0, 0x39, 0x10, 0, 0, 0, 0, 0, 0],
    );
    stream
}

fn start_cell(stream: &mut Vec<u8>, name: &str) {
    record(stream, 5, 2, &[0; 24]);
    record(stream, 6, 6, name.as_bytes());
}

fn xy(stream: &mut Vec<u8>, points: &[(i32, i32)]) {
    let bytes: Vec<_> = points
        .iter()
        .flat_map(|&(x, y)| [x.to_be_bytes(), y.to_be_bytes()])
        .flatten()
        .collect();
    record(stream, 0x10, 3, &bytes);
}

fn boundary(stream: &mut Vec<u8>, points: &[(i32, i32)]) {
    record(stream, 8, 0, &[]);
    word(stream, 0x0d, 12);
    word(stream, 0x0e, 3);
    xy(stream, points);
    record(stream, 0x11, 0, &[]);
}

#[test]
fn parses_and_instances_a_rotated_mirrored_array() {
    let mut stream = begin();
    start_cell(&mut stream, "DIE");
    record(&mut stream, 0x0b, 0, &[]);
    record(&mut stream, 0x12, 6, b"TILE");
    record(&mut stream, 0x1a, 1, &[0x80, 0]);
    record(&mut stream, 0x1c, 5, &[0x42, 0x5a, 0, 0, 0, 0, 0, 0]); // 90 degrees
    record(&mut stream, 0x13, 2, &[0, 2, 0, 2]);
    xy(&mut stream, &[(100, 200), (100, 240), (200, 200)]);
    record(&mut stream, 0x11, 0, &[]);
    record(&mut stream, 7, 0, &[]);
    start_cell(&mut stream, "TILE");
    boundary(&mut stream, &[(0, 0), (10, 0), (10, 40), (0, 40), (0, 0)]);
    record(&mut stream, 0x0c, 0, &[]);
    word(&mut stream, 0x0d, 22);
    word(&mut stream, 0x16, 5);
    xy(&mut stream, &[(1, 3)]);
    record(&mut stream, 0x19, 6, b"IO");
    record(&mut stream, 0x11, 0, &[]);
    record(&mut stream, 7, 0, &[]);
    record(&mut stream, 4, 0, &[]);
    let library = Library::read(stream.as_slice()).unwrap();
    assert_eq!(library.name, "FIXTURE");
    assert_eq!(library.roots(), &[0]);
    assert_eq!(library.units.meters_per_database, 2.0_f64.powi(-32));
    let tile = &library.cells()[1];
    assert!(matches!(tile.shapes[0].geometry, Geometry::Boundary(_)));
    assert!(matches!(&tile.annotations[0], Annotation::Text {value, ..} if value == "IO"));
    let scene = Scene::build(&library, 0).unwrap();
    assert_eq!(scene.instances.len(), 4);
    assert_eq!(scene.draws.len(), 1);
    assert_eq!(scene.vertices.len(), 24);
    assert_eq!(scene.indices.len(), 36);
    assert!(
        (scene.bounds_microns - DVec2::new(90.0, 30.0) * 2.0_f64.powi(-32) * 1e6).length() < 1e-10
    );
}

#[test]
fn tessellation_preserves_a_keyhole_polygon_opening() {
    let mut stream = begin();
    start_cell(&mut stream, "RING");
    boundary(
        &mut stream,
        &[
            (0, 0),
            (100, 0),
            (100, 100),
            (0, 100),
            (0, 20),
            (20, 20),
            (20, 80),
            (80, 80),
            (80, 20),
            (20, 20),
            (0, 20),
            (0, 0),
        ],
    );
    record(&mut stream, 7, 0, &[]);
    record(&mut stream, 4, 0, &[]);
    let scene = Scene::build(&Library::read(stream.as_slice()).unwrap(), 0).unwrap();
    let area: f64 = scene
        .indices
        .chunks_exact(3)
        .map(|v| {
            [
                scene.vertices[v[0] as usize],
                scene.vertices[v[1] as usize],
                scene.vertices[v[2] as usize],
            ]
        })
        .filter(|v| v[0].normal[2] == 1.0)
        .map(|v| {
            let [a, b, c] = std::array::from_fn(|i| {
                DVec2::new(v[i].position[0] as f64, v[i].position[1] as f64)
            });
            (b - a).perp_dot(c - a).abs() * 0.5
        })
        .sum();
    assert_eq!(area, 6400.0);
}

#[test]
fn reports_truncation_and_missing_reference_targets() {
    let mut stream = begin();
    start_cell(&mut stream, "DIE");
    record(&mut stream, 0x0a, 0, &[]);
    record(&mut stream, 0x12, 6, b"TILE");
    xy(&mut stream, &[(0, 0)]);
    record(&mut stream, 0x11, 0, &[]);
    record(&mut stream, 7, 0, &[]);
    record(&mut stream, 4, 0, &[]);
    let missing = Library::read(stream.as_slice()).unwrap_err();
    assert!(missing.to_string().contains("missing cell TILE"));
    let truncated = Library::read(&stream[..stream.len() - 1]).unwrap_err();
    assert!(format!("{truncated:#}").contains("incomplete record header"));
}

#[test]
fn zero_width_path_does_not_require_a_render_layer() {
    let mut stream = begin();
    start_cell(&mut stream, "DIE");
    boundary(&mut stream, &[(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]);
    record(&mut stream, 9, 0, &[]);
    word(&mut stream, 0x0d, 99);
    word(&mut stream, 0x0e, 0);
    record(&mut stream, 0x0f, 3, &0_i32.to_be_bytes());
    xy(&mut stream, &[(0, 0), (10, 10)]);
    record(&mut stream, 0x11, 0, &[]);
    record(&mut stream, 7, 0, &[]);
    record(&mut stream, 4, 0, &[]);
    let scene = Scene::build(&Library::read(stream.as_slice()).unwrap(), 0).unwrap();
    assert_eq!(scene.layers.len(), 1);
    assert_eq!(scene.indices.len(), 36);
}
