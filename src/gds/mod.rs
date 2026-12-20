//! Binary GDSII records and their renderer-independent layout model.

mod stream;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::I64Vec2;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Layer {
    pub number: u16,
    pub datatype: u16,
}

#[derive(Debug)]
pub enum Geometry {
    Boundary(Vec<I64Vec2>),
    Box(Vec<I64Vec2>),
    Path {
        points: Vec<I64Vec2>,
        width: i32,
        ends: PathEnds,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum PathEnds {
    Flush,
    Round,
    Square,
    Custom { start: i32, end: i32 },
}

#[derive(Debug)]
pub struct Shape {
    pub layer: Layer,
    pub geometry: Geometry,
}

#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub reflected: bool,
    pub magnification: f64,
    pub angle_degrees: f64,
    pub absolute_magnification: bool,
    pub absolute_angle: bool,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            reflected: false,
            magnification: 1.0,
            angle_degrees: 0.0,
            absolute_magnification: false,
            absolute_angle: false,
        }
    }
}

#[derive(Debug)]
pub struct Array {
    pub columns: u16,
    pub rows: u16,
    // These points are in the parent coordinate system, one full array pitch span
    // from the origin. They already encode the orientation of the array.
    pub column_endpoint: I64Vec2,
    pub row_endpoint: I64Vec2,
}

#[derive(Debug)]
pub struct Reference {
    pub target: String,
    pub origin: I64Vec2,
    pub transform: Transform,
    pub array: Option<Array>,
}

#[derive(Debug)]
pub enum Annotation {
    Text {
        layer: Layer,
        position: I64Vec2,
        value: String,
        transform: Transform,
    },
    Node {
        layer: Layer,
        points: Vec<I64Vec2>,
    },
}

#[derive(Debug)]
pub struct Cell {
    pub name: String,
    pub shapes: Vec<Shape>,
    pub references: Vec<Reference>,
    pub annotations: Vec<Annotation>,
}

#[derive(Clone, Copy, Debug)]
pub struct Units {
    pub user_per_database: f64,
    pub meters_per_database: f64,
}

#[derive(Debug)]
pub struct Library {
    pub name: String,
    pub version: i16,
    pub units: Units,
    cells: Vec<Cell>,
    indices: HashMap<String, usize>,
    roots: Vec<usize>,
}

impl Library {
    pub fn open(path: &Path) -> Result<Self> {
        (|| Self::read(BufReader::new(File::open(path)?)))()
            .with_context(|| format!("Reading {}", path.display()))
    }

    pub fn read(input: impl Read) -> Result<Self> {
        stream::read_library(input)
    }

    pub fn cell_index(&self, name: &str) -> Option<usize> {
        self.indices.get(name).copied()
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    fn from_cells(name: String, version: i16, units: Units, cells: Vec<Cell>) -> Result<Self> {
        let mut indices = HashMap::new();
        for (index, cell) in cells.iter().enumerate() {
            ensure!(
                indices.insert(cell.name.clone(), index).is_none(),
                "Duplicate cell {}",
                cell.name
            );
        }
        let mut referenced = vec![false; cells.len()];
        for cell in &cells {
            for reference in &cell.references {
                let target = indices.get(&reference.target).with_context(|| {
                    format!(
                        "Cell {} references missing cell {}",
                        cell.name, reference.target
                    )
                })?;
                referenced[*target] = true;
            }
        }
        let roots = (0..cells.len()).filter(|&i| !referenced[i]).collect();
        Ok(Self {
            name,
            version,
            units,
            cells,
            indices,
            roots,
        })
    }
}
