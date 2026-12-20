use std::io::Read;

use anyhow::{Context, Result, bail, ensure};
use glam::I64Vec2;

use super::*;

struct Record {
    offset: u64,
    kind: u8,
    data_type: u8,
    payload: Vec<u8>,
}

impl Record {
    fn read(input: &mut impl Read, offset: u64, mut payload: Vec<u8>) -> Result<Self> {
        let mut header = [0; 4];
        input
            .read_exact(&mut header)
            .context("Missing or incomplete record header")?;
        let size = usize::from(u16::from_be_bytes([header[0], header[1]]));
        ensure!(
            size >= 4 && size.is_multiple_of(2),
            "Invalid record length {size}"
        );
        payload.resize(size - 4, 0);
        input
            .read_exact(&mut payload)
            .context("Truncated record payload")?;
        Ok(Self {
            offset,
            kind: header[2],
            data_type: header[3],
            payload,
        })
    }

    fn typed(&self, data_type: u8, size: usize) -> Result<()> {
        ensure!(
            self.data_type == data_type && self.payload.len() == size,
            "Expected data type 0x{data_type:02X} with {size} payload bytes"
        );
        Ok(())
    }

    fn marker(&self) -> Result<()> {
        self.typed(0, 0)
    }

    fn word(&self, data_type: u8) -> Result<u16> {
        self.typed(data_type, 2)?;
        Ok(u16::from_be_bytes([self.payload[0], self.payload[1]]))
    }

    fn integer(&self) -> Result<i32> {
        self.typed(3, 4)?;
        Ok(i32::from_be_bytes(self.payload.as_slice().try_into()?))
    }

    fn text(&self) -> Result<String> {
        ensure!(self.data_type == 6, "Expected string data");
        let bytes = self.payload.strip_suffix(&[0]).unwrap_or(&self.payload);
        ensure!(
            bytes.is_ascii() && !bytes.contains(&0),
            "Invalid GDSII ASCII string"
        );
        Ok(std::str::from_utf8(bytes)?.to_owned())
    }

    fn real(&self) -> Result<f64> {
        self.typed(5, 8)?;
        Ok(decode_real(&self.payload))
    }

    fn points(&self) -> Result<impl Iterator<Item = I64Vec2> + '_> {
        ensure!(
            self.data_type == 3 && !self.payload.is_empty() && self.payload.len().is_multiple_of(8),
            "Expected pairs of signed 32-bit coordinates"
        );
        Ok(self.payload.chunks_exact(8).map(|p| {
            let x = i32::from_be_bytes([p[0], p[1], p[2], p[3]]);
            let y = i32::from_be_bytes([p[4], p[5], p[6], p[7]]);
            I64Vec2::new(i64::from(x), i64::from(y))
        }))
    }
}

fn decode_real(bytes: &[u8]) -> f64 {
    let fraction = bytes[1..]
        .iter()
        .fold(0_u64, |acc, &byte| (acc << 8) | u64::from(byte));
    let exponent = 4 * (i32::from(bytes[0] & 0x7f) - 64) - 56;
    let factor = if bytes[0] & 0x80 == 0 { 1.0 } else { -1.0 };
    factor * fraction as f64 * 2.0_f64.powi(exponent)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElementKind {
    Boundary,
    Path,
    Box,
    Sref,
    Aref,
    Text,
    Node,
    Legacy,
}

impl ElementKind {
    fn from_record(kind: u8) -> Option<Self> {
        Some(match kind {
            0x08 => Self::Boundary,
            0x09 => Self::Path,
            0x0a => Self::Sref,
            0x0b => Self::Aref,
            0x0c => Self::Text,
            0x14 => Self::Legacy,
            0x15 => Self::Node,
            0x2d => Self::Box,
            _ => return None,
        })
    }
}

struct Element {
    kind: ElementKind,
    layer: Option<u16>,
    datatype: Option<u16>,
    points: Vec<I64Vec2>,
    name: Option<String>,
    text: Option<String>,
    transform: Transform,
    dimensions: Option<(u16, u16)>,
    path_type: u16,
    width: i32,
    start_extension: i32,
    end_extension: i32,
}

impl Element {
    fn new(kind: ElementKind) -> Self {
        Self {
            kind,
            layer: None,
            datatype: None,
            points: Vec::new(),
            name: None,
            text: None,
            transform: Transform::default(),
            dimensions: None,
            path_type: 0,
            width: 0,
            start_extension: 0,
            end_extension: 0,
        }
    }

    fn read_field(&mut self, r: &Record) -> Result<()> {
        if self.kind == ElementKind::Legacy {
            return Ok(());
        }
        match r.kind {
            0x0d => set(&mut self.layer, r.word(2)?, "LAYER")?,
            0x0e | 0x16 | 0x2a | 0x2e => {
                let expected = match self.kind {
                    ElementKind::Boundary | ElementKind::Path => 0x0e,
                    ElementKind::Text => 0x16,
                    ElementKind::Node => 0x2a,
                    ElementKind::Box => 0x2e,
                    _ => 0xff,
                };
                ensure!(
                    r.kind == expected,
                    "Layer type record does not match the element"
                );
                set(&mut self.datatype, r.word(2)?, "layer type")?;
            }
            0x0f => self.width = r.integer()?,
            0x10 => self.points.extend(r.points()?),
            0x12 => set(&mut self.name, r.text()?, "SNAME")?,
            0x13 => {
                r.typed(2, 4)?;
                let columns = u16::from_be_bytes([r.payload[0], r.payload[1]]);
                let rows = u16::from_be_bytes([r.payload[2], r.payload[3]]);
                ensure!(columns > 0 && rows > 0, "Empty reference array");
                set(&mut self.dimensions, (columns, rows), "COLROW")?;
            }
            0x19 => set(&mut self.text, r.text()?, "STRING")?,
            0x1a => {
                let flags = r.word(1)?;
                self.transform.reflected = flags & 0x8000 != 0;
                self.transform.absolute_magnification = flags & 4 != 0;
                self.transform.absolute_angle = flags & 2 != 0;
            }
            0x1b => {
                self.transform.magnification = r.real()?;
                ensure!(
                    self.transform.magnification > 0.0,
                    "Nonpositive magnification"
                );
            }
            0x1c => self.transform.angle_degrees = r.real()?,
            0x21 => self.path_type = r.word(2)?,
            0x30 => self.start_extension = r.integer()?,
            0x31 => self.end_extension = r.integer()?,
            _ => {}
        }
        Ok(())
    }

    fn finish(self, cell: &mut Cell) -> Result<()> {
        use ElementKind::*;
        let kind = self.kind;
        if kind == Legacy {
            return Ok(());
        }
        if matches!(kind, Sref | Aref) {
            let target = self
                .name
                .filter(|name| !name.is_empty())
                .context("Reference is missing SNAME")?;
            let array = if kind == Aref {
                ensure!(
                    self.points.len() == 3,
                    "AREF requires three coordinate pairs"
                );
                let (columns, rows) = self.dimensions.context("AREF is missing COLROW")?;
                Some(Array {
                    columns,
                    rows,
                    column_endpoint: self.points[1],
                    row_endpoint: self.points[2],
                })
            } else {
                ensure!(self.points.len() == 1, "SREF requires one coordinate pair");
                None
            };
            cell.references.push(Reference {
                target,
                origin: self.points[0],
                transform: self.transform,
                array,
            });
            return Ok(());
        }
        let layer = Layer {
            number: self.layer.context("Missing LAYER")?,
            datatype: self
                .datatype
                .context("Missing datatype, box type, text type, or node type")?,
        };
        let geometry = match kind {
            Boundary | Box => {
                ensure!(
                    self.points.len() >= 4 && self.points.first() == self.points.last(),
                    "Polygon must have at least three corners and a closing point"
                );
                if kind == Box {
                    ensure!(self.points.len() == 5, "BOX requires five coordinate pairs");
                    Geometry::Box(self.points)
                } else {
                    Geometry::Boundary(self.points)
                }
            }
            Path => {
                ensure!(
                    self.points.len() >= 2,
                    "PATH requires at least two coordinate pairs"
                );
                let ends = match self.path_type {
                    0 => PathEnds::Flush,
                    1 => PathEnds::Round,
                    2 => PathEnds::Square,
                    4 => PathEnds::Custom {
                        start: self.start_extension,
                        end: self.end_extension,
                    },
                    other => bail!("Unsupported PATHTYPE {other}"),
                };
                Geometry::Path {
                    points: self.points,
                    width: self.width,
                    ends,
                }
            }
            Text => {
                ensure!(self.points.len() == 1, "TEXT requires one coordinate pair");
                cell.annotations.push(Annotation::Text {
                    layer,
                    position: self.points[0],
                    value: self.text.context("TEXT is missing STRING")?,
                    transform: self.transform,
                });
                return Ok(());
            }
            Node => {
                ensure!(!self.points.is_empty(), "NODE requires coordinates");
                cell.annotations.push(Annotation::Node {
                    layer,
                    points: self.points,
                });
                return Ok(());
            }
            Sref | Aref | Legacy => unreachable!(),
        };
        cell.shapes.push(Shape { layer, geometry });
        Ok(())
    }
}

fn set<T>(field: &mut Option<T>, value: T, name: &str) -> Result<()> {
    ensure!(field.is_none(), "Duplicate {name} record");
    *field = Some(value);
    Ok(())
}

#[derive(Default)]
struct Parser {
    version: Option<i16>,
    begun: bool,
    name: Option<String>,
    units: Option<Units>,
    cells: Vec<Cell>,
    cell: Option<Cell>,
    element: Option<Element>,
}

impl Parser {
    fn accept(&mut self, r: &Record) -> Result<bool> {
        match r.kind {
            0 => {
                ensure!(r.offset == 0, "Unexpected HEADER");
                self.version = Some(r.word(2)? as i16);
            }
            1 => {
                ensure!(self.version.is_some() && !self.begun, "Unexpected BGNLIB");
                r.typed(2, 24)?;
                self.begun = true;
            }
            2 | 3 => {
                ensure!(
                    self.begun && self.cell.is_none() && self.cells.is_empty(),
                    "Unexpected library metadata"
                );
                if r.kind == 2 {
                    set(&mut self.name, r.text()?, "LIBNAME")?;
                } else {
                    r.typed(5, 16)?;
                    let units = Units {
                        user_per_database: decode_real(&r.payload[..8]),
                        meters_per_database: decode_real(&r.payload[8..]),
                    };
                    ensure!(
                        units.user_per_database > 0.0 && units.meters_per_database > 0.0,
                        "Invalid UNITS"
                    );
                    set(&mut self.units, units, "UNITS")?;
                }
            }
            4 => {
                r.marker()?;
                ensure!(self.begun && self.cell.is_none(), "Unexpected ENDLIB");
                return Ok(true);
            }
            5 => {
                ensure!(
                    self.name.is_some() && self.units.is_some() && self.cell.is_none(),
                    "Unexpected BGNSTR"
                );
                r.typed(2, 24)?;
                self.cell = Some(Cell {
                    name: String::new(),
                    shapes: Vec::new(),
                    references: Vec::new(),
                    annotations: Vec::new(),
                });
            }
            6 => {
                let cell = self.cell.as_mut().context("STRNAME outside a cell")?;
                ensure!(cell.name.is_empty(), "Duplicate STRNAME");
                cell.name = r.text()?;
                ensure!(!cell.name.is_empty(), "Empty cell name");
            }
            7 => {
                r.marker()?;
                ensure!(self.element.is_none(), "Missing ENDEL before ENDSTR");
                let cell = self.cell.take().context("ENDSTR outside a cell")?;
                ensure!(!cell.name.is_empty(), "Cell is missing STRNAME");
                self.cells.push(cell);
            }
            0x11 => {
                r.marker()?;
                let element = self.element.take().context("ENDEL outside an element")?;
                element.finish(self.cell.as_mut().context("Element outside a cell")?)?;
            }
            kind => {
                if let Some(kind) = ElementKind::from_record(kind) {
                    r.marker()?;
                    ensure!(
                        self.cell.as_ref().is_some_and(|cell| !cell.name.is_empty())
                            && self.element.is_none(),
                        "Element outside a named cell or missing ENDEL"
                    );
                    self.element = Some(Element::new(kind));
                } else if let Some(element) = &mut self.element {
                    element.read_field(r)?;
                } else {
                    ensure!(self.begun, "Expected HEADER and BGNLIB");
                    ensure!(
                        !matches!(r.kind, 0x0d..=0x13 | 0x16 | 0x19..=0x1c | 0x21 | 0x2a | 0x2e | 0x30 | 0x31),
                        "Element field outside an element"
                    );
                }
            }
        }
        Ok(false)
    }
}

pub(super) fn read_library(mut input: impl Read) -> Result<Library> {
    let mut offset = 0;
    let mut payload = Vec::new();
    let mut parser = Parser::default();
    loop {
        let record = Record::read(&mut input, offset, payload)
            .with_context(|| format!("GDSII byte {offset}"))?;
        if parser
            .accept(&record)
            .with_context(|| format!("GDSII byte {offset}, record 0x{:02X}", record.kind))?
        {
            break;
        }
        offset += record.payload.len() as u64 + 4;
        payload = record.payload;
    }
    Library::from_cells(
        parser.name.context("Missing LIBNAME")?,
        parser.version.context("Missing HEADER")?,
        parser.units.context("Missing UNITS")?,
        parser.cells,
    )
}
