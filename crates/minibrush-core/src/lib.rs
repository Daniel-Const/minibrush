//! Geometry, unwrapping and painting, with no graphics, windows or files.

pub mod model;
pub mod start;

pub use glam;
pub use model::{Edge, Face, MeshCopy, Model, SourceTri, Tri};
pub use start::{Image, Indexed, StartPaint, SurfacePaint};
