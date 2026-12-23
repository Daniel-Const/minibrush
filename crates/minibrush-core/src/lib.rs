//! Geometry, unwrapping and painting, with no graphics, windows or files.

pub mod bvh;
pub mod model;
pub mod start;

pub use bvh::{Bvh, Hit};
pub use glam;
pub use model::{Edge, Face, MeshCopy, Model, SourceTri, Tri};
pub use start::{Image, Indexed, StartPaint, SurfacePaint};

/// A rectangle of whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct URect {
    pub min: glam::UVec2,
    /// Just past the last pixel.
    pub max: glam::UVec2,
}
