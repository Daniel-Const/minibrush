//! Geometry, unwrapping and painting, with no graphics, windows or files.

pub mod bvh;
pub mod layout;
pub mod model;
mod pack;
pub mod start;
pub mod texels;
pub mod unfold;

pub use bvh::{Bvh, Hit};
pub use glam;
pub use layout::{Layout, PixelSizes, TooDetailed, lay_out, pixel_sizes};
pub use model::{Edge, Face, MeshCopy, Model, SourceTri, Tri};
pub use start::{Image, Indexed, StartPaint, SurfacePaint};
pub use texels::{PixelArea, Texels};
pub use unfold::{Island, Seams, auto_unfold, unfold};

/// A rectangle of whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct URect {
    pub min: glam::UVec2,
    /// Just past the last pixel.
    pub max: glam::UVec2,
}
