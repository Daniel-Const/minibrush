//! What a file brings with it.

use std::sync::Arc;

use glam::{UVec2, Vec2};

/// The paint a model arrives with. Per-triangle lists are in the order of
/// [`crate::Model::tris`], and follow their corner order.
#[derive(Clone, Debug)]
pub struct StartPaint {
    /// Indexed by [`crate::Tri::surface`].
    pub surfaces: Vec<SurfacePaint>,
    /// 0 to 1 across the picture, y down, and outside that where a texture
    /// repeats. Always finite. `None` if any surface lacks UVs.
    pub uv: Option<Vec<[Vec2; 3]>>,
    /// sRGB, with linear alpha.
    pub vertex_colours: Option<Vec<[[u8; 4]; 3]>>,
}

#[derive(Clone, Debug)]
pub struct SurfacePaint {
    /// sRGB, with linear alpha. It tints the image, if there is one.
    pub colour: [u8; 4],
    pub image: Option<Arc<Image>>,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub size: UVec2,
    /// sRGB, row by row from the top.
    pub rgba: Vec<[u8; 4]>,
    /// The palette form, for pictures minibrush made.
    pub ours: Option<Indexed>,
}

/// A picture as palette indices.
#[derive(Clone, Debug)]
pub struct Indexed {
    /// One index into `entries` per pixel.
    pub px: Vec<u8>,
    pub entries: Vec<[u8; 4]>,
    /// The first entry and length of each ramp.
    pub ramps: Vec<(u8, u8)>,
}
