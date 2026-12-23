//! Turning a document into a model and its starting paint.

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use minibrush_core::glam::{DMat4, DVec3, Vec2, dvec2};
use minibrush_core::{Image, MeshCopy, Model, SourceTri, StartPaint, SurfacePaint};
use serde_json::Value;

use crate::accessor::{Accessor, numbers, optional, required, view};
use crate::container::{Container, list, strip_scheme};
use crate::scene::{Nodes, Pose, Skin, Vertices, mesh_uses};
use crate::{OpenError, Opened, broken, damaged, image};

/// Far more than a 256 pixel texture can cover, but small enough to hold.
const MAX_TRIS: usize = 1_000_000;
/// Sets of four joints read for one vertex.
const MAX_JOINT_SETS: usize = 4;
/// Sparse entries over all accessors. Each is kept, and accessors can share
/// the bytes behind them.
const MAX_SPARSE: usize = 4_000_000;

/// The file as read, kept so that saving loses nothing.
#[allow(dead_code)] // read by saving
pub struct GltfSource {
    pub(crate) json: Value,
    pub(crate) buffers: Vec<Vec<u8>>,
    /// The bytes behind each image's `uri`.
    pub(crate) images: Vec<Option<Vec<u8>>>,
    /// `prims[s]` made surface `s`; their triangles are consecutive.
    pub(crate) prims: Vec<PrimRef>,
}

#[allow(dead_code)] // read by saving
pub(crate) struct PrimRef {
    pub mesh: usize,
    pub prim: usize,
    /// The source vertex of each corner, three a triangle, in the file's order.
    pub corners: Vec<u32>,
    /// The model's corners 1 and 2 are swapped compared with `corners`,
    /// because the mesh is mirrored.
    pub flipped: bool,
}

pub(crate) fn read(container: Container) -> Result<Opened, OpenError> {
    let Container {
        json,
        buffers,
        images,
    } = container;
    let mut reader = Reader {
        json: &json,
        buffers: &buffers,
        accessors: HashMap::new(),
        sparse: 0,
        skins: HashMap::new(),
        transforms: HashMap::new(),
        materials: Materials {
            json: &json,
            buffers: &buffers,
            files: &images,
            decoded: HashMap::new(),
            pixels: image::MAX_PIXELS,
            missing: BTreeSet::new(),
        },
        tris: Vec::new(),
        uv: Some(Vec::new()),
        colours: Vec::new(),
        coloured: false,
        surfaces: Vec::new(),
        prims: Vec::new(),
        copies: Vec::new(),
    };
    let nodes = Nodes::new(&json)?;
    for (mesh, uses) in mesh_uses(&json, &nodes)? {
        reader.mesh(&nodes, mesh, &uses)?;
    }
    if reader.tris.is_empty() {
        return Err(OpenError::Empty);
    }

    let made_by_us = reader
        .surfaces
        .iter()
        .any(|s| s.image.as_ref().is_some_and(|i| i.ours.is_some()));
    let start = StartPaint {
        surfaces: reader.surfaces,
        uv: reader.uv,
        vertex_colours: reader.coloured.then_some(reader.colours),
    };
    let missing_images = reader.materials.missing_names();
    let model = Model::build(reader.tris, reader.copies);
    let prims = reader.prims;
    Ok(Opened {
        model,
        start,
        missing_images,
        made_by_us,
        source: GltfSource {
            json,
            buffers,
            images,
            prims,
        },
    })
}

struct Reader<'a> {
    json: &'a Value,
    buffers: &'a [Vec<u8>],
    /// Shared, so that primitives using one accessor read its sparse list once.
    accessors: HashMap<usize, Rc<Accessor<'a>>>,
    /// Sparse entries held by `accessors`.
    sparse: usize,
    skins: HashMap<usize, Rc<Skin>>,
    /// The transform from one skin's pose to another's, if there is one.
    transforms: HashMap<(usize, usize), Option<DMat4>>,
    materials: Materials<'a>,
    tris: Vec<SourceTri>,
    uv: Option<Vec<[Vec2; 3]>>,
    colours: Vec<[[u8; 4]; 3]>,
    coloured: bool,
    surfaces: Vec<SurfacePaint>,
    prims: Vec<PrimRef>,
    copies: Vec<MeshCopy>,
}

impl<'a> Reader<'a> {
    fn accessor(&mut self, index: usize) -> Result<Rc<Accessor<'a>>, OpenError> {
        if let Some(found) = self.accessors.get(&index) {
            return Ok(found.clone());
        }
        let new = Rc::new(Accessor::new(self.json, self.buffers, index)?);
        self.sparse += new.sparse_len();
        if self.sparse > MAX_SPARSE {
            return Err(broken("This model is too complex for minibrush."));
        }
        self.accessors.insert(index, new.clone());
        Ok(new)
    }

    fn skin(&mut self, nodes: &Nodes, index: usize) -> Result<Rc<Skin>, OpenError> {
        if let Some(found) = self.skins.get(&index) {
            return Ok(found.clone());
        }
        let skin = list(self.json, "skins").get(index).ok_or_else(damaged)?;
        let bind = match optional(skin, "inverseBindMatrices")? {
            Some(i) => Some(self.accessor(i)?),
            None => None,
        };
        let new = Rc::new(Skin::new(skin, nodes, bind.as_deref())?);
        self.skins.insert(index, new.clone());
        Ok(new)
    }

    /// The accessor an attribute names, checked to have `widths` numbers.
    fn attribute(
        &mut self,
        attributes: &Value,
        name: &str,
        widths: &[usize],
    ) -> Result<Option<Rc<Accessor<'a>>>, OpenError> {
        let Some(index) = optional(attributes, name)? else {
            return Ok(None);
        };
        let accessor = self.accessor(index)?;
        if !widths.contains(&accessor.width) {
            return Err(damaged());
        }
        Ok(Some(accessor))
    }

    /// Adds a mesh where its first node puts it, and copies for the others.
    fn mesh(&mut self, nodes: &Nodes, mesh: usize, uses: &[usize]) -> Result<(), OpenError> {
        let json = self.json;
        let mut poses = Vec::with_capacity(uses.len());
        for &node in uses {
            let skin = match optional(&json["nodes"][node], "skin")? {
                Some(i) => Some((i, self.skin(nodes, i)?)),
                None => None,
            };
            poses.push(Pose {
                world: nodes.world[node],
                skin,
            });
        }
        // A node scaled to nothing can't be copied from, so another goes first.
        let first = poses
            .iter()
            .position(|p| p.skin.is_some() || p.world.determinant() != 0.0)
            .unwrap_or(0);

        let surfaces = self.surfaces.len() as u32;
        let primitives = json["meshes"][mesh]["primitives"]
            .as_array()
            .ok_or_else(damaged)?;
        let mut skinned = false;
        for (prim, primitive) in primitives.iter().enumerate() {
            skinned |= self.primitive(mesh, prim, primitive, &poses[first])?;
        }
        let surfaces = surfaces..self.surfaces.len() as u32;
        if surfaces.is_empty() {
            return Ok(());
        }
        // Without joints on the vertices, a skin moves nothing.
        if !skinned {
            poses.iter_mut().for_each(|p| p.skin = None);
        }
        let from = &poses[first];
        for (i, pose) in poses.iter().enumerate() {
            if i == first {
                continue;
            }
            // Comparing two skins takes a while, and many nodes can share them.
            let transform = match (&from.skin, &pose.skin) {
                (Some((a, _)), Some((b, _))) => *self
                    .transforms
                    .entry((*a, *b))
                    .or_insert_with(|| from.to(pose)),
                _ => from.to(pose),
            };
            if let Some(transform) = transform {
                self.copies.push(MeshCopy {
                    surfaces: surfaces.clone(),
                    transform: transform.as_mat4(),
                });
            }
        }
        Ok(())
    }

    /// Adds the triangles of one primitive. Returns whether it is skinned.
    fn primitive(
        &mut self,
        mesh: usize,
        prim: usize,
        primitive: &Value,
        pose: &Pose,
    ) -> Result<bool, OpenError> {
        // Points and lines can't be painted.
        let mode = optional(primitive, "mode")?.unwrap_or(4);
        if mode < 4 {
            return Ok(false);
        }
        if mode > 6 {
            return Err(damaged());
        }
        let attributes = &primitive["attributes"];
        let Some(position) = self.attribute(attributes, "POSITION", &[3])? else {
            return Ok(false);
        };
        let draco = &primitive["extensions"]["KHR_draco_mesh_compression"];
        let stored = &self.json["accessors"][required(attributes, "POSITION")?];
        if !draco.is_null() && stored.get("bufferView").is_none() {
            return Err(OpenError::Compressed("Draco".into()));
        }
        let order = match optional(primitive, "indices")? {
            Some(i) => Some(self.accessor(i)?),
            None => None,
        };
        let length = order.as_ref().map_or(position.count, |o| o.count);
        let count = if mode == 4 {
            length / 3
        } else {
            length.saturating_sub(2)
        };
        if count == 0 {
            return Ok(false);
        }
        if count > MAX_TRIS - self.tris.len() {
            return Err(broken("This model has too many triangles for minibrush."));
        }

        let mut vertices = Vertices {
            position,
            skin: Vec::new(),
        };
        if pose.skin.is_some() {
            for set in 0..MAX_JOINT_SETS {
                let joints = self.attribute(attributes, &format!("JOINTS_{set}"), &[4])?;
                let weights = self.attribute(attributes, &format!("WEIGHTS_{set}"), &[4])?;
                match (joints, weights) {
                    (Some(j), Some(w)) => vertices.skin.push((j, w)),
                    _ => break,
                }
            }
        }

        let material = self.materials.get(optional(primitive, "material")?)?;
        let uv = self.attribute(attributes, &format!("TEXCOORD_{}", material.uv_set), &[2])?;
        if uv.is_none() {
            self.uv = None;
        }
        let colour = self.attribute(attributes, "COLOR_0", &[3, 4])?;
        self.coloured |= colour.is_some();

        let mut corners = Vec::new();
        let mut flipped = None;
        let surface = self.surfaces.len() as u32;
        for t in 0..count {
            // The corner order glTF gives each mode.
            let at = match mode {
                4 => [3 * t, 3 * t + 1, 3 * t + 2],
                5 => [t, t + 1 + t % 2, t + 2 - t % 2],
                _ => [t + 1, t + 2, 0],
            };
            let mut tri = [0; 3];
            for (tri, at) in tri.iter_mut().zip(at) {
                *tri = match &order {
                    Some(order) => order.index(at)?,
                    None => at,
                };
            }
            corners.extend(tri.map(|v| v as u32));
            let mut placed = [(DVec3::ZERO, false); 3];
            for (placed, v) in placed.iter_mut().zip(tri) {
                *placed = vertices.place(pose, v)?;
            }
            // Mirroring turns faces inside out, so wind the model's the other way.
            let turn = if *flipped.get_or_insert(placed[0].1) {
                [0, 2, 1]
            } else {
                [0, 1, 2]
            };
            self.tris.push(SourceTri {
                pos: turn.map(|k| placed[k].0.as_vec3()),
                surface,
                weld_group: mesh as u32,
            });
            if let (Some(all), Some(uv)) = (&mut self.uv, &uv) {
                let mut out = [Vec2::ZERO; 3];
                for (out, k) in out.iter_mut().zip(turn) {
                    *out = material.place(uv.read(tri[k])?);
                }
                all.push(out);
            }
            let mut out = [[255; 4]; 3];
            if let Some(colour) = &colour {
                for (out, k) in out.iter_mut().zip(turn) {
                    let mut c = colour.read(tri[k])?;
                    if colour.width == 3 {
                        c[3] = 1.0;
                    }
                    *out = srgb(c);
                }
            }
            self.colours.push(out);
        }
        self.surfaces.push(SurfacePaint {
            colour: material.colour,
            image: material.image,
        });
        self.prims.push(PrimRef {
            mesh,
            prim,
            corners,
            flipped: flipped.unwrap_or(false),
        });
        Ok(!vertices.skin.is_empty())
    }
}

/// A linear colour with alpha to sRGB bytes. Alpha stays linear.
fn srgb([r, g, b, a]: [f64; 4]) -> [u8; 4] {
    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let [r, g, b] = [r, g, b].map(|c| {
        byte(if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        })
    });
    [r, g, b, byte(a)]
}

/// Zero in place of anything that isn't a number.
fn finite(uv: Vec2) -> Vec2 {
    Vec2::from_array(uv.to_array().map(|c| if c.is_finite() { c } else { 0.0 }))
}

/// What a material says about the base colour.
struct Material {
    colour: [u8; 4],
    image: Option<Arc<Image>>,
    uv_set: usize,
    /// `KHR_texture_transform`: scale, then turn, then move.
    offset: [f64; 2],
    rotation: f64,
    scale: [f64; 2],
}

impl Material {
    fn place(&self, [u, v]: [f64; 2]) -> Vec2 {
        // Cleaned first, or a turn would spread a bad number to both parts.
        let [u, v] = [u, v].map(|c| if c.is_finite() { c } else { 0.0 });
        let p = dvec2(u, v) * dvec2(self.scale[0], self.scale[1]);
        let (sin, cos) = self.rotation.sin_cos();
        // Counter-clockwise on the picture, where v runs downwards. The GLSL
        // in the extension's README has the signs the other way; its text, its
        // examples and other viewers agree with this.
        let turned = dvec2(cos * p.x + sin * p.y, cos * p.y - sin * p.x);
        finite((turned + dvec2(self.offset[0], self.offset[1])).as_vec2())
    }
}

struct Materials<'a> {
    json: &'a Value,
    buffers: &'a [Vec<u8>],
    files: &'a [Option<Vec<u8>>],
    /// By image index, so each is decoded once and shared.
    decoded: HashMap<usize, Option<Arc<Image>>>,
    /// Pixels still allowed.
    pixels: usize,
    /// Images wanted and not had. Sorted, so they come out in file order.
    missing: BTreeSet<usize>,
}

impl Materials<'_> {
    fn get(&mut self, index: Option<usize>) -> Result<Material, OpenError> {
        let empty = Value::Null;
        let material = match index {
            Some(i) => list(self.json, "materials").get(i).ok_or_else(damaged)?,
            None => &empty,
        };
        let pbr = &material["pbrMetallicRoughness"];
        let texture = &pbr["baseColorTexture"];
        let transform = &texture["extensions"]["KHR_texture_transform"];
        let uv_set = match optional(transform, "texCoord")? {
            Some(set) => set,
            None => optional(texture, "texCoord")?.unwrap_or(0),
        };
        let rotation = match transform.get("rotation") {
            Some(v) => v.as_f64().ok_or_else(damaged)?,
            None => 0.0,
        };
        Ok(Material {
            colour: srgb(numbers(pbr, "baseColorFactor", [1.0; 4])?),
            image: optional(texture, "index")?.and_then(|t| self.image(t)),
            uv_set,
            offset: numbers(transform, "offset", [0.0; 2])?,
            rotation,
            scale: numbers(transform, "scale", [1.0; 2])?,
        })
    }

    /// `None` if anything on the way to the picture is missing or unreadable.
    fn image(&mut self, texture: usize) -> Option<Arc<Image>> {
        let texture = list(self.json, "textures").get(texture)?;
        let index = optional(texture, "source").ok()??;
        if let Some(found) = self.decoded.get(&index) {
            return found.clone();
        }
        let image = self.decode(index).map(Arc::new);
        if image.is_none() {
            self.missing.insert(index);
        }
        self.decoded.insert(index, image.clone());
        image
    }

    fn decode(&mut self, index: usize) -> Option<Image> {
        let stored = list(self.json, "images").get(index)?;
        let bytes = match optional(stored, "bufferView").ok()? {
            Some(i) => view(self.json, self.buffers, i).ok()?.0,
            None => self.files.get(index)?.as_deref()?,
        };
        image::decode(bytes, &mut self.pixels)
    }

    /// What to call each image in `missing` when telling someone about it.
    fn missing_names(&self) -> Vec<String> {
        self.missing
            .iter()
            .map(|&i| {
                let image = &self.json["images"][i];
                // A data URI is the picture itself, which is no name for it.
                image["uri"]
                    .as_str()
                    .filter(|uri| strip_scheme(uri, "data:").is_none())
                    .or_else(|| image["name"].as_str().filter(|n| !n.is_empty()))
                    .map_or_else(|| format!("image {i}"), str::to_owned)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A triangle with red, green and blue corners, after some lines.
    fn triangle(scale: [i32; 3]) -> Opened {
        let positions = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.];
        let uvs = [0f32, 0., 1., 0., 0., 1.];
        let colours = [1f32, 0., 0., 0., 1., 0., 0., 0., 1.];
        let buffer: Vec<u8> = positions
            .iter()
            .chain(&uvs)
            .chain(&colours)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let json = json!({
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "scale": scale}],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0}, "mode": 1},
                {"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "COLOR_0": 2}}
            ]}],
            "buffers": [{"byteLength": 96}],
            "bufferViews": [{"buffer": 0, "byteLength": 96}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 0, "byteOffset": 36, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 0, "byteOffset": 60, "componentType": 5126, "count": 3, "type": "VEC3"}
            ]
        });
        read(Container {
            json,
            buffers: vec![buffer],
            images: Vec::new(),
        })
        .unwrap()
    }

    #[test]
    fn mirrored_triangles_swap_corners_but_keep_the_file_order() {
        for (scale, flipped, order) in
            [([1, 1, 1], false, [0, 1, 2]), ([-1, 1, 1], true, [0, 2, 1])]
        {
            let o = triangle(scale);
            let [prim] = &o.source.prims[..] else {
                panic!("one painted primitive");
            };
            assert_eq!((prim.mesh, prim.prim, prim.flipped), (0, 1, flipped));
            assert_eq!(prim.corners, [0, 1, 2]);
            let uv = [[0., 0.], [1., 0.], [0., 1.]].map(Vec2::from_array);
            assert_eq!(o.start.uv.unwrap()[0], order.map(|k| uv[k]));
            let rgb = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
            assert_eq!(o.start.vertex_colours.unwrap()[0], order.map(|k| rgb[k]));
            assert!(o.model.tris[0].normal.z > 0.0);
        }
    }
}
