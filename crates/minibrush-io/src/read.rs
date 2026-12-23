//! Turning a document into a model and its starting paint.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use minibrush_core::glam::{DMat4, DQuat, DVec3, Vec2, dvec2};
use minibrush_core::{Image, MeshCopy, Model, SourceTri, StartPaint, SurfacePaint};
use serde_json::Value;

use crate::accessor::{Accessor, optional, required, view};
use crate::container::{Container, list};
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
    let model = Model::build(reader.tris, reader.copies);
    let prims = reader.prims;
    Ok(Opened {
        model,
        start,
        made_by_us,
        source: GltfSource {
            json,
            buffers,
            images,
            prims,
        },
    })
}

/// The node tree, with every node's place in the world.
struct Nodes {
    children: Vec<Vec<usize>>,
    world: Vec<DMat4>,
}

impl Nodes {
    fn new(json: &Value) -> Result<Nodes, OpenError> {
        let nodes = list(json, "nodes");
        let mut children = Vec::with_capacity(nodes.len());
        let mut local = Vec::with_capacity(nodes.len());
        let mut parent = vec![None; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            let below = indices(node, "children", nodes.len())?;
            for &child in &below {
                parent[child].get_or_insert(i);
            }
            children.push(below);
            local.push(local_transform(node)?);
        }

        // Walk up to a node already placed, then place the chain downwards.
        let mut world: Vec<Option<DMat4>> = vec![None; nodes.len()];
        let mut waiting = vec![false; nodes.len()];
        let mut chain = Vec::new();
        for start in 0..nodes.len() {
            let mut at = Some(start);
            // Meeting a node already in the chain means a cycle; cut it there.
            while let Some(i) = at.filter(|&i| world[i].is_none() && !waiting[i]) {
                waiting[i] = true;
                chain.push(i);
                at = parent[i];
            }
            let mut above = at.and_then(|i| world[i]).unwrap_or(DMat4::IDENTITY);
            while let Some(i) = chain.pop() {
                above *= local[i];
                world[i] = Some(above);
            }
        }
        Ok(Nodes {
            children,
            world: world.into_iter().map(Option::unwrap_or_default).collect(),
        })
    }
}

/// A list of indices below `limit`, empty if absent.
fn indices(value: &Value, key: &str, limit: usize) -> Result<Vec<usize>, OpenError> {
    let Some(list) = value.get(key) else {
        return Ok(Vec::new());
    };
    list.as_array()
        .ok_or_else(damaged)?
        .iter()
        .map(|v| {
            let i = v.as_u64().and_then(|i| usize::try_from(i).ok());
            i.filter(|&i| i < limit).ok_or_else(damaged)
        })
        .collect()
}

/// `N` numbers, or `default` if absent.
fn numbers<const N: usize>(
    value: &Value,
    key: &str,
    default: [f64; N],
) -> Result<[f64; N], OpenError> {
    let Some(list) = value.get(key) else {
        return Ok(default);
    };
    let list = list
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or_else(damaged)?;
    let mut out = default;
    for (out, v) in out.iter_mut().zip(list) {
        *out = v.as_f64().ok_or_else(damaged)?;
    }
    Ok(out)
}

fn local_transform(node: &Value) -> Result<DMat4, OpenError> {
    if node.get("matrix").is_some() {
        let matrix = numbers(node, "matrix", [0.0; 16])?;
        return Ok(DMat4::from_cols_array(&matrix));
    }
    let [x, y, z, w] = numbers(node, "rotation", [0.0, 0.0, 0.0, 1.0])?;
    let rotation = DQuat::from_xyzw(x, y, z, w);
    let length = rotation.length();
    let rotation = if length > 0.0 && length.is_finite() {
        rotation * length.recip()
    } else {
        DQuat::IDENTITY
    };
    Ok(DMat4::from_scale_rotation_translation(
        DVec3::from_array(numbers(node, "scale", [1.0; 3])?),
        rotation,
        DVec3::from_array(numbers(node, "translation", [0.0; 3])?),
    ))
}

/// The meshes in the scene with the nodes using each, in the order a depth
/// first walk meets them.
fn mesh_uses(json: &Value, nodes: &Nodes) -> Result<Vec<(usize, Vec<usize>)>, OpenError> {
    let count = nodes.world.len();
    let scenes = list(json, "scenes");
    let roots = if scenes.is_empty() {
        // No scene to say what to show, so show every tree.
        let mut child = vec![false; count];
        nodes
            .children
            .iter()
            .flatten()
            .for_each(|&c| child[c] = true);
        (0..count).filter(|&i| !child[i]).collect()
    } else {
        let scene = optional(json, "scene")?.unwrap_or(0);
        indices(scenes.get(scene).ok_or_else(damaged)?, "nodes", count)?
    };

    let mut uses: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut slot = HashMap::new();
    let mut seen = vec![false; count];
    let mut stack: Vec<usize> = roots.into_iter().rev().collect();
    while let Some(i) = stack.pop() {
        // A node met again is a cycle or a shared child. Neither is allowed.
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        stack.extend(nodes.children[i].iter().rev());
        if let Some(mesh) = optional(&json["nodes"][i], "mesh")? {
            if mesh >= list(json, "meshes").len() {
                return Err(damaged());
            }
            let at = *slot.entry(mesh).or_insert_with(|| {
                uses.push((mesh, Vec::new()));
                uses.len() - 1
            });
            uses[at].1.push(i);
        }
    }
    Ok(uses)
}

/// A skin in its rest pose.
struct Skin {
    /// Each joint's world matrix by its inverse bind.
    joints: Vec<DMat4>,
    /// Whether the joints all agree, so that the pose is one transform.
    uniform: bool,
}

/// Where one node puts a mesh.
struct Pose {
    world: DMat4,
    /// The number and pose of the skin, for a skinned mesh.
    skin: Option<(usize, Rc<Skin>)>,
}

impl Pose {
    /// The matrices that place vertices, as one if they all agree.
    fn matrices(&self) -> &[DMat4] {
        match &self.skin {
            None => std::slice::from_ref(&self.world),
            Some((_, s)) if s.uniform => &s.joints[..s.joints.len().min(1)],
            Some((_, s)) => &s.joints,
        }
    }

    /// The transform taking this pose to `other`, if one does it all.
    fn to(&self, other: &Pose) -> Option<DMat4> {
        let (a, b) = (self.matrices(), other.matrices());
        if a.len() != b.len() {
            return None;
        }
        let (i, inverse) = a.iter().enumerate().find_map(|(i, m)| {
            let inverse = m.inverse();
            (m.determinant() != 0.0 && inverse.is_finite()).then_some((i, inverse))
        })?;
        let transform = b[i] * inverse;
        let same = a.iter().zip(b).all(|(a, b)| {
            let scale = b.to_cols_array().iter().fold(1.0f64, |s, v| s.max(v.abs()));
            (transform * *a).abs_diff_eq(*b, 1e-4 * scale)
        });
        same.then_some(transform)
    }
}

/// The accessors of one vertex: where it is, and what moves it.
struct Vertices<'a> {
    position: Rc<Accessor<'a>>,
    /// Pairs of joints and weights.
    skin: Vec<(Rc<Accessor<'a>>, Rc<Accessor<'a>>)>,
}

impl Vertices<'_> {
    /// The vertex in the world, and whether the transform placing it mirrors.
    fn place(&self, pose: &Pose, v: usize) -> Result<(DVec3, bool), OpenError> {
        let p = DVec3::from_array(self.position.read(v)?);
        let matrix = match &pose.skin {
            Some((_, skin)) if !self.skin.is_empty() => {
                let mut sum = DMat4::ZERO;
                let mut total = 0.0;
                for (which, weights) in &self.skin {
                    let which: [f64; 4] = which.read(v)?;
                    let weights: [f64; 4] = weights.read(v)?;
                    for (joint, weight) in which.into_iter().zip(weights) {
                        if weight != 0.0 {
                            let joint = skin.joints.get(joint as usize).ok_or_else(damaged)?;
                            sum += *joint * weight;
                            total += weight;
                        }
                    }
                }
                // A vertex bound to nothing stays where the mesh has it.
                if total > 0.0 {
                    sum * f64::recip(total)
                } else {
                    DMat4::IDENTITY
                }
            }
            _ => pose.world,
        };
        Ok((matrix.transform_point3(p), matrix.determinant() < 0.0))
    }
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
        let joints = indices(skin, "joints", nodes.world.len())?;
        let bind = match optional(skin, "inverseBindMatrices")? {
            Some(i) => Some(self.accessor(i)?),
            None => None,
        };
        if bind.as_ref().is_some_and(|b| b.width != 16) {
            return Err(damaged());
        }
        let joints = joints
            .iter()
            .enumerate()
            .map(|(i, &node)| {
                Ok(match &bind {
                    Some(b) => nodes.world[node] * DMat4::from_cols_array(&b.read(i)?),
                    None => nodes.world[node],
                })
            })
            .collect::<Result<Vec<_>, OpenError>>()?;
        let uniform = joints.iter().all(|m| *m == joints[0]);
        let new = Rc::new(Skin { joints, uniform });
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
        let p = dvec2(u, v) * dvec2(self.scale[0], self.scale[1]);
        let (sin, cos) = self.rotation.sin_cos();
        let turned = dvec2(cos * p.x - sin * p.y, sin * p.x + cos * p.y);
        (turned + dvec2(self.offset[0], self.offset[1])).as_vec2()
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
