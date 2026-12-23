//! The scene walk, where each node puts things, and the rest pose of skins.

use std::collections::HashMap;
use std::rc::Rc;

use minibrush_core::glam::{DMat4, DQuat, DVec3};
use serde_json::Value;

use crate::accessor::{Accessor, numbers, optional};
use crate::container::list;
use crate::{OpenError, damaged};

/// The node tree, with every node's place in the world.
pub(crate) struct Nodes {
    children: Vec<Vec<usize>>,
    pub world: Vec<DMat4>,
}

impl Nodes {
    pub fn new(json: &Value) -> Result<Nodes, OpenError> {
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
pub(crate) fn mesh_uses(
    json: &Value,
    nodes: &Nodes,
) -> Result<Vec<(usize, Vec<usize>)>, OpenError> {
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
pub(crate) struct Skin {
    /// Each joint's world matrix by its inverse bind.
    joints: Vec<DMat4>,
    /// Whether the joints all agree, so that the pose is one transform.
    uniform: bool,
}

impl Skin {
    /// Poses the joints of an entry of `skins`. `bind` is the accessor its
    /// `inverseBindMatrices` names.
    pub fn new(skin: &Value, nodes: &Nodes, bind: Option<&Accessor>) -> Result<Skin, OpenError> {
        let joints = indices(skin, "joints", nodes.world.len())?;
        if bind.is_some_and(|b| b.width != 16) {
            return Err(damaged());
        }
        let joints = joints
            .iter()
            .enumerate()
            .map(|(i, &node)| {
                Ok(match bind {
                    Some(b) => nodes.world[node] * DMat4::from_cols_array(&b.read(i)?),
                    None => nodes.world[node],
                })
            })
            .collect::<Result<Vec<_>, OpenError>>()?;
        let uniform = joints.iter().all(|m| *m == joints[0]);
        Ok(Skin { joints, uniform })
    }
}

/// Where one node puts a mesh.
pub(crate) struct Pose {
    pub world: DMat4,
    /// The number and pose of the skin, for a skinned mesh.
    pub skin: Option<(usize, Rc<Skin>)>,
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
    pub fn to(&self, other: &Pose) -> Option<DMat4> {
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
pub(crate) struct Vertices<'a> {
    pub position: Rc<Accessor<'a>>,
    /// Pairs of joints and weights.
    pub skin: Vec<(Rc<Accessor<'a>>, Rc<Accessor<'a>>)>,
}

impl Vertices<'_> {
    /// The vertex in the world, and whether the transform placing it mirrors.
    pub fn place(&self, pose: &Pose, v: usize) -> Result<(DVec3, bool), OpenError> {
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
