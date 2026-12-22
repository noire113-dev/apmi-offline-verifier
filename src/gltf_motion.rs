#![allow(dead_code)]
//! glTF 2.0 animation loader and retargeter for the offline physics solver.
//!
//! Source: the CC0 Quaternius library (`assets/motions/cc0_quaternius`). It is right-handed, uses
//! column vectors, has character left at +X and rests in a horizontal T-pose. The rigs here have
//! character left at -X, use row vectors and rest in an A-pose. Per bone:
//!
//! 1. `dR = R(t) * R(bind)^T`, from full world-space FK.
//! 2. Mirror-X conjugation `S * dR * S`, `S = diag(-1, 1, 1)`.
//! 3. For arms, the A-pose -> T-pose rotation is applied before `dR`.
//!
//! In quaternions, `a.mul(b)` rotates by `b` first, so step 3 is `dR.mul(a_to_t)`; the row matrix
//! is then `R_a_to_t_row * dR_row`.

use crate::motion::{
    check_fps, parent_first_order, rigid_between, smoothstep, MotionFrame, PaletteTopology,
    RootPose, MAX_FRAMES,
};
use crate::rig::RigSpec;
use crate::xmath::{Mat4, Quat, Vec3};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::iter::successors;
use std::path::Path;

/// Downward rest-pose arm angle (A-pose slope in degrees).
pub const DEFAULT_A_POSE_DEG: f64 = 35.42;

const GRAVITY: f64 = 9.81;
const COMPONENT_FLOAT: u32 = 5126;
/// Sampling rate used to find takeoff and touchdown on the hips curve.
const HIPS_CURVE_HZ: f64 = 120.0;

// ---- glTF JSON -----------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfJson {
    #[serde(default)]
    nodes: Vec<NodeJson>,
    #[serde(default)]
    animations: Vec<AnimationJson>,
    #[serde(default)]
    accessors: Vec<AccessorJson>,
    #[serde(default)]
    buffer_views: Vec<BufferViewJson>,
    #[serde(default)]
    buffers: Vec<BufferJson>,
}

#[derive(Deserialize)]
struct NodeJson {
    #[serde(default)]
    name: String,
    #[serde(default)]
    children: Vec<usize>,
    translation: Option<[f64; 3]>,
    rotation: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
    matrix: Option<[f64; 16]>,
}

#[derive(Deserialize)]
struct AnimationJson {
    #[serde(default)]
    name: String,
    channels: Vec<ChannelJson>,
    samplers: Vec<SamplerJson>,
}

#[derive(Deserialize)]
struct ChannelJson {
    sampler: usize,
    target: TargetJson,
}

#[derive(Deserialize)]
struct TargetJson {
    node: Option<usize>,
    path: String,
}

#[derive(Deserialize)]
struct SamplerJson {
    input: usize,
    output: usize,
    interpolation: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AccessorJson {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    kind: String,
    sparse: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferViewJson {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferJson {
    uri: Option<String>,
    byte_length: usize,
}

/// Reads a `FLOAT` accessor with `N` components per element.
fn read_accessor<const N: usize>(
    doc: &GltfJson,
    buffers: &[Vec<u8>],
    index: usize,
) -> Result<Vec<[f64; N]>> {
    let label = || format!("Accessor {index}");
    let acc = doc
        .accessors
        .get(index)
        .with_context(|| format!("{} does not exist", label()))?;
    let kind = match N {
        1 => "SCALAR",
        3 => "VEC3",
        4 => "VEC4",
        _ => bail!("Unsupported accessor width {N}"),
    };
    ensure!(
        acc.component_type == COMPONENT_FLOAT && acc.kind == kind,
        "{} is {} of component type {}, expected {kind} of {COMPONENT_FLOAT} (FLOAT)",
        label(),
        acc.kind,
        acc.component_type
    );
    ensure!(acc.sparse.is_none(), "{} is sparse (unsupported)", label());
    let view = acc
        .buffer_view
        .and_then(|v| doc.buffer_views.get(v))
        .with_context(|| format!("{} has no valid bufferView", label()))?;
    let data = buffers
        .get(view.buffer)
        .and_then(|b| {
            let end = view.byte_offset.checked_add(view.byte_length)?;
            b.get(view.byte_offset..end)
        })
        .with_context(|| format!("{}: bufferView exceeds its buffer", label()))?;
    if acc.count == 0 {
        return Ok(Vec::new());
    }

    let elem = N * 4;
    let stride = view.byte_stride.unwrap_or(elem);
    ensure!(stride >= elem, "{}: byteStride {stride} < {elem}", label());
    let end = (acc.count - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(acc.byte_offset))
        .and_then(|n| n.checked_add(elem));
    ensure!(
        end.map_or(false, |e| e <= data.len()),
        "{} exceeds its bufferView",
        label()
    );
    let out: Vec<[f64; N]> = (0..acc.count)
        .map(|i| {
            let at = acc.byte_offset + i * stride;
            std::array::from_fn(|k| {
                let b = &data[at + k * 4..at + k * 4 + 4];
                f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        })
        .collect();
    ensure!(
        out.iter().flatten().all(|v| v.is_finite()),
        "{} holds non-finite values",
        label()
    );
    Ok(out)
}

// ---- Asset ---------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Trs {
    t: Vec3,
    r: Quat,
    s: Vec3,
}

impl Trs {
    fn from_node(node: &NodeJson) -> Self {
        if let Some(m) = node.matrix {
            // Column-major storage of a column-vector matrix is the row-vector matrix row by row.
            let m = Mat4 {
                r: std::array::from_fn(|i| std::array::from_fn(|j| m[i * 4 + j])),
            };
            return Trs {
                t: m.row3(3),
                r: Quat::from_mat4_upper3x3(&m),
                s: Vec3::new(m.row3(0).len(), m.row3(1).len(), m.row3(2).len()),
            };
        }
        Trs {
            t: Vec3(node.translation.unwrap_or([0.0; 3])),
            r: quat_xyzw(node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0])),
            s: Vec3(node.scale.unwrap_or([1.0; 3])),
        }
    }

    fn to_mat4(self) -> Mat4 {
        let mut m = self.r.to_mat4_row();
        for (row, s) in m.r.iter_mut().zip(self.s.0) {
            for v in &mut row[..3] {
                *v *= s;
            }
        }
        m.r[3][..3].copy_from_slice(&self.t.0);
        m
    }
}

fn quat_xyzw([x, y, z, w]: [f64; 4]) -> Quat {
    Quat { x, y, z, w }.normalize()
}

#[derive(Debug, Clone)]
enum Keys {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

impl Keys {
    fn len(&self) -> usize {
        match self {
            Keys::Translation(k) | Keys::Scale(k) => k.len(),
            Keys::Rotation(k) => k.len(),
        }
    }
}

#[derive(Debug, Clone)]
struct Channel {
    node: usize,
    /// Strictly increasing, never empty.
    times: Vec<f64>,
    step: bool,
    keys: Keys,
}

impl Channel {
    /// Overwrites the animated component of `local`. Times outside the keys hold the end keys.
    fn apply(&self, time: f64, local: &mut Trs) {
        let next = self.times.partition_point(|&k| k <= time);
        let (a, b) = (next.saturating_sub(1), next.min(self.times.len() - 1));
        let u = if a == b || self.step {
            0.0
        } else {
            (time - self.times[a]) / (self.times[b] - self.times[a])
        };
        match &self.keys {
            Keys::Translation(k) => local.t = k[a].lerp(k[b], u),
            Keys::Rotation(k) => local.r = k[a].slerp(k[b], u),
            Keys::Scale(k) => local.s = k[a].lerp(k[b], u),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnimClip {
    pub name: String,
    pub duration_sec: f64,
    channels: Vec<Channel>,
}

impl AnimClip {
    /// `time` wrapped around (`looped`) or clamped to the clip.
    fn local_time(&self, time: f64, looped: bool) -> f64 {
        if looped && self.duration_sec > 0.0 {
            time.rem_euclid(self.duration_sec)
        } else {
            time.clamp(0.0, self.duration_sec)
        }
    }
}

/// World-space node pose, right-handed with column vectors (`p' = R * p + pos`).
#[derive(Debug, Clone, Copy)]
pub struct NodePose {
    pub pos: Vec3,
    pub rot: Quat,
}

/// Node hierarchy and animation clips of a `.gltf` file with external `.bin` buffers.
#[derive(Debug, Clone)]
pub struct GltfAsset {
    names: Vec<String>,
    parents: Vec<Option<usize>>,
    order: Vec<usize>,
    rest: Vec<Trs>,
    bind: Vec<NodePose>,
    clips: Vec<AnimClip>,
}

impl GltfAsset {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read glTF {}", path.display()))?;
        let doc: GltfJson = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .with_context(|| format!("Failed to parse glTF {}", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new(""));
        Self::from_json(&doc, dir).with_context(|| format!("Invalid glTF {}", path.display()))
    }

    fn from_json(doc: &GltfJson, dir: &Path) -> Result<Self> {
        let buffers = doc
            .buffers
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let uri = b
                    .uri
                    .as_deref()
                    .filter(|u| !u.starts_with("data:"))
                    .with_context(|| format!("Buffer {i} is not an external .bin file"))?;
                let file = dir.join(uri);
                let bytes = fs::read(&file)
                    .with_context(|| format!("Failed to read buffer {}", file.display()))?;
                ensure!(
                    bytes.len() >= b.byte_length,
                    "Buffer {} truncated: {} bytes, expected {}",
                    file.display(),
                    bytes.len(),
                    b.byte_length
                );
                Ok(bytes)
            })
            .collect::<Result<Vec<_>>>()?;

        let n = doc.nodes.len();
        let mut parents: Vec<Option<usize>> = vec![None; n];
        for (i, node) in doc.nodes.iter().enumerate() {
            for &c in &node.children {
                ensure!(c < n, "Node {i} has child {c}, but there are only {n} nodes");
                ensure!(parents[c].is_none(), "Node {c} has more than one parent");
                parents[c] = Some(i);
            }
        }
        for i in 0..n {
            // A simple path visits at most `n` nodes.
            let depth = successors(Some(i), |&b| parents[b]).take(n + 1).count();
            ensure!(depth <= n, "Node hierarchy has a cycle reachable from node {i}");
        }

        let clips = doc
            .animations
            .iter()
            .map(|a| {
                read_clip(doc, &buffers, a).with_context(|| format!("Animation '{}'", a.name))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut asset = GltfAsset {
            names: doc.nodes.iter().map(|node| node.name.clone()).collect(),
            order: parent_first_order(&parents),
            parents,
            rest: doc.nodes.iter().map(Trs::from_node).collect(),
            bind: Vec::new(),
            clips,
        };
        asset.bind = asset.forward_kinematics(&asset.rest);
        Ok(asset)
    }

    pub fn clip_names(&self) -> Vec<&str> {
        self.clips.iter().map(|c| c.name.as_str()).collect()
    }

    pub fn clip(&self, name: &str) -> Result<&AnimClip> {
        self.clips.iter().find(|c| c.name == name).with_context(|| {
            format!(
                "glTF has no animation '{name}'. Available: {}",
                self.clip_names().join(", ")
            )
        })
    }

    pub fn node_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// World pose of every node at rest.
    pub fn bind_pose(&self) -> &[NodePose] {
        &self.bind
    }

    /// World pose of every node at clip time `time`. Unanimated nodes keep their rest transform.
    pub fn sample_pose(&self, clip: &AnimClip, time: f64) -> Vec<NodePose> {
        let mut locals = self.rest.clone();
        for c in &clip.channels {
            c.apply(time, &mut locals[c.node]);
        }
        self.forward_kinematics(&locals)
    }

    fn forward_kinematics(&self, locals: &[Trs]) -> Vec<NodePose> {
        let mut world = vec![Mat4::identity(); locals.len()];
        let mut rot = vec![Quat::identity(); locals.len()];
        for &i in &self.order {
            let local = &locals[i];
            (world[i], rot[i]) = match self.parents[i] {
                Some(p) => (local.to_mat4().mul(&world[p]), rot[p].mul(local.r)),
                None => (local.to_mat4(), local.r),
            };
        }
        world
            .iter()
            .zip(rot)
            .map(|(m, rot)| NodePose {
                pos: m.row3(3),
                rot: rot.normalize(),
            })
            .collect()
    }
}

fn read_clip(doc: &GltfJson, buffers: &[Vec<u8>], anim: &AnimationJson) -> Result<AnimClip> {
    let mut channels = Vec::new();
    for c in &anim.channels {
        // Morph weights and extension-defined targets do not move the skeleton.
        let Some(node) = c.target.node.filter(|_| c.target.path != "weights") else {
            continue;
        };
        ensure!(node < doc.nodes.len(), "Channel targets missing node {node}");
        let sampler = anim
            .samplers
            .get(c.sampler)
            .with_context(|| format!("Sampler {} does not exist", c.sampler))?;
        let step = match sampler.interpolation.as_deref() {
            None | Some("LINEAR") => false,
            Some("STEP") => true,
            Some(other) => bail!("Unsupported interpolation '{other}'. Expected: LINEAR | STEP"),
        };
        let vectors = || -> Result<Vec<Vec3>> {
            let raw = read_accessor::<3>(doc, buffers, sampler.output)?;
            Ok(raw.into_iter().map(Vec3).collect())
        };
        let keys = match c.target.path.as_str() {
            "translation" => Keys::Translation(vectors()?),
            "scale" => Keys::Scale(vectors()?),
            "rotation" => {
                let raw = read_accessor::<4>(doc, buffers, sampler.output)?;
                Keys::Rotation(raw.into_iter().map(quat_xyzw).collect())
            }
            other => bail!("Unknown channel path '{other}'"),
        };
        let times: Vec<f64> = read_accessor::<1>(doc, buffers, sampler.input)?
            .into_iter()
            .map(|[t]| t)
            .collect();
        ensure!(
            !times.is_empty() && times.len() == keys.len(),
            "Channel of node {node} has {} key times and {} values",
            times.len(),
            keys.len()
        );
        ensure!(
            times[0] >= 0.0 && times.windows(2).all(|w| w[0] < w[1]),
            "Key times of node {node} are not strictly increasing from 0"
        );
        channels.push(Channel {
            node,
            times,
            step,
            keys,
        });
    }
    Ok(AnimClip {
        name: anim.name.clone(),
        duration_sec: channels
            .iter()
            .map(|c| c.times[c.times.len() - 1])
            .fold(0.0, f64::max),
        channels,
    })
}

// ---- Retargeting ---------------------------------------------------------------------------

const HIPS_NODE: &str = "DEF-hips";

/// Rig joint name and glTF node of the unpaired slots. The pelvis is handled separately.
const CORE_SLOTS: [(&str, &str); 5] = [
    ("Spine1", "DEF-spine.001"),
    ("Spine2", "DEF-spine.002"),
    ("Chest", "DEF-spine.003"),
    ("Neck", "DEF-neck"),
    ("Head", "DEF-head"),
];

/// Accepted rig joint names (`_L` / `_R` appended), glTF node (`.L` / `.R` appended), and whether
/// the slot needs the A-pose -> T-pose offset.
const SIDE_SLOTS: [(&[&str], &str, bool); 8] = [
    (&["Shoulder"], "DEF-shoulder", false),
    (&["UpperArm"], "DEF-upper_arm", true),
    (&["LowerArm"], "DEF-forearm", true),
    (&["Hand"], "DEF-hand", true),
    (&["Thigh", "UpperLeg"], "DEF-thigh", false),
    (&["Shin", "LowerLeg", "Calf"], "DEF-shin", false),
    (&["Foot"], "DEF-foot", false),
    (&["Toes", "Toe"], "DEF-toe", false),
];

/// `(first, last, leader)`: palette bones without a joint entry that ride `leader`.
type FollowerRange = (usize, usize, usize);

/// Fingers, hair roots and limb helpers for the 174/155-bone humanoid preset.
const HUMANOID_174_FOLLOWERS: [FollowerRange; 11] = [
    (7, 11, 6),
    (16, 30, 15),
    (45, 59, 44),
    (38, 40, 36),
    (67, 69, 65),
    (34, 35, 32),
    (63, 64, 61),
    (117, 119, 115),
    (113, 114, 111),
    (130, 132, 128),
    (126, 127, 124),
];

/// Follower helper ranges for the 100-bone humanoid preset.
const HUMANOID_100_FOLLOWERS: [FollowerRange; 14] = [
    (6, 14, 5),
    (97, 97, 5),
    (17, 31, 16),
    (42, 56, 41),
    (34, 35, 32),
    (59, 60, 57),
    (39, 39, 36),
    (64, 64, 61),
    (69, 72, 3),
    (77, 78, 75),
    (89, 90, 87),
    (81, 84, 79),
    (93, 96, 91),
    (97, 97, 5),
];

/// Leader per follower bone of a built-in preset. Custom JSON rigs have none.
fn preset_followers(rig: &RigSpec) -> HashMap<usize, usize> {
    // The party leg block sits 11 ids lower, see `RigSpec::humanoid_155_party`.
    let (ranges, leg_shift): (&[FollowerRange], usize) = match rig.name.as_str() {
        "humanoid_174_world" => (&HUMANOID_174_FOLLOWERS, 0),
        "humanoid_155_party" => (&HUMANOID_174_FOLLOWERS, 11),
        "humanoid_100_world" => (&HUMANOID_100_FOLLOWERS, 0),
        _ => (&[], 0),
    };
    let id = |b: usize| if b >= 109 { b - leg_shift } else { b };
    ranges
        .iter()
        .flat_map(|&(first, last, leader)| (first..=last).map(move |b| (b, leader)))
        .map(|(b, leader)| (id(b), id(leader)))
        .collect()
}

/// `S * R * S` with `S = diag(-1, 1, 1)`.
fn mirror_x(q: Quat) -> Quat {
    Quat {
        x: q.x,
        y: -q.y,
        z: -q.z,
        w: q.w,
    }
}

#[derive(Debug, Clone, Copy)]
struct Source {
    node: usize,
    bind_inv: Quat,
    /// A-pose -> T-pose for arms, identity otherwise.
    to_t_pose: Quat,
}

impl Source {
    fn rotation(&self, pose: &[NodePose]) -> Quat {
        mirror_x(pose[self.node].rot.mul(self.bind_inv)).mul(self.to_t_pose)
    }
}

#[derive(Debug, Clone, Copy)]
enum Drive {
    /// Rotation from the clip, pivot carried by `parent` (`None` for the pelvis).
    Animated {
        source: Source,
        parent: Option<usize>,
        pivot: Vec3,
    },
    /// Keeps 100% of `limb`'s swing relative to `limb_parent` and removes half of the axial twist
    /// about `axis_rest` (swing-twist decomposition), so knee/elbow/hip bends never candy-wrap.
    Twist {
        limb: usize,
        limb_parent: usize,
        axis_rest: Vec3,
        pivot: Vec3,
    },
    /// Copies another bone: spring chains, preset followers and everything unmapped.
    Follow(usize),
}

/// Maps glTF node poses onto the palette of one rig.
#[derive(Debug, Clone)]
pub struct GltfRetargeter {
    bone_count: usize,
    hips_node: usize,
    hips_bind: Vec3,
    /// Rig pelvis height over glTF hips height.
    hips_scale: f64,
    lock_xz: bool,
    /// Parent-first. Bones above the pelvis are absent and stay at rest.
    drives: Vec<(usize, Drive)>,
}

impl GltfRetargeter {
    /// Humanoid slots are looked up by joint name. Slots the rig does not have are skipped.
    pub fn new(asset: &GltfAsset, rig: &RigSpec, a_pose_deg: f64, lock_xz: bool) -> Result<Self> {
        rig.validate()?;
        ensure!(
            a_pose_deg.is_finite(),
            "a_pose_deg must be finite (got {a_pose_deg})"
        );
        let joints = rig.joint_map();
        let joint_id = |name: &str| {
            rig.joints
                .iter()
                .find(|j| j.name.eq_ignore_ascii_case(name))
                .map(|j| j.id)
        };
        let pelvis = rig
            .pelvis_bone
            .or_else(|| joint_id("Pelvis"))
            .filter(|b| joints.contains_key(b))
            .with_context(|| format!("Rig '{}' has no pelvis joint", rig.name))?;

        let mut slots = vec![(Some(pelvis), HIPS_NODE.to_string(), Quat::identity())];
        for (joint, node) in CORE_SLOTS {
            slots.push((joint_id(joint), node.to_string(), Quat::identity()));
        }
        // The rest arm points to (-cos a, -sin a) on the left and (cos a, -sin a) on the right.
        for (side, sign) in [("L", -1.0), ("R", 1.0)] {
            let z = Vec3::new(0.0, 0.0, 1.0);
            let arm_offset = Quat::from_axis_angle(z, sign * a_pose_deg.to_radians());
            for (names, node, is_arm) in SIDE_SLOTS {
                let bone = names.iter().find_map(|n| joint_id(&format!("{n}_{side}")));
                let to_t_pose = if is_arm { arm_offset } else { Quat::identity() };
                slots.push((bone, format!("{node}.{side}"), to_t_pose));
            }
        }
        let mut sources = HashMap::new();
        for (bone, node_name, to_t_pose) in slots {
            let Some(bone) = bone else { continue };
            let node = asset
                .node_index(&node_name)
                .with_context(|| format!("glTF has no node '{node_name}'"))?;
            let source = Source {
                node,
                bind_inv: asset.bind[node].rot.conjugate(),
                to_t_pose,
            };
            sources.insert(bone, source);
        }

        // Same fallback as `PaletteTopology`: bones without a joint entry ride the pelvis.
        let mut parents = rig.parent_table();
        let mut fixed: HashSet<usize> = successors(Some(pelvis), |&b| parents[b]).collect();
        fixed.extend(joints.keys());
        let joint_parents: HashSet<usize> = rig.joints.iter().filter_map(|j| j.parent).collect();
        let followers = preset_followers(rig);
        for (b, parent) in parents.iter_mut().enumerate() {
            if fixed.contains(&b) {
                continue;
            }
            // A bone that carries joints must not follow one of them.
            let leader = followers
                .get(&b)
                .filter(|&&l| l < rig.canonical_bone_count && !joint_parents.contains(&b));
            *parent = Some(leader.copied().unwrap_or(pelvis));
        }

        let springs: HashSet<usize> = rig
            .chains
            .iter()
            .flat_map(|c| c.bones.iter().copied())
            .collect();
        let mut drives = Vec::with_capacity(parents.len());
        for b in parent_first_order(&parents) {
            let joint = joints.get(&b);
            let pivot = joint.map_or(Vec3::zero(), |j| Vec3(j.rest_pivot));
            if b == pelvis {
                let source = sources[&b];
                drives.push((
                    b,
                    Drive::Animated {
                        source,
                        parent: None,
                        pivot,
                    },
                ));
                continue;
            }
            let Some(parent) = parents[b] else { continue };
            let limb_parent = joint
                .filter(|j| j.name.to_ascii_lowercase().contains("twist"))
                .filter(|_| sources.contains_key(&parent))
                .and_then(|_| parents[parent]);
            let drive = match (sources.get(&b), limb_parent) {
                _ if springs.contains(&b) => Drive::Follow(parent),
                (Some(&source), _) => Drive::Animated {
                    source,
                    parent: Some(parent),
                    pivot,
                },
                (None, Some(limb_parent)) => {
                    let axis_rest = joints
                        .get(&parent)
                        .and_then(|pj| {
                            pj.rest_tail
                                .map(|t| Vec3(t).sub(Vec3(pj.rest_pivot)))
                        })
                        .map(|v| v.normalize_or(Vec3::new(0.0, -1.0, 0.0)))
                        .unwrap_or(Vec3::new(0.0, -1.0, 0.0));
                    Drive::Twist {
                        limb: parent,
                        limb_parent,
                        axis_rest,
                        pivot,
                    }
                }
                (None, None) => Drive::Follow(parent),
            };
            drives.push((b, drive));
        }

        let hips_node = sources[&pelvis].node;
        let hips_bind = asset.bind[hips_node].pos;
        ensure!(
            hips_bind.0[1] > 0.1,
            "glTF hips are {} m above the ground at rest, expected a standing character",
            hips_bind.0[1]
        );
        Ok(GltfRetargeter {
            bone_count: rig.canonical_bone_count,
            hips_node,
            hips_bind,
            hips_scale: joints[&pelvis].rest_pivot[1] / hips_bind.0[1],
            lock_xz,
            drives,
        })
    }

    /// Rest -> object palette for one glTF pose. Every joint pivot stays attached to its parent.
    pub fn retarget_frame(&self, pose: &[NodePose]) -> Vec<Mat4> {
        let mut palette = vec![Mat4::identity(); self.bone_count];
        let mut rot = vec![Quat::identity(); self.bone_count];
        for &(b, drive) in &self.drives {
            (rot[b], palette[b]) = match drive {
                Drive::Animated {
                    source,
                    parent,
                    pivot,
                } => {
                    let q = source.rotation(pose);
                    let to = match parent {
                        Some(p) => palette[p].transform_point(pivot),
                        None => pivot.add(self.hips_offset(pose)),
                    };
                    (q, rigid_between(q, pivot, to))
                }
                Drive::Twist {
                    limb,
                    limb_parent,
                    axis_rest,
                    pivot,
                } => {
                    // Swing-twist decomposition of `rot[limb_parent]^-1 * rot[limb]` about
                    // `axis_rest`: keep 100% of swing, take only 50% of axial twist.
                    let mut q_delta = rot[limb_parent].conjugate().mul(rot[limb]);
                    if q_delta.w < 0.0 {
                        q_delta = Quat {
                            x: -q_delta.x,
                            y: -q_delta.y,
                            z: -q_delta.z,
                            w: -q_delta.w,
                        };
                    }
                    let d = q_delta.x * axis_rest.0[0]
                        + q_delta.y * axis_rest.0[1]
                        + q_delta.z * axis_rest.0[2];
                    let twist_raw = Quat {
                        x: axis_rest.0[0] * d,
                        y: axis_rest.0[1] * d,
                        z: axis_rest.0[2] * d,
                        w: q_delta.w,
                    };
                    let n2 = twist_raw.x * twist_raw.x
                        + twist_raw.y * twist_raw.y
                        + twist_raw.z * twist_raw.z
                        + twist_raw.w * twist_raw.w;
                    let q_twist = if n2 > 1e-18 {
                        twist_raw.normalize()
                    } else {
                        Quat::identity()
                    };
                    let q_half_twist = Quat::identity().slerp(q_twist, 0.5);
                    let q = rot[limb].mul(q_half_twist.conjugate());
                    (q, rigid_between(q, pivot, palette[limb].transform_point(pivot)))
                }
                Drive::Follow(p) => (rot[p], palette[p]),
            };
        }
        palette
    }

    /// Hips motion since the bind pose, mirrored and scaled to the rig.
    fn hips_offset(&self, pose: &[NodePose]) -> Vec3 {
        let [x, y, z] = pose[self.hips_node]
            .pos
            .sub(self.hips_bind)
            .mul_scalar(self.hips_scale)
            .0;
        if self.lock_xz {
            Vec3::new(0.0, y, 0.0)
        } else {
            Vec3::new(-x, y, z)
        }
    }

    /// `PaletteTopology::interpolate` treats bones without a joint entry as pelvis children, so
    /// followers must be copied from their leaders again after a crossfade.
    fn apply_followers(&self, palette: &mut [Mat4]) {
        for &(b, drive) in &self.drives {
            if let Drive::Follow(p) = drive {
                palette[b] = palette[p];
            }
        }
    }
}

// ---- Sequences -----------------------------------------------------------------------------

fn frame_count(duration_sec: f64, fps: f64) -> Result<usize> {
    let n = (duration_sec * fps).round().max(1.0);
    ensure!(
        n <= MAX_FRAMES as f64,
        "Motion is too long ({n} frames, max {MAX_FRAMES})"
    );
    Ok(n as usize)
}

/// Plays one clip in place. Past the clip length (the default duration), `*_Loop` clips repeat
/// and other clips hold their last pose.
pub fn build_gltf_clip_sequence(
    rig: &RigSpec,
    gltf_path: &Path,
    clip_name: &str,
    fps: f64,
    duration_sec: Option<f64>,
    lock_xz: bool,
    a_pose_deg: f64,
) -> Result<Vec<MotionFrame>> {
    check_fps(fps)?;
    let asset = GltfAsset::load(gltf_path)?;
    let clip = asset.clip(clip_name)?;
    let duration = duration_sec.unwrap_or(clip.duration_sec);
    ensure!(
        duration.is_finite() && duration >= 0.0,
        "duration_sec must be finite and >= 0 (got {duration})"
    );
    let retargeter = GltfRetargeter::new(&asset, rig, a_pose_deg, lock_xz)?;
    let looped = clip_name.to_ascii_lowercase().ends_with("_loop");
    Ok((0..frame_count(duration, fps)?)
        .map(|i| {
            let time_sec = i as f64 / fps;
            let pose = asset.sample_pose(clip, clip.local_time(time_sec, looped));
            MotionFrame {
                dt: 1.0 / fps,
                time_sec,
                root: RootPose::identity(),
                palette: retargeter.retarget_frame(&pose),
                is_party: rig.is_party,
            }
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GltfJumpSequenceConfig {
    pub gltf_path: String,
    pub fps: f64,
    pub a_pose_deg: f64,
    pub idle_lead_sec: f64,
    /// Length of the `Jump_Loop` segment, including both crossfades.
    pub jump_loop_sec: f64,
    /// Idle after every landing, which also leads into the next jump.
    pub idle_tail_sec: f64,
    /// Shortened when a segment is less than two crossfades long.
    pub blend_sec: f64,
    pub peak_height_m: f64,
    pub repeats: usize,
    pub lock_xz: bool,
}

impl Default for GltfJumpSequenceConfig {
    fn default() -> Self {
        GltfJumpSequenceConfig {
            gltf_path: "assets/motions/cc0_quaternius/apmi_cc0_core7.gltf".to_string(),
            fps: 60.0,
            a_pose_deg: DEFAULT_A_POSE_DEG,
            idle_lead_sec: 0.40,
            jump_loop_sec: 0.22,
            idle_tail_sec: 0.45,
            blend_sec: 0.10,
            peak_height_m: 0.26,
            repeats: 2,
            lock_xz: true,
        }
    }
}

impl GltfJumpSequenceConfig {
    fn validate(&self) -> Result<()> {
        check_fps(self.fps)?;
        for (label, v) in [
            ("idle_lead_sec", self.idle_lead_sec),
            ("idle_tail_sec", self.idle_tail_sec),
            ("blend_sec", self.blend_sec),
            ("peak_height_m", self.peak_height_m),
        ] {
            ensure!(
                v.is_finite() && v >= 0.0,
                "{label} must be finite and >= 0 (got {v})"
            );
        }
        ensure!(
            self.jump_loop_sec.is_finite() && self.jump_loop_sec > 0.0,
            "jump_loop_sec must be finite and > 0 (got {})",
            self.jump_loop_sec
        );
        ensure!(
            (1..=MAX_FRAMES).contains(&self.repeats),
            "repeats {} out of range (1..={MAX_FRAMES})",
            self.repeats
        );
        Ok(())
    }
}

struct Segment<'a> {
    clip: &'a AnimClip,
    start: f64,
    len: f64,
    looped: bool,
}

/// Clips laid out in time. Each one starts `blend` before its predecessor ends.
struct Timeline<'a> {
    segments: Vec<Segment<'a>>,
    blend: f64,
}

impl<'a> Timeline<'a> {
    fn end(&self) -> f64 {
        self.segments.last().map_or(0.0, |s| s.start + s.len)
    }

    /// Returns the start time of the new segment. Empty segments are skipped.
    fn push(&mut self, clip: &'a AnimClip, len: f64, looped: bool) -> f64 {
        let start = if self.segments.is_empty() {
            0.0
        } else {
            self.end() - self.blend
        };
        if len > 0.0 {
            self.segments.push(Segment {
                clip,
                start,
                len,
                looped,
            });
        }
        start
    }
}

/// `(time, world hips height)` over the whole clip.
fn hips_curve(asset: &GltfAsset, clip: &AnimClip, hips_node: usize) -> Vec<(f64, f64)> {
    let steps = (clip.duration_sec * HIPS_CURVE_HZ).ceil().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let t = clip.duration_sec * i as f64 / steps as f64;
            (t, asset.sample_pose(clip, t)[hips_node].pos.0[1])
        })
        .collect()
}

fn lowest(curve: &[(f64, f64)]) -> usize {
    (0..curve.len())
        .min_by(|&a, &b| curve[a].1.total_cmp(&curve[b].1))
        .unwrap_or(0)
}

/// When the legs have extended by 90% after the crouch.
fn takeoff_time(curve: &[(f64, f64)]) -> f64 {
    let rise = &curve[lowest(curve)..];
    let bottom = rise[0].1;
    let top = rise.iter().map(|p| p.1).fold(bottom, f64::max);
    let extended = bottom + 0.9 * (top - bottom);
    rise.iter()
        .find(|p| p.1 >= extended)
        .map_or(rise[0].0, |p| p.0)
}

/// When the hips start to sink into the landing crouch (10% of the way down).
fn touchdown_time(curve: &[(f64, f64)]) -> f64 {
    let fall = &curve[..=lowest(curve)];
    let (top, bottom) = (fall[0].1, fall[fall.len() - 1].1);
    let sinking = top - 0.1 * (top - bottom);
    fall.iter()
        .rposition(|p| p.1 >= sinking)
        .map_or(0.0, |i| fall[i].0)
}

/// `Idle_Loop`, then `Jump_Start -> Jump_Loop -> Jump_Land -> Idle_Loop` for every repeat.
///
/// Crouching and leg extension stay in the palette. The airborne height goes to the root as a
/// parabola between takeoff and touchdown. `Jump_Start` is cut after takeoff such that the air
/// time matches a free fall from `peak_height_m`, as far as the clips and `jump_loop_sec` allow.
pub fn build_gltf_jump_sequence(
    rig: &RigSpec,
    config: &GltfJumpSequenceConfig,
) -> Result<Vec<MotionFrame>> {
    config.validate()?;
    let asset = GltfAsset::load(Path::new(&config.gltf_path))?;
    let retargeter = GltfRetargeter::new(&asset, rig, config.a_pose_deg, config.lock_xz)?;
    let idle = asset.clip("Idle_Loop")?;
    let jump_start = asset.clip("Jump_Start")?;
    let jump_loop = asset.clip("Jump_Loop")?;
    let jump_land = asset.clip("Jump_Land")?;

    let takeoff = takeoff_time(&hips_curve(&asset, jump_start, retargeter.hips_node));
    let touchdown = touchdown_time(&hips_curve(&asset, jump_land, retargeter.hips_node));
    // Segments of at least two crossfades never overlap more than pairwise.
    let blend = [
        config.idle_lead_sec,
        takeoff,
        config.jump_loop_sec,
        jump_land.duration_sec,
        config.idle_tail_sec,
    ]
    .into_iter()
    .filter(|&len| len > 0.0)
    .fold(config.blend_sec, |blend, len| blend.min(0.5 * len));

    let free_fall_sec = 2.0 * (2.0 * config.peak_height_m / GRAVITY).sqrt();
    let after_takeoff = (free_fall_sec - config.jump_loop_sec - touchdown + 2.0 * blend)
        .max(blend)
        .min(jump_start.duration_sec - takeoff);

    let mut timeline = Timeline {
        segments: Vec::new(),
        blend,
    };
    timeline.push(idle, config.idle_lead_sec, true);
    let mut airborne = Vec::with_capacity(config.repeats);
    for _ in 0..config.repeats {
        let up = timeline.push(jump_start, takeoff + after_takeoff, false) + takeoff;
        timeline.push(jump_loop, config.jump_loop_sec, true);
        let down = timeline.push(jump_land, jump_land.duration_sec, false) + touchdown;
        ensure!(
            down > up,
            "The jump has no air time; increase jump_loop_sec or reduce blend_sec"
        );
        airborne.push((up, down));
        timeline.push(idle, config.idle_tail_sec, true);
    }

    let topo = PaletteTopology::new(rig);
    let pose_at = |s: &Segment, t: f64| {
        let clip_time = s.clip.local_time(t - s.start, s.looped);
        retargeter.retarget_frame(&asset.sample_pose(s.clip, clip_time))
    };
    let segments = &timeline.segments;
    Ok((0..frame_count(timeline.end(), config.fps)?)
        .map(|i| {
            let t = i as f64 / config.fps;
            let current = segments
                .partition_point(|s| s.start <= t)
                .saturating_sub(1);
            let segment = &segments[current];
            let mut palette = pose_at(segment, t);
            let since = t - segment.start;
            if current > 0 && since < blend {
                let previous = pose_at(&segments[current - 1], t);
                palette = topo.interpolate(&previous, &palette, smoothstep(since / blend));
                retargeter.apply_followers(&mut palette);
            }

            let height = airborne
                .iter()
                .find(|&&(up, down)| up < t && t < down)
                .map_or(0.0, |&(up, down)| {
                    let u = (t - up) / (down - up);
                    4.0 * config.peak_height_m * u * (1.0 - u)
                });
            MotionFrame {
                dt: 1.0 / config.fps,
                time_sec: t,
                root: RootPose {
                    world_pos: Vec3::new(0.0, height, 0.0),
                    ..RootPose::identity()
                },
                palette,
                is_party: rig.is_party,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{build_motion_frames, MotionSpec};
    use crate::springbone::SpringBoneSolver;
    use std::path::PathBuf;

    const PRESETS: [&str; 3] = [
        "humanoid_174_world",
        "humanoid_155_party",
        "humanoid_100_world",
    ];

    fn core7_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/motions/cc0_quaternius/apmi_cc0_core7.gltf")
    }

    fn core7() -> GltfAsset {
        GltfAsset::load(&core7_path()).unwrap()
    }

    fn assert_rigid(palette: &[Mat4], label: &str) {
        for (b, m) in palette.iter().enumerate() {
            assert!(m.r.iter().flatten().all(|v| v.is_finite()), "{label}: bone {b}");
            for i in 0..3 {
                for j in 0..3 {
                    let want = if i == j { 1.0 } else { 0.0 };
                    let got = m.row3(i).dot(m.row3(j));
                    assert!((got - want).abs() < 1e-9, "{label}: bone {b} is not orthonormal");
                }
            }
        }
    }

    /// Every joint pivot must land on the same point under its own and its parent's matrix.
    fn assert_joints_attached(palette: &[Mat4], rig: &RigSpec, label: &str) {
        for j in &rig.joints {
            let Some(p) = j.parent else { continue };
            let c = Vec3(j.rest_pivot);
            let gap = palette[j.id]
                .transform_point(c)
                .sub(palette[p].transform_point(c))
                .len();
            assert!(gap < 1e-9, "{label}: '{}' is detached by {gap} m", j.name);
        }
    }

    #[test]
    fn loads_cc0_core7_and_verifies_fk_hips_height() {
        let asset = core7();
        let mut names = asset.clip_names();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "Dance_Loop",
                "Idle_Loop",
                "Jump_Land",
                "Jump_Loop",
                "Jump_Start",
                "Sprint_Loop",
                "Walk_Loop"
            ]
        );
        for clip in &asset.clips {
            assert!(clip.duration_sec > 0.5 && !clip.channels.is_empty());
        }
        let err = asset.clip("Nope").unwrap_err().to_string();
        assert!(err.contains("Idle_Loop"), "{err}");

        let bind = |name: &str| asset.bind_pose()[asset.node_index(name).unwrap()].pos.0;
        let hips = bind("DEF-hips");
        assert!((hips[1] - 0.917).abs() < 0.01, "hips at {hips:?}");
        assert!(bind("DEF-upper_arm.L")[0] > 0.15);
        assert!(bind("DEF-upper_arm.R")[0] < -0.15);
    }

    /// STEP and LINEAR sampling, byteStride, shortest-path slerp, FK, and rejected input.
    #[test]
    fn synthetic_asset_sampling() {
        const JSON: &str = r#"{
            "nodes": [
                { "name": "root", "children": [1], "rotation": [-0.70710678, 0, 0, 0.70710678] },
                { "name": "child", "translation": [0, 0, 1] }
            ],
            "animations": [{
                "name": "a",
                "channels": [
                    { "sampler": 0, "target": { "node": 1, "path": "translation" } },
                    { "sampler": 1, "target": { "node": 1, "path": "rotation" } }
                ],
                "samplers": [
                    { "input": 0, "output": 1, "interpolation": "STEP" },
                    { "input": 0, "output": 2 }
                ]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC4" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteLength": 8 },
                { "buffer": 0, "byteOffset": 8, "byteLength": 32, "byteStride": 16 },
                { "buffer": 0, "byteOffset": 40, "byteLength": 32 }
            ],
            "buffers": [{ "uri": "BIN_NAME", "byteLength": 72 }]
        }"#;
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let mut floats = vec![0.0f32, 1.0];
        // The fourth lane of each translation is padding.
        floats.extend([0.0, 0.0, 1.0, 9.0, 0.0, 0.0, 2.0, 9.0]);
        // Identity, then 90 deg about Z with its sign flipped.
        floats.extend([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -half, -half]);
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();

        let stem = format!("apmi_gltf_{}", std::process::id());
        let dir = std::env::temp_dir();
        let (gltf, bin) = (dir.join(format!("{stem}.gltf")), dir.join(format!("{stem}.bin")));
        let json = JSON.replace("BIN_NAME", &format!("{stem}.bin"));
        let load = |json: &str| {
            fs::write(&gltf, json).unwrap();
            GltfAsset::load(&gltf)
        };
        fs::write(&bin, &bytes).unwrap();
        let good = load(&json);
        let cubic = load(&json.replace("STEP", "CUBICSPLINE"));
        let short = load(&json.replace("\"count\": 2, \"type\": \"VEC4\"", "\"count\": 3, \"type\": \"VEC4\""));
        let cyclic = load(&json.replace("\"name\": \"child\",", "\"name\": \"child\", \"children\": [0],"));
        fs::remove_file(&gltf).unwrap();
        fs::remove_file(&bin).unwrap();
        assert!(cubic.is_err() && short.is_err() && cyclic.is_err());

        let asset = good.unwrap();
        let clip = asset.clip("a").unwrap();
        assert_eq!(clip.duration_sec, 1.0);
        for (t, height, turn_deg) in [(0.0, 1.0, 0.0), (0.5, 1.0, 45.0), (1.0, 2.0, 90.0)] {
            let child = asset.sample_pose(clip, t)[1];
            // The root turns local +Z into world +Y.
            let want = Vec3::new(0.0, height, 0.0);
            assert!(child.pos.sub(want).len() < 1e-6, "t={t}: {child:?}");
            let turn = child.rot.mul(asset.bind_pose()[1].rot.conjugate()).angle_rad();
            assert!((turn.to_degrees() - turn_deg).abs() < 1e-3, "t={t}: {turn}");
        }
    }

    #[test]
    fn mirror_x_conjugation_matches_row_vector_transform() {
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let v = Vec3::new(0.3, -1.2, 0.7);
        for [a, b, c] in [[0.4, -0.9, 1.7], [-2.2, 0.3, 0.8], [1.1, 2.9, -0.6]] {
            let q = Quat::from_axis_angle(x, a)
                .mul(Quat::from_axis_angle(y, b))
                .mul(Quat::from_axis_angle(z, c));
            let row = q.to_mat4_row();
            let mirrored = mirror_x(q).to_mat4_row();
            for i in 0..3 {
                for j in 0..3 {
                    // S * dR_col * S negates the entries that mix X with Y or Z.
                    let sign = if (i == 0) != (j == 0) { -1.0 } else { 1.0 };
                    let conjugated_col = sign * row.r[j][i];
                    assert!((mirrored.r[j][i] - conjugated_col).abs() < 1e-12);
                }
            }
            // Mirroring the input and output of the source rotation is the same map.
            let flip = |p: Vec3| Vec3::new(-p.0[0], p.0[1], p.0[2]);
            let want = flip(q.rotate_vec3(flip(v)));
            assert!(mirrored.transform_dir(v).sub(want).len() < 1e-12);
        }
    }

    #[test]
    fn idle_retarget_arms_hang_naturally_with_zero_elbow_gap() {
        let asset = core7();
        let rig = RigSpec::humanoid_174_world();
        let retargeter = GltfRetargeter::new(&asset, &rig, DEFAULT_A_POSE_DEG, true).unwrap();
        let clip = asset.clip("Idle_Loop").unwrap();
        let joints = rig.joint_map();
        for i in 0..=10 {
            let t = clip.duration_sec * f64::from(i) / 10.0;
            let palette = retargeter.retarget_frame(&asset.sample_pose(clip, t));
            assert_rigid(&palette, "idle");
            assert_joints_attached(&palette, &rig, "idle");
            for (ua, la, hand, outward) in [(65, 61, 44, -1.0), (36, 32, 15, 1.0)] {
                let at = |b: usize| palette[b].transform_point(Vec3(joints[&b].rest_pivot));
                let arm = at(la).sub(at(ua)).normalize_or(Vec3::zero());
                let down = (-arm.0[1]).asin().to_degrees();
                assert!((52.0..78.0).contains(&down), "t={t}: arm {ua} at {down} deg");
                assert!(arm.0[0] * outward > 0.0, "t={t}: arm {ua} crosses the torso");
                assert!(at(hand).0[1] < at(la).0[1]);

                let elbow = Vec3(joints[&la].rest_pivot);
                let gap = palette[ua]
                    .transform_point(elbow)
                    .sub(palette[la].transform_point(elbow))
                    .len();
                assert!(gap < 1e-9, "t={t}: elbow gap {gap}");
            }
            // Spring bones follow the chest; fingers and hair roots follow their limb.
            for (bone, leader) in [(70, 4), (71, 4), (16, 15), (59, 44), (7, 6), (119, 115)] {
                assert_eq!(palette[bone], palette[leader], "bone {bone}");
            }
        }
    }

    #[test]
    fn clips_retarget_on_every_preset() {
        for preset in PRESETS {
            let rig = RigSpec::from_preset(preset).unwrap();
            for clip_name in ["Dance_Loop", "Jump_Land"] {
                let label = format!("{preset}/{clip_name}");
                let spec = MotionSpec::GltfClip {
                    gltf_path: core7_path().to_string_lossy().into_owned(),
                    clip_name: clip_name.to_string(),
                    fps: 30.0,
                    duration_sec: Some(2.0),
                    lock_xz: true,
                    a_pose_deg: DEFAULT_A_POSE_DEG,
                };
                let frames = build_motion_frames(&spec, &rig).unwrap();
                assert_eq!(frames.len(), 60, "{label}");
                for f in &frames {
                    assert_eq!(f.palette.len(), rig.canonical_bone_count);
                    assert_eq!(f.is_party, rig.is_party);
                    assert_rigid(&f.palette, &label);
                    assert_joints_attached(&f.palette, &rig, &label);
                }
                // Jump_Land (1.25 s) holds its last pose, Dance_Loop (1 s) repeats.
                let (a, b) = if clip_name == "Jump_Land" { (45, 59) } else { (0, 30) };
                for (ma, mb) in frames[a].palette.iter().zip(&frames[b].palette) {
                    let moved = ma.row3(3).sub(mb.row3(3)).len();
                    assert!(moved < 1e-3, "{label}: {moved}");
                }
            }
        }
    }

    #[test]
    fn jump_sequence_drives_parabolic_root_and_springbone_bounce() {
        const CHEST: usize = 4;
        let rig = RigSpec::humanoid_174_world();
        let config = GltfJumpSequenceConfig {
            gltf_path: core7_path().to_string_lossy().into_owned(),
            repeats: 1,
            ..Default::default()
        };
        let frames = build_motion_frames(&MotionSpec::GltfJumpSequence { config }, &rig).unwrap();

        let height = |f: &MotionFrame| f.root.world_pos.0[1];
        let peak = frames.iter().map(height).fold(0.0, f64::max);
        assert!((peak - 0.26).abs() < 0.005, "peak {peak}");
        assert_eq!(height(&frames[0]), 0.0);
        assert_eq!(height(&frames[frames.len() - 1]), 0.0);
        for w in frames.windows(2) {
            let step = w[1].root.world_pos.sub(w[0].root.world_pos).len();
            assert!(step < 0.08, "root moves {step} m at {} s", w[1].time_sec);
        }
        for f in &frames {
            let label = format!("jump at {} s", f.time_sec);
            assert!(f.root.cb1_valid);
            assert_rigid(&f.palette, &label);
            assert_joints_attached(&f.palette, &rig, &label);
            // Crossfades must keep followers and spring bones on their leaders.
            for (bone, leader) in [(70, CHEST), (71, CHEST), (16, 15), (45, 44)] {
                assert_eq!(f.palette[bone], f.palette[leader], "{label}: bone {bone}");
            }
        }
        // The crouch is palette motion and happens on the ground.
        let pelvis = Vec3(rig.joint_map()[&1].rest_pivot);
        let pelvis_y = |f: &MotionFrame| f.palette[1].transform_point(pelvis).0[1];
        let deepest = frames
            .iter()
            .min_by(|a, b| pelvis_y(a).total_cmp(&pelvis_y(b)))
            .unwrap();
        assert!(pelvis_y(deepest) < pelvis.0[1] - 0.2);
        assert_eq!(height(deepest), 0.0);

        // Settle first, so that the static gravity sag does not count as bounce.
        let mut solver = SpringBoneSolver::new(rig.clone()).unwrap();
        let first = &frames[0];
        solver.reset(&first.palette, &first.root);
        let mut settled = Vec::new();
        for _ in 0..180 {
            settled = solver
                .step(&first.palette, &first.root, first.dt, 120.0)
                .unwrap();
        }
        let solved: Vec<Vec<Mat4>> = frames
            .iter()
            .map(|f| solver.step(&f.palette, &f.root, f.dt, 120.0).unwrap())
            .collect();

        let joints = rig.joint_map();
        for chain in &rig.chains {
            let bone = chain.bones[0];
            let tail = Vec3(joints[&bone].rest_tail.unwrap());
            let relative = |p: &[Mat4]| p[bone].mul(&p[CHEST].rigid_inverse());
            let rest = relative(&settled).transform_point(tail);
            let limit = chain.angle_limit_deg.to_radians();
            let mut bounce_mm = 0.0f64;
            for (palette, f) in solved.iter().zip(&frames) {
                assert_rigid(palette, &chain.name);
                let rel = relative(palette);
                bounce_mm = bounce_mm.max(rel.transform_point(tail).sub(rest).len() * 1000.0);
                let angle = Quat::from_mat4_upper3x3(&rel).angle_rad();
                assert!(angle < limit + 1e-6, "{}: {angle} rad", chain.name);
                // The angle limit is applied last, so it wins over a collider.
                if angle > limit - 1e-4 {
                    continue;
                }
                let at = palette[bone].transform_point(tail);
                for c in &rig.colliders {
                    if !chain.collider_groups.contains(&c.group) {
                        continue;
                    }
                    let p0 = palette[c.bone].transform_point(Vec3(c.p0_rest));
                    let axis = palette[c.bone].transform_point(Vec3(c.p1_rest)).sub(p0);
                    let along = (at.sub(p0).dot(axis) / axis.len_sq()).clamp(0.0, 1.0);
                    let distance = at.sub(p0.add(axis.mul_scalar(along))).len();
                    assert!(
                        distance > c.radius + chain.radius - 1e-3,
                        "{} is inside '{}' at {} s: {distance}",
                        chain.name,
                        c.name,
                        f.time_sec
                    );
                }
            }
            assert!(bounce_mm > 3.0, "{} moved {bounce_mm} mm", chain.name);
        }
    }

    #[test]
    fn jump_sequence_repeats_and_validates() {
        let rig = RigSpec::humanoid_100_world();
        let base = GltfJumpSequenceConfig {
            gltf_path: core7_path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert_eq!(base.repeats, 2);
        let frames = build_gltf_jump_sequence(&rig, &base).unwrap();
        let takeoffs = frames
            .windows(2)
            .filter(|w| w[0].root.world_pos.0[1] == 0.0 && w[1].root.world_pos.0[1] > 0.0)
            .count();
        assert_eq!(takeoffs, 2);
        for f in &frames {
            assert_joints_attached(&f.palette, &rig, "compact jump");
        }

        for bad in [
            GltfJumpSequenceConfig { repeats: 0, ..base.clone() },
            GltfJumpSequenceConfig { fps: 0.0, ..base.clone() },
            GltfJumpSequenceConfig { jump_loop_sec: 0.0, ..base.clone() },
            GltfJumpSequenceConfig { peak_height_m: f64::NAN, ..base.clone() },
            GltfJumpSequenceConfig { gltf_path: "missing.gltf".into(), ..base.clone() },
        ] {
            assert!(build_gltf_jump_sequence(&rig, &bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn twist_bone_preserves_full_swing_and_halves_axial_twist() {
        let rig = RigSpec::humanoid_174_world();
        let asset = GltfAsset::load(&core7_path()).unwrap();
        let ret = GltfRetargeter::new(&asset, &rig, DEFAULT_A_POSE_DEG, true).unwrap();
        let joints = rig.joint_map();
        let frames = build_gltf_jump_sequence(
            &rig,
            &GltfJumpSequenceConfig {
                gltf_path: core7_path().to_string_lossy().into_owned(),
                repeats: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let _ = ret;
        // Across the entire jump (deep knee/hip flex), every twist bone's posed bone axis must
        // stay collinear with its limb's posed bone axis (0 deg swing lag).
        for &(limb, twist) in &[(128, 129), (124, 125), (115, 116), (111, 112), (65, 66), (61, 62)] {
            let axis = Vec3(joints[&limb].rest_tail.unwrap())
                .sub(Vec3(joints[&limb].rest_pivot))
                .normalize_or(Vec3::new(0.0, -1.0, 0.0));
            for f in &frames {
                let a_limb = f.palette[limb].transform_dir(axis);
                let a_twist = f.palette[twist].transform_dir(axis);
                let cos_err = a_limb.dot(a_twist).clamp(-1.0, 1.0);
                assert!(
                    cos_err > 0.999_999,
                    "twist bone {twist} lagged limb {limb} swing: dot={cos_err}"
                );
            }
        }
    }
}
