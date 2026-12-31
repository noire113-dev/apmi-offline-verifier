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
use crate::rig::{JointSpec, RigSpec};
use crate::xmath::{Mat4, Quat, Vec3};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::iter::successors;
use std::path::{Path, PathBuf};

/// Default downward angle of rest-pose arms in A-pose rigs.
pub const DEFAULT_A_POSE_DEG: f64 = 35.0;

const GRAVITY: f64 = 9.81;
const COMPONENT_FLOAT: u32 = 5126;
/// Sampling rate used to find takeoff and touchdown on the hips curve.
const HIPS_CURVE_HZ: f64 = 120.0;
/// Maximum number of samples `hips_curve` will allocate (~833 s at 120 Hz), preventing OOM on
/// corrupt or extreme glTF clip durations (`M62`).
const MAX_HIPS_CURVE_STEPS: usize = MAX_FRAMES;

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
            let (a, b, c) = (m.row3(0), m.row3(1), m.row3(2));
            let (mut sx, mut sy, mut sz) = (a.len(), b.len(), c.len());
            let det = a.dot(b.cross(c));
            // Factor out -I symmetrically when det < 0 so reflections survive decomposition
            // and `to_mat4()` reconstructs `m` without turning mirrors into 180-deg rotations.
            let rot_m = if sx > 1e-12 && sy > 1e-12 && sz > 1e-12 {
                let sign = if det < 0.0 {
                    sx = -sx;
                    sy = -sy;
                    sz = -sz;
                    -1.0
                } else {
                    1.0
                };
                Mat4 {
                    r: [
                        [a.0[0] / sx.abs() * sign, a.0[1] / sx.abs() * sign, a.0[2] / sx.abs() * sign, 0.0],
                        [b.0[0] / sy.abs() * sign, b.0[1] / sy.abs() * sign, b.0[2] / sy.abs() * sign, 0.0],
                        [c.0[0] / sz.abs() * sign, c.0[1] / sz.abs() * sign, c.0[2] / sz.abs() * sign, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                }
            } else {
                m
            };
            return Trs {
                t: m.row3(3),
                r: Quat::from_mat4_upper3x3(&rot_m),
                s: Vec3::new(sx, sy, sz),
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

/// Extract a proper world-space rotation from a composed TRS matrix, factoring out `-I` when
/// `det < 0` so ancestor reflections and non-uniform scales stay synchronized with `pos`.
fn world_rot_from_mat(m: &Mat4, fallback: Quat) -> Quat {
    let (a, b, c) = (m.row3(0), m.row3(1), m.row3(2));
    let (la, lb, lc) = (a.len(), b.len(), c.len());
    if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
        return fallback.normalize();
    }
    let sign = if a.dot(b.cross(c)) < 0.0 { -1.0 } else { 1.0 };
    let r = Mat4 {
        r: [
            [a.0[0] / la * sign, a.0[1] / la * sign, a.0[2] / la * sign, 0.0],
            [b.0[0] / lb * sign, b.0[1] / lb * sign, b.0[2] / lb * sign, 0.0],
            [c.0[0] / lc * sign, c.0[1] / lc * sign, c.0[2] / lc * sign, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };
    Quat::from_mat4_upper3x3(&r)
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

/// Percent-decode a relative glTF buffer URI (e.g. `my%20clip.bin` or UTF-8 `%XX` escapes).
pub(crate) fn decode_gltf_uri(uri: &str) -> Result<String> {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let hex = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).with_context(|| format!("glTF buffer URI '{uri}' is not valid UTF-8"))
}

/// Inspect a `.gltf` file on disk and return resolved paths to all external non-`data:` `.bin`
/// buffer URIs (percent-decoded relative to the glTF's directory) for preflight I/O protection.
pub(crate) fn external_buffer_paths(gltf_path: &Path) -> Vec<PathBuf> {
    #[derive(Deserialize)]
    struct BufferUriOnly {
        #[serde(default)]
        uri: Option<String>,
    }
    #[derive(Deserialize)]
    struct GltfBuffersOnly {
        #[serde(default)]
        buffers: Vec<BufferUriOnly>,
    }
    let Ok(text) = fs::read_to_string(gltf_path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_str::<GltfBuffersOnly>(text.trim_start_matches('\u{feff}')) else {
        return Vec::new();
    };
    let dir = gltf_path.parent().unwrap_or(Path::new(""));
    doc.buffers
        .iter()
        .filter_map(|b| b.uri.as_deref())
        .filter(|u| !u.starts_with("data:"))
        .filter_map(|u| decode_gltf_uri(u).ok())
        .map(|decoded| dir.join(decoded))
        .collect()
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
                let decoded_uri = decode_gltf_uri(uri)?;
                let file = dir.join(&decoded_uri);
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

    /// Resolve a humanoid node name across Rigify `DEF-*`, Mixamo, VRM, Unreal, and Godot aliases.
    #[cfg(test)]
    fn find_humanoid_node(&self, candidates: &[&str]) -> Option<usize> {
        self.find_humanoid_node_unclaimed(candidates, &HashSet::new())
    }

    /// Resolve a humanoid node name while skipping any glTF node already claimed by another slot
    /// so distinct anatomical bones (e.g. `Spine1`/`Spine2`/`Chest`) never alias the same source node.
    fn find_humanoid_node_unclaimed(
        &self,
        candidates: &[&str],
        claimed: &HashSet<usize>,
    ) -> Option<usize> {
        // Pass 1: exact match in preference order (preserves Rigify `DEF-*` & canonical priority).
        for &cand in candidates {
            if let Some(idx) = self
                .names
                .iter()
                .enumerate()
                .find(|(i, n)| !claimed.contains(i) && n.as_str() == cand)
                .map(|(i, _)| i)
            {
                return Some(idx);
            }
        }
        // Pass 2: case-insensitive match on full name or suffix after ':' (e.g. `mixamorig1:Hips`).
        for &cand in candidates {
            if let Some(idx) = self
                .names
                .iter()
                .enumerate()
                .find(|(i, n)| {
                    !claimed.contains(i)
                        && (n.eq_ignore_ascii_case(cand)
                            || n.rsplit(':')
                                .next()
                                .is_some_and(|tail| tail.eq_ignore_ascii_case(cand)))
                })
                .map(|(i, _)| i)
            {
                return Some(idx);
            }
        }
        None
    }

    /// Resolve a humanoid node name across tiered alias slices: each tier runs BOTH exact and
    /// case-insensitive/colon-suffix passes before moving to the next fallback tier, so primary
    /// aliases (e.g. mixed-case `Spine_03`) always beat lower-priority fallback aliases (`spine_02`).
    fn find_humanoid_node_tiered(
        &self,
        tiers: &[&[&str]],
        claimed: &HashSet<usize>,
    ) -> Option<usize> {
        for &candidates in tiers {
            if let Some(idx) = self.find_humanoid_node_unclaimed(candidates, claimed) {
                return Some(idx);
            }
        }
        None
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
        let mut fallback_rot = vec![Quat::identity(); locals.len()];
        for &i in &self.order {
            let local = &locals[i];
            (world[i], fallback_rot[i]) = match self.parents[i] {
                Some(p) => (local.to_mat4().mul(&world[p]), fallback_rot[p].mul(local.r)),
                None => (local.to_mat4(), local.r),
            };
        }
        world
            .iter()
            .zip(fallback_rot)
            .map(|(m, fb)| NodePose {
                pos: m.row3(3),
                rot: world_rot_from_mat(m, fb),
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

const HIPS_ALIASES: &[&str] = &[
    "DEF-hips",
    "mixamorig:Hips",
    "J_Bip_C_Hips",
    "Hips",
    "pelvis",
    "Pelvis",
];

/// Rig joint name and tiered glTF node aliases (Rigify, Mixamo, VRM, UE, Godot, canonical APMI)
/// of the unpaired slots. `Spine1` and `Chest` are resolved before optional `Spine2` with
/// claimed-node tracking; `Chest` resolves all primary 3-bone/canonical aliases through BOTH exact
/// and case-insensitive passes before falling back to 2-bone aliases so mixed-case `Spine_03`
/// beats exact `spine_02` (`MED-10`/`M57`/`M4`).
const CORE_SLOTS: [(&str, &[&[&str]], bool); 5] = [
    (
        "Spine1",
        &[&[
            "DEF-spine.001",
            "mixamorig:Spine",
            "J_Bip_C_Spine",
            "spine_01",
            "Spine",
            "Spine1",
        ]],
        false,
    ),
    (
        "Chest",
        &[
            // Tier 0: primary 3-bone upper-chest / canonical chest aliases
            &[
                "DEF-spine.003",
                "mixamorig:Spine2",
                "J_Bip_C_UpperChest",
                "spine_03",
                "UpperChest",
                "Chest",
                "Spine2",
            ],
            // Tier 1: 2-bone spine fallbacks (only when no Tier 0 node exists in any case)
            &[
                "J_Bip_C_Chest",
                "spine_02",
                "DEF-spine.002",
                "mixamorig:Spine1",
                "Spine1",
            ],
        ],
        false,
    ),
    (
        "Spine2",
        &[&[
            "DEF-spine.002",
            "mixamorig:Spine1",
            "J_Bip_C_Chest",
            "spine_02",
            "Spine2",
            "Spine1",
            "Chest",
        ]],
        true,
    ),
    (
        "Neck",
        &[&["DEF-neck", "mixamorig:Neck", "J_Bip_C_Neck", "neck_01", "Neck"]],
        true,
    ),
    (
        "Head",
        &[&["DEF-head", "mixamorig:Head", "J_Bip_C_Head", "head", "Head"]],
        false,
    ),
];

/// Accepted rig joint names (`_L` / `_R` appended), glTF aliases (Rigify, Mixamo, VRM, UE, Godot),
/// whether the slot needs the A-pose -> T-pose offset, and whether it is optional on rigs that omit it.
struct SideSlotSpec {
    rig_names: &'static [&'static str],
    left_nodes: &'static [&'static str],
    right_nodes: &'static [&'static str],
    is_arm: bool,
    optional: bool,
}

const SIDE_SLOTS: [SideSlotSpec; 8] = [
    SideSlotSpec {
        rig_names: &["Shoulder"],
        left_nodes: &["DEF-shoulder.L", "mixamorig:LeftShoulder", "J_Bip_L_Shoulder", "clavicle_l", "LeftShoulder", "Shoulder_L"],
        right_nodes: &["DEF-shoulder.R", "mixamorig:RightShoulder", "J_Bip_R_Shoulder", "clavicle_r", "RightShoulder", "Shoulder_R"],
        is_arm: false,
        optional: true,
    },
    SideSlotSpec {
        rig_names: &["UpperArm"],
        left_nodes: &["DEF-upper_arm.L", "mixamorig:LeftArm", "J_Bip_L_UpperArm", "upperarm_l", "LeftUpperArm", "LeftArm", "UpperArm_L"],
        right_nodes: &["DEF-upper_arm.R", "mixamorig:RightArm", "J_Bip_R_UpperArm", "upperarm_r", "RightUpperArm", "RightArm", "UpperArm_R"],
        is_arm: true,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["LowerArm", "Forearm"],
        left_nodes: &["DEF-forearm.L", "mixamorig:LeftForeArm", "J_Bip_L_LowerArm", "lowerarm_l", "LeftLowerArm", "LeftForeArm", "LowerArm_L"],
        right_nodes: &["DEF-forearm.R", "mixamorig:RightForeArm", "J_Bip_R_LowerArm", "lowerarm_r", "RightLowerArm", "RightForeArm", "LowerArm_R"],
        is_arm: true,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["Hand"],
        left_nodes: &["DEF-hand.L", "mixamorig:LeftHand", "J_Bip_L_Hand", "hand_l", "LeftHand", "Hand_L"],
        right_nodes: &["DEF-hand.R", "mixamorig:RightHand", "J_Bip_R_Hand", "hand_r", "RightHand", "Hand_R"],
        is_arm: true,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["Thigh", "UpperLeg"],
        left_nodes: &["DEF-thigh.L", "mixamorig:LeftUpLeg", "J_Bip_L_UpperLeg", "thigh_l", "LeftUpperLeg", "LeftUpLeg", "Thigh_L"],
        right_nodes: &["DEF-thigh.R", "mixamorig:RightUpLeg", "J_Bip_R_UpperLeg", "thigh_r", "RightUpperLeg", "RightUpLeg", "Thigh_R"],
        is_arm: false,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["Shin", "LowerLeg", "Calf"],
        left_nodes: &["DEF-shin.L", "mixamorig:LeftLeg", "J_Bip_L_LowerLeg", "calf_l", "LeftLowerLeg", "LeftLeg", "Shin_L"],
        right_nodes: &["DEF-shin.R", "mixamorig:RightLeg", "J_Bip_R_LowerLeg", "calf_r", "RightLowerLeg", "RightLeg", "Shin_R"],
        is_arm: false,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["Foot"],
        left_nodes: &["DEF-foot.L", "mixamorig:LeftFoot", "J_Bip_L_Foot", "foot_l", "LeftFoot", "Foot_L"],
        right_nodes: &["DEF-foot.R", "mixamorig:RightFoot", "J_Bip_R_Foot", "foot_r", "RightFoot", "Foot_R"],
        is_arm: false,
        optional: false,
    },
    SideSlotSpec {
        rig_names: &["Toes", "Toe"],
        left_nodes: &["DEF-toe.L", "mixamorig:LeftToeBase", "J_Bip_L_ToeBase", "ball_l", "LeftToes", "LeftToe", "Toes_L"],
        right_nodes: &["DEF-toe.R", "mixamorig:RightToeBase", "J_Bip_R_ToeBase", "ball_r", "RightToes", "RightToe", "Toes_R"],
        is_arm: false,
        optional: true,
    },
];

/// Leader per follower bone from `rig.followers` (declarative `RigSpec` topology).
pub(crate) fn rig_followers(rig: &RigSpec) -> HashMap<usize, usize> {
    rig.followers
        .iter()
        .flat_map(|f| (f.first_bone..=f.last_bone).map(move |b| (b, f.leader_bone)))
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

/// Rest direction of a limb bone, straight down when its tail is unknown.
pub(crate) fn limb_axis(limb: Option<&JointSpec>) -> Vec3 {
    let down = Vec3::new(0.0, -1.0, 0.0);
    limb.and_then(|j| j.rest_tail.map(|t| Vec3(t).sub(Vec3(j.rest_pivot))))
        .map_or(down, |v| v.normalize_or(down))
}

/// Rotation of a twist helper: swing-twist decomposition of `limb_parent^-1 * limb` about
/// `axis_rest` that keeps 100% of the swing and takes only 50% of the axial twist.
/// Guarded against 180-deg swing singularities (`d^2 + w^2 -> 0`) and 180-deg axial twist.
pub(crate) fn halve_axial_twist(limb_parent: Quat, limb: Quat, axis_rest: Vec3) -> Quat {
    let axis = axis_rest.normalize_or(Vec3::zero());
    if axis == Vec3::zero() {
        return limb.normalize();
    }
    let mut q_delta = limb_parent.conjugate().mul(limb).normalize();
    if q_delta.w < 0.0 {
        q_delta = Quat {
            x: -q_delta.x,
            y: -q_delta.y,
            z: -q_delta.z,
            w: -q_delta.w,
        };
    }
    let d = q_delta.x * axis.0[0] + q_delta.y * axis.0[1] + q_delta.z * axis.0[2];
    let n2 = d * d + q_delta.w * q_delta.w;
    // Near a pure 180-deg swing orthogonal to `axis`, axial twist is undefined (d^2 + w^2 -> 0).
    if !n2.is_finite() || n2 <= 1e-12 {
        return limb.normalize();
    }
    // `twist_angle = 2 * atan2(d, w)`, so half-twist angle is directly `atan2(d, w)`.
    // Using `from_axis_angle` avoids slerp division-by-sin near 180-deg axial twist.
    let q_half_twist = Quat::from_axis_angle(axis, d.atan2(q_delta.w));
    limb.mul(q_half_twist.conjugate()).normalize()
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
            .or_else(|| joint_id("Hips"))
            .filter(|b| joints.contains_key(b))
            .with_context(|| format!("Rig '{}' has no pelvis joint", rig.name))?;

        let mut slots: Vec<(Option<usize>, Vec<&[&str]>, Quat, bool)> =
            vec![(Some(pelvis), vec![HIPS_ALIASES], Quat::identity(), false)];
        for (joint, alias_tiers, optional) in CORE_SLOTS {
            slots.push((joint_id(joint), alias_tiers.to_vec(), Quat::identity(), optional));
        }
        // The rest arm points to (-cos a, -sin a) on the left and (cos a, -sin a) on the right.
        for (side, sign) in [("L", -1.0), ("R", 1.0)] {
            let z = Vec3::new(0.0, 0.0, 1.0);
            let arm_offset = Quat::from_axis_angle(z, sign * a_pose_deg.to_radians());
            for slot in &SIDE_SLOTS {
                let bone = slot.rig_names.iter().find_map(|n| joint_id(&format!("{n}_{side}")));
                let to_t_pose = if slot.is_arm { arm_offset } else { Quat::identity() };
                let aliases = if side == "L" { slot.left_nodes } else { slot.right_nodes };
                slots.push((bone, vec![aliases], to_t_pose, slot.optional));
            }
        }
        let mut sources = HashMap::new();
        let mut claimed_nodes: HashSet<usize> = HashSet::new();
        for (bone, alias_tiers, to_t_pose, optional) in slots {
            let Some(bone) = bone else { continue };
            let node = match asset.find_humanoid_node_tiered(&alias_tiers, &claimed_nodes) {
                Some(n) => n,
                None if optional => continue,
                None => bail!("glTF has no unclaimed node matching any of {:?}", alias_tiers),
            };
            claimed_nodes.insert(node);
            let source = Source {
                node,
                bind_inv: asset.bind[node].rot.conjugate(),
                to_t_pose,
            };
            sources.insert(bone, source);
        }

        // Same fallback as `PaletteTopology`: unjointed followers ride their leader, rest ride pelvis.
        let mut parents = rig.parent_table();
        let mut fixed: HashSet<usize> = successors(Some(pelvis), |&b| parents[b]).collect();
        fixed.extend(joints.keys());
        let joint_parents: HashSet<usize> = rig.joints.iter().filter_map(|j| j.parent).collect();
        let followers = rig_followers(rig);
        for (b, parent) in parents.iter_mut().enumerate() {
            if fixed.contains(&b) {
                continue;
            }
            // A bone that carries joints must not follow one of them; leader must be a known joint.
            let leader = followers.get(&b).filter(|&&l| {
                l < rig.canonical_bone_count
                    && joints.contains_key(&l)
                    && !joint_parents.contains(&b)
            });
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
                (None, Some(limb_parent)) => Drive::Twist {
                    limb: parent,
                    limb_parent,
                    axis_rest: limb_axis(joints.get(&parent).copied()),
                    pivot,
                },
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
        self.retarget_frame_airborne(pose, 0.0)
    }

    /// Like [`Self::retarget_frame`], but attenuates positive hips Y lift by `air_weight` (`0..=1`)
    /// while airborne so root-animated jump clips do not double-count height on top of the root arc.
    fn retarget_frame_airborne(&self, pose: &[NodePose], air_weight: f64) -> Vec<Mat4> {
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
                        None => pivot.add(self.hips_offset(pose, air_weight)),
                    };
                    (q, rigid_between(q, pivot, to))
                }
                Drive::Twist {
                    limb,
                    limb_parent,
                    axis_rest,
                    pivot,
                } => {
                    let q = halve_axial_twist(rot[limb_parent], rot[limb], axis_rest);
                    (q, rigid_between(q, pivot, palette[limb].transform_point(pivot)))
                }
                Drive::Follow(p) => (rot[p], palette[p]),
            };
        }
        palette
    }

    /// Hips motion since the bind pose, mirrored and scaled to the rig.
    fn hips_offset(&self, pose: &[NodePose], air_weight: f64) -> Vec3 {
        let [x, y, z] = pose[self.hips_node]
            .pos
            .sub(self.hips_bind)
            .mul_scalar(self.hips_scale)
            .0;
        let y = if y > 0.0 && air_weight > 0.0 {
            y * (1.0 - air_weight.clamp(0.0, 1.0))
        } else {
            y
        };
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
    ensure!(
        duration_sec.is_finite() && duration_sec >= 0.0,
        "Motion duration must be finite and >= 0 (got {duration_sec})"
    );
    let n = (duration_sec * fps).round().max(1.0);
    ensure!(
        n.is_finite() && n <= MAX_FRAMES as f64,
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
                root_repaired: false,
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

    /// Returns the start time of the new segment. Empty segments are skipped, and `start` is
    /// clamped `>= prev.start` so `segments` stays sorted for `partition_point`.
    fn push(&mut self, clip: &'a AnimClip, len: f64, looped: bool) -> f64 {
        let start = if let Some(prev) = self.segments.last() {
            (prev.start + prev.len - self.blend).max(prev.start)
        } else {
            0.0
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
fn hips_curve(asset: &GltfAsset, clip: &AnimClip, hips_node: usize) -> Result<Vec<(f64, f64)>> {
    ensure!(
        clip.duration_sec.is_finite() && clip.duration_sec >= 0.0,
        "Clip '{}' has invalid duration_sec ({})",
        clip.name,
        clip.duration_sec
    );
    let max_duration = MAX_HIPS_CURVE_STEPS as f64 / HIPS_CURVE_HZ;
    ensure!(
        clip.duration_sec <= max_duration,
        "Clip '{}' duration {} s exceeds hips_curve limit ({:.2} s / {} samples)",
        clip.name,
        clip.duration_sec,
        max_duration,
        MAX_HIPS_CURVE_STEPS
    );
    ensure!(
        hips_node < asset.rest.len(),
        "Clip '{}': hips_node {} out of bounds ({} nodes)",
        clip.name,
        hips_node,
        asset.rest.len()
    );
    let steps = (clip.duration_sec * HIPS_CURVE_HZ).ceil().max(1.0) as usize;
    Ok((0..=steps)
        .map(|i| {
            let t = clip.duration_sec * i as f64 / steps as f64;
            (t, asset.sample_pose(clip, t)[hips_node].pos.0[1])
        })
        .collect())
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

    let takeoff = takeoff_time(&hips_curve(&asset, jump_start, retargeter.hips_node)?);
    let touchdown = touchdown_time(&hips_curve(&asset, jump_land, retargeter.hips_node)?);
    // Segments of at least two crossfades never overlap more than pairwise.
    // Include `jump_start.duration_sec` so `takeoff == 0.0` still clamps `blend` safely.
    let jump_start_min = if takeoff > 0.0 {
        takeoff.min(jump_start.duration_sec)
    } else {
        jump_start.duration_sec
    };
    let blend = [
        config.idle_lead_sec,
        jump_start_min,
        jump_start.duration_sec,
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
        .min((jump_start.duration_sec - takeoff).max(0.0));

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

    let topo = PaletteTopology::with_followers(rig);
    let pose_at = |s: &Segment, t: f64, air_weight: f64| {
        let clip_time = s.clip.local_time(t - s.start, s.looped);
        retargeter.retarget_frame_airborne(&asset.sample_pose(s.clip, clip_time), air_weight)
    };
    let segments = &timeline.segments;
    Ok((0..frame_count(timeline.end(), config.fps)?)
        .map(|i| {
            let t = i as f64 / config.fps;
            let (height, air_weight) = airborne
                .iter()
                .find(|&&(up, down)| up < t && t < down)
                .map_or((0.0, 0.0), |&(up, down)| {
                    let u = (t - up) / (down - up);
                    let h = 4.0 * config.peak_height_m * u * (1.0 - u);
                    let w = if config.peak_height_m > 0.0 {
                        let ramp = blend.min(0.25 * (down - up)).max(1e-6);
                        smoothstep((t - up) / ramp) * (1.0 - smoothstep((t - (down - ramp)) / ramp))
                    } else {
                        0.0
                    };
                    (h, w)
                });

            let current = segments
                .partition_point(|s| s.start <= t)
                .saturating_sub(1);
            let segment = &segments[current];
            let mut palette = pose_at(segment, t, air_weight);
            let since = t - segment.start;
            if current > 0 && since < blend {
                let previous = pose_at(&segments[current - 1], t, air_weight);
                palette = topo.interpolate(&previous, &palette, smoothstep(since / blend));
                retargeter.apply_followers(&mut palette);
            }

            MotionFrame {
                dt: 1.0 / config.fps,
                time_sec: t,
                root: RootPose {
                    world_pos: Vec3::new(0.0, height, 0.0),
                    ..RootPose::identity()
                },
                root_repaired: false,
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

    const PRESETS: [&str; 1] = ["example_humanoid"];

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
        let rig = RigSpec::example_humanoid();
        let retargeter = GltfRetargeter::new(&asset, &rig, DEFAULT_A_POSE_DEG, true).unwrap();
        let clip = asset.clip("Idle_Loop").unwrap();
        let joints = rig.joint_map();
        for i in 0..=10 {
            let t = clip.duration_sec * f64::from(i) / 10.0;
            let palette = retargeter.retarget_frame(&asset.sample_pose(clip, t));
            assert_rigid(&palette, "idle");
            assert_joints_attached(&palette, &rig, "idle");
            for (ua, la, hand, outward) in [(8, 10, 12, -1.0), (14, 16, 18, 1.0)] {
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
            // Spring bones follow their parent; unmapped bones follow the pelvis.
            for (bone, leader) in [(31, 4), (32, 4), (33, 6), (34, 6), (35, 1)] {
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
        let rig = RigSpec::example_humanoid();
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
            // Crossfades must keep spring bones on their parent.
            for (bone, leader) in [(31, CHEST), (32, CHEST), (33, 6), (34, 6)] {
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
            let parent = joints[&bone].parent.unwrap();
            let tail = Vec3(joints[&bone].rest_tail.unwrap());
            let relative = |p: &[Mat4]| p[bone].mul(&p[parent].rigid_inverse());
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
        let rig = RigSpec::example_humanoid();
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
            assert_joints_attached(&f.palette, &rig, "example jump");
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
        let rig = RigSpec::example_humanoid();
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
        for &(limb, twist) in &[(19, 20), (21, 22), (25, 26), (27, 28), (8, 9), (10, 11)] {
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

    #[test]
    fn v15_gltf_fixes_reflection_aliases_singularity_and_followers() {
        // 1. Declarative RigSpec.followers map follower ranges cleanly onto leaders.
        let mut rig = RigSpec::example_humanoid();
        rig.followers.push(crate::rig::FollowerRangeSpec {
            first_bone: 35,
            last_bone: 37,
            leader_bone: 12,
        });
        let foll = rig_followers(&rig);
        assert_eq!(foll.get(&35), Some(&12));
        assert_eq!(foll.get(&37), Some(&12));
        assert_eq!(foll.get(&38), None);

        // 2. Reflected node.matrix roundtrips exactly through Trs::from_node -> to_mat4.
        let mirror_node = NodeJson {
            name: "mirrored".into(),
            children: vec![],
            translation: None,
            rotation: None,
            scale: None,
            matrix: Some([
                -1.0, 0.0, 0.0, 0.0,
                0.0, 2.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                3.0, 4.0, 5.0, 1.0,
            ]),
        };
        let trs = Trs::from_node(&mirror_node);
        let back = trs.to_mat4();
        let expected = [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [3.0, 4.0, 5.0, 1.0],
        ];
        for i in 0..4 {
            for j in 0..4 {
                assert!((back.r[i][j] - expected[i][j]).abs() < 1e-9);
            }
        }

        // 3. halve_axial_twist handles 180-deg swing singularity & 180-deg axial twist cleanly.
        let axis = Vec3::new(0.0, -1.0, 0.0);
        let swing_180 = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), std::f64::consts::PI);
        let res_swing = halve_axial_twist(Quat::identity(), swing_180, axis);
        assert!(res_swing.w.is_finite() && res_swing.x.is_finite());
        assert!(res_swing.rotate_vec3(axis).sub(swing_180.rotate_vec3(axis)).len() < 1e-9);

        let twist_180 = Quat::from_axis_angle(axis, std::f64::consts::PI);
        let res_twist = halve_axial_twist(Quat::identity(), twist_180, axis);
        assert!((res_twist.angle_rad() - std::f64::consts::FRAC_PI_2).abs() < 1e-9);

        // 4. Mixamo / VRM / UE / Godot aliases resolve on find_humanoid_node.
        let mock_asset = GltfAsset {
            names: vec![
                "mixamorig1:Hips".into(),
                "J_Bip_L_UpperArm".into(),
                "calf_r".into(),
                "LeftToes".into(),
            ],
            parents: vec![None; 4],
            order: vec![0, 1, 2, 3],
            rest: vec![],
            bind: vec![],
            clips: vec![],
        };
        assert_eq!(mock_asset.find_humanoid_node(HIPS_ALIASES), Some(0));
        assert_eq!(mock_asset.find_humanoid_node(SIDE_SLOTS[1].left_nodes), Some(1));
        assert_eq!(mock_asset.find_humanoid_node(SIDE_SLOTS[5].right_nodes), Some(2));
        assert_eq!(mock_asset.find_humanoid_node(SIDE_SLOTS[7].left_nodes), Some(3));
    }

    #[test]
    fn core_slots_spine_aliases_map_uniquely_without_duplicating_nodes() {
        let resolve_core = |names: &[&str]| -> HashMap<&'static str, usize> {
            let n = names.len();
            let asset = GltfAsset {
                names: names.iter().map(|s| (*s).to_string()).collect(),
                parents: vec![None; n],
                order: (0..n).collect(),
                rest: vec![],
                bind: vec![],
                clips: vec![],
            };
            let mut claimed = HashSet::new();
            let mut out = HashMap::new();
            if let Some(h) = asset.find_humanoid_node_unclaimed(HIPS_ALIASES, &claimed) {
                claimed.insert(h);
                out.insert("Pelvis", h);
            }
            for (slot, aliases, optional) in CORE_SLOTS {
                match asset.find_humanoid_node_tiered(aliases, &claimed) {
                    Some(idx) => {
                        claimed.insert(idx);
                        out.insert(slot, idx);
                    }
                    None if optional => {}
                    None => panic!("failed to resolve {slot} on {names:?}"),
                }
            }
            assert_eq!(
                out.len(),
                claimed.len(),
                "duplicate node mapping on {names:?}: {out:?}"
            );
            out
        };

        // 1. Canonical APMI: Spine1 / Spine2 / Chest (H10/H-10 regression)
        let canon = resolve_core(&["Pelvis", "Spine1", "Spine2", "Chest", "Neck", "Head"]);
        assert_eq!(canon["Spine1"], 1);
        assert_eq!(canon["Spine2"], 2);
        assert_eq!(canon["Chest"], 3);

        // 2. Numbered Mixamo: Spine / Spine1 / Spine2
        let mixamo = resolve_core(&[
            "mixamorig1:Hips",
            "mixamorig1:Spine",
            "mixamorig1:Spine1",
            "mixamorig1:Spine2",
            "mixamorig1:Neck",
            "mixamorig1:Head",
        ]);
        assert_eq!(mixamo["Spine1"], 1);
        assert_eq!(mixamo["Spine2"], 2);
        assert_eq!(mixamo["Chest"], 3);

        // 3. Bare Mixamo: Spine / Spine1 / Spine2
        let bare_mixamo = resolve_core(&["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]);
        assert_eq!(bare_mixamo["Spine1"], 1);
        assert_eq!(bare_mixamo["Spine2"], 2);
        assert_eq!(bare_mixamo["Chest"], 3);

        // 4. VRM 3-bone: Spine / Chest / UpperChest
        let vrm = resolve_core(&[
            "J_Bip_C_Hips",
            "J_Bip_C_Spine",
            "J_Bip_C_Chest",
            "J_Bip_C_UpperChest",
            "J_Bip_C_Neck",
            "J_Bip_C_Head",
        ]);
        assert_eq!(vrm["Spine1"], 1);
        assert_eq!(vrm["Spine2"], 2);
        assert_eq!(vrm["Chest"], 3);

        // 5. 2-bone Spine / Chest: optional Spine2 skipped cleanly (zero duplicate node)
        let two_bone = resolve_core(&["Hips", "Spine", "Chest", "Head"]);
        assert_eq!(two_bone["Spine1"], 1);
        assert_eq!(two_bone["Chest"], 2);
        assert!(!two_bone.contains_key("Spine2"));

        // 6. MED-10/M57: 3-bone AND 2-bone VRM, UE, Rigify, and Mixamo skeletons.
        // 3-bone UE / Rigify / Standard Mixamo preserve identical 3-bone mapping:
        let ue3 = resolve_core(&["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"]);
        assert_eq!((ue3["Spine1"], ue3["Spine2"], ue3["Chest"]), (1, 2, 3));

        let rigify3 = resolve_core(&[
            "DEF-hips",
            "DEF-spine.001",
            "DEF-spine.002",
            "DEF-spine.003",
            "DEF-neck",
            "DEF-head",
        ]);
        assert_eq!((rigify3["Spine1"], rigify3["Spine2"], rigify3["Chest"]), (1, 2, 3));

        let std_mixamo3 = resolve_core(&[
            "mixamorig:Hips",
            "mixamorig:Spine",
            "mixamorig:Spine1",
            "mixamorig:Spine2",
            "mixamorig:Neck",
            "mixamorig:Head",
        ]);
        assert_eq!(
            (std_mixamo3["Spine1"], std_mixamo3["Spine2"], std_mixamo3["Chest"]),
            (1, 2, 3)
        );

        // 2-bone VRM / UE / Rigify / Mixamo (standard, numbered, bare) resolve required Chest
        // cleanly and skip optional Spine2 with zero duplicate node aliasing:
        let vrm2 = resolve_core(&[
            "J_Bip_C_Hips",
            "J_Bip_C_Spine",
            "J_Bip_C_Chest",
            "J_Bip_C_Neck",
            "J_Bip_C_Head",
        ]);
        assert_eq!((vrm2["Spine1"], vrm2["Chest"]), (1, 2));
        assert!(!vrm2.contains_key("Spine2"));

        let ue2 = resolve_core(&["pelvis", "spine_01", "spine_02", "neck_01", "head"]);
        assert_eq!((ue2["Spine1"], ue2["Chest"]), (1, 2));
        assert!(!ue2.contains_key("Spine2"));

        let rigify2 = resolve_core(&[
            "DEF-hips",
            "DEF-spine.001",
            "DEF-spine.002",
            "DEF-neck",
            "DEF-head",
        ]);
        assert_eq!((rigify2["Spine1"], rigify2["Chest"]), (1, 2));
        assert!(!rigify2.contains_key("Spine2"));

        let std_mixamo2 = resolve_core(&[
            "mixamorig:Hips",
            "mixamorig:Spine",
            "mixamorig:Spine1",
            "mixamorig:Neck",
            "mixamorig:Head",
        ]);
        assert_eq!((std_mixamo2["Spine1"], std_mixamo2["Chest"]), (1, 2));
        assert!(!std_mixamo2.contains_key("Spine2"));

        let num_mixamo2 = resolve_core(&[
            "mixamorig1:Hips",
            "mixamorig1:Spine",
            "mixamorig1:Spine1",
            "mixamorig1:Neck",
            "mixamorig1:Head",
        ]);
        assert_eq!((num_mixamo2["Spine1"], num_mixamo2["Chest"]), (1, 2));
        assert!(!num_mixamo2.contains_key("Spine2"));

        let bare_mixamo2 = resolve_core(&["Hips", "Spine", "Spine1", "Neck", "Head"]);
        assert_eq!((bare_mixamo2["Spine1"], bare_mixamo2["Chest"]), (1, 2));
        assert!(!bare_mixamo2.contains_key("Spine2"));
    }

    #[test]
    fn retargeter_accepts_2bone_vrm_ue_rigify_and_mixamo_rigs() {
        let rig = RigSpec {
            name: "minimal_3spine_rig".into(),
            canonical_bone_count: 5,
            pelvis_bone: Some(0),
            chest_bone: Some(3),
            head_bone: Some(4),
            is_party: false,
            joints: vec![
                JointSpec {
                    id: 0,
                    name: "Pelvis".into(),
                    parent: None,
                    rest_pivot: [0.0, 0.9, 0.0],
                    rest_tail: Some([0.0, 1.0, 0.0]),
                },
                JointSpec {
                    id: 1,
                    name: "Spine1".into(),
                    parent: Some(0),
                    rest_pivot: [0.0, 1.0, 0.0],
                    rest_tail: Some([0.0, 1.1, 0.0]),
                },
                JointSpec {
                    id: 2,
                    name: "Spine2".into(),
                    parent: Some(1),
                    rest_pivot: [0.0, 1.1, 0.0],
                    rest_tail: Some([0.0, 1.2, 0.0]),
                },
                JointSpec {
                    id: 3,
                    name: "Chest".into(),
                    parent: Some(2),
                    rest_pivot: [0.0, 1.2, 0.0],
                    rest_tail: Some([0.0, 1.35, 0.0]),
                },
                JointSpec {
                    id: 4,
                    name: "Head".into(),
                    parent: Some(3),
                    rest_pivot: [0.0, 1.4, 0.0],
                    rest_tail: Some([0.0, 1.6, 0.0]),
                },
            ],
            parts: vec![],
            chains: vec![],
            colliders: vec![],
            followers: vec![],
        };

        let make_asset = |names: &[&str]| {
            let n = names.len();
            let rest: Vec<Trs> = (0..n)
                .map(|i| Trs {
                    t: Vec3::new(0.0, if i == 0 { 0.9 } else { 0.15 }, 0.0),
                    r: Quat::identity(),
                    s: Vec3::new(1.0, 1.0, 1.0),
                })
                .collect();
            let parents: Vec<Option<usize>> = (0..n)
                .map(|i| if i == 0 { None } else { Some(i - 1) })
                .collect();
            let mut asset = GltfAsset {
                names: names.iter().map(|s| (*s).to_string()).collect(),
                parents,
                order: (0..n).collect(),
                rest,
                bind: vec![],
                clips: vec![],
            };
            asset.bind = asset.forward_kinematics(&asset.rest);
            asset
        };

        for names in [
            &["J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_Head"][..],
            &["pelvis", "spine_01", "spine_02", "head"][..],
            &["DEF-hips", "DEF-spine.001", "DEF-spine.002", "DEF-head"][..],
            &["mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Head"][..],
            &["mixamorig1:Hips", "mixamorig1:Spine", "mixamorig1:Spine1", "mixamorig1:Head"][..],
        ] {
            let asset = make_asset(names);
            let ret = GltfRetargeter::new(&asset, &rig, DEFAULT_A_POSE_DEG, true)
                .unwrap_or_else(|e| panic!("2-bone retarget failed for {names:?}: {e}"));
            let palette = ret.retarget_frame(asset.bind_pose());
            assert_eq!(palette.len(), 5);
            assert_rigid(&palette, names[0]);
            assert_joints_attached(&palette, &rig, names[0]);
        }
    }

    #[test]
    fn hips_curve_rejects_corrupt_and_extreme_clip_durations() {
        let rest = vec![Trs {
            t: Vec3::new(0.0, 0.9, 0.0),
            r: Quat::identity(),
            s: Vec3::new(1.0, 1.0, 1.0),
        }];
        let mut asset = GltfAsset {
            names: vec!["Hips".into()],
            parents: vec![None],
            order: vec![0],
            rest,
            bind: vec![],
            clips: vec![],
        };
        asset.bind = asset.forward_kinematics(&asset.rest);

        let clip_with_duration = |d: f64| AnimClip {
            name: "synthetic".into(),
            duration_sec: d,
            channels: vec![],
        };

        // M62: corrupt / extreme durations must return Err BEFORE allocation (no usize::MAX OOM).
        let over_limit = (MAX_HIPS_CURVE_STEPS as f64 / HIPS_CURVE_HZ) + 1.0;
        for bad in [1e20, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -0.5, over_limit] {
            assert!(
                hips_curve(&asset, &clip_with_duration(bad), 0).is_err(),
                "expected hips_curve to reject duration_sec={bad}"
            );
        }

        // Valid zero-length and normal clips succeed cleanly.
        let zero = hips_curve(&asset, &clip_with_duration(0.0), 0).unwrap();
        assert_eq!(zero.len(), 2);
        let one_sec = hips_curve(&asset, &clip_with_duration(1.0), 0).unwrap();
        assert_eq!(one_sec.len(), 121);
        assert!((one_sec[0].1 - 0.9).abs() < 1e-9);
    }

    #[test]
    fn mixed_case_spine_03_beats_exact_spine_02_for_chest_and_uri_percent_decodes() {
        // M4: Mixed-case `Spine_03` must win Chest over exact fallback `spine_02`.
        let names = ["pelvis", "spine_01", "spine_02", "Spine_03", "head"];
        let n = names.len();
        let rest: Vec<Trs> = (0..n)
            .map(|i| Trs {
                t: Vec3::new(0.0, if i == 0 { 0.9 } else { 0.15 }, 0.0),
                r: Quat::identity(),
                s: Vec3::new(1.0, 1.0, 1.0),
            })
            .collect();
        let parents: Vec<Option<usize>> = (0..n)
            .map(|i| if i == 0 { None } else { Some(i - 1) })
            .collect();
        let mut asset = GltfAsset {
            names: names.iter().map(|s| (*s).to_string()).collect(),
            parents,
            order: (0..n).collect(),
            rest,
            bind: vec![],
            clips: vec![],
        };
        asset.bind = asset.forward_kinematics(&asset.rest);

        let rig = RigSpec {
            name: "ue_mixed_case_3bone".into(),
            canonical_bone_count: 5,
            is_party: false,
            pelvis_bone: Some(0),
            chest_bone: Some(3),
            head_bone: Some(4),
            joints: vec![
                JointSpec { id: 0, name: "Pelvis".into(), parent: None, rest_pivot: [0.0, 0.9, 0.0], rest_tail: None },
                JointSpec { id: 1, name: "Spine1".into(), parent: Some(0), rest_pivot: [0.0, 1.0, 0.0], rest_tail: None },
                JointSpec { id: 2, name: "Spine2".into(), parent: Some(1), rest_pivot: [0.0, 1.15, 0.0], rest_tail: None },
                JointSpec { id: 3, name: "Chest".into(), parent: Some(2), rest_pivot: [0.0, 1.3, 0.0], rest_tail: None },
                JointSpec { id: 4, name: "Head".into(), parent: Some(3), rest_pivot: [0.0, 1.45, 0.0], rest_tail: None },
            ],
            parts: vec![],
            chains: vec![],
            colliders: vec![],
            followers: vec![],
        };

        let ret = GltfRetargeter::new(&asset, &rig, DEFAULT_A_POSE_DEG, true).unwrap();
        let find_source = |bone_id: usize| {
            ret.drives.iter().find_map(|&(b, d)| {
                if b == bone_id {
                    match d {
                        Drive::Animated { source, .. } => Some(source.node),
                        _ => None,
                    }
                } else {
                    None
                }
            })
        };
        assert_eq!(find_source(1), Some(1), "Spine1 -> spine_01");
        assert_eq!(find_source(2), Some(2), "Spine2 -> spine_02");
        assert_eq!(find_source(3), Some(3), "Chest -> mixed-case Spine_03, NOT exact spine_02");

        // R3-01: percent-decoding for external glTF .bin buffer URIs (spaces + UTF-8)
        assert_eq!(decode_gltf_uri("my%20clip%20%ED%85%8C%EC%8A%A4%ED%8A%B8.bin").unwrap(), "my clip 테스트.bin");
        let tmp = std::env::temp_dir().join(format!("apmi_gltf_uri_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let bin_path = tmp.join("my anim.bin");
        let gltf_path = tmp.join("clip.gltf");
        fs::write(&bin_path, vec![0u8; 16]).unwrap();
        fs::write(
            &gltf_path,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"my%20anim.bin","byteLength":16}],"nodes":[{"name":"Hips"}],"animations":[]}"#,
        )
        .unwrap();
        let loaded = GltfAsset::load(&gltf_path).unwrap();
        assert_eq!(loaded.node_index("Hips"), Some(0));
        let ext_bufs = external_buffer_paths(&gltf_path);
        assert_eq!(ext_bufs, vec![bin_path]);
        let _ = fs::remove_dir_all(&tmp);
    }
}
