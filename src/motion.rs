#![allow(dead_code)]
//! Motion sources for the offline physics solver: APMR v1 recordings
//! (`recorder/shaders/apmi_bone_recorder.hlsl`), procedural presets, key poses, static dumps and
//! retargeted glTF clips ([`crate::gltf_motion`]).
//!
//! Palettes hold rest -> object space matrices, so an identity palette is the rest pose.

use crate::gltf_motion::{
    build_gltf_clip_sequence, build_gltf_jump_sequence, halve_axial_twist, limb_axis,
    rig_followers, GltfJumpSequenceConfig, DEFAULT_A_POSE_DEG,
};
use crate::pose::build_pose_preset_frames;
use crate::rig::RigSpec;
use crate::xmath::{Mat4, Quat, Vec3};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::f64::consts::{PI, TAU};
use std::fs;
use std::iter::successors;
use std::path::Path;

pub const APMR_MAGIC: u32 = 0x524D_5041;
pub const APMR_VERSION: u32 = 1;
pub const APMR_GLOBAL_HDR_BYTES: usize = 64;
pub const APMR_FRAME_HDR_BYTES: usize = 64;
pub const APMR_MAX_BONES: usize = 256;

const APMR_FRAME_STRIDE: usize = APMR_FRAME_HDR_BYTES + APMR_MAX_BONES * 64;
const FLAG_CB1_VALID: u32 = 1;
const FLAG_IS_PARTY: u32 = 2;

const FALLBACK_DT: f64 = 1.0 / 60.0;
pub(crate) const MAX_FRAMES: usize = 100_000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootPose {
    pub world_pos: Vec3,
    pub facing_yaw: f64,
    pub cb1_valid: bool,
}

impl RootPose {
    /// A known root at the world origin, facing +Z.
    pub fn identity() -> Self {
        RootPose {
            world_pos: Vec3::zero(),
            facing_yaw: 0.0,
            cb1_valid: true,
        }
    }

    pub fn facing_xz(&self) -> [f32; 2] {
        let (s, c) = self.facing_yaw.sin_cos();
        [s as f32, c as f32]
    }

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_root(self.world_pos, self.facing_yaw)
    }

    /// Yaw takes the shortest way around.
    pub fn lerp(&self, other: &RootPose, t: f64) -> RootPose {
        let d = other.facing_yaw - self.facing_yaw;
        let d = d - TAU * (d / TAU).round();
        RootPose {
            world_pos: self.world_pos.lerp(other.world_pos, t),
            facing_yaw: self.facing_yaw + d * t,
            cb1_valid: if t < 0.5 {
                self.cb1_valid
            } else {
                other.cb1_valid
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct MotionFrame {
    pub dt: f64,
    pub time_sec: f64,
    pub root: RootPose,
    /// `true` when `hold_invalid_roots` backfilled/held `root` from a valid capture frame
    /// while preserving raw `root.cb1_valid == false` for physics diagnostics & APMR export.
    pub root_repaired: bool,
    pub palette: Vec<Mat4>,
    pub is_party: bool,
}

impl MotionFrame {
    /// Root pose used for `vs-cb1` rendering: treats repaired/held dropout frames as valid
    /// while leaving genuinely uncaptured clips (no valid CB1 ever seen) invalid.
    pub fn render_root(&self) -> RootPose {
        RootPose {
            cb1_valid: self.root.cb1_valid || self.root_repaired,
            ..self.root
        }
    }
}

/// Frames unwrapped from an APMR ring, oldest first.
#[derive(Debug, Clone)]
pub struct RecordedClip {
    pub part_id: u32,
    pub bone_count: usize,
    pub capacity: usize,
    pub total_written: u32,
    pub frames: Vec<MotionFrame>,
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn f32_at(b: &[u8], off: usize) -> f64 {
    f64::from(f32::from_bits(u32_at(b, off)))
}

fn put_words(out: &mut [u8], off: usize, words: &[u32]) {
    for (dst, w) in out[off..].chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
}

/// Validated global header of an APMR ring.
struct RingHeader {
    part_id: u32,
    bone_count: usize,
    capacity: usize,
    total_written: u32,
    /// Written slots, oldest first.
    slots: Vec<usize>,
}

impl RingHeader {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= APMR_GLOBAL_HDR_BYTES,
            "APMR file too small ({} bytes)",
            bytes.len()
        );
        let magic = u32_at(bytes, 0);
        ensure!(
            magic == APMR_MAGIC,
            "Bad APMR magic {magic:#010x} (expected {APMR_MAGIC:#010x})"
        );
        let version = u32_at(bytes, 4);
        ensure!(
            version == APMR_VERSION,
            "Unsupported APMR version {version} (expected {APMR_VERSION})"
        );
        let word = |off: usize| u32_at(bytes, off) as usize;
        let (capacity, bone_count, max_bones) = (word(8), word(12), word(16));
        let (stride, write_head) = (word(20), word(24));
        let total_written = u32_at(bytes, 28);
        let part_id = u32_at(bytes, 32);
        ensure!(capacity > 0, "APMR capacity is 0");
        ensure!(
            max_bones == APMR_MAX_BONES && stride == APMR_FRAME_STRIDE,
            "Unexpected APMR layout: max_bones {max_bones}, frame_stride {stride} (expected {APMR_MAX_BONES}, {APMR_FRAME_STRIDE})"
        );
        ensure!(
            (1..=APMR_MAX_BONES).contains(&bone_count),
            "APMR bone_count {bone_count} out of range (1..={APMR_MAX_BONES})"
        );
        ensure!(
            write_head < capacity,
            "APMR write_head {write_head} out of range (capacity {capacity})"
        );
        let required = capacity
            .checked_mul(stride)
            .and_then(|n| n.checked_add(APMR_GLOBAL_HDR_BYTES))
            .context("APMR size overflow")?;
        ensure!(
            bytes.len() >= required,
            "APMR file truncated: {} bytes, expected {required}",
            bytes.len()
        );

        let n = (total_written as usize).min(capacity);
        let start = if (total_written as usize) < capacity {
            0
        } else {
            write_head % capacity
        };
        Ok(RingHeader {
            part_id,
            bone_count,
            capacity,
            total_written,
            slots: (0..n).map(|i| (start + i) % capacity).collect(),
        })
    }
}

/// Part id and bone count of the model recorded in `slot`.
fn slot_model(bytes: &[u8], slot: usize) -> (u32, usize) {
    let base = APMR_GLOBAL_HDR_BYTES + slot * APMR_FRAME_STRIDE;
    (u32_at(bytes, base + 48), u32_at(bytes, base + 28) as usize)
}

impl RecordedClip {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let ring = RingHeader::parse(bytes)?;
        let (part_id, bone_count) = (ring.part_id, ring.bone_count);
        for &slot in &ring.slots {
            let (frame_part, frame_bones) = slot_model(bytes, slot);
            ensure!(
                frame_bones == bone_count && frame_part == part_id,
                "APMR slot {slot} has (part_id={frame_part}, bones={frame_bones}) but the ring header says (part_id={part_id}, bones={bone_count}); \
                 the ring mixes several models, reset the recorder before capturing"
            );
        }
        Ok(RecordedClip {
            part_id,
            bone_count,
            capacity: ring.capacity,
            total_written: ring.total_written,
            frames: Self::read_frames(bytes, &ring.slots, bone_count)?,
        })
    }

    /// Like [`Self::from_bytes`], but accepts rings that mix several models: extracts the longest
    /// contiguous run of frames that match the filters and share one `(part_id, bone_count)`.
    /// `part_id` and `bone_count` of the result are those of the run; the first of equally long runs wins.
    pub fn from_bytes_filtered(
        bytes: &[u8],
        filter_part_id: Option<u32>,
        filter_bone_count: Option<usize>,
    ) -> Result<Self> {
        if filter_part_id.is_none() && filter_bone_count.is_none() {
            return Self::from_bytes(bytes);
        }
        let ring = RingHeader::parse(bytes)?;
        let models: Vec<(u32, usize)> =
            ring.slots.iter().map(|&s| slot_model(bytes, s)).collect();
        let matches = |(part, bones): (u32, usize)| {
            (1..=APMR_MAX_BONES).contains(&bones)
                && filter_part_id.map_or(true, |p| p == part)
                && filter_bone_count.map_or(true, |b| b == bones)
        };
        let (mut best, mut run_start) = (0..0usize, 0usize);
        for (i, &model) in models.iter().enumerate() {
            if !matches(model) {
                run_start = i + 1;
                continue;
            }
            if model != models[run_start] {
                run_start = i;
            }
            if i + 1 - run_start > best.len() {
                best = run_start..i + 1;
            }
        }
        if best.is_empty() {
            let found: BTreeSet<(u32, usize)> = models.iter().copied().collect();
            bail!(
                "No APMR frame matches part_id {filter_part_id:?}, bone_count {filter_bone_count:?}; \
                 the ring has (part_id, bone_count) {found:?}"
            );
        }
        let (part_id, bone_count) = models[best.start];
        Ok(RecordedClip {
            part_id,
            bone_count,
            capacity: ring.capacity,
            total_written: ring.total_written,
            frames: Self::read_frames(bytes, &ring.slots[best], bone_count)?,
        })
    }

    /// Reads `slots`, given oldest first, as frames of `bone_count` bones.
    fn read_frames(bytes: &[u8], slots: &[usize], bone_count: usize) -> Result<Vec<MotionFrame>> {
        let mut frames: Vec<MotionFrame> = Vec::with_capacity(slots.len());
        let (mut last_pos, mut last_yaw, mut last_time) = (Vec3::zero(), 0.0, 0.0);
        for &slot in slots {
            let base = APMR_GLOBAL_HDR_BYTES + slot * APMR_FRAME_STRIDE;
            let hdr = &bytes[base..base + APMR_FRAME_HDR_BYTES];
            let flags = u32_at(hdr, 12);
            let cb1_valid = flags & FLAG_CB1_VALID != 0;

            let dt = f32_at(hdr, 4);
            let dt = if dt.is_finite() && dt > 0.0 {
                dt
            } else {
                FALLBACK_DT
            };
            let time = f32_at(hdr, 8);
            last_time = if time.is_finite() {
                time
            } else {
                last_time + dt
            };
            let pos = Vec3::new(f32_at(hdr, 16), f32_at(hdr, 20), f32_at(hdr, 24));
            if cb1_valid && pos.is_finite() {
                last_pos = pos;
            }
            let (fx, fz) = (f32_at(hdr, 32), f32_at(hdr, 36));
            if cb1_valid && fx.is_finite() && fz.is_finite() && fx.hypot(fz) > 0.1 {
                last_yaw = f64::atan2(fx, fz);
            }

            let mats = base + APMR_FRAME_HDR_BYTES;
            let mut palette = Mat4::from_bytes_le(&bytes[mats..mats + bone_count * 64])?;
            // Unused palette slots can hold garbage or all-zeros.
            for m in &mut palette {
                let all_finite = m.r.iter().flatten().all(|v| v.is_finite());
                let all_zero = m.r.iter().flatten().all(|&v| v == 0.0);
                if !all_finite || all_zero {
                    *m = Mat4::identity();
                }
            }
            frames.push(MotionFrame {
                dt,
                time_sec: last_time,
                root: RootPose {
                    world_pos: last_pos,
                    facing_yaw: last_yaw,
                    cb1_valid,
                },
                root_repaired: false,
                palette,
                is_party: flags & FLAG_IS_PARTY != 0,
            });
        }
        hold_invalid_roots(&mut frames);
        Ok(frames)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_file_filtered(path, None, None)
    }

    pub fn from_file_filtered(
        path: &Path,
        filter_part_id: Option<u32>,
        filter_bone_count: Option<usize>,
    ) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to read APMR recording {}", path.display()))?;
        Self::from_bytes_filtered(&bytes, filter_part_id, filter_bone_count)
            .with_context(|| format!("Invalid APMR recording {}", path.display()))
    }

    /// Writes the ring as the recorder would leave it after `total_written` frames, the last of
    /// which are the last frames of this clip.
    pub fn to_ring_bytes(&self, capacity: usize, total_written: u32) -> Result<Vec<u8>> {
        ensure!(
            capacity > 0 && u32::try_from(capacity).is_ok(),
            "Invalid APMR capacity {capacity}"
        );
        ensure!(
            (1..=APMR_MAX_BONES).contains(&self.bone_count),
            "APMR bone_count {} out of range (1..={APMR_MAX_BONES})",
            self.bone_count
        );
        let total = total_written as usize;
        let n = total.min(capacity);
        ensure!(
            self.frames.len() >= n,
            "Clip has {} frames, the ring needs {n}",
            self.frames.len()
        );
        let size = capacity
            .checked_mul(APMR_FRAME_STRIDE)
            .and_then(|n| n.checked_add(APMR_GLOBAL_HDR_BYTES))
            .context("APMR size overflow")?;
        let mut out = vec![0u8; size];
        put_words(
            &mut out,
            0,
            &[
                APMR_MAGIC,
                APMR_VERSION,
                capacity as u32,
                self.bone_count as u32,
                APMR_MAX_BONES as u32,
                APMR_FRAME_STRIDE as u32,
                (total % capacity) as u32,
                total_written,
                self.part_id,
            ],
        );

        let bits = |v: f64| (v as f32).to_bits();
        for (i, f) in self.frames[self.frames.len() - n..].iter().enumerate() {
            ensure!(
                f.palette.len() == self.bone_count,
                "Frame palette has {} bones, clip has {}",
                f.palette.len(),
                self.bone_count
            );
            let seq = total - n + i;
            let base = APMR_GLOBAL_HDR_BYTES + (seq % capacity) * APMR_FRAME_STRIDE;
            let mut flags = 0;
            if f.root.cb1_valid {
                flags |= FLAG_CB1_VALID;
            }
            if f.is_party {
                flags |= FLAG_IS_PARTY;
            }
            let [px, py, pz] = f.root.world_pos.0.map(bits);
            let [fx, fz] = f.root.facing_xz().map(f32::to_bits);
            // World direction of the local +X axis.
            let x_axis = f.root.to_mat4().row3(0).0;
            put_words(
                &mut out,
                base,
                &[
                    seq as u32,
                    bits(f.dt),
                    bits(f.time_sec),
                    flags,
                    px,
                    py,
                    pz,
                    self.bone_count as u32,
                    fx,
                    fz,
                    bits(x_axis[0]),
                    bits(x_axis[2]),
                    self.part_id,
                ],
            );
            let mut padded = f.palette.clone();
            padded.resize(APMR_MAX_BONES, Mat4::identity());
            let mats = base + APMR_FRAME_HDR_BYTES;
            out[mats..base + APMR_FRAME_STRIDE].copy_from_slice(&Mat4::to_bytes_le(&padded));
        }
        Ok(out)
    }
}

/// Frames without cb1 carry no usable root. Hold the nearest earlier valid root (or the first
/// valid one for leading frames) so that a dropout does not look like a teleport.
/// Preserves raw `cb1_valid = false` for physics diagnostics while setting `root_repaired = true`
/// whenever a valid root was seen in the clip so rendering keeps the held transform active.
fn hold_invalid_roots(frames: &mut [MotionFrame]) {
    let Some(mut last) = frames.iter().map(|f| f.root).find(|r| r.cb1_valid) else {
        for f in frames {
            f.root_repaired = false;
        }
        return;
    };
    for f in frames {
        if f.root.cb1_valid {
            last = f.root;
            f.root_repaired = false;
        } else {
            f.root = RootPose {
                cb1_valid: false,
                ..last
            };
            f.root_repaired = true;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralMotion {
    Idle,
    Jump,
    Walk,
    Turn360,
    JumpWalkTurn,
    DynamicJump,
    /// 90-to-180 deg root-inversion stress motion for catching `pRest`-frozen parts.
    #[serde(rename = "root_flip_90", alias = "root_flip90")]
    RootFlip90,
}

/// Rotation in the bone's rest frame. `pivot` defaults to the joint's `rest_pivot`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoneRotEntry {
    pub bone: usize,
    pub axis: [f64; 3],
    pub angle_deg: f64,
    #[serde(default)]
    pub pivot: Option<[f64; 3]>,
}

/// `bone_rotations_deg` apply on top of `palette_path` (or the rest pose) and carry child bones
/// along. Yaw is interpolated the short way, so split turns of 180 deg or more into several keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyPoseFrame {
    pub time_sec: f64,
    pub root_pos: [f64; 3],
    pub facing_yaw_deg: f64,
    #[serde(default)]
    pub palette_path: Option<String>,
    #[serde(default)]
    pub bone_rotations_deg: Vec<BoneRotEntry>,
}

fn default_fps() -> f64 {
    60.0
}
fn default_duration() -> f64 {
    4.0
}
fn default_frames() -> usize {
    60
}
fn default_true() -> bool {
    true
}
fn default_one_frame() -> usize {
    1
}
fn default_a_pose_deg() -> f64 {
    DEFAULT_A_POSE_DEG
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MotionSpec {
    /// `loop_clip` repeats the clip up to `max_frames`, continuing the root path at each seam.
    /// The filters pick one model out of a ring that mixes several
    /// (see [`RecordedClip::from_bytes_filtered`]).
    Recorded {
        path: String,
        #[serde(default)]
        loop_clip: bool,
        #[serde(default)]
        max_frames: Option<usize>,
        #[serde(default)]
        override_dt: Option<f64>,
        #[serde(default)]
        filter_part_id: Option<u32>,
        #[serde(default)]
        filter_bone_count: Option<usize>,
    },
    /// `Jump` (2 s) and `JumpWalkTurn` (6 s) are sped up when `duration_sec` is shorter than
    /// that and hold their final pose when it is longer. `DynamicJump` (1.8 s) is sped up in the
    /// same way, but repeats seamlessly when `duration_sec` is longer. It starts and ends every
    /// cycle in a relaxed stance instead of the rest pose.
    Procedural {
        preset: ProceduralMotion,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_duration")]
        duration_sec: f64,
        #[serde(default)]
        lock_xz: bool,
    },
    KeyPose {
        frames: Vec<KeyPoseFrame>,
        #[serde(default = "default_fps")]
        fps: f64,
    },
    StaticDump {
        cs_t2_path: String,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_frames")]
        frames: usize,
    },
    /// One clip of a glTF 2.0 file, retargeted onto the rig. `duration_sec` defaults to the clip
    /// length; past it, `*_Loop` clips repeat and other clips hold their last pose.
    GltfClip {
        gltf_path: String,
        clip_name: String,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default)]
        duration_sec: Option<f64>,
        #[serde(default = "default_true")]
        lock_xz: bool,
        #[serde(default = "default_a_pose_deg")]
        a_pose_deg: f64,
    },
    /// `Idle -> Jump_Start -> Jump_Loop -> Jump_Land -> Idle` with a parabolic root height.
    GltfJumpSequence {
        #[serde(flatten)]
        config: GltfJumpSequenceConfig,
    },
    /// Rig-agnostic semantic pose preset (e.g. `pose_01`..`pose_25` or alias), optionally
    /// smoothly transitioning from `"rest"` or another preset.
    PosePreset {
        preset: String,
        #[serde(default)]
        poses_path: Option<String>,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_one_frame")]
        frames: usize,
        #[serde(default)]
        transition_from: Option<String>,
        #[serde(default)]
        transition_sec: f64,
        #[serde(default)]
        facing_yaw_deg: f64,
    },
}

/// Bone indices sorted so that every parent precedes its children. Bounded against cyclic `parents`.
pub fn parent_first_order(parents: &[Option<usize>]) -> Vec<usize> {
    let limit = parents.len() + 1;
    let mut order: Vec<usize> = (0..parents.len()).collect();
    order.sort_by_cached_key(|&b| {
        successors(Some(b), |&c| parents.get(c).copied().flatten())
            .take(limit)
            .count()
    });
    order
}

/// Rotation `q` that also carries point `from` onto `to`.
pub(crate) fn rigid_between(q: Quat, from: Vec3, to: Vec3) -> Mat4 {
    Mat4::translation(from.mul_scalar(-1.0))
        .mul(&q.to_mat4_row())
        .mul(&Mat4::translation(to))
}

/// Hierarchy used to pose and interpolate palettes. Bones without a joint entry ride the pelvis.
#[derive(Debug, Clone)]
pub struct PaletteTopology {
    pub(crate) parents: Vec<Option<usize>>,
    pub(crate) order: Vec<usize>,
    pub(crate) pivots: Vec<Vec3>,
}

impl PaletteTopology {
    /// `rig` must already be validated.
    pub fn new(rig: &RigSpec) -> Self {
        let mut parents = rig.parent_table();
        if let Some(pelvis) = pelvis_of(rig) {
            let mut fixed: HashSet<usize> =
                successors(Some(pelvis), |&c| parents[c]).collect();
            fixed.extend(rig.joints.iter().map(|j| j.id));
            for (b, parent) in parents.iter_mut().enumerate() {
                if !fixed.contains(&b) {
                    *parent = Some(pelvis);
                }
            }
        }
        let mut pivots = vec![Vec3::zero(); rig.canonical_bone_count];
        for j in &rig.joints {
            pivots[j.id] = Vec3(j.rest_pivot);
        }
        PaletteTopology {
            order: parent_first_order(&parents),
            parents,
            pivots,
        }
    }

    /// Like [`Self::new`], but unjointed follower bones declared in `RigSpec::followers` (or
    /// built-in preset follower tables when `rig.followers` is empty) ride their leader limb
    /// instead of the pelvis.
    pub fn with_followers(rig: &RigSpec) -> Self {
        let mut topo = Self::new(rig);
        let n = topo.parents.len();
        let joints: HashSet<usize> = rig.joints.iter().map(|j| j.id).collect();
        let joint_parents: HashSet<usize> = rig.joints.iter().filter_map(|j| j.parent).collect();
        for (b, leader) in rig_followers(rig) {
            // A bone that carries joints must not follow one of them, and assignment must stay acyclic.
            if b < n
                && leader < n
                && b != leader
                && joints.contains(&leader)
                && !joints.contains(&b)
                && !joint_parents.contains(&b)
            {
                let creates_cycle = successors(Some(leader), |&c| topo.parents.get(c).copied().flatten())
                    .take(n + 1)
                    .any(|anc| anc == b);
                if !creates_cycle {
                    topo.parents[b] = Some(leader);
                    topo.pivots[b] = topo.pivots[leader];
                }
            }
        }
        topo.order = parent_first_order(&topo.parents);
        topo
    }

    /// Parent-relative quaternion slerp plus linear motion of each joint pivot. Endpoints are
    /// returned verbatim; in between, scale and shear are discarded.
    pub fn interpolate(&self, a: &[Mat4], b: &[Mat4], t: f64) -> Vec<Mat4> {
        let n = self.order.len();
        if t <= 0.0 {
            return a[..n].to_vec();
        }
        if t >= 1.0 {
            return b[..n].to_vec();
        }
        let blend = |ma: &Mat4, mb: &Mat4, pivot: Vec3| {
            let q = Quat::from_mat4_upper3x3(ma).slerp(Quat::from_mat4_upper3x3(mb), t);
            let to = ma
                .transform_point(pivot)
                .lerp(mb.transform_point(pivot), t);
            rigid_between(q, pivot, to)
        };
        let mut out = vec![Mat4::identity(); n];
        for &i in &self.order {
            let pivot = self.pivots[i];
            out[i] = match self.parents[i] {
                Some(p) => {
                    let rel_a = a[i].mul(&a[p].rigid_inverse());
                    let rel_b = b[i].mul(&b[p].rigid_inverse());
                    blend(&rel_a, &rel_b, pivot).mul(&out[p])
                }
                None => blend(&a[i], &b[i], pivot),
            };
        }
        out
    }

    /// Applies rest-frame `local` transforms on top of `base`, propagating them to child bones.
    fn compose(&self, base: &[Mat4], local: &[Mat4]) -> Vec<Mat4> {
        let mut out = base.to_vec();
        for &b in &self.order {
            let posed = match self.parents[b] {
                Some(p) => base[b].mul(&base[p].rigid_inverse()).mul(&out[p]),
                None => base[b],
            };
            out[b] = local[b].mul(&posed);
        }
        out
    }
}

fn find_joint(rig: &RigSpec, names: &[&str]) -> Option<usize> {
    rig.joints
        .iter()
        .find(|j| names.iter().any(|n| j.name.eq_ignore_ascii_case(n)))
        .map(|j| j.id)
}

fn pelvis_of(rig: &RigSpec) -> Option<usize> {
    rig.pelvis_bone
        .or_else(|| find_joint(rig, &["Pelvis", "Hips", "Hip"]))
}

pub fn build_motion_frames(spec: &MotionSpec, rig: &RigSpec) -> Result<Vec<MotionFrame>> {
    rig.validate()?;
    match spec {
        MotionSpec::Recorded {
            path,
            loop_clip,
            max_frames,
            override_dt,
            filter_part_id,
            filter_bone_count,
        } => {
            // Without filters this is `from_file`.
            let clip = RecordedClip::from_file_filtered(
                Path::new(path),
                *filter_part_id,
                *filter_bone_count,
            )?;
            ensure!(
                clip.bone_count >= rig.canonical_bone_count,
                "Recording {path} has {} bones, rig '{}' needs {}",
                clip.bone_count,
                rig.name,
                rig.canonical_bone_count
            );
            recorded_frames(&clip, *loop_clip, *max_frames, *override_dt)
                .with_context(|| format!("Recording {path}"))
        }
        MotionSpec::Procedural {
            preset,
            fps,
            duration_sec,
            lock_xz,
        } => procedural_frames(*preset, *fps, *duration_sec, *lock_xz, rig),
        MotionSpec::KeyPose { frames, fps } => key_pose_frames(frames, *fps, rig),
        MotionSpec::StaticDump {
            cs_t2_path,
            fps,
            frames,
        } => {
            check_fps(*fps)?;
            ensure!(
                (1..=MAX_FRAMES).contains(frames),
                "Frame count {frames} out of range (1..={MAX_FRAMES})"
            );
            let palette = load_palette(cs_t2_path, rig.canonical_bone_count)?;
            Ok((0..*frames)
                .map(|i| MotionFrame {
                    dt: 1.0 / fps,
                    time_sec: i as f64 / fps,
                    root: RootPose::identity(),
                    root_repaired: false,
                    palette: palette.clone(),
                    is_party: rig.is_party,
                })
                .collect())
        }
        MotionSpec::GltfClip {
            gltf_path,
            clip_name,
            fps,
            duration_sec,
            lock_xz,
            a_pose_deg,
        } => build_gltf_clip_sequence(
            rig,
            Path::new(gltf_path),
            clip_name,
            *fps,
            *duration_sec,
            *lock_xz,
            *a_pose_deg,
        ),
        MotionSpec::GltfJumpSequence { config } => build_gltf_jump_sequence(rig, config),
        MotionSpec::PosePreset {
            preset,
            poses_path,
            fps,
            frames,
            transition_from,
            transition_sec,
            facing_yaw_deg,
        } => build_pose_preset_frames(
            rig,
            preset,
            poses_path.as_deref().map(Path::new),
            *fps,
            *frames,
            transition_from.as_deref(),
            *transition_sec,
            *facing_yaw_deg,
        ),
    }
}

pub(crate) fn check_fps(fps: f64) -> Result<()> {
    ensure!(
        fps.is_finite() && fps > 0.0,
        "fps must be finite and > 0 (got {fps})"
    );
    Ok(())
}

/// Reads a raw 64B/bone palette dump and keeps the first `bones` matrices.
fn load_palette(path: &str, bones: usize) -> Result<Vec<Mat4>> {
    let bytes = fs::read(path).with_context(|| format!("Failed to read bone palette {path}"))?;
    let mut palette =
        Mat4::from_bytes_le(&bytes).with_context(|| format!("Invalid bone palette {path}"))?;
    ensure!(
        palette.len() >= bones,
        "Bone palette {path} has {} bones, expected at least {bones}",
        palette.len()
    );
    palette.truncate(bones);
    Ok(palette)
}

fn recorded_frames(
    clip: &RecordedClip,
    loop_clip: bool,
    max_frames: Option<usize>,
    override_dt: Option<f64>,
) -> Result<Vec<MotionFrame>> {
    let src = &clip.frames;
    ensure!(!src.is_empty(), "The ring contains no recorded frames");
    if let Some(dt) = override_dt {
        ensure!(
            dt.is_finite() && dt > 0.0,
            "override_dt must be finite and > 0 (got {dt})"
        );
    }
    let total = match max_frames {
        Some(m) if loop_clip => m,
        Some(m) => m.min(src.len()),
        None => src.len(),
    };
    ensure!(
        (1..=MAX_FRAMES).contains(&total),
        "Frame count {total} out of range (1..={MAX_FRAMES})"
    );

    let first = src[0].root;
    let mut seam = first;
    let mut out: Vec<MotionFrame> = Vec::with_capacity(total);
    for i in 0..total {
        let mut f = src[i % src.len()].clone();
        let repeated = i >= src.len();
        if repeated {
            if i % src.len() == 0 {
                // Advance the wrap seam by one extrapolated horizontal/yaw step so frame `k * N`
                // does not duplicate frame `k * N - 1` (preventing a 1-frame velocity stall).
                let prev = out[i - 1].root;
                let (step_xz, step_yaw) = if i >= 2 {
                    let d = prev.world_pos.sub(out[i - 2].root.world_pos);
                    let d_xz = Vec3::new(d.0[0], 0.0, d.0[2]);
                    let dy = prev.facing_yaw - out[i - 2].root.facing_yaw;
                    let dy = dy - TAU * (dy / TAU).round();
                    (
                        if d_xz.len() <= 0.50 { d_xz } else { Vec3::zero() },
                        if dy.abs() <= PI * 0.25 { dy } else { 0.0 },
                    )
                } else {
                    (Vec3::zero(), 0.0)
                };
                seam = RootPose {
                    world_pos: Vec3::new(
                        prev.world_pos.0[0] + step_xz.0[0],
                        first.world_pos.0[1],
                        prev.world_pos.0[2] + step_xz.0[2],
                    ),
                    facing_yaw: prev.facing_yaw + step_yaw,
                    cb1_valid: prev.cb1_valid,
                };
            }
            // Re-express horizontal (XZ) root motion relative to the seam while preserving
            // the frame's own Y height (avoiding cumulative Y-staircasing across loops).
            let turn = Mat4::from_root(Vec3::zero(), seam.facing_yaw - first.facing_yaw);
            let rel_xz = Vec3::new(
                f.root.world_pos.0[0] - first.world_pos.0[0],
                0.0,
                f.root.world_pos.0[2] - first.world_pos.0[2],
            );
            let offset = turn.transform_dir(rel_xz);
            f.root.world_pos = Vec3::new(
                seam.world_pos.0[0] + offset.0[0],
                f.root.world_pos.0[1],
                seam.world_pos.0[2] + offset.0[2],
            );
            f.root.facing_yaw += seam.facing_yaw - first.facing_yaw;
        }
        if let Some(dt) = override_dt {
            f.dt = dt;
        }
        if repeated || override_dt.is_some() {
            f.time_sec = out.last().map_or(0.0, |p| p.time_sec + f.dt);
        }
        out.push(f);
    }
    Ok(out)
}

fn key_pose_frames(keys: &[KeyPoseFrame], fps: f64, rig: &RigSpec) -> Result<Vec<MotionFrame>> {
    check_fps(fps)?;
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
        bail!("KeyPose motion needs at least one key frame");
    };
    for (i, k) in keys.iter().enumerate() {
        ensure!(
            k.time_sec.is_finite()
                && k.facing_yaw_deg.is_finite()
                && k.root_pos.iter().all(|c| c.is_finite()),
            "Key frame {i} has non-finite values"
        );
        ensure!(
            i == 0 || k.time_sec > keys[i - 1].time_sec,
            "Key frame {i} time {} is not after the previous key",
            k.time_sec
        );
    }
    let topo = PaletteTopology::with_followers(rig);
    let poses = keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let palette = key_palette(k, rig, &topo).with_context(|| format!("Key frame {i}"))?;
            let root = RootPose {
                world_pos: Vec3(k.root_pos),
                facing_yaw: k.facing_yaw_deg.to_radians(),
                cb1_valid: true,
            };
            Ok((root, palette))
        })
        .collect::<Result<Vec<_>>>()?;

    let steps = ((last.time_sec - first.time_sec) * fps - 1e-9).ceil().max(0.0) as usize;
    ensure!(
        steps < MAX_FRAMES,
        "KeyPose motion is too long ({steps} frames, max {MAX_FRAMES})"
    );
    Ok((0..=steps)
        .map(|i| {
            let t = (first.time_sec + i as f64 / fps).min(last.time_sec);
            let next = keys
                .partition_point(|k| k.time_sec <= t)
                .min(keys.len() - 1);
            let prev = next.saturating_sub(1);
            let span = keys[next].time_sec - keys[prev].time_sec;
            let u = if span > 0.0 {
                (t - keys[prev].time_sec) / span
            } else {
                0.0
            };
            let ((root_a, pal_a), (root_b, pal_b)) = (&poses[prev], &poses[next]);
            MotionFrame {
                dt: 1.0 / fps,
                time_sec: i as f64 / fps,
                root: root_a.lerp(root_b, u),
                root_repaired: false,
                palette: topo.interpolate(pal_a, pal_b, u),
                is_party: rig.is_party,
            }
        })
        .collect())
}

fn key_palette(key: &KeyPoseFrame, rig: &RigSpec, topo: &PaletteTopology) -> Result<Vec<Mat4>> {
    let n = rig.canonical_bone_count;
    let base = match &key.palette_path {
        Some(path) => load_palette(path, n)?,
        None => vec![Mat4::identity(); n],
    };
    if key.bone_rotations_deg.is_empty() {
        return Ok(base);
    }
    let joints = rig.joint_map();
    let mut local = vec![Mat4::identity(); n];
    for e in &key.bone_rotations_deg {
        let bone = e.bone;
        ensure!(bone < n, "Rotation bone {bone} out of range (bone count {n})");
        let axis = Vec3(e.axis);
        ensure!(
            axis.is_finite() && axis.len() > 1e-9 && e.angle_deg.is_finite(),
            "Rotation of bone {bone} needs a non-zero axis and a finite angle"
        );
        let pivot = e
            .pivot
            .or_else(|| joints.get(&bone).map(|j| j.rest_pivot))
            .with_context(|| format!("Bone {bone} has no joint entry, so `pivot` is required"))?;
        let pivot = Vec3(pivot);
        ensure!(
            pivot.is_finite(),
            "Rotation of bone {bone} has a non-finite pivot"
        );
        let rot = Mat4::rot_about_pivot(axis, e.angle_deg.to_radians(), pivot);
        local[bone] = local[bone].mul(&rot);
    }
    Ok(topo.compose(&base, &local))
}

// ---- Procedural motion -------------------------------------------------------------------

const GRAVITY: f64 = 9.81;
const JUMP_HEIGHT: f64 = 0.35;
const CROUCH_SEC: f64 = 0.30;
const CROUCH_DEPTH: f64 = 0.16;
/// Time from touchdown to the deepest landing compression.
const LANDING_TAU: f64 = 0.12;
const JUMP_SEC: f64 = 2.0;

const WALK_SPEED: f64 = 1.25;
const STRIDE_LEN: f64 = 1.30;
const WALK_RAMP_SEC: f64 = 0.4;

/// Thigh and shin are assumed equally long when bending the knees.
const LEG_SEGMENT: f64 = 0.43;

// JumpWalkTurn timeline.
const COMBO_JUMP_AT: f64 = 0.3;
const COMBO_WALK_AT: f64 = 1.9;
const COMBO_WALK_SEC: f64 = 1.8;
const COMBO_TURN_AT: f64 = COMBO_WALK_AT + COMBO_WALK_SEC;
const COMBO_TURN_SEC: f64 = 1.5;
const COMBO_SEC: f64 = 6.0;

pub(crate) fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn smootherstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

/// Integral of `smoothstep(x / ramp)` for `x` from 0 to `t`.
fn smoothstep_integral(t: f64, ramp: f64) -> f64 {
    if t <= 0.0 {
        0.0
    } else if t < ramp {
        let u = t / ramp;
        ramp * (u * u * u - 0.5 * u * u * u * u)
    } else {
        t - 0.5 * ramp
    }
}

const X_AXIS: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const Y_AXIS: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const Z_AXIS: Vec3 = Vec3::new(0.0, 0.0, 1.0);

fn axis_deg(axis: Vec3, deg: f64) -> Quat {
    Quat::from_axis_angle(axis, deg.to_radians())
}

/// `[pitch, yaw, roll]` in degrees: roll applies first, yaw last.
fn euler_quat([pitch, yaw, roll]: [f64; 3]) -> Quat {
    axis_deg(Y_AXIS, yaw)
        .mul(axis_deg(X_AXIS, pitch))
        .mul(axis_deg(Z_AXIS, roll))
}

/// Additive body pose. Angles are degrees; triples are `[pitch, yaw, roll]` about +X, +Y, +Z,
/// so positive pitch leans the torso forward and swings a leg backward.
#[derive(Debug, Clone, Copy, Default)]
struct BodyPose {
    root_pos: Vec3,
    yaw_rad: f64,
    pelvis_shift: Vec3,
    pelvis: [f64; 3],
    /// Applied at each spine joint and the chest.
    spine: [f64; 3],
    /// Applied at both the neck and the head.
    head: [f64; 3],
    /// Pitch, `[left, right]`.
    thigh: [f64; 2],
    shin: [f64; 2],
}

impl BodyPose {
    fn sample(preset: ProceduralMotion, t: f64, duration: f64) -> BodyPose {
        let mut p = BodyPose::default();
        match preset {
            ProceduralMotion::Idle => p.add_idle(t),
            ProceduralMotion::Jump => p.add_jump(t),
            ProceduralMotion::Walk => p.add_walk(t, None),
            ProceduralMotion::Turn360 => p.add_turn(t / duration),
            ProceduralMotion::JumpWalkTurn => {
                p.add_jump(t - COMBO_JUMP_AT);
                p.add_walk(t - COMBO_WALK_AT, Some(COMBO_WALK_SEC));
                p.add_turn((t - COMBO_TURN_AT) / COMBO_TURN_SEC);
            }
            ProceduralMotion::RootFlip90 => p.add_root_flip_90(t / duration),
            // Posed by `DynamicJumper`.
            ProceduralMotion::DynamicJump => {}
        }
        p
    }

    /// 0 -> 90 deg hold -> 180 deg full root-inversion hold -> 0 recovery.
    /// Exposes any `pRest`-frozen submesh immediately during 90-180 deg flips.
    fn add_root_flip_90(&mut self, u: f64) {
        let u = u.clamp(0.0, 1.0);
        let pitch_deg = if u < 0.30 {
            90.0 * smoothstep(u / 0.30)
        } else if u < 0.40 {
            90.0
        } else if u < 0.65 {
            90.0 + 90.0 * smoothstep((u - 0.40) / 0.25)
        } else if u < 0.75 {
            180.0
        } else {
            180.0 * (1.0 - smoothstep((u - 0.75) / 0.25))
        };
        self.pelvis[0] += pitch_deg;
        // Lift pelvis slightly while inverted so the head remains above Y = 0 in frame.
        let lift = 0.25 * 0.5 * (1.0 - pitch_deg.to_radians().cos());
        self.pelvis_shift = self.pelvis_shift.add(Vec3::new(0.0, lift, 0.0));
    }

    /// Breathing plus a slow weight shift.
    fn add_idle(&mut self, t: f64) {
        let breath = 0.5 - 0.5 * (TAU * 0.25 * t).cos();
        let sway = (TAU * 0.125 * t).sin();
        self.spine[0] -= 0.6 * breath;
        self.head[0] += 0.6 * breath;
        self.pelvis_shift = self.pelvis_shift.add(Vec3::new(0.006 * sway, 0.0, 0.0));
        self.spine[2] += 0.3 * sway;
    }

    /// Crouch, constant-acceleration push-off, ballistic flight, damped landing. Vertical
    /// velocity is continuous across every phase.
    fn add_jump(&mut self, t: f64) {
        if t <= 0.0 {
            return;
        }
        let v0 = (2.0 * GRAVITY * JUMP_HEIGHT).sqrt();
        let takeoff = CROUCH_SEC + 2.0 * CROUCH_DEPTH / v0;
        let touchdown = takeoff + 2.0 * v0 / GRAVITY;

        let (mut drop, mut height, mut air) = (0.0, 0.0, 0.0);
        if t < CROUCH_SEC {
            drop = CROUCH_DEPTH * smoothstep(t / CROUCH_SEC);
        } else if t < takeoff {
            let u = (t - CROUCH_SEC) / (takeoff - CROUCH_SEC);
            drop = CROUCH_DEPTH * (1.0 - u * u);
        } else if t < touchdown {
            let f = t - takeoff;
            height = v0 * f - 0.5 * GRAVITY * f * f;
            air = (PI * f / (touchdown - takeoff)).sin().powi(2);
        } else {
            let l = t - touchdown;
            drop = v0 * l * (-l / LANDING_TAU).exp();
        }

        let lean = drop / CROUCH_DEPTH;
        let knee = (1.0 - drop / (2.0 * LEG_SEGMENT))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        self.root_pos = self.root_pos.add(Vec3::new(0.0, height, 0.0));
        self.pelvis_shift = self
            .pelvis_shift
            .add(Vec3::new(0.0, -drop, -0.04 * lean));
        self.pelvis[0] += 8.0 * lean;
        self.spine[0] += 5.0 * lean - 2.0 * air;
        self.head[0] += -8.0 * lean + 2.0 * air;
        for side in 0..2 {
            // Cancel the pelvis pitch so that the feet stay under the body.
            self.thigh[side] -= knee + 8.0 * lean + 18.0 * air;
            self.shin[side] += 2.0 * knee + 35.0 * air;
        }
    }

    /// Eases in from standing, and back to standing at `end` when given. The stride phase follows
    /// the travelled distance.
    fn add_walk(&mut self, t: f64, end: Option<f64>) {
        if t <= 0.0 {
            return;
        }
        let ramp = WALK_RAMP_SEC;
        let braking = end.map_or(0.0, |e| (t - (e - ramp)).max(0.0));
        let gait = smoothstep(t / ramp) - smoothstep(braking / ramp);
        let dist = WALK_SPEED * (smoothstep_integral(t, ramp) - smoothstep_integral(braking, ramp));
        // Left leg passes the body swinging forward at phase 0 and is furthest ahead at PI/2.
        let (s, c) = (TAU * dist / STRIDE_LEN).sin_cos();

        self.root_pos = self.root_pos.add(Vec3::new(0.0, 0.0, dist));
        // Highest over the supporting leg, and shifted toward it.
        self.pelvis_shift = self.pelvis_shift.add(Vec3::new(
            0.015 * c * gait,
            -0.025 * s * s * gait,
            0.0,
        ));
        self.pelvis[1] += 5.0 * s * gait;
        self.pelvis[2] += 2.5 * c * gait;
        self.spine[1] -= 3.0 * s * gait;
        self.spine[2] -= 0.8 * c * gait;
        self.head[1] += 2.0 * s * gait;
        self.thigh[0] -= 22.0 * s * gait;
        self.thigh[1] += 22.0 * s * gait;
        self.shin[0] += 40.0 * (0.5 + 0.5 * c).powi(2) * gait;
        self.shin[1] += 40.0 * (0.5 - 0.5 * c).powi(2) * gait;
    }

    fn add_turn(&mut self, u: f64) {
        self.yaw_rad += TAU * smootherstep(u);
    }
}

struct BodyBones {
    pelvis: Option<usize>,
    spine: Vec<usize>,
    head: Vec<usize>,
    thigh: [Option<usize>; 2],
    shin: [Option<usize>; 2],
}

impl BodyBones {
    fn from_rig(rig: &RigSpec) -> Self {
        let listed = |id: &usize| rig.joints.iter().any(|j| j.id == *id);
        let find = |names: &[&str]| find_joint(rig, names);
        let distinct = |bones: [Option<usize>; 3]| {
            let mut out: Vec<usize> = Vec::new();
            for b in bones.into_iter().flatten() {
                if !out.contains(&b) {
                    out.push(b);
                }
            }
            out
        };
        BodyBones {
            pelvis: pelvis_of(rig),
            spine: distinct([
                find(&["Spine1", "Spine"]),
                find(&["Spine2"]),
                rig.chest_bone.filter(listed).or_else(|| find(&["Chest"])),
            ]),
            head: distinct([
                find(&["Neck"]),
                rig.head_bone.filter(listed).or_else(|| find(&["Head"])),
                None,
            ]),
            thigh: [find(&["Thigh_L"]), find(&["Thigh_R"])],
            shin: [
                find(&["Shin_L", "Calf_L", "Knee_L"]),
                find(&["Shin_R", "Calf_R", "Knee_R"]),
            ],
        }
    }

    fn palette(&self, pose: &BodyPose, topo: &PaletteTopology) -> Vec<Mat4> {
        let rest = vec![Mat4::identity(); topo.order.len()];
        let mut local = rest.clone();
        let mut set = |bone: usize, angles: [f64; 3], shift: Vec3| {
            let pivot = topo.pivots[bone];
            local[bone] = rigid_between(euler_quat(angles), pivot, pivot.add(shift));
        };
        if let Some(b) = self.pelvis {
            set(b, pose.pelvis, pose.pelvis_shift);
        }
        for &b in &self.spine {
            set(b, pose.spine, Vec3::zero());
        }
        for &b in &self.head {
            set(b, pose.head, Vec3::zero());
        }
        for (bones, pitch) in [(self.thigh, pose.thigh), (self.shin, pose.shin)] {
            for (bone, deg) in bones.into_iter().zip(pitch) {
                if let Some(b) = bone {
                    set(b, [deg, 0.0, 0.0], Vec3::zero());
                }
            }
        }
        topo.compose(&rest, &local)
    }
}

// ---- Dynamic jump ------------------------------------------------------------------------

/// Length of one `DynamicJump` cycle. Both ends are the same motionless stance.
pub(crate) const DYNAMIC_JUMP_SEC: f64 = 1.8;
const DJ_CROUCH_AT: f64 = 0.32;
const DJ_TAKEOFF_AT: f64 = 0.50;
const DJ_TOUCHDOWN_AT: f64 = 1.12;
const DJ_SQUASH_AT: f64 = 1.30;
const DJ_AIR_SEC: f64 = DJ_TOUCHDOWN_AT - DJ_TAKEOFF_AT;
const DJ_PEAK_M: f64 = 0.50;
/// Vertical speed at takeoff and touchdown, and gravity of the flight parabola.
const DJ_SPEED: f64 = 4.0 * DJ_PEAK_M / DJ_AIR_SEC;
const DJ_GRAVITY: f64 = 2.0 * DJ_SPEED / DJ_AIR_SEC;
/// Crossfades between planted legs and the air pose, after takeoff and before touchdown.
const DJ_TUCK_SEC: f64 = 0.12;
const DJ_REACH_SEC: f64 = 0.14;
/// Thigh and shin length of rigs without leg joints.
const DJ_LEG_SEGMENT: f64 = 0.40;

/// `(time, knee bend)` that sets the pelvis height, see [`DynamicJumper::pelvis_height`].
const DJ_KNEES: [(f64, f64); 5] = [
    (0.0, 3.5),
    (DJ_CROUCH_AT, 90.0),
    (DJ_TAKEOFF_AT, 26.0),
    (DJ_TOUCHDOWN_AT, 22.0),
    (DJ_SQUASH_AT, 97.0),
];

/// Channel values per key time, sampled by [`track`]. Angles are degrees.
type Keys<const N: usize> = [(f64, [f64; N])];

/// Pelvis `[pitch, yaw, roll]` and its backward shift in meters.
const DJ_PELVIS: &Keys<4> = &[
    (0.0, [0.0; 4]),
    (0.30, [10.0, 4.0, -1.5, 0.10]),
    (DJ_TAKEOFF_AT, [0.0, 3.0, 0.0, 0.0]),
    (0.80, [4.0, 8.0, -3.0, 0.0]),
    (DJ_TOUCHDOWN_AT, [3.0, 2.0, 0.0, 0.02]),
    (DJ_SQUASH_AT, [9.0, -2.0, 1.0, 0.12]),
    (DYNAMIC_JUMP_SEC, [0.0; 4]),
];

/// `[pitch, yaw, roll]` of each of the two spine joints and the chest.
const DJ_SPINE: &Keys<3> = &[
    (0.0, [0.0; 3]),
    (0.30, [6.0, -1.5, 0.5]),
    (0.51, [-2.0, -1.0, 0.0]),
    (0.80, [3.0, -4.0, 1.0]),
    (DJ_TOUCHDOWN_AT, [1.5, -1.0, 0.0]),
    (1.32, [7.0, 1.0, -0.3]),
    (DYNAMIC_JUMP_SEC, [0.0; 3]),
];

/// `[pitch, yaw, roll]` of both the neck and the head, keeping the eyes forward.
const DJ_HEAD: &Keys<3> = &[
    (0.0, [0.0; 3]),
    (0.30, [-11.0, 0.0, 0.0]),
    (0.51, [2.5, 0.0, 0.0]),
    (0.80, [-5.0, 2.0, 0.0]),
    (DJ_TOUCHDOWN_AT, [-3.0, 0.5, 0.0]),
    (1.32, [-11.0, 0.0, 0.0]),
    (DYNAMIC_JUMP_SEC, [0.0; 3]),
];

/// `[out, forward, elbow, wrist, clavicle lift]`. The first two are the tilt of the upper arm away
/// from straight down in the chest frame; the length of that pair is the elevation.
const DJ_ARM_STAND: [f64; 5] = [15.0, 2.0, 12.0, 4.0, -4.5];
/// Left, right.
const DJ_ARMS: [&Keys<5>; 2] = [
    &[
        (0.0, DJ_ARM_STAND),
        (0.29, [21.0, -32.0, 30.0, -4.0, -3.0]),
        (0.40, [38.0, 14.0, 24.0, 6.0, 6.0]),
        (0.505, [105.0, 27.0, 21.0, -4.0, 26.0]),
        (0.80, [66.0, -22.0, 42.0, 4.0, 12.0]),
        (1.05, [65.0, 6.0, 38.0, 2.0, 8.0]),
        (1.34, [17.0, 47.0, 36.0, 8.0, -2.0]),
        (DYNAMIC_JUMP_SEC, DJ_ARM_STAND),
    ],
    &[
        (0.0, DJ_ARM_STAND),
        (0.29, [20.0, -30.0, 32.0, -4.0, -3.0]),
        (0.40, [38.0, 16.0, 24.0, 6.0, 6.0]),
        (0.505, [105.0, 29.0, 21.0, -4.0, 26.0]),
        (0.80, [68.0, 38.0, 46.0, 4.0, 15.0]),
        (1.05, [66.0, 14.0, 39.0, 2.0, 8.0]),
        (1.34, [17.0, 48.0, 35.0, 8.0, -2.0]),
        (DYNAMIC_JUMP_SEC, DJ_ARM_STAND),
    ],
];

/// Planted legs: heel lift about the ball of the foot, and how far the knees point outward.
/// The heels still rise at takeoff, so the ankles share the push and the knees extend more slowly.
const DJ_STANCE: &Keys<2> = &[
    (0.0, [0.0, 0.0]),
    (0.34, [0.0, 5.0]),
    (DJ_TAKEOFF_AT, [26.0, 0.0]),
    (0.54, [32.0, 0.0]),
    (DJ_TOUCHDOWN_AT, [18.0, 0.0]),
    (1.18, [0.0, 3.0]),
    (1.32, [0.0, 6.0]),
    (DYNAMIC_JUMP_SEC, [0.0, 0.0]),
];

/// Air pose, left and right: `[hip flexion, hip abduction, knee bend, foot, toes]`. Positive feet
/// and toes point down.
const DJ_AIR_LEGS: [&Keys<5>; 2] = [
    &[
        (DJ_TAKEOFF_AT, [12.0, 2.0, 25.0, 26.0, 0.0]),
        (0.60, [26.0, 5.0, 43.0, 28.0, 5.0]),
        (0.80, [67.0, 12.0, 102.0, 18.0, 8.0]),
        (0.90, [60.0, 11.0, 92.0, 16.0, 6.0]),
        (1.06, [19.0, 3.0, 29.0, 10.0, 2.0]),
        (DJ_TOUCHDOWN_AT, [13.0, 1.0, 21.0, 8.0, 0.0]),
    ],
    &[
        (DJ_TAKEOFF_AT, [10.0, 2.0, 25.0, 28.0, 0.0]),
        (0.60, [14.0, 4.0, 33.0, 30.0, 6.0]),
        (0.80, [38.0, 8.0, 69.0, 22.0, 8.0]),
        (0.90, [35.0, 7.0, 64.0, 18.0, 6.0]),
        (1.06, [15.0, 3.0, 26.0, 10.0, 2.0]),
        (DJ_TOUCHDOWN_AT, [11.0, 1.0, 21.0, 8.0, 0.0]),
    ],
];

/// `(time, [value, velocity, acceleration])`.
type Knot = (f64, [f64; 3]);

/// Quintic Hermite segment, clamped outside of its two knots.
fn quintic(t: f64, (t0, [x0, v0, a0]): Knot, (t1, [x1, v1, a1]): Knot) -> f64 {
    let h = t1 - t0;
    let u = ((t - t0) / h).clamp(0.0, 1.0);
    let (u2, u3, w) = (u * u, u * u * u, 1.0 - u);
    x0 + (x1 - x0) * smootherstep(u)
        + h * v0 * (u + u3 * (-6.0 + u * (8.0 - 3.0 * u)))
        + h * v1 * u3 * (-4.0 + u * (7.0 - 3.0 * u))
        + 0.5 * h * h * (a0 * u2 * w * w * w + a1 * u3 * w * w)
}

/// C2 interpolation through the keys. It rests at local extrema and at both ends, and passes
/// through the other keys without stopping.
fn track<const N: usize>(keys: &Keys<N>, t: f64) -> [f64; N] {
    let next = keys.partition_point(|k| k.0 <= t).clamp(1, keys.len() - 1);
    std::array::from_fn(|c| {
        let slope = |i: usize| (keys[i + 1].1[c] - keys[i].1[c]) / (keys[i + 1].0 - keys[i].0);
        let knot = |i: usize| {
            let mut velocity = 0.0;
            if i > 0 && i + 1 < keys.len() {
                let (a, b) = (slope(i - 1), slope(i));
                if a * b > 0.0 {
                    velocity = 2.0 * a * b / (a + b);
                }
            }
            (keys[i].0, [keys[i].1[c], velocity, 0.0])
        };
        quintic(t, knot(next - 1), knot(next))
    })
}

struct JumpArm {
    /// Shoulder, upper arm, lower arm, hand.
    bones: [Option<usize>; 4],
    /// Rest direction of the upper arm.
    dir: Vec3,
}

/// Rest-pose joint positions. Missing joints are replaced by estimates.
struct JumpLeg {
    /// Thigh, shin, foot, toes.
    bones: [Option<usize>; 4],
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    ball: Vec3,
}

impl JumpLeg {
    /// `(stretched, m, p)`: the knee angle of the fully stretched leg, and
    /// `|hip -> ankle|^2 = m + p * cos(angle - stretched)`.
    fn reach_curve(&self) -> (f64, f64, f64) {
        let (a, b) = (self.knee.sub(self.hip), self.ankle.sub(self.knee));
        let ([ax, ay, az], [bx, by, bz]) = (a.0, b.0);
        let (c, s) = (ay * by + az * bz, az * by - ay * bz);
        (
            s.atan2(c),
            a.len_sq() + b.len_sq() + 2.0 * ax * bx,
            2.0 * c.hypot(s),
        )
    }

    /// Ankle of a planted foot whose heel is lifted by `heel_deg`.
    fn planted_ankle(&self, heel_deg: f64) -> Vec3 {
        let lifted = axis_deg(X_AXIS, heel_deg).rotate_vec3(self.ankle.sub(self.ball));
        self.ball.add(lifted)
    }

    /// Thigh and shin rotations that put the ankle on `ankle`. The knee bends forward, and
    /// `knee_out_deg` (positive toward +X) turns it about the hip-ankle line.
    fn solve(&self, hip: Vec3, ankle: Vec3, knee_out_deg: f64) -> (Quat, Quat) {
        let (stretched, m, p) = self.reach_curve();
        let to = ankle.sub(hip);
        let bend = if p > 1e-12 {
            stretched + ((to.len_sq() - m) / p).clamp(-1.0, 1.0).acos()
        } else {
            stretched
        };
        let knee = Quat::from_axis_angle(X_AXIS, bend);
        let from = self
            .knee
            .sub(self.hip)
            .add(knee.rotate_vec3(self.ankle.sub(self.knee)));
        // `to` points down, so a turn toward +X is negative about it.
        let thigh = axis_deg(to, -knee_out_deg).mul(Quat::shortest_arc(from, to));
        (thigh, thigh.mul(knee))
    }
}

/// In-place jump: crouch, launch, asymmetric air tuck, landing squash and recovery.
///
/// On the ground the legs are solved from the rig's own pivots, so both feet stay planted. In the
/// air they follow [`DJ_AIR_LEGS`]. Upper arms only ever swing, without any twist relative to the
/// clavicle.
struct DynamicJumper {
    topo: PaletteTopology,
    pelvis: Option<usize>,
    spine: Vec<usize>,
    head: Vec<usize>,
    arms: [JumpArm; 2],
    legs: [JumpLeg; 2],
    /// Limb axis per twist helper.
    twist_axis: Vec<Option<Vec3>>,
    /// Vertical pelvis shift at each of [`DJ_KNEES`].
    heights: [f64; DJ_KNEES.len()],
}

/// Joint name suffix and X sign, character left first.
const SIDES: [(&str, f64); 2] = [("L", -1.0), ("R", 1.0)];

impl DynamicJumper {
    /// `rig` must already be validated.
    fn new(rig: &RigSpec) -> Self {
        let topo = PaletteTopology::with_followers(rig);
        let joints = rig.joint_map();
        let body = BodyBones::from_rig(rig);
        let find = |names: &[&str], side: &str| {
            names
                .iter()
                .find_map(|n| find_joint(rig, &[&format!("{n}_{side}")]))
        };
        let joint = |bone: Option<usize>| bone.and_then(|b| joints.get(&b));
        let pivot = |bone| joint(bone).map(|j| Vec3(j.rest_pivot));
        let tail = |bone| joint(bone).and_then(|j| j.rest_tail).map(Vec3);

        let arms = SIDES.map(|(side, sx)| {
            let bones = [
                find(&["Shoulder"], side),
                find(&["UpperArm"], side),
                find(&["LowerArm"], side),
                find(&["Hand"], side),
            ];
            let (s, c) = DEFAULT_A_POSE_DEG.to_radians().sin_cos();
            let a_pose = Vec3::new(sx * c, -s, 0.0);
            let dir = pivot(bones[1])
                .and_then(|from| Some(pivot(bones[2]).or(tail(bones[1]))?.sub(from)))
                .map_or(a_pose, |v| v.normalize_or(a_pose));
            JumpArm { bones, dir }
        });

        let legs = SIDES.map(|(side, _)| {
            let bones = [
                find(&["Thigh", "UpperLeg"], side),
                find(&["Shin", "Calf", "Knee", "LowerLeg"], side),
                find(&["Foot"], side),
                find(&["Toes", "Toe"], side),
            ];
            let below = |from: Vec3, to: Option<Vec3>| {
                to.filter(|to| to.sub(from).len() > 0.01)
                    .unwrap_or(from.add(Vec3::new(0.0, -DJ_LEG_SEGMENT, 0.0)))
            };
            let hip = pivot(bones[0])
                .or(pivot(body.pelvis))
                .unwrap_or(Vec3::zero());
            let knee = below(hip, pivot(bones[1]).or(tail(bones[0])));
            let ankle = below(knee, pivot(bones[2]).or(tail(bones[1])));
            let ball = pivot(bones[3])
                .or(tail(bones[2]))
                .unwrap_or(ankle.add(Vec3::new(0.0, -0.05, 0.11)));
            JumpLeg {
                bones,
                hip,
                knee,
                ankle,
                ball,
            }
        });

        let springs: HashSet<usize> = rig
            .chains
            .iter()
            .flat_map(|c| c.bones.iter().copied())
            .collect();
        let mut twist_axis = vec![None; rig.canonical_bone_count];
        for j in &rig.joints {
            if j.name.to_ascii_lowercase().contains("twist") && !springs.contains(&j.id) {
                twist_axis[j.id] = j.parent.map(|limb| limb_axis(joints.get(&limb).copied()));
            }
        }

        let mut jumper = DynamicJumper {
            topo,
            pelvis: body.pelvis,
            spine: body.spine,
            head: body.head,
            arms,
            legs,
            twist_axis,
            heights: [0.0; DJ_KNEES.len()],
        };
        jumper.heights = DJ_KNEES.map(|(t, knee_deg)| jumper.standing_height(t, knee_deg));
        jumper
    }

    /// Pelvis rotation and hip positions at `t`, without the vertical shift.
    fn hips(&self, t: f64) -> (Quat, [Vec3; 2]) {
        let [pitch, yaw, roll, back] = track(DJ_PELVIS, t);
        // Without a pelvis bone the hips can only follow the root.
        let (q, center) = match self.pelvis {
            Some(b) => (euler_quat([pitch, yaw, roll]), self.topo.pivots[b]),
            None => (Quat::identity(), Vec3::zero()),
        };
        let shifted = center.add(Vec3::new(0.0, 0.0, -back));
        let hips = [0, 1].map(|side| {
            let hip = self.legs[side].hip;
            q.rotate_vec3(hip.sub(center)).add(shifted)
        });
        (q, hips)
    }

    /// Vertical pelvis shift that keeps both feet planted at `t` with the knees bent by at least
    /// `knee_deg`.
    fn standing_height(&self, t: f64, knee_deg: f64) -> f64 {
        let (_, hips) = self.hips(t);
        let [heel, _] = track(DJ_STANCE, t);
        self.legs
            .iter()
            .zip(hips)
            .map(|(leg, hip)| {
                let (_, m, p) = leg.reach_curve();
                let to = leg.planted_ankle(heel).sub(hip);
                let reach_sq = m + p * knee_deg.to_radians().cos();
                let drop_sq = reach_sq - to.0[0] * to.0[0] - to.0[2] * to.0[2];
                drop_sq.max(0.0).sqrt() + to.0[1]
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Vertical pelvis shift. It reaches the speed and acceleration of the flight parabola at
    /// takeoff and picks them up again at touchdown.
    fn pelvis_height(&self, t: f64) -> f64 {
        let [stand, crouch, takeoff, touchdown, squash] = self.heights;
        let still = |time: f64, y: f64| (time, [y, 0.0, 0.0]);
        let moving = |time: f64, y: f64, speed: f64| (time, [y, speed, -DJ_GRAVITY]);
        let (from, to) = if t < DJ_CROUCH_AT {
            (still(0.0, stand), still(DJ_CROUCH_AT, crouch))
        } else if t < DJ_TAKEOFF_AT {
            (
                still(DJ_CROUCH_AT, crouch),
                moving(DJ_TAKEOFF_AT, takeoff, DJ_SPEED),
            )
        } else if t < DJ_TOUCHDOWN_AT {
            (
                still(DJ_TAKEOFF_AT, takeoff),
                still(DJ_TOUCHDOWN_AT, touchdown),
            )
        } else if t < DJ_SQUASH_AT {
            (
                moving(DJ_TOUCHDOWN_AT, touchdown, -DJ_SPEED),
                still(DJ_SQUASH_AT, squash),
            )
        } else {
            (still(DJ_SQUASH_AT, squash), still(DYNAMIC_JUMP_SEC, stand))
        };
        quintic(t, from, to)
    }

    /// Object-space rotation of each driven bone, with the pelvis raised by `height`.
    fn rotations(&self, t: f64, height: f64) -> Vec<Option<Quat>> {
        let mut rot = vec![None; self.topo.order.len()];
        let mut set = |bone: Option<usize>, q: Quat| {
            if let Some(b) = bone {
                rot[b] = Some(q);
            }
        };

        let (pelvis, hips) = self.hips(t);
        set(self.pelvis, pelvis);
        // The topmost joint always gets all `steps`, even when joints below it are missing.
        let mut climb = |bones: &[usize], base: Quat, step: Quat, steps: usize| {
            let mut q = base;
            for above in (0..steps).rev() {
                q = q.mul(step);
                if above < bones.len() {
                    set(Some(bones[bones.len() - 1 - above]), q);
                }
            }
            q
        };
        let chest = climb(&self.spine, pelvis, euler_quat(track(DJ_SPINE, t)), 3);
        climb(&self.head, chest, euler_quat(track(DJ_HEAD, t)), 2);

        for ((arm, keys), (_, sx)) in self.arms.iter().zip(DJ_ARMS).zip(SIDES) {
            let [out, forward, elbow, wrist, lift] = track(keys, t);
            let tilt = Vec3::new(sx * out, 0.0, forward);
            let (s, c) = tilt.len().to_radians().sin_cos();
            let aim = tilt
                .normalize_or(Vec3::zero())
                .mul_scalar(s)
                .add(Vec3::new(0.0, -c, 0.0));
            // The clavicle shares part of the forward or backward reach. +Y turns the left shoulder
            // forward and the right one backward.
            let protract = (0.30 * forward).clamp(-12.0, 16.0);
            let clavicle = axis_deg(Y_AXIS, -sx * protract).mul(axis_deg(Z_AXIS, sx * lift));
            let swing = Quat::shortest_arc(arm.dir, clavicle.conjugate().rotate_vec3(aim));
            // Square to the arm, bends the forearm straight forward.
            let mut hinge = arm.dir.cross(Z_AXIS);
            if hinge.len_sq() < 1e-12 {
                hinge = Vec3::new(-1.0, 0.0, 0.0);
            }
            let shoulder = chest.mul(clavicle);
            let upper = shoulder.mul(swing);
            let lower = upper.mul(axis_deg(hinge, elbow));
            let hand = lower.mul(axis_deg(hinge, wrist));
            for (bone, q) in arm.bones.into_iter().zip([shoulder, upper, lower, hand]) {
                set(bone, q);
            }
        }

        let air = smootherstep((t - DJ_TAKEOFF_AT) / DJ_TUCK_SEC)
            - smootherstep((t - (DJ_TOUCHDOWN_AT - DJ_REACH_SEC)) / DJ_REACH_SEC);
        let [heel, knee_out] = track(DJ_STANCE, t);
        for (side, (leg, (_, sx))) in self.legs.iter().zip(SIDES).enumerate() {
            let hip = hips[side].add(Vec3::new(0.0, height, 0.0));
            let (thigh, shin) = leg.solve(hip, leg.planted_ankle(heel), sx * knee_out);
            let planted = [thigh, shin, axis_deg(X_AXIS, heel), Quat::identity()];

            let [flex, abduct, knee, foot, toes] = track(DJ_AIR_LEGS[side], t);
            let tuck = [
                axis_deg(X_AXIS, -flex).mul(axis_deg(Z_AXIS, sx * abduct)),
                axis_deg(X_AXIS, knee),
                axis_deg(X_AXIS, foot),
                axis_deg(X_AXIS, toes),
            ];
            let (mut parent, mut planted_parent) = (pelvis, pelvis);
            for ((bone, planted), tuck) in leg.bones.into_iter().zip(planted).zip(tuck) {
                let local = planted_parent.conjugate().mul(planted);
                parent = parent.mul(local.slerp(tuck, air));
                planted_parent = planted;
                set(bone, parent);
            }
        }
        rot
    }

    /// Root position and palette at `t` seconds. The motion repeats every [`DYNAMIC_JUMP_SEC`].
    fn sample(&self, t: f64) -> (Vec3, Vec<Mat4>) {
        let t = t.rem_euclid(DYNAMIC_JUMP_SEC);
        let height = self.pelvis_height(t);
        let [_, _, _, back] = track(DJ_PELVIS, t);
        let shift = Vec3::new(0.0, height, -back);
        let air = ((t - DJ_TAKEOFF_AT) / DJ_AIR_SEC).clamp(0.0, 1.0);
        let mut world_pos = Vec3::new(0.0, 4.0 * DJ_PEAK_M * air * (1.0 - air), 0.0);
        if self.pelvis.is_none() {
            world_pos = world_pos.add(shift);
        }

        let driven = self.rotations(t, height);
        let n = self.topo.order.len();
        let mut rot = vec![Quat::identity(); n];
        let mut palette = vec![Mat4::identity(); n];
        for &b in &self.topo.order {
            let parent = self.topo.parents[b];
            let helper = self.twist_axis[b].and_then(|axis| {
                let limb = parent?;
                let base = self.topo.parents[limb].map_or(Quat::identity(), |p| rot[p]);
                Some(halve_axial_twist(base, rot[limb], axis))
            });
            let Some(q) = driven[b].or(helper) else {
                if let Some(p) = parent {
                    (rot[b], palette[b]) = (rot[p], palette[p]);
                }
                continue;
            };
            let pivot = self.topo.pivots[b];
            let mut to = parent.map_or(pivot, |p| palette[p].transform_point(pivot));
            if self.pelvis == Some(b) {
                to = to.add(shift);
            }
            (rot[b], palette[b]) = (q, rigid_between(q, pivot, to));
        }
        (world_pos, palette)
    }
}

fn procedural_frames(
    preset: ProceduralMotion,
    fps: f64,
    duration: f64,
    lock_xz: bool,
    rig: &RigSpec,
) -> Result<Vec<MotionFrame>> {
    check_fps(fps)?;
    ensure!(
        duration.is_finite() && duration > 0.0,
        "duration_sec must be finite and > 0 (got {duration})"
    );
    let count = ((duration * fps).round() as usize).max(1);
    ensure!(
        count <= MAX_FRAMES,
        "Procedural motion is too long ({count} frames, max {MAX_FRAMES})"
    );
    let natural = match preset {
        ProceduralMotion::Jump => JUMP_SEC,
        ProceduralMotion::JumpWalkTurn => COMBO_SEC,
        ProceduralMotion::DynamicJump => DYNAMIC_JUMP_SEC,
        _ => 0.0,
    };
    let rate = (natural / duration).max(1.0);

    if preset == ProceduralMotion::DynamicJump {
        let jumper = DynamicJumper::new(rig);
        return Ok((0..count)
            .map(|i| {
                let time_sec = i as f64 / fps;
                let (mut world_pos, palette) = jumper.sample(time_sec * rate);
                if lock_xz {
                    world_pos.0[0] = 0.0;
                    world_pos.0[2] = 0.0;
                }
                MotionFrame {
                    dt: 1.0 / fps,
                    time_sec,
                    root: RootPose {
                        world_pos,
                        facing_yaw: 0.0,
                        cb1_valid: true,
                    },
                    root_repaired: false,
                    palette,
                    is_party: rig.is_party,
                }
            })
            .collect());
    }

    let topo = PaletteTopology::with_followers(rig);
    let bones = BodyBones::from_rig(rig);
    Ok((0..count)
        .map(|i| {
            let time_sec = i as f64 / fps;
            let pose = BodyPose::sample(preset, time_sec * rate, duration);
            let mut world_pos = pose.root_pos;
            if bones.pelvis.is_none() {
                world_pos = world_pos.add(pose.pelvis_shift);
            }
            if lock_xz {
                world_pos.0[0] = 0.0;
                world_pos.0[2] = 0.0;
            }
            MotionFrame {
                dt: 1.0 / fps,
                time_sec,
                root: RootPose {
                    world_pos,
                    facing_yaw: pose.yaw_rad,
                    cb1_valid: true,
                },
                root_repaired: false,
                palette: bones.palette(&pose, &topo),
                is_party: rig.is_party,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec(a: Vec3, b: Vec3, eps: f64) {
        assert!(a.sub(b).len() < eps, "{a:?} != {b:?}");
    }

    fn assert_mat(a: &Mat4, b: &Mat4, eps: f64) {
        for (x, y) in a.r.iter().flatten().zip(b.r.iter().flatten()) {
            assert!((x - y).abs() < eps, "{a:?} != {b:?}");
        }
    }

    fn assert_orthonormal(m: &Mat4) {
        assert!(m.r.iter().flatten().all(|v| v.is_finite()), "{m:?}");
        let (x, y, z) = (m.row3(0), m.row3(1), m.row3(2));
        for (v, expected) in [
            (x.dot(x), 1.0),
            (y.dot(y), 1.0),
            (z.dot(z), 1.0),
            (x.dot(y), 0.0),
            (y.dot(z), 0.0),
            (z.dot(x), 0.0),
            (x.cross(y).dot(z), 1.0),
        ] {
            assert!((v - expected).abs() < 1e-9, "not orthonormal: {m:?}");
        }
    }

    /// Every value except the yaw is exactly representable as `f32`.
    fn clip(range: std::ops::Range<usize>, bone_count: usize) -> RecordedClip {
        RecordedClip {
            part_id: 2,
            bone_count,
            capacity: 0,
            total_written: 0,
            frames: range
                .map(|i| {
                    let f = i as f64;
                    MotionFrame {
                        dt: 1.0 / 64.0 + (i % 4) as f64 / 1024.0,
                        time_sec: f / 64.0,
                        root: RootPose {
                            world_pos: Vec3::new(f * 0.25, 1.5, f * -0.5),
                            facing_yaw: 3.0 * (f * 0.05).sin(),
                            cb1_valid: true,
                        },
                        root_repaired: false,
                        palette: (0..bone_count)
                            .map(|b| Mat4::translation(Vec3::new(f, b as f64, 0.5)))
                            .collect(),
                        is_party: i % 2 == 1,
                    }
                })
                .collect(),
        }
    }

    fn slot_offset(slot: usize) -> usize {
        APMR_GLOBAL_HDR_BYTES + slot * APMR_FRAME_STRIDE
    }

    fn procedural(preset: ProceduralMotion, duration_sec: f64, rig: &RigSpec) -> Vec<MotionFrame> {
        let spec = MotionSpec::Procedural {
            preset,
            fps: 60.0,
            duration_sec,
            lock_xz: false,
        };
        build_motion_frames(&spec, rig).unwrap()
    }

    #[test]
    fn apmr_wraparound_roundtrip() {
        let src = clip(150..450, 3);
        let bytes = src.to_ring_bytes(300, 450).unwrap();
        // TOTAL_REQ_B in the recorder shader.
        assert_eq!(bytes.len(), 4_934_464);
        let header: Vec<u32> = (0..9).map(|i| u32_at(&bytes, i * 4)).collect();
        assert_eq!(header, [0x524D_5041, 1, 300, 3, 256, 16448, 150, 450, 2]);
        // Slot 0 was overwritten by frame 300; slot 150 holds the oldest frame.
        assert_eq!(u32_at(&bytes, slot_offset(0)), 300);
        assert_eq!(u32_at(&bytes, slot_offset(150)), 150);
        // Unused bones are written as identity.
        let unused = slot_offset(0) + APMR_FRAME_HDR_BYTES + 3 * 64;
        assert_eq!(
            Mat4::from_bytes_le(&bytes[unused..unused + 64]).unwrap(),
            [Mat4::identity()]
        );

        let back = RecordedClip::from_bytes(&bytes).unwrap();
        assert_eq!(
            (back.part_id, back.bone_count, back.capacity, back.total_written),
            (2, 3, 300, 450)
        );
        assert_eq!(back.frames.len(), 300);
        for (a, b) in src.frames.iter().zip(&back.frames) {
            assert_eq!((a.dt, a.time_sec), (b.dt, b.time_sec));
            assert_eq!(a.root.world_pos, b.root.world_pos);
            assert!((a.root.facing_yaw - b.root.facing_yaw).abs() < 1e-6);
            assert_eq!(a.palette, b.palette);
            assert_eq!(a.is_party, b.is_party);
            assert!(b.root.cb1_valid);
        }

        // A clip holding the whole session writes the same ring.
        assert_eq!(clip(0..450, 3).to_ring_bytes(300, 450).unwrap(), bytes);
    }

    #[test]
    fn apmr_partial_ring_and_validation() {
        let src = clip(0..3, 2);
        let bytes = src.to_ring_bytes(8, 3).unwrap();
        let back = RecordedClip::from_bytes(&bytes).unwrap();
        assert_eq!(back.frames.len(), 3);
        assert_eq!(back.frames[2].palette, src.frames[2].palette);
        assert!(src.to_ring_bytes(8, 4).is_err());
        assert!(src.to_ring_bytes(0, 0).is_err());

        assert!(RecordedClip::from_bytes(&bytes[..40]).is_err());
        assert!(RecordedClip::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        // magic, version, capacity, bone_count, max_bones, frame_stride, write_head
        for off in (0..28).step_by(4) {
            let mut bad = bytes.clone();
            put_words(&mut bad, off, &[9999]);
            assert!(RecordedClip::from_bytes(&bad).is_err(), "offset {off}");
        }
    }

    #[test]
    fn apmr_sanitizes_bad_frames() {
        let nan = f32::NAN.to_bits();
        let mut bytes = clip(0..4, 1).to_ring_bytes(4, 4).unwrap();
        // Frame 0: no cb1. Frame 2: NaN dt, NaN position, zero facing, NaN matrix.
        put_words(&mut bytes, slot_offset(0) + 12, &[0]);
        put_words(&mut bytes, slot_offset(2) + 4, &[nan]);
        put_words(&mut bytes, slot_offset(2) + 16, &[nan]);
        put_words(&mut bytes, slot_offset(2) + 32, &[0, 0]);
        put_words(&mut bytes, slot_offset(2) + 64, &[nan]);
        let f = RecordedClip::from_bytes(&bytes).unwrap().frames;
        assert!(!f[0].root.cb1_valid);
        assert_eq!(f[0].root.world_pos, f[1].root.world_pos);
        assert_eq!(f[0].root.facing_yaw, f[1].root.facing_yaw);
        assert_eq!(f[2].dt, FALLBACK_DT);
        assert_eq!(f[2].root, f[1].root);
        assert_eq!(f[2].palette, [Mat4::identity()]);
        assert_eq!(f[3].root.world_pos, Vec3::new(0.75, 1.5, -1.5));
    }

    #[test]
    fn apmr_multi_model_filtered_extracts_longest_run() {
        // Frames 5..14 in a ring of 9, so the wanted run (frames 7..11) wraps around.
        let src = clip(5..14, 104);
        let mut bytes = src.to_ring_bytes(9, 14).unwrap();
        let models = [
            (99, 69),
            (99, 69),
            (1, 100),
            (1, 100),
            (1, 100),
            (1, 100),
            (99, 104),
            (1, 100),
            (1, 100),
        ];
        for (i, (part, bones)) in models.into_iter().enumerate() {
            let base = slot_offset((5 + i) % 9);
            put_words(&mut bytes, base + 28, &[bones]);
            put_words(&mut bytes, base + 48, &[part]);
        }

        for (part, bones) in [(Some(1), Some(100)), (Some(1), None), (None, Some(100))] {
            let run = RecordedClip::from_bytes_filtered(&bytes, part, bones).unwrap();
            assert_eq!((run.part_id, run.bone_count), (1, 100));
            assert_eq!(run.frames.len(), 4);
            for (a, b) in src.frames[2..6].iter().zip(&run.frames) {
                assert_eq!(a.time_sec, b.time_sec);
                assert_eq!(a.root.world_pos, b.root.world_pos);
                assert_eq!(a.palette[..100], b.palette[..]);
            }
        }
        // Part 99 has two runs with different bone counts; the longer one wins.
        let run = RecordedClip::from_bytes_filtered(&bytes, Some(99), None).unwrap();
        assert_eq!((run.bone_count, run.frames.len()), (69, 2));

        // Without a filter a mixed ring stays an error.
        assert!(RecordedClip::from_bytes(&bytes).is_err());
        assert!(RecordedClip::from_bytes_filtered(&bytes, None, None).is_err());
        let err = RecordedClip::from_bytes_filtered(&bytes, Some(1), Some(69)).unwrap_err();
        assert!(err.to_string().contains("{(1, 100), (99, 69), (99, 104)}"), "{err}");
    }

    #[test]
    fn root_lerp_takes_short_way() {
        let at = |deg: f64| RootPose {
            world_pos: Vec3::new(deg, 0.0, 0.0),
            facing_yaw: deg.to_radians(),
            cb1_valid: true,
        };
        let mid = at(170.0).lerp(&at(-170.0), 0.5);
        let [fx, fz] = mid.facing_xz();
        assert!(fx.abs() < 1e-6 && (fz + 1.0).abs() < 1e-6);
        assert_eq!(mid.world_pos, Vec3::zero());
        assert_mat(
            &at(170.0).lerp(&at(-170.0), 1.0).to_mat4(),
            &at(-170.0).to_mat4(),
            1e-12,
        );
    }

    #[test]
    fn procedural_palettes_are_orthonormal() {
        for name in ["example_humanoid"] {
            let rig = RigSpec::from_preset(name).unwrap();
            for preset in [
                ProceduralMotion::Idle,
                ProceduralMotion::Jump,
                ProceduralMotion::Walk,
                ProceduralMotion::Turn360,
                ProceduralMotion::JumpWalkTurn,
            ] {
                let frames = procedural(preset, 6.0, &rig);
                assert_eq!(frames.len(), 360);
                for f in &frames {
                    assert_eq!(f.palette.len(), rig.canonical_bone_count);
                    assert!(f.root.world_pos.is_finite() && f.root.facing_yaw.is_finite());
                    assert_eq!(f.is_party, rig.is_party);
                    f.palette.iter().for_each(assert_orthonormal);
                }
                // Every preset starts from the rest pose.
                assert_eq!(frames[0].root.world_pos, Vec3::zero());
                for m in &frames[0].palette {
                    assert_mat(m, &Mat4::identity(), 1e-9);
                }
            }
        }
    }

    #[test]
    fn procedural_root_paths() {
        let rig = RigSpec::example_humanoid();
        let peak = |frames: &[MotionFrame]| {
            frames
                .iter()
                .map(|f| f.root.world_pos.0[1])
                .fold(0.0, f64::max)
        };

        let jump = procedural(ProceduralMotion::Jump, 4.0, &rig);
        assert!((peak(&jump) - JUMP_HEIGHT).abs() < 0.002);
        assert_eq!(jump.last().unwrap().root.world_pos, Vec3::zero());
        let lowest = jump
            .iter()
            .map(|f| f.palette[1].transform_point(Vec3::new(0.0, 0.98, 0.0)).0[1] - 0.98)
            .fold(0.0, f64::min);
        assert!((lowest + CROUCH_DEPTH).abs() < 0.01, "crouch {lowest}");

        let walk = procedural(ProceduralMotion::Walk, 4.0, &rig);
        for w in walk.windows(2) {
            assert!(w[1].root.world_pos.0[2] >= w[0].root.world_pos.0[2]);
        }
        let expected = WALK_SPEED * (239.0 / 60.0 - 0.5 * WALK_RAMP_SEC);
        assert!((walk.last().unwrap().root.world_pos.0[2] - expected).abs() < 1e-9);

        let turn = procedural(ProceduralMotion::Turn360, 4.0, &rig);
        assert!((turn.last().unwrap().root.facing_yaw - TAU).abs() < 1e-3);
        assert!((turn[120].root.facing_yaw - PI).abs() < 1e-9);

        let combo = procedural(ProceduralMotion::JumpWalkTurn, 6.0, &rig);
        let end = combo.last().unwrap().root;
        assert!((peak(&combo) - JUMP_HEIGHT).abs() < 0.002);
        assert!((end.facing_yaw - TAU).abs() < 1e-9);
        let expected = WALK_SPEED * (COMBO_WALK_SEC - WALK_RAMP_SEC);
        assert_vec(end.world_pos, Vec3::new(0.0, 0.0, expected), 1e-9);
    }

    #[test]
    fn key_pose_slerp_stays_rigid_and_connected() {
        let mut rig = RigSpec::example_humanoid();
        rig.followers.push(crate::rig::FollowerRangeSpec {
            first_bone: 35,
            last_bone: 36,
            leader_bone: 12,
        });
        let json = r#"{ "type": "key_pose", "fps": 2, "frames": [
            { "time_sec": 0, "root_pos": [0, 0, 0], "facing_yaw_deg": 0 },
            { "time_sec": 1, "root_pos": [2, 0, 4], "facing_yaw_deg": 90, "bone_rotations_deg": [
                { "bone": 1, "axis": [0, 1, 0], "angle_deg": 120 },
                { "bone": 4, "axis": [1, 0.3, 0], "angle_deg": 90 }
            ] }
        ] }"#;
        let spec: MotionSpec = serde_json::from_str(json).unwrap();
        let frames = build_motion_frames(&spec, &rig).unwrap();
        assert_eq!(frames.len(), 3);
        let mid = &frames[1];
        mid.palette.iter().for_each(assert_orthonormal);
        assert_vec(mid.root.world_pos, Vec3::new(1.0, 0.0, 2.0), 1e-12);
        assert!((mid.root.facing_yaw - PI / 4.0).abs() < 1e-12);

        let angle = |m: &Mat4| Quat::from_mat4_upper3x3(m).angle_rad();
        assert!((angle(&mid.palette[1]) - PI / 3.0).abs() < 1e-9);
        let chest_rel = mid.palette[4].mul(&mid.palette[3].rigid_inverse());
        assert!((angle(&chest_rel) - PI / 4.0).abs() < 1e-9);
        // The chest stays attached to the spine, the spring bone to the chest.
        for (bone, parent) in [(4, 3), (31, 4)] {
            let pivot = Vec3(rig.joint_map()[&bone].rest_pivot);
            assert_vec(
                mid.palette[bone].transform_point(pivot),
                mid.palette[parent].transform_point(pivot),
                1e-9,
            );
        }
        // Declarative follower bone 35 rides Hand_L (12); unmapped bone 38 rides Pelvis (1).
        assert_mat(&mid.palette[35], &mid.palette[12], 1e-9);
        assert_mat(&mid.palette[38], &mid.palette[1], 1e-9);
    }

    #[test]
    fn key_pose_rejects_bad_keys() {
        let rig = RigSpec::example_humanoid();
        let key = |time_sec: f64, bone: usize| KeyPoseFrame {
            time_sec,
            root_pos: [0.0; 3],
            facing_yaw_deg: 0.0,
            palette_path: None,
            bone_rotations_deg: vec![BoneRotEntry {
                bone,
                axis: [1.0, 0.0, 0.0],
                angle_deg: 10.0,
                pivot: None,
            }],
        };
        assert_eq!(key_pose_frames(&[key(0.0, 1)], 60.0, &rig).unwrap().len(), 1);
        assert!(key_pose_frames(&[], 60.0, &rig).is_err());
        assert!(key_pose_frames(&[key(0.0, 1)], 0.0, &rig).is_err());
        assert!(key_pose_frames(&[key(1.0, 1), key(1.0, 1)], 60.0, &rig).is_err());
        // Out of range, and no joint entry to take the pivot from.
        assert!(key_pose_frames(&[key(0.0, 40)], 60.0, &rig).is_err());
        assert!(key_pose_frames(&[key(0.0, 38)], 60.0, &rig).is_err());
    }

    #[test]
    fn spec_json_defaults() {
        let spec: MotionSpec =
            serde_json::from_str(r#"{ "type": "procedural", "preset": "turn360" }"#).unwrap();
        let MotionSpec::Procedural {
            preset,
            fps,
            duration_sec,
            lock_xz,
        } = spec
        else {
            panic!("wrong variant: {spec:?}");
        };
        assert_eq!(preset, ProceduralMotion::Turn360);
        assert_eq!((fps, duration_sec, lock_xz), (60.0, 4.0, false));
        assert_eq!(
            serde_json::to_string(&ProceduralMotion::JumpWalkTurn).unwrap(),
            "\"jump_walk_turn\""
        );
        assert_eq!(
            serde_json::to_string(&ProceduralMotion::RootFlip90).unwrap(),
            "\"root_flip_90\""
        );
        let rf: ProceduralMotion = serde_json::from_str("\"root_flip_90\"").unwrap();
        assert_eq!(rf, ProceduralMotion::RootFlip90);
    }

    #[test]
    fn gltf_spec_json_defaults() {
        let spec: MotionSpec = serde_json::from_str(
            r#"{ "type": "gltf_clip", "gltf_path": "a.gltf", "clip_name": "Idle_Loop" }"#,
        )
        .unwrap();
        let MotionSpec::GltfClip {
            fps,
            duration_sec,
            lock_xz,
            a_pose_deg,
            ..
        } = spec
        else {
            panic!("wrong variant: {spec:?}");
        };
        assert_eq!((fps, duration_sec, lock_xz), (60.0, None, true));
        assert_eq!(a_pose_deg, 35.0);

        // Integers must be accepted for the flattened float fields too.
        let json = r#"{ "type": "gltf_jump_sequence", "repeats": 3, "fps": 30 }"#;
        let spec: MotionSpec = serde_json::from_str(json).unwrap();
        let back: MotionSpec =
            serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        for spec in [spec, back] {
            let MotionSpec::GltfJumpSequence { config } = spec else {
                panic!("wrong variant: {spec:?}");
            };
            assert_eq!((config.repeats, config.fps), (3, 30.0));
            assert_eq!((config.peak_height_m, config.lock_xz), (0.26, true));
        }
    }

    #[test]
    fn recorded_loop_and_static_dump() {
        let mut rig = RigSpec::example_humanoid();
        rig.canonical_bone_count = 40;
        let mut src = clip(0..3, 40);
        for (i, f) in src.frames.iter_mut().enumerate() {
            f.root.world_pos = Vec3::new(0.0, 0.0, i as f64 * 0.5);
            f.root.facing_yaw = 0.0;
        }
        let tmp = |name: &str| {
            std::env::temp_dir().join(format!("apmi_motion_{}_{name}", std::process::id()))
        };
        let (ring, dump) = (tmp("ring.bin"), tmp("cs_t2.buf"));
        fs::write(&ring, src.to_ring_bytes(4, 3).unwrap()).unwrap();
        fs::write(&dump, Mat4::to_bytes_le(&src.frames[1].palette)).unwrap();
        let looped = build_motion_frames(
            &MotionSpec::Recorded {
                path: ring.display().to_string(),
                loop_clip: true,
                max_frames: Some(7),
                override_dt: Some(0.02),
                filter_part_id: None,
                filter_bone_count: None,
            },
            &rig,
        );
        let still = build_motion_frames(
            &MotionSpec::StaticDump {
                cs_t2_path: dump.display().to_string(),
                fps: 30.0,
                frames: 5,
            },
            &rig,
        );
        fs::remove_file(&ring).unwrap();
        fs::remove_file(&dump).unwrap();

        let looped = looped.unwrap();
        let z: Vec<f64> = looped.iter().map(|f| f.root.world_pos.0[2]).collect();
        assert_eq!(z, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
        assert_eq!(looped[4].palette, src.frames[1].palette);
        assert!((looped[6].time_sec - 0.12).abs() < 1e-12);
        assert!(looped.iter().all(|f| f.dt == 0.02));
        // No cumulative Y-staircasing when clip start/end Y differ.
        let mut y_src = clip(0..3, 100);
        y_src.frames[0].root.world_pos = Vec3::new(0.0, 0.0, 0.0);
        y_src.frames[1].root.world_pos = Vec3::new(0.0, 0.2, 0.5);
        y_src.frames[2].root.world_pos = Vec3::new(0.0, 0.1, 1.0);
        let y_loop = recorded_frames(&y_src, true, Some(9), Some(0.02)).unwrap();
        assert!((y_loop[6].root.world_pos.0[1] - 0.0).abs() < 1e-12);
        assert!((y_loop[8].root.world_pos.0[1] - 0.1).abs() < 1e-12);

        let still = still.unwrap();
        assert_eq!(still.len(), 5);
        assert!(still.iter().all(|f| f.palette == src.frames[1].palette));
    }

    #[test]
    fn v15_motion_fixes_apmr_cyclic_root_flip_lock_xz_and_followers() {
        // 1. APMR: cb1_valid == false must not pollute last_pos; INF facing is rejected; mixed part_id does not merge.
        let mut src = clip(0..4, 2);
        let mut bytes = src.to_ring_bytes(4, 4).unwrap();
        let inf = f32::INFINITY.to_bits();
        let nan = f32::NAN.to_bits();
        // Frame 0: cb1_valid == false with garbage pos (999, 999, 999).
        put_words(&mut bytes, slot_offset(0) + 12, &[0]);
        put_words(&mut bytes, slot_offset(0) + 16, &[999.0f32.to_bits(); 3]);
        // Frame 1: cb1_valid == true, NaN pos, +INF facing -> must NOT inherit 999 or accept INF.
        put_words(&mut bytes, slot_offset(1) + 16, &[nan; 3]);
        put_words(&mut bytes, slot_offset(1) + 32, &[inf, 0]);
        let frames = RecordedClip::from_bytes(&bytes).unwrap().frames;
        assert_eq!(frames[1].root.world_pos, Vec3::zero());
        assert_eq!(frames[1].root.facing_yaw, 0.0);

        // Mixed part_id with equal bone_count must not merge into one run.
        let mut mixed = clip(0..4, 10).to_ring_bytes(4, 4).unwrap();
        put_words(&mut mixed, slot_offset(0) + 48, &[1]);
        put_words(&mut mixed, slot_offset(1) + 48, &[1]);
        put_words(&mut mixed, slot_offset(2) + 48, &[2]);
        put_words(&mut mixed, slot_offset(3) + 48, &[2]);
        assert!(RecordedClip::from_bytes(&mixed).is_err());
        let filt = RecordedClip::from_bytes_filtered(&mixed, None, Some(10)).unwrap();
        assert_eq!(filt.frames.len(), 2);

        // 2. parent_first_order terminates on cyclic parents.
        let cyc = parent_first_order(&[Some(1), Some(0), None]);
        assert_eq!(cyc.len(), 3);

        // 3. ProceduralMotion::RootFlip90 hits 90 deg and 180 deg inversions cleanly.
        let rig = RigSpec::example_humanoid();
        let flip = procedural(ProceduralMotion::RootFlip90, 2.0, &rig);
        assert_eq!(flip.len(), 120);
        for f in &flip {
            f.palette.iter().for_each(assert_orthonormal);
        }
        let up = Vec3::new(0.0, 1.0, 0.0);
        let at90 = flip[42].palette[1].transform_dir(up); // u = 0.35 -> 90 deg pitch -> up maps to +Z
        assert!(at90.0[2] > 0.99, "90-deg flip expected +Z, got {at90:?}");
        let at180 = flip[84].palette[1].transform_dir(up); // u = 0.70 -> 180 deg pitch -> up maps to -Y
        assert!(at180.0[1] < -0.99, "180-deg flip expected -Y, got {at180:?}");

        // 4. MotionSpec::Procedural lock_xz keeps XZ locomotion locked at origin.
        let walk_locked = build_motion_frames(
            &MotionSpec::Procedural {
                preset: ProceduralMotion::Walk,
                fps: 60.0,
                duration_sec: 2.0,
                lock_xz: true,
            },
            &rig,
        )
        .unwrap();
        for f in &walk_locked {
            assert_eq!(f.root.world_pos.0[0], 0.0);
            assert_eq!(f.root.world_pos.0[2], 0.0);
        }

        // 5. DynamicJumper JumpLeg::solve handles degenerate p == 0 without NaN.
        let deg_leg = JumpLeg {
            bones: [None; 4],
            hip: Vec3::new(0.0, 1.0, 0.0),
            knee: Vec3::new(0.1, 1.0, 0.0),
            ankle: Vec3::new(0.2, 1.0, 0.0),
            ball: Vec3::new(0.2, 0.95, 0.1),
        };
        let (q_th, q_sh) = deg_leg.solve(deg_leg.hip, deg_leg.ankle, 0.0);
        assert!(q_th.w.is_finite() && q_sh.w.is_finite());
        let _ = &mut src;
    }

    #[test]
    fn hold_invalid_roots_tracks_repaired_vs_all_invalid_for_rendering() {
        // 1. Frame 0 invalid + mid-clip dropout: raw cb1_valid stays false for physics diagnostics
        //    while render_root() stays valid & held so rendering neither freezes nor snaps back.
        let mut bytes = clip(0..4, 1).to_ring_bytes(4, 4).unwrap();
        put_words(&mut bytes, slot_offset(0) + 12, &[0]); // frame 0 invalid
        put_words(&mut bytes, slot_offset(2) + 12, &[0]); // frame 2 mid-clip dropout
        let frames = RecordedClip::from_bytes(&bytes).unwrap().frames;
        assert!(!frames[0].root.cb1_valid && frames[0].root_repaired);
        assert!(frames[1].root.cb1_valid && !frames[1].root_repaired);
        assert!(!frames[2].root.cb1_valid && frames[2].root_repaired);
        assert!(frames[3].root.cb1_valid && !frames[3].root_repaired);
        assert!(frames.iter().all(|f| f.render_root().cb1_valid));
        assert_eq!(frames[0].render_root().world_pos, frames[1].root.world_pos);
        assert_eq!(frames[2].render_root().world_pos, frames[1].root.world_pos);
        assert_ne!(frames[3].render_root().world_pos, frames[1].root.world_pos);

        // 2. All frames invalid (no valid CB1 ever seen): render_root() stays invalid!
        let mut all_bad = clip(0..3, 1).to_ring_bytes(3, 3).unwrap();
        for s in 0..3 {
            put_words(&mut all_bad, slot_offset(s) + 12, &[0]);
        }
        let bad_frames = RecordedClip::from_bytes(&all_bad).unwrap().frames;
        assert!(bad_frames.iter().all(|f| !f.root.cb1_valid && !f.root_repaired && !f.render_root().cb1_valid));
    }

    const RIG_PRESETS: [&str; 1] = ["example_humanoid"];

    /// Joint `name` of the rig: id and rest pivot.
    fn joint(rig: &RigSpec, name: &str) -> (usize, Vec3) {
        let id = find_joint(rig, &[name]).unwrap();
        (id, Vec3(rig.joint_map()[&id].rest_pivot))
    }

    /// Object-space position of a joint.
    fn joint_pos(rig: &RigSpec, palette: &[Mat4], name: &str) -> Vec3 {
        let (id, pivot) = joint(rig, name);
        palette[id].transform_point(pivot)
    }

    /// Angle of the segment `from -> to`, in degrees from straight down.
    fn from_down(rig: &RigSpec, palette: &[Mat4], from: &str, to: &str) -> f64 {
        let v = joint_pos(rig, palette, to).sub(joint_pos(rig, palette, from));
        (-v.0[1] / v.len()).acos().to_degrees()
    }

    fn dynamic_jump(rig: &RigSpec, fps: f64, duration_sec: f64) -> Vec<MotionFrame> {
        let spec = MotionSpec::Procedural {
            preset: ProceduralMotion::DynamicJump,
            fps,
            duration_sec,
            lock_xz: false,
        };
        build_motion_frames(&spec, rig).unwrap()
    }

    /// Largest difference between two frames over the root and every palette entry.
    fn frame_diff(a: &MotionFrame, b: &MotionFrame) -> f64 {
        let cells = |f: &MotionFrame| -> Vec<f64> {
            let palette = f.palette.iter().flat_map(|m| m.r).flatten();
            let root = f.root.world_pos.0.into_iter().chain([f.root.facing_yaw]);
            root.chain(palette).collect()
        };
        cells(a)
            .iter()
            .zip(cells(b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn dynamic_jump_json_roundtrip() {
        let name = serde_json::to_string(&ProceduralMotion::DynamicJump).unwrap();
        assert_eq!(name, "\"dynamic_jump\"");
        let back: ProceduralMotion = serde_json::from_str(&name).unwrap();
        assert_eq!(back, ProceduralMotion::DynamicJump);

        let spec: MotionSpec = serde_json::from_str(
            r#"{ "type": "procedural", "preset": "dynamic_jump", "duration_sec": 5.4 }"#,
        )
        .unwrap();
        let back: MotionSpec =
            serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
        for spec in [spec, back] {
            let MotionSpec::Procedural {
                preset,
                fps,
                duration_sec,
                lock_xz,
            } = spec
            else {
                panic!("wrong variant: {spec:?}");
            };
            assert_eq!(preset, ProceduralMotion::DynamicJump);
            assert_eq!((fps, duration_sec, lock_xz), (60.0, 5.4, false));
        }
    }

    #[test]
    fn dynamic_jump_root_height() {
        let rig = RigSpec::example_humanoid();
        // The short run is sped up and must still contain the whole jump.
        for (duration, peaks) in [(1.8, 1), (0.9, 1), (5.4, 3)] {
            let frames = dynamic_jump(&rig, 240.0, duration);
            let y: Vec<f64> = frames.iter().map(|f| f.root.world_pos.0[1]).collect();
            let peak = y.iter().copied().fold(0.0, f64::max);
            assert!((0.48..=0.52).contains(&peak), "peak {peak}");
            assert!(y.iter().all(|&y| y >= 0.0));
            let tops = y.windows(3).filter(|w| w[0] < w[1] && w[1] >= w[2]).count();
            assert_eq!(tops, peaks);
            for f in &frames {
                assert_eq!((f.root.world_pos.0[0], f.root.world_pos.0[2]), (0.0, 0.0));
                assert_eq!(f.root.facing_yaw, 0.0);
            }
        }
    }

    #[test]
    fn dynamic_jump_key_poses() {
        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let frames = dynamic_jump(&rig, 100.0, 1.8);
            let pitch = |frame: usize, bone: &str| {
                let up = Vec3::new(0.0, 1.0, 0.0);
                let up = frames[frame].palette[joint(&rig, bone).0].transform_dir(up);
                up.0[2].atan2(up.0[1]).to_degrees()
            };
            let arm = |frame: usize, side: &str| {
                let palette = &frames[frame].palette;
                let (upper, lower) = (format!("UpperArm_{side}"), format!("LowerArm_{side}"));
                let elevation = from_down(&rig, palette, &upper, &lower);
                let bend = palette[joint(&rig, &lower).0]
                    .mul(&palette[joint(&rig, &upper).0].rigid_inverse());
                (elevation, Quat::from_mat4_upper3x3(&bend).angle_rad().to_degrees())
            };
            let check = |what: &str, v: f64, range: std::ops::RangeInclusive<f64>| {
                assert!(range.contains(&v), "{name}: {what} is {v}, not in {range:?}");
            };

            check("crouch lean", pitch(30, "Chest"), 26.0..=30.0);
            check("launch lean", pitch(51, "Chest"), -7.0..=-5.0);
            check("apex lean", pitch(80, "Chest"), 10.0..=15.0);
            check("landing lean", pitch(131, "Chest"), 28.0..=32.0);
            for frame in [30, 51, 80, 131] {
                check("head pitch", pitch(frame, "Head"), -10.0..=10.0);
            }
            for side in ["L", "R"] {
                let (elevation, elbow) = arm(0, side);
                check("relaxed arm", elevation, 14.0..=18.0);
                check("relaxed elbow", elbow, 10.0..=14.0);
                // Hands behind the hips in the crouch, in front of them after landing.
                let hand = |frame: usize| {
                    let palette = &frames[frame].palette;
                    joint_pos(&rig, palette, &format!("Hand_{side}"))
                        .sub(joint_pos(&rig, palette, &format!("Thigh_{side}")))
                        .0[2]
                };
                assert!(hand(30) < -0.1 && hand(131) > 0.1);
                let peak = (0..180).map(|i| arm(i, side).0).fold(0.0, f64::max);
                check("arm peak", peak, 100.0..=112.0);
            }

            // Left leg tucked higher than the right one.
            let apex = &frames[80].palette;
            let flexion = |side: &str| {
                let (thigh, shin) = (format!("Thigh_{side}"), format!("Shin_{side}"));
                let bend = apex[joint(&rig, &shin).0]
                    .mul(&apex[joint(&rig, &thigh).0].rigid_inverse());
                (
                    from_down(&rig, apex, &thigh, &shin),
                    Quat::from_mat4_upper3x3(&bend).angle_rad().to_degrees(),
                )
            };
            let (left, right) = (flexion("L"), flexion("R"));
            assert!(left.0 > right.0 + 15.0, "{name}: {left:?} {right:?}");
            check("left knee", left.1, 95.0..=108.0);
            check("right knee", right.1, 62.0..=76.0);
            let knee = |side: &str| joint_pos(&rig, apex, &format!("Shin_{side}")).0[1];
            assert!(knee("L") > knee("R") + 0.08);
        }
    }

    #[test]
    fn dynamic_jump_loops_seamlessly() {
        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let frames = dynamic_jump(&rig, 60.0, 5.4);
            assert_eq!(frames.len(), 324);
            assert_eq!(frames[0].root.world_pos, Vec3::zero());
            for i in 0..108 {
                assert!(frame_diff(&frames[i], &frames[i + 108]) < 1e-6);
                assert!(frame_diff(&frames[i], &frames[i + 216]) < 1e-6);
            }

            // Motionless around the seam, on both sides of it.
            let fine = dynamic_jump(&rig, 1000.0, 3.6);
            let still = &fine[0];
            for (i, eps) in [(1799, 1e-5), (1800, 1e-6), (1801, 1e-5)] {
                assert!(frame_diff(&fine[i], still) < eps, "{name}: frame {i}");
            }
            for i in [1799, 1800] {
                let speed = frame_diff(&fine[i], &fine[i + 1]) * 1000.0;
                assert!(speed < 0.01, "{name}: speed {speed} at frame {i}");
            }
        }
    }

    #[test]
    fn dynamic_jump_vertical_velocity_is_continuous() {
        let rig = RigSpec::example_humanoid();
        let fps = 2000.0;
        let frames = dynamic_jump(&rig, fps, 1.8);
        let y: Vec<f64> = frames
            .iter()
            .map(|f| f.root.world_pos.0[1] + joint_pos(&rig, &f.palette, "Pelvis").0[1])
            .collect();
        // A velocity step would show up as an acceleration of the order of `fps`.
        for w in y.windows(3) {
            let accel = (w[2] - 2.0 * w[1] + w[0]) * fps * fps;
            assert!(accel.abs() < 80.0, "acceleration {accel}");
        }
    }

    #[test]
    fn dynamic_jump_palettes_stay_rigid() {
        let mut minimal = RigSpec::example_humanoid();
        minimal.name = "minimal".into();
        minimal.chains.clear();
        minimal.parts.clear();
        minimal.colliders.clear();
        minimal.followers.clear();
        let missing = [
            "shoulder",
            "arm",
            "hand",
            "foot",
            "toes",
            "chestspring",
            "hairback",
        ];
        minimal.joints.retain(|j| {
            let name = j.name.to_ascii_lowercase();
            !missing.iter().any(|m| name.contains(m))
        });
        let mut pelvis_only = minimal.clone();
        pelvis_only.joints.retain(|j| j.name == "Pelvis");
        (pelvis_only.chest_bone, pelvis_only.head_bone) = (None, None);
        // Pelvis, thigh and shin of one side.
        let mut one_leg = minimal.clone();
        one_leg
            .joints
            .retain(|j| ["Pelvis", "Thigh_L", "Shin_L"].contains(&j.name.as_str()));
        (one_leg.chest_bone, one_leg.head_bone) = (None, None);
        let mut no_pelvis = pelvis_only.clone();
        no_pelvis.joints[0].name = "Root".into();
        no_pelvis.pelvis_bone = None;

        let presets = RIG_PRESETS.map(|name| RigSpec::from_preset(name).unwrap());
        let rigs = presets
            .into_iter()
            .chain([minimal, pelvis_only, one_leg, no_pelvis]);
        for rig in rigs {
            for fps in [60.0, 120.0, 240.0] {
                for f in dynamic_jump(&rig, fps, 1.8) {
                    assert_eq!(f.palette.len(), rig.canonical_bone_count);
                    assert_eq!(f.is_party, rig.is_party);
                    assert!(f.root.world_pos.is_finite());
                    f.palette.iter().for_each(assert_orthonormal);
                    for j in &rig.joints {
                        let Some(p) = j.parent.filter(|_| j.name != "Pelvis") else {
                            continue;
                        };
                        let pivot = Vec3(j.rest_pivot);
                        let (own, carried) = (
                            f.palette[j.id].transform_point(pivot),
                            f.palette[p].transform_point(pivot),
                        );
                        assert_vec(own, carried, 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn dynamic_jump_followers_and_twist_bones() {
        let mut foll_rig = RigSpec::example_humanoid();
        foll_rig.followers.extend([
            crate::rig::FollowerRangeSpec {
                first_bone: 35,
                last_bone: 36,
                leader_bone: 12,
            },
            crate::rig::FollowerRangeSpec {
                first_bone: 37,
                last_bone: 37,
                leader_bone: 18,
            },
        ]);
        for f in dynamic_jump(&foll_rig, 60.0, 1.8) {
            for (bone, leader) in [(35, 12), (37, 18)] {
                assert_eq!(f.palette[bone], f.palette[leader]);
                assert_ne!(f.palette[bone], f.palette[1]);
            }
        }

        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let joints = rig.joint_map();
            for f in dynamic_jump(&rig, 60.0, 1.8) {
                for j in rig.joints.iter().filter(|j| j.name.contains("Twist")) {
                    let limb = joints[&j.parent.unwrap()];
                    let q = |b: usize| Quat::from_mat4_upper3x3(&f.palette[b]);
                    let axis = Vec3(limb.rest_tail.unwrap()).sub(Vec3(limb.rest_pivot));
                    let axis = axis.normalize_or(Vec3::zero());
                    // Same limb direction, half of the axial twist.
                    let swing_error = q(j.id).rotate_vec3(axis).sub(q(limb.id).rotate_vec3(axis));
                    assert!(swing_error.len() < 1e-9, "{name}: {}", j.name);
                    let twist = |b: usize| {
                        let r = q(limb.parent.unwrap()).conjugate().mul(q(b));
                        let along = Vec3::new(r.x, r.y, r.z).dot(axis);
                        2.0 * (along / r.w).atan()
                    };
                    let (own, full) = (twist(j.id), twist(limb.id));
                    assert!((own - 0.5 * full).abs() < 1e-6, "{name}: {}", j.name);
                    // No candy-wrap anywhere on the limbs.
                    assert!(full.abs().to_degrees() < 30.0, "{name}: {} {full}", j.name);
                }
            }
        }
    }

    #[test]
    fn dynamic_jump_keeps_feet_on_the_ground() {
        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            for f in dynamic_jump(&rig, 120.0, 1.8) {
                let t = f.time_sec;
                let flat = t <= 0.34 || t >= 1.18;
                for side in ["L", "R"] {
                    let (foot, ankle) = joint(&rig, &format!("Foot_{side}"));
                    let (toes, ball) = joint(&rig, &format!("Toes_{side}"));
                    // Sole under the heel, the ball and the toe tips.
                    let sole = [
                        (foot, Vec3::new(ankle.0[0], 0.0, ankle.0[2] - 0.04)),
                        (foot, Vec3::new(ball.0[0], 0.0, ball.0[2])),
                        (toes, Vec3::new(ball.0[0], 0.0, ball.0[2] + 0.05)),
                    ];
                    for (bone, rest) in sole {
                        let pos = f.palette[bone].transform_point(rest).add(f.root.world_pos);
                        assert!(pos.0[1] > -0.005, "{name}: {side} sole {pos:?} at {t}");
                        if flat {
                            assert_vec(pos, rest, 1e-6);
                        }
                    }
                    // The ball of the foot is the last to leave the ground.
                    if t <= DJ_TAKEOFF_AT || t >= DJ_TOUCHDOWN_AT {
                        assert_vec(f.palette[foot].transform_point(ball), ball, 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn dynamic_jump_shares_the_arm_swing_with_the_clavicle() {
        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let frames = dynamic_jump(&rig, 100.0, DYNAMIC_JUMP_SEC);
            // `n` relative to `parent`.
            let rel = |i: usize, parent: &str, n: &str| {
                let q = |n: &str| Quat::from_mat4_upper3x3(&frames[i].palette[joint(&rig, n).0]);
                q(parent).conjugate().mul(q(n))
            };
            for (s, sx) in SIDES {
                let [clavicle, arm, forearm] =
                    ["Shoulder", "UpperArm", "LowerArm"].map(|n| format!("{n}_{s}"));
                // Forward travel of the outer end of the clavicle: back in the crouch, forward
                // when the landing arms sweep past the thighs.
                let reach = |i| {
                    rel(i, "Chest", &clavicle)
                        .rotate_vec3(Vec3::new(sx, 0.0, 0.0))
                        .0[2]
                };
                assert!(reach(30) < -0.12, "{s}: {}", reach(30));
                assert!(reach(131) > 0.2, "{s}: {}", reach(131));
                for (i, max) in [(30, 37.0), (131, 45.0)] {
                    let swing = rel(i, &clavicle, &arm).angle_rad().to_degrees();
                    assert!(swing < max, "{s} frame {i}: {swing}");
                }

                let takeoff = from_down(&rig, &frames[50].palette, &arm, &forearm);
                assert!((107.0..=112.0).contains(&takeoff), "{s}: {takeoff}");
                for (i, range) in [(50, 20.0..=22.0), (80, 41.0..=47.0), (133, 34.0..=38.0)] {
                    let elbow = rel(i, &arm, &forearm).angle_rad().to_degrees();
                    assert!(range.contains(&elbow), "{s} frame {i}: {elbow}");
                }
            }
        }
    }

    #[test]
    fn dynamic_jump_knees_do_not_snap() {
        for name in RIG_PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let fps = 60.0;
            let frames = dynamic_jump(&rig, fps, DYNAMIC_JUMP_SEC);
            for (s, _) in SIDES {
                let [thigh, shin] = ["Thigh", "Shin"].map(|n| joint(&rig, &format!("{n}_{s}")).0);
                let knee = |f: &MotionFrame| {
                    let q = |b: usize| Quat::from_mat4_upper3x3(&f.palette[b]);
                    let bend = q(thigh).conjugate().mul(q(shin));
                    bend.angle_rad().to_degrees()
                };
                for pair in frames.windows(2) {
                    let speed = (knee(&pair[1]) - knee(&pair[0])) * fps;
                    let t = pair[1].time_sec;
                    assert!(speed.abs() < 1500.0, "{s} at {t:.3}: {speed}");
                }
            }
        }
    }
}
