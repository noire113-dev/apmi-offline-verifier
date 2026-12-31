#![allow(dead_code)]
//! Rig-agnostic semantic pose preset library and solver.
//!
//! Poses are described in anatomical terms (pelvis orientation, spine arch/twist, head aim,
//! gravity-relative arm swing/twist/elbow/wrist, gimbal-free leg flex/abduct/twist/knee/ankle,
//! and floor auto-grounding) so the same JSON catalog drives every character rig that follows
//! the 22-slot humanoid joint naming convention (`RigSpec`), including automatic 50% axial
//! swing-twist decomposition on `*_Twist*` helpers and follower propagation.

use crate::gltf_motion::{halve_axial_twist, limb_axis, DEFAULT_A_POSE_DEG};
use crate::motion::{rigid_between, MotionFrame, PaletteTopology, RootPose, MAX_FRAMES};
use crate::rig::RigSpec;
use crate::xmath::{Mat4, Quat, Vec3};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const BUILTIN_FLOOR_POSES_JSON: &str = include_str!("../assets/poses/floor_poses_25.json");

const X_AXIS: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const Y_AXIS: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const Z_AXIS: Vec3 = Vec3::new(0.0, 0.0, 1.0);
const DOWN_AXIS: Vec3 = Vec3::new(0.0, -1.0, 0.0);
const SIDES: [(&str, f64); 2] = [("L", -1.0), ("R", 1.0)];

fn default_true() -> bool {
    true
}
fn default_fov_f32() -> f32 {
    35.0
}
fn default_distance_f32() -> f32 {
    1.85
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseCatalog {
    #[serde(default = "default_version")]
    pub version: u32,
    pub poses: Vec<PoseDefinition>,
}

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseCameraHint {
    pub target_local: [f32; 3],
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub pitch_deg: f32,
    #[serde(default = "default_distance_f32")]
    pub distance: f32,
    #[serde(default = "default_fov_f32")]
    pub fov_deg: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PelvisPose {
    /// `[pitch, yaw, roll]` in degrees (Y * X * Z). Positive pitch leans forward/prone.
    #[serde(default)]
    pub rot_deg: [f64; 3],
    /// Optional manual object-space offset in meters added after auto-grounding.
    #[serde(default)]
    pub shift_m: [f64; 3],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpinePose {
    /// Total `[pitch, yaw, roll]` distributed across Spine1 (30%), Spine2 (35%), Chest (35%).
    /// Negative pitch arches back (chest up); positive pitch hunches forward.
    #[serde(default)]
    pub total_rot_deg: [f64; 3],
    /// Additive per-joint overrides `[pitch, yaw, roll]` in degrees.
    #[serde(default)]
    pub spine1_deg: [f64; 3],
    #[serde(default)]
    pub spine2_deg: [f64; 3],
    #[serde(default)]
    pub chest_deg: [f64; 3],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HeadPose {
    /// `[pitch, yaw, roll]` in degrees relative to Chest.
    #[serde(default)]
    pub neck_deg: [f64; 3],
    /// `[pitch, yaw, roll]` in degrees relative to Neck.
    #[serde(default)]
    pub head_deg: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmPose {
    /// Tangent outward angle (degrees) applied around `+Z` after `q_aim` to avoid the 180-deg
    /// overhead exponential-map cut locus. Positive swings the overhead arm outward.
    #[serde(default)]
    pub overhead_deg: f64,
    /// Sideways angle away from straight down (`-Y`) in chest frame (positive = outward).
    #[serde(default)]
    pub out_deg: f64,
    /// Forward/backward angle from straight down (`-Y`) in chest frame (positive = forward).
    #[serde(default)]
    pub forward_deg: f64,
    /// Axial humerus twist (positive = external rotation turning flexed forearm outward,
    /// negative = internal rotation folding forearm inward across torso/chin).
    #[serde(default)]
    pub twist_deg: f64,
    /// Elbow flexion in degrees (`0..=155`, positive bends forearm forward/inward).
    #[serde(default)]
    pub elbow_deg: f64,
    /// Forearm pronation/supination (positive = pronate / palm down when elbow bent 90 deg).
    #[serde(default)]
    pub forearm_twist_deg: f64,
    /// Wrist extension/dorsiflexion (positive = back of hand toward forearm, e.g. floor plant).
    #[serde(default)]
    pub wrist_extend_deg: f64,
    /// Wrist radial/ulnar deviation (positive = toward thumb, negative = toward pinky).
    #[serde(default)]
    pub wrist_side_deg: f64,
    /// Extra wrist roll around forearm axis in degrees.
    #[serde(default)]
    pub wrist_roll_deg: f64,
    /// Explicit clavicle lift offset (positive = shrug up).
    #[serde(default)]
    pub clavicle_lift_deg: f64,
    /// Explicit clavicle protraction offset (positive = reach forward).
    #[serde(default)]
    pub clavicle_forward_deg: f64,
    /// Share part of upper-arm elevation/forward reach into the clavicle automatically.
    #[serde(default = "default_true")]
    pub clavicle_auto: bool,
}

impl Default for ArmPose {
    fn default() -> Self {
        ArmPose {
            overhead_deg: 0.0,
            out_deg: 15.0,
            forward_deg: 0.0,
            twist_deg: 0.0,
            elbow_deg: 10.0,
            forearm_twist_deg: 0.0,
            wrist_extend_deg: 0.0,
            wrist_side_deg: 0.0,
            wrist_roll_deg: 0.0,
            clavicle_lift_deg: 0.0,
            clavicle_forward_deg: 0.0,
            clavicle_auto: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LegPose {
    /// Hip flexion in degrees (positive = swings thigh forward/up).
    #[serde(default)]
    pub hip_flex_deg: f64,
    /// Hip abduction in degrees (positive = spreads thigh outward).
    #[serde(default)]
    pub hip_abduct_deg: f64,
    /// Axial hip twist (positive = external turnout / cross-legged, negative = internal / W-sit).
    #[serde(default)]
    pub hip_twist_deg: f64,
    /// Knee flexion in degrees (positive = bends shin backward, `0..=155`).
    #[serde(default)]
    pub knee_deg: f64,
    /// Ankle pitch (positive = plantarflexion / point toes, negative = dorsiflexion / flex up).
    #[serde(default)]
    pub ankle_pitch_deg: f64,
    /// Ankle yaw (positive = toe-out).
    #[serde(default)]
    pub ankle_yaw_deg: f64,
    /// Ankle roll (positive = eversion / outward tilt).
    #[serde(default)]
    pub ankle_roll_deg: f64,
    /// Toe pitch (positive = curl down, negative = bend toes up against floor).
    #[serde(default)]
    pub toe_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundSpec {
    #[serde(default = "default_true")]
    pub auto_ground: bool,
    /// Extra vertical offset in meters applied after auto-grounding.
    #[serde(default)]
    pub y_offset_m: f64,
    /// Joint names considered for `Y = 0` floor contact. Empty = all core body joints.
    #[serde(default)]
    pub contacts: Vec<String>,
}

impl Default for GroundSpec {
    fn default() -> Self {
        GroundSpec {
            auto_ground: true,
            y_offset_m: 0.0,
            contacts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseDefinition {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub name: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub camera_hint: Option<PoseCameraHint>,
    #[serde(default)]
    pub pelvis: PelvisPose,
    #[serde(default)]
    pub spine: SpinePose,
    #[serde(default)]
    pub head: HeadPose,
    #[serde(default)]
    pub arm_l: ArmPose,
    #[serde(default)]
    pub arm_r: ArmPose,
    #[serde(default)]
    pub leg_l: LegPose,
    #[serde(default)]
    pub leg_r: LegPose,
    #[serde(default)]
    pub ground: GroundSpec,
}

fn check_arr3(label: &str, v: &[f64; 3]) -> Result<()> {
    ensure!(
        v.iter().all(|c| c.is_finite()),
        "{label} contains non-finite value {v:?}"
    );
    Ok(())
}

impl PoseDefinition {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.trim().is_empty(), "Pose id must not be empty");
        check_arr3("pelvis.rot_deg", &self.pelvis.rot_deg)?;
        check_arr3("pelvis.shift_m", &self.pelvis.shift_m)?;
        check_arr3("spine.total_rot_deg", &self.spine.total_rot_deg)?;
        check_arr3("spine.spine1_deg", &self.spine.spine1_deg)?;
        check_arr3("spine.spine2_deg", &self.spine.spine2_deg)?;
        check_arr3("spine.chest_deg", &self.spine.chest_deg)?;
        check_arr3("head.neck_deg", &self.head.neck_deg)?;
        check_arr3("head.head_deg", &self.head.head_deg)?;
        for (side, arm) in [("arm_l", &self.arm_l), ("arm_r", &self.arm_r)] {
            for (field, val) in [
                ("overhead_deg", arm.overhead_deg),
                ("out_deg", arm.out_deg),
                ("forward_deg", arm.forward_deg),
                ("twist_deg", arm.twist_deg),
                ("elbow_deg", arm.elbow_deg),
                ("forearm_twist_deg", arm.forearm_twist_deg),
                ("wrist_extend_deg", arm.wrist_extend_deg),
                ("wrist_side_deg", arm.wrist_side_deg),
                ("wrist_roll_deg", arm.wrist_roll_deg),
                ("clavicle_lift_deg", arm.clavicle_lift_deg),
                ("clavicle_forward_deg", arm.clavicle_forward_deg),
            ] {
                ensure!(val.is_finite(), "{side}.{field} is non-finite");
            }
        }
        for (side, leg) in [("leg_l", &self.leg_l), ("leg_r", &self.leg_r)] {
            for (field, val) in [
                ("hip_flex_deg", leg.hip_flex_deg),
                ("hip_abduct_deg", leg.hip_abduct_deg),
                ("hip_twist_deg", leg.hip_twist_deg),
                ("knee_deg", leg.knee_deg),
                ("ankle_pitch_deg", leg.ankle_pitch_deg),
                ("ankle_yaw_deg", leg.ankle_yaw_deg),
                ("ankle_roll_deg", leg.ankle_roll_deg),
                ("toe_deg", leg.toe_deg),
            ] {
                ensure!(val.is_finite(), "{side}.{field} is non-finite");
            }
        }
        ensure!(
            self.ground.y_offset_m.is_finite(),
            "ground.y_offset_m is non-finite"
        );
        if let Some(ref cam) = self.camera_hint {
            ensure!(
                cam.target_local.iter().all(|v| v.is_finite())
                    && cam.yaw_deg.is_finite()
                    && cam.pitch_deg.is_finite()
                    && cam.distance.is_finite()
                    && cam.distance > 1e-4
                    && cam.fov_deg.is_finite()
                    && cam.fov_deg > 1.0
                    && cam.fov_deg < 179.0,
                "Pose '{}' has invalid camera_hint",
                self.id
            );
        }
        Ok(())
    }
}

fn normalize_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
}

impl PoseCatalog {
    /// Built-in 25 floor/kneeling/seated/lying pose preset catalog embedded at compile time.
    pub fn builtin() -> Result<Self> {
        Self::from_str(BUILTIN_FLOOR_POSES_JSON)
            .context("parse built-in floor_poses_25.json")
    }

    /// Load an external pose catalog JSON (with optional UTF-8 BOM stripping).
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read pose catalog {}", path.display()))?;
        Self::from_str(&text)
            .with_context(|| format!("Failed to parse pose catalog {}", path.display()))
    }

    pub fn load_or_builtin(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(p) => Self::load_json(p),
            None => Self::builtin(),
        }
    }

    pub fn from_str(text: &str) -> Result<Self> {
        let cat: PoseCatalog = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
        ensure!(!cat.poses.is_empty(), "Pose catalog contains 0 poses");
        let mut ids = HashSet::new();
        for p in &cat.poses {
            p.validate()
                .with_context(|| format!("Invalid pose '{}'", p.id))?;
            let k = normalize_key(&p.id);
            ensure!(ids.insert(k), "Duplicate pose id '{}'", p.id);
        }
        Ok(cat)
    }

    /// Look up a pose by exact id (`pose_05` / `5` / `05`) first, then by display name or alias.
    pub fn find(&self, query: &str) -> Result<&PoseDefinition> {
        let q = normalize_key(query);
        let q_num = q.parse::<u32>().ok().map(|n| format!("pose_{n:02}"));
        // Pass 1: exact primary id match so an earlier pose's alias/name cannot shadow a later id.
        if let Some(p) = self.poses.iter().find(|p| {
            let pid = normalize_key(&p.id);
            pid == q || q_num.as_deref() == Some(pid.as_str())
        }) {
            return Ok(p);
        }
        // Pass 2: display name or alias match.
        if let Some(p) = self.poses.iter().find(|p| {
            normalize_key(&p.name) == q || p.aliases.iter().any(|a| normalize_key(a) == q)
        }) {
            return Ok(p);
        }
        let avail: Vec<&str> = self.poses.iter().map(|p| p.id.as_str()).collect();
        bail!(
            "Unknown pose preset '{}'. Available ({}): {}",
            query,
            avail.len(),
            avail.join(", ")
        );
    }
}

fn axis_deg(axis: Vec3, deg: f64) -> Quat {
    Quat::from_axis_angle(axis, deg.to_radians())
}

/// `[pitch, yaw, roll]` in degrees: roll applies first, yaw last (`Y * X * Z`).
fn euler_quat([pitch, yaw, roll]: [f64; 3]) -> Quat {
    axis_deg(Y_AXIS, yaw)
        .mul(axis_deg(X_AXIS, pitch))
        .mul(axis_deg(Z_AXIS, roll))
}

fn find_joint(rig: &RigSpec, names: &[&str]) -> Option<usize> {
    rig.joints
        .iter()
        .find(|j| names.iter().any(|n| j.name.eq_ignore_ascii_case(n)))
        .map(|j| j.id)
}

fn find_side_joint(rig: &RigSpec, bases: &[&str], side: &str) -> Option<usize> {
    bases
        .iter()
        .find_map(|b| find_joint(rig, &[&format!("{b}_{side}")]))
}

/// Maps documented humanoid joint aliases (`Hips`, `Forearm`, `Calf`, `Toe`, `UpperLeg`,
/// `LowerLeg`, etc.) onto a single canonical slot key for `auto_ground` contact matching.
fn canonical_contact_slot(name: &str) -> String {
    let norm = name
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' ', '.'], "_");
    let (base, side) = if let Some(b) = norm.strip_suffix("_l") {
        (b, "_l")
    } else if let Some(b) = norm.strip_suffix("_r") {
        (b, "_r")
    } else {
        (norm.as_str(), "")
    };
    let canon = match base {
        "pelvis" | "hips" | "hip" => "pelvis",
        "spine" | "spine1" => "spine1",
        "spine2" => "spine2",
        "chest" => "chest",
        "neck" => "neck",
        "head" => "head",
        "shoulder" | "clavicle" => "shoulder",
        "upperarm" | "upper_arm" => "upperarm",
        "lowerarm" | "lower_arm" | "forearm" => "lowerarm",
        "hand" => "hand",
        "thigh" | "upperleg" | "upper_leg" => "thigh",
        "shin" | "calf" | "knee" | "lowerleg" | "lower_leg" => "shin",
        "foot" => "foot",
        "toes" | "toe" => "toes",
        other => other,
    };
    format!("{canon}{side}")
}

/// Default flesh/sole surface clearance radius (meters) below a joint pivot when resting on Y=0.
fn joint_floor_radius(name: &str) -> f64 {
    let lo = name.to_ascii_lowercase();
    if lo.contains("pelvis") || lo.contains("hip") {
        0.115
    } else if lo.contains("chest") {
        0.105
    } else if lo.contains("spine") {
        0.100
    } else if lo.contains("head") {
        0.110
    } else if lo.contains("neck") {
        0.065
    } else if lo.contains("shoulder") {
        0.055
    } else if lo.contains("upperarm") || lo.contains("upper_arm") {
        0.050
    } else if lo.contains("lowerarm") || lo.contains("lower_arm") || lo.contains("forearm") {
        0.040
    } else if lo.contains("hand") {
        0.025
    } else if lo.contains("thigh") || lo.contains("upperleg") {
        0.085
    } else if lo.contains("shin") || lo.contains("calf") || lo.contains("knee") || lo.contains("lowerleg") {
        0.055
    } else if lo.contains("foot") {
        0.045
    } else if lo.contains("toe") {
        0.025
    } else {
        0.040
    }
}

struct ArmRestFrame {
    /// `[Shoulder, UpperArm, LowerArm, Hand]`
    bones: [Option<usize>; 4],
    /// Minimal rotation taking the rig's rest upper-arm direction straight down (`-Y`).
    rest_to_down: Quat,
    /// Rotation taking the rig's rest forearm direction straight down (`-Y`), straightening
    /// any bind-pose elbow bend with minimal holonomy twist relative to `rest_to_down`.
    forearm_to_down: Quat,
}

struct LegBones {
    /// `[Thigh, Shin, Foot, Toes]`
    bones: [Option<usize>; 4],
    /// Minimal rotation taking the rig's rest thigh direction straight down (`-Y`).
    thigh_to_down: Quat,
    /// Rotation taking the rig's rest shin direction straight down (`-Y`), straightening
    /// any bind-pose knee bend relative to `thigh_to_down`.
    shin_to_down: Quat,
}

/// Resolve `(proximal_parent, distal_child)` for a half-angle corrective helper bone, supporting
/// both proximal-parented helpers (e.g. `Knee_L_Corrective` parented to `Thigh_L` with child
/// `Shin_L`, per `AGENTS.md`) and distal-parented helpers (e.g. `Corrective_*` parented to `Shin_L`
/// at `Shin_L.rest_pivot` with grandparent `Thigh_L`).
fn resolve_half_corrective_pair(
    rig: &RigSpec,
    topo: &PaletteTopology,
    joints: &HashMap<usize, &crate::rig::JointSpec>,
    springs: &HashSet<usize>,
    helper: &crate::rig::JointSpec,
) -> Option<(usize, usize)> {
    let p = helper.parent?;
    let lo = helper.name.to_ascii_lowercase();

    let core_children: Vec<usize> = rig
        .joints
        .iter()
        .filter(|c| {
            c.parent == Some(p)
                && c.id != helper.id
                && !springs.contains(&c.id)
                && {
                    let cl = c.name.to_ascii_lowercase();
                    !cl.contains("twist") && !cl.contains("corrective") && !cl.contains("half")
                }
        })
        .map(|c| c.id)
        .collect();

    // 1. Explicit distal joint keyword match (e.g. `Knee_L_Corrective` parented to `Thigh_L`).
    let want_base = if lo.contains("knee") || lo.contains("patella") || lo.contains("popliteal") {
        Some("shin")
    } else if lo.contains("elbow") {
        Some("lowerarm")
    } else if lo.contains("ankle") {
        Some("foot")
    } else if lo.contains("wrist") {
        Some("hand")
    } else if lo.contains("hip") {
        Some("thigh")
    } else if lo.contains("shoulder") {
        Some("upperarm")
    } else {
        None
    };
    if let Some(base) = want_base {
        let side_hint = if lo.contains("_l") || lo.contains("left") {
            Some("_l")
        } else if lo.contains("_r") || lo.contains("right") {
            Some("_r")
        } else {
            None
        };
        let matched = core_children.iter().copied().find(|&cid| {
            let slot = canonical_contact_slot(&joints[&cid].name);
            let side_ok = side_hint.map_or(true, |s| slot.ends_with(s));
            side_ok && slot.trim_end_matches("_l").trim_end_matches("_r") == base
        });
        if let Some(child) = matched {
            return Some((p, child));
        }
    }

    // 2. Geometric pivot proximity: if the helper sits strictly closer to a core child's hinge
    //    pivot than to its own parent's pivot, treat it as proximal-parented `(p, child)`.
    if let Some(parent_j) = joints.get(&p) {
        let hp = Vec3(helper.rest_pivot);
        let dist_p = hp.sub(Vec3(parent_j.rest_pivot)).len();
        if let Some((closest_c, dist_c)) = core_children
            .iter()
            .copied()
            .filter_map(|cid| {
                joints
                    .get(&cid)
                    .map(|cj| (cid, hp.sub(Vec3(cj.rest_pivot)).len()))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
        {
            if dist_c + 1e-4 < dist_p {
                return Some((p, closest_c));
            }
        }
    }

    // 3. Distal-parented fallback: `(grandparent, p)` about `pivots[p]`.
    if let Some(gp) = topo.parents[p] {
        return Some((gp, p));
    }

    // 4. Root-parented single-child fallback when no grandparent exists.
    if core_children.len() == 1 {
        return Some((p, core_children[0]));
    }
    None
}

/// Evaluates semantic [`PoseDefinition`]s into rig-specific bone palettes.
pub struct PoseSolver {
    topo: PaletteTopology,
    pelvis: Option<usize>,
    spine1: Option<usize>,
    spine2: Option<usize>,
    chest: Option<usize>,
    neck: Option<usize>,
    head: Option<usize>,
    arms: [ArmRestFrame; 2],
    legs: [LegBones; 2],
    twist_axis: Vec<Option<Vec3>>,
    half_correctives: Vec<(usize, usize, usize)>,
    core_joints: Vec<(usize, String)>,
}

impl PoseSolver {
    /// `rig` must already be validated.
    pub fn new(rig: &RigSpec) -> Self {
        let topo = PaletteTopology::with_followers(rig);
        let joints = rig.joint_map();
        let listed = |id: &usize| joints.contains_key(id);
        let pivot = |b: Option<usize>| b.and_then(|id| joints.get(&id)).map(|j| Vec3(j.rest_pivot));
        let tail = |b: Option<usize>| {
            b.and_then(|id| joints.get(&id))
                .and_then(|j| j.rest_tail)
                .map(Vec3)
        };

        let pelvis = rig
            .pelvis_bone
            .filter(listed)
            .or_else(|| find_joint(rig, &["Pelvis", "Hips", "Hip"]));
        let spine1 = find_joint(rig, &["Spine1", "Spine"]);
        let spine2 = find_joint(rig, &["Spine2"]);
        let chest = rig
            .chest_bone
            .filter(listed)
            .or_else(|| find_joint(rig, &["Chest"]));
        let neck = find_joint(rig, &["Neck"]);
        let head = rig
            .head_bone
            .filter(listed)
            .or_else(|| find_joint(rig, &["Head"]));

        let arms = SIDES.map(|(side, sx)| {
            let bones = [
                find_side_joint(rig, &["Shoulder"], side),
                find_side_joint(rig, &["UpperArm"], side),
                find_side_joint(rig, &["LowerArm", "Forearm"], side),
                find_side_joint(rig, &["Hand"], side),
            ];
            let (s, c) = DEFAULT_A_POSE_DEG.to_radians().sin_cos();
            let a_pose = Vec3::new(sx * c, -s, 0.0);
            let upper_dir = pivot(bones[1])
                .and_then(|from| Some(pivot(bones[2]).or(tail(bones[1]))?.sub(from)))
                .map_or(a_pose, |v| v.normalize_or(a_pose));
            let forearm_dir = pivot(bones[2])
                .and_then(|from| Some(pivot(bones[3]).or(tail(bones[2]))?.sub(from)))
                .map_or(upper_dir, |v| v.normalize_or(upper_dir));

            let rest_to_down = Quat::shortest_arc(upper_dir, DOWN_AXIS);
            let forearm_in_down = rest_to_down.rotate_vec3(forearm_dir);
            let elbow_straighten = Quat::shortest_arc(forearm_in_down, DOWN_AXIS);
            let forearm_to_down = elbow_straighten.mul(rest_to_down).normalize();
            ArmRestFrame {
                bones,
                rest_to_down,
                forearm_to_down,
            }
        });

        let legs = SIDES.map(|(side, _)| {
            let bones = [
                find_side_joint(rig, &["Thigh", "UpperLeg"], side),
                find_side_joint(rig, &["Shin", "Calf", "Knee", "LowerLeg"], side),
                find_side_joint(rig, &["Foot"], side),
                find_side_joint(rig, &["Toes", "Toe"], side),
            ];
            let thigh_dir = pivot(bones[0])
                .and_then(|from| Some(pivot(bones[1]).or(tail(bones[0]))?.sub(from)))
                .map_or(DOWN_AXIS, |v| v.normalize_or(DOWN_AXIS));
            let shin_dir = pivot(bones[1])
                .and_then(|from| Some(pivot(bones[2]).or(tail(bones[1]))?.sub(from)))
                .map_or(thigh_dir, |v| v.normalize_or(thigh_dir));
            let thigh_to_down = Quat::shortest_arc(thigh_dir, DOWN_AXIS);
            let shin_in_down = thigh_to_down.rotate_vec3(shin_dir);
            let knee_straighten = Quat::shortest_arc(shin_in_down, DOWN_AXIS);
            let shin_to_down = knee_straighten.mul(thigh_to_down).normalize();
            LegBones {
                bones,
                thigh_to_down,
                shin_to_down,
            }
        });

        let springs: HashSet<usize> = rig
            .chains
            .iter()
            .flat_map(|c| c.bones.iter().copied())
            .collect();

        let mut half_correctives = Vec::new();
        let mut seen_corr: HashSet<usize> = HashSet::new();
        for j in &rig.joints {
            let lo = j.name.to_ascii_lowercase();
            if (lo.contains("corrective") || lo.contains("half")) && !springs.contains(&j.id) {
                if let Some((parent, child)) =
                    resolve_half_corrective_pair(rig, &topo, &joints, &springs, j)
                {
                    if seen_corr.insert(j.id) {
                        half_correctives.push((j.id, parent, child));
                    }
                }
            }
        }

        let mut twist_axis = vec![None; rig.canonical_bone_count];
        let mut core_joints = Vec::new();
        for j in &rig.joints {
            let lo = j.name.to_ascii_lowercase();
            if springs.contains(&j.id) {
                continue;
            }
            if lo.contains("twist") {
                twist_axis[j.id] = j.parent.map(|limb| limb_axis(joints.get(&limb).copied()));
            } else if seen_corr.contains(&j.id)
                || lo.contains("corrective")
                || lo.contains("half")
            {
                // Half-angle corrective helpers must not pollute core floor-grounding joints.
                continue;
            } else {
                core_joints.push((j.id, j.name.clone()));
            }
        }

        PoseSolver {
            topo,
            pelvis,
            spine1,
            spine2,
            chest,
            neck,
            head,
            arms,
            legs,
            twist_axis,
            half_correctives,
            core_joints,
        }
    }

    /// Evaluate `pose` into an object-space bone palette (ground-aligned at `Y = 0` when enabled).
    pub fn solve_palette(&self, pose: &PoseDefinition) -> Vec<Mat4> {
        self.solve_fk(pose)
    }

    fn solve_fk(&self, pose: &PoseDefinition) -> Vec<Mat4> {
        let n = self.topo.order.len();
        let mut driven: Vec<Option<Quat>> = vec![None; n];
        let mut set = |bone: Option<usize>, q: Quat| {
            if let Some(b) = bone {
                driven[b] = Some(q);
            }
        };

        // 1. Pelvis
        let pelvis_q = euler_quat(pose.pelvis.rot_deg);
        set(self.pelvis, pelvis_q);

        // 2. Spine1 -> Spine2 -> Chest (preserve full total rotation even if intermediate joints are absent)
        let add3 = |a: [f64; 3], b: [f64; 3], w: f64| {
            [a[0] * w + b[0], a[1] * w + b[1], a[2] * w + b[2]]
        };
        let s1_step = euler_quat(add3(pose.spine.total_rot_deg, pose.spine.spine1_deg, 0.30));
        let s2_step = euler_quat(add3(pose.spine.total_rot_deg, pose.spine.spine2_deg, 0.35));
        let ch_step = euler_quat(add3(pose.spine.total_rot_deg, pose.spine.chest_deg, 0.35));

        let q_s1 = pelvis_q.mul(s1_step);
        let q_s2 = q_s1.mul(s2_step);
        let chest_q = q_s2.mul(ch_step);
        if self.chest.is_some() {
            set(self.spine1, q_s1);
            set(self.spine2, q_s2);
            set(self.chest, chest_q);
        } else if self.spine2.is_some() {
            // Preserve continuity with Neck/arms when Chest is absent by giving Spine2 100%.
            set(self.spine1, q_s1);
            set(self.spine2, chest_q);
        } else {
            set(self.spine1, chest_q);
        }

        // 3. Neck -> Head
        let neck_q = chest_q.mul(euler_quat(pose.head.neck_deg));
        set(self.neck, neck_q);
        let head_q = neck_q.mul(euler_quat(pose.head.head_deg));
        set(self.head, head_q);

        // 4. Arms (L, R)
        for ((arm_frame, arm_pose), (_, sx)) in self
            .arms
            .iter()
            .zip([&pose.arm_l, &pose.arm_r])
            .zip(SIDES)
        {
            let tilt = Vec3::new(sx * arm_pose.out_deg, 0.0, arm_pose.forward_deg);
            let elev_deg = tilt.len();
            let q_aim = if elev_deg > 1e-9 {
                let tilt_dir = tilt.mul_scalar(1.0 / elev_deg);
                let swing_axis = DOWN_AXIS.cross(tilt_dir);
                Quat::from_axis_angle(swing_axis, elev_deg.to_radians())
            } else {
                Quat::identity()
            };

            let (auto_lift, auto_fwd) = if arm_pose.clavicle_auto {
                let lift = ((elev_deg - 35.0).max(0.0) * 0.22).clamp(0.0, 26.0);
                let fwd = (arm_pose.forward_deg * 0.25).clamp(-14.0, 18.0);
                (lift, fwd)
            } else {
                (0.0, 0.0)
            };
            let clav_lift = (auto_lift + arm_pose.clavicle_lift_deg).clamp(-20.0, 35.0);
            let clav_fwd = (auto_fwd + arm_pose.clavicle_forward_deg).clamp(-22.0, 26.0);
            let clavicle_local =
                axis_deg(Y_AXIS, -sx * clav_fwd).mul(axis_deg(Z_AXIS, sx * clav_lift));
            let shoulder_q = chest_q.mul(clavicle_local);

            // Twist around straight-down humerus (-Y): positive = external rotation (outward),
            // negative = internal rotation (across chest/chin).
            let q_twist = axis_deg(DOWN_AXIS, -sx * arm_pose.twist_deg);
            let q_aim = if arm_pose.overhead_deg == 0.0 {
                q_aim
            } else {
                axis_deg(Z_AXIS, -sx * arm_pose.overhead_deg).mul(q_aim)
            };
            // Evaluate elbow/forearm/wrist in the canonical straight-down anatomical frame so
            // bind-pose elbow bend is straightened and wrist axes remain mutually orthogonal.
            let upper_frame = chest_q.mul(q_aim).mul(q_twist);
            let upper_q = upper_frame.mul(arm_frame.rest_to_down);

            let lower_frame = upper_frame
                .mul(axis_deg(Vec3::new(-1.0, 0.0, 0.0), arm_pose.elbow_deg))
                .mul(axis_deg(DOWN_AXIS, sx * arm_pose.forearm_twist_deg));
            let lower_q = lower_frame.mul(arm_frame.forearm_to_down);

            let hand_q = lower_frame
                .mul(axis_deg(Vec3::new(0.0, 0.0, sx), arm_pose.wrist_extend_deg))
                .mul(axis_deg(Vec3::new(-1.0, 0.0, 0.0), arm_pose.wrist_side_deg))
                .mul(axis_deg(DOWN_AXIS, sx * arm_pose.wrist_roll_deg))
                .mul(arm_frame.forearm_to_down);

            for (bone, q) in arm_frame
                .bones
                .into_iter()
                .zip([shoulder_q, upper_q, lower_q, hand_q])
            {
                set(bone, q);
            }
        }

        // 5. Legs (L, R) — gimbal-free order: axial twist -> abduct -> flex, with rest-pose
        //    direction compensation (`thigh_to_down` / `shin_to_down`).
        for ((leg_bones, leg_pose), (_, sx)) in self
            .legs
            .iter()
            .zip([&pose.leg_l, &pose.leg_r])
            .zip(SIDES)
        {
            let thigh_local = axis_deg(X_AXIS, -leg_pose.hip_flex_deg)
                .mul(axis_deg(Z_AXIS, sx * leg_pose.hip_abduct_deg))
                .mul(axis_deg(Y_AXIS, sx * leg_pose.hip_twist_deg));
            let thigh_frame = pelvis_q.mul(thigh_local);
            let thigh_q = thigh_frame.mul(leg_bones.thigh_to_down);
            let shin_frame = thigh_frame.mul(axis_deg(X_AXIS, leg_pose.knee_deg));
            let shin_q = shin_frame.mul(leg_bones.shin_to_down);
            let foot_frame = shin_frame
                .mul(axis_deg(X_AXIS, leg_pose.ankle_pitch_deg))
                .mul(axis_deg(Y_AXIS, sx * leg_pose.ankle_yaw_deg))
                .mul(axis_deg(Z_AXIS, sx * leg_pose.ankle_roll_deg));
            let foot_q = foot_frame.mul(leg_bones.shin_to_down);
            let toes_q = foot_frame
                .mul(axis_deg(X_AXIS, leg_pose.toe_deg))
                .mul(leg_bones.shin_to_down);

            for (bone, q) in leg_bones
                .bones
                .into_iter()
                .zip([thigh_q, shin_q, foot_q, toes_q])
            {
                set(bone, q);
            }
        }

        // 6. Forward kinematics in parent-first order (with 50% twist helpers + followers)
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
            let to = parent.map_or(pivot, |p| palette[p].transform_point(pivot));
            (rot[b], palette[b]) = (q, rigid_between(q, pivot, to));
        }

        // 6b. Half-angle joint corrective helpers (50% SLERP between parent and child about the joint pivot)
        for &(helper, parent, child) in &self.half_correctives {
            let pivot = self.topo.pivots[child];
            let to = palette[child].transform_point(pivot);
            let q_half = rot[parent].slerp(rot[child], 0.5);
            rot[helper] = q_half;
            palette[helper] = rigid_between(q_half, pivot, to);
        }

        // 7. Auto-grounding to Y=0 + manual pelvis shift
        let mut shift = Vec3(pose.pelvis.shift_m);
        if pose.ground.auto_ground {
            let contact_filter: HashSet<String> = pose
                .ground
                .contacts
                .iter()
                .map(|c| canonical_contact_slot(c))
                .collect();
            let mut min_surface_y = f64::INFINITY;
            for (id, name) in &self.core_joints {
                if contact_filter.is_empty() {
                    // Exclude unposed origin/Root joints when contacts is empty so an unposed
                    // Root at [0,0,0] cannot block floor grounding.
                    if driven[*id].is_none()
                        && (self.topo.parents[*id].is_none()
                            || (name.eq_ignore_ascii_case("root") && self.pelvis != Some(*id)))
                    {
                        continue;
                    }
                } else if !contact_filter.contains(&canonical_contact_slot(name)) {
                    continue;
                }
                let p = palette[*id].transform_point(self.topo.pivots[*id]);
                let surface_y = p.0[1] - joint_floor_radius(name);
                if surface_y < min_surface_y {
                    min_surface_y = surface_y;
                }
            }
            if min_surface_y.is_finite() {
                shift.0[1] += -min_surface_y + pose.ground.y_offset_m;
            }
        } else {
            shift.0[1] += pose.ground.y_offset_m;
        }

        if shift.len_sq() > 0.0 {
            let t = Mat4::translation(shift);
            for m in &mut palette {
                *m = m.mul(&t);
            }
        }
        palette
    }

    /// World/object-space positions of every core joint for diagnostics & tests.
    pub fn joint_positions(&self, palette: &[Mat4]) -> HashMap<String, Vec3> {
        self.core_joints
            .iter()
            .map(|(id, name)| (name.clone(), palette[*id].transform_point(self.topo.pivots[*id])))
            .collect()
    }
}

/// Build `MotionFrame` sequence for `MotionSpec::PosePreset`, optionally smoothly transitioning
/// from `"rest"` or another preset over `transition_sec`.
pub fn build_pose_preset_frames(
    rig: &RigSpec,
    preset: &str,
    poses_path: Option<&Path>,
    fps: f64,
    frames: usize,
    transition_from: Option<&str>,
    transition_sec: f64,
    facing_yaw_deg: f64,
) -> Result<Vec<MotionFrame>> {
    rig.validate()?;
    ensure!(fps.is_finite() && fps > 0.0, "fps must be finite and > 0");
    ensure!(
        (1..=MAX_FRAMES).contains(&frames),
        "Frame count {frames} out of range (1..={MAX_FRAMES})"
    );
    ensure!(
        transition_sec.is_finite() && transition_sec >= 0.0,
        "transition_sec must be finite and >= 0"
    );
    ensure!(
        facing_yaw_deg.is_finite(),
        "facing_yaw_deg must be finite"
    );

    let catalog = PoseCatalog::load_or_builtin(poses_path)?;
    let target_def = catalog.find(preset)?;
    let solver = PoseSolver::new(rig);
    let target_pal = solver.solve_palette(target_def);

    let from_pal: Option<Vec<Mat4>> = match transition_from.map(str::trim).filter(|s| !s.is_empty())
    {
        None => None,
        Some(src) if src.eq_ignore_ascii_case("rest") => {
            Some(vec![Mat4::identity(); rig.canonical_bone_count])
        }
        Some(src) => {
            let src_def = catalog.find(src)?;
            Some(solver.solve_palette(src_def))
        }
    };

    let root = RootPose {
        world_pos: Vec3::zero(),
        facing_yaw: facing_yaw_deg.to_radians(),
        cb1_valid: true,
    };
    let dt = 1.0 / fps;
    // A single-frame request has no transition to animate and must emit target_pal, not start.
    // Short multi-frame clips scale transition duration to span the clip so the last frame reaches target_pal.
    let eff_transition = if frames > 1 && transition_sec > 0.0 {
        transition_sec.min((frames - 1) as f64 / fps)
    } else {
        0.0
    };

    Ok((0..frames)
        .map(|i| {
            let time_sec = i as f64 / fps;
            let palette = match &from_pal {
                Some(start) if eff_transition > 0.0 && time_sec < eff_transition => {
                    let u = (time_sec / eff_transition).clamp(0.0, 1.0);
                    let s = u * u * (3.0 - 2.0 * u);
                    solver.topo.interpolate(start, &target_pal, s)
                }
                _ => target_pal.clone(),
            };
            MotionFrame {
                dt,
                time_sec,
                root,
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

    const RIG_PRESETS: [&str; 1] = ["example_humanoid"];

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

    #[test]
    fn builtin_catalog_has_25_valid_poses_and_lookup_works() {
        let cat = PoseCatalog::builtin().unwrap();
        assert_eq!(cat.poses.len(), 25);
        for i in 1..=25 {
            let id = format!("pose_{i:02}");
            assert_eq!(cat.find(&id).unwrap().id, id);
            assert_eq!(cat.find(&i.to_string()).unwrap().id, id);
            assert_eq!(cat.find(&format!("{i:02}")).unwrap().id, id);
        }
        assert!(cat.find("pose_99").is_err());
    }

    #[test]
    fn all_25_poses_stay_rigid_connected_and_grounded_across_all_rigs() {
        let cat = PoseCatalog::builtin().unwrap();
        for rig_name in RIG_PRESETS {
            let rig = RigSpec::from_preset(rig_name).unwrap();
            let solver = PoseSolver::new(&rig);
            let joints = rig.joint_map();
            for pose in &cat.poses {
                let pal = solver.solve_palette(pose);
                assert_eq!(pal.len(), rig.canonical_bone_count);
                pal.iter().for_each(assert_orthonormal);

                for j in &rig.joints {
                    let Some(p) = j.parent.filter(|_| j.name != "Pelvis") else {
                        continue;
                    };
                    let piv = Vec3(j.rest_pivot);
                    let err = pal[j.id]
                        .transform_point(piv)
                        .sub(pal[p].transform_point(piv))
                        .len();
                    assert!(err < 1e-9, "{rig_name} {} joint {}: err={err}", pose.id, j.name);
                }

                // Twist bones keep 100% swing and 50% axial twist.
                for j in rig.joints.iter().filter(|j| j.name.contains("Twist")) {
                    let limb = joints[&j.parent.unwrap()];
                    let q = |b: usize| Quat::from_mat4_upper3x3(&pal[b]);
                    let axis = Vec3(limb.rest_tail.unwrap())
                        .sub(Vec3(limb.rest_pivot))
                        .normalize_or(DOWN_AXIS);
                    let swing_err = q(j.id).rotate_vec3(axis).sub(q(limb.id).rotate_vec3(axis)).len();
                    assert!(swing_err < 1e-9, "{rig_name} {} twist {}", pose.id, j.name);
                }

                // Grounding check when auto_ground is enabled.
                if pose.ground.auto_ground {
                    let pos = solver.joint_positions(&pal);
                    let filter: HashSet<String> = pose
                        .ground
                        .contacts
                        .iter()
                        .map(|s| canonical_contact_slot(s))
                        .collect();
                    let min_s = pos
                        .iter()
                        .filter(|(k, _)| {
                            filter.is_empty() || filter.contains(&canonical_contact_slot(k))
                        })
                        .map(|(k, v)| v.0[1] - joint_floor_radius(k))
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        (min_s - pose.ground.y_offset_m).abs() < 1e-6,
                        "{rig_name} {}: min_surface_y={min_s}",
                        pose.id
                    );
                }
            }
        }
    }

    #[test]
    fn anatomical_sign_conventions_are_symmetric() {
        let rig = RigSpec::example_humanoid();
        let solver = PoseSolver::new(&rig);

        // 1. Hip flexion swings thigh forward (+Z), hip abduction spreads outward (L=-X, R=+X),
        //    positive hip twist (external) with 90 deg knee bends shin inward toward midline.
        let mut p = PoseDefinition {
            id: "test".into(),
            aliases: vec![],
            name: "test".into(),
            category: "test".into(),
            camera_hint: None,
            pelvis: PelvisPose::default(),
            spine: SpinePose::default(),
            head: HeadPose::default(),
            arm_l: ArmPose {
                out_deg: 0.0,
                forward_deg: 90.0,
                elbow_deg: 90.0,
                ..ArmPose::default()
            },
            arm_r: ArmPose {
                out_deg: 0.0,
                forward_deg: 90.0,
                elbow_deg: 90.0,
                ..ArmPose::default()
            },
            leg_l: LegPose {
                hip_flex_deg: 90.0,
                hip_abduct_deg: 30.0,
                hip_twist_deg: 45.0,
                knee_deg: 90.0,
                ..LegPose::default()
            },
            leg_r: LegPose {
                hip_flex_deg: 90.0,
                hip_abduct_deg: 30.0,
                hip_twist_deg: 45.0,
                knee_deg: 90.0,
                ..LegPose::default()
            },
            ground: GroundSpec {
                auto_ground: false,
                ..GroundSpec::default()
            },
        };
        let pal = solver.solve_palette(&p);
        let pos = solver.joint_positions(&pal);

        // Knees are forward (+Z) and spread outward (L < 0, R > 0).
        assert!(pos["Shin_L"].0[2] > pos["Thigh_L"].0[2] + 0.3);
        assert!(pos["Shin_R"].0[2] > pos["Thigh_R"].0[2] + 0.3);
        assert!(pos["Shin_L"].0[0] < pos["Thigh_L"].0[0] - 0.15);
        assert!(pos["Shin_R"].0[0] > pos["Thigh_R"].0[0] + 0.15);
        // External hip twist folds shins inward toward midline (X closer to 0 than knee).
        assert!(pos["Foot_L"].0[0] > pos["Shin_L"].0[0] + 0.1);
        assert!(pos["Foot_R"].0[0] < pos["Shin_R"].0[0] - 0.1);

        // Arms forward 90 + elbow 90 puts hands above elbows (+Y).
        assert!(pos["Hand_L"].0[1] > pos["LowerArm_L"].0[1] + 0.12);
        assert!(pos["Hand_R"].0[1] > pos["LowerArm_R"].0[1] + 0.12);

        // Negative arm twist (-90) folds flexed forearms inward toward midline!
        p.arm_l.twist_deg = -90.0;
        p.arm_r.twist_deg = -90.0;
        let pal2 = solver.solve_palette(&p);
        let pos2 = solver.joint_positions(&pal2);
        assert!(pos2["Hand_L"].0[0] > pos2["LowerArm_L"].0[0] + 0.12);
        assert!(pos2["Hand_R"].0[0] < pos2["LowerArm_R"].0[0] - 0.12);
    }

    #[test]
    fn pose_preset_transition_interpolates_smoothly() {
        let rig = RigSpec::example_humanoid();
        let frames = build_pose_preset_frames(
            &rig,
            "pose_01",
            None,
            30.0,
            31,
            Some("rest"),
            1.0,
            0.0,
        )
        .unwrap();
        assert_eq!(frames.len(), 31);
        for m in &frames[0].palette {
            for (a, b) in m.r.iter().flatten().zip(Mat4::identity().r.iter().flatten()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
        frames.iter().for_each(|f| f.palette.iter().for_each(assert_orthonormal));

        // Single-frame request with transition_from must output target_pal, never 100% rest.
        let one = build_pose_preset_frames(
            &rig,
            "pose_01",
            None,
            30.0,
            1,
            Some("rest"),
            1.0,
            0.0,
        )
        .unwrap();
        assert_eq!(one.len(), 1);
        let solver = PoseSolver::new(&rig);
        let expected = solver.solve_palette(PoseCatalog::builtin().unwrap().find("pose_01").unwrap());
        assert_eq!(Mat4::to_bytes_le(&one[0].palette), Mat4::to_bytes_le(&expected));
    }

    #[test]
    fn v15_pose_fixes_overhead_aliases_find_priority_and_spine_continuity() {
        // 1. All 25 builtin poses keep arm exponential-map elevation safely below 175 deg.
        let cat = PoseCatalog::builtin().unwrap();
        for p in &cat.poses {
            for (label, a) in [("arm_l", &p.arm_l), ("arm_r", &p.arm_r)] {
                let elev = a.out_deg.hypot(a.forward_deg);
                assert!(elev < 175.0, "{} {label} elev={elev:.2} >= 175", p.id);
            }
        }
        // overhead_deg round-trips via JSON and moves generic PoseSolver arms outward.
        let p18 = cat.find("pose_18").unwrap();
        assert!(p18.arm_l.overhead_deg.abs() > 1.0);
        let rt: PoseDefinition =
            serde_json::from_str(&serde_json::to_string(p18).unwrap()).unwrap();
        assert!((rt.arm_l.overhead_deg - p18.arm_l.overhead_deg).abs() < 1e-12);

        // 2. PoseCatalog::find prefers exact id over an earlier pose's alias/name.
        let mut p_a = p18.clone();
        p_a.id = "alpha".into();
        p_a.aliases = vec!["beta".into()];
        let mut p_b = p18.clone();
        p_b.id = "beta".into();
        p_b.aliases = vec![];
        let custom_cat = PoseCatalog {
            version: 1,
            poses: vec![p_a, p_b],
        };
        assert_eq!(custom_cat.find("beta").unwrap().id, "beta");

        // 3. auto_ground matches canonical slot aliases & ignores unposed origin Root + correctives.
        let mut alias_rig = RigSpec::example_humanoid();
        for j in &mut alias_rig.joints {
            j.name = match j.name.as_str() {
                "Pelvis" => "Hips".into(),
                "LowerArm_L" => "Forearm_L".into(),
                "Shin_L" => "Calf_L".into(),
                "Toes_L" => "Toe_L".into(),
                "Thigh_L" => "UpperLeg_L".into(),
                "Shin_R" => "LowerLeg_R".into(),
                _ => j.name.clone(),
            };
        }
        alias_rig.joints.push(crate::rig::JointSpec {
            id: 0,
            name: "Root".into(),
            parent: None,
            rest_pivot: [0.0, 0.0, 0.0],
            rest_tail: None,
        });
        let solver = PoseSolver::new(&alias_rig);
        let p01 = cat.find("pose_01").unwrap();
        let pal = solver.solve_palette(p01);
        let pos = solver.joint_positions(&pal);
        assert!(pos["Calf_L"].0[1] < 0.25, "alias auto_ground failed: {:?}", pos["Calf_L"]);

        // Empty contacts with unposed Root at [0,0,0] must still ground the body.
        let mut empty_c = p01.clone();
        empty_c.ground.contacts.clear();
        let pal_empty = solver.solve_palette(&empty_c);
        let pos_empty = solver.joint_positions(&pal_empty);
        assert!(pos_empty["Calf_L"].0[1] < 0.25, "empty contacts blocked by Root");

        // 4. chest == None gives Spine2 100% of total spine rotation for continuity with Neck.
        let mut no_chest = RigSpec::example_humanoid();
        no_chest.chains.clear();
        no_chest.colliders.clear();
        no_chest.followers.clear();
        let chest_id = no_chest.chest_bone.take().unwrap();
        let spine2_id = no_chest.joints.iter().find(|j| j.name == "Spine2").unwrap().id;
        no_chest.joints.retain(|j| j.id != chest_id);
        for j in &mut no_chest.joints {
            if j.parent == Some(chest_id) {
                j.parent = Some(spine2_id);
            }
        }
        let s_nc = PoseSolver::new(&no_chest);
        let mut arch = p01.clone();
        arch.head = HeadPose::default();
        arch.spine.total_rot_deg = [-40.0, 0.0, 0.0];
        arch.spine.spine1_deg = [0.0; 3];
        arch.spine.spine2_deg = [0.0; 3];
        arch.spine.chest_deg = [0.0; 3];
        let pal_nc = s_nc.solve_palette(&arch);
        let neck_id = no_chest.joints.iter().find(|j| j.name == "Neck").unwrap().id;
        let diff = Quat::from_mat4_upper3x3(&pal_nc[spine2_id])
            .conjugate()
            .mul(Quat::from_mat4_upper3x3(&pal_nc[neck_id]))
            .angle_rad();
        assert!(diff < 1e-9, "Spine2->Neck discontinuity when chest==None: {diff}");
    }

    #[test]
    fn half_correctives_support_proximal_and_distal_parenting() {
        // CB-03 regression: verify BOTH conventions work accurately:
        //  (a) proximal-parented `Knee_L_Corrective` parented to `Thigh_L` -> blends Thigh_L<->Shin_L about Shin_L pivot
        //  (b) distal-parented `Corrective_Knee_R` parented to `Shin_R` at Shin_R pivot -> blends Thigh_R<->Shin_R about Shin_R pivot
        let mut rig = RigSpec::example_humanoid();
        rig.chains.clear();
        rig.colliders.clear();
        rig.followers.clear();
        let thigh_l = rig.joints.iter().find(|j| j.name == "Thigh_L").unwrap().id;
        let shin_l = rig.joints.iter().find(|j| j.name == "Shin_L").unwrap().id;
        let shin_l_piv = rig.joints.iter().find(|j| j.id == shin_l).unwrap().rest_pivot;
        let thigh_r = rig.joints.iter().find(|j| j.name == "Thigh_R").unwrap().id;
        let shin_r = rig.joints.iter().find(|j| j.name == "Shin_R").unwrap().id;
        let shin_r_piv = rig.joints.iter().find(|j| j.id == shin_r).unwrap().rest_pivot;

        let corr_prox = rig.canonical_bone_count;
        let corr_dist = corr_prox + 1;
        rig.canonical_bone_count += 2;
        rig.joints.push(crate::rig::JointSpec {
            id: corr_prox,
            name: "Knee_L_Corrective".into(),
            parent: Some(thigh_l),
            rest_pivot: shin_l_piv,
            rest_tail: None,
        });
        rig.joints.push(crate::rig::JointSpec {
            id: corr_dist,
            name: "Corrective_Knee_R".into(),
            parent: Some(shin_r),
            rest_pivot: shin_r_piv,
            rest_tail: None,
        });

        let solver = PoseSolver::new(&rig);
        let p = PoseDefinition {
            id: "knee_test".into(),
            aliases: vec![],
            name: "knee_test".into(),
            category: "test".into(),
            camera_hint: None,
            pelvis: PelvisPose::default(),
            spine: SpinePose::default(),
            head: HeadPose::default(),
            arm_l: ArmPose::default(),
            arm_r: ArmPose::default(),
            leg_l: LegPose {
                hip_flex_deg: 60.0,
                knee_deg: 120.0,
                ..LegPose::default()
            },
            leg_r: LegPose {
                hip_flex_deg: 60.0,
                knee_deg: 120.0,
                ..LegPose::default()
            },
            ground: GroundSpec {
                auto_ground: false,
                ..GroundSpec::default()
            },
        };
        let pal = solver.solve_palette(&p);
        let q = |b: usize| Quat::from_mat4_upper3x3(&pal[b]);

        let exp_l = q(thigh_l).slerp(q(shin_l), 0.5);
        assert!(
            q(corr_prox).conjugate().mul(exp_l).angle_rad() < 1e-6,
            "proximal-parented Knee_L_Corrective did not blend Thigh_L<->Shin_L"
        );
        let gap_l = pal[corr_prox]
            .transform_point(Vec3(shin_l_piv))
            .sub(pal[shin_l].transform_point(Vec3(shin_l_piv)))
            .len();
        assert!(gap_l < 1e-9, "proximal-parented Knee_L_Corrective pivot gap={gap_l}");

        let exp_r = q(thigh_r).slerp(q(shin_r), 0.5);
        assert!(
            q(corr_dist).conjugate().mul(exp_r).angle_rad() < 1e-6,
            "distal-parented Corrective_Knee_R did not blend Thigh_R<->Shin_R"
        );
        let gap_r = pal[corr_dist]
            .transform_point(Vec3(shin_r_piv))
            .sub(pal[shin_r].transform_point(Vec3(shin_r_piv)))
            .len();
        assert!(gap_r < 1e-9, "distal-parented Corrective_Knee_R pivot gap={gap_r}");
    }

    #[test]
    fn pose_15_kneeling_shins_grounded_without_sinking_head_or_chest() {
        // M12 regression: kneeling shins must stay grounded (<= 40 mm clearance across all presets)
        // without sinking Head or Chest below the floor plane.
        let cat = PoseCatalog::builtin().unwrap();
        let p15 = cat.find("pose_15").unwrap();
        for rig_name in RIG_PRESETS {
            let rig = RigSpec::from_preset(rig_name).unwrap();
            let solver = PoseSolver::new(&rig);
            let pal = solver.solve_palette(p15);
            let pos = solver.joint_positions(&pal);
            let clr_mm = |k: &str| (pos[k].0[1] - joint_floor_radius(k)) * 1000.0;
            for k in ["Head", "Chest", "LowerArm_L", "Hand_L", "LowerArm_R", "Hand_R", "Shin_L", "Shin_R"] {
                assert!(
                    clr_mm(k) >= 0.0,
                    "{rig_name} pose_15 {k} sank below floor: {:.1}mm",
                    clr_mm(k)
                );
            }
            for shin in ["Shin_L", "Shin_R"] {
                assert!(
                    clr_mm(shin) <= 40.0,
                    "{rig_name} pose_15 {shin} hovering too high: {:.1}mm",
                    clr_mm(shin)
                );
            }
        }
    }
}
