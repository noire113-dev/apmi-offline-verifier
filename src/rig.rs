#![allow(dead_code)]
//! Rig description (joints, spring chains, colliders, part remaps), built-in humanoid presets,
//! and rest-pose pivot recovery from bone palettes or skin weights.
//!
//! All positions are rest-pose object space in meters: +Y up, +Z forward, character left = -X.

use crate::xmath::{solve_3x3_least_squares, Mat4, Vec3};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// How a bone already animated by the game is treated by the solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NativeBoneMode {
    Rigid,
    #[default]
    Solver,
    Recorded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub id: usize,
    pub name: String,
    #[serde(default)]
    pub parent: Option<usize>,
    pub rest_pivot: [f64; 3],
    #[serde(default)]
    pub rest_tail: Option<[f64; 3]>,
}

fn default_gravity() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}
fn default_gravity_power() -> f64 {
    0.25
}
fn default_angle_limit_deg() -> f64 {
    35.0
}
fn default_radius() -> f64 {
    0.02
}
fn default_root_inertia() -> f64 {
    0.85
}
fn default_one() -> f64 {
    1.0
}

/// Damped-spring chain, root bone first. `*_tip_scale` multiplies the value at the last bone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpringChainSpec {
    pub name: String,
    pub bones: Vec<usize>,
    pub omega_rad: f64,
    pub zeta: f64,
    #[serde(default = "default_gravity")]
    pub gravity: [f64; 3],
    #[serde(default = "default_gravity_power")]
    pub gravity_power: f64,
    #[serde(default = "default_angle_limit_deg")]
    pub angle_limit_deg: f64,
    #[serde(default = "default_radius")]
    pub radius: f64,
    #[serde(default = "default_root_inertia")]
    pub root_inertia: f64,
    #[serde(default)]
    pub native_mode: NativeBoneMode,
    #[serde(default)]
    pub collider_groups: Vec<String>,
    #[serde(default = "default_one")]
    pub omega_tip_scale: f64,
    #[serde(default = "default_one")]
    pub zeta_tip_scale: f64,
    #[serde(default = "default_one")]
    pub angle_limit_tip_scale: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapsuleColliderSpec {
    pub name: String,
    pub group: String,
    pub bone: usize,
    pub p0_rest: [f64; 3],
    pub p1_rest: [f64; 3],
    pub radius: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartBoneMap {
    pub part_bone: usize,
    pub canonical_bone: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartRemapSpec {
    pub part_id: u32,
    pub name: String,
    pub bone_count: usize,
    /// Row-major 4x4 (row-vector convention), like `Mat4`.
    #[serde(default)]
    pub attach_matrix: Option<[f64; 16]>,
    pub bone_map: Vec<PartBoneMap>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigSpec {
    pub name: String,
    pub canonical_bone_count: usize,
    #[serde(default)]
    pub is_party: bool,
    #[serde(default)]
    pub head_bone: Option<usize>,
    #[serde(default)]
    pub chest_bone: Option<usize>,
    #[serde(default)]
    pub pelvis_bone: Option<usize>,
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    #[serde(default)]
    pub chains: Vec<SpringChainSpec>,
    #[serde(default)]
    pub colliders: Vec<CapsuleColliderSpec>,
    #[serde(default)]
    pub parts: Vec<PartRemapSpec>,
}

fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|c| c.is_finite())
}

impl RigSpec {
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read rig spec {}", path.display()))?;
        // PowerShell-written JSON often carries a UTF-8 BOM, which serde_json rejects.
        let spec: RigSpec = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .with_context(|| format!("Failed to parse rig spec {}", path.display()))?;
        spec.validate()
            .with_context(|| format!("Invalid rig spec {}", path.display()))?;
        Ok(spec)
    }

    pub fn from_preset(name: &str) -> Result<Self> {
        let spec = match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "humanoid_174_world" => Self::humanoid_174_world(),
            "humanoid_155_party" => Self::humanoid_155_party(),
            "humanoid_100_world" => Self::humanoid_100_world(),
            other => bail!(
                "Unknown rig preset '{}'. Expected: humanoid_174_world | humanoid_155_party | humanoid_100_world",
                other
            ),
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Checks index bounds, duplicates, parameter ranges, and that the hierarchy is acyclic.
    pub fn validate(&self) -> Result<()> {
        let n = self.canonical_bone_count;
        ensure!(n > 0, "canonical_bone_count must be > 0");
        for (label, bone) in [
            ("head_bone", self.head_bone),
            ("chest_bone", self.chest_bone),
            ("pelvis_bone", self.pelvis_bone),
        ] {
            if let Some(b) = bone {
                ensure!(b < n, "{label} {b} out of range (bone count {n})");
            }
        }

        let mut joint_ids = HashSet::new();
        for j in &self.joints {
            let (id, name) = (j.id, &j.name);
            ensure!(id < n, "Joint '{name}' id {id} out of range (bone count {n})");
            ensure!(joint_ids.insert(id), "Duplicate joint id {id} ('{name}')");
            if let Some(p) = j.parent {
                ensure!(p < n, "Joint '{name}' parent {p} out of range (bone count {n})");
            }
            ensure!(
                all_finite(&j.rest_pivot) && j.rest_tail.map_or(true, |t| all_finite(&t)),
                "Joint '{name}' has a non-finite rest position"
            );
        }
        self.check_acyclic()?;

        let groups: HashSet<&str> = self.colliders.iter().map(|c| c.group.as_str()).collect();
        let mut chain_bones = HashSet::new();
        for c in &self.chains {
            let name = &c.name;
            ensure!(!c.bones.is_empty(), "Chain '{name}' has no bones");
            for &b in &c.bones {
                ensure!(b < n, "Chain '{name}' bone {b} out of range (bone count {n})");
                ensure!(
                    joint_ids.contains(&b),
                    "Chain '{name}' bone {b} has no joint entry (rest pivot unknown)"
                );
                ensure!(
                    chain_bones.insert(b),
                    "Chain '{name}' bone {b} is already driven by a chain"
                );
            }
            for g in &c.collider_groups {
                ensure!(
                    groups.contains(g.as_str()),
                    "Chain '{name}' references unknown collider group '{g}'"
                );
            }
            ensure!(
                all_finite(&c.gravity) && c.gravity_power.is_finite(),
                "Chain '{name}' has non-finite gravity"
            );
            for (label, v) in [
                ("omega_rad", c.omega_rad),
                ("angle_limit_deg", c.angle_limit_deg),
                ("omega_tip_scale", c.omega_tip_scale),
                ("zeta_tip_scale", c.zeta_tip_scale),
                ("angle_limit_tip_scale", c.angle_limit_tip_scale),
            ] {
                ensure!(
                    v.is_finite() && v > 0.0,
                    "Chain '{name}' {label} must be finite and > 0 (got {v})"
                );
            }
            for (label, v) in [
                ("zeta", c.zeta),
                ("radius", c.radius),
                ("root_inertia", c.root_inertia),
            ] {
                ensure!(
                    v.is_finite() && v >= 0.0,
                    "Chain '{name}' {label} must be finite and >= 0 (got {v})"
                );
            }
        }

        for c in &self.colliders {
            let (name, bone) = (&c.name, c.bone);
            ensure!(bone < n, "Collider '{name}' bone {bone} out of range (bone count {n})");
            ensure!(
                all_finite(&c.p0_rest)
                    && all_finite(&c.p1_rest)
                    && c.radius.is_finite()
                    && c.radius > 0.0,
                "Collider '{name}' needs finite endpoints and radius > 0"
            );
        }

        for p in &self.parts {
            let (name, count) = (&p.name, p.bone_count);
            ensure!(
                p.attach_matrix.map_or(true, |m| all_finite(&m)),
                "Part '{name}' has a non-finite attach_matrix"
            );
            let mut seen = HashSet::new();
            for m in &p.bone_map {
                let (pb, cb) = (m.part_bone, m.canonical_bone);
                ensure!(pb < count, "Part '{name}' part_bone {pb} out of range ({count})");
                ensure!(cb < n, "Part '{name}' canonical_bone {cb} out of range ({n})");
                ensure!(seen.insert(pb), "Part '{name}' maps part_bone {pb} twice");
            }
        }
        Ok(())
    }

    fn check_acyclic(&self) -> Result<()> {
        let parents = self.parent_table();
        for start in 0..parents.len() {
            let mut cur = start;
            let mut steps = 0;
            while let Some(p) = parents[cur] {
                cur = p;
                steps += 1;
                // A simple path visits at most n - 1 parents.
                if steps >= parents.len() {
                    bail!("Joint hierarchy has a cycle reachable from bone {start}");
                }
            }
        }
        Ok(())
    }

    /// Parent index per canonical bone. Bones without a joint entry are `None`.
    pub fn parent_table(&self) -> Vec<Option<usize>> {
        let mut table = vec![None; self.canonical_bone_count];
        for j in &self.joints {
            if let Some(slot) = table.get_mut(j.id) {
                *slot = j.parent;
            }
        }
        table
    }

    pub fn joint_map(&self) -> HashMap<usize, &JointSpec> {
        self.joints.iter().map(|j| (j.id, j)).collect()
    }

    /// Standard world-model humanoid rig preset (174 bones).
    pub fn humanoid_174_world() -> Self {
        humanoid_rig("humanoid_174_world", 174, false, &humanoid_174_body(0))
    }

    /// Party-model humanoid rig preset (155 bones).
    ///
    /// Shares rest pivots with the 174-bone world preset, with the leg block shifted by -11.
    pub fn humanoid_155_party() -> Self {
        humanoid_rig("humanoid_155_party", 155, true, &humanoid_174_body(11))
    }

    /// Compact world-model humanoid rig preset (100 bones, 2-bone spring chains).
    pub fn humanoid_100_world() -> Self {
        humanoid_rig("humanoid_100_world", 100, false, &humanoid_100_body())
    }
}

/// Canonical bone id and rest pivot.
type MeasuredBone = (usize, [f64; 3]);

struct HumanoidSide {
    shoulder: MeasuredBone,
    upper_arm: MeasuredBone,
    upper_arm_twists: &'static [MeasuredBone],
    lower_arm: MeasuredBone,
    lower_arm_twist: MeasuredBone,
    hand: MeasuredBone,
    thigh: MeasuredBone,
    thigh_twist: MeasuredBone,
    shin: MeasuredBone,
    shin_twist: MeasuredBone,
    foot: MeasuredBone,
    toes: MeasuredBone,
    breast: &'static [usize],
}

/// Pivots are skin-weight centroids or joint positions measured from a rest mesh.
struct HumanoidBody {
    pelvis: MeasuredBone,
    spine1: MeasuredBone,
    spine2: MeasuredBone,
    chest: MeasuredBone,
    neck: MeasuredBone,
    head: MeasuredBone,
    left: HumanoidSide,
    right: HumanoidSide,
}

/// `leg_shift` is subtracted from the world-model ids of every leg bone.
fn humanoid_174_body(leg_shift: usize) -> HumanoidBody {
    let leg = |wm_id: usize, pivot: [f64; 3]| (wm_id - leg_shift, pivot);
    HumanoidBody {
        pelvis: (1, [-0.001, 1.020, -0.008]),
        spine1: (2, [0.0, 1.122, 0.013]),
        spine2: (3, [0.001, 1.193, 0.004]),
        chest: (4, [0.0, 1.290, 0.029]),
        neck: (5, [0.0, 1.417, -0.029]),
        head: (6, [0.0, 1.473, -0.029]),
        left: HumanoidSide {
            shoulder: (41, [-0.084, 1.354, -0.019]),
            upper_arm: (65, [-0.137, 1.327, -0.022]),
            upper_arm_twists: &[(66, [-0.2373, 1.2447, -0.0260])],
            lower_arm: (61, [-0.328, 1.191, -0.024]),
            lower_arm_twist: (62, [-0.4307, 1.1263, -0.0178]),
            hand: (44, [-0.486, 1.074, -0.023]),
            thigh: leg(128, [-0.084, 0.911, -0.023]),
            thigh_twist: leg(129, [-0.0708, 0.6640, -0.0049]),
            shin: leg(124, [-0.070, 0.455, -0.020]),
            shin_twist: leg(125, [-0.0648, 0.2356, -0.0228]),
            foot: leg(122, [-0.063, 0.103, -0.009]),
            toes: leg(123, [-0.076, 0.068, 0.100]),
            breast: &[70],
        },
        right: HumanoidSide {
            shoulder: (12, [0.084, 1.354, -0.019]),
            upper_arm: (36, [0.132, 1.329, -0.022]),
            upper_arm_twists: &[(37, [0.2348, 1.2506, -0.0257])],
            lower_arm: (32, [0.326, 1.191, -0.024]),
            lower_arm_twist: (33, [0.4299, 1.1242, -0.0159]),
            hand: (15, [0.488, 1.077, -0.023]),
            thigh: leg(115, [0.085, 0.911, -0.022]),
            thigh_twist: leg(116, [0.0708, 0.6652, -0.0043]),
            shin: leg(111, [0.070, 0.455, -0.020]),
            shin_twist: leg(112, [0.0648, 0.2356, -0.0228]),
            foot: leg(109, [0.063, 0.103, -0.009]),
            toes: leg(110, [0.076, 0.068, 0.100]),
            breast: &[71],
        },
    }
}

fn humanoid_100_body() -> HumanoidBody {
    HumanoidBody {
        pelvis: (0, [0.0, 1.0073, -0.0152]),
        spine1: (1, [-0.0002, 1.1101, 0.0069]),
        spine2: (2, [0.0, 1.1671, -0.0008]),
        chest: (3, [0.0, 1.3333, 0.0044]),
        neck: (4, [0.0, 1.4138, -0.0064]),
        head: (5, [0.0, 1.5240, -0.0590]),
        left: HumanoidSide {
            shoulder: (40, [-0.0666, 1.3497, -0.0254]),
            upper_arm: (61, [-0.1491, 1.3198, -0.0249]),
            upper_arm_twists: &[
                (62, [-0.2267, 1.2624, -0.0236]),
                (63, [-0.1120, 1.3629, -0.0208]),
            ],
            lower_arm: (57, [-0.3409, 1.1834, -0.0214]),
            lower_arm_twist: (58, [-0.4288, 1.1262, -0.0172]),
            hand: (41, [-0.4931, 1.0921, -0.0165]),
            thigh: (91, [-0.0780, 0.8337, 0.0071]),
            thigh_twist: (92, [-0.0734, 0.6806, 0.0031]),
            shin: (87, [-0.0684, 0.4910, -0.0220]),
            shin_twist: (88, [-0.0642, 0.1880, -0.0393]),
            foot: (85, [-0.0608, 0.0743, -0.0359]),
            toes: (86, [-0.0597, 0.0128, 0.0672]),
            breast: &[65, 66],
        },
        right: HumanoidSide {
            shoulder: (15, [0.0665, 1.3497, -0.0254]),
            upper_arm: (36, [0.1491, 1.3198, -0.0249]),
            upper_arm_twists: &[
                (37, [0.2267, 1.2624, -0.0236]),
                (38, [0.1120, 1.3629, -0.0208]),
            ],
            lower_arm: (32, [0.3409, 1.1834, -0.0214]),
            lower_arm_twist: (33, [0.4288, 1.1262, -0.0172]),
            hand: (16, [0.4931, 1.0921, -0.0165]),
            thigh: (79, [0.0772, 0.8428, 0.0146]),
            thigh_twist: (80, [0.0737, 0.6883, 0.0038]),
            shin: (75, [0.0684, 0.4910, -0.0220]),
            shin_twist: (76, [0.0642, 0.1880, -0.0393]),
            foot: (73, [0.0608, 0.0743, -0.0359]),
            toes: (74, [0.0597, 0.0128, 0.0672]),
            breast: &[67, 68],
        },
    }
}

/// Shared humanoid rig builder: 22-slot humanoid tree, twist helpers (children of their limb, named
/// `<Limb>_Twist*`), spring chains and body capsules.
fn humanoid_rig(name: &str, bone_count: usize, is_party: bool, b: &HumanoidBody) -> RigSpec {
    let joint = |bone: MeasuredBone, name: &str, parent: Option<usize>, tail: Option<[f64; 3]>| {
        JointSpec {
            id: bone.0,
            name: name.to_string(),
            parent,
            rest_pivot: bone.1,
            rest_tail: tail,
        }
    };
    let (pelvis, spine2, chest) = (b.pelvis.0, b.spine2.0, b.chest.0);
    let mut joints = vec![
        joint(b.pelvis, "Pelvis", None, Some(b.spine1.1)),
        joint(b.spine1, "Spine1", Some(pelvis), Some(b.spine2.1)),
        joint(b.spine2, "Spine2", Some(b.spine1.0), Some(b.chest.1)),
        joint(b.chest, "Chest", Some(spine2), Some(b.neck.1)),
        joint(b.neck, "Neck", Some(chest), Some(b.head.1)),
        joint(b.head, "Head", Some(b.neck.0), Some([0.0, 1.68, 0.0])),
    ];

    let mut chains = Vec::new();
    let mut colliders = vec![
        capsule("torso", "torso", spine2, [0.0, 1.05, 0.0], [0.0, 1.17, 0.0], 0.085),
        capsule("chest", "chest", chest, [-0.06, 1.25, -0.035], [0.06, 1.25, -0.035], 0.070),
        capsule("pelvis", "pelvis", pelvis, [-0.06, 0.95, 0.0], [0.06, 0.95, 0.0], 0.10),
    ];
    // sx: character left = -X.
    for (side, sx, s) in [("L", -1.0, &b.left), ("R", 1.0, &b.right)] {
        for (bone, slot, parent, tail) in [
            (s.shoulder, "Shoulder", chest, Some(s.upper_arm.1)),
            (s.upper_arm, "UpperArm", s.shoulder.0, Some(s.lower_arm.1)),
            (s.lower_arm, "LowerArm", s.upper_arm.0, Some(s.hand.1)),
            (s.hand, "Hand", s.lower_arm.0, None),
            (s.thigh, "Thigh", pelvis, Some(s.shin.1)),
            (s.shin, "Shin", s.thigh.0, Some(s.foot.1)),
            (s.foot, "Foot", s.shin.0, Some(s.toes.1)),
            (s.toes, "Toes", s.foot.0, None),
        ] {
            joints.push(joint(bone, &format!("{slot}_{side}"), Some(parent), tail));
        }
        for (i, &twist) in s.upper_arm_twists.iter().enumerate() {
            let twist_name = format!("UpperArm_{side}_Twist{}", i + 1);
            joints.push(joint(twist, &twist_name, Some(s.upper_arm.0), None));
        }
        for (twist, slot, limb) in [
            (s.lower_arm_twist, "LowerArm", s.lower_arm.0),
            (s.thigh_twist, "Thigh", s.thigh.0),
            (s.shin_twist, "Shin", s.shin.0),
        ] {
            joints.push(joint(twist, &format!("{slot}_{side}_Twist1"), Some(limb), None));
        }

        // Multi-bone chains split the pivot -> tail segment evenly.
        // Pivot recovered from multi-pose APMR frames; tip from skin-weight centroids.
        let breast = s.breast;
        let root = Vec3::new(sx * 0.0326, 1.2584, 0.0201);
        let tip = Vec3::new(sx * 0.0746, 1.2723, 0.1051);
        let mut parent = chest;
        for (i, &id) in breast.iter().enumerate() {
            let at = |k: usize| root.lerp(tip, k as f64 / breast.len() as f64).0;
            let joint_name = if breast.len() == 1 {
                format!("Breast_{side}")
            } else {
                format!("Breast_{side}_{}", i + 1)
            };
            joints.push(joint((id, at(i)), &joint_name, Some(parent), Some(at(i + 1))));
            parent = id;
        }
        chains.push(SpringChainSpec {
            name: format!("Breast_{side}"),
            bones: breast.to_vec(),
            // Calibrated against real in-game landing ringdown (T_d=0.300s, zeta=0.374).
            omega_rad: 22.5,
            zeta: 0.37,
            gravity: default_gravity(),
            gravity_power: 0.12,
            angle_limit_deg: 28.0,
            radius: default_radius(),
            root_inertia: default_root_inertia(),
            native_mode: NativeBoneMode::Solver,
            collider_groups: ["torso", "chest", "arm"].map(String::from).to_vec(),
            omega_tip_scale: 1.0,
            zeta_tip_scale: 1.0,
            angle_limit_tip_scale: 1.0,
        });

        colliders.push(capsule(
            &format!("thigh_{side}"),
            "thigh",
            s.thigh.0,
            [sx * 0.085, 0.90, 0.0],
            [sx * 0.085, 0.52, 0.0],
            0.075,
        ));
        for (part, bone, end, radius) in [
            ("upper_arm", s.upper_arm, s.lower_arm.1, 0.04),
            ("lower_arm", s.lower_arm, s.hand.1, 0.035),
        ] {
            let (id, start) = bone;
            colliders.push(capsule(&format!("{part}_{side}"), "arm", id, start, end, radius));
        }
    }

    RigSpec {
        name: name.to_string(),
        canonical_bone_count: bone_count,
        is_party,
        head_bone: Some(b.head.0),
        chest_bone: Some(chest),
        pelvis_bone: Some(pelvis),
        joints,
        chains,
        colliders,
        parts: Vec::new(),
    }
}

fn capsule(
    name: &str,
    group: &str,
    bone: usize,
    p0: [f64; 3],
    p1: [f64; 3],
    radius: f64,
) -> CapsuleColliderSpec {
    CapsuleColliderSpec {
        name: name.to_string(),
        group: group.to_string(),
        bone,
        p0_rest: p0,
        p1_rest: p1,
        radius,
    }
}

/// Recovers rest-space joint pivots from skinning palettes captured in several poses.
///
/// A joint's pivot moves identically under its own and its parent's matrix, so
/// `[c 1] * (M[b] - M[p]) = 0` in every pose. Poses where the joint barely rotates relative
/// to its parent are skipped. Returns `None` for roots, for joints that never articulate, and
/// for pure hinges (the pivot is then ambiguous along the hinge axis).
pub fn estimate_pivots_from_multi_pose(
    poses: &[Vec<Mat4>],
    parent_of: &[Option<usize>],
) -> Vec<Option<Vec3>> {
    parent_of
        .iter()
        .enumerate()
        .map(|(bone, parent)| {
            let parent = (*parent)?;
            let mut rows = Vec::new();
            for pose in poses {
                let (Some(mb), Some(mp)) = (pose.get(bone), pose.get(parent)) else {
                    continue;
                };
                // Unused palette slots are often all-zero; both matrices must be invertible.
                let (Some(_), Some(mp_inv)) = (mb.affine_inverse(), mp.affine_inverse()) else {
                    continue;
                };
                if rotation_deviation(&mb.mul(&mp_inv)) < 1e-3 {
                    continue;
                }
                for j in 0..3 {
                    let d = |i: usize| mb.r[i][j] - mp.r[i][j];
                    rows.push(([d(0), d(1), d(2)], -d(3)));
                }
            }
            solve_3x3_least_squares(&rows, 0.0)
        })
        .collect()
}

/// `||R - I||_F` of the upper 3x3.
fn rotation_deviation(m: &Mat4) -> f64 {
    let id = Mat4::identity();
    (0..3)
        .map(|i| m.row3(i).sub(id.row3(i)).len_sq())
        .sum::<f64>()
        .sqrt()
}

fn f32_le(b: &[u8], off: usize) -> f64 {
    f64::from(f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

/// Approximates `(pivots, tails)` from the rest mesh and its skin weights.
///
/// - `rest_vb0_40b`: 40B vertices with `float3` position at offset 0.
/// - `weights_bytes`: 32B (`float4` weights, `uint4` indices) or 64B (`float[8]`, `uint[8]`).
///
/// Pivot: centroid of the bone/parent blend seam, weighted by `w_bone * w_parent`.
/// Tail: mean of the child pivots, or for leaves the far end of the vertices the bone dominates.
/// Bones without a parent or without a seam yield `None`.
pub fn estimate_pivots_from_weights(
    rest_vb0_40b: &[u8],
    weights_bytes: &[u8],
    weights_stride: usize,
    bone_count: usize,
    parent_of: &[Option<usize>],
) -> Result<(Vec<Option<Vec3>>, Vec<Option<Vec3>>)> {
    const VB0_STRIDE: usize = 40;
    const MIN_WEIGHT: f64 = 1e-6;
    let lanes = match weights_stride {
        32 => 4,
        64 => 8,
        other => bail!("Unsupported weights stride {other}. Expected: 32 (4-bone) | 64 (8-bone)"),
    };
    ensure!(
        rest_vb0_40b.len() % VB0_STRIDE == 0,
        "vb0 size {} is not a multiple of {VB0_STRIDE}",
        rest_vb0_40b.len()
    );
    ensure!(
        weights_bytes.len() % weights_stride == 0,
        "Weights size {} is not a multiple of {weights_stride}",
        weights_bytes.len()
    );
    let (vb_count, w_count) = (
        rest_vb0_40b.len() / VB0_STRIDE,
        weights_bytes.len() / weights_stride,
    );
    ensure!(
        vb_count == w_count,
        "Vertex count mismatch: vb0 has {vb_count}, weights have {w_count}"
    );
    ensure!(
        parent_of.len() == bone_count,
        "parent_of has {} entries, expected {bone_count}",
        parent_of.len()
    );

    // Weighted position sums (sum, mass) per bone.
    let mut seam = vec![(Vec3::zero(), 0.0f64); bone_count];
    let mut body = vec![(Vec3::zero(), 0.0f64); bone_count];
    let mut dominant: Vec<Vec<Vec3>> = vec![Vec::new(); bone_count];
    let mut influences: Vec<(usize, f64)> = Vec::with_capacity(lanes);

    for (v, (vb, wb)) in rest_vb0_40b
        .chunks_exact(VB0_STRIDE)
        .zip(weights_bytes.chunks_exact(weights_stride))
        .enumerate()
    {
        let pos = Vec3::new(f32_le(vb, 0), f32_le(vb, 4), f32_le(vb, 8));
        ensure!(pos.is_finite(), "Vertex {v} has a non-finite position");
        influences.clear();
        for lane in 0..lanes {
            let w = f32_le(wb, lane * 4);
            ensure!(w.is_finite(), "Vertex {v} has a non-finite weight");
            if w <= MIN_WEIGHT {
                continue;
            }
            let o = (lanes + lane) * 4;
            let bone = u32::from_le_bytes([wb[o], wb[o + 1], wb[o + 2], wb[o + 3]]) as usize;
            ensure!(
                bone < bone_count,
                "Vertex {v} references bone {bone} (bone count {bone_count})"
            );
            influences.push((bone, w));
        }

        for &(bone, w) in &influences {
            let acc = &mut body[bone];
            *acc = (acc.0.add(pos.mul_scalar(w)), acc.1 + w);
            if w >= 0.5 {
                dominant[bone].push(pos);
            }
            let Some(parent) = parent_of[bone] else {
                continue;
            };
            for &(_, wp) in influences.iter().filter(|(b, _)| *b == parent) {
                let k = w * wp;
                let acc = &mut seam[bone];
                *acc = (acc.0.add(pos.mul_scalar(k)), acc.1 + k);
            }
        }
    }

    let centroid = |(sum, mass): (Vec3, f64)| (mass > MIN_WEIGHT).then(|| sum.mul_scalar(1.0 / mass));
    let pivots: Vec<Option<Vec3>> = seam.iter().map(|&s| centroid(s)).collect();

    let mut child_pivots = vec![(Vec3::zero(), 0.0f64); bone_count];
    for (pivot, parent) in pivots.iter().zip(parent_of) {
        if let (Some(c), Some(p)) = (*pivot, *parent) {
            ensure!(p < bone_count, "Parent index {p} out of range ({bone_count})");
            child_pivots[p] = (child_pivots[p].0.add(c), child_pivots[p].1 + 1.0);
        }
    }
    let tails = (0..bone_count)
        .map(|bone| {
            let pivot = pivots[bone]?;
            // Children stacked on the pivot (twist/helper bones) say nothing about the tail.
            if let Some(c) = centroid(child_pivots[bone]).filter(|c| c.sub(pivot).len() > 1e-4) {
                return Some(c);
            }
            let center = centroid(body[bone])?;
            let dir = center.sub(pivot).normalize_or(Vec3::zero());
            let reach = dominant[bone]
                .iter()
                .map(|p| p.sub(pivot).dot(dir))
                .fold(center.sub(pivot).len(), f64::max);
            (dir != Vec3::zero()).then(|| pivot.add(dir.mul_scalar(reach)))
        })
        .collect();
    Ok((pivots, tails))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRESETS: [&str; 3] = [
        "humanoid_174_world",
        "humanoid_155_party",
        "humanoid_100_world",
    ];

    fn assert_vec(a: Vec3, b: Vec3, eps: f64) {
        assert!(a.sub(b).len() < eps, "{a:?} != {b:?}");
    }

    fn tiny_rig(parents: &[Option<usize>]) -> RigSpec {
        RigSpec {
            name: "tiny".into(),
            canonical_bone_count: parents.len(),
            is_party: false,
            head_bone: None,
            chest_bone: None,
            pelvis_bone: None,
            joints: parents
                .iter()
                .enumerate()
                .map(|(id, &parent)| JointSpec {
                    id,
                    name: format!("J{id}"),
                    parent,
                    rest_pivot: [0.0; 3],
                    rest_tail: None,
                })
                .collect(),
            chains: Vec::new(),
            colliders: Vec::new(),
            parts: Vec::new(),
        }
    }

    #[test]
    fn presets_validate_and_roundtrip() {
        for name in PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            assert_eq!(rig.name, name);
            let json = serde_json::to_string(&rig).unwrap();
            let back: RigSpec = serde_json::from_str(&json).unwrap();
            back.validate().unwrap();
            assert_eq!(back.parent_table(), rig.parent_table());
            assert_eq!(back.colliders.len(), rig.colliders.len());
            // serde_json's default float parser may be off by 1 ULP.
            for (a, b) in back.joints.iter().zip(&rig.joints) {
                assert_eq!((a.id, &a.name), (b.id, &b.name));
                assert_vec(Vec3(a.rest_pivot), Vec3(b.rest_pivot), 1e-12);
            }
            for (a, b) in back.chains.iter().zip(&rig.chains) {
                assert_eq!((&a.name, &a.bones), (&b.name, &b.bones));
                assert_eq!(a.collider_groups, b.collider_groups);
            }
        }
        assert!(RigSpec::from_preset("Humanoid-100-World").is_ok());
        assert!(RigSpec::from_preset("nope").is_err());
    }

    #[test]
    fn preset_bone_ids() {
        let wm = RigSpec::humanoid_174_world();
        assert_eq!(wm.canonical_bone_count, 174);
        assert_eq!(
            (wm.pelvis_bone, wm.chest_bone, wm.head_bone),
            (Some(1), Some(4), Some(6))
        );
        let joints = wm.joint_map();
        assert_eq!(joints[&70].name, "Breast_L");
        assert_eq!(joints[&70].parent, Some(4));
        assert_eq!(joints[&70].rest_pivot, [-0.0326, 1.2584, 0.0201]);
        assert_eq!(joints[&70].rest_tail, Some([-0.0746, 1.2723, 0.1051]));
        assert_eq!(joints[&71].rest_pivot, [0.0326, 1.2584, 0.0201]);
        assert_eq!(joints[&115].name, "Thigh_R");
        assert_eq!(joints[&128].name, "Thigh_L");
        assert_eq!(wm.parent_table()[6], Some(5));
        assert_eq!(wm.parent_table()[0], None);
        let c = &wm.chains[0];
        assert_eq!(
            (c.omega_rad, c.zeta, c.gravity_power, c.angle_limit_deg),
            (22.5, 0.37, 0.12, 28.0)
        );

        let party = RigSpec::humanoid_155_party();
        assert!(party.is_party && party.canonical_bone_count == 155);
        assert_eq!(party.joint_map()[&104].name, "Thigh_R");
        assert_eq!(party.joint_map()[&117].name, "Thigh_L");

        let compact = RigSpec::humanoid_100_world();
        assert_eq!(compact.canonical_bone_count, 100);
        assert_eq!(compact.chains[0].bones, [65, 66]);
        assert_eq!(compact.chains[1].bones, [67, 68]);
        let joints = compact.joint_map();
        assert_eq!(joints[&65].parent, Some(3));
        assert_eq!(joints[&66].parent, Some(65));
        assert_eq!(joints[&65].rest_tail, Some(joints[&66].rest_pivot));
        assert_eq!(joints[&79].name, "Thigh_R");
        assert_eq!(joints[&91].name, "Thigh_L");
    }

    #[test]
    fn preset_humanoid_tree_and_arm_colliders() {
        assert_eq!(RigSpec::humanoid_100_world().head_bone, Some(5));
        for name in PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let find = |joint: &str| {
                rig.joints
                    .iter()
                    .find(|j| j.name == joint)
                    .unwrap_or_else(|| panic!("{name}: no joint '{joint}'"))
            };
            for side in ["L", "R"] {
                for (child, parent) in [
                    (format!("Shoulder_{side}"), "Chest".to_string()),
                    (format!("UpperArm_{side}"), format!("Shoulder_{side}")),
                    (format!("LowerArm_{side}"), format!("UpperArm_{side}")),
                    (format!("Hand_{side}"), format!("LowerArm_{side}")),
                    (format!("Thigh_{side}"), "Pelvis".to_string()),
                    (format!("Shin_{side}"), format!("Thigh_{side}")),
                    (format!("Foot_{side}"), format!("Shin_{side}")),
                    (format!("Toes_{side}"), format!("Foot_{side}")),
                    (format!("Shin_{side}_Twist1"), format!("Shin_{side}")),
                ] {
                    assert_eq!(find(&child).parent, Some(find(&parent).id), "{name}: {child}");
                }

                // The rest pose is an A-pose, with character left at -X.
                let (upper, lower) = (find(&format!("UpperArm_{side}")), find(&format!("LowerArm_{side}")));
                let arm = Vec3(lower.rest_pivot).sub(Vec3(upper.rest_pivot));
                assert_eq!(arm.0[0] < 0.0, side == "L");
                let down = (-arm.0[1]).atan2(arm.0[0].abs()).to_degrees();
                assert!((down - 35.42).abs() < 1.0, "{name}: arm {side} at {down} deg");

                for (collider, bone) in [("upper_arm", upper.id), ("lower_arm", lower.id)] {
                    let c = rig
                        .colliders
                        .iter()
                        .find(|c| c.name == format!("{collider}_{side}"))
                        .unwrap();
                    assert_eq!((c.bone, c.group.as_str()), (bone, "arm"));
                }
            }
        }
    }

    /// A chain that starts inside a collider would be pushed off its rest pose every frame.
    #[test]
    fn preset_rest_tails_clear_colliders() {
        for name in PRESETS {
            let rig = RigSpec::from_preset(name).unwrap();
            let joints = rig.joint_map();
            for chain in &rig.chains {
                for bone in &chain.bones {
                    let tail = Vec3(joints[bone].rest_tail.unwrap());
                    for c in &rig.colliders {
                        if !chain.collider_groups.contains(&c.group) {
                            continue;
                        }
                        let (p0, p1) = (Vec3(c.p0_rest), Vec3(c.p1_rest));
                        let seg = p1.sub(p0);
                        let t = (tail.sub(p0).dot(seg) / seg.len_sq()).clamp(0.0, 1.0);
                        let dist = tail.sub(p0.lerp(p1, t)).len();
                        assert!(
                            dist > c.radius + chain.radius,
                            "{name}: bone {bone} is inside collider '{}'",
                            c.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn json_defaults_and_load() {
        let json = r#"{
            "name": "t", "canonical_bone_count": 2,
            "joints": [{ "id": 1, "name": "a", "parent": 0, "rest_pivot": [0, 1, 0] }],
            "chains": [{ "name": "c", "bones": [1], "omega_rad": 10, "zeta": 0.5 }]
        }"#;
        let path = std::env::temp_dir().join(format!("apmi_rig_{}.json", std::process::id()));
        fs::write(&path, format!("\u{feff}{json}")).unwrap();
        let loaded = RigSpec::load_json(&path);
        fs::remove_file(&path).unwrap();

        let rig = loaded.unwrap();
        let c = &rig.chains[0];
        assert_eq!(c.gravity, [0.0, -9.81, 0.0]);
        assert_eq!(
            (c.gravity_power, c.angle_limit_deg, c.radius, c.root_inertia),
            (0.25, 35.0, 0.02, 0.85)
        );
        assert_eq!(
            (c.omega_tip_scale, c.zeta_tip_scale, c.angle_limit_tip_scale),
            (1.0, 1.0, 1.0)
        );
        assert_eq!(c.native_mode, NativeBoneMode::Solver);
        assert_eq!(
            serde_json::to_string(&NativeBoneMode::Recorded).unwrap(),
            "\"recorded\""
        );
    }

    #[test]
    fn validate_rejects_cycles_and_bad_indices() {
        tiny_rig(&[None, Some(0), Some(1)]).validate().unwrap();
        for parents in [
            vec![Some(0)],
            vec![None, Some(1)],
            vec![None, Some(2), Some(1)],
            vec![Some(2), Some(0), Some(1)],
        ] {
            let err = tiny_rig(&parents).validate().unwrap_err().to_string();
            assert!(err.contains("cycle"), "{err}");
        }
        assert!(tiny_rig(&[None, Some(9)]).validate().is_err());

        let mut dup = tiny_rig(&[None, Some(0)]);
        dup.joints[1].id = 0;
        assert!(dup.validate().is_err());

        let mut bad_chain = RigSpec::humanoid_100_world();
        bad_chain.chains[0].bones.push(100);
        assert!(bad_chain.validate().is_err());

        let mut bad_group = RigSpec::humanoid_100_world();
        bad_group.chains[0].collider_groups.push("typo".into());
        assert!(bad_group.validate().is_err());

        let mut bad_part = RigSpec::humanoid_100_world();
        bad_part.parts.push(PartRemapSpec {
            part_id: 1,
            name: "p".into(),
            bone_count: 2,
            attach_matrix: None,
            bone_map: vec![PartBoneMap {
                part_bone: 2,
                canonical_bone: 0,
            }],
        });
        assert!(bad_part.validate().is_err());
    }

    #[test]
    fn multi_pose_pivot_recovery() {
        let pivot1 = Vec3::new(-0.054, 1.285, 0.068);
        let pivot3 = Vec3::new(0.085, 0.93, 0.01);
        // 0: root, 1: articulated, 2: rigid with parent, 3: articulated under 1, 4: pure hinge.
        let parents = [None, Some(0), Some(0), Some(1), Some(0)];
        let axes = [
            Vec3::new(1.0, 0.2, 0.0),
            Vec3::new(0.0, 1.0, 0.3),
            Vec3::new(0.2, 0.0, 1.0),
        ];
        let mut poses: Vec<Vec<Mat4>> = (0..3)
            .map(|i| {
                let root = Mat4::from_root(Vec3::new(i as f64, 0.1, -2.0), 0.5 * i as f64);
                let m1 = Mat4::rot_about_pivot(axes[i], 0.25, pivot1).mul(&root);
                let m3 = Mat4::rot_about_pivot(axes[(i + 1) % 3], -0.4, pivot3).mul(&m1);
                let hinge = Mat4::rot_about_pivot(
                    Vec3::new(1.0, 0.0, 0.0),
                    0.2 * (i + 1) as f64,
                    pivot3,
                );
                vec![root, m1, root, m3, hinge.mul(&root)]
            })
            .collect();
        // A rest pose and an all-zero palette must both be ignored.
        poses.push(vec![Mat4::identity(); 5]);
        poses.push(vec![Mat4 { r: [[0.0; 4]; 4] }; 5]);

        let pivots = estimate_pivots_from_multi_pose(&poses, &parents);
        assert_eq!(pivots.len(), 5);
        assert!(pivots[0].is_none() && pivots[2].is_none() && pivots[4].is_none());
        assert_vec(pivots[1].unwrap(), pivot1, 1e-6);
        assert_vec(pivots[3].unwrap(), pivot3, 1e-6);
    }

    /// Strip along +Z at (0.05, 1.2): bone 0 blends into bone 1 symmetrically around z = 0.
    fn weighted_strip(lanes: usize) -> (Vec<u8>, Vec<u8>) {
        let (mut vb, mut wb) = (Vec::new(), Vec::new());
        for k in -10i32..=10 {
            let mut vertex = [0.0f32; 10];
            vertex[..3].copy_from_slice(&[0.05, 1.2, k as f32 * 0.01]);
            vb.extend(vertex.iter().flat_map(|f| f.to_le_bytes()));

            let w1 = (0.5 + k as f32 * 0.125).clamp(0.0, 1.0);
            let mut weights = vec![0.0f32; lanes];
            let mut indices = vec![0u32; lanes];
            // Last two lanes, so the 8-bone case covers the upper half.
            weights[lanes - 2] = 1.0 - w1;
            weights[lanes - 1] = w1;
            indices[lanes - 1] = 1;
            wb.extend(weights.iter().flat_map(|f| f.to_le_bytes()));
            wb.extend(indices.iter().flat_map(|i| i.to_le_bytes()));
        }
        (vb, wb)
    }

    #[test]
    fn weight_pivot_estimation_4_and_8_bone() {
        // Bone 2 is unweighted.
        let parents = [None, Some(0), Some(1)];
        for lanes in [4usize, 8] {
            let (vb, wb) = weighted_strip(lanes);
            let (pivots, tails) =
                estimate_pivots_from_weights(&vb, &wb, lanes * 8, 3, &parents).unwrap();
            assert!(pivots[0].is_none() && pivots[2].is_none());
            assert!(tails[0].is_none() && tails[2].is_none());
            assert_vec(pivots[1].unwrap(), Vec3::new(0.05, 1.2, 0.0), 1e-6);
            assert_vec(tails[1].unwrap(), Vec3::new(0.05, 1.2, 0.1), 1e-6);
        }
    }

    #[test]
    fn weight_pivot_estimation_rejects_bad_input() {
        let parents = [None, Some(0)];
        let (vb, wb) = weighted_strip(4);
        assert!(estimate_pivots_from_weights(&vb, &wb, 48, 2, &parents).is_err());
        assert!(estimate_pivots_from_weights(&vb[..80], &wb, 32, 2, &parents).is_err());
        assert!(estimate_pivots_from_weights(&vb[..79], &wb, 32, 2, &parents).is_err());
        assert!(estimate_pivots_from_weights(&vb, &wb, 32, 1, &parents[..1]).is_err());
        assert!(estimate_pivots_from_weights(&vb, &wb, 32, 3, &parents).is_err());
    }
}
