#![allow(dead_code)]
//! Verlet spring-bone solver for the chains of a [`RigSpec`], integrated in world space.
//!
//! Integration notes:
//! - The spring force is sampled at the start of each substep and the force term is scaled by
//!   `(1 + decay) / 2`. Sampling the target at the end of the substep instead adds a lead of
//!   `velocity * s`, which makes the result depend on the substep rate.
//! - `(1 - root_inertia)` of the pivot motion is applied to both the current and the previous
//!   tail, so `root_inertia = 0` cancels it at any substep rate.

use crate::motion::{parent_first_order, PaletteTopology, RootPose};
use crate::rig::{JointSpec, NativeBoneMode, PartRemapSpec, RigSpec, SpringChainSpec};
use crate::xmath::{Mat4, Quat, Vec3};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_4, TAU};
use std::iter::successors;

const MIN_SUBSTEP_HZ: f64 = 60.0;
const MAX_SUBSTEPS: usize = 64;
/// Upper bound of `omega * substep`.
const MAX_OMEGA_STEP: f64 = 0.3;
const MAX_ANGLE_DEG: f64 = 174.0;
const MIN_BONE_LEN: f64 = 1e-6;
const COLLISION_ITERATIONS: usize = 16;
const COLLISION_TOLERANCE: f64 = 1e-7;
/// Root moves longer than this within one frame are teleports: the springs are carried along
/// instead of being hit by the impulse.
const TELEPORT_JUMP_M: f64 = 0.50;
/// In-place yaw jumps larger than 45 deg within one frame are also treated as teleports.
const TELEPORT_YAW_RAD: f64 = FRAC_PI_4;

#[derive(Debug, Clone)]
pub struct ChainMetrics {
    pub chain_name: String,
    pub frame_count: usize,
    pub rms_error_mm: f64,
    pub max_error_mm: f64,
    /// Largest distance of a solved tail from where rigid parent following would put it.
    pub max_displacement_mm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Role {
    /// Animated bone or `Recorded` chain bone: the core palette verbatim.
    Core,
    /// Animated bone below a chain: keeps its animated offset from the given parent.
    Carried(usize),
    /// `Rigid` chain bone: copies the given parent.
    Rigid(usize),
    /// `Solver` chain bone: index into `springs`.
    Spring(usize),
}

#[derive(Debug, Clone)]
struct Capsule {
    bone: usize,
    p0: Vec3,
    p1: Vec3,
    /// Collider radius plus chain radius.
    reach: f64,
}

#[derive(Debug, Clone)]
struct Spring {
    bone: usize,
    parent: usize,
    pivot: Vec3,
    tail: Vec3,
    omega: f64,
    zeta: f64,
    limit_rad: f64,
    gravity: Vec3,
    root_inertia: f64,
    capsules: Vec<Capsule>,
    // World-space state.
    cur_tail: Vec3,
    prev_tail: Vec3,
    prev_h: Vec3,
    prev_goal: Vec3,
}

impl Spring {
    /// Starts at rest in the pose given by `palette`.
    fn reset(&mut self, palette: &[Mat4], root_mat: &Mat4) {
        let parent = palette[self.parent].mul(root_mat);
        let h = parent.transform_point(self.pivot);
        let goal = parent.transform_point(self.tail);
        let rest = goal.sub(h);
        let len = rest.len().max(MIN_BONE_LEN);
        let posed = palette[self.bone].mul(root_mat).transform_point(self.tail);
        let dir = posed.sub(h).normalize_or(rest.mul_scalar(1.0 / len));
        self.cur_tail = h.add(dir.mul_scalar(len));
        self.prev_tail = self.cur_tail;
        self.prev_h = h;
        self.prev_goal = goal;
    }

    /// Advances one substep of `s` seconds and returns the bone's object-space matrix.
    /// `vel_scale` converts the last substep's displacement to the current substep length.
    fn solve(
        &mut self,
        palette: &[Mat4],
        root_mat: &Mat4,
        root_inv: &Mat4,
        s: f64,
        vel_scale: f64,
    ) -> Mat4 {
        let parent = palette[self.parent].mul(root_mat);
        let h = parent.transform_point(self.pivot);
        let goal = parent.transform_point(self.tail);
        let rest = goal.sub(h);
        let len = rest.len().max(MIN_BONE_LEN);
        let rest_dir = rest.mul_scalar(1.0 / len);
        let on_sphere =
            |x: Vec3| h.add(x.sub(h).normalize_or(rest_dir).mul_scalar(len));

        // Only softens the spring when the substep count hits its cap.
        let omega = self.omega.min(MAX_OMEGA_STEP / s);
        let decay = (-2.0 * self.zeta * omega * s).exp();
        let start = self
            .cur_tail
            .add(h.sub(self.prev_h).mul_scalar(1.0 - self.root_inertia));
        let velocity = self.cur_tail.sub(self.prev_tail).mul_scalar(vel_scale);
        let accel = self
            .prev_goal
            .sub(self.cur_tail)
            .mul_scalar(omega * omega)
            .add(self.gravity);
        let mut x = on_sphere(
            start
                .add(velocity.mul_scalar(decay))
                .add(accel.mul_scalar(s * s * 0.5 * (1.0 + decay))),
        );
        let x_free = x;

        let world_capsules: Vec<(Vec3, Vec3, f64)> = if self.capsules.is_empty() {
            Vec::new()
        } else {
            self.capsules
                .iter()
                .map(|c| {
                    let m = palette[c.bone].mul(root_mat);
                    (m.transform_point(c.p0), m.transform_point(c.p1), c.reach)
                })
                .collect()
        };

        let project_capsules = |x: &mut Vec3| -> bool {
            if world_capsules.is_empty() {
                return false;
            }
            let mut moved = false;
            // Restoring the length can push the tail back in, hence the iterations.
            for _ in 0..COLLISION_ITERATIONS {
                let mut hit = false;
                for &(a, b, reach) in &world_capsules {
                    let q = closest_on_segment(*x, a, b);
                    let d = x.sub(q);
                    if d.len() < reach - COLLISION_TOLERANCE {
                        let out = capsule_push_dir(a, b, q, goal);
                        *x = q.add(d.normalize_or(out).mul_scalar(reach));
                        hit = true;
                        moved = true;
                    }
                }
                if !hit {
                    break;
                }
                *x = on_sphere(*x);
            }
            moved
        };

        project_capsules(&mut x);

        // Rebuilt from the parent every substep, so no twist can accumulate.
        let mut swing = Quat::shortest_arc(rest, x.sub(h));
        let angle = swing.angle_rad();
        if angle > self.limit_rad {
            swing = Quat::identity().slerp(swing, self.limit_rad / angle);
            x = h.add(swing.rotate_vec3(rest));
            // Re-project against capsules if cone clamping pulled x back inside an intruding collider.
            if project_capsules(&mut x) {
                swing = Quat::shortest_arc(rest, x.sub(h));
            }
        }

        // Damp velocity spikes from hard constraint projections (capsule pushout / cone clamp) in
        // the pivot-relative frame so depenetration displacement does not become artificial
        // `|corr| / s` launch velocity, without braking the parent's carried world velocity.
        let corr = x.sub(x_free);
        let corr_len = corr.len();
        let prev_out = if corr_len > 1e-9 {
            let n = corr.mul_scalar(1.0 / corr_len);
            let r_prev = self.cur_tail.sub(self.prev_h);
            let r_post = x.sub(h);
            let dr_n = r_post.sub(r_prev).dot(n);
            let excess = dr_n.max(0.0).min(corr_len);
            start.add(n.mul_scalar(excess))
        } else {
            start
        };

        self.prev_tail = prev_out;
        self.cur_tail = x;
        self.prev_h = h;
        self.prev_goal = goal;

        parent
            .mul(&Mat4::translation(h.mul_scalar(-1.0)))
            .mul(&swing.to_mat4_row())
            .mul(&Mat4::translation(h))
            .mul(root_inv)
    }
}

/// Fallback radial push direction when a tail point coincides with a capsule spine point `q`.
fn capsule_push_dir(a: Vec3, b: Vec3, q: Vec3, goal: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let to_goal = goal.sub(q);
    let ab_len_sq = ab.len_sq();
    if ab_len_sq > 1e-18 {
        let axis = ab.mul_scalar(1.0 / ab_len_sq.sqrt());
        let radial = to_goal.sub(axis.mul_scalar(to_goal.dot(axis)));
        if radial.len_sq() > 1e-18 {
            return radial.normalize_or(Vec3::new(0.0, 1.0, 0.0));
        }
        // Goal lies on the capsule axis: pick any unit vector perpendicular to the axis.
        let basis = if axis.0[1].abs() < 0.9 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        return axis.cross(basis).normalize_or(Vec3::new(0.0, 1.0, 0.0));
    }
    to_goal.normalize_or(Vec3::new(0.0, 1.0, 0.0))
}

fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let len_sq = ab.len_sq();
    if len_sq < 1e-18 {
        return a;
    }
    let t = (p.sub(a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a.add(ab.mul_scalar(t))
}

/// The joint's own `rest_tail`, or the pivot of its child within the chain.
fn chain_bone_tail(
    joints: &HashMap<usize, &JointSpec>,
    chain: &SpringChainSpec,
    bone: usize,
) -> Option<Vec3> {
    let own = joints.get(&bone).and_then(|j| j.rest_tail);
    own.or_else(|| {
        chain
            .bones
            .iter()
            .filter_map(|b| joints.get(b))
            .find(|j| j.parent == Some(bone))
            .map(|j| j.rest_pivot)
    })
    .map(Vec3)
}

fn is_finite(m: &Mat4) -> bool {
    m.r.iter().flatten().all(|v| v.is_finite())
}

pub struct SpringBoneSolver {
    rig: RigSpec,
    topo: PaletteTopology,
    /// Parent-first, with every `Role::Core` bone ahead of the bones that chains move.
    order: Vec<usize>,
    roles: Vec<Role>,
    springs: Vec<Spring>,
    max_omega: f64,
    /// Output of the latest substep, in object space.
    palette: Vec<Mat4>,
    prev_palette: Vec<Mat4>,
    prev_root: RootPose,
    /// Length of the latest substep, 0 right after a reset.
    prev_s: f64,
    ready: bool,
}

impl SpringBoneSolver {
    pub fn new(rig: RigSpec) -> Result<Self> {
        rig.validate()?;
        let bone_count = rig.canonical_bone_count;
        let parents = rig.parent_table();
        let mut chain_roles: Vec<Option<Role>> = vec![None; bone_count];
        let mut springs = Vec::new();
        {
            let joints = rig.joint_map();
            for chain in &rig.chains {
                for (i, &bone) in chain.bones.iter().enumerate() {
                    let label = || format!("Chain '{}' bone {bone}", chain.name);
                    let parent = parents[bone]
                        .with_context(|| format!("{} has no parent to follow", label()))?;
                    let joint = joints
                        .get(&bone)
                        .with_context(|| format!("{} has no joint entry", label()))?;
                    let pivot = Vec3(joint.rest_pivot);
                    let tail = chain_bone_tail(&joints, chain, bone).with_context(|| {
                        format!("{} is a chain tip, so it needs a `rest_tail`", label())
                    })?;
                    ensure!(
                        tail.sub(pivot).len() > MIN_BONE_LEN,
                        "{} has zero length",
                        label()
                    );
                    chain_roles[bone] = Some(match chain.native_mode {
                        NativeBoneMode::Rigid => Role::Rigid(parent),
                        NativeBoneMode::Recorded => Role::Core,
                        NativeBoneMode::Solver => Role::Spring(springs.len()),
                    });
                    if chain.native_mode != NativeBoneMode::Solver {
                        continue;
                    }

                    let along = if chain.bones.len() > 1 {
                        i as f64 / (chain.bones.len() - 1) as f64
                    } else {
                        0.0
                    };
                    let scaled = |v: f64, tip_scale: f64| v * (1.0 + (tip_scale - 1.0) * along);
                    let capsules = rig
                        .colliders
                        .iter()
                        .filter(|c| chain.collider_groups.contains(&c.group))
                        // A bone cannot collide with itself or with what hangs from it.
                        .filter(|c| !successors(Some(c.bone), |&b| parents[b]).any(|b| b == bone))
                        .map(|c| Capsule {
                            bone: c.bone,
                            p0: Vec3(c.p0_rest),
                            p1: Vec3(c.p1_rest),
                            reach: c.radius + chain.radius,
                        })
                        .collect();
                    springs.push(Spring {
                        bone,
                        parent,
                        pivot,
                        tail,
                        omega: scaled(chain.omega_rad, chain.omega_tip_scale),
                        zeta: scaled(chain.zeta, chain.zeta_tip_scale),
                        limit_rad: scaled(chain.angle_limit_deg, chain.angle_limit_tip_scale)
                            .min(MAX_ANGLE_DEG)
                            .to_radians(),
                        gravity: Vec3(chain.gravity).mul_scalar(chain.gravity_power),
                        root_inertia: chain.root_inertia.clamp(0.0, 1.0),
                        capsules,
                        cur_tail: tail,
                        prev_tail: tail,
                        prev_h: pivot,
                        prev_goal: tail,
                    });
                }
            }
        }

        let mut order = parent_first_order(&parents);
        let mut roles = vec![Role::Core; bone_count];
        for &b in &order {
            roles[b] = chain_roles[b].unwrap_or(match parents[b] {
                Some(p) if roles[p] != Role::Core => Role::Carried(p),
                _ => Role::Core,
            });
        }
        // Stable, so it stays parent-first: a Core bone only ever reads the core palette.
        order.sort_by_key(|&b| roles[b] != Role::Core);

        Ok(SpringBoneSolver {
            topo: PaletteTopology::with_followers(&rig),
            order,
            roles,
            max_omega: springs.iter().map(|s: &Spring| s.omega).fold(0.0, f64::max),
            springs,
            palette: vec![Mat4::identity(); bone_count],
            prev_palette: vec![Mat4::identity(); bone_count],
            prev_root: RootPose::identity(),
            prev_s: 0.0,
            ready: false,
            rig,
        })
    }

    pub fn rig(&self) -> &RigSpec {
        &self.rig
    }

    /// Starts from `initial_palette` with every chain at rest in the pose it has there. A palette
    /// that is too short is ignored; the next `step` then reports it.
    pub fn reset(&mut self, initial_palette: &[Mat4], root: &RootPose) {
        self.ready = false;
        let Some(initial) = initial_palette.get(..self.rig.canonical_bone_count) else {
            return;
        };
        let root_mat = root.to_mat4();
        for spring in &mut self.springs {
            spring.reset(initial, &root_mat);
        }
        self.palette = initial.to_vec();
        self.prev_palette = initial.to_vec();
        self.prev_root = *root;
        self.prev_s = 0.0;
        self.ready = true;
    }

    /// Advances by `dt` seconds to `core_palette` and `root`, and returns the solved object-space
    /// palette (`canonical_bone_count` bones). The first call resets to its own input if `reset`
    /// was not called before.
    pub fn step(
        &mut self,
        core_palette: &[Mat4],
        root: &RootPose,
        dt: f64,
        substep_hz: f64,
    ) -> Result<Vec<Mat4>> {
        let bone_count = self.rig.canonical_bone_count;
        ensure!(
            core_palette.len() >= bone_count,
            "Core palette has {} bones, rig '{}' needs {bone_count}",
            core_palette.len(),
            self.rig.name
        );
        ensure!(
            dt.is_finite() && dt > 0.0,
            "dt must be finite and > 0 (got {dt})"
        );
        ensure!(
            root.world_pos.is_finite() && root.facing_yaw.is_finite(),
            "Root pose is not finite: {root:?}"
        );
        let core = &core_palette[..bone_count];
        if let Some(b) = core.iter().position(|m| !is_finite(m)) {
            bail!("Core palette bone {b} is not finite");
        }
        if !self.ready {
            self.reset(core, root);
        }
        let delta = root.world_pos.sub(self.prev_root.world_pos);
        let dyaw_raw = root.facing_yaw - self.prev_root.facing_yaw;
        let dyaw = dyaw_raw - TAU * (dyaw_raw / TAU).round();
        if delta.len() > TELEPORT_JUMP_M || dyaw.abs() > TELEPORT_YAW_RAD {
            let old_origin = self.prev_root.world_pos;
            let rot_y = Mat4::from_root(Vec3::zero(), dyaw);
            for s in &mut self.springs {
                for p in [
                    &mut s.cur_tail,
                    &mut s.prev_tail,
                    &mut s.prev_h,
                    &mut s.prev_goal,
                ] {
                    *p = rot_y.transform_dir(p.sub(old_origin)).add(root.world_pos);
                }
            }
            self.prev_root.world_pos = root.world_pos;
            self.prev_root.facing_yaw = root.facing_yaw;
        }

        let n = self.substep_count(dt, substep_hz);
        let s = dt / n as f64;
        for k in 1..n {
            let alpha = k as f64 / n as f64;
            let core_sub = self.topo.interpolate(&self.prev_palette, core, alpha);
            let root_sub = self.prev_root.lerp(root, alpha);
            self.substep(&core_sub, &root_sub, s);
        }
        // The last substep uses the inputs verbatim, so animated bones come out bit-exact.
        self.substep(core, root, s);

        self.prev_root = *root;
        self.prev_palette = core.to_vec();
        Ok(self.palette.clone())
    }

    fn substep_count(&self, dt: f64, substep_hz: f64) -> usize {
        let by_rate = dt * substep_hz.max(MIN_SUBSTEP_HZ);
        let by_omega = dt * self.max_omega / MAX_OMEGA_STEP;
        let n = (by_rate.max(by_omega) - 1e-9).ceil();
        n.clamp(1.0, MAX_SUBSTEPS as f64) as usize
    }

    fn substep(&mut self, core: &[Mat4], root: &RootPose, s: f64) {
        let root_mat = root.to_mat4();
        let root_inv = root_mat.rigid_inverse();
        let vel_scale = if self.prev_s > 0.0 {
            s / self.prev_s
        } else {
            1.0
        };
        for &b in &self.order {
            // `palette` still holds the previous substep for bones later in `order`; colliders
            // riding such a bone lag by one substep.
            let solved = match self.roles[b] {
                Role::Core => core[b],
                Role::Carried(p) => core[b]
                    .mul(&core[p].rigid_inverse())
                    .mul(&self.palette[p]),
                Role::Rigid(p) => self.palette[p],
                Role::Spring(i) => {
                    self.springs[i].solve(&self.palette, &root_mat, &root_inv, s, vel_scale)
                }
            };
            self.palette[b] = solved;
        }
        self.prev_s = s;
    }

    /// Builds a part's bone table from the canonical palette. `attach_matrix` is applied first
    /// (`A * M[canonical]`). Unmapped part bones inherit `attach_matrix` (or identity if absent).
    pub fn scatter_to_part(canonical: &[Mat4], part: &PartRemapSpec) -> Result<Vec<Mat4>> {
        let attach = part.attach_matrix.map(|a| Mat4 {
            r: std::array::from_fn(|row| std::array::from_fn(|col| a[row * 4 + col])),
        });
        let mut out = vec![attach.unwrap_or_else(Mat4::identity); part.bone_count];
        for map in &part.bone_map {
            let src = canonical.get(map.canonical_bone).with_context(|| {
                format!(
                    "Part '{}': canonical bone {} out of range (palette has {})",
                    part.name,
                    map.canonical_bone,
                    canonical.len()
                )
            })?;
            let dst = out.get_mut(map.part_bone).with_context(|| {
                format!(
                    "Part '{}': part bone {} out of range (part has {})",
                    part.name, map.part_bone, part.bone_count
                )
            })?;
            *dst = match &attach {
                Some(a) => a.mul(src),
                None => *src,
            };
        }
        Ok(out)
    }

    /// Compares object-space tail positions frame by frame, over the frames both clips have.
    /// Frames with fewer bones than the rig are skipped.
    pub fn compare_palettes_mm(
        solved: &[Vec<Mat4>],
        reference: &[Vec<Mat4>],
        rig: &RigSpec,
    ) -> Vec<ChainMetrics> {
        let joints = rig.joint_map();
        let parents = rig.parent_table();
        let frames: Vec<(&Vec<Mat4>, &Vec<Mat4>)> = solved
            .iter()
            .zip(reference)
            .filter(|(s, r)| s.len().min(r.len()) >= rig.canonical_bone_count)
            .collect();
        rig.chains
            .iter()
            .map(|chain| {
                let (mut sum_sq, mut samples) = (0.0, 0usize);
                let (mut max_error, mut max_displacement) = (0.0f64, 0.0f64);
                // Measure total chain displacement relative to the chain's rigid root anchor,
                // not an intermediate moving spring bone.
                let rigid_anchor = chain.bones.first().and_then(|&b0| parents[b0]);
                for &bone in &chain.bones {
                    let Some(tail) = chain_bone_tail(&joints, chain, bone).or_else(|| {
                        joints
                            .get(&bone)
                            .map(|j| Vec3(j.rest_pivot).add(Vec3::new(0.0, -0.05, 0.0)))
                    }) else {
                        continue;
                    };
                    for (s, r) in &frames {
                        let at = s[bone].transform_point(tail);
                        let error = at.sub(r[bone].transform_point(tail)).len() * 1000.0;
                        sum_sq += error * error;
                        samples += 1;
                        max_error = max_error.max(error);
                        if let Some(p) = rigid_anchor.or(parents[bone]) {
                            let moved = at.sub(s[p].transform_point(tail)).len() * 1000.0;
                            max_displacement = max_displacement.max(moved);
                        }
                    }
                }
                ChainMetrics {
                    chain_name: chain.name.clone(),
                    frame_count: frames.len(),
                    rms_error_mm: (sum_sq / samples.max(1) as f64).sqrt(),
                    max_error_mm: max_error,
                    max_displacement_mm: max_displacement,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{build_motion_frames, MotionFrame, MotionSpec, ProceduralMotion};
    use crate::rig::{CapsuleColliderSpec, PartBoneMap};

    const CHEST: usize = 4;
    const BREAST_L: usize = 31;

    fn wm() -> RigSpec {
        RigSpec::example_humanoid()
    }

    fn motion(preset: ProceduralMotion, duration_sec: f64, rig: &RigSpec) -> Vec<MotionFrame> {
        let spec = MotionSpec::Procedural {
            preset,
            fps: 60.0,
            duration_sec,
            lock_xz: false,
        };
        build_motion_frames(&spec, rig).unwrap()
    }

    fn hold(palette: Vec<Mat4>, root: RootPose, count: usize) -> Vec<MotionFrame> {
        let frame = MotionFrame {
            dt: 1.0 / 60.0,
            time_sec: 0.0,
            root,
            root_repaired: false,
            palette,
            is_party: false,
        };
        vec![frame; count]
    }

    fn run(rig: &RigSpec, frames: &[MotionFrame], hz: f64) -> Vec<Vec<Mat4>> {
        let mut solver = SpringBoneSolver::new(rig.clone()).unwrap();
        solver.reset(&frames[0].palette, &frames[0].root);
        frames
            .iter()
            .map(|f| solver.step(&f.palette, &f.root, f.dt, hz).unwrap())
            .collect()
    }

    fn max_diff(a: &Mat4, b: &Mat4) -> f64 {
        a.r.iter()
            .flatten()
            .zip(b.r.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Bone motion relative to its parent, in rest space.
    fn relative(palette: &[Mat4], bone: usize, parent: usize) -> Mat4 {
        palette[bone].mul(&palette[parent].rigid_inverse())
    }

    #[test]
    fn zero_motion_follows_parent() {
        let mut rig = wm();
        for c in &mut rig.chains {
            c.gravity = [0.0; 3];
        }
        let pose = Mat4::rot_about_pivot(Vec3::new(1.0, 2.0, 0.5), 0.7, Vec3::new(0.0, 1.0, 0.0));
        let root = RootPose {
            world_pos: Vec3::new(120.0, 3.0, -45.0),
            facing_yaw: 1.1,
            cb1_valid: true,
        };
        let frames = hold(vec![pose; rig.canonical_bone_count], root, 60);
        for palette in run(&rig, &frames, 120.0) {
            for m in &palette {
                assert!(max_diff(m, &pose) < 1e-6);
            }
        }
    }

    #[test]
    fn substep_rate_independent_on_jump() {
        let rig = wm();
        let frames = motion(ProceduralMotion::Jump, 2.0, &rig);
        let hz120 = run(&rig, &frames, 120.0);
        let hz240 = run(&rig, &frames, 240.0);
        let hz480 = run(&rig, &frames, 480.0);
        let m120 = SpringBoneSolver::compare_palettes_mm(&hz120, &hz240, &rig);
        let m240 = SpringBoneSolver::compare_palettes_mm(&hz240, &hz480, &rig);
        for (c, f) in m120.iter().zip(&m240) {
            assert_eq!(c.frame_count, 120);
            assert!(c.rms_error_mm < 0.6, "120vs240 rms too large: {c:?}");
            assert!(c.max_error_mm < 2.5, "120vs240 max too large: {c:?}");
            assert!(f.rms_error_mm < 0.35, "240vs480 rms too large: {f:?}");
            assert!(f.max_error_mm < 1.8, "240vs480 max too large: {f:?}");
            assert!(c.max_displacement_mm > 5.0, "the jump must excite {c:?}");
        }
    }

    #[test]
    fn turn_leaves_no_residual_twist() {
        let rig = wm();
        let turn = motion(ProceduralMotion::Turn360, 2.0, &rig);
        let (first, last) = (turn[0].clone(), turn[turn.len() - 1].clone());
        let mut frames = hold(first.palette, first.root, 120);
        frames.extend(turn);
        frames.extend(hold(last.palette, last.root, 180));
        let out = run(&rig, &frames, 120.0);

        let joints = rig.joint_map();
        let joint = joints[&BREAST_L];
        let axis = Vec3(joint.rest_tail.unwrap())
            .sub(Vec3(joint.rest_pivot))
            .normalize_or(Vec3::zero());
        for palette in &out {
            let q = Quat::from_mat4_upper3x3(&relative(palette, BREAST_L, CHEST));
            let along = Vec3::new(q.x, q.y, q.z).dot(axis);
            let twist = 2.0 * along.abs().atan2(q.w.abs());
            assert!(twist < 1e-6, "twist {twist}");
        }

        let before = relative(&out[119], BREAST_L, CHEST);
        let after = relative(&out[out.len() - 1], BREAST_L, CHEST);
        let residual = after.mul(&before.rigid_inverse());
        assert!(Quat::from_mat4_upper3x3(&residual).angle_rad() < 1e-3);
    }

    #[test]
    fn capsule_keeps_tail_outside() {
        let mut rig = wm();
        // A bar below the tails; gravity pulls the tails onto it.
        let (bar_y, bar_z, bar_radius) = (1.21, 0.112, 0.03);
        rig.colliders = vec![CapsuleColliderSpec {
            name: "bar".into(),
            group: "bar".into(),
            bone: CHEST,
            p0_rest: [-0.2, bar_y, bar_z],
            p1_rest: [0.2, bar_y, bar_z],
            radius: bar_radius,
        }];
        for c in &mut rig.chains {
            c.collider_groups = vec!["bar".into()];
            c.gravity_power = 1.5;
            c.angle_limit_deg = 80.0;
        }
        let reach = bar_radius + rig.chains[0].radius;
        let tail = Vec3(rig.joint_map()[&BREAST_L].rest_tail.unwrap());
        let frames = hold(
            vec![Mat4::identity(); rig.canonical_bone_count],
            RootPose::identity(),
            180,
        );
        let mut distance = f64::MAX;
        for palette in run(&rig, &frames, 120.0) {
            let p = palette[BREAST_L].transform_point(tail);
            assert!(p.0[0].abs() < 0.2);
            distance = (p.0[1] - bar_y).hypot(p.0[2] - bar_z);
            assert!(distance > reach - 1e-5, "tail inside the bar: {distance}");
        }
        assert!(distance < reach + 1e-4, "tail must rest on the bar: {distance}");
    }

    #[test]
    fn native_modes_and_metrics() {
        let rig_in = |mode: NativeBoneMode| {
            let mut rig = wm();
            for c in &mut rig.chains {
                c.native_mode = mode;
            }
            rig
        };
        let rig = rig_in(NativeBoneMode::Solver);
        let mut frames = motion(ProceduralMotion::Jump, 2.0, &rig);
        // Give the recorded chain bone a motion of its own.
        let pivot = Vec3(rig.joint_map()[&BREAST_L].rest_pivot);
        for (i, f) in frames.iter_mut().enumerate() {
            let angle = 0.1 * (i as f64 * 0.3).sin();
            let wobble = Mat4::rot_about_pivot(Vec3::new(1.0, 0.0, 0.0), angle, pivot);
            f.palette[BREAST_L] = wobble.mul(&f.palette[BREAST_L]);
        }
        let rigid = run(&rig_in(NativeBoneMode::Rigid), &frames, 120.0);
        let recorded = run(&rig_in(NativeBoneMode::Recorded), &frames, 120.0);
        let solved = run(&rig, &frames, 120.0);
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(rigid[i][BREAST_L], rigid[i][CHEST]);
            assert_eq!(recorded[i], f.palette);
            // Animated bones are untouched by the solver.
            assert_eq!(solved[i][CHEST], f.palette[CHEST]);
            assert_eq!(solved[i][38], f.palette[38]);
        }

        let same = SpringBoneSolver::compare_palettes_mm(&solved, &solved, &rig);
        assert_eq!(same.len(), rig.chains.len());
        for m in &same {
            assert_eq!((m.rms_error_mm, m.max_error_mm), (0.0, 0.0));
            assert!(m.max_displacement_mm > 0.0);
        }
        for m in SpringBoneSolver::compare_palettes_mm(&solved, &rigid, &rig) {
            assert_eq!(m.frame_count, frames.len());
            assert!(m.rms_error_mm > 0.0 && m.max_error_mm >= m.rms_error_mm);
        }
    }

    #[test]
    fn root_inertia_scales_locomotion() {
        let displacement = |root_inertia: f64| {
            let mut rig = wm();
            for c in &mut rig.chains {
                c.root_inertia = root_inertia;
                c.gravity = [0.0; 3];
            }
            // Accelerating straight up, without any body animation.
            let mut frames = hold(
                vec![Mat4::identity(); rig.canonical_bone_count],
                RootPose::identity(),
                30,
            );
            for (i, f) in frames.iter_mut().enumerate() {
                let t = i as f64 / 60.0;
                f.root.world_pos = Vec3::new(0.0, 2.0 * t * t, 0.0);
            }
            let out = run(&rig, &frames, 120.0);
            SpringBoneSolver::compare_palettes_mm(&out, &out, &rig)[0].max_displacement_mm
        };
        assert!(displacement(0.0) < 1e-6);
        assert!(displacement(1.0) > 1.0);
    }

    #[test]
    fn teleport_guard_prevents_impulse_explosion() {
        let mut rig = wm();
        for c in &mut rig.chains {
            c.root_inertia = 1.0;
            c.gravity = [0.0; 3];
        }
        // Largest displacement over a single-frame root move and the 30 frames after it.
        let displacement = |offset: Vec3| {
            let rest = vec![Mat4::identity(); rig.canonical_bone_count];
            let moved = RootPose {
                world_pos: offset,
                ..RootPose::identity()
            };
            let mut frames = hold(rest.clone(), RootPose::identity(), 10);
            frames.extend(hold(rest, moved, 30));
            let out = run(&rig, &frames, 240.0);
            SpringBoneSolver::compare_palettes_mm(&out, &out, &rig)
                .iter()
                .map(|m| m.max_displacement_mm)
                .fold(0.0, f64::max)
        };
        let teleport = displacement(Vec3::new(10.0, 0.0, 0.0));
        assert!(teleport < 0.01, "teleport moved the tails by {teleport} mm");
        let hop = displacement(Vec3::new(0.0, 0.15, 0.0));
        assert!(hop > 1.0, "a 0.15 m step must still bounce: {hop} mm");

        // In-place 180-deg yaw teleport must also carry springs without rotational whip.
        let rest = vec![Mat4::identity(); rig.canonical_bone_count];
        let flipped = RootPose {
            world_pos: Vec3::zero(),
            facing_yaw: std::f64::consts::PI,
            cb1_valid: true,
        };
        let mut yaw_frames = hold(rest.clone(), RootPose::identity(), 10);
        yaw_frames.extend(hold(rest, flipped, 30));
        let yaw_out = run(&rig, &yaw_frames, 240.0);
        let yaw_disp = SpringBoneSolver::compare_palettes_mm(&yaw_out, &yaw_out, &rig)
            .iter()
            .map(|m| m.max_displacement_mm)
            .fold(0.0, f64::max);
        assert!(yaw_disp < 0.01, "in-place yaw teleport whipped tails by {yaw_disp} mm");
    }

    #[test]
    fn intruding_capsule_wins_after_cone_clamp() {
        let mut rig = wm();
        let tail = Vec3(rig.joint_map()[&BREAST_L].rest_tail.unwrap());
        // Place a sphere collider directly on the rest tail so pushing out exceeds the small cone.
        rig.colliders = vec![CapsuleColliderSpec {
            name: "intruder".into(),
            group: "intruder".into(),
            bone: CHEST,
            p0_rest: tail.0,
            p1_rest: tail.0,
            radius: 0.05,
        }];
        for c in &mut rig.chains {
            c.collider_groups = vec!["intruder".into()];
            c.angle_limit_deg = 10.0;
            c.gravity = [0.0; 3];
        }
        let reach = 0.05 + rig.chains[0].radius;
        let frames = hold(
            vec![Mat4::identity(); rig.canonical_bone_count],
            RootPose::identity(),
            30,
        );
        let out = run(&rig, &frames, 240.0);
        let p = out.last().unwrap()[BREAST_L].transform_point(tail);
        let dist = p.sub(tail).len();
        assert!(
            dist > reach - 1e-4,
            "cone clamp pulled tail back inside intruding capsule: dist={dist} reach={reach}"
        );
    }

    #[test]
    fn animated_children_ride_the_chain() {
        let mut rig = wm();
        let mut child = rig.joint_map()[&BREAST_L].clone();
        child.id = 38;
        child.name = "Accessory".into();
        child.parent = Some(BREAST_L);
        rig.joints.push(child);
        let frames = motion(ProceduralMotion::Jump, 2.0, &rig);
        for palette in run(&rig, &frames, 120.0) {
            assert!(max_diff(&palette[38], &palette[BREAST_L]) < 1e-9);
        }
    }

    #[test]
    fn missing_tail_uses_child_pivot() {
        let mut rig = wm();
        // HairBack is a 2-bone chain [33, 34].
        let bones = rig.chains[2].bones.clone();
        assert_eq!(bones.len(), 2);
        let clear_tail = |rig: &mut RigSpec, bone: usize| {
            for j in rig.joints.iter_mut().filter(|j| j.id == bone) {
                j.rest_tail = None;
            }
        };
        clear_tail(&mut rig, bones[0]);
        let solver = SpringBoneSolver::new(rig.clone()).unwrap();
        let spring = solver.springs.iter().find(|s| s.bone == bones[0]).unwrap();
        assert_eq!(spring.tail, Vec3(rig.joint_map()[&bones[1]].rest_pivot));

        clear_tail(&mut rig, bones[1]);
        assert!(SpringBoneSolver::new(rig).is_err());
    }

    #[test]
    fn tip_scales_and_substep_count() {
        let mut rig = wm();
        // Test linear root->tip scaling on the 2-bone HairBack chain [33, 34].
        rig.chains.retain(|c| c.bones.len() == 2);
        for c in &mut rig.chains {
            c.omega_rad = 20.0;
            c.omega_tip_scale = 0.5;
        }
        let solver = SpringBoneSolver::new(rig).unwrap();
        assert!((solver.springs[0].omega - 20.0).abs() < 1e-12);
        assert!((solver.springs[1].omega - 10.0).abs() < 1e-12);
        assert_eq!(solver.substep_count(1.0 / 60.0, 120.0), 2);
        assert_eq!(solver.substep_count(1.0 / 60.0, 240.0), 4);
        // 20 rad/s over 1/30 s needs 3 substeps to keep omega * s within 0.3.
        assert_eq!(solver.substep_count(1.0 / 30.0, 1.0), 3);
        assert_eq!(solver.substep_count(0.25, 1000.0), MAX_SUBSTEPS);
    }

    #[test]
    fn step_rejects_bad_input() {
        let rig = wm();
        let palette = vec![Mat4::identity(); rig.canonical_bone_count];
        let root = RootPose::identity();
        let mut solver = SpringBoneSolver::new(rig).unwrap();
        solver.reset(&palette[1..], &root);
        assert!(solver.step(&palette[1..], &root, 0.01, 120.0).is_err());
        assert!(solver.step(&palette, &root, 0.0, 120.0).is_err());
        assert!(solver.step(&palette, &root, f64::NAN, 120.0).is_err());
        let mut bad = palette.clone();
        bad[3].r[0][0] = f64::NAN;
        assert!(solver.step(&bad, &root, 0.01, 120.0).is_err());
        assert!(solver.step(&palette, &root, 0.01, 120.0).is_ok());
    }

    #[test]
    fn scatter_remaps_parts() {
        let canonical: Vec<Mat4> = (0..10)
            .map(|i| Mat4::translation(Vec3::new(i as f64, 0.0, 0.0)))
            .collect();
        let map = |part_bone, canonical_bone| PartBoneMap {
            part_bone,
            canonical_bone,
        };
        let mut part = PartRemapSpec {
            part_id: 3,
            name: "hair".into(),
            bone_count: 3,
            attach_matrix: None,
            bone_map: vec![map(0, 7), map(2, 5)],
        };
        assert_eq!(
            SpringBoneSolver::scatter_to_part(&canonical, &part).unwrap(),
            [canonical[7], Mat4::identity(), canonical[5]]
        );

        // Row-major: 90 deg about Z, then a translation of (0, 2, 0).
        part.attach_matrix = Some([
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 2.0, 0.0, 1.0,
        ]);
        let out = SpringBoneSolver::scatter_to_part(&canonical, &part).unwrap();
        // The attachment comes first: (1,0,0) -> (0,3,0) -> (7,3,0).
        let p = out[0].transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!(p.sub(Vec3::new(7.0, 3.0, 0.0)).len() < 1e-12);
        // Unmapped part bone 1 inherits attach_matrix instead of snapping to Identity.
        let p_unmapped = out[1].transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!(p_unmapped.sub(Vec3::new(0.0, 3.0, 0.0)).len() < 1e-12);

        part.bone_map = vec![map(3, 0)];
        assert!(SpringBoneSolver::scatter_to_part(&canonical, &part).is_err());
        part.bone_map = vec![map(0, 10)];
        assert!(SpringBoneSolver::scatter_to_part(&canonical, &part).is_err());
    }
}
