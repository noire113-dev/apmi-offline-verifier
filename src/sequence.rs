//! Multi-frame Offline Physics + GPU Skinning + DX11 Sequence Renderer.
//!
//! Per-frame execution order:
//!   1. `MotionFrame` (`Recorded` APMR v1 / `GltfJumpSequence` / `GltfClip` / `Procedural` / `KeyPose`)
//!   2. CPU `SpringBoneSolver::step` (substepped e.g. 240 Hz in world space)
//!   3. Multi-part scatter (`PartRemapSpec`)
//!   4. GPU Pass 1 custom physics CS (strictly 1x/frame) + GPU Pass 2 skinning CS -> `output_vb0`
//!   5. Patch per-frame `vs-cb1` (`unity_ObjectToWorld` root jump/turn) & Face SDF `head_forward/right`
//!   6. Freeze pose -> execute AA render pass + GPU `run_ingame_post` -> save PNG + CSV metrics!

use crate::dlss::{DlssPreset, NgxDlssContext};
use crate::dx11::Dx11Renderer;
use crate::motion::{build_motion_frames, MotionFrame, MotionSpec, RecordedClip, RootPose};
use crate::pose::{PoseCatalog, PoseSolver};
use crate::rig::{NativeBoneMode, RigSpec};
use crate::skinning::{CustomPhysConfig, GpuSkinningPipeline, SkinnedTargetSpec};
use crate::springbone::SpringBoneSolver;
use crate::xmath::{Mat4, Vec3};
use crate::{
    apply_head_basis_to_cb0, patch_cb0_camera, render_prepared_frame_to_png, AaMode, CliOverrides,
    LightingPreset, PreparedDraw, SceneSpec, ShadowCmp, ShadowMode, TonemapMode,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use windows::Win32::Graphics::Direct3D11::*;

fn default_substep_hz() -> f64 {
    240.0
}
fn default_warmup() -> usize {
    30
}
fn default_true() -> bool {
    true
}
fn default_frame_pattern() -> String {
    "frame_{:04}.png".to_string()
}
fn default_one_usize() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RigSource {
    Preset { preset: String },
    Path { path: String },
    Inline(Box<RigSpec>),
}

impl RigSource {
    pub fn load(&self) -> Result<RigSpec> {
        match self {
            RigSource::Preset { preset } => RigSpec::from_preset(preset),
            RigSource::Path { path } => RigSpec::load_json(Path::new(path)),
            RigSource::Inline(spec) => {
                spec.validate()?;
                Ok((**spec).clone())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseSceneSpec {
    pub rig: RigSource,
    pub preset: String,
    #[serde(default)]
    pub poses_path: Option<String>,
    #[serde(default)]
    pub facing_yaw_deg: f64,
    #[serde(default)]
    pub use_pose_camera: bool,
    #[serde(default = "default_substep_hz")]
    pub substep_hz: f64,
    #[serde(default = "default_warmup")]
    pub warmup_frames: usize,
    #[serde(default)]
    pub native_mode: Option<NativeBoneMode>,
    #[serde(default)]
    pub physics_cs: Option<CustomPhysConfig>,
    #[serde(default = "default_true")]
    pub apply_root_to_cb1: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceSpec {
    pub rig: RigSource,
    pub motion: MotionSpec,
    #[serde(default = "default_substep_hz")]
    pub substep_hz: f64,
    #[serde(default = "default_warmup")]
    pub warmup_frames: usize,
    #[serde(default)]
    pub native_mode_override: Option<NativeBoneMode>,
    #[serde(default)]
    pub physics_cs: Option<CustomPhysConfig>,
    #[serde(default = "default_true")]
    pub apply_root_to_cb1: bool,
    #[serde(default)]
    pub camera_follow_root_y: bool,
    pub output_dir: String,
    #[serde(default = "default_frame_pattern")]
    pub frame_pattern: String,
    #[serde(default = "default_one_usize")]
    pub frame_step: usize,
    #[serde(default)]
    pub max_render_frames: Option<usize>,
    #[serde(default)]
    pub metrics_csv: Option<String>,
    #[serde(default)]
    pub export_palettes_apmr: Option<String>,
    #[serde(default)]
    pub compare_recorded_path: Option<String>,
}

fn format_frame_name(pattern: &str, frame_idx: usize) -> String {
    if pattern.contains("{:04}") {
        pattern.replace("{:04}", &format!("{frame_idx:04}"))
    } else if pattern.contains("{}") {
        pattern.replace("{}", &format!("{frame_idx:04}"))
    } else {
        format!("{pattern}_{frame_idx:04}.png")
    }
}

/// Apply relative world-space root delta (`world_pos` + `facing_yaw`) onto a Unity column-major
/// `vs-cb1` (`unity_ObjectToWorld` at `[0..16]`, `unity_WorldToObject` at `[16..32]`).
pub fn patch_vs_cb1_root(base_cb1: &[u8], base_root: &RootPose, cur_root: &RootPose) -> Vec<u8> {
    if base_cb1.len() < 64 {
        return base_cb1.to_vec();
    }
    let mut f: Vec<f32> = base_cb1
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // Load base O2W: register i holds column i of Unity's matrix, which is row i of the row-vector
    // Mat4, so the translation is floats 12..15 in both.
    let mut base_o2w = Mat4::identity();
    for row in 0..4 {
        for col in 0..4 {
            base_o2w.r[row][col] = f[row * 4 + col] as f64;
        }
    }

    let dyaw = cur_root.facing_yaw - base_root.facing_yaw;
    let dpos = cur_root.world_pos.sub(base_root.world_pos);
    let rot_y = Mat4::from_root(Vec3::zero(), dyaw);

    // Yaw about the world Y axis through the character's origin (after the base O2W, so a tilted or
    // non-uniformly scaled base neither leans nor shears), then move by the world delta.
    let mut new_o2w = base_o2w.mul(&rot_y);
    new_o2w.r[3][0] = base_o2w.r[3][0] + dpos.0[0];
    new_o2w.r[3][1] = base_o2w.r[3][1] + dpos.0[1];
    new_o2w.r[3][2] = base_o2w.r[3][2] + dpos.0[2];
    new_o2w.r[3][3] = 1.0;

    for row in 0..4 {
        for col in 0..4 {
            f[row * 4 + col] = new_o2w.r[row][col] as f32;
        }
    }
    if f.len() >= 32 {
        let w2o = new_o2w.affine_inverse().unwrap_or_else(|| new_o2w.rigid_inverse());
        for row in 0..4 {
            for col in 0..4 {
                f[16 + row * 4 + col] = w2o.r[row][col] as f32;
            }
        }
    }

    let mut out = Vec::with_capacity(base_cb1.len());
    for v in f {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if out.len() < base_cb1.len() {
        out.extend_from_slice(&base_cb1[out.len()..]);
    }
    out
}

/// Row-vector `unity_ObjectToWorld` of a `vs-cb1`.
fn load_o2w(cb1: &[u8]) -> Option<Mat4> {
    Mat4::from_bytes_le(cb1.get(..64)?).ok()?.first().copied()
}

/// Copy of `cb1` with `unity_ObjectToWorld` moved up by `dy` meters in world space.
fn raise_o2w(cb1: &[u8], dy: f64) -> Vec<u8> {
    let mut out = cb1.to_vec();
    if let Some(b) = out.get_mut(52..56) {
        let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) + dy as f32;
        b.copy_from_slice(&y.to_le_bytes());
    }
    out
}

/// Which way `HeadRight` (`cb0[2704]`) points relative to the character's +X in the dump. Without
/// data it is -X, like the fallback of `patch_cb0_lighting`.
fn head_right_sign(ps_cb0: Option<&[u8]>, base_o2w: Option<&Mat4>) -> f64 {
    let dumped = ps_cb0.and_then(|b| b.get(2704 * 16..2704 * 16 + 12)).map(|b| {
        let c = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        Vec3::from_f32_arr([c(0), c(4), c(8)])
    });
    match (dumped, base_o2w) {
        (Some(right), Some(o2w)) if right.dot(o2w.row3(0)) > 0.0 => 1.0,
        _ => -1.0,
    }
}

/// World-space `HeadForward` and `HeadRight` of a posed head bone.
fn head_basis_world(head: &Mat4, o2w: &Mat4, right_sign: f64) -> ([f32; 3], [f32; 3]) {
    let world = head.mul(o2w);
    let axis = |v: Vec3| world.transform_dir(v).normalize_or(v).to_f32_arr();
    (
        axis(Vec3::new(0.0, 0.0, 1.0)),
        axis(Vec3::new(right_sign, 0.0, 0.0)),
    )
}

/// Render a single static pose preset directly to `output_png`, using the same GPU skinning,
/// SpringBone warm-up, dynamic `vs-cb1`, and Face SDF head-basis pipeline as [`render_sequence`].
#[allow(clippy::too_many_arguments)]
pub fn render_single_pose(
    dx: &mut Dx11Renderer,
    dlss_ctx: &mut Option<NgxDlssContext>,
    scene: &SceneSpec,
    pose_spec: &PoseSceneSpec,
    output_png: &Path,
    cli: &CliOverrides,
    out_w: u32,
    out_h: u32,
    render_w: u32,
    render_h: u32,
    aa_mode: AaMode,
    tonemap_mode: TonemapMode,
    lighting_preset: Option<LightingPreset>,
    shadow_mode: ShadowMode,
    shadow_cmp: ShadowCmp,
    bloom_scale: f32,
    dlss_preset: DlssPreset,
    dlss_auto_exposure: bool,
    dlss_jitter_sign: f32,
    temporal_frames: u32,
    rt0_tex: &ID3D11Texture2D,
    rtv0: &ID3D11RenderTargetView,
    ds_tex: &ID3D11Texture2D,
    dsv: &ID3D11DepthStencilView,
    dss: &ID3D11DepthStencilState,
    clamp_samp: &ID3D11SamplerState,
    scene_uses_stencil: bool,
    prepared: &mut [PreparedDraw],
    max_ps_srvs: usize,
    max_vs_srvs: usize,
) -> Result<()> {
    let mut rig = pose_spec.rig.load().context("load pose.rig")?;
    if let Some(ov) = cli.native_mode.or(pose_spec.native_mode) {
        for c in &mut rig.chains {
            c.native_mode = ov;
        }
    }

    let catalog = PoseCatalog::load_or_builtin(
        cli.pose_file
            .as_deref()
            .or_else(|| pose_spec.poses_path.as_deref().map(Path::new)),
    )?;
    let pose_def = catalog.find(&pose_spec.preset)?;
    let pose_solver = PoseSolver::new(&rig);
    let base_palette = pose_solver.solve_palette(pose_def);
    let root = RootPose {
        world_pos: Vec3::zero(),
        facing_yaw: pose_spec.facing_yaw_deg.to_radians(),
        cb1_valid: true,
    };
    let identity_root = RootPose::identity();

    let mut target_specs: Vec<SkinnedTargetSpec> = Vec::new();
    let mut key_to_idx: HashMap<String, usize> = HashMap::new();
    let mut draw_target_map: Vec<Option<usize>> = Vec::with_capacity(scene.draws.len());

    for (di, draw) in scene.draws.iter().enumerate() {
        if let Some(ref weights_path) = draw.skin_weights {
            let rest_vb0 = draw
                .skin_rest_vb0
                .clone()
                .or_else(|| draw.vb0_path.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Draw {di} ({}): skin_weights requires skin_rest_vb0 or vb0_path",
                        draw.draw_id
                    )
                })?;
            let key = draw.skin_group.clone().unwrap_or_else(|| {
                format!(
                    "{}|{}|{:?}|{:?}|{:?}",
                    rest_vb0, weights_path, draw.skin_phys_mask, draw.skin_cs_hlsl, draw.skin_part_id
                )
            });
            let idx = if let Some(&existing) = key_to_idx.get(&key) {
                existing
            } else {
                let idx = target_specs.len();
                target_specs.push(SkinnedTargetSpec {
                    key: key.clone(),
                    rest_vb0_path: rest_vb0,
                    weights_path: weights_path.clone(),
                    weights_stride: draw.skin_weights_stride,
                    phys_mask_path: draw.skin_phys_mask.clone(),
                    pass2_hlsl: draw.skin_cs_hlsl.clone(),
                    part_id: draw.skin_part_id,
                });
                key_to_idx.insert(key, idx);
                idx
            };
            draw_target_map.push(Some(idx));
        } else {
            draw_target_map.push(None);
        }
    }

    let part_bone_counts: Vec<(u32, usize)> = rig
        .parts
        .iter()
        .map(|p| (p.part_id, p.bone_count))
        .collect();
    let mut gpu_pipe = GpuSkinningPipeline::new(
        dx,
        rig.canonical_bone_count,
        &part_bone_counts,
        pose_spec.physics_cs.clone(),
        &target_specs,
    )?;

    for (draw, maybe_tid) in prepared.iter_mut().zip(draw_target_map.iter()) {
        if let Some(tid) = *maybe_tid {
            draw.vb0 = gpu_pipe.output_vb0(tid).clone();
            draw.vb0_stride = 40;
            draw.base_vertex = 0;
        }
    }

    if pose_spec.apply_root_to_cb1 {
        for d in prepared.iter_mut() {
            if let Some(ref base) = d.vs_cb1_base {
                let dyn_cb = dx.create_dynamic_cb(base.len())?;
                dx.update_dynamic_cb(&dyn_cb, base)?;
                d.vs_cbs_static[1] = Some(dyn_cb.clone());
                d.vs_cb1_dyn = Some(dyn_cb);
            }
        }
    }

    let mut spring = SpringBoneSolver::new(rig.clone())?;
    spring.reset(&base_palette, &root);

    let mut part_palettes: HashMap<u32, Vec<Mat4>> = HashMap::new();
    let scatter_parts = |canonical: &[Mat4], out: &mut HashMap<u32, Vec<Mat4>>| -> Result<()> {
        out.clear();
        for p in &rig.parts {
            out.insert(p.part_id, SpringBoneSolver::scatter_to_part(canonical, p)?);
        }
        Ok(())
    };

    let dt = 1.0 / 60.0;
    let steps = pose_spec.warmup_frames.max(1);
    let mut solved = base_palette.clone();
    for step in 0..steps {
        solved = if pose_spec.warmup_frames == 0 {
            base_palette.clone()
        } else {
            spring.step(&base_palette, &root, dt, pose_spec.substep_hz)?
        };
        scatter_parts(&solved, &mut part_palettes)?;
        gpu_pipe.step_gpu_frame(
            dx,
            &solved,
            &part_palettes,
            dt as f32,
            step == 0,
            &root,
            rig.is_party,
            cli.phys_strength,
        )?;
    }

    for d in prepared.iter_mut() {
        let bound_cb1 = d.vs_cb1_base.as_ref().map(|base| {
            if pose_spec.apply_root_to_cb1 && pose_spec.facing_yaw_deg.abs() > 1e-9 {
                patch_vs_cb1_root(base, &identity_root, &root)
            } else {
                base.clone()
            }
        });
        if let (Some(cb1), Some(dyn_cb)) = (&bound_cb1, &d.vs_cb1_dyn) {
            dx.update_dynamic_cb(dyn_cb, cb1)?;
        }
        if d.uses_head_basis {
            if let (Some(hb), Some(ps_cb0)) = (rig.head_bone, &mut d.ps_cb0_base) {
                let o2w = bound_cb1
                    .as_deref()
                    .and_then(load_o2w)
                    .unwrap_or_else(|| root.to_mat4());
                let base_o2w = d.vs_cb1_base.as_deref().and_then(load_o2w);
                let sign = head_right_sign(d.ps_cb0_raw.as_deref(), base_o2w.as_ref());
                let (fwd, right) = head_basis_world(&solved[hb], &o2w, sign);
                apply_head_basis_to_cb0(ps_cb0, fwd, right);
            }
        }
    }

    if let Some(parent) = output_png.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    render_prepared_frame_to_png(
        dx,
        dlss_ctx,
        scene,
        output_png,
        out_w,
        out_h,
        render_w,
        render_h,
        aa_mode,
        tonemap_mode,
        lighting_preset,
        shadow_mode,
        shadow_cmp,
        bloom_scale,
        dlss_preset,
        dlss_auto_exposure,
        dlss_jitter_sign,
        temporal_frames,
        rt0_tex,
        rtv0,
        ds_tex,
        dsv,
        dss,
        clamp_samp,
        scene_uses_stencil,
        prepared,
        max_ps_srvs,
        max_vs_srvs,
    )?;
    println!(
        "POSE DONE: preset={} ({}) out={}",
        pose_def.id,
        pose_def.name,
        output_png.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn render_sequence(
    dx: &mut Dx11Renderer,
    dlss_ctx: &mut Option<NgxDlssContext>,
    scene: &SceneSpec,
    seq: &SequenceSpec,
    cli: &CliOverrides,
    out_w: u32,
    out_h: u32,
    render_w: u32,
    render_h: u32,
    aa_mode: AaMode,
    tonemap_mode: TonemapMode,
    lighting_preset: Option<LightingPreset>,
    shadow_mode: ShadowMode,
    shadow_cmp: ShadowCmp,
    bloom_scale: f32,
    dlss_preset: DlssPreset,
    dlss_auto_exposure: bool,
    dlss_jitter_sign: f32,
    temporal_frames: u32,
    rt0_tex: &ID3D11Texture2D,
    rtv0: &ID3D11RenderTargetView,
    ds_tex: &ID3D11Texture2D,
    dsv: &ID3D11DepthStencilView,
    dss: &ID3D11DepthStencilState,
    clamp_samp: &ID3D11SamplerState,
    scene_uses_stencil: bool,
    prepared: &mut [PreparedDraw],
    max_ps_srvs: usize,
    max_vs_srvs: usize,
) -> Result<()> {
    ensure!(seq.frame_step > 0, "sequence.frame_step must be >= 1");

    let mut rig = seq.rig.load().context("load sequence.rig")?;
    if let Some(ov) = cli.native_mode.or(seq.native_mode_override) {
        for c in &mut rig.chains {
            c.native_mode = ov;
        }
    }

    let motion_frames = build_motion_frames(&seq.motion, &rig).context("build sequence.motion")?;
    ensure!(!motion_frames.is_empty(), "sequence.motion produced 0 frames");

    // Deduplicate GPU skinning targets across Color + Outline draws via `skin_group` or (vb0, weights, mask, hlsl, part_id)
    let mut target_specs: Vec<SkinnedTargetSpec> = Vec::new();
    let mut key_to_idx: HashMap<String, usize> = HashMap::new();
    let mut draw_target_map: Vec<Option<usize>> = Vec::with_capacity(scene.draws.len());

    for (di, draw) in scene.draws.iter().enumerate() {
        if let Some(ref weights_path) = draw.skin_weights {
            let rest_vb0 = draw
                .skin_rest_vb0
                .clone()
                .or_else(|| draw.vb0_path.clone())
                .ok_or_else(|| anyhow::anyhow!("Draw {di} ({}): skin_weights requires skin_rest_vb0 or vb0_path", draw.draw_id))?;
            let key = draw.skin_group.clone().unwrap_or_else(|| {
                format!(
                    "{}|{}|{:?}|{:?}|{:?}",
                    rest_vb0, weights_path, draw.skin_phys_mask, draw.skin_cs_hlsl, draw.skin_part_id
                )
            });
            let idx = if let Some(&existing) = key_to_idx.get(&key) {
                existing
            } else {
                let idx = target_specs.len();
                target_specs.push(SkinnedTargetSpec {
                    key: key.clone(),
                    rest_vb0_path: rest_vb0,
                    weights_path: weights_path.clone(),
                    weights_stride: draw.skin_weights_stride,
                    phys_mask_path: draw.skin_phys_mask.clone(),
                    pass2_hlsl: draw.skin_cs_hlsl.clone(),
                    part_id: draw.skin_part_id,
                });
                key_to_idx.insert(key, idx);
                idx
            };
            draw_target_map.push(Some(idx));
        } else {
            draw_target_map.push(None);
        }
    }

    let part_bone_counts: Vec<(u32, usize)> = rig
        .parts
        .iter()
        .map(|p| (p.part_id, p.bone_count))
        .collect();
    let mut gpu_pipe = GpuSkinningPipeline::new(
        dx,
        rig.canonical_bone_count,
        &part_bone_counts,
        seq.physics_cs.clone(),
        &target_specs,
    )?;

    // Bind each skinned draw's VB0 directly to its GPU Pass-2 output buffer (zero readback!)
    for (draw, maybe_tid) in prepared.iter_mut().zip(draw_target_map.iter()) {
        if let Some(tid) = *maybe_tid {
            draw.vb0 = gpu_pipe.output_vb0(tid).clone();
            draw.vb0_stride = 40;
            draw.base_vertex = 0;
        }
    }

    // Create dynamic vs-cb1 buffers for draws when `apply_root_to_cb1` is enabled
    if seq.apply_root_to_cb1 {
        for d in prepared.iter_mut() {
            if let Some(ref base) = d.vs_cb1_base {
                let dyn_cb = dx.create_dynamic_cb(base.len())?;
                dx.update_dynamic_cb(&dyn_cb, base)?;
                d.vs_cbs_static[1] = Some(dyn_cb.clone());
                d.vs_cb1_dyn = Some(dyn_cb);
            }
        }
    }

    let mut solver = SpringBoneSolver::new(rig.clone())?;
    let base_frame = &motion_frames[0];
    let base_root = base_frame.root;
    solver.reset(&base_frame.palette, &base_root);

    let mut part_palettes: HashMap<u32, Vec<Mat4>> = HashMap::new();
    let scatter_parts = |canonical: &[Mat4], out: &mut HashMap<u32, Vec<Mat4>>| -> Result<()> {
        out.clear();
        for p in &rig.parts {
            out.insert(p.part_id, SpringBoneSolver::scatter_to_part(canonical, p)?);
        }
        Ok(())
    };

    // Warm-up frames at frame 0 pose so gravity sag & Pass-1 DHO settle with 0 frame-0 pop
    for w in 0..seq.warmup_frames {
        let solved = solver.step(&base_frame.palette, &base_root, base_frame.dt, seq.substep_hz)?;
        scatter_parts(&solved, &mut part_palettes)?;
        gpu_pipe.step_gpu_frame(
            dx,
            &solved,
            &part_palettes,
            base_frame.dt as f32,
            w == 0,
            &base_root,
            rig.is_party || base_frame.is_party,
            cli.phys_strength,
        )?;
    }

    let out_dir = PathBuf::from(&seq.output_dir);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("create sequence output_dir {}", out_dir.display()))?;

    let mut csv_writer: Option<BufWriter<File>> = if let Some(ref csv_path) = seq.metrics_csv {
        let p = PathBuf::from(csv_path);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(&p)?);
        write!(w, "frame,time_sec,dt,root_x,root_y,root_z,facing_yaw_deg")?;
        for c in &rig.chains {
            write!(w, ",{}_disp_mm", c.name)?;
        }
        writeln!(w)?;
        Some(w)
    } else {
        None
    };

    let joints = rig.joint_map();
    let mut solved_palettes_all: Vec<Vec<Mat4>> = Vec::with_capacity(motion_frames.len());
    let mut exported_frames: Vec<MotionFrame> = Vec::with_capacity(motion_frames.len());
    let mut rendered_count = 0usize;

    for (fi, frame) in motion_frames.iter().enumerate() {
        let solved = solver.step(&frame.palette, &frame.root, frame.dt, seq.substep_hz)?;
        scatter_parts(&solved, &mut part_palettes)?;

        // Advance GPU Pass 1 (once!) & Pass 2 (all skinned parts), then FREEZE pose for AA rendering!
        gpu_pipe.step_gpu_frame(
            dx,
            &solved,
            &part_palettes,
            frame.dt as f32,
            seq.warmup_frames == 0 && fi == 0,
            &frame.root,
            rig.is_party || frame.is_party,
            cli.phys_strength,
        )?;

        if let Some(ref mut w) = csv_writer {
            write!(
                w,
                "{},{:.5},{:.6},{:.5},{:.5},{:.5},{:.3}",
                fi,
                frame.time_sec,
                frame.dt,
                frame.root.world_pos.0[0],
                frame.root.world_pos.0[1],
                frame.root.world_pos.0[2],
                frame.root.facing_yaw.to_degrees()
            )?;
            let rmat = frame.root.to_mat4();
            for c in &rig.chains {
                let tip_bone = *c.bones.last().unwrap();
                let j = joints[&tip_bone];
                let tail = Vec3(j.rest_tail.unwrap_or(j.rest_pivot));
                let disp_mm = if let Some(parent) = j.parent {
                    let p_sol = solved[tip_bone].mul(&rmat).transform_point(tail);
                    let p_rig = solved[parent].mul(&rmat).transform_point(tail);
                    p_sol.sub(p_rig).len() * 1000.0
                } else {
                    0.0
                };
                write!(w, ",{disp_mm:.4}")?;
            }
            writeln!(w)?;
        }

        if seq.compare_recorded_path.is_some() || cli.compare_apmr.is_some() {
            solved_palettes_all.push(solved.clone());
        }
        if seq.export_palettes_apmr.is_some() {
            exported_frames.push(MotionFrame {
                dt: frame.dt,
                time_sec: frame.time_sec,
                root: frame.root,
                palette: solved.clone(),
                is_party: frame.is_party,
            });
        }

        let should_render = (fi % seq.frame_step == 0)
            && seq
                .max_render_frames
                .map_or(true, |max_n| rendered_count < max_n);
        if !should_render {
            continue;
        }

        // Update dynamic vs-cb1 (root jump arc & yaw) + optional camera Y follow + Face SDF head basis
        let root_dy = frame.root.world_pos.0[1] - base_root.world_pos.0[1];

        for d in prepared.iter_mut() {
            // The vs-cb1 this frame is drawn with.
            let bound_cb1 = d.vs_cb1_base.as_ref().map(|base| {
                if seq.apply_root_to_cb1 {
                    patch_vs_cb1_root(base, &base_root, &frame.root)
                } else {
                    base.clone()
                }
            });
            if let (Some(cb1), Some(dyn_cb)) = (&bound_cb1, &d.vs_cb1_dyn) {
                dx.update_dynamic_cb(dyn_cb, cb1)?;
            }
            if seq.camera_follow_root_y {
                if let (Some(cam), Some(base_cb1)) = (&scene.camera, &d.vs_cb1_base) {
                    // Follows the jump only: the base yaw stays, so turns remain visible.
                    let cam_cb1 = raise_o2w(base_cb1, root_dy);
                    if let Some(raw_vs) = &d.vs_cb0_raw {
                        d.vs_cb0_base = Some(patch_cb0_camera(raw_vs, &cam_cb1, cam, render_w, render_h)?);
                    }
                    if let Some(raw_ps) = &d.ps_cb0_raw {
                        d.ps_cb0_base = Some(patch_cb0_camera(raw_ps, &cam_cb1, cam, render_w, render_h)?);
                    }
                }
            }
            if d.uses_head_basis {
                if let (Some(hb), Some(ps_cb0)) = (rig.head_bone, &mut d.ps_cb0_base) {
                    // Same world as the lights in cb0: the drawn O2W, not the motion's own root.
                    let o2w = bound_cb1
                        .as_deref()
                        .and_then(load_o2w)
                        .unwrap_or_else(|| frame.root.to_mat4());
                    let base_o2w = d.vs_cb1_base.as_deref().and_then(load_o2w);
                    let sign = head_right_sign(d.ps_cb0_raw.as_deref(), base_o2w.as_ref());
                    let (fwd, right) = head_basis_world(&solved[hb], &o2w, sign);
                    apply_head_basis_to_cb0(ps_cb0, fwd, right);
                }
            }
        }

        let png_path = out_dir.join(format_frame_name(&seq.frame_pattern, fi));
        render_prepared_frame_to_png(
            dx,
            dlss_ctx,
            scene,
            &png_path,
            out_w,
            out_h,
            render_w,
            render_h,
            aa_mode,
            tonemap_mode,
            lighting_preset,
            shadow_mode,
            shadow_cmp,
            bloom_scale,
            dlss_preset,
            dlss_auto_exposure,
            dlss_jitter_sign,
            temporal_frames,
            rt0_tex,
            rtv0,
            ds_tex,
            dsv,
            dss,
            clamp_samp,
            scene_uses_stencil,
            prepared,
            max_ps_srvs,
            max_vs_srvs,
        )?;
        rendered_count += 1;
    }

    if let Some(mut w) = csv_writer {
        w.flush()?;
    }

    if let Some(ref export_path) = seq.export_palettes_apmr {
        let clip = RecordedClip {
            part_id: 1,
            bone_count: rig.canonical_bone_count,
            capacity: exported_frames.len().max(1),
            total_written: exported_frames.len() as u32,
            frames: exported_frames,
        };
        let bytes = clip.to_ring_bytes(clip.capacity, clip.total_written)?;
        let ep = PathBuf::from(export_path);
        if let Some(parent) = ep.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&ep, bytes).with_context(|| format!("write APMR {}", ep.display()))?;
        println!("EXPORTED APMR {} ({} frames)", ep.display(), clip.total_written);
    }

    let compare_path = cli
        .compare_apmr
        .as_deref()
        .map(|p| p.to_path_buf())
        .or_else(|| seq.compare_recorded_path.as_ref().map(PathBuf::from));
    if let Some(cp) = compare_path {
        let rec = RecordedClip::from_file_filtered(&cp, None, Some(rig.canonical_bone_count))?;
        let ref_palettes: Vec<Vec<Mat4>> = rec.frames.iter().map(|f| f.palette.clone()).collect();
        let metrics = SpringBoneSolver::compare_palettes_mm(&solved_palettes_all, &ref_palettes, &rig);
        println!("CALIBRATION vs {} ({} frames):", cp.display(), rec.frames.len());
        for m in metrics {
            println!(
                "  chain={:14} frames={} rms={:.3}mm max={:.3}mm peak_disp={:.3}mm",
                m.chain_name, m.frame_count, m.rms_error_mm, m.max_error_mm, m.max_displacement_mm
            );
        }
    }

    println!(
        "SEQUENCE DONE: simulated={} rendered={} out_dir={}",
        motion_frames.len(),
        rendered_count,
        out_dir.display()
    );
    if rendered_count == 0 {
        bail!("Sequence rendered 0 frames (check frame_step / max_render_frames)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(pos: [f64; 3], facing_yaw: f64) -> RootPose {
        RootPose {
            world_pos: Vec3(pos),
            facing_yaw,
            cb1_valid: true,
        }
    }

    /// O2W, W2O and one trailing register, as in a dumped `vs-cb1`.
    fn cb1(o2w: &Mat4) -> Vec<u8> {
        let mut bytes = Mat4::to_bytes_le(&[*o2w, o2w.affine_inverse().unwrap()]);
        bytes.extend_from_slice(&[7u8; 16]);
        bytes
    }

    /// Tilted, non-uniformly scaled and away from the origin.
    fn awkward_base() -> Mat4 {
        let mut m = Mat4::rot_about_pivot(Vec3::new(1.0, 0.2, 0.4), 0.5, Vec3::zero());
        for (row, s) in m.r.iter_mut().zip([1.1, 0.8, 1.4]) {
            for c in row.iter_mut() {
                *c *= s;
            }
        }
        m.mul(&Mat4::translation(Vec3::new(12.0, 3.0, -7.0)))
    }

    fn assert_vec(a: Vec3, b: Vec3) {
        assert!(a.sub(b).len() < 1e-5, "{a:?} != {b:?}");
    }

    #[test]
    fn cb1_root_translation_only_moves_the_position() {
        let base = cb1(&awkward_base());
        let out = patch_vs_cb1_root(&base, &root([1.0, 2.0, 3.0], 0.4), &root([1.5, 2.25, 2.0], 0.4));
        assert_eq!(out.len(), base.len());
        assert_eq!(out[..48], base[..48]);
        assert_eq!(out[128..], base[128..]);

        let (old, new) = (load_o2w(&base).unwrap(), load_o2w(&out).unwrap());
        assert_vec(new.row3(3).sub(old.row3(3)), Vec3::new(0.5, 0.25, -1.0));
        assert_eq!(new.r[3][3], 1.0);
        for row in 0..3 {
            assert_eq!(new.r[row][3], 0.0);
        }
    }

    #[test]
    fn cb1_root_yaw_turns_about_world_y() {
        let base_bytes = cb1(&awkward_base());
        let base = load_o2w(&base_bytes).unwrap();
        let origin = base.row3(3);
        let out = patch_vs_cb1_root(&base_bytes, &root([0.0; 3], 0.3), &root([0.0, 0.2, 0.0], 1.2));
        let new = load_o2w(&out).unwrap();
        let w2o = load_o2w(&out[64..]).unwrap();

        let turn = Mat4::from_root(Vec3::zero(), 0.9);
        for p in [
            Vec3::zero(),
            Vec3::new(0.1, 1.3, 0.2),
            Vec3::new(-0.4, 0.6, -0.3),
        ] {
            let offset = base.transform_point(p).sub(origin);
            let expected = turn
                .transform_dir(offset)
                .add(origin)
                .add(Vec3::new(0.0, 0.2, 0.0));
            assert_vec(new.transform_point(p), expected);
            assert_vec(w2o.transform_point(new.transform_point(p)), p);
        }
    }

    #[test]
    fn raise_o2w_is_vertical_in_world_space() {
        let base = cb1(&awkward_base());
        let out = raise_o2w(&base, 0.3);
        let p = Vec3::new(0.1, 1.3, 0.2);
        assert_vec(
            load_o2w(&out).unwrap().transform_point(p),
            load_o2w(&base)
                .unwrap()
                .transform_point(p)
                .add(Vec3::new(0.0, 0.3, 0.0)),
        );
        assert!(raise_o2w(&[], 0.3).is_empty());
    }

    #[test]
    fn head_right_keeps_the_dumped_direction() {
        let o2w = Mat4::from_root(Vec3::new(5.0, 0.0, 2.0), 0.7);
        let cb0 = |right: Vec3| {
            let mut b = vec![0u8; 2705 * 16];
            for (i, c) in right.to_f32_arr().iter().enumerate() {
                b[2704 * 16 + i * 4..2704 * 16 + i * 4 + 4].copy_from_slice(&c.to_le_bytes());
            }
            b
        };
        let x = o2w.row3(0);
        for (right, sign) in [(x, 1.0), (x.mul_scalar(-1.0), -1.0), (Vec3::zero(), -1.0)] {
            assert_eq!(head_right_sign(Some(&cb0(right)), Some(&o2w)), sign);
        }
        assert_eq!(head_right_sign(None, Some(&o2w)), -1.0);

        let (fwd, right) = head_basis_world(&Mat4::identity(), &o2w, -1.0);
        assert_vec(Vec3::from_f32_arr(fwd), o2w.row3(2));
        assert_vec(Vec3::from_f32_arr(right), x.mul_scalar(-1.0));
    }
}
