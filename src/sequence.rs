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
use crate::FrameOutput;
use crate::motion::{
    build_motion_frames, MotionFrame, MotionSpec, RecordedClip, RootPose, APMR_MAX_BONES,
};
use crate::pose::{PoseCatalog, PoseSolver};
use crate::rig::{NativeBoneMode, RigSpec};
use crate::skinning::{CustomPhysConfig, GpuSkinningPipeline, SkinnedTargetSpec};
use crate::springbone::SpringBoneSolver;
use crate::xmath::{Mat4, Vec3};
use crate::{
    apply_head_basis_to_cb0, normalized_path_key, patch_cb0_camera, patch_ps_cb0_camera,
    rebuild_input_layout_for_vb0_40, render_prepared_frame_to_png, render_static_or_pose_outputs,
    AaMode, CliOverrides, PreparedDraw, SceneSpec, TonemapMode,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use windows::Win32::Graphics::Direct3D11::*;

#[path = "pose_frame.rs"]
mod pose_frame;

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
    #[serde(default)]
    pub use_pose_camera: bool,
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
    #[serde(default)]
    pub compare_part_id: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct FramePlaceholder {
    zero_pad: bool,
    width: usize,
}

enum PatternPart<'a> {
    Literal(&'a str),
    Placeholder(FramePlaceholder),
}

fn parse_frame_pattern<'a>(pattern: &'a str) -> Result<Vec<PatternPart<'a>>> {
    let trimmed = pattern.trim();
    ensure!(
        !trimmed.is_empty(),
        "frame_pattern '{}' must not be empty",
        pattern
    );
    ensure!(
        trimmed != "." && trimmed != ".." && !trimmed.starts_with('.'),
        "frame_pattern '{}' must not be a dot directory reference or start with '.'",
        pattern
    );
    ensure!(
        !pattern.contains('/') && !pattern.contains('\\'),
        "frame_pattern '{}' must be a bare filename without path separators",
        pattern
    );
    ensure!(
        !pattern.contains(".."),
        "frame_pattern '{}' must not contain parent traversal ('..')",
        pattern
    );

    let mut parts: Vec<PatternPart<'a>> = Vec::new();
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    let mut lit_start = 0usize;
    let mut replaced = false;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(rel_end) = pattern[i + 1..].find('}') {
                let spec = &pattern[i + 1..i + 1 + rel_end];
                let parsed = if spec.is_empty() {
                    Some(FramePlaceholder {
                        zero_pad: true,
                        width: 4,
                    })
                } else if let Some(fmt_spec) = spec.strip_prefix(':') {
                    let (zero_pad, digits) = match fmt_spec.strip_prefix('0') {
                        Some(rest) if !rest.is_empty() => (true, rest),
                        _ => (false, fmt_spec),
                    };
                    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                        let width: usize = digits.parse().with_context(|| {
                            format!("invalid width in frame_pattern '{}'", pattern)
                        })?;
                        ensure!(
                            (1..=32).contains(&width),
                            "frame_pattern '{}' width {} out of range (1..=32)",
                            pattern,
                            width
                        );
                        Some(FramePlaceholder { zero_pad, width })
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ph) = parsed {
                    if i > lit_start {
                        parts.push(PatternPart::Literal(&pattern[lit_start..i]));
                    }
                    parts.push(PatternPart::Placeholder(ph));
                    replaced = true;
                    i += rel_end + 2;
                    lit_start = i;
                    continue;
                }
            }
        }
        let ch = pattern[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    if lit_start < pattern.len() {
        parts.push(PatternPart::Literal(&pattern[lit_start..]));
    }
    if !replaced {
        parts.clear();
        parts.push(PatternPart::Literal(pattern));
        parts.push(PatternPart::Literal("_"));
        parts.push(PatternPart::Placeholder(FramePlaceholder {
            zero_pad: true,
            width: 4,
        }));
        parts.push(PatternPart::Literal(".png"));
    }
    Ok(parts)
}

fn is_windows_reserved_device_name(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or(name).trim_end();
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "COM\u{00B9}"
            | "COM\u{00B2}"
            | "COM\u{00B3}"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
            | "LPT\u{00B9}"
            | "LPT\u{00B2}"
            | "LPT\u{00B3}"
    )
}

fn validate_frame_filename(pattern: &str, out: &str) -> Result<()> {
    ensure!(
        !out.trim().is_empty(),
        "frame_pattern '{}' formatted to an empty filename",
        pattern
    );
    ensure!(
        out == out.trim() && !out.ends_with('.'),
        "frame_pattern '{}' produced filename '{}' with illegal leading/trailing whitespace or trailing dot",
        pattern,
        out
    );
    ensure!(
        out != "." && out != ".." && !out.contains(".."),
        "frame_pattern '{}' produced path-traversal filename '{}'",
        pattern,
        out
    );
    ensure!(
        !out.contains('/') && !out.contains('\\'),
        "frame_pattern '{}' produced illegal path separator in output filename '{}'",
        pattern,
        out
    );
    ensure!(
        !out.contains(':'),
        "frame_pattern '{}' produced illegal ':' in output filename '{}'",
        pattern,
        out
    );
    ensure!(
        !out.chars()
            .any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '|' | '?' | '*')),
        "frame_pattern '{}' produced illegal character in output filename '{}'",
        pattern,
        out
    );
    ensure!(
        !is_windows_reserved_device_name(out),
        "frame_pattern '{}' produced reserved device filename '{}'",
        pattern,
        out
    );
    let p = Path::new(out);
    let mut comps = p.components();
    ensure!(
        matches!(
            (comps.next(), comps.next()),
            (Some(std::path::Component::Normal(_)), None)
        ),
        "frame_pattern '{}' did not produce a single normal filename ('{}')",
        pattern,
        out
    );
    ensure!(
        p.file_stem().is_some_and(|s| !s.is_empty())
            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")),
        "frame_pattern '{}' must format to a '.png' filename (got '{}')",
        pattern,
        out
    );
    Ok(())
}

fn format_from_parts(parts: &[PatternPart<'_>], frame_idx: usize) -> String {
    let mut out = String::new();
    for part in parts {
        match *part {
            PatternPart::Literal(s) => out.push_str(s),
            PatternPart::Placeholder(ph) => {
                let width = ph.width;
                if ph.zero_pad {
                    out.push_str(&format!("{frame_idx:0width$}"));
                } else {
                    out.push_str(&format!("{frame_idx:width$}"));
                }
            }
        }
    }
    out
}

pub(crate) fn format_frame_name(pattern: &str, frame_idx: usize) -> Result<String> {
    let parts = parse_frame_pattern(pattern)?;
    let out = format_from_parts(&parts, frame_idx);
    validate_frame_filename(pattern, &out)?;
    Ok(out)
}

/// If `filename` could be produced by `format_frame_name(pattern, fi)` for some non-negative
/// `fi`, returns `Ok(Some(fi))`. Comparison is case-insensitive on Windows.
fn match_frame_pattern_index(pattern: &str, filename: &str) -> Result<Option<usize>> {
    let parts = parse_frame_pattern(pattern)?;
    let norm = |s: &str| {
        if cfg!(windows) {
            s.to_lowercase()
        } else {
            s.to_string()
        }
    };
    let mut prefix = String::new();
    let mut first_ph: Option<FramePlaceholder> = None;
    for part in &parts {
        match *part {
            PatternPart::Literal(s) => prefix.push_str(s),
            PatternPart::Placeholder(ph) => {
                first_ph = Some(ph);
                break;
            }
        }
    }
    let Some(ph) = first_ph else {
        return Ok(None);
    };
    let target = norm(filename);
    let norm_prefix = norm(&prefix);
    let Some(mut rest) = target.strip_prefix(&norm_prefix) else {
        return Ok(None);
    };
    if !ph.zero_pad {
        let mut skipped = 0usize;
        while skipped + 1 < ph.width {
            if let Some(next) = rest.strip_prefix(' ') {
                rest = next;
                skipped += 1;
            } else {
                break;
            }
        }
    }
    let digit_len = rest
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count()
        .min(64);
    for len in 1..=digit_len {
        if let Ok(fi) = rest[..len].parse::<usize>() {
            let candidate = format_from_parts(&parts, fi);
            if norm(&candidate) == target {
                return Ok(Some(fi));
            }
        }
    }
    Ok(None)
}

/// Returns `true` when `candidate` resolves inside `seq.output_dir` (by normalized path key or
/// Windows directory file identity) and matches an actual rendered frame filename for
/// `(seq.frame_pattern, seq.frame_step, seq.max_render_frames)`.
pub(crate) fn path_matches_sequence_frame(seq: &SequenceSpec, candidate: &Path) -> Result<bool> {
    if seq.frame_step == 0 || seq.output_dir.trim().is_empty() {
        return Ok(false);
    }
    let out_dir = Path::new(&seq.output_dir);
    let out_dir_key = normalized_path_key(out_dir);
    let cand_key = normalized_path_key(candidate);
    let prefix = if out_dir_key.ends_with('\\') {
        out_dir_key
    } else {
        format!("{out_dir_key}\\")
    };
    let rel_owned: String;
    let rel: &str = if let Some(r) = cand_key.strip_prefix(&prefix) {
        if r.is_empty() || r.contains('\\') || r.contains('/') {
            return Ok(false);
        }
        r
    } else if let (Some(parent), Some(fname)) = (
        candidate.parent().filter(|p| !p.as_os_str().is_empty()),
        candidate.file_name().and_then(|s| s.to_str()),
    ) {
        let dir_fid = crate::output::file_identity_key(out_dir);
        let par_fid = crate::output::file_identity_key(parent);
        if dir_fid.is_some() && dir_fid == par_fid {
            rel_owned = fname.to_string();
            &rel_owned
        } else {
            return Ok(false);
        }
    } else {
        return Ok(false);
    };
    let Some(fi) = match_frame_pattern_index(&seq.frame_pattern, rel)? else {
        return Ok(false);
    };
    if fi % seq.frame_step != 0 {
        return Ok(false);
    }
    let rendered_slot = fi / seq.frame_step;
    Ok(seq
        .max_render_frames
        .map_or(true, |max_n| rendered_slot < max_n))
}

fn is_affine_mat4_f32(m: &[f32]) -> bool {
    if m.len() < 16 || !m[..16].iter().all(|v| v.is_finite()) {
        return false;
    }
    let last_col_ok =
        m[3].abs() < 1e-3 && m[7].abs() < 1e-3 && m[11].abs() < 1e-3 && (m[15] - 1.0).abs() < 1e-2;
    let upper_energy = m[0] * m[0]
        + m[1] * m[1]
        + m[2] * m[2]
        + m[4] * m[4]
        + m[5] * m[5]
        + m[6] * m[6]
        + m[8] * m[8]
        + m[9] * m[9]
        + m[10] * m[10];
    last_col_ok && upper_energy > 1e-6
}

/// Apply relative world-space root delta (`world_pos` + `facing_yaw`) onto a Unity column-major
/// `vs-cb1` (`unity_ObjectToWorld` at `[0..16]`, `unity_WorldToObject` at `[16..32]`, and optional
/// previous-frame O2W matrix at `[32..48]` / bytes `128..192`).
/// Respects `cb1_valid` and maps motion displacement through `base_o2w`'s heading & scale to avoid
/// moonwalking on yawed or scaled base transforms.
pub fn patch_vs_cb1_root(base_cb1: &[u8], base_root: &RootPose, cur_root: &RootPose) -> Vec<u8> {
    if base_cb1.len() < 64 || !base_root.cb1_valid || !cur_root.cb1_valid {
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

    // Express displacement in the character's initial local frame (`-base_root.facing_yaw`), then
    // transform by `base_o2w`'s linear basis so yawed/scaled dumps translate along their own heading
    // and stride scale instead of moonwalking sideways.
    let dpos_local = Mat4::from_root(Vec3::zero(), -base_root.facing_yaw).transform_dir(dpos);
    let dpos_world = base_o2w.transform_dir(dpos_local);

    // Yaw about the world Y axis through the character's origin (after the base O2W, so a tilted or
    // non-uniformly scaled base neither leans nor shears), then move by the aligned world delta.
    let mut new_o2w = base_o2w.mul(&rot_y);
    new_o2w.r[3][0] = base_o2w.r[3][0] + dpos_world.0[0];
    new_o2w.r[3][1] = base_o2w.r[3][1] + dpos_world.0[1];
    new_o2w.r[3][2] = base_o2w.r[3][2] + dpos_world.0[2];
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
    if f.len() >= 48 && is_affine_mat4_f32(&f[32..48]) {
        for row in 0..4 {
            for col in 0..4 {
                f[32 + row * 4 + col] = new_o2w.r[row][col] as f32;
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

/// World-space `HeadForward` and `HeadRight` of a posed head bone, Gram-Schmidt
/// orthogonalized so non-uniform `o2w` scale never skews Face SDF shadows.
fn head_basis_world(head: &Mat4, o2w: &Mat4, right_sign: f64) -> ([f32; 3], [f32; 3]) {
    let world = head.mul(o2w);
    let fwd = world
        .transform_dir(Vec3::new(0.0, 0.0, 1.0))
        .normalize_or(Vec3::new(0.0, 0.0, 1.0));
    let raw_right = world
        .transform_dir(Vec3::new(right_sign, 0.0, 0.0))
        .normalize_or(Vec3::new(right_sign, 0.0, 0.0));
    let ortho_right = raw_right.sub(fwd.mul_scalar(raw_right.dot(fwd)));
    let right = ortho_right.normalize_or(raw_right);
    (fwd.to_f32_arr(), right.to_f32_arr())
}

fn resolve_head_bone(rig: &RigSpec, palette_len: usize) -> Option<usize> {
    rig.head_bone
        .or_else(|| {
            rig.joints
                .iter()
                .find(|j| j.name.eq_ignore_ascii_case("Head"))
                .map(|j| j.id)
        })
        .filter(|&hb| hb < palette_len)
}

fn apply_draw_head_basis(
    d: &mut PreparedDraw,
    scene: &SceneSpec,
    rig: &RigSpec,
    solved: &[Mat4],
    bound_cb1: Option<&[u8]>,
    root: &RootPose,
) {
    if !d.uses_head_basis {
        return;
    }
    let Some(ps_cb0) = &mut d.ps_cb0_base else {
        return;
    };
    let explicit_fwd = scene.lighting.as_ref().and_then(|l| l.head_forward);
    let explicit_right = scene.lighting.as_ref().and_then(|l| l.head_right);
    let hb = resolve_head_bone(rig, solved.len());

    let computed = hb.map(|idx| {
        let o2w = bound_cb1
            .as_deref()
            .and_then(load_o2w)
            .unwrap_or_else(|| root.to_mat4());
        let base_o2w = d.vs_cb1_base.as_deref().and_then(load_o2w);
        let sign = head_right_sign(d.ps_cb0_raw.as_deref(), base_o2w.as_ref());
        head_basis_world(&solved[idx], &o2w, sign)
    });

    let read_reg3 = |buf: &[u8], reg: usize| -> Option<[f32; 3]> {
        let b = buf.get(reg * 16..reg * 16 + 12)?;
        let c = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        Some([c(0), c(4), c(8)])
    };

    match (explicit_fwd, explicit_right, computed) {
        (Some(fwd), Some(right), _) => apply_head_basis_to_cb0(ps_cb0, fwd, right),
        (Some(fwd), None, Some((_, right))) => apply_head_basis_to_cb0(ps_cb0, fwd, right),
        (None, Some(right), Some((fwd, _))) => apply_head_basis_to_cb0(ps_cb0, fwd, right),
        (None, None, Some((fwd, right))) => apply_head_basis_to_cb0(ps_cb0, fwd, right),
        (Some(fwd), None, None) => {
            let right = read_reg3(ps_cb0, 2704).unwrap_or([-1.0, 0.0, 0.0]);
            apply_head_basis_to_cb0(ps_cb0, fwd, right);
        }
        (None, Some(right), None) => {
            let fwd = read_reg3(ps_cb0, 2703).unwrap_or([0.0, 0.0, 1.0]);
            apply_head_basis_to_cb0(ps_cb0, fwd, right);
        }
        (None, None, None) => {}
    }
}

fn paths_equivalent(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn opt_paths_equivalent(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(sa), Some(sb)) => paths_equivalent(sa, sb),
        _ => false,
    }
}

pub(crate) fn collect_skinned_targets(
    scene: &SceneSpec,
) -> Result<(Vec<SkinnedTargetSpec>, Vec<Option<usize>>)> {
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
                    "{}|{}|{:?}|{:?}|{:?}|{:?}",
                    rest_vb0,
                    weights_path,
                    draw.skin_weights_stride,
                    draw.skin_phys_mask,
                    draw.skin_cs_hlsl,
                    draw.skin_part_id
                )
            });
            let idx = if let Some(&existing) = key_to_idx.get(&key) {
                let prev = &target_specs[existing];
                if let Some(ref grp) = draw.skin_group {
                    ensure!(
                        paths_equivalent(&prev.rest_vb0_path, &rest_vb0),
                        "Draw {di} ({}): skin_group '{}' rest_vb0 mismatch ('{}' vs '{}')",
                        draw.draw_id,
                        grp,
                        rest_vb0,
                        prev.rest_vb0_path
                    );
                    ensure!(
                        paths_equivalent(&prev.weights_path, weights_path),
                        "Draw {di} ({}): skin_group '{}' skin_weights mismatch ('{}' vs '{}')",
                        draw.draw_id,
                        grp,
                        weights_path,
                        prev.weights_path
                    );
                    ensure!(
                        prev.weights_stride == draw.skin_weights_stride,
                        "Draw {di} ({}): skin_group '{}' skin_weights_stride mismatch ({:?} vs {:?})",
                        draw.draw_id,
                        grp,
                        draw.skin_weights_stride,
                        prev.weights_stride
                    );
                    ensure!(
                        opt_paths_equivalent(
                            prev.phys_mask_path.as_deref(),
                            draw.skin_phys_mask.as_deref()
                        ),
                        "Draw {di} ({}): skin_group '{}' skin_phys_mask mismatch ({:?} vs {:?})",
                        draw.draw_id,
                        grp,
                        draw.skin_phys_mask,
                        prev.phys_mask_path
                    );
                    ensure!(
                        opt_paths_equivalent(
                            prev.pass2_hlsl.as_deref(),
                            draw.skin_cs_hlsl.as_deref()
                        ),
                        "Draw {di} ({}): skin_group '{}' skin_cs_hlsl mismatch ({:?} vs {:?})",
                        draw.draw_id,
                        grp,
                        draw.skin_cs_hlsl,
                        prev.pass2_hlsl
                    );
                    ensure!(
                        prev.part_id == draw.skin_part_id,
                        "Draw {di} ({}): skin_group '{}' skin_part_id mismatch ({:?} vs {:?})",
                        draw.draw_id,
                        grp,
                        draw.skin_part_id,
                        prev.part_id
                    );
                }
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

    Ok((target_specs, draw_target_map))
}

fn path_key_prefix(key: &str) -> String {
    if key.ends_with('\\') {
        key.to_string()
    } else {
        format!("{key}\\")
    }
}

/// Validate sequence frame limits and output/input path aliasing BEFORE creating files,
/// running simulation, or writing APMR exports (prevents `export_palettes_apmr`, `metrics_csv`,
/// and expanded sequence frames under `output_dir` from colliding with each other or overwriting
/// `compare_recorded_path` / `--compare-apmr` / recorded or other motion/rig/physics inputs,
/// and rejects `max_render_frames == Some(0)`).
pub(crate) fn validate_sequence_paths(
    seq: &SequenceSpec,
    cli_compare_apmr: Option<&Path>,
) -> Result<()> {
    ensure!(seq.frame_step > 0, "sequence.frame_step must be >= 1");
    ensure!(
        seq.max_render_frames != Some(0),
        "sequence.max_render_frames must be >= 1 (got 0)"
    );
    ensure!(
        !seq.output_dir.trim().is_empty(),
        "sequence.output_dir must not be empty"
    );
    let _ = format_frame_name(&seq.frame_pattern, 0)?;

    let out_dir_key = normalized_path_key(Path::new(&seq.output_dir));

    let compare_path: Option<PathBuf> = cli_compare_apmr
        .map(Path::to_path_buf)
        .or_else(|| seq.compare_recorded_path.as_ref().map(PathBuf::from));
    let recorded_input: Option<&str> = match &seq.motion {
        MotionSpec::Recorded { path, .. } => Some(path.as_str()),
        _ => None,
    };

    // Collect additional sequence input files so no output (sidecar or rendered frame) can
    // overwrite them or collide with `output_dir`.
    let mut other_inputs: Vec<(&str, PathBuf)> = Vec::new();
    if let RigSource::Path { ref path } = seq.rig {
        if !path.trim().is_empty() {
            other_inputs.push(("rig input", PathBuf::from(path)));
        }
    }
    if let Some(ref pcs) = seq.physics_cs {
        if !pcs.pass1_hlsl.trim().is_empty() {
            other_inputs.push(("physics_cs input", PathBuf::from(&pcs.pass1_hlsl)));
        }
    }
    match &seq.motion {
        MotionSpec::KeyPose { frames, .. } => {
            for kf in frames {
                if let Some(ref p) = kf.palette_path {
                    if !p.trim().is_empty() {
                        other_inputs.push(("key_pose palette input", PathBuf::from(p)));
                    }
                }
            }
        }
        MotionSpec::StaticDump { cs_t2_path, .. } if !cs_t2_path.trim().is_empty() => {
            other_inputs.push(("static_dump input", PathBuf::from(cs_t2_path)));
        }
        MotionSpec::GltfClip { gltf_path, .. } if !gltf_path.trim().is_empty() => {
            other_inputs.push(("gltf motion input", PathBuf::from(gltf_path)));
        }
        MotionSpec::GltfJumpSequence { config } if !config.gltf_path.trim().is_empty() => {
            other_inputs.push(("gltf jump motion input", PathBuf::from(&config.gltf_path)));
        }
        MotionSpec::PosePreset {
            poses_path: Some(p),
            ..
        } if !p.trim().is_empty() => {
            other_inputs.push(("poses_path input", PathBuf::from(p)));
        }
        _ => {}
    }

    let check_against_output_dir = |label: &str, path: &Path| -> Result<()> {
        let key = normalized_path_key(path);
        ensure!(
            key != out_dir_key,
            "{label} ('{}') aliases sequence.output_dir ('{}')",
            path.display(),
            seq.output_dir
        );
        ensure!(
            !out_dir_key.starts_with(&path_key_prefix(&key)),
            "sequence.output_dir ('{}') cannot be created inside file path {label} ('{}')",
            seq.output_dir,
            path.display()
        );
        ensure!(
            !path_matches_sequence_frame(seq, path)?,
            "{label} ('{}') collides with sequence frame output under '{}' (pattern '{}')",
            path.display(),
            seq.output_dir,
            seq.frame_pattern
        );
        Ok(())
    };

    if let Some(ref cp) = compare_path {
        if !cp.as_os_str().is_empty() {
            check_against_output_dir("comparison reference", cp)?;
        }
    }
    if let Some(rec) = recorded_input {
        if !rec.trim().is_empty() {
            check_against_output_dir("recorded motion input", Path::new(rec))?;
        }
    }
    for (label, p) in &other_inputs {
        check_against_output_dir(label, p)?;
    }

    if let Some(ref export_str) = seq.export_palettes_apmr {
        if !export_str.trim().is_empty() {
            let export_path = Path::new(export_str);
            let export_key = normalized_path_key(export_path);
            check_against_output_dir("sequence.export_palettes_apmr", export_path)?;
            if let Some(ref cp) = compare_path {
                ensure!(
                    normalized_path_key(cp) != export_key,
                    "sequence.export_palettes_apmr ('{}') aliases comparison reference ('{}'); refusing to overwrite comparison input",
                    export_str,
                    cp.display()
                );
            }
            if let Some(rec) = recorded_input {
                ensure!(
                    normalized_path_key(Path::new(rec)) != export_key,
                    "sequence.export_palettes_apmr ('{}') aliases recorded motion input ('{}'); refusing to overwrite input",
                    export_str,
                    rec
                );
            }
            for (label, p) in &other_inputs {
                ensure!(
                    normalized_path_key(p) != export_key,
                    "sequence.export_palettes_apmr ('{}') aliases {label} ('{}'); refusing to overwrite input",
                    export_str,
                    p.display()
                );
            }
            if let Some(ref csv_str) = seq.metrics_csv {
                if !csv_str.trim().is_empty() {
                    ensure!(
                        normalized_path_key(Path::new(csv_str)) != export_key,
                        "sequence.export_palettes_apmr ('{}') aliases sequence.metrics_csv ('{}')",
                        export_str,
                        csv_str
                    );
                }
            }
        }
    }

    if let Some(ref csv_str) = seq.metrics_csv {
        if !csv_str.trim().is_empty() {
            let csv_path = Path::new(csv_str);
            let csv_key = normalized_path_key(csv_path);
            check_against_output_dir("sequence.metrics_csv", csv_path)?;
            if let Some(ref cp) = compare_path {
                ensure!(
                    normalized_path_key(cp) != csv_key,
                    "sequence.metrics_csv ('{}') aliases comparison reference ('{}'); refusing to overwrite input",
                    csv_str,
                    cp.display()
                );
            }
            if let Some(rec) = recorded_input {
                ensure!(
                    normalized_path_key(Path::new(rec)) != csv_key,
                    "sequence.metrics_csv ('{}') aliases recorded motion input ('{}'); refusing to overwrite input",
                    csv_str,
                    rec
                );
            }
            for (label, p) in &other_inputs {
                ensure!(
                    normalized_path_key(p) != csv_key,
                    "sequence.metrics_csv ('{}') aliases {label} ('{}'); refusing to overwrite input",
                    csv_str,
                    p.display()
                );
            }
        }
    }

    Ok(())
}

/// Select the baseline `RootPose` for `vs-cb1` root delta patching in [`render_sequence`].
/// - `MotionSpec::PosePreset`: uses `RootPose::identity()` (matching `render_single_pose` and
///   `pose_frame::fit_builtin`) so `facing_yaw_deg` actually rotates the character instead of
///   canceling to `dyaw = 0`.
/// - Recorded / other motions: picks the first valid captured root (falling back to
///   `frames[0].render_root()`) so an invalid frame-0 CB1 never freezes the clip.
pub(crate) fn select_sequence_base_root(motion: &MotionSpec, frames: &[MotionFrame]) -> RootPose {
    if matches!(motion, MotionSpec::PosePreset { .. }) {
        return RootPose::identity();
    }
    frames
        .iter()
        .find(|f| f.root.cb1_valid)
        .map(|f| f.root)
        .unwrap_or_else(|| frames[0].render_root())
}

/// Compute the `vb0_byte_offset` for binding a skinned `out_vb0` (always 40 B/vertex in
/// `rest_vb0` source order) in [`bind_skinned_targets`]:
/// - Non-shared-dump VB0 (explicit replacement `vb0_path` or standalone `skin_rest_vb0` whose path
///   differs from `disc.vb0`, even if its vertex count happens to match): `0`.
/// - Zero offset or vertex-count mismatch: `0`.
/// - Shared dump VB0 (`vb0_is_shared_dump == true`, `old_byte_offset > 0`, matching vertex count):
///   preserve the vertex offset in 40 B/vertex units (`(old_byte_offset / old_stride) * 40`),
///   rejecting misaligned or out-of-range offsets instead of silently zeroing `vb0_byte_offset` (`M20`).
pub(crate) fn resolve_skinned_vb0_byte_offset(
    draw_id: &str,
    old_byte_offset: u32,
    old_stride: u32,
    old_vb0_byte_width: u32,
    skinned_vertex_count: u32,
    vb0_is_shared_dump: bool,
) -> Result<u32> {
    if !vb0_is_shared_dump || old_byte_offset == 0 {
        return Ok(0);
    }
    ensure!(
        old_stride > 0,
        "Draw {draw_id}: invalid vb0_stride 0 with nonzero vb0_byte_offset {old_byte_offset}"
    );
    let old_vtx_count = old_vb0_byte_width / old_stride;
    if old_vb0_byte_width % old_stride != 0 || old_vtx_count != skinned_vertex_count {
        return Ok(0);
    }
    ensure!(
        old_byte_offset % old_stride == 0,
        "Draw {draw_id}: shared skinned vb0_byte_offset ({old_byte_offset}) is not a multiple of vb0_stride ({old_stride})"
    );
    let vtx_offset = old_byte_offset / old_stride;
    ensure!(
        vtx_offset < skinned_vertex_count,
        "Draw {draw_id}: shared skinned vb0 vertex offset ({vtx_offset}) exceeds skinned vertex count ({skinned_vertex_count})"
    );
    vtx_offset
        .checked_mul(40)
        .ok_or_else(|| anyhow::anyhow!("Draw {draw_id}: skinned vb0_byte_offset overflow"))
}

// Pass 2 writes the entire rest buffer in source order as 40 B/vertex. Preserve
// both the already-resolved `draw.base_vertex` and any shared-dump `vb0_byte_offset`
// (scaled to 40 B/vertex when `old_stride != 40`, or zeroed for 0-indexed replacements),
// and rebuild the InputLayout if `vb0_stride` changed to 40.
fn bind_skinned_targets(
    dx: &Dx11Renderer,
    scene: &SceneSpec,
    draws: &mut [PreparedDraw],
    targets: &[Option<usize>],
    pipe: &GpuSkinningPipeline,
) -> Result<()> {
    for ((draw, target), spec) in draws.iter_mut().zip(targets).zip(&scene.draws) {
        if let Some(tid) = *target {
            let old_stride = draw.vb0_stride;
            let old_byte_offset = draw.vb0_byte_offset;
            let mut old_desc = D3D11_BUFFER_DESC::default();
            unsafe {
                draw.vb0.GetDesc(&mut old_desc);
            }
            let new_byte_offset = resolve_skinned_vb0_byte_offset(
                &draw.draw_id,
                old_byte_offset,
                old_stride,
                old_desc.ByteWidth,
                pipe.target_vertex_count(tid),
                draw.vb0_is_shared_dump,
            )?;
            draw.vb0 = pipe.output_vb0(tid).clone();
            draw.vb0_stride = 40;
            draw.vb0_byte_offset = new_byte_offset;
            draw.base_vertex = spec.base_vertex.unwrap_or(draw.base_vertex);
            if old_stride != 40 {
                rebuild_input_layout_for_vb0_40(dx, draw)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn should_reset_sequence_gpu_frame(warmup_frames: usize, frame_idx: usize) -> bool {
    warmup_frames == 0 && frame_idx == 0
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
    output: &mut FrameOutput,
    dlss_preset: DlssPreset,
    dlss_auto_exposure: Option<bool>,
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

    let (target_specs, draw_target_map) = collect_skinned_targets(scene)?;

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

    bind_skinned_targets(dx, scene, prepared, &draw_target_map, &gpu_pipe)?;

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

    // Align warm-up + rendered frame step count with `render_sequence`:
    // `warmup_frames` settle steps followed by 1 rendered frame step.
    let dt = 1.0 / 60.0;
    for w in 0..pose_spec.warmup_frames {
        let warm = spring.step(&base_palette, &root, dt, pose_spec.substep_hz)?;
        scatter_parts(&warm, &mut part_palettes)?;
        gpu_pipe.step_gpu_frame(
            dx,
            &warm,
            &part_palettes,
            dt as f32,
            w == 0,
            &root,
            rig.is_party,
            cli.phys_strength,
        )?;
    }
    let solved = spring.step(&base_palette, &root, dt, pose_spec.substep_hz)?;
    scatter_parts(&solved, &mut part_palettes)?;
    gpu_pipe.step_gpu_frame(
        dx,
        &solved,
        &part_palettes,
        dt as f32,
        pose_spec.warmup_frames == 0,
        &root,
        rig.is_party,
        cli.phys_strength,
    )?;

    // Preset hints were authored against one silhouette. Fit only stock stills
    // with an explicit hint request. Manual cameras and external catalogs keep
    // their original composition. Do this before patching the face basis.
    if (pose_spec.use_pose_camera || cli.pose_camera)
        && pose_spec.poses_path.is_none()
        && cli.pose_file.is_none()
        && pose_def.camera_hint.is_some()
    {
        if let Some(cam) = &scene.camera {
            let rotate = pose_spec.apply_root_to_cb1 && pose_spec.facing_yaw_deg.abs() > 1e-9;
            let _ = pose_frame::fit_builtin(
                dx, &gpu_pipe, &draw_target_map, prepared, cam, render_w, render_h,
                rotate.then_some(&root),
            )?;
        }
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
        apply_draw_head_basis(d, scene, &rig, &solved, bound_cb1.as_deref(), &root);
    }

    if let Some(parent) = output_png.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    // A batched pose completes only when its PNG has been written.
    output.pose_done = Some(format!(
        "POSE DONE: preset={} ({}) out={}",
        pose_def.id,
        pose_def.name,
        output_png.display()
    ));
    render_static_or_pose_outputs(
        dx,
        dlss_ctx,
        scene,
        output_png,
        cli,
        out_w,
        out_h,
        render_w,
        render_h,
        aa_mode,
        tonemap_mode,
        output,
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
        true,
    )?;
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
    output: &mut FrameOutput,
    dlss_preset: DlssPreset,
    dlss_auto_exposure: Option<bool>,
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
    validate_sequence_paths(seq, cli.compare_apmr.as_deref())?;

    let mut rig = seq.rig.load().context("load sequence.rig")?;
    if let Some(ov) = cli.native_mode.or(seq.native_mode_override) {
        for c in &mut rig.chains {
            c.native_mode = ov;
        }
    }
    if seq.export_palettes_apmr.is_some() {
        ensure!(
            (1..=APMR_MAX_BONES).contains(&rig.canonical_bone_count),
            "export_palettes_apmr requires rig.canonical_bone_count in 1..={} (got {})",
            APMR_MAX_BONES,
            rig.canonical_bone_count
        );
    }

    let motion_frames = build_motion_frames(&seq.motion, &rig).context("build sequence.motion")?;
    ensure!(!motion_frames.is_empty(), "sequence.motion produced 0 frames");

    // Check whether built-in pose camera fitting should run (and whether `transition_from`
    // requires capturing the target pose in addition to frame 0 for a full bounding envelope).
    let builtin_pose_cam: Option<(f64, bool)> = match &seq.motion {
        MotionSpec::PosePreset {
            preset,
            poses_path,
            transition_from,
            transition_sec,
            facing_yaw_deg,
            ..
        } if (seq.use_pose_camera || cli.pose_camera)
            && poses_path.is_none()
            && cli.pose_file.is_none() =>
        {
            let cat = PoseCatalog::load_or_builtin(None)?;
            let def = cat.find(preset)?;
            let has_transition = transition_from
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                && *transition_sec > 0.0
                && motion_frames.len() > 1;
            def.camera_hint
                .is_some()
                .then_some((*facing_yaw_deg, has_transition))
        }
        _ => None,
    };

    // Deduplicate GPU skinning targets across Color + Outline draws via `skin_group` with strict validation
    let (target_specs, draw_target_map) = collect_skinned_targets(scene)?;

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
    bind_skinned_targets(dx, scene, prepared, &draw_target_map, &gpu_pipe)?;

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
    let base_root = select_sequence_base_root(&seq.motion, &motion_frames);
    let mut part_palettes: HashMap<u32, Vec<Mat4>> = HashMap::new();
    let scatter_parts = |canonical: &[Mat4], out: &mut HashMap<u32, Vec<Mat4>>| -> Result<()> {
        out.clear();
        for p in &rig.parts {
            out.insert(p.part_id, SpringBoneSolver::scatter_to_part(canonical, p)?);
        }
        Ok(())
    };

    // If `PosePreset` uses `transition_from` (e.g. `"rest"` -> floor pose), pre-sample the final
    // target pose into the bounding envelope BEFORE frame-0 warmup so the fitted camera frames
    // both the transition start and target silhouettes instead of locking onto standing rest only.
    let mut transition_envelope: Option<pose_frame::BuiltinFrameCollector> = None;
    if let (Some((yaw_deg, true)), Some(cam)) = (builtin_pose_cam, &scene.camera) {
        if let Some(mut collector) =
            pose_frame::BuiltinFrameCollector::new(prepared, &draw_target_map, cam, render_w, render_h)
        {
            let target_frame = motion_frames.last().unwrap();
            solver.reset(&target_frame.palette, &target_frame.root);
            let target_solved = solver.step(
                &target_frame.palette,
                &target_frame.root,
                target_frame.dt,
                seq.substep_hz,
            )?;
            scatter_parts(&target_solved, &mut part_palettes)?;
            gpu_pipe.step_gpu_frame(
                dx,
                &target_solved,
                &part_palettes,
                target_frame.dt as f32,
                true,
                &target_frame.root,
                rig.is_party || target_frame.is_party,
                cli.phys_strength,
            )?;
            let rotate = seq.apply_root_to_cb1 && yaw_deg.abs() > 1e-9;
            let target_render_root = target_frame.render_root();
            collector.accumulate(
                dx,
                &gpu_pipe,
                &draw_target_map,
                prepared,
                rotate.then_some(&target_render_root),
            )?;
            // Cleanly zero-clear persistent Pass-1 GPU physics state after target pre-sampling
            // so target-pose state can never leak into frame-0 warmup or frame 0 (`MED-08`/`M54`).
            gpu_pipe.reset_physics_state(dx);
            part_palettes.clear();
            transition_envelope = Some(collector);
        }
    }

    solver.reset(&base_frame.palette, &base_frame.root);

    // Warm-up frames at frame 0 pose so gravity sag & Pass-1 DHO settle with 0 frame-0 pop
    for w in 0..seq.warmup_frames {
        let solved = solver.step(
            &base_frame.palette,
            &base_frame.root,
            base_frame.dt,
            seq.substep_hz,
        )?;
        scatter_parts(&solved, &mut part_palettes)?;
        gpu_pipe.step_gpu_frame(
            dx,
            &solved,
            &part_palettes,
            base_frame.dt as f32,
            w == 0,
            &base_frame.root,
            rig.is_party || base_frame.is_party,
            cli.phys_strength,
        )?;
    }

    let out_dir = PathBuf::from(&seq.output_dir);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("create sequence output_dir {}", out_dir.display()))?;

    let mut csv_writer: Option<BufWriter<File>> = if let Some(ref csv_path) = seq.metrics_csv {
        let p = PathBuf::from(csv_path);
        let file = output
            .protected
            .create_protected_file(&p, "sequence.metrics_csv")?;
        let mut w = BufWriter::new(file);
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
    let mut fitted_builtin_cam = false;
    let mut active_cam = scene.camera.clone();
    let mut fitted_ref_cb1: Option<Vec<u8>> = None;

    for (fi, frame) in motion_frames.iter().enumerate() {
        let solved = solver.step(&frame.palette, &frame.root, frame.dt, seq.substep_hz)?;
        scatter_parts(&solved, &mut part_palettes)?;

        // Advance GPU Pass 1 (once!) & Pass 2 (all skinned parts), then FREEZE pose for AA rendering!
        gpu_pipe.step_gpu_frame(
            dx,
            &solved,
            &part_palettes,
            frame.dt as f32,
            should_reset_sequence_gpu_frame(seq.warmup_frames, fi),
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
                root_repaired: frame.root_repaired,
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

        let render_root = frame.render_root();

        if !fitted_builtin_cam {
            if let (Some((yaw_deg, _)), Some(cam)) = (builtin_pose_cam, &scene.camera) {
                let rotate = seq.apply_root_to_cb1 && yaw_deg.abs() > 1e-9;
                let fitted = if let Some(mut collector) = transition_envelope.take() {
                    collector.accumulate(
                        dx,
                        &gpu_pipe,
                        &draw_target_map,
                        prepared,
                        rotate.then_some(&render_root),
                    )?;
                    collector.apply(prepared, cam)?
                } else {
                    pose_frame::fit_builtin(
                        dx,
                        &gpu_pipe,
                        &draw_target_map,
                        prepared,
                        cam,
                        render_w,
                        render_h,
                        rotate.then_some(&render_root),
                    )?
                };
                if let Some((fitted_cam, ref_cb1)) = fitted {
                    active_cam = Some(fitted_cam);
                    fitted_ref_cb1 = Some(ref_cb1);
                }
                fitted_builtin_cam = true;
            }
        }

        // Update dynamic vs-cb1 (root jump arc & yaw) + optional camera Y follow + Face SDF head basis
        let raw_root_dy = render_root.world_pos.0[1] - base_root.world_pos.0[1];

        for d in prepared.iter_mut() {
            // The vs-cb1 this frame is drawn with (uses `render_root` so repaired/held dropouts
            // stay smooth instead of snapping back to dump origin while raw `cb1_valid` remains
            // intact for Pass 1 physics diagnostics).
            let bound_cb1 = d.vs_cb1_base.as_ref().map(|base| {
                if seq.apply_root_to_cb1 {
                    patch_vs_cb1_root(base, &base_root, &render_root)
                } else {
                    base.clone()
                }
            });
            if let (Some(cb1), Some(dyn_cb)) = (&bound_cb1, &d.vs_cb1_dyn) {
                dx.update_dynamic_cb(dyn_cb, cb1)?;
            }
            if seq.camera_follow_root_y {
                if let (Some(cam), Some(base_cb1)) = (&active_cam, &d.vs_cb1_base) {
                    let root_dy = match (
                        bound_cb1.as_deref().and_then(load_o2w),
                        load_o2w(base_cb1),
                    ) {
                        (Some(cur), Some(base)) if seq.apply_root_to_cb1 => {
                            cur.r[3][1] - base.r[3][1]
                        }
                        _ => raw_root_dy,
                    };
                    // Follows the jump only: the base yaw stays, so turns remain visible.
                    // Preserves fitted camera + ref_cb1 when `fit_builtin` ran (H-06 / CB-14).
                    let cam_ref_cb1 = fitted_ref_cb1.as_deref().unwrap_or(base_cb1);
                    let cam_cb1 = raise_o2w(cam_ref_cb1, root_dy);
                    if d.vs_cb0_has_camera {
                        if let Some(raw_vs) = &d.vs_cb0_raw {
                            d.vs_cb0_base =
                                Some(patch_cb0_camera(raw_vs, &cam_cb1, cam, render_w, render_h)?);
                        }
                    }
                    if d.ps_cb0_has_camera {
                        if let Some(raw_ps) = d.ps_cb0_lit.as_ref().or(d.ps_cb0_raw.as_ref()) {
                            let patched = patch_ps_cb0_camera(
                                raw_ps,
                                &cam_cb1,
                                cam,
                                render_w,
                                render_h,
                                &d.draw_id,
                                d.light_base,
                            )?;
                            d.ps_cb0_base = Some(patched);
                        }
                    }
                }
            }
            apply_draw_head_basis(d, scene, &rig, &solved, bound_cb1.as_deref(), &render_root);
        }

        let png_path = out_dir.join(format_frame_name(&seq.frame_pattern, fi)?);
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
            output,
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

    output.queue.finish(dx, output.resolver.as_deref())?;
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
        output
            .protected
            .write_protected_file(&ep, "sequence.export_palettes_apmr", &bytes)?;
        println!("EXPORTED APMR {} ({} frames)", ep.display(), clip.total_written);
    }

    let compare_path = cli
        .compare_apmr
        .as_deref()
        .map(|p| p.to_path_buf())
        .or_else(|| seq.compare_recorded_path.as_ref().map(PathBuf::from));
    if let Some(cp) = compare_path {
        let recorded_part_id = match &seq.motion {
            MotionSpec::Recorded { filter_part_id, .. } => *filter_part_id,
            _ => None,
        };
        let filter_part_id = seq.compare_part_id.or(recorded_part_id);
        let rec = RecordedClip::from_file_filtered(
            &cp,
            filter_part_id,
            Some(rig.canonical_bone_count),
        )?;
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

    if rendered_count == 0 {
        bail!("Sequence rendered 0 frames (check frame_step / max_render_frames)");
    }
    println!(
        "SEQUENCE DONE: simulated={} rendered={} out_dir={}",
        motion_frames.len(),
        rendered_count,
        out_dir.display()
    );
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
        let base_mat = awkward_base();
        let base = cb1(&base_mat);
        let r0 = root([1.0, 2.0, 3.0], 0.4);
        let r1 = root([1.5, 2.25, 2.0], 0.4);
        let out = patch_vs_cb1_root(&base, &r0, &r1);
        assert_eq!(out.len(), base.len());
        assert_eq!(out[..48], base[..48]);
        assert_eq!(out[128..], base[128..]);

        let (old, new) = (load_o2w(&base).unwrap(), load_o2w(&out).unwrap());
        let dpos_local =
            Mat4::from_root(Vec3::zero(), -0.4).transform_dir(Vec3::new(0.5, 0.25, -1.0));
        let expected_delta = old.transform_dir(dpos_local);
        assert_vec(new.row3(3).sub(old.row3(3)), expected_delta);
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
        let expected_shift = base.transform_dir(Vec3::new(0.0, 0.2, 0.0));
        for p in [
            Vec3::zero(),
            Vec3::new(0.1, 1.3, 0.2),
            Vec3::new(-0.4, 0.6, -0.3),
        ] {
            let offset = base.transform_point(p).sub(origin);
            let expected = turn
                .transform_dir(offset)
                .add(origin)
                .add(expected_shift);
            assert_vec(new.transform_point(p), expected);
            assert_vec(w2o.transform_point(new.transform_point(p)), p);
        }
    }

    #[test]
    fn cb1_root_avoids_moonwalk_respects_valid_and_updates_prev_matrix() {
        // Character facing East (+X, yaw = +90 deg) at 2x uniform scale.
        let yaw_east = std::f64::consts::FRAC_PI_2;
        let mut o2w = Mat4::from_root(Vec3::new(10.0, 0.0, -5.0), yaw_east);
        for r in 0..3 {
            for c in 0..3 {
                o2w.r[r][c] *= 2.0;
            }
        }
        // Build 192-byte vs-cb1 with O2W, W2O, and previous O2W at [128..192].
        let cb1_with_prev = Mat4::to_bytes_le(&[o2w, o2w.affine_inverse().unwrap(), o2w]);
        assert_eq!(cb1_with_prev.len(), 192);

        // Motion walks 1.0 m forward (+Z) from facing_yaw = 0 -> must move +2.0 m along East (+X).
        let out = patch_vs_cb1_root(
            &cb1_with_prev,
            &root([0.0, 0.0, 0.0], 0.0),
            &root([0.0, 0.0, 1.0], 0.0),
        );
        let new_o2w = load_o2w(&out).unwrap();
        let prev_o2w = load_o2w(&out[128..192]).unwrap();
        assert_vec(new_o2w.row3(3), Vec3::new(12.0, 0.0, -5.0));
        assert_vec(prev_o2w.row3(3), Vec3::new(12.0, 0.0, -5.0));

        // cb1_valid == false must return base_cb1 unchanged.
        let invalid = RootPose {
            world_pos: Vec3::new(99.0, 5.0, -99.0),
            facing_yaw: 1.5,
            cb1_valid: false,
        };
        assert_eq!(
            patch_vs_cb1_root(&cb1_with_prev, &root([0.0; 3], 0.0), &invalid),
            cb1_with_prev
        );

        // Non-matrix UnityPerDraw data at [128..192] (e.g. unity_WorldTransformParams.w = 1.0 at f[39])
        // must NOT be overwritten.
        let mut non_mat = Mat4::to_bytes_le(&[o2w, o2w.affine_inverse().unwrap()]);
        let mut trailing = [0.0f32; 16];
        trailing[7] = 1.0; // f[39] != 0 -> not an affine matrix
        for v in trailing {
            non_mat.extend_from_slice(&v.to_le_bytes());
        }
        let out_non = patch_vs_cb1_root(
            &non_mat,
            &root([0.0; 3], 0.0),
            &root([0.0, 0.0, 1.0], 0.0),
        );
        assert_eq!(&out_non[128..192], &non_mat[128..192]);
    }

    #[test]
    fn format_frame_name_supports_general_widths_and_rejects_colon() {
        assert_eq!(format_frame_name("frame_{:04}.png", 7).unwrap(), "frame_0007.png");
        assert_eq!(format_frame_name("shot_{:03}.png", 7).unwrap(), "shot_007.png");
        assert_eq!(format_frame_name("shot_{:06}.png", 42).unwrap(), "shot_000042.png");
        assert_eq!(format_frame_name("shot_{}.png", 5).unwrap(), "shot_0005.png");
        assert_eq!(format_frame_name("plain", 3).unwrap(), "plain_0003.png");
        assert!(format_frame_name("bad:{:04}.png", 1).is_err());
        assert!(format_frame_name("bad_{:x}.png", 1).is_err());
        assert!(format_frame_name("bad_{:099}.png", 1).is_err());
    }

    #[test]
    fn head_basis_world_orthogonalizes_under_non_uniform_scale() {
        let head = Mat4::from_root(Vec3::zero(), 0.7);
        let mut o2w = Mat4::identity();
        o2w.r[0][0] = 2.0;
        o2w.r[1][1] = 1.0;
        o2w.r[2][2] = 0.5;
        let (fwd, right) = head_basis_world(&head, &o2w, -1.0);
        let f = Vec3::from_f32_arr(fwd);
        let r = Vec3::from_f32_arr(right);
        assert!((f.len() - 1.0).abs() < 1e-5);
        assert!((r.len() - 1.0).abs() < 1e-5);
        assert!(f.dot(r).abs() < 1e-5, "fwd={fwd:?} right={right:?} not orthogonal");
    }

    #[test]
    fn collect_skinned_targets_rejects_mismatched_skin_group() {
        let scene: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [
                {
                    "dump_dir": "d",
                    "draw_id": "0001",
                    "vb0_path": "a.buf",
                    "skin_weights": "w.buf",
                    "skin_group": "body"
                },
                {
                    "dump_dir": "d",
                    "draw_id": "0002",
                    "vb0_path": "b.buf",
                    "skin_weights": "w.buf",
                    "skin_group": "body"
                }
            ]
        }))
        .unwrap();
        let err = collect_skinned_targets(&scene).unwrap_err().to_string();
        assert!(err.contains("skin_group 'body'"), "{err}");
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

    #[test]
    fn sequence_base_root_preserves_pose_preset_yaw_and_handles_invalid_frame0_cb1() {
        let base_cb1 = cb1(&Mat4::identity());

        // 1. H06/CB-02: MotionSpec::PosePreset uses RootPose::identity() as base_root so
        //    facing_yaw_deg=90 rotates geometry instead of canceling to dyaw=0.
        let pose_motion = MotionSpec::PosePreset {
            preset: "pose_01".into(),
            poses_path: None,
            fps: 60.0,
            frames: 2,
            transition_from: None,
            transition_sec: 0.0,
            facing_yaw_deg: 90.0,
        };
        let pose_frames = vec![
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 0.0,
                root: root([0.0; 3], std::f64::consts::FRAC_PI_2),
                root_repaired: false,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 1.0 / 60.0,
                root: root([0.0; 3], std::f64::consts::FRAC_PI_2),
                root_repaired: false,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
        ];
        let pose_base = select_sequence_base_root(&pose_motion, &pose_frames);
        assert_eq!(pose_base, RootPose::identity());
        let patched_pose = patch_vs_cb1_root(&base_cb1, &pose_base, &pose_frames[0].render_root());
        let pose_o2w = load_o2w(&patched_pose).unwrap();
        // Local +Z rotated by +90 deg around Y points to +X.
        assert_vec(pose_o2w.transform_dir(Vec3::new(0.0, 0.0, 1.0)), Vec3::new(1.0, 0.0, 0.0));

        // 2. H01/H-02: Recorded clip with invalid frame 0 + mid-clip dropout holds smoothly
        //    instead of freezing the entire clip or snapping back to dump origin.
        let rec_motion = MotionSpec::Recorded {
            path: "dummy.buf".into(),
            loop_clip: false,
            max_frames: None,
            override_dt: None,
            filter_part_id: None,
            filter_bone_count: None,
        };
        let rec_frames = vec![
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 0.0,
                root: RootPose {
                    world_pos: Vec3::new(1.0, 0.0, 0.0),
                    facing_yaw: 0.0,
                    cb1_valid: false,
                },
                root_repaired: true,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 1.0 / 60.0,
                root: root([1.0, 0.0, 0.0], 0.0),
                root_repaired: false,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 2.0 / 60.0,
                root: root([2.5, 0.0, 0.0], 0.0),
                root_repaired: false,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
            MotionFrame {
                dt: 1.0 / 60.0,
                time_sec: 3.0 / 60.0,
                root: RootPose {
                    world_pos: Vec3::new(2.5, 0.0, 0.0),
                    facing_yaw: 0.0,
                    cb1_valid: false,
                },
                root_repaired: true,
                palette: vec![Mat4::identity()],
                is_party: false,
            },
        ];
        let rec_base = select_sequence_base_root(&rec_motion, &rec_frames);
        assert!(rec_base.cb1_valid);
        let p2 = load_o2w(&patch_vs_cb1_root(&base_cb1, &rec_base, &rec_frames[2].render_root()))
            .unwrap()
            .row3(3);
        let p3 = load_o2w(&patch_vs_cb1_root(&base_cb1, &rec_base, &rec_frames[3].render_root()))
            .unwrap()
            .row3(3);
        assert_vec(p2, Vec3::new(1.5, 0.0, 0.0));
        // Mid-clip dropout frame 3 holds at +1.5 instead of snapping back to 0.0!
        assert_vec(p3, Vec3::new(1.5, 0.0, 0.0));
    }

    #[test]
    fn validate_sequence_paths_rejects_apmr_alias_and_zero_max_render_frames() {
        let base_seq: SequenceSpec = serde_json::from_value(serde_json::json!({
            "rig": { "preset": "example_humanoid" },
            "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.2 },
            "output_dir": "out_seq"
        }))
        .unwrap();
        validate_sequence_paths(&base_seq, None).unwrap();

        // L05: max_render_frames == Some(0) rejected upfront before simulation/export.
        let mut zero_max = base_seq.clone();
        zero_max.max_render_frames = Some(0);
        let err = validate_sequence_paths(&zero_max, None).unwrap_err().to_string();
        assert!(err.contains("max_render_frames"), "{err}");

        // H07: export_palettes_apmr aliasing compare_recorded_path (case-insensitive / relative).
        let mut alias_json = base_seq.clone();
        alias_json.export_palettes_apmr = Some("./out/Ref.buf".into());
        alias_json.compare_recorded_path = Some("out\\ref.BUF".into());
        let err = validate_sequence_paths(&alias_json, None).unwrap_err().to_string();
        assert!(err.contains("aliases comparison reference"), "{err}");

        // H07: export_palettes_apmr aliasing CLI --compare-apmr.
        let mut alias_cli = base_seq.clone();
        alias_cli.export_palettes_apmr = Some("out/ref.buf".into());
        let err = validate_sequence_paths(&alias_cli, Some(Path::new("./out/REF.buf")))
            .unwrap_err()
            .to_string();
        assert!(err.contains("aliases comparison reference"), "{err}");

        // H07: export_palettes_apmr aliasing Recorded motion input.
        let mut alias_rec = base_seq.clone();
        alias_rec.motion = MotionSpec::Recorded {
            path: "in/rec.buf".into(),
            loop_clip: false,
            max_frames: None,
            override_dt: None,
            filter_part_id: None,
            filter_bone_count: None,
        };
        alias_rec.export_palettes_apmr = Some("./in/REC.buf".into());
        let err = validate_sequence_paths(&alias_rec, None).unwrap_err().to_string();
        assert!(err.contains("aliases recorded motion input"), "{err}");
    }

    #[test]
    fn format_frame_name_rejects_traversal_separators_drives_and_invalid_names() {
        for bad in [
            "",
            "   ",
            ".",
            "..",
            ".png",
            "../escape_{:04}.png",
            "..\\escape_{:04}.png",
            "sub/frame_{:04}.png",
            "sub\\frame_{:04}.png",
            "a..b_{:04}.png",
            "C:frame_{:04}.png",
            "frame_{:04}.png:stream",
            "frame_{:04}.buf",
            "frame_{:04}.csv",
            "frame_{:04}.png.",
            "frame_{:04}.png ",
            " frame_{:04}.png",
            "frame_{:04}*.png",
            "frame_{:04}?.png",
            "frame_{:04}|.png",
            "CON.{:04}.png",
            "nul.{:04}.png",
            "frame_\0{:04}.png",
        ] {
            assert!(
                format_frame_name(bad, 0).is_err(),
                "expected format_frame_name({bad:?}, 0) to fail"
            );
        }
        assert_eq!(format_frame_name("frame_{:04}.PNG", 12).unwrap(), "frame_0012.PNG");
        assert_eq!(format_frame_name("shot_{:4}.png", 7).unwrap(), "shot_   7.png");
    }

    #[test]
    fn validate_sequence_paths_rejects_output_dir_and_frame_collisions() {
        let base_seq: SequenceSpec = serde_json::from_value(serde_json::json!({
            "rig": { "preset": "example_humanoid" },
            "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.2 },
            "output_dir": "out_seq",
            "frame_pattern": "frame_{:04}.png"
        }))
        .unwrap();

        // Legitimate sidecar files inside `output_dir` that do NOT collide with frame names pass.
        let mut ok_sidecars = base_seq.clone();
        ok_sidecars.metrics_csv = Some("out_seq/metrics.csv".into());
        ok_sidecars.export_palettes_apmr = Some("out_seq/palettes.buf".into());
        validate_sequence_paths(&ok_sidecars, None).unwrap();

        // Same-scene export_palettes_apmr matching frame 0 inside output_dir must fail (HIGH-02/H02).
        let mut export_hits_frame = base_seq.clone();
        export_hits_frame.export_palettes_apmr = Some("./out_seq/frame_0000.png".into());
        let err = validate_sequence_paths(&export_hits_frame, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("collides with sequence frame output"), "{err}");

        // Same-scene metrics_csv matching later frame (case-insensitive on Windows) must fail.
        let mut csv_hits_frame = base_seq.clone();
        csv_hits_frame.metrics_csv = Some("OUT_SEQ\\FRAME_0007.PNG".into());
        let err = validate_sequence_paths(&csv_hits_frame, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("collides with sequence frame output"), "{err}");

        // Frame step & max_render_frames respected: frame 4 collides for step=2, max=3 (0,2,4),
        // while frame 3 (odd) does not collide with step=2.
        let mut stepped = base_seq.clone();
        stepped.frame_step = 2;
        stepped.max_render_frames = Some(3);
        stepped.export_palettes_apmr = Some("out_seq/frame_0004.png".into());
        assert!(validate_sequence_paths(&stepped, None).is_err());
        stepped.export_palettes_apmr = Some("out_seq/frame_0003.png".into());
        validate_sequence_paths(&stepped, None).unwrap();

        // Comparison reference or recorded input matching an expanded frame path must fail.
        let mut cmp_hits_frame = base_seq.clone();
        assert!(validate_sequence_paths(&cmp_hits_frame, Some(Path::new("out_seq/frame_0001.png"))).is_err());
        cmp_hits_frame.compare_recorded_path = Some("out_seq/frame_0002.png".into());
        assert!(validate_sequence_paths(&cmp_hits_frame, None).is_err());

        let mut rec_hits_frame = base_seq.clone();
        rec_hits_frame.motion = MotionSpec::Recorded {
            path: "out_seq/frame_0000.png".into(),
            loop_clip: false,
            max_frames: None,
            override_dt: None,
            filter_part_id: None,
            filter_bone_count: None,
        };
        assert!(validate_sequence_paths(&rec_hits_frame, None).is_err());

        // output_dir aliasing or nested under a file path must fail.
        let mut dir_eq_export = base_seq.clone();
        dir_eq_export.export_palettes_apmr = Some("out_seq".into());
        assert!(validate_sequence_paths(&dir_eq_export, None).is_err());

        let mut dir_inside_file = base_seq.clone();
        dir_inside_file.output_dir = "out_seq/sub".into();
        dir_inside_file.metrics_csv = Some("out_seq".into());
        assert!(validate_sequence_paths(&dir_inside_file, None).is_err());

        // Traversal frame_pattern rejected upfront in validate_sequence_paths.
        let mut bad_pat = base_seq.clone();
        bad_pat.frame_pattern = "../escape_{:04}.png".into();
        assert!(validate_sequence_paths(&bad_pat, None).is_err());

        // Max-width (32) zero-padded frame pattern still catches frame collision.
        let mut wide_pat = base_seq.clone();
        wide_pat.frame_pattern = "w_{:032}.png".into();
        wide_pat.export_palettes_apmr =
            Some("out_seq/w_00000000000000000000000000000007.png".into());
        assert!(validate_sequence_paths(&wide_pat, None).is_err());

        // R3-01: Windows superscript COM¹..³ / LPT¹..³ reserved device names are rejected.
        for bad_dev in [
            "COM\u{00B9}.png",
            "com\u{00B2}.png",
            "COM\u{00B3}.png",
            "LPT\u{00B9}.png",
            "lpt\u{00B2}.png",
            "LPT\u{00B3}.png",
        ] {
            assert!(
                is_windows_reserved_device_name(bad_dev),
                "expected reserved device rejection for {bad_dev}"
            );
            assert!(
                validate_frame_filename("dev", bad_dev).is_err(),
                "expected validate_frame_filename rejection for {bad_dev}"
            );
        }

        // R3-01: adjacent placeholders `a{}{}.png` and multibyte UTF-8 patterns match without panic.
        let mut adj_seq = base_seq.clone();
        adj_seq.frame_pattern = "a{}{}.png".into();
        assert!(path_matches_sequence_frame(&adj_seq, Path::new("out_seq/a00000000.png")).unwrap());
        assert!(!path_matches_sequence_frame(&adj_seq, Path::new("out_seq/a00000001.png")).unwrap());
        let mut utf8_seq = base_seq.clone();
        utf8_seq.frame_pattern = "프레임_{:04}_가{}다.png".into();
        assert!(
            path_matches_sequence_frame(&utf8_seq, Path::new("out_seq/프레임_0005_가0005다.png"))
                .unwrap()
        );
        assert!(
            !path_matches_sequence_frame(&utf8_seq, Path::new("out_seq/프레임_0005_가0006다.png"))
                .unwrap()
        );
    }

    #[test]
    fn resolve_skinned_vb0_byte_offset_preserves_shared_offset_and_zeroes_replacements() {
        // M20 repro: shared dump VB0 (`vb0_is_shared_dump = true`) with 40-byte leading record
        // (byte_offset=40, stride=40, 10 verts) must keep vb0_byte_offset=40 instead of resetting to 0.
        assert_eq!(
            resolve_skinned_vb0_byte_offset("0001", 40, 40, 400, 10, true).unwrap(),
            40
        );
        // Shared dump VB0 whose pre-skinning stride was 32 B/vtx (offset 64 = vertex 2) rescales
        // cleanly to 2 * 40 = 80 bytes in the 40 B/vtx skinned output buffer.
        assert_eq!(
            resolve_skinned_vb0_byte_offset("0001", 64, 32, 320, 10, true).unwrap(),
            80
        );
        // Non-shared-dump VB0 (explicit vb0_path OR standalone skin_rest_vb0 with SAME vertex count)
        // ALWAYS binds at byte offset 0!
        assert_eq!(
            resolve_skinned_vb0_byte_offset("0001", 40, 40, 400, 10, false).unwrap(),
            0
        );
        // Shared dump flag with a different vertex count from the dump VB0 also binds at 0.
        assert_eq!(
            resolve_skinned_vb0_byte_offset("0001", 400, 40, 4000, 20, true).unwrap(),
            0
        );
        // Zero offset stays 0.
        assert_eq!(
            resolve_skinned_vb0_byte_offset("0001", 0, 40, 400, 10, true).unwrap(),
            0
        );
        // Misaligned or out-of-range shared dump byte offsets are rejected explicitly.
        assert!(resolve_skinned_vb0_byte_offset("0001", 16, 40, 400, 10, true).is_err());
        assert!(resolve_skinned_vb0_byte_offset("0001", 400, 40, 400, 10, true).is_err());
    }

    #[test]
    fn sequence_frame_reset_flag_resets_frame0_when_warmup_zero() {
        assert!(should_reset_sequence_gpu_frame(0, 0));
        assert!(!should_reset_sequence_gpu_frame(0, 1));
        assert!(!should_reset_sequence_gpu_frame(1, 0));
        assert!(!should_reset_sequence_gpu_frame(30, 0));
    }
}
