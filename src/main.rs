//! APMI Offline DX11 Shader Verifier (Azur Promilia / Unity URP)
//!
//! ============================================================================
//! [IMPORTANT FOR ALL AGENTS / SCRIPTS — IN-GAME FIDELITY DEFAULTS]
//! To match native Azur Promilia in-game look (rich anime contrast, deep dark
//! ink outlines, natural ACES skin tones, and scene-accurate color grading):
//!   1. `tonemap`: ALWAYS use `"ingame"` (default: executes Azur Promilia's actual
//!      GPU `LutBuilder` 1024x32 FP16 + 6-Mip `Bloom` + Custom Luminance-Ratio ACES
//!      `UberPost` + IEC `linear_to_srgb`, auto-discovering post-processing CBs &
//!      curves from `dump_dir` or matching `lighting.preset`). `"ingame_legacy"`
//!      retains the older heuristic polynomial curve for regression comparisons.
//!   2. `exposure`: Default `1.0` (multiplies `UberPost` post-exposure).
//!   3. `bloom`: Default `"auto"` (`1.0x` dump/preset intensity); accepts `"off"`
//!      or a custom float scale (`0.0..=4.0`), with foreground masking so
//!      `clear_color` never emits fake bloom or pollutes `mean_hdr`.
//!   4. `aa`: Prefer `"ssaa4x"` (Linear HDR 4x supersampling) for razor-sharp
//!      eyelashes, 12D weave, and ink outlines with zero temporal AI blur.
//!   5. `shadow_mode`: `"lit"` (default 100% unshadowed), `"dump"` (original dump
//!      shadow maps), or `"auto"` (`"dump"` when pose & light direction match the
//!      dump, automatically switching to `"lit"` when geometry or light rotates).
//!   6. `lighting` (`cb0`): Reflection-driven via DXBC `SHEX` (`shex::reflect_ps`)
//!      across Body (`2754`), Hair (`2754` + `2758.y`), Face (`2756`), Sheer
//!      (`2769`), and Face-HairShadow (`2701`/`2702`). Supports real extracted
//!      scene presets (`"dump" | "day" | "night" | "menu" | "dorm" | "indoor" | "party"`)
//!      and `"follow_camera": true`. Real in-game defaults: `ambient_fill: 0.548`,
//!      `sheen_intensity: 0.07`, `sheen_power: 3.0`, `spec_rim_scale: 1.20`,
//!      `char_light_intensity: 1.30`, `char_grade: [1.0, 0.98, 1.0]`.
//!   7. **In-Game Inverted-Hull Outlines (`cull: "front"`)** & **Translucent /
//!      Stencil Passes (`blend: "alpha" | "premul"`, `stencil_*`)**.
//! ============================================================================

mod assets;
mod dds;
mod dlss;
mod dx11;
mod gltf_motion;
mod motion;
mod output;
mod pose;
mod post;
mod resolve;
mod rig;
mod sequence;
mod shex;
mod skinning;
mod springbone;
mod targets;
mod xmath;

use anyhow::{anyhow, bail, Context, Result};
use dlss::{DlssPreset, DlssQuality, NgxDlssContext};
use dx11::{Dx11Renderer, IngamePostParams};
use serde::{de, Deserialize, Deserializer};
use shex::PsReflection;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use windows::core::PCSTR;
use windows::Win32::Graphics::Direct3D::D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const D3D11_MAX_TEX2D_DIM: u32 = 16384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AaMode {
    None,
    Ssaa2x,
    Ssaa4x,
    Taa,
    Dlss(DlssQuality),
}

impl AaMode {
    fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "1x" => Ok(AaMode::None),
            "ssaa2x" | "ssaa2" | "2x" => Ok(AaMode::Ssaa2x),
            "ssaa4x" | "ssaa4" | "4x" => Ok(AaMode::Ssaa4x),
            "taa" => Ok(AaMode::Taa),
            "dlaa" | "dlss-dlaa" | "dlss_dlaa" => Ok(AaMode::Dlss(DlssQuality::Dlaa)),
            "dlss" | "dlss-quality" | "dlss_quality" | "dlss-q" => {
                Ok(AaMode::Dlss(DlssQuality::Quality))
            }
            "dlss-balanced" | "dlss_balanced" | "dlss-b" => {
                Ok(AaMode::Dlss(DlssQuality::Balanced))
            }
            "dlss-perf" | "dlss_perf" | "dlss-performance" | "dlss_performance" | "dlss-p" => {
                Ok(AaMode::Dlss(DlssQuality::Performance))
            }
            "dlss-ultra-perf" | "dlss_ultra_perf" | "dlss-up" => {
                Ok(AaMode::Dlss(DlssQuality::UltraPerformance))
            }
            other => bail!(
                "Unknown AA mode '{}'. Expected: none | ssaa2x | ssaa4x | taa | dlaa | dlss-quality | dlss-balanced | dlss-perf | dlss-ultra-perf",
                other
            ),
        }
    }

    fn label(self) -> &'static str {
        match self {
            AaMode::None => "none",
            AaMode::Ssaa2x => "ssaa2x",
            AaMode::Ssaa4x => "ssaa4x",
            AaMode::Taa => "taa",
            AaMode::Dlss(DlssQuality::Dlaa) => "dlaa",
            AaMode::Dlss(DlssQuality::Quality) => "dlss-quality",
            AaMode::Dlss(DlssQuality::Balanced) => "dlss-balanced",
            AaMode::Dlss(DlssQuality::Performance) => "dlss-perf",
            AaMode::Dlss(DlssQuality::UltraPerformance) => "dlss-ultra-perf",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TonemapMode {
    Ingame,
    IngameLegacy,
    Srgb,
    Reinhard,
    Aces,
}

fn parse_tonemap_strict(s: &str) -> Result<TonemapMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ingame" => Ok(TonemapMode::Ingame),
        "ingame_legacy" | "legacy_ingame" => Ok(TonemapMode::IngameLegacy),
        "srgb" => Ok(TonemapMode::Srgb),
        "reinhard" => Ok(TonemapMode::Reinhard),
        "aces" => Ok(TonemapMode::Aces),
        other => bail!(
            "Unknown tonemap '{}'. Expected: ingame | ingame_legacy | srgb | reinhard | aces",
            other
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShadowMode {
    Lit,
    Dump,
    Auto,
}

fn parse_shadow_mode_strict(s: &str) -> Result<ShadowMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "lit" => Ok(ShadowMode::Lit),
        "dump" => Ok(ShadowMode::Dump),
        "auto" => Ok(ShadowMode::Auto),
        other => bail!("Unknown shadow_mode '{}'. Expected: lit | dump | auto", other),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LightingPreset {
    Dump,
    Day,
    Night,
    Menu,
    Dorm,
    Indoor,
    Party,
}

fn parse_lighting_preset_strict(s: &str) -> Result<LightingPreset> {
    match s.trim().to_ascii_lowercase().as_str() {
        "dump" | "native" => Ok(LightingPreset::Dump),
        "day" | "overworld" | "world" => Ok(LightingPreset::Day),
        "night" => Ok(LightingPreset::Night),
        "menu" | "character_menu" => Ok(LightingPreset::Menu),
        "dorm" | "dormitory" => Ok(LightingPreset::Dorm),
        "indoor" => Ok(LightingPreset::Indoor),
        "party" | "squad" => Ok(LightingPreset::Party),
        other => bail!(
            "Unknown lighting.preset '{}'. Expected: dump | day | night | menu | dorm | indoor | party",
            other
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct BloomConfig(f32);

impl Default for BloomConfig {
    fn default() -> Self {
        BloomConfig(1.0)
    }
}

fn parse_bloom_scale_str(s: &str) -> Result<f32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "on" | "true" | "default" => Ok(1.0),
        "off" | "none" | "false" => Ok(0.0),
        num => {
            let v = num.parse::<f32>().with_context(|| {
                format!("Unknown bloom value '{}' (expected auto | off | <float >= 0>)", s)
            })?;
            if !v.is_finite() || v < 0.0 {
                bail!("Invalid bloom scale {} (must be finite and >= 0)", v);
            }
            Ok(v)
        }
    }
}

impl<'de> Deserialize<'de> for BloomConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BloomVisitor;
        impl<'de> de::Visitor<'de> for BloomVisitor {
            type Value = BloomConfig;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"auto\", \"off\", boolean, or non-negative float bloom scale")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<BloomConfig, E> {
                Ok(BloomConfig(if v { 1.0 } else { 0.0 }))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<BloomConfig, E> {
                if !v.is_finite() || v < 0.0 {
                    return Err(E::custom(format!("bloom scale must be finite and >= 0, got {}", v)));
                }
                Ok(BloomConfig(v as f32))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<BloomConfig, E> {
                Ok(BloomConfig(v as f32))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<BloomConfig, E> {
                if v < 0 {
                    return Err(E::custom(format!("bloom scale must be >= 0, got {}", v)));
                }
                Ok(BloomConfig(v as f32))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<BloomConfig, E> {
                parse_bloom_scale_str(v).map(BloomConfig).map_err(E::custom)
            }
        }
        deserializer.deserialize_any(BloomVisitor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShadowCmp {
    Le,
    Ge,
}

fn parse_shadow_cmp_strict(s: &str) -> Result<ShadowCmp> {
    match s.trim().to_ascii_lowercase().as_str() {
        "le" | "less_equal" => Ok(ShadowCmp::Le),
        "ge" | "greater_equal" => Ok(ShadowCmp::Ge),
        other => bail!("Unknown shadow_cmp '{}'. Expected: le | ge", other),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlendMode {
    None,
    Alpha,
    Premul,
}

fn parse_blend_strict(s: &str) -> Result<BlendMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "opaque" => Ok(BlendMode::None),
        "alpha" => Ok(BlendMode::Alpha),
        "premul" | "premultiplied" => Ok(BlendMode::Premul),
        other => bail!(
            "Unknown blend mode '{}'. Expected: none | alpha | premul",
            other
        ),
    }
}

fn parse_cull_strict(s: &str) -> Result<D3D11_CULL_MODE> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(D3D11_CULL_NONE),
        "back" => Ok(D3D11_CULL_BACK),
        "front" => Ok(D3D11_CULL_FRONT),
        other => bail!(
            "Unknown cull mode '{}'. Expected: none | back | front",
            other
        ),
    }
}

fn parse_ib_format_strict(s: &str) -> Result<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "u32" | "r32_uint" | "dxgi_format_r32_uint" => Ok(true),
        "u16" | "r16_uint" | "dxgi_format_r16_uint" => Ok(false),
        other => bail!(
            "Unknown ib_format '{}'. Expected: u16 | u32 (or R16_UINT | R32_UINT)",
            other
        ),
    }
}

fn parse_bool_strict(s: &str, flag: &str) -> Result<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => bail!(
            "Invalid boolean '{}' for {} (expected true | false)",
            other,
            flag
        ),
    }
}

fn validate_jitter_sign(v: f32) -> Result<f32> {
    if !v.is_finite() || ((v - 1.0).abs() > 1e-6 && (v + 1.0).abs() > 1e-6) {
        bail!("Invalid dlss_jitter_sign '{}' (expected 1 or -1)", v);
    }
    Ok(if v >= 0.0 { 1.0 } else { -1.0 })
}

fn parse_stencil_func_strict(s: &str) -> Result<D3D11_COMPARISON_FUNC> {
    match s.trim().to_ascii_lowercase().as_str() {
        "never" => Ok(D3D11_COMPARISON_NEVER),
        "less" => Ok(D3D11_COMPARISON_LESS),
        "equal" | "eq" => Ok(D3D11_COMPARISON_EQUAL),
        "less_equal" | "le" => Ok(D3D11_COMPARISON_LESS_EQUAL),
        "greater" => Ok(D3D11_COMPARISON_GREATER),
        "not_equal" | "ne" => Ok(D3D11_COMPARISON_NOT_EQUAL),
        "greater_equal" | "ge" => Ok(D3D11_COMPARISON_GREATER_EQUAL),
        "always" => Ok(D3D11_COMPARISON_ALWAYS),
        other => bail!(
            "Unknown stencil_func '{}'. Expected: never|less|equal|less_equal|greater|not_equal|greater_equal|always",
            other
        ),
    }
}

fn parse_stencil_op_strict(s: &str) -> Result<D3D11_STENCIL_OP> {
    match s.trim().to_ascii_lowercase().as_str() {
        "keep" => Ok(D3D11_STENCIL_OP_KEEP),
        "zero" => Ok(D3D11_STENCIL_OP_ZERO),
        "replace" => Ok(D3D11_STENCIL_OP_REPLACE),
        "incr_sat" => Ok(D3D11_STENCIL_OP_INCR_SAT),
        "decr_sat" => Ok(D3D11_STENCIL_OP_DECR_SAT),
        "invert" => Ok(D3D11_STENCIL_OP_INVERT),
        "incr" => Ok(D3D11_STENCIL_OP_INCR),
        "decr" => Ok(D3D11_STENCIL_OP_DECR),
        other => bail!(
            "Unknown stencil_pass '{}'. Expected: keep|zero|replace|incr_sat|decr_sat|invert|incr|decr",
            other
        ),
    }
}

#[derive(Debug, Default)]
pub(crate) struct CliOverrides {
    aa: Option<AaMode>,
    bloom_scale: Option<f32>,
    shader_dir: Option<PathBuf>,
    shader_cache_dir: Option<PathBuf>,
    dlss_dll_dir: Option<PathBuf>,
    dlss_preset: Option<DlssPreset>,
    dlss_auto_exposure: Option<bool>,
    dlss_jitter_sign: Option<f32>,
    temporal_frames: Option<u32>,
    pub(crate) native_mode: Option<rig::NativeBoneMode>,
    pub(crate) phys_strength: Option<f32>,
    pub(crate) compare_apmr: Option<PathBuf>,
    pub(crate) pose: Option<String>,
    pub(crate) pose_file: Option<PathBuf>,
    pub(crate) pose_rig: Option<String>,
    pub(crate) pose_camera: bool,
    pub(crate) list_poses: bool,
    batch: bool,
    cpu_resolve: bool,
    compact_png: bool,
    profile: bool,
    scenes: Vec<String>,
}

fn parse_cli() -> Result<CliOverrides> {
    let args: Vec<String> = std::env::args().collect();
    let mut ov = CliOverrides::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--batch" => ov.batch = true,
            "--cpu-resolve" => ov.cpu_resolve = true,
            "--compact-png" => ov.compact_png = true,
            "--profile" => ov.profile = true,
            "--aa" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| anyhow!("--aa requires a value"))?;
                ov.aa = Some(AaMode::parse(v)?);
            }
            "--bloom" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--bloom requires auto|off|<float>"))?;
                ov.bloom_scale = Some(parse_bloom_scale_str(v)?);
            }
            "--shader-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--shader-dir requires a path"))?;
                ov.shader_dir = Some(PathBuf::from(v));
            }
            "--shader-cache-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--shader-cache-dir requires a path"))?;
                ov.shader_cache_dir = Some(PathBuf::from(v));
            }
            "--dlss-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--dlss-dir requires a path"))?;
                ov.dlss_dll_dir = Some(PathBuf::from(v));
            }
            "--dlss-preset" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--dlss-preset requires K|J|L|M|default"))?;
                ov.dlss_preset = Some(DlssPreset::parse_strict(v)?);
            }
            "--dlss-auto-exposure" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--dlss-auto-exposure requires true|false"))?;
                ov.dlss_auto_exposure = Some(parse_bool_strict(v, "--dlss-auto-exposure")?);
            }
            "--dlss-jitter-sign" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--dlss-jitter-sign requires 1 or -1"))?;
                let parsed = v.parse::<f32>().context("parse --dlss-jitter-sign")?;
                ov.dlss_jitter_sign = Some(validate_jitter_sign(parsed)?);
            }
            "--temporal-frames" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--temporal-frames requires an integer >= 1"))?;
                let n = v.parse::<u32>().context("parse --temporal-frames")?;
                if n == 0 {
                    bail!("--temporal-frames must be >= 1");
                }
                ov.temporal_frames = Some(n);
            }
            "--native-mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--native-mode requires rigid|solver|recorded"))?;
                ov.native_mode = Some(match v.trim().to_ascii_lowercase().as_str() {
                    "rigid" => rig::NativeBoneMode::Rigid,
                    "solver" => rig::NativeBoneMode::Solver,
                    "recorded" => rig::NativeBoneMode::Recorded,
                    other => bail!("Unknown --native-mode '{}' (expected rigid|solver|recorded)", other),
                });
            }
            "--phys-strength" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--phys-strength requires a float >= 0"))?;
                let s = v.parse::<f32>().context("parse --phys-strength")?;
                if !s.is_finite() || s < 0.0 {
                    bail!("--phys-strength must be finite and >= 0 (got {})", s);
                }
                ov.phys_strength = Some(s);
            }
            "--compare-apmr" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--compare-apmr requires an APMR .buf path"))?;
                ov.compare_apmr = Some(PathBuf::from(v));
            }
            "--pose" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--pose requires a pose id or alias (e.g. pose_05 or 5)"))?;
                ov.pose = Some(v.clone());
            }
            "--pose-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--pose-file requires a pose catalog JSON path"))?;
                ov.pose_file = Some(PathBuf::from(v));
            }
            "--pose-rig" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--pose-rig requires a rig preset name or JSON path"))?;
                ov.pose_rig = Some(v.clone());
            }
            "--pose-camera" => {
                ov.pose_camera = true;
            }
            "--list-poses" => {
                ov.list_poses = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: apmi-offline-verifier [OPTIONS] <scene.json> [scene2.json ...]\n\
                     Options:\n\
                       --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>\n\
                       --batch                          Independent jobs with fixed inputs (one invocation)\n\
                       --cpu-resolve                    Use the original CPU resolve for comparison\n\
                       --compact-png                    Use the original balanced lossless PNG encoding\n\
                       --profile                        Print stage timings to stderr\n\
                       --bloom <auto|off|FLOAT>         (default: auto = 1.0x)\n\
                       --shader-dir <path>              (default: <exe_dir>\\shaders or .\\shaders)\n\
                       --shader-cache-dir <path>        (optional fallback ShaderCache for *_regex.bin)\n\
                       --dlss-dir <path>                (default: <exe_dir> or .)\n\
                       --dlss-preset <K|J|L|M|default>  (default: K, DLSS 4 Transformer)\n\
                       --dlss-auto-exposure <true|false> (default: false)\n\
                       --dlss-jitter-sign <1|-1>        (default: 1)\n\
                       --temporal-frames <N>            (default: auto per DLSS scale / 16)\n\
                       --native-mode <rigid|solver|recorded> (sequence SpringBone chain mode override)\n\
                       --phys-strength <FLOAT>          (sequence custom physics CS strength override)\n\
                       --compare-apmr <path>            (compare solved sequence against recorded APMR .buf)\n\
                       --pose <id|alias>                (apply a semantic pose preset, e.g. pose_01..pose_25)\n\
                       --pose-file <path>               (external pose catalog JSON overriding built-in presets)\n\
                       --pose-rig <preset|path>         (rig preset or JSON path when using --pose)\n\
                       --pose-camera                    (snap camera to the pose preset's recommended view)\n\
                       --list-poses                     (list available pose presets and exit)"
                );
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("Unknown flag: {}", other),
            path => ov.scenes.push(path.to_string()),
        }
        i += 1;
    }
    if ov.scenes.is_empty() && !ov.list_poses {
        bail!("Usage: apmi-offline-verifier [--aa <mode>] <scene.json> [scene2.json ...]");
    }
    Ok(ov)
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CameraSpec {
    /// Target point in character local space (e.g. [0.0, 1.0, 0.0] for character center)
    pub(crate) target_local: [f32; 3],
    /// Orbit yaw around character front in degrees (0 = dead front, +35 = right 3/4, -35 = left 3/4)
    #[serde(default)]
    yaw_deg: f32,
    /// Orbit pitch in degrees (0 = level, +15 = slightly above, -20 = low angle)
    #[serde(default)]
    pitch_deg: f32,
    /// Distance from target in meters (e.g. 0.45 for 3.5x close-up, 1.15 for mid-shot)
    distance: f32,
    /// Vertical FOV in degrees (default 35.0)
    #[serde(default = "default_fov")]
    fov_deg: f32,
    /// Optional sun yaw override in degrees (merged with `lighting.sun_yaw_offset_deg`, never applied twice)
    #[serde(default)]
    sun_yaw_offset_deg: Option<f32>,
    /// Optional camera roll (Dutch tilt) around view axis in degrees
    #[serde(default)]
    roll_deg: Option<f32>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LightingSpec {
    /// Real extracted Azur Promilia environment lighting + post-processing preset:
    /// `"dump" | "day" | "night" | "menu" | "dorm" | "indoor" | "party"`
    #[serde(default)]
    preset: Option<String>,
    /// When `true` and `camera` is active, rotates directional/key lighting with `camera.yaw_deg`
    /// so orbiting around the character never backlights her into shadow (default `false`).
    #[serde(default)]
    follow_camera: Option<bool>,
    /// Rotate main directional light horizontally around Y in degrees (cb0[sun_dir_reg].xz)
    #[serde(default)]
    sun_yaw_offset_deg: Option<f32>,
    /// Override main directional light elevation in degrees (-20..82) (cb0[sun_dir_reg].y + pitch_clamp_reg)
    #[serde(default)]
    sun_pitch_deg: Option<f32>,
    /// Main directional light RGB color/intensity (cb0[sun_color_reg].xyz)
    #[serde(default)]
    sun_color: Option<[f32; 3]>,
    /// Character light tint RGB (cb0[base+1].xyz; also enables cb0[base].z = 1.0 daylight gate)
    #[serde(default)]
    char_light_color: Option<[f32; 3]>,
    /// Character shadow lift (`cb0[base+1].w`: `0.0` Day/Menu, `0.4` Dorm, `0.2` Night)
    #[serde(default)]
    shadow_lift: Option<f32>,
    /// Toon Ramp row selector (`cb0[base+2].y`: `1.0` Day/Menu/Dorm/Party vs `0.0` Night/Indoor)
    #[serde(default)]
    ramp_day: Option<f32>,
    /// Character light intensity multiplier (cb0[base+2].z, real in-game value `1.30`)
    #[serde(default)]
    char_light_intensity: Option<f32>,
    /// Character pre-post grading `[saturation, contrast, brightness]` (`cb0[base+2].w, cb0[base+3].xy`, real in-game `[1.0, 0.98, 1.0]`)
    #[serde(default)]
    char_grade: Option<[f32; 3]>,
    /// Pure RGB character tint multiplier (`cb0[base+82].x = 1, cb0[base+84].x = 1, cb0[base+83].xyz = [r,g,b]`)
    #[serde(default)]
    ambient_tint: Option<[f32; 3]>,
    /// Ambient / shadow fill brightness scale (cb0[base+7].z on body/sheer shaders, real in-game `0.548`)
    #[serde(default)]
    ambient_fill: Option<f32>,
    /// Specular / Fresnel highlight strength scale (cb0[base+3].w on body/sheer shaders, real in-game `1.20`)
    #[serde(default)]
    spec_rim_scale: Option<f32>,
    /// Top/back skin sheen intensity (cb0[base+5].x on body/sheer shaders, real in-game `0.07`)
    #[serde(default)]
    sheen_intensity: Option<f32>,
    /// Top/back skin sheen tightness exponent (cb0[base+4].w on body/sheer shaders, real in-game `3.0`)
    #[serde(default)]
    sheen_power: Option<f32>,
    /// World-space head forward unit vector for Face SDF shadow (cb0[2703].xyz, gated on uses_head_basis)
    #[serde(default)]
    head_forward: Option<[f32; 3]>,
    /// World-space head right unit vector for Face SDF shadow (cb0[2704].xyz, gated on uses_head_basis)
    #[serde(default)]
    head_right: Option<[f32; 3]>,
}

fn default_fov() -> f32 {
    35.0
}

#[derive(Debug, Deserialize)]
struct CbPatchSpec {
    hlsl: String,
    ini_idx: usize,
    ini_val: [f32; 4],
    #[serde(default)]
    vs_cb_slot: Option<u32>,
    #[serde(default)]
    ps_cb_slot: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct DrawSpec {
    dump_dir: String,
    pub(crate) draw_id: String,
    #[serde(default)]
    vs_bin: Option<String>,
    #[serde(default)]
    ps_bin: Option<String>,
    #[serde(default)]
    pub(crate) vb0_path: Option<String>,
    #[serde(default)]
    vb0_stride: Option<u32>,
    #[serde(default)]
    vb1_path: Option<String>,
    #[serde(default)]
    vb1_stride: Option<u32>,
    #[serde(default)]
    ib_path: Option<String>,
    #[serde(default)]
    ib_format: Option<String>, // "u16" | "u32"
    #[serde(default)]
    index_start: Option<u32>,
    #[serde(default)]
    index_count: Option<u32>,
    #[serde(default)]
    base_vertex: Option<i32>,
    #[serde(default)]
    tex_overrides: HashMap<u32, String>,
    #[serde(default)]
    cb2_patch_cs: Option<CbPatchSpec>,
    #[serde(default)]
    cb2_float4_overrides: HashMap<usize, [f32; 4]>,
    #[serde(default)]
    vs_cb_slot: Option<u32>,
    #[serde(default)]
    ps_cb_slot: Option<u32>,
    #[serde(default)]
    cull: Option<String>, // "none" | "back" | "front"
    #[serde(default)]
    blend: Option<String>, // "none" | "alpha" | "premul"
    #[serde(default)]
    color_write: Option<bool>,
    #[serde(default)]
    depth_write: Option<bool>,
    #[serde(default)]
    stencil_ref: Option<u32>,
    #[serde(default)]
    stencil_func: Option<String>, // "always" | "equal" | "not_equal" | ...
    #[serde(default)]
    stencil_pass: Option<String>, // "keep" | "replace" | "zero" | ...
    #[serde(default)]
    pub(crate) skin_rest_vb0: Option<String>,
    #[serde(default)]
    pub(crate) skin_weights: Option<String>,
    #[serde(default)]
    pub(crate) skin_weights_stride: Option<u32>,
    #[serde(default)]
    pub(crate) skin_phys_mask: Option<String>,
    #[serde(default)]
    pub(crate) skin_cs_hlsl: Option<String>,
    #[serde(default)]
    pub(crate) skin_part_id: Option<u32>,
    #[serde(default)]
    pub(crate) skin_group: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SceneSpec {
    #[serde(default)]
    shader_dir: Option<String>,
    #[serde(default)]
    shader_cache_dir: Option<String>,
    #[serde(default = "default_w")]
    width: u32,
    #[serde(default = "default_h")]
    height: u32,
    #[serde(default = "default_clear")]
    clear_color: [f32; 4],
    #[serde(default = "default_tonemap")]
    tonemap: String, // "ingame" | "ingame_legacy" | "srgb" | "reinhard" | "aces"
    #[serde(default = "default_exposure")]
    exposure: f32,
    #[serde(default)]
    bloom: Option<BloomConfig>, // "auto" | "off" | <float>
    #[serde(default = "default_shadow_mode")]
    shadow_mode: String, // "lit" | "dump" | "auto"
    #[serde(default = "default_shadow_cmp")]
    shadow_cmp: String, // "le" | "ge"
    #[serde(default)]
    flip_y_output: bool,
    #[serde(default)]
    aa: Option<String>,
    #[serde(default)]
    dlss_dll_dir: Option<String>,
    #[serde(default)]
    dlss_preset: Option<String>,
    #[serde(default)]
    dlss_auto_exposure: Option<bool>,
    #[serde(default)]
    dlss_jitter_sign: Option<f32>,
    #[serde(default)]
    temporal_frames: Option<u32>,
    #[serde(default)]
    pub(crate) camera: Option<CameraSpec>,
    #[serde(default)]
    lighting: Option<LightingSpec>,
    pub(crate) draws: Vec<DrawSpec>,
    #[serde(default)]
    output_png: String,
    #[serde(default)]
    pose: Option<sequence::PoseSceneSpec>,
    #[serde(default)]
    sequence: Option<sequence::SequenceSpec>,
}

fn default_shader_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("shaders");
            if sibling.is_dir() {
                return sibling;
            }
            if let Some(root) = dir.parent().and_then(|p| p.parent()) {
                let dev_shaders = root.join("shaders");
                if dev_shaders.is_dir() {
                    return dev_shaders;
                }
            }
        }
    }
    PathBuf::from("shaders")
}
fn default_dlss_dll_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join("nvngx_dlss.dll").is_file() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}
fn default_w() -> u32 {
    1024
}
fn default_h() -> u32 {
    1024
}
fn default_clear() -> [f32; 4] {
    [0.04, 0.14, 0.28, 1.0]
}
// Default to "ingame" (numerically calibrated to Azur Promilia URP contrast, saturation & dark ink outlines).
fn default_tonemap() -> String {
    "ingame".to_string()
}
fn default_exposure() -> f32 {
    1.0
}
fn default_shadow_mode() -> String {
    "lit".to_string()
}
fn default_shadow_cmp() -> String {
    "le".to_string()
}

#[derive(Debug, Clone)]
struct ParsedInputElement {
    semantic_name: String,
    semantic_index: u32,
    format: DXGI_FORMAT,
    input_slot: u32,
    aligned_byte_offset: u32,
    per_instance: bool,
    step_rate: u32,
}

#[derive(Debug, Default)]
struct VbTxtHeader {
    stride: Option<u32>,
    first_vertex: i32,
    elements: Vec<ParsedInputElement>,
}

#[derive(Debug, Default)]
struct IbTxtHeader {
    byte_offset: u32,
    first_index: u32,
    index_count: u32,
    is_u32: bool,
}

struct DiscoveredDraw {
    vs_hash: String,
    ps_hash: String,
    vb0: Option<PathBuf>,
    vb0_stride: u32,
    first_vertex: i32,
    vb1: Option<PathBuf>,
    vb1_stride: u32,
    input_elements: Vec<ParsedInputElement>,
    ib: Option<PathBuf>,
    ib_is_u32: bool,
    ib_byte_offset: u32,
    first_index: u32,
    index_count: u32,
    vs_cbs: HashMap<u32, (PathBuf, String)>,
    ps_cbs: HashMap<u32, (PathBuf, String)>,
    vs_tex: HashMap<u32, PathBuf>,
    ps_tex: HashMap<u32, PathBuf>,
}

fn extract_tag(name: &str, key: &str) -> Option<String> {
    let idx = name.find(key)?;
    let rest = &name[idx + key.len()..];
    let end = rest
        .find(|c: char| c == '-' || c == '.')
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn tex_ext_rank(ext_lower: &str) -> u8 {
    match ext_lower {
        "dds" => 3,
        "png" => 2,
        "jpg" | "jpeg" => 1,
        _ => 0,
    }
}

fn insert_tex_by_priority(map: &mut HashMap<u32, PathBuf>, slot: u32, path: PathBuf, ext_lower: &str) {
    let new_rank = tex_ext_rank(ext_lower);
    if new_rank == 0 {
        return;
    }
    let replace = match map.get(&slot) {
        None => true,
        Some(prev) => {
            let prev_ext = prev
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            new_rank > tex_ext_rank(&prev_ext)
        }
    };
    if replace {
        map.insert(slot, path);
    }
}

fn parse_dxgi_format_name(s: &str) -> Option<DXGI_FORMAT> {
    let norm = s.trim().to_ascii_uppercase();
    let short = norm.strip_prefix("DXGI_FORMAT_").unwrap_or(&norm);
    match short {
        "R32G32B32A32_FLOAT" => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        "R32G32B32A32_UINT" => Some(DXGI_FORMAT_R32G32B32A32_UINT),
        "R32G32B32A32_SINT" => Some(DXGI_FORMAT_R32G32B32A32_SINT),
        "R32G32B32_FLOAT" => Some(DXGI_FORMAT_R32G32B32_FLOAT),
        "R32G32B32_UINT" => Some(DXGI_FORMAT_R32G32B32_UINT),
        "R32G32B32_SINT" => Some(DXGI_FORMAT_R32G32B32_SINT),
        "R16G16B16A16_FLOAT" => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        "R16G16B16A16_UNORM" => Some(DXGI_FORMAT_R16G16B16A16_UNORM),
        "R16G16B16A16_UINT" => Some(DXGI_FORMAT_R16G16B16A16_UINT),
        "R16G16B16A16_SNORM" => Some(DXGI_FORMAT_R16G16B16A16_SNORM),
        "R16G16B16A16_SINT" => Some(DXGI_FORMAT_R16G16B16A16_SINT),
        "R32G32_FLOAT" => Some(DXGI_FORMAT_R32G32_FLOAT),
        "R32G32_UINT" => Some(DXGI_FORMAT_R32G32_UINT),
        "R32G32_SINT" => Some(DXGI_FORMAT_R32G32_SINT),
        "R10G10B10A2_UNORM" => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        "R10G10B10A2_UINT" => Some(DXGI_FORMAT_R10G10B10A2_UINT),
        "R8G8B8A8_UNORM" => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        "R8G8B8A8_UINT" => Some(DXGI_FORMAT_R8G8B8A8_UINT),
        "R8G8B8A8_SNORM" => Some(DXGI_FORMAT_R8G8B8A8_SNORM),
        "R8G8B8A8_SINT" => Some(DXGI_FORMAT_R8G8B8A8_SINT),
        "B8G8R8A8_UNORM" => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        "R16G16_FLOAT" => Some(DXGI_FORMAT_R16G16_FLOAT),
        "R16G16_UNORM" => Some(DXGI_FORMAT_R16G16_UNORM),
        "R16G16_UINT" => Some(DXGI_FORMAT_R16G16_UINT),
        "R16G16_SNORM" => Some(DXGI_FORMAT_R16G16_SNORM),
        "R16G16_SINT" => Some(DXGI_FORMAT_R16G16_SINT),
        "R32_FLOAT" => Some(DXGI_FORMAT_R32_FLOAT),
        "R32_UINT" => Some(DXGI_FORMAT_R32_UINT),
        "R32_SINT" => Some(DXGI_FORMAT_R32_SINT),
        "R8G8_UNORM" => Some(DXGI_FORMAT_R8G8_UNORM),
        "R8G8_UINT" => Some(DXGI_FORMAT_R8G8_UINT),
        "R8G8_SNORM" => Some(DXGI_FORMAT_R8G8_SNORM),
        "R8G8_SINT" => Some(DXGI_FORMAT_R8G8_SINT),
        "R16_FLOAT" => Some(DXGI_FORMAT_R16_FLOAT),
        "R16_UNORM" => Some(DXGI_FORMAT_R16_UNORM),
        "R16_UINT" => Some(DXGI_FORMAT_R16_UINT),
        "R16_SNORM" => Some(DXGI_FORMAT_R16_SNORM),
        "R16_SINT" => Some(DXGI_FORMAT_R16_SINT),
        "R8_UNORM" => Some(DXGI_FORMAT_R8_UNORM),
        "R8_UINT" => Some(DXGI_FORMAT_R8_UINT),
        "R8_SNORM" => Some(DXGI_FORMAT_R8_SNORM),
        "R8_SINT" => Some(DXGI_FORMAT_R8_SINT),
        _ => None,
    }
}

fn parse_vb_txt_header_from_reader<R: BufRead>(reader: R) -> VbTxtHeader {
    let mut hdr = VbTxtHeader::default();
    let mut cur_sem: Option<String> = None;
    let mut cur_sem_idx = 0u32;
    let mut cur_fmt: Option<DXGI_FORMAT> = None;
    let mut cur_slot = 0u32;
    let mut cur_off = 0u32;
    let mut cur_inst = false;
    let mut cur_step = 0u32;

    let flush = |hdr: &mut VbTxtHeader,
                 sem: &mut Option<String>,
                 sem_idx: &mut u32,
                 fmt: &mut Option<DXGI_FORMAT>,
                 slot: &mut u32,
                 off: &mut u32,
                 inst: &mut bool,
                 step: &mut u32| {
        if let (Some(s), Some(f)) = (sem.take(), fmt.take()) {
            hdr.elements.push(ParsedInputElement {
                semantic_name: s,
                semantic_index: *sem_idx,
                format: f,
                input_slot: *slot,
                aligned_byte_offset: *off,
                per_instance: *inst,
                step_rate: *step,
            });
        }
        *sem_idx = 0;
        *slot = 0;
        *off = 0;
        *inst = false;
        *step = 0;
    };

    for line_res in reader.lines().take(300) {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.starts_with("vertex-data:") {
            break;
        }
        if trimmed.is_empty() && !hdr.elements.is_empty() {
            break;
        }
        if let Some(v) = trimmed.strip_prefix("stride:") {
            if let Ok(s) = v.trim().parse::<u32>() {
                hdr.stride = Some(s);
            }
        } else if let Some(v) = trimmed.strip_prefix("first vertex:") {
            if let Ok(fv) = v.trim().parse::<i32>() {
                hdr.first_vertex = fv;
            }
        } else if trimmed.starts_with("element[") {
            flush(
                &mut hdr,
                &mut cur_sem,
                &mut cur_sem_idx,
                &mut cur_fmt,
                &mut cur_slot,
                &mut cur_off,
                &mut cur_inst,
                &mut cur_step,
            );
        } else if let Some(v) = trimmed.strip_prefix("SemanticName:") {
            cur_sem = Some(v.trim().to_string());
        } else if let Some(v) = trimmed.strip_prefix("SemanticIndex:") {
            if let Ok(idx) = v.trim().parse::<u32>() {
                cur_sem_idx = idx;
            }
        } else if let Some(v) = trimmed.strip_prefix("Format:") {
            cur_fmt = parse_dxgi_format_name(v);
        } else if let Some(v) = trimmed.strip_prefix("InputSlot:") {
            if let Ok(slot) = v.trim().parse::<u32>() {
                cur_slot = slot;
            }
        } else if let Some(v) = trimmed.strip_prefix("AlignedByteOffset:") {
            if let Ok(off) = v.trim().parse::<u32>() {
                cur_off = off;
            }
        } else if let Some(v) = trimmed.strip_prefix("InputSlotClass:") {
            cur_inst = v.trim().to_ascii_lowercase().contains("instance");
        } else if let Some(v) = trimmed.strip_prefix("InstanceDataStepRate:") {
            if let Ok(sr) = v.trim().parse::<u32>() {
                cur_step = sr;
            }
        }
    }
    flush(
        &mut hdr,
        &mut cur_sem,
        &mut cur_sem_idx,
        &mut cur_fmt,
        &mut cur_slot,
        &mut cur_off,
        &mut cur_inst,
        &mut cur_step,
    );
    hdr
}

fn parse_vb_txt_header(path: &Path) -> VbTxtHeader {
    match File::open(path) {
        Ok(f) => parse_vb_txt_header_from_reader(BufReader::new(f)),
        Err(_) => VbTxtHeader::default(),
    }
}

fn parse_ib_txt_header_from_reader<R: BufRead>(reader: R) -> IbTxtHeader {
    let mut hdr = IbTxtHeader::default();
    for line_res in reader.lines().take(16) {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(v) = trimmed.strip_prefix("byte offset:") {
            if let Ok(bo) = v.trim().parse::<u32>() {
                hdr.byte_offset = bo;
            }
        } else if let Some(v) = trimmed.strip_prefix("first index:") {
            if let Ok(fi) = v.trim().parse::<u32>() {
                hdr.first_index = fi;
            }
        } else if let Some(v) = trimmed.strip_prefix("index count:") {
            if let Ok(c) = v.trim().parse::<u32>() {
                hdr.index_count = c;
            }
        } else if trimmed.to_ascii_uppercase().contains("R32_UINT") {
            hdr.is_u32 = true;
        }
    }
    hdr
}

fn parse_ib_txt_header(path: &Path) -> IbTxtHeader {
    match File::open(path) {
        Ok(f) => parse_ib_txt_header_from_reader(BufReader::new(f)),
        Err(_) => IbTxtHeader::default(),
    }
}

fn extract_cb_hash(after_eq: &str) -> String {
    let end = after_eq
        .find(|c: char| c == '-' || c == '.')
        .unwrap_or(after_eq.len());
    after_eq[..end].to_string()
}

fn discover_draw(dump_dir: &Path, draw_id: &str) -> Result<DiscoveredDraw> {
    let prefix = format!("{}-", draw_id);
    let mut vs_hash = String::new();
    let mut ps_hash = String::new();
    let mut vb0 = None;
    let mut vb0_txt = None;
    let mut vb1 = None;
    let mut vb1_txt = None;
    let mut ib = None;
    let mut ib_txt = None;
    let mut vs_cbs: HashMap<u32, (PathBuf, String)> = HashMap::new();
    let mut ps_cbs: HashMap<u32, (PathBuf, String)> = HashMap::new();
    let mut vs_tex: HashMap<u32, PathBuf> = HashMap::new();
    let mut ps_tex: HashMap<u32, PathBuf> = HashMap::new();

    for name in assets::draw_names(dump_dir, draw_id)? {
        let fname = name.to_string_lossy();
        if !fname.starts_with(&prefix) {
            continue;
        }
        let path = dump_dir.join(&name);
        if vs_hash.is_empty() {
            if let Some(h) = extract_tag(&fname, "-vs=") {
                vs_hash = h;
            }
        }
        if ps_hash.is_empty() {
            if let Some(h) = extract_tag(&fname, "-ps=") {
                ps_hash = h;
            }
        }
        let rest = &fname[prefix.len()..];
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if rest.starts_with("vb0=") && ext == "buf" {
            vb0 = Some(path);
        } else if rest.starts_with("vb0=") && ext == "txt" {
            vb0_txt = Some(path);
        } else if rest.starts_with("vb1=") && ext == "buf" {
            vb1 = Some(path);
        } else if rest.starts_with("vb1=") && ext == "txt" {
            vb1_txt = Some(path);
        } else if rest.starts_with("ib=") && ext == "buf" {
            ib = Some(path);
        } else if rest.starts_with("ib=") && ext == "txt" {
            ib_txt = Some(path);
        } else if let Some(after) = rest.strip_prefix("vs-cb") {
            if ext == "buf" {
                if let Some(eq) = after.find('=') {
                    if let Ok(slot) = after[..eq].parse::<u32>() {
                        let hash = extract_cb_hash(&after[eq + 1..]);
                        vs_cbs.insert(slot, (path, hash));
                    }
                }
            }
        } else if let Some(after) = rest.strip_prefix("ps-cb") {
            if ext == "buf" {
                if let Some(eq) = after.find('=') {
                    if let Ok(slot) = after[..eq].parse::<u32>() {
                        let hash = extract_cb_hash(&after[eq + 1..]);
                        ps_cbs.insert(slot, (path, hash));
                    }
                }
            }
        } else if let Some(after) = rest.strip_prefix("vs-t") {
            if let Some(eq) = after.find('=') {
                if let Ok(slot) = after[..eq].parse::<u32>() {
                    insert_tex_by_priority(&mut vs_tex, slot, path, &ext);
                }
            }
        } else if let Some(after) = rest.strip_prefix("ps-t") {
            if let Some(eq) = after.find('=') {
                if let Ok(slot) = after[..eq].parse::<u32>() {
                    insert_tex_by_priority(&mut ps_tex, slot, path, &ext);
                }
            }
        }
    }

    let vb0_hdr = vb0_txt.as_deref().map(parse_vb_txt_header).unwrap_or_default();
    let vb1_hdr = vb1_txt.as_deref().map(parse_vb_txt_header).unwrap_or_default();
    let ib_hdr = ib_txt.as_deref().map(parse_ib_txt_header).unwrap_or_default();

    let vb0_stride = vb0_hdr.stride.filter(|&s| s > 0).unwrap_or(40);
    let vb1_stride = vb1_hdr.stride.filter(|&s| s > 0).unwrap_or(16);
    let first_vertex = if vb0_hdr.first_vertex != 0 {
        vb0_hdr.first_vertex
    } else {
        vb1_hdr.first_vertex
    };
    let input_elements = if !vb1_hdr.elements.is_empty() {
        vb1_hdr.elements
    } else {
        vb0_hdr.elements
    };

    Ok(DiscoveredDraw {
        vs_hash,
        ps_hash,
        vb0,
        vb0_stride,
        first_vertex,
        vb1,
        vb1_stride,
        input_elements,
        ib,
        ib_is_u32: ib_hdr.is_u32,
        ib_byte_offset: ib_hdr.byte_offset,
        first_index: ib_hdr.first_index,
        index_count: ib_hdr.index_count,
        vs_cbs,
        ps_cbs,
        vs_tex,
        ps_tex,
    })
}

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_f32_vec(v: &[f32]) -> Vec<u8> {
    // All supported Windows targets are little-endian. No alignment is required for bytes.
    #[cfg(target_endian = "little")]
    unsafe {
        std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)).to_vec()
    }
    #[cfg(target_endian = "big")]
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

/// Patch Unity DX11 camera matrices & params in `cb0`:
/// - `cb0[5]`  (`_WorldSpaceCameraPos`)
/// - `cb0[9]`  (`_ProjectionParams`: `[-1.0, near, far, 1/far]`)
/// - `cb0[10]` (`_ScreenParams`: `[w, h, 1+1/w, 1+1/h]`)
/// - `cb0[48..51]` (`UNITY_MATRIX_P`, Unity-native `cb0[49].y = -fy` Reverse-Z!)
/// - `cb0[52..55]` (`UNITY_MATRIX_V`)
/// - `cb0[56..59]` (`UNITY_MATRIX_I_V` / `unity_CameraToWorld`)
/// - `cb0[73..76]` (`PrevViewProj = P * V`)
pub(crate) fn patch_cb0_camera(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: &CameraSpec,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("patch_cb0_camera: render dimensions must be > 0 ({}x{})", width, height);
    }
    if !cam.distance.is_finite() || cam.distance <= 1e-4 {
        bail!("patch_cb0_camera: camera.distance must be finite and > 1e-4 (got {})", cam.distance);
    }
    if !cam.fov_deg.is_finite() || cam.fov_deg <= 1.0 || cam.fov_deg >= 179.0 {
        bail!("patch_cb0_camera: camera.fov_deg must be in (1, 179) (got {})", cam.fov_deg);
    }
    if !cam.yaw_deg.is_finite() || !cam.pitch_deg.is_finite() {
        bail!("patch_cb0_camera: camera yaw/pitch must be finite");
    }
    if let Some(roll) = cam.roll_deg {
        if !roll.is_finite() {
            bail!("patch_cb0_camera: camera.roll_deg must be finite");
        }
    }

    let mut cb0 = read_f32_vec(cb0_bytes);
    let cb1 = read_f32_vec(cb1_bytes);
    if cb1.len() < 16 {
        bail!(
            "patch_cb0_camera: vs-cb1 (unity_ObjectToWorld) is missing or too small ({} floats, need >= 16)",
            cb1.len()
        );
    }
    if cb0.len() < 60 * 4 {
        bail!(
            "patch_cb0_camera: cb0 is too small ({} floats, need >= 240 for camera matrices)",
            cb0.len()
        );
    }

    let l = cam.target_local;
    let m = |col: usize, row: usize| cb1[col * 4 + row];
    let tgt_w = [
        m(0, 0) * l[0] + m(1, 0) * l[1] + m(2, 0) * l[2] + m(3, 0),
        m(0, 1) * l[0] + m(1, 1) * l[1] + m(2, 1) * l[2] + m(3, 1),
        m(0, 2) * l[0] + m(1, 2) * l[1] + m(2, 2) * l[2] + m(3, 2),
    ];

    let char_fwd = norm3([m(2, 0), m(2, 1), m(2, 2)]);
    let char_right = norm3([m(0, 0), m(0, 1), m(0, 2)]);
    let char_up = norm3([m(1, 0), m(1, 1), m(1, 2)]);

    let yaw = cam.yaw_deg.to_radians();
    let pitch = cam.pitch_deg.to_radians();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cy = yaw.cos();
    let sy = yaw.sin();

    let dir_to_cam = [
        char_fwd[0] * (cp * cy) + char_right[0] * (cp * sy) + char_up[0] * sp,
        char_fwd[1] * (cp * cy) + char_right[1] * (cp * sy) + char_up[1] * sp,
        char_fwd[2] * (cp * cy) + char_right[2] * (cp * sy) + char_up[2] * sp,
    ];
    let cam_w = [
        tgt_w[0] + dir_to_cam[0] * cam.distance,
        tgt_w[1] + dir_to_cam[1] * cam.distance,
        tgt_w[2] + dir_to_cam[2] * cam.distance,
    ];

    let fwd_to_tgt = norm3([
        tgt_w[0] - cam_w[0],
        tgt_w[1] - cam_w[1],
        tgt_w[2] - cam_w[2],
    ]);
    // Gimbal-lock fallback up-vector when |pitch| ≈ 90°
    let world_up = if fwd_to_tgt[1].abs() > 0.999 {
        let fallback = if char_fwd[1].abs() < 0.99 {
            char_fwd
        } else {
            [0.0, 0.0, 1.0]
        };
        if fwd_to_tgt[1] > 0.0 {
            [-fallback[0], -fallback[1], -fallback[2]]
        } else {
            fallback
        }
    } else {
        [0.0, 1.0, 0.0]
    };
    let right0 = norm3(cross3(world_up, fwd_to_tgt));
    let up0 = norm3(cross3(fwd_to_tgt, right0));
    let (right, up) = if let Some(roll) = cam.roll_deg {
        let r = roll.to_radians();
        let (cr, sr) = (r.cos(), r.sin());
        let r2 = [
            right0[0] * cr + up0[0] * sr,
            right0[1] * cr + up0[1] * sr,
            right0[2] * cr + up0[2] * sr,
        ];
        let u2 = [
            -right0[0] * sr + up0[0] * cr,
            -right0[1] * sr + up0[1] * cr,
            -right0[2] * sr + up0[2] * cr,
        ];
        (norm3(r2), norm3(u2))
    } else {
        (right0, up0)
    };
    let vz_axis = [-fwd_to_tgt[0], -fwd_to_tgt[1], -fwd_to_tgt[2]];

    let set4 = |buf: &mut [f32], idx: usize, v: [f32; 4]| {
        if idx * 4 + 4 <= buf.len() {
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&v);
        }
    };

    let w_f = width as f32;
    let h_f = height as f32;
    let aspect = w_f / h_f;
    let fy = 1.0 / (0.5 * cam.fov_deg.to_radians()).tan();
    let fx = fy / aspect;
    let near = 0.05f32;
    let orig_far = cb0[9 * 4 + 2];
    let far = if orig_far.is_finite() && orig_far > near + 1.0 {
        orig_far
    } else {
        10000.0
    };

    // _WorldSpaceCameraPos, _ProjectionParams (Unity RT Y-flip = -1.0), _ScreenParams
    set4(&mut cb0, 5, [cam_w[0], cam_w[1], cam_w[2], 0.0]);
    set4(&mut cb0, 9, [-1.0, near, far, 1.0 / far]);
    set4(&mut cb0, 10, [w_f, h_f, 1.0 + 1.0 / w_f, 1.0 + 1.0 / h_f]);

    // UNITY_MATRIX_P (Unity-native RT Y-flip: cb0[49].y = -fy, Infinite Reverse-Z)
    set4(&mut cb0, 48, [fx, 0.0, 0.0, 0.0]);
    set4(&mut cb0, 49, [0.0, -fy, 0.0, 0.0]);
    set4(&mut cb0, 50, [0.0, 0.0, 0.0, -1.0]);
    set4(&mut cb0, 51, [0.0, 0.0, near, 0.0]);

    // UNITY_MATRIX_V
    let tx = -dot3(right, cam_w);
    let ty = -dot3(up, cam_w);
    let tz = -dot3(vz_axis, cam_w);
    set4(&mut cb0, 52, [right[0], up[0], vz_axis[0], 0.0]);
    set4(&mut cb0, 53, [right[1], up[1], vz_axis[1], 0.0]);
    set4(&mut cb0, 54, [right[2], up[2], vz_axis[2], 0.0]);
    set4(&mut cb0, 55, [tx, ty, tz, 1.0]);

    // UNITY_MATRIX_I_V (unity_CameraToWorld, orthonormal inverse of V)
    set4(&mut cb0, 56, [right[0], right[1], right[2], 0.0]);
    set4(&mut cb0, 57, [up[0], up[1], up[2], 0.0]);
    set4(&mut cb0, 58, [vz_axis[0], vz_axis[1], vz_axis[2], 0.0]);
    set4(&mut cb0, 59, [cam_w[0], cam_w[1], cam_w[2], 1.0]);

    // PrevViewProj (cb0[73..76] = P * V, column-major)
    if cb0.len() >= 77 * 4 {
        set4(&mut cb0, 73, [fx * right[0], -fy * up[0], 0.0, -vz_axis[0]]);
        set4(&mut cb0, 74, [fx * right[1], -fy * up[1], 0.0, -vz_axis[1]]);
        set4(&mut cb0, 75, [fx * right[2], -fy * up[2], 0.0, -vz_axis[2]]);
        set4(&mut cb0, 76, [fx * tx, -fy * ty, near, -tz]);
    }

    Ok(write_f32_vec(&cb0))
}

fn extract_char_basis_from_cb1(cb1_bytes: &[u8]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let cb1 = read_f32_vec(cb1_bytes);
    if cb1.len() >= 16 {
        let m = |col: usize, row: usize| cb1[col * 4 + row];
        let r = [m(0, 0), m(0, 1), m(0, 2)];
        let u = [m(1, 0), m(1, 1), m(1, 2)];
        let f = [m(2, 0), m(2, 1), m(2, 2)];
        if dot3(r, r) > 1e-8 && dot3(u, u) > 1e-8 && dot3(f, f) > 1e-8 {
            return (norm3(r), norm3(u), norm3(f));
        }
    }
    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
}

fn local_dir_to_world(local_ruf: [f32; 3], right: [f32; 3], up: [f32; 3], fwd: [f32; 3]) -> [f32; 3] {
    norm3([
        right[0] * local_ruf[0] + up[0] * local_ruf[1] + fwd[0] * local_ruf[2],
        right[1] * local_ruf[0] + up[1] * local_ruf[1] + fwd[1] * local_ruf[2],
        right[2] * local_ruf[0] + up[2] * local_ruf[1] + fwd[2] * local_ruf[2],
    ])
}

fn rotate_local_ruf_yaw(local_ruf: [f32; 3], yaw_deg: f32) -> [f32; 3] {
    // At yaw_deg = 0 camera is along +F; at yaw_deg = +90 camera is along +R:
    // dir_to_cam_horiz = F * cos(yaw) + R * sin(yaw), cam_right_horiz = R * cos(yaw) - F * sin(yaw)
    let a = yaw_deg.to_radians();
    let (cy, sy) = (a.cos(), a.sin());
    let r = local_ruf[0] * cy + local_ruf[2] * sy;
    let f = -local_ruf[0] * sy + local_ruf[2] * cy;
    [r, local_ruf[1], f]
}

/// Patch real Azur Promilia pixel shader lighting registers directly in `ps-cb0`,
/// driven by exact DXBC `SHEX` shader reflection (`PsReflection`) across Body,
/// Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, and Face-HairShadow.
fn patch_cb0_lighting(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: Option<&CameraSpec>,
    light: &LightingSpec,
    preset: Option<LightingPreset>,
    refl: &PsReflection,
) -> Vec<u8> {
    let mut cb0 = read_f32_vec(cb0_bytes);
    let set_comp = |buf: &mut [f32], reg: usize, comp: usize, val: f32| {
        let idx = reg * 4 + comp;
        if idx < buf.len() {
            buf[idx] = val;
        }
    };
    let get_comp = |buf: &[f32], reg: usize, comp: usize| -> Option<f32> {
        buf.get(reg * 4 + comp).copied()
    };

    let (char_right, char_up, char_fwd) = extract_char_basis_from_cb1(cb1_bytes);
    let follow_cam_yaw = if light.follow_camera.unwrap_or(false) {
        cam.map(|c| c.yaw_deg)
    } else {
        None
    };

    // 1. Apply real extracted scene preset (`day | night | menu | dorm | indoor | party`)
    if let Some(p) = preset.filter(|&p| p != LightingPreset::Dump) {
        // Preset values extracted directly from Azur Promilia FrameAnalysis captures:
        // (sun_local_ruf, sun_color_rgba, daylight_gate, char_light_rgb, shadow_lift, ramp_day,
        //  rim_local_ruf, custom_tint_gate, custom_tint_rgb)
        let (
            mut sun_ruf,
            sun_col,
            daylight_gate,
            char_col,
            shadow_lift,
            ramp_day,
            mut rim_ruf,
            tint_gate,
            tint_rgb,
        ): (
            [f32; 3],
            [f32; 4],
            f32,
            [f32; 3],
            f32,
            f32,
            [f32; 3],
            f32,
            [f32; 3],
        ) = match p {
            LightingPreset::Day | LightingPreset::Dump => (
                [0.3200, 0.7455, 0.5844],
                [1.78001, 1.32796, 1.07647, 2.0],
                1.0,
                [1.0, 0.77255, 0.64314],
                0.0,
                1.0,
                [0.0, 0.0, 0.0],
                0.0,
                [0.0, 0.0, 0.0],
            ),
            LightingPreset::Night => (
                [0.3500, 0.5736, 0.7406],
                [0.46613, 0.68056, 1.20762, 2.0],
                1.0,
                [0.40005, 0.56002, 0.99997],
                0.2,
                0.0,
                [-0.7050, 0.0780, 0.7049],
                0.0,
                [0.0, 0.0, 0.0],
            ),
            LightingPreset::Menu => (
                [0.0, 0.95372, 0.30071],
                [1.0, 1.0, 1.0, 1.0],
                0.0,
                [0.34118, 0.50588, 0.74902],
                0.0,
                1.0,
                [0.55750, 0.26741, 0.78593],
                0.0,
                [0.02, 0.02, 0.02],
            ),
            LightingPreset::Dorm => (
                [0.5500, 0.32708, 0.7685],
                [3.06894, 2.63322, 2.27625, 1.8],
                1.0,
                [1.0, 0.93736, 0.90000],
                0.4,
                1.0,
                [-0.28156, 0.49062, 0.82463],
                0.0,
                [0.85, 0.85, 0.85],
            ),
            LightingPreset::Indoor => (
                [-0.4500, 0.74932, 0.4860],
                [0.55, 0.68, 0.95, 1.0],
                0.0,
                [0.34118, 0.50588, 0.74902],
                0.0,
                0.0,
                [-0.98163, 0.07797, -0.17414],
                0.0,
                [0.0, 0.0, 0.0],
            ),
            LightingPreset::Party => (
                [0.4628, 0.5000, 0.7320],
                [2.77622, 2.54033, 2.32632, 2.9],
                0.0,
                [0.99999, 0.82451, 0.72600],
                0.0,
                1.0,
                [0.0221, 0.42262, 0.9060],
                0.0,
                [1.0, 1.0, 1.0],
            ),
        };

        if let Some(cam_yaw) = follow_cam_yaw {
            sun_ruf = rotate_local_ruf_yaw(sun_ruf, cam_yaw);
            if dot3(rim_ruf, rim_ruf) > 1e-6 {
                rim_ruf = rotate_local_ruf_yaw(rim_ruf, cam_yaw);
            }
        }

        let sun_w = local_dir_to_world(sun_ruf, char_right, char_up, char_fwd);
        if let Some(sun_reg) = refl.sun_dir_reg {
            set_comp(&mut cb0, sun_reg, 0, sun_w[0]);
            set_comp(&mut cb0, sun_reg, 1, sun_w[1]);
            set_comp(&mut cb0, sun_reg, 2, sun_w[2]);
        }
        if let Some(col_reg) = refl.sun_color_reg {
            set_comp(&mut cb0, col_reg, 0, sun_col[0]);
            set_comp(&mut cb0, col_reg, 1, sun_col[1]);
            set_comp(&mut cb0, col_reg, 2, sun_col[2]);
            set_comp(&mut cb0, col_reg, 3, sun_col[3]);
        }
        if let Some((clamp_reg, clamp_comp)) = refl.pitch_clamp_reg {
            set_comp(&mut cb0, clamp_reg, clamp_comp, 0.45);
        }

        if let Some(base) = refl.light_base {
            set_comp(&mut cb0, base, 2, daylight_gate);
            set_comp(&mut cb0, base + 1, 0, char_col[0]);
            set_comp(&mut cb0, base + 1, 1, char_col[1]);
            set_comp(&mut cb0, base + 1, 2, char_col[2]);
            set_comp(&mut cb0, base + 1, 3, shadow_lift);
            set_comp(&mut cb0, base + 2, 0, 0.0);
            set_comp(&mut cb0, base + 2, 1, ramp_day);
            set_comp(&mut cb0, base + 2, 2, 1.30);
            // char_grade = [Saturation 1.0, Contrast 0.98, Brightness 1.0]
            set_comp(&mut cb0, base + 2, 3, 1.0);
            set_comp(&mut cb0, base + 3, 0, 0.98);
            set_comp(&mut cb0, base + 3, 1, 1.0);
            // Zero stale additional point/spot lights from original dump ps-cb1 when switching preset
            if refl.has_body_sheen_slots {
                set_comp(&mut cb0, base + 3, 2, 0.0);
                set_comp(&mut cb0, base + 3, 3, 1.20);
                set_comp(&mut cb0, base + 4, 3, 3.0);
                set_comp(&mut cb0, base + 5, 0, 0.07);
                set_comp(&mut cb0, base + 7, 2, 0.548);
            }
            // Custom key/rim/tint block (base + 80..84)
            set_comp(&mut cb0, base + 80, 2, 0.0);
            if dot3(rim_ruf, rim_ruf) > 1e-6 {
                let rim_w = local_dir_to_world(rim_ruf, char_right, char_up, char_fwd);
                set_comp(&mut cb0, base + 81, 0, rim_w[0]);
                set_comp(&mut cb0, base + 81, 1, rim_w[1]);
                set_comp(&mut cb0, base + 81, 2, rim_w[2]);
            }
            set_comp(&mut cb0, base + 82, 0, tint_gate);
            set_comp(&mut cb0, base + 83, 0, tint_rgb[0]);
            set_comp(&mut cb0, base + 83, 1, tint_rgb[1]);
            set_comp(&mut cb0, base + 83, 2, tint_rgb[2]);
        }
    } else if let Some(cam_yaw) = follow_cam_yaw {
        // 1b. `follow_camera: true` with dump-native lighting (`preset` omitted or `"dump"`):
        // Rotate dump sun_dir (flipping backlit dumps to front-lit at yaw=0) + custom rim dir with camera yaw!
        if let Some(sun_reg) = refl.sun_dir_reg {
            if sun_reg * 4 + 2 < cb0.len() {
                let sw = [cb0[sun_reg * 4], cb0[sun_reg * 4 + 1], cb0[sun_reg * 4 + 2]];
                let mut r_loc = dot3(sw, char_right);
                let u_loc = dot3(sw, char_up);
                let mut f_loc = dot3(sw, char_fwd);
                if f_loc < 0.05 {
                    // Dump was backlit relative to character front; mirror horizontal light to front so camera isn't in shadow
                    f_loc = f_loc.abs().max(0.35);
                    r_loc = -r_loc;
                }
                let rot_ruf = rotate_local_ruf_yaw([r_loc, u_loc, f_loc], cam_yaw);
                let nw = local_dir_to_world(rot_ruf, char_right, char_up, char_fwd);
                cb0[sun_reg * 4] = nw[0];
                cb0[sun_reg * 4 + 1] = nw[1];
                cb0[sun_reg * 4 + 2] = nw[2];
            }
        }
        if let Some(base) = refl.light_base {
            let rim_reg = base + 81;
            if rim_reg * 4 + 2 < cb0.len() {
                let rw = [cb0[rim_reg * 4], cb0[rim_reg * 4 + 1], cb0[rim_reg * 4 + 2]];
                if dot3(rw, rw) > 1e-6 {
                    let ruf = [dot3(rw, char_right), dot3(rw, char_up), dot3(rw, char_fwd)];
                    let nw = local_dir_to_world(
                        rotate_local_ruf_yaw(ruf, cam_yaw),
                        char_right,
                        char_up,
                        char_fwd,
                    );
                    cb0[rim_reg * 4] = nw[0];
                    cb0[rim_reg * 4 + 1] = nw[1];
                    cb0[rim_reg * 4 + 2] = nw[2];
                }
            }
        }
    }

    // 2. Explicit directional sun yaw / pitch overrides
    if light.sun_yaw_offset_deg.is_some() || light.sun_pitch_deg.is_some() {
        if let Some(sun_reg) = refl.sun_dir_reg {
            if sun_reg * 4 + 2 < cb0.len() {
                let mut sx = cb0[sun_reg * 4];
                let mut sy = cb0[sun_reg * 4 + 1];
                let mut sz = cb0[sun_reg * 4 + 2];
                if let Some(yaw_deg) = light.sun_yaw_offset_deg {
                    let a = yaw_deg.to_radians();
                    let (ca, sa) = (a.cos(), a.sin());
                    let nx = sx * ca - sz * sa;
                    let nz = sx * sa + sz * ca;
                    sx = nx;
                    sz = nz;
                }
                if let Some(pitch_deg) = light.sun_pitch_deg {
                    let p = pitch_deg.clamp(-20.0, 82.0).to_radians();
                    let horiz = (sx * sx + sz * sz).sqrt();
                    let cp = p.cos();
                    let sp = p.sin();
                    if horiz > 1e-6 {
                        sx = (sx / horiz) * cp;
                        sz = (sz / horiz) * cp;
                    } else {
                        sx = char_fwd[0] * cp;
                        sz = char_fwd[2] * cp;
                    }
                    sy = sp;
                    if let Some((clamp_reg, clamp_comp)) = refl.pitch_clamp_reg {
                        if let Some(cur) = get_comp(&cb0, clamp_reg, clamp_comp) {
                            if sp > cur {
                                set_comp(&mut cb0, clamp_reg, clamp_comp, sp);
                            }
                        }
                    }
                }
                let d = norm3([sx, sy, sz]);
                cb0[sun_reg * 4] = d[0];
                cb0[sun_reg * 4 + 1] = d[1];
                cb0[sun_reg * 4 + 2] = d[2];
            }
        }
    }

    if let Some([r, g, b]) = light.sun_color {
        if let Some(col_reg) = refl.sun_color_reg {
            if col_reg * 4 + 2 < cb0.len() {
                cb0[col_reg * 4] = r;
                cb0[col_reg * 4 + 1] = g;
                cb0[col_reg * 4 + 2] = b;
            }
        }
    }

    // Write Face SDF HeadForward/HeadRight (cb0[2703..2704]) ONLY when PS actually uses them in dp3
    // (never corrupt Face-HairShadow cb0[2704].x additional-light count!).
    if refl.uses_head_basis {
        if 2704 * 4 + 2 < cb0.len() {
            let cur_hf = [cb0[2703 * 4], cb0[2703 * 4 + 1], cb0[2703 * 4 + 2]];
            let cur_hr = [cb0[2704 * 4], cb0[2704 * 4 + 1], cb0[2704 * 4 + 2]];
            if dot3(cur_hf, cur_hf) < 1e-6 {
                cb0[2703 * 4] = char_fwd[0];
                cb0[2703 * 4 + 1] = char_fwd[1];
                cb0[2703 * 4 + 2] = char_fwd[2];
            }
            if dot3(cur_hr, cur_hr) < 1e-6 {
                cb0[2704 * 4] = -char_right[0];
                cb0[2704 * 4 + 1] = -char_right[1];
                cb0[2704 * 4 + 2] = -char_right[2];
            }
        }
        if let Some(hf) = light.head_forward {
            if 2703 * 4 + 2 < cb0.len() {
                let d = norm3(hf);
                cb0[2703 * 4] = d[0];
                cb0[2703 * 4 + 1] = d[1];
                cb0[2703 * 4 + 2] = d[2];
            }
        }
        if let Some(hr) = light.head_right {
            if 2704 * 4 + 2 < cb0.len() {
                let d = norm3(hr);
                cb0[2704 * 4] = d[0];
                cb0[2704 * 4 + 1] = d[1];
                cb0[2704 * 4 + 2] = d[2];
            }
        }
    }

    if let Some(base) = refl.light_base {
        if let Some([r, g, b]) = light.char_light_color {
            // Enable daylight character-light gate (cb0[base].z = 1.0) so non-day dumps
            // honor cb0[base+1].xyz instead of falling back to cb0[2700].xyz!
            set_comp(&mut cb0, base, 2, 1.0);
            set_comp(&mut cb0, base + 1, 0, r);
            set_comp(&mut cb0, base + 1, 1, g);
            set_comp(&mut cb0, base + 1, 2, b);
        }
        if let Some(lift) = light.shadow_lift {
            set_comp(&mut cb0, base + 1, 3, lift);
        }
        if let Some(ramp) = light.ramp_day {
            set_comp(&mut cb0, base + 2, 1, ramp.clamp(0.0, 1.0));
        }
        if let Some(inten) = light.char_light_intensity {
            set_comp(&mut cb0, base + 2, 2, inten);
        }
        if let Some([sat, con, brt]) = light.char_grade {
            set_comp(&mut cb0, base + 2, 3, sat);
            set_comp(&mut cb0, base + 3, 0, con);
            set_comp(&mut cb0, base + 3, 1, brt);
        }
        // Pure RGB character tint via cb0[base+82..84] (never corrupts char_grade [sat, contrast, brightness]!)
        if let Some([r, g, b]) = light.ambient_tint {
            set_comp(&mut cb0, base + 82, 0, 1.0);
            set_comp(&mut cb0, base + 84, 0, 1.0);
            set_comp(&mut cb0, base + 83, 0, r);
            set_comp(&mut cb0, base + 83, 1, g);
            set_comp(&mut cb0, base + 83, 2, b);
        }
        // Body & Sheer relative sheen / spec-rim / ambient-fill slots
        if refl.has_body_sheen_slots {
            if let Some(fill) = light.ambient_fill {
                set_comp(&mut cb0, base + 7, 2, fill);
            }
            if let Some(spec) = light.spec_rim_scale {
                set_comp(&mut cb0, base + 3, 3, spec);
            }
            if let Some(sheen) = light.sheen_intensity {
                set_comp(&mut cb0, base + 5, 0, sheen);
            }
            if let Some(pow_v) = light.sheen_power {
                set_comp(&mut cb0, base + 4, 3, pow_v);
            }
        }
    }

    write_f32_vec(&cb0)
}

/// Apply sub-pixel projection jitter `(jx_px, jy_px)` in D3D11 RT pixel space (`[-0.5, +0.5]`)
/// to `cb0[50].xy`.
/// Algebraically in all Unity URP character VS (`clip.w = -vz`):
///   ndc.x = (cb0[48].x * vx) / (-vz) - cb0[50].x  =>  Δpix.x = +jx  <=>  cb0[50].x -= 2*jx/w
///   ndc.y = (cb0[49].y * vy) / (-vz) - cb0[50].y  =>  Δpix.y = +jy  <=>  cb0[50].y += 2*jy/h
/// Because `cb0[50].y` does not multiply `cb0[49].y`, `Δpix.y = +jy` holds in D3D11 RT texture
/// space for both `cb0[49].y < 0` (Unity RT Y-flip) and `cb0[49].y > 0`, keeping DLSS/TAA aligned.
fn apply_cb0_jitter(
    base_cb0: &[u8],
    jx_px: f32,
    jy_px: f32,
    render_w: u32,
    render_h: u32,
    zero_base_jitter: bool,
) -> Vec<u8> {
    // Only two floats change. Preserve the old chunks_exact truncation on malformed CBs.
    let mut bytes = base_cb0.to_vec();
    if jx_px != 0.0 || jy_px != 0.0 || zero_base_jitter {
        bytes.truncate(bytes.len() / 4 * 4);
        const AT: usize = 50 * 16;
        if bytes.len() >= AT + 8 {
            for (offset, delta) in [(AT, -2.0 * jx_px / render_w as f32),
                                    (AT + 4, 2.0 * jy_px / render_h as f32)] {
                let dst = &mut bytes[offset..offset + 4];
                let base = if zero_base_jitter { 0.0 } else {
                    f32::from_le_bytes(dst[..].try_into().unwrap())
                };
                dst.copy_from_slice(&(base + delta).to_le_bytes());
            }
        }
    }
    bytes
}

#[inline]
fn sanitize_hdr(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 65504.0)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31) | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn linear_to_srgb_f32(x: f32) -> f32 {
    let c = sanitize_hdr(x).min(1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

const MENU_INDOOR_MASTER_CURVE: [f32; 128] = [
    0.00030, 0.00700, 0.01681, 0.02315, 0.03071, 0.03955, 0.04817, 0.05613,
    0.06301, 0.07036, 0.08022, 0.08866, 0.09531, 0.10462, 0.11444, 0.12214,
    0.13014, 0.13843, 0.14703, 0.15593, 0.16513, 0.17144, 0.18116, 0.19120,
    0.19807, 0.20508, 0.21586, 0.22697, 0.23455, 0.24228, 0.25016, 0.25818,
    0.26636, 0.27468, 0.28744, 0.29614, 0.30499, 0.31399, 0.32314, 0.32778,
    0.33716, 0.34670, 0.36131, 0.36625, 0.37124, 0.38133, 0.39157, 0.40198,
    0.40724, 0.41789, 0.42869, 0.43415, 0.44520, 0.45079, 0.46208, 0.46778,
    0.47932, 0.48515, 0.49693, 0.50289, 0.51492, 0.52100, 0.53328, 0.53948,
    0.54572, 0.55834, 0.56471, 0.57112, 0.58408, 0.59062, 0.59720, 0.61050,
    0.61721, 0.62396, 0.63760, 0.64448, 0.65141, 0.65837, 0.66539, 0.67244,
    0.67954, 0.69387, 0.70110, 0.70838, 0.71569, 0.72306, 0.73046, 0.73791,
    0.74540, 0.75294, 0.76052, 0.76815, 0.77582, 0.78354, 0.79130, 0.79910,
    0.79910, 0.80695, 0.81485, 0.82279, 0.83077, 0.83077, 0.83880, 0.84687,
    0.84687, 0.85499, 0.86316, 0.87137, 0.87137, 0.87137, 0.87962, 0.88792,
    0.89627, 0.90466, 0.91310, 0.91310, 0.91310, 0.92158, 0.93011, 0.93869,
    0.94731, 0.94731, 0.95597, 0.96469, 0.97345, 0.98225, 0.98225, 0.99110,
];

fn build_preset_post_params(
    preset: LightingPreset,
    scene_exposure: f32,
    bloom_scale: f32,
    flip_y: bool,
) -> IngamePostParams {
    let (split_sh, split_hi, use_menu_t0, uber_bloom) = match preset {
        LightingPreset::Night => (
            [0.451765, 0.474402, 0.501961, 0.0],
            [0.451769, 0.482652, 0.501956, 0.0],
            false,
            [1.5, 1.026018, 1.001027, 0.913162],
        ),
        LightingPreset::Menu => (
            [0.5, 0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5, 0.0],
            true,
            [1.0, 1.022429, 1.002416, 0.909967],
        ),
        LightingPreset::Indoor => (
            [0.389804, 0.466454, 0.556863, 0.0],
            [0.501961, 0.501961, 0.501961, 0.0],
            true,
            [1.0, 1.022429, 1.002416, 0.909967],
        ),
        LightingPreset::Day
        | LightingPreset::Dump
        | LightingPreset::Dorm
        | LightingPreset::Party => (
            [0.501961, 0.501961, 0.501961, 0.0],
            [0.501961, 0.501961, 0.501961, 0.0],
            false,
            [1.5, 1.026018, 1.001027, 0.913162],
        ),
    };

    let lut_cb = [
        [32.0, 0.00048828125, 0.015625, 1.032258],
        [1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 1.1, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [0.850574, 0.970420, 1.0, 0.0],
        [1.335401, 1.335401, 1.335401, 0.0],
        [1.176211, 1.176211, 1.176211, 0.0],
        [0.0, 0.3, 0.55, 1.0],
        split_sh,
        split_hi,
    ];

    let mut curves_rgba = [[0.0f32; 4]; 128];
    for i in 0..128 {
        let id = (i as f32) / 128.0;
        let t0 = if use_menu_t0 {
            MENU_INDOOR_MASTER_CURVE[i]
        } else {
            id
        };
        curves_rgba[i] = [t0, id, id, id];
    }
    let curves_hsv = [[0.5f32; 4]; 128];

    IngamePostParams {
        lut_cb,
        curves_rgba,
        curves_hsv,
        bloom_params: [0.86, 100.0, 0.787412, 0.393706],
        uber_lut_params: [1.0 / 1024.0, 1.0 / 32.0, 31.0, 1.0],
        uber_bloom_tint: uber_bloom,
        uber_vignette_color: [0.0; 4],
        uber_vignette_params: [0.0; 4],
        uber_final_grade: [1.0, 0.0, 0.0, 0.0],
        scene_exposure,
        bloom_scale,
        flip_y,
    }
}

/// Auto-discover `LutBuilder` (`ps=7f19853fb5bc57e6` + `t0..t7`), `Bloom` (`ps=3561ff0f01d8a2e5`),
/// and `UberPost` (`ps=e421195205c41396`) constant buffers and 1D curves from `dump_dir`.
fn discover_post_from_dump(
    dx: &Dx11Renderer,
    dump_dir: &Path,
    has_custom_camera: bool,
    scene_exposure: f32,
    bloom_scale: f32,
    flip_y: bool,
) -> Option<IngamePostParams> {
    let entries = fs::read_dir(dump_dir).ok()?;
    let mut lb_cb_path: Option<(String, PathBuf)> = None;
    let mut ub_cb_path: Option<(String, PathBuf)> = None;
    let mut bp_cb_path: Option<(String, PathBuf)> = None;
    let mut lb_curves: HashMap<u32, PathBuf> = HashMap::new();

    for entry in entries.flatten() {
        let name = entry.file_name();
        let fname = name.to_string_lossy();
        if !["ps=7f19853fb5bc57e6", "ps=e421195205c41396", "ps=3561ff0f01d8a2e5", "ps=cff43f667436dbf6"]
            .iter().any(|tag| fname.contains(tag)) {
            continue;
        }
        let fname = fname.into_owned();
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if fname.contains("ps=7f19853fb5bc57e6") {
            if fname.contains("-ps-cb0=") && ext == "buf" {
                if lb_cb_path.as_ref().map(|(prev, _)| fname > *prev).unwrap_or(true) {
                    lb_cb_path = Some((fname, path));
                }
            } else if let Some(idx) = fname.find("-ps-t") {
                let after = &fname[idx + 5..];
                if let Some(eq) = after.find('=') {
                    if let Ok(slot) = after[..eq].parse::<u32>() {
                        if slot < 8 {
                            insert_tex_by_priority(&mut lb_curves, slot, path, &ext);
                        }
                    }
                }
            }
        } else if fname.contains("ps=e421195205c41396") && fname.contains("-ps-cb0=") && ext == "buf" {
            if ub_cb_path.as_ref().map(|(prev, _)| fname > *prev).unwrap_or(true) {
                ub_cb_path = Some((fname, path));
            }
        } else if (fname.contains("ps=3561ff0f01d8a2e5") || fname.contains("ps=cff43f667436dbf6"))
            && fname.contains("-ps-cb0=")
            && ext == "buf"
        {
            if bp_cb_path.as_ref().map(|(prev, _)| fname > *prev).unwrap_or(true) {
                bp_cb_path = Some((fname, path));
            }
        }
    }

    let (_, lb_p) = lb_cb_path?;
    let (_, ub_p) = ub_cb_path?;
    let lcb = read_f32_vec(&fs::read(&lb_p).ok()?);
    let ucb = read_f32_vec(&fs::read(&ub_p).ok()?);
    if lcb.len() < 134 * 4 || ucb.len() < 143 * 4 {
        return None;
    }

    let mut params = build_preset_post_params(LightingPreset::Day, scene_exposure, bloom_scale, flip_y);
    for i in 0..16 {
        let off = (118 + i) * 4;
        params.lut_cb[i] = [lcb[off], lcb[off + 1], lcb[off + 2], lcb[off + 3]];
    }

    // Reset curves_rgba to pure identity before overlaying discovered dump ps-t0..t7 curves
    for i in 0..128 {
        let id = (i as f32) / 128.0;
        params.curves_rgba[i] = [id, id, id, id];
    }
    for slot in 0..8u32 {
        if let Some(cp) = lb_curves.get(&slot) {
            if let Ok(c128) = dx.load_lut_curve_128(cp) {
                for i in 0..128 {
                    if slot < 4 {
                        params.curves_rgba[i][slot as usize] = c128[i];
                    } else {
                        params.curves_hsv[i][(slot - 4) as usize] = c128[i];
                    }
                }
            }
        }
    }

    if let Some((_, bp_p)) = bp_cb_path {
        if let Ok(bytes) = fs::read(&bp_p) {
            let bcb = read_f32_vec(&bytes);
            if bcb.len() >= 121 * 4 {
                let off = 120 * 4;
                params.bloom_params = [bcb[off], bcb[off + 1], bcb[off + 2], bcb[off + 3]];
            }
        }
    }

    let g4 = |v: &[f32], reg: usize| -> [f32; 4] {
        let o = reg * 4;
        [v[o], v[o + 1], v[o + 2], v[o + 3]]
    };
    params.uber_lut_params = g4(&ucb, 127);
    params.uber_bloom_tint = g4(&ucb, 129);
    if !has_custom_camera {
        params.uber_vignette_color = g4(&ucb, 136);
        params.uber_vignette_params = g4(&ucb, 137);
    }
    params.uber_final_grade = g4(&ucb, 142);
    Some(params)
}

fn infer_fallback_preset_from_draws(prepared: &[PreparedDraw]) -> LightingPreset {
    for d in prepared {
        if let Some(ref b) = d.ps_cb0_base {
            let f = read_f32_vec(b);
            if f.len() >= 2762 * 4 {
                if f[2756 * 4 + 1] < 0.5 && (f[2756 * 4 + 2] - 1.3).abs() < 0.3 {
                    return LightingPreset::Night;
                }
                if f[2754 * 4 + 2] < 0.5 && (f[2756 * 4 + 2] - 1.3).abs() < 0.3 {
                    return LightingPreset::Menu;
                }
                return LightingPreset::Day;
            }
        }
    }
    LightingPreset::Day
}

fn resolve_shader_bin(
    explicit: Option<&str>,
    shader_dir: &Path,
    extra_cache_dir: Option<&Path>,
    hash: &str,
    stage: &str,
) -> PathBuf {
    if let Some(p) = explicit {
        return PathBuf::from(p);
    }
    let std_name = format!("{}-{}.bin", hash, stage);
    let regex_name = format!("{}-{}_regex.bin", hash, stage);

    let p_std = shader_dir.join(&std_name);
    if p_std.is_file() {
        return p_std;
    }
    let p_reg = shader_dir.join(&regex_name);
    if p_reg.is_file() {
        return p_reg;
    }
    if let Some(extra) = extra_cache_dir {
        let e_std = extra.join(&std_name);
        if e_std.is_file() {
            return e_std;
        }
        let e_reg = extra.join(&regex_name);
        if e_reg.is_file() {
            return e_reg;
        }
    }
    p_std
}

fn resolve_effective_shadow_mode(
    mode: ShadowMode,
    scene: &SceneSpec,
    preset: Option<LightingPreset>,
) -> ShadowMode {
    match mode {
        ShadowMode::Lit => ShadowMode::Lit,
        ShadowMode::Dump => ShadowMode::Dump,
        ShadowMode::Auto => {
            let geom_overridden = scene
                .draws
                .iter()
                .any(|d| d.vb0_path.is_some() || d.skin_weights.is_some())
                || scene.pose.is_some()
                || scene.sequence.is_some();
            let cam_sun_rot = scene
                .camera
                .as_ref()
                .and_then(|c| c.sun_yaw_offset_deg)
                .is_some();
            let light_rot = match &scene.lighting {
                Some(l) => {
                    matches!(preset, Some(p) if p != LightingPreset::Dump)
                        || l.follow_camera.unwrap_or(false)
                        || l.sun_yaw_offset_deg.is_some()
                        || l.sun_pitch_deg.is_some()
                }
                None => false,
            };
            if geom_overridden || cam_sun_rot || light_rot {
                ShadowMode::Lit
            } else {
                ShadowMode::Dump
            }
        }
    }
}

fn tonemap_rgb(r: f32, g: f32, b: f32, mode: TonemapMode) -> [u8; 3] {
    let r = sanitize_hdr(r);
    let g = sanitize_hdr(g);
    let b = sanitize_hdr(b);
    if mode == TonemapMode::IngameLegacy || mode == TonemapMode::Ingame {
        // Legacy heuristic polynomial + vibrance curve (`"ingame_legacy"`):
        let curve = |v: f32| -> f32 {
            let x = (v - 0.014).max(0.0) * 1.06;
            let c = x.powf(1.18);
            (c / (1.0 + 0.14 * c)).clamp(0.0, 1.0)
        };
        let sr = linear_to_srgb_f32(curve(r));
        let sg = linear_to_srgb_f32(curve(g));
        let sb = linear_to_srgb_f32(curve(b));
        let luma = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
        let mx = sr.max(sg).max(sb);
        let mn = sr.min(sg).min(sb);
        let cur_sat = if mx > 1e-4 { (mx - mn) / mx } else { 0.0 };
        let sat = 1.18 + 0.24 * (1.0 - cur_sat).clamp(0.0, 1.0);
        let fr = (luma + (sr - luma) * sat).clamp(0.0, 1.0);
        let fg = (luma + (sg - luma) * sat).clamp(0.0, 1.0);
        let fb = (luma + (sb - luma) * sat).clamp(0.0, 1.0);
        return [
            (fr * 255.0 + 0.5) as u8,
            (fg * 255.0 + 0.5) as u8,
            (fb * 255.0 + 0.5) as u8,
        ];
    }
    [
        tonemap_channel(r, mode),
        tonemap_channel(g, mode),
        tonemap_channel(b, mode),
    ]
}

// Keep the CPU transfer functions (including powf) intact. Split full
// scanlines between threads and reuse results for adjacent equal colors.
fn tonemap_rows(
    hdr: &[[f32; 4]],
    w: usize,
    h: usize,
    flip: bool,
    exposure: f32,
    mode: TonemapMode,
) -> Vec<u8> {
    let mut bytes = vec![0; w * h * 4];
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(12)
        .min((w * h).div_ceil(128 * 1024))
        .max(1);
    let chunk_h = h.div_ceil(workers);
    let rows = |part: usize, chunk: &mut [u8]| {
        for (local_y, out) in chunk.chunks_exact_mut(w * 4).enumerate() {
            let y = part * chunk_h + local_y;
            let start = (if flip { h - 1 - y } else { y }) * w;
            let mut last = [f32::NAN; 3];
            let mut pixel = [0u8; 4];
            for (c, dst) in hdr[start..start + w]
                .iter()
                .zip(out.as_chunks_mut::<4>().0.iter_mut())
            {
                let rgb = [c[0], c[1], c[2]];
                if rgb != last {
                    let [r, g, b] = rgb.map(|v| sanitize_hdr(v * exposure));
                    let [r, g, b] = tonemap_rgb(r, g, b, mode);
                    pixel = [r, g, b, 255];
                    last = rgb;
                }
                *dst = pixel;
            }
        }
    };
    if workers == 1 {
        rows(0, &mut bytes);
    } else {
        std::thread::scope(|scope| {
            for (i, chunk) in bytes.chunks_mut(chunk_h * w * 4).enumerate() {
                scope.spawn(move || rows(i, chunk));
            }
        });
    }
    bytes
}

fn tonemap_channel(v: f32, mode: TonemapMode) -> u8 {
    let x = sanitize_hdr(v);
    let mapped = match mode {
        TonemapMode::Srgb => x.min(1.0),
        TonemapMode::Reinhard => x / (1.0 + x),
        TonemapMode::Aces | TonemapMode::Ingame | TonemapMode::IngameLegacy => {
            let a = 2.51f32;
            let b = 0.03f32;
            let c = 2.43f32;
            let d = 0.59f32;
            let e = 0.14f32;
            ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
        }
    };
    let srgb = linear_to_srgb_f32(mapped);
    (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub(crate) fn apply_head_basis_to_cb0(cb0_bytes: &mut Vec<u8>, head_fwd: [f32; 3], head_right: [f32; 3]) {
    let mut cb0 = read_f32_vec(cb0_bytes);
    if cb0.len() >= 2705 * 4 {
        let nf = norm3(head_fwd);
        let nr = norm3(head_right);
        cb0[2703 * 4] = nf[0];
        cb0[2703 * 4 + 1] = nf[1];
        cb0[2703 * 4 + 2] = nf[2];
        cb0[2704 * 4] = nr[0];
        cb0[2704 * 4 + 1] = nr[1];
        cb0[2704 * 4 + 2] = nr[2];
        *cb0_bytes = write_f32_vec(&cb0);
    }
}

/// Prepared GPU resources for one draw call (reused across all temporal jitter frames!)
pub(crate) struct PreparedDraw {
    vs: ID3D11VertexShader,
    ps: ID3D11PixelShader,
    il: ID3D11InputLayout,
    rs: ID3D11RasterizerState,
    blend_state: Option<ID3D11BlendState>,
    dss_override: Option<ID3D11DepthStencilState>,
    stencil_ref: u32,
    pub(crate) vb0: ID3D11Buffer,
    pub(crate) vb0_stride: u32,
    vb1: ID3D11Buffer,
    vb1_stride: u32,
    ib: ID3D11Buffer,
    ib_fmt: DXGI_FORMAT,
    ib_byte_offset: u32,
    idx_start: u32,
    idx_count: u32,
    pub(crate) base_vertex: i32,
    pub(crate) vs_cb0_raw: Option<Vec<u8>>,
    pub(crate) ps_cb0_raw: Option<Vec<u8>>,
    pub(crate) vs_cb0_base: Option<Vec<u8>>,
    pub(crate) ps_cb0_base: Option<Vec<u8>>,
    vs_cb0_buf: Option<ID3D11Buffer>,
    ps_cb0_buf: Option<ID3D11Buffer>,
    pub(crate) vs_cb1_base: Option<Vec<u8>>,
    pub(crate) vs_cb1_dyn: Option<ID3D11Buffer>,
    pub(crate) uses_head_basis: bool,
    pub(crate) vs_cbs_static: Vec<Option<ID3D11Buffer>>,
    ps_cbs_static: Vec<Option<ID3D11Buffer>>,
    vs_srvs: Vec<Option<ID3D11ShaderResourceView>>,
    ps_srvs: Vec<Option<ID3D11ShaderResourceView>>,
    ps_samplers: Vec<Option<ID3D11SamplerState>>,
}

fn build_input_layout(
    dx: &Dx11Renderer,
    vs_code: &[u8],
    disc: &DiscoveredDraw,
    vb0_stride: u32,
    vb1_stride: u32,
) -> Result<ID3D11InputLayout> {
    if !disc.input_elements.is_empty()
        && vb0_stride == disc.vb0_stride
        && vb1_stride == disc.vb1_stride
    {
        let cnames: Result<Vec<CString>> = disc
            .input_elements
            .iter()
            .map(|e| CString::new(e.semantic_name.as_str()).map_err(Into::into))
            .collect();
        if let Ok(cnames) = cnames {
            let descs: Vec<D3D11_INPUT_ELEMENT_DESC> = disc
                .input_elements
                .iter()
                .zip(cnames.iter())
                .map(|(e, cname)| D3D11_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(cname.as_ptr() as *const u8),
                    SemanticIndex: e.semantic_index,
                    Format: e.format,
                    InputSlot: e.input_slot,
                    AlignedByteOffset: e.aligned_byte_offset,
                    InputSlotClass: if e.per_instance {
                        D3D11_INPUT_PER_INSTANCE_DATA
                    } else {
                        D3D11_INPUT_PER_VERTEX_DATA
                    },
                    InstanceDataStepRate: e.step_rate,
                })
                .collect();
            if let Ok(il) = dx.create_input_layout_from_descs(vs_code, &descs) {
                return Ok(il);
            }
        }
    }
    dx.create_character_input_layout(vs_code, vb1_stride)
}

fn infer_user_override_srgb(path: &Path, is_shadow: bool, is_array: bool, is_cube: bool) -> Option<bool> {
    let is_dds = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("dds"))
        .unwrap_or(false);
    if is_dds {
        return None;
    }
    if is_shadow || is_array || is_cube {
        return Some(false);
    }
    if dds::has_srgb_filename_hint(path) {
        return Some(true);
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let looks_linear = stem.ends_with("_n")
        || stem.ends_with("_nrm")
        || stem.ends_with("_normal")
        || stem.contains("normal")
        || stem.ends_with("_l")
        || stem.contains("lightmap")
        || stem.contains("sdf")
        || stem.contains("rough")
        || stem.contains("metal")
        || stem.contains("mask");
    Some(!looks_linear)
}

fn resolve_ps_cb_target_slot(
    explicit_ps: Option<u32>,
    vs_slot: u32,
    disc: &DiscoveredDraw,
) -> Option<u32> {
    if let Some(s) = explicit_ps {
        return Some(s);
    }
    if let Some((_, vs_hash)) = disc.vs_cbs.get(&vs_slot) {
        // Prefer slot `vs_slot` if its PS hash matches `vs-cb<vs_slot>`
        if let Some((_, ps_hash)) = disc.ps_cbs.get(&vs_slot) {
            if ps_hash == vs_hash {
                return Some(vs_slot);
            }
        }
        // Otherwise find the PS CB slot carrying the same UnityPerMaterial dump hash
        let mut matched: Vec<u32> = disc
            .ps_cbs
            .iter()
            .filter_map(|(&slot, (_, h))| if h == vs_hash { Some(slot) } else { None })
            .collect();
        matched.sort_unstable();
        return matched.into_iter().next();
    }
    // No VS CB at vs_slot: fall back to PS slot `vs_slot` if present
    if disc.ps_cbs.contains_key(&vs_slot) {
        Some(vs_slot)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_draws(
    dx: &mut Dx11Renderer,
    batch: &mut Batch,
    scene: &SceneSpec,
    shader_dir: &Path,
    shader_cache_dir: Option<&Path>,
    lighting_preset: Option<LightingPreset>,
    shadow_mode: ShadowMode,
    lit_shadow_srv: &ID3D11ShaderResourceView,
    wrap_samp: &ID3D11SamplerState,
    clamp_samp: &ID3D11SamplerState,
    cmp_samp: &ID3D11SamplerState,
    render_w: u32,
    render_h: u32,
) -> Result<(Vec<PreparedDraw>, usize, usize)> {
    // Merge optional `camera.sun_yaw_offset_deg` into effective `LightingSpec` ONCE (no double rotation!)
    let effective_lighting: Option<LightingSpec> = match (&scene.lighting, &scene.camera) {
        (Some(light), Some(cam)) => {
            let mut merged = light.clone();
            if merged.sun_yaw_offset_deg.is_none() {
                merged.sun_yaw_offset_deg = cam.sun_yaw_offset_deg;
            }
            Some(merged)
        }
        (Some(light), None) => Some(light.clone()),
        (None, Some(cam)) => cam.sun_yaw_offset_deg.map(|yaw| LightingSpec {
            sun_yaw_offset_deg: Some(yaw),
            ..Default::default()
        }),
        (None, None) => None,
    };

    let fallback_cube_srv = dx.create_1x1_cube_srv([0, 0, 0, 255])?;
    let fallback_array_srv = dx.create_1x1_array_srv([255, 255, 255, 255])?;

    let mut cs_patch_cache: HashMap<(PathBuf, u64, usize, usize, [u32; 4]), Vec<u8>> =
        HashMap::new();
    let mut ps_refl_cache: HashMap<PathBuf, PsReflection> = HashMap::new();
    let mut layouts = HashMap::new();
    let mut shader_paths = HashMap::new();
    let mut resolve_path = |explicit: Option<&str>, hash: &str, stage: &'static str| {
        let key = (explicit.map(str::to_owned), hash.to_owned(), stage);
        shader_paths.entry(key)
            .or_insert_with(|| resolve_shader_bin(explicit, shader_dir, shader_cache_dir, hash, stage))
            .clone()
    };

    let mut out = Vec::with_capacity(scene.draws.len());
    let mut max_ps_srvs = 13usize;
    let mut max_vs_srvs = 0usize;

    let files = &mut batch.files;
    let discoveries = &mut batch.discoveries;
    for draw in &scene.draws {
        let key = (&draw.dump_dir, &draw.draw_id);
        let disc: &DiscoveredDraw = match discoveries.entry((draw.dump_dir.clone(), draw.draw_id.clone())) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) =>
                e.insert(discover_draw(Path::new(&draw.dump_dir), &draw.draw_id)?),
        };

        let vs_path = resolve_path(draw.vs_bin.as_deref(), &disc.vs_hash, "vs");
        let ps_path = resolve_path(draw.ps_bin.as_deref(), &disc.ps_hash, "ps");
        let (vs, vs_code) = dx.load_vs(&vs_path)?;
        let (ps, ps_code) = dx.load_ps_with_code(&ps_path)?;
        let ps_refl = ps_refl_cache
            .entry(ps_path.clone())
            .or_insert_with(|| shex::reflect_ps(&ps_code))
            .clone();

        let vb0_stride = draw.vb0_stride.unwrap_or(disc.vb0_stride);
        let vb1_stride = draw.vb1_stride.unwrap_or(disc.vb1_stride);
        if vb0_stride == 0 || vb1_stride == 0 {
            bail!(
                "Draw {}: vertex strides must be > 0 (vb0={}, vb1={})",
                draw.draw_id,
                vb0_stride,
                vb1_stride
            );
        }
        let layout_key = (key, vs_path, vb0_stride, vb1_stride);
        let il = match layouts.entry(layout_key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) =>
                e.insert(build_input_layout(dx, &vs_code, disc, vb0_stride, vb1_stride)?),
        }.clone();

        let cull_mode = match draw.cull.as_deref() {
            Some(s) => parse_cull_strict(s)?,
            None => D3D11_CULL_NONE,
        };
        let blend_mode = match draw.blend.as_deref() {
            Some(s) => parse_blend_strict(s)?,
            None => BlendMode::None,
        };

        let cb1_orig = disc
            .vs_cbs
            .get(&1)
            .map(|(p, _)| files.constant(p).map(<[u8]>::to_vec))
            .transpose()?
            .unwrap_or_default();

        // H6: NEVER call `patch_cb0_lighting` on `vs_cb0_base` (prevents corrupting Face Outline VS cb0[2758].x!)
        let mut vs_cb0_raw: Option<Vec<u8>> = None;
        let vs_cb0_base = match disc.vs_cbs.get(&0) {
            Some((p, _)) => {
                let raw = files.constant(p)?.to_vec();
                vs_cb0_raw = Some(raw.clone());
                let mut b = raw;
                if let Some(ref cam) = scene.camera {
                    b = patch_cb0_camera(&b, &cb1_orig, cam, render_w, render_h)
                        .with_context(|| format!("draw {} vs-cb0 camera patch", draw.draw_id))?;
                }
                Some(b)
            }
            None => None,
        };
        let mut ps_cb0_raw: Option<Vec<u8>> = None;
        let ps_cb0_base = match disc.ps_cbs.get(&0) {
            Some((p, _)) => {
                let mut raw = files.constant(p)?.to_vec();
                if let Some(ref light) = effective_lighting {
                    raw = patch_cb0_lighting(
                        &raw,
                        &cb1_orig,
                        scene.camera.as_ref(),
                        light,
                        lighting_preset,
                        &ps_refl,
                    );
                }
                ps_cb0_raw = Some(raw.clone());
                let mut b = raw;
                if let Some(ref cam) = scene.camera {
                    b = patch_cb0_camera(&b, &cb1_orig, cam, render_w, render_h)
                        .with_context(|| format!("draw {} ps-cb0 camera patch", draw.draw_id))?;
                }
                Some(b)
            }
            None => None,
        };

        let vs_cb0_buf = vs_cb0_base
            .as_ref()
            .map(|b| dx.create_dynamic_cb(b.len()))
            .transpose()?;
        let ps_cb0_buf = ps_cb0_base
            .as_ref()
            .map(|b| dx.create_dynamic_cb(b.len()))
            .transpose()?;

        let cb0_proj_y = vs_cb0_base
            .as_ref()
            .and_then(|v| read_f32_vec(v).get(49 * 4 + 1).copied())
            .unwrap_or(1.0);
        let rs_desc = D3D11_RASTERIZER_DESC {
            FillMode: D3D11_FILL_SOLID,
            CullMode: cull_mode,
            FrontCounterClockwise: (cb0_proj_y < 0.0).into(),
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        let mut rs = None;
        unsafe {
            dx.device.CreateRasterizerState(&rs_desc, Some(&mut rs))?;
        }
        let rs = rs.unwrap();

        let color_write = draw
            .color_write
            .unwrap_or(!ps_refl.is_color_mask_zero_ps);

        let blend_state = if !color_write {
            let mut bdesc = D3D11_BLEND_DESC {
                IndependentBlendEnable: true.into(),
                ..Default::default()
            };
            bdesc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                BlendEnable: false.into(),
                SrcBlend: D3D11_BLEND_ONE,
                DestBlend: D3D11_BLEND_ZERO,
                BlendOp: D3D11_BLEND_OP_ADD,
                SrcBlendAlpha: D3D11_BLEND_ONE,
                DestBlendAlpha: D3D11_BLEND_ZERO,
                BlendOpAlpha: D3D11_BLEND_OP_ADD,
                RenderTargetWriteMask: 0,
            };
            let mut bs = None;
            unsafe {
                dx.device.CreateBlendState(&bdesc, Some(&mut bs))?;
            }
            bs
        } else {
            match blend_mode {
                BlendMode::Alpha | BlendMode::Premul => {
                    let is_premul = blend_mode == BlendMode::Premul;
                    let mut bdesc = D3D11_BLEND_DESC {
                        IndependentBlendEnable: true.into(),
                        ..Default::default()
                    };
                    bdesc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                        BlendEnable: true.into(),
                        SrcBlend: if is_premul {
                            D3D11_BLEND_ONE
                        } else {
                            D3D11_BLEND_SRC_ALPHA
                        },
                        DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                        BlendOp: D3D11_BLEND_OP_ADD,
                        SrcBlendAlpha: D3D11_BLEND_ONE,
                        DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                        BlendOpAlpha: D3D11_BLEND_OP_ADD,
                        RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    };
                    let mut bs = None;
                    unsafe {
                        dx.device.CreateBlendState(&bdesc, Some(&mut bs))?;
                    }
                    bs
                }
                BlendMode::None => None,
            }
        };

        let draw_uses_stencil = draw.stencil_ref.is_some()
            || draw.stencil_func.is_some()
            || draw.stencil_pass.is_some();
        let default_depth_write = blend_mode == BlendMode::None;
        let depth_write = draw.depth_write.unwrap_or(default_depth_write);
        let stencil_ref = draw.stencil_ref.unwrap_or(0);

        let dss_override = if !depth_write || draw_uses_stencil {
            let st_func = match draw.stencil_func.as_deref() {
                Some(s) => parse_stencil_func_strict(s)?,
                None => D3D11_COMPARISON_ALWAYS,
            };
            let st_pass = match draw.stencil_pass.as_deref() {
                Some(s) => parse_stencil_op_strict(s)?,
                None => D3D11_STENCIL_OP_KEEP,
            };
            let st_op = D3D11_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D11_STENCIL_OP_KEEP,
                StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
                StencilPassOp: st_pass,
                StencilFunc: st_func,
            };
            let ddesc = D3D11_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: if depth_write {
                    D3D11_DEPTH_WRITE_MASK_ALL
                } else {
                    D3D11_DEPTH_WRITE_MASK_ZERO
                },
                DepthFunc: D3D11_COMPARISON_GREATER_EQUAL,
                StencilEnable: draw_uses_stencil.into(),
                StencilReadMask: 0xFF,
                StencilWriteMask: 0xFF,
                FrontFace: st_op,
                BackFace: st_op,
            };
            let mut dss_custom = None;
            unsafe {
                dx.device
                    .CreateDepthStencilState(&ddesc, Some(&mut dss_custom))?;
            }
            dss_custom
        } else {
            None
        };

        let vb0_path = draw
            .vb0_path
            .as_ref()
            .map(PathBuf::from)
            .or_else(|| disc.vb0.clone())
            .ok_or_else(|| anyhow!("Missing vb0 for draw {}", draw.draw_id))?;
        let vb1_path = draw
            .vb1_path
            .as_ref()
            .map(PathBuf::from)
            .or_else(|| disc.vb1.clone())
            .ok_or_else(|| anyhow!("Missing vb1 for draw {}", draw.draw_id))?;
        let ib_path = draw
            .ib_path
            .as_ref()
            .map(PathBuf::from)
            .or_else(|| disc.ib.clone())
            .ok_or_else(|| anyhow!("Missing ib for draw {}", draw.draw_id))?;

        let (vb0, _) = files.immutable(dx, &vb0_path, D3D11_BIND_VERTEX_BUFFER, "vb0")?;
        let (vb1, _) = files.immutable(dx, &vb1_path, D3D11_BIND_VERTEX_BUFFER, "vb1")?;
        let (ib, ib_len) = files.immutable(dx, &ib_path, D3D11_BIND_INDEX_BUFFER, "ib")?;

        let is_u32 = match draw.ib_format.as_deref() {
            Some(s) => parse_ib_format_strict(s)?,
            None => disc.ib_is_u32,
        };
        let ib_fmt = if is_u32 {
            DXGI_FORMAT_R32_UINT
        } else {
            DXGI_FORMAT_R16_UINT
        };
        let elem_bytes = if is_u32 { 4usize } else { 2usize };
        let ib_byte_offset = if draw.ib_path.is_none() {
            disc.ib_byte_offset
        } else {
            0
        };
        if (ib_byte_offset as usize) > ib_len {
            bail!(
                "Draw {}: ib byte_offset ({}) exceeds ib file size ({})",
                draw.draw_id,
                ib_byte_offset,
                ib_len
            );
        }
        let total_indices = ((ib_len - ib_byte_offset as usize) / elem_bytes) as u32;
        let idx_start = draw.index_start.unwrap_or_else(|| {
            if draw.ib_path.is_none() {
                disc.first_index
            } else {
                0
            }
        });
        let idx_count = draw.index_count.unwrap_or_else(|| {
            if disc.index_count > 0 && draw.ib_path.is_none() && draw.index_start.is_none() {
                disc.index_count
            } else {
                total_indices.saturating_sub(idx_start)
            }
        });
        if (idx_start as u64) + (idx_count as u64) > (total_indices as u64) {
            bail!(
                "Draw {}: index range [{}..{}) exceeds IB capacity {} ({} bytes, fmt={})",
                draw.draw_id,
                idx_start,
                (idx_start as u64) + (idx_count as u64),
                total_indices,
                ib_len,
                if is_u32 { "u32" } else { "u16" }
            );
        }
        let base_vertex = draw.base_vertex.unwrap_or_else(|| {
            if draw.vb0_path.is_none() {
                disc.first_vertex
            } else {
                0
            }
        });

        // C3: Stage-aware CB patching (hash-matched PS slot by default, never corrupts ps-cb2 UnityPerDraw/ShadowData!)
        let cs_vs_slot = draw
            .cb2_patch_cs
            .as_ref()
            .and_then(|p| p.vs_cb_slot)
            .or(draw.vs_cb_slot)
            .unwrap_or(2);
        let cs_ps_slot = resolve_ps_cb_target_slot(
            draw.cb2_patch_cs
                .as_ref()
                .and_then(|p| p.ps_cb_slot)
                .or(draw.ps_cb_slot),
            cs_vs_slot,
            disc,
        );
        let f4_vs_slot = draw.vs_cb_slot.unwrap_or(2);
        let f4_ps_slot = resolve_ps_cb_target_slot(draw.ps_cb_slot, f4_vs_slot, disc);

        let mut build_static_cb = |dx: &mut Dx11Renderer,
                                   stage_cbs: &HashMap<u32, (PathBuf, String)>,
                                   slot: u32,
                                   apply_cs: bool,
                                   apply_f4: bool|
         -> Result<Option<ID3D11Buffer>> {
            let Some((p, _)) = stage_cbs.get(&slot) else {
                return Ok(None);
            };
            if !(apply_cs && draw.cb2_patch_cs.is_some())
                && !(apply_f4 && !draw.cb2_float4_overrides.is_empty())
            {
                return Ok(Some(files.immutable(dx, p, D3D11_BIND_CONSTANT_BUFFER, "cb")?.0));
            }
            let mut b = files.constant(p)?.to_vec();
            if apply_cs {
                if let Some(ref patch) = draw.cb2_patch_cs {
                    let hlsl_path = PathBuf::from(&patch.hlsl);
                    let key = (
                        hlsl_path.clone(),
                        fnv1a_64(&b),
                        b.len(),
                        patch.ini_idx,
                        [
                            patch.ini_val[0].to_bits(),
                            patch.ini_val[1].to_bits(),
                            patch.ini_val[2].to_bits(),
                            patch.ini_val[3].to_bits(),
                        ],
                    );
                    if let Some(cached) = cs_patch_cache.get(&key) {
                        b = cached.clone();
                    } else {
                        b = dx.run_cb_patch_cs(&hlsl_path, &b, patch.ini_idx, patch.ini_val)?;
                        cs_patch_cache.insert(key, b.clone());
                    }
                }
            }
            if apply_f4 && !draw.cb2_float4_overrides.is_empty() {
                let mut f = read_f32_vec(&b);
                for (&idx, &val) in &draw.cb2_float4_overrides {
                    if idx * 4 + 4 <= f.len() {
                        f[idx * 4..idx * 4 + 4].copy_from_slice(&val);
                    }
                }
                b = write_f32_vec(&f);
            }
            Ok(Some(dx.create_buffer(&b, D3D11_BIND_CONSTANT_BUFFER, 0)?))
        };

        let mut vs_cbs_static: Vec<Option<ID3D11Buffer>> = vec![None; 7];
        let mut ps_cbs_static: Vec<Option<ID3D11Buffer>> = vec![None; 7];
        for slot in 1..7u32 {
            vs_cbs_static[slot as usize] = build_static_cb(
                dx,
                &disc.vs_cbs,
                slot,
                slot == cs_vs_slot,
                slot == f4_vs_slot,
            )?;
            ps_cbs_static[slot as usize] = build_static_cb(
                dx,
                &disc.ps_cbs,
                slot,
                cs_ps_slot == Some(slot),
                f4_ps_slot == Some(slot),
            )?;
        }

        // H9: Load vs-t* SRVs (required by Face / Face Outline / Face-HairShadow VS `sample_l t0, s0`)
        let vs_tex_count = disc
            .vs_tex
            .keys()
            .copied()
            .max()
            .map(|m| (m as usize + 1).min(16))
            .unwrap_or(0);
        let mut vs_srvs: Vec<Option<ID3D11ShaderResourceView>> = Vec::with_capacity(vs_tex_count);
        for slot in 0..vs_tex_count as u32 {
            if let Some(p) = disc.vs_tex.get(&slot) {
                let (srv, _, _) = dx.load_texture_srv_with_dims(p, None)?;
                vs_srvs.push(Some(srv));
            } else {
                vs_srvs.push(None);
            }
        }
        max_vs_srvs = max_vs_srvs.max(vs_srvs.len());

        // H8: Bind PS SRVs up to reflected `max_tex_slot` (at least 13, up to 32), reflection-driven shadow & view dims
        let tex_count = ((ps_refl.max_tex_slot as usize) + 1).max(13).min(32);
        let mut ps_srvs: Vec<Option<ID3D11ShaderResourceView>> = Vec::with_capacity(tex_count);
        let mut clamp_hint_slots: u16 = 0;

        for slot in 0..tex_count as u32 {
            let is_shadow = slot < 32 && (ps_refl.shadow_tex_slots & (1u32 << slot)) != 0;
            let is_array = slot < 32 && (ps_refl.array_tex_slots & (1u32 << slot)) != 0;
            let is_cube = slot < 32 && (ps_refl.cube_tex_slots & (1u32 << slot)) != 0;

            let (mut srv, tex_h) = if let Some(ov_path) = draw.tex_overrides.get(&slot) {
                // Explicit `draw.tex_overrides` ALWAYS takes precedence (even over "lit" shadow mode!)
                let p = Path::new(ov_path);
                let force_srgb = infer_user_override_srgb(p, is_shadow, is_array, is_cube);
                let (s, _w, h) = dx.load_texture_srv_with_dims(p, force_srgb)?;
                (s, h)
            } else if shadow_mode == ShadowMode::Lit && is_shadow {
                (lit_shadow_srv.clone(), 1)
            } else if let Some(dump_p) = disc.ps_tex.get(&slot) {
                let is_dds = dump_p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("dds"))
                    .unwrap_or(false);
                // DDS uses its own DXGI SRGB/UNORM header; non-DDS shadow/array/cube stay linear;
                // other dump JPG/PNGs defer to `dx11.rs` `!S!=` / `_SRGB` filename hint (`None`).
                let force_srgb = if is_dds {
                    None
                } else if is_shadow || is_array || is_cube {
                    Some(false)
                } else {
                    None
                };
                let (s, _w, h) = dx.load_texture_srv_with_dims(dump_p, force_srgb)?;
                (s, h)
            } else if is_cube {
                (fallback_cube_srv.clone(), 1)
            } else if is_array {
                (fallback_array_srv.clone(), 1)
            } else if slot == 1 && (ps_refl.shadow_tex_slots & 1) == 0 && !is_shadow {
                (dx.flat_nrm_srv.clone(), 1)
            } else if slot == 6 && ps_refl.light_base == Some(2754) {
                (dx.black_srv.clone(), 1)
            } else {
                (dx.white_srv.clone(), 1)
            };

            if is_array {
                srv = dx.ensure_array_srv(&srv)?;
            } else if is_cube {
                srv = dx.ensure_cube_srv(&srv, [0, 0, 0, 255])?;
            }
            if slot < 16 && tex_h > 1 && tex_h <= 32 {
                clamp_hint_slots |= 1u16 << slot;
            }
            ps_srvs.push(Some(srv));
        }
        max_ps_srvs = max_ps_srvs.max(ps_srvs.len());

        // C2: Per-draw reflection-driven PS samplers (s0..=max_sampler_slot, padded to 16 to avoid cross-draw leaks)
        let samp_count = ((ps_refl.max_sampler_slot as usize) + 1).clamp(8, 16);
        let mut ps_samplers: Vec<Option<ID3D11SamplerState>> = vec![None; 16];
        for s in 0..samp_count {
            let bit = 1u16 << s;
            let samp = if (ps_refl.cmp_samplers & bit) != 0 {
                cmp_samp.clone()
            } else if (ps_refl.matcap_or_clamp_samplers & bit) != 0
                || ((clamp_hint_slots & bit) != 0 && ps_refl.matcap_or_clamp_samplers == 0)
            {
                clamp_samp.clone()
            } else {
                wrap_samp.clone()
            };
            ps_samplers[s] = Some(samp);
        }

        out.push(PreparedDraw {
            vs,
            ps,
            il,
            rs,
            blend_state,
            dss_override,
            stencil_ref,
            vb0,
            vb0_stride,
            vb1,
            vb1_stride,
            ib,
            ib_fmt,
            ib_byte_offset,
            idx_start,
            idx_count,
            base_vertex,
            vs_cb0_raw,
            ps_cb0_raw,
            vs_cb0_base,
            ps_cb0_base,
            vs_cb0_buf,
            ps_cb0_buf,
            vs_cb1_base: if cb1_orig.is_empty() { None } else { Some(cb1_orig) },
            vs_cb1_dyn: None,
            uses_head_basis: ps_refl.uses_head_basis,
            vs_cbs_static,
            ps_cbs_static,
            vs_srvs,
            ps_srvs,
            ps_samplers,
        });
    }

    // Pad all draws' SRV slices to uniform scene max so higher slots from draw i never leak to draw i+1
    for d in &mut out {
        d.ps_srvs.resize(max_ps_srvs, None);
        if max_vs_srvs > 0 {
            d.vs_srvs.resize(max_vs_srvs, None);
        }
    }

    Ok((out, max_ps_srvs, max_vs_srvs))
}

#[allow(clippy::too_many_arguments)]
unsafe fn execute_render_pass(
    dx: &Dx11Renderer,
    rtv0: &ID3D11RenderTargetView,
    dsv: &ID3D11DepthStencilView,
    dss: &ID3D11DepthStencilState,
    vs_sampler: &ID3D11SamplerState,
    clear_color: &[f32; 4],
    clear_stencil: bool,
    render_w: u32,
    render_h: u32,
    draws: &[PreparedDraw],
    jx_px: f32,
    jy_px: f32,
    zero_base_jitter: bool,
) -> Result<()> {
    // Clear RGB to `scene.clear_color` and Alpha to `0.0` so untouched background pixels carry
    // exact zero alpha coverage (ensuring clean foreground masking for Bloom & `mean_hdr`!).
    let rtv_clear = [clear_color[0], clear_color[1], clear_color[2], 0.0];
    dx.ctx.ClearRenderTargetView(rtv0, &rtv_clear);
    let clear_flags = if clear_stencil {
        (D3D11_CLEAR_DEPTH.0 | D3D11_CLEAR_STENCIL.0) as u32
    } else {
        D3D11_CLEAR_DEPTH.0 as u32
    };
    dx.ctx.ClearDepthStencilView(dsv, clear_flags, 0.0, 0);

    let rtvs = [Some(rtv0.clone())];
    dx.ctx.OMSetRenderTargets(Some(&rtvs), dsv);
    dx.ctx.OMSetDepthStencilState(dss, 0);
    dx.ctx.OMSetBlendState(None, None, 0xFFFFFFFF);

    let vp = D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: render_w as f32,
        Height: render_h as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    dx.ctx.RSSetViewports(Some(&[vp]));
    let vs_samps = [Some(vs_sampler.clone())];
    dx.ctx.VSSetSamplers(0, Some(&vs_samps));

    for d in draws {
        dx.ctx.RSSetState(&d.rs);
        if let Some(ref bs) = d.blend_state {
            dx.ctx.OMSetBlendState(bs, None, 0xFFFFFFFF);
        } else {
            dx.ctx.OMSetBlendState(None, None, 0xFFFFFFFF);
        }
        if let Some(ref dss_custom) = d.dss_override {
            dx.ctx.OMSetDepthStencilState(dss_custom, d.stencil_ref);
        } else {
            dx.ctx.OMSetDepthStencilState(dss, 0);
        }
        dx.ctx.IASetInputLayout(&d.il);
        dx.ctx
            .IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        let vbs = [
            Some(d.vb0.clone()),
            Some(d.vb1.clone()),
            None,
            Some(d.vb0.clone()),
        ];
        let strides = [d.vb0_stride, d.vb1_stride, 0u32, d.vb0_stride];
        let offsets = [0u32, 0u32, 0u32, 0u32];
        dx.ctx.IASetVertexBuffers(
            0,
            4,
            Some(vbs.as_ptr()),
            Some(strides.as_ptr()),
            Some(offsets.as_ptr()),
        );
        dx.ctx.IASetIndexBuffer(&d.ib, d.ib_fmt, d.ib_byte_offset);

        let mut vs_cbs = d.vs_cbs_static.clone();
        if let (Some(ref base), Some(ref buf)) = (&d.vs_cb0_base, &d.vs_cb0_buf) {
            let b = apply_cb0_jitter(base, jx_px, jy_px, render_w, render_h, zero_base_jitter);
            dx.update_dynamic_cb(buf, &b)?;
            vs_cbs[0] = Some(buf.clone());
        }
        let mut ps_cbs = d.ps_cbs_static.clone();
        if let (Some(ref base), Some(ref buf)) = (&d.ps_cb0_base, &d.ps_cb0_buf) {
            let b = apply_cb0_jitter(base, jx_px, jy_px, render_w, render_h, zero_base_jitter);
            dx.update_dynamic_cb(buf, &b)?;
            ps_cbs[0] = Some(buf.clone());
        }

        dx.ctx.VSSetShader(&d.vs, None);
        dx.ctx.VSSetConstantBuffers(0, Some(&vs_cbs));
        if !d.vs_srvs.is_empty() {
            dx.ctx.VSSetShaderResources(0, Some(&d.vs_srvs));
        }
        dx.ctx.PSSetShader(&d.ps, None);
        dx.ctx.PSSetConstantBuffers(0, Some(&ps_cbs));
        dx.ctx.PSSetShaderResources(0, Some(&d.ps_srvs));
        dx.ctx.PSSetSamplers(0, Some(&d.ps_samplers));

        dx.ctx.DrawIndexed(d.idx_count, d.idx_start, d.base_vertex);
    }
    Ok(())
}

/// Read back an `R16G16B16A16_FLOAT` texture into a flat sanitized `[r, g, b, fg_cov]` HDR buffer (row-major).
unsafe fn readback_hdr_rgba(
    dx: &Dx11Renderer,
    tex: &ID3D11Texture2D,
    w: u32,
    h: u32,
    clear_color: &[f32; 4],
) -> Result<Vec<[f32; 4]>> {
    let stg_desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_STAGING,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        ..Default::default()
    };
    let mut stg = None;
    dx.device.CreateTexture2D(&stg_desc, None, Some(&mut stg))?;
    let stg = stg.unwrap();
    dx.ctx.CopyResource(&stg, tex);

    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    dx.ctx.Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
    let row_bytes = mapped.RowPitch as usize;
    let ptr = mapped.pData as *const u8;

    let mut out = vec![[0.0f32; 4]; (w as usize) * (h as usize)];
    for y in 0..h {
        let row_ptr = ptr.add((y as usize) * row_bytes) as *const u16;
        let dst_row = (y as usize) * (w as usize);
        for x in 0..w {
            let p = row_ptr.add((x as usize) * 4);
            let r = sanitize_hdr(f16_to_f32(*p));
            let g = sanitize_hdr(f16_to_f32(*p.add(1)));
            let b = sanitize_hdr(f16_to_f32(*p.add(2)));
            let a = sanitize_hdr(f16_to_f32(*p.add(3)));
            let is_fg = a > 1e-3
                || (r - clear_color[0]).abs() >= 2e-3
                || (g - clear_color[1]).abs() >= 2e-3
                || (b - clear_color[2]).abs() >= 2e-3;
            out[dst_row + x as usize] = [r, g, b, if is_fg { 1.0 } else { 0.0 }];
        }
    }
    dx.ctx.Unmap(&stg, 0);
    Ok(out)
}

fn downsample_box_linear(src: &[[f32; 4]], out_w: u32, out_h: u32, scale: u32) -> Vec<[f32; 4]> {
    let src_w = (out_w as usize) * (scale as usize);
    let inv = 1.0f32 / ((scale * scale) as f32);
    let mut dst = vec![[0.0f32; 4]; (out_w as usize) * (out_h as usize)];
    for y in 0..out_h as usize {
        for x in 0..out_w as usize {
            let mut acc = [0.0f32; 4];
            for sy in 0..scale as usize {
                let row = (y * (scale as usize) + sy) * src_w + x * (scale as usize);
                for sx in 0..scale as usize {
                    let c = src[row + sx];
                    acc[0] += sanitize_hdr(c[0]);
                    acc[1] += sanitize_hdr(c[1]);
                    acc[2] += sanitize_hdr(c[2]);
                    acc[3] += sanitize_hdr(c[3]).min(1.0);
                }
            }
            dst[y * (out_w as usize) + x] =
                [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    }
    dst
}

fn rig_source_from_cli(spec: &str) -> sequence::RigSource {
    let p = Path::new(spec);
    if p.exists() || spec.ends_with(".json") || spec.contains('\\') || spec.contains('/') {
        sequence::RigSource::Path {
            path: spec.to_string(),
        }
    } else {
        sequence::RigSource::Preset {
            preset: spec.to_string(),
        }
    }
}

// Limit CPU fan-out and avoid resolving paths for unused skin shaders.
fn startup_shaders(scene: &SceneSpec, cli: &CliOverrides) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut add = |name: &str| {
        if paths.len() == 4 {
            return;
        }
        if let Ok(path) = fs::canonicalize(name) {
            if !paths.contains(&path) {
                paths.push(path);
            }
        }
    };
    let physics = if let Some(seq) = &scene.sequence {
        seq.physics_cs.as_ref()
    } else {
        scene.pose.as_ref().and_then(|p| p.physics_cs.as_ref())
    };
    if let Some(p) = physics {
        add(&p.pass1_hlsl);
    }
    let skin = scene.sequence.is_some() || scene.pose.is_some() || cli.pose.is_some();
    let mut groups = std::collections::HashSet::new();
    for draw in &scene.draws {
        if let Some(patch) = &draw.cb2_patch_cs {
            add(&patch.hlsl);
        }
        if skin
            && draw.skin_weights.is_some()
            && draw.skin_group.as_ref().is_none_or(|g| groups.insert(g))
        {
            if let Some(path) = &draw.skin_cs_hlsl {
                add(path);
            }
        }
    }
    paths
}

#[derive(Default)]
struct Batch {
    files: assets::SceneFiles,
    discoveries: HashMap<(String, String), DiscoveredDraw>,
    output: Option<FrameOutput>,
}

impl Batch {
    fn finish(&mut self, dx: &Dx11Renderer) -> Result<()> {
        if let Some(mut out) = self.output.take() {
            out.queue.finish(dx, out.resolver.as_deref())?;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let cli = parse_cli()?;
    if cli.list_poses {
        let cat = pose::PoseCatalog::load_or_builtin(cli.pose_file.as_deref())?;
        println!("Available pose presets ({}):", cat.poses.len());
        for p in &cat.poses {
            let aliases = if p.aliases.is_empty() {
                String::new()
            } else {
                format!(" [aliases: {}]", p.aliases.join(", "))
            };
            println!("  {:8} ({:10}) {}{}", p.id, p.category, p.name, aliases);
        }
        return Ok(());
    }

    let mut batch = Batch::default();
    let mut renderer = None;
    let mut dlss_ctx: Option<NgxDlssContext> = None;
    let started_all = std::time::Instant::now();
    let result = (|| -> Result<()> {
        for spec_path in &cli.scenes {
            let raw =
                fs::read_to_string(spec_path).with_context(|| format!("read {}", spec_path))?;
            let mut scene: SceneSpec =
                serde_json::from_str(&raw).with_context(|| format!("parse {}", spec_path))?;
            if renderer.is_none() {
                let start = std::time::Instant::now();
                let files = startup_shaders(&scene, &cli);
                let count = files.len();
                let textures: std::collections::BTreeSet<_> = scene
                    .draws
                    .iter()
                    .flat_map(|d| d.tex_overrides.iter())
                    .filter(|(slot, _)| **slot < 32)
                    .map(|(_, path)| PathBuf::from(path))
                    .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("dds")))
                    .collect();
                renderer = Some(Dx11Renderer::with_startup_assets(
                    files,
                    textures.into_iter().take(64).collect(),
                )?);
                if cli.profile {
                    eprintln!(
                        "PROFILE device_ms={:.3} shader_jobs={count}",
                        start.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
            let started = std::time::Instant::now();
            let dx = renderer.as_mut().unwrap();
            if !cli.batch || batch.files.over_budget() || batch.discoveries.len() > 4096 {
                batch.files = assets::SceneFiles::default();
                batch.discoveries.clear();
                dx.paths.clear();
            }
            render_scene(dx, &mut dlss_ctx, &mut scene, &cli, &mut batch)?;
            dx.finish_first_scene();
            if cli.profile {
                eprintln!(
                    "PROFILE scene_ms={:.3}",
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        Ok(())
    })();
    // Flush earlier jobs even when a later JSON fails. An I/O error already
    // returned by enqueue must survive the writer's subsequent disconnection.
    let drained = renderer.as_ref().map_or(Ok(()), |dx| batch.finish(dx));
    result.and(drained)?;
    // Release the NGX context before the hardware device.
    if dlss_ctx.is_some() {
        let shutdown = std::time::Instant::now();
        drop(dlss_ctx);
        if cli.profile {
            eprintln!("PROFILE ngx_shutdown_ms={:.3}", shutdown.elapsed().as_secs_f64() * 1000.0);
        }
    }
    if cli.profile {
        eprintln!(
            "PROFILE total_ms={:.3}",
            started_all.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(())
}

fn render_scene(
    dx: &mut Dx11Renderer,
    dlss_ctx: &mut Option<NgxDlssContext>,
    scene: &mut SceneSpec,
    cli: &CliOverrides,
    batch: &mut Batch,
) -> Result<()> {
    let started = std::time::Instant::now();
    // Resolve CLI `--pose` / `--pose-rig` / `--pose-file` / `--pose-camera` overrides before camera/lighting setup.
    if let Some(ref cli_pose) = cli.pose {
        if let Some(ref mut ps) = scene.pose {
            ps.preset = cli_pose.clone();
            if let Some(ref pf) = cli.pose_file {
                ps.poses_path = Some(pf.display().to_string());
            }
            if let Some(ref pr) = cli.pose_rig {
                ps.rig = rig_source_from_cli(pr);
            }
            if cli.pose_camera {
                ps.use_pose_camera = true;
            }
        } else if let Some(ref mut seq) = scene.sequence {
            if let motion::MotionSpec::PosePreset {
                ref mut preset,
                ref mut poses_path,
                ..
            } = seq.motion
            {
                *preset = cli_pose.clone();
                if let Some(ref pf) = cli.pose_file {
                    *poses_path = Some(pf.display().to_string());
                }
            } else {
                seq.motion = motion::MotionSpec::PosePreset {
                    preset: cli_pose.clone(),
                    poses_path: cli.pose_file.as_ref().map(|p| p.display().to_string()),
                    fps: 60.0,
                    frames: 1,
                    transition_from: None,
                    transition_sec: 0.0,
                    facing_yaw_deg: 0.0,
                };
            }
            if let Some(ref pr) = cli.pose_rig {
                seq.rig = rig_source_from_cli(pr);
            }
        } else {
            let rig_str = cli
                .pose_rig
                .as_deref()
                .ok_or_else(|| anyhow!("--pose on a scene without `pose` or `sequence` requires --pose-rig <preset|path>"))?;
            scene.pose = Some(sequence::PoseSceneSpec {
                rig: rig_source_from_cli(rig_str),
                preset: cli_pose.clone(),
                poses_path: cli.pose_file.as_ref().map(|p| p.display().to_string()),
                facing_yaw_deg: 0.0,
                use_pose_camera: cli.pose_camera,
                substep_hz: 240.0,
                warmup_frames: 30,
                native_mode: cli.native_mode,
                physics_cs: None,
                apply_root_to_cb1: true,
            });
        }
    }

    // Apply pose preset's recommended camera framing when `use_pose_camera` or `--pose-camera` is active.
    let active_pose_for_cam: Option<(String, Option<PathBuf>, bool)> = if let Some(ref ps) = scene.pose {
        Some((
            ps.preset.clone(),
            cli.pose_file
                .clone()
                .or_else(|| ps.poses_path.as_ref().map(PathBuf::from)),
            ps.use_pose_camera || cli.pose_camera,
        ))
    } else if let Some(ref seq) = scene.sequence {
        if let motion::MotionSpec::PosePreset {
            ref preset,
            ref poses_path,
            ..
        } = seq.motion
        {
            Some((
                preset.clone(),
                cli.pose_file
                    .clone()
                    .or_else(|| poses_path.as_ref().map(PathBuf::from)),
                cli.pose_camera,
            ))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((preset_id, catalog_path, true)) = active_pose_for_cam {
        let cat = pose::PoseCatalog::load_or_builtin(catalog_path.as_deref())?;
        let def = cat.find(&preset_id)?;
        if let Some(ref hint) = def.camera_hint {
            let sun_yaw_offset_deg = scene.camera.as_ref().and_then(|c| c.sun_yaw_offset_deg);
            let roll_deg = scene.camera.as_ref().and_then(|c| c.roll_deg);
            scene.camera = Some(CameraSpec {
                target_local: hint.target_local,
                yaw_deg: hint.yaw_deg,
                pitch_deg: hint.pitch_deg,
                distance: hint.distance,
                fov_deg: hint.fov_deg,
                sun_yaw_offset_deg,
                roll_deg,
            });
        }
    }
    let out_w = scene.width;
    let out_h = scene.height;
    if out_w == 0 || out_h == 0 || out_w > D3D11_MAX_TEX2D_DIM || out_h > D3D11_MAX_TEX2D_DIM {
        bail!(
            "Invalid output dimensions {}x{} (must be in 1..={})",
            out_w,
            out_h,
            D3D11_MAX_TEX2D_DIM
        );
    }
    if !scene.exposure.is_finite() || scene.exposure < 0.0 {
        bail!("Invalid exposure {} (must be finite and >= 0)", scene.exposure);
    }
    let tonemap_mode = parse_tonemap_strict(&scene.tonemap)?;
    let requested_shadow_mode = parse_shadow_mode_strict(&scene.shadow_mode)?;
    let shadow_cmp = parse_shadow_cmp_strict(&scene.shadow_cmp)?;
    let lighting_preset = match scene.lighting.as_ref().and_then(|l| l.preset.as_deref()) {
        Some(s) if !s.trim().is_empty() => Some(parse_lighting_preset_strict(s)?),
        _ => None,
    };
    let shadow_mode = resolve_effective_shadow_mode(requested_shadow_mode, scene, lighting_preset);
    let bloom_scale = cli
        .bloom_scale
        .or_else(|| scene.bloom.map(|b| b.0))
        .unwrap_or(1.0);
    if !bloom_scale.is_finite() || bloom_scale < 0.0 {
        bail!("Invalid bloom scale {} (must be finite and >= 0)", bloom_scale);
    }

    let shader_dir = cli
        .shader_dir
        .clone()
        .or_else(|| {
            scene
                .shader_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(default_shader_dir);

    let shader_cache_dir = cli
        .shader_cache_dir
        .clone()
        .or_else(|| {
            scene
                .shader_cache_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            std::env::var_os("APMI_SHADER_CACHE_DIR")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });

    let aa_mode = match cli.aa {
        Some(m) => m,
        None => match scene.aa.as_deref() {
            Some(s) => AaMode::parse(s)?,
            None => AaMode::None,
        },
    };
    let dlss_dll_dir = cli
        .dlss_dll_dir
        .clone()
        .or_else(|| scene.dlss_dll_dir.as_ref().map(PathBuf::from))
        .unwrap_or_else(default_dlss_dll_dir);
    let dlss_preset = match cli.dlss_preset {
        Some(p) => p,
        None => match scene.dlss_preset.as_deref() {
            Some(s) => DlssPreset::parse_strict(s)?,
            None => DlssPreset::K,
        },
    };
    let dlss_auto_exposure = cli
        .dlss_auto_exposure
        .or(scene.dlss_auto_exposure)
        .unwrap_or(false);
    let dlss_jitter_sign = match cli.dlss_jitter_sign.or(scene.dlss_jitter_sign) {
        Some(v) => validate_jitter_sign(v)?,
        None => 1.0,
    };
    let explicit_temporal_frames = match cli.temporal_frames.or(scene.temporal_frames) {
        Some(0) => bail!("temporal_frames must be >= 1"),
        other => other,
    };

    // Initialize (or re-initialize if `dlss_dll_dir` changed across scenes!) NGX DLSS lazily
    let (render_w, render_h) = match aa_mode {
        AaMode::None | AaMode::Taa => (out_w, out_h),
        AaMode::Ssaa2x => (
            out_w.checked_mul(2).ok_or_else(|| anyhow!("width*2 overflow"))?,
            out_h.checked_mul(2).ok_or_else(|| anyhow!("height*2 overflow"))?,
        ),
        AaMode::Ssaa4x => (
            out_w.checked_mul(4).ok_or_else(|| anyhow!("width*4 overflow"))?,
            out_h.checked_mul(4).ok_or_else(|| anyhow!("height*4 overflow"))?,
        ),
        AaMode::Dlss(q) => {
            if dlss_ctx
                .as_ref()
                .map(|c| c.dll_dir() != dlss_dll_dir.as_path())
                .unwrap_or(false)
            {
                *dlss_ctx = None;
            }
            if dlss_ctx.is_none() {
                let log_dir = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.join("ngx_logs")))
                    .unwrap_or_else(|| PathBuf::from("ngx_logs"));
                let init = std::time::Instant::now();
                *dlss_ctx = Some(NgxDlssContext::new(&dx.device, &dlss_dll_dir, &log_dir)?);
                if cli.profile {
                    eprintln!("PROFILE ngx_init_ms={:.3}", init.elapsed().as_secs_f64() * 1000.0);
                }
            }
            dlss_ctx
                .as_mut()
                .unwrap()
                .query_optimal_render_size(out_w, out_h, q)
        }
    };
    if render_w == 0
        || render_h == 0
        || render_w > D3D11_MAX_TEX2D_DIM
        || render_h > D3D11_MAX_TEX2D_DIM
    {
        bail!(
            "Internal render dimensions {}x{} exceed D3D11 2D texture limit (1..={})",
            render_w,
            render_h,
            D3D11_MAX_TEX2D_DIM
        );
    }

    // NVIDIA DLSS Programming Guide §3.4 phase count: ceil(8 * (out/render)^2).max(16)
    let temporal_frames = explicit_temporal_frames.unwrap_or_else(|| match aa_mode {
        AaMode::Dlss(_) => {
            let sx = (out_w as f32) / (render_w as f32);
            let sy = (out_h as f32) / (render_h as f32);
            let scale = sx.max(sy);
            ((8.0 * scale * scale).ceil() as u32).max(16)
        }
        _ => 16,
    });

    if let Some(pass) = &dx.resolver {
        if !pass.matches(out_w, out_h, aa_mode, tonemap_mode == TonemapMode::Ingame) {
            batch.finish(dx)?;
            dx.resolver = None;
        }
    }
    if dx.ingame_post.as_ref().is_some_and(|plan| {
        tonemap_mode != TonemapMode::Ingame || !plan.has_size(out_w, out_h)
    }) {
        dx.ingame_post = None;
    }
    let scene_uses_stencil = scene.draws.iter().any(|d| {
        d.stencil_ref.is_some() || d.stencil_func.is_some() || d.stencil_pass.is_some()
    });

    {
        let targets::Targets { rt0_tex, rtv0, ds_tex, dsv, dss, .. } =
            targets::Targets::acquire(dx, render_w, render_h, scene_uses_stencil)?;

        // C1: Couple `lit_shadow_srv` value to `shadow_cmp` so `"lit"` is ALWAYS 100% lit under both "le" and "ge"!
        let (lit_shadow_val, cmp_samp) = match shadow_cmp {
            ShadowCmp::Le => (65535u16, dx.samp_cmp_le.clone()),
            ShadowCmp::Ge => (0u16, dx.samp_cmp_ge.clone()),
        };
        let lit_shadow_srv = dx.create_1x1_r16_srv(lit_shadow_val)?;

        // M21: Negative MipLODBias when DLSS upscales from lower internal resolution
        let mip_bias = if render_w < out_w || render_h < out_h {
            let rx = (render_w as f32) / (out_w as f32);
            let ry = (render_h as f32) / (out_h as f32);
            rx.min(ry).log2() - 0.5
        } else {
            0.0
        };
        let wrap_samp = if mip_bias < -0.01 {
            dx.create_wrap_sampler_biased(mip_bias)?
        } else {
            dx.samp_wrap.clone()
        };
        let clamp_samp = dx.samp_clamp.clone();

        let (mut prepared, max_ps_srvs, max_vs_srvs) = prepare_draws(
            dx,
            batch,
            scene,
            &shader_dir,
            shader_cache_dir.as_deref(),
            lighting_preset,
            shadow_mode,
            &lit_shadow_srv,
            &wrap_samp,
            &clamp_samp,
            &cmp_samp,
            render_w,
            render_h,
        )?;

        let post = if tonemap_mode == TonemapMode::Ingame {
            let effective_flip_y = scene.flip_y_output ^ scene.camera.is_some();
            let params = match lighting_preset {
                Some(p) if p != LightingPreset::Dump => {
                    build_preset_post_params(p, scene.exposure, bloom_scale, effective_flip_y)
                }
                _ => scene
                    .draws
                    .first()
                    .and_then(|d| {
                        discover_post_from_dump(
                            dx,
                            Path::new(&d.dump_dir),
                            scene.camera.is_some(),
                            scene.exposure,
                            bloom_scale,
                            effective_flip_y,
                        )
                    })
                    .unwrap_or_else(|| {
                        let fallback_p = infer_fallback_preset_from_draws(&prepared);
                        build_preset_post_params(
                            fallback_p,
                            scene.exposure,
                            bloom_scale,
                            effective_flip_y,
                        )
                    }),
            };
            Some(params)
        } else {
            None
        };

        let resolver = if cli.cpu_resolve {
            None
        } else {
            match resolve::Resolver::acquire(dx, out_w, out_h, aa_mode, post.is_some()) {
                Ok(pass) => Some(pass),
                Err(e) => {
                    eprintln!("GPU resolve unavailable, using CPU reference: {e:#}");
                    None
                }
            }
        };
        if cli.profile {
            eprintln!("PROFILE prepare_ms={:.3} resolve={}", started.elapsed().as_secs_f64() * 1000.0,
                if resolver.is_some() { "gpu" } else { "cpu" });
        }
        if scene.sequence.is_none() && scene.output_png.trim().is_empty() {
            if scene.pose.is_some() {
                bail!("Pose scene requires non-empty 'output_png'");
            }
            bail!("Static scene requires non-empty 'output_png' (or provide 'sequence')");
        }

        // Independent stills and single poses may share readback and encoding.
        // Finish before a sequence, incompatible resources, or CPU fallback.
        let overlap = cli.batch && scene.sequence.is_none()
            && resolver.is_some() && post.is_some();
        let reuse = overlap && batch.output.as_ref().is_some_and(|old|
            old.resolver.as_ref().zip(resolver.as_ref())
                .is_some_and(|(a,b)| std::rc::Rc::ptr_eq(a,b)));
        if !reuse { batch.finish(dx)?; }
        let burst = overlap || scene.sequence.as_ref().is_some_and(|s| s.max_render_frames != Some(1));
        // The batch owns the queue even during submission. An early return can
        // never drop a previous scene's pending readbacks before main drains them.
        let output = match &mut batch.output {
            Some(active) => {
                // Reuse requires the very same resolver. Post settings can vary.
                active.post = post;
                active.pose_done = None;
                active
            }
            None => batch.output.insert(FrameOutput {
                post,
                resolver,
                queue: output::Queue::new(out_w, out_h, burst, cli.compact_png, cli.profile)?,
                profile: cli.profile,
                pose_done: None,
            }),
        };
        let submitted = if let Some(ref seq) = scene.sequence {
            sequence::render_sequence(
                dx,
                dlss_ctx,
                scene,
                seq,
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
                &rt0_tex,
                &rtv0,
                &ds_tex,
                &dsv,
                &dss,
                &clamp_samp,
                scene_uses_stencil,
                &mut prepared,
                max_ps_srvs,
                max_vs_srvs,
            )
        } else if let Some(ref pose_spec) = scene.pose {
            sequence::render_single_pose(
                dx,
                dlss_ctx,
                scene,
                pose_spec,
                Path::new(&scene.output_png),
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
                &rt0_tex,
                &rtv0,
                &ds_tex,
                &dsv,
                &dss,
                &clamp_samp,
                scene_uses_stencil,
                &mut prepared,
                max_ps_srvs,
                max_vs_srvs,
            )
        } else {
            render_prepared_frame_to_png(
                dx,
                dlss_ctx,
                scene,
                Path::new(&scene.output_png),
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
                &rt0_tex,
                &rtv0,
                &ds_tex,
                &dsv,
                &dss,
                &clamp_samp,
                scene_uses_stencil,
                &prepared,
                max_ps_srvs,
                max_vs_srvs,
            )
        };

        if overlap {
            return submitted;
        }
        // render_sequence still drains before SEQUENCE DONE. On an earlier
        // error, finish the already submitted frames and keep that first error.
        let drained = batch.finish(dx);
        submitted.and(drained)?;
    }

    Ok(())
}

pub(crate) struct FrameOutput {
    post: Option<IngamePostParams>,
    resolver: Option<std::rc::Rc<resolve::Resolver>>,
    queue: output::Queue,
    profile: bool,
    pose_done: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_prepared_frame_to_png(
    dx: &mut Dx11Renderer,
    dlss_ctx: &mut Option<NgxDlssContext>,
    scene: &SceneSpec,
    output_png: &Path,
    out_w: u32,
    out_h: u32,
    render_w: u32,
    render_h: u32,
    aa_mode: AaMode,
    tonemap_mode: TonemapMode,
    output: &mut FrameOutput,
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
    prepared: &[PreparedDraw],
    max_ps_srvs: usize,
    max_vs_srvs: usize,
) -> Result<()> {
    unsafe {
        let started = std::time::Instant::now();
        let gpu = output.resolver.as_deref();
        let empty_ps_srvs: Vec<Option<ID3D11ShaderResourceView>> = vec![None; max_ps_srvs];
        let empty_vs_srvs: Vec<Option<ID3D11ShaderResourceView>> = vec![None; max_vs_srvs];

        // Execute selected AA pipeline to produce final Linear HDR + foreground coverage at (out_w, out_h).
        // L23: Pass `zero_base_jitter = true` consistently across ALL modes so `ssaa4x` matches `taa`/`dlaa`.
        let cpu_hdr: Option<Vec<[f32; 4]>> = match aa_mode {
            AaMode::None | AaMode::Ssaa2x | AaMode::Ssaa4x => {
                execute_render_pass(
                    dx, rtv0, dsv, dss, clamp_samp, &scene.clear_color, scene_uses_stencil,
                    render_w, render_h, prepared, 0.0, 0.0, true,
                )?;
                if let Some(pass) = gpu {
                    pass.sample(dx, rt0_tex, scene, 0, 1)?;
                    None
                } else {
                    let hi = readback_hdr_rgba(dx, rt0_tex, render_w, render_h, &scene.clear_color)?;
                    Some(if aa_mode == AaMode::None { hi } else {
                        downsample_box_linear(&hi, out_w, out_h, render_w / out_w)
                    })
                }
            }
            AaMode::Taa => {
                let n = temporal_frames;
                let count = if gpu.is_some() { 0 } else { (out_w * out_h) as usize };
                let mut accum = vec![[0.0f64; 3]; count];
                let mut cov_sum = vec![0.0f64; count];
                let mut w_sum = vec![0.0f64; count];
                for f in 0..n {
                    let jx = halton(f + 1, 2) - 0.5;
                    let jy = halton(f + 1, 3) - 0.5;
                    execute_render_pass(
                        dx,
                        rtv0,
                        dsv,
                        dss,
                        clamp_samp,
                        &scene.clear_color,
                        scene_uses_stencil,
                        render_w,
                        render_h,
                        prepared,
                        jx,
                        jy,
                        true,
                    )?;
                    if let Some(pass) = gpu {
                        pass.sample(dx, rt0_tex, scene, f, n)?;
                        continue;
                    }
                    let frame =
                        readback_hdr_rgba(dx, rt0_tex, render_w, render_h, &scene.clear_color)?;
                    // Karis luminance weighting on sanitized non-negative finite HDR
                    for (i, c) in frame.iter().enumerate() {
                        let r = sanitize_hdr(c[0]) as f64;
                        let g = sanitize_hdr(c[1]) as f64;
                        let b = sanitize_hdr(c[2]) as f64;
                        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
                        let kw = 1.0 / (1.0 + luma);
                        accum[i][0] += r * kw;
                        accum[i][1] += g * kw;
                        accum[i][2] += b * kw;
                        cov_sum[i] += (c[3].clamp(0.0, 1.0)) as f64;
                        w_sum[i] += kw;
                    }
                }
                let inv_n = 1.0 / (n as f64);
                gpu.is_none().then(|| accum
                    .into_iter()
                    .zip(w_sum)
                    .zip(cov_sum)
                    .map(|((a, ws), cs)| {
                        let inv = if ws > 1e-12 { 1.0 / ws } else { 0.0 };
                        [
                            (a[0] * inv) as f32,
                            (a[1] * inv) as f32,
                            (a[2] * inv) as f32,
                            ((cs * inv_n) as f32).clamp(0.0, 1.0),
                        ]
                    })
                    .collect())
            }
            AaMode::Dlss(quality) => {
                // Dedicated static-scene zero motion vector buffer (R16G16_FLOAT)
                let mv_desc = D3D11_TEXTURE2D_DESC {
                    Width: render_w,
                    Height: render_h,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_R16G16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                    ..Default::default()
                };
                let mut mv_tex = None;
                dx.device.CreateTexture2D(&mv_desc, None, Some(&mut mv_tex))?;
                let mv_tex = mv_tex.unwrap();
                let mut mv_rtv = None;
                dx.device
                    .CreateRenderTargetView(&mv_tex, None, Some(&mut mv_rtv))?;
                dx.ctx
                    .ClearRenderTargetView(mv_rtv.as_ref().unwrap(), &[0.0, 0.0, 0.0, 0.0]);

                // DLSS Output texture (MUST have UNORDERED_ACCESS!)
                let out_desc = D3D11_TEXTURE2D_DESC {
                    Width: out_w,
                    Height: out_h,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0
                        | D3D11_BIND_SHADER_RESOURCE.0
                        | D3D11_BIND_RENDER_TARGET.0) as u32,
                    ..Default::default()
                };
                let mut dlss_out = None;
                dx.device
                    .CreateTexture2D(&out_desc, None, Some(&mut dlss_out))?;
                let dlss_out = dlss_out.unwrap();

                let dlss = dlss_ctx.as_mut().unwrap();
                let feature = std::time::Instant::now();
                dlss.ensure_feature(
                    &dx.ctx,
                    render_w,
                    render_h,
                    out_w,
                    out_h,
                    quality,
                    dlss_preset,
                    dlss_auto_exposure,
                )?;
                if output.profile {
                    eprintln!("PROFILE ngx_feature_ms={:.3}", feature.elapsed().as_secs_f64() * 1000.0);
                }

                for f in 0..temporal_frames {
                    let jx = halton(f + 1, 2) - 0.5;
                    let jy = halton(f + 1, 3) - 0.5;
                    execute_render_pass(
                        dx,
                        rtv0,
                        dsv,
                        dss,
                        clamp_samp,
                        &scene.clear_color,
                        scene_uses_stencil,
                        render_w,
                        render_h,
                        prepared,
                        jx,
                        jy,
                        true,
                    )?;
                    // Unbind RTVs/DSV/SRVs before GPU HDR sanitize & DLSS evaluation (zero D3D11 R/W hazard)
                    dx.ctx.OMSetRenderTargets(None, None);
                    dx.ctx.PSSetShaderResources(0, Some(&empty_ps_srvs));
                    if !empty_vs_srvs.is_empty() {
                        dx.ctx.VSSetShaderResources(0, Some(&empty_vs_srvs));
                    }

                    // H13: Clamp NaN / ±Inf / negative HDR in-place on GPU before DLSS neural receptive field
                    dx.sanitize_hdr_uav(rt0_tex, render_w, render_h)?;

                    dlss.evaluate(
                        &dx.ctx,
                        rt0_tex,
                        ds_tex,
                        &mv_tex,
                        &dlss_out,
                        render_w,
                        render_h,
                        jx * dlss_jitter_sign,
                        jy * dlss_jitter_sign,
                        f == 0,
                    )?;
                }

                if let Some(pass) = gpu {
                    pass.sample(dx, &dlss_out, scene, 0, 1)?;
                    None
                } else {
                    Some(readback_hdr_rgba(dx, &dlss_out, out_w, out_h, &scene.clear_color)?)
                }
            }
        };

        // Unbind before reading back or reusing the targets in another pass.
        dx.ctx.OMSetRenderTargets(None, None);
        dx.ctx.PSSetShaderResources(0, Some(&empty_ps_srvs));
        if !empty_vs_srvs.is_empty() {
            dx.ctx.VSSetShaderResources(0, Some(&empty_vs_srvs));
        }

        // H7: `patch_cb0_camera` emits Unity-native `cb0[49].y = -fy` (upside-down RT), so XOR with `camera.is_some()`
        // keeps custom-camera PNGs upright while preserving exact backwards compatibility for `camera: None` scenes!
        let effective_flip_y = scene.flip_y_output ^ scene.camera.is_some();

        let ticket = output::Ticket {
            path: output_png.to_path_buf(),
            pose_done: output.pose_done.take(),
            description: format!("{}x{}, render={}x{}, aa={}, frames={}, draws={}",
                out_w, out_h, render_w, render_h, aa_mode.label(), temporal_frames, scene.draws.len()),
            started,
        };
        if let (Some(pass), Some(post)) = (gpu, &output.post) {
            return output.queue.enqueue(dx, pass, post, ticket);
        }
        {
            let final_hdr = match cpu_hdr {
                Some(pixels) => pixels,
                None => gpu.context("missing HDR source")?.pixels(dx)?,
            };
            let mut fg_count = 0u64;
            let mut fg_sum = [0.0f64; 3];
            for c in &final_hdr {
                if c[3] > 1e-3 {
                    fg_count += 1;
                    fg_sum[0] += sanitize_hdr(c[0] * scene.exposure) as f64;
                    fg_sum[1] += sanitize_hdr(c[1] * scene.exposure) as f64;
                    fg_sum[2] += sanitize_hdr(c[2] * scene.exposure) as f64;
                }
            }

            let rgba = if let Some(post) = &output.post {
                dx.run_ingame_post(&final_hdr, out_w, out_h, post)?
            } else {
                tonemap_rows(&final_hdr, out_w as usize, out_h as usize,
                    effective_flip_y, scene.exposure, tonemap_mode)
            };

            output.queue.submit(ticket, rgba, (fg_count, fg_sum))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parallel_tonemap_matches_scalar_with_flips_and_special_values() {
        let (w, h) = (521, 307);
        let mut seed = 171u32;
        let hdr: Vec<[f32; 4]> = (0..w * h)
            .map(|i| match i % 19 {
                0..=3 => [0.0; 4],
                4 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
                5..=8 => [0.0031308, 0.04045, 0.18, 1.0],
                _ => std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 4194304.0 - 0.25
                }),
            })
            .collect();
        for mode in [
            TonemapMode::Srgb,
            TonemapMode::Aces,
            TonemapMode::Reinhard,
            TonemapMode::IngameLegacy,
        ] {
            for flip in [false, true] {
                let got = tonemap_rows(&hdr, w, h, flip, 1.3, mode);
                for y in 0..h {
                    for x in 0..w {
                        let c = hdr[(if flip { h - 1 - y } else { y }) * w + x];
                        let [r, g, b, _] = c.map(|v| sanitize_hdr(v * 1.3));
                        let [r, g, b] = tonemap_rgb(r, g, b, mode);
                        let off = (w * y + x) * 4;
                        assert_eq!(
                            &got[off..off + 4],
                            &[r, g, b, 255],
                            "{mode:?} {flip} {x},{y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_sanitize_and_tonemap_non_finite() {
        assert_eq!(sanitize_hdr(f32::NAN), 0.0);
        assert_eq!(sanitize_hdr(f32::INFINITY), 65504.0);
        assert_eq!(sanitize_hdr(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_hdr(-5.0), 0.0);

        for mode in [
            TonemapMode::Ingame,
            TonemapMode::Srgb,
            TonemapMode::Reinhard,
            TonemapMode::Aces,
        ] {
            let inf_rgb = tonemap_rgb(f32::INFINITY, f32::INFINITY, f32::INFINITY, mode);
            assert!(
                inf_rgb[0] >= 250 && inf_rgb[1] >= 250 && inf_rgb[2] >= 250,
                "mode {:?} turned +Inf dark: {:?}",
                mode,
                inf_rgb
            );
            let nan_rgb = tonemap_rgb(f32::NAN, 0.5, 0.5, mode);
            assert_eq!(nan_rgb[0], 0, "mode {:?} NaN channel should clamp to 0", mode);
            assert!(nan_rgb[1] > 100 && nan_rgb[2] > 100);
        }

        // Single +Inf channel in Ingame must not poison sibling RGB channels
        let one_inf = tonemap_rgb(f32::INFINITY, 0.2, 0.2, TonemapMode::Ingame);
        assert!(one_inf[0] >= 250);
    }

    #[test]
    fn test_downsample_box_linear_sanitizes() {
        let src = vec![
            [1.0, 1.0, 1.0, 1.0],
            [f32::NAN, 1.0, 1.0, 0.0],
            [1.0, f32::INFINITY, 1.0, 1.0],
            [-2.0, 1.0, 1.0, 0.0],
        ];
        let out = downsample_box_linear(&src, 1, 1, 2);
        assert!(out[0][0].is_finite() && out[0][1].is_finite() && out[0][2].is_finite());
        assert!((out[0][0] - 0.5).abs() < 1e-5);
        assert!((out[0][2] - 1.0).abs() < 1e-5);
        assert!((out[0][3] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_strict_parsers_and_defaults() {
        assert_eq!(default_shadow_cmp(), "le");
        assert_eq!(default_tonemap(), "ingame");
        assert_eq!(parse_tonemap_strict("InGame").unwrap(), TonemapMode::Ingame);
        assert_eq!(
            parse_tonemap_strict("ingame_legacy").unwrap(),
            TonemapMode::IngameLegacy
        );
        assert!(parse_tonemap_strict("bogus").is_err());
        assert_eq!(parse_shadow_cmp_strict("LE").unwrap(), ShadowCmp::Le);
        assert_eq!(parse_shadow_cmp_strict("ge").unwrap(), ShadowCmp::Ge);
        assert!(parse_shadow_cmp_strict("lt").is_err());
        assert_eq!(parse_shadow_mode_strict("LIT").unwrap(), ShadowMode::Lit);
        assert_eq!(parse_shadow_mode_strict("auto").unwrap(), ShadowMode::Auto);
        assert!(parse_shadow_mode_strict("bad").is_err());
        assert_eq!(
            parse_lighting_preset_strict("Dorm").unwrap(),
            LightingPreset::Dorm
        );
        assert_eq!(
            parse_lighting_preset_strict("night").unwrap(),
            LightingPreset::Night
        );
        assert!(parse_lighting_preset_strict("space").is_err());
        assert_eq!(parse_bloom_scale_str("auto").unwrap(), 1.0);
        assert_eq!(parse_bloom_scale_str("off").unwrap(), 0.0);
        assert!((parse_bloom_scale_str("0.75").unwrap() - 0.75).abs() < 1e-6);
        assert!(parse_bloom_scale_str("-1.0").is_err());
        assert_eq!(parse_ib_format_strict("U32").unwrap(), true);
        assert_eq!(parse_ib_format_strict("DXGI_FORMAT_R16_UINT").unwrap(), false);
        assert!(parse_ib_format_strict("u64").is_err());
        assert_eq!(parse_cull_strict("Front").unwrap(), D3D11_CULL_FRONT);
        assert!(parse_cull_strict("side").is_err());
        assert_eq!(parse_blend_strict("Alpha").unwrap(), BlendMode::Alpha);
        assert!(parse_blend_strict("multiply").is_err());
        assert_eq!(parse_bool_strict("TRUE", "--x").unwrap(), true);
        assert_eq!(parse_bool_strict("off", "--x").unwrap(), false);
        assert!(parse_bool_strict("tru", "--x").is_err());
        assert!(validate_jitter_sign(f32::NAN).is_err());
        assert!(validate_jitter_sign(0.0).is_err());
        assert_eq!(validate_jitter_sign(-1.0).unwrap(), -1.0);
    }

    #[test]
    fn test_patch_cb0_camera_unity_native_and_bounds() {
        // Identity ObjectToWorld in cb1
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let cb0_bytes = write_f32_vec(&vec![0.0f32; 80 * 4]);

        let cam = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 25.0,
            pitch_deg: 90.0, // Gimbal-lock boundary test!
            distance: 1.5,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: Some(10.0),
        };
        let patched = patch_cb0_camera(&cb0_bytes, &cb1_bytes, &cam, 900, 1440).unwrap();
        let f = read_f32_vec(&patched);
        // Unity-native RT Y-flip
        assert!(f[49 * 4 + 1] < 0.0, "cb0[49].y must be negative (-fy)");
        assert_eq!(f[9 * 4], -1.0, "cb0[9].x (_ProjectionParams.x) must be -1.0");
        assert_eq!(f[10 * 4], 900.0);
        assert_eq!(f[10 * 4 + 1], 1440.0);
        // Orthonormal basis even at pitch=90 deg
        let r = [f[56 * 4], f[56 * 4 + 1], f[56 * 4 + 2]];
        let u = [f[57 * 4], f[57 * 4 + 1], f[57 * 4 + 2]];
        assert!((dot3(r, r) - 1.0).abs() < 1e-4);
        assert!((dot3(u, u) - 1.0).abs() < 1e-4);
        assert!(dot3(r, u).abs() < 1e-4);
        // Bounds errors cleanly returned (no panic)
        assert!(patch_cb0_camera(&cb0_bytes, &[], &cam, 900, 1440).is_err());
        assert!(patch_cb0_camera(&[0u8; 64], &cb1_bytes, &cam, 900, 1440).is_err());
    }

    #[test]
    fn test_patch_cb0_lighting_reflection_driven() {
        let mut cb0 = vec![0.0f32; 2865 * 4];
        cb0[2699 * 4 + 1] = 0.5;
        cb0[2699 * 4 + 2] = -0.866;
        cb0[2704 * 4] = 4.0; // Face-HairShadow light count sentinel
        cb0[2771 * 4 + 3] = 1.0; // char_grade.saturation
        cb0[2772 * 4] = 0.98; // char_grade.contrast
        cb0[2772 * 4 + 1] = 1.0; // char_grade.brightness
        let bytes = write_f32_vec(&cb0);

        let light = LightingSpec {
            sun_pitch_deg: Some(45.0),
            char_light_color: Some([1.0, 0.9, 0.8]),
            ambient_tint: Some([0.9, 0.95, 1.0]),
            ambient_fill: Some(0.548),
            head_forward: Some([0.0, 0.0, -1.0]),
            head_right: Some([1.0, 0.0, 0.0]),
            ..Default::default()
        };

        // Sheer (+15 shift, base=2769, uses_head_basis=false)
        let sheer_refl = PsReflection {
            light_base: Some(2769),
            pitch_clamp_reg: Some((2773, 0)),
            has_body_sheen_slots: true,
            uses_head_basis: false,
            sun_dir_reg: Some(2699),
            sun_color_reg: Some(2700),
            ..Default::default()
        };
        let patched = read_f32_vec(&patch_cb0_lighting(
            &bytes,
            &[],
            None,
            &light,
            None,
            &sheer_refl,
        ));
        assert_eq!(patched[2769 * 4 + 2], 1.0, "daylight gate must be enabled");
        assert_eq!(patched[2770 * 4], 1.0);
        assert_eq!(patched[2776 * 4 + 2], 0.548);
        // ambient_tint must NOT overwrite char_grade [1.0, 0.98, 1.0] at (base+2).w..(base+3).xy!
        assert_eq!(patched[2771 * 4 + 3], 1.0);
        assert_eq!(patched[2772 * 4], 0.98);
        assert_eq!(patched[2772 * 4 + 1], 1.0);
        // Instead ambient_tint writes pure RGB character tint at (base+82..84) = 2851..2853!
        assert_eq!(patched[2851 * 4], 1.0);
        assert_eq!(patched[2853 * 4], 1.0);
        assert_eq!(patched[2852 * 4], 0.9);
        assert_eq!(patched[2852 * 4 + 1], 0.95);
        assert_eq!(patched[2852 * 4 + 2], 1.0);
        assert_eq!(patched[2755 * 4], 0.0, "must not touch cb0[2755]");
        assert_eq!(patched[2704 * 4], 4.0, "must not corrupt cb0[2704].x when uses_head_basis=false");

        // Preset + follow_camera test on Body (base=2754)
        let body_refl = PsReflection {
            light_base: Some(2754),
            pitch_clamp_reg: Some((2758, 0)),
            has_body_sheen_slots: true,
            uses_head_basis: false,
            sun_dir_reg: Some(2699),
            sun_color_reg: Some(2700),
            ..Default::default()
        };
        let cam_back = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 180.0,
            pitch_deg: 0.0,
            distance: 1.5,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
        };
        let preset_light = LightingSpec {
            preset: Some("night".to_string()),
            follow_camera: Some(true),
            ..Default::default()
        };
        let p_night = read_f32_vec(&patch_cb0_lighting(
            &bytes,
            &[],
            Some(&cam_back),
            &preset_light,
            Some(LightingPreset::Night),
            &body_refl,
        ));
        assert_eq!(p_night[2756 * 4 + 1], 0.0, "night preset must select night toon ramp row (0.0)");
        assert_eq!(p_night[2761 * 4 + 2], 0.548);
        assert!(p_night[2699 * 4 + 2] < -0.5, "follow_camera at yaw=180 must rotate sun to -Z back side");
    }

    #[test]
    fn test_gpu_ingame_post_pipeline() {
        let mut dx = Dx11Renderer::new().expect("D3D11 hardware device");
        let params = build_preset_post_params(LightingPreset::Day, 1.0, 1.0, false);
        let hdr = vec![
            [0.04, 0.14, 0.28, 0.0], // clear_color background (cov=0)
            [0.50, 0.38, 0.32, 1.0], // warm skin midtone (cov=1)
            [1.60, 1.55, 1.50, 1.0], // bright specular highlight > bloom threshold (cov=1)
            [0.02, 0.02, 0.03, 1.0], // dark ink outline (cov=1)
        ];
        let rgba = dx
            .run_ingame_post(&hdr, 2, 2, &params)
            .expect("GPU LutBuilder + Bloom + UberPost");
        assert_eq!(rgba.len(), 16);
        // Highlight pixel (idx 2) must be bright, outline pixel (idx 3) must be dark crisp ink
        assert!(rgba[8] > 210 && rgba[9] > 210 && rgba[10] > 200, "highlight RGB: {:?}", &rgba[8..12]);
        assert!(rgba[12] < 70 && rgba[13] < 70 && rgba[14] < 80, "outline RGB: {:?}", &rgba[12..16]);
    }

    #[test]
    fn test_txt_header_streaming_parsers() {
        let vb_sample = "\
stride: 36
first vertex: 34
vertex count: 100
topology: trianglelist
element[0]:
  SemanticName: POSITION
  SemanticIndex: 0
  Format: R32G32B32_FLOAT
  InputSlot: 0
  AlignedByteOffset: 0
  InputSlotClass: per-vertex
  InstanceDataStepRate: 0
element[1]:
  SemanticName: TEXCOORD
  SemanticIndex: 2
  Format: R32G32_FLOAT
  InputSlot: 1
  AlignedByteOffset: 20
  InputSlotClass: per-vertex
  InstanceDataStepRate: 0

vertex-data:
vb0[0]+000 POSITION: 0, 0, 0
";
        let vh = parse_vb_txt_header_from_reader(Cursor::new(vb_sample));
        assert_eq!(vh.stride, Some(36));
        assert_eq!(vh.first_vertex, 34);
        assert_eq!(vh.elements.len(), 2);
        assert_eq!(vh.elements[1].semantic_index, 2);
        assert_eq!(vh.elements[1].aligned_byte_offset, 20);

        let ib_sample = "\
byte offset: 12
first index: 96
index count: 510
topology: trianglelist
format: DXGI_FORMAT_R32_UINT

0 1 2
";
        let ih = parse_ib_txt_header_from_reader(Cursor::new(ib_sample));
        assert_eq!(ih.byte_offset, 12);
        assert_eq!(ih.first_index, 96);
        assert_eq!(ih.index_count, 510);
        assert!(ih.is_u32);
    }
}
