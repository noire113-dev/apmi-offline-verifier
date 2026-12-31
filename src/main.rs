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
const D3D11_MIP_LOD_BIAS_MIN: f32 = -16.0;
const D3D11_MIP_LOD_BIAS_MAX: f32 = 15.99;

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
        "lit" | "off" => Ok(ShadowMode::Lit),
        "dump" => Ok(ShadowMode::Dump),
        "auto" => Ok(ShadowMode::Auto),
        other => bail!(
            "Unknown shadow_mode '{}'. Expected: lit | off | dump | auto",
            other
        ),
    }
}

fn parse_depth_func_strict(s: &str) -> Result<targets::DepthFunc> {
    targets::DepthFunc::from_str_opt(s).ok_or_else(|| {
        anyhow!(
            "Unknown depth_func '{}'. Expected: greater_equal | greater | equal | always | less_equal | less",
            s
        )
    })
}

fn deserialize_null_tolerant_map<'de, D, K, V>(
    deserializer: D,
) -> std::result::Result<HashMap<K, V>, D::Error>
where
    D: Deserializer<'de>,
    K: Eq + std::hash::Hash + Deserialize<'de>,
    V: Deserialize<'de>,
{
    let opt: Option<HashMap<K, Option<V>>> = Option::deserialize(deserializer)?;
    Ok(opt
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(k, v)| v.map(|val| (k, val)))
        .collect())
}

fn srgb_u8_to_linear(u: u8) -> f32 {
    let x = (u as f32) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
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
    Additive,
}

fn parse_blend_strict(s: &str) -> Result<BlendMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "opaque" => Ok(BlendMode::None),
        "alpha" => Ok(BlendMode::Alpha),
        "premul" | "premultiplied" => Ok(BlendMode::Premul),
        "additive" | "add" => Ok(BlendMode::Additive),
        other => bail!(
            "Unknown blend mode '{}'. Expected: none | alpha | premul | additive",
            other
        ),
    }
}

fn lit_shadow_cube_rgba(shadow_cmp: ShadowCmp) -> [u8; 4] {
    match shadow_cmp {
        ShadowCmp::Le => [255, 255, 255, 255],
        ShadowCmp::Ge => [0, 0, 0, 255],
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
    mip_bias: Option<f32>,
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
    pub(crate) permute_draws: bool,
    pub(crate) lighting_sweep: bool,
    dump_schema: bool,
    strict_schema: bool,
    batch: bool,
    cpu_resolve: bool,
    compact_png: bool,
    profile: bool,
    show_help: bool,
    scenes: Vec<String>,
}

fn help_text() -> &'static str {
    "Usage: apmi-offline-verifier [OPTIONS] <scene.json> [scene2.json ...]\n\
     Options:\n\
       --scene, --config <path>         (explicit alias for a scene JSON path)\n\
       --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>\n\
       --batch                          Independent jobs with fixed inputs (up-front pre-flight check)\n\
       --cpu-resolve                    Use the original CPU resolve for comparison\n\
       --compact-png                    Use the original balanced lossless PNG encoding\n\
       --profile                        Print stage timings to stderr\n\
       --bloom <auto|off|FLOAT>         (default: auto = 1.0x)\n\
       --mip-bias <FLOAT>               (explicit MipLODBias override for wrap & clamp samplers)\n\
       --permute-draws                  (also render reversed opaque draw-order <stem>_perm_rev.png + pixel diff)\n\
       --lighting-sweep                 (also render day, night, and indoor variants <stem>_light_{day,night,indoor}.png)\n\
       --dump-schema                    (print full scene.json JSON Schema and exit 0)\n\
       --strict-schema                  (treat unknown JSON fields as fatal errors instead of warnings)\n\
       --shader-dir <path>              (default: <exe_dir>\\shaders)\n\
       --shader-cache-dir <path>        (optional fallback ShaderCache for *_regex.bin)\n\
       --dlss-dir <path>                (default: <exe_dir> or APMI_DLSS_DIR)\n\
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
}

fn parse_cli_args(args: &[String]) -> Result<CliOverrides> {
    let mut ov = CliOverrides::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--batch" => ov.batch = true,
            "--cpu-resolve" => ov.cpu_resolve = true,
            "--compact-png" => ov.compact_png = true,
            "--profile" => ov.profile = true,
            "--permute-draws" => ov.permute_draws = true,
            "--lighting-sweep" => ov.lighting_sweep = true,
            "--dump-schema" => ov.dump_schema = true,
            "--strict-schema" => ov.strict_schema = true,
            "--scene" | "--config" => {
                let flag = args[i].as_str();
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("{} requires a scene JSON path", flag))?;
                ov.scenes.push(v.clone());
            }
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
            "--mip-bias" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow!("--mip-bias requires a finite float"))?;
                let b = v.parse::<f32>().context("parse --mip-bias")?;
                if !b.is_finite() || !(D3D11_MIP_LOD_BIAS_MIN..=D3D11_MIP_LOD_BIAS_MAX).contains(&b)
                {
                    bail!(
                        "--mip-bias must be finite in [{}, {}] (D3D11 MipLODBias range, got {})",
                        D3D11_MIP_LOD_BIAS_MIN,
                        D3D11_MIP_LOD_BIAS_MAX,
                        b
                    );
                }
                ov.mip_bias = Some(b);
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
                    other => bail!(
                        "Unknown --native-mode '{}' (expected rigid|solver|recorded)",
                        other
                    ),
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
                let v = args.get(i).ok_or_else(|| {
                    anyhow!("--pose requires a pose id or alias (e.g. pose_05 or 5)")
                })?;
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
                ov.show_help = true;
                return Ok(ov);
            }
            other if other.starts_with('-') => bail!("Unknown flag: {}", other),
            path => ov.scenes.push(path.to_string()),
        }
        i += 1;
    }
    if ov.scenes.is_empty() && !ov.list_poses && !ov.dump_schema {
        bail!("Usage: apmi-offline-verifier [--aa <mode>] <scene.json> [scene2.json ...]");
    }
    Ok(ov)
}

fn parse_cli() -> Result<CliOverrides> {
    let args: Vec<String> = std::env::args().collect();
    let ov = parse_cli_args(&args)?;
    if ov.show_help {
        println!("{}", help_text());
        std::process::exit(0);
    }
    Ok(ov)
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CameraSpec {
    /// Target point in character local space (e.g. [0.0, 1.0, 0.0])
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
    /// Optional orthographic full vertical span in meters (`Some(h > 0)` switches projection to true orthographic)
    #[serde(default)]
    ortho_height: Option<f32>,
    /// Scene depth convention derived from `resolve_scene_depth_func` (`Some(true)` = Reverse-Z,
    /// `Some(false)` = Forward-Z, `None` defaults to Reverse-Z for backwards compatibility).
    #[serde(skip)]
    pub(crate) reverse_z: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub(crate) struct LightingSpec {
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
    pub(crate) head_forward: Option<[f32; 3]>,
    /// World-space head right unit vector for Face SDF shadow (cb0[2704].xyz, gated on uses_head_basis)
    #[serde(default)]
    pub(crate) head_right: Option<[f32; 3]>,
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
    vb2_path: Option<String>,
    #[serde(default)]
    vb2_stride: Option<u32>,
    #[serde(default)]
    vb3_path: Option<String>,
    #[serde(default)]
    vb3_stride: Option<u32>,
    #[serde(default)]
    ib_path: Option<String>,
    #[serde(default)]
    ib_format: Option<String>, // "u16" | "u32"
    #[serde(default)]
    index_start: Option<u32>,
    #[serde(default)]
    index_count: Option<u32>,
    #[serde(default)]
    pub(crate) base_vertex: Option<i32>,
    #[serde(default, deserialize_with = "deserialize_null_tolerant_map")]
    tex_overrides: HashMap<u32, String>,
    #[serde(default)]
    cb2_patch_cs: Option<CbPatchSpec>,
    #[serde(default, deserialize_with = "deserialize_null_tolerant_map")]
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
    depth_func: Option<String>, // "greater_equal" | "greater" | "equal" | "always" | "less_equal" | "less"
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
    #[serde(default)]
    clear_color_srgb: Option<[u8; 3]>,
    #[serde(default)]
    transparent_bg: bool,
    #[serde(default = "default_tonemap")]
    tonemap: String, // "ingame" | "ingame_legacy" | "srgb" | "reinhard" | "aces"
    #[serde(default = "default_exposure")]
    exposure: f32,
    #[serde(default)]
    bloom: Option<BloomConfig>, // "auto" | "off" | <float>
    #[serde(default = "default_shadow_mode")]
    shadow_mode: String, // "lit" | "off" | "dump" | "auto"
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
    pub(crate) lighting: Option<LightingSpec>,
    #[serde(default)]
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
    if let Some(env_dir) = std::env::var_os("APMI_DLSS_DIR").filter(|s| !s.is_empty()) {
        return PathBuf::from(env_dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join("nvngx_dlss.dll").is_file() {
                return dir.to_path_buf();
            }
            if let Some(root) = dir.parent().and_then(|p| p.parent()) {
                if root.join("nvngx_dlss.dll").is_file() {
                    return root.to_path_buf();
                }
            }
            if Path::new("nvngx_dlss.dll").is_file() {
                return PathBuf::from(".");
            }
            return dir.to_path_buf();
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
    byte_offset: u32,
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
    vb0_byte_offset: u32,
    first_vertex: i32,
    vb1: Option<PathBuf>,
    vb1_stride: u32,
    vb1_byte_offset: u32,
    vb2: Option<PathBuf>,
    vb2_stride: u32,
    vb2_byte_offset: u32,
    vb3: Option<PathBuf>,
    vb3_stride: u32,
    vb3_byte_offset: u32,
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
        } else if let Some(v) = trimmed.strip_prefix("byte offset:") {
            if let Ok(bo) = v.trim().parse::<u32>() {
                hdr.byte_offset = bo;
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

fn infer_slot_stride_from_elements(elements: &[ParsedInputElement], slot: u32) -> u32 {
    elements
        .iter()
        .filter(|e| e.input_slot == slot)
        .filter_map(|e| {
            Dx11Renderer::dxgi_format_byte_size(e.format)
                .map(|sz| e.aligned_byte_offset.saturating_add(sz))
        })
        .max()
        .unwrap_or(0)
}

fn discover_draw(dump_dir: &Path, draw_id: &str) -> Result<DiscoveredDraw> {
    let prefix = format!("{}-", draw_id);
    let mut vs_hash = String::new();
    let mut ps_hash = String::new();
    let mut vb0 = None;
    let mut vb0_txt = None;
    let mut vb1 = None;
    let mut vb1_txt = None;
    let mut vb2 = None;
    let mut vb2_txt = None;
    let mut vb3 = None;
    let mut vb3_txt = None;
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
        } else if rest.starts_with("vb2=") && ext == "buf" {
            vb2 = Some(path);
        } else if rest.starts_with("vb2=") && ext == "txt" {
            vb2_txt = Some(path);
        } else if rest.starts_with("vb3=") && ext == "buf" {
            vb3 = Some(path);
        } else if rest.starts_with("vb3=") && ext == "txt" {
            vb3_txt = Some(path);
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
    let vb2_hdr = vb2_txt.as_deref().map(parse_vb_txt_header).unwrap_or_default();
    let vb3_hdr = vb3_txt.as_deref().map(parse_vb_txt_header).unwrap_or_default();
    let ib_hdr = ib_txt.as_deref().map(parse_ib_txt_header).unwrap_or_default();

    let input_elements = if !vb1_hdr.elements.is_empty() {
        vb1_hdr.elements
    } else if !vb0_hdr.elements.is_empty() {
        vb0_hdr.elements
    } else if !vb2_hdr.elements.is_empty() {
        vb2_hdr.elements
    } else {
        vb3_hdr.elements
    };

    let vb0_stride = vb0_hdr.stride.filter(|&s| s > 0).unwrap_or(40);
    let vb1_stride = vb1_hdr.stride.filter(|&s| s > 0).unwrap_or(16);
    let vb2_stride = vb2_hdr
        .stride
        .filter(|&s| s > 0)
        .unwrap_or_else(|| infer_slot_stride_from_elements(&input_elements, 2));
    let vb3_stride = vb3_hdr
        .stride
        .filter(|&s| s > 0)
        .unwrap_or_else(|| infer_slot_stride_from_elements(&input_elements, 3));
    let first_vertex = [
        vb0_hdr.first_vertex,
        vb1_hdr.first_vertex,
        vb2_hdr.first_vertex,
        vb3_hdr.first_vertex,
    ]
    .into_iter()
    .find(|&fv| fv != 0)
    .unwrap_or(0);

    Ok(DiscoveredDraw {
        vs_hash,
        ps_hash,
        vb0,
        vb0_stride,
        vb0_byte_offset: vb0_hdr.byte_offset,
        first_vertex,
        vb1,
        vb1_stride,
        vb1_byte_offset: vb1_hdr.byte_offset,
        vb2,
        vb2_stride,
        vb2_byte_offset: vb2_hdr.byte_offset,
        vb3,
        vb3_stride,
        vb3_byte_offset: vb3_hdr.byte_offset,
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

fn mul_col_major_4x4(p: [[f32; 4]; 4], v: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                p[0][r] * v[c][0] + p[1][r] * v[c][1] + p[2][r] * v[c][2] + p[3][r] * v[c][3];
        }
    }
    out
}

/// Patch Unity DX11 camera matrices & params in `cb0`:
/// - `cb0[5]`  (`_WorldSpaceCameraPos`)
/// - `cb0[9]`  (`_ProjectionParams`: `[-1.0, near, far, 1/far]`)
/// - `cb0[10]` (`_ScreenParams`: `[w, h, 1+1/w, 1+1/h]`)
/// - `cb0[48..51]` (`UNITY_MATRIX_P`, Unity-native `cb0[49].y < 0` Reverse-Z or Forward-Z perspective/ortho!)
/// - `cb0[52..55]` (`UNITY_MATRIX_V`)
/// - `cb0[56..59]` (`UNITY_MATRIX_I_V` / `unity_CameraToWorld`)
/// - `cb0[73..76]` (`PrevViewProj = P * V`)
/// - `cb0[2849..2852]` (`NonJitteredViewProj = P * V`, when buffer is large enough)
pub(crate) fn patch_cb0_camera(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: &CameraSpec,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    patch_cb0_camera_with_depth(
        cb0_bytes,
        cb1_bytes,
        cam,
        width,
        height,
        cam.reverse_z.unwrap_or(true),
    )
}

pub(crate) fn patch_cb0_camera_with_depth(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: &CameraSpec,
    width: u32,
    height: u32,
    reverse_z: bool,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!(
            "patch_cb0_camera: render dimensions must be > 0 ({}x{})",
            width,
            height
        );
    }
    if !cam.distance.is_finite() || cam.distance <= 1e-4 {
        bail!(
            "patch_cb0_camera: camera.distance must be finite and > 1e-4 (got {})",
            cam.distance
        );
    }
    if let Some(oh) = cam.ortho_height {
        if !oh.is_finite() || oh < 0.0 {
            bail!(
                "patch_cb0_camera: camera.ortho_height must be finite and >= 0 (got {})",
                oh
            );
        }
    }
    let ortho_h = cam.ortho_height.filter(|&h| h > 0.0);
    if ortho_h.is_none() && (!cam.fov_deg.is_finite() || cam.fov_deg <= 1.0 || cam.fov_deg >= 179.0)
    {
        bail!(
            "patch_cb0_camera: camera.fov_deg must be in (1, 179) (got {})",
            cam.fov_deg
        );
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
    let near = 0.05f32;
    let orig_far = cb0[9 * 4 + 2];
    let default_far = if orig_far.is_finite() && orig_far > near + 1.0 {
        orig_far
    } else {
        10000.0
    };

    let (far, p_cols) = if let Some(oh) = ortho_h {
        let sx = 2.0 / (oh * aspect);
        let sy = 2.0 / oh;
        let ortho_far = (cam.distance * 10.0).clamp(50.0, 500.0).min(default_far);
        let inv_range = 1.0 / (ortho_far - near);
        if reverse_z {
            // True Unity-native RT Y-flipped Reverse-Z orthographic projection:
            //   clip.z = (vz + ortho_far) / (ortho_far - near)   (1 at -near, 0 at -ortho_far)
            (
                ortho_far,
                [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, -sy, 0.0, 0.0],
                    [0.0, 0.0, inv_range, 0.0],
                    [0.0, 0.0, ortho_far * inv_range, 1.0],
                ],
            )
        } else {
            // Standard D3D [0,1] Forward-Z orthographic projection (Unity RT Y-flipped):
            //   clip.z = (-vz - near) / (ortho_far - near)       (0 at -near, 1 at -ortho_far)
            (
                ortho_far,
                [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, -sy, 0.0, 0.0],
                    [0.0, 0.0, -inv_range, 0.0],
                    [0.0, 0.0, -near * inv_range, 1.0],
                ],
            )
        }
    } else {
        let fy = 1.0 / (0.5 * cam.fov_deg.to_radians()).tan();
        let fx = fy / aspect;
        if reverse_z {
            // UNITY_MATRIX_P (Unity-native RT Y-flip: cb0[49].y = -fy, Infinite Reverse-Z)
            (
                default_far,
                [
                    [fx, 0.0, 0.0, 0.0],
                    [0.0, -fy, 0.0, 0.0],
                    [0.0, 0.0, 0.0, -1.0],
                    [0.0, 0.0, near, 0.0],
                ],
            )
        } else {
            // Standard D3D [0,1] Forward-Z perspective projection (Unity RT Y-flip: cb0[49].y = -fy):
            //   clip.z = (far / (far - near)) * (-vz) - (far * near) / (far - near), clip.w = -vz
            //   vz = -near => clip.z/clip.w = 0.0; vz = -far => clip.z/clip.w = 1.0
            let q = default_far / (default_far - near);
            (
                default_far,
                [
                    [fx, 0.0, 0.0, 0.0],
                    [0.0, -fy, 0.0, 0.0],
                    [0.0, 0.0, -q, -1.0],
                    [0.0, 0.0, -q * near, 0.0],
                ],
            )
        }
    };

    // _WorldSpaceCameraPos, _ProjectionParams (Unity RT Y-flip = -1.0), _ScreenParams
    set4(&mut cb0, 5, [cam_w[0], cam_w[1], cam_w[2], 0.0]);
    set4(&mut cb0, 9, [-1.0, near, far, 1.0 / far]);
    set4(&mut cb0, 10, [w_f, h_f, 1.0 + 1.0 / w_f, 1.0 + 1.0 / h_f]);

    // UNITY_MATRIX_P
    set4(&mut cb0, 48, p_cols[0]);
    set4(&mut cb0, 49, p_cols[1]);
    set4(&mut cb0, 50, p_cols[2]);
    set4(&mut cb0, 51, p_cols[3]);

    // UNITY_MATRIX_V
    let tx = -dot3(right, cam_w);
    let ty = -dot3(up, cam_w);
    let tz = -dot3(vz_axis, cam_w);
    let v_cols = [
        [right[0], up[0], vz_axis[0], 0.0],
        [right[1], up[1], vz_axis[1], 0.0],
        [right[2], up[2], vz_axis[2], 0.0],
        [tx, ty, tz, 1.0],
    ];
    set4(&mut cb0, 52, v_cols[0]);
    set4(&mut cb0, 53, v_cols[1]);
    set4(&mut cb0, 54, v_cols[2]);
    set4(&mut cb0, 55, v_cols[3]);

    // UNITY_MATRIX_I_V (unity_CameraToWorld, orthonormal inverse of V)
    set4(&mut cb0, 56, [right[0], right[1], right[2], 0.0]);
    set4(&mut cb0, 57, [up[0], up[1], up[2], 0.0]);
    set4(&mut cb0, 58, [vz_axis[0], vz_axis[1], vz_axis[2], 0.0]);
    set4(&mut cb0, 59, [cam_w[0], cam_w[1], cam_w[2], 1.0]);

    let vp_cols = mul_col_major_4x4(p_cols, v_cols);
    // PrevViewProj (cb0[73..76] = P * V, column-major)
    if cb0.len() >= 77 * 4 {
        set4(&mut cb0, 73, vp_cols[0]);
        set4(&mut cb0, 74, vp_cols[1]);
        set4(&mut cb0, 75, vp_cols[2]);
        set4(&mut cb0, 76, vp_cols[3]);
    }
    // Non-jittered ViewProj (cb0[2849..2852] = P * V, column-major) when buffer is large enough
    if cb0.len() >= 2853 * 4 {
        set4(&mut cb0, 2849, vp_cols[0]);
        set4(&mut cb0, 2850, vp_cols[1]);
        set4(&mut cb0, 2851, vp_cols[2]);
        set4(&mut cb0, 2852, vp_cols[3]);
    }

    Ok(write_f32_vec(&cb0))
}

/// Camera-patch helper for `ps-cb0`: skips short helper CBs (`< 240` floats / 960 B) and
/// non-camera CBs (failing `cb0_has_camera_layout`) with a stderr warning instead of corrupting
/// material buffers or misclassifying them as camera CBs, and protects Sheer PS
/// (`light_base == Some(2769)`) custom rim/tint registers at `cb0[2849..2852]`.
pub(crate) fn patch_ps_cb0_camera(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: &CameraSpec,
    width: u32,
    height: u32,
    draw_id: &str,
    light_base: Option<usize>,
) -> Result<Vec<u8>> {
    patch_ps_cb0_camera_with_depth(
        cb0_bytes,
        cb1_bytes,
        cam,
        width,
        height,
        draw_id,
        light_base,
        cam.reverse_z.unwrap_or(true),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_ps_cb0_camera_with_depth(
    cb0_bytes: &[u8],
    cb1_bytes: &[u8],
    cam: &CameraSpec,
    width: u32,
    height: u32,
    draw_id: &str,
    light_base: Option<usize>,
    reverse_z: bool,
) -> Result<Vec<u8>> {
    if cb0_bytes.len() / 4 < 60 * 4 {
        eprintln!(
            "[camera] WARNING: draw {} ps-cb0 has only {} floats ({} B, < 240 floats); skipping camera patch",
            draw_id,
            cb0_bytes.len() / 4,
            cb0_bytes.len()
        );
        return Ok(cb0_bytes.to_vec());
    }
    if !cb0_has_camera_layout(cb0_bytes) {
        eprintln!(
            "[camera] WARNING: draw {} ps-cb0 ({} B) does not have UnityPerCamera layout; skipping camera patch",
            draw_id,
            cb0_bytes.len()
        );
        return Ok(cb0_bytes.to_vec());
    }
    let mut out = patch_cb0_camera_with_depth(cb0_bytes, cb1_bytes, cam, width, height, reverse_z)
        .with_context(|| format!("draw {} ps-cb0 camera patch", draw_id))?;
    // Sheer PS shaders place custom key/rim/tint (`base+80..=83`) at cb0[2849..=2852].
    if light_base == Some(2769) && cb0_bytes.len() >= 2853 * 16 && out.len() >= 2853 * 16 {
        out[2849 * 16..2853 * 16].copy_from_slice(&cb0_bytes[2849 * 16..2853 * 16]);
    }
    Ok(out)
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
            let hf_nonzero = dot3(cur_hf, cur_hf) >= 1e-6;
            let hr_nonzero = dot3(cur_hr, cur_hr) >= 1e-6;

            // Construct a complete orthonormal (HeadForward, HeadRight) basis first so zero or
            // single-vector dumps never form parallel/degenerate vectors (`L04`), then rotate
            // BOTH vectors together by `cam_yaw` when `follow_camera: true` (`H-05`).
            let (mut base_hf, mut base_hr) = match (hf_nonzero, hr_nonzero) {
                (true, true) => {
                    let hf = norm3(cur_hf);
                    let d = dot3(cur_hr, hf);
                    let ortho = [
                        cur_hr[0] - hf[0] * d,
                        cur_hr[1] - hf[1] * d,
                        cur_hr[2] - hf[2] * d,
                    ];
                    let hr = if dot3(ortho, ortho) >= 1e-6 {
                        norm3(ortho)
                    } else {
                        let c = cross3(hf, char_up);
                        if dot3(c, c) >= 1e-6 {
                            norm3(c)
                        } else {
                            norm3(cross3(hf, char_right))
                        }
                    };
                    (hf, hr)
                }
                (true, false) => {
                    let hf = norm3(cur_hf);
                    let c = cross3(hf, char_up);
                    let hr = if dot3(c, c) >= 1e-6 {
                        norm3(c)
                    } else {
                        let neg_r = [-char_right[0], -char_right[1], -char_right[2]];
                        let d = dot3(neg_r, hf);
                        norm3([
                            neg_r[0] - hf[0] * d,
                            neg_r[1] - hf[1] * d,
                            neg_r[2] - hf[2] * d,
                        ])
                    };
                    (hf, hr)
                }
                (false, true) => {
                    let hr = norm3(cur_hr);
                    let c = cross3(char_up, hr);
                    let hf = if dot3(c, c) >= 1e-6 {
                        norm3(c)
                    } else {
                        let d = dot3(char_fwd, hr);
                        norm3([
                            char_fwd[0] - hr[0] * d,
                            char_fwd[1] - hr[1] * d,
                            char_fwd[2] - hr[2] * d,
                        ])
                    };
                    (hf, hr)
                }
                (false, false) => (char_fwd, [-char_right[0], -char_right[1], -char_right[2]]),
            };

            if let Some(cam_yaw) = follow_cam_yaw {
                let rot_world = |v: [f32; 3]| {
                    let ruf = [dot3(v, char_right), dot3(v, char_up), dot3(v, char_fwd)];
                    local_dir_to_world(
                        rotate_local_ruf_yaw(ruf, cam_yaw),
                        char_right,
                        char_up,
                        char_fwd,
                    )
                };
                if light.head_forward.is_none() {
                    base_hf = rot_world(base_hf);
                }
                if light.head_right.is_none() {
                    base_hr = rot_world(base_hr);
                }
            }

            cb0[2703 * 4] = base_hf[0];
            cb0[2703 * 4 + 1] = base_hf[1];
            cb0[2703 * 4 + 2] = base_hf[2];
            cb0[2704 * 4] = base_hr[0];
            cb0[2704 * 4 + 1] = base_hr[1];
            cb0[2704 * 4 + 2] = base_hr[2];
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

/// Returns `true` when `bytes` has a valid `UnityPerCamera` constant buffer layout
/// (`>= 960 B` / 60 vec4 registers and a finite perspective or orthographic projection matrix in
/// `cb0[48..=51]`), preventing `apply_cb0_jitter` from corrupting short or non-camera `ps-cb0`
/// buffers under `Ssaa2x`/`Ssaa4x`/`Taa`/`Dlss` (`M02`).
pub(crate) fn cb0_has_camera_layout(bytes: &[u8]) -> bool {
    if bytes.len() < 60 * 16 {
        return false;
    }
    let f_at = |reg: usize, comp: usize| -> f32 {
        let off = reg * 16 + comp * 4;
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };
    let p48x = f_at(48, 0);
    let p49y = f_at(49, 1);
    let p50w = f_at(50, 3);
    let p51w = f_at(51, 3);
    if !(p48x.is_finite() && p49y.is_finite() && p50w.is_finite() && p51w.is_finite()) {
        return false;
    }
    if p48x.abs() < 1e-5 || p49y.abs() < 1e-5 {
        return false;
    }
    let is_persp = (p50w.abs() - 1.0).abs() < 0.1 && p51w.abs() < 0.1;
    let is_ortho = p50w.abs() < 0.1 && (p51w - 1.0).abs() < 0.1;
    is_persp || is_ortho
}

/// Apply sub-pixel projection jitter `(jx_px, jy_px)` in D3D11 RT pixel space (`[-0.5, +0.5]`)
/// to `cb0[50].xy` (perspective) or `cb0[51].xy` (orthographic).
/// Never modifies buffers shorter than `UnityPerCamera` (`< 60 * 16 = 960 B`, `M02`).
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
    // Only two floats change. Guard on `cb0_has_camera_layout` so non-camera VS/PS CBs >= 960 B
    // are never modified. Preserve the old chunks_exact truncation on valid camera CBs.
    let mut bytes = base_cb0.to_vec();
    if (jx_px != 0.0 || jy_px != 0.0 || zero_base_jitter) && cb0_has_camera_layout(&bytes) {
        bytes.truncate(bytes.len() / 4 * 4);
        const AT_PERSP: usize = 50 * 16;
        const AT_ORTHO: usize = 51 * 16;
        let is_ortho = {
            let p50w = f32::from_le_bytes(bytes[AT_PERSP + 12..AT_PERSP + 16].try_into().unwrap());
            let p51w = f32::from_le_bytes(bytes[AT_ORTHO + 12..AT_ORTHO + 16].try_into().unwrap());
            p50w.abs() < 0.5 && p51w > 0.5
        };
        if is_ortho {
            for (offset, delta) in [
                (AT_ORTHO, 2.0 * jx_px / render_w as f32),
                (AT_ORTHO + 4, -2.0 * jy_px / render_h as f32),
            ] {
                let dst = &mut bytes[offset..offset + 4];
                let base = if zero_base_jitter {
                    0.0
                } else {
                    f32::from_le_bytes(dst[..].try_into().unwrap())
                };
                dst.copy_from_slice(&(base + delta).to_le_bytes());
            }
        } else {
            for (offset, delta) in [
                (AT_PERSP, -2.0 * jx_px / render_w as f32),
                (AT_PERSP + 4, 2.0 * jy_px / render_h as f32),
            ] {
                let dst = &mut bytes[offset..offset + 4];
                let base = if zero_base_jitter {
                    0.0
                } else {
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

struct PostDumpFiles {
    lb_cb_path: Option<(String, PathBuf)>,
    ub_cb_path: Option<(String, PathBuf)>,
    bp_cb_path: Option<(String, PathBuf)>,
    lb_curves: HashMap<u32, PathBuf>,
}

fn discover_post_files_in_dump(dump_dir: &Path) -> Option<PostDumpFiles> {
    let entries = fs::read_dir(dump_dir).ok()?;
    let mut lb_cb_path: Option<(String, PathBuf)> = None;
    let mut ub_cb_path: Option<(String, PathBuf)> = None;
    let mut bp_cb_path: Option<(String, PathBuf)> = None;
    let mut lb_curves: HashMap<u32, PathBuf> = HashMap::new();

    for entry in entries.flatten() {
        let name = entry.file_name();
        let fname = name.to_string_lossy();
        if ![
            "ps=7f19853fb5bc57e6",
            "ps=e421195205c41396",
            "ps=3561ff0f01d8a2e5",
            "ps=cff43f667436dbf6",
        ]
        .iter()
        .any(|tag| fname.contains(tag))
        {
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

    Some(PostDumpFiles {
        lb_cb_path,
        ub_cb_path,
        bp_cb_path,
        lb_curves,
    })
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
    let PostDumpFiles {
        lb_cb_path,
        ub_cb_path,
        bp_cb_path,
        lb_curves,
    } = discover_post_files_in_dump(dump_dir)?;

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
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
        bail!(
            "Explicit {} shader binary not found: {}",
            stage.to_ascii_uppercase(),
            pb.display()
        );
    }
    if hash.trim().is_empty() {
        bail!(
            "Missing discovered {} shader hash (check dump_dir / draw_id or pass explicit {}_bin)",
            stage.to_ascii_uppercase(),
            stage
        );
    }
    let std_name = format!("{}-{}.bin", hash, stage);
    let regex_name = format!("{}-{}_regex.bin", hash, stage);
    let neg_marker_name = format!("{}-{}_regex.dat", hash, stage);

    let mut searched_dirs: Vec<PathBuf> = vec![shader_dir.to_path_buf()];
    if let Some(extra) = extra_cache_dir {
        if extra != shader_dir {
            searched_dirs.push(extra.to_path_buf());
        }
    }

    let mut negative_markers: Vec<(PathBuf, u64)> = Vec::new();
    for dir in &searched_dirs {
        let p_std = dir.join(&std_name);
        if p_std.is_file() {
            return Ok(p_std);
        }
        let p_reg = dir.join(&regex_name);
        if p_reg.is_file() {
            return Ok(p_reg);
        }
        let p_dat = dir.join(&neg_marker_name);
        if let Ok(meta) = fs::metadata(&p_dat) {
            if meta.is_file() && meta.len() == 24 {
                negative_markers.push((p_dat, meta.len()));
            }
        }
    }

    let dirs_list = searched_dirs
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut msg = format!(
        "Shader binary not found for {}-{}: looked for '{}' and '{}' in [{}]",
        hash, stage, std_name, regex_name, dirs_list
    );
    if !negative_markers.is_empty() {
        let markers = negative_markers
            .iter()
            .map(|(p, sz)| format!("{} ({} B)", p.display(), sz))
            .collect::<Vec<_>>()
            .join(", ");
        msg.push_str(&format!(
            "; found 24-byte 3DMigoto ShaderRegex negative cache marker(s): {} (ShaderRegex did not match this shader, so no compiled *_regex.bin exists in ShaderCache — extract the vanilla {}-{}.bin from the game or pass --shader-dir)",
            markers, hash, stage
        ));
    }
    bail!("{msg}")
}

fn resolve_effective_shadow_mode(
    mode: ShadowMode,
    scene: &SceneSpec,
    preset: Option<LightingPreset>,
    lighting_sweep: bool,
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
            let preset_active = matches!(preset, Some(p) if p != LightingPreset::Dump);
            let light_rot = preset_active
                || lighting_sweep
                || scene.lighting.as_ref().is_some_and(|l| {
                    l.follow_camera.unwrap_or(false)
                        || l.sun_yaw_offset_deg.is_some()
                        || l.sun_pitch_deg.is_some()
                });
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
    transparent_bg: bool,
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
            let mut rgb_out = [0u8; 3];
            for (c, dst) in hdr[start..start + w]
                .iter()
                .zip(out.as_chunks_mut::<4>().0.iter_mut())
            {
                if transparent_bg {
                    let cov = if c[3].is_finite() {
                        c[3].clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if cov <= 1e-5 {
                        *dst = [0, 0, 0, 0];
                        continue;
                    }
                    let inv_a = 1.0 / cov;
                    let straight = [
                        sanitize_hdr(c[0]) * inv_a,
                        sanitize_hdr(c[1]) * inv_a,
                        sanitize_hdr(c[2]) * inv_a,
                    ];
                    if straight != last {
                        let [r, g, b] = straight.map(|v| sanitize_hdr(v * exposure));
                        rgb_out = tonemap_rgb(r, g, b, mode);
                        last = straight;
                    }
                    let a = (cov * 255.0 + 0.5) as u8;
                    *dst = [rgb_out[0], rgb_out[1], rgb_out[2], a];
                } else {
                    let rgb = [c[0], c[1], c[2]];
                    if rgb != last {
                        let [r, g, b] = rgb.map(|v| sanitize_hdr(v * exposure));
                        rgb_out = tonemap_rgb(r, g, b, mode);
                        last = rgb;
                    }
                    *dst = [rgb_out[0], rgb_out[1], rgb_out[2], 255];
                }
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

pub(crate) fn apply_head_basis_to_cb0(
    cb0_bytes: &mut Vec<u8>,
    head_fwd: [f32; 3],
    head_right: [f32; 3],
) {
    let mut cb0 = read_f32_vec(cb0_bytes);
    if cb0.len() >= 2705 * 4 {
        let nf = norm3(head_fwd);
        let raw_r = norm3(head_right);
        let d = dot3(raw_r, nf);
        let ortho = [
            raw_r[0] - nf[0] * d,
            raw_r[1] - nf[1] * d,
            raw_r[2] - nf[2] * d,
        ];
        let nr = if dot3(ortho, ortho) > 1e-8 {
            norm3(ortho)
        } else {
            raw_r
        };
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
    pub(crate) draw_id: String,
    vs: ID3D11VertexShader,
    vs_code: Vec<u8>,
    ps: ID3D11PixelShader,
    pub(crate) il: ID3D11InputLayout,
    rs: ID3D11RasterizerState,
    blend_state: Option<ID3D11BlendState>,
    dss_override: Option<ID3D11DepthStencilState>,
    stencil_ref: u32,
    is_opaque: bool,
    is_blended: bool,
    disc_input_elements: Vec<ParsedInputElement>,
    disc_vb0_stride: u32,
    disc_vb1_stride: u32,
    pub(crate) vb0: ID3D11Buffer,
    pub(crate) vb0_stride: u32,
    pub(crate) vb0_byte_offset: u32,
    pub(crate) vb0_is_shared_dump: bool,
    vb1: ID3D11Buffer,
    vb1_stride: u32,
    vb1_byte_offset: u32,
    vb2: Option<ID3D11Buffer>,
    vb2_stride: u32,
    vb2_byte_offset: u32,
    vb3: Option<ID3D11Buffer>,
    vb3_stride: u32,
    vb3_byte_offset: u32,
    layout_needs_slot3: bool,
    ib: ID3D11Buffer,
    ib_fmt: DXGI_FORMAT,
    ib_byte_offset: u32,
    idx_start: u32,
    idx_count: u32,
    pub(crate) base_vertex: i32,
    pub(crate) vs_cb0_raw: Option<Vec<u8>>,
    pub(crate) ps_cb0_raw: Option<Vec<u8>>,
    pub(crate) ps_cb0_lit: Option<Vec<u8>>,
    pub(crate) vs_cb0_base: Option<Vec<u8>>,
    pub(crate) ps_cb0_base: Option<Vec<u8>>,
    pub(crate) vs_cb0_has_camera: bool,
    pub(crate) ps_cb0_has_camera: bool,
    vs_cb0_buf: Option<ID3D11Buffer>,
    ps_cb0_buf: Option<ID3D11Buffer>,
    pub(crate) vs_cb1_base: Option<Vec<u8>>,
    pub(crate) vs_cb1_dyn: Option<ID3D11Buffer>,
    pub(crate) uses_head_basis: bool,
    pub(crate) light_base: Option<usize>,
    ps_refl: PsReflection,
    pub(crate) vs_cbs_static: Vec<Option<ID3D11Buffer>>,
    ps_cbs_static: Vec<Option<ID3D11Buffer>>,
    vs_srvs: Vec<Option<ID3D11ShaderResourceView>>,
    ps_srvs: Vec<Option<ID3D11ShaderResourceView>>,
    ps_samplers: Vec<Option<ID3D11SamplerState>>,
}

fn build_input_layout_from_elements(
    dx: &Dx11Renderer,
    draw_id: &str,
    vs_code: &[u8],
    input_elements: &[ParsedInputElement],
    disc_vb0_stride: u32,
    disc_vb1_stride: u32,
    vb0_stride: u32,
    vb1_stride: u32,
    vb2_stride: u32,
    vb3_stride: u32,
) -> Result<(ID3D11InputLayout, bool)> {
    if !input_elements.is_empty() {
        let cnames: Result<Vec<CString>> = input_elements
            .iter()
            .map(|e| CString::new(e.semantic_name.as_str()).map_err(Into::into))
            .collect();
        if let Ok(cnames) = cnames {
            let descs: Vec<D3D11_INPUT_ELEMENT_DESC> = input_elements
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
            if let Some(warn) = Dx11Renderer::validate_input_layout_stride(&descs, 1, vb1_stride) {
                eprintln!("[input-layout] WARNING: draw {}: {}", draw_id, warn);
            }
            if let Some(warn) = Dx11Renderer::validate_input_layout_stride(&descs, 0, vb0_stride) {
                eprintln!("[input-layout] WARNING: draw {}: {}", draw_id, warn);
            }
            if vb2_stride > 0 {
                if let Some(warn) = Dx11Renderer::validate_input_layout_stride(&descs, 2, vb2_stride)
                {
                    eprintln!("[input-layout] WARNING: draw {}: {}", draw_id, warn);
                }
            }
            if vb3_stride > 0 {
                if let Some(warn) = Dx11Renderer::validate_input_layout_stride(&descs, 3, vb3_stride)
                {
                    eprintln!("[input-layout] WARNING: draw {}: {}", draw_id, warn);
                }
            }
            if vb0_stride == disc_vb0_stride && vb1_stride == disc_vb1_stride {
                if let Ok(il) = dx.create_input_layout_from_descs(vs_code, &descs) {
                    let needs_slot3 = input_elements.iter().any(|e| e.input_slot == 3);
                    return Ok((il, needs_slot3));
                }
            }
        }
    }
    let fallback_elems = Dx11Renderer::character_input_layout_elems(vb1_stride);
    if let Some(warn) = Dx11Renderer::validate_input_layout_stride(&fallback_elems, 1, vb1_stride) {
        eprintln!("[input-layout] WARNING: draw {}: {}", draw_id, warn);
    }
    let il = dx.create_character_input_layout(vs_code, vb1_stride)?;
    Ok((il, true))
}

fn build_input_layout(
    dx: &Dx11Renderer,
    draw_id: &str,
    vs_code: &[u8],
    disc: &DiscoveredDraw,
    vb0_stride: u32,
    vb1_stride: u32,
    vb2_stride: u32,
    vb3_stride: u32,
) -> Result<(ID3D11InputLayout, bool)> {
    build_input_layout_from_elements(
        dx,
        draw_id,
        vs_code,
        &disc.input_elements,
        disc.vb0_stride,
        disc.vb1_stride,
        vb0_stride,
        vb1_stride,
        vb2_stride,
        vb3_stride,
    )
}

pub(crate) fn rebuild_input_layout_for_vb0_40(
    dx: &Dx11Renderer,
    draw: &mut PreparedDraw,
) -> Result<()> {
    let (il, needs_slot3) = build_input_layout_from_elements(
        dx,
        &draw.draw_id,
        &draw.vs_code,
        &draw.disc_input_elements,
        draw.disc_vb0_stride,
        draw.disc_vb1_stride,
        40,
        draw.vb1_stride,
        draw.vb2_stride,
        draw.vb3_stride,
    )?;
    draw.il = il;
    draw.layout_needs_slot3 = needs_slot3;
    Ok(())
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
    shadow_cmp: ShadowCmp,
    scene_depth_func: targets::DepthFunc,
    lit_shadow_srv: &ID3D11ShaderResourceView,
    wrap_samp: &ID3D11SamplerState,
    clamp_samp: &ID3D11SamplerState,
    cmp_samp: &ID3D11SamplerState,
    render_w: u32,
    render_h: u32,
) -> Result<(Vec<PreparedDraw>, usize, usize)> {
    let scene_reverse_z = scene_depth_func.is_reverse_z();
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
    let mut layouts: HashMap<(&String, &String, PathBuf, u32, u32, u32, u32), (ID3D11InputLayout, bool)> =
        HashMap::new();
    let mut shader_paths: HashMap<(Option<String>, String, &'static str), PathBuf> = HashMap::new();
    let mut resolve_path =
        |explicit: Option<&str>, hash: &str, stage: &'static str| -> Result<PathBuf> {
            let key = (explicit.map(str::to_owned), hash.to_owned(), stage);
            if let Some(hit) = shader_paths.get(&key) {
                return Ok(hit.clone());
            }
            let resolved = resolve_shader_bin(explicit, shader_dir, shader_cache_dir, hash, stage)?;
            shader_paths.insert(key, resolved.clone());
            Ok(resolved)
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

        let vs_path = resolve_path(draw.vs_bin.as_deref(), &disc.vs_hash, "vs")
            .with_context(|| format!("draw {} resolve VS", draw.draw_id))?;
        let ps_path = resolve_path(draw.ps_bin.as_deref(), &disc.ps_hash, "ps")
            .with_context(|| format!("draw {} resolve PS", draw.draw_id))?;
        let (vs, vs_code) = dx.load_vs(&vs_path)?;
        let (ps, ps_code) = dx.load_ps_with_code(&ps_path)?;
        let ps_refl = ps_refl_cache
            .entry(ps_path.clone())
            .or_insert_with(|| shex::reflect_ps(&ps_code))
            .clone();

        // Validate explicit draw.ps_bin (or resolved hash != disc.ps_hash) against dump cb0/cb2/cb3 sizes
        let ps_stem_mismatch = !disc.ps_hash.is_empty()
            && ps_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|stem| !stem.starts_with(&disc.ps_hash))
                .unwrap_or(true);
        if draw.ps_bin.is_some() || ps_stem_mismatch {
            for (slot, req_vec4) in shex::reflect_ps_cb_usage(&ps_code) {
                if !matches!(slot, 0 | 2 | 3) {
                    continue;
                }
                let req_bytes = (req_vec4 as usize).saturating_mul(16);
                match disc.ps_cbs.get(&slot) {
                    None => {
                        eprintln!(
                            "[shader-check] WARNING: draw {} PS {} accesses ps-cb{} ({} vec4 / {} B), but dump has no ps-cb{}",
                            draw.draw_id,
                            ps_path.display(),
                            slot,
                            req_vec4,
                            req_bytes,
                            slot
                        );
                    }
                    Some((cb_path, _)) => {
                        if let Ok(actual_bytes) = files.constant(cb_path).map(|b| b.len()) {
                            if actual_bytes < req_bytes {
                                eprintln!(
                                    "[shader-check] WARNING: draw {} PS {} accesses ps-cb{} up to {} vec4 ({} B), but dump ps-cb{} is only {} B ({})",
                                    draw.draw_id,
                                    ps_path.display(),
                                    slot,
                                    req_vec4,
                                    req_bytes,
                                    slot,
                                    actual_bytes,
                                    cb_path.display()
                                );
                            }
                        }
                    }
                }
            }
        }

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
        let vb2_path = draw.vb2_path.as_ref().map(PathBuf::from).or_else(|| disc.vb2.clone());
        let vb3_path = draw.vb3_path.as_ref().map(PathBuf::from).or_else(|| disc.vb3.clone());
        if draw.vb2_stride == Some(0) {
            bail!("Draw {}: vb2_stride must be > 0", draw.draw_id);
        }
        if draw.vb3_stride == Some(0) {
            bail!("Draw {}: vb3_stride must be > 0", draw.draw_id);
        }
        let vb2_stride = if vb2_path.is_some() {
            draw.vb2_stride.unwrap_or(disc.vb2_stride)
        } else {
            0
        };
        let vb3_stride = if vb3_path.is_some() {
            draw.vb3_stride.unwrap_or(disc.vb3_stride)
        } else {
            0
        };

        let layout_key = (key.0, key.1, vs_path, vb0_stride, vb1_stride, vb2_stride, vb3_stride);
        let (il, layout_needs_slot3) = match layouts.entry(layout_key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(build_input_layout(
                dx,
                &draw.draw_id,
                &vs_code,
                disc,
                vb0_stride,
                vb1_stride,
                vb2_stride,
                vb3_stride,
            )?),
        }
        .clone();

        let cull_mode = match draw.cull.as_deref() {
            Some(s) => parse_cull_strict(s)?,
            None => D3D11_CULL_NONE,
        };
        let blend_mode = match draw.blend.as_deref() {
            Some(s) => parse_blend_strict(s)?,
            None => BlendMode::None,
        };
        if blend_mode != BlendMode::None && (draw.cull.is_none() || draw.depth_write.is_none()) {
            let missing = match (draw.cull.is_none(), draw.depth_write.is_none()) {
                (true, true) => "cull & depth_write",
                (true, false) => "cull",
                (false, true) => "depth_write",
                (false, false) => "",
            };
            eprintln!(
                "[draw-state] WARNING: draw {} uses blend={:?} with omitted {} (defaulting to cull=none, depth_write=false; verify against dump)",
                draw.draw_id, blend_mode, missing
            );
        }

        let cb1_orig = disc
            .vs_cbs
            .get(&1)
            .map(|(p, _)| files.constant(p).map(<[u8]>::to_vec))
            .transpose()?
            .unwrap_or_default();

        // H6: NEVER call `patch_cb0_lighting` on `vs_cb0_base` (prevents corrupting Face Outline VS cb0[2758].x!)
        // R3-02: Compute `vs_cb0_has_camera` from untouched raw VS CB0 BEFORE calling `patch_cb0_camera_with_depth`
        // so non-camera VS CBs >= 960 B are never overwritten or misclassified as having a camera layout.
        let mut vs_cb0_raw: Option<Vec<u8>> = None;
        let mut vs_cb0_has_camera = false;
        let vs_cb0_base = match disc.vs_cbs.get(&0) {
            Some((p, _)) => {
                let raw = files.constant(p)?.to_vec();
                vs_cb0_raw = Some(raw.clone());
                let (b, has_cam) = prepare_vs_cb0_camera(
                    &raw,
                    &cb1_orig,
                    scene.camera.as_ref(),
                    render_w,
                    render_h,
                    scene_reverse_z,
                    &draw.draw_id,
                )?;
                vs_cb0_has_camera = has_cam;
                Some(b)
            }
            None => None,
        };
        // Save `ps_cb0_raw` BEFORE `patch_cb0_lighting` so head_right_sign and --lighting-sweep
        // always see the untouched dump registers, while `ps_cb0_lit` retains lighting for camera refits.
        // Check `cb0_has_camera_layout(&lit)` BEFORE `patch_ps_cb0_camera_with_depth` so non-camera
        // PS CBs >= 960 B are never overwritten or misclassified as `ps_cb0_has_camera = true` (HIGH-05/M12).
        let mut ps_cb0_raw: Option<Vec<u8>> = None;
        let mut ps_cb0_lit: Option<Vec<u8>> = None;
        let mut ps_cb0_has_camera = false;
        let ps_cb0_base = match disc.ps_cbs.get(&0) {
            Some((p, _)) => {
                let raw = files.constant(p)?.to_vec();
                ps_cb0_raw = Some(raw.clone());
                let lit = if let Some(ref light) = effective_lighting {
                    patch_cb0_lighting(
                        &raw,
                        &cb1_orig,
                        scene.camera.as_ref(),
                        light,
                        lighting_preset,
                        &ps_refl,
                    )
                } else {
                    raw
                };
                ps_cb0_lit = Some(lit.clone());
                let has_cam = cb0_has_camera_layout(&lit);
                ps_cb0_has_camera = has_cam;
                let mut b = lit;
                if let Some(ref cam) = scene.camera {
                    if has_cam {
                        b = patch_ps_cb0_camera_with_depth(
                            &b,
                            &cb1_orig,
                            cam,
                            render_w,
                            render_h,
                            &draw.draw_id,
                            ps_refl.light_base,
                            scene_reverse_z,
                        )?;
                    } else {
                        eprintln!(
                            "[camera] WARNING: draw {} ps-cb0 ({} B) does not have UnityPerCamera layout; skipping camera patch",
                            draw.draw_id,
                            b.len()
                        );
                    }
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

        // Guard cb0[49].y winding probe on verified UnityPerCamera layout (never read non-camera CB0s).
        let cb0_proj_y = vs_cb0_base
            .as_ref()
            .filter(|_| vs_cb0_has_camera)
            .and_then(|v| read_f32_vec(v).get(49 * 4 + 1).copied())
            .filter(|y| y.is_finite() && *y != 0.0)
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
                BlendMode::Alpha | BlendMode::Premul | BlendMode::Additive => {
                    let (src_rgb, dst_rgb, src_a, dst_a) = match blend_mode {
                        BlendMode::Alpha => (
                            D3D11_BLEND_SRC_ALPHA,
                            D3D11_BLEND_INV_SRC_ALPHA,
                            D3D11_BLEND_ONE,
                            D3D11_BLEND_INV_SRC_ALPHA,
                        ),
                        BlendMode::Premul => (
                            D3D11_BLEND_ONE,
                            D3D11_BLEND_INV_SRC_ALPHA,
                            D3D11_BLEND_ONE,
                            D3D11_BLEND_INV_SRC_ALPHA,
                        ),
                        BlendMode::Additive => (
                            D3D11_BLEND_SRC_ALPHA,
                            D3D11_BLEND_ONE,
                            D3D11_BLEND_ONE,
                            D3D11_BLEND_ONE,
                        ),
                        BlendMode::None => unreachable!(),
                    };
                    let mut bdesc = D3D11_BLEND_DESC {
                        IndependentBlendEnable: true.into(),
                        ..Default::default()
                    };
                    bdesc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                        BlendEnable: true.into(),
                        SrcBlend: src_rgb,
                        DestBlend: dst_rgb,
                        BlendOp: D3D11_BLEND_OP_ADD,
                        SrcBlendAlpha: src_a,
                        DestBlendAlpha: dst_a,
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
        let draw_depth_func = match draw.depth_func.as_deref() {
            Some(s) => parse_depth_func_strict(s)?,
            None => scene_depth_func,
        };

        let dss_override = if !depth_write || draw_uses_stencil || draw_depth_func != scene_depth_func
        {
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
                DepthFunc: draw_depth_func.to_d3d11(),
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
        let vb2 = match &vb2_path {
            Some(p) => Some(files.immutable(dx, p, D3D11_BIND_VERTEX_BUFFER, "vb2")?.0),
            None => None,
        };
        let vb3 = match &vb3_path {
            Some(p) => Some(files.immutable(dx, p, D3D11_BIND_VERTEX_BUFFER, "vb3")?.0),
            None => None,
        };
        let vb0_is_shared_dump = draw_uses_shared_dump_vb0(
            draw.vb0_path.as_deref(),
            draw.skin_weights.as_deref(),
            draw.skin_rest_vb0.as_deref(),
            disc.vb0.as_deref(),
        );
        let vb0_byte_offset = resolve_draw_vb0_byte_offset(
            draw.vb0_path.as_deref(),
            draw.skin_weights.as_deref(),
            draw.skin_rest_vb0.as_deref(),
            disc.vb0.as_deref(),
            disc.vb0_byte_offset,
        );
        let vb1_byte_offset = if draw.vb1_path.is_none() {
            disc.vb1_byte_offset
        } else {
            0
        };
        let vb2_byte_offset = if draw.vb2_path.is_none() && vb2.is_some() {
            disc.vb2_byte_offset
        } else {
            0
        };
        let vb3_byte_offset = if draw.vb3_path.is_none() && vb3.is_some() {
            disc.vb3_byte_offset
        } else {
            0
        };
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
        let base_vertex = resolve_draw_base_vertex(
            draw.base_vertex,
            draw.vb0_path.as_deref(),
            draw.skin_weights.as_deref(),
            draw.skin_rest_vb0.as_deref(),
            disc.vb0.as_deref(),
            disc.first_vertex,
        );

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
                apply_cb_float4_overrides(&mut f, &draw.cb2_float4_overrides, &draw.draw_id, slot)?;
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
            .map(|m| (m as usize + 1).min(32))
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
        let mut clamp_hint_samplers: u16 = 0;

        for slot in 0..tex_count as u32 {
            let is_shadow = slot < 32 && (ps_refl.shadow_tex_slots & (1u32 << slot)) != 0;
            let is_array = slot < 32 && (ps_refl.array_tex_slots & (1u32 << slot)) != 0;
            let is_cube = slot < 32 && (ps_refl.cube_tex_slots & (1u32 << slot)) != 0;

            let (mut srv, tex_w, tex_h) = if let Some(ov_path) = draw.tex_overrides.get(&slot) {
                // Explicit `draw.tex_overrides` ALWAYS takes precedence (even over "lit" shadow mode!)
                let p = Path::new(ov_path);
                let force_srgb = infer_user_override_srgb(p, is_shadow, is_array, is_cube);
                dx.load_texture_srv_with_dims(p, force_srgb)?
            } else if shadow_mode == ShadowMode::Lit && is_shadow {
                (lit_shadow_srv.clone(), 1, 1)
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
                dx.load_texture_srv_with_dims(dump_p, force_srgb)?
            } else if is_cube {
                (fallback_cube_srv.clone(), 1, 1)
            } else if is_array {
                (fallback_array_srv.clone(), 1, 1)
            } else if slot == 1 && (ps_refl.shadow_tex_slots & 1) == 0 && !is_shadow {
                (dx.flat_nrm_srv.clone(), 1, 1)
            } else if slot == 6 && ps_refl.light_base == Some(2754) {
                (dx.black_srv.clone(), 1, 1)
            } else {
                (dx.white_srv.clone(), 1, 1)
            };

            if is_array {
                srv = dx.ensure_array_srv(&srv)?;
            } else if is_cube {
                let cube_rgba = if shadow_mode == ShadowMode::Lit && is_shadow {
                    lit_shadow_cube_rgba(shadow_cmp)
                } else {
                    [0, 0, 0, 255]
                };
                srv = dx.ensure_cube_srv(&srv, cube_rgba)?;
            }
            // Map strip-LUT SRV slot `t#` to its actual sampler slot(s) `s#` via reflection
            // without ever conflating `t#` bitmasks with `s#` indices.
            let is_strip_lut = (tex_h > 1 && tex_h <= 32) || (tex_h == 1 && tex_w > 1);
            if slot < 32 && is_strip_lut {
                clamp_hint_samplers |= ps_refl.tex_to_samplers[slot as usize]
                    & !ps_refl.v_coord_samplers
                    & !ps_refl.cmp_samplers;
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
                || (clamp_hint_samplers & bit) != 0
            {
                clamp_samp.clone()
            } else {
                wrap_samp.clone()
            };
            ps_samplers[s] = Some(samp);
        }

        let is_opaque = blend_mode == BlendMode::None && color_write;
        let is_blended = blend_mode != BlendMode::None && color_write;
        let light_base = ps_refl.light_base;
        let uses_head_basis = ps_refl.uses_head_basis;
        out.push(PreparedDraw {
            draw_id: draw.draw_id.clone(),
            vs,
            vs_code,
            ps,
            il,
            rs,
            blend_state,
            dss_override,
            stencil_ref,
            is_opaque,
            is_blended,
            disc_input_elements: disc.input_elements.clone(),
            disc_vb0_stride: disc.vb0_stride,
            disc_vb1_stride: disc.vb1_stride,
            vb0,
            vb0_stride,
            vb0_byte_offset,
            vb0_is_shared_dump,
            vb1,
            vb1_stride,
            vb1_byte_offset,
            vb2,
            vb2_stride,
            vb2_byte_offset,
            vb3,
            vb3_stride,
            vb3_byte_offset,
            layout_needs_slot3,
            ib,
            ib_fmt,
            ib_byte_offset,
            idx_start,
            idx_count,
            base_vertex,
            vs_cb0_raw,
            ps_cb0_raw,
            ps_cb0_lit,
            vs_cb0_base,
            ps_cb0_base,
            vs_cb0_has_camera,
            ps_cb0_has_camera,
            vs_cb0_buf,
            ps_cb0_buf,
            vs_cb1_base: if cb1_orig.is_empty() { None } else { Some(cb1_orig) },
            vs_cb1_dyn: None,
            uses_head_basis,
            light_base,
            ps_refl,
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

fn apply_cb_float4_overrides(
    floats: &mut [f32],
    overrides: &HashMap<usize, [f32; 4]>,
    draw_id: &str,
    slot: u32,
) -> Result<()> {
    for (&idx, &val) in overrides {
        let start = idx
            .checked_mul(4)
            .ok_or_else(|| anyhow!("Draw {}: cb2_float4_overrides index {} overflows", draw_id, idx))?;
        let end = start
            .checked_add(4)
            .ok_or_else(|| anyhow!("Draw {}: cb2_float4_overrides index {} overflows", draw_id, idx))?;
        if end > floats.len() {
            bail!(
                "Draw {}: cb2_float4_overrides index {} out of bounds for cb{} ({} vec4 registers / {} bytes)",
                draw_id,
                idx,
                slot,
                floats.len() / 4,
                floats.len() * 4
            );
        }
        floats[start..end].copy_from_slice(&val);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn emit_prepared_draw(
    dx: &Dx11Renderer,
    dss: &ID3D11DepthStencilState,
    render_w: u32,
    render_h: u32,
    d: &PreparedDraw,
    jx_px: f32,
    jy_px: f32,
    zero_base_jitter: bool,
    max_vs_srvs: usize,
) -> Result<()> {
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

    let (vb3_buf, vb3_stride, vb3_off) = if let Some(ref b) = d.vb3 {
        (Some(b.clone()), d.vb3_stride, d.vb3_byte_offset)
    } else if d.layout_needs_slot3 {
        (Some(d.vb0.clone()), d.vb0_stride, d.vb0_byte_offset)
    } else {
        (None, 0u32, 0u32)
    };
    let vbs = [
        Some(d.vb0.clone()),
        Some(d.vb1.clone()),
        d.vb2.clone(),
        vb3_buf,
    ];
    let strides = [d.vb0_stride, d.vb1_stride, d.vb2_stride, vb3_stride];
    let offsets = [d.vb0_byte_offset, d.vb1_byte_offset, d.vb2_byte_offset, vb3_off];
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
        if d.vs_cb0_has_camera && cb0_has_camera_layout(base) {
            let b = apply_cb0_jitter(base, jx_px, jy_px, render_w, render_h, zero_base_jitter);
            dx.update_dynamic_cb(buf, &b)?;
        } else {
            dx.update_dynamic_cb(buf, base)?;
        }
        vs_cbs[0] = Some(buf.clone());
    }
    let mut ps_cbs = d.ps_cbs_static.clone();
    if let (Some(ref base), Some(ref buf)) = (&d.ps_cb0_base, &d.ps_cb0_buf) {
        if d.ps_cb0_has_camera && cb0_has_camera_layout(base) {
            let b = apply_cb0_jitter(base, jx_px, jy_px, render_w, render_h, zero_base_jitter);
            dx.update_dynamic_cb(buf, &b)?;
        } else {
            dx.update_dynamic_cb(buf, base)?;
        }
        ps_cbs[0] = Some(buf.clone());
    }

    dx.ctx.VSSetShader(&d.vs, None);
    dx.ctx.VSSetConstantBuffers(0, Some(&vs_cbs));
    if max_vs_srvs > 0 {
        if d.vs_srvs.len() >= max_vs_srvs {
            dx.ctx.VSSetShaderResources(0, Some(&d.vs_srvs));
        } else {
            if !d.vs_srvs.is_empty() {
                dx.ctx.VSSetShaderResources(0, Some(&d.vs_srvs));
            }
            let trailing = vec![None; max_vs_srvs - d.vs_srvs.len()];
            dx.ctx
                .VSSetShaderResources(d.vs_srvs.len() as u32, Some(&trailing));
        }
    }
    dx.ctx.PSSetShader(&d.ps, None);
    dx.ctx.PSSetConstantBuffers(0, Some(&ps_cbs));
    dx.ctx.PSSetShaderResources(0, Some(&d.ps_srvs));
    dx.ctx.PSSetSamplers(0, Some(&d.ps_samplers));

    dx.ctx.DrawIndexed(d.idx_count, d.idx_start, d.base_vertex);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn execute_render_pass(
    dx: &mut Dx11Renderer,
    rt0_tex: &ID3D11Texture2D,
    rtv0: &ID3D11RenderTargetView,
    rt0_srv: &ID3D11ShaderResourceView,
    dsv: &ID3D11DepthStencilView,
    dss: &ID3D11DepthStencilState,
    vs_sampler: &ID3D11SamplerState,
    clear_color: &[f32; 4],
    clear_depth: f32,
    clear_stencil: bool,
    transparent_bg: bool,
    render_w: u32,
    render_h: u32,
    draws: &[PreparedDraw],
    jx_px: f32,
    jy_px: f32,
    zero_base_jitter: bool,
) -> Result<()> {
    let clear_flags = if clear_stencil {
        (D3D11_CLEAR_DEPTH.0 | D3D11_CLEAR_STENCIL.0) as u32
    } else {
        D3D11_CLEAR_DEPTH.0 as u32
    };
    let pass_max_vs_srvs = draws.iter().map(|d| d.vs_srvs.len()).max().unwrap_or(0);

    let bind_om_state = |dx: &Dx11Renderer| {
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
    };

    if !transparent_bg {
        let rtv_clear = [clear_color[0], clear_color[1], clear_color[2], 0.0];
        dx.ctx.ClearRenderTargetView(rtv0, &rtv_clear);
        dx.ctx.ClearDepthStencilView(dsv, clear_flags, clear_depth, 0);
        bind_om_state(dx);
        for d in draws {
            emit_prepared_draw(
                dx,
                dss,
                render_w,
                render_h,
                d,
                jx_px,
                jy_px,
                zero_base_jitter,
                pass_max_vs_srvs,
            )?;
        }
        return Ok(());
    }

    // Transparent-BG premultiplied pipeline (R3-04):
    // - Preserve exact original submitted draw order (never hoist opaque draws ahead of blended draws).
    // - Clear HDR RT to exact FP16 sentinel `(0, 0, 0, -1024.0)` before run 0 so `color_write=false`
    //   depth/stencil prepasses stay untouched (`-1024.0` -> `(0,0,0,0)`) while all `color_write=true,
    //   blend=None` opaque pixels (including pure black `depth_write=false`) stamp `(rgb, 1.0)`.
    // - If NO opaque color draw precedes the first blended draw (or the scene has no opaque draws),
    //   normalize the sentinel RT to `(0, 0, 0, 0)` before any blended draw runs.
    // - For any subsequent opaque run (`run_idx > 0`) after a blended draw, snapshot HDR into
    //   `hdr_before` and clear RT0 to exact FP16 sentinel `(0, 0, 0, -1024.0)` (leaving depth/stencil
    //   untouched so depth/stencil tests against prior draws remain intact), emit the opaque draws,
    //   then stamp `after.a != -1024.0 ? (clean_rgb, 1.0) : before` via SRV + write-only UAV
    //   (zero typed RGBA16_FLOAT UAV loads; catches interleaved pure-black `depth_write=false`).
    dx.ctx
        .ClearRenderTargetView(rtv0, &[0.0, 0.0, 0.0, -1024.0]);
    dx.ctx.ClearDepthStencilView(dsv, clear_flags, clear_depth, 0);
    bind_om_state(dx);

    let has_any_opaque = draws.iter().any(|d| d.is_opaque);
    if !has_any_opaque {
        dx.ctx.ClearRenderTargetView(rtv0, &[0.0, 0.0, 0.0, 0.0]);
        for d in draws {
            emit_prepared_draw(
                dx,
                dss,
                render_w,
                render_h,
                d,
                jx_px,
                jy_px,
                zero_base_jitter,
                pass_max_vs_srvs,
            )?;
        }
        return Ok(());
    }

    let first_blended = draws.iter().position(|d| d.is_blended);
    let prefix_end = first_blended.unwrap_or(draws.len());
    let has_initial_opaque = draws[..prefix_end].iter().any(|d| d.is_opaque);

    if has_initial_opaque {
        for d in &draws[..prefix_end] {
            emit_prepared_draw(
                dx,
                dss,
                render_w,
                render_h,
                d,
                jx_px,
                jy_px,
                zero_base_jitter,
                pass_max_vs_srvs,
            )?;
        }
        dx.stamp_opaque_alpha_sentinel(rt0_tex, rt0_srv, render_w, render_h)?;
        if prefix_end < draws.len() {
            bind_om_state(dx);
        }
    } else {
        for d in &draws[..prefix_end] {
            emit_prepared_draw(
                dx,
                dss,
                render_w,
                render_h,
                d,
                jx_px,
                jy_px,
                zero_base_jitter,
                pass_max_vs_srvs,
            )?;
        }
        dx.ctx.ClearRenderTargetView(rtv0, &[0.0, 0.0, 0.0, 0.0]);
    }

    let mut pos = prefix_end;
    while pos < draws.len() {
        if draws[pos].is_opaque {
            let mut end = pos + 1;
            while end < draws.len() && draws[end].is_opaque {
                end += 1;
            }
            dx.snapshot_opaque_before(rt0_tex, rtv0, render_w, render_h)?;
            bind_om_state(dx);
            for d in &draws[pos..end] {
                emit_prepared_draw(
                    dx,
                    dss,
                    render_w,
                    render_h,
                    d,
                    jx_px,
                    jy_px,
                    zero_base_jitter,
                    pass_max_vs_srvs,
                )?;
            }
            dx.stamp_opaque_alpha_interleaved(rt0_tex, rt0_srv, render_w, render_h)?;
            pos = end;
            if pos < draws.len() {
                bind_om_state(dx);
            }
        } else {
            emit_prepared_draw(
                dx,
                dss,
                render_w,
                render_h,
                &draws[pos],
                jx_px,
                jy_px,
                zero_base_jitter,
                pass_max_vs_srvs,
            )?;
            pos += 1;
        }
    }
    Ok(())
}

/// Read back an `R16G16B16A16_FLOAT` texture into a flat sanitized `[r, g, b, fg_cov]` HDR buffer (row-major).
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn readback_hdr_rgba(
    dx: &Dx11Renderer,
    tex: &ID3D11Texture2D,
    w: u32,
    h: u32,
    clear_color: &[f32; 4],
) -> Result<Vec<[f32; 4]>> {
    readback_hdr_rgba_with_alpha(dx, tex, w, h, clear_color, false)
}

/// Read back an `R16G16B16A16_FLOAT` texture. When `transparent_bg == true`, preserves continuous
/// premultiplied `[r, g, b, saturate(a)]` directly without binary 0/1 collapse or clear-color
/// tolerance heuristics; when `false`, preserves opaque foreground-mask behavior unchanged.
unsafe fn readback_hdr_rgba_with_alpha(
    dx: &Dx11Renderer,
    tex: &ID3D11Texture2D,
    w: u32,
    h: u32,
    clear_color: &[f32; 4],
    transparent_bg: bool,
) -> Result<Vec<[f32; 4]>> {
    // Unbind active render targets BEFORE CopyResource to flush ROP color tiles
    // and prevent Frame-137 ROP-to-CopyResource readback hazards on --cpu-resolve / fallback.
    dx.ctx.OMSetRenderTargets(None, None);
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
            if transparent_bg {
                out[dst_row + x as usize] = [r, g, b, a.min(1.0)];
            } else {
                let is_fg = a > 1e-3
                    || (r - clear_color[0]).abs() >= 2e-3
                    || (g - clear_color[1]).abs() >= 2e-3
                    || (b - clear_color[2]).abs() >= 2e-3;
                out[dst_row + x as usize] = [r, g, b, if is_fg { 1.0 } else { 0.0 }];
            }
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
    protected: std::sync::Arc<output::ProtectedInputs>,
}

impl Batch {
    fn finish(&mut self, dx: &Dx11Renderer) -> Result<()> {
        if let Some(mut out) = self.output.take() {
            out.queue.finish(dx, out.resolver.as_deref())?;
        }
        Ok(())
    }
}

fn dump_schema_json() -> &'static str {
    r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "APMI Offline Verifier Scene Specification (v1.5.0)",
  "type": "object",
  "properties": {
    "shader_dir": { "type": ["string", "null"], "description": "Directory containing <hash>-{vs,ps}.bin shaders" },
    "shader_cache_dir": { "type": ["string", "null"], "description": "Optional fallback 3DMigoto ShaderCache directory for *_regex.bin" },
    "width": { "type": "integer", "minimum": 1, "maximum": 16384, "default": 1024 },
    "height": { "type": "integer", "minimum": 1, "maximum": 16384, "default": 1024 },
    "clear_color": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4, "default": [0.04, 0.14, 0.28, 1.0] },
    "clear_color_srgb": { "type": ["array", "null"], "items": { "type": "integer", "minimum": 0, "maximum": 255 }, "minItems": 3, "maxItems": 3, "description": "Optional sRGB [r,g,b] 0..255 background converted to linear clear_color" },
    "transparent_bg": { "type": "boolean", "default": false, "description": "Preserve subpixel foreground alpha in output PNG instead of forcing opaque alpha=255" },
    "tonemap": { "type": "string", "enum": ["ingame", "ingame_legacy", "srgb", "reinhard", "aces"], "default": "ingame" },
    "exposure": { "type": "number", "minimum": 0.0, "default": 1.0 },
    "bloom": { "oneOf": [{ "type": "string", "enum": ["auto", "off"] }, { "type": "boolean" }, { "type": "number", "minimum": 0.0 }], "default": "auto" },
    "shadow_mode": { "type": "string", "enum": ["lit", "off", "dump", "auto"], "default": "lit" },
    "shadow_cmp": { "type": "string", "enum": ["le", "ge"], "default": "le" },
    "flip_y_output": { "type": "boolean", "default": false },
    "aa": { "type": ["string", "null"], "enum": ["none", "ssaa2x", "ssaa4x", "taa", "dlaa", "dlss-quality", "dlss-balanced", "dlss-perf", "dlss-ultra-perf", null] },
    "dlss_dll_dir": { "type": ["string", "null"] },
    "dlss_preset": { "type": ["string", "null"], "enum": ["K", "J", "L", "M", "default", null] },
    "dlss_auto_exposure": { "type": ["boolean", "null"] },
    "dlss_jitter_sign": { "type": ["number", "null"], "enum": [1, -1, null] },
    "temporal_frames": { "type": ["integer", "null"], "minimum": 1 },
    "output_png": { "type": "string", "description": "Output PNG path for static or single-pose scenes" },
    "camera": {
      "type": ["object", "null"],
      "required": ["target_local", "distance"],
      "properties": {
        "target_local": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "yaw_deg": { "type": "number", "default": 0.0 },
        "pitch_deg": { "type": "number", "default": 0.0 },
        "distance": { "type": "number", "exclusiveMinimum": 0.0 },
        "fov_deg": { "type": "number", "default": 35.0 },
        "sun_yaw_offset_deg": { "type": ["number", "null"] },
        "roll_deg": { "type": ["number", "null"] },
        "ortho_height": { "type": ["number", "null"], "minimum": 0.0, "description": "True orthographic projection height in meters when > 0" }
      }
    },
    "lighting": {
      "type": ["object", "null"],
      "properties": {
        "preset": { "type": ["string", "null"], "enum": ["dump", "day", "night", "menu", "dorm", "indoor", "party", null] },
        "follow_camera": { "type": ["boolean", "null"] },
        "sun_yaw_offset_deg": { "type": ["number", "null"] },
        "sun_pitch_deg": { "type": ["number", "null"] },
        "sun_color": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "char_light_color": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "shadow_lift": { "type": ["number", "null"] },
        "ramp_day": { "type": ["number", "null"] },
        "char_light_intensity": { "type": ["number", "null"] },
        "char_grade": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "ambient_tint": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "ambient_fill": { "type": ["number", "null"] },
        "spec_rim_scale": { "type": ["number", "null"] },
        "sheen_intensity": { "type": ["number", "null"] },
        "sheen_power": { "type": ["number", "null"] },
        "head_forward": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
        "head_right": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
      }
    },
    "draws": {
      "type": "array",
      "default": [],
      "items": {
        "type": "object",
        "required": ["dump_dir", "draw_id"],
        "properties": {
          "dump_dir": { "type": "string" },
          "draw_id": { "type": "string" },
          "vs_bin": { "type": ["string", "null"] },
          "ps_bin": { "type": ["string", "null"] },
          "vb0_path": { "type": ["string", "null"] },
          "vb0_stride": { "type": ["integer", "null"], "minimum": 1 },
          "vb1_path": { "type": ["string", "null"] },
          "vb1_stride": { "type": ["integer", "null"], "minimum": 1 },
          "vb2_path": { "type": ["string", "null"] },
          "vb2_stride": { "type": ["integer", "null"], "minimum": 1 },
          "vb3_path": { "type": ["string", "null"] },
          "vb3_stride": { "type": ["integer", "null"], "minimum": 1 },
          "ib_path": { "type": ["string", "null"] },
          "ib_format": { "type": ["string", "null"], "enum": ["u16", "u32", "R16_UINT", "R32_UINT", null] },
          "index_start": { "type": ["integer", "null"], "minimum": 0 },
          "index_count": { "type": ["integer", "null"], "minimum": 0 },
          "base_vertex": { "type": ["integer", "null"] },
          "tex_overrides": { "type": ["object", "null"], "additionalProperties": { "type": ["string", "null"] } },
          "cb2_patch_cs": {
            "type": ["object", "null"],
            "required": ["hlsl", "ini_idx", "ini_val"],
            "properties": {
              "hlsl": { "type": "string" },
              "ini_idx": { "type": "integer", "minimum": 0, "maximum": 127 },
              "ini_val": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 },
              "vs_cb_slot": { "type": ["integer", "null"] },
              "ps_cb_slot": { "type": ["integer", "null"] }
            }
          },
          "cb2_float4_overrides": { "type": ["object", "null"], "additionalProperties": { "type": ["array", "null"], "items": { "type": "number" }, "minItems": 4, "maxItems": 4 } },
          "vs_cb_slot": { "type": ["integer", "null"] },
          "ps_cb_slot": { "type": ["integer", "null"] },
          "cull": { "type": ["string", "null"], "enum": ["none", "back", "front", null] },
          "blend": { "type": ["string", "null"], "enum": ["none", "alpha", "premul", "additive", null] },
          "color_write": { "type": ["boolean", "null"] },
          "depth_write": { "type": ["boolean", "null"] },
          "depth_func": { "type": ["string", "null"], "enum": ["greater_equal", "greater", "equal", "always", "less_equal", "less", null] },
          "stencil_ref": { "type": ["integer", "null"] },
          "stencil_func": { "type": ["string", "null"] },
          "stencil_pass": { "type": ["string", "null"] },
          "skin_rest_vb0": { "type": ["string", "null"] },
          "skin_weights": { "type": ["string", "null"] },
          "skin_weights_stride": { "type": ["integer", "null"], "enum": [32, 64, null] },
          "skin_phys_mask": { "type": ["string", "null"] },
          "skin_cs_hlsl": { "type": ["string", "null"] },
          "skin_part_id": { "type": ["integer", "null"] },
          "skin_group": { "type": ["string", "null"] }
        }
      }
    },
    "pose": {
      "type": ["object", "null"],
      "required": ["rig", "preset"],
      "properties": {
        "rig": { "type": "object" },
        "preset": { "type": "string" },
        "poses_path": { "type": ["string", "null"] },
        "facing_yaw_deg": { "type": "number", "default": 0.0 },
        "use_pose_camera": { "type": "boolean", "default": false },
        "substep_hz": { "type": "number", "default": 240.0 },
        "warmup_frames": { "type": "integer", "default": 30 },
        "native_mode": { "type": ["string", "null"], "enum": ["rigid", "solver", "recorded", null] },
        "physics_cs": { "type": ["object", "null"] },
        "apply_root_to_cb1": { "type": "boolean", "default": true }
      }
    },
    "sequence": {
      "type": ["object", "null"],
      "required": ["rig", "motion", "output_dir"],
      "properties": {
        "rig": { "type": "object" },
        "motion": {
          "type": "object",
          "required": ["type"],
          "properties": {
            "type": {
              "type": "string",
              "enum": ["recorded", "procedural", "key_pose", "static_dump", "gltf_clip", "gltf_jump_sequence", "pose_preset"]
            }
          }
        },
        "substep_hz": { "type": "number", "default": 240.0 },
        "warmup_frames": { "type": "integer", "default": 30 },
        "native_mode_override": { "type": ["string", "null"], "enum": ["rigid", "solver", "recorded", null] },
        "physics_cs": { "type": ["object", "null"] },
        "apply_root_to_cb1": { "type": "boolean", "default": true },
        "camera_follow_root_y": { "type": "boolean", "default": false },
        "use_pose_camera": { "type": "boolean", "default": false },
        "output_dir": { "type": "string" },
        "frame_pattern": { "type": "string", "default": "frame_{:04}.png" },
        "frame_step": { "type": "integer", "minimum": 1, "default": 1 },
        "max_render_frames": { "type": ["integer", "null"] },
        "metrics_csv": { "type": ["string", "null"] },
        "export_palettes_apmr": { "type": ["string", "null"] },
        "compare_recorded_path": { "type": ["string", "null"] },
        "compare_part_id": { "type": ["integer", "null"] }
      }
    }
  }
}"#
}

fn check_object_unknowns(
    obj: &serde_json::Map<String, serde_json::Value>,
    prefix: &str,
    allowed: &[&str],
    out: &mut Vec<String>,
) {
    for k in obj.keys() {
        if !allowed.contains(&k.as_str()) {
            let path = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}.{k}")
            };
            out.push(path);
        }
    }
}

fn check_scene_unknown_fields(
    val: &serde_json::Value,
    scene_label: &str,
    strict: bool,
) -> Result<Vec<String>> {
    const SCENE_KEYS: &[&str] = &[
        "shader_dir",
        "shader_cache_dir",
        "width",
        "height",
        "clear_color",
        "clear_color_srgb",
        "transparent_bg",
        "tonemap",
        "exposure",
        "bloom",
        "shadow_mode",
        "shadow_cmp",
        "flip_y_output",
        "aa",
        "dlss_dll_dir",
        "dlss_preset",
        "dlss_auto_exposure",
        "dlss_jitter_sign",
        "temporal_frames",
        "camera",
        "lighting",
        "draws",
        "output_png",
        "pose",
        "sequence",
    ];
    const CAMERA_KEYS: &[&str] = &[
        "target_local",
        "yaw_deg",
        "pitch_deg",
        "distance",
        "fov_deg",
        "sun_yaw_offset_deg",
        "roll_deg",
        "ortho_height",
    ];
    const LIGHTING_KEYS: &[&str] = &[
        "preset",
        "follow_camera",
        "sun_yaw_offset_deg",
        "sun_pitch_deg",
        "sun_color",
        "char_light_color",
        "shadow_lift",
        "ramp_day",
        "char_light_intensity",
        "char_grade",
        "ambient_tint",
        "ambient_fill",
        "spec_rim_scale",
        "sheen_intensity",
        "sheen_power",
        "head_forward",
        "head_right",
    ];
    const DRAW_KEYS: &[&str] = &[
        "dump_dir",
        "draw_id",
        "vs_bin",
        "ps_bin",
        "vb0_path",
        "vb0_stride",
        "vb1_path",
        "vb1_stride",
        "vb2_path",
        "vb2_stride",
        "vb3_path",
        "vb3_stride",
        "ib_path",
        "ib_format",
        "index_start",
        "index_count",
        "base_vertex",
        "tex_overrides",
        "cb2_patch_cs",
        "cb2_float4_overrides",
        "vs_cb_slot",
        "ps_cb_slot",
        "cull",
        "blend",
        "color_write",
        "depth_write",
        "depth_func",
        "stencil_ref",
        "stencil_func",
        "stencil_pass",
        "skin_rest_vb0",
        "skin_weights",
        "skin_weights_stride",
        "skin_phys_mask",
        "skin_cs_hlsl",
        "skin_part_id",
        "skin_group",
    ];
    const CB_PATCH_KEYS: &[&str] = &["hlsl", "ini_idx", "ini_val", "vs_cb_slot", "ps_cb_slot"];
    const PHYS_CS_KEYS: &[&str] = &[
        "pass1_hlsl",
        "phys_state_bytes",
        "phys_strength",
        "chest_scale",
        "glute_scale",
        "is_party",
    ];
    const POSE_KEYS: &[&str] = &[
        "rig",
        "preset",
        "poses_path",
        "facing_yaw_deg",
        "use_pose_camera",
        "substep_hz",
        "warmup_frames",
        "native_mode",
        "physics_cs",
        "apply_root_to_cb1",
    ];
    const SEQ_KEYS: &[&str] = &[
        "rig",
        "motion",
        "substep_hz",
        "warmup_frames",
        "native_mode_override",
        "physics_cs",
        "apply_root_to_cb1",
        "camera_follow_root_y",
        "use_pose_camera",
        "output_dir",
        "frame_pattern",
        "frame_step",
        "max_render_frames",
        "metrics_csv",
        "export_palettes_apmr",
        "compare_recorded_path",
        "compare_part_id",
    ];

    let mut unknowns = Vec::new();
    let Some(root) = val.as_object() else {
        return Ok(unknowns);
    };
    check_object_unknowns(root, "", SCENE_KEYS, &mut unknowns);
    if let Some(cam) = root.get("camera").and_then(|v| v.as_object()) {
        check_object_unknowns(cam, "camera", CAMERA_KEYS, &mut unknowns);
    }
    if let Some(light) = root.get("lighting").and_then(|v| v.as_object()) {
        check_object_unknowns(light, "lighting", LIGHTING_KEYS, &mut unknowns);
    }
    if let Some(draws) = root.get("draws").and_then(|v| v.as_array()) {
        for (i, d) in draws.iter().enumerate() {
            if let Some(dobj) = d.as_object() {
                let pfx = format!("draws[{i}]");
                check_object_unknowns(dobj, &pfx, DRAW_KEYS, &mut unknowns);
                if let Some(cp) = dobj.get("cb2_patch_cs").and_then(|v| v.as_object()) {
                    check_object_unknowns(cp, &format!("{pfx}.cb2_patch_cs"), CB_PATCH_KEYS, &mut unknowns);
                }
            }
        }
    }
    if let Some(pose) = root.get("pose").and_then(|v| v.as_object()) {
        check_object_unknowns(pose, "pose", POSE_KEYS, &mut unknowns);
        if let Some(pcs) = pose.get("physics_cs").and_then(|v| v.as_object()) {
            check_object_unknowns(pcs, "pose.physics_cs", PHYS_CS_KEYS, &mut unknowns);
        }
    }
    if let Some(seq) = root.get("sequence").and_then(|v| v.as_object()) {
        check_object_unknowns(seq, "sequence", SEQ_KEYS, &mut unknowns);
        if let Some(pcs) = seq.get("physics_cs").and_then(|v| v.as_object()) {
            check_object_unknowns(pcs, "sequence.physics_cs", PHYS_CS_KEYS, &mut unknowns);
        }
        if let Some(mot) = seq.get("motion").and_then(|v| v.as_object()) {
            let allowed: Option<&[&str]> = match mot.get("type").and_then(|v| v.as_str()) {
                Some("recorded") => Some(&[
                    "type",
                    "path",
                    "loop_clip",
                    "max_frames",
                    "override_dt",
                    "filter_part_id",
                    "filter_bone_count",
                ]),
                Some("procedural") => Some(&["type", "preset", "fps", "duration_sec", "lock_xz"]),
                Some("key_pose") => Some(&["type", "frames", "fps"]),
                Some("static_dump") => Some(&["type", "cs_t2_path", "fps", "frames"]),
                Some("gltf_clip") => Some(&[
                    "type",
                    "gltf_path",
                    "clip_name",
                    "fps",
                    "duration_sec",
                    "lock_xz",
                    "a_pose_deg",
                ]),
                Some("gltf_jump_sequence") => Some(&[
                    "type",
                    "gltf_path",
                    "fps",
                    "a_pose_deg",
                    "idle_lead_sec",
                    "jump_loop_sec",
                    "idle_tail_sec",
                    "blend_sec",
                    "peak_height_m",
                    "repeats",
                    "lock_xz",
                ]),
                Some("pose_preset") => Some(&[
                    "type",
                    "preset",
                    "poses_path",
                    "fps",
                    "frames",
                    "transition_from",
                    "transition_sec",
                    "facing_yaw_deg",
                ]),
                _ => None,
            };
            if let Some(keys) = allowed {
                check_object_unknowns(mot, "sequence.motion", keys, &mut unknowns);
            }
        }
    }

    unknowns.sort();
    if !unknowns.is_empty() {
        if strict {
            bail!(
                "Strict schema check failed for {}: unknown field(s): {}",
                scene_label,
                unknowns.join(", ")
            );
        }
        for u in &unknowns {
            eprintln!(
                "[schema] WARNING: {}: unknown field '{}' (typo? pass --strict-schema to fail)",
                scene_label, u
            );
        }
    }
    Ok(unknowns)
}

/// Resolve a relative input path from `scene.json` against `scene_path.parent()` FIRST,
/// falling back to CWD if absent in the scene directory.
fn resolve_input_path(raw: &str, base_dir: Option<&Path>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return raw.to_string();
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return raw.to_string();
    }
    if let Some(dir) = base_dir.filter(|d| !d.as_os_str().is_empty()) {
        let candidate = dir.join(p);
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

fn resolve_opt_input_path(opt: &mut Option<String>, base_dir: Option<&Path>) {
    if let Some(ref mut s) = opt {
        *s = resolve_input_path(s, base_dir);
    }
}

fn resolve_rig_source_paths(rig: &mut sequence::RigSource, base_dir: Option<&Path>) {
    if let sequence::RigSource::Path { path } = rig {
        *path = resolve_input_path(path, base_dir);
    }
}

fn resolve_scene_input_paths(scene: &mut SceneSpec, base_dir: Option<&Path>) {
    resolve_opt_input_path(&mut scene.shader_dir, base_dir);
    resolve_opt_input_path(&mut scene.shader_cache_dir, base_dir);
    resolve_opt_input_path(&mut scene.dlss_dll_dir, base_dir);
    for d in &mut scene.draws {
        d.dump_dir = resolve_input_path(&d.dump_dir, base_dir);
        resolve_opt_input_path(&mut d.vs_bin, base_dir);
        resolve_opt_input_path(&mut d.ps_bin, base_dir);
        resolve_opt_input_path(&mut d.vb0_path, base_dir);
        resolve_opt_input_path(&mut d.vb1_path, base_dir);
        resolve_opt_input_path(&mut d.vb2_path, base_dir);
        resolve_opt_input_path(&mut d.vb3_path, base_dir);
        resolve_opt_input_path(&mut d.ib_path, base_dir);
        for v in d.tex_overrides.values_mut() {
            *v = resolve_input_path(v, base_dir);
        }
        if let Some(ref mut cp) = d.cb2_patch_cs {
            cp.hlsl = resolve_input_path(&cp.hlsl, base_dir);
        }
        resolve_opt_input_path(&mut d.skin_rest_vb0, base_dir);
        resolve_opt_input_path(&mut d.skin_weights, base_dir);
        resolve_opt_input_path(&mut d.skin_phys_mask, base_dir);
        resolve_opt_input_path(&mut d.skin_cs_hlsl, base_dir);
    }
    if let Some(ref mut p) = scene.pose {
        resolve_rig_source_paths(&mut p.rig, base_dir);
        resolve_opt_input_path(&mut p.poses_path, base_dir);
        if let Some(ref mut pcs) = p.physics_cs {
            pcs.pass1_hlsl = resolve_input_path(&pcs.pass1_hlsl, base_dir);
        }
    }
    if let Some(ref mut seq) = scene.sequence {
        resolve_rig_source_paths(&mut seq.rig, base_dir);
        if let Some(ref mut pcs) = seq.physics_cs {
            pcs.pass1_hlsl = resolve_input_path(&pcs.pass1_hlsl, base_dir);
        }
        resolve_opt_input_path(&mut seq.compare_recorded_path, base_dir);
        match &mut seq.motion {
            motion::MotionSpec::Recorded { path, .. } => {
                *path = resolve_input_path(path, base_dir);
            }
            motion::MotionSpec::KeyPose { frames, .. } => {
                for kf in frames {
                    resolve_opt_input_path(&mut kf.palette_path, base_dir);
                }
            }
            motion::MotionSpec::StaticDump { cs_t2_path, .. } => {
                *cs_t2_path = resolve_input_path(cs_t2_path, base_dir);
            }
            motion::MotionSpec::GltfClip { gltf_path, .. } => {
                *gltf_path = resolve_input_path(gltf_path, base_dir);
            }
            motion::MotionSpec::GltfJumpSequence { config } => {
                config.gltf_path = resolve_input_path(&config.gltf_path, base_dir);
            }
            motion::MotionSpec::PosePreset { poses_path, .. } => {
                resolve_opt_input_path(poses_path, base_dir);
            }
            motion::MotionSpec::Procedural { .. } => {}
        }
    }
}

fn load_scene_spec(spec_path: &str, cli: &CliOverrides) -> Result<SceneSpec> {
    let p = Path::new(spec_path);
    if p.is_dir() {
        bail!(
            "Expected a scene JSON file, got directory '{}'. Pass a scene .json path (e.g. `apmi-offline-verifier scene.json` or `--batch a.json b.json`).",
            p.display()
        );
    }
    let raw = fs::read_to_string(p).with_context(|| format!("read {}", spec_path))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parse {}", spec_path))?;
    check_scene_unknown_fields(&val, spec_path, cli.strict_schema)?;
    let mut scene: SceneSpec =
        serde_json::from_value(val).with_context(|| format!("parse {}", spec_path))?;
    resolve_scene_input_paths(&mut scene, p.parent());
    Ok(scene)
}

/// Check raw VS CB0 for `UnityPerCamera` layout BEFORE calling `patch_cb0_camera_with_depth`
/// so non-camera VS CBs >= 960 B are never overwritten or misclassified as having a camera layout.
fn prepare_vs_cb0_camera(
    raw: &[u8],
    cb1_orig: &[u8],
    cam: Option<&CameraSpec>,
    render_w: u32,
    render_h: u32,
    reverse_z: bool,
    draw_id: &str,
) -> Result<(Vec<u8>, bool)> {
    let has_cam = cb0_has_camera_layout(raw);
    let mut b = raw.to_vec();
    if let Some(cam) = cam {
        if has_cam {
            b = patch_cb0_camera_with_depth(&b, cb1_orig, cam, render_w, render_h, reverse_z)
                .with_context(|| format!("draw {} vs-cb0 camera patch", draw_id))?;
        } else {
            eprintln!(
                "[camera] WARNING: draw {} vs-cb0 ({} B) does not have UnityPerCamera layout; skipping camera patch",
                draw_id,
                b.len()
            );
        }
    }
    Ok((b, has_cam))
}

/// Reject `transparent_bg == true` with NVIDIA DLSS / DLAA modes cleanly during validation.
fn validate_transparent_bg_aa(transparent_bg: bool, aa_mode: AaMode) -> Result<()> {
    if transparent_bg && matches!(aa_mode, AaMode::Dlss(_)) {
        bail!(
            "transparent_bg=true is incompatible with AA mode '{}' (DLSS/DLAA outputs RGB only and cannot preserve transparent alpha). Use ssaa2x, ssaa4x, taa, or none instead.",
            aa_mode.label()
        );
    }
    Ok(())
}

/// Determine explicit shared-dump VB0 provenance (by path/file-identity equality against `disc_vb0`,
/// NOT by accidental vertex-count coincidence) for `vb0_byte_offset`, `base_vertex`, and skinned
/// `vb0_byte_offset`.
fn draw_uses_shared_dump_vb0(
    vb0_path: Option<&str>,
    skin_weights: Option<&str>,
    skin_rest_vb0: Option<&str>,
    disc_vb0: Option<&Path>,
) -> bool {
    let same_as_dump = |p: &str, dvb0: &Path| -> bool {
        let sp = Path::new(p);
        if sp == dvb0 || normalized_path_key(sp) == normalized_path_key(dvb0) {
            return true;
        }
        match (output::file_identity_key(sp), output::file_identity_key(dvb0)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    };
    if skin_weights.is_some() {
        // Matches `sequence::collect_skinned_targets`: `skin_rest_vb0.or(vb0_path)`.
        match (skin_rest_vb0.or(vb0_path), disc_vb0) {
            (Some(src), Some(dvb0)) => same_as_dump(src, dvb0),
            (Some(_), None) => false,
            (None, _) => true,
        }
    } else {
        match (vb0_path, disc_vb0) {
            (None, _) => true,
            (Some(vp), Some(dvb0)) => same_as_dump(vp, dvb0),
            (Some(_), None) => false,
        }
    }
}

/// Resolve initial `vb0_byte_offset` consistently with [`draw_uses_shared_dump_vb0`]: preserve
/// `disc_vb0_byte_offset` when drawing/skinning from the shared dump VB0 (even if explicitly named
/// via `vb0_path` or `skin_rest_vb0`), and zero it for distinct 0-indexed replacement buffers.
fn resolve_draw_vb0_byte_offset(
    vb0_path: Option<&str>,
    skin_weights: Option<&str>,
    skin_rest_vb0: Option<&str>,
    disc_vb0: Option<&Path>,
    disc_vb0_byte_offset: u32,
) -> u32 {
    if draw_uses_shared_dump_vb0(vb0_path, skin_weights, skin_rest_vb0, disc_vb0) {
        disc_vb0_byte_offset
    } else {
        0
    }
}

/// Resolve `DrawIndexed` `base_vertex`: inherit `disc_first_vertex` ONLY when drawing/skinning
/// directly from the shared dump `vb0` (never for 0-indexed replacement `vb0_path` or standalone
/// `skin_rest_vb0`, preventing OOB vertex indexing on shared-buffer dumps, `H02/H-01`).
fn resolve_draw_base_vertex(
    explicit_base_vertex: Option<i32>,
    vb0_path: Option<&str>,
    skin_weights: Option<&str>,
    skin_rest_vb0: Option<&str>,
    disc_vb0: Option<&Path>,
    disc_first_vertex: i32,
) -> i32 {
    explicit_base_vertex.unwrap_or_else(|| {
        if draw_uses_shared_dump_vb0(vb0_path, skin_weights, skin_rest_vb0, disc_vb0) {
            disc_first_vertex
        } else {
            0
        }
    })
}

/// Normalize a path into a canonicalized, lexically cleaned comparison key (case-insensitive on
/// Windows) even when the target file or parent directory does not exist yet.
pub(crate) fn normalized_path_key(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };

    // Lexically collapse `.` and `..` before ancestor canonicalization so `a/../b` matches `b`.
    let mut cleaned = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }

    // Canonicalize the deepest existing ancestor to resolve symlinks/8.3 names/drive casing.
    let mut existing = cleaned.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let resolved = loop {
        if let Ok(canon) = fs::canonicalize(existing) {
            let mut out = canon;
            for seg in tail.into_iter().rev() {
                out.push(seg);
            }
            break out;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                existing = parent;
            }
            _ => break cleaned,
        }
    };

    let mut s = resolved.to_string_lossy().replace('/', "\\");
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        s = format!(r"\\{unc}");
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        s = rest.to_string();
    }
    while s.len() > 3 && s.ends_with('\\') {
        s.pop();
    }
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

fn resolve_scene_depth_func(draws: &[DrawSpec]) -> targets::DepthFunc {
    let mut has_forward = false;
    let mut has_reverse = false;
    for d in draws {
        match d
            .depth_func
            .as_deref()
            .and_then(targets::DepthFunc::from_str_opt)
        {
            Some(targets::DepthFunc::LessEqual | targets::DepthFunc::Less) => has_forward = true,
            Some(targets::DepthFunc::GreaterEqual | targets::DepthFunc::Greater) => {
                has_reverse = true
            }
            _ => {}
        }
    }
    if has_forward {
        if has_reverse {
            eprintln!(
                "[depth] WARNING: scene mixes Forward-Z (LessEqual/Less) and Reverse-Z (GreaterEqual/Greater) draws in one depth pass; clearing depth to 1.0"
            );
        }
        targets::DepthFunc::LessEqual
    } else {
        targets::DepthFunc::GreaterEqual
    }
}

fn estimated_sequence_frame_count(seq: &sequence::SequenceSpec) -> Option<usize> {
    match &seq.motion {
        motion::MotionSpec::KeyPose { frames, fps } => {
            if let (Some(first), Some(last)) = (frames.first(), frames.last()) {
                if fps.is_finite()
                    && *fps > 0.0
                    && first.time_sec.is_finite()
                    && last.time_sec.is_finite()
                    && last.time_sec >= first.time_sec
                {
                    let steps = ((last.time_sec - first.time_sec) * fps - 1e-9)
                        .ceil()
                        .max(0.0) as usize;
                    Some(steps.saturating_add(1))
                } else {
                    Some(frames.len())
                }
            } else {
                Some(0)
            }
        }
        motion::MotionSpec::StaticDump { frames, .. } => Some(*frames),
        motion::MotionSpec::PosePreset { frames, .. } => Some(*frames),
        motion::MotionSpec::Procedural {
            fps, duration_sec, ..
        } if fps.is_finite() && *fps > 0.0 && duration_sec.is_finite() && *duration_sec >= 0.0 => {
            Some((duration_sec * fps).round().max(1.0) as usize)
        }
        motion::MotionSpec::Recorded { max_frames, .. } => *max_frames,
        _ => None,
    }
}

/// Parse `#include "..."` and `#include <...>` directives from HLSL source after stripping
/// `//` line comments and `/* ... */` block comments (preserving quoted strings).
fn parse_hlsl_include_targets(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let mut cleaned = String::with_capacity(source.len());
    let mut i = 0usize;
    let mut in_block_comment = false;
    let mut in_line_comment = false;
    let mut in_string = false;

    while i < bytes.len() {
        if in_line_comment {
            if bytes[i] == b'\n' {
                in_line_comment = false;
                cleaned.push('\n');
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block_comment = false;
                cleaned.push(' ');
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    cleaned.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if in_string {
            let ch = source[i..].chars().next().unwrap();
            cleaned.push(ch);
            if ch == '\\' && i + 1 < bytes.len() {
                let next = source[i + 1..].chars().next().unwrap();
                cleaned.push(next);
                i += 1 + next.len_utf8();
                continue;
            }
            if ch == '"' || ch == '\n' {
                in_string = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            in_block_comment = true;
            i += 2;
            continue;
        }
        let ch = source[i..].chars().next().unwrap();
        if ch == '"' {
            in_string = true;
        }
        cleaned.push(ch);
        i += ch.len_utf8();
    }

    let mut targets = Vec::new();
    for (line_idx, raw_line) in cleaned.lines().enumerate() {
        let mut s = raw_line;
        if line_idx == 0 {
            s = s.strip_prefix('\u{feff}').unwrap_or(s);
        }
        let s = s.trim_start();
        let Some(after_hash) = s.strip_prefix('#') else {
            continue;
        };
        let after_hash = after_hash.trim_start_matches([' ', '\t']);
        let Some(after_inc) = after_hash.strip_prefix("include") else {
            continue;
        };
        // Require boundary after `include` (whitespace, `"`, or `<`).
        let Some(first) = after_inc.chars().next() else {
            continue;
        };
        if !matches!(first, ' ' | '\t' | '"' | '<') {
            continue;
        }
        let rest = after_inc.trim_start_matches([' ', '\t']);
        let target = if let Some(inner) = rest.strip_prefix('"') {
            inner.split_once('"').map(|(t, _)| t)
        } else if let Some(inner) = rest.strip_prefix('<') {
            inner.split_once('>').map(|(t, _)| t)
        } else {
            None
        };
        if let Some(t) = target.map(str::trim).filter(|t| !t.is_empty()) {
            targets.push(t.to_string());
        }
    }
    targets
}

/// Recursively scan transitive `#include "..."` / `<...>` dependencies of `root_hlsl` relative to
/// each including file's parent directory, guarded by canonical path key, NTFS file identity, and
/// a recursion depth cap so cyclic includes always terminate cleanly.
fn collect_hlsl_includes(root_hlsl: &Path) -> Vec<PathBuf> {
    const MAX_HLSL_INCLUDE_DEPTH: usize = 32;
    let mut visited_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut visited_fids: std::collections::HashSet<(u32, u64)> = std::collections::HashSet::new();
    visited_keys.insert(normalized_path_key(root_hlsl));
    if let Some(fid) = output::file_identity_key(root_hlsl) {
        visited_fids.insert(fid);
    }

    let mut out = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root_hlsl.to_path_buf(), 0)];
    while let Some((cur_path, depth)) = stack.pop() {
        if depth >= MAX_HLSL_INCLUDE_DEPTH {
            continue;
        }
        let Ok(src) = fs::read_to_string(&cur_path) else {
            continue;
        };
        let base_dir = cur_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        for inc in parse_hlsl_include_targets(&src) {
            let resolved = base_dir.join(&inc);
            let key = normalized_path_key(&resolved);
            let fid = output::file_identity_key(&resolved);
            if !visited_keys.insert(key) {
                continue;
            }
            out.push(resolved.clone());
            if let Some(id) = fid {
                if !visited_fids.insert(id) {
                    continue;
                }
            }
            if resolved.is_file() {
                stack.push((resolved, depth + 1));
            }
        }
    }
    out
}

fn validate_scene_io_paths(
    loaded: &[(&str, &SceneSpec)],
    cli: &CliOverrides,
    check_missing: bool,
) -> Result<output::ProtectedInputs> {
    let mut missing: Vec<String> = Vec::new();
    let mut collisions: Vec<String> = Vec::new();
    let mode_tag = if check_missing { "--batch" } else { "scene" };

    // Track ALL reserved input files & input directories by both normalized path key AND Windows
    // NTFS/ReFS file identity (`(volume_serial, file_index)`) to catch hardlinks/junctions/subst.
    let mut input_files_key: HashMap<String, String> = HashMap::new();
    let mut input_files_fid: HashMap<(u32, u64), String> = HashMap::new();
    let mut input_file_records: Vec<(String, PathBuf, String, Option<(u32, u64)>)> = Vec::new();
    let mut input_dirs_key: HashMap<String, String> = HashMap::new();
    let mut input_dirs_fid: HashMap<(u32, u64), String> = HashMap::new();
    let mut scanned_post_dirs: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut reserve_input_file =
        |missing: &mut Vec<String>, ctx: String, path: &Path, check_exists: bool| {
            if path.as_os_str().to_string_lossy().trim().is_empty() {
                return;
            }
            if check_exists && !path.is_file() {
                missing.push(format!("{ctx}: file not found '{}'", path.display()));
            }
            let key = normalized_path_key(path);
            let fid = output::file_identity_key(path);
            let is_new_key = !input_files_key.contains_key(&key);
            input_files_key.entry(key.clone()).or_insert_with(|| ctx.clone());
            if let Some(id) = fid {
                input_files_fid.entry(id).or_insert_with(|| ctx.clone());
            }
            if is_new_key {
                input_file_records.push((ctx, path.to_path_buf(), key, fid));
            }
        };

    let mut reserve_input_dir =
        |missing: &mut Vec<String>, ctx: String, path: &Path, check_exists: bool| {
            if path.as_os_str().to_string_lossy().trim().is_empty() {
                return;
            }
            if check_exists && !path.is_dir() {
                missing.push(format!("{ctx}: directory not found '{}'", path.display()));
            }
            let key = normalized_path_key(path);
            let fid = output::file_identity_key(path);
            input_dirs_key.entry(key).or_insert_with(|| ctx.clone());
            if let Some(id) = fid {
                input_dirs_fid.entry(id).or_insert_with(|| ctx);
            }
        };

    if let Some(ref pf) = cli.pose_file {
        reserve_input_file(&mut missing, "--pose-file".to_string(), pf, check_missing);
    }
    if let Some(ref pr) = cli.pose_rig {
        if let sequence::RigSource::Path { path } = rig_source_from_cli(pr) {
            reserve_input_file(
                &mut missing,
                "--pose-rig".to_string(),
                Path::new(&path),
                check_missing,
            );
        }
    }
    if let Some(ref ca) = cli.compare_apmr {
        reserve_input_file(&mut missing, "--compare-apmr".to_string(), ca, check_missing);
    }
    if let Some(ref sd) = cli.shader_dir {
        reserve_input_dir(&mut missing, "--shader-dir".to_string(), sd, check_missing);
    }
    if let Some(ref scd) = cli.shader_cache_dir {
        reserve_input_dir(
            &mut missing,
            "--shader-cache-dir".to_string(),
            scd,
            check_missing,
        );
    }
    if let Some(ref dd) = cli.dlss_dll_dir {
        reserve_input_dir(&mut missing, "--dlss-dir".to_string(), dd, check_missing);
    }

    // Pass 1: Reserve ALL inputs across every scene BEFORE checking any outputs so cross-scene
    // outputs can never alias another scene's inputs either.
    for &(label, scene) in loaded {
        // R3-03: Reject transparent_bg=true with DLAA/DLSS cleanly before GPU/DLSS init.
        let effective_aa = match cli.aa {
            Some(m) => m,
            None => match scene.aa.as_deref() {
                Some(s) => AaMode::parse(s).with_context(|| format!("{label} aa"))?,
                None => AaMode::None,
            },
        };
        validate_transparent_bg_aa(scene.transparent_bg, effective_aa)
            .with_context(|| format!("{label}"))?;

        let scene_shader_dir = cli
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
        let scene_shader_cache_dir = cli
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

        // Reserve the scene JSON file itself (existence already proven if loaded from disk; do not
        // require `is_file()` here because unit tests may pass synthetic labels like `"a.json"`).
        if !label.trim().is_empty() {
            reserve_input_file(
                &mut missing,
                format!("{label} (scene JSON)"),
                Path::new(label),
                false,
            );
        }
        if let Some(ref p) = scene.shader_dir {
            reserve_input_dir(
                &mut missing,
                format!("{label} shader_dir"),
                Path::new(p),
                check_missing,
            );
        }
        if let Some(ref p) = scene.shader_cache_dir {
            reserve_input_dir(
                &mut missing,
                format!("{label} shader_cache_dir"),
                Path::new(p),
                check_missing,
            );
        }
        if let Some(ref p) = scene.dlss_dll_dir {
            reserve_input_dir(
                &mut missing,
                format!("{label} dlss_dll_dir"),
                Path::new(p),
                check_missing,
            );
        }
        for (di, d) in scene.draws.iter().enumerate() {
            let ctx = format!("{label} draws[{di}] ({})", d.draw_id);
            let dump_path = Path::new(&d.dump_dir);
            reserve_input_dir(&mut missing, format!("{ctx}.dump_dir"), dump_path, check_missing);
            let mut disc_vs_hash = String::new();
            let mut disc_ps_hash = String::new();
            if dump_path.is_dir() {
                if let Ok(names) = assets::draw_names(dump_path, &d.draw_id) {
                    for name in names {
                        let fname = name.to_string_lossy();
                        if disc_vs_hash.is_empty() {
                            if let Some(h) = extract_tag(&fname, "-vs=") {
                                disc_vs_hash = h;
                            }
                        }
                        if disc_ps_hash.is_empty() {
                            if let Some(h) = extract_tag(&fname, "-ps=") {
                                disc_ps_hash = h;
                            }
                        }
                        let fpath = dump_path.join(&name);
                        reserve_input_file(
                            &mut missing,
                            format!("{ctx}.dump_file({})", fname),
                            &fpath,
                            false,
                        );
                    }
                }
                // R3-01: Reserve auto-discovered LutBuilder / Bloom / UberPost CB & curve files in dump_dir.
                let dump_key = normalized_path_key(dump_path);
                if scanned_post_dirs.insert(dump_key) {
                    if let Some(post_files) = discover_post_files_in_dump(dump_path) {
                        if let Some((ref name, ref p)) = post_files.lb_cb_path {
                            reserve_input_file(
                                &mut missing,
                                format!("{ctx}.post_lutbuilder_cb({name})"),
                                p,
                                false,
                            );
                        }
                        if let Some((ref name, ref p)) = post_files.ub_cb_path {
                            reserve_input_file(
                                &mut missing,
                                format!("{ctx}.post_uberpost_cb({name})"),
                                p,
                                false,
                            );
                        }
                        if let Some((ref name, ref p)) = post_files.bp_cb_path {
                            reserve_input_file(
                                &mut missing,
                                format!("{ctx}.post_bloom_cb({name})"),
                                p,
                                false,
                            );
                        }
                        for (slot, p) in &post_files.lb_curves {
                            reserve_input_file(
                                &mut missing,
                                format!("{ctx}.post_lut_curve[t{slot}]"),
                                p,
                                false,
                            );
                        }
                    }
                }
            }
            // R3-01: Reserve auto-discovered .bin shaders when explicit vs_bin/ps_bin are omitted.
            if d.vs_bin.is_none() && !disc_vs_hash.is_empty() {
                if let Ok(vs_path) = resolve_shader_bin(
                    None,
                    &scene_shader_dir,
                    scene_shader_cache_dir.as_deref(),
                    &disc_vs_hash,
                    "vs",
                ) {
                    reserve_input_file(
                        &mut missing,
                        format!("{ctx}.auto_vs_bin({disc_vs_hash})"),
                        &vs_path,
                        false,
                    );
                }
            }
            if d.ps_bin.is_none() && !disc_ps_hash.is_empty() {
                if let Ok(ps_path) = resolve_shader_bin(
                    None,
                    &scene_shader_dir,
                    scene_shader_cache_dir.as_deref(),
                    &disc_ps_hash,
                    "ps",
                ) {
                    reserve_input_file(
                        &mut missing,
                        format!("{ctx}.auto_ps_bin({disc_ps_hash})"),
                        &ps_path,
                        false,
                    );
                }
            }
            if let Some(ref p) = d.vs_bin {
                reserve_input_file(&mut missing, format!("{ctx}.vs_bin"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.ps_bin {
                reserve_input_file(&mut missing, format!("{ctx}.ps_bin"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.vb0_path {
                reserve_input_file(&mut missing, format!("{ctx}.vb0_path"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.vb1_path {
                reserve_input_file(&mut missing, format!("{ctx}.vb1_path"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.vb2_path {
                reserve_input_file(&mut missing, format!("{ctx}.vb2_path"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.vb3_path {
                reserve_input_file(&mut missing, format!("{ctx}.vb3_path"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.ib_path {
                reserve_input_file(&mut missing, format!("{ctx}.ib_path"), Path::new(p), check_missing);
            }
            for (slot, p) in &d.tex_overrides {
                reserve_input_file(
                    &mut missing,
                    format!("{ctx}.tex_overrides[{slot}]"),
                    Path::new(p),
                    check_missing,
                );
            }
            if let Some(ref cp) = d.cb2_patch_cs {
                let hlsl_path = Path::new(&cp.hlsl);
                reserve_input_file(
                    &mut missing,
                    format!("{ctx}.cb2_patch_cs.hlsl"),
                    hlsl_path,
                    check_missing,
                );
                for inc in collect_hlsl_includes(hlsl_path) {
                    reserve_input_file(
                        &mut missing,
                        format!("{ctx}.cb2_patch_cs.hlsl (#include '{}')", inc.display()),
                        &inc,
                        false,
                    );
                }
            }
            if let Some(ref p) = d.skin_rest_vb0 {
                reserve_input_file(&mut missing, format!("{ctx}.skin_rest_vb0"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.skin_weights {
                reserve_input_file(&mut missing, format!("{ctx}.skin_weights"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.skin_phys_mask {
                reserve_input_file(&mut missing, format!("{ctx}.skin_phys_mask"), Path::new(p), check_missing);
            }
            if let Some(ref p) = d.skin_cs_hlsl {
                let hlsl_path = Path::new(p);
                reserve_input_file(&mut missing, format!("{ctx}.skin_cs_hlsl"), hlsl_path, check_missing);
                for inc in collect_hlsl_includes(hlsl_path) {
                    reserve_input_file(
                        &mut missing,
                        format!("{ctx}.skin_cs_hlsl (#include '{}')", inc.display()),
                        &inc,
                        false,
                    );
                }
            }
        }
        if let Some(ref pose) = scene.pose {
            if let sequence::RigSource::Path { ref path } = pose.rig {
                reserve_input_file(
                    &mut missing,
                    format!("{label} pose.rig.path"),
                    Path::new(path),
                    check_missing,
                );
            }
            if let Some(ref p) = pose.poses_path {
                reserve_input_file(
                    &mut missing,
                    format!("{label} pose.poses_path"),
                    Path::new(p),
                    check_missing,
                );
            }
            if let Some(ref pcs) = pose.physics_cs {
                let hlsl_path = Path::new(&pcs.pass1_hlsl);
                reserve_input_file(
                    &mut missing,
                    format!("{label} pose.physics_cs.pass1_hlsl"),
                    hlsl_path,
                    check_missing,
                );
                for inc in collect_hlsl_includes(hlsl_path) {
                    reserve_input_file(
                        &mut missing,
                        format!("{label} pose.physics_cs.pass1_hlsl (#include '{}')", inc.display()),
                        &inc,
                        false,
                    );
                }
            }
        }
        if let Some(ref seq) = scene.sequence {
            sequence::validate_sequence_paths(seq, cli.compare_apmr.as_deref())
                .with_context(|| format!("{label} sequence validation"))?;
            if let sequence::RigSource::Path { ref path } = seq.rig {
                reserve_input_file(
                    &mut missing,
                    format!("{label} sequence.rig.path"),
                    Path::new(path),
                    check_missing,
                );
            }
            if let Some(ref pcs) = seq.physics_cs {
                let hlsl_path = Path::new(&pcs.pass1_hlsl);
                reserve_input_file(
                    &mut missing,
                    format!("{label} sequence.physics_cs.pass1_hlsl"),
                    hlsl_path,
                    check_missing,
                );
                for inc in collect_hlsl_includes(hlsl_path) {
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.physics_cs.pass1_hlsl (#include '{}')", inc.display()),
                        &inc,
                        false,
                    );
                }
            }
            if let Some(ref p) = seq.compare_recorded_path {
                reserve_input_file(
                    &mut missing,
                    format!("{label} sequence.compare_recorded_path"),
                    Path::new(p),
                    check_missing,
                );
            }
            match &seq.motion {
                motion::MotionSpec::Recorded { path, .. } => {
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.motion.path"),
                        Path::new(path),
                        check_missing,
                    );
                }
                motion::MotionSpec::KeyPose { frames, .. } => {
                    for (fi, kf) in frames.iter().enumerate() {
                        if let Some(ref p) = kf.palette_path {
                            reserve_input_file(
                                &mut missing,
                                format!("{label} sequence.motion.frames[{fi}].palette_path"),
                                Path::new(p),
                                check_missing,
                            );
                        }
                    }
                }
                motion::MotionSpec::StaticDump { cs_t2_path, .. } => {
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.motion.cs_t2_path"),
                        Path::new(cs_t2_path),
                        check_missing,
                    );
                }
                motion::MotionSpec::GltfClip { gltf_path, .. } => {
                    let gp = Path::new(gltf_path);
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.motion.gltf_path"),
                        gp,
                        check_missing,
                    );
                    for (bi, buf_path) in gltf_motion::external_buffer_paths(gp).into_iter().enumerate() {
                        reserve_input_file(
                            &mut missing,
                            format!("{label} sequence.motion.gltf.buffers[{bi}]"),
                            &buf_path,
                            check_missing,
                        );
                    }
                }
                motion::MotionSpec::GltfJumpSequence { config } => {
                    let gp = Path::new(&config.gltf_path);
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.motion.gltf_path"),
                        gp,
                        check_missing,
                    );
                    for (bi, buf_path) in gltf_motion::external_buffer_paths(gp).into_iter().enumerate() {
                        reserve_input_file(
                            &mut missing,
                            format!("{label} sequence.motion.gltf.buffers[{bi}]"),
                            &buf_path,
                            check_missing,
                        );
                    }
                }
                motion::MotionSpec::PosePreset {
                    poses_path: Some(p),
                    ..
                } => {
                    reserve_input_file(
                        &mut missing,
                        format!("{label} sequence.motion.poses_path"),
                        Path::new(p),
                        check_missing,
                    );
                }
                _ => {}
            }
        }
    }

    // Pass 2: Reserve ALL outputs (base PNGs, derived `_perm_rev` / `_light_*`, `metrics_csv`,
    // `export_palettes_apmr`, sequence `output_dir`, and concrete sequence frame paths) and reject
    // any collision against an input OR another output by path key OR Windows file identity.
    let mut seen_files_key: HashMap<String, (usize, String)> = HashMap::new();
    let mut seen_files_fid: HashMap<(u32, u64), (usize, String)> = HashMap::new();
    let mut seen_seq_dirs_key: HashMap<String, (usize, String)> = HashMap::new();
    let mut seen_seq_dirs_fid: HashMap<(u32, u64), (usize, String)> = HashMap::new();
    // (scene_idx, desc, path, norm_key, fid, is_seq_frame)
    let mut file_records: Vec<(usize, String, PathBuf, String, Option<(u32, u64)>, bool)> =
        Vec::new();
    // (scene_idx, desc, dir_key, dir_fid, seq)
    let mut seq_dir_records: Vec<(
        usize,
        String,
        String,
        Option<(u32, u64)>,
        &sequence::SequenceSpec,
    )> = Vec::new();

    let mut reserve_output_file = |collisions: &mut Vec<String>,
                                   scene_idx: usize,
                                   desc: String,
                                   path: &Path,
                                   is_seq_frame: bool| {
        let key = normalized_path_key(path);
        let fid = output::file_identity_key(path);

        if let Some(in_desc) = input_files_key.get(&key) {
            collisions.push(format!(
                "{desc} aliases input {in_desc} at '{}'",
                path.display()
            ));
            return;
        }
        if let Some(id) = fid {
            if let Some(in_desc) = input_files_fid.get(&id) {
                collisions.push(format!(
                    "{desc} aliases input {in_desc} (same file identity) at '{}'",
                    path.display()
                ));
                return;
            }
        }
        if let Some(in_dir) = input_dirs_key.get(&key) {
            collisions.push(format!(
                "{desc} aliases input directory {in_dir} at '{}'",
                path.display()
            ));
            return;
        }
        if let Some(id) = fid {
            if let Some(in_dir) = input_dirs_fid.get(&id) {
                collisions.push(format!(
                    "{desc} aliases input directory {in_dir} (same file identity) at '{}'",
                    path.display()
                ));
                return;
            }
        }
        if let Some((_, prev_desc)) = seen_files_key.get(&key) {
            collisions.push(format!(
                "{desc} collides with {prev_desc} at '{}'",
                path.display()
            ));
            return;
        }
        if let Some(id) = fid {
            if let Some((_, prev_desc)) = seen_files_fid.get(&id) {
                collisions.push(format!(
                    "{desc} collides with {prev_desc} (same file identity) at '{}'",
                    path.display()
                ));
                return;
            }
        }

        seen_files_key.insert(key.clone(), (scene_idx, desc.clone()));
        if let Some(id) = fid {
            seen_files_fid.insert(id, (scene_idx, desc.clone()));
        }
        file_records.push((
            scene_idx,
            desc,
            path.to_path_buf(),
            key,
            fid,
            is_seq_frame,
        ));
    };

    for (scene_idx, &(label, scene)) in loaded.iter().enumerate() {
        if let Some(ref seq) = scene.sequence {
            if !seq.output_dir.trim().is_empty() {
                let dir_path = Path::new(&seq.output_dir);
                let dir_key = normalized_path_key(dir_path);
                let dir_fid = output::file_identity_key(dir_path);
                let desc = format!("{label} sequence.output_dir");
                if let Some(in_desc) = input_files_key.get(&dir_key) {
                    collisions.push(format!(
                        "{desc} aliases input file {in_desc} at '{}'",
                        seq.output_dir
                    ));
                } else if let Some(id) = dir_fid {
                    if let Some(in_desc) = input_files_fid.get(&id) {
                        collisions.push(format!(
                            "{desc} aliases input file {in_desc} (same file identity) at '{}'",
                            seq.output_dir
                        ));
                    }
                }
                if let Some((_, prev_desc)) = seen_seq_dirs_key.get(&dir_key) {
                    collisions.push(format!(
                        "{desc} collides with {prev_desc} at '{}'",
                        seq.output_dir
                    ));
                } else if let Some(id) = dir_fid {
                    if let Some((_, prev_desc)) = seen_seq_dirs_fid.get(&id) {
                        collisions.push(format!(
                            "{desc} collides with {prev_desc} (same file identity) at '{}'",
                            seq.output_dir
                        ));
                    } else {
                        seen_seq_dirs_key.insert(dir_key.clone(), (scene_idx, desc.clone()));
                        seen_seq_dirs_fid.insert(id, (scene_idx, desc.clone()));
                    }
                } else {
                    seen_seq_dirs_key.insert(dir_key.clone(), (scene_idx, desc.clone()));
                }
                seq_dir_records.push((scene_idx, desc, dir_key, dir_fid, seq));

                // Reserve concrete sequence frame paths so existing hardlinked frame targets or
                // direct path aliases against inputs/metrics_csv/export_palettes_apmr are caught.
                let step = seq.frame_step.max(1);
                let max_n = seq.max_render_frames.unwrap_or(usize::MAX);
                let sample_count = estimated_sequence_frame_count(seq)
                    .map(|total| total.div_ceil(step).min(max_n).min(4096))
                    .unwrap_or_else(|| max_n.min(16));
                for k in 0..sample_count {
                    let fi = k.saturating_mul(step);
                    let fname = sequence::format_frame_name(&seq.frame_pattern, fi)?;
                    if fname.contains('/') || fname.contains('\\') || fname == "." || fname == ".." {
                        collisions.push(format!(
                            "{label} sequence.frame_pattern '{}' escapes output_dir via '{}'",
                            seq.frame_pattern, fname
                        ));
                        break;
                    }
                    let frame_path = dir_path.join(&fname);
                    reserve_output_file(
                        &mut collisions,
                        scene_idx,
                        format!("{label} sequence frame[{fi}] ({fname})"),
                        &frame_path,
                        true,
                    );
                }
            }
            if let Some(ref p) = seq.metrics_csv {
                if !p.trim().is_empty() {
                    reserve_output_file(
                        &mut collisions,
                        scene_idx,
                        format!("{label} sequence.metrics_csv"),
                        Path::new(p),
                        false,
                    );
                }
            }
            if let Some(ref p) = seq.export_palettes_apmr {
                if !p.trim().is_empty() {
                    reserve_output_file(
                        &mut collisions,
                        scene_idx,
                        format!("{label} sequence.export_palettes_apmr"),
                        Path::new(p),
                        false,
                    );
                }
            }
        } else if !scene.output_png.trim().is_empty() {
            let base = Path::new(&scene.output_png);
            reserve_output_file(
                &mut collisions,
                scene_idx,
                format!("{label} output_png"),
                base,
                false,
            );
            if cli.permute_draws {
                let perm = suffix_png_path(base, "_perm_rev");
                reserve_output_file(
                    &mut collisions,
                    scene_idx,
                    format!("{label} --permute-draws (_perm_rev)"),
                    &perm,
                    false,
                );
            }
            if cli.lighting_sweep {
                for tag in ["day", "night", "indoor"] {
                    let var = suffix_png_path(base, &format!("_light_{tag}"));
                    reserve_output_file(
                        &mut collisions,
                        scene_idx,
                        format!("{label} --lighting-sweep (_light_{tag})"),
                        &var,
                        false,
                    );
                }
            }
        }
    }

    // Pass 3: Check sequence `output_dir` collisions:
    // - Cross-scene: any output file from another scene writing inside `output_dir`.
    // - Same-scene: any non-frame output (`metrics_csv`, `export_palettes_apmr`) equaling
    //   `output_dir` itself OR directly inside `output_dir` with a filename matching `frame_pattern`.
    // - Inputs: any reserved input file directly inside `output_dir` whose filename matches
    //   `frame_pattern` (for arbitrary frame indices beyond the concrete sample count).
    let parent_matches_dir =
        |file_path: &Path, dir_key: &str, dir_fid: Option<(u32, u64)>| -> bool {
            let Some(parent) = file_path.parent() else {
                return false;
            };
            if parent.as_os_str().is_empty() {
                return false;
            }
            if normalized_path_key(parent) == dir_key {
                return true;
            }
            if let (Some(df), Some(pf)) = (dir_fid, output::file_identity_key(parent)) {
                return df == pf;
            }
            false
        };

    for (dir_scene_idx, dir_desc, dir_key, dir_fid, seq) in &seq_dir_records {
        let dir_prefix = format!("{dir_key}\\");
        for (file_scene_idx, file_desc, file_path, file_key, file_fid, is_seq_frame) in
            &file_records
        {
            if file_key == dir_key
                || (dir_fid.is_some() && *dir_fid == *file_fid)
            {
                collisions.push(format!(
                    "{file_desc} collides with directory {dir_desc} ('{file_key}')"
                ));
                continue;
            }
            if file_scene_idx != dir_scene_idx {
                if file_key.starts_with(&dir_prefix)
                    || parent_matches_dir(file_path, dir_key, *dir_fid)
                {
                    collisions.push(format!(
                        "{file_desc} writes inside {dir_desc} ('{file_key}')"
                    ));
                }
            } else if !is_seq_frame && sequence::path_matches_sequence_frame(seq, file_path)? {
                collisions.push(format!(
                    "{file_desc} collides with {dir_desc} frame_pattern '{}' ('{}')",
                    seq.frame_pattern,
                    file_path.display()
                ));
            }
        }

        for (in_desc, in_path, _in_key, _in_fid) in &input_file_records {
            if sequence::path_matches_sequence_frame(seq, in_path)? {
                collisions.push(format!(
                    "{dir_desc} frame_pattern '{}' collides with input {in_desc} ('{}')",
                    seq.frame_pattern,
                    in_path.display()
                ));
            }
        }
    }

    if !missing.is_empty() {
        bail!(
            "{mode_tag} pre-flight input check failed ({} missing input(s)):\n  - {}",
            missing.len(),
            missing.join("\n  - ")
        );
    }
    if !collisions.is_empty() {
        bail!(
            "{mode_tag} pre-flight output collision check failed ({} collision(s)):\n  - {}",
            collisions.len(),
            collisions.join("\n  - ")
        );
    }
    let mut planned_output_fids: HashMap<(u32, u64), (String, String)> = HashMap::new();
    for (_, desc, _, key, fid, _) in file_records {
        if let Some(id) = fid {
            planned_output_fids.entry(id).or_insert((key, desc));
        }
    }
    Ok(output::ProtectedInputs::new(
        input_files_key,
        input_files_fid,
        input_dirs_key,
        input_dirs_fid,
        planned_output_fids,
    ))
}

#[cfg(test)]
fn preflight_batch_inputs(loaded: &[(String, SceneSpec)], cli: &CliOverrides) -> Result<()> {
    let refs: Vec<(&str, &SceneSpec)> = loaded.iter().map(|(l, s)| (l.as_str(), s)).collect();
    validate_scene_io_paths(&refs, cli, true)?;
    Ok(())
}

fn load_and_preflight_scenes(
    cli: &CliOverrides,
) -> Result<(Vec<(String, SceneSpec)>, output::ProtectedInputs)> {
    let mut loaded = Vec::with_capacity(cli.scenes.len());
    for spec_path in &cli.scenes {
        let scene = load_scene_spec(spec_path, cli)?;
        loaded.push((spec_path.clone(), scene));
    }
    let refs: Vec<(&str, &SceneSpec)> = loaded.iter().map(|(l, s)| (l.as_str(), s)).collect();
    let protected = validate_scene_io_paths(&refs, cli, cli.batch)?;
    Ok((loaded, protected))
}

fn main() -> Result<()> {
    let cli = parse_cli()?;
    if cli.dump_schema {
        println!("{}", dump_schema_json());
        return Ok(());
    }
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

    // R3-01: Preload & run cross-scene `validate_scene_io_paths` for ALL CLI invocations (single,
    // multi-scene without `--batch`, and `--batch`) so all positional scene JSONs, inputs, and
    // outputs are reserved upfront before scene 0 initializes the GPU or writes any file.
    let (mut preloaded_scenes, protected_inputs) = load_and_preflight_scenes(&cli)?;

    let mut batch = Batch {
        protected: std::sync::Arc::new(protected_inputs),
        ..Default::default()
    };
    let mut renderer = None;
    let mut dlss_ctx: Option<NgxDlssContext> = None;
    let started_all = std::time::Instant::now();
    let result = (|| -> Result<()> {
        let scene_count = preloaded_scenes.len();
        for idx in 0..scene_count {
            let mut scene = std::mem::replace(
                &mut preloaded_scenes[idx].1,
                SceneSpec {
                    shader_dir: None,
                    shader_cache_dir: None,
                    width: default_w(),
                    height: default_h(),
                    clear_color: default_clear(),
                    clear_color_srgb: None,
                    transparent_bg: false,
                    tonemap: default_tonemap(),
                    exposure: default_exposure(),
                    bloom: None,
                    shadow_mode: default_shadow_mode(),
                    shadow_cmp: default_shadow_cmp(),
                    flip_y_output: false,
                    aa: None,
                    dlss_dll_dir: None,
                    dlss_preset: None,
                    dlss_auto_exposure: None,
                    dlss_jitter_sign: None,
                    temporal_frames: None,
                    camera: None,
                    lighting: None,
                    draws: Vec::new(),
                    output_png: String::new(),
                    pose: None,
                    sequence: None,
                },
            );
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
            dx.evict_caches_if_over_budget(256 * 1024 * 1024);
            render_scene(dx, &mut dlss_ctx, &mut scene, &cli, &mut batch)?;
            dx.finish_first_scene();
            dx.evict_caches_if_over_budget(256 * 1024 * 1024);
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
    // Apply sRGB [0..255] clear_color_srgb override if provided (calibration probes & clean backgrounds).
    if let Some([r, g, b]) = scene.clear_color_srgb {
        scene.clear_color = [
            srgb_u8_to_linear(r),
            srgb_u8_to_linear(g),
            srgb_u8_to_linear(b),
            1.0,
        ];
    }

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
                seq.use_pose_camera || cli.pose_camera,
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
            let ortho_height = scene.camera.as_ref().and_then(|c| c.ortho_height);
            scene.camera = Some(CameraSpec {
                target_local: hint.target_local,
                yaw_deg: hint.yaw_deg,
                pitch_deg: hint.pitch_deg,
                distance: hint.distance,
                fov_deg: hint.fov_deg,
                sun_yaw_offset_deg,
                roll_deg,
                ortho_height,
                reverse_z: None,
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
    let shadow_mode =
        resolve_effective_shadow_mode(requested_shadow_mode, scene, lighting_preset, false);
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
    validate_transparent_bg_aa(scene.transparent_bg, aa_mode)?;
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
    let dlss_auto_exposure = cli.dlss_auto_exposure.or(scene.dlss_auto_exposure);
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
            let norm_dir = |p: &Path| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            if dlss_ctx
                .as_ref()
                .map(|c| norm_dir(c.dll_dir()) != norm_dir(&dlss_dll_dir))
                .unwrap_or(false)
            {
                *dlss_ctx = None;
            }
            if dlss_ctx.is_none() {
                let log_dir = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.join("ngx_logs")))
                    .unwrap_or_else(|| std::env::temp_dir().join("apmi_ngx_logs"));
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
    let scene_depth_func = resolve_scene_depth_func(&scene.draws);
    let scene_reverse_z = scene_depth_func.is_reverse_z();
    let clear_depth = scene_depth_func.default_clear_depth();
    if let Some(ref mut cam) = scene.camera {
        cam.reverse_z = Some(scene_reverse_z);
    }

    {
        let targets::Targets {
            rt0_tex,
            rtv0,
            rt0_srv,
            ds_tex,
            dsv,
            dss,
            ..
        } = targets::Targets::acquire_with_depth_func(
            dx,
            render_w,
            render_h,
            scene_uses_stencil,
            scene_depth_func,
        )?;

        // C1: Couple `lit_shadow_srv` value to `shadow_cmp` so `"lit"` is ALWAYS 100% lit under both "le" and "ge"!
        let (lit_shadow_val, cmp_samp) = match shadow_cmp {
            ShadowCmp::Le => (65535u16, dx.samp_cmp_le.clone()),
            ShadowCmp::Ge => (0u16, dx.samp_cmp_ge.clone()),
        };
        let lit_shadow_srv = dx.create_1x1_r16_srv(lit_shadow_val)?;

        // M21: Explicit --mip-bias or negative MipLODBias when DLSS upscales from lower internal resolution
        let auto_mip_bias = if render_w < out_w || render_h < out_h {
            let rx = (render_w as f32) / (out_w as f32);
            let ry = (render_h as f32) / (out_h as f32);
            rx.min(ry).log2() - 0.5
        } else {
            0.0
        };
        let mip_bias = cli.mip_bias.unwrap_or(auto_mip_bias);
        let wrap_samp = if mip_bias.abs() > 1e-4 {
            dx.create_wrap_sampler_biased(mip_bias)?
        } else {
            dx.samp_wrap.clone()
        };
        let clamp_samp = if mip_bias.abs() > 1e-4 {
            dx.create_clamp_sampler_biased(mip_bias)?
        } else {
            dx.samp_clamp.clone()
        };

        let (mut prepared, max_ps_srvs, max_vs_srvs) = prepare_draws(
            dx,
            batch,
            scene,
            &shader_dir,
            shader_cache_dir.as_deref(),
            lighting_preset,
            shadow_mode,
            shadow_cmp,
            scene_depth_func,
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
        // Finish before a sequence, variant passes, incompatible resources, or CPU fallback.
        let has_variants = cli.permute_draws || cli.lighting_sweep;
        let overlap = cli.batch
            && !has_variants
            && scene.sequence.is_none()
            && resolver.is_some()
            && post.is_some();
        let reuse = overlap && batch.output.as_ref().is_some_and(|old|
            old.resolver.as_ref().zip(resolver.as_ref())
                .is_some_and(|(a,b)| std::rc::Rc::ptr_eq(a,b)));
        if !reuse { batch.finish(dx)?; }
        let burst = overlap || scene.sequence.as_ref().is_some_and(|s| s.max_render_frames != Some(1));
        // The batch owns the queue even during submission. An early return can
        // never drop a previous scene's pending readbacks before main drains them.
        let output = match &mut batch.output {
            Some(active) => {
                // Reuse requires the very same resolver. Post settings and targets can vary.
                active.post = post;
                active.pose_done = None;
                active.clear_depth = clear_depth;
                active.reverse_z = scene_reverse_z;
                active.shadow_cmp = shadow_cmp;
                active.rt0_srv = rt0_srv.clone();
                active.bloom_scale = bloom_scale;
                active.requested_shadow_mode = requested_shadow_mode;
                active.base_shadow_mode = shadow_mode;
                active.lit_shadow_srv = lit_shadow_srv.clone();
                active.protected = batch.protected.clone();
                active
            }
            None => batch.output.insert(FrameOutput {
                post,
                resolver,
                queue: output::Queue::new(
                    out_w,
                    out_h,
                    burst,
                    cli.compact_png,
                    cli.profile,
                    batch.protected.clone(),
                )?,
                profile: cli.profile,
                pose_done: None,
                clear_depth,
                reverse_z: scene_reverse_z,
                shadow_cmp,
                rt0_srv: rt0_srv.clone(),
                bloom_scale,
                requested_shadow_mode,
                base_shadow_mode: shadow_mode,
                lit_shadow_srv: lit_shadow_srv.clone(),
                protected: batch.protected.clone(),
                dlss_scratch: None,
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
            render_static_or_pose_outputs(
                dx,
                dlss_ctx,
                scene,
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
                false,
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

struct DlssScratch {
    render_w: u32,
    render_h: u32,
    out_w: u32,
    out_h: u32,
    mv_tex: ID3D11Texture2D,
    #[allow(dead_code)]
    mv_rtv: ID3D11RenderTargetView,
    dlss_out: ID3D11Texture2D,
}

pub(crate) struct FrameOutput {
    post: Option<IngamePostParams>,
    resolver: Option<std::rc::Rc<resolve::Resolver>>,
    queue: output::Queue,
    profile: bool,
    pose_done: Option<String>,
    clear_depth: f32,
    reverse_z: bool,
    shadow_cmp: ShadowCmp,
    rt0_srv: ID3D11ShaderResourceView,
    bloom_scale: f32,
    requested_shadow_mode: ShadowMode,
    base_shadow_mode: ShadowMode,
    lit_shadow_srv: ID3D11ShaderResourceView,
    pub(crate) protected: std::sync::Arc<output::ProtectedInputs>,
    dlss_scratch: Option<DlssScratch>,
}

fn suffix_png_path(path: &Path, suffix: &str) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png");
    let name = format!("{stem}{suffix}.{ext}");
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

fn decode_png_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let bytes = fs::read(path).with_context(|| format!("read PNG {}", path.display()))?;
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .with_context(|| format!("decode PNG header {}", path.display()))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .with_context(|| format!("decode PNG frame {}", path.display()))?;
    buf.truncate(info.buffer_size());
    Ok((info.width, info.height, buf))
}

fn compare_png_rgb_diff(a_path: &Path, b_path: &Path) -> Result<(usize, usize, u8)> {
    let (wa, ha, pa) = decode_png_rgba(a_path)?;
    let (wb, hb, pb) = decode_png_rgba(b_path)?;
    if (wa, ha) != (wb, hb) || pa.len() != pb.len() {
        bail!(
            "PNG diff dimension mismatch: {} ({wa}x{ha}) vs {} ({wb}x{hb})",
            a_path.display(),
            b_path.display()
        );
    }
    let total_px = (wa as usize) * (ha as usize);
    let mut diff_px = 0usize;
    let mut max_rgb = 0u8;
    for (ca, cb) in pa.chunks_exact(4).zip(pb.chunks_exact(4)) {
        let dr = ca[0].abs_diff(cb[0]);
        let dg = ca[1].abs_diff(cb[1]);
        let db = ca[2].abs_diff(cb[2]);
        let m = dr.max(dg).max(db);
        if m > 0 {
            diff_px += 1;
            max_rgb = max_rgb.max(m);
        }
    }
    Ok((diff_px, total_px, max_rgb))
}

fn overlay_camera_cb0_regs(dst: &mut [u8], src: &[u8], light_base: Option<usize>) {
    let copy_regs = |dst: &mut [u8], src: &[u8], start_reg: usize, count: usize| {
        let s = start_reg * 16;
        let e = (start_reg + count) * 16;
        if e <= dst.len() && e <= src.len() {
            dst[s..e].copy_from_slice(&src[s..e]);
        }
    };
    copy_regs(dst, src, 5, 1);
    copy_regs(dst, src, 9, 2);
    copy_regs(dst, src, 48, 12);
    copy_regs(dst, src, 73, 4);
    if light_base != Some(2769) {
        copy_regs(dst, src, 2849, 4);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_static_or_pose_outputs(
    dx: &mut Dx11Renderer,
    dlss_ctx: &mut Option<NgxDlssContext>,
    scene: &SceneSpec,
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
    is_pose_scene: bool,
) -> Result<()> {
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

    if cli.permute_draws {
        let opaque_indices: Vec<usize> = prepared
            .iter()
            .enumerate()
            .filter_map(|(i, d)| d.is_opaque.then_some(i))
            .collect();
        if opaque_indices.len() >= 2 {
            output.queue.finish(dx, output.resolver.as_deref())?;
            let n = opaque_indices.len();
            for i in 0..(n / 2) {
                prepared.swap(opaque_indices[i], opaque_indices[n - 1 - i]);
            }
            let perm_path = suffix_png_path(output_png, "_perm_rev");
            let res = render_prepared_frame_to_png(
                dx,
                dlss_ctx,
                scene,
                &perm_path,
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
            );
            // Always restore original draw order before returning or running subsequent variants.
            for i in 0..(n / 2) {
                prepared.swap(opaque_indices[i], opaque_indices[n - 1 - i]);
            }
            res?;
            output.queue.finish(dx, output.resolver.as_deref())?;
            let (diff_px, total_px, max_rgb_diff) = compare_png_rgb_diff(output_png, &perm_path)?;
            println!(
                "PERMUTE_DRAWS {} vs {}: opaque_draws={} diff_px={} ({:.3}%) max_rgb_diff={}",
                output_png.display(),
                perm_path.display(),
                n,
                diff_px,
                100.0 * (diff_px as f64) / (total_px.max(1) as f64),
                max_rgb_diff
            );
        } else {
            eprintln!(
                "[permute-draws] skipped for {}: need >= 2 opaque draws (found {})",
                output_png.display(),
                opaque_indices.len()
            );
        }
    }

    if cli.lighting_sweep {
        output.queue.finish(dx, output.resolver.as_deref())?;
        let orig_ps_cb0: Vec<Option<Vec<u8>>> =
            prepared.iter().map(|d| d.ps_cb0_base.clone()).collect();
        let orig_ps_srvs: Vec<Vec<Option<ID3D11ShaderResourceView>>> =
            prepared.iter().map(|d| d.ps_srvs.clone()).collect();
        let orig_post = output.post.clone();
        let effective_flip_y = scene.flip_y_output ^ scene.camera.is_some();

        let sweep_res = (|| -> Result<()> {
            for (tag, preset) in [
                ("day", LightingPreset::Day),
                ("night", LightingPreset::Night),
                ("indoor", LightingPreset::Indoor),
            ] {
                let sweep_light = LightingSpec {
                    preset: Some(tag.to_string()),
                    follow_camera: Some(false),
                    head_forward: scene.lighting.as_ref().and_then(|l| l.head_forward),
                    head_right: scene.lighting.as_ref().and_then(|l| l.head_right),
                    ..Default::default()
                };
                // H-03/CB-06/M04: Recompute shadow policy per swept variant so `shadow_mode: "auto"`
                // switches to `ShadowMode::Lit` and rebinds shadow SRVs instead of keeping stale dump cascades.
                let variant_shadow_mode = resolve_effective_shadow_mode(
                    output.requested_shadow_mode,
                    scene,
                    Some(preset),
                    true,
                );
                let rebind_lit_shadows = variant_shadow_mode == ShadowMode::Lit
                    && output.base_shadow_mode != ShadowMode::Lit;

                for ((d, orig_cb), draw_spec) in prepared
                    .iter_mut()
                    .zip(&orig_ps_cb0)
                    .zip(&scene.draws)
                {
                    if let Some(ref raw) = d.ps_cb0_raw {
                        let cb1 = d.vs_cb1_base.as_deref().unwrap_or(&[]);
                        let mut patched = patch_cb0_lighting(
                            raw,
                            cb1,
                            scene.camera.as_ref(),
                            &sweep_light,
                            Some(preset),
                            &d.ps_refl,
                        );
                        if let Some(ref orig) = orig_cb {
                            if scene.camera.is_some() && d.ps_cb0_has_camera {
                                overlay_camera_cb0_regs(&mut patched, orig, d.light_base);
                            }
                            if is_pose_scene
                                && d.uses_head_basis
                                && orig.len() >= 2705 * 16
                                && patched.len() >= 2705 * 16
                            {
                                patched[2703 * 16..2705 * 16]
                                    .copy_from_slice(&orig[2703 * 16..2705 * 16]);
                            }
                        }
                        d.ps_cb0_base = Some(patched);
                    }
                    if rebind_lit_shadows && d.ps_refl.shadow_tex_slots != 0 {
                        let max_slot = d.ps_srvs.len().min(32);
                        for slot in 0..max_slot {
                            let bit = 1u32 << slot;
                            if (d.ps_refl.shadow_tex_slots & bit) == 0
                                || draw_spec.tex_overrides.contains_key(&(slot as u32))
                            {
                                continue;
                            }
                            let mut srv = output.lit_shadow_srv.clone();
                            if (d.ps_refl.array_tex_slots & bit) != 0 {
                                srv = dx.ensure_array_srv(&srv)?;
                            } else if (d.ps_refl.cube_tex_slots & bit) != 0 {
                                srv = dx.ensure_cube_srv(&srv, lit_shadow_cube_rgba(output.shadow_cmp))?;
                            }
                            d.ps_srvs[slot] = Some(srv);
                        }
                    }
                }
                if tonemap_mode == TonemapMode::Ingame {
                    output.post = Some(build_preset_post_params(
                        preset,
                        scene.exposure,
                        output.bloom_scale,
                        effective_flip_y,
                    ));
                }
                let variant_path = suffix_png_path(output_png, &format!("_light_{tag}"));
                render_prepared_frame_to_png(
                    dx,
                    dlss_ctx,
                    scene,
                    &variant_path,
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
            }
            output.queue.finish(dx, output.resolver.as_deref())?;
            Ok(())
        })();

        for ((d, orig_cb), orig_srvs) in prepared
            .iter_mut()
            .zip(orig_ps_cb0)
            .zip(orig_ps_srvs)
        {
            d.ps_cb0_base = orig_cb;
            d.ps_srvs = orig_srvs;
        }
        output.post = orig_post;
        sweep_res?;
    }

    Ok(())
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
    prepared: &[PreparedDraw],
    max_ps_srvs: usize,
    max_vs_srvs: usize,
) -> Result<()> {
    unsafe {
        let started = std::time::Instant::now();
        let gpu = output.resolver.as_deref();
        let empty_ps_srvs: Vec<Option<ID3D11ShaderResourceView>> = vec![None; max_ps_srvs];
        let empty_vs_srvs: Vec<Option<ID3D11ShaderResourceView>> = vec![None; max_vs_srvs];
        let zero_base_jitter = !matches!(aa_mode, AaMode::None);
        let clear_depth = output.clear_depth;
        let reverse_z = output.reverse_z;
        let rt0_srv = output.rt0_srv.clone();

        // Execute selected AA pipeline to produce final Linear HDR + foreground coverage at (out_w, out_h).
        // `AaMode::None` preserves dump cb0[50].xy (`zero_base_jitter = false`); AA modes zero base jitter.
        let cpu_hdr: Option<Vec<[f32; 4]>> = match aa_mode {
            AaMode::None | AaMode::Ssaa2x | AaMode::Ssaa4x => {
                execute_render_pass(
                    dx,
                    rt0_tex,
                    rtv0,
                    &rt0_srv,
                    dsv,
                    dss,
                    clamp_samp,
                    &scene.clear_color,
                    clear_depth,
                    scene_uses_stencil,
                    scene.transparent_bg,
                    render_w,
                    render_h,
                    prepared,
                    0.0,
                    0.0,
                    zero_base_jitter,
                )?;
                if let Some(pass) = gpu {
                    pass.sample(dx, rt0_tex, scene, 0, 1)?;
                    None
                } else {
                    let hi = readback_hdr_rgba_with_alpha(
                        dx,
                        rt0_tex,
                        render_w,
                        render_h,
                        &scene.clear_color,
                        scene.transparent_bg,
                    )?;
                    Some(if aa_mode == AaMode::None {
                        hi
                    } else {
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
                        rt0_tex,
                        rtv0,
                        &rt0_srv,
                        dsv,
                        dss,
                        clamp_samp,
                        &scene.clear_color,
                        clear_depth,
                        scene_uses_stencil,
                        scene.transparent_bg,
                        render_w,
                        render_h,
                        prepared,
                        jx,
                        jy,
                        zero_base_jitter,
                    )?;
                    if let Some(pass) = gpu {
                        pass.sample(dx, rt0_tex, scene, f, n)?;
                        continue;
                    }
                    let frame = readback_hdr_rgba_with_alpha(
                        dx,
                        rt0_tex,
                        render_w,
                        render_h,
                        &scene.clear_color,
                        scene.transparent_bg,
                    )?;
                    // Karis luminance weighting on sanitized non-negative finite HDR
                    for (i, c) in frame.iter().enumerate() {
                        let r = sanitize_hdr(c[0]) as f64;
                        let g = sanitize_hdr(c[1]) as f64;
                        let b = sanitize_hdr(c[2]) as f64;
                        let a = (c[3].clamp(0.0, 1.0)) as f64;
                        if scene.transparent_bg {
                            let (sr, sg, sb) = if a > 1e-5 {
                                (r / a, g / a, b / a)
                            } else {
                                (0.0, 0.0, 0.0)
                            };
                            let luma = (0.2126 * sr + 0.7152 * sg + 0.0722 * sb).max(0.0);
                            let kw = 1.0 / (1.0 + luma);
                            accum[i][0] += r * kw;
                            accum[i][1] += g * kw;
                            accum[i][2] += b * kw;
                            w_sum[i] += a * kw;
                            cov_sum[i] += a;
                        } else {
                            let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
                            let kw = 1.0 / (1.0 + luma);
                            accum[i][0] += r * kw;
                            accum[i][1] += g * kw;
                            accum[i][2] += b * kw;
                            cov_sum[i] += a;
                            w_sum[i] += kw;
                        }
                    }
                }
                let inv_n = 1.0 / (n as f64);
                gpu.is_none().then(|| {
                    accum
                        .into_iter()
                        .zip(w_sum)
                        .zip(cov_sum)
                        .map(|((a, ws), cs)| {
                            let final_a = (cs * inv_n).clamp(0.0, 1.0);
                            if scene.transparent_bg {
                                let scale = if ws > 1e-12 { final_a / ws } else { 0.0 };
                                [
                                    (a[0] * scale) as f32,
                                    (a[1] * scale) as f32,
                                    (a[2] * scale) as f32,
                                    final_a as f32,
                                ]
                            } else {
                                let inv = if ws > 1e-12 { 1.0 / ws } else { 0.0 };
                                [
                                    (a[0] * inv) as f32,
                                    (a[1] * inv) as f32,
                                    (a[2] * inv) as f32,
                                    final_a as f32,
                                ]
                            }
                        })
                        .collect()
                })
            }
            AaMode::Dlss(quality) => {
                // Reuse cached zero-MV & DLSS output textures across frames when dimensions match.
                let need_alloc = !matches!(
                    output.dlss_scratch,
                    Some(ref s)
                        if s.render_w == render_w
                            && s.render_h == render_h
                            && s.out_w == out_w
                            && s.out_h == out_h
                );
                if need_alloc {
                    output.dlss_scratch = None;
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
                        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0)
                            as u32,
                        ..Default::default()
                    };
                    let mut mv_tex = None;
                    dx.device.CreateTexture2D(&mv_desc, None, Some(&mut mv_tex))?;
                    let mv_tex = mv_tex.unwrap();
                    let mut mv_rtv = None;
                    dx.device
                        .CreateRenderTargetView(&mv_tex, None, Some(&mut mv_rtv))?;
                    let mv_rtv = mv_rtv.unwrap();
                    dx.ctx
                        .ClearRenderTargetView(&mv_rtv, &[0.0, 0.0, 0.0, 0.0]);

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

                    output.dlss_scratch = Some(DlssScratch {
                        render_w,
                        render_h,
                        out_w,
                        out_h,
                        mv_tex,
                        mv_rtv,
                        dlss_out,
                    });
                }
                let scratch = output.dlss_scratch.as_ref().unwrap();
                let mv_tex = scratch.mv_tex.clone();
                let dlss_out = scratch.dlss_out.clone();

                let dlss = dlss_ctx.as_mut().unwrap();
                let feature = std::time::Instant::now();
                dlss.ensure_feature_with_exposure(
                    &dx.ctx,
                    render_w,
                    render_h,
                    out_w,
                    out_h,
                    quality,
                    dlss_preset,
                    dlss_auto_exposure,
                    scene.exposure,
                    reverse_z,
                )?;
                if output.profile {
                    eprintln!("PROFILE ngx_feature_ms={:.3}", feature.elapsed().as_secs_f64() * 1000.0);
                }

                for f in 0..temporal_frames {
                    let jx = halton(f + 1, 2) - 0.5;
                    let jy = halton(f + 1, 3) - 0.5;
                    execute_render_pass(
                        dx,
                        rt0_tex,
                        rtv0,
                        &rt0_srv,
                        dsv,
                        dss,
                        clamp_samp,
                        &scene.clear_color,
                        clear_depth,
                        scene_uses_stencil,
                        scene.transparent_bg,
                        render_w,
                        render_h,
                        prepared,
                        jx,
                        jy,
                        zero_base_jitter,
                    )?;
                    // Unbind RTVs/DSV/SRVs before GPU HDR sanitize & DLSS evaluation (zero D3D11 R/W hazard)
                    dx.ctx.OMSetRenderTargets(None, None);
                    dx.ctx.PSSetShaderResources(0, Some(&empty_ps_srvs));
                    if !empty_vs_srvs.is_empty() {
                        dx.ctx.VSSetShaderResources(0, Some(&empty_vs_srvs));
                    }

                    // H13: Clamp NaN / ±Inf / negative HDR in-place on GPU before DLSS neural receptive field
                    dx.sanitize_hdr_uav(rt0_tex, render_w, render_h)?;

                    // Downstream `post.rs` / `tonemap_rows` owns `scene.exposure` and no
                    // `DLSS.Exposure.Texture` is bound, so pass unit pre/scale exposure (`H-04`).
                    dlss.evaluate_with_exposure(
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
                        1.0,
                        1.0,
                    )?;
                }
                dlss::reset_d3d11_state_after_evaluate(&dx.ctx);

                if let Some(pass) = gpu {
                    pass.sample(dx, &dlss_out, scene, 0, 1)?;
                    None
                } else {
                    Some(readback_hdr_rgba_with_alpha(
                        dx,
                        &dlss_out,
                        out_w,
                        out_h,
                        &scene.clear_color,
                        scene.transparent_bg,
                    )?)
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
            return output
                .queue
                .enqueue_with_alpha(dx, pass, post, scene.transparent_bg, ticket);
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
                    let (r, g, b) = if scene.transparent_bg {
                        (c[0] / c[3], c[1] / c[3], c[2] / c[3])
                    } else {
                        (c[0], c[1], c[2])
                    };
                    fg_sum[0] += sanitize_hdr(r * scene.exposure) as f64;
                    fg_sum[1] += sanitize_hdr(g * scene.exposure) as f64;
                    fg_sum[2] += sanitize_hdr(b * scene.exposure) as f64;
                }
            }

            let rgba = if let Some(post) = &output.post {
                dx.run_ingame_post_with_alpha(&final_hdr, out_w, out_h, post, scene.transparent_bg)?
            } else {
                tonemap_rows(
                    &final_hdr,
                    out_w as usize,
                    out_h as usize,
                    effective_flip_y,
                    scene.exposure,
                    tonemap_mode,
                    scene.transparent_bg,
                )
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
                let got = tonemap_rows(&hdr, w, h, flip, 1.3, mode, false);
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
            ortho_height: None,
            reverse_z: None,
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
            ortho_height: None,
            reverse_z: None,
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

    #[test]
    fn test_v15_cli_aliases_and_flags() {
        let args: Vec<String> = [
            "apmi-offline-verifier",
            "--scene",
            "a.json",
            "--config",
            "b.json",
            "--permute-draws",
            "--lighting-sweep",
            "--mip-bias",
            "-0.75",
            "--strict-schema",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cli = parse_cli_args(&args).unwrap();
        assert_eq!(cli.scenes, vec!["a.json", "b.json"]);
        assert!(cli.permute_draws);
        assert!(cli.lighting_sweep);
        assert_eq!(cli.mip_bias, Some(-0.75));
        assert!(cli.strict_schema);

        let schema_args: Vec<String> = ["apmi-offline-verifier", "--dump-schema"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let schema_cli = parse_cli_args(&schema_args).unwrap();
        assert!(schema_cli.dump_schema);
        assert!(schema_cli.scenes.is_empty());

        let bad_bias: Vec<String> = [
            "apmi-offline-verifier",
            "--mip-bias",
            "99.0",
            "a.json",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(parse_cli_args(&bad_bias).is_err());
    }

    #[test]
    fn test_v15_json_schema_null_tolerant_maps_and_unknown_fields() {
        // 1. dump_schema_json produces valid JSON containing v1.5 properties
        let schema_str = dump_schema_json();
        let schema_val: serde_json::Value = serde_json::from_str(&schema_str).unwrap();
        let props = schema_val["properties"].as_object().unwrap();
        for key in ["clear_color_srgb", "transparent_bg", "draws", "camera", "lighting", "pose", "sequence"] {
            assert!(props.contains_key(key), "schema missing {key}");
        }

        // 2. Null-tolerant maps, shadow_mode "off" alias, depth_func, empty/omitted draws calibration probe
        let probe_json = serde_json::json!({
            "width": 64,
            "height": 64,
            "clear_color_srgb": [128, 64, 255],
            "transparent_bg": true,
            "shadow_mode": "off",
            "output_png": "cal.png"
        });
        assert!(check_scene_unknown_fields(&probe_json, "probe.json", true)
            .unwrap()
            .is_empty());
        let probe: SceneSpec = serde_json::from_value(probe_json).unwrap();
        assert!(probe.draws.is_empty());
        assert!(probe.transparent_bg);
        assert_eq!(probe.clear_color_srgb, Some([128, 64, 255]));
        assert_eq!(parse_shadow_mode_strict(&probe.shadow_mode).unwrap(), ShadowMode::Lit);
        assert_eq!(parse_depth_func_strict("greater_equal").unwrap(), targets::DepthFunc::GreaterEqual);
        assert_eq!(parse_depth_func_strict("equal").unwrap(), targets::DepthFunc::Equal);
        assert_eq!(parse_depth_func_strict("always").unwrap(), targets::DepthFunc::Always);
        assert_eq!(parse_depth_func_strict("less_equal").unwrap(), targets::DepthFunc::LessEqual);
        assert!(parse_depth_func_strict("invalid").is_err());

        let null_maps_json = serde_json::json!({
            "draws": [
                {
                    "dump_dir": "d",
                    "draw_id": "0001",
                    "tex_overrides": null,
                    "cb2_float4_overrides": null
                },
                {
                    "dump_dir": "d",
                    "draw_id": "0002",
                    "tex_overrides": { "0": null, "1": "albedo.dds" },
                    "cb2_float4_overrides": { "2": null, "3": [1.0, 2.0, 3.0, 4.0] },
                    "vb2_path": "v2.buf",
                    "vb2_stride": 16,
                    "vb3_path": "v3.buf",
                    "vb3_stride": 12,
                    "depth_func": "equal"
                }
            ]
        });
        assert!(check_scene_unknown_fields(&null_maps_json, "null_maps.json", true)
            .unwrap()
            .is_empty());
        let s: SceneSpec = serde_json::from_value(null_maps_json).unwrap();
        assert!(s.draws[0].tex_overrides.is_empty());
        assert!(s.draws[0].cb2_float4_overrides.is_empty());
        assert_eq!(s.draws[1].tex_overrides.len(), 1);
        assert_eq!(s.draws[1].tex_overrides.get(&1).map(String::as_str), Some("albedo.dds"));
        assert_eq!(s.draws[1].cb2_float4_overrides.len(), 1);
        assert_eq!(s.draws[1].cb2_float4_overrides.get(&3), Some(&[1.0, 2.0, 3.0, 4.0]));

        // 3. Unknown field detection (warns non-strict, errors strict)
        let typo_json = serde_json::json!({
            "width": 64,
            "bogus_top": 1,
            "camera": { "target_local": [0, 1, 0], "distance": 1.0, "fov_degs": 35.0 }
        });
        let found = check_scene_unknown_fields(&typo_json, "typo.json", false).unwrap();
        assert_eq!(found, vec!["bogus_top", "camera.fov_degs"]);
        assert!(check_scene_unknown_fields(&typo_json, "typo.json", true).is_err());
    }

    #[test]
    fn test_v15_ortho_non_jittered_vp_short_ps_cb0_and_head_yaw_follow() {
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let cb0_big = write_f32_vec(&vec![0.0f32; 2865 * 4]);

        // True orthographic projection + non-jittered VP cb0[2849..=2852]
        let ortho_cam = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            distance: 2.0,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: Some(2.0),
            reverse_z: None,
        };
        let patched = patch_cb0_camera(&cb0_big, &cb1_bytes, &ortho_cam, 1000, 500).unwrap();
        let f = read_f32_vec(&patched);
        // aspect = 2.0, ortho_h = 2.0 -> sx = 2/(2*2) = 0.5, sy = -2/2 = -1.0, p50.w = 0, p51.w = 1
        assert!((f[48 * 4] - 0.5).abs() < 1e-6);
        assert!((f[49 * 4 + 1] - (-1.0)).abs() < 1e-6);
        assert_eq!(f[50 * 4 + 3], 0.0);
        assert_eq!(f[51 * 4 + 3], 1.0);
        // Non-jittered VP cb0[2849..=2852] must match PrevViewProj cb0[73..=76]
        assert_eq!(&f[2849 * 4..2853 * 4], &f[73 * 4..77 * 4]);

        // Orthographic jitter adjusts cb0[51].xy (not cb0[50].xy)
        let j_ortho = read_f32_vec(&apply_cb0_jitter(&patched, 0.25, -0.5, 1000, 500, true));
        assert_eq!(j_ortho[50 * 4], 0.0);
        assert!((j_ortho[51 * 4] - (0.5 / 1000.0)).abs() < 1e-6);
        assert!((j_ortho[51 * 4 + 1] - (1.0 / 500.0)).abs() < 1e-6);

        // zero_base_jitter = false preserves dump cb0[50].xy (AaMode::None)
        let mut jittered_dump = vec![0.0f32; 60 * 4];
        jittered_dump[48 * 4] = 2.0;
        jittered_dump[49 * 4 + 1] = -3.0;
        jittered_dump[50 * 4] = 0.00123;
        jittered_dump[50 * 4 + 1] = -0.00456;
        jittered_dump[50 * 4 + 3] = -1.0;
        let dump_bytes = write_f32_vec(&jittered_dump);
        let kept = read_f32_vec(&apply_cb0_jitter(&dump_bytes, 0.0, 0.0, 1000, 1000, false));
        assert_eq!(kept[50 * 4], 0.00123);
        assert_eq!(kept[50 * 4 + 1], -0.00456);

        // Short 16B helper ps-cb0 skips camera patch cleanly (no error!)
        let short_ps = vec![42u8; 16];
        let skipped = patch_ps_cb0_camera(&short_ps, &cb1_bytes, &ortho_cam, 1000, 500, "0001", None).unwrap();
        assert_eq!(skipped, short_ps);

        // Sheer PS (light_base == Some(2769)) with valid UnityPerCamera layout patches camera
        // registers while preserving cb0[2849..=2852] custom rim/tint.
        let mut sheer_cb0 = vec![0.0f32; 2865 * 4];
        sheer_cb0[48 * 4] = 2.0;
        sheer_cb0[49 * 4 + 1] = -3.0;
        sheer_cb0[50 * 4 + 3] = -1.0;
        sheer_cb0[2851 * 4] = 1.0;
        sheer_cb0[2852 * 4] = 0.77;
        let sheer_bytes = write_f32_vec(&sheer_cb0);
        let sheer_patched = read_f32_vec(
            &patch_ps_cb0_camera(&sheer_bytes, &cb1_bytes, &ortho_cam, 1000, 500, "0002", Some(2769)).unwrap(),
        );
        assert!((sheer_patched[48 * 4] - 0.5).abs() < 1e-6);
        assert_eq!(sheer_patched[2851 * 4], 1.0);
        assert_eq!(sheer_patched[2852 * 4], 0.77);

        // follow_camera rotates non-zero dump cb0[2703..2704] by cam_yaw when head_* are None
        let mut face_cb0 = vec![0.0f32; 2865 * 4];
        face_cb0[2703 * 4 + 2] = 1.0; // HeadForward = +Z
        face_cb0[2704 * 4] = -1.0; // HeadRight = -X
        let face_refl = PsReflection {
            uses_head_basis: true,
            ..Default::default()
        };
        let cam_90 = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 90.0,
            pitch_deg: 0.0,
            distance: 1.5,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: None,
            reverse_z: None,
        };
        let light_follow = LightingSpec {
            follow_camera: Some(true),
            ..Default::default()
        };
        let rot = read_f32_vec(&patch_cb0_lighting(
            &write_f32_vec(&face_cb0),
            &cb1_bytes,
            Some(&cam_90),
            &light_follow,
            None,
            &face_refl,
        ));
        assert!((rot[2703 * 4] - 1.0).abs() < 1e-5, "HeadForward +Z rotated +90 deg -> +X");
        assert!(rot[2703 * 4 + 2].abs() < 1e-5);
        assert!((rot[2704 * 4 + 2] - 1.0).abs() < 1e-5, "HeadRight -X rotated +90 deg -> +Z");
    }

    #[test]
    fn test_v15_checked_cb2_bounds_transparent_tonemap_paths_and_shader_diag() {
        // 1. Checked bounds on cb2_float4_overrides
        let mut buf = vec![0.0f32; 16]; // 4 vec4s
        let mut ok_map = HashMap::new();
        ok_map.insert(3, [1.0, 2.0, 3.0, 4.0]);
        apply_cb_float4_overrides(&mut buf, &ok_map, "0001", 2).unwrap();
        assert_eq!(&buf[12..16], &[1.0, 2.0, 3.0, 4.0]);

        let mut oob_map = HashMap::new();
        oob_map.insert(4, [1.0; 4]);
        assert!(apply_cb_float4_overrides(&mut buf, &oob_map, "0001", 2).is_err());

        let mut ovf_map = HashMap::new();
        ovf_map.insert(usize::MAX, [1.0; 4]);
        assert!(apply_cb_float4_overrides(&mut buf, &ovf_map, "0001", 2).is_err());

        // 2. transparent_bg in CPU tonemap_rows preserves subpixel alpha
        let hdr = vec![[0.5, 0.5, 0.5, 0.0], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 1.0]];
        let rgba_opaque = tonemap_rows(&hdr, 3, 1, false, 1.0, TonemapMode::Srgb, false);
        assert_eq!((rgba_opaque[3], rgba_opaque[7], rgba_opaque[11]), (255, 255, 255));
        let rgba_trans = tonemap_rows(&hdr, 3, 1, false, 1.0, TonemapMode::Srgb, true);
        assert_eq!((rgba_trans[3], rgba_trans[7], rgba_trans[11]), (0, 128, 255));

        // 3. Relative input path resolution (scene parent first, CWD fallback) + directory arg error
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixtures = manifest_dir.join("tests/fixtures/덤프");
        let resolved_in_scene = resolve_input_path("000100-still.json", Some(&fixtures));
        assert!(Path::new(&resolved_in_scene).is_file());
        assert!(resolved_in_scene.contains("000100-still.json"));
        let fallback_cwd = resolve_input_path("nonexistent_rel_path.buf", Some(&fixtures));
        assert_eq!(fallback_cwd, "nonexistent_rel_path.buf");

        let dir_err = load_scene_spec(&fixtures.to_string_lossy(), &CliOverrides::default())
            .unwrap_err()
            .to_string();
        assert!(dir_err.contains("Expected a scene JSON file, got directory"), "{dir_err}");

        // 4. resolve_shader_bin reports all searched dirs & detects 24B *_regex.dat negative marker
        let tmp = std::env::temp_dir().join(format!("apmi_v15_shader_diag_{}", std::process::id()));
        let dir_a = tmp.join("a");
        let dir_b = tmp.join("b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::write(dir_b.join("deadbeef00001111-ps_regex.dat"), [0u8; 24]).unwrap();
        let err = resolve_shader_bin(None, &dir_a, Some(&dir_b), "deadbeef00001111", "ps")
            .unwrap_err()
            .to_string();
        let _ = fs::remove_dir_all(&tmp);
        assert!(err.contains(&dir_a.display().to_string()), "{err}");
        assert!(err.contains(&dir_b.display().to_string()), "{err}");
        assert!(err.contains("24-byte"), "{err}");
        assert!(err.contains("deadbeef00001111-ps_regex.dat"), "{err}");

        // 5. preflight_batch_inputs rejects missing referenced files upfront & srgb_u8_to_linear
        assert!((srgb_u8_to_linear(0) - 0.0).abs() < 1e-6);
        assert!((srgb_u8_to_linear(255) - 1.0).abs() < 1e-6);
        assert!((srgb_u8_to_linear(188) - 0.5028865).abs() < 1e-3);
        let missing_scene: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [{
                "dump_dir": "definitely_missing_dump_dir_v15",
                "draw_id": "0001",
                "vb2_path": "definitely_missing_vb2.buf"
            }]
        }))
        .unwrap();
        let pf_err = preflight_batch_inputs(
            &[("bad.json".to_string(), missing_scene)],
            &CliOverrides::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(pf_err.contains("definitely_missing_dump_dir_v15"), "{pf_err}");
        assert!(pf_err.contains("definitely_missing_vb2.buf"), "{pf_err}");
    }

    #[test]
    fn test_v15_consensus_fixes_shadow_head_depth_batch_base_vertex_jitter_and_mip_bias() {
        // 1. H02/H-01: resolve_draw_base_vertex preserves 0 on replacement vb0/skin_rest_vb0
        //    and keeps disc_first_vertex only for shared dump vb0 (or explicit override).
        let dump_vb = Path::new("dump/000052-vb0.buf");
        assert_eq!(resolve_draw_base_vertex(None, None, None, None, Some(dump_vb), 7865), 7865);
        assert_eq!(resolve_draw_base_vertex(None, Some("mod_vb0.buf"), None, None, Some(dump_vb), 7865), 0);
        assert_eq!(
            resolve_draw_base_vertex(None, Some("mod_vb0.buf"), Some("w.buf"), None, Some(dump_vb), 7865),
            0
        );
        assert_eq!(
            resolve_draw_base_vertex(None, None, Some("w.buf"), Some("mod_rest.buf"), Some(dump_vb), 7865),
            0
        );
        assert_eq!(
            resolve_draw_base_vertex(None, None, Some("w.buf"), Some("dump/000052-vb0.buf"), Some(dump_vb), 7865),
            7865
        );
        assert_eq!(
            resolve_draw_base_vertex(Some(42), Some("mod_vb0.buf"), Some("w.buf"), Some("mod_rest.buf"), Some(dump_vb), 7865),
            42
        );

        // 2. H-03/CB-06/M04: resolve_effective_shadow_mode switches Auto -> Lit for --lighting-sweep
        //    or any non-Dump preset even when scene.lighting is None, while honoring explicit Dump.
        let static_scene: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [{ "dump_dir": "d", "draw_id": "0001" }],
            "output_png": "out.png"
        }))
        .unwrap();
        assert_eq!(
            resolve_effective_shadow_mode(ShadowMode::Auto, &static_scene, None, false),
            ShadowMode::Dump
        );
        assert_eq!(
            resolve_effective_shadow_mode(ShadowMode::Auto, &static_scene, None, true),
            ShadowMode::Lit
        );
        assert_eq!(
            resolve_effective_shadow_mode(ShadowMode::Auto, &static_scene, Some(LightingPreset::Day), false),
            ShadowMode::Lit
        );
        assert_eq!(
            resolve_effective_shadow_mode(ShadowMode::Dump, &static_scene, Some(LightingPreset::Day), true),
            ShadowMode::Dump
        );

        // 3. H-05/L04: follow_camera rotates Face SDF HeadForward/HeadRight even when dump cb0[2703..2704]
        //    is initially zero OR partially zero (never forming parallel basis vectors).
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let face_refl = PsReflection {
            uses_head_basis: true,
            ..Default::default()
        };
        let cam_90 = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 90.0,
            pitch_deg: 0.0,
            distance: 1.5,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: None,
            reverse_z: None,
        };
        let light_follow = LightingSpec {
            follow_camera: Some(true),
            ..Default::default()
        };
        // Both zero in dump (H-05):
        let zero_face = write_f32_vec(&vec![0.0f32; 2865 * 4]);
        let r_zero = read_f32_vec(&patch_cb0_lighting(
            &zero_face,
            &cb1_bytes,
            Some(&cam_90),
            &light_follow,
            None,
            &face_refl,
        ));
        let hf_z = [r_zero[2703 * 4], r_zero[2703 * 4 + 1], r_zero[2703 * 4 + 2]];
        let hr_z = [r_zero[2704 * 4], r_zero[2704 * 4 + 1], r_zero[2704 * 4 + 2]];
        assert!((hf_z[0] - 1.0).abs() < 1e-5 && hf_z[2].abs() < 1e-5, "hf_z={hf_z:?}");
        assert!((hr_z[2] - 1.0).abs() < 1e-5 && hr_z[0].abs() < 1e-5, "hr_z={hr_z:?}");
        assert!(dot3(hf_z, hr_z).abs() < 1e-5);

        // Partial zero in dump (forward=+Z, right=0, yaw=90 -> L04 parallel-basis repro):
        let mut partial_face = vec![0.0f32; 2865 * 4];
        partial_face[2703 * 4 + 2] = 1.0;
        let r_part = read_f32_vec(&patch_cb0_lighting(
            &write_f32_vec(&partial_face),
            &cb1_bytes,
            Some(&cam_90),
            &light_follow,
            None,
            &face_refl,
        ));
        let hf_p = [r_part[2703 * 4], r_part[2703 * 4 + 1], r_part[2703 * 4 + 2]];
        let hr_p = [r_part[2704 * 4], r_part[2704 * 4 + 1], r_part[2704 * 4 + 2]];
        assert!((dot3(hf_p, hf_p) - 1.0).abs() < 1e-5);
        assert!((dot3(hr_p, hr_p) - 1.0).abs() < 1e-5);
        assert!(dot3(hf_p, hr_p).abs() < 1e-5, "L04 parallel basis: hf={hf_p:?} hr={hr_p:?}");

        // 4. H03/M-04: resolve_scene_depth_func clears to 1.0 (LessEqual) when ANY draw uses LessEqual
        //    (e.g. LessEqual prepass + Equal color pass).
        let prepass_equal: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [
                { "dump_dir": "d", "draw_id": "0001", "depth_func": "less_equal" },
                { "dump_dir": "d", "draw_id": "0002", "depth_func": "equal" }
            ]
        }))
        .unwrap();
        assert_eq!(resolve_scene_depth_func(&prepass_equal.draws), targets::DepthFunc::LessEqual);
        assert_eq!(resolve_scene_depth_func(&prepass_equal.draws).default_clear_depth(), 1.0);
        assert_eq!(resolve_scene_depth_func(&static_scene.draws), targets::DepthFunc::GreaterEqual);
        assert_eq!(resolve_scene_depth_func(&static_scene.draws).default_clear_depth(), 0.0);

        // 5. H08/M-03: --batch preflight catches Windows case-insensitive collisions across base
        //    AND derived variant outputs (_perm_rev, _light_{day,night,indoor}, sequence dirs, CSV/APMR).
        let mk_foo = || -> SceneSpec {
            serde_json::from_value(serde_json::json!({
                "draws": [],
                "output_png": "out/foo.png"
            }))
            .unwrap()
        };
        let s_b: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "output_png": "OUT\\FOO_LIGHT_DAY.PNG"
        }))
        .unwrap();
        let mut sweep_cli = CliOverrides::default();
        sweep_cli.lighting_sweep = true;
        let col_err = preflight_batch_inputs(
            &[("a.json".into(), mk_foo()), ("b.json".into(), s_b)],
            &sweep_cli,
        )
        .unwrap_err()
        .to_string();
        assert!(col_err.contains("output collision"), "{col_err}");

        let s_perm: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "output_png": "./out/Foo_Perm_Rev.png"
        }))
        .unwrap();
        let mut perm_cli = CliOverrides::default();
        perm_cli.permute_draws = true;
        let perm_err = preflight_batch_inputs(
            &[("a.json".into(), mk_foo()), ("p.json".into(), s_perm)],
            &perm_cli,
        )
        .unwrap_err()
        .to_string();
        assert!(perm_err.contains("output collision"), "{perm_err}");

        let seq1: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": "out/SeqDir"
            }
        }))
        .unwrap();
        let seq2: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": "./OUT\\seqdir"
            }
        }))
        .unwrap();
        let seq_err = preflight_batch_inputs(
            &[("s1.json".into(), seq1), ("s2.json".into(), seq2)],
            &CliOverrides::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(seq_err.contains("output collision"), "{seq_err}");

        // 6. M02: cb0_has_camera_layout rejects 816-byte / non-camera ps-cb0, and apply_cb0_jitter
        //    never modifies short <960B buffers under Ssaa4x (zero_base_jitter = true).
        let mut short_816 = vec![0.0f32; 51 * 4]; // 816 bytes
        short_816[50 * 4] = 1.234;
        short_816[50 * 4 + 1] = -5.678;
        let short_bytes = write_f32_vec(&short_816);
        assert!(!cb0_has_camera_layout(&short_bytes));
        let untouched = apply_cb0_jitter(&short_bytes, 0.0, 0.0, 1000, 1000, true);
        assert_eq!(untouched, short_bytes);

        let mut non_cam_1024 = vec![0.0f32; 64 * 4]; // 1024 bytes, non-camera material data
        non_cam_1024[50 * 4] = 0.77;
        assert!(!cb0_has_camera_layout(&write_f32_vec(&non_cam_1024)));

        let mut valid_cam = vec![0.0f32; 60 * 4];
        valid_cam[48 * 4] = 2.0;
        valid_cam[49 * 4 + 1] = -3.0;
        valid_cam[50 * 4 + 3] = -1.0;
        assert!(cb0_has_camera_layout(&write_f32_vec(&valid_cam)));

        // 7. L01: --mip-bias validates D3D11 range [-16.0, 15.99] (rejects 16.0, accepts 15.99 / -16.0).
        let parse_bias = |val: &str| {
            let args: Vec<String> = ["exe", "--mip-bias", val, "a.json"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            parse_cli_args(&args)
        };
        assert!(parse_bias("16.0").is_err());
        assert!(parse_bias("16").is_err());
        assert!(parse_bias("-16.01").is_err());
        assert_eq!(parse_bias("15.99").unwrap().mip_bias, Some(15.99));
        assert_eq!(parse_bias("-16.0").unwrap().mip_bias, Some(-16.0));
    }

    #[test]
    fn test_high05_m12_non_camera_ps_and_vs_cb0_untouched() {
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let cam = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 15.0,
            pitch_deg: 5.0,
            distance: 1.5,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: None,
            reverse_z: Some(true),
        };

        // Non-camera CB >= 960 B (e.g., 1024 B material CB with arbitrary payload)
        let mut non_cam = vec![0.0f32; 64 * 4];
        for (i, v) in non_cam.iter_mut().enumerate() {
            *v = (i as f32) * 0.125 + 0.5;
        }
        non_cam[50 * 4 + 3] = 3.25;
        non_cam[51 * 4 + 3] = 4.50;
        let non_cam_bytes = write_f32_vec(&non_cam);
        assert!(!cb0_has_camera_layout(&non_cam_bytes));

        // HIGH-05: patch_ps_cb0_camera must leave non-camera >=960 B PS CB byte-identical
        // and must NOT turn it into cb0_has_camera_layout == true.
        let ps_out =
            patch_ps_cb0_camera(&non_cam_bytes, &cb1_bytes, &cam, 1024, 1024, "0042", None)
                .unwrap();
        assert_eq!(ps_out, non_cam_bytes);
        assert!(!cb0_has_camera_layout(&ps_out));

        // M12: apply_cb0_jitter must leave non-camera >=960 B VS/PS CB byte-identical.
        let jittered = apply_cb0_jitter(&non_cam_bytes, 0.35, -0.45, 1024, 1024, true);
        assert_eq!(jittered, non_cam_bytes);
    }

    #[test]
    fn test_high03_h04_m25_forward_z_vs_reverse_z_projection_and_depth_func() {
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let mut cb0_raw = vec![0.0f32; 80 * 4];
        cb0_raw[9 * 4 + 2] = 500.0;
        let cb0_bytes = write_f32_vec(&cb0_raw);

        let project_ndc_z = |f: &[f32], vz: f32| -> f32 {
            let cz = f[50 * 4 + 2] * vz + f[51 * 4 + 2];
            let cw = f[50 * 4 + 3] * vz + f[51 * 4 + 3];
            cz / cw
        };

        let persp_cam = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            distance: 2.0,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: None,
            reverse_z: None,
        };
        let rev_p = read_f32_vec(
            &patch_cb0_camera_with_depth(&cb0_bytes, &cb1_bytes, &persp_cam, 1000, 1000, true)
                .unwrap(),
        );
        let fwd_p = read_f32_vec(
            &patch_cb0_camera_with_depth(&cb0_bytes, &cb1_bytes, &persp_cam, 1000, 1000, false)
                .unwrap(),
        );
        let near = rev_p[9 * 4 + 1];
        let far = fwd_p[9 * 4 + 2];
        assert!((near - 0.05).abs() < 1e-6);
        assert!((far - 500.0).abs() < 1e-4);

        // Reverse-Z perspective: near -> 1.0, nearer > farther
        assert!((project_ndc_z(&rev_p, -near) - 1.0).abs() < 1e-5);
        assert!(project_ndc_z(&rev_p, -1.0) > project_ndc_z(&rev_p, -10.0));
        assert!(project_ndc_z(&rev_p, -10.0) > 0.0);

        // Forward-Z perspective: near -> 0.0, far -> 1.0, nearer < farther
        assert!(project_ndc_z(&fwd_p, -near).abs() < 1e-5);
        assert!((project_ndc_z(&fwd_p, -far) - 1.0).abs() < 1e-5);
        let fwd_d1 = project_ndc_z(&fwd_p, -1.0);
        let fwd_d2 = project_ndc_z(&fwd_p, -10.0);
        assert!(fwd_d1 > 0.0 && fwd_d1 < fwd_d2 && fwd_d2 < 1.0);

        // Orthographic: Reverse-Z vs Forward-Z
        let ortho_cam = CameraSpec {
            ortho_height: Some(2.0),
            ..persp_cam.clone()
        };
        let rev_o = read_f32_vec(
            &patch_cb0_camera_with_depth(&cb0_bytes, &cb1_bytes, &ortho_cam, 1000, 1000, true)
                .unwrap(),
        );
        let fwd_o = read_f32_vec(
            &patch_cb0_camera_with_depth(&cb0_bytes, &cb1_bytes, &ortho_cam, 1000, 1000, false)
                .unwrap(),
        );
        let ortho_far = fwd_o[9 * 4 + 2];
        assert!((project_ndc_z(&rev_o, -near) - 1.0).abs() < 1e-5);
        assert!(project_ndc_z(&rev_o, -ortho_far).abs() < 1e-5);
        assert!(project_ndc_z(&rev_o, -1.0) > project_ndc_z(&rev_o, -10.0));
        assert!(project_ndc_z(&fwd_o, -near).abs() < 1e-5);
        assert!((project_ndc_z(&fwd_o, -ortho_far) - 1.0).abs() < 1e-5);
        assert!(project_ndc_z(&fwd_o, -1.0) < project_ndc_z(&fwd_o, -10.0));

        // resolve_scene_depth_func recognizes Greater/GreaterEqual vs Less/LessEqual
        let mk_draws = |df: &str| -> SceneSpec {
            serde_json::from_value(serde_json::json!({
                "draws": [{ "dump_dir": "d", "draw_id": "0001", "depth_func": df }]
            }))
            .unwrap()
        };
        assert!(resolve_scene_depth_func(&mk_draws("greater").draws).is_reverse_z());
        assert!(resolve_scene_depth_func(&mk_draws("greater_equal").draws).is_reverse_z());
        assert!(!resolve_scene_depth_func(&mk_draws("less").draws).is_reverse_z());
        assert!(!resolve_scene_depth_func(&mk_draws("less_equal").draws).is_reverse_z());
    }

    #[test]
    fn test_high04_transparent_premul_ssaa2x_translucent_and_opaque_unchanged() {
        // (a) 1 red covered sample + 3 transparent background samples under SSAA2x -> (255,0,0,64)
        let ssaa2x_src = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let down = downsample_box_linear(&ssaa2x_src, 1, 1, 2);
        assert_eq!(down[0], [0.25, 0.0, 0.0, 0.25]);
        let rgba = tonemap_rows(&down, 1, 1, false, 1.0, TonemapMode::Srgb, true);
        assert_eq!(rgba, vec![255, 0, 0, 64]);

        // (b) 25%-opaque translucent red draw -> alpha 64 (not 255)
        let trans25 = vec![[0.25, 0.0, 0.0, 0.25]];
        let rgba_t = tonemap_rows(&trans25, 1, 1, false, 1.0, TonemapMode::Srgb, true);
        assert_eq!(rgba_t, vec![255, 0, 0, 64]);

        let bg = vec![[0.0, 0.0, 0.0, 0.0]];
        let rgba_bg = tonemap_rows(&bg, 1, 1, false, 1.0, TonemapMode::Srgb, true);
        assert_eq!(rgba_bg, vec![0, 0, 0, 0]);

        // (c) Opaque transparent_bg=false unchanged
        let opaque_px = vec![[0.25, 0.0, 0.0, 0.25]];
        let rgba_op = tonemap_rows(&opaque_px, 1, 1, false, 1.0, TonemapMode::Srgb, false);
        assert_eq!(rgba_op[3], 255);
        assert!(rgba_op[0] < 150, "opaque path must not divide by alpha: {rgba_op:?}");
        assert_eq!(parse_blend_strict("additive").unwrap(), BlendMode::Additive);
    }

    #[test]
    fn test_m23_lit_shadow_cube_polarity() {
        assert_eq!(lit_shadow_cube_rgba(ShadowCmp::Le), [255, 255, 255, 255]);
        assert_eq!(lit_shadow_cube_rgba(ShadowCmp::Ge), [0, 0, 0, 255]);
    }

    #[test]
    fn test_high02_h01_single_scene_input_output_and_hardlink_collision_guard() {
        let tmp = std::env::temp_dir().join(format!("apmi_h01_io_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("out")).unwrap();
        let scene_json = tmp.join("scene.json");
        let tex_in = tmp.join("albedo.png");
        let tex_hardlink = tmp.join("out").join("render_alias.png");
        fs::write(&scene_json, b"{}").unwrap();
        fs::write(&tex_in, b"png").unwrap();
        fs::hard_link(&tex_in, &tex_hardlink).unwrap();

        let cli = CliOverrides::default();

        // 1. Single-scene output_png aliasing scene JSON path is rejected
        let s_self: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "output_png": scene_json.to_string_lossy()
        }))
        .unwrap();
        let err = validate_scene_io_paths(
            &[(scene_json.to_str().unwrap(), &s_self)],
            &cli,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("output collision") && err.contains("aliases input"), "{err}");

        // 2. Output aliasing input tex_override via NTFS hardlink (different path, same file identity)
        let s_link: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [{
                "dump_dir": tmp.to_string_lossy(),
                "draw_id": "0001",
                "tex_overrides": { "0": tex_in.to_string_lossy() }
            }],
            "output_png": tex_hardlink.to_string_lossy()
        }))
        .unwrap();
        let err_link = validate_scene_io_paths(
            &[(scene_json.to_str().unwrap(), &s_link)],
            &cli,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err_link.contains("same file identity"), "{err_link}");

        // 3. Derived --lighting-sweep output aliasing input file is rejected in single-scene mode
        let derived_in = tmp.join("out").join("shot_light_day.png");
        fs::write(&derived_in, b"input").unwrap();
        let s_sweep: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [{
                "dump_dir": tmp.to_string_lossy(),
                "draw_id": "0001",
                "tex_overrides": { "0": derived_in.to_string_lossy() }
            }],
            "output_png": tmp.join("out").join("shot.png").to_string_lossy()
        }))
        .unwrap();
        let mut sweep_cli = CliOverrides::default();
        sweep_cli.lighting_sweep = true;
        let err_sweep = validate_scene_io_paths(
            &[(scene_json.to_str().unwrap(), &s_sweep)],
            &sweep_cli,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err_sweep.contains("aliases input"), "{err_sweep}");

        // 4. Same-scene sequence.metrics_csv inside output_dir colliding with frame_pattern is rejected,
        //    while non-colliding metrics.csv inside output_dir is allowed.
        let seq_dir = tmp.join("seq_out");
        let s_seq_bad: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": seq_dir.to_string_lossy(),
                "frame_pattern": "frame_{:04}.png",
                "metrics_csv": seq_dir.join("frame_0099.png").to_string_lossy()
            }
        }))
        .unwrap();
        let err_seq = format!(
            "{:#}",
            validate_scene_io_paths(&[(scene_json.to_str().unwrap(), &s_seq_bad)], &cli, false)
                .unwrap_err()
        );
        assert!(err_seq.contains("collides"), "{err_seq}");

        // 4b. Hardlink aliasing an existing sequence frame target from outside output_dir
        fs::create_dir_all(&seq_dir).unwrap();
        let frame0_file = seq_dir.join("frame_0000.png");
        let csv_hardlink = tmp.join("outside_metrics_alias.csv");
        fs::write(&frame0_file, b"existing").unwrap();
        fs::hard_link(&frame0_file, &csv_hardlink).unwrap();
        let s_seq_link: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": seq_dir.to_string_lossy(),
                "frame_pattern": "frame_{:04}.png",
                "metrics_csv": csv_hardlink.to_string_lossy()
            }
        }))
        .unwrap();
        let err_seq_link = format!(
            "{:#}",
            validate_scene_io_paths(&[(scene_json.to_str().unwrap(), &s_seq_link)], &cli, false)
                .unwrap_err()
        );
        assert!(err_seq_link.contains("same file identity"), "{err_seq_link}");

        let s_seq_ok: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": seq_dir.to_string_lossy(),
                "frame_pattern": "frame_{:04}.png",
                "metrics_csv": seq_dir.join("metrics.csv").to_string_lossy()
            }
        }))
        .unwrap();
        validate_scene_io_paths(&[(scene_json.to_str().unwrap(), &s_seq_ok)], &cli, false)
            .expect("non-colliding metrics.csv inside sequence.output_dir must be allowed");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_r301_non_batch_multiscene_indirect_inputs_patterns_and_keypose_count() {
        let tmp = std::env::temp_dir().join(format!("apmi_r301_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("dump")).unwrap();
        fs::create_dir_all(tmp.join("shaders")).unwrap();
        fs::create_dir_all(tmp.join("out")).unwrap();

        // 1. Non-batch multi-scene `a.json b.json`: scene A overwriting scene B JSON OR scene B output fails upfront!
        let a_json = tmp.join("a.json");
        let b_json = tmp.join("b.json");
        let shared_out = tmp.join("out").join("shared.png");
        fs::write(
            &a_json,
            serde_json::json!({ "draws": [], "output_png": b_json.to_string_lossy() }).to_string(),
        )
        .unwrap();
        fs::write(
            &b_json,
            serde_json::json!({ "draws": [], "output_png": shared_out.to_string_lossy() }).to_string(),
        )
        .unwrap();
        let mut non_batch_cli = CliOverrides::default();
        non_batch_cli.batch = false;
        non_batch_cli.scenes = vec![
            a_json.to_string_lossy().into_owned(),
            b_json.to_string_lossy().into_owned(),
        ];
        let err_ab = load_and_preflight_scenes(&non_batch_cli).unwrap_err().to_string();
        assert!(err_ab.contains("aliases input"), "{err_ab}");

        // Cross-scene duplicate output_png without --batch also rejected upfront.
        fs::write(
            &a_json,
            serde_json::json!({ "draws": [], "output_png": shared_out.to_string_lossy() }).to_string(),
        )
        .unwrap();
        let err_dup = load_and_preflight_scenes(&non_batch_cli).unwrap_err().to_string();
        assert!(err_dup.contains("collides with"), "{err_dup}");

        // 2. Adjacent placeholder `a{}{}.png` and multibyte UTF-8 frame patterns: zero panic + accurate collision.
        let seq_dir = tmp.join("seq_pat");
        let s_adj: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": seq_dir.to_string_lossy(),
                "frame_pattern": "a{}{}.png",
                "metrics_csv": seq_dir.join("a00000000.png").to_string_lossy()
            }
        }))
        .unwrap();
        assert!(validate_scene_io_paths(&[("adj.json", &s_adj)], &CliOverrides::default(), false).is_err());

        let s_utf8: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "output_dir": seq_dir.to_string_lossy(),
                "frame_pattern": "한글_{:04}.png",
                "metrics_csv": seq_dir.join("한글_0003.png").to_string_lossy()
            }
        }))
        .unwrap();
        assert!(validate_scene_io_paths(&[("utf8.json", &s_utf8)], &CliOverrides::default(), false).is_err());

        // 3. External percent-encoded glTF .bin buffer is reserved & protected from overwrite.
        let gltf_bin = tmp.join("my motion.bin");
        let gltf_file = tmp.join("clip.gltf");
        fs::write(&gltf_bin, vec![0u8; 16]).unwrap();
        fs::write(
            &gltf_file,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"my%20motion.bin","byteLength":16}],"nodes":[],"animations":[]}"#,
        )
        .unwrap();
        let s_gltf: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "gltf_clip", "gltf_path": gltf_file.to_string_lossy(), "clip_name": "Idle" },
                "output_dir": tmp.join("gltf_out").to_string_lossy(),
                "export_palettes_apmr": gltf_bin.to_string_lossy()
            }
        }))
        .unwrap();
        let err_gltf = validate_scene_io_paths(&[("gltf.json", &s_gltf)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err_gltf.contains("aliases input") && err_gltf.contains("gltf.buffers[0]"), "{err_gltf}");

        // 4. Auto-discovered .bin shader and LutBuilder post CB in dump_dir are reserved & protected.
        let dump_dir = tmp.join("dump");
        let shader_dir = tmp.join("shaders");
        let auto_vs = shader_dir.join("deadbeef12345678-vs.bin");
        let lb_cb = dump_dir.join("000999-ps-cb0=11111111-ps=7f19853fb5bc57e6.buf");
        fs::write(dump_dir.join("000010-vs=deadbeef12345678-ps=aaaa111122223333.txt"), b"").unwrap();
        fs::write(&auto_vs, b"DXBC").unwrap();
        fs::write(&lb_cb, vec![0u8; 64]).unwrap();

        let s_auto_vs: SceneSpec = serde_json::from_value(serde_json::json!({
            "shader_dir": shader_dir.to_string_lossy(),
            "draws": [{ "dump_dir": dump_dir.to_string_lossy(), "draw_id": "000010" }],
            "output_png": auto_vs.to_string_lossy()
        }))
        .unwrap();
        let err_vs = validate_scene_io_paths(&[("vs.json", &s_auto_vs)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err_vs.contains("auto_vs_bin"), "{err_vs}");

        let s_lb: SceneSpec = serde_json::from_value(serde_json::json!({
            "shader_dir": shader_dir.to_string_lossy(),
            "draws": [{ "dump_dir": dump_dir.to_string_lossy(), "draw_id": "000010" }],
            "output_png": lb_cb.to_string_lossy()
        }))
        .unwrap();
        let err_lb = validate_scene_io_paths(&[("lb.json", &s_lb)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err_lb.contains("post_lutbuilder_cb"), "{err_lb}");

        // 5. KeyPose preflight frame count estimates interpolated frames (steps + 1), not key count.
        let s_kp: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": {
                    "type": "key_pose",
                    "fps": 60.0,
                    "frames": [
                        { "time_sec": 0.0, "root_pos": [0.0, 0.0, 0.0], "facing_yaw_deg": 0.0 },
                        { "time_sec": 1.0, "root_pos": [0.0, 0.0, 0.0], "facing_yaw_deg": 0.0 }
                    ]
                },
                "output_dir": tmp.join("kp_out").to_string_lossy()
            }
        }))
        .unwrap();
        assert_eq!(estimated_sequence_frame_count(s_kp.sequence.as_ref().unwrap()), Some(61));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_r302_non_camera_1024b_vs_cb0_untouched_and_r303_transparent_dlss_rejected() {
        let mut cb1 = vec![0.0f32; 16];
        cb1[0] = 1.0;
        cb1[5] = 1.0;
        cb1[10] = 1.0;
        cb1[15] = 1.0;
        let cb1_bytes = write_f32_vec(&cb1);
        let non_cam_vs: Vec<u8> = (0..1024usize).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        assert!(!cb0_has_camera_layout(&non_cam_vs));
        let cam = CameraSpec {
            target_local: [0.0, 1.0, 0.0],
            yaw_deg: 25.0,
            pitch_deg: 5.0,
            distance: 2.2,
            fov_deg: 35.0,
            sun_yaw_offset_deg: None,
            roll_deg: None,
            ortho_height: None,
            reverse_z: Some(true),
        };
        let (out_vs, has_cam) =
            prepare_vs_cb0_camera(&non_cam_vs, &cb1_bytes, Some(&cam), 1024, 1024, true, "0099")
                .unwrap();
        assert!(!has_cam, "non-camera 1024B VS CB0 must not be flagged as camera layout");
        assert_eq!(out_vs, non_cam_vs, "non-camera 1024B VS CB0 must be untouched");
        assert_eq!(
            apply_cb0_jitter(&out_vs, 0.25, -0.25, 1024, 1024, true),
            non_cam_vs
        );

        for bad_aa in [
            AaMode::Dlss(DlssQuality::Dlaa),
            AaMode::Dlss(DlssQuality::Quality),
            AaMode::Dlss(DlssQuality::Balanced),
            AaMode::Dlss(DlssQuality::Performance),
            AaMode::Dlss(DlssQuality::UltraPerformance),
        ] {
            let err = validate_transparent_bg_aa(true, bad_aa).unwrap_err().to_string();
            assert!(
                err.contains("transparent_bg") && err.contains("ssaa2x"),
                "unexpected error for {bad_aa:?}: {err}"
            );
            assert!(validate_transparent_bg_aa(false, bad_aa).is_ok());
        }
        for ok_aa in [AaMode::None, AaMode::Ssaa2x, AaMode::Ssaa4x, AaMode::Taa] {
            assert!(validate_transparent_bg_aa(true, ok_aa).is_ok());
        }
        let s_bad: SceneSpec = serde_json::from_value(serde_json::json!({
            "transparent_bg": true,
            "aa": "dlaa",
            "draws": [],
            "output_png": "out.png"
        }))
        .unwrap();
        assert!(validate_scene_io_paths(&[("s.json", &s_bad)], &CliOverrides::default(), false).is_err());

        let dump_vb = Path::new("dump/000052-vb0.buf");
        assert!(draw_uses_shared_dump_vb0(None, Some("w.buf"), Some("dump/000052-vb0.buf"), Some(dump_vb)));
        assert!(!draw_uses_shared_dump_vb0(None, Some("w.buf"), Some("mod_same_vtx_count.buf"), Some(dump_vb)));
        assert!(!draw_uses_shared_dump_vb0(Some("mod_vb0.buf"), Some("w.buf"), None, Some(dump_vb)));
    }

    #[test]
    fn gpu_r304_transparent_bg_depth_only_black_and_interleaved_draw_order() -> Result<()> {
        use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};

        let mut dx = Dx11Renderer::new()?;
        let compile_hlsl = |src: &str, entry: &str, target: &str| -> Result<Vec<u8>> {
            let mut blob = None;
            let mut errs = None;
            let e_c = CString::new(entry)?;
            let t_c = CString::new(target)?;
            unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    PCSTR(c"r304_test.hlsl".as_ptr().cast()),
                    None,
                    None,
                    PCSTR(e_c.as_ptr().cast()),
                    PCSTR(t_c.as_ptr().cast()),
                    D3DCOMPILE_OPTIMIZATION_LEVEL3,
                    0,
                    &mut blob,
                    Some(&mut errs),
                )?;
                let b = blob.unwrap();
                Ok(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec())
            }
        };

        let vs_code = compile_hlsl(
            "struct VIn { float3 pos : POSITION; }; \
             float4 vs_main(VIn v) : SV_Position { return float4(v.pos, 1.0f); }",
            "vs_main",
            "vs_5_0",
        )?;
        let device = dx.device.clone();
        let ps_color = |r: f32, g: f32, b: f32, a: f32| -> Result<ID3D11PixelShader> {
            let src = format!(
                "float4 ps_main() : SV_Target {{ return float4({r:.6}f, {g:.6}f, {b:.6}f, {a:.6}f); }}"
            );
            let code = compile_hlsl(&src, "ps_main", "ps_5_0")?;
            let mut ps = None;
            unsafe { device.CreatePixelShader(&code, None, Some(&mut ps))?; }
            Ok(ps.unwrap())
        };

        let mut vs = None;
        unsafe { device.CreateVertexShader(&vs_code, None, Some(&mut vs))?; }
        let vs = vs.unwrap();
        let pos_name = CString::new("POSITION")?;
        let il_desc = [D3D11_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(pos_name.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let il = dx.create_input_layout_from_descs(&vs_code, &il_desc)?;
        let rs_desc = D3D11_RASTERIZER_DESC {
            FillMode: D3D11_FILL_SOLID,
            CullMode: D3D11_CULL_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        let mut rs = None;
        unsafe { device.CreateRasterizerState(&rs_desc, Some(&mut rs))?; }
        let rs = rs.unwrap();

        let create_buf = |bytes: &[u8], bind: D3D11_BIND_FLAG| -> Result<ID3D11Buffer> {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: bytes.len() as u32,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: bind.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: bytes.as_ptr().cast(),
                ..Default::default()
            };
            let mut buf = None;
            unsafe { device.CreateBuffer(&desc, Some(&init), Some(&mut buf))?; }
            Ok(buf.unwrap())
        };

        let make_quad = |x0: f32, x1: f32, z: f32| -> Result<(ID3D11Buffer, ID3D11Buffer)> {
            let verts: [[f32; 3]; 4] = [
                [x0, -1.0, z],
                [x1, -1.0, z],
                [x0, 1.0, z],
                [x1, 1.0, z],
            ];
            let idxs: [u16; 6] = [0, 1, 2, 2, 1, 3];
            let vb_bytes = unsafe {
                std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts))
            };
            let ib_bytes = unsafe {
                std::slice::from_raw_parts(idxs.as_ptr().cast::<u8>(), std::mem::size_of_val(&idxs))
            };
            Ok((
                create_buf(vb_bytes, D3D11_BIND_VERTEX_BUFFER)?,
                create_buf(ib_bytes, D3D11_BIND_INDEX_BUFFER)?,
            ))
        };

        let make_blend = |color_write: bool, alpha_blend: bool| -> Result<Option<ID3D11BlendState>> {
            if color_write && !alpha_blend {
                return Ok(None);
            }
            let mut bdesc = D3D11_BLEND_DESC {
                IndependentBlendEnable: true.into(),
                ..Default::default()
            };
            bdesc.RenderTarget[0] = if !color_write {
                D3D11_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: false.into(),
                    SrcBlend: D3D11_BLEND_ONE,
                    DestBlend: D3D11_BLEND_ZERO,
                    BlendOp: D3D11_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D11_BLEND_ONE,
                    DestBlendAlpha: D3D11_BLEND_ZERO,
                    BlendOpAlpha: D3D11_BLEND_OP_ADD,
                    RenderTargetWriteMask: 0,
                }
            } else {
                D3D11_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: true.into(),
                    SrcBlend: D3D11_BLEND_SRC_ALPHA,
                    DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                    BlendOp: D3D11_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D11_BLEND_ONE,
                    DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                    BlendOpAlpha: D3D11_BLEND_OP_ADD,
                    RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                }
            };
            let mut bs = None;
            unsafe { device.CreateBlendState(&bdesc, Some(&mut bs))?; }
            Ok(bs)
        };

        let make_dss = |depth_write: bool| -> Result<Option<ID3D11DepthStencilState>> {
            if depth_write {
                return Ok(None);
            }
            let ddesc = D3D11_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D11_COMPARISON_GREATER_EQUAL,
                StencilEnable: false.into(),
                ..Default::default()
            };
            let mut d = None;
            unsafe { device.CreateDepthStencilState(&ddesc, Some(&mut d))?; }
            Ok(d)
        };

        let make_draw = |id: &str,
                         ps: ID3D11PixelShader,
                         vb: ID3D11Buffer,
                         ib: ID3D11Buffer,
                         color_write: bool,
                         alpha_blend: bool,
                         depth_write: bool|
         -> Result<PreparedDraw> {
            Ok(PreparedDraw {
                draw_id: id.into(),
                vs: vs.clone(),
                vs_code: vs_code.clone(),
                ps,
                il: il.clone(),
                rs: rs.clone(),
                blend_state: make_blend(color_write, alpha_blend)?,
                dss_override: make_dss(depth_write)?,
                stencil_ref: 0,
                is_opaque: color_write && !alpha_blend,
                is_blended: color_write && alpha_blend,
                disc_input_elements: vec![],
                disc_vb0_stride: 12,
                disc_vb1_stride: 12,
                vb0: vb.clone(),
                vb0_stride: 12,
                vb0_byte_offset: 0,
                vb0_is_shared_dump: false,
                vb1: vb,
                vb1_stride: 12,
                vb1_byte_offset: 0,
                vb2: None,
                vb2_stride: 0,
                vb2_byte_offset: 0,
                vb3: None,
                vb3_stride: 0,
                vb3_byte_offset: 0,
                layout_needs_slot3: false,
                ib,
                ib_fmt: DXGI_FORMAT_R16_UINT,
                ib_byte_offset: 0,
                idx_start: 0,
                idx_count: 6,
                base_vertex: 0,
                vs_cb0_raw: None,
                ps_cb0_raw: None,
                ps_cb0_lit: None,
                vs_cb0_base: None,
                ps_cb0_base: None,
                vs_cb0_has_camera: false,
                ps_cb0_has_camera: false,
                vs_cb0_buf: None,
                ps_cb0_buf: None,
                vs_cb1_base: None,
                vs_cb1_dyn: None,
                uses_head_basis: false,
                light_base: None,
                ps_refl: PsReflection::default(),
                vs_cbs_static: vec![None; 7],
                ps_cbs_static: vec![None; 7],
                vs_srvs: vec![],
                ps_srvs: vec![None; 13],
                ps_samplers: vec![None; 16],
            })
        };

        let targets = targets::Targets::acquire_with_depth_func(
            &mut dx,
            6,
            1,
            false,
            targets::DepthFunc::GreaterEqual,
        )?;
        let vs_samp = dx.samp_clamp.clone();

        // Case 1: Depth-only prepass (`color_write=false`) on left half + pure black
        // `depth_write=false` opaque draw on right half.
        let (vb_l, ib_l) = make_quad(-1.0, 0.0, 0.7)?;
        let (vb_r, ib_r) = make_quad(0.0, 1.0, 0.5)?;
        let draws_case1 = vec![
            make_draw("depth_prepass", ps_color(1.0, 0.0, 0.0, 1.0)?, vb_l, ib_l, false, false, true)?,
            make_draw("black_no_z", ps_color(0.0, 0.0, 0.0, 0.0)?, vb_r, ib_r, true, false, false)?,
        ];
        unsafe {
            execute_render_pass(
                &mut dx,
                &targets.rt0_tex,
                &targets.rtv0,
                &targets.rt0_srv,
                &targets.dsv,
                &targets.dss,
                &vs_samp,
                &[1.0, 0.0, 1.0, 1.0],
                0.0,
                false,
                true,
                6,
                1,
                &draws_case1,
                0.0,
                0.0,
                false,
            )?;
        }
        let px1 = unsafe {
            readback_hdr_rgba_with_alpha(&dx, &targets.rt0_tex, 6, 1, &[0.0; 4], true)?
        };
        assert_eq!(px1[0], [0.0, 0.0, 0.0, 0.0], "depth-only prepass pixel must stay alpha=0");
        assert_eq!(px1[5], [0.0, 0.0, 0.0, 1.0], "pure black depth_write=false opaque must become alpha=1");

        // Case 2: Interleaved [blended -> opaque] order preserved!
        let (vb_bl_l, ib_bl_l) = make_quad(-1.0, 0.0, 0.8)?;
        let (vb_bl_r, ib_bl_r) = make_quad(0.0, 1.0, 0.2)?;
        let (vb_op_all, ib_op_all) = make_quad(-1.0, 1.0, 0.5)?;
        let draws_case2 = vec![
            make_draw("blended_near_l", ps_color(1.0, 0.0, 0.0, 0.5)?, vb_bl_l, ib_bl_l, true, true, true)?,
            make_draw("blended_far_r", ps_color(1.0, 0.0, 0.0, 0.5)?, vb_bl_r, ib_bl_r, true, true, true)?,
            make_draw("opaque_mid_all", ps_color(0.0, 1.0, 0.0, 0.0)?, vb_op_all, ib_op_all, true, false, true)?,
        ];
        unsafe {
            execute_render_pass(
                &mut dx,
                &targets.rt0_tex,
                &targets.rtv0,
                &targets.rt0_srv,
                &targets.dsv,
                &targets.dss,
                &vs_samp,
                &[0.0, 1.0, 0.0, 1.0],
                0.0,
                false,
                true,
                6,
                1,
                &draws_case2,
                0.0,
                0.0,
                false,
            )?;
        }
        let px2 = unsafe {
            readback_hdr_rgba_with_alpha(&dx, &targets.rt0_tex, 6, 1, &[0.0; 4], true)?
        };
        assert_eq!(
            px2[0],
            [0.5, 0.0, 0.0, 0.5],
            "interleaved blended->opaque must preserve blended draw in front (not hoist opaque)"
        );
        assert_eq!(
            px2[5],
            [0.0, 1.0, 0.0, 1.0],
            "interleaved opaque draw in front must overwrite blended draw with alpha=1.0"
        );

        // Case 3 (P3): Blended draw on left [0..2], untouched background in middle [2..4], and
        // interleaved opaque pure-black `(0,0,0,0)` with `depth_write=false` on right [4..6].
        // Sentinel-cleared Mode 1 must stamp `alpha == 1.0` on right while preserving blended
        // pixels on left and `alpha == 0.0` on untouched background.
        let (vb_c3_l, ib_c3_l) = make_quad(-1.0, -1.0 / 3.0, 0.6)?;
        let (vb_c3_r, ib_c3_r) = make_quad(1.0 / 3.0, 1.0, 0.5)?;
        let draws_case3 = vec![
            make_draw("blended_left", ps_color(1.0, 0.0, 0.0, 0.5)?, vb_c3_l, ib_c3_l, true, true, true)?,
            make_draw("interleaved_black_no_z", ps_color(0.0, 0.0, 0.0, 0.0)?, vb_c3_r, ib_c3_r, true, false, false)?,
        ];
        unsafe {
            execute_render_pass(
                &mut dx,
                &targets.rt0_tex,
                &targets.rtv0,
                &targets.rt0_srv,
                &targets.dsv,
                &targets.dss,
                &vs_samp,
                &[1.0, 0.0, 1.0, 1.0],
                0.0,
                false,
                true,
                6,
                1,
                &draws_case3,
                0.0,
                0.0,
                false,
            )?;
        }
        let px3 = unsafe {
            readback_hdr_rgba_with_alpha(&dx, &targets.rt0_tex, 6, 1, &[0.0; 4], true)?
        };
        assert_eq!(
            px3[0],
            [0.5, 0.0, 0.0, 0.5],
            "left blended draw must be preserved verbatim across interleaved opaque sentinel pass"
        );
        assert_eq!(
            px3[2],
            [0.0, 0.0, 0.0, 0.0],
            "untouched middle background must remain alpha == 0.0"
        );
        assert_eq!(
            px3[5],
            [0.0, 0.0, 0.0, 1.0],
            "interleaved opaque pure-black (0,0,0,0) with depth_write=false must stamp alpha == 1.0"
        );
        Ok(())
    }

    #[test]
    fn test_p4_shared_dump_vb0_provenance_preserves_offset_and_base_vertex() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("apmi_p4_vb0_prov_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp)?;
        let dump_vb = tmp.join("000052-vb0.buf");
        let dump_link = tmp.join("000052-vb0-hardlink.buf");
        let mod_vb = tmp.join("mod_replacement_vb0.buf");
        fs::write(&dump_vb, vec![0u8; 400])?;
        fs::hard_link(&dump_vb, &dump_link)?;
        fs::write(&mod_vb, vec![0u8; 400])?;

        let dump_s = dump_vb.to_string_lossy().to_string();
        let link_s = dump_link.to_string_lossy().to_string();
        let mod_s = mod_vb.to_string_lossy().to_string();

        // 1. Explicit vb0_path == dump_vb0 + skin_rest_vb0 == dump_vb0 (with nonzero offset 80 & base_vertex 7865).
        assert!(draw_uses_shared_dump_vb0(Some(&dump_s), Some("w.buf"), Some(&dump_s), Some(&dump_vb)));
        let off_both = resolve_draw_vb0_byte_offset(Some(&dump_s), Some("w.buf"), Some(&dump_s), Some(&dump_vb), 80);
        let bv_both = resolve_draw_base_vertex(None, Some(&dump_s), Some("w.buf"), Some(&dump_s), Some(&dump_vb), 7865);
        assert_eq!(off_both, 80);
        assert_eq!(bv_both, 7865);
        assert_eq!(
            sequence::resolve_skinned_vb0_byte_offset("0052", off_both, 40, 400, 10, true)?,
            80
        );

        // 2. Explicit vb0_path == dump_vb0 (skin_rest_vb0 omitted, fallback in collect_skinned_targets).
        assert!(draw_uses_shared_dump_vb0(Some(&dump_s), Some("w.buf"), None, Some(&dump_vb)));
        assert_eq!(
            resolve_draw_vb0_byte_offset(Some(&dump_s), Some("w.buf"), None, Some(&dump_vb), 80),
            80
        );
        assert_eq!(
            resolve_draw_base_vertex(None, Some(&dump_s), Some("w.buf"), None, Some(&dump_vb), 7865),
            7865
        );

        // 3. Hardlink identity match for both static draw and skinned draw preserves offset + base_vertex.
        assert!(draw_uses_shared_dump_vb0(Some(&link_s), None, None, Some(&dump_vb)));
        assert_eq!(
            resolve_draw_vb0_byte_offset(Some(&link_s), None, None, Some(&dump_vb), 80),
            80
        );
        assert_eq!(
            resolve_draw_base_vertex(None, Some(&link_s), None, None, Some(&dump_vb), 7865),
            7865
        );
        assert!(draw_uses_shared_dump_vb0(Some(&link_s), Some("w.buf"), None, Some(&dump_vb)));
        assert_eq!(
            resolve_draw_vb0_byte_offset(Some(&link_s), Some("w.buf"), None, Some(&dump_vb), 80),
            80
        );

        // 4. Distinct replacement file (even with identical 400B size) zeroes both offset and base_vertex.
        assert!(!draw_uses_shared_dump_vb0(Some(&mod_s), None, None, Some(&dump_vb)));
        assert_eq!(resolve_draw_vb0_byte_offset(Some(&mod_s), None, None, Some(&dump_vb), 80), 0);
        assert_eq!(resolve_draw_base_vertex(None, Some(&mod_s), None, None, Some(&dump_vb), 7865), 0);
        assert!(!draw_uses_shared_dump_vb0(Some(&dump_s), Some("w.buf"), Some(&mod_s), Some(&dump_vb)));
        assert_eq!(
            resolve_draw_vb0_byte_offset(Some(&dump_s), Some("w.buf"), Some(&mod_s), Some(&dump_vb), 80),
            0
        );
        assert_eq!(
            resolve_draw_base_vertex(None, Some(&dump_s), Some("w.buf"), Some(&mod_s), Some(&dump_vb), 7865),
            0
        );

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn test_p5_transitive_hlsl_include_protection_rejects_output_collisions() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("apmi_p5_hlsl_inc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("shaders").join("sub"))?;
        let pass1 = tmp.join("shaders").join("pass1.hlsl");
        let common = tmp.join("shaders").join("sub").join("common.hlsl");
        let shared = tmp.join("shaders").join("shared.hlsli");
        let pass2 = tmp.join("shaders").join("pass2.hlsl");
        let common_link = tmp.join("metrics_link.csv");

        // Transitive include chain with a cycle back to pass1.hlsl + commented-out decoy.
        fs::write(
            &pass1,
            "// #include \"decoy_line.hlsl\"\n/* #include \"decoy_block.hlsl\" */\n#include \"sub/common.hlsl\" // trailing\n",
        )?;
        fs::write(
            &common,
            "#  include \"../shared.hlsli\"\n#include \"../pass1.hlsl\"\n",
        )?;
        fs::write(&shared, "static const float K = 1.0f;\n")?;
        fs::write(&pass2, "#include \"sub/common.hlsl\"\n")?;
        fs::hard_link(&common, &common_link)?;

        let incs = collect_hlsl_includes(&pass1);
        let inc_keys: Vec<String> = incs.iter().map(|p| normalized_path_key(p)).collect();
        assert!(inc_keys.contains(&normalized_path_key(&common)));
        assert!(inc_keys.contains(&normalized_path_key(&shared)));
        assert_eq!(inc_keys.len(), 2, "cycle and commented includes must not duplicate/leak: {inc_keys:?}");

        // 1. metrics_csv directly targeting #include "sub/common.hlsl" -> rejected pre-compile/write.
        let s_direct: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "physics_cs": { "pass1_hlsl": pass1.to_string_lossy() },
                "output_dir": tmp.join("out_seq").to_string_lossy(),
                "metrics_csv": common.to_string_lossy()
            }
        }))?;
        let err1 = validate_scene_io_paths(&[("s.json", &s_direct)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err1.contains("#include") && err1.contains("metrics_csv"), "{err1}");

        // 2. metrics_csv targeting 2-hop transitive #include "../shared.hlsli" -> rejected.
        let s_trans: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "physics_cs": { "pass1_hlsl": pass1.to_string_lossy() },
                "output_dir": tmp.join("out_seq").to_string_lossy(),
                "metrics_csv": shared.to_string_lossy()
            }
        }))?;
        assert!(validate_scene_io_paths(&[("s.json", &s_trans)], &CliOverrides::default(), false).is_err());

        // 3. metrics_csv hardlinked to included common.hlsl -> rejected via file identity.
        let s_link: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [],
            "sequence": {
                "rig": { "preset": "example_humanoid" },
                "motion": { "type": "procedural", "preset": "idle", "duration_sec": 0.1 },
                "physics_cs": { "pass1_hlsl": pass1.to_string_lossy() },
                "output_dir": tmp.join("out_seq").to_string_lossy(),
                "metrics_csv": common_link.to_string_lossy()
            }
        }))?;
        let err3 = validate_scene_io_paths(&[("s.json", &s_link)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err3.contains("same file identity"), "{err3}");

        // 4. draw.skin_cs_hlsl (pass2_hlsl) transitive include colliding with output_png -> rejected.
        let s_pass2: SceneSpec = serde_json::from_value(serde_json::json!({
            "draws": [{
                "dump_dir": tmp.to_string_lossy(),
                "draw_id": "0001",
                "skin_cs_hlsl": pass2.to_string_lossy()
            }],
            "output_png": shared.to_string_lossy()
        }))?;
        let err4 = validate_scene_io_paths(&[("s2.json", &s_pass2)], &CliOverrides::default(), false)
            .unwrap_err()
            .to_string();
        assert!(err4.contains("#include") && err4.contains("output_png"), "{err4}");

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }
}
