# apmi-offline-verifier v1.1

**Headless Hardware DirectX 11 Offline Shader Replay & Visual Verifier for Unity DX11 / APMI (3DMigoto) FrameAnalysis Dumps**

**English** | [한국어 (Korean)](README.ko.md)

---

## Overview

`apmi-offline-verifier` is a single-binary, zero-GUI Rust tool that replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` character draw calls directly on your DirectX 11 GPU — **without launching the game**. Point it at a JSON scene spec containing your `FrameAnalysis` dump, modded vertex/index buffers, texture overrides, or 3DMigoto CB-patch compute shaders, and it renders an in-game-accurate PNG preview in ~1–2 seconds.

## Key Features

- **Real Hardware DirectX 11 Shader Replay**: Executes the game's original compiled DXBC vertex & pixel shaders (`*-vs.bin` / `*-ps.bin` and `*_regex.bin` `ShaderCache` variants) directly on your GPU with `R16G16B16A16_FLOAT` linear HDR rendering and Reverse-Z depth testing.
- **Zero-Dependency DXBC `SHEX`/`SHDR` Bytecode Reflection (`src/shex.rs`)**: Automatically parses SM4/SM5 bytecode across 1,000+ game shaders (even when `RDEF` chunks are stripped) to bind comparison shadow samplers, MatCap / Toon Ramp clamp samplers, `Texture2DArray` / `TextureCube` views, `ColorMask 0` stencil/depth-only pixel shaders, and character `cb0` lighting blocks (Body, Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, Face-HairShadow).
- **Multi-Mode Anti-Aliasing & Native NVIDIA DLSS 4 / DLAA**:
  - `ssaa2x` / `ssaa4x` — Linear HDR supersampling with box downsample (razor-sharp eyelashes, fabric detail, and ink outlines with zero temporal blur).
  - `taa` — 16-frame Halton sub-pixel jitter accumulation with Karis luminance weighting.
  - `dlaa`, `dlss-quality`, `dlss-balanced`, `dlss-perf`, `dlss-ultra-perf` — Native <strong>NVIDIA DLSS 4 Transformer (Preset K default; J/L/M/default supported)</strong> via direct x64 `_nvngx.dll` FFI, GPU HDR NaN/Inf sanitization UAV pass, and automatic negative `MipLODBias`.
- **Exact GPU Post-Processing (`"tonemap": "ingame"`)**: Executes the actual in-game GPU `LutBuilder` (`1024×32` `R16G16B16A16_FLOAT` color-grading strip + `128×1` `t0..t7` curves) + 6-Mip separable Gaussian `Bloom` pyramid (with foreground coverage masking so `clear_color` never emits fake bloom) + Custom Luminance-Ratio ACES RRT+ODT `UberPost` + IEC `linear_to_srgb` pipeline (`< 0.9 / 255` post-processing formula MAE against live captures). Auto-discovers `LutBuilder` / `Bloom` / `UberPost` CBs & curves from `dump_dir` or matches your chosen `lighting.preset`; also supports `"ingame_legacy"`, `"srgb"`, `"reinhard"`, and `"aces"`.
- **Full Material & Pass Support**:
  - Translucent / sheer alpha blending (`"alpha"` / `"premul"`) with configurable `depth_write` and `color_write` (auto-disabled for `ColorMask 0` stencil-only PS).
  - Inverted-hull character outlines (`"cull": "front"`).
  - Optional stencil buffer & per-draw stencil test/write (`stencil_ref`, `stencil_func`, `stencil_pass`).
  - GPU execution of 3DMigoto CB-patching Compute Shaders (`cb2_patch_cs`, `IniParams` on `cs-t120`) and direct `cb2_float4_overrides`.
- **Complete DDS & WIC Texture Loader (`src/dds.rs`, `src/dx11.rs`)**: Supports `DX10` and legacy DX9 DDS (`BC1`–`BC7`, `*_TYPELESS`, depth formats, `TextureCube`, `TextureCubeArray`, `Texture2DArray`, full mip chains) plus `PNG`/`JPG` via WIC with automatic LUT-strip (`<= 32px`) mipmap protection.
- **Custom Orbit Camera, 6 Real Scene Presets & `follow_camera`**: Orbit around any local-space target (`yaw_deg`, `pitch_deg`, `distance`, `fov_deg`, `roll_deg`), switch instantly between extracted in-game lighting + LUT environments (`"preset": "dump" | "day" | "night" | "menu" | "dorm" | "indoor" | "party"`), lock key/rim lighting to the orbit camera (`"follow_camera": true`), or fine-tune sun direction, tint, `char_grade`, `ramp_day`, `shadow_lift`, `ambient_fill`, sheen, and Face SDF head basis.

---

## 🤖 Recommended for Use with AI Agents

> **This tool has NO GUI by design — it is built to be driven by AI Agents.**

`apmi-offline-verifier` shines when paired with an AI coding/modding agent (e.g., Antigravity, Claude Code, Codex, or custom pipelines) that generates declarative JSON scene specs, invokes the CLI in batch mode, inspects the rendered PNGs, and iterates automatically:

- **Zero-Launch Mod Verification**: Test mesh edits (`.buf`/`.ib`), texture edits (`.dds`/`.png`), and HLSL `IniParams` toggle combinations without booting the game client.
- **Automated Multi-Angle & ≥3× Close-Up Visual QA**: Have your agent generate a batch of scene JSONs (front full-body, 3/4, back, close-ups on seams/joints/materials, lighting sweeps) in a single command (`apmi-offline-verifier shot1.json shot2.json ...` reuses the DX11 device, shader/texture caches, and DLSS context across scenes).
- **Deterministic Reproducibility**: Exact camera coordinates, lighting registers, draw lists, and toggle states live in plain JSON for reproducible before/after visual comparisons.

### Recommended In-Game Fidelity Defaults (for AI Agents & Scripts)

| Setting | Recommended Value | Notes |
| --- | --- | --- |
| `tonemap` | `"ingame"` *(default)* | Runs the actual GPU `LutBuilder` + 6-Mip `Bloom` + Custom Luminance-Ratio ACES `UberPost` + sRGB pipeline. Avoid raw `"srgb"` for visual checks. |
| `exposure` / `bloom` | `1.0` / `"auto"` *(defaults)* | `"bloom"` accepts `"auto"` (`1.0x`), `"off"`, or a float multiplier (`0.0..=4.0`); background `clear_color` is masked out of bloom prefilter. |
| `aa` | `"ssaa4x"` *(QA)* / `"dlaa"` *(preview)* | `"ssaa4x"` gives zero-blur pixel-accurate inspection of thin lines and fine textures; `"dlaa"` with `Preset K` tests DLSS 4 Transformer rendering. |
| `shadow_mode` / `shadow_cmp` | `"lit"` *(or `"auto"`)* / `"le"` | `"lit"` binds a 100% unshadowed map; `"auto"` preserves `"dump"` 3D cascade shadows when pose & light direction match the dump and switches to `"lit"` when geometry or lights change. |
| `lighting.preset` | `"dump"` / `"day"` / `"night"` / `"menu"` / `"dorm"` / `"indoor"` / `"party"` | Synchronizes character `cb0` lighting, Day/Night toon ramp row, and post-processing `LutBuilder` / `Bloom` parameters to real extracted scene captures. |
| `lighting.follow_camera` | `false` *(default)* / `true` | Set `true` during 360° orbit inspection so key & rim lights track `camera.yaw_deg` instead of backlighting back views. |
| `lighting.ambient_fill` | `0.548` *(real in-game value)* | Matches native shadow fill brightness on Body/Sheer shaders (`0.45`–`0.58` range). |
| `lighting.sheen_intensity` / `sheen_power` | `0.07` / `3.0` *(real in-game values)* | Native top/back rim sheen parameters on Body/Sheer shaders (`spec_rim_scale: 1.20`). |
| Outlines | Pair base draws with `"cull": "front"` draws | Include the dump's companion outline draw IDs; filter `tex_overrides` to slots `0/1/2` on body outline draws. |

---

## Obtaining Local Shaders & DLSS Binaries (Copyright Notice)

> **Important:** Proprietary game shader binaries (`shaders/*.bin`) and NVIDIA's `nvngx_dlss.dll` are **NOT** included in this repository for copyright reasons. You must supply them from your own local installation.

1. **Extract `shaders/*.bin` locally**:
   - Capture a `FrameAnalysis` dump locally with APMI / 3DMigoto (with shader binary dumping enabled, e.g. `dump_cb dump_vb dump_ib dump_tex dds dump_sh` or from 3DMigoto's `ShaderCache` / dumped `*-vs.bin` and `*-ps.bin` files).
   - Copy your extracted `<hash>-vs.bin` / `<hash>-ps.bin` (and/or `<hash>-vs_regex.bin` / `<hash>-ps_regex.bin` from `ShaderCache`) files into a local `shaders/` folder next to `apmi-offline-verifier.exe` (or pass `--shader-dir <path>` / `--shader-cache-dir <path>`).
2. **Optional — Enable NVIDIA DLSS 4 / DLAA**:
   - Requires an NVIDIA RTX GPU with an up-to-date Game Ready / Studio driver (providing `_nvngx.dll` via Windows registry / System32) and a local copy of `nvngx_dlss.dll` from your own game installation.
   - Pass `--dlss-dir <path-to-folder-containing-nvngx_dlss.dll>` (or set `"dlss_dll_dir"` in JSON), or place `nvngx_dlss.dll` beside `apmi-offline-verifier.exe`.
   - Modes `none`, `ssaa2x`, `ssaa4x`, and `taa` work on **any** DirectX 11 hardware GPU without DLSS.

---

## Build & Test

**Requirements**: Windows x86_64, DirectX 11 GPU, Rust toolchain (`x86_64-pc-windows-msvc`).

```powershell
# Run all unit tests
cargo test

# Build optimized release binary
cargo build --release
# Output: target\release\apmi-offline-verifier.exe
```

*(Optional: to run the extended reflection test suite against your own local shader binaries, set `APMI_SHADER_DIR=path\to\shaders` before `cargo test`.)*

---

## CLI Usage

```text
Usage: apmi-offline-verifier [OPTIONS] <scene.json> [scene2.json ...]

Options:
  --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>
  --bloom <auto|off|FLOAT>          (default: auto = 1.0x)
  --shader-dir <path>               (default: <exe_dir>\shaders or .\shaders)
  --shader-cache-dir <path>         (optional fallback ShaderCache for *_regex.bin)
  --dlss-dir <path>                 (default: <exe_dir> or .)
  --dlss-preset <K|J|L|M|default>   (default: K, DLSS 4 Transformer)
  --dlss-auto-exposure <true|false> (default: false)
  --dlss-jitter-sign <1|-1>         (default: 1)
  --temporal-frames <N>             (default: auto per DLSS scale / 16)
  -h, --help                        Show help
```

Example:

```powershell
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\scene.example.json
```

---

## Minimal JSON Scene Spec

See [`examples/scene.example.json`](examples/scene.example.json) for a full template using placeholder paths:

```json
{
  "shader_dir": "./shaders",
  "width": 1024,
  "height": 1440,
  "tonemap": "ingame",
  "exposure": 1.0,
  "bloom": "auto",
  "shadow_mode": "auto",
  "shadow_cmp": "le",
  "aa": "ssaa4x",
  "camera": {
    "target_local": [0.0, 1.0, 0.0],
    "yaw_deg": 25.0,
    "pitch_deg": 5.0,
    "distance": 1.25,
    "fov_deg": 35.0
  },
  "lighting": {
    "preset": "day",
    "follow_camera": true,
    "ambient_fill": 0.548
  },
  "draws": [
    {
      "dump_dir": "C:/path/to/FrameAnalysis-dump",
      "draw_id": "000100",
      "cull": "none",
      "vb0_path": "C:/path/to/mod/body_pos.buf",
      "vb1_path": "C:/path/to/mod/body_texcoord.buf",
      "ib_path": "C:/path/to/mod/body.ib",
      "ib_format": "u32",
      "tex_overrides": {
        "0": "C:/path/to/mod/body_albedo.dds"
      }
    }
  ],
  "output_png": "output/preview.png"
}
```

---

## Credits

- <strong>Gemini 4 Neon (XHigh) / Antigravity (Google DeepMind)</strong> : Architecture, Rust DX11 & NGX DLSS implementation, DXBC bytecode reflection, multi-agent bug audit & verification
- <strong>noire113-dev</strong> : Project direction, real-game capture & testing, visual QA feedback & release curation

## License

Released under the [MIT License](LICENSE).
