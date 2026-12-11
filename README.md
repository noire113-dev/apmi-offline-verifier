# apmi-offline-verifier v1.0

**Headless Hardware DirectX 11 Offline Shader Replay & Visual Verifier for Unity DX11 / APMI (3DMigoto) FrameAnalysis Dumps**

**English** | [한국어 (Korean)](README.ko.md)

---

## Overview

`apmi-offline-verifier` is a single-binary, zero-GUI Rust tool that replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` character draw calls directly on your DirectX 11 GPU — **without launching the game**. Point it at a JSON scene spec containing your `FrameAnalysis` dump, modded vertex/index buffers, texture overrides, or 3DMigoto CB-patch compute shaders, and it renders an in-game-accurate PNG preview in ~1–2 seconds.

## Key Features

- **Real Hardware DirectX 11 Shader Replay**: Executes the game's original compiled DXBC vertex & pixel shaders (`*-vs.bin` / `*-ps.bin`) directly on your GPU with `R16G16B16A16_FLOAT` linear HDR rendering and Reverse-Z depth testing.
- **Zero-Dependency DXBC `SHEX`/`SHDR` Bytecode Reflection (`src/shex.rs`)**: Automatically parses SM4/SM5 bytecode across 500+ game shaders (even when `RDEF` chunks are stripped) to bind comparison shadow samplers, MatCap / Toon Ramp clamp samplers, `Texture2DArray` / `TextureCube` views, and character `cb0` lighting blocks (Body, Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, Face-HairShadow).
- **Multi-Mode Anti-Aliasing & Native NVIDIA DLSS 4 / DLAA**:
  - `ssaa2x` / `ssaa4x` — Linear HDR supersampling with box downsample (razor-sharp eyelashes, fabric detail, and ink outlines with zero temporal blur).
  - `taa` — 16-frame Halton sub-pixel jitter accumulation with Karis luminance weighting.
  - `dlaa`, `dlss-quality`, `dlss-balanced`, `dlss-perf`, `dlss-ultra-perf` — Native <strong>NVIDIA DLSS 4 Transformer (Preset K default; J/L/M/default supported)</strong> via direct x64 `_nvngx.dll` FFI, GPU HDR NaN/Inf sanitization UAV pass, and automatic negative `MipLODBias`.
- **In-Game Calibrated Tonemapping**: Default `"ingame"` tonemapper numerically calibrated against native Unity URP anime post-processing (crisp dark ink outlines, soft filmic highlight rolloff, and luma-preserving skin vibrance), plus `"srgb"`, `"reinhard"`, and `"aces"`.
- **Full Material & Pass Support**:
  - Translucent / sheer alpha blending (`"alpha"` / `"premul"`) with configurable `depth_write`.
  - Inverted-hull character outlines (`"cull": "front"`).
  - Optional stencil buffer & per-draw stencil test/write (`stencil_ref`, `stencil_func`, `stencil_pass`).
  - GPU execution of 3DMigoto CB-patching Compute Shaders (`cb2_patch_cs`, `IniParams` on `cs-t120`) and direct `cb2_float4_overrides`.
- **Complete DDS & WIC Texture Loader (`src/dds.rs`, `src/dx11.rs`)**: Supports `DX10` and legacy DX9 DDS (`BC1`–`BC7`, `*_TYPELESS`, depth formats, `TextureCube`, `TextureCubeArray`, `Texture2DArray`, full mip chains) plus `PNG`/`JPG` via WIC with automatic LUT-strip (`<= 32px`) mipmap protection.
- **Custom Orbit Camera & Reflection-Driven Lighting**: Orbit around any local-space target (`yaw_deg`, `pitch_deg`, `distance`, `fov_deg`, `roll_deg`) and sweep sun direction, tint, ambient fill, sheen, and Face SDF head basis (`cb0` registers patched safely per reflected shader layout).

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
| `tonemap` | `"ingame"` *(default)* | Matches native Unity URP contrast, dark ink outlines, and warm skin saturation. Avoid raw `"srgb"` for visual checks (lifts dark outlines to gray). |
| `exposure` | `1.0` *(default)* | Numerically calibrated for `"ingame"`. |
| `aa` | `"ssaa4x"` *(QA)* / `"dlaa"` *(preview)* | `"ssaa4x"` gives zero-blur pixel-accurate inspection of thin lines and fine textures; `"dlaa"` with `Preset K` tests DLSS 4 Transformer rendering. |
| `shadow_mode` / `shadow_cmp` | `"lit"` / `"le"` *(defaults)* | Automatically binds a fully-lit shadow map coupled to the comparison direction (`le` or `ge`). |
| `lighting.ambient_fill` | `0.26`–`0.36` | Keeps shaded skin/fabric readable without washing out cel contrast. |
| `lighting.sheen_intensity` / `sheen_power` | `0.04`–`0.05` / `5.5`–`6.0` | Balanced top/back rim sheen on Body/Sheer shaders. |
| Outlines | Pair base draws with `"cull": "front"` draws | Include the dump's companion outline draw IDs; filter `tex_overrides` to slots `0/1/2` on body outline draws. |

---

## Obtaining Local Shaders & DLSS Binaries (Copyright Notice)

> **Important:** Proprietary game shader binaries (`shaders/*.bin`) and NVIDIA's `nvngx_dlss.dll` are **NOT** included in this repository for copyright reasons. You must supply them from your own local installation.

1. **Extract `shaders/*.bin` locally**:
   - Capture a `FrameAnalysis` dump locally with APMI / 3DMigoto (with shader binary dumping enabled, e.g. `dump_cb dump_vb dump_ib dump_tex dds dump_sh` or from 3DMigoto's `ShaderCache` / dumped `*-vs.bin` and `*-ps.bin` files).
   - Copy your extracted `<hash>-vs.bin` and `<hash>-ps.bin` files into a local `shaders/` folder next to `apmi-offline-verifier.exe` (or pass `--shader-dir <path>` / set `"shader_dir"` in your scene JSON).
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
  --shader-dir <path>               (default: <exe_dir>\shaders or .\shaders)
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
  "shadow_mode": "lit",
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
    "sun_yaw_offset_deg": 20.0,
    "sun_pitch_deg": 30.0,
    "ambient_fill": 0.32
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
