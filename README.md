# apmi-offline-verifier v1.5

**Headless Hardware DirectX 11 Offline Shader Replay, 25 Semantic Pose Presets, SpringBone Physics, glTF 2.0 Motion Retargeting & Visual Verifier for Unity DX11 / APMI (3DMigoto) FrameAnalysis Dumps**

**English** | [한국어 (Korean)](README.ko.md)

---

## Overview

`apmi-offline-verifier` is a single-binary, zero-GUI Rust tool that replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` character draw calls directly on your DirectX 11 GPU — **without launching the game**. Point it at a JSON scene spec containing your `FrameAnalysis` dump, modded vertex/index buffers, texture overrides, or 3DMigoto CB-patch compute shaders, and it renders an in-game-accurate PNG preview — in rest pose, any of **25 built-in rig-agnostic semantic pose presets**, or full multi-frame physics/animation sequences.

## What's New in v1.5

v1.5 builds on v1.4's GPU-resolved batch renderer with new automated QA CLI flags, richer scene controls, and comprehensive DX11 / DLSS / physics / pose hardening — existing v1.4 JSON specs remain fully compatible.

- **Automated QA & Schema CLI Flags**:
  - `--permute-draws` — renders an extra reversed-opaque-draw-order pass (`<stem>_perm_rev.png`) and prints pixel diff to catch z-fighting and draw-order bugs.
  - `--lighting-sweep` — renders `day`, `night`, and `indoor` lighting variants (`<stem>_light_{day,night,indoor}.png`) in one invocation.
  - `--mip-bias <FLOAT>` — explicit `MipLODBias` override within D3D11 `[-16.0, 15.99]` for implicit-LOD wrap and clamp samplers.
  - `--dump-schema` / `--strict-schema` — emits the full v1.5 `scene.json` JSON Schema or promotes unknown JSON fields from warnings to fatal errors.
  - `--scene <path>` / `--config <path>` — explicit scene path aliases, plus up-front `--batch` input pre-flight validation (including case-insensitive derived output collision checks across base PNGs, `_perm_rev.png`, `_light_{day,night,indoor}.png`, sequence dirs, CSV, and APMR paths) and friendly directory-argument diagnostics.
- **New Scene, Camera, Rig & Motion Controls**:
  - `SceneSpec.transparent_bg` (preserves subpixel foreground alpha in output PNG; incompatible with `dlaa`/`dlss-*` — use `ssaa2x`, `ssaa4x`, `taa`, or `none`), `SceneSpec.clear_color_srgb` (sRGB `[0..255; 3]` background), `shadow_mode: "off"`, and empty/omitted `draws` calibration probes.
  - `CameraSpec.ortho_height` (true orthographic projection in meters when `> 0`), canonical snake_case `DrawSpec.depth_func` (`greater_equal | greater | equal | always | less_equal | less`, auto-clearing depth to `1.0` and switching projection to Forward-Z when `less_equal`/`less` is active), `vb2`/`vb3` auto-discovery & `.txt` byte-offset support, and null-tolerant `tex_overrides` / `cb2_float4_overrides`.
  - Declarative `RigSpec.followers` (`{ first_bone, last_bone, leader_bone }`) for unjointed finger/hair/helper ranges, `MotionSpec::Procedural` `lock_xz` & `root_flip_90` (90°/180° root-inversion stress preset), `SequenceSpec.{use_pose_camera, compare_part_id}`, generalized `frame_pattern` (`{:0N}`), and `ArmPose.overhead_deg`.
- **DX11 / DLSS / Pose / Physics Hardening**:
  - Fixed HDR readback RTV unbind hazard, DLSS post-evaluate D3D11 state reset + explicit `dlss_auto_exposure: false` preservation (zero double-exposure) + reusable scratch + automatic `R32G8X24_TYPELESS`→`R32_FLOAT` depth-plane copy (`depth_copy.hlsl`), 256 MiB scene-boundary cache eviction with file-stamp validation, `AaMode::None` jitter preservation, `--lighting-sweep` `shadow_mode: "auto"` rebinding, `follow_camera` orthonormal Face SDF yaw rotation, relative scene-parent-first input path resolution, IEEE-strict `skin4`/`skin8` NaN/Inf weight guards + surviving-weight position renormalization, `pose_09`/`pose_15`/`pose_18` arm-angle & floor-grounding fixes + proximal/distal half-correctives + `auto_ground` canonical aliases + unified world-space/ortho/transition `pose_frame::fit_builtin`, APMR dropout `root_repaired` hold & upfront path-aliasing guards, SpringBone in-place yaw teleport (`> 45°`) & post-cone capsule re-projection, `patch_vs_cb1_root` yaw/scale moonwalk fix, and deduplicated Mixamo/VRM/UE/Godot glTF humanoid aliases.

## Fast GPU Pipeline (v1.4+)

Existing scene JSON and CLI commands still work. The default path now resolves HDR and foreground coverage on the GPU when supported, reuses compatible render targets, and overlaps readback with lossless PNG encoding. This applies to a single sequence without any extra flags.

```powershell
# Render independent views that use the same, unchanged input files
.\apmi-offline-verifier.exe --batch front.json side.json back.json

# Save stage timings to a separate log
.\apmi-offline-verifier.exe --profile sequence.json 2> timings.log

# Use the previous PNG compression policy
.\apmi-offline-verifier.exe --compact-png scene.json

# Compare the CPU resolve path with a separate output path in the JSON
.\apmi-offline-verifier.exe --cpu-resolve reference.json
```

- **Batch inputs** — Set a distinct output path for each scene. `--batch` shares immutable input buffers across scene files for one invocation. If a later scene consumes an earlier output or files change between scenes, use separate invocations.
- **Output size** — The default fast PNG encoder can produce larger files. Both compression modes are lossless. Compare decoded RGBA values for pixel checks.
- **Diagnostics** — `--profile` writes stage timings and `resolve=gpu` or `resolve=cpu` to stderr. The renderer falls back to CPU resolve if the required GPU precision or resources are unavailable. `--cpu-resolve` keeps DX11 rendering active.
- **Errors** — If a later scene or simulation step fails, the renderer finishes earlier submitted frames in order. `RENDERED` and `POSE DONE` follow successful writes. The original error is preserved and the process exits with code 1.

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
- **25 Rig-Agnostic Semantic Pose Presets (`src/pose.rs`, `assets/poses/floor_poses_25.json`)**: Data-driven anatomical pose solver compiled directly into the binary — drives **any** character `RigSpec` across 25 kneeling, all-fours, seated, prone, supine, and side-lying floor poses via CLI (`--pose`, `--pose-camera`, `--list-poses`), static `"pose"` JSON blocks, or animated `"pose_preset"` sequence transitions (`transition_from` / `transition_sec`). Includes straight-down A-pose arm compensation, clavicle auto-sharing, gimbal-free leg flexing, 50% axial swing-twist (`*_Twist*`), 50% half-angle joint corrective helpers (`*_Corrective*` / `*_Half*`), automatic `Y = 0` floor grounding, and per-pose recommended `camera_hint` views.
- **Data-Driven Hierarchical SpringBone Physics Solver (`src/springbone.rs`, `src/rig.rs`, `src/xmath.rs`)**: Pure-Rust zero-dependency world-space Stormer-Verlet spring-bone solver with automatic substepping (`omega * s <= 0.3`), torso/chest/arm/thigh capsule colliders, cone angle limits, twist-free `shortest_arc` orientation rebuild, teleport guard (`> 0.50 m/frame`), `rigid`/`solver`/`recorded` switching, multi-pose/weight pivot recovery, and multi-part `PartRemapSpec` scattering — completely data-driven via JSON `RigSpec` for any character, hair, skirt, or ribbon chain.
- **Zero-Dep glTF 2.0 Humanoid Retargeter & CC0 1.0 Core Motion Bundle (`src/gltf_motion.rs`, `assets/motions/cc0_quaternius/apmi_cc0_core7.{gltf,bin}`)**: Loads glTF 2.0 animations directly (supporting Rigify `DEF-*`, Mixamo, VRM, Unreal, and Godot node aliases) with full root-to-hips FK evaluation (including negative-det reflected matrices), Mirror-X conjugation, A-pose ↔ T-pose arm bind-offset compensation, singularity-guarded swing-twist axial distribution (preventing knee/elbow candy-wrapping), procedural `dynamic_jump` and `root_flip_90`, and built-in `gltf_jump_sequence` (`Idle_Loop → Jump_Start → Jump_Loop + parabolic world_y → Jump_Land → Idle_Loop`). Ships with a lightweight 380 KB 7-clip CC0-1.0 bundle (`Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start`, `Jump_Loop`, `Jump_Land`, `Dance_Loop`).
- **DX11 GPU Skinning + Persistent Custom Physics CS Sequence Runner (`src/skinning.rs`, `src/sequence.rs`, `src/motion.rs`)**: Combines CPU SpringBone bone palettes with optional user-supplied GPU Pass-1 persistent physics CS (`u6` `PhysState`, dispatched strictly 1×/frame) and Pass-2 GPU skinning CS (`u7` bound directly as VB0 with zero CPU readback, plus built-in 4-bone/8-bone fallback), dynamic `vs-cb1` root translation/yaw patching, `APMR v1` recorded ring playback (including multi-character `filter_part_id`/`filter_bone_count`), CSV displacement telemetry, and `--compare-apmr` calibration metrics.

---

## 🤖 Recommended for Use with AI Agents

> **This tool has NO GUI by design — it is built to be driven by AI Agents.**
>
> **Zero-Context AI Agents: Read [`AGENTS.md`](AGENTS.md) first** for the complete `pose`, `sequence`, `motion` (all 7 variants), `RigSpec`, `draws[]` GPU skinning, and `physics_cs` HLSL register schemas without inspecting the Rust source.

`apmi-offline-verifier` shines when paired with an AI coding/modding agent (e.g., Antigravity, Claude Code, Codex, or custom pipelines) that generates declarative JSON scene specs, invokes the CLI in batch mode, inspects the rendered PNGs, and iterates automatically:

- **Zero-Launch Mod Verification**: Test mesh edits (`.buf`/`.ib`), texture edits (`.dds`/`.png`), and HLSL `IniParams` toggle combinations without booting the game client.
- **Extreme-Bend & Floor-Pose Deformation QA**: Stress-test knee/hip/elbow skinning weights, skirt/hair SpringBone settling, and clothing poke-through across all 25 built-in floor/kneeling/seated/lying poses in seconds (`--pose pose_01` .. `pose_25`).
- **Automated Multi-Angle & ≥3× Close-Up Visual QA**: Have your agent generate a batch of scene JSONs (front full-body, 3/4, back, close-ups on seams/joints/materials, lighting sweeps) in a single command (`apmi-offline-verifier shot1.json shot2.json ...` reuses the DX11 device, shader/texture caches, and DLSS context across scenes).
- **Deterministic Reproducibility**: Exact camera coordinates, pose presets, lighting registers, draw lists, and toggle states live in plain JSON for reproducible before/after visual comparisons.

### Recommended In-Game Fidelity Defaults (for AI Agents & Scripts)

| Setting | Recommended Value | Notes |
| --- | --- | --- |
| `tonemap` | `"ingame"` *(default)* | Runs the actual GPU `LutBuilder` + 6-Mip `Bloom` + Custom Luminance-Ratio ACES `UberPost` + sRGB pipeline. Avoid raw `"srgb"` for visual checks. |
| `exposure` / `bloom` | `1.0` / `"auto"` *(defaults)* | `"bloom"` accepts `"auto"` (`1.0x`), `"off"`, or a float multiplier (`0.0..=4.0`); background `clear_color` is masked out of bloom prefilter. |
| `aa` | `"ssaa4x"` *(QA)* / `"dlaa"` *(preview)* | `"ssaa4x"` gives zero-blur pixel-accurate inspection of thin lines and fine textures; `"dlaa"` with `Preset K` tests DLSS 4 Transformer rendering. |
| `shadow_mode` / `shadow_cmp` | `"lit"` *(or `"auto"`)* / `"le"` | `"lit"` binds a 100% unshadowed map; `"auto"` preserves `"dump"` 3D cascade shadows when pose & light direction match the dump and switches to `"lit"` automatically when geometry, lights, `pose`, `sequence`, or `skin_weights` are active. |
| `lighting.preset` | `"dump"` / `"day"` / `"night"` / `"menu"` / `"dorm"` / `"indoor"` / `"party"` | Synchronizes character `cb0` lighting, Day/Night toon ramp row, and post-processing `LutBuilder` / `Bloom` parameters to real extracted scene captures. |
| `lighting.follow_camera` | `false` *(default)* / `true` | Set `true` during 360° orbit inspection so key & rim lights track `camera.yaw_deg` instead of backlighting back views. |
| `lighting.ambient_fill` | `0.548` *(real in-game value)* | Matches native shadow fill brightness on Body/Sheer shaders (`0.45`–`0.58` range). |
| `lighting.sheen_intensity` / `sheen_power` | `0.07` / `3.0` *(real in-game values)* | Native top/back rim sheen parameters on Body/Sheer shaders (`spec_rim_scale: 1.20`). |
| Outlines | Pair base draws with `"cull": "front"` draws | Include the dump's companion outline draw IDs; filter `tex_overrides` to slots `0/1/2` on body outline draws. |

---

## Built-In Semantic Pose Presets (v1.3 — 25 Poses)

`apmi-offline-verifier` embeds [`assets/poses/floor_poses_25.json`](assets/poses/floor_poses_25.json) directly inside the executable — **zero character models or game meshes are bundled**. Every preset is defined purely in anatomical joint angles and auto-grounds the character to `Y = 0` on any humanoid `RigSpec` (including SpringBone hair/chest/skirt settling via `warmup_frames`).

### Quick Pose Usage

```powershell
# Print all 25 built-in pose IDs, categories, and aliases
.\apmi-offline-verifier.exe --list-poses

# Render a static single-pose scene (see examples/pose.example.json)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\pose.example.json

# Apply any preset (by id, number, or alias) to an existing skinned scene + snap to recommended camera
.\apmi-offline-verifier.exe --aa ssaa4x --pose pose_05 --pose-rig .\examples\rig.example.json --pose-camera scene.json
.\apmi-offline-verifier.exe --aa ssaa4x --pose prone_chin_prop --pose-rig .\my_char_rig.json --pose-camera scene.json

# Override built-in catalog with your own custom JSON pose file
.\apmi-offline-verifier.exe --list-poses --pose-file .\my_custom_poses.json
```

You can also animate smoothly between `"rest"` (or another preset) and a target pose inside `"sequence.motion"` using `"type": "pose_preset"` with `"transition_from"` and `"transition_sec"` (see [`AGENTS.md`](AGENTS.md)).

### All 25 Built-In Pose Presets

| ID | Category | Aliases | Description |
| --- | --- | --- | --- |
| `pose_01` | `kneeling` | `1`, `01`, `kneel_arch_back`, `kneel_look_up` | Kneel Arch Back Looking Up |
| `pose_02` | `all_fours` | `2`, `02`, `all_fours_rear_arch`, `kneel_hips_back` | All Fours Rear Hips High |
| `pose_03` | `kneeling` | `3`, `03`, `kneel_hands_front`, `w_sit_upright` | Kneeling Hands Placed Front |
| `pose_04` | `all_fours` | `4`, `04`, `all_fours_front_lean`, `crawl_forward` | All Fours Leaning Forward |
| `pose_05` | `prone` | `5`, `05`, `prone_chin_prop`, `stomach_chin_hands` | Prone Chin Propped On Hands |
| `pose_06` | `side_lying` | `6`, `06`, `side_lying_elbow`, `lounge_right_elbow` | Side Lying Propped On Elbow |
| `pose_07` | `seated` | `7`, `07`, `seated_one_knee_up`, `sit_lean_back_hand` | Seated Leaning Back One Knee Up |
| `pose_08` | `all_fours` | `8`, `08`, `all_fours_side_arch`, `cat_cow_arch` | All Fours Deep Back Arch |
| `pose_09` | `kneeling` | `9`, `09`, `kneel_front_hands_center`, `w_sit_front` | Front Kneel Hands Between Knees |
| `pose_10` | `seated` | `10`, `seated_elbow_on_knee`, `sit_casual_cross` | Seated Elbow Resting On Raised Knee |
| `pose_11` | `all_fours` | `11`, `all_fours_low_chest`, `crawl_hips_high` | All Fours Low Chest Hips High |
| `pose_12` | `seated` | `12`, `mermaid_hand_behind_head`, `side_sit_arm_up` | Mermaid Sit One Hand Behind Head |
| `pose_13` | `prone` | `13`, `prone_crossed_ankles`, `stomach_chin_crossed_legs` | Prone Chin Prop Crossed Ankles |
| `pose_14` | `seated` | `14`, `mermaid_sit_neat`, `side_sit_lap_hand` | Mermaid Side Sit Neat |
| `pose_15` | `kneeling` | `15`, `child_stretch`, `arms_extended_bow`, `puppy_stretch` | Kneeling Arms Stretched Forward |
| `pose_16` | `kneeling` | `16`, `kneel_crouch_forward`, `half_kneel_hands_down` | Half Kneel Leaning Forward |
| `pose_17` | `seated` | `17`, `seated_rear_look_back`, `straddle_look_over_shoulder` | Seated Rear Looking Over Shoulder |
| `pose_18` | `supine` | `18`, `supine_hands_behind_head`, `recline_knees_bent` | Reclining Hands Behind Head Knees Up |
| `pose_19` | `all_fours` | `19`, `all_fours_elbows_rear`, `puppy_elbows_hips_high` | All Fours On Elbows Hips High |
| `pose_20` | `seated` | `20`, `seated_hug_knees`, `knees_to_chest` | Seated Hugging Knees |
| `pose_21` | `side_lying` | `21`, `side_lying_head_on_hand`, `lazy_side_recline` | Side Lying Head Propped On Hand |
| `pose_22` | `all_fours` | `22`, `kneel_lunge_rear`, `all_fours_one_leg_back` | Kneeling Lunge One Leg Extended Back |
| `pose_23` | `kneeling` | `23`, `wide_straddle_kneel`, `frog_sit_hands_center` | Wide Straddle Kneel Hands Center |
| `pose_24` | `supine` | `24`, `supine_legs_up`, `back_lying_legs_raised` | Supine Lying Legs Raised In Air |
| `pose_25` | `seated` | `25`, `seated_lounge_hip_roll`, `side_lounge_hand_support` | Seated Lounge Hand Supporting Back |

---

## Obtaining Local Shaders & DLSS Binaries (Copyright Notice)

> **Important:** Proprietary game shader binaries (`shaders/*.bin`), character models/meshes/textures, `FrameAnalysis` dumps, and NVIDIA's `nvngx_dlss.dll` are **NOT** included in this repository for copyright reasons. You must supply them from your own local installation.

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
The build uses the Windows FXC runtime (`d3dcompiler_47.dll`) to compile built-in HLSL. Custom HLSL remains a runtime input. The output queue integration tests require a DX11 device that supports GPU resolve.

```powershell
# Run the unit and output queue integration tests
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
  --scene, --config <path>          Explicit alias for a scene JSON path
  --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>
  --batch                           Reuse fixed inputs across independent scenes (up-front pre-flight check)
  --profile                         Print stage timings and resolve path to stderr
  --compact-png                     Use the previous lossless PNG compression settings
  --cpu-resolve                     Use the CPU reference path for AA resolve
  --bloom <auto|off|FLOAT>          (default: auto = 1.0x)
  --mip-bias <FLOAT>                Explicit MipLODBias override [-16.0, 15.99] for wrap & clamp samplers
  --permute-draws                   Also render reversed opaque draw-order <stem>_perm_rev.png + pixel diff
  --lighting-sweep                  Also render day, night, and indoor variants <stem>_light_{day,night,indoor}.png
  --dump-schema                     Print full scene.json JSON Schema and exit 0
  --strict-schema                   Treat unknown JSON fields as fatal errors instead of warnings
  --shader-dir <path>               (default: <exe_dir>\shaders or .\shaders)
  --shader-cache-dir <path>         (optional fallback ShaderCache for *_regex.bin)
  --dlss-dir <path>                 (default: <exe_dir> or APMI_DLSS_DIR)
  --dlss-preset <K|J|L|M|default>   (default: K, DLSS 4 Transformer)
  --dlss-auto-exposure <true|false> (default: false)
  --dlss-jitter-sign <1|-1>         (default: 1)
  --temporal-frames <N>             (default: auto per DLSS scale / 16)
  --native-mode <rigid|solver|recorded>  (override RigSpec chain mode)
  --phys-strength <FLOAT>           (override custom Pass-1/2 physics CS strength)
  --compare-apmr <path>             (evaluate solver mm RMS/max vs APMR v1 recording)
  --pose <id|alias>                 (apply a semantic pose preset, e.g. pose_01..pose_25)
  --pose-file <path>                (external pose catalog JSON overriding built-in presets)
  --pose-rig <preset|path>          (rig preset or JSON path when using --pose)
  --pose-camera                     (snap camera to the pose preset's recommended view)
  --list-poses                      (list available pose presets and exit)
  -h, --help                        Show help
```

Example:

```powershell
# Static single-frame preview
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\scene.example.json

# Static single-pose preview with 25 built-in presets (see examples/pose.example.json)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\pose.example.json
.\apmi-offline-verifier.exe --aa ssaa4x --pose pose_18 --pose-camera examples\pose.example.json

# Multi-frame SpringBone + glTF Jump Sequence (see examples/sequence_jump.example.json)
.\apmi-offline-verifier.exe --aa ssaa2x --shader-dir .\shaders examples\sequence_jump.example.json
```

---

## Minimal JSON Scene Spec

See [`examples/scene.example.json`](examples/scene.example.json) for a static template and [`examples/pose.example.json`](examples/pose.example.json) for a single-pose template using placeholder paths:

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

## Poses, Sequences, Built-In Motions & Custom Rig Templates

- **AI Agent Full Schema Reference**: [`AGENTS.md`](AGENTS.md)
- **Built-In / Bundled Poses & Motions (ready out-of-the-box, no downloads required)**:
  - **25 Built-In Semantic Pose Presets** ([`assets/poses/floor_poses_25.json`](assets/poses/floor_poses_25.json)): `pose_01`..`pose_25` (kneeling, all-fours, seated, prone, supine, side-lying) — usable via `--pose`, static `"pose"` JSON blocks, or `"type": "pose_preset"` sequence transitions.
  - **Bundled CC0 1.0 glTF 2.0 Pack** ([`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf), `380 KB`): `Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start`, `Jump_Loop`, `Jump_Land`, `Dance_Loop`
  - **Built-In Composite Jump Sequence (`"type": "gltf_jump_sequence"`)**: `Idle_Loop → Jump_Start → Jump_Loop (+ parabolic world_y) → Jump_Land → Idle_Loop`
  - **Built-In Procedural Presets (`"type": "procedural"`)**: `idle`, `jump`, `walk`, `turn360`, `jump_walk_turn`, `dynamic_jump`, `root_flip_90` (with optional `"lock_xz": true`)
- **Single-Pose Scene Template**: [`examples/pose.example.json`](examples/pose.example.json)
- **Jump Sequence Scene Template**: [`examples/sequence_jump.example.json`](examples/sequence_jump.example.json)
- **Custom Character `RigSpec` Template**: [`examples/rig.example.json`](examples/rig.example.json) (100% character-agnostic JSON defining joints, `*_Twist*` / `*_Corrective*` helpers, chest/hair/skirt/ribbon spring chains, and capsule colliders; a synthetic 40-bone smoke-test rig is also available via `"rig": { "preset": "example_humanoid" }`)

---

## Credits

- <strong>Gemini 4 Neon (XHigh) / Antigravity (Google DeepMind)</strong> : Architecture, Rust DX11 / NGX DLSS / GPU skinning sequence & pose pipeline integration, half-angle joint correctives, DXBC bytecode reflection & visual QA
- <strong>Claude Opus 5.6 (Claude Code CLI)</strong> : Pure-Rust `xmath`/`rig`/`motion`/`springbone`/`gltf_motion` core physics solver, glTF 2.0 retargeter, `pose` semantic engine & 25-pose catalog authoring, and code audit
- <strong>noire113-dev</strong> : Project direction, real-game capture & testing, visual QA feedback & release curation

## License

Released under the [MIT License](LICENSE).
