# AGENTS.md — Zero-Context AI Agent Operating Guide (`apmi-offline-verifier` v1.5)

> **Purpose**: Everything an AI coding/modding agent with **zero prior context** needs to run static DX11 visual QA, apply any of the **25 built-in semantic pose presets**, build custom `RigSpec` files for **any** character/hair/skirt/ribbon, drive CC0 glTF 2.0 animations, run hierarchical CPU `SpringBone` + GPU custom physics CS sequences, and inspect results — **without reading the Rust source code**.

---

## 1. Quick Mental Model
`apmi-offline-verifier` is a single-binary, headless Windows DirectX 11 Rust CLI tool with three execution modes:
- **Static Mode** (neither `"pose"` nor `"sequence"` block in JSON): Replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` draw calls (`*-vs.bin` / `*-ps.bin`) with custom buffers/textures/camera/lighting/AA/DLSS 4 + exact GPU `LutBuilder → 6-Mip Bloom → Custom ACES UberPost → sRGB` into a PNG.
- **Single-Pose Mode** (`"pose"` block in JSON or `--pose <id|alias>` on CLI): Evaluates any semantic pose from the built-in 25-pose catalog (or a custom `--pose-file` JSON) on any humanoid `RigSpec`, auto-grounds the character to `Y = 0`, warms up CPU `SpringBone` + optional GPU `physics_cs` for `warmup_frames`, optionally snaps the camera to the pose's `camera_hint` (`use_pose_camera: true` / `--pose-camera`), skins the mesh on the GPU, and renders one PNG (`output_png`).
- **Sequence Mode** (`"sequence"` block present): Per frame, runs:
  1. `MotionSpec` (`gltf_jump_sequence`, `gltf_clip`, `recorded` APMR v1, `procedural`, `key_pose`, `static_dump`, or `pose_preset`) → base bone palette (`cs-t2`, 64 B/bone row-major `Mat4`) + world `RootPose`.
  2. CPU `SpringBoneSolver` (world-space Stormer-Verlet, automatic substepping `omega * s <= 0.3`, capsule push-out, cone limits, twist-free `shortest_arc`, teleport guard `> 0.50 m/frame`).
  3. Multi-part scatter (`PartRemapSpec`, optional) for separate hair/accessory palettes.
  4. Hardware DX11 GPU Pass 1 (optional custom persistent physics CS on `u6`, dispatched **strictly 1×/frame**) + Pass 2 (custom or built-in 4-bone/8-bone GPU skinning CS writing posed 40 B/vtx VB0 directly into `u7` bound as `D3D11_BIND_VERTEX_BUFFER`, **zero CPU readback**).
  5. Per-frame `vs-cb1` root translation/yaw patching + optional `camera_follow_root_y` + dynamic Face SDF `head_forward`/`head_right`.
  6. Freeze posed VB0 → AA render (`none`/`ssaa2x`/`ssaa4x`/`taa`/`dlaa`/`dlss-*`) + GPU `run_ingame_post` → PNG + CSV telemetry.

**100% Character-Agnostic**: Zero game-character models, textures, bone IDs, or character presets are hardcoded in this repository. Any character works by supplying a custom JSON `RigSpec` (`examples/rig.example.json` shows the exact format).

---

## 1.5 Built-In Pose Presets & Bundled Motions (Ready Out-of-the-Box — No External Downloads Needed!)
You do **NOT** need to search for or download external poses or animations to test skinning, extreme joint bends, or physics. Four sets ship directly inside this repo/binary:

1. **25 Built-In Rig-Agnostic Semantic Pose Presets** — [`assets/poses/floor_poses_25.json`](assets/poses/floor_poses_25.json) (compiled into the binary; list anytime via `--list-poses`):
   - **Kneeling (6)**: `pose_01` (`kneel_arch_back`, `kneel_look_up`), `pose_03` (`kneel_hands_front`, `w_sit_upright`), `pose_09` (`kneel_front_hands_center`, `w_sit_front`), `pose_15` (`child_stretch`, `arms_extended_bow`, `puppy_stretch`), `pose_16` (`kneel_crouch_forward`, `half_kneel_hands_down`), `pose_23` (`wide_straddle_kneel`, `frog_sit_hands_center`)
   - **All-Fours (6)**: `pose_02` (`all_fours_rear_arch`, `kneel_hips_back`), `pose_04` (`all_fours_front_lean`, `crawl_forward`), `pose_08` (`all_fours_side_arch`, `cat_cow_arch`), `pose_11` (`all_fours_low_chest`, `crawl_hips_high`), `pose_19` (`all_fours_elbows_rear`, `puppy_elbows_hips_high`), `pose_22` (`kneel_lunge_rear`, `all_fours_one_leg_back`)
   - **Seated (7)**: `pose_07` (`seated_one_knee_up`, `sit_lean_back_hand`), `pose_10` (`seated_elbow_on_knee`, `sit_casual_cross`), `pose_12` (`mermaid_hand_behind_head`, `side_sit_arm_up`), `pose_14` (`mermaid_sit_neat`, `side_sit_lap_hand`), `pose_17` (`seated_rear_look_back`, `straddle_look_over_shoulder`), `pose_20` (`seated_hug_knees`, `knees_to_chest`), `pose_25` (`seated_lounge_hip_roll`, `side_lounge_hand_support`)
   - **Prone (2)**: `pose_05` (`prone_chin_prop`, `stomach_chin_hands`), `pose_13` (`prone_crossed_ankles`, `stomach_chin_crossed_legs`)
   - **Supine (2)**: `pose_18` (`supine_hands_behind_head`, `recline_knees_bent`), `pose_24` (`supine_legs_up`, `back_lying_legs_raised`)
   - **Side-Lying (2)**: `pose_06` (`side_lying_elbow`, `lounge_right_elbow`), `pose_21` (`side_lying_head_on_hand`, `lazy_side_recline`)
   - Every pose also accepts its bare numeric alias (`"1"`..`"25"`, `"01"`..`"09"`).
2. **Bundled CC0 1.0 glTF 2.0 7-Clip Motion Pack** — [`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf) + `.bin` (`380 KB`, Quaternius Universal Animation Library, CC0 1.0 Public Domain):
   - **`Idle_Loop`**, **`Walk_Loop`**, **`Sprint_Loop`**, **`Jump_Start`**, **`Jump_Loop`**, **`Jump_Land`**, **`Dance_Loop`**
3. **Built-In Composite Jump Sequence (`"type": "gltf_jump_sequence"`)**:
   - Uses `assets/motions/cc0_quaternius/apmi_cc0_core7.gltf` by default and automatically crossfades **`Idle_Loop → Jump_Start → Jump_Loop (+ parabolic world_y arc) → Jump_Land → Idle_Loop`**, feeding vertical jump acceleration to both CPU `SpringBone` and GPU `physics_cs`.
4. **Built-In Procedural Motions (`"type": "procedural"`, zero files required)**:
   - **`idle`**, **`jump`**, **`walk`**, **`turn360`**, **`jump_walk_turn`**, **`dynamic_jump`** (1.8 s full-body seamless in-place jump using full leg/arm/torso kinematics), **`root_flip_90`** (90°/180° root-inversion stress motion). Supports `"lock_xz": true` to keep XZ locomotion at origin.

---

## 2. Build, Test & CLI Reference

### v1.5 stabilization, QA features, and output behavior

- **v1.5 QA & schema flags**: `--dump-schema` prints the exact v1.5 JSON Schema and exits 0; `--strict-schema` turns unknown JSON fields into fatal errors; `--permute-draws` renders reversed opaque draw order (`<stem>_perm_rev.png`) + pixel diff (static/single-pose); `--lighting-sweep` renders `day`/`night`/`indoor` variants (`<stem>_light_{day,night,indoor}.png`, auto-rebinding `shadow_mode: "auto"` to lit per variant); `--mip-bias <FLOAT>` overrides implicit-LOD multi-mip sampler `MipLODBias` within D3D11 `[-16.0, 15.99]`; `--scene`/`--config <path>` explicitly supply a scene JSON path.
- **v1.5 fidelity & engine hardening**: Unbinds RTVs before HDR readback; resets D3D11 state, honors explicit `dlss_auto_exposure: false` without double-exposure, matches `DLSS_FLAG_DEPTH_INVERTED` to scene depth convention, and auto-copies `R32G8X24_TYPELESS`→`R32_FLOAT` depth (`src/hlsl/depth_copy.hlsl`) for DLSS; evicts cached GPU resources above 256 MiB between scenes with `FileStamp` invalidation; preserves dump jitter in `AaMode::None` and guards VS/PS camera patching, refits, & jitter with `cb0_has_camera_layout` before patching; binds/clears trailing VS SRV slots per draw (`max_vs_srvs`); supports `vb2`/`vb3` auto-discovery & `.txt` offsets, canonical snake_case `DrawSpec.depth_func` (`greater_equal | greater | equal | always | less_equal | less`, auto-matching Reverse-Z vs Forward-Z D3D `[0,1]` camera projection and depth clear), `CameraSpec.ortho_height`, true premultiplied-alpha `SceneSpec.transparent_bg` (preserves original draw order, FP16 sentinel `[0,0,0,-1024]` + SRV/write-only-UAV `stamp_opaque_alpha.hlsl` + premul resolve/bloom-before-unpremul + zero background bleed; incompatible with `dlaa`/`dlss-*`), ACES RRT+ODT symmetric chroma (`y * (y - w)`), `ShadowMode::Lit` cubemap polarity matching `shadow_cmp`, `SceneSpec.clear_color_srgb`, `shadow_mode: "off"`, relative scene-parent-first path resolution, upfront single/multi-scene/`--batch` & write-time `ProtectedInputs` + NTFS hardlink/indirect-input (glTF `.bin`, auto `.bin` shaders, post CB/curves) overwrite guards, hardened `frame_pattern` validation (including Windows superscript `COM¹..³`/`LPT¹..³`), `pose_frame::fit_builtin` unified world-space/ortho/transition framing with `vb0_byte_offset` & clean `reset_physics_state` after target pre-sampling, `pose_15` floor grounding & proximal/distal half-corrective parenting, declarative `RigSpec.followers`, APMR dropout `root_repaired` hold & upfront sequence path-aliasing checks, explicit shared-dump `vb0_is_shared_dump` provenance, SpringBone in-place yaw teleport (`> 45°`) & post-cone capsule re-projection, IEEE-strict `skin4`/`skin8` NaN/Inf weight guards + surviving-weight position renormalization, finite/bounded `hips_curve` duration validation, and tiered 2-bone & 3-bone Mixamo/VRM/UE/Godot/Rigify glTF spine/bone aliases (plus percent-decoded external `.bin` URIs).
- Build on Windows with MSVC and the FXC runtime. `compile_shaders.rs` compiles the built-in sources from `src/hlsl` (`resolve`, `ingame_post`, `sanitize_hdr`, `depth_copy`, `stamp_opaque_alpha`, `skin4`, `skin8`). Custom input shaders still compile at runtime.
- `src/resolve.rs` performs GPU resolve and foreground statistics with a CPU fallback. `src/targets.rs` and `src/post.rs` reuse compatible resources. `src/assets.rs` scopes input reuse, and `src/output.rs` manages the readback queue, parallel lossless encoding and ordered writes.
- Existing JSON needs no migration. A single sequence already pipelines its frames. Use `--batch` only for independent jobs whose inputs stay fixed (`--batch` pre-flight validates inputs and rejects Windows case-insensitive output collisions across base PNGs, `_perm_rev.png`, `_light_{day,night,indoor}.png`, sequence dirs, CSV, and APMR paths up-front). Give each job unique outputs. Start separate processes if files change or one job generates the next job's input.
- Keep the queue owned by the batch through submission. Drain submitted work on errors and preserve the original failure. A successful write must precede `RENDERED` and `POSE DONE`. Drain before `SEQUENCE DONE`. The regression command is `cargo test --release --locked --test pending_output -- --test-threads=1`. Keep the read-only JSON fixtures in `tests/fixtures/덤프`.
- For profiling, inspect stderr for the resolve path and stage timings. Compare decoded pixels and CSV/APMR contents. Independent GPU runs may differ slightly. The default PNG settings favor speed and may increase file size.

```powershell
# Run the unit and CLI integration tests
cargo test

# Build optimized release binary -> target\release\apmi-offline-verifier.exe
cargo build --release

# List all 25 built-in pose presets (or a custom catalog with --pose-file)
.\apmi-offline-verifier.exe --list-poses

# Single-pose static preview (see examples/pose.example.json)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\pose.example.json
.\apmi-offline-verifier.exe --aa ssaa4x --pose pose_05 --pose-rig .\examples\rig.example.json --pose-camera scene.json

# Batch static preview (reuses DX11 device, shader/texture caches, and DLSS handle)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders shot1.json shot2.json

# Independent jobs with fixed input files, fast mode and timings
.\apmi-offline-verifier.exe --batch --profile shot1.json shot2.json

# Reference resolve and previous lossless compression policy
.\apmi-offline-verifier.exe --cpu-resolve --compact-png reference.json

# Dynamic physics + glTF jump sequence
.\apmi-offline-verifier.exe --aa ssaa2x --shader-dir .\shaders examples\sequence_jump.example.json

# A/B physics overrides & calibration against an APMR v1 recording
.\apmi-offline-verifier.exe --native-mode rigid  --phys-strength 1.0 sequence.json
.\apmi-offline-verifier.exe --native-mode solver --phys-strength 0.0 sequence.json
.\apmi-offline-verifier.exe --native-mode solver --phys-strength 1.0 --compare-apmr rec.buf sequence.json
```

| CLI Flag | Values | Default / Purpose |
| --- | --- | --- |
| `--scene`, `--config` | `<path>` | Explicit alias for passing a scene JSON path |
| `--aa` | `none \| ssaa2x \| ssaa4x \| taa \| dlaa \| dlss-quality \| dlss-balanced \| dlss-perf \| dlss-ultra-perf` | `ssaa4x` for pixel-accurate QA; `ssaa2x` for fast sequences; `dlaa` (`Preset K`) for DLSS 4 preview |
| `--batch` | *(flag)* | Reuse fixed inputs across independent scenes (with up-front pre-flight check) |
| `--profile` | *(flag)* | Print stage timings and resolve path to stderr |
| `--compact-png` | *(flag)* | Use the previous lossless PNG compression settings |
| `--cpu-resolve` | *(flag)* | Use the CPU reference path for AA resolve |
| `--bloom` | `auto \| off \| FLOAT` | `auto` (`1.0x`) |
| `--mip-bias` | `FLOAT` (`-16.0..=15.99`) | Explicit `MipLODBias` override (D3D11 range) for wrap & clamp samplers |
| `--permute-draws` | *(flag)* | Also render reversed opaque draw-order `<stem>_perm_rev.png` + pixel diff |
| `--lighting-sweep` | *(flag)* | Also render `day`, `night`, and `indoor` variants (`<stem>_light_{day,night,indoor}.png`) |
| `--dump-schema` | *(flag)* | Print full v1.5 `scene.json` JSON Schema to stdout and exit 0 |
| `--strict-schema` | *(flag)* | Treat unknown JSON fields as fatal errors instead of warnings |
| `--shader-dir` | `<dir>` | `<exe_dir>\shaders` or `.\shaders` (user-extracted `*-vs.bin`/`*-ps.bin`) |
| `--shader-cache-dir` | `<dir>` | Optional fallback `ShaderCache` for `*_regex.bin` |
| `--dlss-dir` | `<dir>` | `<exe_dir>` or `APMI_DLSS_DIR` containing user's local `nvngx_dlss.dll` |
| `--dlss-preset` | `K \| J \| L \| M \| default` | `K` (DLSS 4 Transformer) |
| `--native-mode` | `rigid \| solver \| recorded` | Overrides `native_mode` on all `RigSpec.chains` |
| `--phys-strength` | `FLOAT` (`0.0`+) | Overrides `physics_cs.phys_strength` |
| `--compare-apmr` | `<path>` | Computes per-chain `rms`/`max`/`peak_disp` (mm) vs an `APMR v1` recording |
| `--pose` | `<id \| alias>` | Applies a semantic pose preset (`pose_01`..`pose_25`, `1`..`25`, or alias) to static or sequence scenes |
| `--pose-file` | `<path>` | Overrides the built-in 25-pose catalog with an external JSON catalog |
| `--pose-rig` | `<preset \| path>` | Supplies or overrides the `RigSpec` (`example_humanoid` or JSON path) when using `--pose` |
| `--pose-camera` | *(flag)* | Snaps `camera` to the selected pose preset's `camera_hint` |
| `--list-poses` | *(flag)* | Lists all available poses (from built-in catalog or `--pose-file`) and exits |

---

## 3. Coordinate & Math Conventions (CRITICAL!)
- **Character Rest Space**: Right-handed-style meters: **`+Y` = Up**, **`+Z` = Forward**, **`-X` = Character Left**, **`+X` = Character Right**.
- **Bone Matrix (`cs-t2`)**: 64 bytes/bone = 4× `float4` **row-major, row-vector** (`p_posed = p_rest * R + t`, translation in row 3 bytes `48..60`). Identity matrix = rest pose.
- **Mesh VB0**: 40 bytes/vertex = `float3 pos` (`@0`), `float3 normal` (`@12`), `float4 tangent` (`@24`, preserving `tangent.w` handedness).
- **Skin Weights (`skin_weights`)**:
  - **4-bone (`stride = 32 B/vtx`)**: `float4 weights` (`@0..16`) + `uint4 bone_indices` (`@16..32`).
  - **8-bone (`stride = 64 B/vtx`)**: `float4 w0..3` (`@0..16`) + `float4 w4..7` (`@16..32`) + `uint4 b0..3` (`@32..48`) + `uint4 b4..7` (`@48..64`).
- **Semantic Pose Solver (`src/pose.rs`) & glTF 2.0 Retargeter (`src/gltf_motion.rs`)**:
  - Both drive the same 22-slot humanoid joint naming convention and **never overwrite** spring-chain bones listed in `RigSpec.chains` (leaving them free for `SpringBoneSolver`).
  - **Twist helpers (`*twist*`)**: Automatically receive 100% of parent limb swing + 50% axial twist via swing-twist decomposition (`halve_axial_twist`).
  - **Corrective / half-angle joint helpers (`*corrective*` / `*half*`)**: In `PoseSolver`, joints whose names contain `corrective` or `half` (case-insensitive) automatically blend **50% SLERP** between their proximal and distal adjoining limbs (supporting both proximal-parented helpers like `Knee_L_Corrective` under `Thigh_L` and distal-parented helpers under `Shin_L`) so deep bends deform smoothly without stepping.
  - **Auto-grounding**: `PoseSolver` shifts the posed skeleton vertically so the lowest contact joint (`ground.contacts`) sits at `Y = 0 + ground.y_offset_m`.
  - **glTF 2.0**: Bundled CC0 1.0 asset [`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf) (`380 KB`) applies full `Rig → root(-90° X) → DEF-hips` FK, Mirror-X conjugation (`+X left → -X left`), and A-pose ↔ T-pose arm bind offset (`a_pose_deg`, default `35.0°`).

---

## 4. Complete Scene JSON Schema (Exact `serde` Field Names)

### 4.1 Top-Level Scene Fields & Recommended QA Defaults
| Field | Type / Default | Notes |
| --- | --- | --- |
| `width` / `height` | `u32` (`1024` / `1024`) | Output PNG size |
| `clear_color` / `clear_color_srgb` | `[f32; 4]` / `[u8; 3]?` | Linear RGBA background (masked out of bloom), or sRGB `0..255` RGB converted to linear |
| `transparent_bg` | `bool` (`false`) | When `true`, renders into a transparent premultiplied-alpha HDR pipeline (original draw order preserved, FP16 sentinel + SRV/UAV-copy `stamp_opaque_alpha`, premul resolve/bloom, pre-tonemap un-premultiply) and outputs straight-alpha PNG with zero clear-color bleed. Incompatible with `dlaa`/`dlss-*` (use `ssaa2x`, `ssaa4x`, `taa`, or `none`) |
| `tonemap` | `"ingame"` *(default)* | Also `"ingame_legacy"`, `"srgb"`, `"reinhard"`, `"aces"` |
| `exposure` / `bloom` | `1.0` / `"auto"` | `"bloom"` accepts `"auto"`, `"off"`, or float |
| `shadow_mode` / `shadow_cmp` | `"lit"` / `"off"` / `"dump"` / `"auto"` / `"le"` | `"auto"` switches to `"lit"` whenever `pose`, `sequence`, `skin_weights`, mesh edits, or lighting rotations are active; `"off"` disables dump shadow maps |
| `aa` | `"ssaa4x"` / `"ssaa2x"` / `"dlaa"` | See CLI `--aa` |
| `camera` | `{ target_local, yaw_deg, pitch_deg, distance, fov_deg, roll_deg?, ortho_height? }` | Orbit camera in character local space; set `ortho_height > 0` for true orthographic projection (meters) |
| `lighting` | `{ preset?, follow_camera?, ambient_fill?, sheen_intensity?, sheen_power?, ... }` | `preset`: `"dump"\|"day"\|"night"\|"menu"\|"dorm"\|"indoor"\|"party"`. Set `follow_camera: true` for 360° orbit (also rotates Face SDF head basis) |
| `draws` | `DrawSpec[]` *(default `[]`)* | Include paired outline draws (`"cull": "front"`) sharing the same `skin_group`; supports `vb2`/`vb3` paths/strides, `depth_func` (`"greater_equal"\|"greater"\|"equal"\|"always"\|"less_equal"\|"less"`), and null-tolerant `tex_overrides`/`cb2_float4_overrides`. Empty/omitted `draws` is valid for calibration probes |
| `pose` | `PoseSceneSpec?` | Include for single-frame static posed render (see 4.3a & [`examples/pose.example.json`](examples/pose.example.json)) |
| `sequence` | `SequenceSpec?` | Include for multi-frame physics/motion (mutually exclusive with static `pose` — `sequence` takes precedence) |
| `output_png` | `string` | Required in static & single-pose modes; ignored in sequence mode (uses `sequence.output_dir`) |

### 4.2 `draws[]` GPU Skinning Fields (Optional per Draw)
Add these to any `DrawSpec` that should be dynamically skinned on the GPU during `pose` or `sequence` rendering. **Always set the same `"skin_group"` on companion Color + Outline + Sub-mesh draws that share the same VB0/weights** so Pass 2 runs **once per mesh**, not once per draw!

```json
{
  "dump_dir": "C:/path/to/FrameAnalysis-dump",
  "draw_id": "000100",
  "vb0_path": "C:/path/to/rest_vb0.buf",
  "vb0_stride": 40,
  "vb1_path": "C:/path/to/vb1_uv.buf",
  "vb1_stride": 16,
  "ib_path": "C:/path/to/mesh.ib",
  "ib_format": "u32",
  "cull": "none",

  "skin_rest_vb0": "C:/path/to/rest_vb0.buf",
  "skin_weights": "C:/path/to/weights.buf",
  "skin_weights_stride": 32,
  "skin_phys_mask": "C:/path/to/phys_mask.buf",
  "skin_cs_hlsl": "C:/path/to/custom_pass2_skin.hlsl",
  "skin_part_id": null,
  "skin_group": "main_body"
}
```
- `skin_rest_vb0`: Defaults to `vb0_path` if omitted.
- `skin_weights`: Required to enable GPU skinning on this draw.
- `skin_weights_stride`: `32` (4-bone) or `64` (8-bone); auto-inferred from `weights_bytes / vertex_count` if omitted.
- `skin_cs_hlsl`: Optional custom Pass-2 HLSL. Omit to use built-in native 4-bone/8-bone GPU skinning CS.
- `skin_phys_mask`: Optional 16 B/vtx mask buffer bound to `t103` for custom Pass-2 physics CS.
- `skin_part_id`: Optional `u32` matching a `RigSpec.parts[].part_id` (e.g. separate hair palette); omit to use the canonical palette.

### 4.3a `pose` Block (`PoseSceneSpec`) — Single-Frame Posed Render
See [`examples/pose.example.json`](examples/pose.example.json) for a full copy-pasteable template.

```json
"pose": {
  "rig": { "path": "./examples/rig.example.json" },
  "preset": "pose_05",
  "poses_path": null,
  "facing_yaw_deg": 0.0,
  "use_pose_camera": true,
  "substep_hz": 240.0,
  "warmup_frames": 25,
  "native_mode": "solver",
  "physics_cs": null,
  "apply_root_to_cb1": true
}
```
- `preset`: Built-in pose ID (`"pose_01"`..`"pose_25"`), number (`"1"`..`"25"`), or alias (e.g. `"prone_chin_prop"`, `"mermaid_sit_neat"`).
- `poses_path`: Optional external pose catalog JSON path (overrides built-in `floor_poses_25.json`).
- `use_pose_camera`: When `true` (or `--pose-camera`), replaces `scene.camera` with the pose's `camera_hint`.
- `warmup_frames`: Number of 60 Hz SpringBone + optional `physics_cs` settling steps before capturing `output_png` (default `30`).
- `native_mode`: Optional `"solver" | "rigid" | "recorded"` override for all spring chains.

### 4.3b `sequence` Block (`SequenceSpec`)
```json
"sequence": {
  "rig": { "path": "examples/rig.example.json" },
  "motion": { "...see 4.4..." },
  "substep_hz": 240.0,
  "warmup_frames": 30,
  "native_mode_override": null,
  "physics_cs": {
    "pass1_hlsl": "C:/path/to/custom_pass1_phys.hlsl",
    "phys_state_bytes": 1536,
    "phys_strength": 1.0,
    "chest_scale": 1.0,
    "glute_scale": 1.0,
    "is_party": false
  },
  "apply_root_to_cb1": true,
  "camera_follow_root_y": false,
  "use_pose_camera": false,
  "output_dir": "output/seq",
  "frame_pattern": "frame_{:04}.png",
  "frame_step": 6,
  "max_render_frames": null,
  "metrics_csv": "output/metrics.csv",
  "export_palettes_apmr": null,
  "compare_recorded_path": null,
  "compare_part_id": null
}
```
- `rig` accepts three untagged forms:
  1. `{ "path": "path/to/my_rig.json" }` *(required for real characters — see [`examples/rig.example.json`](examples/rig.example.json))*
  2. `{ "preset": "example_humanoid" }` *(synthetic 40-bone textbook rig for quick smoke tests)*
  3. Inline full `RigSpec` JSON object.
- `physics_cs` is **optional** (omit when testing pure CPU `SpringBone` without custom HLSL physics).
- `frame_step`: Simulates **every** frame (`dt`) for accurate physics integration, but only renders every Nth frame to PNG (`frame_step: 1` renders all frames).

### 4.4 `sequence.motion` — All 7 Supported Variants (`#[serde(tag = "type")]`)

1. **`gltf_jump_sequence`** (`Idle_Loop → Jump_Start → Jump_Loop + parabolic world_y → Jump_Land → Idle_Loop`):
   ```json
   {
     "type": "gltf_jump_sequence",
     "gltf_path": "./assets/motions/cc0_quaternius/apmi_cc0_core7.gltf",
     "fps": 60.0,
     "a_pose_deg": 35.0,
     "idle_lead_sec": 0.40,
     "jump_loop_sec": 0.22,
     "idle_tail_sec": 0.45,
     "blend_sec": 0.10,
     "peak_height_m": 0.26,
     "repeats": 2,
     "lock_xz": true
   }
   ```
2. **`gltf_clip`** (any single clip from a glTF 2.0 file; `*_Loop` clips repeat automatically):
   ```json
   {
     "type": "gltf_clip",
     "gltf_path": "./assets/motions/cc0_quaternius/apmi_cc0_core7.gltf",
     "clip_name": "Walk_Loop",
     "fps": 60.0,
     "duration_sec": 2.0,
     "lock_xz": true,
     "a_pose_deg": 35.0
   }
   ```
3. **`recorded`** (`APMR v1` circular ring buffer recording; supports raw multi-character rings via filters):
   ```json
   {
     "type": "recorded",
     "path": "C:/path/to/recording.buf",
     "loop_clip": false,
     "max_frames": null,
     "override_dt": null,
     "filter_part_id": 1,
     "filter_bone_count": 120
   }
   ```
   *When `filter_part_id` and/or `filter_bone_count` are set, the loader automatically extracts the longest contiguous matching run from a multi-character ring buffer.*
4. **`procedural`**:
   ```json
   { "type": "procedural", "preset": "dynamic_jump", "fps": 60.0, "duration_sec": 1.8, "lock_xz": false }
   ```
   `preset` values: `"idle" | "jump" | "walk" | "turn360" | "jump_walk_turn" | "dynamic_jump" | "root_flip_90"`. Set `"lock_xz": true` to lock XZ root translation at origin.
5. **`key_pose`**:
   ```json
   {
     "type": "key_pose",
     "fps": 60.0,
     "frames": [
       { "time_sec": 0.0, "root_pos": [0, 0, 0], "facing_yaw_deg": 0.0, "bone_rotations_deg": [] },
       {
         "time_sec": 0.5,
         "root_pos": [0, 0.25, 0],
         "facing_yaw_deg": 45.0,
         "palette_path": null,
         "bone_rotations_deg": [{ "bone": 4, "axis": [1, 0, 0], "angle_deg": 15.0, "pivot": null }]
       }
     ]
   }
   ```
6. **`static_dump`** (hold a single `cs-t2` dump file for N frames):
   ```json
   { "type": "static_dump", "cs_t2_path": "C:/path/to/cs-t2.buf", "fps": 60.0, "frames": 60 }
   ```
7. **`pose_preset`** (hold a semantic pose preset, or smoothly transition from `"rest"` or another pose preset):
   ```json
   {
     "type": "pose_preset",
     "preset": "pose_05",
     "poses_path": null,
     "fps": 60.0,
     "frames": 60,
     "transition_from": "rest",
     "transition_sec": 0.6,
     "facing_yaw_deg": 0.0
   }
   ```
   *Set `"transition_from": "pose_01"` (or `"rest"`) with `transition_sec > 0.0` to smoothly interpolate bone rotations and floor height across the first `transition_sec` seconds, then hold `preset` for the remaining frames.*

---

## 5. Authoring a Custom `RigSpec` for Any Character
See [`examples/rig.example.json`](examples/rig.example.json) for a full copy-pasteable template.

- **Exact joint names recognized by `PoseSolver` & `GltfRetargeter`** (case-insensitive):
  - Spine/Head: `Pelvis`, `Spine1`, `Spine2`, `Chest`, `Neck`, `Head`
  - Left/Right limbs (`_L` and `_R`): `Shoulder_L/R`, `UpperArm_L/R`, `LowerArm_L/R`, `Hand_L/R`, `Thigh_L/R` *(or `UpperLeg_L/R`)*, `Shin_L/R` *(or `LowerLeg_L/R`, `Calf_L/R`)*, `Foot_L/R`, `Toes_L/R` *(or `Toe_L/R`)*
  - **Twist helpers (`*twist*`)**: Any child joint whose name contains `twist` (e.g. `UpperArm_L_Twist1`, `LowerArm_L_Twist1`, `Thigh_L_Twist1`, `Shin_L_Twist1`) automatically receives **100% of its parent limb's swing + 50% axial twist** via swing-twist decomposition.
  - **Corrective / half-angle helpers (`*corrective*` / `*half*`)**: Any child joint whose name contains `corrective` or `half` (e.g. `Knee_L_Corrective`, `Elbow_R_Half`) automatically blends **50% SLERP** between its parent and the adjoining child limb during `PoseSolver` evaluation so deep bends stay smooth.
  - **Pivot accuracy tip for deep poses (`pose_01`..`pose_25`)**: Place `Shin_L/R` and `LowerArm_L/R` `rest_pivot` coordinates at the **true anatomical knee/elbow hinge seam** (weighted boundary between parent and child mesh rings), not the mid-segment vertex centroid — otherwise `130°–150°` knee bends will show a geometric step.
- **Spring chains (`chains[]`)**:
  - `bones`: Root-to-tip array of bone IDs (1 bone for single-joint chest/accessory, N bones for hair/skirt/ribbon).
  - Every bone in `chains[].bones` **must** exist in `joints[]` with a valid `parent` and non-zero `rest_tail - rest_pivot` length (tip bones require explicit `rest_tail`).
  - `omega_rad` (angular stiffness rad/s, e.g. `22.5` for chest, `10..16` for soft hair/skirt), `zeta` (damping ratio, e.g. `0.37` for chest, `0.20..0.35` for hair), `gravity_power` (`0.12` chest / `0.25..0.60` hair), `angle_limit_deg` (`28.0` chest / `45..70` hair), `root_inertia` (`0.85`), `omega_tip_scale` / `zeta_tip_scale` / `angle_limit_tip_scale` (linear root→tip scaling for multi-bone chains).
  - `native_mode`: `"solver"` (CPU Verlet), `"rigid"` (locked to parent), or `"recorded"` (pass-through from input motion palette).
- **Colliders (`colliders[]`)**: Capsules `{ name, group, bone, p0_rest, p1_rest, radius }`. Make sure every spring chain's `rest_tail` starts **outside** `collider.radius + chain.radius` (otherwise the collider pushes the rest pose immediately on frame 0).
- **Declarative follower ranges (`followers[]`, optional)**: `{ first_bone, last_bone, leader_bone }` entries assign inclusive canonical bone index ranges (`first_bone..=last_bone`) without a `JointSpec` (e.g. fingers, hair roots, limb helpers) to ride `leader_bone` instead of falling back to the pelvis. Validated by `RigSpec::validate()`.

---

## 6. Custom Physics CS (`physics_cs`) HLSL Register Contract
If a mod provides its own two-pass HLSL physics/skinning shaders, bind registers as follows:

- **Pass 1 (`physics_cs.pass1_hlsl`)** — dispatched `(1, 1, 1)` strictly **once per frame**:
  - `t102`: `ByteAddressBuffer Matrices` (64 B/bone row-major `Mat4` output of `SpringBoneSolver`)
  - `t120`: `Texture1D<float4> IniParams` (128×1):
    - `[89]` = `(dt_clamped, reset_flag, chest_scale, phys_strength)`
    - `[90]` = `(world_x, world_y, world_z, glute_scale)`
    - `[91]` = `(facing_x, facing_z, cb1_valid, is_party)`
  - `u6`: `RWByteAddressBuffer PhysState` (persistent across frames, size `phys_state_bytes`)
- **Pass 2 (`draws[].skin_cs_hlsl`)** — dispatched `(ceil(vertex_count / 64), 1, 1)` once per unique `skin_group`:
  - `t100`: Rest VB0 (`40 B/vtx`), `t101`: Weights (`32` or `64 B/vtx`), `t102`: `Matrices`, `t103`: optional `PhysMask` (`16 B/vtx`), `t104`: `PhysState` SRV (read-only view of Pass 1 `u6`), `t120`: `IniParams`
  - `u7`: Output posed VB0 (`40 B/vtx`, bound directly as render VB0)

---

## 7. Common Pitfalls & Agent Checklist
1. **Always visually inspect rendered PNGs** (floor contacts, knee/hip/elbow bends, idle, jump apex, landing impact) — never rely solely on exit code 0 or CSV metrics.
2. **Use `"shadow_mode": "lit"`** (or `"auto"`) in posed/motion/mesh-edit scenes so frozen dump cascade shadows do not project onto moving limbs.
3. **Deduplicate skinning with `"skin_group"`**: Color + Outline + Sub-mesh draws sharing one VB0 must share `"skin_group"` so Pass 2 only dispatches once.
4. **Never commit proprietary files**: Do not include `shaders/*.bin`, `nvngx_dlss.dll`, character models/meshes/buffers/textures, or `FrameAnalysis` dumps in public repos.
