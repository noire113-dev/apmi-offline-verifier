# AGENTS.md — Zero-Context AI Agent Operating Guide (`apmi-offline-verifier` v1.2)

> **Purpose**: Everything an AI coding/modding agent with **zero prior context** needs to run static DX11 visual QA, build custom `RigSpec` files for **any** character/hair/skirt/ribbon, drive CC0 glTF 2.0 animations, run hierarchical CPU `SpringBone` + GPU custom physics CS sequences, and inspect results — **without reading the Rust source code**.

---

## 1. Quick Mental Model
`apmi-offline-verifier` is a single-binary, headless Windows DirectX 11 Rust CLI tool:
- **Static Mode** (no `"sequence"` block in JSON): Replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` draw calls (`*-vs.bin` / `*-ps.bin`) with custom buffers/textures/camera/lighting/AA/DLSS 4 + exact GPU `LutBuilder → 6-Mip Bloom → Custom ACES UberPost → sRGB` into a PNG.
- **Sequence Mode** (`"sequence"` block present): Per frame, runs:
  1. `MotionSpec` (`gltf_jump_sequence`, `gltf_clip`, `recorded` APMR v1, `procedural`, `key_pose`, or `static_dump`) → base bone palette (`cs-t2`, 64 B/bone row-major `Mat4`) + world `RootPose`.
  2. CPU `SpringBoneSolver` (world-space Stormer-Verlet, automatic substepping `omega * s <= 0.3`, capsule push-out, cone limits, twist-free `shortest_arc`, teleport guard `> 0.50 m/frame`).
  3. Multi-part scatter (`PartRemapSpec`, optional) for separate hair/accessory palettes.
  4. Hardware DX11 GPU Pass 1 (optional custom persistent physics CS on `u6`, dispatched **strictly 1×/frame**) + Pass 2 (custom or built-in 4-bone/8-bone GPU skinning CS writing posed 40 B/vtx VB0 directly into `u7` bound as `D3D11_BIND_VERTEX_BUFFER`, **zero CPU readback**).
  5. Per-frame `vs-cb1` root translation/yaw patching + optional `camera_follow_root_y` + dynamic Face SDF `head_forward`/`head_right`.
  6. Freeze posed VB0 → AA render (`none`/`ssaa2x`/`ssaa4x`/`taa`/`dlaa`/`dlss-*`) + GPU `run_ingame_post` → PNG + CSV telemetry.

**100% Character-Agnostic**: Zero game-character bone IDs or presets are hardcoded in this repository. Any character works by supplying a custom JSON `RigSpec` (`examples/rig.example.json` shows the exact format).

---

## 1.5 Built-In & Bundled Motions (Ready Out-of-the-Box — No External Downloads Needed!)
You do **NOT** need to search for or download external animations to test physics or skinning. Three motion sets ship directly inside this repo/binary:

1. **Bundled CC0 1.0 glTF 2.0 7-Clip Motion Pack** — [`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf) + `.bin` (`380 KB`, Quaternius Universal Animation Library, CC0 1.0 Public Domain):
   - **`Idle_Loop`** — standing idle breathing/sway (loops automatically)
   - **`Walk_Loop`** — full humanoid walk cycle (loops automatically)
   - **`Sprint_Loop`** — fast running cycle (loops automatically)
   - **`Jump_Start`** — takeoff crouch & launch
   - **`Jump_Loop`** — mid-air loop
   - **`Jump_Land`** — landing impact crouch & recovery
   - **`Dance_Loop`** — rhythmic upper/lower-body dance (great for lateral & torsional spring QA)
2. **Built-In Composite Jump Sequence (`"type": "gltf_jump_sequence"`)**:
   - Uses `assets/motions/cc0_quaternius/apmi_cc0_core7.gltf` by default and automatically crossfades **`Idle_Loop → Jump_Start → Jump_Loop (+ parabolic world_y arc) → Jump_Land → Idle_Loop`**, feeding vertical jump acceleration to both CPU `SpringBone` and GPU `physics_cs`.
3. **Built-In Procedural Motions (`"type": "procedural"`, zero files required)**:
   - **`idle`**, **`jump`**, **`walk`**, **`turn360`**, **`jump_walk_turn`** (pure analytic root & torso/pelvis motion for fast headless physics tests).

---

## 2. Build, Test & CLI Reference
```powershell
# Run all 74 unit tests (offline-safe)
cargo test

# Build optimized release binary -> target\release\apmi-offline-verifier.exe
cargo build --release

# Batch static preview (reuses DX11 device, shader/texture caches, and DLSS handle)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders shot1.json shot2.json

# Dynamic physics + glTF jump sequence
.\apmi-offline-verifier.exe --aa ssaa2x --shader-dir .\shaders examples\sequence_jump.example.json

# A/B physics overrides & calibration against an APMR v1 recording
.\apmi-offline-verifier.exe --native-mode rigid  --phys-strength 1.0 sequence.json
.\apmi-offline-verifier.exe --native-mode solver --phys-strength 0.0 sequence.json
.\apmi-offline-verifier.exe --native-mode solver --phys-strength 1.0 --compare-apmr rec.buf sequence.json
```

| CLI Flag | Values | Default / Purpose |
| --- | --- | --- |
| `--aa` | `none \| ssaa2x \| ssaa4x \| taa \| dlaa \| dlss-quality \| dlss-balanced \| dlss-perf \| dlss-ultra-perf` | `ssaa4x` for pixel-accurate QA; `ssaa2x` for fast sequences; `dlaa` (`Preset K`) for DLSS 4 preview |
| `--bloom` | `auto \| off \| FLOAT` | `auto` (`1.0x`) |
| `--shader-dir` | `<dir>` | `<exe_dir>\shaders` or `.\shaders` (user-extracted `*-vs.bin`/`*-ps.bin`) |
| `--shader-cache-dir` | `<dir>` | Optional fallback `ShaderCache` for `*_regex.bin` |
| `--dlss-dir` | `<dir>` | Folder containing user's local `nvngx_dlss.dll` |
| `--dlss-preset` | `K \| J \| L \| M \| default` | `K` (DLSS 4 Transformer) |
| `--native-mode` | `rigid \| solver \| recorded` | Overrides `native_mode` on all `RigSpec.chains` |
| `--phys-strength` | `FLOAT` (`0.0`+) | Overrides `sequence.physics_cs.phys_strength` |
| `--compare-apmr` | `<path>` | Computes per-chain `rms`/`max`/`peak_disp` (mm) vs an `APMR v1` recording |

---

## 3. Coordinate & Math Conventions (CRITICAL!)
- **Character Rest Space**: Right-handed-style meters: **`+Y` = Up**, **`+Z` = Forward**, **`-X` = Character Left**, **`+X` = Character Right**.
- **Bone Matrix (`cs-t2`)**: 64 bytes/bone = 4× `float4` **row-major, row-vector** (`p_posed = p_rest * R + t`, translation in row 3 bytes `48..60`). Identity matrix = rest pose.
- **Mesh VB0**: 40 bytes/vertex = `float3 pos` (`@0`), `float3 normal` (`@12`), `float4 tangent` (`@24`, preserving `tangent.w` handedness).
- **Skin Weights (`skin_weights`)**:
  - **4-bone (`stride = 32 B/vtx`)**: `float4 weights` (`@0..16`) + `uint4 bone_indices` (`@16..32`).
  - **8-bone (`stride = 64 B/vtx`)**: `float4 w0..3` (`@0..16`) + `float4 w4..7` (`@16..32`) + `uint4 b0..3` (`@32..48`) + `uint4 b4..7` (`@48..64`).
- **glTF 2.0 Retargeting Conventions**:
  - Bundled CC0 1.0 asset [`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf) (`380 KB`) contains 7 clips:
    `Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start`, `Jump_Loop`, `Jump_Land`, `Dance_Loop`.
  - Automatically applies full `Rig → root(-90° X) → DEF-hips` FK, Mirror-X conjugation (`+X left → -X left`), A-pose ↔ T-pose arm bind offset (`a_pose_deg`, default `35.0°`), and **Swing-Twist Decomposition** on any joint whose name contains `twist` (case-insensitive, keeping 100% of limb swing + 50% axial twist).
  - Spring-chain bones listed in `RigSpec.chains` are **never overwritten** by glTF motion — they stay free for `SpringBoneSolver`.

---

## 4. Complete Scene JSON Schema (Exact `serde` Field Names)

### 4.1 Top-Level Scene Fields & Recommended QA Defaults
| Field | Type / Default | Notes |
| --- | --- | --- |
| `width` / `height` | `u32` (`1024` / `1024`) | Output PNG size |
| `clear_color` | `[f32; 4]` | RGBA background (masked out of bloom) |
| `tonemap` | `"ingame"` *(default)* | Also `"ingame_legacy"`, `"srgb"`, `"reinhard"`, `"aces"` |
| `exposure` / `bloom` | `1.0` / `"auto"` | `"bloom"` accepts `"auto"`, `"off"`, or float |
| `shadow_mode` / `shadow_cmp` | `"lit"` or `"auto"` / `"le"` | Use `"lit"` when editing geometry or running motion sequences |
| `aa` | `"ssaa4x"` / `"ssaa2x"` / `"dlaa"` | See CLI `--aa` |
| `camera` | `{ target_local, yaw_deg, pitch_deg, distance, fov_deg, roll_deg? }` | Orbit camera in character local space |
| `lighting` | `{ preset?, follow_camera?, ambient_fill?, sheen_intensity?, sheen_power?, ... }` | `preset`: `"dump"\|"day"\|"night"\|"menu"\|"dorm"\|"indoor"\|"party"`. Set `follow_camera: true` for 360° orbit |
| `draws` | `DrawSpec[]` | Include paired outline draws (`"cull": "front"`) sharing the same `skin_group` |
| `sequence` | `SequenceSpec?` | Omit for single-frame static render; include for multi-frame physics/motion |
| `output_png` | `string` | Required in static mode; ignored in sequence mode (uses `sequence.output_dir`) |

### 4.2 `draws[]` GPU Skinning Fields (Optional per Draw)
Add these to any `DrawSpec` that should be dynamically skinned on the GPU during `sequence` playback. **Always set the same `"skin_group"` on companion Color + Outline + Sub-mesh draws that share the same VB0/weights** so Pass 2 runs **once per mesh**, not once per draw!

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

### 4.3 `sequence` Block (`SequenceSpec`)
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
  "output_dir": "output/seq",
  "frame_pattern": "frame_{:04}.png",
  "frame_step": 6,
  "max_render_frames": null,
  "metrics_csv": "output/metrics.csv",
  "export_palettes_apmr": null,
  "compare_recorded_path": null
}
```
- `rig` accepts three untagged forms:
  1. `{ "path": "path/to/my_rig.json" }` *(required for real characters — see [`examples/rig.example.json`](examples/rig.example.json))*
  2. `{ "preset": "example_humanoid" }` *(synthetic 40-bone textbook rig for quick smoke tests)*
  3. Inline full `RigSpec` JSON object.
- `physics_cs` is **optional** (omit when testing pure CPU `SpringBone` without custom HLSL physics).
- `frame_step`: Simulates **every** frame (`dt`) for accurate physics integration, but only renders every Nth frame to PNG (`frame_step: 1` renders all frames).

### 4.4 `sequence.motion` — All 6 Supported Variants (`#[serde(tag = "type")]`)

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
   { "type": "procedural", "preset": "jump", "fps": 60.0, "duration_sec": 2.0 }
   ```
   `preset` values: `"idle" | "jump" | "walk" | "turn360" | "jump_walk_turn"`.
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

---

## 5. Authoring a Custom `RigSpec` for Any Character
See [`examples/rig.example.json`](examples/rig.example.json) for a full copy-pasteable template.

- **Exact joint names recognized by `GltfRetargeter`** (case-insensitive):
  - Spine/Head: `Pelvis`, `Spine1`, `Spine2`, `Chest`, `Neck`, `Head`
  - Left/Right limbs (`_L` and `_R`): `Shoulder_L/R`, `UpperArm_L/R`, `LowerArm_L/R`, `Hand_L/R`, `Thigh_L/R` *(or `UpperLeg_L/R`)*, `Shin_L/R` *(or `LowerLeg_L/R`, `Calf_L/R`)*, `Foot_L/R`, `Toes_L/R` *(or `Toe_L/R`)*
  - Twist helpers: Any child joint whose name contains `twist` (e.g. `UpperArm_L_Twist1`, `LowerArm_L_Twist1`, `Thigh_L_Twist1`, `Shin_L_Twist1`) automatically receives **100% of its parent limb's swing + 50% axial twist** via swing-twist decomposition.
- **Spring chains (`chains[]`)**:
  - `bones`: Root-to-tip array of bone IDs (1 bone for single-joint chest/accessory, N bones for hair/skirt/ribbon).
  - Every bone in `chains[].bones` **must** exist in `joints[]` with a valid `parent` and non-zero `rest_tail - rest_pivot` length (tip bones require explicit `rest_tail`).
  - `omega_rad` (angular stiffness rad/s, e.g. `22.5` for chest, `10..16` for soft hair/skirt), `zeta` (damping ratio, e.g. `0.37` for chest, `0.20..0.35` for hair), `gravity_power` (`0.12` chest / `0.25..0.60` hair), `angle_limit_deg` (`28.0` chest / `45..70` hair), `root_inertia` (`0.85`), `omega_tip_scale` / `zeta_tip_scale` / `angle_limit_tip_scale` (linear root→tip scaling for multi-bone chains).
  - `native_mode`: `"solver"` (CPU Verlet), `"rigid"` (locked to parent), or `"recorded"` (pass-through from input motion palette).
- **Colliders (`colliders[]`)**: Capsules `{ name, group, bone, p0_rest, p1_rest, radius }`. Make sure every spring chain's `rest_tail` starts **outside** `collider.radius + chain.radius` (otherwise the collider pushes the rest pose immediately on frame 0).

---

## 6. Custom Physics CS (`physics_cs`) HLSL Register Contract
If a mod provides its own two-pass HLSL physics/skinning shaders, bind registers as follows:

- **Pass 1 (`sequence.physics_cs.pass1_hlsl`)** — dispatched `(1, 1, 1)` strictly **once per frame**:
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
1. **Always visually inspect rendered PNGs** (idle, jump apex, landing impact, recovery) — never rely solely on exit code 0 or CSV metrics.
2. **Use `"shadow_mode": "lit"`** in motion/mesh-edit scenes so frozen dump cascade shadows do not project onto moving limbs.
3. **Deduplicate skinning with `"skin_group"`**: Color + Outline + Sub-mesh draws sharing one VB0 must share `"skin_group"` so Pass 2 only dispatches once.
4. **Never commit proprietary files**: Do not include `shaders/*.bin`, `nvngx_dlss.dll`, mod buffers/textures, or `FrameAnalysis` dumps in public repos.
