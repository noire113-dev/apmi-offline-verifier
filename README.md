# apmi-offline-verifier v1.0

**Headless Hardware DirectX 11 Offline Shader Replay & Visual Verifier for Unity DX11 / APMI (3DMigoto) FrameAnalysis Dumps**

[English](#english) | [한국어](#한국어)

---

<a id="english"></a>

## English

### Overview

`apmi-offline-verifier` is a single-binary, zero-GUI Rust tool that replays real Unity DX11 / APMI (3DMigoto) `FrameAnalysis` character draw calls directly on your DirectX 11 GPU — **without launching the game**. Point it at a JSON scene spec containing your `FrameAnalysis` dump, modded vertex/index buffers, texture overrides, or 3DMigoto CB-patch compute shaders, and it renders an in-game-accurate PNG preview in ~1–2 seconds.

### Key Features

- **Real Hardware DirectX 11 Shader Replay**: Executes the game's original compiled DXBC vertex & pixel shaders (`*-vs.bin` / `*-ps.bin`) directly on your GPU with `R16G16B16A16_FLOAT` linear HDR rendering and Reverse-Z depth testing.
- **Zero-Dependency DXBC `SHEX`/`SHDR` Bytecode Reflection (`src/shex.rs`)**: Automatically parses SM4/SM5 bytecode across 500+ game shaders (even when `RDEF` chunks are stripped) to bind comparison shadow samplers, MatCap / Toon Ramp clamp samplers, `Texture2DArray` / `TextureCube` views, and character `cb0` lighting blocks (Body, Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, Face-HairShadow).
- **Multi-Mode Anti-Aliasing & Native NVIDIA DLSS 4 / DLAA**:
  - `ssaa2x` / `ssaa4x` — Linear HDR supersampling with box downsample (razor-sharp eyelashes, fabric detail, and ink outlines with zero temporal blur).
  - `taa` — 16-frame Halton sub-pixel jitter accumulation with Karis luminance weighting.
  - `dlaa`, `dlss-quality`, `dlss-balanced`, `dlss-perf`, `dlss-ultra-perf` — Native **NVIDIA DLSS 4 Transformer (`Preset K` default; `J`/`L`/`M`/`default` supported)** via direct x64 `_nvngx.dll` FFI, GPU HDR NaN/Inf sanitization UAV pass, and automatic negative `MipLODBias`.
- **In-Game Calibrated Tonemapping**: Default `"ingame"` tonemapper numerically calibrated against native Unity URP anime post-processing (crisp dark ink outlines, soft filmic highlight rolloff, and luma-preserving skin vibrance), plus `"srgb"`, `"reinhard"`, and `"aces"`.
- **Full Material & Pass Support**:
  - Translucent / sheer alpha blending (`"alpha"` / `"premul"`) with configurable `depth_write`.
  - Inverted-hull character outlines (`"cull": "front"`).
  - Optional stencil buffer & per-draw stencil test/write (`stencil_ref`, `stencil_func`, `stencil_pass`).
  - GPU execution of 3DMigoto CB-patching Compute Shaders (`cb2_patch_cs`, `IniParams` on `cs-t120`) and direct `cb2_float4_overrides`.
- **Complete DDS & WIC Texture Loader (`src/dds.rs`, `src/dx11.rs`)**: Supports `DX10` and legacy DX9 DDS (`BC1`–`BC7`, `*_TYPELESS`, depth formats, `TextureCube`, `TextureCubeArray`, `Texture2DArray`, full mip chains) plus `PNG`/`JPG` via WIC with automatic LUT-strip (`<= 32px`) mipmap protection.
- **Custom Orbit Camera & Reflection-Driven Lighting**: Orbit around any local-space target (`yaw_deg`, `pitch_deg`, `distance`, `fov_deg`, `roll_deg`) and sweep sun direction, tint, ambient fill, sheen, and Face SDF head basis (`cb0` registers patched safely per reflected shader layout).

---

### 🤖 Recommended for Use with AI Agents

> **This tool has NO GUI by design — it is built to be driven by AI Agents.**

`apmi-offline-verifier` shines when paired with an AI coding/modding agent (e.g., Antigravity, Claude Code, Codex, or custom pipelines) that generates declarative JSON scene specs, invokes the CLI in batch mode, inspects the rendered PNGs, and iterates automatically:

- **Zero-Launch Mod Verification**: Test mesh edits (`.buf`/`.ib`), texture edits (`.dds`/`.png`), and HLSL `IniParams` toggle combinations without booting the game client.
- **Automated Multi-Angle & ≥3× Close-Up Visual QA**: Have your agent generate a batch of scene JSONs (front full-body, 3/4, back, close-ups on seams/joints/materials, lighting sweeps) in a single command (`apmi-offline-verifier shot1.json shot2.json ...` reuses the DX11 device, shader/texture caches, and DLSS context across scenes).
- **Deterministic Reproducibility**: Exact camera coordinates, lighting registers, draw lists, and toggle states live in plain JSON for reproducible before/after visual comparisons.

#### Recommended In-Game Fidelity Defaults (for AI Agents & Scripts)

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

### Obtaining Local Shaders & DLSS Binaries (Copyright Notice)

> **Important:** Proprietary game shader binaries (`shaders/*.bin`) and NVIDIA's `nvngx_dlss.dll` are **NOT** included in this repository for copyright reasons. You must supply them from your own local installation.

1. **Extract `shaders/*.bin` locally**:
   - Capture a `FrameAnalysis` dump locally with APMI / 3DMigoto (with shader binary dumping enabled, e.g. `dump_cb dump_vb dump_ib dump_tex dds dump_sh` or from 3DMigoto's `ShaderCache` / dumped `*-vs.bin` and `*-ps.bin` files).
   - Copy your extracted `<hash>-vs.bin` and `<hash>-ps.bin` files into a local `shaders/` folder next to `apmi-offline-verifier.exe` (or pass `--shader-dir <path>` / set `"shader_dir"` in your scene JSON).
2. **Optional — Enable NVIDIA DLSS 4 / DLAA**:
   - Requires an NVIDIA RTX GPU with an up-to-date Game Ready / Studio driver (providing `_nvngx.dll` via Windows registry / System32) and a local copy of `nvngx_dlss.dll` from your own game installation.
   - Pass `--dlss-dir <path-to-folder-containing-nvngx_dlss.dll>` (or set `"dlss_dll_dir"` in JSON), or place `nvngx_dlss.dll` beside `apmi-offline-verifier.exe`.
   - Modes `none`, `ssaa2x`, `ssaa4x`, and `taa` work on **any** DirectX 11 hardware GPU without DLSS.

---

### Build & Test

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

### CLI Usage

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

### Minimal JSON Scene Spec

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

### Credits & Acknowledgments

- Architected, implemented, audited, and verified by **Antigravity (Google DeepMind)** in collaboration with **`noire113-dev`**.

### License

Released under the [MIT License](LICENSE).

---

<a id="한국어"></a>

## 한국어

### 개요

`apmi-offline-verifier`는 **게임을 실행하지 않고도** Unity DX11 / APMI (3DMigoto) `FrameAnalysis` 덤프의 캐릭터 드로우 콜을 실제 DirectX 11 GPU 위에서 그대로 오프라인 재생해 PNG 프리뷰를 렌더링하는 초경량 Rust CLI 도구입니다. JSON 씬 명세에 `FrameAnalysis` 덤프 경로, 수정한 버텍스/인덱스 버퍼, 텍스처 오버라이드, 3DMigoto CB 패치 컴퓨트 셰이더를 지정하면 1~2초 만에 인게임과 동일한 셰이더 결과를 확인할 수 있습니다.

### 주요 기능

- **실제 하드웨어 DirectX 11 셰이더 리플레이**: 게임에서 추출한 원본 DXBC 버텍스·픽셀 셰이더(`*-vs.bin` / `*-ps.bin`)를 `R16G16B16A16_FLOAT` 선형 HDR 렌더 타깃과 Reverse-Z 뎁스 버퍼로 GPU에서 직접 실행합니다.
- **의존성 없는 DXBC `SHEX`/`SHDR` 바이트코드 리플렉션 (`src/shex.rs`)**: `RDEF` 청크가 제거된 500개 이상의 셰이더에서도 SM4/SM5 바이트코드를 직접 파싱하여 비교 섀도우 샘플러, MatCap / Toon Ramp 클램프 샘플러, `Texture2DArray` / `TextureCube` 뷰 차원, 캐릭터 `cb0` 조명 레지스터 레이아웃(Body, Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, Face-HairShadow)을 자동 판별합니다.
- **다중 안티에일리어싱 & 네이티브 NVIDIA DLSS 4 / DLAA**:
  - `ssaa2x` / `ssaa4x` — 선형 HDR 슈퍼샘플링 + 박스 다운샘플 (템포럴 블러 없이 속눈썹, 얇은 옷감 디테일, 외곽선을 선명하게 렌더링).
  - `taa` — 16프레임 Halton 서브픽셀 지터 누적 + Karis 휘도 가중치.
  - `dlaa`, `dlss-quality`, `dlss-balanced`, `dlss-perf`, `dlss-ultra-perf` — 직접 x64 `_nvngx.dll` FFI 기반 **NVIDIA DLSS 4 Transformer (`Preset K` 기본, `J`/`L`/`M`/`default` 지원)**, GPU HDR NaN/Inf 정화 UAV 패스, 자동 음수 `MipLODBias` 적용.
- **인게임 보정 톤매핑 (`"ingame"`)**: Unity URP 애니메이션 포스트프로세싱에 맞춰 수치 보정된 기본 톤매퍼(선명한 어두운 잉크 외곽선, 부드러운 하이라이트 롤오프, 휘도 보존 피부 채도 복원)와 함께 `"srgb"`, `"reinhard"`, `"aces"`를 지원합니다.
- **머티리얼·렌더 패스 완벽 지원**:
  - 반투명 / 시어 알파 블렌딩 (`"alpha"` / `"premul"`) 및 `depth_write` 제어.
  - 인버티드 헐 외곽선 패스 (`"cull": "front"`).
  - 선택적 스텐실 버퍼 및 드로우별 스텐실 테스트/기록 (`stencil_ref`, `stencil_func`, `stencil_pass`).
  - 3DMigoto CB 패치 컴퓨트 셰이더(`cb2_patch_cs`, `cs-t120` `IniParams`) GPU 실행 및 `cb2_float4_overrides` 직접 패치.
- **완전한 DDS & WIC 텍스처 로더 (`src/dds.rs`, `src/dx11.rs`)**: `DX10` 및 레거시 DX9 DDS(`BC1`–`BC7`, `*_TYPELESS`, 뎁스 포맷, `TextureCube`, `TextureCubeArray`, `Texture2DArray`, 전체 밉맵 체인)와 WIC(`PNG`/`JPG`, 32px 이하 1D/LUT 스트립 밉맵 자동 보호)를 지원합니다.
- **자유 궤도 카메라 & 리플렉션 기반 조명 제어**: 캐릭터 로컬 좌표 기준 자유 회전/줌 카메라(`yaw_deg`, `pitch_deg`, `distance`, `fov_deg`, `roll_deg`)와 태양 방향·색상·앰비언트 필·신(sheen)·얼굴 SDF 헤드 베이시스(`head_forward`/`head_right`) 조절을 지원합니다.

---

### 🤖 AI Agent 사용 권장

> **이 도구는 설계상 GUI가 없으며, AI 에이전트가 JSON으로 구동하도록 만들어진 도구입니다.**

`apmi-offline-verifier`는 Antigravity, Claude Code, Codex 같은 AI 코딩·모딩 에이전트와 함께 사용할 때 가장 강력한 워크플로를 제공합니다.

- **게임 미실행 오프라인 검증**: 게임을 켜고 끄는 번거로움 없이 메쉬 버퍼(`.buf`/`.ib`), 텍스처(`.dds`/`.png`), HLSL 토글(`IniParams`) 수정 결과를 즉시 PNG로 렌더링해 시각적으로 검증할 수 있습니다.
- **자동 다각도 & 3배 이상 클로즈업 QA**: 에이전트가 정면·3/4·후면·관절/봉제선 클로즈업·조명 스윕용 JSON을 여러 개 생성해 한 번에 배치 실행하면(`apmi-offline-verifier shot1.json shot2.json ...`), DX11 디바이스·셰이더·텍스처 캐시·DLSS 컨텍스트를 재사용해 빠르게 전 컷을 뽑아내고 스스로 결함(클리핑, 노멀 반전, 시어 투명도, 외곽선 깨짐 등)을 검수할 수 있습니다.
- **완벽한 재현성**: 카메라 각도·조명 수치·토글 상태가 모두 JSON에 남으므로 수정 전/후(Before/After) 1:1 비교가 정확합니다.

#### AI 에이전트·스크립트 권장 기본값

| 항목 | 권장 값 | 설명 |
| --- | --- | --- |
| `tonemap` | `"ingame"` *(기본값)* | 인게임 Unity URP 대비·어두운 외곽선·피부 채도를 재현합니다. 일반 검수에서 `"srgb"`는 외곽선이 회색으로 들뜨므로 비권장합니다. |
| `exposure` | `1.0` *(기본값)* | `"ingame"` 톤매퍼에 보정된 기본 노출값입니다. |
| `aa` | `"ssaa4x"` *(정밀 QA)* / `"dlaa"` *(프리뷰)* | `"ssaa4x"`는 블러 없이 미세한 선·패턴을 검증하기 최적이며, `"dlaa"`(`Preset K`)로 DLSS 4 Transformer 결과를 확인할 수 있습니다. |
| `shadow_mode` / `shadow_cmp` | `"lit"` / `"le"` *(기본값)* | 비교 방향(`le`/`ge`)에 연동된 완전 점등 섀도우 맵을 자동 바인딩합니다. |
| `lighting.ambient_fill` | `0.26`–`0.36` | 셀 셰이딩 대비를 유지하면서 음영부 디테일을 확보합니다. |
| `lighting.sheen_intensity` / `sheen_power` | `0.04`–`0.05` / `5.5`–`6.0` | Body/Sheer 셰이더의 상단·후면 림 광택 균형 범위입니다. |
| 외곽선 (Outline) | 베이스 드로우 + `"cull": "front"` 페어링 | 동일 덤프의 외곽선 드로우 ID를 함께 넣고, 바디 외곽선에는 `tex_overrides`를 `0/1/2` 슬롯으로 제한하세요. |

---

### 로컬 셰이더 및 DLSS DLL 준비 방법 (저작권 안내)

> **주의:** 게임사의 독점 셰이더 바이너리(`shaders/*.bin`)와 NVIDIA의 `nvngx_dlss.dll`은 **저작권 보호를 위해 이 저장소에 포함되지 않습니다.** 사용자가 본인의 로컬 설치 환경에서 직접 준비해야 합니다.

1. **`shaders/*.bin` 로컬 추출**:
   - 본인의 로컬 환경에서 APMI / 3DMigoto로 `FrameAnalysis` 덤프(셰이더 바이너리 덤프 옵션 포함)를 수행하거나 로컬 `ShaderCache`에서 `<해시>-vs.bin` 및 `<해시>-ps.bin` 파일을 추출합니다.
   - 추출한 `.bin` 파일들을 `apmi-offline-verifier.exe` 옆의 `shaders/` 폴더에 넣거나 `--shader-dir <경로>`(또는 JSON의 `"shader_dir"`)로 지정합니다.
2. **(선택) NVIDIA DLSS 4 / DLAA 활성화**:
   - NVIDIA RTX GPU 및 최신 드라이버(`_nvngx.dll`)와 본인 로컬 게임 설치 폴더의 `nvngx_dlss.dll`이 필요합니다.
   - `--dlss-dir <nvngx_dlss.dll이 있는 폴더>`(또는 JSON의 `"dlss_dll_dir"`)로 지정하거나 `apmi-offline-verifier.exe` 옆에 배치하세요.
   - `none`, `ssaa2x`, `ssaa4x`, `taa` 모드는 DLSS 없이 **모든 DirectX 11 하드웨어 GPU**에서 동작합니다.

---

### 빌드 및 테스트

**요구 사양**: Windows x86_64, DirectX 11 GPU, Rust 툴체인(`x86_64-pc-windows-msvc`).

```powershell
# 유닛 테스트 실행
cargo test

# 릴리즈 바이너리 빌드
cargo build --release
# 생성 위치: target\release\apmi-offline-verifier.exe
```

*(선택: 로컬에 추출한 셰이더 폴더를 대상으로 확장 리플렉션 테스트를 실행하려면 `APMI_SHADER_DIR=경로\shaders` 환경 변수를 설정하고 `cargo test`를 실행하세요.)*

---

### CLI 옵션

```text
Usage: apmi-offline-verifier [OPTIONS] <scene.json> [scene2.json ...]

Options:
  --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>
  --shader-dir <path>               (기본값: <exe_dir>\shaders 또는 .\shaders)
  --dlss-dir <path>                 (기본값: <exe_dir> 또는 .)
  --dlss-preset <K|J|L|M|default>   (기본값: K, DLSS 4 Transformer)
  --dlss-auto-exposure <true|false> (기본값: false)
  --dlss-jitter-sign <1|-1>         (기본값: 1)
  --temporal-frames <N>             (기본값: DLSS 스케일별 자동 / 16)
  -h, --help                        도움말 출력
```

### 크레딧 / 감사의 글 (Credits & Acknowledgments)

- 본 프로젝트(`apmi-offline-verifier v1.0`)는 **`noire113-dev`**와의 협업 하에 AI 엔지니어링 어시스턴트 **Antigravity (Google DeepMind)**가 설계·구현·감사·검증을 수행했습니다.

### 라이선스

[MIT License](LICENSE)로 배포됩니다.
