# apmi-offline-verifier v1.5

**Unity DX11 / APMI (3DMigoto) FrameAnalysis 덤프용 헤드리스 하드웨어 DirectX 11 오프라인 셰이더 리플레이 · 범용 시맨틱 포즈 프리셋 25종 · SpringBone 계층 물리 · glTF 2.0 모션 리타게팅 검증 도구**

[English](README.md) | **한국어**

---

## 개요

`apmi-offline-verifier`는 **게임을 실행하지 않고도** Unity DX11 / APMI (3DMigoto) `FrameAnalysis` 덤프의 캐릭터 드로우 콜을 실제 DirectX 11 GPU 위에서 그대로 오프라인 재생해 PNG 프리뷰를 렌더링하는 초경량 Rust CLI 도구입니다. JSON 씬 명세에 `FrameAnalysis` 덤프 경로, 수정한 버텍스/인덱스 버퍼, 텍스처 오버라이드, 3DMigoto CB 패치 컴퓨트 셰이더를 지정하면 기본 자세, **25종 내장 범용 포즈 프리셋**, 또는 멀티 프레임 물리·애니메이션 시퀀스를 인게임과 동일한 셰이더 품질로 확인할 수 있습니다.

## v1.5 주요 신규 기능 및 안정화

v1.5는 v1.4의 GPU 축소·병렬 파이프라인 위에 자동 QA용 CLI 플래그, 확장 씬/카메라/리그 제어, 그리고 DX11·DLSS·물리·포즈 전반의 안정화 수정 사항을 통합했습니다. 기존 v1.4 JSON 파일은 수정 없이 그대로 동작합니다.

- **자동 QA & 스키마 CLI 옵션**:
  - `--permute-draws` — 불투명 드로우 순서를 뒤집은 `<stem>_perm_rev.png`를 추가 렌더링하고 픽셀 차이를 출력해 z-fighting·드로우 순서 결함을 즉시 탐지합니다.
  - `--lighting-sweep` — 한 번의 실행으로 `day`, `night`, `indoor` 조명 변형(`<stem>_light_{day,night,indoor}.png`)을 함께 생성합니다.
  - `--mip-bias <FLOAT>` — wrap·clamp 샘플러의 `MipLODBias`를 D3D11 허용 범위(`[-16.0, 15.99]`) 내에서 명시적으로 덮어씁니다.
  - `--dump-schema` / `--strict-schema` — v1.5 전체 `scene.json` JSON 스키마를 출력하거나, 알 수 없는 JSON 필드를 경고 대신 치명적 오류로 차단합니다.
  - `--scene <path>` / `--config <path>` — 씬 JSON 경로 명시적 별칭, `--batch` 사전 입력 파일 점검(기본 PNG·`_perm_rev.png`·`_light_{day,night,indoor}.png`·시퀀스 폴더·CSV·APMR 대소문자 무시 충돌 사전 차단 포함), 디렉터리 인자 친절 오류 진단.
- **신규 씬·카메라·리그·모션 필드**:
  - `SceneSpec.transparent_bg`(출력 PNG에 서브픽셀 전경 알파 보존; `dlaa`/`dlss-*`와 병용 불가 — `ssaa2x`/`ssaa4x`/`taa`/`none` 사용), `SceneSpec.clear_color_srgb`(sRGB `[0..255; 3]` 배경 지정), `shadow_mode: "off"`, 빈 `draws` 캘리브레이션 프로브 허용.
  - `CameraSpec.ortho_height`(`> 0`일 때 미터 단위 정사영 투영), 소문자 스네이크케이스 `DrawSpec.depth_func`(`greater_equal | greater | equal | always | less_equal | less`, `less_equal`/`less` 사용 시 깊이 클리어 `1.0` 및 Forward-Z 투영 자동 전환), `vb2`/`vb3` 자동 탐색 및 `.txt` 바이트 오프셋 지원, null 허용 `tex_overrides` / `cb2_float4_overrides`.
  - 선언형 `RigSpec.followers`(`{ first_bone, last_bone, leader_bone }`) 팔로워 본 범위 지정, `MotionSpec::Procedural` `lock_xz` 및 `root_flip_90`(90°/180° 루트 반전 스트레스 프리셋), `SequenceSpec.{use_pose_camera, compare_part_id}`, 일반화된 `frame_pattern`(`{:0N}`), `ArmPose.overhead_deg`.
- **DX11 / DLSS / 포즈 / 물리 안정화**:
  - HDR 리드백 직전 RTV 언바인드, DLSS 평가 후 D3D11 상태 초기화·명시적 `dlss_auto_exposure: false` 존중(이중 노출 방지)·스크래치 재사용·`R32G8X24_TYPELESS`→`R32_FLOAT` 뎁스 플레인 자동 복사(`depth_copy.hlsl`), 씬 경계 256 MiB 캐시 상한·파일 타임스탬프 무효화, `AaMode::None` 지터 보존, `--lighting-sweep` 시 `shadow_mode: "auto"` 자동 리바인딩, `follow_camera` 시 직교 정규화 Face SDF 헤드 베이시스 회전, `scene_path.parent()` 우선 상대 경로 해석, IEEE 엄격 `skin4`/`skin8` NaN/Inf 웨이트 가드 및 생존 웨이트 위치 재정규화, `pose_09`/`pose_15`/`pose_18` 팔 각도·바닥 접지 수정 및 근위/원위 반각 보정본 지원·`auto_ground` 별칭 정규화·월드/정사영/전환 통합 `pose_frame::fit_builtin`, APMR 드롭아웃 `root_repaired` 유지 및 시퀀스 경로 에일리어싱 사전 검증, SpringBone 제자리 요 텔레포트(`> 45°`)·원뿔 클램프 후 캡슐 재투영, `patch_vs_cb1_root` 회전/스케일 문워크 수정, 중복 방지 Mixamo/VRM/UE/Godot glTF 본 별칭 지원.

## 고속 GPU 파이프라인 (v1.4+)

기존 JSON과 실행 명령을 그대로 사용할 수 있습니다. 지원되는 GPU에서 HDR 축소와 전경 판정을 처리하고, 같은 조건의 렌더 타깃을 재사용합니다. GPU에서 프레임을 읽는 동안 이전 프레임을 무손실 PNG로 압축합니다. 시퀀스 한 개를 실행할 때도 이 최적화가 기본으로 적용됩니다.

```powershell
# 입력 파일이 같은 독립적인 장면을 한 번에 렌더링
.\apmi-offline-verifier.exe --batch front.json side.json back.json

# 단계별 실행 시간을 별도 로그로 저장
.\apmi-offline-verifier.exe --profile sequence.json 2> timings.log

# 기존 PNG 압축 방식 사용
.\apmi-offline-verifier.exe --compact-png scene.json

# 출력 경로를 따로 지정한 JSON으로 CPU 축소 결과 비교
.\apmi-offline-verifier.exe --cpu-resolve reference.json
```

- **일괄 처리** — 장면마다 출력 경로를 다르게 지정합니다. `--batch`는 한 번 실행하는 동안 읽어 둔 입력 버퍼를 장면 간에 공유합니다. 앞 장면의 출력을 다음 장면의 입력으로 쓰거나 중간에 파일을 교체할 경우 각 장면을 별도로 실행합니다.
- **파일 크기** — 기본 고속 압축은 PNG 용량이 더 커질 수 있습니다. 두 압축 방식 모두 무손실입니다. 화질은 PNG를 디코딩한 RGBA 값으로 비교합니다.
- **진단** — `--profile`은 단계별 시간과 `resolve=gpu` 또는 `resolve=cpu`를 표준 오류에 기록합니다. GPU의 연산 정밀도가 부족하거나 필요한 자원을 만들 수 없으면 CPU 축소 경로를 사용합니다. `--cpu-resolve`를 켜도 DX11 렌더링은 GPU에서 실행됩니다.
- **오류 처리** — 뒤 장면이나 물리 계산에서 오류가 발생하면 먼저 제출한 프레임을 순서대로 저장합니다. `RENDERED`와 `POSE DONE`은 저장 성공 후에만 표시하며 원래 오류와 종료 코드 1을 유지합니다.

## 주요 기능

- **실제 하드웨어 DirectX 11 셰이더 리플레이**: 게임에서 추출한 원본 DXBC 버텍스·픽셀 셰이더(`*-vs.bin` / `*-ps.bin` 및 `ShaderCache`의 `*_regex.bin` 변형)를 `R16G16B16A16_FLOAT` 선형 HDR 렌더 타깃과 Reverse-Z 뎁스 버퍼로 GPU에서 직접 실행합니다.
- <strong>의존성 없는 DXBC <code>SHEX</code>/<code>SHDR</code> 바이트코드 리플렉션 (<code>src/shex.rs</code>)</strong>: `RDEF` 청크가 제거된 1,000개 이상의 셰이더에서도 SM4/SM5 바이트코드를 직접 파싱하여 비교 섀도우 샘플러, MatCap / Toon Ramp 클램프 샘플러, `Texture2DArray` / `TextureCube` 뷰 차원, `ColorMask 0` 스텐실/깊이 전용 픽셀 셰이더, 캐릭터 `cb0` 조명 레지스터 레이아웃(Body, Outfit, Hair, Face, Eye, Brow, Sheer/Transparent, Outline, Face-HairShadow)을 자동 판별합니다.
- **다중 안티에일리어싱 & 네이티브 NVIDIA DLSS 4 / DLAA**:
  - `ssaa2x` / `ssaa4x` — 선형 HDR 슈퍼샘플링 + 박스 다운샘플 (템포럴 블러 없이 속눈썹, 얇은 옷감 디테일, 외곽선을 선명하게 렌더링).
  - `taa` — 16프레임 Halton 서브픽셀 지터 누적 + Karis 휘도 가중치.
  - `dlaa`, `dlss-quality`, `dlss-balanced`, `dlss-perf`, `dlss-ultra-perf` — 직접 x64 `_nvngx.dll` FFI 기반 <strong>NVIDIA DLSS 4 Transformer (Preset K 기본, J/L/M/default 지원)</strong>, GPU HDR NaN/Inf 정화 UAV 패스, 자동 음수 `MipLODBias` 적용.
- <strong>인게임 실기 GPU 포스트프로세싱 (<code>"tonemap": "ingame"</code>)</strong>: 실제 인게임 GPU `LutBuilder`(`1024×32` `R16G16B16A16_FLOAT` 컬러 그레이딩 LUT + `128×1` `t0..t7` 커브) + 6-Mip 가우시안 `Bloom` 피라미드(전경 커버리지 마스킹으로 배경 `clear_color` 가짜 발광 완벽 차단) + Custom Luminance-Ratio ACES RRT+ODT `UberPost` + IEC `linear_to_srgb` 파이프라인을 그대로 실행합니다(실기 포스트프로세싱 대비 수식 `MAE < 0.9/255`). `dump_dir`에서 포스트프로세싱 CB·커브를 자동 탐색하거나 `lighting.preset`과 동기화하며, `"ingame_legacy"`, `"srgb"`, `"reinhard"`, `"aces"`도 지원합니다.
- **머티리얼·렌더 패스 완벽 지원**:
  - 반투명 / 시어 알파 블렌딩 (`"alpha"` / `"premul"`), `depth_write`, `color_write`(`ColorMask 0` 스텐실 전용 PS 자동 마스킹) 제어.
  - 인버티드 헐 외곽선 패스 (`"cull": "front"`).
  - 선택적 스텐실 버퍼 및 드로우별 스텐실 테스트/기록 (`stencil_ref`, `stencil_func`, `stencil_pass`).
  - 3DMigoto CB 패치 컴퓨트 셰이더(`cb2_patch_cs`, `cs-t120` `IniParams`) GPU 실행 및 `cb2_float4_overrides` 직접 패치.
- <strong>완전한 DDS & WIC 텍스처 로더 (<code>src/dds.rs</code>, <code>src/dx11.rs</code>)</strong>: `DX10` 및 레거시 DX9 DDS(`BC1`–`BC7`, `*_TYPELESS`, 뎁스 포맷, `TextureCube`, `TextureCubeArray`, `Texture2DArray`, 전체 밉맵 체인)와 WIC(`PNG`/`JPG`, 32px 이하 1D/LUT 스트립 밉맵 자동 보호)를 지원합니다.
- **자유 궤도 카메라, 6종 실기 조명·LUT 프리셋 & `follow_camera`**: 캐릭터 로컬 좌표 기준 자유 회전/줌 카메라(`yaw_deg`, `pitch_deg`, `distance`, `fov_deg`, `roll_deg`), 인게임 실측 추출 환경 프리셋(`"preset": "dump" | "day" | "night" | "menu" | "dorm" | "indoor" | "party"`), 카메라 회전 추적 조명(`"follow_camera": true`), 그리고 태양 방향·색상·`char_grade`·`ramp_day`·`shadow_lift`·`ambient_fill`·신(sheen)·얼굴 SDF 헤드 베이시스(`head_forward`/`head_right`) 정밀 제어를 지원합니다.
- <strong>전 캐릭터 범용 시맨틱 포즈 프리셋 25종 (<code>src/pose.rs</code>, <code>assets/poses/floor_poses_25.json</code>)</strong>: 바이너리에 직접 내장된 데이터 드리븐 해부학적 포즈 엔진으로, 어떤 휴머노이드 캐릭터 `RigSpec`에도 무릎 꿇기·네발 기기·앉기·엎드리기·눕기·옆으로 눕기 등 **25종 바닥 포즈**를 즉시 적용합니다. CLI(`--pose`, `--pose-camera`, `--list-poses`), 단일 정지 컷(`"pose"` 블록), 부드러운 전환 시퀀스(`"type": "pose_preset"`, `transition_from`/`transition_sec`)를 모두 지원하며 A-포즈 상완 보정, 쇄골 자동 분담, 짐벌락 없는 다리 굴곡, 50% 축방향 트위스트(`*_Twist*`), 50% 반각 관절 보정본(`*_Corrective*` / `*_Half*`), `Y = 0` 자동 바닥 접지, 포즈별 권장 카메라(`camera_hint`)를 포함합니다.
- <strong>전 캐릭터 범용 계층 SpringBone 물리 솔버 (<code>src/springbone.rs</code>, <code>src/rig.rs</code>, <code>src/xmath.rs</code>)</strong>: 외부 의존성 없는 순수 Rust 월드 공간 Stormer-Verlet 스프링본 솔버로, 자동 서브스텝(`omega * s <= 0.3`), 몸통/가슴/팔/허벅지 캡슐 충돌체, 원뿔 각도 제한, 트위스트 누적 없는 `shortest_arc` 재조립, 텔레포트 가드(`> 0.50 m/frame`), `rigid`/`solver`/`recorded` 모드 전환, 다중 포즈·웨이트 기반 피벗 역산, 멀티 파츠 리맵(`PartRemapSpec`)을 제공합니다. 특정 캐릭터에 종속되지 않고 JSON `RigSpec`만으로 가슴·머리카락·치마·리본 등 모든 본 체인을 구동합니다.
- <strong>무의존성 glTF 2.0 휴머노이드 리타게터 & CC0 1.0 코어 모션 번들 (<code>src/gltf_motion.rs</code>, <code>assets/motions/cc0_quaternius/apmi_cc0_core7.{gltf,bin}</code>)</strong>: Rigify `DEF-*`, Mixamo, VRM, Unreal, Godot 본 별칭을 지원하며 루트-힙 전체 FK 선평가(음수 행렬식 반사 포함), Mirror-X 공액 변환, A-포즈 ↔ T-포즈 상완 바인드 오프셋 보정, 특이점 가드가 적용된 스윙-트위스트 분해(무릎/팔꿈치 꼬임 방지), 절차적 `dynamic_jump`·`root_flip_90`, 제자리 점프 시퀀스(`gltf_jump_sequence`: `Idle_Loop → Jump_Start → Jump_Loop + 포물선 world_y → Jump_Land → Idle_Loop`)를 내장했습니다. 경량 380 KB 7종 CC0-1.0 모션 번들(`Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start`, `Jump_Loop`, `Jump_Land`, `Dance_Loop`)을 함께 포함합니다.
- <strong>DX11 GPU 스키닝 + 커스텀 물리 CS 시퀀스 러너 (<code>src/skinning.rs</code>, <code>src/sequence.rs</code>, <code>src/motion.rs</code>)</strong>: CPU SpringBone 본 행렬 결과에 사용자 커스텀 GPU Pass 1 물리 CS(`u6` `PhysState`, 프레임당 정확히 1회 디스패치)와 Pass 2 GPU 스키닝 CS(`u7`을 제로 리드백으로 VB0 직결, 기본 4본/8본 폴백 내장), 동적 `vs-cb1` 루트 이동·회전 패치, `APMR v1` 녹화본 재생(다중 캐릭터 `filter_part_id`/`filter_bone_count` 자동 추출 지원), CSV 변위 로그 및 `--compare-apmr` 정밀 비교를 통합 실행합니다.

---

## 🤖 AI Agent 사용 권장

> **이 도구는 설계상 GUI가 없으며, AI 에이전트가 JSON으로 구동하도록 만들어진 도구입니다.**
>
> **사전 컨텍스트 없는 AI 에이전트는 [`AGENTS.md`](AGENTS.md)를 먼저 읽으세요.** 소스를 열어보지 않아도 `pose`, `sequence`, `motion` 7종, `RigSpec` 작성법, `draws[]` GPU 스키닝, 커스텀 `physics_cs` HLSL 레지스터 계약을 바로 복사해 쓸 수 있습니다.

`apmi-offline-verifier`는 Antigravity, Claude Code, Codex 같은 AI 코딩·모딩 에이전트와 함께 사용할 때 가장 강력한 워크플로를 제공합니다.

- **게임 미실행 오프라인 검증**: 게임을 켜고 끄는 번거로움 없이 메쉬 버퍼(`.buf`/`.ib`), 텍스처(`.dds`/`.png`), HLSL 토글(`IniParams`) 수정 결과를 즉시 PNG로 렌더링해 시각적으로 검증할 수 있습니다.
- **고굴곡 관절·바닥 포즈 웨이트/클리핑 QA**: 25종 내장 바닥 포즈(`pose_01`..`pose_25`)로 무릎·고관절·팔꿈치 극한 굴곡 시 웨이트 깨짐, 의상 관통, 머리카락/치마 SpringBone 안착 상태를 몇 초 만에 일괄 검수할 수 있습니다.
- **자동 다각도 & 3배 이상 클로즈업 QA**: 에이전트가 정면·3/4·후면·관절/봉제선 클로즈업·조명 스윕용 JSON을 여러 개 생성해 한 번에 배치 실행하면(`apmi-offline-verifier shot1.json shot2.json ...`), DX11 디바이스·셰이더·텍스처 캐시·DLSS 컨텍스트를 재사용해 빠르게 전 컷을 뽑아내고 스스로 결함(클리핑, 노멀 반전, 시어 투명도, 외곽선 깨짐 등)을 검수할 수 있습니다.
- **완벽한 재현성**: 카메라 각도·포즈 프리셋·조명 수치·토글 상태가 모두 JSON에 남으므로 수정 전/후(Before/After) 1:1 비교가 정확합니다.

### AI 에이전트·스크립트 권장 기본값

| 항목 | 권장 값 | 설명 |
| --- | --- | --- |
| `tonemap` | `"ingame"` *(기본값)* | 실제 GPU `LutBuilder` + 6-Mip `Bloom` + Custom Luminance-Ratio ACES `UberPost` + sRGB 파이프라인을 실행해 인게임 색감·채도를 1:1 재현합니다. |
| `exposure` / `bloom` | `1.0` / `"auto"` *(기본값)* | `"bloom"`은 `"auto"`(`1.0x`), `"off"`, 또는 배율 실수(`0.0..=4.0`)를 받으며 배경 `clear_color`는 블룸 발광에서 자동 제외됩니다. |
| `aa` | `"ssaa4x"` *(정밀 QA)* / `"dlaa"` *(프리뷰)* | `"ssaa4x"`는 블러 없이 미세한 선·패턴을 검증하기 최적이며, `"dlaa"`(`Preset K`)로 DLSS 4 Transformer 결과를 확인할 수 있습니다. |
| `shadow_mode` / `shadow_cmp` | `"lit"` *(또는 `"auto"`)* / `"le"` | `"lit"`은 완전 점등 섀도우 맵을 바인딩하며, `"auto"`는 정점 교체·조명 회전·`pose`/`sequence`/`skin_weights`가 없을 때 `"dump"` 3D 그림자를 보존하고 동적 포즈/변경 시 `"lit"`으로 자동 전환합니다. |
| `lighting.preset` | `"dump"` / `"day"` / `"night"` / `"menu"` / `"dorm"` / `"indoor"` / `"party"` | 캐릭터 `cb0` 조명, 주/야간 툰 램프 행(`ramp_day`), 포스트프로세싱 `LutBuilder`·`Bloom` 상수를 해당 실기 환경에 일괄 동기화합니다. |
| `lighting.follow_camera` | `false` *(기본값)* / `true` | 360° 다각도 검수 시 `true`로 두면 `camera.yaw_deg`를 따라 조명이 회전해 후면 역광 암전을 방지합니다. |
| `lighting.ambient_fill` | `0.548` *(인게임 실측값)* | Body/Sheer 셰이더의 인게임 실제 음영 필 밝기입니다(`0.45`–`0.58`). |
| `lighting.sheen_intensity` / `sheen_power` | `0.07` / `3.0` *(인게임 실측값)* | Body/Sheer 셰이더의 인게임 실제 상단·후면 림 광택 수치입니다(`spec_rim_scale: 1.20`). |
| 외곽선 (Outline) | 베이스 드로우 + `"cull": "front"` 페어링 | 동일 덤프의 외곽선 드로우 ID를 함께 넣고, 바디 외곽선에는 `tex_overrides`를 `0/1/2` 슬롯으로 제한하세요. |

---

## 내장 범용 포즈 프리셋 안내 (v1.3 — 25종)

`apmi-offline-verifier`는 [`assets/poses/floor_poses_25.json`](assets/poses/floor_poses_25.json) 카탈로그를 실행 파일에 내장하며 **캐릭터 모델링·메쉬·텍스처는 전혀 포함하지 않습니다.** 모든 프리셋은 순수 해부학적 관절 각도 데이터로 정의되어 있어, 22슬롯 휴머노이드 본 명명 규칙을 따르는 모든 `RigSpec`에 자동 바닥 접지(`Y = 0`)와 SpringBone 워밍업(`warmup_frames`)까지 한 번에 적용됩니다.

### 빠른 포즈 사용법

```powershell
# 내장 25종 포즈 ID · 카테고리 · 별칭 목록 출력
.\apmi-offline-verifier.exe --list-poses

# 단일 포즈 씬 렌더링 (examples/pose.example.json 참고)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\pose.example.json

# 기존 스키닝 씬에 ID·번호·별칭으로 포즈 즉시 적용 + 권장 카메라 구도 자동 스냅
.\apmi-offline-verifier.exe --aa ssaa4x --pose pose_05 --pose-rig .\examples\rig.example.json --pose-camera scene.json
.\apmi-offline-verifier.exe --aa ssaa4x --pose prone_chin_prop --pose-rig .\my_char_rig.json --pose-camera scene.json

# 사용자 커스텀 포즈 카탈로그 JSON으로 교체 실행
.\apmi-offline-verifier.exe --list-poses --pose-file .\my_custom_poses.json
```

또한 `"sequence.motion"`에서 `"type": "pose_preset"`과 `"transition_from"` / `"transition_sec"`을 지정하면 `"rest"`(또는 다른 포즈 프리셋)에서 목표 포즈로 부드럽게 전환되는 애니메이션 시퀀스도 바로 렌더링할 수 있습니다([`AGENTS.md`](AGENTS.md) 참고).

### 내장 포즈 프리셋 25종 전체 표

| ID | 카테고리 | 별칭 (Aliases) | 설명 |
| --- | --- | --- | --- |
| `pose_01` | `kneeling` | `1`, `01`, `kneel_arch_back`, `kneel_look_up` | 무릎 꿇고 허리를 젖혀 위를 올려다보는 포즈 (Kneel Arch Back Looking Up) |
| `pose_02` | `all_fours` | `2`, `02`, `all_fours_rear_arch`, `kneel_hips_back` | 네발 자세로 엉덩이를 높이고 뒤에서 바라본 아치 포즈 (All Fours Rear Hips High) |
| `pose_03` | `kneeling` | `3`, `03`, `kneel_hands_front`, `w_sit_upright` | 무릎을 꿇고 상체를 세운 채 양손을 앞에 짚은 포즈 (Kneeling Hands Placed Front) |
| `pose_04` | `all_fours` | `4`, `04`, `all_fours_front_lean`, `crawl_forward` | 네발 자세로 앞으로 체중을 실어 기어가는 포즈 (All Fours Leaning Forward) |
| `pose_05` | `prone` | `5`, `05`, `prone_chin_prop`, `stomach_chin_hands` | 엎드려 양손으로 턱을 괴고 발을 들어 올린 포즈 (Prone Chin Propped On Hands) |
| `pose_06` | `side_lying` | `6`, `06`, `side_lying_elbow`, `lounge_right_elbow` | 오른쪽 팔꿈치로 상체를 받치고 옆으로 비스듬히 누운 포즈 (Side Lying Propped On Elbow) |
| `pose_07` | `seated` | `7`, `07`, `seated_one_knee_up`, `sit_lean_back_hand` | 한쪽 무릎을 세우고 뒤로 손을 짚고 기대앉은 포즈 (Seated Leaning Back One Knee Up) |
| `pose_08` | `all_fours` | `8`, `08`, `all_fours_side_arch`, `cat_cow_arch` | 네발 자세 측면에서 허리를 깊게 꺾은 아치 포즈 (All Fours Deep Back Arch) |
| `pose_09` | `kneeling` | `9`, `09`, `kneel_front_hands_center`, `w_sit_front` | 정면 W자 무릎 앉기에서 양손을 무릎 사이에 모은 포즈 (Front Kneel Hands Between Knees) |
| `pose_10` | `seated` | `10`, `seated_elbow_on_knee`, `sit_casual_cross` | 세운 무릎 위에 팔꿈치를 얹고 편하게 앉은 포즈 (Seated Elbow Resting On Raised Knee) |
| `pose_11` | `all_fours` | `11`, `all_fours_low_chest`, `crawl_hips_high` | 가슴을 낮추고 엉덩이를 높게 든 네발 자세 (All Fours Low Chest Hips High) |
| `pose_12` | `seated` | `12`, `mermaid_hand_behind_head`, `side_sit_arm_up` | 인어 앉기 자세로 한 손을 머리 뒤로 올린 포즈 (Mermaid Sit One Hand Behind Head) |
| `pose_13` | `prone` | `13`, `prone_crossed_ankles`, `stomach_chin_crossed_legs` | 엎드려 턱을 괴고 양 발목을 X자로 교차한 포즈 (Prone Chin Prop Crossed Ankles) |
| `pose_14` | `seated` | `14`, `mermaid_sit_neat`, `side_sit_lap_hand` | 양다리를 한쪽으로 가지런히 모은 단정한 인어 앉기 (Mermaid Side Sit Neat) |
| `pose_15` | `kneeling` | `15`, `child_stretch`, `arms_extended_bow`, `puppy_stretch` | 무릎 꿇고 양팔을 앞으로 길게 뻗어 엎드린 스트레칭 포즈 (Kneeling Arms Stretched Forward) |
| `pose_16` | `kneeling` | `16`, `kneel_crouch_forward`, `half_kneel_hands_down` | 반무릎 자세로 상체를 숙여 양손을 바닥에 짚은 포즈 (Half Kneel Leaning Forward) |
| `pose_17` | `seated` | `17`, `seated_rear_look_back`, `straddle_look_over_shoulder` | 뒤돌아 앉아 어깨 너머로 시선을 던지는 포즈 (Seated Rear Looking Over Shoulder) |
| `pose_18` | `supine` | `18`, `supine_hands_behind_head`, `recline_knees_bent` | 양손을 머리 뒤에 받치고 무릎을 세워 비스듬히 누운 포즈 (Reclining Hands Behind Head Knees Up) |
| `pose_19` | `all_fours` | `19`, `all_fours_elbows_rear`, `puppy_elbows_hips_high` | 양 팔꿈치를 바닥에 대고 엉덩이를 높게 든 후면 네발 포즈 (All Fours On Elbows Hips High) |
| `pose_20` | `seated` | `20`, `seated_hug_knees`, `knees_to_chest` | 양 무릎을 가슴 쪽으로 끌어안고 앉은 포즈 (Seated Hugging Knees) |
| `pose_21` | `side_lying` | `21`, `side_lying_head_on_hand`, `lazy_side_recline` | 옆으로 누워 한 손으로 머리를 괴고 쉬는 포즈 (Side Lying Head Propped On Hand) |
| `pose_22` | `all_fours` | `22`, `kneel_lunge_rear`, `all_fours_one_leg_back` | 네발 자세에서 한쪽 다리를 뒤로 길게 뻗은 런지 포즈 (Kneeling Lunge One Leg Extended Back) |
| `pose_23` | `kneeling` | `23`, `wide_straddle_kneel`, `frog_sit_hands_center` | 무릎을 넓게 벌리고 정면 중앙에 양손을 짚은 포즈 (Wide Straddle Kneel Hands Center) |
| `pose_24` | `supine` | `24`, `supine_legs_up`, `back_lying_legs_raised` | 등을 대고 누워 양다리를 공중으로 들어 올린 포즈 (Supine Lying Legs Raised In Air) |
| `pose_25` | `seated` | `25`, `seated_lounge_hip_roll`, `side_lounge_hand_support` | 뒤쪽 손으로 바닥을 짚고 골반을 비틀어 비스듬히 앉은 라운지 포즈 (Seated Lounge Hand Supporting Back) |

---

## 로컬 셰이더 및 DLSS DLL 준비 방법 (저작권 안내)

> **주의:** 게임사의 독점 셰이더 바이너리(`shaders/*.bin`), 캐릭터 모델링/메쉬/텍스처, `FrameAnalysis` 덤프, 그리고 NVIDIA의 `nvngx_dlss.dll`은 **저작권 보호를 위해 이 저장소에 포함되지 않습니다.** 사용자가 본인의 로컬 설치 환경에서 직접 준비해야 합니다.

1. <strong><code>shaders/*.bin</code> 로컬 추출</strong>:
   - 본인의 로컬 환경에서 APMI / 3DMigoto로 `FrameAnalysis` 덤프(셰이더 바이너리 덤프 옵션 포함)를 수행하거나 로컬 `ShaderCache`에서 `<해시>-vs.bin` / `<해시>-ps.bin` (및 `<해시>-vs_regex.bin` / `<해시>-ps_regex.bin`) 파일을 추출합니다.
   - 추출한 `.bin` 파일들을 `apmi-offline-verifier.exe` 옆의 `shaders/` 폴더에 넣거나 `--shader-dir <경로>` / `--shader-cache-dir <경로>`로 지정합니다.
2. **(선택) NVIDIA DLSS 4 / DLAA 활성화**:
   - NVIDIA RTX GPU 및 최신 드라이버(`_nvngx.dll`)와 본인 로컬 게임 설치 폴더의 `nvngx_dlss.dll`이 필요합니다.
   - `--dlss-dir <nvngx_dlss.dll이 있는 폴더>`(또는 JSON의 `"dlss_dll_dir"`)로 지정하거나 `apmi-offline-verifier.exe` 옆에 배치하세요.
   - `none`, `ssaa2x`, `ssaa4x`, `taa` 모드는 DLSS 없이 **모든 DirectX 11 하드웨어 GPU**에서 동작합니다.

---

## 빌드 및 테스트

**요구 사양**: Windows x86_64, DirectX 11 GPU, Rust 툴체인(`x86_64-pc-windows-msvc`).
빌드할 때 Windows FXC 런타임(`d3dcompiler_47.dll`)으로 내장 HLSL을 컴파일합니다. 사용자 지정 HLSL은 실행 시 읽습니다. 출력 대기열 통합 테스트에는 GPU 축소 경로가 지원되는 DX11 장치가 필요합니다.

```powershell
# 단위 테스트와 출력 대기열 통합 테스트 실행
cargo test

# 릴리즈 바이너리 빌드
cargo build --release
# 생성 위치: target\release\apmi-offline-verifier.exe
```

*(선택: 로컬에 추출한 셰이더 폴더를 대상으로 확장 리플렉션 테스트를 실행하려면 `APMI_SHADER_DIR=경로\shaders` 환경 변수를 설정하고 `cargo test`를 실행하세요.)*

---

## CLI 옵션

```text
Usage: apmi-offline-verifier [OPTIONS] <scene.json> [scene2.json ...]

Options:
  --scene, --config <path>          씬 JSON 경로 명시적 별칭
  --aa <none|ssaa2x|ssaa4x|taa|dlaa|dlss-quality|dlss-balanced|dlss-perf|dlss-ultra-perf>
  --batch                           독립 장면 사이에서 고정된 입력 재사용 (사전 입력 파일 점검 포함)
  --profile                         단계별 시간과 처리 경로를 표준 오류에 출력
  --compact-png                     기존 무손실 PNG 압축 방식 사용
  --cpu-resolve                     AA 축소·누적에 CPU 비교 경로 사용
  --bloom <auto|off|FLOAT>          (기본값: auto = 1.0x)
  --mip-bias <FLOAT>                wrap·clamp 샘플러 MipLODBias 명시적 덮어쓰기 [-16.0, 15.99]
  --permute-draws                   불투명 드로우 역순 <stem>_perm_rev.png 추가 렌더링 + 픽셀 차이 출력
  --lighting-sweep                  day, night, indoor 조명 변형 <stem>_light_{day,night,indoor}.png 추가 렌더링
  --dump-schema                     전체 scene.json JSON 스키마 출력 후 종료
  --strict-schema                   알 수 없는 JSON 필드를 경고 대신 치명적 오류로 처리
  --shader-dir <path>               (기본값: <exe_dir>\shaders 또는 .\shaders)
  --shader-cache-dir <path>         (*_regex.bin 보조 ShaderCache 폴더)
  --dlss-dir <path>                 (기본값: <exe_dir> 또는 APMI_DLSS_DIR)
  --dlss-preset <K|J|L|M|default>   (기본값: K, DLSS 4 Transformer)
  --dlss-auto-exposure <true|false> (기본값: false)
  --dlss-jitter-sign <1|-1>         (기본값: 1)
  --temporal-frames <N>             (기본값: DLSS 스케일별 자동 / 16)
  --native-mode <rigid|solver|recorded>  (RigSpec 체인 모드 일괄 덮어쓰기)
  --phys-strength <FLOAT>           (커스텀 Pass 1/2 물리 CS 강도 덮어쓰기)
  --compare-apmr <path>             (APMR v1 실기 녹화본 대비 mm 오차 비교)
  --pose <id|alias>                 (시맨틱 포즈 프리셋 적용, 예: pose_01..pose_25)
  --pose-file <path>                (내장 카탈로그를 덮어쓰는 외부 포즈 JSON 경로)
  --pose-rig <preset|path>          (--pose 사용 시 적용할 리그 프리셋 또는 JSON 경로)
  --pose-camera                     (포즈 프리셋의 권장 카메라 구도로 자동 스냅)
  --list-poses                      (사용 가능한 포즈 프리셋 목록 출력 후 종료)
  -h, --help                        도움말 출력
```

실행 예시:

```powershell
# 단일 프레임 프리뷰
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\scene.example.json

# 단일 포즈 프리뷰 (examples/pose.example.json 참고)
.\apmi-offline-verifier.exe --aa ssaa4x --shader-dir .\shaders examples\pose.example.json
.\apmi-offline-verifier.exe --aa ssaa4x --pose pose_18 --pose-camera examples\pose.example.json

# 멀티 프레임 SpringBone + glTF 점프 시퀀스 (examples/sequence_jump.example.json 참고)
.\apmi-offline-verifier.exe --aa ssaa2x --shader-dir .\shaders examples\sequence_jump.example.json
```

---

## 최소 JSON 씬 명세

플레이스홀더 경로로 작성된 기본 템플릿은 [`examples/scene.example.json`](examples/scene.example.json), 단일 포즈 템플릿은 [`examples/pose.example.json`](examples/pose.example.json)을 참고하세요.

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

## 포즈 · 시퀀스 · 내장 모션 · 커스텀 리그 템플릿

- **AI 에이전트용 전체 JSON 스키마 가이드**: [`AGENTS.md`](AGENTS.md)
- **기본 내장·동봉 포즈 및 모션 (별도 다운로드 없이 즉시 사용 가능)**:
  - **내장 범용 포즈 프리셋 25종** ([`assets/poses/floor_poses_25.json`](assets/poses/floor_poses_25.json)): `pose_01`..`pose_25` (무릎 꿇기·네발 자세·앉기·엎드리기·눕기·옆으로 눕기) — `--pose`, 정지 `"pose"` 블록, `"type": "pose_preset"` 시퀀스 전환 지원
  - **동봉 CC0 1.0 glTF 2.0 7종 팩** ([`assets/motions/cc0_quaternius/apmi_cc0_core7.gltf`](assets/motions/cc0_quaternius/apmi_cc0_core7.gltf), `380 KB`): `Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start`, `Jump_Loop`, `Jump_Land`, `Dance_Loop`
  - **내장 복합 점프 시퀀스 (`"type": "gltf_jump_sequence"`)**: `Idle_Loop → Jump_Start → Jump_Loop (+ 포물선 world_y) → Jump_Land → Idle_Loop`
  - **내장 절차적 모션 7종 (`"type": "procedural"`)**: `idle`, `jump`, `walk`, `turn360`, `jump_walk_turn`, `dynamic_jump`, `root_flip_90` (`"lock_xz": true` 지원)
- **단일 포즈 씬 템플릿**: [`examples/pose.example.json`](examples/pose.example.json)
- **점프 시퀀스 씬 템플릿**: [`examples/sequence_jump.example.json`](examples/sequence_jump.example.json)
- **커스텀 캐릭터 `RigSpec` 템플릿**: [`examples/rig.example.json`](examples/rig.example.json) (특정 캐릭터 프리셋 없이 100% 범용 JSON으로 `*_Twist*`/`*_Corrective*` 보조본, 가슴·머리카락·치마·리본 체인, 캡슐 충돌체를 정의; 스모크 테스트용 합성 40본 리그 `"rig": { "preset": "example_humanoid" }` 지원)

---

## 크레딧 (Credits)

- <strong>Gemini 4 Neon (XHigh) / Antigravity (Google DeepMind)</strong> : 아키텍처 설계, Rust DX11·NGX DLSS·GPU 스키닝 시퀀스 및 포즈 파이프라인 통합, 반각 관절 보정본 구현, DXBC 바이트코드 리플렉션 및 시각 QA 검증
- <strong>Claude Opus 5.6 (Claude Code CLI)</strong> : 순수 Rust `xmath`/`rig`/`motion`/`springbone`/`gltf_motion` 코어 물리·리타게터, `pose` 시맨틱 엔진 및 25종 포즈 카탈로그 작성, 코드 감사
- <strong>noire113-dev</strong> : 프로젝트 기획·방향 설정, 실기 캡처·테스트, 시각 QA 피드백 및 릴리스 관리

## 라이선스

[MIT License](LICENSE)로 배포됩니다.
