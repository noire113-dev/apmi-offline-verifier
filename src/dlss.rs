#[cfg(not(target_arch = "x86_64"))]
compile_error!("src/dlss.rs requires x86_64 MSVC ABI for NVSDK_NGX_Parameter vtable layout");

use anyhow::{anyhow, bail, Context, Result};
use std::ffi::{c_char, c_void, CString, OsString};
use std::fs;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{FreeLibrary, ERROR_MORE_DATA, ERROR_SUCCESS, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_SRV_DIMENSION_TEXTURE2D;
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext, ID3D11Resource,
    ID3D11SamplerState, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_SHADER_RESOURCE_VIEW_DESC,
    D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_SRV, D3D11_TEX2D_UAV, D3D11_TEXTURE2D_DESC,
    D3D11_UAV_DIMENSION_TEXTURE2D, D3D11_UNORDERED_ACCESS_VIEW_DESC,
    D3D11_UNORDERED_ACCESS_VIEW_DESC_0, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC,
};
use windows::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetProcAddress, LoadLibraryExW, LoadLibraryW, LOAD_WITH_ALTERED_SEARCH_PATH,
};
use windows::Win32::System::Registry::{
    RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ,
    REG_EXPAND_SZ, REG_SZ, REG_VALUE_TYPE,
};

#[link(name = "kernel32")]
extern "system" {
    fn ExpandEnvironmentStringsW(lp_src: *const u16, lp_dst: *mut u16, n_size: u32) -> u32;
    fn GetSystemDirectoryW(lp_buffer: *mut u16, u_size: u32) -> u32;
}

// ============================================================================
// Official NVIDIA NGX SDK Constants & Structs (verified against NVIDIA/DLSS
// include/nvsdk_ngx.h, nvsdk_ngx_defs.h, nvsdk_ngx_params.h, nvsdk_ngx_loader.h,
// and live _nvngx.dll x64 disassembly)
// ============================================================================

const NVSDK_NGX_VERSION_API: u32 = 0x0000_0015;
const NVSDK_NGX_RESULT_FAIL_MASK: u32 = 0xFFF0_0000;
const NVSDK_NGX_RESULT_FAIL: u32 = 0xBAD0_0000;

const NVSDK_NGX_FEATURE_SUPER_SAMPLING: u32 = 1;
const NVSDK_NGX_ENGINE_TYPE_CUSTOM: u32 = 0;

// NVSDK_NGX_DLSS_Feature_Flags
const DLSS_FLAG_IS_HDR: i32 = 1 << 0;
const DLSS_FLAG_MV_LOW_RES: i32 = 1 << 1;
const DLSS_FLAG_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_FLAG_AUTO_EXPOSURE: i32 = 1 << 6;

/// Builds `DLSS.Feature.Create.Flags` from `auto_exposure` and depth convention (`depth_inverted`).
/// Sets `DLSS_FLAG_DEPTH_INVERTED` only for Reverse-Z (`depth_inverted == true`), leaving it clear
/// for Forward-Z (`depth_inverted == false`).
pub fn build_dlss_create_flags(auto_exposure: bool, depth_inverted: bool) -> i32 {
    let mut flags = DLSS_FLAG_IS_HDR | DLSS_FLAG_MV_LOW_RES;
    if depth_inverted {
        flags |= DLSS_FLAG_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_FLAG_AUTO_EXPOSURE;
    }
    flags
}

/// Returns whether DLSS should enable `DLSS_FLAG_AUTO_EXPOSURE`.
/// Explicit `Some(true)` / `Some(false)` from CLI/JSON is always honored verbatim (never
/// overridden by `exposure_scale`). When `None` (unspecified), auto-exposure is enabled for
/// positive finite non-unit `exposure_scale` values.
pub fn effective_auto_exposure(auto_exposure: Option<bool>, exposure_scale: f32) -> bool {
    match auto_exposure {
        Some(explicit) => explicit,
        None => {
            exposure_scale.is_finite()
                && exposure_scale > 0.0
                && (exposure_scale - 1.0).abs() > 1e-4
        }
    }
}

/// Sanitizes `(DLSS.Pre.Exposure, DLSS.Exposure.Scale)` per NGX contract:
/// `DLSS.Exposure.Scale` is only meaningful alongside an explicit `ExposureTexture`, so when
/// no exposure texture is bound it stays `1.0` to avoid double-applying downstream `post.rs` exposure.
pub fn effective_eval_exposure(
    pre_exposure: f32,
    exposure_scale: f32,
    has_exposure_texture: bool,
) -> (f32, f32) {
    let pre_exp = if pre_exposure.is_finite() && pre_exposure > 0.0 {
        pre_exposure
    } else {
        1.0
    };
    let exp_scale = if has_exposure_texture && exposure_scale.is_finite() && exposure_scale > 0.0 {
        exposure_scale
    } else {
        1.0
    };
    (pre_exp, exp_scale)
}

/// Clears D3D11 immediate-context slots that NVIDIA NGX `EvaluateFeature` may mutate
/// without restoring: OM RTVs, GS/HS/DS/CS shaders, VS/PS CBs 7..13, CS CBs 0..13,
/// VS samplers 1..15, CS samplers 0..15, VS/PS/CS SRVs, and CS UAVs u0..u7.
pub fn reset_d3d11_state_after_evaluate(ctx: &ID3D11DeviceContext) {
    let empty_cbs7: [Option<ID3D11Buffer>; 7] = std::array::from_fn(|_| None);
    let empty_cbs14: [Option<ID3D11Buffer>; 14] = std::array::from_fn(|_| None);
    let empty_samps15: [Option<ID3D11SamplerState>; 15] = std::array::from_fn(|_| None);
    let empty_samps16: [Option<ID3D11SamplerState>; 16] = std::array::from_fn(|_| None);
    let empty_srvs16: [Option<ID3D11ShaderResourceView>; 16] = std::array::from_fn(|_| None);
    let empty_srvs32: [Option<ID3D11ShaderResourceView>; 32] = std::array::from_fn(|_| None);
    let empty_uavs8: [Option<ID3D11UnorderedAccessView>; 8] = std::array::from_fn(|_| None);
    unsafe {
        ctx.OMSetRenderTargets(None, None);
        ctx.GSSetShader(None, None);
        ctx.HSSetShader(None, None);
        ctx.DSSetShader(None, None);
        ctx.CSSetShader(None, None);
        ctx.CSSetUnorderedAccessViews(0, 8, Some(empty_uavs8.as_ptr()), None);
        ctx.CSSetShaderResources(0, Some(&empty_srvs32));
        ctx.CSSetConstantBuffers(0, Some(&empty_cbs14));
        ctx.CSSetSamplers(0, Some(&empty_samps16));
        ctx.VSSetConstantBuffers(7, Some(&empty_cbs7));
        ctx.PSSetConstantBuffers(7, Some(&empty_cbs7));
        ctx.VSSetSamplers(1, Some(&empty_samps15));
        ctx.VSSetShaderResources(0, Some(&empty_srvs16));
        ctx.PSSetShaderResources(0, Some(&empty_srvs32));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DlssQuality {
    Dlaa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl DlssQuality {
    /// NVSDK_NGX_PerfQuality_Value enum value
    pub fn perf_quality_value(self) -> i32 {
        match self {
            DlssQuality::Performance => 0,      // MaxPerf
            DlssQuality::Balanced => 1,         // Balanced
            DlssQuality::Quality => 2,          // MaxQuality
            DlssQuality::UltraPerformance => 3, // UltraPerformance
            DlssQuality::Dlaa => 5,             // DLAA
        }
    }

    pub fn preset_hint_key(self) -> &'static str {
        match self {
            DlssQuality::Dlaa => "DLSS.Hint.Render.Preset.DLAA",
            DlssQuality::Quality => "DLSS.Hint.Render.Preset.Quality",
            DlssQuality::Balanced => "DLSS.Hint.Render.Preset.Balanced",
            DlssQuality::Performance => "DLSS.Hint.Render.Preset.Performance",
            DlssQuality::UltraPerformance => "DLSS.Hint.Render.Preset.UltraPerformance",
        }
    }

    pub fn fallback_scale(self) -> f32 {
        match self {
            DlssQuality::Dlaa => 1.0,
            DlssQuality::Quality => 2.0 / 3.0,
            DlssQuality::Balanced => 0.58,
            DlssQuality::Performance => 0.5,
            DlssQuality::UltraPerformance => 1.0 / 3.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DlssPreset {
    Default,
    J,
    K,
    L,
    M,
}

impl DlssPreset {
    pub fn parse_strict(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "DEFAULT" => Ok(DlssPreset::Default),
            "J" => Ok(DlssPreset::J),
            "K" => Ok(DlssPreset::K),
            "L" => Ok(DlssPreset::L),
            "M" => Ok(DlssPreset::M),
            other => bail!(
                "Unknown DLSS preset '{}'. Expected: K | J | L | M | default",
                other
            ),
        }
    }

    #[allow(dead_code)]
    pub fn parse(s: &str) -> Self {
        Self::parse_strict(s).unwrap_or(DlssPreset::Default)
    }

    pub fn ngx_value(self) -> u32 {
        match self {
            DlssPreset::Default => 0,
            DlssPreset::J => 10,
            DlssPreset::K => 11,
            DlssPreset::L => 12,
            DlssPreset::M => 13,
        }
    }
}

#[inline]
fn ngx_succeeded(res: u32) -> bool {
    (res & NVSDK_NGX_RESULT_FAIL_MASK) != NVSDK_NGX_RESULT_FAIL
}

fn ngx_err_str(res: u32) -> String {
    let label = match res {
        0x1 => "Success",
        0xBAD0_0000 => "Fail",
        0xBAD0_0001 => "FAIL_FeatureNotSupported",
        0xBAD0_0002 => "FAIL_PlatformError",
        0xBAD0_0003 => "FAIL_FeatureAlreadyExists",
        0xBAD0_0004 => "FAIL_FeatureNotFound",
        0xBAD0_0005 => "FAIL_InvalidParameter",
        0xBAD0_0006 => "FAIL_ScratchBufferTooSmall",
        0xBAD0_0007 => "FAIL_NotInitialized",
        0xBAD0_0008 => "FAIL_UnsupportedInputFormat",
        0xBAD0_0009 => "FAIL_RWFlagMissing",
        0xBAD0_000A => "FAIL_MissingInput",
        0xBAD0_000B => "FAIL_UnableToInitializeFeature",
        0xBAD0_000C => "FAIL_OutOfDate",
        0xBAD0_000D => "FAIL_OutOfGPUMemory",
        0xBAD0_000E => "FAIL_UnsupportedFormat",
        0xBAD0_000F => "FAIL_UnableToWriteToAppDataPath",
        0xBAD0_0010 => "FAIL_UnsupportedParameter",
        0xBAD0_0011 => "FAIL_Denied",
        0xBAD0_0012 => "FAIL_NotImplemented",
        _ => "Unknown",
    };
    format!("0x{:08X} ({})", res, label)
}

#[repr(C)]
struct NgxPathListInfo {
    path: *const *const u16,
    length: u32,
}

#[repr(C)]
struct NgxLoggingInfo {
    logging_callback: *const c_void,
    minimum_logging_level: u32,
    disable_other_logging_sinks: bool,
}

/// Verified via MSVC cl.exe & _nvngx.dll disassembly: sizeof = 40, PathListInfo@0, InternalData@16, LoggingInfo@24
#[repr(C)]
struct NgxFeatureCommonInfo {
    path_list_info: NgxPathListInfo,
    internal_data: *mut c_void,
    logging_info: NgxLoggingInfo,
}

/// Exact x64 MSVC vtable layout of `NVSDK_NGX_Parameter` (verified against live `_nvngx.dll` vtable):
/// MSVC reverses declaration order within overloaded virtual method groups (`Set` and `Get`)!
#[repr(C)]
#[allow(dead_code)]
struct NgxParameterVtbl {
    // Set overloads (slots 0..=7, REVERSED from header declaration!)
    set_void_ptr: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    set_d3d12_res: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    set_d3d11_res: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    set_i: unsafe extern "C" fn(*mut NgxParameter, *const c_char, i32),
    set_ui: unsafe extern "C" fn(*mut NgxParameter, *const c_char, u32),
    set_d: unsafe extern "C" fn(*mut NgxParameter, *const c_char, f64),
    set_f: unsafe extern "C" fn(*mut NgxParameter, *const c_char, f32),
    set_ull: unsafe extern "C" fn(*mut NgxParameter, *const c_char, u64),
    // Get overloads (slots 8..=15, REVERSED from header declaration!)
    get_void_ptr: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> u32,
    get_d3d12_res: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> u32,
    get_d3d11_res: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> u32,
    get_i: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut i32) -> u32,
    get_ui: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut u32) -> u32,
    get_d: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut f64) -> u32,
    get_f: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut f32) -> u32,
    get_ull: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut u64) -> u32,
    // Reset (slot 16)
    reset: unsafe extern "C" fn(*mut NgxParameter),
}

#[repr(C)]
struct NgxParameter {
    vtbl: *const NgxParameterVtbl,
}

impl NgxParameter {
    unsafe fn set_ui(p: *mut Self, name: &str, val: u32) {
        let c = CString::new(name).unwrap();
        ((*(*p).vtbl).set_ui)(p, c.as_ptr(), val);
    }
    unsafe fn set_i(p: *mut Self, name: &str, val: i32) {
        let c = CString::new(name).unwrap();
        ((*(*p).vtbl).set_i)(p, c.as_ptr(), val);
    }
    unsafe fn set_f(p: *mut Self, name: &str, val: f32) {
        let c = CString::new(name).unwrap();
        ((*(*p).vtbl).set_f)(p, c.as_ptr(), val);
    }
    unsafe fn set_d3d11_res(p: *mut Self, name: &str, res: *mut c_void) {
        let c = CString::new(name).unwrap();
        ((*(*p).vtbl).set_d3d11_res)(p, c.as_ptr(), res);
    }
    unsafe fn get_ui(p: *const Self, name: &str) -> Option<u32> {
        let c = CString::new(name).unwrap();
        let mut out = 0u32;
        let r = ((*(*p).vtbl).get_ui)(p, c.as_ptr(), &mut out);
        if ngx_succeeded(r) { Some(out) } else { None }
    }
    unsafe fn get_i(p: *const Self, name: &str) -> Option<i32> {
        let c = CString::new(name).unwrap();
        let mut out = 0i32;
        let r = ((*(*p).vtbl).get_i)(p, c.as_ptr(), &mut out);
        if ngx_succeeded(r) { Some(out) } else { None }
    }
    unsafe fn get_ull(p: *const Self, name: &str) -> Option<u64> {
        let c = CString::new(name).unwrap();
        let mut out = 0u64;
        let r = ((*(*p).vtbl).get_ull)(p, c.as_ptr(), &mut out);
        if ngx_succeeded(r) { Some(out) } else { None }
    }
    unsafe fn get_void_ptr(p: *const Self, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).unwrap();
        let mut out: *mut c_void = std::ptr::null_mut();
        let r = ((*(*p).vtbl).get_void_ptr)(p, c.as_ptr(), &mut out);
        if ngx_succeeded(r) && !out.is_null() { Some(out) } else { None }
    }
    unsafe fn reset(p: *mut Self) {
        ((*(*p).vtbl).reset)(p);
    }
}

/// Ensures `NVSDK_NGX_Parameter::Reset()` runs on scope exit so raw `ID3D11Resource*`
/// pointers stored without `AddRef()` never outlive the borrowed textures.
struct ParamResetGuard(*mut NgxParameter);

impl Drop for ParamResetGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                NgxParameter::reset(self.0);
            }
        }
    }
}

#[repr(C)]
struct NgxHandle {
    _opaque: [u8; 0],
}

// _nvngx.dll direct core entrypoints (note: InSDKVersion comes BEFORE InFeatureInfo in NGX Core!)
type PfnD3d11InitProjectId = unsafe extern "C" fn(
    in_project_id: *const c_char,
    in_engine_type: u32,
    in_engine_version: *const c_char,
    in_app_data_path: *const u16,
    in_device: *mut c_void,
    in_sdk_version: u32,
    in_feature_info: *const NgxFeatureCommonInfo,
) -> u32;

type PfnD3d11InitExt = unsafe extern "C" fn(
    in_app_id: u64,
    in_app_data_path: *const u16,
    in_device: *mut c_void,
    in_sdk_version: u32,
    in_feature_info: *const NgxFeatureCommonInfo,
) -> u32;

type PfnD3d11Shutdown1 = unsafe extern "C" fn(in_device: *mut c_void, out_n_left: *mut u32) -> u32;
type PfnD3d11Shutdown = unsafe extern "C" fn() -> u32;
type PfnD3d11GetCapParams = unsafe extern "C" fn(out_params: *mut *mut NgxParameter) -> u32;
type PfnD3d11AllocParams = unsafe extern "C" fn(out_params: *mut *mut NgxParameter) -> u32;
type PfnD3d11DestroyParams = unsafe extern "C" fn(in_params: *mut NgxParameter) -> u32;
type PfnD3d11CreateFeature = unsafe extern "C" fn(
    in_ctx: *mut c_void,
    in_feature_id: u32,
    in_params: *const NgxParameter,
    out_handle: *mut *mut NgxHandle,
) -> u32;
type PfnD3d11EvaluateFeature = unsafe extern "C" fn(
    in_ctx: *mut c_void,
    in_handle: *const NgxHandle,
    in_params: *const NgxParameter,
    in_callback: *const c_void,
) -> u32;
type PfnD3d11ReleaseFeature = unsafe extern "C" fn(in_handle: *mut NgxHandle) -> u32;
type PfnOptimalSettingsCb = unsafe extern "C" fn(in_params: *mut NgxParameter) -> u32;

unsafe fn shutdown_ngx(
    fn_shutdown1: Option<PfnD3d11Shutdown1>,
    fn_shutdown: Option<PfnD3d11Shutdown>,
    device_ptr: *mut c_void,
) {
    if let Some(f) = fn_shutdown1 {
        let mut left = 0u32;
        let _ = f(device_ptr, &mut left);
    } else if let Some(f) = fn_shutdown {
        let _ = f();
    }
}

struct LibGuard(HMODULE);

impl LibGuard {
    fn handle(&self) -> HMODULE {
        self.0
    }

    fn into_raw(self) -> HMODULE {
        let h = self.0;
        std::mem::forget(self);
        h
    }
}

impl Drop for LibGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = FreeLibrary(self.0);
            }
        }
    }
}

struct RegKeyGuard(HKEY);

impl Drop for RegKeyGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = RegCloseKey(self.0);
        }
    }
}

struct NgxInitGuard {
    active: bool,
    device_ptr: *mut c_void,
    fn_shutdown1: Option<PfnD3d11Shutdown1>,
    fn_shutdown: Option<PfnD3d11Shutdown>,
    fn_destroy_params: PfnD3d11DestroyParams,
    cap_params: *mut NgxParameter,
    create_params: *mut NgxParameter,
    eval_params: *mut NgxParameter,
}

impl NgxInitGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for NgxInitGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        unsafe {
            if !self.eval_params.is_null() {
                let _ = (self.fn_destroy_params)(self.eval_params);
            }
            if !self.create_params.is_null() {
                let _ = (self.fn_destroy_params)(self.create_params);
            }
            if !self.cap_params.is_null() {
                let _ = (self.fn_destroy_params)(self.cap_params);
            }
            shutdown_ngx(self.fn_shutdown1, self.fn_shutdown, self.device_ptr);
        }
    }
}

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn path_to_wide_null(p: &Path) -> Vec<u16> {
    p.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn strip_surrounding_quotes_wide(w: &[u16]) -> &[u16] {
    let mut s = w;
    while s.first() == Some(&(b' ' as u16)) || s.first() == Some(&(b'\t' as u16)) {
        s = &s[1..];
    }
    while s.last() == Some(&(b' ' as u16)) || s.last() == Some(&(b'\t' as u16)) {
        s = &s[..s.len() - 1];
    }
    if s.len() >= 2 && s.first() == Some(&(b'"' as u16)) && s.last() == Some(&(b'"' as u16)) {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn expand_env_wide(src_null_terminated: &[u16]) -> Option<Vec<u16>> {
    if src_null_terminated.last() != Some(&0) {
        return None;
    }
    unsafe {
        let mut cap =
            ExpandEnvironmentStringsW(src_null_terminated.as_ptr(), std::ptr::null_mut(), 0);
        for _ in 0..2 {
            if cap == 0 {
                return None;
            }
            let mut out = vec![0u16; cap as usize];
            let written =
                ExpandEnvironmentStringsW(src_null_terminated.as_ptr(), out.as_mut_ptr(), cap);
            if written == 0 {
                return None;
            }
            if written <= cap {
                let end = out[..(written as usize)]
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(written as usize);
                out.truncate(end);
                return Some(out);
            }
            cap = written;
        }
        None
    }
}

fn current_exe_dir() -> Option<PathBuf> {
    unsafe {
        let mut cap = 260usize;
        loop {
            let mut buf = vec![0u16; cap];
            let len = GetModuleFileNameW(None, &mut buf) as usize;
            if len == 0 {
                return None;
            }
            if len < cap {
                let exe = PathBuf::from(OsString::from_wide(&buf[..len]));
                return exe.parent().map(Path::to_path_buf);
            }
            if cap >= 32768 {
                return None;
            }
            cap *= 2;
        }
    }
}

fn system32_dir() -> Option<PathBuf> {
    unsafe {
        let req = GetSystemDirectoryW(std::ptr::null_mut(), 0);
        if req > 0 {
            let mut buf = vec![0u16; req as usize];
            let len = GetSystemDirectoryW(buf.as_mut_ptr(), req);
            if len > 0 && len < req {
                let p = PathBuf::from(OsString::from_wide(&buf[..(len as usize)]));
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    std::env::var_os("SystemRoot")
        .map(|r| PathBuf::from(r).join("System32"))
        .filter(|p| p.is_dir())
}

fn read_hklm_path(subkey: &str, value_name: &str) -> Option<PathBuf> {
    unsafe {
        let sub_w = to_wide_null(subkey);
        let val_w = to_wide_null(value_name);
        let mut hkey = HKEY::default();
        if RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(sub_w.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        ) != ERROR_SUCCESS
        {
            return None;
        }
        let _key_guard = RegKeyGuard(hkey);

        let mut reg_type = REG_VALUE_TYPE(0);
        let mut byte_len = 0u32;
        let st_probe = RegQueryValueExW(
            hkey,
            PCWSTR(val_w.as_ptr()),
            None,
            Some(&mut reg_type),
            None,
            Some(&mut byte_len),
        );
        if st_probe != ERROR_SUCCESS
            || byte_len == 0
            || (reg_type != REG_SZ && reg_type != REG_EXPAND_SZ)
        {
            return None;
        }

        for _ in 0..4 {
            let n_u16 = (byte_len as usize).div_ceil(2);
            let mut buf = vec![0u16; n_u16 + 1];
            let mut actual_bytes = (n_u16 * 2) as u32;
            let st = RegQueryValueExW(
                hkey,
                PCWSTR(val_w.as_ptr()),
                None,
                Some(&mut reg_type),
                Some(buf.as_mut_ptr() as *mut u8),
                Some(&mut actual_bytes),
            );
            if st == ERROR_MORE_DATA {
                byte_len = actual_bytes;
                continue;
            }
            if st != ERROR_SUCCESS || (reg_type != REG_SZ && reg_type != REG_EXPAND_SZ) {
                return None;
            }
            let count = ((actual_bytes as usize) / 2).min(n_u16);
            buf[count] = 0;
            let end = buf[..count].iter().position(|&c| c == 0).unwrap_or(count);
            if end == 0 {
                return None;
            }
            let wide = if reg_type == REG_EXPAND_SZ {
                expand_env_wide(&buf[..=end])?
            } else {
                buf[..end].to_vec()
            };
            let trimmed = strip_surrounding_quotes_wide(&wide);
            if trimmed.is_empty() {
                return None;
            }
            let p = PathBuf::from(OsString::from_wide(trimmed));
            if p.is_dir() || p.is_file() {
                return Some(p);
            }
            return None;
        }
        None
    }
}

fn try_load_dll(full: &Path) -> Option<HMODULE> {
    if !full.is_file() {
        return None;
    }
    let w = path_to_wide_null(full);
    unsafe {
        if let Ok(h) = LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) {
            if !h.is_invalid() {
                return Some(h);
            }
        }
        if let Ok(h) = LoadLibraryW(PCWSTR(w.as_ptr())) {
            if !h.is_invalid() {
                return Some(h);
            }
        }
    }
    None
}

fn load_ngx_core_dll() -> Result<(HMODULE, PathBuf)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    // 1. Directory next to executable
    if let Some(dir) = current_exe_dir() {
        candidates.push(dir);
    }
    // 2. Official NVIDIA registry paths (matching nvsdk_ngx_loader.h)
    for (subkey, val) in [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ] {
        if let Some(p) = read_hklm_path(subkey, val) {
            if !candidates.contains(&p) {
                candidates.push(p);
            }
        }
    }
    // 3. System32 fallback (non-DCH / legacy driver installs)
    if let Some(sys32) = system32_dir() {
        if !candidates.contains(&sys32) {
            candidates.push(sys32);
        }
    }

    for cand in &candidates {
        if cand.is_file() {
            if let Some(h) = try_load_dll(cand) {
                return Ok((h, cand.clone()));
            }
        } else if cand.is_dir() {
            for dll_name in ["_nvngx.dll", "nvngx.dll"] {
                let full = cand.join(dll_name);
                if let Some(h) = try_load_dll(&full) {
                    return Ok((h, full));
                }
            }
        }
    }
    bail!(
        "Could not locate/load NVIDIA NGX Core (_nvngx.dll). Checked: {:?}",
        candidates
    )
}

unsafe fn get_proc<T>(lib: HMODULE, name: &str) -> Result<T> {
    let c = CString::new(name)?;
    let p = GetProcAddress(lib, windows::core::PCSTR(c.as_ptr() as *const u8))
        .ok_or_else(|| anyhow!("Missing export '{}' in _nvngx.dll", name))?;
    Ok(std::mem::transmute_copy(&p))
}

fn fallback_render_size(out_w: u32, out_h: u32, quality: DlssQuality) -> (u32, u32) {
    if out_w == 0 || out_h == 0 {
        return (out_w, out_h);
    }
    let s = quality.fallback_scale();
    let rw = (((out_w as f32) * s).round() as u32).clamp(1, out_w);
    let rh = (((out_h as f32) * s).round() as u32).clamp(1, out_h);
    (rw, rh)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FeatureKey {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    quality: DlssQuality,
    preset: DlssPreset,
    auto_exposure: bool,
    depth_inverted: bool,
}

pub struct NgxDlssContext {
    // Owned COM clone guarantees `ID3D11Device` stays alive until AFTER `Drop::drop`
    // completes `NVSDK_NGX_D3D11_Shutdown1` (Rust drops struct fields after `Drop::drop`).
    device: ID3D11Device,
    lib: HMODULE,
    dll_dir: PathBuf,
    fn_shutdown1: Option<PfnD3d11Shutdown1>,
    fn_shutdown: Option<PfnD3d11Shutdown>,
    fn_destroy_params: PfnD3d11DestroyParams,
    fn_create_feature: PfnD3d11CreateFeature,
    fn_eval_feature: PfnD3d11EvaluateFeature,
    fn_release_feature: PfnD3d11ReleaseFeature,
    cap_params: *mut NgxParameter,
    create_params: *mut NgxParameter,
    eval_params: *mut NgxParameter,
    feature_handle: *mut NgxHandle,
    feature_key: Option<FeatureKey>,
    depth_copy_cs: Option<ID3D11ComputeShader>,
    depth_r32_cache: Option<(u32, u32, ID3D11Texture2D, ID3D11UnorderedAccessView)>,
}

impl NgxDlssContext {
    pub fn new(device: &ID3D11Device, dlss_dll_dir: &Path, log_dir: &Path) -> Result<Self> {
        fs::create_dir_all(log_dir)
            .with_context(|| format!("create NGX log dir {}", log_dir.display()))?;
        let (lib_raw, core_path) = load_ngx_core_dll()?;
        let lib_guard = LibGuard(lib_raw);
        let lib = lib_guard.handle();

        unsafe {
            let fn_init_proj: Option<PfnD3d11InitProjectId> =
                get_proc(lib, "NVSDK_NGX_D3D11_Init_ProjectID").ok();
            let fn_init_ext: Option<PfnD3d11InitExt> =
                get_proc(lib, "NVSDK_NGX_D3D11_Init_Ext").ok();
            let fn_shutdown1: Option<PfnD3d11Shutdown1> =
                get_proc(lib, "NVSDK_NGX_D3D11_Shutdown1").ok();
            let fn_shutdown: Option<PfnD3d11Shutdown> =
                get_proc(lib, "NVSDK_NGX_D3D11_Shutdown").ok();
            let fn_get_cap: PfnD3d11GetCapParams =
                get_proc(lib, "NVSDK_NGX_D3D11_GetCapabilityParameters")?;
            let fn_alloc_params: PfnD3d11AllocParams =
                get_proc(lib, "NVSDK_NGX_D3D11_AllocateParameters")?;
            let fn_destroy_params: PfnD3d11DestroyParams =
                get_proc(lib, "NVSDK_NGX_D3D11_DestroyParameters")?;
            let fn_create_feature: PfnD3d11CreateFeature =
                get_proc(lib, "NVSDK_NGX_D3D11_CreateFeature")?;
            let fn_eval_feature: PfnD3d11EvaluateFeature =
                get_proc(lib, "NVSDK_NGX_D3D11_EvaluateFeature")?;
            let fn_release_feature: PfnD3d11ReleaseFeature =
                get_proc(lib, "NVSDK_NGX_D3D11_ReleaseFeature")?;

            let log_dir_w = path_to_wide_null(log_dir);
            let dll_dir_w = path_to_wide_null(dlss_dll_dir);
            let search_paths: [*const u16; 1] = [dll_dir_w.as_ptr()];
            let common_info = NgxFeatureCommonInfo {
                path_list_info: NgxPathListInfo {
                    path: search_paths.as_ptr(),
                    length: 1,
                },
                internal_data: std::ptr::null_mut(),
                logging_info: NgxLoggingInfo {
                    logging_callback: std::ptr::null(),
                    minimum_logging_level: 0, // OFF (still writes minimal info if needed)
                    disable_other_logging_sinks: false,
                },
            };

            let dev_ptr = device.as_raw();
            let proj_id = CString::new("a0f57b54-1daf-4934-90ae-c4035c19df04").unwrap();
            let eng_ver = CString::new("1.0.0").unwrap();

            let mut init_res = NVSDK_NGX_RESULT_FAIL;
            if let Some(f) = fn_init_proj {
                init_res = f(
                    proj_id.as_ptr(),
                    NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                    eng_ver.as_ptr(),
                    log_dir_w.as_ptr(),
                    dev_ptr,
                    NVSDK_NGX_VERSION_API,
                    &common_info,
                );
            }
            if !ngx_succeeded(init_res) {
                if let Some(f) = fn_init_ext {
                    init_res = f(
                        231313132u64, // Standard NGX sample fallback AppID if ProjectID unavailable
                        log_dir_w.as_ptr(),
                        dev_ptr,
                        NVSDK_NGX_VERSION_API,
                        &common_info,
                    );
                }
            }
            if !ngx_succeeded(init_res) {
                bail!("NVSDK_NGX_D3D11_Init failed: {}", ngx_err_str(init_res));
            }

            // Declared AFTER `lib_guard` so on any subsequent error:
            // 1) `init_guard` destroys allocated params and calls `shutdown_ngx`,
            // 2) `lib_guard` calls `FreeLibrary`.
            let mut init_guard = NgxInitGuard {
                active: true,
                device_ptr: dev_ptr,
                fn_shutdown1,
                fn_shutdown,
                fn_destroy_params,
                cap_params: std::ptr::null_mut(),
                create_params: std::ptr::null_mut(),
                eval_params: std::ptr::null_mut(),
            };

            let mut cap_params: *mut NgxParameter = std::ptr::null_mut();
            let r_cap = fn_get_cap(&mut cap_params);
            if !ngx_succeeded(r_cap) || cap_params.is_null() {
                bail!(
                    "NVSDK_NGX_D3D11_GetCapabilityParameters failed: {}",
                    ngx_err_str(r_cap)
                );
            }
            init_guard.cap_params = cap_params;

            let dlss_avail =
                NgxParameter::get_i(cap_params, "SuperSampling.Available").unwrap_or(0);
            if dlss_avail == 0 {
                let init_code =
                    NgxParameter::get_ui(cap_params, "SuperSampling.FeatureInitResult")
                        .unwrap_or(0);
                bail!(
                    "DLSS SuperSampling not available (SuperSampling.Available=0, FeatureInitResult={}, dll_dir={})",
                    ngx_err_str(init_code),
                    dlss_dll_dir.display()
                );
            }

            let mut create_params: *mut NgxParameter = std::ptr::null_mut();
            let r_create_alloc = fn_alloc_params(&mut create_params);
            if !ngx_succeeded(r_create_alloc) || create_params.is_null() {
                bail!(
                    "NVSDK_NGX_D3D11_AllocateParameters(create) failed: {}",
                    ngx_err_str(r_create_alloc)
                );
            }
            init_guard.create_params = create_params;

            let mut eval_params: *mut NgxParameter = std::ptr::null_mut();
            let r_eval_alloc = fn_alloc_params(&mut eval_params);
            if !ngx_succeeded(r_eval_alloc) || eval_params.is_null() {
                bail!(
                    "NVSDK_NGX_D3D11_AllocateParameters(eval) failed: {}",
                    ngx_err_str(r_eval_alloc)
                );
            }
            init_guard.eval_params = eval_params;

            println!(
                "[DLSS] NGX Core initialized ({}) using feature dir ({})",
                core_path.display(),
                dlss_dll_dir.display()
            );

            init_guard.disarm();
            let owned_lib = lib_guard.into_raw();

            Ok(Self {
                device: device.clone(),
                lib: owned_lib,
                dll_dir: dlss_dll_dir.to_path_buf(),
                fn_shutdown1,
                fn_shutdown,
                fn_destroy_params,
                fn_create_feature,
                fn_eval_feature,
                fn_release_feature,
                cap_params,
                create_params,
                eval_params,
                feature_handle: std::ptr::null_mut(),
                feature_key: None,
                depth_copy_cs: None,
                depth_r32_cache: None,
            })
        }
    }

    #[allow(dead_code)]
    pub fn dll_dir(&self) -> &Path {
        &self.dll_dir
    }

    pub fn query_optimal_render_size(
        &mut self,
        out_w: u32,
        out_h: u32,
        quality: DlssQuality,
    ) -> (u32, u32) {
        if out_w == 0 || out_h == 0 || quality == DlssQuality::Dlaa {
            return (out_w, out_h);
        }
        unsafe {
            if let Some(cb_ptr) =
                NgxParameter::get_void_ptr(self.cap_params, "DLSSOptimalSettingsCallback")
            {
                let cb: PfnOptimalSettingsCb = std::mem::transmute(cb_ptr);
                NgxParameter::set_ui(self.cap_params, "Width", out_w);
                NgxParameter::set_ui(self.cap_params, "Height", out_h);
                NgxParameter::set_i(
                    self.cap_params,
                    "PerfQualityValue",
                    quality.perf_quality_value(),
                );
                NgxParameter::set_i(self.cap_params, "RTXValue", 0);
                let res = cb(self.cap_params);
                if ngx_succeeded(res) {
                    let rw = NgxParameter::get_ui(self.cap_params, "OutWidth").unwrap_or(0);
                    let rh = NgxParameter::get_ui(self.cap_params, "OutHeight").unwrap_or(0);
                    if (1..=out_w).contains(&rw) && (1..=out_h).contains(&rh) {
                        return (rw, rh);
                    }
                }
            }
        }
        fallback_render_size(out_w, out_h, quality)
    }

    /// Ensures a DLSS feature exists, honoring explicit `auto_exposure` overrides (`Some(true)` /
    /// `Some(false)`) and auto-enabling `DLSS_FLAG_AUTO_EXPOSURE` only when `None` with non-unit
    /// `exposure_scale`, and matching the scene depth convention via `depth_inverted`.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_feature_with_exposure(
        &mut self,
        ctx: &ID3D11DeviceContext,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        quality: DlssQuality,
        preset: DlssPreset,
        auto_exposure: Option<bool>,
        exposure_scale: f32,
        depth_inverted: bool,
    ) -> Result<()> {
        let use_auto = effective_auto_exposure(auto_exposure, exposure_scale);
        self.ensure_feature(
            ctx,
            in_w,
            in_h,
            out_w,
            out_h,
            quality,
            preset,
            use_auto,
            depth_inverted,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_feature(
        &mut self,
        ctx: &ID3D11DeviceContext,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        quality: DlssQuality,
        preset: DlssPreset,
        auto_exposure: bool,
        depth_inverted: bool,
    ) -> Result<()> {
        let key = FeatureKey {
            in_w,
            in_h,
            out_w,
            out_h,
            quality,
            preset,
            auto_exposure,
            depth_inverted,
        };
        if self.feature_key == Some(key) && !self.feature_handle.is_null() {
            return Ok(());
        }

        unsafe {
            if !self.feature_handle.is_null() {
                let _ = (self.fn_release_feature)(self.feature_handle);
                self.feature_handle = std::ptr::null_mut();
                self.feature_key = None;
            }

            let flags = build_dlss_create_flags(auto_exposure, depth_inverted);

            // Reset creation parameter block before every CreateFeature so stale preset hints
            // or previous-scene settings never leak across quality/resolution/preset switches.
            let cp = self.create_params;
            NgxParameter::reset(cp);

            // Hint DLSS 4 Transformer preset (e.g. Preset K = 11) before CreateFeature
            NgxParameter::set_ui(cp, quality.preset_hint_key(), preset.ngx_value());
            NgxParameter::set_ui(cp, "Width", in_w);
            NgxParameter::set_ui(cp, "Height", in_h);
            NgxParameter::set_ui(cp, "OutWidth", out_w);
            NgxParameter::set_ui(cp, "OutHeight", out_h);
            NgxParameter::set_i(cp, "PerfQualityValue", quality.perf_quality_value());
            NgxParameter::set_i(cp, "DLSS.Feature.Create.Flags", flags);
            NgxParameter::set_i(cp, "DLSS.Enable.Output.Subrects", 0);

            let mut handle: *mut NgxHandle = std::ptr::null_mut();
            let res = (self.fn_create_feature)(
                ctx.as_raw(),
                NVSDK_NGX_FEATURE_SUPER_SAMPLING,
                cp,
                &mut handle,
            );
            if !ngx_succeeded(res) || handle.is_null() {
                bail!(
                    "NVSDK_NGX_D3D11_CreateFeature(DLSS {:?} {}x{}->{}x{}, preset={:?}) failed: {}",
                    quality,
                    in_w,
                    in_h,
                    out_w,
                    out_h,
                    preset,
                    ngx_err_str(res)
                );
            }
            self.feature_handle = handle;
            self.feature_key = Some(key);

            if let Some(cb_ptr) =
                NgxParameter::get_void_ptr(self.cap_params, "DLSSGetStatsCallback")
            {
                let cb: PfnOptimalSettingsCb = std::mem::transmute(cb_ptr);
                if ngx_succeeded(cb(self.cap_params)) {
                    let vram = NgxParameter::get_ull(self.cap_params, "SizeInBytes").unwrap_or(0);
                    let opt =
                        NgxParameter::get_ui(self.cap_params, "Snippet.OptLevel").unwrap_or(0);
                    println!(
                        "[DLSS] Feature ready: {:?} {}x{}->{}x{} preset={:?} (VRAM={:.1} MB, OptLevel={})",
                        quality,
                        in_w,
                        in_h,
                        out_w,
                        out_h,
                        preset,
                        (vram as f64) / (1024.0 * 1024.0),
                        opt
                    );
                }
            }
            Ok(())
        }
    }

    /// Guards against `DXGI_FORMAT_R32G8X24_TYPELESS` / `D32_FLOAT_S8X24_UINT` stencil-bearing
    /// depth targets that NGX DLSS builds reject with `FAIL_UnsupportedInputFormat` (`0xBAD00008`).
    /// For `R32G8X24_TYPELESS` (created with `BIND_SHADER_RESOURCE`), extracts the 32-bit float
    /// depth plane into a cached `R32_FLOAT` texture via `depth_copy.cso`.
    fn prepare_dlss_depth(
        &mut self,
        ctx: &ID3D11DeviceContext,
        depth_in: &ID3D11Texture2D,
    ) -> Result<ID3D11Texture2D> {
        unsafe {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            depth_in.GetDesc(&mut desc);
            if desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT {
                bail!(
                    "DLSS depth texture has non-typeless D32_FLOAT_S8X24_UINT format (causes NGX 0xBAD00008 and cannot create R32_FLOAT_X8X24_TYPELESS SRV); use R32G8X24_TYPELESS with BIND_SHADER_RESOURCE or R32_TYPELESS"
                );
            }
            if desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS {
                if (desc.BindFlags & (D3D11_BIND_SHADER_RESOURCE.0 as u32)) == 0 {
                    bail!(
                        "DLSS depth texture is R32G8X24_TYPELESS without BIND_SHADER_RESOURCE (cannot extract R32_FLOAT plane to avoid NGX 0xBAD00008)"
                    );
                }
                if self.depth_copy_cs.is_none() {
                    let mut cs = None;
                    self.device.CreateComputeShader(
                        include_bytes!(concat!(env!("OUT_DIR"), "/depth_copy.cso")),
                        None,
                        Some(&mut cs),
                    )?;
                    self.depth_copy_cs = cs;
                }
                let need_alloc = !matches!(
                    self.depth_r32_cache,
                    Some((w, h, _, _)) if w == desc.Width && h == desc.Height
                );
                if need_alloc {
                    self.depth_r32_cache = None;
                    let r32_desc = D3D11_TEXTURE2D_DESC {
                        Width: desc.Width,
                        Height: desc.Height,
                        MipLevels: 1,
                        ArraySize: 1,
                        Format: DXGI_FORMAT_R32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_DEFAULT,
                        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0)
                            as u32,
                        ..Default::default()
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&r32_desc, None, Some(&mut tex))?;
                    let tex = tex.unwrap();
                    let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
                        },
                    };
                    let mut uav = None;
                    self.device
                        .CreateUnorderedAccessView(&tex, Some(&uav_desc), Some(&mut uav))?;
                    self.depth_r32_cache = Some((desc.Width, desc.Height, tex, uav.unwrap()));
                }

                let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                    ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                        },
                    },
                };
                let mut src_srv = None;
                self.device
                    .CreateShaderResourceView(depth_in, Some(&srv_desc), Some(&mut src_srv))
                    .context("CreateShaderResourceView R32_FLOAT_X8X24_TYPELESS for DLSS depth")?;
                let cs = self.depth_copy_cs.as_ref().unwrap();
                let (_, _, ref dst_tex, ref dst_uav) = *self.depth_r32_cache.as_ref().unwrap();

                ctx.OMSetRenderTargets(None, None);
                ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
                ctx.CSSetShader(cs, None);
                ctx.CSSetShaderResources(0, Some(&[src_srv]));
                ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(dst_uav.clone())), None);
                ctx.Dispatch(desc.Width.div_ceil(8), desc.Height.div_ceil(8), 1);
                ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
                ctx.CSSetShaderResources(0, Some(&[None]));
                ctx.CSSetShader(None, None);
                return Ok(dst_tex.clone());
            }
            if !matches!(
                desc.Format,
                DXGI_FORMAT_R32_TYPELESS
                    | DXGI_FORMAT_R32_FLOAT
                    | DXGI_FORMAT_D32_FLOAT
                    | DXGI_FORMAT_R24G8_TYPELESS
                    | DXGI_FORMAT_D24_UNORM_S8_UINT
            ) {
                eprintln!(
                    "[DLSS] WARNING: unexpected Depth format {:?}; NGX may reject with 0xBAD00008",
                    desc.Format
                );
            }
            Ok(depth_in.clone())
        }
    }

    #[allow(dead_code)]
    pub fn evaluate(
        &mut self,
        ctx: &ID3D11DeviceContext,
        color_in: &ID3D11Texture2D,
        depth_in: &ID3D11Texture2D,
        mv_in: &ID3D11Texture2D,
        color_out: &ID3D11Texture2D,
        render_w: u32,
        render_h: u32,
        jitter_x: f32,
        jitter_y: f32,
        reset: bool,
    ) -> Result<()> {
        self.evaluate_with_exposure(
            ctx,
            color_in,
            depth_in,
            mv_in,
            color_out,
            render_w,
            render_h,
            jitter_x,
            jitter_y,
            reset,
            1.0,
            1.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_exposure(
        &mut self,
        ctx: &ID3D11DeviceContext,
        color_in: &ID3D11Texture2D,
        depth_in: &ID3D11Texture2D,
        mv_in: &ID3D11Texture2D,
        color_out: &ID3D11Texture2D,
        render_w: u32,
        render_h: u32,
        jitter_x: f32,
        jitter_y: f32,
        reset: bool,
        pre_exposure: f32,
        exposure_scale: f32,
    ) -> Result<()> {
        if self.feature_handle.is_null() {
            bail!("DLSS feature not created");
        }
        let dlss_depth = self.prepare_dlss_depth(ctx, depth_in)?;
        // No `DLSS.Exposure.Texture` is bound in offline verification; keep `DLSS.Exposure.Scale`
        // at `1.0` so downstream `post.rs` / `tonemap_rows` owns `scene.exposure` without double-scaling.
        let (pre_exp, exp_scale) = effective_eval_exposure(pre_exposure, exposure_scale, false);
        unsafe {
            let r_color: ID3D11Resource = color_in.cast()?;
            let r_depth: ID3D11Resource = dlss_depth.cast()?;
            let r_mv: ID3D11Resource = mv_in.cast()?;
            let r_out: ID3D11Resource = color_out.cast()?;

            let p = self.eval_params;
            NgxParameter::reset(p);
            // Declared AFTER `r_color..r_out` so `Reset()` clears all raw `ID3D11Resource*`
            // entries BEFORE the COM references drop (including on error paths).
            let _reset_guard = ParamResetGuard(p);

            NgxParameter::set_d3d11_res(p, "Color", r_color.as_raw());
            NgxParameter::set_d3d11_res(p, "Output", r_out.as_raw());
            NgxParameter::set_d3d11_res(p, "Depth", r_depth.as_raw());
            NgxParameter::set_d3d11_res(p, "MotionVectors", r_mv.as_raw());
            NgxParameter::set_f(p, "Jitter.Offset.X", jitter_x);
            NgxParameter::set_f(p, "Jitter.Offset.Y", jitter_y);
            NgxParameter::set_f(p, "Sharpness", 0.0);
            NgxParameter::set_i(p, "Reset", if reset { 1 } else { 0 });
            NgxParameter::set_f(p, "MV.Scale.X", 1.0);
            NgxParameter::set_f(p, "MV.Scale.Y", 1.0);
            NgxParameter::set_ui(p, "DLSS.Input.Color.Subrect.Base.X", 0);
            NgxParameter::set_ui(p, "DLSS.Input.Color.Subrect.Base.Y", 0);
            NgxParameter::set_ui(p, "DLSS.Input.Depth.Subrect.Base.X", 0);
            NgxParameter::set_ui(p, "DLSS.Input.Depth.Subrect.Base.Y", 0);
            NgxParameter::set_ui(p, "DLSS.Input.MV.Subrect.Base.X", 0);
            NgxParameter::set_ui(p, "DLSS.Input.MV.Subrect.Base.Y", 0);
            NgxParameter::set_ui(p, "DLSS.Output.Subrect.Base.X", 0);
            NgxParameter::set_ui(p, "DLSS.Output.Subrect.Base.Y", 0);
            NgxParameter::set_ui(p, "DLSS.Render.Subrect.Dimensions.Width", render_w);
            NgxParameter::set_ui(p, "DLSS.Render.Subrect.Dimensions.Height", render_h);
            NgxParameter::set_f(p, "DLSS.Pre.Exposure", pre_exp);
            NgxParameter::set_f(p, "DLSS.Exposure.Scale", exp_scale);
            NgxParameter::set_f(p, "FrameTimeDeltaInMsec", 16.6667);

            let res = (self.fn_eval_feature)(
                ctx.as_raw(),
                self.feature_handle,
                p,
                std::ptr::null(),
            );
            // Always sanitize D3D11 immediate-context state clobbered by NGX EvaluateFeature
            // before returning to downstream render passes or compute resolve.
            reset_d3d11_state_after_evaluate(ctx);
            if !ngx_succeeded(res) {
                let mut cd = D3D11_TEXTURE2D_DESC::default();
                let mut dd = D3D11_TEXTURE2D_DESC::default();
                let mut md = D3D11_TEXTURE2D_DESC::default();
                let mut od = D3D11_TEXTURE2D_DESC::default();
                color_in.GetDesc(&mut cd);
                dlss_depth.GetDesc(&mut dd);
                mv_in.GetDesc(&mut md);
                color_out.GetDesc(&mut od);
                bail!(
                    "NVSDK_NGX_D3D11_EvaluateFeature failed: {} (Color={:?}, Depth={:?}, MV={:?}, Output={:?})",
                    ngx_err_str(res),
                    cd.Format,
                    dd.Format,
                    md.Format,
                    od.Format
                );
            }
            Ok(())
        }
    }
}

impl Drop for NgxDlssContext {
    fn drop(&mut self) {
        unsafe {
            if !self.feature_handle.is_null() {
                let _ = (self.fn_release_feature)(self.feature_handle);
                self.feature_handle = std::ptr::null_mut();
            }
            if !self.eval_params.is_null() {
                NgxParameter::reset(self.eval_params);
                let _ = (self.fn_destroy_params)(self.eval_params);
                self.eval_params = std::ptr::null_mut();
            }
            if !self.create_params.is_null() {
                let _ = (self.fn_destroy_params)(self.create_params);
                self.create_params = std::ptr::null_mut();
            }
            if !self.cap_params.is_null() {
                let _ = (self.fn_destroy_params)(self.cap_params);
                self.cap_params = std::ptr::null_mut();
            }
            shutdown_ngx(self.fn_shutdown1, self.fn_shutdown, self.device.as_raw());
            if !self.lib.is_invalid() {
                let _ = FreeLibrary(self.lib);
                self.lib = HMODULE::default();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlss_preset_parse_strict() {
        assert_eq!(DlssPreset::parse_strict("K").unwrap(), DlssPreset::K);
        assert_eq!(DlssPreset::parse_strict(" k ").unwrap(), DlssPreset::K);
        assert_eq!(DlssPreset::parse_strict("j").unwrap(), DlssPreset::J);
        assert_eq!(DlssPreset::parse_strict("L").unwrap(), DlssPreset::L);
        assert_eq!(DlssPreset::parse_strict("m").unwrap(), DlssPreset::M);
        assert_eq!(
            DlssPreset::parse_strict("default").unwrap(),
            DlssPreset::Default
        );
        assert_eq!(
            DlssPreset::parse_strict("DEFAULT").unwrap(),
            DlssPreset::Default
        );
        assert!(DlssPreset::parse_strict("").is_err());
        assert!(DlssPreset::parse_strict("A").is_err());
        assert!(DlssPreset::parse_strict("preset_k").is_err());
        assert!(DlssPreset::parse_strict("bogus").is_err());
    }

    #[test]
    fn test_fallback_render_size_bounds() {
        assert_eq!(fallback_render_size(48, 48, DlssQuality::Performance), (24, 24));
        assert_eq!(
            fallback_render_size(128, 128, DlssQuality::UltraPerformance),
            (43, 43)
        );
        assert_eq!(
            fallback_render_size(1, 1, DlssQuality::UltraPerformance),
            (1, 1)
        );
        assert_eq!(fallback_render_size(0, 0, DlssQuality::Quality), (0, 0));
        assert_eq!(
            fallback_render_size(1024, 1024, DlssQuality::Quality),
            (683, 683)
        );
    }

    #[test]
    fn test_effective_auto_exposure() {
        // Unspecified (None) auto-enables only for positive finite non-unit exposure scales.
        assert!(!effective_auto_exposure(None, 1.0));
        assert!(effective_auto_exposure(None, 1.5));
        assert!(effective_auto_exposure(None, 0.5));
        assert!(!effective_auto_exposure(None, f32::NAN));
        assert!(!effective_auto_exposure(None, 0.0));

        // Explicit Some(false) / Some(true) is NEVER overridden by exposure_scale (H-04/M14).
        assert!(!effective_auto_exposure(Some(false), 1.0));
        assert!(!effective_auto_exposure(Some(false), 1.5));
        assert!(!effective_auto_exposure(Some(false), 0.5));
        assert!(effective_auto_exposure(Some(true), 1.0));
        assert!(effective_auto_exposure(Some(true), 1.5));

        // Without an exposure texture, DLSS.Exposure.Scale stays 1.0 so post.rs does not double-expose.
        assert_eq!(effective_eval_exposure(1.0, 2.0, false), (1.0, 1.0));
        assert_eq!(effective_eval_exposure(1.5, 2.0, true), (1.5, 2.0));
        assert_eq!(effective_eval_exposure(f32::NAN, -1.0, true), (1.0, 1.0));
    }

    #[test]
    fn test_dlss_create_flags_depth_inverted_and_auto_exposure() {
        let rev = build_dlss_create_flags(false, true);
        assert_ne!(rev & DLSS_FLAG_IS_HDR, 0);
        assert_ne!(rev & DLSS_FLAG_MV_LOW_RES, 0);
        assert_ne!(rev & DLSS_FLAG_DEPTH_INVERTED, 0);
        assert_eq!(rev & DLSS_FLAG_AUTO_EXPOSURE, 0);

        let fwd = build_dlss_create_flags(false, false);
        assert_ne!(fwd & DLSS_FLAG_IS_HDR, 0);
        assert_ne!(fwd & DLSS_FLAG_MV_LOW_RES, 0);
        assert_eq!(
            fwd & DLSS_FLAG_DEPTH_INVERTED,
            0,
            "Forward-Z must not set DLSS_FLAG_DEPTH_INVERTED"
        );
        assert_eq!(fwd & DLSS_FLAG_AUTO_EXPOSURE, 0);

        let fwd_auto = build_dlss_create_flags(true, false);
        assert_eq!(fwd_auto & DLSS_FLAG_DEPTH_INVERTED, 0);
        assert_ne!(fwd_auto & DLSS_FLAG_AUTO_EXPOSURE, 0);

        let rev_auto = build_dlss_create_flags(true, true);
        assert_ne!(rev_auto & DLSS_FLAG_DEPTH_INVERTED, 0);
        assert_ne!(rev_auto & DLSS_FLAG_AUTO_EXPOSURE, 0);
    }

    #[test]
    fn test_wide_helpers_and_system32() {
        let env_w = to_wide_null(r"%SystemRoot%\System32");
        let expanded = expand_env_wide(&env_w).expect("expand %SystemRoot%\\System32");
        let expanded_path = PathBuf::from(OsString::from_wide(&expanded));
        assert!(expanded_path.is_dir());

        let sys32 = system32_dir().expect("system32_dir");
        assert!(sys32.is_dir());

        let quoted: Vec<u16> = r#"  "C:\Test Path"  "#.encode_utf16().collect();
        let unquoted = strip_surrounding_quotes_wide(&quoted);
        assert_eq!(OsString::from_wide(unquoted), OsString::from(r"C:\Test Path"));

        let w = path_to_wide_null(Path::new(r"C:\Test"));
        assert_eq!(w.last(), Some(&0));
        assert_eq!(
            OsString::from_wide(&w[..w.len() - 1]),
            OsString::from(r"C:\Test")
        );
    }
}
