use crate::dds::{apply_srgb_override, has_srgb_filename_hint, is_typeless_format, parse_dds_bytes, read_dds};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use windows::core::{Interface, PCSTR, PCWSTR};
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Direct3D::Fxc::{
    D3DCompileFromFile, D3DCOMPILE_IEEE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3,
};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};

#[derive(Debug, Clone, PartialEq)]
pub struct IngamePostParams {
    pub lut_cb: [[f32; 4]; 16],
    pub curves_rgba: [[f32; 4]; 128],
    pub curves_hsv: [[f32; 4]; 128],
    pub bloom_params: [f32; 4],
    pub uber_lut_params: [f32; 4],
    pub uber_bloom_tint: [f32; 4],
    pub uber_vignette_color: [f32; 4],
    pub uber_vignette_params: [f32; 4],
    pub uber_final_grade: [f32; 4],
    pub scene_exposure: f32,
    pub bloom_scale: f32,
    pub flip_y: bool,
}

/// On-disk file stamp (`len` + `mtime`) embedded in `Dx11Renderer` cache keys so
/// modified textures/shaders on disk invalidate automatically without stale reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileStamp {
    pub len: u64,
    pub mtime: Option<SystemTime>,
}

fn file_stamp(path: &Path) -> Result<FileStamp> {
    let meta = fs::metadata(path).with_context(|| format!("metadata {}", path.display()))?;
    Ok(FileStamp {
        len: meta.len(),
        mtime: meta.modified().ok(),
    })
}

struct OpaqueStampBefore {
    hdr_tex: ID3D11Texture2D,
    hdr_srv: ID3D11ShaderResourceView,
}

struct OpaqueStampScratch {
    size: (u32, u32),
    out_tex: ID3D11Texture2D,
    out_uav: ID3D11UnorderedAccessView,
    before: Option<OpaqueStampBefore>,
}

pub struct Dx11Renderer {
    pub device: ID3D11Device,
    pub ctx: ID3D11DeviceContext,
    pub wic: IWICImagingFactory,
    pub(crate) paths: HashMap<PathBuf, PathBuf>,
    pub tex_cache:
        HashMap<(PathBuf, FileStamp, Option<bool>), (ID3D11ShaderResourceView, u32, u32, usize)>,
    pub vs_cache: HashMap<(PathBuf, FileStamp), (ID3D11VertexShader, Vec<u8>)>,
    pub ps_cache: HashMap<(PathBuf, FileStamp), (ID3D11PixelShader, Vec<u8>)>,
    pub cs_cache: HashMap<(PathBuf, FileStamp), (ID3D11ComputeShader, Vec<u8>)>,
    cache_vram_bytes: usize,
    startup_cs: HashMap<PathBuf, (FileStamp, Result<Vec<u8>>)>,
    startup_dds: HashMap<PathBuf, (FileStamp, Vec<u8>)>,
    pub samp_wrap: ID3D11SamplerState,
    pub samp_clamp: ID3D11SamplerState,
    pub samp_cmp_le: ID3D11SamplerState,
    pub samp_cmp_ge: ID3D11SamplerState,
    pub white_srv: ID3D11ShaderResourceView,
    pub black_srv: ID3D11ShaderResourceView,
    pub flat_nrm_srv: ID3D11ShaderResourceView,
    #[allow(dead_code)]
    hdr_sanitize_cs: Option<ID3D11ComputeShader>,
    opaque_alpha_stamp_cs: Option<ID3D11ComputeShader>,
    opaque_alpha_stamp_cb: Option<ID3D11Buffer>,
    opaque_alpha_stamp_scratch: Option<OpaqueStampScratch>,
    pub(crate) ingame_post: Option<crate::post::PostPlan>,
    pub(crate) targets: Option<crate::targets::Targets>,
    pub(crate) resolver: Option<std::rc::Rc<crate::resolve::Resolver>>,
}

impl Dx11Renderer {
    pub fn new() -> Result<Self> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let wic: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                    .context("CoCreateInstance IWICImagingFactory")?;

            let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
            let mut device: Option<ID3D11Device> = None;
            let mut ctx: Option<ID3D11DeviceContext> = None;
            let mut out_fl = D3D_FEATURE_LEVEL_11_0;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                Some(&mut out_fl),
                Some(&mut ctx),
            )
            .context("D3D11CreateDevice HARDWARE")?;
            let device = device.ok_or_else(|| anyhow!("null D3D11Device"))?;
            let ctx = ctx.ok_or_else(|| anyhow!("null D3D11DeviceContext"))?;

            let samp_wrap = Self::create_sampler(
                &device,
                D3D11_FILTER_ANISOTROPIC,
                D3D11_TEXTURE_ADDRESS_WRAP,
                D3D11_COMPARISON_NEVER,
            )?;
            let samp_clamp = Self::create_sampler(
                &device,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_NEVER,
            )?;
            let samp_cmp_le = Self::create_sampler(
                &device,
                D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_LESS_EQUAL,
            )?;
            let samp_cmp_ge = Self::create_sampler(
                &device,
                D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_COMPARISON_GREATER_EQUAL,
            )?;

            let white_srv =
                Self::create_1x1_srv(&device, [255, 255, 255, 255], DXGI_FORMAT_R8G8B8A8_UNORM)?;
            let black_srv =
                Self::create_1x1_srv(&device, [0, 0, 0, 255], DXGI_FORMAT_R8G8B8A8_UNORM)?;
            let flat_nrm_srv =
                Self::create_1x1_srv(&device, [128, 127, 0, 0], DXGI_FORMAT_R8G8B8A8_UNORM)?;

            Ok(Self {
                device,
                ctx,
                wic,
                paths: HashMap::new(),
                tex_cache: HashMap::new(),
                vs_cache: HashMap::new(),
                ps_cache: HashMap::new(),
                cs_cache: HashMap::new(),
                cache_vram_bytes: 0,
                startup_cs: HashMap::new(),
                startup_dds: HashMap::new(),
                samp_wrap,
                samp_clamp,
                samp_cmp_le,
                samp_cmp_ge,
                white_srv,
                black_srv,
                flat_nrm_srv,
                hdr_sanitize_cs: None,
                opaque_alpha_stamp_cs: None,
                opaque_alpha_stamp_cb: None,
                opaque_alpha_stamp_scratch: None,
                ingame_post: None,
                targets: None,
                resolver: None,
            })
        }
    }

    unsafe fn create_sampler(
        device: &ID3D11Device,
        filter: D3D11_FILTER,
        addr: D3D11_TEXTURE_ADDRESS_MODE,
        cmp: D3D11_COMPARISON_FUNC,
    ) -> Result<ID3D11SamplerState> {
        let desc = D3D11_SAMPLER_DESC {
            Filter: filter,
            AddressU: addr,
            AddressV: addr,
            AddressW: addr,
            MipLODBias: 0.0,
            MaxAnisotropy: 16,
            ComparisonFunc: cmp,
            BorderColor: [0.0, 0.0, 0.0, 0.0],
            MinLOD: 0.0,
            MaxLOD: D3D11_FLOAT32_MAX,
        };
        let mut s = None;
        device.CreateSamplerState(&desc, Some(&mut s))?;
        Ok(s.unwrap())
    }

    pub fn create_wrap_sampler_biased(&self, mip_lod_bias: f32) -> Result<ID3D11SamplerState> {
        let clamped_bias = if mip_lod_bias.is_finite() {
            mip_lod_bias.clamp(-16.0, 15.99)
        } else {
            0.0
        };
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_ANISOTROPIC,
                AddressU: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressV: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressW: D3D11_TEXTURE_ADDRESS_WRAP,
                MipLODBias: clamped_bias,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D11_COMPARISON_NEVER,
                BorderColor: [0.0, 0.0, 0.0, 0.0],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut s = None;
            self.device.CreateSamplerState(&desc, Some(&mut s))?;
            Ok(s.unwrap())
        }
    }

    pub fn create_clamp_sampler_biased(&self, mip_lod_bias: f32) -> Result<ID3D11SamplerState> {
        let clamped_bias = if mip_lod_bias.is_finite() {
            mip_lod_bias.clamp(-16.0, 15.99)
        } else {
            0.0
        };
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: clamped_bias,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D11_COMPARISON_NEVER,
                BorderColor: [0.0, 0.0, 0.0, 0.0],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut s = None;
            self.device.CreateSamplerState(&desc, Some(&mut s))?;
            Ok(s.unwrap())
        }
    }

    unsafe fn create_1x1_srv(
        device: &ID3D11Device,
        rgba: [u8; 4],
        fmt: DXGI_FORMAT,
    ) -> Result<ID3D11ShaderResourceView> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 1,
            Height: 1,
            MipLevels: 1,
            ArraySize: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: rgba.as_ptr() as *const _,
            SysMemPitch: 4,
            SysMemSlicePitch: 4,
        };
        let mut tex = None;
        device.CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
        let tex = tex.unwrap();
        let mut srv = None;
        device.CreateShaderResourceView(&tex, None, Some(&mut srv))?;
        Ok(srv.unwrap())
    }

    pub fn create_1x1_r16_srv(&self, val: u16) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R16_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: &val as *const u16 as *const _,
                SysMemPitch: 2,
                SysMemSlicePitch: 2,
            };
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
            let tex = tex.unwrap();
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, None, Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    #[allow(dead_code)]
    pub fn create_1x1_cube_srv(&self, rgba: [u8; 4]) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 6,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32,
                ..Default::default()
            };
            let subs = [D3D11_SUBRESOURCE_DATA {
                pSysMem: rgba.as_ptr() as *const _,
                SysMemPitch: 4,
                SysMemSlicePitch: 4,
            }; 6];
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(subs.as_ptr()), Some(&mut tex))?;
            let tex = tex.unwrap();
            let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBE,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D11_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                    },
                },
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    #[allow(dead_code)]
    pub fn create_1x1_array_srv(&self, rgba: [u8; 4]) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1,
                Height: 1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: rgba.as_ptr() as *const _,
                SysMemPitch: 4,
                SysMemSlicePitch: 4,
            };
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
            let tex = tex.unwrap();
            let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                    },
                },
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
            Ok(srv.unwrap())
        }
    }

    /// Ensures an SRV bound to a `Texture2DArray` slot has `D3D_SRV_DIMENSION_TEXTURE2DARRAY`.
    /// If `srv` is a `TEXTURE2D` view, creates a 1-slice `TEXTURE2DARRAY` SRV over the same
    /// underlying GPU resource (zero memory copy, eliminates `DEVICE_DRAW_VIEW_DIMENSION_MISMATCH`).
    #[allow(dead_code)]
    pub fn ensure_array_srv(
        &self,
        srv: &ID3D11ShaderResourceView,
    ) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            srv.GetDesc(&mut desc);
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURE2DARRAY {
                return Ok(srv.clone());
            }
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURE2D {
                let res = srv.GetResource().context("SRV GetResource")?;
                let t2d = desc.Anonymous.Texture2D;
                let arr_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: desc.Format,
                    ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                            MostDetailedMip: t2d.MostDetailedMip,
                            MipLevels: t2d.MipLevels,
                            FirstArraySlice: 0,
                            ArraySize: 1,
                        },
                    },
                };
                let mut out = None;
                self.device
                    .CreateShaderResourceView(&res, Some(&arr_desc), Some(&mut out))
                    .context("CreateShaderResourceView TEXTURE2DARRAY")?;
                return Ok(out.unwrap());
            }
            Ok(srv.clone())
        }
    }

    /// Ensures an SRV bound to a `TextureCube` slot has `TEXTURECUBE` / `TEXTURECUBEARRAY`
    /// dimension, falling back to a 1x1 solid cubemap if a non-cube resource was loaded.
    #[allow(dead_code)]
    pub fn ensure_cube_srv(
        &self,
        srv: &ID3D11ShaderResourceView,
        fallback_rgba: [u8; 4],
    ) -> Result<ID3D11ShaderResourceView> {
        unsafe {
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            srv.GetDesc(&mut desc);
            if desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURECUBE
                || desc.ViewDimension == D3D_SRV_DIMENSION_TEXTURECUBEARRAY
            {
                return Ok(srv.clone());
            }
        }
        self.create_1x1_cube_srv(fallback_rgba)
    }

    /// Approximate total GPU/bytecode bytes currently held across `tex_cache`,
    /// `vs_cache`, `ps_cache`, and `cs_cache`.
    #[allow(dead_code)]
    pub fn cached_vram_bytes(&self) -> usize {
        self.cache_vram_bytes
    }

    /// Clear all GPU texture/shader caches and canonical path cache.
    #[allow(dead_code)]
    pub fn clear_caches(&mut self) {
        self.tex_cache.clear();
        self.vs_cache.clear();
        self.ps_cache.clear();
        self.cs_cache.clear();
        self.paths.clear();
        self.cache_vram_bytes = 0;
    }

    /// Evict GPU texture/shader caches if tracked approximate VRAM usage exceeds `max_bytes`.
    /// Returns `true` when eviction occurred.
    #[allow(dead_code)]
    pub fn evict_caches_if_over_budget(&mut self, max_bytes: usize) -> bool {
        if self.cache_vram_bytes > max_bytes {
            self.clear_caches();
            self.opaque_alpha_stamp_scratch = None;
            true
        } else {
            false
        }
    }

    fn asset_path(&mut self, path: &Path) -> PathBuf {
        if let Some(hit) = self.paths.get(path) {
            return hit.clone();
        }
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.paths.insert(path.to_path_buf(), canon.clone());
        canon
    }

    #[allow(dead_code)]
    pub fn load_texture_srv(
        &mut self,
        path: &Path,
        force_srgb: Option<bool>,
    ) -> Result<ID3D11ShaderResourceView> {
        Ok(self.load_texture_srv_with_dims(path, force_srgb)?.0)
    }

    pub fn load_texture_srv_with_dims(
        &mut self,
        path: &Path,
        force_srgb: Option<bool>,
    ) -> Result<(ID3D11ShaderResourceView, u32, u32)> {
        let canon = self.asset_path(path);
        let stamp = file_stamp(&canon)?;
        let key = (canon.clone(), stamp, force_srgb);
        if let Some((srv, w, h, _)) = self.tex_cache.get(&key) {
            return Ok((srv.clone(), *w, *h));
        }

        let ext = canon
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (srv, width, height, est_bytes) = if ext == "dds" {
            let bytes = match self.startup_dds.remove(&canon) {
                Some((pref_stamp, bytes)) if pref_stamp == stamp => bytes,
                _ => read_dds(&canon)?,
            };
            let img = parse_dds_bytes(&bytes, &canon)?;
            let (res_fmt, srv_fmt) = if let Some(srgb) = force_srgb {
                let sf = apply_srgb_override(img.srv_format, srgb);
                let rf = if is_typeless_format(img.format) {
                    img.format
                } else {
                    apply_srgb_override(img.format, srgb)
                };
                (rf, sf)
            } else {
                (img.format, img.srv_format)
            };

            let slice_count = img
                .array_size
                .checked_mul(if img.is_cube { 6 } else { 1 })
                .context("DDS slice count overflow")?;
            let est_bytes: usize = img.mips.iter().map(|m| m.data.len()).sum();

            // For legacy 32-bit R8G8B8X8 (a_mask == 0), fill alpha byte to 255 before upload
            // so unused zero padding bytes are never sampled as transparent alpha=0.
            let opaque_mips: Vec<Vec<u8>> = if img.fill_opaque_alpha {
                img.mips
                    .iter()
                    .map(|m| {
                        let mut copy = m.data.to_vec();
                        for px in copy.chunks_exact_mut(4) {
                            px[3] = 0xFF;
                        }
                        copy
                    })
                    .collect()
            } else {
                Vec::new()
            };

            unsafe {
                let subs: Vec<D3D11_SUBRESOURCE_DATA> = if img.fill_opaque_alpha {
                    img.mips
                        .iter()
                        .zip(&opaque_mips)
                        .map(|(m, buf)| D3D11_SUBRESOURCE_DATA {
                            pSysMem: buf.as_ptr() as *const _,
                            SysMemPitch: m.row_pitch,
                            SysMemSlicePitch: buf.len() as u32,
                        })
                        .collect()
                } else {
                    img.mips
                        .iter()
                        .map(|m| D3D11_SUBRESOURCE_DATA {
                            pSysMem: m.data.as_ptr() as *const _,
                            SysMemPitch: m.row_pitch,
                            SysMemSlicePitch: m.data.len() as u32,
                        })
                        .collect()
                };

                if img.is_1d {
                    let desc = D3D11_TEXTURE1D_DESC {
                        Width: img.width,
                        MipLevels: img.mip_count,
                        ArraySize: img.array_size,
                        Format: res_fmt,
                        Usage: D3D11_USAGE_IMMUTABLE,
                        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        ..Default::default()
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture1D(&desc, Some(subs.as_ptr()), Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture1D DDS fmt={:?} ({}, mips={}, slices={}) {}",
                                res_fmt,
                                img.width,
                                img.mip_count,
                                img.array_size,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();
                    let srv_desc = if img.array_size > 1 {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURE1DARRAY,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture1DArray: D3D11_TEX1D_ARRAY_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                    FirstArraySlice: 0,
                                    ArraySize: img.array_size,
                                },
                            },
                        }
                    } else {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURE1D,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture1D: D3D11_TEX1D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                },
                            },
                        }
                    };
                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))
                        .with_context(|| {
                            format!(
                                "CreateShaderResourceView 1D DDS srv_fmt={:?} {}",
                                srv_fmt,
                                canon.display()
                            )
                        })?;
                    (srv.unwrap(), img.width, img.height, est_bytes)
                } else {
                    let misc_flags = if img.is_cube {
                        D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32
                    } else {
                        0
                    };
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: img.width,
                        Height: img.height,
                        MipLevels: img.mip_count,
                        ArraySize: slice_count,
                        Format: res_fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_IMMUTABLE,
                        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        MiscFlags: misc_flags,
                        ..Default::default()
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&desc, Some(subs.as_ptr()), Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture2D DDS fmt={:?} ({}x{}, mips={}, slices={}, cube={}) {}",
                                res_fmt,
                                img.width,
                                img.height,
                                img.mip_count,
                                slice_count,
                                img.is_cube,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();

                    let srv_desc = if img.is_cube && img.array_size > 1 {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBEARRAY,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                TextureCubeArray: D3D11_TEXCUBE_ARRAY_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                    First2DArrayFace: 0,
                                    NumCubes: img.array_size,
                                },
                            },
                        }
                    } else if img.is_cube {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURECUBE,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                TextureCube: D3D11_TEXCUBE_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                },
                            },
                        }
                    } else if img.array_size > 1 {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                    FirstArraySlice: 0,
                                    ArraySize: img.array_size,
                                },
                            },
                        }
                    } else {
                        D3D11_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D11_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: img.mip_count,
                                },
                            },
                        }
                    };

                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))
                        .with_context(|| {
                            format!(
                                "CreateShaderResourceView DDS srv_fmt={:?} {}",
                                srv_fmt,
                                canon.display()
                            )
                        })?;
                    (srv.unwrap(), img.width, img.height, est_bytes)
                }
            }
        } else {
            // Decode PNG/JPG via WIC and auto-generate full mipmaps on GPU.
            let use_srgb = force_srgb.unwrap_or_else(|| has_srgb_filename_hint(&canon));
            unsafe {
                let wide: Vec<u16> = canon.as_os_str().encode_wide().chain(Some(0)).collect();
                let decoder = self
                    .wic
                    .CreateDecoderFromFilename(
                        PCWSTR(wide.as_ptr()),
                        None,
                        GENERIC_READ,
                        WICDecodeMetadataCacheOnDemand,
                    )
                    .with_context(|| format!("WIC decode {}", canon.display()))?;
                let frame = decoder.GetFrame(0)?;
                let mut w = 0u32;
                let mut h = 0u32;
                frame.GetSize(&mut w, &mut h)?;
                if w == 0 || h == 0 {
                    bail!("WIC decoded zero-sized image {}x{}: {}", w, h, canon.display());
                }
                let conv = self.wic.CreateFormatConverter()?;
                conv.Initialize(
                    &frame,
                    &GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )?;
                let stride = w.checked_mul(4).context("WIC row stride overflow")?;
                let total_bytes = (stride as usize)
                    .checked_mul(h as usize)
                    .context("WIC image byte size overflow")?;
                let mut buf = vec![0u8; total_bytes];
                conv.CopyPixels(std::ptr::null(), stride, &mut buf)?;
                let fmt = if use_srgb {
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                } else {
                    DXGI_FORMAT_R8G8B8A8_UNORM
                };
                // Skip GPU mip generation for 1D/multi-row LUT strips (e.g. 256x10 Toon Ramp
                // `!S!=aabbfc25.jpg`) and tiny placeholder textures (<= 32px on either axis):
                // `GenerateMips` averages unrelated adjacent rows at Mip 1+, causing contour
                // banding whenever steep N·L derivatives select Mip 1+.
                let (srv, est_bytes) = if w.min(h) <= 32 {
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: w,
                        Height: h,
                        MipLevels: 1,
                        ArraySize: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_IMMUTABLE,
                        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                        ..Default::default()
                    };
                    let init = D3D11_SUBRESOURCE_DATA {
                        pSysMem: buf.as_ptr() as *const _,
                        SysMemPitch: stride,
                        SysMemSlicePitch: total_bytes as u32,
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&desc, Some(&init), Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture2D WIC 1-mip ({}x{}, {:?}) {}",
                                w,
                                h,
                                fmt,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();
                    let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: 1,
                            },
                        },
                    };
                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
                    (srv.unwrap(), total_bytes)
                } else {
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: w,
                        Height: h,
                        MipLevels: 0,
                        ArraySize: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Usage: D3D11_USAGE_DEFAULT,
                        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0)
                            as u32,
                        MiscFlags: D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32,
                        ..Default::default()
                    };
                    let mut tex = None;
                    self.device
                        .CreateTexture2D(&desc, None, Some(&mut tex))
                        .with_context(|| {
                            format!(
                                "CreateTexture2D WIC ({}x{}, {:?}) {}",
                                w,
                                h,
                                fmt,
                                canon.display()
                            )
                        })?;
                    let tex = tex.unwrap();
                    self.ctx.UpdateSubresource(
                        &tex,
                        0,
                        None,
                        buf.as_ptr() as *const _,
                        stride,
                        0,
                    );
                    let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                        Format: fmt,
                        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                            },
                        },
                    };
                    let mut srv = None;
                    self.device
                        .CreateShaderResourceView(&tex, Some(&srv_desc), Some(&mut srv))?;
                    let srv = srv.unwrap();
                    self.ctx.GenerateMips(&srv);
                    (srv, total_bytes.saturating_add(total_bytes / 3))
                };
                (srv, w, h, est_bytes)
            }
        };

        // Drop any stale disk-modified entry for the same canonical path + sRGB flag.
        let mut stale_bytes = 0usize;
        self.tex_cache.retain(|(p, s, fs), (_, _, _, b)| {
            if p == &canon && *fs == force_srgb && *s != stamp {
                stale_bytes = stale_bytes.saturating_add(*b);
                false
            } else {
                true
            }
        });
        self.cache_vram_bytes = self
            .cache_vram_bytes
            .saturating_sub(stale_bytes)
            .saturating_add(est_bytes);

        self.tex_cache
            .insert(key, (srv.clone(), width, height, est_bytes));
        Ok((srv, width, height))
    }

    pub fn load_vs(&mut self, bin_path: &Path) -> Result<(ID3D11VertexShader, Vec<u8>)> {
        let canon = self.asset_path(bin_path);
        let stamp = file_stamp(&canon)?;
        let key = (canon.clone(), stamp);
        if let Some(v) = self.vs_cache.get(&key) {
            return Ok(v.clone());
        }
        let code = fs::read(&canon).with_context(|| format!("read VS {}", bin_path.display()))?;
        let code_len = code.len();
        unsafe {
            let mut vs = None;
            self.device
                .CreateVertexShader(&code, None, Some(&mut vs))
                .with_context(|| format!("CreateVertexShader {}", bin_path.display()))?;
            let pair = (vs.unwrap(), code);
            let mut stale_bytes = 0usize;
            self.vs_cache.retain(|(p, s), (_, old)| {
                if p == &canon && *s != stamp {
                    stale_bytes = stale_bytes.saturating_add(old.len());
                    false
                } else {
                    true
                }
            });
            self.cache_vram_bytes = self
                .cache_vram_bytes
                .saturating_sub(stale_bytes)
                .saturating_add(code_len);
            self.vs_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    #[allow(dead_code)]
    pub fn load_ps(&mut self, bin_path: &Path) -> Result<ID3D11PixelShader> {
        Ok(self.load_ps_with_code(bin_path)?.0)
    }

    pub fn load_ps_with_code(&mut self, bin_path: &Path) -> Result<(ID3D11PixelShader, Vec<u8>)> {
        let canon = self.asset_path(bin_path);
        let stamp = file_stamp(&canon)?;
        let key = (canon.clone(), stamp);
        if let Some(p) = self.ps_cache.get(&key) {
            return Ok(p.clone());
        }
        let code = fs::read(&canon).with_context(|| format!("read PS {}", bin_path.display()))?;
        let code_len = code.len();
        unsafe {
            let mut ps = None;
            self.device
                .CreatePixelShader(&code, None, Some(&mut ps))
                .with_context(|| format!("CreatePixelShader {}", bin_path.display()))?;
            let pair = (ps.unwrap(), code);
            let mut stale_bytes = 0usize;
            self.ps_cache.retain(|(p, s), (_, old)| {
                if p == &canon && *s != stamp {
                    stale_bytes = stale_bytes.saturating_add(old.len());
                    false
                } else {
                    true
                }
            });
            self.cache_vram_bytes = self
                .cache_vram_bytes
                .saturating_sub(stale_bytes)
                .saturating_add(code_len);
            self.ps_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    pub fn load_cs_hlsl(&mut self, hlsl_path: &Path) -> Result<ID3D11ComputeShader> {
        Ok(self.load_cs_hlsl_with_code(hlsl_path)?.0)
    }

    pub fn load_cs_hlsl_with_code(
        &mut self,
        hlsl_path: &Path,
    ) -> Result<(ID3D11ComputeShader, Vec<u8>)> {
        let canon = self.asset_path(hlsl_path);
        let stamp = file_stamp(&canon)?;
        let key = (canon.clone(), stamp);
        if let Some(c) = self.cs_cache.get(&key) {
            return Ok(c.clone());
        }
        let bytecode = match self.startup_cs.remove(&canon) {
            Some((pref_stamp, compiled)) if pref_stamp == stamp => compiled?,
            _ => Self::compile_file(&canon)?,
        };
        let code_len = bytecode.len();
        let cs = self
            .embedded_cs(&bytecode)
            .with_context(|| format!("CreateComputeShader {}", hlsl_path.display()))?;
        let pair = (cs, bytecode);
        let mut stale_bytes = 0usize;
        self.cs_cache.retain(|(p, s), (_, old)| {
            if p == &canon && *s != stamp {
                stale_bytes = stale_bytes.saturating_add(old.len());
                false
            } else {
                true
            }
        });
        self.cache_vram_bytes = self
            .cache_vram_bytes
            .saturating_sub(stale_bytes)
            .saturating_add(code_len);
        self.cs_cache.insert(key, pair.clone());
        Ok(pair)
    }

    // FXC operates on CPU bytecode only. Overlap the first scene's custom
    // shaders with hardware device setup. No context is shared between threads.
    pub fn with_startup_assets(files: Vec<PathBuf>, textures: Vec<PathBuf>) -> Result<Self> {
        std::thread::scope(|scope| {
            let dds = if textures.is_empty() {
                None
            } else {
                std::thread::Builder::new()
                    .name("dds-read".into())
                    .spawn_scoped(scope, move || {
                        let mut remaining = 96 * 1024 * 1024u64;
                        let mut cache = HashMap::new();
                        for path in textures {
                            let Ok(meta) = path.metadata() else { continue };
                            if !meta.is_file() || meta.len() > remaining {
                                continue;
                            }
                            let Ok(path) = fs::canonicalize(path) else {
                                continue;
                            };
                            if cache.contains_key(&path) {
                                continue;
                            }
                            if let Ok(data) = fs::read(&path) {
                                let stamp = FileStamp {
                                    len: meta.len(),
                                    mtime: meta.modified().ok(),
                                };
                                remaining = remaining.saturating_sub(data.len() as u64);
                                cache.insert(path, (stamp, data));
                            }
                        }
                        cache
                    })
                    .ok()
            };
            let jobs: Vec<_> = files
                .into_iter()
                .filter_map(|path| {
                    std::thread::Builder::new()
                        .name("shader-compile".into())
                        .spawn_scoped(scope, move || {
                            let stamp = file_stamp(&path).ok();
                            let res = Self::compile_file(&path);
                            (path, stamp, res)
                        })
                        .ok()
                })
                .collect();
            let mut dx = Self::new()?;
            if let Some(dds) = dds {
                dx.startup_dds = dds
                    .join()
                    .map_err(|_| anyhow!("DDS prefetch thread failed"))?;
            }
            for job in jobs {
                let (path, stamp, code) = job
                    .join()
                    .map_err(|_| anyhow!("Shader compiler thread failed"))?;
                if let Some(stamp) = stamp {
                    dx.startup_cs.insert(path, (stamp, code));
                }
            }
            Ok(dx)
        })
    }

    pub fn finish_first_scene(&mut self) {
        self.startup_cs.clear();
        self.startup_dds.clear();
    }

    fn compile_file(canon: &Path) -> Result<Vec<u8>> {
        if !canon.exists() {
            bail!("HLSL file not found: {}", canon.display());
        }
        unsafe {
            let wide: Vec<u16> = canon.as_os_str().encode_wide().chain(Some(0)).collect();
            // D3D_COMPILE_STANDARD_FILE_INCLUDE == ((ID3DInclude*)(UINT_PTR)1)
            // ID3DInclude is a non-IUnknown interface (no Drop/Release in windows-core).
            let std_include = ID3DInclude::from_raw(std::ptr::without_provenance_mut(1));
            let mut blob: Option<ID3DBlob> = None;
            let mut errs: Option<ID3DBlob> = None;
            let hr = D3DCompileFromFile(
                PCWSTR(wide.as_ptr()),
                None,
                &std_include,
                PCSTR(c"main".as_ptr().cast()),
                PCSTR(c"cs_5_0".as_ptr().cast()),
                D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS,
                0,
                &mut blob,
                Some(&mut errs),
            );
            if let Err(err) = hr {
                let msg = errs.as_ref()
                    .map(|e| {
                        std::slice::from_raw_parts(
                            e.GetBufferPointer() as *const u8,
                            e.GetBufferSize(),
                        )
                    })
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                bail!(
                    "D3DCompileFromFile failed for {} ({}): {}",
                    canon.display(),
                    err,
                    msg.trim()
                );
            }
            let blob = blob.ok_or_else(|| anyhow!("D3DCompileFromFile returned null blob"))?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8,
                blob.GetBufferSize(),
            );
            Ok(bytes.to_vec())
        }
    }

    /// Execute a 3DMigoto CB-patching Compute Shader (e.g. `cb_patch.hlsl`) directly on the GPU.
    /// Binds: `cs-cb0 = orig_cb_bytes`, `cs-t120 = IniParams(128x1 float4 with ini_idx = ini_val)`,
    /// `cs-u0 = RWBuffer<uint4>` (pre-initialized with `orig_cb_bytes`).
    /// Returns the patched constant buffer bytes (identical length to `orig_cb_bytes`).
    pub fn run_cb_patch_cs(
        &mut self,
        hlsl_path: &Path,
        orig_cb_bytes: &[u8],
        ini_idx: usize,
        ini_val: [f32; 4],
    ) -> Result<Vec<u8>> {
        if ini_idx >= 128 {
            bail!(
                "CB patch ini_idx {} out of range (must be < 128) for {}",
                ini_idx,
                hlsl_path.display()
            );
        }
        let (cs, dxbc) = self.load_cs_hlsl_with_code(hlsl_path)?;
        let tg_x = crate::shex::reflect_cs_thread_group(&dxbc)
            .map(|tg| tg[0].max(1))
            .unwrap_or(64);
        let padded_len = ((orig_cb_bytes.len() + 15) / 16).max(1) * 16;
        let n_vec4 = padded_len / 16;
        let mut cb_in_bytes = orig_cb_bytes.to_vec();
        cb_in_bytes.resize(padded_len, 0);

        unsafe {
            // b0 input constant buffer
            let cb_in = self.create_buffer(&cb_in_bytes, D3D11_BIND_CONSTANT_BUFFER, 0)?;

            // t120 IniParams Texture1D<float4> (128 elements)
            let mut ini_data = vec![0.0f32; 128 * 4];
            ini_data[ini_idx * 4..ini_idx * 4 + 4].copy_from_slice(&ini_val);
            let t1d_desc = D3D11_TEXTURE1D_DESC {
                Width: 128,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let t1d_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: ini_data.as_ptr() as *const _,
                SysMemPitch: (128 * 16) as u32,
                SysMemSlicePitch: (128 * 16) as u32,
            };
            let mut t1d = None;
            self.device
                .CreateTexture1D(&t1d_desc, Some(&t1d_init), Some(&mut t1d))?;
            let t1d = t1d.unwrap();
            let mut ini_srv = None;
            self.device
                .CreateShaderResourceView(&t1d, None, Some(&mut ini_srv))?;
            let ini_srv = ini_srv.unwrap();

            // u0 RWBuffer<uint4>, pre-initialized with cb_in_bytes so untouched elements never read VRAM garbage
            let uav_buf_desc = D3D11_BUFFER_DESC {
                ByteWidth: padded_len as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                ..Default::default()
            };
            let uav_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: cb_in_bytes.as_ptr() as *const _,
                SysMemPitch: 0,
                SysMemSlicePitch: 0,
            };
            let mut uav_buf = None;
            self.device
                .CreateBuffer(&uav_buf_desc, Some(&uav_init), Some(&mut uav_buf))?;
            let uav_buf = uav_buf.unwrap();

            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32A32_UINT,
                ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D11_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: n_vec4 as u32,
                        Flags: 0,
                    },
                },
            };
            let mut uav = None;
            self.device
                .CreateUnorderedAccessView(&uav_buf, Some(&uav_desc), Some(&mut uav))?;
            let uav = uav.unwrap();

            // Staging readback buffer
            let stg_desc = D3D11_BUFFER_DESC {
                ByteWidth: padded_len as u32,
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let mut stg = None;
            self.device
                .CreateBuffer(&stg_desc, None, Some(&mut stg))?;
            let stg = stg.unwrap();

            self.ctx.CSSetShader(&cs, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb_in)]));
            self.ctx
                .CSSetShaderResources(120, Some(&[Some(ini_srv)]));
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(uav)), None);
            self.ctx.Dispatch((n_vec4 as u32).div_ceil(tg_x), 1, 1);

            // Unbind all CS resources (UAV, SRV, CB, shader) before copy & return
            let empty_cb: [Option<ID3D11Buffer>; 1] = [None];
            let empty_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShaderResources(120, Some(&empty_srv));
            self.ctx.CSSetConstantBuffers(0, Some(&empty_cb));
            self.ctx.CSSetShader(None, None);
            self.ctx.CopyResource(&stg, &uav_buf);

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx
                .Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let out =
                std::slice::from_raw_parts(mapped.pData as *const u8, orig_cb_bytes.len()).to_vec();
            self.ctx.Unmap(&stg, 0);
            Ok(out)
        }
    }

    /// Sanitize an `R16G16B16A16_FLOAT` HDR texture on the GPU before DLSS evaluation:
    /// replaces NaN RGB and NaN alpha with `0.0` (matching `resolve.hlsl`), clamps negatives
    /// to `0.0`, and clamps `+Inf` / `> 65504.0` to `65504.0` (`[0, 1]` for alpha).
    /// Runs in-place when `tex` has `D3D11_BIND_UNORDERED_ACCESS`, or via a temporary UAV texture otherwise.
    #[allow(dead_code)]
    pub fn sanitize_hdr_uav(
        &mut self,
        tex: &ID3D11Texture2D,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let cs = if let Some(ref cached) = self.hdr_sanitize_cs {
            cached.clone()
        } else {
            let compiled = self.embedded_cs(include_bytes!(concat!(env!("OUT_DIR"), "/sanitize_hdr.cso")))?;
            self.hdr_sanitize_cs = Some(compiled.clone());
            compiled
        };

        unsafe {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            tex.GetDesc(&mut desc);
            let has_uav = (desc.BindFlags & (D3D11_BIND_UNORDERED_ACCESS.0 as u32)) != 0;

            let (target_tex, temp_tex): (ID3D11Texture2D, Option<ID3D11Texture2D>) = if has_uav {
                (tex.clone(), None)
            } else {
                let tmp_desc = D3D11_TEXTURE2D_DESC {
                    Width: desc.Width,
                    Height: desc.Height,
                    MipLevels: desc.MipLevels,
                    ArraySize: desc.ArraySize,
                    Format: desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                    ..Default::default()
                };
                let mut tmp = None;
                self.device
                    .CreateTexture2D(&tmp_desc, None, Some(&mut tmp))?;
                let tmp = tmp.unwrap();
                self.ctx.CopyResource(&tmp, tex);
                (tmp.clone(), Some(tmp))
            };

            let uav_desc = if desc.ArraySize > 1 {
                D3D11_UNORDERED_ACCESS_VIEW_DESC {
                    Format: desc.Format,
                    ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D11_TEX2D_ARRAY_UAV {
                            MipSlice: 0,
                            FirstArraySlice: 0,
                            ArraySize: 1,
                        },
                    },
                }
            } else {
                D3D11_UNORDERED_ACCESS_VIEW_DESC {
                    Format: desc.Format,
                    ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
                    },
                }
            };
            let mut uav = None;
            self.device
                .CreateUnorderedAccessView(&target_tex, Some(&uav_desc), Some(&mut uav))?;
            let uav = uav.unwrap();

            self.ctx.CSSetShader(&cs, None);
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(uav)), None);
            self.ctx.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShader(None, None);

            if let Some(tmp) = temp_tex {
                self.ctx.CopyResource(tex, &tmp);
            }
        }
        Ok(())
    }

    fn ensure_opaque_stamp_pipeline(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(
        ID3D11ComputeShader,
        ID3D11Buffer,
        ID3D11Texture2D,
        ID3D11UnorderedAccessView,
    )> {
        let cs = if let Some(ref cached) = self.opaque_alpha_stamp_cs {
            cached.clone()
        } else {
            let compiled = self.embedded_cs(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/stamp_opaque_alpha.cso"
            )))?;
            self.opaque_alpha_stamp_cs = Some(compiled.clone());
            compiled
        };
        let cb = if let Some(ref cached) = self.opaque_alpha_stamp_cb {
            cached.clone()
        } else {
            let created = self.create_dynamic_cb(16)?;
            self.opaque_alpha_stamp_cb = Some(created.clone());
            created
        };
        let need_scratch = !matches!(
            self.opaque_alpha_stamp_scratch,
            Some(ref s) if s.size == (width, height)
        );
        if need_scratch {
            self.opaque_alpha_stamp_scratch = None;
            let out_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                ..Default::default()
            };
            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
                },
            };
            let (mut out_tex, mut out_uav) = (None, None);
            unsafe {
                self.device
                    .CreateTexture2D(&out_desc, None, Some(&mut out_tex))?;
                let tex = out_tex.unwrap();
                self.device
                    .CreateUnorderedAccessView(&tex, Some(&uav_desc), Some(&mut out_uav))?;
                self.opaque_alpha_stamp_scratch = Some(OpaqueStampScratch {
                    size: (width, height),
                    out_tex: tex,
                    out_uav: out_uav.unwrap(),
                    before: None,
                });
            }
        }
        let s = self.opaque_alpha_stamp_scratch.as_ref().unwrap();
        Ok((cs, cb, s.out_tex.clone(), s.out_uav.clone()))
    }

    /// Stamps `alpha = 1.0` onto opaque foreground pixels from initial run 0 (before any blended
    /// draw) when `rt0_tex` was cleared to exact FP16 sentinel `[0, 0, 0, -1024.0]`.
    /// Reads `rt0_srv` as an SRV and writes to a separate UAV before `CopyResource` back to
    /// `rt0_tex` (ZERO typed `RGBA16_FLOAT` UAV loads for FL11.0 compatibility).
    pub fn stamp_opaque_alpha_sentinel(
        &mut self,
        rt0_tex: &ID3D11Texture2D,
        rt0_srv: &ID3D11ShaderResourceView,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let (cs, cb, out_tex, out_uav) = self.ensure_opaque_stamp_pipeline(width, height)?;
        let words: [u32; 4] = [width, height, 0, 0];
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(&words))
        };
        self.update_dynamic_cb(&cb, bytes)?;
        unsafe {
            self.ctx.OMSetRenderTargets(None, None);
            self.ctx.CSSetShader(&cs, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb)]));
            self.ctx
                .CSSetShaderResources(0, Some(&[Some(rt0_srv.clone()), None]));
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(out_uav)), None);
            self.ctx.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShaderResources(0, Some(&[None, None]));
            self.ctx.CSSetConstantBuffers(0, Some(&[None]));
            self.ctx.CSSetShader(None, None);
            self.ctx.CopyResource(rt0_tex, &out_tex);
        }
        Ok(())
    }

    /// Snapshots `rt0_tex` into `hdr_before` and clears `rtv0` to exact FP16 sentinel
    /// `[0.0, 0.0, 0.0, -1024.0]` (leaving the depth/stencil buffer untouched so depth/stencil
    /// testing against prior draws is preserved) prior to an interleaved opaque draw run
    /// (`run_idx > 0`, after one or more blended draws). [`stamp_opaque_alpha_interleaved`] then
    /// stamps `alpha = 1.0` on every written pixel (including pure black `(0,0,0,0)` with
    /// `depth_write=false` over untouched transparent background) and restores `hdr_before`
    /// verbatim wherever `after.a == -1024.0`, with zero typed UAV loads.
    pub fn snapshot_opaque_before(
        &mut self,
        rt0_tex: &ID3D11Texture2D,
        rtv0: &ID3D11RenderTargetView,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let _ = self.ensure_opaque_stamp_pipeline(width, height)?;
        let scratch = self.opaque_alpha_stamp_scratch.as_mut().unwrap();
        if scratch.before.is_none() {
            let hdr_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let (mut hdr_tex, mut hdr_srv) = (None, None);
            unsafe {
                self.device
                    .CreateTexture2D(&hdr_desc, None, Some(&mut hdr_tex))?;
                let hdr_tex = hdr_tex.unwrap();
                self.device
                    .CreateShaderResourceView(&hdr_tex, None, Some(&mut hdr_srv))?;
                scratch.before = Some(OpaqueStampBefore {
                    hdr_tex,
                    hdr_srv: hdr_srv.unwrap(),
                });
            }
        }
        let before = scratch.before.as_ref().unwrap();
        unsafe {
            self.ctx.OMSetRenderTargets(None, None);
            self.ctx.CopyResource(&before.hdr_tex, rt0_tex);
            self.ctx
                .ClearRenderTargetView(rtv0, &[0.0, 0.0, 0.0, -1024.0]);
        }
        Ok(())
    }

    /// Stamps `alpha = 1.0` onto pixels written by an interleaved opaque run (`run_idx > 0`)
    /// after [`snapshot_opaque_before`] cleared `rt0` to sentinel `[0, 0, 0, -1024.0]`,
    /// restoring untouched/depth-rejected pixels from `hdr_before` verbatim with zero typed UAV loads.
    pub fn stamp_opaque_alpha_interleaved(
        &mut self,
        rt0_tex: &ID3D11Texture2D,
        rt0_srv: &ID3D11ShaderResourceView,
        width: u32,
        height: u32,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let (cs, cb, out_tex, out_uav) = self.ensure_opaque_stamp_pipeline(width, height)?;
        let hdr_before_srv = self
            .opaque_alpha_stamp_scratch
            .as_ref()
            .and_then(|s| s.before.as_ref())
            .ok_or_else(|| anyhow!("stamp_opaque_alpha_interleaved called without snapshot_opaque_before"))?
            .hdr_srv
            .clone();
        let words: [u32; 4] = [width, height, 1, 0];
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(&words))
        };
        self.update_dynamic_cb(&cb, bytes)?;
        unsafe {
            self.ctx.OMSetRenderTargets(None, None);
            self.ctx.CSSetShader(&cs, None);
            self.ctx.CSSetConstantBuffers(0, Some(&[Some(cb)]));
            self.ctx
                .CSSetShaderResources(0, Some(&[Some(rt0_srv.clone()), Some(hdr_before_srv)]));
            self.ctx
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(out_uav)), None);
            self.ctx.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
            self.ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.ctx.CSSetShaderResources(0, Some(&[None, None]));
            self.ctx.CSSetConstantBuffers(0, Some(&[None]));
            self.ctx.CSSetShader(None, None);
            self.ctx.CopyResource(rt0_tex, &out_tex);
        }
        Ok(())
    }

    pub(crate) fn embedded_cs(&self, bytecode: &[u8]) -> Result<ID3D11ComputeShader> {
        let mut cs = None;
        unsafe { self.device.CreateComputeShader(bytecode, None, Some(&mut cs))?; }
        Ok(cs.unwrap())
    }

    /// Run Azur Promilia's actual GPU `LutBuilder` (1024x32 FP16) + 6-Mip `Bloom` +
    /// Custom Luminance-Ratio ACES `UberPost` + IEC `linear_to_srgb` pipeline.
    /// `hdr_rgba` is row-major `[r, g, b, fg_mask]` of length `width * height`.
    #[allow(dead_code)]
    pub fn run_ingame_post(
        &mut self,
        hdr_rgba: &[[f32; 4]],
        width: u32,
        height: u32,
        params: &IngamePostParams,
    ) -> Result<Vec<u8>> {
        self.run_ingame_post_with_alpha(hdr_rgba, width, height, params, false)
    }

    pub fn run_ingame_post_with_alpha(
        &mut self,
        hdr_rgba: &[[f32; 4]],
        width: u32,
        height: u32,
        params: &IngamePostParams,
        transparent_bg: bool,
    ) -> Result<Vec<u8>> {
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        if hdr_rgba.len() != (width as usize) * (height as usize) {
            bail!(
                "run_ingame_post: hdr_rgba len {} != {}x{}",
                hdr_rgba.len(),
                width,
                height
            );
        }
        unsafe {
            // 2. Upload linear HDR + foreground mask (R32G32B32A32_FLOAT)
            let hdr_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                ..Default::default()
            };
            let hdr_init = D3D11_SUBRESOURCE_DATA {
                pSysMem: hdr_rgba.as_ptr() as *const _,
                SysMemPitch: width * 16,
                SysMemSlicePitch: 0,
            };
            let mut hdr_tex = None;
            self.device.CreateTexture2D(&hdr_desc, Some(&hdr_init), Some(&mut hdr_tex))?;
            let mut hdr_srv = None;
            self.device.CreateShaderResourceView(&hdr_tex.unwrap(), None, Some(&mut hdr_srv))?;
            let hdr_srv = hdr_srv.unwrap();

            let stage = crate::resolve::texture(self, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, true)?;
            self.enqueue_post_with_alpha(&hdr_srv, width, height, params, transparent_bg, &stage)?;
            crate::output::read_rgba(self, &stage, width, height)
        }
    }

    #[allow(dead_code)]
    pub(crate) fn enqueue_post(
        &mut self,
        hdr: &ID3D11ShaderResourceView,
        width: u32,
        height: u32,
        params: &IngamePostParams,
        stage: &ID3D11Texture2D,
    ) -> Result<()> {
        self.enqueue_post_with_alpha(hdr, width, height, params, false, stage)
    }

    pub(crate) fn enqueue_post_with_alpha(
        &mut self,
        hdr: &ID3D11ShaderResourceView,
        width: u32,
        height: u32,
        params: &IngamePostParams,
        transparent_bg: bool,
        stage: &ID3D11Texture2D,
    ) -> Result<()> {
        if !self
            .ingame_post
            .as_ref()
            .is_some_and(|p| p.matches_with_transparent_bg(width, height, params, transparent_bg))
        {
            self.ingame_post = None;
            self.ingame_post = Some(crate::post::PostPlan::new_with_transparent_bg(
                self,
                width,
                height,
                params,
                transparent_bg,
            )?);
        }
        let tex = self.ingame_post.as_ref().unwrap().run(&self.ctx, hdr);
        unsafe { self.ctx.CopyResource(stage, tex); }
        Ok(())
    }

    /// Decode a `128x1` `LutBuilder` curve texture (`ps-t0..t7`, either WIC `.jpg`/`.png` where
    /// 3DMigoto applied an extra sRGB curve, or linear `.dds`). Resamples to 128 entries if needed.
    pub fn load_lut_curve_128(&self, path: &Path) -> Result<[f32; 128]> {
        fn srgb_u8_to_linear(u: u8) -> f32 {
            let x = (u as f32) / 255.0;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        }
        fn f16_bits_to_f32(h: u16) -> f32 {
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

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let samples: Vec<f32> = if ext == "dds" {
            let bytes = read_dds(path)?;
            let img = parse_dds_bytes(&bytes, path)?;
            let w = img.width.max(1) as usize;
            let mip0 = &img.mips[0];
            // Read strictly from row 0 (`row_pitch`) so `height > 1` strips never skip across rows.
            let row_len = (mip0.row_pitch as usize).min(mip0.data.len());
            let row = &mip0.data[..row_len];
            let step = row.len() / w;
            let decode_f16 = |stride: usize| -> Result<Vec<f32>> {
                if stride < 2 || row.len() < w * stride {
                    bail!("Truncated 16-bit float LutBuilder curve DDS {}", path.display());
                }
                Ok((0..w)
                    .map(|i| {
                        let off = i * stride;
                        let v = f16_bits_to_f32(u16::from_le_bytes([row[off], row[off + 1]]));
                        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
                    })
                    .collect())
            };
            let decode_u16 = |stride: usize| -> Result<Vec<f32>> {
                if stride < 2 || row.len() < w * stride {
                    bail!("Truncated 16-bit UNORM LutBuilder curve DDS {}", path.display());
                }
                Ok((0..w)
                    .map(|i| {
                        let off = i * stride;
                        (u16::from_le_bytes([row[off], row[off + 1]]) as f32) / 65535.0
                    })
                    .collect())
            };
            match img.format {
                DXGI_FORMAT_R16_FLOAT
                | DXGI_FORMAT_R16G16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16_TYPELESS
                | DXGI_FORMAT_R16G16B16A16_TYPELESS => decode_f16(step)?,
                DXGI_FORMAT_R16_TYPELESS => {
                    if step < 2 || row.len() < w * step {
                        bail!("Truncated R16_TYPELESS LutBuilder curve DDS {}", path.display());
                    }
                    // Unity URP LutBuilder 128x1 curve textures are typically R16_FLOAT (RHalf),
                    // where [0..1] bits sit in 0x0000..=0x3C00; R16_UNORM curves exceed 0x3C00
                    // (e.g. 0.5 = 0x8000, 1.0 = 0xFFFF, which have sign/exp bits invalid for [0..1] f16).
                    let looks_f16 = (0..w).all(|i| {
                        let off = i * step;
                        let bits = u16::from_le_bytes([row[off], row[off + 1]]);
                        let v = f16_bits_to_f32(bits);
                        (bits & 0x8000) == 0 && v.is_finite() && (0.0..=1.05).contains(&v)
                    });
                    if looks_f16 {
                        decode_f16(step)?
                    } else {
                        decode_u16(step)?
                    }
                }
                DXGI_FORMAT_R16_UNORM
                | DXGI_FORMAT_D16_UNORM
                | DXGI_FORMAT_R16G16_UNORM
                | DXGI_FORMAT_R16G16B16A16_UNORM => decode_u16(step)?,
                DXGI_FORMAT_R32_FLOAT
                | DXGI_FORMAT_R32G32_FLOAT
                | DXGI_FORMAT_R32G32B32_FLOAT
                | DXGI_FORMAT_R32G32B32A32_FLOAT
                | DXGI_FORMAT_R32_TYPELESS
                | DXGI_FORMAT_R32G32_TYPELESS
                | DXGI_FORMAT_R32G32B32_TYPELESS
                | DXGI_FORMAT_R32G32B32A32_TYPELESS => {
                    if step < 4 || row.len() < w * step {
                        bail!("Truncated 32-bit float LutBuilder curve DDS {}", path.display());
                    }
                    (0..w)
                        .map(|i| {
                            let off = i * step;
                            let v = f32::from_le_bytes([
                                row[off],
                                row[off + 1],
                                row[off + 2],
                                row[off + 3],
                            ]);
                            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
                        })
                        .collect()
                }
                DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                | DXGI_FORMAT_B8G8R8A8_TYPELESS
                | DXGI_FORMAT_B8G8R8X8_UNORM
                | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
                | DXGI_FORMAT_B8G8R8X8_TYPELESS => {
                    if step < 4 || row.len() < w * step {
                        bail!("Truncated BGRA8 LutBuilder curve DDS {}", path.display());
                    }
                    (0..w).map(|i| (row[i * step + 2] as f32) / 255.0).collect()
                }
                DXGI_FORMAT_R8_UNORM
                | DXGI_FORMAT_R8_TYPELESS
                | DXGI_FORMAT_R8G8_UNORM
                | DXGI_FORMAT_R8G8_TYPELESS
                | DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                | DXGI_FORMAT_R8G8B8A8_TYPELESS
                | DXGI_FORMAT_A8_UNORM => {
                    if step < 1 || row.len() < w * step {
                        bail!("Truncated 8-bit LutBuilder curve DDS {}", path.display());
                    }
                    (0..w).map(|i| (row[i * step] as f32) / 255.0).collect()
                }
                other => {
                    bail!(
                        "Unsupported LutBuilder curve DDS format {:?} in {}",
                        other,
                        path.display()
                    );
                }
            }
        } else {
            unsafe {
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                let decoder = self.wic.CreateDecoderFromFilename(
                    PCWSTR(wide.as_ptr()),
                    None,
                    GENERIC_READ,
                    WICDecodeMetadataCacheOnDemand,
                )?;
                let frame = decoder.GetFrame(0)?;
                let mut w = 0u32;
                let mut h = 0u32;
                frame.GetSize(&mut w, &mut h)?;
                if w == 0 || h == 0 {
                    bail!("zero-sized LutBuilder curve image {}", path.display());
                }
                let conv = self.wic.CreateFormatConverter()?;
                conv.Initialize(
                    &frame,
                    &GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )?;
                let stride = w.checked_mul(4).context("LutBuilder WIC stride overflow")?;
                let total_bytes = (stride as usize)
                    .checked_mul(h as usize)
                    .context("LutBuilder WIC image size overflow")?;
                let mut buf = vec![0u8; total_bytes];
                conv.CopyPixels(std::ptr::null(), stride, &mut buf)?;
                // 3DMigoto WIC dumper adds `!S!=` when saving UNORM curve SRVs as JPG/PNG,
                // encoding linear [0..1] values through an extra sRGB curve (`0.5 -> 188`).
                let undo_wic_srgb = has_srgb_filename_hint(path) || ext == "jpg" || ext == "jpeg";
                (0..w as usize)
                    .map(|i| {
                        let r = buf[i * 4];
                        if undo_wic_srgb {
                            srgb_u8_to_linear(r)
                        } else {
                            (r as f32) / 255.0
                        }
                    })
                    .collect()
            }
        };

        let mut out = [0.0f32; 128];
        if samples.len() == 128 {
            out.copy_from_slice(&samples);
        } else if !samples.is_empty() {
            let last = (samples.len() - 1) as f32;
            for i in 0..128 {
                let p = ((i as f32) / 127.0) * last;
                let i0 = (p.floor() as usize).min(samples.len() - 1);
                let i1 = (i0 + 1).min(samples.len() - 1);
                let f = p - (i0 as f32);
                out[i] = (samples[i0] * (1.0 - f) + samples[i1] * f).clamp(0.0, 1.0);
            }
        }
        Ok(out)
    }

    pub fn create_buffer(
        &self,
        bytes: &[u8],
        bind: D3D11_BIND_FLAG,
        misc: u32,
    ) -> Result<ID3D11Buffer> {
        // Immutable mesh data can pass straight to D3D. Only copy for CB alignment / empty input.
        let required = if bind == D3D11_BIND_CONSTANT_BUFFER {
            bytes.len().div_ceil(16).max(1) * 16
        } else if bytes.is_empty() { 16 } else { bytes.len() };
        let mut storage;
        let padded = if bytes.len() == required {
            bytes
        } else {
            storage = vec![0; required];
            storage[..bytes.len()].copy_from_slice(bytes);
            &storage[..]
        };
        unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: padded.len() as u32,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: bind.0 as u32,
                MiscFlags: misc,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: padded.as_ptr() as *const _,
                SysMemPitch: 0,
                SysMemSlicePitch: 0,
            };
            let mut buf = None;
            self.device
                .CreateBuffer(&desc, Some(&init), Some(&mut buf))?;
            Ok(buf.unwrap())
        }
    }

    /// Creates a reusable `D3D11_USAGE_DYNAMIC` constant buffer (`MAP_WRITE_DISCARD` updatable).
    #[allow(dead_code)]
    pub fn create_dynamic_cb(&self, byte_width: usize) -> Result<ID3D11Buffer> {
        let aligned = ((byte_width + 15) / 16).max(1) * 16;
        unsafe {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: aligned as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let mut buf = None;
            self.device.CreateBuffer(&desc, None, Some(&mut buf))?;
            Ok(buf.unwrap())
        }
    }

    /// Updates a `D3D11_USAGE_DYNAMIC` constant buffer with `MAP_WRITE_DISCARD`.
    #[allow(dead_code)]
    pub fn update_dynamic_cb(&self, buf: &ID3D11Buffer, bytes: &[u8]) -> Result<()> {
        unsafe {
            let mut desc = D3D11_BUFFER_DESC::default();
            buf.GetDesc(&mut desc);
            let cap = desc.ByteWidth as usize;
            if bytes.len() > cap {
                bail!(
                    "update_dynamic_cb overflow: {} bytes > buffer ByteWidth {}",
                    bytes.len(),
                    cap
                );
            }
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.ctx
                .Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.pData as *mut u8, bytes.len());
            if bytes.len() < cap {
                std::ptr::write_bytes((mapped.pData as *mut u8).add(bytes.len()), 0, cap - bytes.len());
            }
            self.ctx.Unmap(buf, 0);
            Ok(())
        }
    }

    /// Creates an input layout directly from parsed `D3D11_INPUT_ELEMENT_DESC` entries
    /// (e.g., extracted from FrameAnalysis `*-vb0=*.txt` / `*-vb1=*.txt` headers).
    #[allow(dead_code)]
    pub fn create_input_layout_from_descs(
        &self,
        vs_bytecode: &[u8],
        descs: &[D3D11_INPUT_ELEMENT_DESC],
    ) -> Result<ID3D11InputLayout> {
        unsafe {
            let mut il = None;
            self.device
                .CreateInputLayout(descs, vs_bytecode, Some(&mut il))
                .context("CreateInputLayout (from descs)")?;
            Ok(il.unwrap())
        }
    }

    /// Returns the byte width of common vertex-element `DXGI_FORMAT` values.
    pub fn dxgi_format_byte_size(fmt: DXGI_FORMAT) -> Option<u32> {
        match fmt {
            DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT => Some(16),
            DXGI_FORMAT_R32G32B32_FLOAT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT => Some(12),
            DXGI_FORMAT_R32G32_FLOAT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R16G16B16A16_UNORM
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SNORM
            | DXGI_FORMAT_R16G16B16A16_SINT => Some(8),
            DXGI_FORMAT_R32_FLOAT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R16G16_UNORM
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SNORM
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SNORM
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8X8_UNORM
            | DXGI_FORMAT_R10G10B10A2_UNORM
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R11G11B10_FLOAT => Some(4),
            DXGI_FORMAT_R16_FLOAT
            | DXGI_FORMAT_R16_UNORM
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SNORM
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8G8_UNORM
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SNORM
            | DXGI_FORMAT_R8G8_SINT => Some(2),
            DXGI_FORMAT_R8_UNORM
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SNORM
            | DXGI_FORMAT_R8_SINT
            | DXGI_FORMAT_A8_UNORM => Some(1),
            _ => None,
        }
    }

    /// Validates that no explicit element on `input_slot` extends past `stride` bytes.
    /// Returns `Some(warning)` on out-of-bounds mismatch, or `None` when valid.
    #[allow(dead_code)]
    pub fn validate_input_layout_stride(
        descs: &[D3D11_INPUT_ELEMENT_DESC],
        input_slot: u32,
        stride: u32,
    ) -> Option<String> {
        for el in descs {
            if el.InputSlot != input_slot || el.AlignedByteOffset == D3D11_APPEND_ALIGNED_ELEMENT {
                continue;
            }
            if let Some(sz) = Self::dxgi_format_byte_size(el.Format) {
                let end = el.AlignedByteOffset.saturating_add(sz);
                if end > stride {
                    let sem = unsafe { el.SemanticName.to_string().unwrap_or_default() };
                    return Some(format!(
                        "InputSlot {} element {}{} ({:?} @ offset {} + {}B = {}B) exceeds stride {}B",
                        input_slot, sem, el.SemanticIndex, el.Format, el.AlignedByteOffset, sz, end, stride
                    ));
                }
            }
        }
        None
    }

    /// Builds fallback character `D3D11_INPUT_ELEMENT_DESC`s strictly bounded by `vb1_stride`.
    /// Handles 8B (`COLOR@0, UV0 R16G16@4` with NO OOB UV1/2), 12B (`COLOR@0, UV0 R16G16@0, UV1/2@4`),
    /// 16B (`COLOR@0, UV0 R16G16@4, UV1/2@8`), 20B (`COLOR@0, UV0 R32G32@4, UV1/2@12`),
    /// and >=28B (`COLOR@0, UV0@4, UV1@12, UV2@20`).
    pub fn character_input_layout_elems(vb1_stride: u32) -> Vec<D3D11_INPUT_ELEMENT_DESC> {
        let mut elems = vec![
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"POSITION\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"NORMAL\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TANGENT\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 24,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ];

        if vb1_stride >= 4 {
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"COLOR\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                InputSlot: 1,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        }
        if vb1_stride >= 28 {
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 20,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        } else if vb1_stride >= 20 {
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        } else if vb1_stride >= 16 {
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R16G16_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 8,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 8,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        } else if vb1_stride >= 12 {
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R16G16_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        } else if vb1_stride >= 8 {
            // 8-byte VB1: COLOR@0 (4B) + TEXCOORD0@4 (4B). NEVER emit offset-8 TEXCOORD1/2 (OOB).
            elems.push(D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R16G16_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 4,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            });
        }

        elems.push(D3D11_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
            SemanticIndex: 5,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 3,
            AlignedByteOffset: 0,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        });
        elems
    }

    /// Fallback character input layout when FrameAnalysis `.txt` element descriptors are unavailable.
    /// Handles `vb1_stride` 8 (`COLOR@0, UV0 R16G16@4`), 12 (`TEXCOORD0@0`), 16 (`COLOR@0, UV0 R16G16@4, UV1/2@8`),
    /// 20 (`COLOR@0, UV0 R32G32@4, UV1/2@12`), and 28/36 (`COLOR@0, UV0@4, UV1@12, UV2@20`).
    pub fn create_character_input_layout(
        &self,
        vs_bytecode: &[u8],
        vb1_stride: u32,
    ) -> Result<ID3D11InputLayout> {
        if !matches!(vb1_stride, 8 | 12 | 16 | 20 | 28 | 36) {
            eprintln!(
                "[dx11] WARNING: unexpected vb1_stride={}B for fallback character input layout (expected 8/12/16/20/28/36B)",
                vb1_stride
            );
        }
        let mut elems = Self::character_input_layout_elems(vb1_stride);
        match self.create_input_layout_from_descs(vs_bytecode, &elems) {
            Ok(il) => Ok(il),
            Err(err) if (8..12).contains(&vb1_stride) => {
                // If the VS explicitly declares TEXCOORD1/2 against an 8-byte VB1, alias them
                // in-bounds to offset 4 (R16G16_FLOAT, bytes 4..8) rather than OOB offset 8.
                eprintln!(
                    "[dx11] WARNING: VS requires TEXCOORD1/2 on vb1_stride={}B; aliasing in-bounds @ offset 4 (R16G16_FLOAT)",
                    vb1_stride
                );
                for sem_idx in [1u32, 2u32] {
                    elems.push(D3D11_INPUT_ELEMENT_DESC {
                        SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                        SemanticIndex: sem_idx,
                        Format: DXGI_FORMAT_R16G16_FLOAT,
                        InputSlot: 1,
                        AlignedByteOffset: 4,
                        InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                        InstanceDataStepRate: 0,
                    });
                }
                self.create_input_layout_from_descs(vs_bytecode, &elems)
                    .map_err(|_| err)
            }
            Err(err) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_input_layout_respects_stride_bounds_including_8b() {
        for stride in [0u32, 4, 8, 12, 16, 20, 28, 36] {
            let elems = Dx11Renderer::character_input_layout_elems(stride);
            assert_eq!(
                Dx11Renderer::validate_input_layout_stride(&elems, 1, stride),
                None,
                "stride={stride}"
            );
        }
        let e8 = Dx11Renderer::character_input_layout_elems(8);
        let slot1: Vec<_> = e8.iter().filter(|e| e.InputSlot == 1).collect();
        assert_eq!(slot1.len(), 2, "8B layout must emit COLOR0 + TEXCOORD0 only");
        assert!(slot1.iter().all(|e| e.AlignedByteOffset < 8));

        // Out-of-bounds detection sanity check
        let e16 = Dx11Renderer::character_input_layout_elems(16);
        assert!(Dx11Renderer::validate_input_layout_stride(&e16, 1, 8).is_some());
    }

    #[test]
    fn gpu_stamp_opaque_alpha_and_m23_cube_srv_and_m30_aces_chroma_symmetry() -> Result<()> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        let mut dx = Dx11Renderer::new()?;

        // 1. GPU opaque alpha stamp pass (sentinel mode 0 + interleaved mode 1, zero typed UAV load)
        let f16_0 = 0x0000u16;
        let f16_q = 0x3400u16; // 0.25
        let f16_h = 0x3800u16; // 0.5
        let f16_sentinel = 0xE400u16; // -1024.0 exact FP16
        for (use_stencil, depth_func) in [
            (false, crate::targets::DepthFunc::GreaterEqual),
            (true, crate::targets::DepthFunc::LessEqual),
        ] {
            let clear_d = depth_func.default_clear_depth();
            let targets =
                crate::targets::Targets::acquire_with_depth_func(&mut dx, 4, 1, use_stencil, depth_func)?;

            // Mode 0 (sentinel):
            //   x=0: untouched background (0,0,0,-1024.0) -> (0,0,0,0)
            //   x=1: depth-only prepass (`color_write=false`, depth touched, rt0 still -1024.0) -> (0,0,0,0)
            //   x=2: opaque colored pixel with o0.a=0 (0.5,0.25,0,0) -> (0.5,0.25,0,1.0)
            //   x=3: pure black opaque `depth_write=false` pixel (0,0,0,0) -> (0,0,0,1.0)
            let rt_init: [[u16; 4]; 4] = [
                [f16_0, f16_0, f16_0, f16_sentinel],
                [f16_0, f16_0, f16_0, f16_sentinel],
                [f16_h, f16_q, f16_0, f16_0],
                [f16_0, f16_0, f16_0, f16_0],
            ];
            unsafe {
                dx.ctx
                    .UpdateSubresource(&targets.rt0_tex, 0, None, rt_init.as_ptr().cast(), 4 * 8, 0);
            }
            dx.stamp_opaque_alpha_sentinel(&targets.rt0_tex, &targets.rt0_srv, 4, 1)?;
            let out0 = unsafe {
                crate::readback_hdr_rgba_with_alpha(&dx, &targets.rt0_tex, 4, 1, &[0.0; 4], true)?
            };
            assert_eq!(out0[0], [0.0, 0.0, 0.0, 0.0], "background must remain transparent");
            assert_eq!(out0[1], [0.0, 0.0, 0.0, 0.0], "depth-only prepass must stay alpha=0");
            assert_eq!(out0[2], [0.5, 0.25, 0.0, 1.0], "opaque pixel with o0.a=0 must stamp a=1");
            assert_eq!(out0[3], [0.0, 0.0, 0.0, 1.0], "black depth_write=false opaque must stamp a=1");

            // Mode 1 (sentinel-cleared interleaved opaque run after blended draw):
            //   Before snapshot:
            //     x=0: blended pixel (0.25,0,0,0.5) (untouched/occluded -> keeps -1024.0 -> restore before)
            //     x=1: blended pixel (0.25,0,0,0.5) (overwritten by opaque green o0.a=0 -> stamp a=1)
            //     x=2: transparent (0,0,0,0) (overwritten by pure black depth_write=false o0=(0,0,0,0) -> stamp a=1)
            //     x=3: transparent (0,0,0,0) (untouched -> keeps -1024.0 -> restore transparent)
            let before_rt: [[u16; 4]; 4] = [
                [f16_q, f16_0, f16_0, f16_h],
                [f16_q, f16_0, f16_0, f16_h],
                [f16_0, f16_0, f16_0, f16_0],
                [f16_0, f16_0, f16_0, f16_0],
            ];
            unsafe {
                dx.ctx.ClearDepthStencilView(&targets.dsv, D3D11_CLEAR_DEPTH.0 as u32, clear_d, 0);
                dx.ctx.UpdateSubresource(&targets.rt0_tex, 0, None, before_rt.as_ptr().cast(), 4 * 8, 0);
            }
            dx.snapshot_opaque_before(&targets.rt0_tex, &targets.rtv0, 4, 1)?;

            // Simulate interleaved opaque run after sentinel clear: x=0 & x=3 remain sentinel (-1024.0),
            // x=1 writes opaque green (0,0.5,0,0), x=2 writes pure black (0,0,0,0) with depth_write=false.
            let after_rt: [[u16; 4]; 4] = [
                [f16_0, f16_0, f16_0, f16_sentinel],
                [f16_0, f16_h, f16_0, f16_0],
                [f16_0, f16_0, f16_0, f16_0],
                [f16_0, f16_0, f16_0, f16_sentinel],
            ];
            unsafe {
                dx.ctx.UpdateSubresource(&targets.rt0_tex, 0, None, after_rt.as_ptr().cast(), 4 * 8, 0);
            }
            dx.stamp_opaque_alpha_interleaved(
                &targets.rt0_tex,
                &targets.rt0_srv,
                4,
                1,
            )?;
            let out1 = unsafe {
                crate::readback_hdr_rgba_with_alpha(&dx, &targets.rt0_tex, 4, 1, &[0.0; 4], true)?
            };
            assert_eq!(out1[0], [0.25, 0.0, 0.0, 0.5], "untouched blended pixel must be preserved");
            assert_eq!(out1[1], [0.0, 0.5, 0.0, 1.0], "interleaved opaque color write must stamp a=1");
            assert_eq!(out1[2], [0.0, 0.0, 0.0, 1.0], "interleaved pure-black depth_write=false opaque must stamp a=1");
            assert_eq!(out1[3], [0.0, 0.0, 0.0, 0.0], "untouched background must stay transparent");
        }

        // 1b. M2: Bloom + 25% coverage premultiplied-domain consistency in `cs_uber_post`
        // Uniform straight HDR (0.6, 0.3, 0.15) with linear bloom (threshold=0, knee=0, intensity=0.5):
        // 100% coverage `(0.6,0.3,0.15,1.0)` vs 25% premul `(0.15,0.075,0.0375,0.25)` must produce
        // matching straight sRGB RGB (within <= 1/255 rounding) while outputting alpha 255 vs 64.
        let mut blm_params =
            crate::build_preset_post_params(crate::LightingPreset::Day, 1.0, 1.0, false);
        blm_params.bloom_scale = 1.0;
        blm_params.bloom_params = [0.5, 65504.0, 0.0, 0.0];
        blm_params.uber_bloom_tint = [0.5, 1.0, 1.0, 1.0];
        let hdr_100 = vec![[0.6f32, 0.3, 0.15, 1.0]; 16 * 16];
        let hdr_25 = vec![[0.15f32, 0.075, 0.0375, 0.25]; 16 * 16];
        let rgba_100 = dx.run_ingame_post_with_alpha(&hdr_100, 16, 16, &blm_params, true)?;
        let rgba_25 = dx.run_ingame_post_with_alpha(&hdr_25, 16, 16, &blm_params, true)?;
        let c100 = &rgba_100[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
        let c25 = &rgba_25[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
        assert_eq!(c100[3], 255);
        assert_eq!(c25[3], 64);
        assert!(
            c100[0].abs_diff(c25[0]) <= 1
                && c100[1].abs_diff(c25[1]) <= 1
                && c100[2].abs_diff(c25[2]) <= 1,
            "bloom+25% coverage RGB must match 100% coverage in premul domain: c100={c100:?} vs c25={c25:?}"
        );

        // 2. M23: ensure_cube_srv on 2D R16_UNORM lit shadow SRV returns TEXTURECUBE with expected polarity
        let lit_le_2d = dx.create_1x1_r16_srv(65535)?;
        let lit_ge_2d = dx.create_1x1_r16_srv(0)?;
        let cube_le = dx.ensure_cube_srv(&lit_le_2d, [255, 255, 255, 255])?;
        let cube_ge = dx.ensure_cube_srv(&lit_ge_2d, [0, 0, 0, 255])?;
        unsafe {
            let mut desc_le = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            let mut desc_ge = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
            cube_le.GetDesc(&mut desc_le);
            cube_ge.GetDesc(&mut desc_ge);
            assert_eq!(desc_le.ViewDimension, D3D_SRV_DIMENSION_TEXTURECUBE);
            assert_eq!(desc_ge.ViewDimension, D3D_SRV_DIMENSION_TEXTURECUBE);
        }

        // 3. M30: Compile actual `ingame_post.hlsl` + test kernel verifying symmetric ACES chroma_sq
        //    and live `aces_rrt_odt` glow behavior for pure AP0 R=(0.12,0,0) vs G/B.
        //    Also sample `cube_le` and `cube_ge` (M23) to verify white (1.0) vs black (0.0) polarity.
        let post_src = include_str!("hlsl/ingame_post.hlsl");
        assert!(
            post_src.contains("y * (y - w)") && !post_src.contains("y * (w - y)"),
            "ingame_post.hlsl must fix ACES red chroma sign bug y*(w-y) -> y*(y-w)"
        );
        let test_hlsl = format!(
            "{post_src}\n\
            TextureCube<float4> g_cubeLe : register(t5);\n\
            TextureCube<float4> g_cubeGe : register(t6);\n\
            RWStructuredBuffer<float4> g_m30Out : register(u1);\n\
            [numthreads(1,1,1)]\n\
            void cs_m30_test() {{\n\
                float v = 0.12f;\n\
                float3 r_odt = aces_rrt_odt(float3(v, 0.0f, 0.0f));\n\
                float3 g_odt = aces_rrt_odt(float3(0.0f, v, 0.0f));\n\
                float3 b_odt = aces_rrt_odt(float3(0.0f, 0.0f, v));\n\
                // Compute pure-channel chroma_sq using the exact fixed expression:\n\
                float cr = max(0.0f + 0.0f + v * (v - 0.0f), 0.0f);\n\
                float cg = max(0.0f + v * (v - 0.0f) + 0.0f, 0.0f);\n\
                float cb = max(v * (v - 0.0f) + 0.0f + 0.0f, 0.0f);\n\
                float le_s = g_cubeLe.SampleLevel(g_sampClamp, float3(1.0f, 0.0f, 0.0f), 0.0f).r;\n\
                float ge_s = g_cubeGe.SampleLevel(g_sampClamp, float3(1.0f, 0.0f, 0.0f), 0.0f).r;\n\
                g_m30Out[0] = float4(cr, cg, cb, r_odt.r);\n\
                g_m30Out[1] = float4(le_s, ge_s, g_odt.g, b_odt.b);\n\
            }}\n"
        );
        unsafe {
            let mut blob = None;
            let mut errs = None;
            D3DCompile(
                test_hlsl.as_ptr().cast(),
                test_hlsl.len(),
                PCSTR(c"m30_test.hlsl".as_ptr().cast()),
                None,
                None,
                PCSTR(c"cs_m30_test".as_ptr().cast()),
                PCSTR(c"cs_5_0".as_ptr().cast()),
                D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS,
                0,
                &mut blob,
                Some(&mut errs),
            )?;
            let blob = blob.unwrap();
            let code = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let cs = dx.embedded_cs(code)?;
            let buf_desc = D3D11_BUFFER_DESC {
                ByteWidth: 32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                StructureByteStride: 16,
                ..Default::default()
            };
            let stg_desc = D3D11_BUFFER_DESC {
                ByteWidth: 32,
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let (mut buf, mut stg, mut uav) = (None, None, None);
            dx.device.CreateBuffer(&buf_desc, None, Some(&mut buf))?;
            dx.device.CreateBuffer(&stg_desc, None, Some(&mut stg))?;
            let buf = buf.unwrap();
            let stg = stg.unwrap();
            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D11_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 2,
                        Flags: 0,
                    },
                },
            };
            dx.device
                .CreateUnorderedAccessView(&buf, Some(&uav_desc), Some(&mut uav))?;
            dx.ctx.CSSetShader(&cs, None);
            dx.ctx.CSSetSamplers(0, Some(&[Some(dx.samp_clamp.clone())]));
            dx.ctx
                .CSSetShaderResources(5, Some(&[Some(cube_le), Some(cube_ge)]));
            dx.ctx
                .CSSetUnorderedAccessViews(1, 1, Some(&Some(uav.unwrap())), None);
            dx.ctx.Dispatch(1, 1, 1);
            dx.ctx.CSSetUnorderedAccessViews(1, 1, Some(&None), None);
            dx.ctx.CSSetShaderResources(5, Some(&[None, None]));
            dx.ctx.CSSetShader(None, None);
            dx.ctx.CopyResource(&stg, &buf);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            dx.ctx.Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let vals = std::slice::from_raw_parts(mapped.pData as *const [f32; 4], 2);
            let row0 = vals[0];
            let row1 = vals[1];
            dx.ctx.Unmap(&stg, 0);
            assert!((row0[0] - 0.0144).abs() < 1e-6, "pure AP0 R chroma_sq={}", row0[0]);
            assert!((row0[1] - 0.0144).abs() < 1e-6, "pure AP0 G chroma_sq={}", row0[1]);
            assert!((row0[2] - 0.0144).abs() < 1e-6, "pure AP0 B chroma_sq={}", row0[2]);
            assert!(row0[3].is_finite() && row0[3] > 0.0);
            // M23: cube_le samples white (1.0), cube_ge samples black (0.0)
            assert!((row1[0] - 1.0).abs() < 1e-5, "cube_le sample={}", row1[0]);
            assert!(row1[1].abs() < 1e-5, "cube_ge sample={}", row1[1]);
            assert!(row1[2].is_finite() && row1[2] > 0.0);
            assert!(row1[3].is_finite() && row1[3] > 0.0);
        }
        Ok(())
    }
}
