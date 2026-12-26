use crate::dds::{apply_srgb_override, has_srgb_filename_hint, is_typeless_format, parse_dds_bytes, read_dds};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use windows::core::{Interface, PCSTR, PCWSTR};
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Direct3D::Fxc::{
    D3DCompileFromFile, D3DCOMPILE_OPTIMIZATION_LEVEL3,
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

pub struct Dx11Renderer {
    pub device: ID3D11Device,
    pub ctx: ID3D11DeviceContext,
    pub wic: IWICImagingFactory,
    pub(crate) paths: HashMap<PathBuf, PathBuf>,
    pub tex_cache: HashMap<(PathBuf, Option<bool>), (ID3D11ShaderResourceView, u32, u32)>,
    pub vs_cache: HashMap<PathBuf, (ID3D11VertexShader, Vec<u8>)>,
    pub ps_cache: HashMap<PathBuf, (ID3D11PixelShader, Vec<u8>)>,
    pub cs_cache: HashMap<PathBuf, ID3D11ComputeShader>,
    startup_cs: HashMap<PathBuf, Result<Vec<u8>>>,
    startup_dds: HashMap<PathBuf, Vec<u8>>,
    pub samp_wrap: ID3D11SamplerState,
    pub samp_clamp: ID3D11SamplerState,
    pub samp_cmp_le: ID3D11SamplerState,
    pub samp_cmp_ge: ID3D11SamplerState,
    pub white_srv: ID3D11ShaderResourceView,
    pub black_srv: ID3D11ShaderResourceView,
    pub flat_nrm_srv: ID3D11ShaderResourceView,
    #[allow(dead_code)]
    hdr_sanitize_cs: Option<ID3D11ComputeShader>,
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
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_ANISOTROPIC,
                AddressU: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressV: D3D11_TEXTURE_ADDRESS_WRAP,
                AddressW: D3D11_TEXTURE_ADDRESS_WRAP,
                MipLODBias: mip_lod_bias,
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

    #[allow(dead_code)]
    pub fn create_clamp_sampler_biased(&self, mip_lod_bias: f32) -> Result<ID3D11SamplerState> {
        unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: mip_lod_bias,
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
        let key = (canon.clone(), force_srgb);
        if let Some(cached) = self.tex_cache.get(&key) {
            return Ok(cached.clone());
        }

        let ext = canon
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (srv, width, height) = if ext == "dds" {
            let bytes = match self.startup_dds.remove(&canon) {
                Some(bytes) => bytes,
                None => read_dds(&canon)?,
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
            let misc_flags = if img.is_cube {
                D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32
            } else {
                0
            };

            unsafe {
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
                let subs: Vec<D3D11_SUBRESOURCE_DATA> = img
                    .mips
                    .iter()
                    .map(|m| D3D11_SUBRESOURCE_DATA {
                        pSysMem: m.data.as_ptr() as *const _,
                        SysMemPitch: m.row_pitch,
                        SysMemSlicePitch: m.data.len() as u32,
                    })
                    .collect();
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
                (srv.unwrap(), img.width, img.height)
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
                let srv = if w.min(h) <= 32 {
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
                    srv.unwrap()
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
                    srv
                };
                (srv, w, h)
            }
        };

        let entry = (srv, width, height);
        self.tex_cache.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn load_vs(&mut self, bin_path: &Path) -> Result<(ID3D11VertexShader, Vec<u8>)> {
        let key = self.asset_path(bin_path);
        if let Some(v) = self.vs_cache.get(&key) {
            return Ok(v.clone());
        }
        let code = fs::read(bin_path).with_context(|| format!("read VS {}", bin_path.display()))?;
        unsafe {
            let mut vs = None;
            self.device
                .CreateVertexShader(&code, None, Some(&mut vs))
                .with_context(|| format!("CreateVertexShader {}", bin_path.display()))?;
            let pair = (vs.unwrap(), code);
            self.vs_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    #[allow(dead_code)]
    pub fn load_ps(&mut self, bin_path: &Path) -> Result<ID3D11PixelShader> {
        Ok(self.load_ps_with_code(bin_path)?.0)
    }

    pub fn load_ps_with_code(&mut self, bin_path: &Path) -> Result<(ID3D11PixelShader, Vec<u8>)> {
        let key = self.asset_path(bin_path);
        if let Some(p) = self.ps_cache.get(&key) {
            return Ok(p.clone());
        }
        let code = fs::read(bin_path).with_context(|| format!("read PS {}", bin_path.display()))?;
        unsafe {
            let mut ps = None;
            self.device
                .CreatePixelShader(&code, None, Some(&mut ps))
                .with_context(|| format!("CreatePixelShader {}", bin_path.display()))?;
            let pair = (ps.unwrap(), code);
            self.ps_cache.insert(key, pair.clone());
            Ok(pair)
        }
    }

    pub fn load_cs_hlsl(&mut self, hlsl_path: &Path) -> Result<ID3D11ComputeShader> {
        let canon = self.asset_path(hlsl_path);
        if let Some(c) = self.cs_cache.get(&canon) {
            return Ok(c.clone());
        }
        let bytecode = match self.startup_cs.remove(&canon) {
            Some(compiled) => compiled?,
            None => Self::compile_file(&canon)?,
        };
        let cs = self.embedded_cs(&bytecode)
            .with_context(|| format!("CreateComputeShader {}", hlsl_path.display()))?;
        self.cs_cache.insert(canon, cs.clone());
        Ok(cs)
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
                                remaining = remaining.saturating_sub(data.len() as u64);
                                cache.insert(path, data);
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
                            let res = Self::compile_file(&path);
                            (path, res)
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
                let (path, code) = job
                    .join()
                    .map_err(|_| anyhow!("Shader compiler thread failed"))?;
                dx.startup_cs.insert(path, code);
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
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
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

    /// Execute a 3DMigoto CB-patching Compute Shader directly on the GPU!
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
        let cs = self.load_cs_hlsl(hlsl_path)?;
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
            self.ctx.Dispatch(((n_vec4 as u32) + 63) / 64, 1, 1);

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
    /// replaces NaN RGB with `0.0` (NaN alpha with `1.0`), clamps negatives to `0.0`,
    /// and clamps `+Inf` / `> 65504.0` to `65504.0` (`[0, 1]` for alpha).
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
                    MipLevels: 1,
                    ArraySize: 1,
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

            let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: desc.Format,
                ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
                },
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

    pub(crate) fn embedded_cs(&self, bytecode: &[u8]) -> Result<ID3D11ComputeShader> {
        let mut cs = None;
        unsafe { self.device.CreateComputeShader(bytecode, None, Some(&mut cs))?; }
        Ok(cs.unwrap())
    }

    /// Run Azur Promilia's actual GPU `LutBuilder` (1024x32 FP16) + 6-Mip `Bloom` +
    /// Custom Luminance-Ratio ACES `UberPost` + IEC `linear_to_srgb` pipeline.
    /// `hdr_rgba` is row-major `[r, g, b, fg_mask]` of length `width * height`.
    pub fn run_ingame_post(
        &mut self,
        hdr_rgba: &[[f32; 4]],
        width: u32,
        height: u32,
        params: &IngamePostParams,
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
            self.enqueue_post(&hdr_srv, width, height, params, &stage)?;
            crate::output::read_rgba(self, &stage, width, height)
        }
    }

    pub(crate) fn enqueue_post(
        &mut self, hdr: &ID3D11ShaderResourceView, width: u32, height: u32,
        params: &IngamePostParams, stage: &ID3D11Texture2D,
    ) -> Result<()> {
        if !self.ingame_post.as_ref().is_some_and(|p| p.matches(width, height, params)) {
            self.ingame_post = None;
            self.ingame_post = Some(crate::post::PostPlan::new(self, width, height, params)?);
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
            let raw = img.mips[0].data;
            match img.format {
                DXGI_FORMAT_R16_FLOAT
                | DXGI_FORMAT_R16G16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_FLOAT => {
                    let step = (raw.len() / w).max(2);
                    (0..w)
                        .map(|i| {
                            let off = i * step;
                            f16_bits_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])).clamp(0.0, 1.0)
                        })
                        .collect()
                }
                DXGI_FORMAT_R32_FLOAT
                | DXGI_FORMAT_R32G32_FLOAT
                | DXGI_FORMAT_R32G32B32A32_FLOAT => {
                    let step = (raw.len() / w).max(4);
                    (0..w)
                        .map(|i| {
                            let off = i * step;
                            f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
                                .clamp(0.0, 1.0)
                        })
                        .collect()
                }
                _ => {
                    let step = (raw.len() / w).max(1);
                    (0..w).map(|i| (raw[i * step] as f32) / 255.0).collect()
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
                let stride = w * 4;
                let mut buf = vec![0u8; (stride * h) as usize];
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

    /// Fallback character input layout when FrameAnalysis `.txt` element descriptors are unavailable.
    /// Handles `vb1_stride` 12 (`TEXCOORD0 @0`), 16 (`COLOR@0, UV0 R16G16@4, UV1/2@8`),
    /// 20 (`COLOR@0, UV0 R32G32@4, UV1/2@12`), and 36 (`COLOR@0, UV0@4, UV1@12, UV2@20`).
    pub fn create_character_input_layout(
        &self,
        vs_bytecode: &[u8],
        vb1_stride: u32,
    ) -> Result<ID3D11InputLayout> {
        let (uv0_fmt, uv0_off, uv1_off, uv2_off) = if vb1_stride >= 28 {
            (DXGI_FORMAT_R32G32_FLOAT, 4u32, 12u32, 20u32)
        } else if vb1_stride >= 20 {
            (DXGI_FORMAT_R32G32_FLOAT, 4u32, 12u32, 12u32)
        } else if vb1_stride == 12 {
            (DXGI_FORMAT_R16G16_FLOAT, 0u32, 4u32, 4u32)
        } else {
            (DXGI_FORMAT_R16G16_FLOAT, 4u32, 8u32, 8u32)
        };
        let elems = [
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
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"COLOR\0".as_ptr()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                InputSlot: 1,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 0,
                Format: uv0_fmt,
                InputSlot: 1,
                AlignedByteOffset: uv0_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: uv1_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: uv2_off,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(b"TEXCOORD\0".as_ptr()),
                SemanticIndex: 5,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 3,
                AlignedByteOffset: 0,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ];
        self.create_input_layout_from_descs(vs_bytecode, &elems)
    }
}
