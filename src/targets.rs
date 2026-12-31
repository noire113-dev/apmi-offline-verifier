//! Keep only the most recent scene targets. Every draw pass clears color,
//! depth, and (when active) stencil before use.
use crate::dx11::Dx11Renderer;
use anyhow::Result;
use windows::Win32::Graphics::Direct3D::D3D_SRV_DIMENSION_TEXTURE2D;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DepthFunc {
    #[default]
    GreaterEqual,
    Greater,
    Equal,
    Always,
    LessEqual,
    Less,
}

impl DepthFunc {
    pub fn to_d3d11(self) -> D3D11_COMPARISON_FUNC {
        match self {
            DepthFunc::GreaterEqual => D3D11_COMPARISON_GREATER_EQUAL,
            DepthFunc::Greater => D3D11_COMPARISON_GREATER,
            DepthFunc::Equal => D3D11_COMPARISON_EQUAL,
            DepthFunc::Always => D3D11_COMPARISON_ALWAYS,
            DepthFunc::LessEqual => D3D11_COMPARISON_LESS_EQUAL,
            DepthFunc::Less => D3D11_COMPARISON_LESS,
        }
    }

    #[allow(dead_code)]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "greater_equal" | "greaterequal" | "ge" | "gequal" => Some(DepthFunc::GreaterEqual),
            "greater" | "gt" => Some(DepthFunc::Greater),
            "equal" | "eq" => Some(DepthFunc::Equal),
            "always" => Some(DepthFunc::Always),
            "less_equal" | "lessequal" | "le" | "lequal" => Some(DepthFunc::LessEqual),
            "less" | "lt" => Some(DepthFunc::Less),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn is_reverse_z(self) -> bool {
        match self {
            DepthFunc::LessEqual | DepthFunc::Less => false,
            DepthFunc::GreaterEqual | DepthFunc::Greater | DepthFunc::Equal | DepthFunc::Always => {
                true
            }
        }
    }

    #[allow(dead_code)]
    pub fn default_clear_depth(self) -> f32 {
        if self.is_reverse_z() {
            0.0
        } else {
            1.0
        }
    }
}

#[derive(Clone)]
pub(crate) struct Targets {
    size: (u32, u32, bool, DepthFunc),
    pub rt0_tex: ID3D11Texture2D,
    pub rtv0: ID3D11RenderTargetView,
    pub rt0_srv: ID3D11ShaderResourceView,
    pub ds_tex: ID3D11Texture2D,
    pub dsv: ID3D11DepthStencilView,
    #[allow(dead_code)]
    pub ds_srv: ID3D11ShaderResourceView,
    pub dss: ID3D11DepthStencilState,
}

impl Targets {
    #[allow(dead_code)]
    pub fn acquire(
        dx: &mut Dx11Renderer,
        render_w: u32,
        render_h: u32,
        scene_uses_stencil: bool,
    ) -> Result<Self> {
        Self::acquire_with_depth_func(
            dx,
            render_w,
            render_h,
            scene_uses_stencil,
            DepthFunc::default(),
        )
    }

    pub fn acquire_with_depth_func(
        dx: &mut Dx11Renderer,
        render_w: u32,
        render_h: u32,
        scene_uses_stencil: bool,
        depth_func: DepthFunc,
    ) -> Result<Self> {
        let size = (render_w, render_h, scene_uses_stencil, depth_func);
        if let Some(previous) = &dx.targets {
            if previous.size == size {
                return Ok(previous.clone());
            }
        }
        dx.targets = None;
        unsafe {
            // Single HDR color render target o0 (drops unused o1..o4 MRTs, saving ~256 MB VRAM at 4096^2).
            // Includes UNORDERED_ACCESS so `dx.sanitize_hdr_uav` runs in-place before DLSS!
            let rt0_desc = D3D11_TEXTURE2D_DESC {
                Width: render_w,
                Height: render_h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_RENDER_TARGET.0
                    | D3D11_BIND_SHADER_RESOURCE.0
                    | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
                ..Default::default()
            };
            let mut rt0_tex = None;
            dx.device
                .CreateTexture2D(&rt0_desc, None, Some(&mut rt0_tex))?;
            let rt0_tex = rt0_tex.unwrap();
            let mut rtv0 = None;
            dx.device
                .CreateRenderTargetView(&rt0_tex, None, Some(&mut rtv0))?;
            let rtv0 = rtv0.unwrap();
            let mut rt0_srv = None;
            dx.device
                .CreateShaderResourceView(&rt0_tex, None, Some(&mut rt0_srv))?;
            let rt0_srv = rt0_srv.unwrap();

            // Depth buffer: R32_TYPELESS (D32_FLOAT) by default for 100% DLSS compatibility,
            // or R32G8X24_TYPELESS (D32_FLOAT_S8X24_UINT) when any draw enables stencil (H11).
            let (ds_tex_fmt, dsv_fmt, ds_srv_fmt) = if scene_uses_stencil {
                (
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                    DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                )
            } else {
                (
                    DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_D32_FLOAT,
                    DXGI_FORMAT_R32_FLOAT,
                )
            };
            let ds_desc = D3D11_TEXTURE2D_DESC {
                Width: render_w,
                Height: render_h,
                MipLevels: 1,
                ArraySize: 1,
                Format: ds_tex_fmt,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_DEPTH_STENCIL.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                ..Default::default()
            };
            let mut ds_tex = None;
            dx.device
                .CreateTexture2D(&ds_desc, None, Some(&mut ds_tex))?;
            let ds_tex = ds_tex.unwrap();
            let dsv_desc = D3D11_DEPTH_STENCIL_VIEW_DESC {
                Format: dsv_fmt,
                ViewDimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                Flags: 0,
                Anonymous: D3D11_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_DSV { MipSlice: 0 },
                },
            };
            let mut dsv = None;
            dx.device
                .CreateDepthStencilView(&ds_tex, Some(&dsv_desc), Some(&mut dsv))?;
            let dsv = dsv.unwrap();
            let ds_srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: ds_srv_fmt,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                    },
                },
            };
            let mut ds_srv = None;
            dx.device
                .CreateShaderResourceView(&ds_tex, Some(&ds_srv_desc), Some(&mut ds_srv))?;
            let ds_srv = ds_srv.unwrap();

            let dss_desc = D3D11_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ALL,
                DepthFunc: depth_func.to_d3d11(),
                StencilEnable: false.into(),
                ..Default::default()
            };
            let mut dss = None;
            dx.device
                .CreateDepthStencilState(&dss_desc, Some(&mut dss))?;
            let dss = dss.unwrap();

            let targets = Self {
                size,
                rt0_tex,
                rtv0,
                rt0_srv,
                ds_tex,
                dsv,
                ds_srv,
                dss,
            };
            dx.targets = Some(targets.clone());
            Ok(targets)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_func_reverse_z_and_clear_depth_conventions() {
        assert_eq!(DepthFunc::from_str_opt("greater_equal"), Some(DepthFunc::GreaterEqual));
        assert_eq!(DepthFunc::from_str_opt("greater"), Some(DepthFunc::Greater));
        assert_eq!(DepthFunc::from_str_opt("gt"), Some(DepthFunc::Greater));
        assert_eq!(DepthFunc::from_str_opt("less_equal"), Some(DepthFunc::LessEqual));
        assert_eq!(DepthFunc::from_str_opt("less"), Some(DepthFunc::Less));
        assert_eq!(DepthFunc::from_str_opt("lt"), Some(DepthFunc::Less));

        assert!(DepthFunc::GreaterEqual.is_reverse_z());
        assert!(DepthFunc::Greater.is_reverse_z());
        assert_eq!(DepthFunc::GreaterEqual.default_clear_depth(), 0.0);
        assert_eq!(DepthFunc::Greater.default_clear_depth(), 0.0);

        assert!(!DepthFunc::LessEqual.is_reverse_z());
        assert!(!DepthFunc::Less.is_reverse_z());
        assert_eq!(DepthFunc::LessEqual.default_clear_depth(), 1.0);
        assert_eq!(DepthFunc::Less.default_clear_depth(), 1.0);
    }
}
