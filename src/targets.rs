//! Keep only the most recent scene targets. Every draw pass clears color,
//! depth, and (when active) stencil before use.
use crate::dx11::Dx11Renderer;
use anyhow::Result;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[derive(Clone)]
pub(crate) struct Targets {
    size: (u32, u32, bool),
    pub rt0_tex: ID3D11Texture2D,
    pub rtv0: ID3D11RenderTargetView,
    pub ds_tex: ID3D11Texture2D,
    pub dsv: ID3D11DepthStencilView,
    pub dss: ID3D11DepthStencilState,
}

impl Targets {
    pub fn acquire(
        dx: &mut Dx11Renderer,
        render_w: u32,
        render_h: u32,
        scene_uses_stencil: bool,
    ) -> Result<Self> {
        let size = (render_w, render_h, scene_uses_stencil);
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

            // Depth buffer: R32_TYPELESS (D32_FLOAT) by default for 100% DLSS compatibility,
            // or R32G8X24_TYPELESS (D32_FLOAT_S8X24_UINT) when any draw enables stencil (H11).
            let (ds_tex_fmt, dsv_fmt) = if scene_uses_stencil {
                (
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                    DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                )
            } else {
                (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D32_FLOAT)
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

            let dss_desc = D3D11_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D11_COMPARISON_GREATER_EQUAL,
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
                ds_tex,
                dsv,
                dss,
            };
            dx.targets = Some(targets.clone());
            Ok(targets)
        }
    }
}
