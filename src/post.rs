//! Prebuild the constant part of the in-game post pipeline. A renderer keeps
//! only its last plan, including the fixed LUT and the full bloom pyramid.
use crate::dx11::{Dx11Renderer, IngamePostParams};
use crate::resolve::Target;
use anyhow::Result;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

type Srv = ID3D11ShaderResourceView;

struct Pass {
    shader: ID3D11ComputeShader,
    cb: ID3D11Buffer,
    first: Option<Srv>, // None selects the current frame's HDR texture.
    second: Option<Srv>,
    third: Option<Srv>,
    dest: Target,
    w: u32,
    h: u32,
}

impl Pass {
    fn run(&self, ctx: &ID3D11DeviceContext, hdr: Option<&Srv>) {
        let src = [
            self.first.as_ref().or(hdr).cloned(),
            self.second.clone(),
            self.third.clone(),
        ];
        unsafe {
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.cb.clone())]));
            ctx.CSSetShaderResources(0, Some(&src));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(&Some(self.dest.uav.clone())), None);
            ctx.Dispatch(self.w.div_ceil(8), self.h.div_ceil(8), 1);
            ctx.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        }
    }
}

fn unbind(ctx: &ID3D11DeviceContext) {
    unsafe {
        ctx.CSSetShaderResources(0, Some(&[None, None, None]));
        ctx.CSSetConstantBuffers(0, Some(&[None]));
        ctx.CSSetShader(None, None);
    }
}

fn constant(dx: &Dx11Renderer, floats: &[f32]) -> Result<ID3D11Buffer> {
    let bytes = unsafe {
        std::slice::from_raw_parts(floats.as_ptr().cast::<u8>(), std::mem::size_of_val(floats))
    };
    dx.create_buffer(bytes, D3D11_BIND_CONSTANT_BUFFER, 0)
}

fn curve(dx: &Dx11Renderer, curve: &[[f32; 4]; 128]) -> Result<Srv> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: 128,
        Height: 1,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA {
        pSysMem: curve.as_ptr().cast(),
        SysMemPitch: 128 * 16,
        SysMemSlicePitch: 0,
    };
    let mut tex = None;
    let mut srv = None;
    unsafe {
        dx.device
            .CreateTexture2D(&desc, Some(&init), Some(&mut tex))?;
        dx.device
            .CreateShaderResourceView(&tex.unwrap(), None, Some(&mut srv))?;
    }
    Ok(srv.unwrap())
}

/// Constant buffer payload for `cs_uber_post` (`UberPostCb : register(b0)`).
/// When `transparent_bg` is `true`, `g_uberOut` preserves `resolve.hlsl` subpixel alpha
/// in `a` instead of forcing `1.0f` (`default: false`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UberPostCb {
    pub dims: [f32; 4],
    pub lut_params: [f32; 4],
    pub bloom: [f32; 4],
    pub vignette_color: [f32; 4],
    pub vignette_params: [f32; 4],
    pub final_grade: [f32; 4],
    pub transparent_bg: bool,
}

impl Default for UberPostCb {
    fn default() -> Self {
        Self {
            dims: [0.0; 4],
            lut_params: [1.0 / 1024.0, 1.0 / 32.0, 31.0, 1.0],
            bloom: [0.0; 4],
            vignette_color: [0.0; 4],
            vignette_params: [0.0; 4],
            final_grade: [1.0, 0.0, 0.0, 0.0],
            transparent_bg: false,
        }
    }
}

impl UberPostCb {
    pub fn to_cb_floats(&self) -> [[f32; 4]; 6] {
        let mut final_grade = self.final_grade;
        final_grade[3] = if self.transparent_bg { 1.0 } else { 0.0 };
        [
            self.dims,
            self.lut_params,
            self.bloom,
            self.vignette_color,
            self.vignette_params,
            final_grade,
        ]
    }
}

pub(crate) struct PostPlan {
    params: IngamePostParams,
    transparent_bg: bool,
    passes: Vec<Pass>,
    final_pass: Pass,
    samplers: [Option<ID3D11SamplerState>; 2],
}

impl PostPlan {
    pub fn has_size(&self, width: u32, height: u32) -> bool {
        self.final_pass.w == width && self.final_pass.h == height
    }

    #[allow(dead_code)]
    pub fn matches(&self, width: u32, height: u32, params: &IngamePostParams) -> bool {
        self.matches_with_transparent_bg(width, height, params, false)
    }

    pub fn matches_with_transparent_bg(
        &self,
        width: u32,
        height: u32,
        params: &IngamePostParams,
        transparent_bg: bool,
    ) -> bool {
        self.has_size(width, height)
            && self.transparent_bg == transparent_bg
            && &self.params == params
    }

    #[allow(dead_code)]
    pub fn new(
        dx: &Dx11Renderer,
        width: u32,
        height: u32,
        params: &IngamePostParams,
    ) -> Result<Self> {
        Self::new_with_transparent_bg(dx, width, height, params, false)
    }

    pub fn new_with_transparent_bg(
        dx: &Dx11Renderer,
        width: u32,
        height: u32,
        params: &IngamePostParams,
        transparent_bg: bool,
    ) -> Result<Self> {
        macro_rules! cs {
            ($name:literal) => {
                dx.embedded_cs(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso")))?
            };
        }
        let samplers = [Some(dx.samp_clamp.clone()), Some(dx.samp_wrap.clone())];
        let lut = Pass {
            shader: cs!("cs_lut_builder"),
            cb: constant(dx, params.lut_cb.as_flattened())?,
            first: Some(curve(dx, &params.curves_rgba)?),
            second: Some(curve(dx, &params.curves_hsv)?),
            third: None,
            dest: Target::new(dx, 1024, 32, DXGI_FORMAT_R16G16B16A16_FLOAT)?,
            w: 1024,
            h: 32,
        };
        unsafe {
            dx.ctx.CSSetSamplers(0, Some(&samplers));
        }
        lut.run(&dx.ctx, None);
        unbind(&dx.ctx);

        let intensity = (params.uber_bloom_tint[0] * params.bloom_scale).max(0.0);
        let mut passes = Vec::with_capacity(16);
        let bloom = if intensity > 1e-6 {
            let prefilter = cs!("cs_bloom_prefilter");
            let blur_h = cs!("cs_bloom_blur_h");
            let blur_v = cs!("cs_bloom_blur_v");
            let up = cs!("cs_bloom_upsample");
            let [scatter, clamp_max, threshold, knee] = params.bloom_params;
            let mut add = |shader: &ID3D11ComputeShader,
                           first: Option<Srv>,
                           second: Option<Srv>,
                           w: u32,
                           h: u32,
                           step: [f32; 2],
                           last: f32|
             -> Result<Srv> {
                let dest = Target::new(dx, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT)?;
                let srv = dest.srv.clone();
                let cb = constant(
                    dx,
                    &[
                        w as f32, h as f32, step[0], step[1], scatter, clamp_max, threshold, last,
                    ],
                )?;
                passes.push(Pass {
                    shader: shader.clone(),
                    cb,
                    first,
                    second,
                    third: None,
                    dest,
                    w,
                    h,
                });
                Ok(srv)
            };
            let texel = |w: u32, h: u32| [1.0 / (w as f32), 1.0 / (h as f32)];
            let mut w = (width / 2).max(1);
            let mut h = (height / 2).max(1);
            // `cs_bloom_prefilter` does not read `1/src_w, 1/src_h`; pass explicit premul flag in `.z`.
            let prefilter_flags = [if transparent_bg { 1.0 } else { 0.0 }, 0.0];
            let mut low = add(&prefilter, None, None, w, h, prefilter_flags, knee)?;
            let mut levels = Vec::with_capacity(5);
            while levels.len() < 5 && (w > 4 || h > 4) {
                let nw = (w / 2).max(1);
                let nh = (h / 2).max(1);
                let horiz = add(&blur_h, Some(low.clone()), None, nw, nh, texel(w, h), 0.0)?;
                levels.push((w, h, low));
                low = add(&blur_v, Some(horiz), None, nw, nh, texel(nw, nh), 0.0)?;
                w = nw;
                h = nh;
            }
            for (w, h, high) in levels.into_iter().rev() {
                low = add(&up, Some(high), Some(low), w, h, [0.0, 0.0], 0.0)?;
            }
            low
        } else {
            dx.black_srv.clone()
        };

        let mut tint = params.uber_bloom_tint;
        tint[0] = intensity;
        let dims = [
            width as f32,
            height as f32,
            if params.flip_y { 1.0 } else { 0.0 },
            params.uber_lut_params[3] * params.scene_exposure,
        ];
        let uber_cb = UberPostCb {
            dims,
            lut_params: params.uber_lut_params,
            bloom: tint,
            vignette_color: params.uber_vignette_color,
            vignette_params: params.uber_vignette_params,
            final_grade: params.uber_final_grade,
            transparent_bg,
        };
        let data = uber_cb.to_cb_floats();
        let final_pass = Pass {
            shader: cs!("cs_uber_post"),
            cb: constant(dx, data.as_flattened())?,
            first: None,
            second: Some(bloom),
            third: Some(lut.dest.srv),
            dest: Target::new(dx, width, height, DXGI_FORMAT_R8G8B8A8_UNORM)?,
            w: width,
            h: height,
        };
        Ok(Self {
            params: params.clone(),
            transparent_bg,
            passes,
            final_pass,
            samplers,
        })
    }

    pub fn run(&self, ctx: &ID3D11DeviceContext, hdr: &Srv) -> &ID3D11Texture2D {
        unsafe {
            ctx.CSSetSamplers(0, Some(&self.samplers));
        }
        for pass in &self.passes {
            pass.run(ctx, Some(hdr));
        }
        self.final_pass.run(ctx, Some(hdr));
        unbind(ctx);
        &self.final_pass.dest.tex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uber_post_cb_transparent_bg_defaults_false_and_packs_flag() {
        let mut cb = UberPostCb::default();
        assert!(!cb.transparent_bg);
        cb.final_grade = [1.0, 0.2, -0.1, 99.0];
        assert_eq!(cb.to_cb_floats()[5][3], 0.0);
        cb.transparent_bg = true;
        assert_eq!(cb.to_cb_floats()[5][3], 1.0);
    }
}
