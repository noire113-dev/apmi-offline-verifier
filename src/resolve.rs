//! Per-scene resolve targets. All D3D work stays on the immediate-context
//! thread. Read back only the final RGBA8 and compact HDR statistics when
//! using the in-game post pipeline.
use crate::{dx11::Dx11Renderer, AaMode, SceneSpec};
use anyhow::{ensure, Context, Result};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[cfg(test)]
mod tests;

pub(crate) type Totals = (u64, [f64; 3]);

pub(crate) struct Resolver {
    aa: AaMode,
    w: u32,
    h: u32,
    shader: ID3D11ComputeShader,
    constants: ID3D11Buffer,
    history: Option<ID3D11UnorderedAccessView>,
    color: Target,
    stats: Option<(ID3D11ComputeShader, Target)>,
    readback: Option<ID3D11Texture2D>,
}

pub(crate) struct Target {
    pub tex: ID3D11Texture2D,
    pub srv: ID3D11ShaderResourceView,
    pub uav: ID3D11UnorderedAccessView,
}

impl Target {
    pub fn new(dx: &Dx11Renderer, w: u32, h: u32, format: DXGI_FORMAT) -> Result<Self> {
        let tex = texture(dx, w, h, format, false)?;
        unsafe {
            let mut srv = None;
            let mut uav = None;
            dx.device
                .CreateShaderResourceView(&tex, None, Some(&mut srv))?;
            dx.device
                .CreateUnorderedAccessView(&tex, None, Some(&mut uav))?;
            Ok(Self {
                tex,
                srv: srv.unwrap(),
                uav: uav.unwrap(),
            })
        }
    }
}

pub(crate) fn texture(
    dx: &Dx11Renderer,
    w: u32,
    h: u32,
    format: DXGI_FORMAT,
    staging: bool,
) -> Result<ID3D11Texture2D> {
    let mut desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        Format: format,
        MipLevels: 1,
        ArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    if staging {
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
    } else {
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32;
    }
    let mut tex = None;
    unsafe {
        dx.device.CreateTexture2D(&desc, None, Some(&mut tex))?;
    }
    Ok(tex.unwrap())
}

// A mapping borrows its texture. Unmap on every path, including early returns.
pub(crate) struct Mapped<'a> {
    ctx: &'a ID3D11DeviceContext,
    tex: &'a ID3D11Texture2D,
    data: D3D11_MAPPED_SUBRESOURCE,
}

impl<'a> Mapped<'a> {
    pub fn read(ctx: &'a ID3D11DeviceContext, tex: &'a ID3D11Texture2D) -> Result<Self> {
        let mut data = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            ctx.Map(tex, 0, D3D11_MAP_READ, 0, Some(&mut data))?;
        }
        Ok(Self { ctx, tex, data })
    }

    pub fn pitch(&self) -> usize {
        self.data.RowPitch as usize
    }

    /// Caller must verify the texture is contiguous and contains n bytes.
    pub unsafe fn contiguous_rgba(&self, n: usize) -> &[u8] {
        std::slice::from_raw_parts(self.data.pData.cast::<u8>(), n)
    }

    /// Caller must match the texture's element format, alignment, dimensions and row pitch.
    pub unsafe fn row<T>(&self, y: usize, n: usize) -> &[T] {
        let pitch = self.data.RowPitch as usize;
        debug_assert!(std::mem::size_of::<T>() * n <= pitch);
        std::slice::from_raw_parts(self.data.pData.cast::<u8>().add(y * pitch).cast(), n)
    }
}

impl Drop for Mapped<'_> {
    fn drop(&mut self) {
        unsafe {
            self.ctx.Unmap(self.tex, 0);
        }
    }
}

fn history(dx: &Dx11Renderer, w: u32, h: u32) -> Result<ID3D11UnorderedAccessView> {
    // Accum = 4 binary64 values (two uint4) and one uint coverage count.
    let stride: u32 = 36;
    let pixels = (w as u64)
        .checked_mul(h as u64)
        .context("temporal history pixel count overflow")?;
    let num_elements = u32::try_from(pixels)
        .ok()
        .filter(|&n| n > 0)
        .context("temporal history dimensions invalid or too large")?;
    let byte_width = pixels
        .checked_mul(stride as u64)
        .and_then(|b| u32::try_from(b).ok())
        .context("temporal history too large")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
        ..Default::default()
    };
    let view = D3D11_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
        Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D11_BUFFER_UAV {
                FirstElement: 0,
                NumElements: num_elements,
                Flags: 0,
            },
        },
    };
    let mut buf = None;
    let mut uav = None;
    unsafe {
        dx.device.CreateBuffer(&desc, None, Some(&mut buf))?;
        dx.device
            .CreateUnorderedAccessView(&buf.unwrap(), Some(&view), Some(&mut uav))?;
    }
    Ok(uav.unwrap())
}

fn doubles(dx: &Dx11Renderer, extended: bool) -> bool {
    unsafe {
        let mut ops = D3D11_FEATURE_DATA_DOUBLES::default();
        let supported = dx
            .device
            .CheckFeatureSupport(
                D3D11_FEATURE_DOUBLES,
                std::ptr::addr_of_mut!(ops).cast(),
                std::mem::size_of_val(&ops) as u32,
            )
            .is_ok()
            && ops.DoublePrecisionFloatShaderOps.as_bool();
        if !supported || !extended {
            return supported;
        }
        let mut opt = D3D11_FEATURE_DATA_D3D11_OPTIONS::default();
        dx.device
            .CheckFeatureSupport(
                D3D11_FEATURE_D3D11_OPTIONS,
                std::ptr::addr_of_mut!(opt).cast(),
                std::mem::size_of_val(&opt) as u32,
            )
            .is_ok()
            && opt.ExtendedDoublesShaderInstructions.as_bool()
    }
}

impl Resolver {
    pub fn matches(&self, w: u32, h: u32, aa: AaMode, gpu_post: bool) -> bool {
        (self.w, self.h, self.aa, self.stats.is_some()) == (w, h, aa, gpu_post)
    }

    pub fn acquire(
        dx: &mut Dx11Renderer,
        w: u32,
        h: u32,
        aa: AaMode,
        gpu_post: bool,
    ) -> Result<std::rc::Rc<Self>> {
        if let Some(prev) = &dx.resolver {
            if prev.matches(w, h, aa, gpu_post) {
                return Ok(prev.clone());
            }
        }
        dx.resolver = None;
        let pass = std::rc::Rc::new(Self::new(dx, w, h, aa, gpu_post)?);
        dx.resolver = Some(pass.clone());
        Ok(pass)
    }

    pub fn new(dx: &Dx11Renderer, w: u32, h: u32, aa: AaMode, gpu_post: bool) -> Result<Self> {
        let temporal = aa == AaMode::Taa;
        if temporal || gpu_post {
            ensure!(doubles(dx, temporal), "shader double precision unavailable");
        }
        let code: &[u8] = match aa {
            AaMode::Ssaa2x => include_bytes!(concat!(env!("OUT_DIR"), "/resolve2.cso")),
            AaMode::Ssaa4x => include_bytes!(concat!(env!("OUT_DIR"), "/resolve4.cso")),
            AaMode::Taa => include_bytes!(concat!(env!("OUT_DIR"), "/temporal.cso")),
            _ => include_bytes!(concat!(env!("OUT_DIR"), "/resolve1.cso")),
        };
        let shader = dx.embedded_cs(code)?;
        let color = Target::new(dx, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT)?;
        let (stats, readback) = if gpu_post {
            let (sw, sh) = (w.div_ceil(64) * 16, h.div_ceil(64) * 8);
            let shader =
                dx.embedded_cs(include_bytes!(concat!(env!("OUT_DIR"), "/statistics.cso")))?;
            let out = Target::new(dx, sw, sh, DXGI_FORMAT_R32G32B32A32_UINT)?;
            (Some((shader, out)), None)
        } else {
            (
                None,
                Some(texture(dx, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, true)?),
            )
        };
        Ok(Self {
            aa,
            w,
            h,
            shader,
            color,
            stats,
            readback,
            constants: dx.create_dynamic_cb(48)?,
            history: if temporal {
                Some(history(dx, w, h)?)
            } else {
                None
            },
        })
    }

    pub fn sample(
        &self,
        dx: &Dx11Renderer,
        source: &ID3D11Texture2D,
        scene: &SceneSpec,
        frame: u32,
        samples: u32,
    ) -> Result<()> {
        let clear = scene.clear_color;
        let config: [u32; 12] = [
            clear[0].to_bits(),
            clear[1].to_bits(),
            clear[2].to_bits(),
            scene.exposure.to_bits(),
            self.w,
            self.h,
            frame,
            samples,
            u32::from(scene.transparent_bg),
            0,
            0,
            0,
        ];
        // All eight words are initialized. The shader reads their raw bits.
        dx.update_dynamic_cb(&self.constants, unsafe {
            std::slice::from_raw_parts(config.as_ptr().cast(), std::mem::size_of_val(&config))
        })?;
        unsafe {
            let mut src = None;
            dx.device
                .CreateShaderResourceView(source, None, Some(&mut src))?;
            let ctx = &dx.ctx;
            ctx.OMSetRenderTargets(None, None);
            // Clear all 8 CS UAV slots u0..u7 BEFORE binding `source` as SRV t0 so a prior
            // compute pass (e.g. NGX DLSS writing `dlss_out` via UAV) never triggers a D3D11
            // simultaneous SRV/UAV hazard that silently unbinds t0 to NULL.
            let empty_uavs: [Option<ID3D11UnorderedAccessView>; 8] =
                [None, None, None, None, None, None, None, None];
            ctx.CSSetUnorderedAccessViews(0, 8, Some(empty_uavs.as_ptr()), None);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.constants.clone())]));
            ctx.CSSetShaderResources(0, Some(&[src]));
            let views = [Some(self.color.uav.clone()), None, self.history.clone()];
            ctx.CSSetUnorderedAccessViews(0, 3, Some(views.as_ptr()), None);
            ctx.Dispatch(self.w.div_ceil(8), self.h.div_ceil(8), 1);
            ctx.CSSetUnorderedAccessViews(0, 3, Some([None, None, None].as_ptr()), None);
            ctx.CSSetShaderResources(0, Some(&[None]));
            if frame + 1 == samples {
                if let Some((shader, stats)) = &self.stats {
                    ctx.CSSetShader(shader, None);
                    ctx.CSSetShaderResources(0, Some(&[Some(self.color.srv.clone())]));
                    ctx.CSSetUnorderedAccessViews(1, 1, Some(&Some(stats.uav.clone())), None);
                    ctx.Dispatch(self.w.div_ceil(64), self.h.div_ceil(64), 1);
                    ctx.CSSetUnorderedAccessViews(1, 1, Some(&None), None);
                    ctx.CSSetShaderResources(0, Some(&[None]));
                } else if let Some(readback) = &self.readback {
                    ctx.CopyResource(readback, &self.color.tex);
                }
            }
            ctx.CSSetConstantBuffers(0, Some(&[None]));
            ctx.CSSetShader(None, None);
        }
        Ok(())
    }

    pub fn color_srv(&self) -> ID3D11ShaderResourceView {
        self.color.srv.clone()
    }

    pub fn copy_stats(&self, dx: &Dx11Renderer, dest: &ID3D11Texture2D) -> Result<()> {
        let (_, stats) = self
            .stats
            .as_ref()
            .context("expected GPU statistics target")?;
        unsafe {
            dx.ctx.CopyResource(dest, &stats.tex);
        }
        Ok(())
    }

    pub fn totals(&self, dx: &Dx11Renderer, staging: &ID3D11Texture2D) -> Result<Totals> {
        let map = Mapped::read(&dx.ctx, staging)?;
        let mut count = 0u64;
        let mut sum = [0f64; 3];
        for y in 0..self.h.div_ceil(64) as usize * 8 {
            // Two RGBA32_UINT pixels per tile, low then high words.
            let row = unsafe { map.row::<[u32; 8]>(y, self.w.div_ceil(64) as usize * 8) };
            for pair in row {
                count += u64::from(pair[3]);
                for i in 0..3 {
                    sum[i] += f64::from_bits(u64::from(pair[i]) | (u64::from(pair[i + 4]) << 32));
                }
            }
        }
        Ok((count, sum))
    }

    pub fn pixels(&self, dx: &Dx11Renderer) -> Result<Vec<[f32; 4]>> {
        let staging = self.readback.as_ref().context("expected CPU post target")?;
        let map = Mapped::read(&dx.ctx, staging)?;
        let mut result = Vec::with_capacity((self.w * self.h) as usize);
        for y in 0..self.h as usize {
            result.extend_from_slice(unsafe { map.row::<[f32; 4]>(y, self.w as usize) });
        }
        Ok(result)
    }
}
