//! Hardware DirectX 11 GPU Skinning + Custom Physics Compute Shader Pipeline.
//!
//! Runs:
//!   - **Pass 1** (optional custom HLSL, e.g. `custom_phys_spring.hlsl`): `t102` (Matrices 64B/bone),
//!     `t120` (IniParams 128x1 float4), `u6` (persistent `PhysState` RWByteAddressBuffer).
//!     Dispatched strictly ONCE per frame!
//!   - **Pass 2** (custom HLSL e.g. `custom_skin4_phys.hlsl` / `world_skin8_phys.hlsl`,
//!     or built-in native 4-bone/8-bone fallback): `t100` (rest vb0 40B/vtx), `t101` (weights 32B or 64B),
//!     `t102` (Matrices), `t103` (PhysMask 16B/vtx), `t104` (PhysState SRV), `t120` (IniParams) ->
//!     `u7` (40B/vtx posed VB bound directly as `D3D11_BIND_VERTEX_BUFFER`, zero readback!).

use crate::dx11::Dx11Renderer;
use crate::motion::RootPose;
use crate::xmath::Mat4;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use windows::Win32::Graphics::Direct3D::D3D11_SRV_DIMENSION_BUFFEREX;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

fn default_phys_state_bytes() -> u32 {
    1536
}
fn default_one_f32() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomPhysConfig {
    pub pass1_hlsl: String,
    #[serde(default = "default_phys_state_bytes")]
    pub phys_state_bytes: u32,
    #[serde(default = "default_one_f32")]
    pub phys_strength: f32,
    #[serde(default = "default_one_f32")]
    pub chest_scale: f32,
    #[serde(default = "default_one_f32")]
    pub glute_scale: f32,
    #[serde(default)]
    pub is_party: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct SkinnedTargetSpec {
    pub key: String,
    pub rest_vb0_path: String,
    pub weights_path: String,
    pub weights_stride: Option<u32>,
    pub phys_mask_path: Option<String>,
    pub pass2_hlsl: Option<String>,
    pub part_id: Option<u32>,
}

struct RawBufSrv {
    buf: ID3D11Buffer,
    srv: ID3D11ShaderResourceView,
    byte_width: u32,
}

struct RawBufRw {
    buf: ID3D11Buffer,
    srv: ID3D11ShaderResourceView,
    uav: ID3D11UnorderedAccessView,
    byte_width: u32,
}

struct IniParamsGpu {
    tex: ID3D11Texture1D,
    srv: ID3D11ShaderResourceView,
}

struct SkinnedTarget {
    rest_vb0_srv: ID3D11ShaderResourceView,
    weights_srv: ID3D11ShaderResourceView,
    phys_mask_srv: Option<ID3D11ShaderResourceView>,
    pass2_cs: ID3D11ComputeShader,
    thread_group_x: u32,
    vertex_count: u32,
    part_id: Option<u32>,
    out_vb0: RawBufRw,
}

pub struct GpuSkinningPipeline {
    ini: IniParamsGpu,
    dummy_raw: RawBufSrv,
    canonical_mats: RawBufSrv,
    part_mats: HashMap<u32, RawBufSrv>,
    pass1_cs: Option<ID3D11ComputeShader>,
    phys_cfg: Option<CustomPhysConfig>,
    phys_state: Option<RawBufRw>,
    targets: Vec<SkinnedTarget>,
}

fn create_raw_srv_buf(device: &ID3D11Device, bytes: &[u8]) -> Result<RawBufSrv> {
    ensure!(
        !bytes.is_empty() && bytes.len() % 4 == 0,
        "Raw SRV buffer byte length {} must be non-zero multiple of 4",
        bytes.len()
    );
    let byte_width = u32::try_from(bytes.len())
        .with_context(|| format!("Raw SRV buffer length {} exceeds u32::MAX", bytes.len()))?;
    unsafe {
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_width,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: bytes.as_ptr() as *const _,
            SysMemPitch: 0,
            SysMemSlicePitch: 0,
        };
        let mut buf = None;
        device.CreateBuffer(&desc, Some(&init), Some(&mut buf))?;
        let buf = buf.unwrap();

        let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                BufferEx: D3D11_BUFFEREX_SRV {
                    FirstElement: 0,
                    NumElements: byte_width / 4,
                    Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
                },
            },
        };
        let mut srv = None;
        device.CreateShaderResourceView(&buf, Some(&srv_desc), Some(&mut srv))?;
        Ok(RawBufSrv {
            buf,
            srv: srv.unwrap(),
            byte_width,
        })
    }
}

fn create_rw_raw_buf(device: &ID3D11Device, byte_width: u32, extra_bind: u32) -> Result<RawBufRw> {
    ensure!(
        byte_width > 0 && byte_width % 4 == 0,
        "RW raw buffer byte length {} must be non-zero multiple of 4",
        byte_width
    );
    let zeros = vec![0u8; byte_width as usize];
    unsafe {
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_width,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32
                | extra_bind,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: zeros.as_ptr() as *const _,
            SysMemPitch: 0,
            SysMemSlicePitch: 0,
        };
        let mut buf = None;
        device.CreateBuffer(&desc, Some(&init), Some(&mut buf))?;
        let buf = buf.unwrap();

        let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                BufferEx: D3D11_BUFFEREX_SRV {
                    FirstElement: 0,
                    NumElements: byte_width / 4,
                    Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
                },
            },
        };
        let mut srv = None;
        device.CreateShaderResourceView(&buf, Some(&srv_desc), Some(&mut srv))?;

        let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D11_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: byte_width / 4,
                    Flags: D3D11_BUFFER_UAV_FLAG_RAW.0 as u32,
                },
            },
        };
        let mut uav = None;
        device.CreateUnorderedAccessView(&buf, Some(&uav_desc), Some(&mut uav))?;

        Ok(RawBufRw {
            buf,
            srv: srv.unwrap(),
            uav: uav.unwrap(),
            byte_width,
        })
    }
}

fn create_ini_params(device: &ID3D11Device) -> Result<IniParamsGpu> {
    let zeros = vec![0.0f32; 128 * 4];
    unsafe {
        let desc = D3D11_TEXTURE1D_DESC {
            Width: 128,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: zeros.as_ptr() as *const _,
            SysMemPitch: (128 * 16) as u32,
            SysMemSlicePitch: (128 * 16) as u32,
        };
        let mut tex = None;
        device.CreateTexture1D(&desc, Some(&init), Some(&mut tex))?;
        let tex = tex.unwrap();
        let mut srv = None;
        device.CreateShaderResourceView(&tex, None, Some(&mut srv))?;
        Ok(IniParamsGpu {
            tex,
            srv: srv.unwrap(),
        })
    }
}

impl IniParamsGpu {
    fn update(&self, ctx: &ID3D11DeviceContext, slots: &[(usize, [f32; 4])]) {
        let mut data = [0.0f32; 128 * 4];
        for &(idx, val) in slots {
            if idx < 128 {
                data[idx * 4..idx * 4 + 4].copy_from_slice(&val);
            }
        }
        unsafe {
            ctx.UpdateSubresource(&self.tex, 0, None, data.as_ptr() as *const _, (128 * 16) as u32, 0);
        }
    }
}

#[allow(dead_code)]
pub fn readback_buffer(
    device: &ID3D11Device,
    ctx: &ID3D11DeviceContext,
    buf: &ID3D11Buffer,
    byte_len: usize,
) -> Result<Vec<u8>> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    unsafe {
        let mut src_desc = D3D11_BUFFER_DESC::default();
        buf.GetDesc(&mut src_desc);
        let byte_len_u32 = u32::try_from(byte_len)
            .with_context(|| format!("readback_buffer byte_len {byte_len} exceeds u32::MAX"))?;
        ensure!(
            byte_len_u32 <= src_desc.ByteWidth,
            "readback_buffer byte_len ({byte_len_u32}) exceeds source buffer ByteWidth ({})",
            src_desc.ByteWidth
        );
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_len_u32,
            Usage: D3D11_USAGE_STAGING,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            ..Default::default()
        };
        let mut stg = None;
        device.CreateBuffer(&desc, None, Some(&mut stg))?;
        let stg = stg.unwrap();
        let src_box = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: byte_len_u32,
            bottom: 1,
            back: 1,
        };
        ctx.CopySubresourceRegion(&stg, 0, 0, 0, 0, buf, 0, Some(&src_box));
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        ctx.Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let out = std::slice::from_raw_parts(mapped.pData as *const u8, byte_len).to_vec();
        ctx.Unmap(&stg, 0);
        Ok(out)
    }
}

impl GpuSkinningPipeline {
    pub fn new(
        dx: &mut Dx11Renderer,
        canonical_bone_count: usize,
        part_bone_counts: &[(u32, usize)],
        phys_cfg: Option<CustomPhysConfig>,
        target_specs: &[SkinnedTargetSpec],
    ) -> Result<Self> {
        ensure!(canonical_bone_count > 0, "canonical_bone_count must be > 0");
        let ini = create_ini_params(&dx.device)?;
        let dummy_raw = create_raw_srv_buf(&dx.device, &[0u8; 64])?;

        let ident_bytes = Mat4::to_bytes_le(&vec![Mat4::identity(); canonical_bone_count]);
        let canonical_mats = create_raw_srv_buf(&dx.device, &ident_bytes)?;

        let mut part_mats = HashMap::new();
        for &(pid, bc) in part_bone_counts {
            ensure!(bc > 0, "Part {pid} bone_count must be > 0");
            let pb = Mat4::to_bytes_le(&vec![Mat4::identity(); bc]);
            part_mats.insert(pid, create_raw_srv_buf(&dx.device, &pb)?);
        }

        let (pass1_cs, phys_state) = if let Some(ref cfg) = phys_cfg {
            let cs = dx.load_cs_hlsl(Path::new(&cfg.pass1_hlsl))?;
            let state_bytes = cfg.phys_state_bytes.max(576);
            ensure!(
                state_bytes % 16 == 0,
                "phys_state_bytes ({state_bytes}) must be a multiple of 16"
            );
            let rw = create_rw_raw_buf(&dx.device, state_bytes, 0)?;
            (Some(cs), Some(rw))
        } else {
            (None, None)
        };

        let mut skin4_cs: Option<ID3D11ComputeShader> = None;
        let mut skin8_cs: Option<ID3D11ComputeShader> = None;
        let mut targets = Vec::with_capacity(target_specs.len());

        for spec in target_specs {
            if let Some(pid) = spec.part_id {
                ensure!(
                    part_mats.contains_key(&pid),
                    "Skinned target '{}': unknown skin_part_id {pid} (not defined in rig.parts)",
                    spec.key
                );
            }

            let vb0_bytes = fs::read(&spec.rest_vb0_path)
                .with_context(|| format!("read skin rest_vb0 {}", spec.rest_vb0_path))?;
            ensure!(
                !vb0_bytes.is_empty() && vb0_bytes.len() % 40 == 0,
                "Skinned target '{}': rest_vb0 size {} must be non-zero multiple of 40",
                spec.key,
                vb0_bytes.len()
            );
            let vb0_byte_width = u32::try_from(vb0_bytes.len())
                .with_context(|| format!("Skinned target '{}': rest_vb0 exceeds u32::MAX", spec.key))?;
            let vertex_count = vb0_byte_width / 40;

            let weights_bytes = fs::read(&spec.weights_path)
                .with_context(|| format!("read skin weights {}", spec.weights_path))?;
            let stride = match spec.weights_stride {
                Some(s) => s,
                None => {
                    if weights_bytes.len() == (vertex_count as usize) * 32 {
                        32
                    } else if weights_bytes.len() == (vertex_count as usize) * 64 {
                        64
                    } else {
                        bail!(
                            "Skinned target '{}': cannot infer weights stride ({} B for {} verts)",
                            spec.key,
                            weights_bytes.len(),
                            vertex_count
                        );
                    }
                }
            };
            ensure!(
                stride == 32 || stride == 64,
                "Skinned target '{}': weights_stride must be 32 or 64 (got {stride})",
                spec.key
            );
            let expected_weights_bytes = (vertex_count as usize)
                .checked_mul(stride as usize)
                .context("weights buffer size overflow")?;
            ensure!(
                weights_bytes.len() == expected_weights_bytes,
                "Skinned target '{}': weights buffer size {} B must exactly equal {} verts * {stride} B ({expected_weights_bytes} B)",
                spec.key,
                weights_bytes.len(),
                vertex_count
            );

            let rest_vb0 = create_raw_srv_buf(&dx.device, &vb0_bytes)?;
            let weights = create_raw_srv_buf(&dx.device, &weights_bytes)?;
            let phys_mask_srv = match spec.phys_mask_path.as_deref() {
                Some(p) if !p.trim().is_empty() => {
                    let mb = fs::read(p).with_context(|| format!("read skin phys_mask {p}"))?;
                    let expected_mask_bytes = (vertex_count as usize)
                        .checked_mul(16)
                        .context("phys_mask size overflow")?;
                    ensure!(
                        mb.len() == expected_mask_bytes,
                        "Skinned target '{}': phys_mask '{}' size {} B must equal {} verts * 16 B ({expected_mask_bytes} B)",
                        spec.key,
                        p,
                        mb.len(),
                        vertex_count
                    );
                    Some(create_raw_srv_buf(&dx.device, &mb)?.srv)
                }
                _ => None,
            };

            let reflect_tg_x = |dxbc: &[u8]| -> u32 {
                crate::shex::reflect_cs_thread_group(dxbc)
                    .map(|[x, _, _]| x)
                    .filter(|&x| x > 0)
                    .unwrap_or(64)
            };
            let (pass2_cs, thread_group_x) = if let Some(ref hlsl) = spec.pass2_hlsl {
                let (cs, dxbc) = dx.load_cs_hlsl_with_code(Path::new(hlsl))?;
                (cs, reflect_tg_x(&dxbc))
            } else if stride == 32 {
                let cso: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/skin4.cso"));
                if skin4_cs.is_none() {
                    skin4_cs = Some(dx.embedded_cs(cso)?);
                }
                (skin4_cs.as_ref().unwrap().clone(), reflect_tg_x(cso))
            } else {
                let cso: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/skin8.cso"));
                if skin8_cs.is_none() {
                    skin8_cs = Some(dx.embedded_cs(cso)?);
                }
                (skin8_cs.as_ref().unwrap().clone(), reflect_tg_x(cso))
            };

            let tg = thread_group_x.max(1) as u64;
            let groups_x = ((vertex_count as u64) + tg - 1) / tg;
            ensure!(
                groups_x <= 65535,
                "Skinned target '{}': {} verts with numthreads={tg} requires {groups_x} groups (D3D11 max 65535)",
                spec.key,
                vertex_count
            );

            let out_vb0 = create_rw_raw_buf(
                &dx.device,
                vb0_byte_width,
                D3D11_BIND_VERTEX_BUFFER.0 as u32,
            )?;

            targets.push(SkinnedTarget {
                rest_vb0_srv: rest_vb0.srv,
                weights_srv: weights.srv,
                phys_mask_srv,
                pass2_cs,
                thread_group_x,
                vertex_count,
                part_id: spec.part_id,
                out_vb0,
            });
        }

        Ok(Self {
            ini,
            dummy_raw,
            canonical_mats,
            part_mats,
            pass1_cs,
            phys_cfg,
            phys_state,
            targets,
        })
    }

    pub fn output_vb0(&self, target_idx: usize) -> &ID3D11Buffer {
        &self.targets[target_idx].out_vb0.buf
    }

    #[allow(dead_code)]
    pub fn target_vertex_count(&self, target_idx: usize) -> u32 {
        self.targets[target_idx].vertex_count
    }

    /// Zero-clear the persistent Pass-1 physics state buffer (if present), restoring it to the
    /// pristine all-zero state created by [`GpuSkinningPipeline::new`].
    pub fn reset_physics_state(&self, dx: &Dx11Renderer) {
        if let Some(ref ps) = self.phys_state {
            let zeros = vec![0u8; ps.byte_width as usize];
            unsafe {
                dx.ctx.UpdateSubresource(
                    &ps.buf,
                    0,
                    None,
                    zeros.as_ptr() as *const _,
                    0,
                    0,
                );
            }
        }
    }

    #[cfg(test)]
    fn readback_phys_state(&self, dx: &Dx11Renderer) -> Result<Option<Vec<u8>>> {
        self.phys_state
            .as_ref()
            .map(|ps| readback_buffer(&dx.device, &dx.ctx, &ps.buf, ps.byte_width as usize))
            .transpose()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_gpu_frame(
        &mut self,
        dx: &Dx11Renderer,
        canonical_palette: &[Mat4],
        part_palettes: &HashMap<u32, Vec<Mat4>>,
        dt: f32,
        reset: bool,
        root: &RootPose,
        is_party_default: bool,
        phys_strength_override: Option<f32>,
    ) -> Result<()> {
        let can_bytes = Mat4::to_bytes_le(canonical_palette);
        ensure!(
            can_bytes.len() as u32 == self.canonical_mats.byte_width,
            "Canonical palette size mismatch: {} B vs {} B",
            can_bytes.len(),
            self.canonical_mats.byte_width
        );
        unsafe {
            dx.ctx.UpdateSubresource(
                &self.canonical_mats.buf,
                0,
                None,
                can_bytes.as_ptr() as *const _,
                0,
                0,
            );
        }
        for (&pid, mats) in part_palettes {
            if let Some(pb) = self.part_mats.get(&pid) {
                let bytes = Mat4::to_bytes_le(mats);
                ensure!(
                    bytes.len() as u32 == pb.byte_width,
                    "Part {pid} palette size mismatch: {} B vs {} B",
                    bytes.len(),
                    pb.byte_width
                );
                unsafe {
                    dx.ctx
                        .UpdateSubresource(&pb.buf, 0, None, bytes.as_ptr() as *const _, 0, 0);
                }
            }
        }

        let (chest_scale, glute_scale, phys_strength, is_party) = match &self.phys_cfg {
            Some(c) => (
                c.chest_scale,
                c.glute_scale,
                phys_strength_override.unwrap_or(c.phys_strength),
                c.is_party.unwrap_or(is_party_default),
            ),
            None => (1.0, 1.0, phys_strength_override.unwrap_or(0.0), is_party_default),
        };
        let wp = root.world_pos.to_f32_arr();
        let fac = root.facing_xz();
        self.ini.update(
            &dx.ctx,
            &[
                (
                    89,
                    [
                        dt.clamp(0.0005, 0.25),
                        if reset { 1.0 } else { 0.0 },
                        chest_scale,
                        phys_strength,
                    ],
                ),
                (90, [wp[0], wp[1], wp[2], glute_scale]),
                (
                    91,
                    [
                        fac[0],
                        fac[1],
                        if root.cb1_valid { 1.0 } else { 0.0 },
                        if is_party { 1.0 } else { 0.0 },
                    ],
                ),
            ],
        );

        // Pre-validate part matrix lookups and dispatch counts before binding any CS state.
        let mut target_dispatches: Vec<(ID3D11ShaderResourceView, u32)> =
            Vec::with_capacity(self.targets.len());
        for tgt in &self.targets {
            let mat_srv = match tgt.part_id {
                Some(pid) => self
                    .part_mats
                    .get(&pid)
                    .with_context(|| format!("Unknown skin_part_id {pid} in step_gpu_frame"))?
                    .srv
                    .clone(),
                None => self.canonical_mats.srv.clone(),
            };
            let tg = tgt.thread_group_x.max(1) as u64;
            let groups_x = ((tgt.vertex_count as u64) + tg - 1) / tg;
            ensure!(
                groups_x <= 65535,
                "Skinned target ({} verts, numthreads={tg}) exceeds D3D11 max 65535 threadgroups",
                tgt.vertex_count
            );
            target_dispatches.push((mat_srv, groups_x as u32));
        }

        unsafe {
            // Unbind any IA vertex buffers before binding u7 as UAV to prevent D3D11 R/W hazards!
            let empty_vbs: [Option<ID3D11Buffer>; 4] = [None, None, None, None];
            let zero_u32 = [0u32; 4];
            dx.ctx.IASetVertexBuffers(
                0,
                4,
                Some(empty_vbs.as_ptr()),
                Some(zero_u32.as_ptr()),
                Some(zero_u32.as_ptr()),
            );

            // Pass 1: Custom Physics Spring-Rig Integrator (strictly 1x/frame!)
            if let (Some(ref p1), Some(ref ps)) = (&self.pass1_cs, &self.phys_state) {
                // Hard-zero persistent Pass-1 state whenever `reset == true` so pre-sampled or
                // prior-frame state can never leak into frame 0 even if a custom Pass-1 shader
                // skips clearing auxiliary fields.
                if reset {
                    self.reset_physics_state(dx);
                }
                dx.ctx.CSSetShader(p1, None);
                dx.ctx
                    .CSSetShaderResources(102, Some(&[Some(self.canonical_mats.srv.clone())]));
                dx.ctx
                    .CSSetShaderResources(120, Some(&[Some(self.ini.srv.clone())]));
                dx.ctx
                    .CSSetUnorderedAccessViews(6, 1, Some(&Some(ps.uav.clone())), None);
                dx.ctx.Dispatch(1, 1, 1);
                // Must unbind u6 BEFORE Pass 2 binds PhysState SRV at t104!
                dx.ctx.CSSetUnorderedAccessViews(6, 1, Some(&None), None);
            }

            // Pass 2: GPU Skinning (+ Custom Physics application when shader reads t103/t104)
            let state_srv = self
                .phys_state
                .as_ref()
                .map(|s| s.srv.clone())
                .unwrap_or_else(|| self.dummy_raw.srv.clone());

            dx.ctx
                .CSSetShaderResources(120, Some(&[Some(self.ini.srv.clone())]));
            for (tgt, (mat_srv, groups_x)) in self.targets.iter().zip(target_dispatches) {
                let mask_srv = tgt
                    .phys_mask_srv
                    .clone()
                    .unwrap_or_else(|| self.dummy_raw.srv.clone());

                let srvs = [
                    Some(tgt.rest_vb0_srv.clone()), // t100
                    Some(tgt.weights_srv.clone()),  // t101
                    Some(mat_srv),                  // t102
                    Some(mask_srv),                 // t103
                    Some(state_srv.clone()),        // t104
                ];
                dx.ctx.CSSetShader(&tgt.pass2_cs, None);
                dx.ctx.CSSetShaderResources(100, Some(&srvs));
                dx.ctx
                    .CSSetUnorderedAccessViews(7, 1, Some(&Some(tgt.out_vb0.uav.clone())), None);
                dx.ctx.Dispatch(groups_x, 1, 1);
                dx.ctx.CSSetUnorderedAccessViews(7, 1, Some(&None), None);
            }

            // Cleanly unbind all CS slots so VB0 binds cleanly in IA without hazard
            let empty_5: [Option<ID3D11ShaderResourceView>; 5] = [None, None, None, None, None];
            let empty_1: [Option<ID3D11ShaderResourceView>; 1] = [None];
            dx.ctx.CSSetShaderResources(100, Some(&empty_5));
            dx.ctx.CSSetShaderResources(120, Some(&empty_1));
            dx.ctx.CSSetShader(None, None);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xmath::Vec3;
    use std::path::PathBuf;

    fn temp_bin(name: &str, bytes: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "apmi_skin_test_{}_{}",
            std::process::id(),
            name
        ));
        fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn gpu_skin4_and_skin8_match_cpu_reference() {
        let mut dx = Dx11Renderer::new().expect("D3D11 hardware device");
        let n_v = 4usize;
        let mut vb0 = Vec::with_capacity(n_v * 40);
        let verts = [
            ([0.1f32, 1.2, 0.05], [0.0f32, 0.0, 1.0], [1.0f32, 0.0, 0.0, -1.0]),
            ([-0.2, 0.9, -0.04], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
            ([0.05, 1.4, 0.02], [0.6, 0.8, 0.0], [0.0, 0.0, -1.0, -1.0]),
            ([-0.08, 1.25, 0.10], [-0.5, 0.3, 0.81], [0.8, 0.2, 0.56, 1.0]),
        ];
        for (p, n, t) in verts {
            for v in p.into_iter().chain(n).chain(t) {
                vb0.extend_from_slice(&v.to_le_bytes());
            }
        }

        let m0 = Mat4::rot_about_pivot(Vec3::new(0.0, 1.0, 0.0), 0.45, Vec3::new(0.0, 1.0, 0.0));
        let m1 = Mat4::rot_about_pivot(Vec3::new(1.0, 0.0, 0.0), -0.35, Vec3::new(0.0, 1.2, 0.0));
        let mats = vec![m0, m1];

        // 4-bone weights (32 B/vtx)
        let mut w4 = Vec::with_capacity(n_v * 32);
        let mut w8 = Vec::with_capacity(n_v * 64);
        for i in 0..n_v {
            let a = (i as f32 + 1.0) / 5.0;
            let b = 1.0 - a;
            for f in [a, b, 0.0f32, 0.0] {
                w4.extend_from_slice(&f.to_le_bytes());
            }
            for u in [0u32, 1, 0, 0] {
                w4.extend_from_slice(&u.to_le_bytes());
            }
            for f in [a * 0.5, b, a * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0f32] {
                w8.extend_from_slice(&f.to_le_bytes());
            }
            for u in [0u32, 1, 0, 0, 0, 0, 0, 0] {
                w8.extend_from_slice(&u.to_le_bytes());
            }
        }

        let p_vb0 = temp_bin("vb0.buf", &vb0);
        let p_w4 = temp_bin("w4.buf", &w4);
        let p_w8 = temp_bin("w8.buf", &w8);

        let specs = vec![
            SkinnedTargetSpec {
                key: "t4".into(),
                rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
                weights_path: p_w4.to_string_lossy().into_owned(),
                weights_stride: Some(32),
                phys_mask_path: None,
                pass2_hlsl: None,
                part_id: None,
            },
            SkinnedTargetSpec {
                key: "t8".into(),
                rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
                weights_path: p_w8.to_string_lossy().into_owned(),
                weights_stride: Some(64),
                phys_mask_path: None,
                pass2_hlsl: None,
                part_id: None,
            },
        ];

        let mut pipe = GpuSkinningPipeline::new(&mut dx, 2, &[], None, &specs).unwrap();
        pipe.step_gpu_frame(
            &dx,
            &mats,
            &HashMap::new(),
            1.0 / 60.0,
            true,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();

        let out4 = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), vb0.len()).unwrap();
        let out8 = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(1), vb0.len()).unwrap();

        for (i, (p, n, t)) in verts.iter().enumerate() {
            let a = (i as f64 + 1.0) / 5.0;
            let b = 1.0 - a;
            let pv = Vec3::from_f32_arr(*p);
            let nv = Vec3::from_f32_arr(*n);
            let tv = Vec3::new(t[0] as f64, t[1] as f64, t[2] as f64);
            let exp_p = m0.transform_point(pv).mul_scalar(a).add(m1.transform_point(pv).mul_scalar(b));
            let raw_n = m0.transform_dir(nv).mul_scalar(a).add(m1.transform_dir(nv).mul_scalar(b));
            let raw_t = m0.transform_dir(tv).mul_scalar(a).add(m1.transform_dir(tv).mul_scalar(b));
            let exp_n = if raw_n.len() > 1e-6 { raw_n.normalize_or(raw_n) } else { raw_n };
            let exp_t = if raw_t.len() > 1e-6 { raw_t.normalize_or(raw_t) } else { raw_t };

            for out in [&out4, &out8] {
                let off = i * 40;
                let rf = |k: usize| {
                    f32::from_le_bytes([
                        out[off + k * 4],
                        out[off + k * 4 + 1],
                        out[off + k * 4 + 2],
                        out[off + k * 4 + 3],
                    ]) as f64
                };
                assert!((rf(0) - exp_p.0[0]).abs() < 1e-5);
                assert!((rf(1) - exp_p.0[1]).abs() < 1e-5);
                assert!((rf(2) - exp_p.0[2]).abs() < 1e-5);
                assert!((rf(3) - exp_n.0[0]).abs() < 1e-5);
                assert!((rf(4) - exp_n.0[1]).abs() < 1e-5);
                assert!((rf(5) - exp_n.0[2]).abs() < 1e-5);
                assert!((rf(6) - exp_t.0[0]).abs() < 1e-5);
                assert!((rf(7) - exp_t.0[1]).abs() < 1e-5);
                assert!((rf(8) - exp_t.0[2]).abs() < 1e-5);
                assert_eq!(rf(9) as f32, t[3]);
            }
        }

        // Partial readback via CopySubresourceRegion and bounds rejection.
        let head40 = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), 40).unwrap();
        assert_eq!(head40, out4[..40]);
        assert!(readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), vb0.len() + 4).is_err());

        // Validation guards: unknown skin_part_id, mismatched weights_stride, bad phys_mask size.
        let bad_part = vec![SkinnedTargetSpec {
            part_id: Some(99),
            ..specs[0].clone()
        }];
        assert!(GpuSkinningPipeline::new(&mut dx, 2, &[], None, &bad_part).is_err());

        let bad_stride = vec![SkinnedTargetSpec {
            weights_stride: Some(32),
            ..specs[1].clone()
        }];
        assert!(GpuSkinningPipeline::new(&mut dx, 2, &[], None, &bad_stride).is_err());

        let p_bad_mask = temp_bin("bad_mask.buf", &[0u8; 16]); // 16B != 4 verts * 16B
        let bad_mask = vec![SkinnedTargetSpec {
            phys_mask_path: Some(p_bad_mask.to_string_lossy().into_owned()),
            ..specs[0].clone()
        }];
        assert!(GpuSkinningPipeline::new(&mut dx, 2, &[], None, &bad_mask).is_err());

        let _ = fs::remove_file(p_vb0);
        let _ = fs::remove_file(p_w4);
        let _ = fs::remove_file(p_w8);
        let _ = fs::remove_file(p_bad_mask);
    }

    #[test]
    fn gpu_skin4_and_skin8_renormalize_position_when_invalid_influences_dropped() {
        // M08/CB-10 regression: dropping an OOB or NaN bone influence must divide `pp` by
        // surviving `wSum` so vertices do not shrink toward the origin.
        let mut dx = Dx11Renderer::new().expect("D3D11 hardware device");
        let mut vb0 = Vec::with_capacity(40);
        for v in [2.0f32, -1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0] {
            vb0.extend_from_slice(&v.to_le_bytes());
        }
        let mats = vec![Mat4::identity(), Mat4::translation(Vec3::new(10.0, 0.0, 0.0))];

        // 4-bone: w=[0.5, 0.5, NaN, 0], b=[0, 99(OOB), 1, 0] -> only bone 0 survives (wSum=0.5).
        let mut w4 = Vec::with_capacity(32);
        for f in [0.5f32, 0.5, f32::NAN, 0.0] {
            w4.extend_from_slice(&f.to_le_bytes());
        }
        for u in [0u32, 99, 1, 0] {
            w4.extend_from_slice(&u.to_le_bytes());
        }

        // 8-bone: w=[0.25, 0.5(OOB), 0.25(Inf), ...], b=[1, 77, 0, ...] -> only bone 1 survives (wSum=0.25).
        let mut w8 = Vec::with_capacity(64);
        for f in [0.25f32, 0.5, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0] {
            w8.extend_from_slice(&f.to_le_bytes());
        }
        for u in [1u32, 77, 0, 0, 0, 0, 0, 0] {
            w8.extend_from_slice(&u.to_le_bytes());
        }

        let p_vb0 = temp_bin("m08_vb0.buf", &vb0);
        let p_w4 = temp_bin("m08_w4.buf", &w4);
        let p_w8 = temp_bin("m08_w8.buf", &w8);
        let specs = vec![
            SkinnedTargetSpec {
                key: "m08_4".into(),
                rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
                weights_path: p_w4.to_string_lossy().into_owned(),
                weights_stride: Some(32),
                phys_mask_path: None,
                pass2_hlsl: None,
                part_id: None,
            },
            SkinnedTargetSpec {
                key: "m08_8".into(),
                rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
                weights_path: p_w8.to_string_lossy().into_owned(),
                weights_stride: Some(64),
                phys_mask_path: None,
                pass2_hlsl: None,
                part_id: None,
            },
        ];

        let mut pipe = GpuSkinningPipeline::new(&mut dx, 2, &[], None, &specs).unwrap();
        pipe.step_gpu_frame(
            &dx,
            &mats,
            &HashMap::new(),
            1.0 / 60.0,
            true,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();

        let out4 = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), 40).unwrap();
        let out8 = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(1), 40).unwrap();
        let pos3 = |b: &[u8]| -> [f32; 3] {
            [
                f32::from_le_bytes(b[0..4].try_into().unwrap()),
                f32::from_le_bytes(b[4..8].try_into().unwrap()),
                f32::from_le_bytes(b[8..12].try_into().unwrap()),
            ]
        };
        let p4 = pos3(&out4);
        assert!(
            (p4[0] - 2.0).abs() < 1e-5 && (p4[1] + 1.0).abs() < 1e-5 && (p4[2] - 0.5).abs() < 1e-5,
            "skin4 shrank vertex on OOB/NaN influence: {p4:?}"
        );
        let p8 = pos3(&out8);
        assert!(
            (p8[0] - 12.0).abs() < 1e-5 && (p8[1] + 1.0).abs() < 1e-5 && (p8[2] - 0.5).abs() < 1e-5,
            "skin8 shrank vertex on OOB/Inf influence: {p8:?}"
        );

        let _ = fs::remove_file(p_vb0);
        let _ = fs::remove_file(p_w4);
        let _ = fs::remove_file(p_w8);
    }

    #[test]
    fn gpu_pass1_and_pass2_custom_hlsl_smoke() {
        let (Ok(p1_str), Ok(p2_str)) = (
            std::env::var("APMI_CUSTOM_PHYS_PASS1_HLSL"),
            std::env::var("APMI_CUSTOM_PHYS_PASS2_HLSL"),
        ) else {
            eprintln!(
                "skipping gpu_pass1_and_pass2_custom_hlsl_smoke: set APMI_CUSTOM_PHYS_PASS1_HLSL and APMI_CUSTOM_PHYS_PASS2_HLSL"
            );
            return;
        };
        let p1 = Path::new(&p1_str);
        let p2 = Path::new(&p2_str);
        if !p1.exists() || !p2.exists() {
            eprintln!(
                "skipping gpu_pass1_and_pass2_custom_hlsl_smoke: missing HLSL file ({} or {})",
                p1.display(),
                p2.display()
            );
            return;
        }
        let mut dx = Dx11Renderer::new().expect("D3D11 hardware device");

        // Single synthetic vertex weighted 100% to bone 2, phys_mask node 0 w=1.0
        let mut vb0 = Vec::with_capacity(40);
        for v in [0.0f32, 1.0, 0.1, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0] {
            vb0.extend_from_slice(&v.to_le_bytes());
        }
        let mut w4 = Vec::with_capacity(32);
        for v in [1.0f32, 0.0, 0.0, 0.0] {
            w4.extend_from_slice(&v.to_le_bytes());
        }
        for u in [2u32, 0, 0, 0] {
            w4.extend_from_slice(&u.to_le_bytes());
        }
        let mut mask = Vec::with_capacity(16);
        // node0=0, w0=65535, w1=0, w23=0, flags=1 (is_chest) | tilt=200<<16
        for u in [0u32, 65535u32, 0u32, (200u32 << 16) | (1u32 << 24)] {
            mask.extend_from_slice(&u.to_le_bytes());
        }

        let p_vb0 = temp_bin("custom_phys_vb0.buf", &vb0);
        let p_w4 = temp_bin("custom_phys_w4.buf", &w4);
        let p_mask = temp_bin("custom_phys_mask.buf", &mask);

        let cfg = CustomPhysConfig {
            pass1_hlsl: p1.to_string_lossy().into_owned(),
            phys_state_bytes: 768,
            phys_strength: 1.0,
            chest_scale: 1.0,
            glute_scale: 1.0,
            is_party: Some(false),
        };
        let specs = vec![SkinnedTargetSpec {
            key: "chest".into(),
            rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
            weights_path: p_w4.to_string_lossy().into_owned(),
            weights_stride: Some(32),
            phys_mask_path: Some(p_mask.to_string_lossy().into_owned()),
            pass2_hlsl: Some(p2.to_string_lossy().into_owned()),
            part_id: None,
        }];
        let mut pipe = GpuSkinningPipeline::new(&mut dx, 16, &[], Some(cfg), &specs).unwrap();
        let mats = vec![Mat4::identity(); 16];

        // Static warmup -> zero drift
        for f in 0..10 {
            pipe.step_gpu_frame(&dx, &mats, &HashMap::new(), 1.0 / 60.0, f == 0, &RootPose::identity(), false, None)
                .unwrap();
        }
        let out_static = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), 40).unwrap();
        let y_static = f32::from_le_bytes([out_static[4], out_static[5], out_static[6], out_static[7]]);
        assert!((y_static - 1.0).abs() < 1e-4, "static drift: {y_static}");

        // Sudden upward jump arc -> landing impact excites real Pass-1 DHO bounce!
        let mut max_dy = 0.0f32;
        for f in 0..30 {
            let u = (f as f64) / 29.0;
            let wy = 4.0 * 0.28 * u * (1.0 - u);
            let root = RootPose {
                world_pos: Vec3::new(0.0, wy, 0.0),
                facing_yaw: 0.0,
                cb1_valid: true,
            };
            pipe.step_gpu_frame(&dx, &mats, &HashMap::new(), 1.0 / 60.0, false, &root, false, None)
                .unwrap();
            let out = readback_buffer(&dx.device, &dx.ctx, pipe.output_vb0(0), 40).unwrap();
            let y = f32::from_le_bytes([out[4], out[5], out[6], out[7]]);
            assert!(y.is_finite());
            max_dy = max_dy.max((y - 1.0).abs());
        }
        assert!(max_dy > 0.0005 && max_dy < 0.02, "Pass-1 jump bounce out of range: {max_dy}");

        let _ = fs::remove_file(p_vb0);
        let _ = fs::remove_file(p_w4);
        let _ = fs::remove_file(p_mask);
    }

    #[test]
    fn gpu_reset_physics_state_clears_persistent_buffer_and_blocks_presample_leak() {
        let mut dx = Dx11Renderer::new().expect("D3D11 hardware device");

        // Synthetic Pass-1 CS that deliberately increments a persistent dispatch counter at byte 0
        // and accumulates dirty state at bytes 4 and 8 WITHOUT clearing them when `reset != 0`.
        // Verifies `reset_physics_state()` and `step_gpu_frame(..., reset=true, ...)` both restore
        // pristine all-zero state so target-frame pre-sampling can never leak into frame 0.
        let pass1_hlsl = r#"
ByteAddressBuffer Matrices : register(t102);
Texture1D<float4> IniParams : register(t120);
RWByteAddressBuffer PhysState : register(u6);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float resetFlag = IniParams.Load(int2(89, 0)).y;
    uint count = PhysState.Load(0);
    PhysState.Store(0, count + 1u);
    uint m00 = Matrices.Load(0);
    PhysState.Store(4, PhysState.Load(4) | m00);
    if (resetFlag < 0.5) {
        PhysState.Store(8, 0xDEAD0001u);
    }
}
"#;
        let mut vb0 = Vec::with_capacity(40);
        for v in [0.1f32, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0] {
            vb0.extend_from_slice(&v.to_le_bytes());
        }
        let mut w4 = Vec::with_capacity(32);
        for v in [1.0f32, 0.0, 0.0, 0.0] {
            w4.extend_from_slice(&v.to_le_bytes());
        }
        for u in [0u32, 0, 0, 0] {
            w4.extend_from_slice(&u.to_le_bytes());
        }

        let p_hlsl = temp_bin("med08_pass1.hlsl", pass1_hlsl.as_bytes());
        let p_vb0 = temp_bin("med08_vb0.buf", &vb0);
        let p_w4 = temp_bin("med08_w4.buf", &w4);

        let cfg = CustomPhysConfig {
            pass1_hlsl: p_hlsl.to_string_lossy().into_owned(),
            phys_state_bytes: 576,
            phys_strength: 1.0,
            chest_scale: 1.0,
            glute_scale: 1.0,
            is_party: Some(false),
        };
        let specs = vec![SkinnedTargetSpec {
            key: "med08".into(),
            rest_vb0_path: p_vb0.to_string_lossy().into_owned(),
            weights_path: p_w4.to_string_lossy().into_owned(),
            weights_stride: Some(32),
            phys_mask_path: None,
            pass2_hlsl: None,
            part_id: None,
        }];

        let mut pipe = GpuSkinningPipeline::new(&mut dx, 1, &[], Some(cfg), &specs).unwrap();
        let read_u32 = |bytes: &[u8], off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };

        // 1. Simulate target-frame pre-sampling + extra step polluting bytes 0, 4, and 8.
        let mut target_mat = Mat4::identity();
        target_mat.r[0][0] = 5.0;
        pipe.step_gpu_frame(
            &dx,
            &[target_mat],
            &HashMap::new(),
            1.0 / 60.0,
            true,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();
        pipe.step_gpu_frame(
            &dx,
            &[target_mat],
            &HashMap::new(),
            1.0 / 60.0,
            false,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();
        let dirty = pipe.readback_phys_state(&dx).unwrap().unwrap();
        assert_eq!(read_u32(&dirty, 0), 2);
        assert_eq!(read_u32(&dirty, 4), 5.0f32.to_bits());
        assert_eq!(read_u32(&dirty, 8), 0xDEAD0001u32);

        // 2. Explicit reset_physics_state() restores pristine all-zero PhysState.
        pipe.reset_physics_state(&dx);
        let cleared = pipe.readback_phys_state(&dx).unwrap().unwrap();
        assert!(
            cleared.iter().all(|&b| b == 0),
            "reset_physics_state left non-zero bytes in PhysState"
        );

        // 3. Frame 0 with reset=true sees pristine zero state (count == 1, no target residue).
        let ident = [Mat4::identity()];
        pipe.step_gpu_frame(
            &dx,
            &ident,
            &HashMap::new(),
            1.0 / 60.0,
            true,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();
        let frame0 = pipe.readback_phys_state(&dx).unwrap().unwrap();
        assert_eq!(read_u32(&frame0, 0), 1);
        assert_eq!(read_u32(&frame0, 4), 1.0f32.to_bits());
        assert_eq!(read_u32(&frame0, 8), 0);

        // 4. Even without an explicit reset_physics_state() call, step_gpu_frame(..., reset=true)
        //    zero-clears prior dirty state before Pass 1 dispatches.
        pipe.step_gpu_frame(
            &dx,
            &[target_mat],
            &HashMap::new(),
            1.0 / 60.0,
            false,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();
        let dirty2 = pipe.readback_phys_state(&dx).unwrap().unwrap();
        assert_eq!(read_u32(&dirty2, 0), 2);
        assert_eq!(read_u32(&dirty2, 8), 0xDEAD0001u32);

        pipe.step_gpu_frame(
            &dx,
            &ident,
            &HashMap::new(),
            1.0 / 60.0,
            true,
            &RootPose::identity(),
            false,
            None,
        )
        .unwrap();
        let reset_direct = pipe.readback_phys_state(&dx).unwrap().unwrap();
        assert_eq!(read_u32(&reset_direct, 0), 1);
        assert_eq!(read_u32(&reset_direct, 4), 1.0f32.to_bits());
        assert_eq!(read_u32(&reset_direct, 8), 0);

        // 5. Pipeline without custom Pass-1 physics handles reset_physics_state cleanly as a no-op.
        let pipe_no_phys = GpuSkinningPipeline::new(&mut dx, 1, &[], None, &specs).unwrap();
        pipe_no_phys.reset_physics_state(&dx);
        assert!(pipe_no_phys.readback_phys_state(&dx).unwrap().is_none());

        let _ = fs::remove_file(p_hlsl);
        let _ = fs::remove_file(p_vb0);
        let _ = fs::remove_file(p_w4);
    }
}
