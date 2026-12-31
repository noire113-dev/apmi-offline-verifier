//! Fit a built-in still *after* the actual skin shader and spring warm-up.
//! The original orbit, roll and vertical field of view remain authoritative.
use super::{load_o2w, patch_vs_cb1_root};
use crate::dx11::Dx11Renderer;
use crate::motion::RootPose;
use crate::skinning::{readback_buffer, GpuSkinningPipeline};
use crate::xmath::{Mat4, Vec3};
use crate::{patch_cb0_camera, CameraSpec, PreparedDraw};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::D3D11_BUFFER_DESC;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

const FILL: f64 = 0.91;

struct Envelope {
    slope: [f64; 2],
    lo: [f64; 2],
    hi: [f64; 2],
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    z_min: f64,
    z_max: f64,
}
impl Envelope {
    fn new(fov: f32, w: u32, h: u32) -> Self {
        let y = FILL * (0.5 * (fov as f64).to_radians()).tan();
        Self {
            slope: [y * w as f64 / h as f64, y],
            lo: [f64::INFINITY; 2],
            hi: [f64::NEG_INFINITY; 2],
            min_xy: [f64::INFINITY; 2],
            max_xy: [f64::NEG_INFINITY; 2],
            z_min: f64::INFINITY,
            z_max: f64::NEG_INFINITY,
        }
    }
    fn add(&mut self, view: [f64; 3]) {
        // |x - center| <= slope * (eye_z - z) gives two linear bounds.
        // Their tightest feasible solution includes near, off-axis accessories.
        for (i, u) in view[..2].iter().enumerate() {
            self.lo[i] = self.lo[i].min(u - self.slope[i] * view[2]);
            self.hi[i] = self.hi[i].max(u + self.slope[i] * view[2]);
            self.min_xy[i] = self.min_xy[i].min(*u);
            self.max_xy[i] = self.max_xy[i].max(*u);
        }
        self.z_min = self.z_min.min(view[2]);
        self.z_max = self.z_max.max(view[2]);
    }
    fn fit(&self) -> Option<([f64; 3], f64)> {
        if !self.z_min.is_finite() {
            return None;
        }
        let center = [
            (self.hi[0] + self.lo[0]) * 0.5,
            (self.hi[1] + self.lo[1]) * 0.5,
            (self.z_min + self.z_max) * 0.5,
        ];
        let mut eye = self.z_max + 0.08; // near plane is 0.05 m
        for i in 0..2 {
            eye = eye.max((self.hi[i] - self.lo[i]) / (2.0 * self.slope[i]));
        }
        Some((center, eye - center[2]))
    }
    fn fit_ortho(&self, aspect: f64, min_distance: f64) -> Option<([f64; 3], f64, f64)> {
        if !self.z_min.is_finite() {
            return None;
        }
        let center = [
            (self.min_xy[0] + self.max_xy[0]) * 0.5,
            (self.min_xy[1] + self.max_xy[1]) * 0.5,
            (self.z_min + self.z_max) * 0.5,
        ];
        let span_x = (self.max_xy[0] - self.min_xy[0]).max(1e-4);
        let span_y = (self.max_xy[1] - self.min_xy[1]).max(1e-4);
        let ortho_h = (span_y / FILL).max(span_x / (FILL * aspect.max(1e-6)));
        let distance = (self.z_max - center[2] + 0.08).max(min_distance);
        Some((center, distance, ortho_h))
    }
}

fn vec_at(bytes: &[u8], offset: usize) -> Vec3 {
    Vec3(std::array::from_fn(|i| {
        let start = offset + 4 * i;
        f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as f64
    }))
}
fn mask_indices(
    mask: &mut [bool],
    bytes: &[u8],
    wide: bool,
    offset: u32,
    start: u32,
    count: u32,
    base: i32,
) -> Result<()> {
    let width = if wide { 4 } else { 2 };
    let begin = offset as usize + start as usize * width;
    let range = bytes
        .get(begin..begin + count as usize * width)
        .context("pose frame index range exceeds IB")?;
    for b in range.chunks_exact(width) {
        let i = if wide {
            u32::from_le_bytes(b.try_into().unwrap())
        } else {
            u16::from_le_bytes(b.try_into().unwrap()) as u32
        };
        let id = i as i64 + base as i64;
        ensure!(
            id >= 0 && (id as usize) < mask.len(),
            "pose frame index {id} exceeds skinned VB with {} vertices",
            mask.len()
        );
        mask[id as usize] = true;
    }
    Ok(())
}

fn skinned_effective_base_vertex(
    draw_id: &str,
    base_vertex: i32,
    vb0_byte_offset: u32,
) -> Result<i32> {
    ensure!(
        vb0_byte_offset % 40 == 0,
        "Draw {draw_id}: skinned vb0_byte_offset ({vb0_byte_offset}) is not a multiple of 40"
    );
    let vtx_off = i32::try_from(vb0_byte_offset / 40).with_context(|| {
        format!("Draw {draw_id}: skinned vb0_byte_offset ({vb0_byte_offset}) vertex offset overflows i32")
    })?;
    base_vertex.checked_add(vtx_off).with_context(|| {
        format!("Draw {draw_id}: base_vertex ({base_vertex}) + vb0 vertex offset ({vtx_off}) overflow")
    })
}

// Use the same projection basis as patch_cb0_camera, including Dutch roll,
// non-uniform object scale and the vertical-view fallback.
fn basis(d: &PreparedDraw) -> Option<(Mat4, [Vec3; 3])> {
    let model = load_o2w(d.vs_cb1_base.as_deref()?)?;
    if !d.vs_cb0_has_camera {
        return None;
    }
    let cb = d.vs_cb0_base.as_ref()?;
    if cb.len() < 60 * 16 {
        return None;
    }
    Some((model, std::array::from_fn(|j| vec_at(cb, (56 + j) * 16))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum VertexSource {
    Skinned(usize, u32),
    Unskinned(*mut std::ffi::c_void, u32, u32),
}

fn world_target_from_envelope(axes: &[Vec3; 3], center: [f64; 3]) -> Vec3 {
    axes.iter()
        .zip(center)
        .fold(Vec3::zero(), |a, (axis, k)| a.add(axis.mul_scalar(k)))
}

/// Multi-sample bounding envelope collector for built-in pose camera fitting (supports single poses,
/// full `transition_from` start+target envelopes, perspective and `ortho_height` cameras, and
/// returns the fitted `(CameraSpec, ref_cb1)` so `camera_follow_root_y` preserves the fit).
pub(crate) struct BuiltinFrameCollector {
    ref_axes: [Vec3; 3],
    ref_inv: Mat4,
    ref_cb1: Vec<u8>,
    env: Envelope,
    ib_data: HashMap<*mut std::ffi::c_void, Vec<u8>>,
    unskinned_vb_data: HashMap<*mut std::ffi::c_void, Vec<u8>>,
    w: u32,
    h: u32,
}

impl BuiltinFrameCollector {
    pub(crate) fn new(
        draws: &[PreparedDraw],
        targets: &[Option<usize>],
        cam: &CameraSpec,
        w: u32,
        h: u32,
    ) -> Option<Self> {
        // Pick one canonical world-space camera basis (preferring the first skinned draw with a valid
        // vs_cb1/vs_cb0, falling back to any valid draw) so multi-origin draws never mix distinct
        // local origins or receive divergent world camera targets.
        let ref_di = draws
            .iter()
            .zip(targets)
            .position(|(d, tid)| tid.is_some() && d.idx_count > 0 && basis(d).is_some())
            .or_else(|| {
                draws
                    .iter()
                    .position(|d| d.idx_count > 0 && basis(d).is_some())
            })?;
        let (ref_model, ref_axes) = basis(&draws[ref_di])?;
        let ref_inv = ref_model.affine_inverse()?;
        let ref_cb1 = draws[ref_di].vs_cb1_base.as_ref()?.clone();
        Some(Self {
            ref_axes,
            ref_inv,
            ref_cb1,
            env: Envelope::new(cam.fov_deg, w, h),
            ib_data: HashMap::new(),
            unskinned_vb_data: HashMap::new(),
            w,
            h,
        })
    }

    pub(crate) fn accumulate(
        &mut self,
        dx: &Dx11Renderer,
        pipe: &GpuSkinningPipeline,
        targets: &[Option<usize>],
        draws: &[PreparedDraw],
        yaw: Option<&RootPose>,
    ) -> Result<()> {
        let mut masks: HashMap<(VertexSource, Vec<u8>), (Vec<bool>, usize)> = HashMap::new();

        for (di, (d, tid)) in draws.iter().zip(targets).enumerate() {
            if d.idx_count == 0 || basis(d).is_none() {
                continue;
            }
            let (source, vtx_count, effective_base_vertex) = match *tid {
                Some(tid) => {
                    let eff_base = skinned_effective_base_vertex(
                        &d.draw_id,
                        d.base_vertex,
                        d.vb0_byte_offset,
                    )?;
                    (
                        VertexSource::Skinned(tid, d.vb0_byte_offset),
                        pipe.target_vertex_count(tid) as usize,
                        eff_base,
                    )
                }
                None => {
                    if d.vb0_stride < 12 {
                        continue;
                    }
                    let raw_vb = d.vb0.as_raw();
                    let vb_bytes = match self.unskinned_vb_data.entry(raw_vb) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let mut desc = D3D11_BUFFER_DESC::default();
                            unsafe { d.vb0.GetDesc(&mut desc) };
                            let len = desc.ByteWidth as usize;
                            if len < d.vb0_stride as usize {
                                continue;
                            }
                            e.insert(readback_buffer(&dx.device, &dx.ctx, &d.vb0, len)?)
                        }
                    };
                    let usable = vb_bytes.len().saturating_sub(d.vb0_byte_offset as usize);
                    let vc = usable / d.vb0_stride as usize;
                    if vc == 0 {
                        continue;
                    }
                    (
                        VertexSource::Unskinned(raw_vb, d.vb0_stride, d.vb0_byte_offset),
                        vc,
                        d.base_vertex,
                    )
                }
            };

            let bytes = match self.ib_data.entry(d.ib.as_raw()) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let mut desc = D3D11_BUFFER_DESC::default();
                    unsafe { d.ib.GetDesc(&mut desc) };
                    e.insert(readback_buffer(
                        &dx.device,
                        &dx.ctx,
                        &d.ib,
                        desc.ByteWidth as usize,
                    )?)
                }
            };
            // A shared vertex buffer may have different parts, inactive ranges,
            // repeated outline passes, or even different object transforms.
            let cb1 = &d.vs_cb1_base.as_ref().unwrap()[..64];
            let (mask, _) = masks
                .entry((source, cb1.to_vec()))
                .or_insert_with(|| (vec![false; vtx_count], di));
            mask_indices(
                mask,
                bytes,
                d.ib_fmt == DXGI_FORMAT_R32_UINT,
                d.ib_byte_offset,
                d.idx_start,
                d.idx_count,
                effective_base_vertex,
            )?;
        }

        for ((source, cb1), (mask, di)) in masks {
            let (base, _) = basis(&draws[di]).unwrap();
            let transform = yaw
                .and_then(|r| load_o2w(&patch_vs_cb1_root(&cb1, &RootPose::identity(), r)))
                .unwrap_or(base);
            match source {
                VertexSource::Skinned(tid, _vb0_byte_offset) => {
                    let raw = readback_buffer(
                        &dx.device,
                        &dx.ctx,
                        pipe.output_vb0(tid),
                        mask.len() * 40,
                    )?;
                    for (i, &active) in mask.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        let p_world = transform.transform_point(vec_at(&raw, 40 * i));
                        ensure!(
                            p_world.is_finite(),
                            "nonfinite position in skinned target {tid} at vertex {i}"
                        );
                        self.env.add(self.ref_axes.map(|axis| axis.dot(p_world)));
                    }
                }
                VertexSource::Unskinned(raw_vb, stride, byte_offset) => {
                    let raw = &self.unskinned_vb_data[&raw_vb];
                    let stride_usize = stride as usize;
                    let base_off = byte_offset as usize;
                    for (i, &active) in mask.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        let off = base_off + stride_usize * i;
                        if off + 12 > raw.len() {
                            continue;
                        }
                        let p_world = transform.transform_point(vec_at(raw, off));
                        if !p_world.is_finite() {
                            continue;
                        }
                        self.env.add(self.ref_axes.map(|axis| axis.dot(p_world)));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn apply(
        self,
        draws: &mut [PreparedDraw],
        cam: &CameraSpec,
    ) -> Result<Option<(CameraSpec, Vec<u8>)>> {
        let mut view = cam.clone();
        let is_ortho = cam.ortho_height.is_some_and(|oh| oh.is_finite() && oh > 0.0);
        let center = if is_ortho {
            let aspect = (self.w as f64) / (self.h.max(1) as f64);
            let Some((center, distance, ortho_h)) =
                self.env.fit_ortho(aspect, cam.distance as f64)
            else {
                return Ok(None);
            };
            view.distance = distance as f32;
            view.ortho_height = Some(ortho_h as f32);
            center
        } else {
            let Some((center, distance)) = self.env.fit() else {
                return Ok(None);
            };
            view.distance = distance as f32;
            center
        };

        let target_world = world_target_from_envelope(&self.ref_axes, center);
        view.target_local = self.ref_inv.transform_point(target_world).to_f32_arr();

        for d in draws {
            if d.vs_cb0_has_camera {
                if let Some(vs) = &d.vs_cb0_raw {
                    d.vs_cb0_base = Some(patch_cb0_camera(vs, &self.ref_cb1, &view, self.w, self.h)?);
                }
            }
            if d.ps_cb0_has_camera {
                if let Some(ps) = d.ps_cb0_lit.as_ref().or(d.ps_cb0_raw.as_ref()) {
                    let patched = crate::patch_ps_cb0_camera(
                        ps,
                        &self.ref_cb1,
                        &view,
                        self.w,
                        self.h,
                        &d.draw_id,
                        d.light_base,
                    )?;
                    d.ps_cb0_base = Some(patched);
                }
            }
        }
        Ok(Some((view, self.ref_cb1)))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_builtin(
    dx: &Dx11Renderer,
    pipe: &GpuSkinningPipeline,
    targets: &[Option<usize>],
    draws: &mut [PreparedDraw],
    cam: &CameraSpec,
    w: u32,
    h: u32,
    yaw: Option<&RootPose>,
) -> Result<Option<(CameraSpec, Vec<u8>)>> {
    let Some(mut collector) = BuiltinFrameCollector::new(draws, targets, cam, w, h) else {
        return Ok(None);
    };
    collector.accumulate(dx, pipe, targets, draws, yaw)?;
    collector.apply(draws, cam)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn perspective_bounds_hold_for_near_extremes_and_portrait() {
        let pts = [
            [-1.8, 0.1, 0.95],
            [0.8, 1.2, -1.4],
            [0.3, -1.2, 0.9],
            [0.0, 0.0, 1.2],
        ];
        for (w, h) in [(1080, 1920), (1600, 900), (900, 900)] {
            let mut e = Envelope::new(37., w, h);
            assert!(e.fit().is_none());
            for p in pts {
                e.add(p);
            }
            let (c, d) = e.fit().unwrap();
            let mut max: f64 = 0.;
            for p in pts {
                let z = c[2] + d - p[2];
                assert!(z > 0.05);
                for i in 0..2 {
                    max = max.max((p[i] - c[i]).abs() / (e.slope[i] * z));
                }
            }
            assert!((max - 1.).abs() < 1e-9);
        }
    }
    #[test]
    fn only_drawn_indices_in_both_formats() {
        let mut m = vec![false; 7];
        mask_indices(
            &mut m,
            &[99, 0, 98, 0, 1, 0, 4, 0, 99, 0],
            false,
            2,
            1,
            2,
            1,
        )
        .unwrap();
        mask_indices(&mut m, &[99, 0, 0, 0, 7, 0, 0, 0], true, 0, 1, 1, -1).unwrap();
        assert_eq!(m, vec![false, false, true, false, false, true, true]);
        assert!(mask_indices(&mut m, &[1, 0], false, 0, 0, 1, -2).is_err());
        assert!(mask_indices(&mut m, &[1, 0], true, 0, 0, 1, 0).is_err());
    }

    #[test]
    fn world_space_envelope_unifies_multi_origin_draws() {
        let axes = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let m0 = Mat4::translation(Vec3::new(10.0, 0.0, 0.0));
        let m1 = Mat4::translation(Vec3::new(12.0, 0.0, 0.0));
        let mut env = Envelope::new(35.0, 1000, 1000);
        // Two symmetric points at world x = 9 and x = 13 (from distinct origins 10 and 12).
        for p in [
            m0.transform_point(Vec3::new(-1.0, 1.0, 0.0)),
            m1.transform_point(Vec3::new(1.0, 1.0, 0.0)),
        ] {
            env.add(axes.map(|a| a.dot(p)));
        }
        let (center, _) = env.fit().unwrap();
        let target_world = world_target_from_envelope(&axes, center);
        assert!((target_world.0[0] - 11.0).abs() < 1e-9);
        let local0 = m0.affine_inverse().unwrap().transform_point(target_world);
        let local1 = m1.affine_inverse().unwrap().transform_point(target_world);
        assert!(m0.transform_point(local0).sub(m1.transform_point(local1)).len() < 1e-9);
    }

    #[test]
    fn orthographic_envelope_fits_all_vertices_within_fill_margin() {
        let pts = [
            [-0.8, -0.3, 0.4],
            [0.6, 1.5, -0.5],
            [0.2, 0.4, 0.9],
        ];
        for (w, h) in [(1080u32, 1920u32), (1600, 900), (1000, 1000)] {
            let mut env = Envelope::new(35.0, w, h);
            for p in pts {
                env.add(p);
            }
            let aspect = w as f64 / h as f64;
            let (center, dist, ortho_h) = env.fit_ortho(aspect, 0.5).unwrap();
            let half_w = 0.5 * ortho_h * aspect;
            let half_h = 0.5 * ortho_h;
            let mut max_ndc = 0.0f64;
            for p in pts {
                assert!(center[2] + dist - p[2] >= 0.08 - 1e-9);
                let nx = (p[0] - center[0]).abs() / half_w;
                let ny = (p[1] - center[1]).abs() / half_h;
                max_ndc = max_ndc.max(nx).max(ny);
            }
            assert!((max_ndc - FILL).abs() < 1e-9, "({w}x{h}) max_ndc={max_ndc}");
        }
    }

    #[test]
    fn skinned_vb0_byte_offset_shifts_vertex_indexing_and_framing_keys() {
        // Distinct vb0_byte_offset values on the same skinned target produce distinct framing keys.
        assert_ne!(VertexSource::Skinned(0, 0), VertexSource::Skinned(0, 120));
        assert_eq!(VertexSource::Skinned(0, 120), VertexSource::Skinned(0, 120));

        // base_vertex + (vb0_byte_offset / 40) aligns with D3D11 IA indexing into output_vb0.
        let eff = skinned_effective_base_vertex("0001", 2, 120).unwrap();
        assert_eq!(eff, 5);
        let mut mask = vec![false; 10];
        let ib_u16: [u8; 4] = [1, 0, 4, 0]; // indices 1 and 4 -> vertices 6 and 9
        mask_indices(&mut mask, &ib_u16, false, 0, 0, 2, eff).unwrap();
        assert_eq!(
            mask,
            vec![false, false, false, false, false, false, true, false, false, true]
        );

        // Unaligned vb0_byte_offset is rejected rather than silently truncating.
        assert!(skinned_effective_base_vertex("0001", 0, 20).is_err());
    }
}
