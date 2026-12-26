use super::*;
use crate::{downsample_box_linear, readback_hdr_rgba, sanitize_hdr};

fn fixture(w: u32, h: u32) -> SceneSpec {
    serde_json::from_value(serde_json::json!({
        "width": w, "height": h, "clear_color": [0.125, 0.5, 0.0, 1.0],
        "exposure": 0.85, "draws": []
    }))
    .unwrap()
}

fn update(dx: &Dx11Renderer, tex: &ID3D11Texture2D, w: u32, h: u32, seed: u32) {
    let mut state = seed;
    let image: Vec<[u16; 4]> = (0..w * h)
        .map(|i| match i % 17 {
            0 => [0x3000, 0x3800, 0, 0],      // clear
            1 => [0x3000, 0x3800, 0, 0x3c00], // alpha only
            2 => [0x3000, 0x3800, 0x1800, 0],
            3 => [0x3000, 0x3800, 0x1819, 0],
            4 => [0x7c00, 0xfc00, 0x7e00, 0x8000],
            5 => [1, 0x03ff, 0x0400, 0x7d00],
            _ => std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 16) as u16
            }),
        })
        .collect();
    unsafe {
        dx.ctx
            .UpdateSubresource(tex, 0, None, image.as_ptr().cast(), w * 8, 0);
    }
}

#[test]
fn gpu_spatial_matches_cpu_at_half_boundaries_and_odd_edges() -> Result<()> {
    let dx = Dx11Renderer::new()?;
    let (w, h) = (67, 49);
    let scene = fixture(w, h);
    for (mode, scale) in [(AaMode::None, 1), (AaMode::Ssaa2x, 2), (AaMode::Ssaa4x, 4)] {
        let (sw, sh) = (w * scale, h * scale);
        let src = texture(&dx, sw, sh, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
        update(&dx, &src, sw, sh, 271);
        let pass = Resolver::new(&dx, w, h, mode, false)?;
        pass.sample(&dx, &src, &scene, 0, 1)?;
        let gpu = pass.pixels(&dx)?;
        let raw = unsafe { readback_hdr_rgba(&dx, &src, sw, sh, &scene.clear_color)? };
        let cpu = downsample_box_linear(&raw, w, h, scale);
        assert_eq!(gpu.len(), cpu.len());
        for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            assert_eq!(g, c, "scale={scale}, pixel={i}");
        }
        if doubles(&dx, false) {
            let stats = Resolver::new(&dx, w, h, mode, true)?;
            let staging = texture(
                &dx,
                w.div_ceil(64) * 16,
                h.div_ceil(64) * 8,
                DXGI_FORMAT_R32G32B32A32_UINT,
                true,
            )?;
            stats.sample(&dx, &src, &scene, 0, 1)?;
            stats.copy_stats(&dx, &staging)?;
            let (count, sum) = stats.totals(&dx, &staging)?;
            let mut expected = (0, [0.0; 3]);
            for c in cpu.iter().filter(|c| c[3] > 1e-3) {
                expected.0 += 1;
                for k in 0..3 {
                    expected.1[k] += sanitize_hdr(c[k] * scene.exposure) as f64;
                }
            }
            assert_eq!(count, expected.0);
            for k in 0..3 {
                assert!((sum[k] - expected.1[k]).abs() / (count as f64) < 1e-8);
            }
        }
    }
    Ok(())
}

#[test]
fn gpu_temporal_matches_cpu_and_restarts_history() -> Result<()> {
    let dx = Dx11Renderer::new()?;
    if !doubles(&dx, true) {
        return Ok(());
    }
    let (w, h) = (91, 55);
    let scene = fixture(w, h);
    let src = texture(&dx, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
    let pass = Resolver::new(&dx, w, h, AaMode::Taa, false)?;
    for n in [13u32, 1, 4] {
        let mut acc = vec![[0.0f64; 5]; (w * h) as usize];
        for f in 0..n {
            update(&dx, &src, w, h, n * 13 + f);
            pass.sample(&dx, &src, &scene, f, n)?;
            let raw = unsafe { readback_hdr_rgba(&dx, &src, w, h, &scene.clear_color)? };
            for (a, pixel) in acc.iter_mut().zip(raw) {
                let [r, g, b, cov] = pixel.map(f64::from);
                let weight = 1.0 / (1.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b));
                for (v, x) in a
                    .iter_mut()
                    .zip([r * weight, g * weight, b * weight, weight, cov])
                {
                    *v += x;
                }
            }
        }
        let gpu = pass.pixels(&dx)?;
        assert_eq!(gpu.len(), acc.len());
        for (i, (c, a)) in gpu.iter().zip(acc).enumerate() {
            let inv = 1.0 / a[3];
            let cpu =
                [a[0] * inv, a[1] * inv, a[2] * inv, a[4] * (1.0 / n as f64)].map(|x| x as f32);
            assert_eq!(*c, cpu, "n={n}, pixel={i}");
        }
    }
    Ok(())
}

#[test]
fn direct_post_matches_cpu_upload_across_scene_changes() -> Result<()> {
    use crate::{build_preset_post_params, LightingPreset};
    let mut dx = Dx11Renderer::new()?;
    if !doubles(&dx, false) {
        return Ok(());
    }
    for (w, h) in [(133, 95), (192, 128)] {
        let scene = fixture(w, h);
        let src = texture(&dx, w * 2, h * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
        let stage = texture(&dx, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, true)?;
        let pass = Resolver::acquire(&mut dx, w, h, AaMode::Ssaa2x, true)?;
        let again = Resolver::acquire(&mut dx, w, h, AaMode::Ssaa2x, true)?;
        assert!(std::rc::Rc::ptr_eq(&pass, &again));
        for (seed, lighting, exposure, bloom, flip) in [
            (1, LightingPreset::Day, 1.0, 1.0, false),
            (2, LightingPreset::Day, 1.0, 1.0, false),
            (3, LightingPreset::Day, 1.0, 1.0, true),
            (4, LightingPreset::Menu, 0.7, 0.0, true),
            (5, LightingPreset::Night, 1.4, 1.0, false),
        ] {
            update(&dx, &src, w * 2, h * 2, seed);
            let params = build_preset_post_params(lighting, exposure, bloom, flip);
            pass.sample(&dx, &src, &scene, 0, 1)?;
            dx.enqueue_post(&pass.color_srv(), w, h, &params, &stage)?;
            let gpu = crate::output::read_rgba(&dx, &stage, w, h)?;
            let raw = unsafe { readback_hdr_rgba(&dx, &src, w * 2, h * 2, &scene.clear_color)? };
            let cpu = downsample_box_linear(&raw, w, h, 2);
            // Rebuild the reference plan so stale constants and LUTs also fail.
            dx.ingame_post = None;
            let reference = dx.run_ingame_post(&cpu, w, h, &params)?;
            assert_eq!(gpu.len(), reference.len());
            assert_eq!(
                gpu.iter().zip(&reference).position(|(g, r)| g != r),
                None,
                "seed={seed}"
            );
        }
        let changed = Resolver::acquire(&mut dx, w, h, AaMode::None, true)?;
        assert!(!std::rc::Rc::ptr_eq(&pass, &changed));
    }
    Ok(())
}

#[test]
fn all_half_encodings_match_cpu_sanitization() -> Result<()> {
    let dx = Dx11Renderer::new()?;
    let (w, h) = (256, 256);
    let scene = fixture(w, h);
    let src = texture(&dx, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
    let pass = Resolver::new(&dx, w, h, AaMode::None, false)?;
    for alpha in [false, true] {
        let values: Vec<[u16; 4]> = (0..=u16::MAX)
            .map(|bits| {
                if alpha {
                    [0x3000, 0x3800, 0, bits]
                } else {
                    [bits, bits.rotate_left(3), bits.rotate_left(5), 0]
                }
            })
            .collect();
        unsafe {
            dx.ctx
                .UpdateSubresource(&src, 0, None, values.as_ptr().cast(), w * 8, 0);
        }
        pass.sample(&dx, &src, &scene, 0, 1)?;
        let gpu = pass.pixels(&dx)?;
        let cpu = unsafe { readback_hdr_rgba(&dx, &src, w, h, &scene.clear_color)? };
        assert_eq!(gpu.len(), cpu.len());
        for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            assert_eq!(g, c, "alpha={alpha} bits={i:04x}");
        }
    }
    Ok(())
}
