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

#[test]
fn transparent_bg_ssaa2x_and_translucent_preserve_premul_without_bg_bleed() -> Result<()> {
    use crate::{build_preset_post_params, readback_hdr_rgba_with_alpha, tonemap_rows, LightingPreset, TonemapMode};
    let mut dx = Dx11Renderer::new()?;

    let mut scene: SceneSpec = serde_json::from_value(serde_json::json!({
        "width": 2,
        "height": 1,
        "clear_color": [0.0, 0.8, 0.9, 1.0],
        "transparent_bg": true,
        "exposure": 1.0,
        "draws": []
    }))
    .unwrap();

    // 4x2 SSAA2x source (2x1 output):
    // Pixel (0,0): 1 red covered sample (1,0,0,1) + 3 transparent bg samples (0,0,0,0) -> (0.25,0,0,0.25)
    // Pixel (1,0): 4 samples of 25%-opaque translucent red (0.25,0,0,0.25) -> (0.25,0,0,0.25)
    let f16_0 = 0x0000u16;
    let f16_q = 0x3400u16; // 0.25
    let f16_1 = 0x3c00u16; // 1.0
    let src_data: Vec<[u16; 4]> = vec![
        // row 0: px0(0,0), px0(1,0), px1(0,0), px1(1,0)
        [f16_1, f16_0, f16_0, f16_1],
        [f16_0, f16_0, f16_0, f16_0],
        [f16_q, f16_0, f16_0, f16_q],
        [f16_q, f16_0, f16_0, f16_q],
        // row 1: px0(0,1), px0(1,1), px1(0,1), px1(1,1)
        [f16_0, f16_0, f16_0, f16_0],
        [f16_0, f16_0, f16_0, f16_0],
        [f16_q, f16_0, f16_0, f16_q],
        [f16_q, f16_0, f16_0, f16_q],
    ];
    let src = texture(&dx, 4, 2, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
    unsafe {
        dx.ctx
            .UpdateSubresource(&src, 0, None, src_data.as_ptr().cast(), 4 * 8, 0);
    }

    // GPU resolve2 must match CPU premultiplied resolve
    let pass = Resolver::new(&dx, 2, 1, AaMode::Ssaa2x, false)?;
    pass.sample(&dx, &src, &scene, 0, 1)?;
    let gpu_hdr = pass.pixels(&dx)?;
    let cpu_raw = unsafe { readback_hdr_rgba_with_alpha(&dx, &src, 4, 2, &scene.clear_color, true)? };
    let cpu_hdr = downsample_box_linear(&cpu_raw, 2, 1, 2);
    assert_eq!(gpu_hdr, cpu_hdr);
    assert_eq!(gpu_hdr[0], [0.25, 0.0, 0.0, 0.25]);
    assert_eq!(gpu_hdr[1], [0.25, 0.0, 0.0, 0.25]);

    // CPU sRGB tonemap produces exact (255, 0, 0, 64) for both pixels (zero bg bleed!)
    let srgb_rgba = tonemap_rows(&gpu_hdr, 2, 1, false, 1.0, TonemapMode::Srgb, true);
    assert_eq!(&srgb_rgba[0..4], &[255, 0, 0, 64]);
    assert_eq!(&srgb_rgba[4..8], &[255, 0, 0, 64]);

    // GPU Ingame Post (bloom + UberPost) un-premultiplies before tonemap/LUT/sRGB and preserves alpha=64
    let params = build_preset_post_params(LightingPreset::Day, 1.0, 0.0, false);
    let stage = texture(&dx, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true)?;
    dx.enqueue_post_with_alpha(&pass.color_srv(), 2, 1, &params, true, &stage)?;
    let post_rgba = crate::output::read_rgba(&dx, &stage, 2, 1)?;
    // Un-premultiplied (1, 0, 0) stays vivid red with alpha ~64 (not darkened 4x and not 255!)
    assert!(post_rgba[0] > 200 && post_rgba[1] < 80 && post_rgba[2] < 80, "px0={:?}", &post_rgba[0..4]);
    assert!((post_rgba[3] as i32 - 64).abs() <= 1, "px0 alpha={}", post_rgba[3]);
    assert_eq!(&post_rgba[0..4], &post_rgba[4..8]);

    // Opaque mode (transparent_bg=false) with same buffer must stay unchanged (alpha forced 255)
    scene.transparent_bg = false;
    dx.enqueue_post_with_alpha(&pass.color_srv(), 2, 1, &params, false, &stage)?;
    let opaque_rgba = crate::output::read_rgba(&dx, &stage, 2, 1)?;
    assert_eq!(opaque_rgba[3], 255);
    assert_eq!(opaque_rgba[7], 255);

    // M29: With bloom enabled (scale=1.0) and transparent_bg=true, transparent background
    // pixels stay exact (0, 0, 0, 0) with zero clear_color bloom bleed.
    scene.transparent_bg = true;
    let bloom_params = build_preset_post_params(LightingPreset::Day, 1.0, 1.0, false);
    let bg_src_data: Vec<[u16; 4]> = vec![
        [f16_0, f16_0, f16_0, f16_0],
        [f16_0, f16_0, f16_0, f16_0],
        [f16_1, f16_0, f16_0, f16_1],
        [f16_1, f16_0, f16_0, f16_1],
        [f16_0, f16_0, f16_0, f16_0],
        [f16_0, f16_0, f16_0, f16_0],
        [f16_1, f16_0, f16_0, f16_1],
        [f16_1, f16_0, f16_0, f16_1],
    ];
    unsafe {
        dx.ctx
            .UpdateSubresource(&src, 0, None, bg_src_data.as_ptr().cast(), 4 * 8, 0);
    }
    pass.sample(&dx, &src, &scene, 0, 1)?;
    dx.enqueue_post_with_alpha(&pass.color_srv(), 2, 1, &bloom_params, true, &stage)?;
    let bloom_rgba = crate::output::read_rgba(&dx, &stage, 2, 1)?;
    assert_eq!(&bloom_rgba[0..4], &[0, 0, 0, 0], "transparent bg must have zero bloom/rgb bleed");

    // GPU TAA with transparent_bg=true: 1 covered red frame + 3 transparent bg frames -> (0.25,0,0,0.25)
    if doubles(&dx, true) {
        let taa = Resolver::new(&dx, 2, 1, AaMode::Taa, false)?;
        let taa_src = texture(&dx, 2, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, false)?;
        let frame_hit: [[u16; 4]; 2] = [[f16_1, f16_0, f16_0, f16_1], [f16_q, f16_0, f16_0, f16_q]];
        let frame_bg: [[u16; 4]; 2] = [[f16_0, f16_0, f16_0, f16_0], [f16_q, f16_0, f16_0, f16_q]];
        for f in 0..4u32 {
            let data = if f == 0 { &frame_hit } else { &frame_bg };
            unsafe {
                dx.ctx
                    .UpdateSubresource(&taa_src, 0, None, data.as_ptr().cast(), 2 * 8, 0);
            }
            taa.sample(&dx, &taa_src, &scene, f, 4)?;
        }
        let taa_px = taa.pixels(&dx)?;
        assert!((taa_px[0][0] - 0.25).abs() < 1e-5 && taa_px[0][1].abs() < 1e-5 && (taa_px[0][3] - 0.25).abs() < 1e-5, "taa px0={:?}", taa_px[0]);
        assert!((taa_px[1][0] - 0.25).abs() < 1e-5 && (taa_px[1][3] - 0.25).abs() < 1e-5, "taa px1={:?}", taa_px[1]);
    }
    Ok(())
}
