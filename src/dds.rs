use anyhow::{bail, Context, Result};
use std::fs;
use std::path::Path;
use windows::Win32::Graphics::Dxgi::Common::*;

#[derive(Debug)]
#[allow(dead_code)]
pub struct DdsMip<'a> {
    pub width: u32,
    pub height: u32,
    pub row_pitch: u32,
    pub data: &'a [u8],
}

#[derive(Debug)]
pub struct DdsImage<'a> {
    pub width: u32,
    pub height: u32,
    /// Texture resource creation format (may be `*_TYPELESS` for depth/typeless DDS).
    pub format: DXGI_FORMAT,
    /// Concrete typed format valid for `CreateShaderResourceView`.
    pub srv_format: DXGI_FORMAT,
    /// Number of mip levels per array slice / cube face.
    pub mip_count: u32,
    /// Number of 2D array slices, or number of cubemaps when `is_cube == true`.
    pub array_size: u32,
    /// True for cubemaps / cubemap arrays (`slice_count = array_size * 6`).
    pub is_cube: bool,
    /// True for DX10 `D3D10_RESOURCE_DIMENSION_TEXTURE1D` (`resourceDimension == 2`).
    pub is_1d: bool,
    /// True for legacy 32-bit `R8G8B8X8` (`a_mask == 0`), where alpha byte must be forced to `0xFF` on upload.
    pub fill_opaque_alpha: bool,
    /// Subresources in D3D11 slice-major order: `slice * mip_count + mip`.
    pub mips: Vec<DdsMip<'a>>,
}

fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Case-insensitive check of only the file's basename for 3DMigoto/FrameAnalysis sRGB hints
/// (`_SRGB` in deduped filenames or `!S!=` prefix in FrameAnalysis per-draw filenames).
pub fn has_srgb_filename_hint(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    fname.contains("_srgb") || fname.contains("!s!=")
}

pub fn is_typeless_format(fmt: DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        DXGI_FORMAT_R32G32B32A32_TYPELESS
            | DXGI_FORMAT_R32G32B32_TYPELESS
            | DXGI_FORMAT_R16G16B16A16_TYPELESS
            | DXGI_FORMAT_R32G32_TYPELESS
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_R10G10B10A2_TYPELESS
            | DXGI_FORMAT_R8G8B8A8_TYPELESS
            | DXGI_FORMAT_R16G16_TYPELESS
            | DXGI_FORMAT_R32_TYPELESS
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_R8G8_TYPELESS
            | DXGI_FORMAT_R16_TYPELESS
            | DXGI_FORMAT_R8_TYPELESS
            | DXGI_FORMAT_BC1_TYPELESS
            | DXGI_FORMAT_BC2_TYPELESS
            | DXGI_FORMAT_BC3_TYPELESS
            | DXGI_FORMAT_BC4_TYPELESS
            | DXGI_FORMAT_BC5_TYPELESS
            | DXGI_FORMAT_B8G8R8A8_TYPELESS
            | DXGI_FORMAT_B8G8R8X8_TYPELESS
            | DXGI_FORMAT_BC6H_TYPELESS
            | DXGI_FORMAT_BC7_TYPELESS
    )
}

pub fn apply_srgb_override(fmt: DXGI_FORMAT, srgb: bool) -> DXGI_FORMAT {
    match (fmt, srgb) {
        (DXGI_FORMAT_R8G8B8A8_UNORM, true) => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        (DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false) => DXGI_FORMAT_R8G8B8A8_UNORM,
        (DXGI_FORMAT_B8G8R8A8_UNORM, true) => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        (DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, false) => DXGI_FORMAT_B8G8R8A8_UNORM,
        (DXGI_FORMAT_B8G8R8X8_UNORM, true) => DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
        (DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, false) => DXGI_FORMAT_B8G8R8X8_UNORM,
        (DXGI_FORMAT_BC1_UNORM, true) => DXGI_FORMAT_BC1_UNORM_SRGB,
        (DXGI_FORMAT_BC1_UNORM_SRGB, false) => DXGI_FORMAT_BC1_UNORM,
        (DXGI_FORMAT_BC2_UNORM, true) => DXGI_FORMAT_BC2_UNORM_SRGB,
        (DXGI_FORMAT_BC2_UNORM_SRGB, false) => DXGI_FORMAT_BC2_UNORM,
        (DXGI_FORMAT_BC3_UNORM, true) => DXGI_FORMAT_BC3_UNORM_SRGB,
        (DXGI_FORMAT_BC3_UNORM_SRGB, false) => DXGI_FORMAT_BC3_UNORM,
        (DXGI_FORMAT_BC7_UNORM, true) => DXGI_FORMAT_BC7_UNORM_SRGB,
        (DXGI_FORMAT_BC7_UNORM_SRGB, false) => DXGI_FORMAT_BC7_UNORM,
        (other, _) => other,
    }
}

/// Maps a DXGI format from a DDS header to `(resource_format, srv_format)` so that
/// `*_TYPELESS` and depth-stencil formats create valid D3D11 textures + SRVs.
pub fn resolve_resource_and_srv_format(fmt: DXGI_FORMAT) -> (DXGI_FORMAT, DXGI_FORMAT) {
    match fmt {
        DXGI_FORMAT_BC1_TYPELESS => (fmt, DXGI_FORMAT_BC1_UNORM),
        DXGI_FORMAT_BC2_TYPELESS => (fmt, DXGI_FORMAT_BC2_UNORM),
        DXGI_FORMAT_BC3_TYPELESS => (fmt, DXGI_FORMAT_BC3_UNORM),
        DXGI_FORMAT_BC4_TYPELESS => (fmt, DXGI_FORMAT_BC4_UNORM),
        DXGI_FORMAT_BC5_TYPELESS => (fmt, DXGI_FORMAT_BC5_UNORM),
        DXGI_FORMAT_BC6H_TYPELESS => (fmt, DXGI_FORMAT_BC6H_UF16),
        DXGI_FORMAT_BC7_TYPELESS => (fmt, DXGI_FORMAT_BC7_UNORM),
        DXGI_FORMAT_R32G32B32A32_TYPELESS => (fmt, DXGI_FORMAT_R32G32B32A32_FLOAT),
        DXGI_FORMAT_R32G32B32_TYPELESS => (fmt, DXGI_FORMAT_R32G32B32_FLOAT),
        DXGI_FORMAT_R16G16B16A16_TYPELESS => (fmt, DXGI_FORMAT_R16G16B16A16_FLOAT),
        DXGI_FORMAT_R32G32_TYPELESS => (fmt, DXGI_FORMAT_R32G32_FLOAT),
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => (
            DXGI_FORMAT_R32G8X24_TYPELESS,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        ),
        DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => (
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        ),
        DXGI_FORMAT_R10G10B10A2_TYPELESS => (fmt, DXGI_FORMAT_R10G10B10A2_UNORM),
        DXGI_FORMAT_R8G8B8A8_TYPELESS => (fmt, DXGI_FORMAT_R8G8B8A8_UNORM),
        DXGI_FORMAT_B8G8R8A8_TYPELESS => (fmt, DXGI_FORMAT_B8G8R8A8_UNORM),
        DXGI_FORMAT_B8G8R8X8_TYPELESS => (fmt, DXGI_FORMAT_B8G8R8X8_UNORM),
        DXGI_FORMAT_R16G16_TYPELESS => (fmt, DXGI_FORMAT_R16G16_FLOAT),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => {
            (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT)
        }
        DXGI_FORMAT_R8G8_TYPELESS => (fmt, DXGI_FORMAT_R8G8_UNORM),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => {
            (DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM)
        }
        DXGI_FORMAT_R8_TYPELESS => (fmt, DXGI_FORMAT_R8_UNORM),
        other => (other, other),
    }
}

fn bc_block_bytes(fmt: DXGI_FORMAT) -> Option<u32> {
    match fmt {
        DXGI_FORMAT_BC1_TYPELESS
        | DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC4_TYPELESS
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM => Some(8),
        DXGI_FORMAT_BC2_TYPELESS
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_TYPELESS
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC5_TYPELESS
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_TYPELESS
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_TYPELESS
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => Some(16),
        _ => None,
    }
}

pub fn format_block_and_pitch(fmt: DXGI_FORMAT, width: u32, height: u32) -> Result<(u32, u32)> {
    // Returns (row_pitch, slice_pitch) using checked u32 arithmetic.
    let w = width.max(1);
    let h = height.max(1);
    if let Some(bb) = bc_block_bytes(fmt) {
        let bw = w.checked_add(3).context("DDS block width overflow")? / 4;
        let bh = h.checked_add(3).context("DDS block height overflow")? / 4;
        let row = bw.checked_mul(bb).context("DDS BC row pitch overflow")?;
        let slice = row.checked_mul(bh).context("DDS BC slice pitch overflow")?;
        return Ok((row, slice));
    }
    let bpp: u32 = match fmt {
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => 16,
        DXGI_FORMAT_R32G32B32_TYPELESS
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32B32_UINT
        | DXGI_FORMAT_R32G32B32_SINT => 12,
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT
        | DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT
        | DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => 4,
        DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT
        | DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT
        | DXGI_FORMAT_B5G6R5_UNORM
        | DXGI_FORMAT_B5G5R5A1_UNORM
        | DXGI_FORMAT_B4G4R4A4_UNORM => 2,
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT
        | DXGI_FORMAT_A8_UNORM => 1,
        _ => bail!("Unsupported DXGI_FORMAT in DDS: {:?}", fmt),
    };
    let row = w.checked_mul(bpp).context("DDS row pitch overflow")?;
    let slice = row.checked_mul(h).context("DDS slice pitch overflow")?;
    Ok((row, slice))
}

pub fn read_dds(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read DDS {}", path.display()))
}

pub fn parse_dds_bytes<'a>(bytes: &'a [u8], path: &Path) -> Result<DdsImage<'a>> {
    if bytes.len() < 128 || &bytes[0..4] != b"DDS " {
        bail!("Not a DDS file: {}", path.display());
    }
    let header_size = u32_le(bytes, 4);
    if header_size != 124 {
        bail!(
            "Invalid DDS header size {} (expected 124) in {}",
            header_size,
            path.display()
        );
    }
    let dw_flags = u32_le(bytes, 8);
    let height = u32_le(bytes, 12);
    let width = u32_le(bytes, 16);
    if width == 0 || height == 0 {
        bail!(
            "Invalid DDS dimensions {}x{} in {}",
            width,
            height,
            path.display()
        );
    }
    let raw_mip_count = u32_le(bytes, 28);
    let max_mips = 32 - width.max(height).leading_zeros();
    let mut mip_count = if (dw_flags & 0x20000) != 0 {
        raw_mip_count.max(1).min(max_mips)
    } else if raw_mip_count > 1 {
        raw_mip_count.min(max_mips)
    } else {
        1
    };

    let pf_flags = u32_le(bytes, 80);
    let fourcc = &bytes[84..88];
    let fourcc_u32 = u32_le(bytes, 84);
    let rgb_bits = u32_le(bytes, 88);
    let r_mask = u32_le(bytes, 92);
    let g_mask = u32_le(bytes, 96);
    let b_mask = u32_le(bytes, 100);
    let a_mask = u32_le(bytes, 104);
    let caps2 = u32_le(bytes, 112);

    const DDPF_ALPHA: u32 = 0x2;
    const DDPF_FOURCC: u32 = 0x4;
    const DDPF_BUMPDUDV: u32 = 0x80000;
    const DDSCAPS2_CUBEMAP: u32 = 0x200;
    const DDSCAPS2_CUBEMAP_ALLFACES_BITS: u32 = 0xFC00;
    const DDSCAPS2_VOLUME: u32 = 0x200000;
    const DDS_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;

    let mut is_dx10 = false;
    let mut is_cube = false;
    let mut is_1d = false;
    let mut fill_opaque_alpha = false;
    let mut array_size = 1u32;

    let (mut format, data_off) = if (pf_flags & DDPF_FOURCC) != 0 && fourcc == b"DX10" {
        if bytes.len() < 148 {
            bail!("Truncated DX10 DDS header: {}", path.display());
        }
        is_dx10 = true;
        let dxgi = DXGI_FORMAT(u32_le(bytes, 128) as i32);
        let res_dim = u32_le(bytes, 132);
        let misc_flag = u32_le(bytes, 136);
        let arr = u32_le(bytes, 140);
        if res_dim != 3 && res_dim != 2 {
            bail!(
                "Unsupported DX10 DDS resourceDimension={} (only 2D/1D supported) in {}",
                res_dim,
                path.display()
            );
        }
        is_1d = res_dim == 2;
        is_cube = (misc_flag & DDS_RESOURCE_MISC_TEXTURECUBE) != 0;
        if is_1d && is_cube {
            bail!(
                "Invalid DX10 1D DDS with TEXTURECUBE flag in {}",
                path.display()
            );
        }
        if is_1d && height != 1 {
            bail!(
                "Invalid DX10 1D DDS height={} (expected 1) in {}",
                height,
                path.display()
            );
        }
        if arr == 0 || arr > 2048 {
            bail!(
                "Invalid DX10 DDS arraySize={} (must be in 1..=2048) in {}",
                arr,
                path.display()
            );
        }
        if is_cube && arr.saturating_mul(6) > 2048 {
            bail!(
                "Invalid DX10 cubemap arraySize={} ({} faces exceeds D3D11 limit 2048) in {}",
                arr,
                arr.saturating_mul(6),
                path.display()
            );
        }
        array_size = arr;
        (dxgi, 148usize)
    } else if (pf_flags & DDPF_FOURCC) != 0 {
        let fmt = match fourcc {
            b"DXT1" => DXGI_FORMAT_BC1_UNORM,
            b"DXT2" | b"DXT3" => DXGI_FORMAT_BC2_UNORM,
            b"DXT4" | b"DXT5" => DXGI_FORMAT_BC3_UNORM,
            b"ATI1" | b"BC4U" => DXGI_FORMAT_BC4_UNORM,
            b"BC4S" => DXGI_FORMAT_BC4_SNORM,
            b"ATI2" | b"BC5U" => DXGI_FORMAT_BC5_UNORM,
            b"BC5S" => DXGI_FORMAT_BC5_SNORM,
            _ => match fourcc_u32 {
                36 => DXGI_FORMAT_R16G16B16A16_UNORM,
                110 => DXGI_FORMAT_R16G16B16A16_SNORM,
                111 => DXGI_FORMAT_R16_FLOAT,
                112 => DXGI_FORMAT_R16G16_FLOAT,
                113 => DXGI_FORMAT_R16G16B16A16_FLOAT,
                114 => DXGI_FORMAT_R32_FLOAT,
                115 => DXGI_FORMAT_R32G32_FLOAT,
                116 => DXGI_FORMAT_R32G32B32A32_FLOAT,
                _ => bail!(
                    "Unsupported FourCC {:?} (0x{:08x}) in {}",
                    fourcc,
                    fourcc_u32,
                    path.display()
                ),
            },
        };
        (fmt, 128usize)
    } else if rgb_bits == 32 {
        let fmt = match (r_mask, g_mask, b_mask, a_mask) {
            (0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000) => {
                if (pf_flags & DDPF_BUMPDUDV) != 0 {
                    DXGI_FORMAT_R8G8B8A8_SNORM
                } else {
                    DXGI_FORMAT_R8G8B8A8_UNORM
                }
            }
            (0x000000FF, 0x0000FF00, 0x00FF0000, 0) => {
                fill_opaque_alpha = true;
                DXGI_FORMAT_R8G8B8A8_UNORM
            }
            (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000) => DXGI_FORMAT_B8G8R8A8_UNORM,
            (0x00FF0000, 0x0000FF00, 0x000000FF, 0) => DXGI_FORMAT_B8G8R8X8_UNORM,
            (0x0000FFFF, 0xFFFF0000, 0, 0) => {
                if (pf_flags & DDPF_BUMPDUDV) != 0 {
                    DXGI_FORMAT_R16G16_SNORM
                } else {
                    DXGI_FORMAT_R16G16_UNORM
                }
            }
            (0x000003FF, 0x000FFC00, 0x3FF00000, 0xC0000000) => DXGI_FORMAT_R10G10B10A2_UNORM,
            (0xFFFFFFFF, 0, 0, 0) => DXGI_FORMAT_R32_FLOAT,
            _ => bail!(
                "Unsupported 32-bit legacy DDS pixel format (pf=0x{:x} R=0x{:x} G=0x{:x} B=0x{:x} A=0x{:x}) in {}",
                pf_flags,
                r_mask,
                g_mask,
                b_mask,
                a_mask,
                path.display()
            ),
        };
        (fmt, 128usize)
    } else if rgb_bits == 16 {
        let fmt = if (r_mask == 0x00FF && a_mask == 0xFF00 && g_mask == 0 && b_mask == 0)
            || (r_mask == 0x00FF && g_mask == 0xFF00 && b_mask == 0 && a_mask == 0)
        {
            if (pf_flags & DDPF_BUMPDUDV) != 0 {
                DXGI_FORMAT_R8G8_SNORM
            } else {
                DXGI_FORMAT_R8G8_UNORM
            }
        } else if r_mask == 0xFFFF && g_mask == 0 && b_mask == 0 && a_mask == 0 {
            DXGI_FORMAT_R16_UNORM
        } else if r_mask == 0xF800 && g_mask == 0x07E0 && b_mask == 0x001F && a_mask == 0 {
            DXGI_FORMAT_B5G6R5_UNORM
        } else if r_mask == 0x7C00 && g_mask == 0x03E0 && b_mask == 0x001F && a_mask == 0x8000 {
            DXGI_FORMAT_B5G5R5A1_UNORM
        } else if r_mask == 0x0F00 && g_mask == 0x00F0 && b_mask == 0x000F && a_mask == 0xF000 {
            DXGI_FORMAT_B4G4R4A4_UNORM
        } else {
            bail!(
                "Unsupported 16-bit legacy DDS pixel format (pf=0x{:x} R=0x{:x} G=0x{:x} B=0x{:x} A=0x{:x}) in {}",
                pf_flags,
                r_mask,
                g_mask,
                b_mask,
                a_mask,
                path.display()
            );
        };
        (fmt, 128usize)
    } else if rgb_bits == 8 {
        let fmt = if (pf_flags & DDPF_ALPHA) != 0 || (a_mask == 0xFF && r_mask == 0) {
            DXGI_FORMAT_A8_UNORM
        } else {
            DXGI_FORMAT_R8_UNORM
        };
        (fmt, 128usize)
    } else {
        bail!(
            "Unsupported legacy DDS pixel format (pf=0x{:x}, rgb_bits={}) in {}",
            pf_flags,
            rgb_bits,
            path.display()
        );
    };

    if !is_dx10 {
        if (caps2 & DDSCAPS2_VOLUME) != 0 {
            bail!("Unsupported legacy 3D volume DDS: {}", path.display());
        }
        if (caps2 & DDSCAPS2_CUBEMAP) != 0 {
            if (caps2 & DDSCAPS2_CUBEMAP_ALLFACES_BITS) != DDSCAPS2_CUBEMAP_ALLFACES_BITS {
                bail!(
                    "Unsupported partial legacy cubemap DDS (caps2=0x{:x}): {}",
                    caps2,
                    path.display()
                );
            }
            is_cube = true;
            array_size = 1;
        }
        // Only apply filename _SRGB / !S!= hint to legacy non-DX10 headers (never override explicit DX10 UNORM).
        if has_srgb_filename_hint(path) {
            format = apply_srgb_override(format, true);
        }
    }

    if bc_block_bytes(format).is_some() {
        if is_1d {
            bail!(
                "Block-compressed 1D DDS ({:?}) is unsupported in D3D11: {}",
                format,
                path.display()
            );
        }
        if width % 4 != 0 || height % 4 != 0 {
            bail!(
                "BC DDS top-level dimensions {}x{} must be multiples of 4 in {}",
                width,
                height,
                path.display()
            );
        }
    }

    let (res_format, mut srv_format) = resolve_resource_and_srv_format(format);
    // Honor !S!= and _SRGB filename hints for DX10 *_TYPELESS DDS textures
    // (explicit DX10 *_UNORM headers remain untouched).
    if is_dx10 && is_typeless_format(format) && has_srgb_filename_hint(path) {
        srv_format = apply_srgb_override(srv_format, true);
    }
    let slice_count = array_size
        .checked_mul(if is_cube { 6 } else { 1 })
        .context("DDS slice_count overflow")?;

    // Pre-compute per-mip geometry & check total byte size against file length.
    let mut mip_specs: Vec<(u32, u32, u32, usize)> = Vec::with_capacity(mip_count as usize);
    let mut one_slice_bytes: usize = 0;
    let mut mw = width;
    let mut mh = height;
    for _ in 0..mip_count {
        let (row_pitch, slice_pitch) = format_block_and_pitch(res_format, mw, mh)?;
        let sp = slice_pitch as usize;
        one_slice_bytes = one_slice_bytes
            .checked_add(sp)
            .context("DDS slice total byte size overflow")?;
        mip_specs.push((mw, mh, row_pitch, sp));
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }

    let avail_bytes = bytes.len().saturating_sub(data_off);
    let total_expected = one_slice_bytes
        .checked_mul(slice_count as usize)
        .context("DDS total data size overflow")?;

    if avail_bytes < total_expected {
        if slice_count > 1 {
            bail!(
                "Truncated multi-slice/cubemap DDS {}: expected {} data bytes for {} slices x {} mips, got {}",
                path.display(),
                total_expected,
                slice_count,
                mip_count,
                avail_bytes
            );
        }
        // Single-slice DDS: count how many full mips fit, error if mip 0 is truncated, warn if lower mips truncated.
        let mut fit_mips = 0usize;
        let mut acc = 0usize;
        for &(_, _, _, sp) in &mip_specs {
            if acc + sp > avail_bytes {
                break;
            }
            acc += sp;
            fit_mips += 1;
        }
        if fit_mips == 0 {
            bail!(
                "Truncated DDS {}: mip 0 requires {} bytes, only {} bytes available",
                path.display(),
                mip_specs[0].3,
                avail_bytes
            );
        }
        eprintln!(
            "[dds] WARNING: truncated mip chain in {} (header declares {} mips = {} bytes, file has {} bytes; clamped to {} mips)",
            path.display(),
            mip_count,
            total_expected,
            avail_bytes,
            fit_mips
        );
        mip_specs.truncate(fit_mips);
        mip_count = fit_mips as u32;
    }

    let mut mips = Vec::with_capacity((slice_count as usize) * (mip_count as usize));
    let mut off = data_off;
    for _slice in 0..slice_count {
        for &(w, h, row_pitch, sp) in &mip_specs {
            mips.push(DdsMip {
                width: w,
                height: h,
                row_pitch,
                data: &bytes[off..off + sp],
            });
            off += sp;
        }
    }

    Ok(DdsImage {
        width,
        height,
        format: res_format,
        srv_format,
        mip_count,
        array_size,
        is_cube,
        is_1d,
        fill_opaque_alpha,
        mips,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_base_header(w: u32, h: u32, mips: u32, pf_flags: u32, fourcc: &[u8; 4]) -> Vec<u8> {
        let mut b = vec![0u8; 128];
        b[0..4].copy_from_slice(b"DDS ");
        b[4..8].copy_from_slice(&124u32.to_le_bytes());
        let flags = 0x1007u32 | if mips > 1 { 0x20000 } else { 0 };
        b[8..12].copy_from_slice(&flags.to_le_bytes());
        b[12..16].copy_from_slice(&h.to_le_bytes());
        b[16..20].copy_from_slice(&w.to_le_bytes());
        b[28..32].copy_from_slice(&mips.to_le_bytes());
        b[76..80].copy_from_slice(&32u32.to_le_bytes());
        b[80..84].copy_from_slice(&pf_flags.to_le_bytes());
        b[84..88].copy_from_slice(fourcc);
        b
    }

    fn append_dx10(b: &mut Vec<u8>, dxgi: DXGI_FORMAT, dim: u32, misc: u32, arr: u32) {
        b.extend_from_slice(&(dxgi.0 as u32).to_le_bytes());
        b.extend_from_slice(&dim.to_le_bytes());
        b.extend_from_slice(&misc.to_le_bytes());
        b.extend_from_slice(&arr.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
    }

    #[test]
    fn parses_dx9_numeric_fourcc_g16r16f() {
        let mut b = make_base_header(4, 4, 1, 0x4, &112u32.to_le_bytes());
        b.resize(128 + 4 * 4 * 4, 0xAB);
        let img = parse_dds_bytes(&b, Path::new("test.dds")).unwrap();
        assert_eq!(img.format, DXGI_FORMAT_R16G16_FLOAT);
        assert_eq!(img.srv_format, DXGI_FORMAT_R16G16_FLOAT);
        assert_eq!(img.mips.len(), 1);
        assert_eq!(img.mips[0].row_pitch, 16);
    }

    #[test]
    fn parses_legacy_16bit_a8l8_as_r8g8_unorm() {
        let mut b = make_base_header(4, 4, 1, 0x20001, b"\0\0\0\0");
        b[88..92].copy_from_slice(&16u32.to_le_bytes());
        b[92..96].copy_from_slice(&0x00FFu32.to_le_bytes());
        b[104..108].copy_from_slice(&0xFF00u32.to_le_bytes());
        b.resize(128 + 4 * 4 * 2, 0x42);
        let img = parse_dds_bytes(&b, Path::new("a8l8.dds")).unwrap();
        assert_eq!(img.format, DXGI_FORMAT_R8G8_UNORM);
        assert_eq!(img.srv_format, DXGI_FORMAT_R8G8_UNORM);
    }

    #[test]
    fn parses_dx10_cubemap_and_array() {
        // 4x4 BC1 cubemap with 3 mips: each face = 8 + 8 + 8 = 24 bytes, 6 faces = 144 bytes
        let mut b = make_base_header(4, 4, 3, 0x4, b"DX10");
        append_dx10(&mut b, DXGI_FORMAT_BC1_UNORM_SRGB, 3, 0x4, 1);
        b.resize(148 + 6 * 24, 0x11);
        let img = parse_dds_bytes(&b, Path::new("cube.dds")).unwrap();
        assert!(img.is_cube);
        assert_eq!(img.array_size, 1);
        assert_eq!(img.mip_count, 3);
        assert_eq!(img.mips.len(), 18);

        // 4x4 BC7 Texture2DArray with 4 slices, 1 mip: 4 * 16 = 64 bytes
        let mut a = make_base_header(4, 4, 1, 0x4, b"DX10");
        append_dx10(&mut a, DXGI_FORMAT_BC7_TYPELESS, 3, 0, 4);
        a.resize(148 + 4 * 16, 0x22);
        let aimg = parse_dds_bytes(&a, Path::new("arr_SRGB.dds")).unwrap();
        assert!(!aimg.is_cube);
        assert!(!aimg.is_1d);
        assert_eq!(aimg.array_size, 4);
        assert_eq!(aimg.format, DXGI_FORMAT_BC7_TYPELESS);
        assert_eq!(aimg.srv_format, DXGI_FORMAT_BC7_UNORM_SRGB);
        assert_eq!(aimg.mips.len(), 4);

        // Without _SRGB/!S!= hint, DX10 *_TYPELESS defaults to linear *_UNORM SRV
        let aimg_lin = parse_dds_bytes(&a, Path::new("arr.dds")).unwrap();
        assert_eq!(aimg_lin.format, DXGI_FORMAT_BC7_TYPELESS);
        assert_eq!(aimg_lin.srv_format, DXGI_FORMAT_BC7_UNORM);
    }

    #[test]
    fn dx10_typeless_honors_srgb_hints_and_validates_1d_and_array_size() {
        for (typeless, expected_srgb) in [
            (DXGI_FORMAT_BC1_TYPELESS, DXGI_FORMAT_BC1_UNORM_SRGB),
            (DXGI_FORMAT_BC2_TYPELESS, DXGI_FORMAT_BC2_UNORM_SRGB),
            (DXGI_FORMAT_BC3_TYPELESS, DXGI_FORMAT_BC3_UNORM_SRGB),
            (DXGI_FORMAT_BC7_TYPELESS, DXGI_FORMAT_BC7_UNORM_SRGB),
            (DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
            (DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
        ] {
            let mut b = make_base_header(4, 4, 1, 0x4, b"DX10");
            append_dx10(&mut b, typeless, 3, 0, 1);
            b.resize(148 + 4 * 4 * 4, 0);
            let img = parse_dds_bytes(&b, Path::new("!S!=albedo.dds")).unwrap();
            assert_eq!(img.format, typeless);
            assert_eq!(img.srv_format, expected_srgb);
        }

        // Valid DX10 1D DDS (height == 1, uncompressed)
        let mut d1 = make_base_header(16, 1, 1, 0x4, b"DX10");
        append_dx10(&mut d1, DXGI_FORMAT_R16_FLOAT, 2, 0, 1);
        d1.resize(148 + 16 * 2, 0);
        let img1d = parse_dds_bytes(&d1, Path::new("lut1d.dds")).unwrap();
        assert!(img1d.is_1d);
        assert_eq!(img1d.width, 16);
        assert_eq!(img1d.height, 1);

        // Reject invalid 1D (height > 1), arraySize == 0, and arraySize > 2048
        let mut bad1d = make_base_header(16, 4, 1, 0x4, b"DX10");
        append_dx10(&mut bad1d, DXGI_FORMAT_R8G8B8A8_UNORM, 2, 0, 1);
        bad1d.resize(148 + 16 * 4 * 4, 0);
        assert!(parse_dds_bytes(&bad1d, Path::new("bad1d.dds")).is_err());

        let mut arr0 = make_base_header(4, 4, 1, 0x4, b"DX10");
        append_dx10(&mut arr0, DXGI_FORMAT_R8G8B8A8_UNORM, 3, 0, 0);
        arr0.resize(148 + 64, 0);
        assert!(parse_dds_bytes(&arr0, Path::new("arr0.dds")).is_err());

        let mut arr_hi = make_base_header(4, 4, 1, 0x4, b"DX10");
        append_dx10(&mut arr_hi, DXGI_FORMAT_R8G8B8A8_UNORM, 3, 0, 2049);
        arr_hi.resize(148 + 64, 0);
        assert!(parse_dds_bytes(&arr_hi, Path::new("arr_hi.dds")).is_err());
    }

    #[test]
    fn legacy_32bit_rgbx_sets_fill_opaque_and_unknown_rejected() {
        let mut rgbx = make_base_header(2, 2, 1, 0x40, b"\0\0\0\0");
        rgbx[88..92].copy_from_slice(&32u32.to_le_bytes());
        rgbx[92..96].copy_from_slice(&0x000000FFu32.to_le_bytes());
        rgbx[96..100].copy_from_slice(&0x0000FF00u32.to_le_bytes());
        rgbx[100..104].copy_from_slice(&0x00FF0000u32.to_le_bytes());
        rgbx[104..108].copy_from_slice(&0u32.to_le_bytes());
        rgbx.resize(128 + 16, 0);
        let img = parse_dds_bytes(&rgbx, Path::new("rgbx.dds")).unwrap();
        assert_eq!(img.format, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert!(img.fill_opaque_alpha);

        // Unknown 32-bit bitmask must fail instead of silent RGBA8 fallback
        let mut unk = make_base_header(2, 2, 1, 0x40, b"\0\0\0\0");
        unk[88..92].copy_from_slice(&32u32.to_le_bytes());
        unk[92..96].copy_from_slice(&0x3FF00000u32.to_le_bytes());
        unk[96..100].copy_from_slice(&0x000FFC00u32.to_le_bytes());
        unk[100..104].copy_from_slice(&0x000003FFu32.to_le_bytes());
        unk[104..108].copy_from_slice(&0xC0000000u32.to_le_bytes());
        unk.resize(128 + 16, 0);
        assert!(parse_dds_bytes(&unk, Path::new("bgr10a2.dds")).is_err());
    }

    #[test]
    fn dx10_unorm_not_overridden_by_srgb_filename() {
        let mut b = make_base_header(4, 4, 1, 0x4, b"DX10");
        append_dx10(&mut b, DXGI_FORMAT_BC7_UNORM, 3, 0, 1);
        b.resize(148 + 16, 0);
        let img = parse_dds_bytes(&b, Path::new("foo_SRGB.dds")).unwrap();
        assert_eq!(img.format, DXGI_FORMAT_BC7_UNORM);
        assert_eq!(img.srv_format, DXGI_FORMAT_BC7_UNORM);

        // Legacy DXT5 DOES respect case-insensitive _srgb and !S!= hints
        let mut leg = make_base_header(4, 4, 1, 0x4, b"DXT5");
        leg.resize(128 + 16, 0);
        let limg = parse_dds_bytes(&leg, Path::new("!S!=aabbfc25.dds")).unwrap();
        assert_eq!(limg.format, DXGI_FORMAT_BC3_UNORM_SRGB);
    }

    #[test]
    fn rejects_overflow_zero_dims_and_non_mult4_bc() {
        assert!(format_block_and_pitch(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX, 2).is_err());
        assert!(format_block_and_pitch(DXGI_FORMAT_BC7_UNORM, u32::MAX, 4).is_err());

        let z = make_base_header(0, 4, 1, 0x4, b"DXT1");
        assert!(parse_dds_bytes(&z, Path::new("zero.dds")).is_err());

        let mut bc3x3 = make_base_header(3, 3, 1, 0x4, b"DXT1");
        bc3x3.resize(128 + 8, 0);
        assert!(parse_dds_bytes(&bc3x3, Path::new("bc3x3.dds")).is_err());
    }

    #[test]
    fn maps_r32_float_x8x24_typeless_cleanly() {
        let mut b = make_base_header(2, 2, 1, 0x4, b"DX10");
        append_dx10(&mut b, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 3, 0, 1);
        b.resize(148 + 2 * 2 * 8, 0);
        let img = parse_dds_bytes(&b, Path::new("depth.dds")).unwrap();
        assert_eq!(img.format, DXGI_FORMAT_R32G8X24_TYPELESS);
        assert_eq!(img.srv_format, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS);
    }
}
