//! Keep FXC and optimization flags identical to the runtime path. Only compile
//! built-in sources here. Scene-provided shaders remain runtime inputs.
use std::{env, ffi::CString, fs, path::PathBuf};
use windows::core::PCSTR;
use windows::Win32::Graphics::Direct3D::{
    Fxc::{D3DCompile, D3DCOMPILE_IEEE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3},
    ID3DBlob,
};

fn compile(file: &str, entry: &str, output: &str, strict: bool) {
    let path = format!("src/hlsl/{file}.hlsl");
    println!("cargo:rerun-if-changed={path}");
    let bytes = fs::read(&path).unwrap();
    let name = CString::new(path.as_str()).unwrap();
    let func = CString::new(entry).unwrap();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    let flags = D3DCOMPILE_OPTIMIZATION_LEVEL3
        | if strict {
            D3DCOMPILE_IEEE_STRICTNESS
        } else {
            0
        };
    unsafe {
        let result = D3DCompile(
            bytes.as_ptr().cast(),
            bytes.len(),
            PCSTR(name.as_ptr().cast()),
            None,
            None,
            PCSTR(func.as_ptr().cast()),
            PCSTR(c"cs_5_0".as_ptr().cast()),
            flags,
            0,
            &mut code,
            Some(&mut errors),
        );
        if let Some(log) = errors {
            let bytes = std::slice::from_raw_parts(
                log.GetBufferPointer().cast::<u8>(),
                log.GetBufferSize(),
            );
            for line in String::from_utf8_lossy(bytes)
                .trim_end_matches('\0')
                .lines()
            {
                println!("cargo:warning={line}");
            }
        }
        result.unwrap_or_else(|e| panic!("Failed to compile {path} / {entry}: {e}"));
        let blob = code.expect("FXC returned no bytecode");
        let data =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{output}.cso"));
        fs::write(out, data).unwrap();
    }
}

fn main() {
    for entry in [
        "cs_lut_builder",
        "cs_bloom_prefilter",
        "cs_bloom_blur_h",
        "cs_bloom_blur_v",
        "cs_bloom_upsample",
        "cs_uber_post",
    ] {
        compile("ingame_post", entry, entry, true);
    }
    compile("sanitize_hdr", "main", "sanitize_hdr", true);
    compile("stamp_opaque_alpha", "main", "stamp_opaque_alpha", true);
    compile("depth_copy", "main", "depth_copy", true);
    for entry in ["resolve1", "resolve2", "resolve4", "statistics", "temporal"] {
        compile("resolve", entry, entry, true);
    }
    for shader in ["skin4", "skin8"] {
        compile(shader, "main", shader, true);
    }
}
