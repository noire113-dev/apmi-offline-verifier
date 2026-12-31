//! Scene-scoped lookups. No file list, constant data or mesh is reused across
//! invocations. Let NTFS seek directly to a numbered draw in a large dump.
use crate::dx11::Dx11Renderer;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_NO_MORE_FILES, HANDLE};
use windows::Win32::Graphics::Direct3D11::{ID3D11Buffer, D3D11_BIND_FLAG};
use windows::Win32::Storage::FileSystem::{
    FindClose, FindExInfoBasic, FindExSearchNameMatch, FindFirstFileExW, FindNextFileW,
    FIND_FIRST_EX_FLAGS, WIN32_FIND_DATAW,
};

struct Search(HANDLE);

impl Drop for Search {
    fn drop(&mut self) {
        unsafe {
            let _ = FindClose(self.0);
        }
    }
}

fn numbered_names(dir: &Path, prefix: &str) -> windows::core::Result<Vec<OsString>> {
    let query = dir.join(format!("{prefix}*"));
    let wide: Vec<_> = query.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut data = WIN32_FIND_DATAW::default();
    let mut names = Vec::new();
    // Keep all pointers valid until FindFirstFileExW returns. The search
    // handle needs FindClose, not CloseHandle.
    unsafe {
        let handle = match FindFirstFileExW(
            PCWSTR(wide.as_ptr()),
            FindExInfoBasic,
            std::ptr::addr_of_mut!(data).cast(),
            FindExSearchNameMatch,
            None,
            FIND_FIRST_EX_FLAGS(0),
        ) {
            Ok(h) => Search(h),
            Err(e) if e.code() == ERROR_FILE_NOT_FOUND.to_hresult() => return Ok(names),
            Err(e) => return Err(e),
        };
        loop {
            let end = data
                .cFileName
                .iter()
                .position(|&x| x == 0)
                .unwrap_or(data.cFileName.len());
            // Win32 can also match an 8.3 alternate name.
            let name = OsString::from_wide(&data.cFileName[..end]);
            if name.to_string_lossy().starts_with(prefix) {
                names.push(name);
            }
            if let Err(e) = FindNextFileW(handle.0, &mut data) {
                if e.code() == ERROR_NO_MORE_FILES.to_hresult() {
                    break;
                }
                return Err(e);
            }
        }
    }
    Ok(names)
}

pub(crate) fn draw_names(dir: &Path, id: &str) -> Result<Vec<OsString>> {
    let prefix = format!("{id}-");
    if !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) && !dir.as_os_str().is_empty() {
        if let Ok(mut names) = numbered_names(dir, &prefix) {
            names.sort();
            return Ok(names);
        }
    }
    // Preserve the original semantics for non-numeric IDs, long paths, and
    // filesystems that don't support the filtered enumeration.
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let name = entry?.file_name();
        if name.to_string_lossy().starts_with(&prefix) {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

#[derive(Default)]
pub(crate) struct SceneFiles {
    constants: HashMap<PathBuf, Vec<u8>>,
    buffers: HashMap<(PathBuf, i32), (ID3D11Buffer, usize)>,
}

impl SceneFiles {
    pub fn over_budget(&self) -> bool {
        self.buffers.values().map(|(_, n)| n).sum::<usize>()
            + self.constants.values().map(Vec::len).sum::<usize>()
            > 256 * 1024 * 1024
    }

    pub fn constant(&mut self, path: &Path) -> Result<&[u8]> {
        if !self.constants.contains_key(path) {
            let bytes = fs::read(path).with_context(|| format!("read CB {}", path.display()))?;
            self.constants.insert(path.to_path_buf(), bytes);
        }
        Ok(&self.constants[path])
    }

    pub fn immutable(
        &mut self,
        dx: &Dx11Renderer,
        path: &Path,
        bind: D3D11_BIND_FLAG,
        kind: &str,
    ) -> Result<(ID3D11Buffer, usize)> {
        let key = (path.to_path_buf(), bind.0);
        if let Some(hit) = self.buffers.get(&key) {
            return Ok(hit.clone());
        }
        let data = fs::read(path).with_context(|| format!("read {kind} {}", path.display()))?;
        let item = (dx.create_buffer(&data, bind, 0)?, data.len());
        self.buffers.insert(key, item.clone());
        Ok(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_lookup_matches_directory_and_literal_ids() -> Result<()> {
        // Share immutable CLI fixtures instead of creating a per-process dump.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/덤프");
        assert_eq!(draw_names(&dir, "000100")?.len(), 2);
        for id in ["000100", "0001001", "100", "test", "*", "008888"] {
            let mut got = draw_names(&dir, id)?;
            let mut want: Vec<_> = fs::read_dir(&dir)?
                .map(|e| e.unwrap().file_name())
                .filter(|s| s.to_string_lossy().starts_with(&format!("{id}-")))
                .collect();
            got.sort();
            want.sort();
            assert_eq!(got, want);
        }
        assert!(draw_names(&dir.join("missing"), "000100").is_err());
        Ok(())
    }
}
