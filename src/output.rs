//! Bounded GPU readbacks followed by concurrent lossless PNG encoding.
//! File writes and status messages stay in submission order. No Direct3D
//! resources or handles are sent to the encoders.
use crate::dx11::{Dx11Renderer, IngamePostParams};
use crate::resolve::{self, Mapped, Resolver, Totals};
use anyhow::{anyhow, ensure, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Storage::FileSystem::{
    GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
};

/// Returns the NTFS/ReFS `(volume_serial_number, file_index)` identity for an existing file or
/// directory, detecting hardlinks, junctions, subst drives, and SMB aliases whose canonical paths
/// differ while referring to the same underlying filesystem object.
pub(crate) fn file_identity_key(path: &Path) -> Option<(u32, u64)> {
    let file = fs::OpenOptions::new()
        .access_mode(0)
        .share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0)
        .open(path)
        .ok()?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    let ok = unsafe {
        GetFileInformationByHandle(HANDLE(file.as_raw_handle()), &mut info).is_ok()
    };
    if ok {
        let file_index = ((info.nFileIndexHigh as u64) << 32) | (info.nFileIndexLow as u64);
        Some((info.dwVolumeSerialNumber, file_index))
    } else {
        None
    }
}

#[derive(Debug, Default)]
struct WrittenOutputs {
    file_keys: HashMap<String, String>,
    file_fids: HashMap<(u32, u64), String>,
}

/// Protected input files/directories AND write-time output↔output collision ledger (by
/// canonicalized path key AND Windows NTFS/ReFS `(volume_serial, file_index)` identity),
/// enforced on every actual file write in [`Queue::write`] and sequence sidecar writes
/// (`metrics_csv`, `export_palettes_apmr`).
#[derive(Debug, Default)]
pub(crate) struct ProtectedInputs {
    pub(crate) file_keys: HashMap<String, String>,
    pub(crate) file_fids: HashMap<(u32, u64), String>,
    pub(crate) dir_keys: HashMap<String, String>,
    pub(crate) dir_fids: HashMap<(u32, u64), String>,
    /// Pre-existing file identities of planned outputs from preflight (`fid -> (canonical_key, desc)`),
    /// catching unsampled frames (e.g., frame >= 17) hardlinked to an upcoming sidecar or output
    /// before that output is even written.
    pub(crate) planned_output_fids: HashMap<(u32, u64), (String, String)>,
    /// Outputs already written during this run (PNG frames + sidecars), preventing any later write
    /// (including unsampled frames >= 17 or hardlinked sidecars) from overwriting an earlier output.
    written_outputs: Mutex<WrittenOutputs>,
}

impl ProtectedInputs {
    pub(crate) fn new(
        file_keys: HashMap<String, String>,
        file_fids: HashMap<(u32, u64), String>,
        dir_keys: HashMap<String, String>,
        dir_fids: HashMap<(u32, u64), String>,
        planned_output_fids: HashMap<(u32, u64), (String, String)>,
    ) -> Self {
        Self {
            file_keys,
            file_fids,
            dir_keys,
            dir_fids,
            planned_output_fids,
            written_outputs: Mutex::new(WrittenOutputs::default()),
        }
    }

    fn check_locked(
        &self,
        written: &WrittenOutputs,
        path: &Path,
        desc: &str,
    ) -> Result<(String, Option<(u32, u64)>)> {
        ensure!(
            !path.is_dir(),
            "refusing to overwrite existing directory as {desc}: {}",
            path.display()
        );
        let key = crate::normalized_path_key(path);
        if let Some(in_desc) = self.file_keys.get(&key) {
            anyhow::bail!(
                "refusing to write {desc} '{}': aliases protected input {in_desc}",
                path.display()
            );
        }
        if let Some(in_dir) = self.dir_keys.get(&key) {
            anyhow::bail!(
                "refusing to write {desc} '{}': aliases protected input directory {in_dir}",
                path.display()
            );
        }
        if let Some(prev_desc) = written.file_keys.get(&key) {
            anyhow::bail!(
                "refusing to write {desc} '{}': collides with previously written output {prev_desc}",
                path.display()
            );
        }
        let fid = file_identity_key(path);
        if let Some(id) = fid {
            if let Some(in_desc) = self.file_fids.get(&id) {
                anyhow::bail!(
                    "refusing to write {desc} '{}': aliases protected input {in_desc} (same file identity)",
                    path.display()
                );
            }
            if let Some(in_dir) = self.dir_fids.get(&id) {
                anyhow::bail!(
                    "refusing to write {desc} '{}': aliases protected input directory {in_dir} (same file identity)",
                    path.display()
                );
            }
            if let Some(prev_desc) = written.file_fids.get(&id) {
                anyhow::bail!(
                    "refusing to write {desc} '{}': collides with previously written output {prev_desc} (same file identity)",
                    path.display()
                );
            }
            if let Some((planned_key, planned_desc)) = self.planned_output_fids.get(&id) {
                if planned_key != &key {
                    anyhow::bail!(
                        "refusing to write {desc} '{}': collides with planned output {planned_desc} (same file identity)",
                        path.display()
                    );
                }
            }
        }
        Ok((key, fid))
    }

    fn record_locked(written: &mut WrittenOutputs, path: &Path, key: String, desc: &str) {
        let label = format!("{desc} ('{}')", path.display());
        written.file_keys.entry(key).or_insert_with(|| label.clone());
        if let Some(id) = file_identity_key(path) {
            written.file_fids.entry(id).or_insert(label);
        }
    }

    /// Atomically validate `path` against protected inputs & written outputs, create parent
    /// directories, write `bytes`, and register `path`'s canonical key + live file identity.
    pub(crate) fn write_protected_file(
        &self,
        path: &Path,
        desc: &str,
        bytes: &[u8],
    ) -> Result<()> {
        let mut written = self
            .written_outputs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (key, _) = self.check_locked(&written, path, desc)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        fs::write(path, bytes).with_context(|| format!("write {desc} {}", path.display()))?;
        Self::record_locked(&mut written, path, key, desc);
        Ok(())
    }

    /// Atomically validate `path` against protected inputs & written outputs, create parent
    /// directories, create the output [`File`], and register `path`'s canonical key + live file
    /// identity so subsequent writes (including unsampled sequence frames) cannot overwrite it.
    pub(crate) fn create_protected_file(&self, path: &Path, desc: &str) -> Result<File> {
        let mut written = self
            .written_outputs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (key, _) = self.check_locked(&written, path, desc)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        let file = File::create(path).with_context(|| format!("create {desc} {}", path.display()))?;
        Self::record_locked(&mut written, path, key, desc);
        Ok(file)
    }
}

pub(crate) struct Ticket {
    pub path: PathBuf,
    pub pose_done: Option<String>,
    pub description: String,
    pub started: Instant,
}

struct Encoded {
    bytes: Vec<u8>,
    millis: f64,
}

fn encode(w: u32, h: u32, rgba: &[u8], compact: bool) -> Result<Encoded> {
    let start = Instant::now();
    let mut bytes = Vec::with_capacity(rgba.len() / 4);
    let mut enc = png::Encoder::new(&mut bytes, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    if !compact {
        enc.set_compression(png::Compression::Fast);
        enc.set_filter(png::Filter::Sub);
    }
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgba)?;
    writer.finish()?;
    Ok(Encoded {
        bytes,
        millis: start.elapsed().as_secs_f64() * 1000.0,
    })
}

struct Job {
    pixels: Vec<u8>,
    result: Sender<Result<Encoded>>,
}

struct Pool {
    senders: Vec<Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
    next: usize,
    free: Receiver<Vec<u8>>,
}

impl Pool {
    fn new(w: u32, h: u32, compact: bool, count: usize) -> Result<Self> {
        // Non-GPU tonemappers may supply their own pixels. Never let unused
        // buffers grow with the length of a sequence or stall an encoder.
        let (recycle, free) = mpsc::sync_channel(count);
        let mut pool = Pool {
            senders: Vec::new(),
            handles: Vec::new(),
            next: 0,
            free,
        };
        for i in 0..count {
            let (tx, rx) = mpsc::channel::<Job>();
            let recycle = recycle.clone();
            let handle = thread::Builder::new()
                .name(format!("png-{i}"))
                .spawn(move || {
                    for job in rx {
                        let png = encode(w, h, &job.pixels, compact);
                        let _ = recycle.try_send(job.pixels);
                        if job.result.send(png).is_err() {
                            break;
                        }
                    }
                })?;
            pool.senders.push(tx);
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    fn submit(&mut self, pixels: Vec<u8>) -> Result<Receiver<Result<Encoded>>> {
        let (result, rx) = mpsc::channel();
        self.senders[self.next]
            .send(Job { pixels, result })
            .map_err(|_| anyhow!("PNG encoder stopped"))?;
        self.next = (self.next + 1) % self.senders.len();
        Ok(rx)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.senders.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

struct Readback {
    color: ID3D11Texture2D,
    stats: ID3D11Texture2D,
}

impl Readback {
    fn new(dx: &Dx11Renderer, w: u32, h: u32) -> Result<Self> {
        Ok(Self {
            color: resolve::texture(dx, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, true)?,
            stats: resolve::texture(
                dx,
                w.div_ceil(64) * 16,
                h.div_ceil(64) * 8,
                DXGI_FORMAT_R32G32B32A32_UINT,
                true,
            )?,
        })
    }
}

pub(crate) fn read_rgba(
    dx: &Dx11Renderer,
    staging: &ID3D11Texture2D,
    w: u32,
    h: u32,
) -> Result<Vec<u8>> {
    copy_rgba(dx, staging, w, h, Vec::new(), false)
}

fn copy_rgba(
    dx: &Dx11Renderer,
    staging: &ID3D11Texture2D,
    w: u32,
    h: u32,
    mut rgba: Vec<u8>,
    profile: bool,
) -> Result<Vec<u8>> {
    let start = Instant::now();
    let map = Mapped::read(&dx.ctx, staging)?;
    let mapped = start.elapsed();
    let stride = w as usize * 4;
    rgba.clear();
    rgba.reserve(stride * h as usize);
    if map.pitch() == stride {
        // One contiguous copy for aligned output widths.
        rgba.extend_from_slice(unsafe { map.contiguous_rgba(stride * h as usize) });
    } else {
        for y in 0..h as usize {
            rgba.extend_from_slice(unsafe { map.row::<u8>(y, stride) });
        }
    }
    if profile {
        eprintln!(
            "PROFILE wait_ms={:.3} copy_ms={:.3}",
            mapped.as_secs_f64() * 1000.0,
            (start.elapsed() - mapped).as_secs_f64() * 1000.0
        );
    }
    Ok(rgba)
}

struct Pending {
    ticket: Ticket,
    totals: Totals,
    before_encode: f64,
    encoded: Receiver<Result<Encoded>>,
}

pub(crate) struct Queue {
    width: u32,
    height: u32,
    compact: bool,
    profile: bool,
    depth: usize,
    free: Vec<Readback>,
    gpu: VecDeque<(Ticket, Readback)>,
    pool: Pool,
    writer: Option<OrderedWriter>,
    protected: Arc<ProtectedInputs>,
}

impl Queue {
    pub fn new(
        w: u32,
        h: u32,
        burst: bool,
        compact: bool,
        profile: bool,
        protected: Arc<ProtectedInputs>,
    ) -> Result<Self> {
        ensure!(
            w > 0 && h > 0,
            "output queue dimensions must be non-zero ({w}x{h})"
        );
        let pixels = (w as usize)
            .checked_mul(h as usize)
            .context("output queue pixel count overflow")?;
        let depth_denom = pixels.saturating_mul(5).max(1);
        let worker_denom = pixels.saturating_mul(4).max(1);
        // Bound extra staging to ~96 MiB and the concurrently encoded RGBA
        // inputs to ~128 MiB (apart from one unavoidable in-flight frame).
        let depth = if burst {
            (96 * 1024 * 1024 / depth_denom).clamp(1, 3)
        } else {
            1
        };
        let cores = thread::available_parallelism().map_or(1, |x| x.get());
        let workers = if burst {
            (128 * 1024 * 1024 / worker_denom)
                .min(cores.saturating_sub(1))
                .min(8)
        } else {
            0
        };
        Ok(Self {
            width: w,
            height: h,
            compact,
            profile,
            depth,
            free: Vec::new(),
            gpu: VecDeque::new(),
            pool: Pool::new(w, h, compact, workers)?,
            writer: if workers > 0 {
                Some(OrderedWriter::new(profile, workers, protected.clone())?)
            } else {
                None
            },
            protected,
        })
    }

    #[allow(dead_code)]
    pub fn enqueue(
        &mut self,
        dx: &mut Dx11Renderer,
        pass: &Resolver,
        params: &IngamePostParams,
        ticket: Ticket,
    ) -> Result<()> {
        self.enqueue_with_alpha(dx, pass, params, false, ticket)
    }

    pub fn enqueue_with_alpha(
        &mut self,
        dx: &mut Dx11Renderer,
        pass: &Resolver,
        params: &IngamePostParams,
        transparent_bg: bool,
        ticket: Ticket,
    ) -> Result<()> {
        let stage = if let Some(stage) = self.free.pop() {
            stage
        } else {
            match Readback::new(dx, self.width, self.height) {
                Ok(stage) => stage,
                Err(_) if !self.gpu.is_empty() => {
                    self.depth = self.gpu.len();
                    self.drain_one(dx, pass)?;
                    self.free.pop().unwrap()
                }
                Err(err) => return Err(err),
            }
        };
        pass.copy_stats(dx, &stage.stats)?;
        dx.enqueue_post_with_alpha(
            &pass.color_srv(),
            self.width,
            self.height,
            params,
            transparent_bg,
            &stage.color,
        )?;
        // Submit this frame before Map waits for an older readback. Otherwise
        // the driver can hold a whole frame of work on the CPU during Map.
        // Flush only submits commands. It does not wait for GPU completion.
        if self.depth > 1 {
            unsafe {
                dx.ctx.Flush();
            }
        }
        self.gpu.push_back((ticket, stage));
        if self.gpu.len() >= self.depth {
            self.drain_one(dx, pass)?;
        }
        Ok(())
    }

    fn drain_one(&mut self, dx: &Dx11Renderer, pass: &Resolver) -> Result<()> {
        let (ticket, stage) = self.gpu.pop_front().unwrap();
        let spare = self.pool.free.try_recv().unwrap_or_default();
        let pixels = copy_rgba(
            dx,
            &stage.color,
            self.width,
            self.height,
            spare,
            self.profile,
        )?;
        let totals = pass.totals(dx, &stage.stats)?;
        self.free.push(stage);
        // A second finish after a submission error must never write past
        // the failed PNG, including on a single core with no writer thread.
        self.submit(ticket, pixels, totals)
            .inspect_err(|_| self.gpu.clear())
    }

    pub fn submit(&mut self, ticket: Ticket, rgba: Vec<u8>, totals: Totals) -> Result<()> {
        let elapsed = ticket.started.elapsed().as_secs_f64() * 1000.0;
        if let Some(writer) = &mut self.writer {
            if writer.pending >= writer.limit {
                writer.wait_one()?;
            }
            let encoded = self.pool.submit(rgba)?;
            writer.send(Pending {
                ticket,
                totals,
                before_encode: elapsed,
                encoded,
            })
        } else {
            let encoded = encode(self.width, self.height, &rgba, self.compact)?;
            Self::write(self.profile, &self.protected, ticket, totals, elapsed, encoded)
        }
    }

    fn write(
        profile: bool,
        protected: &ProtectedInputs,
        ticket: Ticket,
        (count, sum): Totals,
        elapsed: f64,
        png: Encoded,
    ) -> Result<()> {
        let started = Instant::now();
        let path = &ticket.path;
        protected.write_protected_file(path, "PNG output", &png.bytes)?;
        if profile {
            eprintln!(
                "PROFILE frame_to_readback_ms={elapsed:.3} encode_ms={:.3} write_ms={:.3}",
                png.millis,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mean = sum.map(|x| x / count.max(1) as f64);
        println!(
            "RENDERED {} ({}, fg_px={}, mean_hdr=[{:.3},{:.3},{:.3}])",
            path.display(),
            ticket.description,
            count,
            mean[0],
            mean[1],
            mean[2]
        );
        if let Some(line) = ticket.pose_done {
            println!("{line}");
        }
        Ok(())
    }

    pub fn finish(&mut self, dx: &Dx11Renderer, pass: Option<&Resolver>) -> Result<()> {
        while !self.gpu.is_empty() {
            self.drain_one(dx, pass.context("missing GPU resolver")?)?;
        }
        if let Some(writer) = &mut self.writer {
            while writer.pending != 0 {
                writer.wait_one()?;
            }
        }
        Ok(())
    }
}

/// One ordered writer keeps filesystem latency off the D3D thread without
/// changing output order. The main thread bounds the pending count and
/// receives every I/O error before it can report a successful sequence.
struct OrderedWriter {
    tx: Option<Sender<Pending>>,
    done: Receiver<Result<()>>,
    handle: Option<JoinHandle<()>>,
    pending: usize,
    limit: usize,
}

impl OrderedWriter {
    fn new(profile: bool, limit: usize, protected: Arc<ProtectedInputs>) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Pending>();
        let (notify, done) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("png-write".into())
            .spawn(move || {
                for work in rx {
                    let result = work
                        .encoded
                        .recv()
                        .context("PNG encoder failed")
                        .and_then(|r| r)
                        .and_then(|png| {
                            Queue::write(
                                profile,
                                &protected,
                                work.ticket,
                                work.totals,
                                work.before_encode,
                                png,
                            )
                        });
                    let failed = result.is_err();
                    if notify.send(result).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            done,
            handle: Some(handle),
            pending: 0,
            limit,
        })
    }

    fn send(&mut self, work: Pending) -> Result<()> {
        if self.tx.as_ref().unwrap().send(work).is_err() {
            while self.pending != 0 {
                self.wait_one()?;
            }
            return Err(anyhow!("PNG writer stopped"));
        }
        self.pending += 1;
        Ok(())
    }

    fn wait_one(&mut self) -> Result<()> {
        match self.done.recv() {
            Ok(Ok(())) => {
                self.pending = self.pending.saturating_sub(1);
                Ok(())
            }
            Ok(Err(err)) => {
                // The writer exits on its first error. Later jobs have no receipt.
                self.pending = 0;
                Err(err)
            }
            Err(_) => {
                // Writer thread exited or panicked without sending a receipt.
                self.pending = 0;
                Err(anyhow!("PNG writer failed"))
            }
        }
    }
}

impl Drop for OrderedWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_and_compact_png_preserve_every_channel() -> Result<()> {
        for (w, h) in [(1, 1), (333, 245), (128, 17)] {
            let pixels: Vec<_> = (0..w * h * 4).map(|i| (i * 73 + i / 13) as u8).collect();
            for compact in [false, true] {
                let png = encode(w, h, &pixels, compact)?;
                let mut reader = png::Decoder::new(std::io::Cursor::new(png.bytes)).read_info()?;
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                let info = reader.next_frame(&mut decoded)?;
                assert_eq!((info.width, info.height), (w, h));
                assert_eq!(info.color_type, png::ColorType::Rgba);
                assert_eq!(info.bit_depth, png::BitDepth::Eight);
                assert_eq!(decoded[..info.buffer_size()], pixels);
            }
        }
        Ok(())
    }

    #[test]
    fn file_identity_key_matches_hardlinks_and_distinguishes_distinct_files() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("apmi_output_fid_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp)?;
        let a = tmp.join("orig.bin");
        let b = tmp.join("hardlink.bin");
        let c = tmp.join("other.bin");
        fs::write(&a, b"hello")?;
        fs::write(&c, b"hello")?;
        fs::hard_link(&a, &b)?;

        let id_a = file_identity_key(&a).expect("orig identity");
        let id_b = file_identity_key(&b).expect("hardlink identity");
        let id_c = file_identity_key(&c).expect("other identity");
        assert_eq!(id_a, id_b, "hardlinked paths must share file identity");
        assert_ne!(id_a, id_c, "distinct files must have distinct identities");
        assert!(file_identity_key(&tmp.join("missing.bin")).is_none());

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn queue_rejects_zero_dims_and_wait_one_clears_pending_on_disconnect() {
        let empty = Arc::new(ProtectedInputs::default());
        assert!(Queue::new(0, 16, true, false, false, empty.clone()).is_err());
        assert!(Queue::new(16, 0, false, false, false, empty).is_err());
        let (tx, _rx) = mpsc::channel::<Pending>();
        let (notify, done) = mpsc::channel::<Result<()>>();
        drop(notify);
        let mut writer = OrderedWriter {
            tx: Some(tx),
            done,
            handle: None,
            pending: 3,
            limit: 4,
        };
        assert!(writer.wait_one().is_err());
        assert_eq!(writer.pending, 0);
    }

    #[test]
    fn write_time_guard_rejects_hardlink_beyond_frame_16() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("apmi_output_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("seq"))?;
        let protected_in = tmp.join("input_texture.png");
        let frame20_link = tmp.join("seq").join("frame_0020.png");
        let frame21_ok = tmp.join("seq").join("frame_0021.png");
        fs::write(&protected_in, b"ORIGINAL_INPUT_BYTES")?;
        fs::hard_link(&protected_in, &frame20_link)?;

        let mut protected = ProtectedInputs::default();
        protected
            .file_keys
            .insert(crate::normalized_path_key(&protected_in), "tex_override".into());
        if let Some(fid) = file_identity_key(&protected_in) {
            protected.file_fids.insert(fid, "tex_override".into());
        }
        let protected = Arc::new(protected);

        // Non-threaded Queue::submit immediately rejects overwriting frame 20 via hardlink.
        let mut q = Queue::new(1, 1, false, false, false, protected.clone())?;
        let err = q
            .submit(
                Ticket {
                    path: frame20_link.clone(),
                    pose_done: None,
                    description: "frame20".into(),
                    started: Instant::now(),
                },
                vec![255, 0, 0, 255],
                (1, [1.0, 0.0, 0.0]),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("same file identity"), "{err}");
        assert_eq!(
            fs::read(&protected_in)?,
            b"ORIGINAL_INPUT_BYTES",
            "protected input must remain untouched"
        );

        // Unrelated frame 21 writes cleanly.
        q.submit(
            Ticket {
                path: frame21_ok.clone(),
                pose_done: None,
                description: "frame21".into(),
                started: Instant::now(),
            },
            vec![0, 255, 0, 255],
            (1, [0.0, 1.0, 0.0]),
        )?;
        assert!(frame21_ok.is_file());

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn write_time_guard_rejects_output_to_output_hardlink_collisions() -> Result<()> {
        use std::io::Write;
        let tmp = std::env::temp_dir().join(format!("apmi_output_o2o_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("seq"))?;

        // 1. Sidecar (metrics_csv) created first; unsampled frame 20 is an NTFS hardlink to it ->
        //    Queue::write must reject frame 20 cleanly without overwriting metrics_csv.
        let metrics_csv = tmp.join("metrics.csv");
        let frame20_csv_link = tmp.join("seq").join("frame_0020.png");
        fs::write(&metrics_csv, b"preexisting")?;
        fs::hard_link(&metrics_csv, &frame20_csv_link)?;

        let protected = Arc::new(ProtectedInputs::default());
        {
            let mut f = protected.create_protected_file(&metrics_csv, "sequence.metrics_csv")?;
            f.write_all(b"frame,time_sec\n0,0.0\n")?;
            f.flush()?;
        }

        let mut q = Queue::new(1, 1, false, false, false, protected.clone())?;
        let err_csv = q
            .submit(
                Ticket {
                    path: frame20_csv_link.clone(),
                    pose_done: None,
                    description: "frame20".into(),
                    started: Instant::now(),
                },
                vec![255, 0, 0, 255],
                (1, [1.0, 0.0, 0.0]),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err_csv.contains("previously written output") && err_csv.contains("same file identity"),
            "{err_csv}"
        );
        assert_eq!(
            fs::read(&metrics_csv)?,
            b"frame,time_sec\n0,0.0\n",
            "metrics_csv must remain untouched when frame 20 hardlink collides"
        );

        // 2. Frame 21 written first; later export_palettes_apmr hardlinked to frame 21 ->
        //    write_protected_file must reject APMR without overwriting frame 21 PNG.
        let frame21 = tmp.join("seq").join("frame_0021.png");
        let apmr_link = tmp.join("palettes_link.apmr");
        q.submit(
            Ticket {
                path: frame21.clone(),
                pose_done: None,
                description: "frame21".into(),
                started: Instant::now(),
            },
            vec![0, 255, 0, 255],
            (1, [0.0, 1.0, 0.0]),
        )?;
        let frame21_bytes = fs::read(&frame21)?;
        fs::hard_link(&frame21, &apmr_link)?;
        let err_apmr = protected
            .write_protected_file(&apmr_link, "sequence.export_palettes_apmr", b"APMR_CLOBBER")
            .unwrap_err()
            .to_string();
        assert!(
            err_apmr.contains("previously written output") && err_apmr.contains("same file identity"),
            "{err_apmr}"
        );
        assert_eq!(
            fs::read(&frame21)?,
            frame21_bytes,
            "frame 21 PNG must remain untouched when APMR hardlink collides"
        );

        // 3. Pre-existing planned output (export_palettes_apmr) hardlinked to unsampled frame 22:
        //    frame 22 is rejected before clobbering the planned output, while the planned output
        //    itself still writes cleanly to its own path.
        let planned_apmr = tmp.join("planned.apmr");
        let frame22_apmr_link = tmp.join("seq").join("frame_0022.png");
        fs::write(&planned_apmr, b"OLD_APMR")?;
        fs::hard_link(&planned_apmr, &frame22_apmr_link)?;
        let mut planned_guard = ProtectedInputs::default();
        if let Some(fid) = file_identity_key(&planned_apmr) {
            planned_guard.planned_output_fids.insert(
                fid,
                (
                    crate::normalized_path_key(&planned_apmr),
                    "sequence.export_palettes_apmr".into(),
                ),
            );
        }
        let planned_guard = Arc::new(planned_guard);
        let mut q2 = Queue::new(1, 1, false, false, false, planned_guard.clone())?;
        let err_planned = q2
            .submit(
                Ticket {
                    path: frame22_apmr_link,
                    pose_done: None,
                    description: "frame22".into(),
                    started: Instant::now(),
                },
                vec![0, 0, 255, 255],
                (1, [0.0, 0.0, 1.0]),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err_planned.contains("planned output") && err_planned.contains("same file identity"),
            "{err_planned}"
        );
        assert_eq!(fs::read(&planned_apmr)?, b"OLD_APMR");
        planned_guard.write_protected_file(
            &planned_apmr,
            "sequence.export_palettes_apmr",
            b"NEW_APMR",
        )?;
        assert_eq!(fs::read(&planned_apmr)?, b"NEW_APMR");

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }
}
