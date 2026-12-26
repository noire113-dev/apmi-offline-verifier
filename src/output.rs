//! Bounded GPU readbacks followed by concurrent lossless PNG encoding.
//! File writes and status messages stay in submission order. No Direct3D
//! resources or handles are sent to the encoders.
use crate::dx11::{Dx11Renderer, IngamePostParams};
use crate::resolve::{self, Mapped, Resolver, Totals};
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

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
}

impl Queue {
    pub fn new(w: u32, h: u32, burst: bool, compact: bool, profile: bool) -> Result<Self> {
        let pixels = (w as usize) * (h as usize);
        // Bound extra staging to ~96 MiB and the concurrently encoded RGBA
        // inputs to ~128 MiB (apart from one unavoidable in-flight frame).
        let depth = if burst {
            (96 * 1024 * 1024 / (pixels * 5)).clamp(1, 3)
        } else {
            1
        };
        let cores = thread::available_parallelism().map_or(1, |x| x.get());
        let workers = if burst {
            (128 * 1024 * 1024 / (pixels * 4))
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
                Some(OrderedWriter::new(profile, workers)?)
            } else {
                None
            },
        })
    }

    pub fn enqueue(
        &mut self,
        dx: &mut Dx11Renderer,
        pass: &Resolver,
        params: &IngamePostParams,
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
        dx.enqueue_post(
            &pass.color_srv(),
            self.width,
            self.height,
            params,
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
            Self::write(self.profile, ticket, totals, elapsed, encoded)
        }
    }

    fn write(
        profile: bool,
        ticket: Ticket,
        (count, sum): Totals,
        elapsed: f64,
        png: Encoded,
    ) -> Result<()> {
        let started = Instant::now();
        let path = &ticket.path;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        fs::write(path, png.bytes).with_context(|| format!("write PNG {}", path.display()))?;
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
    fn new(profile: bool, limit: usize) -> Result<Self> {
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
                            Queue::write(profile, work.ticket, work.totals, work.before_encode, png)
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
        let result = self.done.recv().context("PNG writer failed")?;
        self.pending -= 1;
        if result.is_err() {
            // The writer exits on its first error. Later jobs have no receipt.
            self.pending = 0;
        }
        result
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
}
