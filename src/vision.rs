//! Self-contained vision encoder + multimodal projector for LFM3-VL-2B.
//!
//! Loads the `mmproj-LFM3-VL-2B-BF16.gguf` projector file directly (private
//! GGUF reader below; no third-party crates) and runs the full LFM3-VL vision
//! tower on the CPU:
//!
//! ```text
//! patches (1536 = c3 * t2 * 16 * 16) in merge-block order (HF pixel_values)
//!   -> reorder to raster order (position = (row, col) per token)
//!   -> patch embedding: Linear(1536 -> 1024), input flattened as
//!      (channel, temporal_slice, patch_y, patch_x); the GGUF stores one
//!      16x16x3 kernel per temporal slice (W0, W1).
//!   -> embedding RMSNorm (eps 1e-5)
//!   -> 14 layers, raster order throughout:
//!        conv layers (0,1,3,5,7,9,11,13):
//!          RMSNorm -> in_proj 1024->3072 -> chunks B, C, X
//!          gated = B * X -> depthwise 3x3 conv (pad 1, zero) over the raster grid
//!          cur = C * conv(gated) -> out_proj 1024->1024 -> residual
//!        attention layers (2,4,6,8,10,12):
//!          RMSNorm -> q 1024->1024, k/v 1024->512
//!          per-head RMSNorm (64) on q,k -> axial 2D RoPE (head_dim 64,
//!          16 freqs for row, 16 for col, pairs (d, d+32))
//!          bidirectional GQA (16 q heads, 8 kv heads, scale 1/8) -> out_proj
//!          -> residual
//!        both: RMSNorm -> ffn down(silu(gate) * up) (1024->2560->1024) -> residual
//!   -> projector: LayerNorm (eps 1e-6, learned affine) per 1024-token
//!      -> reorder raster -> merge-block order, concatenate each 2x2 block of
//!         4 tokens into 4096 features
//!      -> Linear 4096->4096 + bias -> exact GELU (erf) -> Linear 4096->2048 + bias
//!   -> [grid_h/2 * grid_w/2, 2048] in merge-block order (one row per image token)
//! ```
//!
//! All tensor layouts follow the GGUF conventions of the shipped mmproj, so
//! every weight is used as stored once BF16/F16 is converted to f32:
//! `[out, in]` row-major for linears, `[oc, kh, kw]` for the depthwise kernels.
//!
//! Input conventions:
//! * [`VisionImage::patches`] holds `grid_h * grid_w` patches of 1536 f32 in
//!   HF `pixel_values` order: merge blocks `(grid_h/2, grid_w/2)` in row-major
//!   order, each block's 2x2 patches ordered `(mh, mw)`, each patch flattened
//!   as `(channel, temporal_slice, patch_y, patch_x)`.
//! * [`VisionEncoder::encode_raster`] instead takes patches in raster order
//!   (token `p = row * grid_w + col`), which is the order the transformer
//!   layers run in. `encode` is the convenience wrapper that reorders the
//!   merge-block input to raster before calling the same implementation.
//!
//! Compute kernels: runtime-dispatched AVX2+FMA (with scalar fallback) tiled
//! GEMM (weights converted to f32 and panel-packed at load time) and blocked
//! attention, multithreaded with `std::thread::scope`. Weights occupy ~0.76 GB
//! resident; per-image scratch buffers are reused across layers and calls
//! (guarded by a mutex, so `encode(&self)` is `Sync`). Setting the environment
//! variable `BRR_VISION_SCALAR` forces the scalar fallback paths (for tests).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use crate::pool::Pool;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Model constants (validated against GGUF metadata at load)
// ---------------------------------------------------------------------------

const HIDDEN: usize = 1024;
const FFN: usize = 2560;
const N_LAYERS: usize = 14;
const N_HEADS: usize = 16;
const N_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const PATCH_SIZE: usize = 16;
const PATCH_CHANNELS: usize = 3;
const PATCH_RAW: usize = PATCH_CHANNELS * PATCH_SIZE * PATCH_SIZE; // 768, one temporal slice
const PATCH_DIM: usize = 2 * PATCH_RAW; // 1536, both temporal slices
const MERGE: usize = 2;
const MERGE2: usize = MERGE * MERGE;
const PROJ_IN: usize = HIDDEN * MERGE2; // 4096
const PROJ_HIDDEN: usize = 4096;
const OUT_DIM: usize = 2048;
const VISION_ROPE_THETA: f64 = 1_000_000.0;
const ROPE_FREQS: usize = HEAD_DIM / 4; // 16 per axis
const PROJECTOR_LN_EPS: f32 = 1e-6;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// One image for the vision tower.
///
/// `grid_h` / `grid_w` are the patch grid dimensions (resized_height / 16,
/// resized_width / 16; both must be even). `patches` is in merge-block order
/// matching the HF image processor's `pixel_values`: 1536 f32 per patch,
/// flattened as `(channel, temporal, patch_y, patch_x)` with the temporal
/// slice duplicated for still images.
#[derive(Clone, Debug)]
pub struct VisionImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub patches: Vec<f32>,
}

impl VisionImage {
    /// Number of language-model image tokens produced for this grid.
    pub fn num_image_tokens(&self) -> usize {
        (self.grid_h / MERGE) * (self.grid_w / MERGE)
    }
}

/// Loaded LFM3-VL vision encoder + multimodal projector.
pub struct VisionEncoder {
    patch_w: Vec<f32>, // [HIDDEN, PATCH_DIM]: (channel, temporal, patch_y, patch_x)
    embed_norm: Vec<f32>,
    layers: Vec<Layer>,
    projector: Projector,
    norm_eps: f32,
    inv_freq: [f32; ROPE_FREQS],
    threads: usize,
    /// Reusable inference scratch buffers (encode takes &self; the mutex
    /// serializes concurrent encodes sharing the buffers).
    ws: Mutex<Workspace>,
    /// Optional runtime-loaded OpenCL GPU offload for large f32 GEMMs.
    gpu: Option<Arc<crate::opencl::GpuGemm>>,
}

// All linear weights below are stored panel-packed as [n/16][k][16] f32
// (see `pack_panels`), not as plain [n, k] rows.

struct Layer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    ffn: Ffn,
    op: Op,
}

enum Op {
    Conv(ConvBlock),
    Attn(AttnBlock),
}

struct Ffn {
    /// gate/up columns interleaved in pairs [g0,u0,g1,u1,...], packed as
    /// [FFN/8][HIDDEN][16] panels (2*FFN rows total, matching pack_panels).
    gate_up: Vec<f32>,
    /// [HIDDEN, FFN]
    down: Vec<f32>,
}

struct ConvBlock {
    /// [3*HIDDEN, HIDDEN]
    in_proj: Vec<f32>,
    /// [HIDDEN, HIDDEN]
    out_proj: Vec<f32>,
    /// depthwise 3x3 kernels transposed to [9, HIDDEN] (tap, channel)
    spatial_t: Vec<f32>,
}

struct AttnBlock {
    q: Vec<f32>,    // [HIDDEN, HIDDEN]
    k: Vec<f32>,    // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    v: Vec<f32>,    // [N_KV_HEADS*HEAD_DIM, HIDDEN]
    out: Vec<f32>,  // [HIDDEN, HIDDEN]
    q_norm: Vec<f32>, // [HEAD_DIM]
    k_norm: Vec<f32>, // [HEAD_DIM]
}

struct Projector {
    norm_w: Vec<f32>, // [HIDDEN]
    norm_b: Vec<f32>, // [HIDDEN]
    w0: Vec<f32>,     // [PROJ_HIDDEN, PROJ_IN]
    b0: Vec<f32>,     // [PROJ_HIDDEN]
    w2: Vec<f32>,     // [OUT_DIM, PROJ_HIDDEN]
    b2: Vec<f32>,     // [OUT_DIM]
}

fn gpu_eligible(_threads: usize) -> bool {
    if crate::kernels::env_on("BRR_NO_GPU") {
        return false;
    }
    match std::env::var("BRR_GPU").ok().as_deref() {
        Some("1") | Some("true") | Some("on") => true,
        Some("0") | Some("false") | Some("off") => false,
        // GPU offload is opt-in until a CPU-vs-GPU bitwise golden test
        // proves bit-identical results (fast-math-free builds still
        // contract FMAs differently); auto-enabling it at low thread
        // counts violated default-path bit parity.
        _ => false,
    }
}

fn load_patch(g: &Gguf, file: &mut File) -> Result<Vec<f32>, String> {
    let w0 = g.tensor_f32_file(file, "v.patch_embd.weight", &[16, 16, 3, 1024])?;
    let w1 = g.tensor_f32_file(file, "v.patch_embd.weight.1", &[16, 16, 3, 1024])?;
    // Uninitialized: the channel loops below write every element.
    let mut patch_raw = uninit_vec::<f32>(HIDDEN * PATCH_DIM);
    for o in 0..HIDDEN {
        for c in 0..PATCH_CHANNELS {
            let dst = o * PATCH_DIM + c * 2 * 256;
            let src = o * PATCH_RAW + c * 256;
            patch_raw[dst..dst + 256].copy_from_slice(&w0[src..src + 256]);
            patch_raw[dst + 256..dst + 512].copy_from_slice(&w1[src..src + 256]);
        }
    }
    Ok(pack_panels(&patch_raw, HIDDEN, PATCH_DIM))
}

fn load_layer(g: &Gguf, file: &mut File, il: usize) -> Result<Layer, String> {
    let p = format!("v.blk.{il}.");
    let has_conv = g.has_tensor(&format!("{p}conv2d_in_proj.weight"));
    let has_attn = g.has_tensor(&format!("{p}attn_q.weight"));
    if has_conv == has_attn {
        return Err(format!(
            "layer {il}: ambiguous layer type (conv tensors: {has_conv}, attention tensors: {has_attn})"
        ));
    }
    let ln1 = g.tensor_f32_file(file, &format!("{p}ln1.weight"), &[HIDDEN])?;
    let ln2 = g.tensor_f32_file(file, &format!("{p}ln2.weight"), &[HIDDEN])?;
    let gate = g.tensor_f32_file(file, &format!("{p}ffn_gate.weight"), &[HIDDEN, FFN])?;
    let up = g.tensor_f32_file(file, &format!("{p}ffn_up.weight"), &[HIDDEN, FFN])?;
    let down = g.tensor_f32_file(file, &format!("{p}ffn_down.weight"), &[FFN, HIDDEN])?;
    let gate_up = pack_gate_up_interleaved(&gate, &up, FFN, HIDDEN);
    drop(gate);
    drop(up);
    let ffn = Ffn {
        gate_up,
        down: pack_panels(&down, HIDDEN, FFN),
    };
    drop(down);
    let op = if has_conv {
        let in_proj_raw =
            g.tensor_f32_file(file, &format!("{p}conv2d_in_proj.weight"), &[HIDDEN, 3 * HIDDEN])?;
        let in_proj = pack_panels(&in_proj_raw, 3 * HIDDEN, HIDDEN);
        drop(in_proj_raw);
        let out_proj_raw =
            g.tensor_f32_file(file, &format!("{p}conv2d_out_proj.weight"), &[HIDDEN, HIDDEN])?;
        let out_proj = pack_panels(&out_proj_raw, HIDDEN, HIDDEN);
        drop(out_proj_raw);
        let spatial = g.tensor_f32_file(file, &format!("{p}conv2d_spatial.weight"), &[3, 3, 1, HIDDEN])?;
        let mut spatial_t = vec![0f32; 9 * HIDDEN];
        for oc in 0..HIDDEN {
            for tap in 0..9 {
                spatial_t[tap * HIDDEN + oc] = spatial[oc * 9 + tap];
            }
        }
        Op::Conv(ConvBlock {
            in_proj,
            out_proj,
            spatial_t,
        })
    } else {
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        let mut load_packed = |name: &str, dims: &[usize]| -> Result<Vec<f32>, String> {
            let raw = g.tensor_f32_file(file, name, dims)?;
            Ok(pack_panels(&raw, dims[1], dims[0]))
        };
        Op::Attn(AttnBlock {
            q: load_packed(&format!("{p}attn_q.weight"), &[HIDDEN, HIDDEN])?,
            k: load_packed(&format!("{p}attn_k.weight"), &[HIDDEN, kv_dim])?,
            v: load_packed(&format!("{p}attn_v.weight"), &[HIDDEN, kv_dim])?,
            out: load_packed(&format!("{p}attn_out.weight"), &[HIDDEN, HIDDEN])?,
            q_norm: g.tensor_f32_file(file, &format!("{p}attn_q_norm.weight"), &[HEAD_DIM])?,
            k_norm: g.tensor_f32_file(file, &format!("{p}attn_k_norm.weight"), &[HEAD_DIM])?,
        })
    };
    Ok(Layer { ln1, ln2, ffn, op })
}

#[allow(dead_code)]
fn load_projector(g: &Gguf, file: &mut File) -> Result<Projector, String> {
    let w0_raw = g.tensor_f32_file(file, "mm.0.weight", &[PROJ_IN, PROJ_HIDDEN])?;
    let w0 = pack_panels(&w0_raw, PROJ_HIDDEN, PROJ_IN);
    drop(w0_raw);
    let w2_raw = g.tensor_f32_file(file, "mm.2.weight", &[PROJ_HIDDEN, OUT_DIM])?;
    let w2 = pack_panels(&w2_raw, OUT_DIM, PROJ_HIDDEN);
    drop(w2_raw);
    Ok(Projector {
        norm_w: g.tensor_f32_file(file, "mm.input_norm.weight", &[HIDDEN])?,
        norm_b: g.tensor_f32_file(file, "mm.input_norm.bias", &[HIDDEN])?,
        w0,
        b0: g.tensor_f32_file(file, "mm.0.bias", &[PROJ_HIDDEN])?,
        w2,
        b2: g.tensor_f32_file(file, "mm.2.bias", &[OUT_DIM])?,
    })
}

impl VisionEncoder {
    /// Load the vision encoder weights from an LFM3-VL mmproj GGUF file.
    pub fn load(mmproj_gguf: &Path) -> Result<Self, String> {
        let g = Gguf::open(mmproj_gguf)?;
        validate_metadata(&g)?;

        let norm_eps = g
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        if !(norm_eps.is_finite() && norm_eps > 0.0 && norm_eps < 1e-2) {
            return Err(format!("invalid vision norm epsilon {norm_eps}"));
        }

        // Parallel tensor loading: the 379 MB mmproj is otherwise converted and
        // panel-packed sequentially, which costs ~1.2 s per image process.
        // Workers read disjoint tensors through their own file handles via
        // `pread`-style seek+read, so no shared cursor is mutated.
        enum LoadOut {
            Patch(Vec<f32>),
            Embed(Vec<f32>),
            Layer(Layer),
            ProjW0(Vec<f32>),
            ProjW2(Vec<f32>),
            ProjSmall(ProjectorSmall),
        }
        struct ProjectorSmall {
            norm_w: Vec<f32>,
            norm_b: Vec<f32>,
            b0: Vec<f32>,
            b2: Vec<f32>,
        }
        let ntasks = N_LAYERS + 5; // proj w0, proj w2, patch, embed, proj small, layers (fetched in this order)
        // Projector w0/w2 are the two largest single tensors; fetching them
        // first keeps them off the tail of the load (workers previously
        // reached them last and finished idle while w0 packed alone).
        let nworkers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(ntasks);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<Result<LoadOut, String>>>> =
            (0..ntasks).map(|_| std::sync::Mutex::new(None)).collect();
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..nworkers {
                let slots = &slots;
                let next = &next;
                let first_err = &first_err;
                let g = &g;
                scope.spawn(move || {
                    let mut file = match File::open(mmproj_gguf) {
                        Ok(f) => f,
                        Err(e) => {
                            let mut er = first_err.lock().unwrap();
                            if er.is_none() {
                                *er = Some(format!("cannot open {}: {e}", mmproj_gguf.display()));
                            }
                            return;
                        }
                    };
                    loop {
                        if first_err.lock().unwrap().is_some() {
                            break;
                        }
                        let task = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if task >= ntasks {
                            break;
                        }
                        let res = match task {
                            0 => g
                                .tensor_packed_file(&mut file, "mm.0.weight", &[PROJ_IN, PROJ_HIDDEN])
                                .map(LoadOut::ProjW0),
                            1 => g
                                .tensor_packed_file(&mut file, "mm.2.weight", &[PROJ_HIDDEN, OUT_DIM])
                                .map(LoadOut::ProjW2),
                            2 => load_patch(g, &mut file).map(LoadOut::Patch),
                            3 => g
                                .tensor_f32_file(&mut file, "v.embedding_norm.weight", &[HIDDEN])
                                .map(LoadOut::Embed),
                            4 => (|| -> Result<ProjectorSmall, String> {
                                Ok(ProjectorSmall {
                                    norm_w: g.tensor_f32_file(&mut file, "mm.input_norm.weight", &[HIDDEN])?,
                                    norm_b: g.tensor_f32_file(&mut file, "mm.input_norm.bias", &[HIDDEN])?,
                                    b0: g.tensor_f32_file(&mut file, "mm.0.bias", &[PROJ_HIDDEN])?,
                                    b2: g.tensor_f32_file(&mut file, "mm.2.bias", &[OUT_DIM])?,
                                })
                            })()
                            .map(LoadOut::ProjSmall),
                            _ => load_layer(g, &mut file, task - 5).map(LoadOut::Layer),
                        };
                        if let Err(e) = &res {
                            let mut er = first_err.lock().unwrap();
                            if er.is_none() {
                                *er = Some(e.clone());
                            }
                        }
                        *slots[task].lock().unwrap() = Some(res);
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        let mut outputs: Vec<Option<LoadOut>> = Vec::with_capacity(ntasks);
        for (i, slot) in slots.into_iter().enumerate() {
            let v = slot.into_inner().unwrap().ok_or_else(|| format!("vision load task {i} did not run"))?;
            outputs.push(Some(v?));
        }
        let patch_w = match outputs[2].take().unwrap() {
            LoadOut::Patch(v) => v,
            _ => return Err("internal: patch slot mismatch".into()),
        };
        let embed_norm = match outputs[3].take().unwrap() {
            LoadOut::Embed(v) => v,
            _ => return Err("internal: embed slot mismatch".into()),
        };
        let mut layers = Vec::with_capacity(N_LAYERS);
        let (mut n_conv, mut n_attn) = (0usize, 0usize);
        for il in 0..N_LAYERS {
            match outputs[5 + il].take().unwrap() {
                LoadOut::Layer(l) => {
                    match l.op {
                        Op::Conv(_) => n_conv += 1,
                        Op::Attn(_) => n_attn += 1,
                    }
                    layers.push(l);
                }
                _ => return Err("internal: layer slot mismatch".into()),
            }
        }
        if n_conv != 8 || n_attn != 6 {
            return Err(format!(
                "unexpected layer mix: {n_conv} conv + {n_attn} attention (expected 8 + 6)"
            ));
        }
        let w0 = match outputs[0].take().unwrap() {
            LoadOut::ProjW0(w) => w,
            _ => return Err("internal: projector w0 slot mismatch".into()),
        };
        let w2 = match outputs[1].take().unwrap() {
            LoadOut::ProjW2(w) => w,
            _ => return Err("internal: projector w2 slot mismatch".into()),
        };
        let ps = match outputs[4].take().unwrap() {
            LoadOut::ProjSmall(p) => p,
            _ => return Err("internal: projector small slot mismatch".into()),
        };
        let projector = Projector {
            norm_w: ps.norm_w,
            norm_b: ps.norm_b,
            w0,
            b0: ps.b0,
            w2,
            b2: ps.b2,
        };

        let mut inv_freq = [0f32; ROPE_FREQS];
        for (k, f) in inv_freq.iter_mut().enumerate() {
            // 1 / (theta ^ (2k / 32)), same as the reference float32 computation
            *f = (1.0f64 / VISION_ROPE_THETA.powf((2 * k) as f64 / (ROPE_FREQS * 2) as f64)) as f32;
        }

        let threads = crate::pool::physical_cores().clamp(1, 8);

        // GPU offload auto-enables only when CPU parallelism is constrained
        // (<=2 threads), where the iGPU adds throughput without stealing a
        // compute-saturated CPU's power budget. `BRR_GPU=1` forces it on for
        // any thread count (and `BRR_GPU=0`/`BRR_NO_GPU=1` disables it).
        let gpu = if gpu_eligible(threads) {
            crate::opencl::GpuGemm::new().map(Arc::new)
        } else {
            None
        };
        if crate::kernels::env_on("BRR_GPU_DEBUG") {
            eprintln!("[vision] GPU offload: {}", if gpu.is_some() { "enabled" } else { "unavailable/disabled" });
        }
        Ok(Self {
            patch_w,
            embed_norm,
            layers,
            projector,
            norm_eps,
            inv_freq,
            threads,
            ws: Mutex::new(Workspace::default()),
            gpu,
        })
    }

    /// Encode an image whose patches are in HF merge-block order (`pixel_values`).
    /// Returns `[grid_h/2 * grid_w/2, 2048]` row-major, one row per image token,
    /// in merge-block order.
    pub fn encode(&self, image: &VisionImage) -> Result<Vec<f32>, String> {
        let (gh, gw) = (image.grid_h, image.grid_w);
        let n = self.check_grid(gh, gw)?;
        if image.patches.len() != n * PATCH_DIM {
            return Err(format!(
                "patches length {} != grid {}x{} * {PATCH_DIM} = {}",
                image.patches.len(),
                gh,
                gw,
                n * PATCH_DIM
            ));
        }
        let mut guard = self.lock_ws();
        let ws = &mut *guard;
        // Reorder merge-block patches -> raster tokens (reuse the cached buffer).
        let mut x0 = std::mem::take(&mut ws.x0);
        x0.resize(n * PATCH_DIM, 0.0);
        let nbw = gw / MERGE;
        for row in 0..gh {
            for col in 0..gw {
                let dst = row * gw + col;
                let block = (row / MERGE) * nbw + (col / MERGE);
                let src = block * MERGE2 + (row % MERGE) * MERGE + (col % MERGE);
                x0[dst * PATCH_DIM..(dst + 1) * PATCH_DIM]
                    .copy_from_slice(&image.patches[src * PATCH_DIM..(src + 1) * PATCH_DIM]);
            }
        }
        let out = self.forward_ws(ws, &x0, gh, gw, |_, _| {});
        ws.x0 = x0;
        Ok(out)
    }

    /// Encode patches already in raster (row-major token) order.
    ///
    /// `patches_raster` holds `grid_h * grid_w` patches of 1536 f32, token
    /// `p = row * grid_w + col` at offset `p * 1536`. Output is identical to
    /// [`Self::encode`]: `[grid_h/2 * grid_w/2, 2048]` in merge-block order.
    pub fn encode_raster(
        &self,
        patches_raster: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>, String> {
        let n = self.check_grid(grid_h, grid_w)?;
        if patches_raster.len() != n * PATCH_DIM {
            return Err(format!(
                "patches length {} != grid {}x{} * {PATCH_DIM} = {}",
                patches_raster.len(),
                grid_h,
                grid_w,
                n * PATCH_DIM
            ));
        }
        let mut guard = self.lock_ws();
        Ok(self.forward_ws(&mut *guard, patches_raster, grid_h, grid_w, |_, _| {}))
    }

    /// Number of worker threads used by compute kernels (default: available
    /// parallelism clamped to 1..=8).
    pub fn num_threads(&self) -> usize {
        self.threads
    }

    /// Set the number of worker threads (clamped to at least 1).
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
        let want = gpu_eligible(self.threads);
        if want && self.gpu.is_none() {
            self.gpu = crate::opencl::GpuGemm::new().map(Arc::new);
        } else if !want && self.gpu.is_some() {
            self.gpu = None;
        }
    }

    fn lock_ws(&self) -> std::sync::MutexGuard<'_, Workspace> {
        self.ws.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn check_grid(&self, grid_h: usize, grid_w: usize) -> Result<usize, String> {
        if grid_h == 0 || grid_w == 0 {
            return Err("grid dimensions must be non-zero".into());
        }
        if grid_h % MERGE != 0 || grid_w % MERGE != 0 {
            return Err(format!(
                "grid {grid_h}x{grid_w} must be divisible by spatial merge size {MERGE}"
            ));
        }
        // Guard against absurd allocations (65536 patches = 2048x2048 px input).
        grid_h
            .checked_mul(grid_w)
            .filter(|n| *n <= (1 << 16))
            .ok_or_else(|| format!("grid {grid_h}x{grid_w} is too large (max 65536 patches)"))
    }

    /// Test/debug entry point: run the pipeline from raster-ordered 1536-value
    /// patches and observe every layer through `hook` (usize::MAX = embedding
    /// norm output, then layer index). Output is identical to `encode_raster`.
    #[allow(dead_code)] // exercised by tests (layer-by-layer comparison against HF)
    fn forward_from_raster_pixels(
        &self,
        x0: &[f32],
        gh: usize,
        gw: usize,
        hook: impl FnMut(usize, &[f32]),
    ) -> Vec<f32> {
        let mut guard = self.lock_ws();
        self.forward_ws(&mut *guard, x0, gh, gw, hook)
    }

    /// Full pipeline starting from raster-ordered patch pixels, reusing the
    /// buffers in `ws` (no per-layer allocations beyond transient scratch).
    fn forward_ws(
        &self,
        ws: &mut Workspace,
        x0: &[f32],
        gh: usize,
        gw: usize,
        mut hook: impl FnMut(usize, &[f32]),
    ) -> Vec<f32> {
        let n = gh * gw;
        let threads = self.threads;
        if let Some(m) = VPROF.get() { m.lock().unwrap().clear(); }

        // Patch embedding + embedding RMSNorm.
        let mut hidden_v = std::mem::take(&mut ws.hidden);
        ensure(&mut hidden_v, n * HIDDEN);
        let hidden = &mut hidden_v[..n * HIDDEN];
        let et0 = std::time::Instant::now();
        gemm(x0, n, PATCH_DIM, &self.patch_w, HIDDEN, hidden, threads, self.gpu.as_deref());
        vprof_add("embed.gemm", et0.elapsed().as_secs_f64());
        let et1 = std::time::Instant::now();
        rmsnorm_inplace(hidden, &self.embed_norm, self.norm_eps, threads);
        vprof_add("embed.norm", et1.elapsed().as_secs_f64());
        hook(usize::MAX, hidden);

        // Axial RoPE tables (row and column cos/sin per raster token).
        let rt_len = n * ROPE_FREQS;
        ensure(&mut ws.cos_h, rt_len);
        ensure(&mut ws.sin_h, rt_len);
        ensure(&mut ws.cos_w, rt_len);
        ensure(&mut ws.sin_w, rt_len);
        // sin/cos depend only on the row (resp. column), so compute each
        // distinct (row, k) / (col, k) pair once and expand per token.
        // Identical sin_cos arguments => bit-identical tables.
        let mut row_cos = vec![0f32; gh * ROPE_FREQS];
        let mut row_sin = vec![0f32; gh * ROPE_FREQS];
        let mut col_cos = vec![0f32; gw * ROPE_FREQS];
        let mut col_sin = vec![0f32; gw * ROPE_FREQS];
        for row in 0..gh {
            for k in 0..ROPE_FREQS {
                let (s, c) = (row as f32 * self.inv_freq[k]).sin_cos();
                row_cos[row * ROPE_FREQS + k] = c;
                row_sin[row * ROPE_FREQS + k] = s;
            }
        }
        for col in 0..gw {
            for k in 0..ROPE_FREQS {
                let (s, c) = (col as f32 * self.inv_freq[k]).sin_cos();
                col_cos[col * ROPE_FREQS + k] = c;
                col_sin[col * ROPE_FREQS + k] = s;
            }
        }
        for row in 0..gh {
            for col in 0..gw {
                let p = row * gw + col;
                ws.cos_h[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]
                    .copy_from_slice(&row_cos[row * ROPE_FREQS..(row + 1) * ROPE_FREQS]);
                ws.sin_h[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]
                    .copy_from_slice(&row_sin[row * ROPE_FREQS..(row + 1) * ROPE_FREQS]);
                ws.cos_w[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]
                    .copy_from_slice(&col_cos[col * ROPE_FREQS..(col + 1) * ROPE_FREQS]);
                ws.sin_w[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]
                    .copy_from_slice(&col_sin[col * ROPE_FREQS..(col + 1) * ROPE_FREQS]);
            }
        }
        let rope = RopeTables {
            cos_h: &ws.cos_h[..rt_len],
            sin_h: &ws.sin_h[..rt_len],
            cos_w: &ws.cos_w[..rt_len],
            sin_w: &ws.sin_w[..rt_len],
        };

        ensure(&mut ws.normed, n * HIDDEN);
        ensure(&mut ws.delta, n * HIDDEN);
        let nt0 = std::time::Instant::now();
        rmsnorm_into(
            hidden,
            &self.layers[0].ln1,
            self.norm_eps,
            &mut ws.normed[..n * HIDDEN],
            threads,
        );
        vprof_add("layer.norm1", nt0.elapsed().as_secs_f64());
        for (li, layer) in self.layers.iter().enumerate() {
            match &layer.op {
                Op::Conv(c) => conv_forward(
                    c,
                    &ws.normed[..n * HIDDEN],
                    gh,
                    gw,
                    threads,
                    self.gpu.as_deref(),
                    &mut ws.proj,
                    &mut ws.gated,
                    &mut ws.conv,
                    &mut ws.delta,
                ),
                Op::Attn(a) => attn_forward(
                    a,
                    &ws.normed[..n * HIDDEN],
                    n,
                    &rope,
                    self.norm_eps,
                    threads,
                    self.gpu.as_deref(),
                    &mut ws.q,
                    &mut ws.k,
                    &mut ws.v,
                    &mut ws.kp,
                    &mut ws.vp,
                    &mut ws.attn_out,
                    &mut ws.delta,
                ),
            }
            let nt1 = std::time::Instant::now();
            add_rmsnorm_into(
                hidden,
                &ws.delta[..n * HIDDEN],
                &layer.ln2,
                self.norm_eps,
                &mut ws.normed[..n * HIDDEN],
                threads,
            );
            vprof_add("layer.addnorm1", nt1.elapsed().as_secs_f64());

            ffn_forward(
                &layer.ffn,
                &ws.normed[..n * HIDDEN],
                n,
                threads,
                self.gpu.as_deref(),
                &mut ws.gu,
                &mut ws.mid,
                &mut ws.delta,
            );
            let nt3 = std::time::Instant::now();
            if li + 1 < self.layers.len() {
                add_rmsnorm_into(
                    hidden,
                    &ws.delta[..n * HIDDEN],
                    &self.layers[li + 1].ln1,
                    self.norm_eps,
                    &mut ws.normed[..n * HIDDEN],
                    threads,
                );
            } else {
                add_inplace(hidden, &ws.delta[..n * HIDDEN], threads);
            }
            vprof_add("layer.addnorm2", nt3.elapsed().as_secs_f64());
            hook(li, hidden);
        }

        let out = self.project(hidden, gh, gw, threads, &mut ws.merged, &mut ws.z);
        ws.hidden = hidden_v;
        vprof_dump();
        out
    }

    /// LayerNorm (eps 1e-6) + 2x2 merge + MLP projector. Input tokens are in
    /// raster order; output rows are in merge-block order.
    fn project(
        &self,
        hidden: &[f32],
        gh: usize,
        gw: usize,
        threads: usize,
        merged_buf: &mut Vec<f32>,
        z_buf: &mut Vec<f32>,
    ) -> Vec<f32> {
        let nb_h = gh / MERGE;
        let nb_w = gw / MERGE;
        let m = nb_h * nb_w;
        let proj = &self.projector;

        // LayerNorm per patch token, then concatenate each 2x2 merge block
        // (order (mh, mw)) into PROJ_IN = 4096 features.
        ensure(merged_buf, m * PROJ_IN);
        let merged = &mut merged_buf[..m * PROJ_IN];
        let pm0 = std::time::Instant::now();
        let mptr = SyncPtr(merged.as_mut_ptr());
        par_for(m, threads, |bi| {
            let mptr = mptr;
            unsafe {
                let bh = bi / nb_w;
                let bw = bi % nb_w;
                for q in 0..MERGE2 {
                    let r = bh * MERGE + q / MERGE;
                    let c = bw * MERGE + q % MERGE;
                    let src = &hidden[(r * gw + c) * HIDDEN..(r * gw + c + 1) * HIDDEN];
                    let mut sum = 0f32;
                    for &v in src {
                        sum += v;
                    }
                    let mean = sum / HIDDEN as f32;
                    let mut var = 0f32;
                    for &v in src {
                        let d = v - mean;
                        var += d * d;
                    }
                    let inv = 1.0f32 / (var / HIDDEN as f32 + PROJECTOR_LN_EPS).sqrt();
                    let dst = std::slice::from_raw_parts_mut(mptr.0.add(bi * PROJ_IN + q * HIDDEN), HIDDEN);
                    for d in 0..HIDDEN {
                        dst[d] = (src[d] - mean) * inv * proj.norm_w[d] + proj.norm_b[d];
                    }
                }
            }
        });
        vprof_add("proj.merge_ln", pm0.elapsed().as_secs_f64());

        // mm.0: 4096 -> 4096 + bias + exact GELU.
        ensure(z_buf, m * PROJ_HIDDEN);
        let z = &mut z_buf[..m * PROJ_HIDDEN];
        let pt0 = std::time::Instant::now();
        gemm(merged, m, PROJ_IN, &proj.w0, PROJ_HIDDEN, z, threads, self.gpu.as_deref());
        vprof_add("proj.mm0", pt0.elapsed().as_secs_f64());
        let pt1 = std::time::Instant::now();
        let zptr = SyncPtr(z.as_mut_ptr());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        par_for(m, threads, |i| {
            let zptr = zptr;
            let b0 = &proj.b0;
            unsafe {
                let row = std::slice::from_raw_parts(zptr.0.add(i * PROJ_HIDDEN), PROJ_HIDDEN);
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    gelu_bias_row_avx2(zptr.0.add(i * PROJ_HIDDEN), b0.as_ptr(), PROJ_HIDDEN);
                    return;
                }
                let row = std::slice::from_raw_parts_mut(zptr.0.add(i * PROJ_HIDDEN), PROJ_HIDDEN);
                for j in 0..PROJ_HIDDEN {
                    row[j] = gelu(row[j] + b0[j]);
                }
            }
        });

        vprof_add("proj.gelu", pt1.elapsed().as_secs_f64());
        // mm.2: 4096 -> 2048 + bias. On the AVX2 CPU path the bias add is
        // fused into the final GEMM K-block (identical accumulator values,
        // one f32 add per element; bitwise vs the separate pass, unit-tested)
        // and the output buffer skips zero-init (the tiled GEMM writes every
        // element). GPU/scalar paths keep the separate bias pass.
        #[cfg(target_arch = "x86_64")]
        let fused_bias = self.gpu.is_none() && has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let fused_bias = false;
        let pt2 = std::time::Instant::now();
        let mut out = if fused_bias {
            uninit_vec(m * OUT_DIM)
        } else {
            vec![0f32; m * OUT_DIM]
        };
        if fused_bias {
            #[cfg(target_arch = "x86_64")]
            {
                gemm_bias_cpu(z, m, PROJ_HIDDEN, &proj.w2, OUT_DIM, &mut out, &proj.b2, threads);
            }
            vprof_add("proj.mm2", pt2.elapsed().as_secs_f64());
        } else {
            gemm(z, m, PROJ_HIDDEN, &proj.w2, OUT_DIM, &mut out, threads, self.gpu.as_deref());
            vprof_add("proj.mm2", pt2.elapsed().as_secs_f64());
            let pt3 = std::time::Instant::now();
            let optr = SyncPtr(out.as_mut_ptr());
            par_for(m, threads, |i| {
                let optr = optr;
                let b2 = &proj.b2;
                unsafe {
                    let row = std::slice::from_raw_parts_mut(optr.0.add(i * OUT_DIM), OUT_DIM);
                    for j in 0..OUT_DIM {
                        row[j] += b2[j];
                    }
                }
            });
            vprof_add("proj.bias", pt3.elapsed().as_secs_f64());
        }
        out
    }
}

/// Reusable scratch buffers owned by a [`VisionEncoder`] (guarded by a mutex
/// so `encode(&self)` can be called concurrently and sequentially without
/// re-allocating tens of megabytes per layer).
#[derive(Default)]
struct Workspace {
    x0: Vec<f32>,
    hidden: Vec<f32>,
    normed: Vec<f32>,
    delta: Vec<f32>,
    cos_h: Vec<f32>,
    sin_h: Vec<f32>,
    cos_w: Vec<f32>,
    sin_w: Vec<f32>,
    // conv layer scratch
    proj: Vec<f32>,
    gated: Vec<f32>,
    conv: Vec<f32>,
    // attention layer scratch
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    kp: Vec<f32>,
    vp: Vec<f32>,
    attn_out: Vec<f32>,
    // FFN scratch
    gu: Vec<f32>,
    mid: Vec<f32>,
    // projector scratch
    merged: Vec<f32>,
    z: Vec<f32>,
}

/// Grow `v` to at least `len` elements without shrinking or zeroing existing data.
fn ensure(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
    }
}

/// Runtime SIMD capability check (AVX2 + FMA on x86_64). Setting the
/// environment variable `BRR_VISION_SCALAR` forces the scalar fallback (used
/// by tests to exercise both code paths).
#[allow(dead_code)]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| {
            if crate::kernels::env_on("BRR_VISION_SCALAR") {
                return false;
            }
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

static VPROF: std::sync::OnceLock<std::sync::Mutex<Vec<(&'static str, u32, f64)>>> = std::sync::OnceLock::new();
fn vprof_on() -> bool { std::env::var_os("BRR_VISION_PROFILE").is_some() }
fn vprof_add(name: &'static str, dt: f64) {
    if !vprof_on() { return; }
    let m = VPROF.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut v = m.lock().unwrap();
    if let Some(e) = v.iter_mut().find(|e| e.0 == name) { e.1 += 1; e.2 += dt; } else { v.push((name, 1, dt)); }
}
fn vprof_dump() {
    if let Some(m) = VPROF.get() {
        let v = m.lock().unwrap();
        let mut tot = 0.0;
        for (n, c, t) in v.iter() {
            eprintln!("[vprof] {n:20} x{c:<4} {:.4}s", t);
            tot += t;
        }
        eprintln!("[vprof] total {:.4}s", tot);
    }
}
struct RopeTables<'a> {
    cos_h: &'a [f32],
    sin_h: &'a [f32],
    cos_w: &'a [f32],
    sin_w: &'a [f32],
}

// ---------------------------------------------------------------------------
// Layer forward passes
// ---------------------------------------------------------------------------

fn ffn_forward(
    ffn: &Ffn,
    x: &[f32],
    n: usize,
    threads: usize,
    gpu: Option<&crate::opencl::GpuGemm>,
    gu_buf: &mut Vec<f32>,
    mid_buf: &mut Vec<f32>,
    out_buf: &mut Vec<f32>,
) {
    ensure(gu_buf, n * 2 * FFN);
    ensure(mid_buf, n * FFN);
    ensure(out_buf, n * HIDDEN);
    let gu = &mut gu_buf[..n * 2 * FFN];
    let mid = &mut mid_buf[..n * FFN];
    let out = &mut out_buf[..n * HIDDEN];

    // gate and up projections fused into one GEMM: [n, 2*FFN]
    #[cfg(target_arch = "x86_64")]
    let fused_silu = gpu.is_none() && has_avx2_fma() && fused_silu_enabled();
    #[cfg(not(target_arch = "x86_64"))]
    let fused_silu = false;
    let pt0 = std::time::Instant::now();
    if fused_silu {
        #[cfg(target_arch = "x86_64")]
        {
            gemm_gate_up_silu_avx2(x, n, HIDDEN, &ffn.gate_up, FFN, gu, mid, threads);
        }
    } else {
        gemm(x, n, HIDDEN, &ffn.gate_up, 2 * FFN, gu, threads, gpu);
        pair_silu_gate_up(gu, mid, n, FFN, threads);
    }
    vprof_add("ffn.gate_up", pt0.elapsed().as_secs_f64());
    let pt1 = std::time::Instant::now();
    gemm(mid, n, FFN, &ffn.down, HIDDEN, out, threads, gpu);
    vprof_add("ffn.down", pt1.elapsed().as_secs_f64());
}

#[allow(clippy::too_many_arguments)]
fn conv_forward(
    blk: &ConvBlock,
    x: &[f32],
    gh: usize,
    gw: usize,
    threads: usize,
    gpu: Option<&crate::opencl::GpuGemm>,
    proj_buf: &mut Vec<f32>,
    gated_buf: &mut Vec<f32>,
    conv_buf: &mut Vec<f32>,
    out_buf: &mut Vec<f32>,
) {
    let n = gh * gw;
    ensure(proj_buf, n * 3 * HIDDEN);
    ensure(gated_buf, n * HIDDEN);
    ensure(conv_buf, n * HIDDEN);
    ensure(out_buf, n * HIDDEN);
    let proj = &mut proj_buf[..n * 3 * HIDDEN];
    let gated = &mut gated_buf[..n * HIDDEN];
    let conv = &mut conv_buf[..n * HIDDEN];
    let out = &mut out_buf[..n * HIDDEN];

    // in_proj -> [n, 3*HIDDEN], chunks B | C | X
    let ct0 = std::time::Instant::now();
    gemm(x, n, HIDDEN, &blk.in_proj, 3 * HIDDEN, proj, threads, gpu);
    vprof_add("conv.in_proj", ct0.elapsed().as_secs_f64());

    // gated = B * X
    let ct1 = std::time::Instant::now();
    let gptr = SyncPtr(gated.as_mut_ptr());
    let proj_ref: &[f32] = proj;
    par_for(n, threads, |t| {
        let gptr = gptr;
        let proj = proj_ref;
        unsafe {
            let p = &proj[t * 3 * HIDDEN..(t + 1) * 3 * HIDDEN];
            let g = std::slice::from_raw_parts_mut(gptr.0.add(t * HIDDEN), HIDDEN);
            for c in 0..HIDDEN {
                g[c] = p[c] * p[2 * HIDDEN + c];
            }
        }
    });
    vprof_add("conv.gate", ct1.elapsed().as_secs_f64());
    // depthwise 3x3 conv (zero padding 1) fused with the C gate multiply.
    let ct2 = std::time::Instant::now();
    spatial_conv_dw_gated(gated, &blk.spatial_t, proj_ref, gh, gw, conv, threads);
    vprof_add("conv.spatial", ct2.elapsed().as_secs_f64());
    // out_proj
    let ct4 = std::time::Instant::now();
    gemm(conv, n, HIDDEN, &blk.out_proj, HIDDEN, out, threads, gpu);
    vprof_add("conv.out_proj", ct4.elapsed().as_secs_f64());
}

/// Depthwise 3x3 convolution with zero padding 1 over a raster (gh x gw) grid,
/// fused with the `C` gate multiply. `w_t` is [9, HIDDEN] indexed by tap =
/// kh*3 + kw; `proj` is the [token, 3*HIDDEN] in_proj buffer whose C chunk
/// for token `t` starts at `t*3*HIDDEN + HIDDEN`. Output may not alias input.
fn spatial_conv_dw_gated(
    inp: &[f32],
    w_t: &[f32],
    proj: &[f32],
    gh: usize,
    gw: usize,
    out: &mut [f32],
    threads: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // Each output row is independent.
        let out_ptr = MutPtr(out.as_mut_ptr());
        par_for(gh, threads, |r| {
            let out_ptr = out_ptr;
            let (inp, w_t, proj) = (inp, w_t, proj);
            unsafe {
                spatial_conv_row_avx2(
                    inp.as_ptr(),
                    w_t.as_ptr(),
                    proj.as_ptr(),
                    r,
                    gh,
                    gw,
                    out_ptr.0,
                );
            }
        });
        return;
    }
    let _ = threads;
    for r in 0..gh {
        for c in 0..gw {
            let dst = (r * gw + c) * HIDDEN;
            let cbase = (r * gw + c) * 3 * HIDDEN + HIDDEN;
            for oc in 0..HIDDEN {
                let mut acc = 0f32;
                for kh in 0..3 {
                    let rr = r as isize + kh as isize - 1;
                    if rr < 0 || rr >= gh as isize {
                        continue;
                    }
                    for kw in 0..3 {
                        let cc = c as isize + kw as isize - 1;
                        if cc < 0 || cc >= gw as isize {
                            continue;
                        }
                        let tap = kh * 3 + kw;
                        acc += inp[(rr as usize * gw + cc as usize) * HIDDEN + oc] * w_t[tap * HIDDEN + oc];
                    }
                }
                out[dst + oc] = acc * proj[cbase + oc];
            }
        }
    }
}

/// Depthwise 3x3 row kernel, unrolled over four channel vectors (32
/// channels) per iteration. Each of the four accumulators sees exactly the
/// original per-column tap order (kh, then kw) starting from zero, and the
/// C-gate multiply is the same vector mul, so results are bit-identical to
/// the scalar-vector loop. The four independent accumulator chains hide FMA
/// latency and use both FMA ports without extra loads (measured wave-4:
/// -22% spatial-conv time at 4 threads, -55% at 1 thread, isolated 32x32).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn spatial_conv_row_avx2(
    inp: *const f32,
    w_t: *const f32,
    proj: *const f32,
    r: usize,
    gh: usize,
    gw: usize,
    out: *mut f32,
) {
    for c in 0..gw {
        let op = out.add((r * gw + c) * HIDDEN);
        let cp = proj.add(((r * gw + c) * 3 + 1) * HIDDEN);
        let mut oc = 0usize;
        while oc + 32 <= HIDDEN {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for kh in 0..3 {
                let rr = r as isize + kh as isize - 1;
                if rr < 0 || rr >= gh as isize {
                    continue;
                }
                for kw in 0..3 {
                    let cc = c as isize + kw as isize - 1;
                    if cc < 0 || cc >= gw as isize {
                        continue;
                    }
                    let tap = kh * 3 + kw;
                    let ip = inp.add((rr as usize * gw + cc as usize) * HIDDEN + oc);
                    let wp = w_t.add(tap * HIDDEN + oc);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ip.add(8)), _mm256_loadu_ps(wp.add(8)), a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ip.add(16)), _mm256_loadu_ps(wp.add(16)), a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(ip.add(24)), _mm256_loadu_ps(wp.add(24)), a3);
                }
            }
            _mm256_storeu_ps(op.add(oc), _mm256_mul_ps(a0, _mm256_loadu_ps(cp.add(oc))));
            _mm256_storeu_ps(op.add(oc + 8), _mm256_mul_ps(a1, _mm256_loadu_ps(cp.add(oc + 8))));
            _mm256_storeu_ps(op.add(oc + 16), _mm256_mul_ps(a2, _mm256_loadu_ps(cp.add(oc + 16))));
            _mm256_storeu_ps(op.add(oc + 24), _mm256_mul_ps(a3, _mm256_loadu_ps(cp.add(oc + 24))));
            oc += 32;
        }
        while oc < HIDDEN {
            let mut acc = _mm256_setzero_ps();
            for kh in 0..3 {
                let rr = r as isize + kh as isize - 1;
                if rr < 0 || rr >= gh as isize {
                    continue;
                }
                for kw in 0..3 {
                    let cc = c as isize + kw as isize - 1;
                    if cc < 0 || cc >= gw as isize {
                        continue;
                    }
                    let tap = kh * 3 + kw;
                    let ip = inp.add((rr as usize * gw + cc as usize) * HIDDEN + oc);
                    let wp = w_t.add(tap * HIDDEN + oc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wp), acc);
                }
            }
            _mm256_storeu_ps(op.add(oc), _mm256_mul_ps(acc, _mm256_loadu_ps(cp.add(oc))));
            oc += 8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attn_forward(
    blk: &AttnBlock,
    x: &[f32],
    n: usize,
    rope: &RopeTables,
    eps: f32,
    threads: usize,
    gpu: Option<&crate::opencl::GpuGemm>,
    q_buf: &mut Vec<f32>,
    k_buf: &mut Vec<f32>,
    v_buf: &mut Vec<f32>,
    kp_buf: &mut Vec<f32>,
    vp_buf: &mut Vec<f32>,
    attn_buf: &mut Vec<f32>,
    out_buf: &mut Vec<f32>,
) {
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    ensure(q_buf, n * HIDDEN);
    ensure(k_buf, n * kv_dim);
    ensure(v_buf, n * kv_dim);
    ensure(attn_buf, n * HIDDEN);
    ensure(out_buf, n * HIDDEN);
    let q = &mut q_buf[..n * HIDDEN];
    let k = &mut k_buf[..n * kv_dim];
    let v = &mut v_buf[..n * kv_dim];
    let attn_out = &mut attn_buf[..n * HIDDEN];
    let out = &mut out_buf[..n * HIDDEN];

    let at0 = std::time::Instant::now();
    gemm(x, n, HIDDEN, &blk.q, HIDDEN, q, threads, gpu);
    vprof_add("attn.q", at0.elapsed().as_secs_f64());
    let at1 = std::time::Instant::now();
    gemm(x, n, HIDDEN, &blk.k, kv_dim, k, threads, gpu);
    vprof_add("attn.k", at1.elapsed().as_secs_f64());
    let at2 = std::time::Instant::now();
    gemm(x, n, HIDDEN, &blk.v, kv_dim, v, threads, gpu);
    vprof_add("attn.v", at2.elapsed().as_secs_f64());

    // Per-head RMSNorm + axial RoPE on Q and K.
    let at3 = std::time::Instant::now();
    qk_norm_rope(q, n, N_HEADS, &blk.q_norm, rope, eps, threads);
    qk_norm_rope(k, n, N_KV_HEADS, &blk.k_norm, rope, eps, threads);
    vprof_add("attn.qk_norm_rope", at3.elapsed().as_secs_f64());

    // Pack K/V per KV-head into contiguous [kv_head][token][dim] blocks so
    // the attention kernels stream sequentially instead of striding by
    // kv_dim floats per row. Pure data movement: bitwise-identical math.
    let at4 = std::time::Instant::now();
    let (k_ref, v_ref, kv_stride): (&[f32], &[f32], usize) = {
        ensure(kp_buf, n * kv_dim);
        ensure(vp_buf, n * kv_dim);
        let (kp, vp) = (&mut kp_buf[..n * kv_dim], &mut vp_buf[..n * kv_dim]);
        let kp_ptr = SyncPtr(kp.as_mut_ptr());
        let vp_ptr = SyncPtr(vp.as_mut_ptr());
        let (k_src, v_src): (&[f32], &[f32]) = (k, v);
        par_for(n, threads, |j| {
            let kp_ptr = kp_ptr; let vp_ptr = vp_ptr;
            let (k_src, v_src) = (k_src, v_src);
            unsafe {
                for h in 0..N_KV_HEADS {
                    let src_k = k_src.as_ptr().add(j * kv_dim + h * HEAD_DIM);
                    let src_v = v_src.as_ptr().add(j * kv_dim + h * HEAD_DIM);
                    std::ptr::copy_nonoverlapping(src_k, kp_ptr.0.add(h * n * HEAD_DIM + j * HEAD_DIM), HEAD_DIM);
                    std::ptr::copy_nonoverlapping(src_v, vp_ptr.0.add(h * n * HEAD_DIM + j * HEAD_DIM), HEAD_DIM);
                }
            }
        });
        (kp, vp, HEAD_DIM)
    };
    vprof_add("attn.pack_kv", at4.elapsed().as_secs_f64());
    let at5 = std::time::Instant::now();

    // Bidirectional GQA attention, parallel over query heads.
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let nt = threads.min(N_HEADS).max(1);
    let out_ptr = MutPtr(attn_out.as_mut_ptr());
    let q_ref: &[f32] = q;
    let q_stride = HIDDEN;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let run_head = |head: usize, scores: &mut Vec<f32>| {
        let out_ptr = out_ptr;
        let (q, k, v) = (q_ref, k_ref, v_ref);
        let kv_head = head / (N_HEADS / N_KV_HEADS);
        let q_base = head * HEAD_DIM;
        let kv_base = kv_head * n * HEAD_DIM;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                attn_head_avx2(
                    q.as_ptr().add(q_base),
                    k.as_ptr().add(kv_base),
                    v.as_ptr().add(kv_base),
                    n,
                    q_stride,
                    kv_stride,
                    head * HEAD_DIM,
                    out_ptr.0,
                    HIDDEN,
                    scale,
                    scores.as_mut_ptr(),
                );
            }
            return;
        }
        let _ = use_avx2;
        unsafe {
            attn_head_scalar(
                q.as_ptr().add(q_base),
                k.as_ptr().add(kv_base),
                v.as_ptr().add(kv_base),
                n,
                q_stride,
                kv_stride,
                head * HEAD_DIM,
                out_ptr.0,
                HIDDEN,
                scale,
                scores.as_mut_ptr(),
            );
        }
    };

    if nt == 1 {
        let mut scores = vec![0f32; 8 * n];
        for head in 0..N_HEADS {
            run_head(head, &mut scores);
        }
    } else {
        let run_head = &run_head;
        let pool = vision_pool(threads);
        pool.run(|tid| {
            if tid >= nt {
                return;
            }
            let mut scores = vec![0f32; 8 * n];
            let mut head = tid;
            while head < N_HEADS {
                run_head(head, &mut scores);
                head += nt;
            }
        });
    }

    vprof_add("attn.heads", at5.elapsed().as_secs_f64());
    let at6 = std::time::Instant::now();
    gemm(attn_out, n, HIDDEN, &blk.out, HIDDEN, out, threads, gpu);
    vprof_add("attn.out_proj", at6.elapsed().as_secs_f64());
}

/// Per-head RMSNorm (over HEAD_DIM) followed by axial RoPE. `v` is laid out
/// `[n_tokens, n_heads * HEAD_DIM]`.
fn qk_norm_rope(
    v: &mut [f32],
    n: usize,
    n_heads: usize,
    norm_w: &[f32],
    rope: &RopeTables,
    eps: f32,
    threads: usize,
) {
    let stride = n_heads * HEAD_DIM;
    let ptr = SyncPtr(v.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    par_for(n, threads, |p| {
        let ptr = ptr;
        let (rope, norm_w) = (rope, norm_w);
        unsafe {
        let ch = rope.cos_h.as_ptr().add(p * ROPE_FREQS);
        let sh = rope.sin_h.as_ptr().add(p * ROPE_FREQS);
        let cw = rope.cos_w.as_ptr().add(p * ROPE_FREQS);
        let sw = rope.sin_w.as_ptr().add(p * ROPE_FREQS);
        for h in 0..n_heads {
            let x = ptr.0.add(p * stride + h * HEAD_DIM);
            // Sequential sumsq order preserved exactly as the scalar loop.
            let mut sumsq = 0f32;
            for d in 0..HEAD_DIM {
                let a = *x.add(d);
                sumsq += a * a;
            }
            let inv = 1.0f32 / (sumsq / HEAD_DIM as f32 + eps).sqrt();
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // Same per-element op order as scalar ((x*inv)*w, a*c-b*s,
                // b*c+a*s, separate mul/sub -- no FMA), vectorized over k.
                let vinv = _mm256_set1_ps(inv);
                let wp = norm_w.as_ptr();
                for blk in 0..2 {
                    let off = blk * 8;
                    let a = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x.add(off)), vinv), _mm256_loadu_ps(wp.add(off)));
                    let b = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x.add(HEAD_DIM / 2 + off)), vinv), _mm256_loadu_ps(wp.add(HEAD_DIM / 2 + off)));
                    let c = _mm256_loadu_ps(ch.add(off));
                    let s = _mm256_loadu_ps(sh.add(off));
                    _mm256_storeu_ps(x.add(off), _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
                    _mm256_storeu_ps(x.add(HEAD_DIM / 2 + off), _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s)));
                }
                for blk in 0..2 {
                    let off = ROPE_FREQS + blk * 8;
                    let a = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x.add(off)), vinv), _mm256_loadu_ps(wp.add(off)));
                    let b = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x.add(ROPE_FREQS + HEAD_DIM / 2 + blk * 8)), vinv), _mm256_loadu_ps(wp.add(ROPE_FREQS + HEAD_DIM / 2 + blk * 8)));
                    let c = _mm256_loadu_ps(cw.add(blk * 8));
                    let s = _mm256_loadu_ps(sw.add(blk * 8));
                    _mm256_storeu_ps(x.add(off), _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
                    _mm256_storeu_ps(x.add(ROPE_FREQS + HEAD_DIM / 2 + blk * 8), _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s)));
                }
                continue;
            }
            for k in 0..ROPE_FREQS {
                // row (h) frequencies rotate pairs (k, k+32)
                let a = *x.add(k) * inv * norm_w[k];
                let b = *x.add(k + HEAD_DIM / 2) * inv * norm_w[k + HEAD_DIM / 2];
                let c = *ch.add(k);
                let s = *sh.add(k);
                *x.add(k) = a * c - b * s;
                *x.add(k + HEAD_DIM / 2) = b * c + a * s;
                // column (w) frequencies rotate pairs (16+k, 48+k)
                let a = *x.add(ROPE_FREQS + k) * inv * norm_w[ROPE_FREQS + k];
                let b = *x.add(ROPE_FREQS + HEAD_DIM / 2 + k) * inv * norm_w[ROPE_FREQS + HEAD_DIM / 2 + k];
                let c = *cw.add(k);
                let s = *sw.add(k);
                *x.add(ROPE_FREQS + k) = a * c - b * s;
                *x.add(ROPE_FREQS + HEAD_DIM / 2 + k) = b * c + a * s;
            }
        }
        }
    });
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

/// Error function, double precision (max error ~1e-15).
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 2.0 {
        // Maclaurin series: erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        let mut n = 1u32;
        loop {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() <= 1e-17 * sum.abs() || n > 100 {
                break;
            }
            n += 1;
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else if ax >= 6.0 {
        sign
    } else {
        // Continued fraction for erfc(x):
        // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
        let mut f = ax;
        for k in (1..=80u32).rev() {
            f = ax + (k as f64 * 0.5) / f;
        }
        let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f);
        sign * (1.0 - erfc)
    }
}

#[inline]
fn gelu(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_f64(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

// AVX2 f64 implementation of erf_f64 / gelu that performs the exact same
// operations in the same order per lane, so results are bit-identical to the
// scalar functions above (verified by gelu_avx2_exact).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn erf_f64x4(x: __m256d) -> __m256d {
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let six = _mm256_set1_pd(6.0);
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffffu64 as i64));
    let neg = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
    let sign = _mm256_blendv_pd(one, _mm256_set1_pd(-1.0), neg);
    let ax = _mm256_and_pd(x, abs_mask);
    let lt2 = _mm256_cmp_pd(ax, two, _CMP_LT_OQ);

    // Maclaurin series for |x| < 2 (exactly the scalar loop, per lane).
    // Skip the whole loop when no lane in the 4-wide vector is in range.
    let mut series = _mm256_setzero_pd();
    if _mm256_movemask_pd(lt2) != 0 {
        let s_ax = _mm256_blendv_pd(zero, ax, lt2);
        let mut term = s_ax;
        let mut sum = s_ax;
        let x2_full = _mm256_mul_pd(s_ax, s_ax);
        let mut x2 = x2_full;
        let mut active = lt2;
        let mut n = 1u32;
        while n <= 101 {
            let nf = _mm256_set1_pd(n as f64);
            let neg_x2 = _mm256_xor_pd(x2, _mm256_set1_pd(-0.0));
            let term_new = _mm256_mul_pd(term, _mm256_div_pd(neg_x2, nf));
            let add = _mm256_div_pd(term_new, _mm256_set1_pd((2 * n + 1) as f64));
            let sum_new = _mm256_add_pd(sum, add);
            term = _mm256_blendv_pd(term, term_new, active);
            sum = _mm256_blendv_pd(sum, sum_new, active);
            let abs_add = _mm256_and_pd(add, abs_mask);
            let abs_sum = _mm256_and_pd(sum_new, abs_mask);
            let thresh = _mm256_mul_pd(_mm256_set1_pd(1e-17), abs_sum);
            let conv = _mm256_cmp_pd(abs_add, thresh, _CMP_LE_OQ);
            let done = if n > 100 {
                _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
            } else {
                conv
            };
            active = _mm256_and_pd(active, _mm256_andnot_pd(done, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))));
            x2 = _mm256_blendv_pd(zero, x2, active);
            if _mm256_movemask_pd(active) == 0 {
                break;
            }
            n += 1;
        }
        let sqrt_pi = std::f64::consts::PI.sqrt();
        series = _mm256_mul_pd(
            _mm256_mul_pd(sign, _mm256_set1_pd(2.0 / sqrt_pi)),
            sum,
        );
    }
    let sqrt_pi = std::f64::consts::PI.sqrt();

    // Continued fraction for 2 <= |x| < 6 (fixed 80 iterations, scalar's exp).
    let ge6 = _mm256_cmp_pd(ax, six, _CMP_GE_OQ);
    let allones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    let cf = _mm256_andnot_pd(lt2, _mm256_andnot_pd(ge6, allones));
    let mut sign_cf = zero;
    if _mm256_movemask_pd(cf) != 0 {
        let ax_cf = _mm256_blendv_pd(two, ax, cf);
        let mut f = ax_cf;
        for k in (1..=80u32).rev() {
            let kv = _mm256_set1_pd(k as f64 * 0.5);
            f = _mm256_add_pd(ax_cf, _mm256_div_pd(kv, f));
        }
        let neg_sq = _mm256_mul_pd(_mm256_sub_pd(zero, ax_cf), ax_cf);
        let mut ns = [0f64; 4];
        _mm256_storeu_pd(ns.as_mut_ptr(), neg_sq);
        let mut es = [0f64; 4];
        for i in 0..4 {
            es[i] = ns[i].exp();
        }
        let expv = _mm256_loadu_pd(es.as_ptr());
        let denom = _mm256_mul_pd(_mm256_set1_pd(sqrt_pi), f);
        let erfc = _mm256_div_pd(expv, denom);
        sign_cf = _mm256_mul_pd(sign, _mm256_sub_pd(one, erfc));
    }
    let res = _mm256_blendv_pd(series, sign_cf, cf);
    _mm256_blendv_pd(res, sign, ge6)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gelu_f32x4(x: __m128) -> __m128 {
    let xd = _mm256_cvtps_pd(x);
    let arg = _mm256_mul_pd(xd, _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2));
    let e = erf_f64x4(arg);
    let y = _mm256_mul_pd(
        _mm256_mul_pd(_mm256_set1_pd(0.5), xd),
        _mm256_add_pd(_mm256_set1_pd(1.0), e),
    );
    _mm256_cvtpd_ps(y)
}

/// In-place `z[i] = gelu(z[i] + b0[i])` for one row, AVX2 f64 exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gelu_bias_row_avx2(z: *mut f32, b0: *const f32, len: usize) {
    let mut j = 0usize;
    while j + 8 <= len {
        let z0 = _mm_loadu_ps(z.add(j));
        let b0v = _mm_loadu_ps(b0.add(j));
        let s0 = _mm_add_ps(z0, b0v);
        _mm_storeu_ps(z.add(j), gelu_f32x4(s0));
        let z1 = _mm_loadu_ps(z.add(j + 4));
        let b1v = _mm_loadu_ps(b0.add(j + 4));
        let s1 = _mm_add_ps(z1, b1v);
        _mm_storeu_ps(z.add(j + 4), gelu_f32x4(s1));
        j += 8;
    }
    while j < len {
        *z.add(j) = gelu(*z.add(j) + *b0.add(j));
        j += 1;
    }
}

// ---------------------------------------------------------------------------
// Norms and elementwise helpers
// ---------------------------------------------------------------------------

fn rmsnorm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32], threads: usize) {
    let d = weight.len();
    let rows = x.len() / d;
    let out_ptr = MutPtr(out.as_mut_ptr());
    let run = move |r: usize| {
        let out_ptr = out_ptr;
        let (x, weight) = (x, weight);
        let (src, w) = (&x[r * d..(r + 1) * d], weight);
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add(r * d), d) };
        rmsnorm_row(src, w, eps, dst);
    };
    par_for(rows, threads, run);
}

fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32, threads: usize) {
    let d = weight.len();
    let rows = x.len() / d;
    let ptr = SyncPtr(x.as_mut_ptr());
    par_for(rows, threads, |r| {
        let ptr = ptr;
        let (weight, eps) = (weight, eps);
        unsafe {
        let row = std::slice::from_raw_parts_mut(ptr.0.add(r * d), d);
        // In-place is safe: pass 1 (sumsq) completes before any write, and
        // pass 2 reads/writes each index independently (src[i] -> out[i]).
        // (Previously copied each row to a fresh Vec.)
        let src = std::slice::from_raw_parts(row.as_ptr(), d);
        rmsnorm_row(src, weight, eps, row);
        }
    });
}

/// Fused `a += b` followed by RMSNorm of `a` into `out`, bit-identical to
/// calling add_inplace(a, b) then rmsnorm_into(a, weight, eps, out): the add
/// is rounded to f32 before squaring exactly as the separate passes do, and
/// the vector reduction order is unchanged.
fn add_rmsnorm_into(a: &mut [f32], b: &[f32], weight: &[f32], eps: f32, out: &mut [f32], threads: usize) {
    let d = weight.len();
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % d, 0);
    let rows = a.len() / d;
    let aptr = SyncPtr(a.as_mut_ptr());
    let bptr = SendConstPtr(b.as_ptr());
    let optr = MutPtr(out.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma() && d % 8 == 0;
    par_for(rows, threads, |r| {
        let (aptr, bptr, optr) = (aptr, bptr, optr);
        let (weight, eps) = (weight, eps);
        unsafe {
            let ap = aptr.0.add(r * d);
            let bp = bptr.0.add(r * d);
            let op = optr.0.add(r * d);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                add_rmsnorm_row_avx2(ap, bp, weight.as_ptr(), eps, op, d);
                return;
            }
            for i in 0..d {
                *ap.add(i) += *bp.add(i);
            }
            let mut sumsq = 0f32;
            for i in 0..d {
                let v = *ap.add(i);
                sumsq += v * v;
            }
            let inv = 1.0f32 / (sumsq / d as f32 + eps).sqrt();
            for i in 0..d {
                *op.add(i) = *ap.add(i) * inv * *weight.get_unchecked(i);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_rmsnorm_row_avx2(
    a: *mut f32,
    b: *const f32,
    weight: *const f32,
    eps: f32,
    out: *mut f32,
    d: usize,
) {
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= d {
        let v0 = _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        let v1 = _mm256_add_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
        _mm256_storeu_ps(a.add(i), v0);
        _mm256_storeu_ps(a.add(i + 8), v1);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        i += 16;
    }
    while i + 8 <= d {
        let v = _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        _mm256_storeu_ps(a.add(i), v);
        s0 = _mm256_fmadd_ps(v, v, s0);
        i += 8;
    }
    let mut sumsq = hsum256(_mm256_add_ps(s0, s1));
    while i < d {
        let v = *a.add(i) + *b.add(i);
        *a.add(i) = v;
        sumsq += v * v;
        i += 1;
    }
    let inv = 1.0f32 / (sumsq / d as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= d {
        let v = _mm256_loadu_ps(a.add(i));
        let w = _mm256_loadu_ps(weight.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(_mm256_mul_ps(v, vinv), w));
        i += 8;
    }
    while i < d {
        *out.add(i) = *a.add(i) * inv * *weight.add(i);
        i += 1;
    }
}

fn rmsnorm_row(src: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let d = src.len();
    #[cfg(target_arch = "x86_64")]
    if d % 8 == 0 && has_avx2_fma() {
        unsafe {
            rmsnorm_row_avx2(src.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr(), d);
        }
        return;
    }
    let mut sumsq = 0f32;
    for &v in src {
        sumsq += v * v;
    }
    let inv = 1.0f32 / (sumsq / d as f32 + eps).sqrt();
    for i in 0..d {
        out[i] = src[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_avx2(dst: *mut f32, src: *const f32, len: usize) {
    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_loadu_ps(dst.add(i));
        let y = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(x, y));
        i += 8;
    }
    while i < len {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

fn add_inplace(a: &mut [f32], b: &[f32], threads: usize) {
    debug_assert_eq!(a.len(), b.len());
    let rows = a.len() / HIDDEN;
    let ptr = SyncPtr(a.as_mut_ptr());
    let bptr = SendConstPtr(b.as_ptr());
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    par_for(rows, threads, |r| {
        let (ptr, bptr) = (ptr, bptr);
        unsafe {
        let dst = ptr.0.add(r * HIDDEN);
        let src = bptr.0.add(r * HIDDEN);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            add_row_avx2(dst, src, HIDDEN);
            return;
        }
        for i in 0..HIDDEN {
            *dst.add(i) += *src.add(i);
        }
        }
    });
}

/// Run `f(0..count)` across `threads` scoped threads (contiguous index ranges).
/// Persistent worker pool for vision parallel regions, cached per
/// calling thread and keyed by requested thread count. Replaces
/// per-region `thread::scope` spawns (dozens per encode) with fork-join
/// on already-spawned workers; partition math at every call site is
/// unchanged, so results are bit-identical.
fn vision_pool(threads: usize) -> Arc<Pool> {
    thread_local! {
        static VISION_POOL: std::cell::RefCell<Option<(usize, Arc<Pool>)>> =
            const { std::cell::RefCell::new(None) };
    }
    let threads = threads.max(1);
    VISION_POOL.with(|p| {
        let mut p = p.borrow_mut();
        match &*p {
            Some((n, pool)) if *n == threads => Arc::clone(pool),
            _ => {
                let pool = Arc::new(Pool::new(threads));
                *p = Some((threads, Arc::clone(&pool)));
                pool
            }
        }
    })
}

fn par_for<F: Fn(usize) + Sync>(count: usize, threads: usize, f: F) {
    if count == 0 {
        return;
    }
    let nt = threads.min(count).max(1);
    if nt == 1 {
        for i in 0..count {
            f(i);
        }
        return;
    }
    let f = &f;
    let pool = vision_pool(threads);
    pool.run(|tid| {
        if tid >= nt {
            return;
        }
        let start = count * tid / nt;
        let end = count * (tid + 1) / nt;
        for i in start..end {
            f(i);
        }
    });
}

// ---------------------------------------------------------------------------
// Pointer wrappers for scoped parallel writes to disjoint elements
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MutPtr(*mut f32);
unsafe impl Send for MutPtr {}
unsafe impl Sync for MutPtr {}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

#[derive(Clone, Copy)]
struct SendConstPtr(*const f32);
unsafe impl Send for SendConstPtr {}
unsafe impl Sync for SendConstPtr {}

// ---------------------------------------------------------------------------
// SIMD helpers (x86_64 AVX2 + FMA) and GEMM
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// Horizontal sums of 8 independent dot-product accumulators in one pass:
/// transposes the 8x8 (dot x lane) matrix, then applies the exact same
/// pairwise tree as `hsum256` elementwise across dots:
/// `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))` per dot. Elementwise vector adds
/// preserve each dot's summation order, so results are bit-identical to
/// calling `hsum256` on each accumulator, at roughly half the shuffle-port
/// pressure (one 8x8 transpose + 7 adds vs 8x (extract + 2 hadd)).
/// Output lane `d` holds the total of input accumulator `d`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum8_batched_avx2(a: [__m256; 8]) -> __m256 {
    let t = transpose8_avx2(a); // t[l][d] = lane l of accumulator d
    let p0 = _mm256_add_ps(t[0], t[4]);
    let p1 = _mm256_add_ps(t[1], t[5]);
    let p2 = _mm256_add_ps(t[2], t[6]);
    let p3 = _mm256_add_ps(t[3], t[7]);
    let q0 = _mm256_add_ps(p0, p1);
    let q1 = _mm256_add_ps(p2, p3);
    _mm256_add_ps(q0, q1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_row_avx2(src: *const f32, weight: *const f32, eps: f32, out: *mut f32, d: usize) {
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= d {
        let a = _mm256_loadu_ps(src.add(i));
        let b = _mm256_loadu_ps(src.add(i + 8));
        s0 = _mm256_fmadd_ps(a, a, s0);
        s1 = _mm256_fmadd_ps(b, b, s1);
        i += 16;
    }
    while i + 8 <= d {
        let a = _mm256_loadu_ps(src.add(i));
        s0 = _mm256_fmadd_ps(a, a, s0);
        i += 8;
    }
    let mut sumsq = hsum256(_mm256_add_ps(s0, s1));
    while i < d {
        sumsq += *src.add(i) * *src.add(i);
        i += 1;
    }
    let inv = 1.0f32 / (sumsq / d as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= d {
        let a = _mm256_loadu_ps(src.add(i));
        let w = _mm256_loadu_ps(weight.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(_mm256_mul_ps(a, vinv), w));
        i += 8;
    }
    while i < d {
        *out.add(i) = *src.add(i) * inv * *weight.add(i);
        i += 1;
    }
}

// GEMM with weights pre-packed in 16-column panels:
//   packed[(panel * k + kk) * 16 + j] = W[panel * 16 + j, kk]
// Each panel is a contiguous [k, 16] block (a column strip of W^T). The
// micro-kernel vectorizes over output columns using scalar broadcasts of X
// (no horizontal reductions), K-blocking keeps the W chunk in L1 while rows
// stream past, and tiles (RB rows x NC columns) are distributed over threads.

const PANEL: usize = 16;
const GEMM_KC: usize = 256;
const GEMM_RB: usize = 96;
const GEMM_NC: usize = 128;

/// GEMM tile shape (rows x columns) with optional tuning env overrides.
fn gemm_tile_dims() -> (usize, usize) {
    static CACHE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let rb = std::env::var("BRR_VISION_RB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(GEMM_RB)
            .max(1);
        let nc = std::env::var("BRR_VISION_NC")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(GEMM_NC);
        let nc = ((nc.max(PANEL) / PANEL) * PANEL).max(PANEL);
        (rb, nc)
    })
}


/// Pack a row-major [n, k] weight matrix into [n/16][k][16] panels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose8_avx2(r: [__m256; 8]) -> [__m256; 8] {
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    [
        _mm256_permute2f128_ps(s0, s4, 0x20),
        _mm256_permute2f128_ps(s1, s5, 0x20),
        _mm256_permute2f128_ps(s2, s6, 0x20),
        _mm256_permute2f128_ps(s3, s7, 0x20),
        _mm256_permute2f128_ps(s0, s4, 0x31),
        _mm256_permute2f128_ps(s1, s5, 0x31),
        _mm256_permute2f128_ps(s2, s6, 0x31),
        _mm256_permute2f128_ps(s3, s7, 0x31),
    ]
}

fn pack_panels(raw: &[f32], n: usize, k: usize) -> Vec<f32> {
    assert!(n % PANEL == 0 && k > 0, "pack_panels: bad shape");
    assert_eq!(raw.len(), n * k, "pack_panels: size mismatch");
    // Uninitialized: both the AVX2 and scalar pack paths write every element.
    let mut out = uninit_vec::<f32>(n * k);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && k % 8 == 0 {
        unsafe {
            pack_panels_avx2(raw, n, k, &mut out);
        }
        return out;
    }
    for p in 0..n / PANEL {
        let base = p * k * PANEL;
        let mut kb = 0usize;
        while kb < k {
            let ke = (kb + 64).min(k);
            for j in 0..PANEL {
                let src = &raw[(p * PANEL + j) * k + kb..(p * PANEL + j) * k + ke];
                for (i, kk) in (kb..ke).enumerate() {
                    out[base + kk * PANEL + j] = src[i];
                }
            }
            kb = ke;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_panels_avx2(raw: &[f32], n: usize, k: usize, out: &mut [f32]) {
    let rp = raw.as_ptr();
    let op = out.as_mut_ptr();
    for p in 0..n / PANEL {
        let base = p * k * PANEL;
        let row0 = p * PANEL;
        let mut kb = 0usize;
        while kb + 8 <= k {
            for half in 0..2 {
                let r0 = row0 + half * 8;
                let rows = [
                    _mm256_loadu_ps(rp.add(r0 * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 1) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 2) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 3) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 4) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 5) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 6) * k + kb)),
                    _mm256_loadu_ps(rp.add((r0 + 7) * k + kb)),
                ];
                let cols = transpose8_avx2(rows);
                for t in 0..8 {
                    _mm256_storeu_ps(op.add(base + (kb + t) * PANEL + half * 8), cols[t]);
                }
            }
            kb += 8;
        }
        while kb < k {
            // tail columns when k is not a multiple of 16
            for j in 0..PANEL {
                *op.add(base + kb * PANEL + j) = *rp.add((row0 + j) * k + kb);
            }
            kb += 1;
        }
    }
}






/// Pack BF16 raw bytes ([n, k] row-major) into [n/16][k][16] panels,
/// widening BF16->f32 (exact <<16) during the transpose so no intermediate
/// f32 matrix is materialized. Returns None iff any value is non-finite
/// (same rejection as the convert-then-pack path). Bit-identical to
/// `pack_panels(&bf16_to_f32(raw), n, k)` (unit-tested).
fn pack_bf16_panels(raw: &[u8], n: usize, k: usize) -> Option<Vec<f32>> {
    assert!(n % PANEL == 0 && k > 0, "pack_bf16_panels: bad shape");
    assert_eq!(raw.len(), n * k * 2, "pack_bf16_panels: size mismatch");
    let mut out = uninit_vec::<f32>(n * k);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && k % 8 == 0 {
        let finite = unsafe { pack_bf16_panels_avx2(raw, n, k, &mut out) };
        return if finite { Some(out) } else { None };
    }
    for p in 0..n / PANEL {
        let base = p * k * PANEL;
        let mut kb = 0usize;
        while kb < k {
            let ke = (kb + 64).min(k);
            for j in 0..PANEL {
                let row0 = (p * PANEL + j) * k;
                for kk in kb..ke {
                    let u = u16::from_le_bytes([raw[(row0 + kk) * 2], raw[(row0 + kk) * 2 + 1]]);
                    let v = f32::from_bits((u as u32) << 16);
                    if !v.is_finite() {
                        return None;
                    }
                    out[base + kk * PANEL + j] = v;
                }
            }
            kb = ke;
        }
    }
    Some(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_bf16_panels_avx2(raw: &[u8], n: usize, k: usize, out: &mut [f32]) -> bool {
    let rp = raw.as_ptr() as *const u16;
    let op = out.as_mut_ptr();
    let expmask = _mm256_set1_epi32(0x7f80);
    let mut bad = 0i32;
    for p in 0..n / PANEL {
        let base = p * k * PANEL;
        let row0 = p * PANEL;
        let mut kb = 0usize;
        while kb + 8 <= k {
            for half in 0..2 {
                let r0 = row0 + half * 8;
                let mut rows = [_mm256_setzero_ps(); 8];
                for r in 0..8 {
                    let h = _mm_loadu_si128(rp.add((r0 + r) * k + kb) as *const __m128i);
                    let u = _mm256_cvtepu16_epi32(h);
                    let e = _mm256_and_si256(u, expmask);
                    bad |= _mm256_movemask_epi8(_mm256_cmpeq_epi32(e, expmask));
                    rows[r] = _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
                }
                let cols = transpose8_avx2(rows);
                for t in 0..8 {
                    _mm256_storeu_ps(op.add(base + (kb + t) * PANEL + half * 8), cols[t]);
                }
            }
            kb += 8;
        }
        while kb < k {
            for j in 0..PANEL {
                let u = *rp.add((row0 + j) * k + kb);
                let v = f32::from_bits((u as u32) << 16);
                if !v.is_finite() {
                    return false;
                }
                *op.add(base + kb * PANEL + j) = v;
            }
            kb += 1;
        }
    }
    bad == 0
}

/// Pack gate and up rows interleaved in pairs: panel p holds rows
/// [g_{8p}, u_{8p}, g_{8p+1}, u_{8p+1}, ..., g_{8p+7}, u_{8p+7}], so each
/// 16-row panel of the packed [2*FFN, k] matrix is 8 gate/up channel pairs.
fn pack_gate_up_interleaved(gate: &[f32], up: &[f32], ffn: usize, k: usize) -> Vec<f32> {
    assert!(ffn % 8 == 0 && k > 0, "pack_gate_up_interleaved: bad shape");
    assert_eq!(gate.len(), ffn * k);
    assert_eq!(up.len(), ffn * k);
    let n = 2 * ffn;
    // Uninitialized: both pack paths (incl. AVX2 k tail) write every element.
    let mut out = uninit_vec::<f32>(n * k);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && k % 8 == 0 {
        unsafe {
            pack_gate_up_interleaved_avx2(gate, up, ffn, k, &mut out);
        }
        return out;
    }
    for p in 0..ffn / 8 {
        let base = p * k * 16;
        for j in 0..8 {
            let g = &gate[(p * 8 + j) * k..(p * 8 + j + 1) * k];
            let u = &up[(p * 8 + j) * k..(p * 8 + j + 1) * k];
            for kk in 0..k {
                out[base + kk * 16 + 2 * j] = g[kk];
                out[base + kk * 16 + 2 * j + 1] = u[kk];
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_gate_up_interleaved_avx2(gate: &[f32], up: &[f32], ffn: usize, k: usize, out: &mut [f32]) {
    let gp = gate.as_ptr();
    let up_ptr = up.as_ptr();
    let op = out.as_mut_ptr();
    for p in 0..ffn / 8 {
        let base = p * k * 16;
        let row0 = p * 8;
        let mut kb = 0usize;
        while kb + 8 <= k {
            let mut gr = [_mm256_setzero_ps(); 8];
            let mut ur = [_mm256_setzero_ps(); 8];
            for r in 0..8 {
                gr[r] = _mm256_loadu_ps(gp.add((row0 + r) * k + kb));
                ur[r] = _mm256_loadu_ps(up_ptr.add((row0 + r) * k + kb));
            }
            let gc = transpose8_avx2(gr);
            let uc = transpose8_avx2(ur);
            for t in 0..8 {
                let lo = _mm256_unpacklo_ps(gc[t], uc[t]);
                let hi = _mm256_unpackhi_ps(gc[t], uc[t]);
                let o0 = _mm256_permute2f128_ps(lo, hi, 0x20);
                let o1 = _mm256_permute2f128_ps(lo, hi, 0x31);
                _mm256_storeu_ps(op.add(base + (kb + t) * 16), o0);
                _mm256_storeu_ps(op.add(base + (kb + t) * 16 + 8), o1);
            }
            kb += 8;
        }
        while kb < k {
            for j in 0..8 {
                *op.add(base + kb * 16 + 2 * j) = *gp.add((row0 + j) * k + kb);
                *op.add(base + kb * 16 + 2 * j + 1) = *up_ptr.add((row0 + j) * k + kb);
            }
            kb += 1;
        }
    }
}

/// Deinterleave one 16-column interleaved gate/up panel (two ymm registers
/// holding 8 channel pairs) and store silu(g)*u for the 8 channels. Uses the
/// exact same operations as silu_mul_row_avx2, so results are bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_silu_store(c0: __m256, c1: __m256, out: *mut f32) {
    let idx_g = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let idx_u = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    let gv = _mm256_blend_ps(
        _mm256_permutevar8x32_ps(c0, idx_g),
        _mm256_permutevar8x32_ps(c1, idx_g),
        0xF0,
    );
    let uv = _mm256_blend_ps(
        _mm256_permutevar8x32_ps(c0, idx_u),
        _mm256_permutevar8x32_ps(c1, idx_u),
        0xF0,
    );
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let e = exp256_ps(_mm256_sub_ps(zero, gv));
    let s = _mm256_div_ps(gv, _mm256_add_ps(one, e));
    _mm256_storeu_ps(out, _mm256_mul_ps(s, uv));
}

/// Fallback epilogue for interleaved gate/up columns (GPU offload or scalar).
fn pair_silu_gate_up(gu: &[f32], mid: &mut [f32], rows: usize, ffn: usize, threads: usize) {
    debug_assert_eq!(gu.len(), rows * 2 * ffn);
    debug_assert_eq!(mid.len(), rows * ffn);
    let gu_ptr = SendConstPtr(gu.as_ptr());
    let mid_ptr = MutPtr(mid.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    par_for(rows, threads, |t| {
        let (gu_ptr, mid_ptr) = (gu_ptr, mid_ptr);
        unsafe {
            let gp = gu_ptr.0.add(t * 2 * ffn);
            let mp = mid_ptr.0.add(t * ffn);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                let mut j = 0usize;
                while j + 8 <= ffn {
                    pair_silu_store(_mm256_loadu_ps(gp.add(2 * j)), _mm256_loadu_ps(gp.add(2 * j + 8)), mp.add(j));
                    j += 8;
                }
                while j < ffn {
                    let g = *gp.add(2 * j);
                    *mp.add(j) = (g / (1.0 + (-g).exp())) * *gp.add(2 * j + 1);
                    j += 1;
                }
                return;
            }
            for j in 0..ffn {
                let g = *gp.add(2 * j);
                *mp.add(j) = (g / (1.0 + (-g).exp())) * *gp.add(2 * j + 1);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_5x16_silu(
    x: *const f32,
    ldx: usize,
    wp: *const f32,
    kc: usize,
    y: *const f32,
    ldy: usize,
    mid: *mut f32,
    ldm: usize,
    add: bool,
) {
    let x0 = x;
    let x1 = x.add(1 * ldx);
    let x2 = x.add(2 * ldx);
    let x3 = x.add(3 * ldx);
    let x4 = x.add(4 * ldx);
    let (mut c00, mut c01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c10, mut c11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c20, mut c21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c30, mut c31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c40, mut c41) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    if add {
        let mut yp = y;
        c00 = _mm256_loadu_ps(yp); c01 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c10 = _mm256_loadu_ps(yp); c11 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c20 = _mm256_loadu_ps(yp); c21 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c30 = _mm256_loadu_ps(yp); c31 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c40 = _mm256_loadu_ps(yp); c41 = _mm256_loadu_ps(yp.add(8));
    }
    let mut p = wp;
    let mut kk = 0usize;
    while kk < kc {
        let w0 = _mm256_loadu_ps(p);
        let w1 = _mm256_loadu_ps(p.add(8));
        let b = _mm256_broadcast_ss(&*x0.add(kk)); c00 = _mm256_fmadd_ps(b, w0, c00); c01 = _mm256_fmadd_ps(b, w1, c01);
        let b = _mm256_broadcast_ss(&*x1.add(kk)); c10 = _mm256_fmadd_ps(b, w0, c10); c11 = _mm256_fmadd_ps(b, w1, c11);
        let b = _mm256_broadcast_ss(&*x2.add(kk)); c20 = _mm256_fmadd_ps(b, w0, c20); c21 = _mm256_fmadd_ps(b, w1, c21);
        let b = _mm256_broadcast_ss(&*x3.add(kk)); c30 = _mm256_fmadd_ps(b, w0, c30); c31 = _mm256_fmadd_ps(b, w1, c31);
        let b = _mm256_broadcast_ss(&*x4.add(kk)); c40 = _mm256_fmadd_ps(b, w0, c40); c41 = _mm256_fmadd_ps(b, w1, c41);
        p = p.add(PANEL);
        kk += 1;
    }
    let mut mp = mid;
    pair_silu_store(c00, c01, mp); mp = mp.add(ldm);
    pair_silu_store(c10, c11, mp); mp = mp.add(ldm);
    pair_silu_store(c20, c21, mp); mp = mp.add(ldm);
    pair_silu_store(c30, c31, mp); mp = mp.add(ldm);
    pair_silu_store(c40, c41, mp);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_1x16_silu(x: *const f32, wp: *const f32, kc: usize, y: *const f32, mid: *mut f32, add: bool) {
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    if add {
        c0 = _mm256_loadu_ps(y);
        c1 = _mm256_loadu_ps(y.add(8));
    }
    let mut p = wp;
    let mut kk = 0usize;
    while kk < kc {
        let b = _mm256_broadcast_ss(&*x.add(kk));
        c0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p), c0);
        c1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p.add(8)), c1);
        p = p.add(PANEL);
        kk += 1;
    }
    pair_silu_store(c0, c1, mid);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_gate_up_tile_avx2(
    x: *const f32,
    k: usize,
    wp: *const f32,
    n: usize,
    gu: *mut f32,
    mid_ptr: *mut f32,
    ffn: usize,
    r0: usize,
    rm: usize,
    c0: usize,
    cn: usize,
) {
    let mut kb = 0usize;
    while kb < k {
        let kc = GEMM_KC.min(k - kb);
        let last = kb + kc == k;
        let add = kb > 0;
        let mut cc = 0usize;
        while cc < cn {
            let col = c0 + cc;
            let panel = col / PANEL;
            let wp_chunk = wp.add(panel * k * PANEL + kb * PANEL);
            let mid_col = panel * 8;
            let mut rr = 0usize;
            if last {
                while rr + 5 <= rm {
                    kernel_5x16_silu(
                        x.add((r0 + rr) * k + kb),
                        k,
                        wp_chunk,
                        kc,
                        gu.add((r0 + rr) * n + col),
                        n,
                        mid_ptr.add((r0 + rr) * ffn + mid_col),
                        ffn,
                        add,
                    );
                    rr += 5;
                }
                while rr < rm {
                    kernel_1x16_silu(
                        x.add((r0 + rr) * k + kb),
                        wp_chunk,
                        kc,
                        gu.add((r0 + rr) * n + col),
                        mid_ptr.add((r0 + rr) * ffn + mid_col),
                        add,
                    );
                    rr += 1;
                }
            } else {
                while rr + 5 <= rm {
                    kernel_5x16(
                        x.add((r0 + rr) * k + kb),
                        k,
                        wp_chunk,
                        kc,
                        gu.add((r0 + rr) * n + col),
                        n,
                        add,
                    );
                    rr += 5;
                }
                while rr < rm {
                    kernel_1x16(
                        x.add((r0 + rr) * k + kb),
                        wp_chunk,
                        kc,
                        gu.add((r0 + rr) * n + col),
                        add,
                    );
                    rr += 1;
                }
            }
            cc += PANEL;
        }
        kb += GEMM_KC;
    }
}

#[cfg(target_arch = "x86_64")]
fn gemm_gate_up_silu_avx2(
    x: &[f32],
    m: usize,
    k: usize,
    wp: &[f32],
    ffn: usize,
    gu: &mut [f32],
    mid: &mut [f32],
    threads: usize,
) {
    let n = 2 * ffn;
    assert!(x.len() >= m * k && wp.len() >= n * k);
    assert!(gu.len() >= m * n && mid.len() >= m * ffn);
    let (rb, nc_cfg) = gemm_tile_dims();
    let nc = nc_cfg.min(n);
    let row_tiles = (m + rb - 1) / rb;
    let col_panels = (n + nc - 1) / nc;
    let total = row_tiles * col_panels;
    let nt = threads.min(total).max(1);
    let guptr = MutPtr(gu.as_mut_ptr());
    let midptr = MutPtr(mid.as_mut_ptr());
    let run = |tid: usize| {
        let (guptr, midptr) = (guptr, midptr);
        let (x, wp) = (x, wp);
        let start = total * tid / nt;
        let end = total * (tid + 1) / nt;
        for t in start..end {
            let cp = t / row_tiles;
            let rt = t % row_tiles;
            let r0 = rt * rb;
            let rm = rb.min(m - r0);
            let c0 = cp * nc;
            let cn = nc.min(n - c0);
            unsafe {
                gemm_gate_up_tile_avx2(x.as_ptr(), k, wp.as_ptr(), n, guptr.0, midptr.0, ffn, r0, rm, c0, cn);
            }
        }
    };
    if nt == 1 {
        run(0);
    } else {
        let pool = vision_pool(threads);
        pool.run(|tid| {
            if tid < nt {
                run(tid);
            }
        });
    }
}

/// 5 token rows x 16 output columns. Per-element accumulation over k is
/// sequential, matching the previous 6x16 kernel bitwise; measured faster
/// (fewer live accumulators leave the compiler more scheduling freedom).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_5x16(x: *const f32, ldx: usize, wp: *const f32, kc: usize, y: *mut f32, ldy: usize, add: bool) {
    let x0 = x;
    let x1 = x.add(1 * ldx);
    let x2 = x.add(2 * ldx);
    let x3 = x.add(3 * ldx);
    let x4 = x.add(4 * ldx);
    let (mut c00, mut c01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c10, mut c11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c20, mut c21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c30, mut c31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c40, mut c41) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    if add {
        let mut yp = y;
        c00 = _mm256_loadu_ps(yp); c01 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c10 = _mm256_loadu_ps(yp); c11 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c20 = _mm256_loadu_ps(yp); c21 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c30 = _mm256_loadu_ps(yp); c31 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c40 = _mm256_loadu_ps(yp); c41 = _mm256_loadu_ps(yp.add(8));
    }
    let mut p = wp; let mut kk = 0usize;
    while kk < kc {
        let w0 = _mm256_loadu_ps(p); let w1 = _mm256_loadu_ps(p.add(8));
        let b = _mm256_broadcast_ss(&*x0.add(kk)); c00 = _mm256_fmadd_ps(b, w0, c00); c01 = _mm256_fmadd_ps(b, w1, c01);
        let b = _mm256_broadcast_ss(&*x1.add(kk)); c10 = _mm256_fmadd_ps(b, w0, c10); c11 = _mm256_fmadd_ps(b, w1, c11);
        let b = _mm256_broadcast_ss(&*x2.add(kk)); c20 = _mm256_fmadd_ps(b, w0, c20); c21 = _mm256_fmadd_ps(b, w1, c21);
        let b = _mm256_broadcast_ss(&*x3.add(kk)); c30 = _mm256_fmadd_ps(b, w0, c30); c31 = _mm256_fmadd_ps(b, w1, c31);
        let b = _mm256_broadcast_ss(&*x4.add(kk)); c40 = _mm256_fmadd_ps(b, w0, c40); c41 = _mm256_fmadd_ps(b, w1, c41);
        p = p.add(PANEL); kk += 1;
    }
    let mut yp = y;
    _mm256_storeu_ps(yp, c00); _mm256_storeu_ps(yp.add(8), c01); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c10); _mm256_storeu_ps(yp.add(8), c11); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c20); _mm256_storeu_ps(yp.add(8), c21); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c30); _mm256_storeu_ps(yp.add(8), c31); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c40); _mm256_storeu_ps(yp.add(8), c41);
}




/// 1 token row x 16 output columns (tail rows, or entire small-M GEMMs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_1x16(x: *const f32, wp: *const f32, kc: usize, y: *mut f32, add: bool) {
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    if add {
        c0 = _mm256_loadu_ps(y);
        c1 = _mm256_loadu_ps(y.add(8));
    }
    let mut p = wp;
    let mut kk = 0usize;
    while kk < kc {
        let b = _mm256_broadcast_ss(&*x.add(kk));
        c0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p), c0);
        c1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p.add(8)), c1);
        p = p.add(PANEL);
        kk += 1;
    }
    _mm256_storeu_ps(y, c0);
    _mm256_storeu_ps(y.add(8), c1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile_avx2(x: *const f32, k: usize, wp: *const f32, n: usize, y: *mut f32, r0: usize, rm: usize, c0: usize, cn: usize) {
    let mut kb = 0usize;
    while kb < k {
        let kc = GEMM_KC.min(k - kb);
        let add = kb > 0;
        let mut cc = 0usize;
        while cc < cn {
            let col = c0 + cc;
            let panel = col / PANEL;
            let wp_chunk = wp.add(panel * k * PANEL + kb * PANEL);
            let mut rr = 0usize;
            while rr + 5 <= rm {
                kernel_5x16(x.add((r0 + rr) * k + kb), k, wp_chunk, kc, y.add((r0 + rr) * n + col), n, add);
                rr += 5;
            }
            while rr < rm {
                kernel_1x16(x.add((r0 + rr) * k + kb), wp_chunk, kc, y.add((r0 + rr) * n + col), add);
                rr += 1;
            }
            cc += PANEL;
        }
        kb += GEMM_KC;
    }
}


unsafe fn gemm_tile_scalar(
    x: *const f32,
    k: usize,
    wp: *const f32,
    n: usize,
    y: *mut f32,
    r0: usize,
    rm: usize,
    c0: usize,
    cn: usize,
) {
    for r in r0..r0 + rm {
        let xp = x.add(r * k);
        for c in c0..c0 + cn {
            let panel = c / PANEL;
            let lane = c % PANEL;
            let wc = wp.add(panel * k * PANEL + lane);
            let mut a0 = 0f32;
            let mut a1 = 0f32;
            let mut a2 = 0f32;
            let mut a3 = 0f32;
            let mut kk = 0usize;
            while kk + 4 <= k {
                a0 += *xp.add(kk) * *wc.add(kk * PANEL);
                a1 += *xp.add(kk + 1) * *wc.add((kk + 1) * PANEL);
                a2 += *xp.add(kk + 2) * *wc.add((kk + 2) * PANEL);
                a3 += *xp.add(kk + 3) * *wc.add((kk + 3) * PANEL);
                kk += 4;
            }
            let mut acc = a0 + a1 + a2 + a3;
            while kk < k {
                acc += *xp.add(kk) * *wc.add(kk * PANEL);
                kk += 1;
            }
            *y.add(r * n + c) = acc;
        }
    }
}

/// Tiled, multithreaded GEMM: `y[m, n] = x[m, k] * W[n, k]^T`, where `wp` is
/// the panel-packed form of `W` (see [`pack_panels`]). Dispatches to AVX2+FMA
/// when available, scalar otherwise, and optionally splits columns with the
/// OpenCL GPU offload helper.
fn gemm(x: &[f32], m: usize, k: usize, wp: &[f32], n: usize, y: &mut [f32], threads: usize, gpu: Option<&crate::opencl::GpuGemm>) {
    assert!(m > 0 && k > 0 && n > 0, "gemm: empty dimensions");
    assert_eq!(n % PANEL, 0, "gemm: n must be a multiple of {PANEL}");
    assert!(x.len() >= m * k, "gemm: x too small");
    assert!(wp.len() >= n * k, "gemm: packed weights too small");
    assert!(y.len() >= m * n, "gemm: y too small");
    if let Some(g) = gpu {
        let yptr = y.as_mut_ptr();
        let ylen = y.len();
        let ok = unsafe {
            g.hybrid_gemm(
                x, m, k, wp, n, yptr,
                |n_cpu| {
                    let ys = std::slice::from_raw_parts_mut(yptr, ylen);
                    gemm_cpu(x, m, k, wp, n, ys, threads, n_cpu);
                },
                threads,
            )
        };
        if ok {
            return;
        }
    }
    gemm_cpu(x, m, k, wp, n, y, threads, n);
}

/// CPU-only tiled GEMM writing the leading `n_cols` output columns (row stride
/// remains `n`, so hybrid CPU+GPU calls can fill disjoint column ranges).
fn gemm_cpu(x: &[f32], m: usize, k: usize, wp: &[f32], n: usize, y: &mut [f32], threads: usize, n_cols: usize) {
    let (rb, nc_cfg) = gemm_tile_dims();
    let nc = nc_cfg.min(n_cols);
    let row_tiles = (m + rb - 1) / rb;
    let col_panels = (n_cols + nc - 1) / nc;
    let total = row_tiles * col_panels;
    let nt = threads.min(total).max(1);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let yptr = MutPtr(y.as_mut_ptr());

    let run = |tid: usize| {
        let yptr = yptr;
        let (x, wp) = (x, wp);
        let start = total * tid / nt;
        let end = total * (tid + 1) / nt;
        for t in start..end {
            let cp = t / row_tiles;
            let rt = t % row_tiles;
            let r0 = rt * rb;
            let rm = rb.min(m - r0);
            let c0 = cp * nc;
            let cn = nc.min(n_cols - c0);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    gemm_tile_avx2(x.as_ptr(), k, wp.as_ptr(), n, yptr.0, r0, rm, c0, cn);
                }
                continue;
            }
            let _ = use_avx2;
            unsafe {
                gemm_tile_scalar(x.as_ptr(), k, wp.as_ptr(), n, yptr.0, r0, rm, c0, cn);
            }
        }
    };

    if nt == 1 {
        run(0);
    } else {
        let pool = vision_pool(threads);
        pool.run(|tid| {
            if tid < nt {
                run(tid);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Bias-fused GEMM (projector mm.2 epilogue)
// ---------------------------------------------------------------------------

/// 5 token rows x 16 output columns with a bias-add epilogue. Accumulation
/// over k is identical to `kernel_5x16` (same FMA order, including the
/// `add` partial from previous K-blocks); only the final store adds
/// `bias[col..col+16]` with a single f32 add per element, exactly like the
/// separate post-GEMM bias pass. Bit-identical output (unit-tested).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_5x16_bias(
    x: *const f32,
    ldx: usize,
    wp: *const f32,
    kc: usize,
    y: *mut f32,
    ldy: usize,
    bias: *const f32,
    add: bool,
) {
    let x0 = x;
    let x1 = x.add(1 * ldx);
    let x2 = x.add(2 * ldx);
    let x3 = x.add(3 * ldx);
    let x4 = x.add(4 * ldx);
    let (mut c00, mut c01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c10, mut c11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c20, mut c21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c30, mut c31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut c40, mut c41) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    if add {
        let mut yp = y;
        c00 = _mm256_loadu_ps(yp); c01 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c10 = _mm256_loadu_ps(yp); c11 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c20 = _mm256_loadu_ps(yp); c21 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c30 = _mm256_loadu_ps(yp); c31 = _mm256_loadu_ps(yp.add(8)); yp = yp.add(ldy);
        c40 = _mm256_loadu_ps(yp); c41 = _mm256_loadu_ps(yp.add(8));
    }
    let mut p = wp; let mut kk = 0usize;
    while kk < kc {
        let w0 = _mm256_loadu_ps(p); let w1 = _mm256_loadu_ps(p.add(8));
        let b = _mm256_broadcast_ss(&*x0.add(kk)); c00 = _mm256_fmadd_ps(b, w0, c00); c01 = _mm256_fmadd_ps(b, w1, c01);
        let b = _mm256_broadcast_ss(&*x1.add(kk)); c10 = _mm256_fmadd_ps(b, w0, c10); c11 = _mm256_fmadd_ps(b, w1, c11);
        let b = _mm256_broadcast_ss(&*x2.add(kk)); c20 = _mm256_fmadd_ps(b, w0, c20); c21 = _mm256_fmadd_ps(b, w1, c21);
        let b = _mm256_broadcast_ss(&*x3.add(kk)); c30 = _mm256_fmadd_ps(b, w0, c30); c31 = _mm256_fmadd_ps(b, w1, c31);
        let b = _mm256_broadcast_ss(&*x4.add(kk)); c40 = _mm256_fmadd_ps(b, w0, c40); c41 = _mm256_fmadd_ps(b, w1, c41);
        p = p.add(PANEL); kk += 1;
    }
    let b0 = _mm256_loadu_ps(bias);
    let b1 = _mm256_loadu_ps(bias.add(8));
    let mut yp = y;
    _mm256_storeu_ps(yp, _mm256_add_ps(c00, b0)); _mm256_storeu_ps(yp.add(8), _mm256_add_ps(c01, b1)); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, _mm256_add_ps(c10, b0)); _mm256_storeu_ps(yp.add(8), _mm256_add_ps(c11, b1)); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, _mm256_add_ps(c20, b0)); _mm256_storeu_ps(yp.add(8), _mm256_add_ps(c21, b1)); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, _mm256_add_ps(c30, b0)); _mm256_storeu_ps(yp.add(8), _mm256_add_ps(c31, b1)); yp = yp.add(ldy);
    _mm256_storeu_ps(yp, _mm256_add_ps(c40, b0)); _mm256_storeu_ps(yp.add(8), _mm256_add_ps(c41, b1));
}

/// 1 token row x 16 output columns with bias epilogue (see `kernel_5x16_bias`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_1x16_bias(x: *const f32, wp: *const f32, kc: usize, y: *mut f32, bias: *const f32, add: bool) {
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    if add {
        c0 = _mm256_loadu_ps(y);
        c1 = _mm256_loadu_ps(y.add(8));
    }
    let mut p = wp;
    let mut kk = 0usize;
    while kk < kc {
        let b = _mm256_broadcast_ss(&*x.add(kk));
        c0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p), c0);
        c1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p.add(8)), c1);
        p = p.add(PANEL);
        kk += 1;
    }
    _mm256_storeu_ps(y, _mm256_add_ps(c0, _mm256_loadu_ps(bias)));
    _mm256_storeu_ps(y.add(8), _mm256_add_ps(c1, _mm256_loadu_ps(bias.add(8))));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_bias_tile_avx2(
    x: *const f32,
    k: usize,
    wp: *const f32,
    n: usize,
    y: *mut f32,
    bias: *const f32,
    r0: usize,
    rm: usize,
    c0: usize,
    cn: usize,
) {
    let mut kb = 0usize;
    while kb < k {
        let kc = GEMM_KC.min(k - kb);
        let last = kb + kc == k;
        let add = kb > 0;
        let mut cc = 0usize;
        while cc < cn {
            let col = c0 + cc;
            let panel = col / PANEL;
            let wp_chunk = wp.add(panel * k * PANEL + kb * PANEL);
            let mut rr = 0usize;
            if last {
                while rr + 5 <= rm {
                    kernel_5x16_bias(
                        x.add((r0 + rr) * k + kb),
                        k,
                        wp_chunk,
                        kc,
                        y.add((r0 + rr) * n + col),
                        n,
                        bias.add(col),
                        add,
                    );
                    rr += 5;
                }
                while rr < rm {
                    kernel_1x16_bias(x.add((r0 + rr) * k + kb), wp_chunk, kc, y.add((r0 + rr) * n + col), bias.add(col), add);
                    rr += 1;
                }
            } else {
                while rr + 5 <= rm {
                    kernel_5x16(x.add((r0 + rr) * k + kb), k, wp_chunk, kc, y.add((r0 + rr) * n + col), n, add);
                    rr += 5;
                }
                while rr < rm {
                    kernel_1x16(x.add((r0 + rr) * k + kb), wp_chunk, kc, y.add((r0 + rr) * n + col), add);
                    rr += 1;
                }
            }
            cc += PANEL;
        }
        kb += GEMM_KC;
    }
}

/// `y[m, n] = x[m, k] * W[n, k]^T + bias[n]`, AVX2 CPU only, tiled exactly
/// like `gemm_cpu` (same tile partition and per-element accumulation order).
/// Caller must have checked `has_avx2_fma()`. Writes every element of
/// `y[..m*n]`.
#[cfg(target_arch = "x86_64")]
fn gemm_bias_cpu(x: &[f32], m: usize, k: usize, wp: &[f32], n: usize, y: &mut [f32], bias: &[f32], threads: usize) {
    assert!(m > 0 && k > 0 && n > 0 && n % PANEL == 0, "gemm_bias_cpu: bad shape");
    assert!(x.len() >= m * k && wp.len() >= n * k && y.len() >= m * n && bias.len() >= n, "gemm_bias_cpu: undersized buffer");
    let (rb, nc_cfg) = gemm_tile_dims();
    let nc = nc_cfg.min(n);
    let row_tiles = (m + rb - 1) / rb;
    let col_panels = (n + nc - 1) / nc;
    let total = row_tiles * col_panels;
    let nt = threads.min(total).max(1);
    let yptr = MutPtr(y.as_mut_ptr());
    let bias_ptr = SendConstPtr(bias.as_ptr());
    let run = |tid: usize| {
        let yptr = yptr;
        let bias_ptr = bias_ptr;
        let (x, wp) = (x, wp);
        let start = total * tid / nt;
        let end = total * (tid + 1) / nt;
        for t in start..end {
            let cp = t / row_tiles;
            let rt = t % row_tiles;
            let r0 = rt * rb;
            let rm = rb.min(m - r0);
            let c0 = cp * nc;
            let cn = nc.min(n - c0);
            unsafe {
                gemm_bias_tile_avx2(x.as_ptr(), k, wp.as_ptr(), n, yptr.0, bias_ptr.0, r0, rm, c0, cn);
            }
        }
    };
    if nt == 1 {
        run(0);
    } else {
        let pool = vision_pool(threads);
        pool.run(|tid| {
            if tid < nt {
                run(tid);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Attention kernels
// ---------------------------------------------------------------------------

/// Vectorized exp(x) for 8 f32 lanes (Cephes-style range reduction + degree-6
/// polynomial). Relative error ~2e-7 on [-87, 88]; clamps outside that range.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256_ps(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693145751953125f32);
    let ln2_lo = _mm256_set1_ps(1.428606765330187e-6f32);
    let xc = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-87.3f32)),
        _mm256_set1_ps(88.3f32),
    );
    let kf = _mm256_round_ps(
        _mm256_mul_ps(xc, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let mut r = _mm256_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    let mut p = _mm256_set1_ps(1.0f32 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32));
    let ki = _mm256_cvtps_epi32(kf);
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2)
}

/// out[j] = silu(g[j]) * u[j] = (g / (1 + exp(-g))) * u, vectorized.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_row_avx2(g: *const f32, u: *const f32, out: *mut f32, len: usize) {
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= len {
        let gv = _mm256_loadu_ps(g.add(j));
        let uv = _mm256_loadu_ps(u.add(j));
        let e = exp256_ps(_mm256_sub_ps(zero, gv));
        let s = _mm256_div_ps(gv, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out.add(j), _mm256_mul_ps(s, uv));
        j += 8;
    }
    while j < len {
        let gv = *g.add(j);
        *out.add(j) = (gv / (1.0 + (-gv).exp())) * *u.add(j);
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace(p: *mut f32, n: usize) {
    // max
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut j = 0usize;
    while j + 8 <= n {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p.add(j)));
        j += 8;
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m128 = _mm_max_ps(lo, hi);
    let m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    let mut mx = _mm_cvtss_f32(m128);
    while j < n {
        mx = mx.max(*p.add(j));
        j += 1;
    }
    // exp(x - max) and sum
    let vmx = _mm256_set1_ps(mx);
    let mut vsum = _mm256_setzero_ps();
    j = 0;
    while j + 8 <= n {
        let e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(j)), vmx));
        _mm256_storeu_ps(p.add(j), e);
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    let mut sum = hsum256(vsum);
    while j < n {
        let e = (*p.add(j) - mx).exp();
        *p.add(j) = e;
        sum += e;
        j += 1;
    }
    // normalize
    let inv_s = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv_s);
    j = 0;
    while j + 8 <= n {
        _mm256_storeu_ps(p.add(j), _mm256_mul_ps(_mm256_loadu_ps(p.add(j)), vinv));
        j += 8;
    }
    while j < n {
        *p.add(j) *= inv_s;
        j += 1;
    }
}





/// Blocked attention v2: scores in 4-query x 2-key blocks (Q chunks held in
/// registers across both keys: 6 loads per 8 FMAs vs 9), value phase in
/// 4-query x 16-dim blocks (6 loads per 8 FMAs vs 9). Per-element
/// accumulation order is identical to attn_head_avx2, so results are
/// bitwise identical. Requires n % 4 == 0 (always true for even grids);
/// callers fall back to attn_head_avx2 otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_head_v2_avx2(q: *const f32, k: *const f32, v: *const f32, n: usize, q_stride: usize, kv_stride: usize, out_off: usize, out: *mut f32, out_stride: usize, scale: f32, scores: *mut f32) {
    // ---- scores: 4 queries x 2 keys ----
    let mut i0 = 0usize;
    while i0 + 4 <= n {
        let qp0 = q.add(i0 * q_stride);
        let qp1 = q.add((i0 + 1) * q_stride);
        let qp2 = q.add((i0 + 2) * q_stride);
        let qp3 = q.add((i0 + 3) * q_stride);
        let mut j0 = 0usize;
        while j0 + 2 <= n {
            let kp0 = k.add(j0 * kv_stride);
            let kp1 = k.add((j0 + 1) * kv_stride);
            let (mut a00, mut a01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a10, mut a11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a20, mut a21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a30, mut a31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut kk = 0usize;
            while kk < HEAD_DIM {
                let qv0 = _mm256_loadu_ps(qp0.add(kk));
                let qv1 = _mm256_loadu_ps(qp1.add(kk));
                let qv2 = _mm256_loadu_ps(qp2.add(kk));
                let qv3 = _mm256_loadu_ps(qp3.add(kk));
                let kv0 = _mm256_loadu_ps(kp0.add(kk));
                let kv1 = _mm256_loadu_ps(kp1.add(kk));
                a00 = _mm256_fmadd_ps(qv0, kv0, a00); a01 = _mm256_fmadd_ps(qv0, kv1, a01);
                a10 = _mm256_fmadd_ps(qv1, kv0, a10); a11 = _mm256_fmadd_ps(qv1, kv1, a11);
                a20 = _mm256_fmadd_ps(qv2, kv0, a20); a21 = _mm256_fmadd_ps(qv2, kv1, a21);
                a30 = _mm256_fmadd_ps(qv3, kv0, a30); a31 = _mm256_fmadd_ps(qv3, kv1, a31);
                kk += 8;
            }
            *scores.add(j0) = hsum256(a00) * scale;
            *scores.add(n + j0) = hsum256(a10) * scale;
            *scores.add(2 * n + j0) = hsum256(a20) * scale;
            *scores.add(3 * n + j0) = hsum256(a30) * scale;
            *scores.add(j0 + 1) = hsum256(a01) * scale;
            *scores.add(n + j0 + 1) = hsum256(a11) * scale;
            *scores.add(2 * n + j0 + 1) = hsum256(a21) * scale;
            *scores.add(3 * n + j0 + 1) = hsum256(a31) * scale;
            j0 += 2;
        }
        for a in 0..4 {
            softmax_inplace(scores.add(a * n), n);
        }
        // ---- values: 4 queries x 16 dims ----
        let mut d0 = 0usize;
        while d0 < HEAD_DIM {
            let (mut o00, mut o01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o10, mut o11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o20, mut o21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o30, mut o31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for j in 0..n {
                let vp = v.add(j * kv_stride + d0);
                let vv0 = _mm256_loadu_ps(vp);
                let vv1 = _mm256_loadu_ps(vp.add(8));
                let b0 = _mm256_broadcast_ss(&*scores.add(j));
                let b1 = _mm256_broadcast_ss(&*scores.add(n + j));
                let b2 = _mm256_broadcast_ss(&*scores.add(2 * n + j));
                let b3 = _mm256_broadcast_ss(&*scores.add(3 * n + j));
                o00 = _mm256_fmadd_ps(b0, vv0, o00); o01 = _mm256_fmadd_ps(b0, vv1, o01);
                o10 = _mm256_fmadd_ps(b1, vv0, o10); o11 = _mm256_fmadd_ps(b1, vv1, o11);
                o20 = _mm256_fmadd_ps(b2, vv0, o20); o21 = _mm256_fmadd_ps(b2, vv1, o21);
                o30 = _mm256_fmadd_ps(b3, vv0, o30); o31 = _mm256_fmadd_ps(b3, vv1, o31);
            }
            _mm256_storeu_ps(out.add(i0 * out_stride + out_off + d0), o00);
            _mm256_storeu_ps(out.add(i0 * out_stride + out_off + d0 + 8), o01);
            _mm256_storeu_ps(out.add((i0 + 1) * out_stride + out_off + d0), o10);
            _mm256_storeu_ps(out.add((i0 + 1) * out_stride + out_off + d0 + 8), o11);
            _mm256_storeu_ps(out.add((i0 + 2) * out_stride + out_off + d0), o20);
            _mm256_storeu_ps(out.add((i0 + 2) * out_stride + out_off + d0 + 8), o21);
            _mm256_storeu_ps(out.add((i0 + 3) * out_stride + out_off + d0), o30);
            _mm256_storeu_ps(out.add((i0 + 3) * out_stride + out_off + d0 + 8), o31);
            d0 += 16;
        }
        i0 += 4;
    }
    debug_assert_eq!(i0, n);
}

/// Blocked attention v2 with transpose-batched score reductions
/// (`hsum8_batched_avx2`, bit-identical totals to v2's per-dot `hsum256`).
/// Same 4-query x 2-key score tiles, softmax, and 4-query x 16-dim value
/// phase as `attn_head_v2_avx2`; only the 8 horizontal reductions per tile
/// are batched into one 8x8 transpose + elementwise tree adds, then spilled
/// to a stack array and scattered to the 4 strided score rows.
/// Requires n % 4 == 0, exactly like v2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_head_v2t_avx2(q: *const f32, k: *const f32, v: *const f32, n: usize, q_stride: usize, kv_stride: usize, out_off: usize, out: *mut f32, out_stride: usize, scale: f32, scores: *mut f32) {
    let vs = _mm256_set1_ps(scale);
    let mut i0 = 0usize;
    while i0 + 4 <= n {
        // ---- scores: 4 queries x 2 keys, batched reduction ----
        let qp0 = q.add(i0 * q_stride);
        let qp1 = q.add((i0 + 1) * q_stride);
        let qp2 = q.add((i0 + 2) * q_stride);
        let qp3 = q.add((i0 + 3) * q_stride);
        let mut j0 = 0usize;
        while j0 + 2 <= n {
            let kp0 = k.add(j0 * kv_stride);
            let kp1 = k.add((j0 + 1) * kv_stride);
            let (mut a00, mut a01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a10, mut a11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a20, mut a21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a30, mut a31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut kk = 0usize;
            while kk < HEAD_DIM {
                let qv0 = _mm256_loadu_ps(qp0.add(kk));
                let qv1 = _mm256_loadu_ps(qp1.add(kk));
                let qv2 = _mm256_loadu_ps(qp2.add(kk));
                let qv3 = _mm256_loadu_ps(qp3.add(kk));
                let kv0 = _mm256_loadu_ps(kp0.add(kk));
                let kv1 = _mm256_loadu_ps(kp1.add(kk));
                a00 = _mm256_fmadd_ps(qv0, kv0, a00); a01 = _mm256_fmadd_ps(qv0, kv1, a01);
                a10 = _mm256_fmadd_ps(qv1, kv0, a10); a11 = _mm256_fmadd_ps(qv1, kv1, a11);
                a20 = _mm256_fmadd_ps(qv2, kv0, a20); a21 = _mm256_fmadd_ps(qv2, kv1, a21);
                a30 = _mm256_fmadd_ps(qv3, kv0, a30); a31 = _mm256_fmadd_ps(qv3, kv1, a31);
                kk += 8;
            }
            let tot = _mm256_mul_ps(hsum8_batched_avx2([a00, a10, a20, a30, a01, a11, a21, a31]), vs);
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), tot);
            *scores.add(j0) = tmp[0];
            *scores.add(n + j0) = tmp[1];
            *scores.add(2 * n + j0) = tmp[2];
            *scores.add(3 * n + j0) = tmp[3];
            *scores.add(j0 + 1) = tmp[4];
            *scores.add(n + j0 + 1) = tmp[5];
            *scores.add(2 * n + j0 + 1) = tmp[6];
            *scores.add(3 * n + j0 + 1) = tmp[7];
            j0 += 2;
        }
        for a in 0..4 {
            softmax_inplace(scores.add(a * n), n);
        }
        // ---- values: 4 queries x 16 dims (identical to v2) ----
        let mut d0 = 0usize;
        while d0 < HEAD_DIM {
            let (mut o00, mut o01) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o10, mut o11) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o20, mut o21) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut o30, mut o31) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for j in 0..n {
                let vp = v.add(j * kv_stride + d0);
                let vv0 = _mm256_loadu_ps(vp);
                let vv1 = _mm256_loadu_ps(vp.add(8));
                let b0 = _mm256_broadcast_ss(&*scores.add(j));
                let b1 = _mm256_broadcast_ss(&*scores.add(n + j));
                let b2 = _mm256_broadcast_ss(&*scores.add(2 * n + j));
                let b3 = _mm256_broadcast_ss(&*scores.add(3 * n + j));
                o00 = _mm256_fmadd_ps(b0, vv0, o00); o01 = _mm256_fmadd_ps(b0, vv1, o01);
                o10 = _mm256_fmadd_ps(b1, vv0, o10); o11 = _mm256_fmadd_ps(b1, vv1, o11);
                o20 = _mm256_fmadd_ps(b2, vv0, o20); o21 = _mm256_fmadd_ps(b2, vv1, o21);
                o30 = _mm256_fmadd_ps(b3, vv0, o30); o31 = _mm256_fmadd_ps(b3, vv1, o31);
            }
            _mm256_storeu_ps(out.add(i0 * out_stride + out_off + d0), o00);
            _mm256_storeu_ps(out.add(i0 * out_stride + out_off + d0 + 8), o01);
            _mm256_storeu_ps(out.add((i0 + 1) * out_stride + out_off + d0), o10);
            _mm256_storeu_ps(out.add((i0 + 1) * out_stride + out_off + d0 + 8), o11);
            _mm256_storeu_ps(out.add((i0 + 2) * out_stride + out_off + d0), o20);
            _mm256_storeu_ps(out.add((i0 + 2) * out_stride + out_off + d0 + 8), o21);
            _mm256_storeu_ps(out.add((i0 + 3) * out_stride + out_off + d0), o30);
            _mm256_storeu_ps(out.add((i0 + 3) * out_stride + out_off + d0 + 8), o31);
            d0 += 16;
        }
        i0 += 4;
    }
    debug_assert_eq!(i0, n);
}

/// Attention scores reduction: 1 = transpose-batched hsum (default),
/// 0 = v2 per-dot hsum (`BRR_VISION_SCORES=v2`); both bit-identical.
/// See `attn_head_avx2`.
fn attn_scores_variant() -> u8 {
    static C: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *C.get_or_init(|| match std::env::var("BRR_VISION_SCORES").ok().as_deref() {
        Some("v2") => 0,
        _ => 1,
    })
}

/// Fused gate_up+SiLU epilogue opt-out (`BRR_VISION_NO_FUSED_SILU=1` uses
/// the separate GEMM + pair epilogue fallback path; default on).
fn fused_silu_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("BRR_VISION_NO_FUSED_SILU").is_none())
}

/// Bidirectional attention for one query head over all n keys/values.
/// Scores phase: 8 queries share every K row load. Value phase: 8 queries x 8
/// head dims share every V row load (8 ymm accumulators + broadcast).
/// `scores` must hold at least 8 * n floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_head_avx2(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    n: usize,
    q_stride: usize,
    kv_stride: usize,
    out_off: usize,
    out: *mut f32,
    out_stride: usize,
    scale: f32,
    scores: *mut f32,
) {
    if n % 4 == 0 {
        match attn_scores_variant() {
            1 => attn_head_v2t_avx2(q, k, v, n, q_stride, kv_stride, out_off, out, out_stride, scale, scores),
            _ => attn_head_v2_avx2(q, k, v, n, q_stride, kv_stride, out_off, out, out_stride, scale, scores),
        }
        return;
    }
    let qoff = out_off;
    let mut i0 = 0usize;

    while i0 + 8 <= n {
        let qp0 = q.add((i0 + 0) * q_stride);
        let qp1 = q.add((i0 + 1) * q_stride);
        let qp2 = q.add((i0 + 2) * q_stride);
        let qp3 = q.add((i0 + 3) * q_stride);
        let qp4 = q.add((i0 + 4) * q_stride);
        let qp5 = q.add((i0 + 5) * q_stride);
        let qp6 = q.add((i0 + 6) * q_stride);
        let qp7 = q.add((i0 + 7) * q_stride);

        // ---- scores: 8 query rows x all keys ----
        for j in 0..n {
            let kp = k.add(j * kv_stride);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk < HEAD_DIM {
                let kv = _mm256_loadu_ps(kp.add(kk));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(kk)), kv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(kk)), kv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2.add(kk)), kv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3.add(kk)), kv, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(qp4.add(kk)), kv, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(qp5.add(kk)), kv, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(qp6.add(kk)), kv, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(qp7.add(kk)), kv, a7);
                kk += 8;
            }
            *scores.add(j) = hsum256(a0) * scale;
            *scores.add(n + j) = hsum256(a1) * scale;
            *scores.add(2 * n + j) = hsum256(a2) * scale;
            *scores.add(3 * n + j) = hsum256(a3) * scale;
            *scores.add(4 * n + j) = hsum256(a4) * scale;
            *scores.add(5 * n + j) = hsum256(a5) * scale;
            *scores.add(6 * n + j) = hsum256(a6) * scale;
            *scores.add(7 * n + j) = hsum256(a7) * scale;
        }
        for a in 0..8 {
            softmax_inplace(scores.add(a * n), n);
        }

        // ---- weighted values: 8 queries x 8 dims tile, share each V row ----
        let mut d0 = 0usize;
        while d0 < HEAD_DIM {
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            let mut o4 = _mm256_setzero_ps();
            let mut o5 = _mm256_setzero_ps();
            let mut o6 = _mm256_setzero_ps();
            let mut o7 = _mm256_setzero_ps();
            for j in 0..n {
                let vv = _mm256_loadu_ps(v.add(j * kv_stride + d0));
                let b0 = _mm256_broadcast_ss(&*scores.add(j));
                let b1 = _mm256_broadcast_ss(&*scores.add(n + j));
                let b2 = _mm256_broadcast_ss(&*scores.add(2 * n + j));
                let b3 = _mm256_broadcast_ss(&*scores.add(3 * n + j));
                let b4 = _mm256_broadcast_ss(&*scores.add(4 * n + j));
                let b5 = _mm256_broadcast_ss(&*scores.add(5 * n + j));
                let b6 = _mm256_broadcast_ss(&*scores.add(6 * n + j));
                let b7 = _mm256_broadcast_ss(&*scores.add(7 * n + j));
                o0 = _mm256_fmadd_ps(b0, vv, o0);
                o1 = _mm256_fmadd_ps(b1, vv, o1);
                o2 = _mm256_fmadd_ps(b2, vv, o2);
                o3 = _mm256_fmadd_ps(b3, vv, o3);
                o4 = _mm256_fmadd_ps(b4, vv, o4);
                o5 = _mm256_fmadd_ps(b5, vv, o5);
                o6 = _mm256_fmadd_ps(b6, vv, o6);
                o7 = _mm256_fmadd_ps(b7, vv, o7);
            }
            _mm256_storeu_ps(out.add((i0 + 0) * out_stride + qoff + d0), o0);
            _mm256_storeu_ps(out.add((i0 + 1) * out_stride + qoff + d0), o1);
            _mm256_storeu_ps(out.add((i0 + 2) * out_stride + qoff + d0), o2);
            _mm256_storeu_ps(out.add((i0 + 3) * out_stride + qoff + d0), o3);
            _mm256_storeu_ps(out.add((i0 + 4) * out_stride + qoff + d0), o4);
            _mm256_storeu_ps(out.add((i0 + 5) * out_stride + qoff + d0), o5);
            _mm256_storeu_ps(out.add((i0 + 6) * out_stride + qoff + d0), o6);
            _mm256_storeu_ps(out.add((i0 + 7) * out_stride + qoff + d0), o7);
            d0 += 8;
        }
        i0 += 8;
    }

    // Remaining queries (< 8): one at a time, query kept in 8 registers.
    while i0 < n {
        let qp = q.add(i0 * q_stride);
        let q0 = _mm256_loadu_ps(qp.add(0));
        let q1 = _mm256_loadu_ps(qp.add(8));
        let q2 = _mm256_loadu_ps(qp.add(16));
        let q3 = _mm256_loadu_ps(qp.add(24));
        let q4 = _mm256_loadu_ps(qp.add(32));
        let q5 = _mm256_loadu_ps(qp.add(40));
        let q6 = _mm256_loadu_ps(qp.add(48));
        let q7 = _mm256_loadu_ps(qp.add(56));
        for j in 0..n {
            let kp = k.add(j * kv_stride);
            let mut a = _mm256_mul_ps(q0, _mm256_loadu_ps(kp.add(0)));
            a = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp.add(8)), a);
            a = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kp.add(16)), a);
            a = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kp.add(24)), a);
            a = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kp.add(32)), a);
            a = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kp.add(40)), a);
            a = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kp.add(48)), a);
            a = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kp.add(56)), a);
            *scores.add(j) = hsum256(a) * scale;
        }
        softmax_inplace(scores, n);
        let mut o0 = _mm256_setzero_ps();
        let mut o1 = _mm256_setzero_ps();
        let mut o2 = _mm256_setzero_ps();
        let mut o3 = _mm256_setzero_ps();
        let mut o4 = _mm256_setzero_ps();
        let mut o5 = _mm256_setzero_ps();
        let mut o6 = _mm256_setzero_ps();
        let mut o7 = _mm256_setzero_ps();
        for j in 0..n {
            let pj = _mm256_broadcast_ss(&*scores.add(j));
            let vp = v.add(j * kv_stride);
            o0 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(0)), o0);
            o1 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(8)), o1);
            o2 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(16)), o2);
            o3 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(24)), o3);
            o4 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(32)), o4);
            o5 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(40)), o5);
            o6 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(48)), o6);
            o7 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vp.add(56)), o7);
        }
        let op = out.add(i0 * out_stride + qoff);
        _mm256_storeu_ps(op.add(0), o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
        _mm256_storeu_ps(op.add(32), o4);
        _mm256_storeu_ps(op.add(40), o5);
        _mm256_storeu_ps(op.add(48), o6);
        _mm256_storeu_ps(op.add(56), o7);
        i0 += 1;
    }
}

unsafe fn attn_head_scalar(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    n: usize,
    q_stride: usize,
    kv_stride: usize,
    out_off: usize,
    out: *mut f32,
    out_stride: usize,
    scale: f32,
    scores: *mut f32,
) {
    let qoff = out_off;
    for i in 0..n {
        let qp = q.add(i * q_stride);
        for j in 0..n {
            let kp = k.add(j * kv_stride);
            let mut dot = 0f32;
            for d in 0..HEAD_DIM {
                dot += *qp.add(d) * *kp.add(d);
            }
            *scores.add(j) = dot * scale;
        }
        let mut mx = f32::NEG_INFINITY;
        for j in 0..n {
            let s = *scores.add(j);
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0f32;
        for j in 0..n {
            let e = (*scores.add(j) - mx).exp();
            *scores.add(j) = e;
            sum += e;
        }
        let op = out.add(i * out_stride + qoff);
        for d in 0..HEAD_DIM {
            *op.add(d) = 0.0;
        }
        for j in 0..n {
            let p = *scores.add(j) / sum;
            let vp = v.add(j * kv_stride);
            for d in 0..HEAD_DIM {
                *op.add(d) += p * *vp.add(d);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal private GGUF reader
// ---------------------------------------------------------------------------

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;

struct TensorInfo {
    dims: Vec<usize>,
    ty: u32,
    offset: u64,
}

#[derive(Debug, Clone)]
enum Meta {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Meta>),
}

impl Meta {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Meta::UInt(v) => Some(*v as f64),
            Meta::Int(v) => Some(*v as f64),
            Meta::Float(v) => Some(*v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Meta::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct FileCursor {
    file: File,
    pos: u64,
    len: u64,
}

impl FileCursor {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.file
            .seek(SeekFrom::Start(self.pos))
            .map_err(|e| format!("seek failed: {e}"))?;
        self.file
            .read_exact(buf)
            .map_err(|e| format!("read failed at offset {}: {e}", self.pos))?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn read_vec(&mut self, n: usize) -> Result<Vec<u8>, String> {
        if self.pos.checked_add(n as u64).map_or(true, |e| e > self.len) {
            return Err(format!("unexpected EOF reading {n} bytes at {}", self.pos));
        }
        let mut v = vec![0u8; n];
        self.read_exact(&mut v)?;
        Ok(v)
    }
    fn u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > 1 << 28 {
            return Err(format!("implausible GGUF string length {n}"));
        }
        let bytes = self.read_vec(n)?;
        String::from_utf8(bytes).map_err(|e| format!("invalid utf-8 in GGUF string: {e}"))
    }
}

struct Gguf {
    cur: FileCursor,
    infos: HashMap<String, TensorInfo>,
    kv: HashMap<String, Meta>,
    data_start: u64,
}

impl Gguf {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();
        let mut cur = FileCursor { file, pos: 0, len };
        let mut magic = [0u8; 4];
        cur.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(format!("{}: not a GGUF file (bad magic)", path.display()));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let tensor_count = cur.u64()? as usize;
        let kv_count = cur.u64()? as usize;
        let mut kv = HashMap::new();
        for i in 0..kv_count {
            let key = cur.string().map_err(|e| format!("kv[{i}] key: {e}"))?;
            let ty = cur.u32()?;
            let val = read_meta(&mut cur, ty, 0).map_err(|e| format!("kv '{key}': {e}"))?;
            kv.insert(key, val);
        }
        let mut infos = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = cur.string().map_err(|e| format!("tensor[{i}] name: {e}"))?;
            let nd = cur.u32()? as usize;
            if nd == 0 || nd > 8 {
                return Err(format!("tensor '{name}': bad n_dims {nd}"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                let d = cur.u64()? as usize;
                if d == 0 || d > (1usize << 31) {
                    return Err(format!("tensor '{name}': bad dim {d}"));
                }
                dims.push(d);
            }
            let ty = cur.u32()?;
            let offset = cur.u64()?;
            infos.insert(name, TensorInfo { dims, ty, offset });
        }
        let alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .filter(|v| *v > 0 && *v <= 1 << 20)
            .unwrap_or(32);
        let header_end = cur.pos;
        let data_start = (header_end + alignment - 1) / alignment * alignment;
        if data_start > len {
            return Err("GGUF header extends past end of file".into());
        }
        Ok(Self {
            cur,
            infos,
            kv,
            data_start,
        })
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.infos.contains_key(name)
    }

    fn get_f64(&self, key: &str) -> Option<f64> {
        self.kv.get(key).and_then(|v| v.as_f64())
    }

    fn get_f32(&self, key: &str) -> Option<f32> {
        self.get_f64(key).map(|v| v as f32)
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(|v| v.as_str())
    }

    /// Load a tensor, validating its GGUF dimensions, and convert to f32,
    /// using an explicit file handle so parallel workers do not share a cursor.
    fn tensor_f32_file(
        &self,
        file: &mut File,
        name: &str,
        expect_dims: &[usize],
    ) -> Result<Vec<f32>, String> {
        let (dims, ty, offset) = {
            let info = self
                .infos
                .get(name)
                .ok_or_else(|| format!("missing required tensor '{name}'"))?;
            (info.dims.clone(), info.ty, info.offset)
        };
        if dims != expect_dims {
            return Err(format!(
                "tensor '{name}': dims {dims:?} != expected {expect_dims:?}"
            ));
        }
        let n: usize = dims.iter().product();
        let elem = match ty {
            GGML_TYPE_F32 => 4usize,
            GGML_TYPE_F16 | GGML_TYPE_BF16 => 2usize,
            other => {
                return Err(format!(
                    "tensor '{name}': unsupported ggml type {other} (need F32/F16/BF16)"
                ))
            }
        };
        let nbytes = n
            .checked_mul(elem)
            .ok_or_else(|| format!("tensor '{name}': size overflow"))?;
        let start = self
            .data_start
            .checked_add(offset)
            .ok_or_else(|| format!("tensor '{name}': offset overflow"))?;
        if start + nbytes as u64 > self.cur.len {
            return Err(format!("tensor '{name}': data extends past end of file"));
        }
        file.seek(SeekFrom::Start(start))
            .map_err(|e| format!("seek failed for '{name}': {e}"))?;
        // Buffers are allocated uninitialized and fully overwritten by the
        // read/conversion below: the previous vec![0] zeroing cost three
        // extra passes over ~1.9 GB of load traffic. Conversions are exact
        // (F32 identity on LE, BF16 <<16, F16 widening) and the finite check
        // is fused into conversion, so results are unchanged.
        let mut out = uninit_vec::<f32>(n);
        let finite = match ty {
            GGML_TYPE_F32 if cfg!(target_endian = "little") => {
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, nbytes)
                };
                file.read_exact(bytes)
                    .map_err(|e| format!("read failed for '{name}': {e}"))?;
                all_finite_f32(&out)
            }
            GGML_TYPE_BF16 => {
                let mut raw = uninit_vec::<u8>(nbytes);
                file.read_exact(&mut raw)
                    .map_err(|e| format!("read failed for '{name}': {e}"))?;
                bf16_bytes_to_f32(&raw, &mut out)
            }
            GGML_TYPE_F16 if cfg!(target_endian = "little") => {
                let mut raw16 = uninit_vec::<u16>(n);
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(raw16.as_mut_ptr() as *mut u8, nbytes)
                };
                file.read_exact(bytes)
                    .map_err(|e| format!("read failed for '{name}': {e}"))?;
                f16_slice_to_f32(&raw16, &mut out)
            }
            GGML_TYPE_F32 => {
                let mut raw = uninit_vec::<u8>(nbytes);
                file.read_exact(&mut raw)
                    .map_err(|e| format!("read failed for '{name}': {e}"))?;
                let mut bad = false;
                for (i, o) in out.iter_mut().enumerate() {
                    let v = f32::from_le_bytes([
                        raw[4 * i],
                        raw[4 * i + 1],
                        raw[4 * i + 2],
                        raw[4 * i + 3],
                    ]);
                    bad |= !v.is_finite();
                    *o = v;
                }
                !bad
            }
            GGML_TYPE_F16 => {
                let mut raw = uninit_vec::<u8>(nbytes);
                file.read_exact(&mut raw)
                    .map_err(|e| format!("read failed for '{name}': {e}"))?;
                let mut bad = false;
                for (i, o) in out.iter_mut().enumerate() {
                    let u = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                    let v = f16_to_f32(u);
                    bad |= !v.is_finite();
                    *o = v;
                }
                !bad
            }
            _ => unreachable!(),
        };
        if !finite {
            return Err(format!("tensor '{name}' contains non-finite values"));
        }
        Ok(out)
    }

    /// Load a [k, n] (GGUF ne order) tensor directly into panel-packed form.
    /// BF16 tensors are widened during packing (no intermediate f32 Vec or
    /// its extra pass over DRAM); other dtypes fall back to the previous
    /// convert-then-pack path. Packed values, the non-finite rejection, and
    /// error messages are identical to `pack_panels(tensor_f32_file(..))`.
    fn tensor_packed_file(
        &self,
        file: &mut File,
        name: &str,
        expect_dims: &[usize],
    ) -> Result<Vec<f32>, String> {
        debug_assert_eq!(expect_dims.len(), 2, "tensor_packed_file: need [k, n] dims");
        let (k, n) = (expect_dims[0], expect_dims[1]);
        let is_bf16 = matches!(
            self.infos.get(name).map(|i| i.ty),
            Some(GGML_TYPE_BF16)
        );
        if !is_bf16 {
            let raw = self.tensor_f32_file(file, name, expect_dims)?;
            return Ok(pack_panels(&raw, n, k));
        }
        let (dims, offset) = {
            let info = self
                .infos
                .get(name)
                .ok_or_else(|| format!("missing required tensor '{name}'"))?;
            (info.dims.clone(), info.offset)
        };
        if dims != expect_dims {
            return Err(format!(
                "tensor '{name}': dims {dims:?} != expected {expect_dims:?}"
            ));
        }
        let count: usize = dims.iter().product();
        let nbytes = count
            .checked_mul(2)
            .ok_or_else(|| format!("tensor '{name}': size overflow"))?;
        let start = self
            .data_start
            .checked_add(offset)
            .ok_or_else(|| format!("tensor '{name}': offset overflow"))?;
        if start + nbytes as u64 > self.cur.len {
            return Err(format!("tensor '{name}': data extends past end of file"));
        }
        file.seek(SeekFrom::Start(start))
            .map_err(|e| format!("seek failed for '{name}': {e}"))?;
        let mut raw = uninit_vec::<u8>(nbytes);
        file.read_exact(&mut raw)
            .map_err(|e| format!("read failed for '{name}': {e}"))?;
        match pack_bf16_panels(&raw, n, k) {
            Some(packed) => Ok(packed),
            None => Err(format!("tensor '{name}' contains non-finite values")),
        }
    }

    /// Load a tensor, validating its GGUF dimensions, and convert to f32.
    /// `expect_dims` are in GGUF order (ne[0], ne[1], ...).
    #[allow(dead_code)]
    fn tensor_f32(&mut self, name: &str, expect_dims: &[usize]) -> Result<Vec<f32>, String> {
        let file = self.cur.file.try_clone().map_err(|e| format!("clone file: {e}"))?;
        let mut file = file;
        self.tensor_f32_file(&mut file, name, expect_dims)
    }
}

fn read_meta(cur: &mut FileCursor, ty: u32, depth: u32) -> Result<Meta, String> {
    if depth > 4 {
        return Err("metadata array nesting too deep".into());
    }
    Ok(match ty {
        0 => Meta::UInt(cur.u8()? as u64),
        1 => Meta::Int(cur.u8()? as i8 as i64),
        2 => {
            let mut b = [0u8; 2];
            cur.read_exact(&mut b)?;
            Meta::UInt(u16::from_le_bytes(b) as u64)
        }
        3 => {
            let mut b = [0u8; 2];
            cur.read_exact(&mut b)?;
            Meta::Int(i16::from_le_bytes(b) as i64)
        }
        4 => Meta::UInt(cur.u32()? as u64),
        5 => Meta::Int(cur.u32()? as i32 as i64),
        6 => Meta::Float(cur.f32()? as f64),
        7 => Meta::Bool(cur.u8()? != 0),
        8 => Meta::Str(cur.string()?),
        9 => {
            let et = cur.u32()?;
            let n = cur.u64()? as usize;
            if n > 1 << 24 {
                return Err(format!("implausible metadata array length {n}"));
            }
            let mut v = Vec::with_capacity(n.min(4096));
            for _ in 0..n {
                v.push(read_meta(cur, et, depth + 1)?);
            }
            Meta::Arr(v)
        }
        10 => Meta::UInt(cur.u64()?),
        11 => Meta::Int(cur.i64()?),
        12 => Meta::Float(cur.f64()?),
        other => return Err(format!("unknown GGUF metadata type {other}")),
    })
}

fn validate_metadata(g: &Gguf) -> Result<(), String> {
    if let Some(arch) = g.get_str("general.architecture") {
        if arch != "clip" {
            return Err(format!("unexpected architecture '{arch}' (expected 'clip')"));
        }
    }
    if let Some(ty) = g.get_str("general.type") {
        if ty != "mmproj" {
            return Err(format!("unexpected general.type '{ty}' (expected 'mmproj')"));
        }
    }
    let proj_ok = match g.kv.get("clip.vision.projector_type") {
        Some(Meta::Str(s)) => s == "lfm3vl",
        Some(Meta::Arr(items)) => items.iter().any(|m| m.as_str() == Some("lfm3vl")),
        _ => false,
    };
    if !proj_ok {
        return Err("missing or unsupported clip.vision.projector_type (need 'lfm3vl')".into());
    }
    if let Some(Meta::Bool(b)) = g.kv.get("clip.has_vision_encoder") {
        if !*b {
            return Err("mmproj has no vision encoder".into());
        }
    }
    let int_checks: [(&str, u64); 7] = [
        ("clip.vision.embedding_length", HIDDEN as u64),
        ("clip.vision.feed_forward_length", FFN as u64),
        ("clip.vision.block_count", N_LAYERS as u64),
        ("clip.vision.attention.head_count", N_HEADS as u64),
        ("clip.vision.attention.head_count_kv", N_KV_HEADS as u64),
        ("clip.vision.patch_size", PATCH_SIZE as u64),
        ("clip.vision.spatial_merge_size", MERGE as u64),
    ];
    for (key, want) in int_checks {
        match g.get_f64(key) {
            Some(v) if v as u64 == want => {}
            Some(v) => return Err(format!("{key} = {v}, but this encoder requires {want}")),
            None => return Err(format!("missing GGUF metadata key '{key}'")),
        }
    }
    if let Some(v) = g.get_f64("clip.vision.projection_dim") {
        if v as usize != OUT_DIM {
            return Err(format!("clip.vision.projection_dim = {v}, expected {OUT_DIM}"));
        }
    }
    Ok(())
}

/// Uninitialized Vec of length `n` (caller must fully overwrite before
/// reading: used for read-then-convert load buffers and panel packing,
/// where every element is written by construction).
fn uninit_vec<T>(n: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: capacity is n; the caller writes all n elements before any read.
    unsafe {
        v.set_len(n);
    }
    v
}

/// True iff every f32 is finite. AVX2 exponent check is exact (NaN has
/// exponent 0xff, same predicate as `is_finite` negation).
fn all_finite_f32(v: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { all_finite_f32_avx2(v.as_ptr(), v.len()) };
    }
    v.iter().all(|x| x.is_finite())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_finite_f32_avx2(p: *const f32, n: usize) -> bool {
    let ff = _mm256_set1_epi32(0xff);
    let mut bad = 0i32;
    let mut i = 0usize;
    while i + 8 <= n {
        let bits = _mm256_castps_si256(_mm256_loadu_ps(p.add(i)));
        let exp = _mm256_and_si256(_mm256_srli_epi32(bits, 23), ff);
        bad |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(exp, ff)));
        i += 8;
    }
    while i < n {
        if (*p.add(i)).to_bits() >> 23 & 0xff == 0xff {
            return false;
        }
        i += 1;
    }
    bad == 0
}

/// BF16 bytes -> f32 with fused finite check (dispatches to the AVX2 kernel
/// where available; exact `<<16` widening either way).
fn bf16_bytes_to_f32(raw: &[u8], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { bf16_to_f32_avx2(raw, out) };
    }
    let mut bad = false;
    for (i, o) in out.iter_mut().enumerate() {
        let u = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let v = f32::from_bits((u as u32) << 16);
        bad |= !v.is_finite();
        *o = v;
    }
    !bad
}

/// F16 -> f32 with fused finite check. F16C widening is exact IEEE
/// (identical to `f16_to_f32` for every bit pattern; see unit test).
fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && std::is_x86_feature_detected!("f16c") {
        return unsafe { f16_to_f32_avx2(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
    }
    let mut bad = false;
    for (i, o) in dst.iter_mut().enumerate() {
        let u = src[i];
        bad |= (u >> 10) & 0x1f == 0x1f;
        *o = f16_to_f32(u);
    }
    !bad
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_to_f32_avx2(src: *const u16, dst: *mut f32, n: usize) -> bool {
    let expmask = _mm256_set1_epi32(0x7f80_0000);
    let mut bad = 0i32;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), v);
        let bits = _mm256_castps_si256(v);
        let e = _mm256_and_si256(bits, expmask);
        bad |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e, expmask)));
        i += 8;
    }
    while i < n {
        let u = *src.add(i);
        if (u >> 10) & 0x1f == 0x1f {
            bad = 1;
        }
        *dst.add(i) = f16_to_f32(u);
        i += 1;
    }
    bad == 0
}

/// IEEE 754 binary16 -> f32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_to_f32_avx2(raw: &[u8], out: &mut [f32]) -> bool {
    let n = out.len();
    let src = raw.as_ptr() as *const u16;
    let dst = out.as_mut_ptr();
    let expmask = _mm256_set1_epi32(0x7f80);
    let mut finite = true;
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.add(i) as *const __m128i);
        let u = _mm256_cvtepu16_epi32(h);
        _mm256_storeu_ps(dst.add(i), _mm256_castsi256_ps(_mm256_slli_epi32(u, 16)));
        let e = _mm256_and_si256(u, expmask);
        let bad = _mm256_cmpeq_epi32(e, expmask);
        if _mm256_movemask_epi8(bad) != 0 {
            finite = false;
        }
        i += 8;
    }
    while i < n {
        let u = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let v = f32::from_bits((u as u32) << 16);
        if !v.is_finite() {
            finite = false;
        }
        *dst.add(i) = v;
        i += 1;
    }
    finite
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = mant;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    fn proc_mem_mb() -> (f64, f64) {
        // (VmRSS, VmHWM) in MiB
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let get = |key: &str| -> f64 {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
                .map(|kb| kb / 1024.0)
                .unwrap_or(0.0)
        };
        (get("VmRSS:"), get("VmHWM:"))
    }

    fn proc_cpu_secs() -> f64 {
        let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        if let Some(pos) = s.rfind(')') {
            let f: Vec<&str> = s[pos + 2..].split_whitespace().collect();
            if f.len() > 12 {
                let u: f64 = f[11].parse().unwrap_or(0.0);
                let k: f64 = f[12].parse().unwrap_or(0.0);
                return (u + k) / 100.0; // USER_HZ = 100
            }
        }
        0.0
    }

    fn mmproj_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("VISION_MMPROJ") {
            let p = PathBuf::from(p);
            return if p.exists() { Some(p) } else { None };
        }
        let home = std::env::var("HOME").ok()?;
        let p = PathBuf::from(home).join("brr-models/mmproj-LFM3-VL-2B-BF16.gguf");
        if p.exists() {
            Some(p)
        } else {
            None
        }
    }

    fn golden_dir() -> Option<PathBuf> {
        let d = PathBuf::from(std::env::var("VISION_GOLDEN").ok()?);
        if d.is_dir() {
            Some(d)
        } else {
            None
        }
    }

    fn read_f32_file(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert!(bytes.len() % 4 == 0, "{}: size not multiple of 4", path.display());
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// (max_abs, rel_l2, max_abs / max_ref)
    fn diff_stats(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
        assert_eq!(got.len(), want.len(), "length mismatch {} vs {}", got.len(), want.len());
        let mut max_abs = 0f64;
        let mut diff_sq = 0f64;
        let mut ref_sq = 0f64;
        let mut ref_max = 0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let g = g as f64;
            let w = w as f64;
            let d = (g - w).abs();
            max_abs = max_abs.max(d);
            diff_sq += d * d;
            ref_sq += w * w;
            ref_max = ref_max.max(w.abs());
        }
        (max_abs, (diff_sq / ref_sq.max(1e-300)).sqrt(), max_abs / ref_max.max(1e-300))
    }

    /// Reorder raster-order rows [gh*gw, d] into merge-block order [gh*gw, d].
    fn raster_to_merge_rows(h: &[f32], gh: usize, gw: usize, d: usize) -> Vec<f32> {
        let nb_h = gh / MERGE;
        let nb_w = gw / MERGE;
        let mut out = vec![0f32; gh * gw * d];
        for bh in 0..nb_h {
            for bw in 0..nb_w {
                let bi = bh * nb_w + bw;
                for q in 0..MERGE2 {
                    let r = bh * MERGE + q / MERGE;
                    let c = bw * MERGE + q % MERGE;
                    let src = (r * gw + c) * d;
                    let dst = (bi * MERGE2 + q) * d;
                    out[dst..dst + d].copy_from_slice(&h[src..src + d]);
                }
            }
        }
        out
    }

    /// Merge-block patches -> raster patches (test helper).
    fn merge_to_raster_patches(patches: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let nbw = gw / MERGE;
        let mut out = vec![0f32; gh * gw * PATCH_DIM];
        for row in 0..gh {
            for col in 0..gw {
                let dst = row * gw + col;
                let block = (row / MERGE) * nbw + (col / MERGE);
                let src = block * MERGE2 + (row % MERGE) * MERGE + (col % MERGE);
                out[dst * PATCH_DIM..(dst + 1) * PATCH_DIM]
                    .copy_from_slice(&patches[src * PATCH_DIM..(src + 1) * PATCH_DIM]);
            }
        }
        out
    }

    #[test]
    fn erf_gelu_accuracy() {
        let erf_ref = [
            (-2.5f64, -0.999593047982555f64),
            (-1.0, -0.8427007929497149),
            (-0.5, -0.5204998778130465),
            (0.0, 0.0),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.5, 0.999593047982555),
        ];
        for (x, want) in erf_ref {
            let got = erf_f64(x);
            assert!((got - want).abs() < 1e-13, "erf({x}) = {got}, want {want}");
        }
        // Continuity around the series / continued-fraction switch and odd symmetry.
        for x in [1.9999f64, 2.0, 2.0001, 3.5, -3.5, 5.9, 6.1, 50.0, -50.0] {
            let a = erf_f64(x);
            let b = erf_f64(x + 1e-7);
            assert!((a - b).abs() < 1e-6, "erf discontinuity at {x}: {a} vs {b}");
            assert!((erf_f64(-x) + a).abs() < 1e-14, "erf not odd at {x}");
        }
        // torch.nn.functional.gelu(float32) reference values.
        let gelu_ref: [(f32, f32); 14] = [
            (-6.0, 0.0),
            (-3.0, -0.004049867391586304),
            (-1.5, -0.10021086037158966),
            (-0.5, -0.1542687863111496),
            (-0.1, -0.04601721093058586),
            (0.0, 0.0),
            (0.1, 0.05398279055953026),
            (0.5, 0.3457311987876892),
            (1.0, 0.8413447141647339),
            (1.5, 1.3997890949249268),
            (2.0, 1.9544999599456787),
            (2.5, 2.48447585105896),
            (3.0, 2.995950222015381),
            (5.0, 4.999998569488525),
        ];
        for (x, want) in gelu_ref {
            let got = gelu(x);
            assert!(
                (got - want).abs() <= 2e-6 * want.abs().max(1.0),
                "gelu({x}) = {got}, want {want}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gelu_avx2_exact() {
        if !has_avx2_fma() {
            return;
        }
        let mut vals: Vec<f32> = Vec::new();
        // dense sweep through both series and continued-fraction ranges,
        // plus branch boundaries and subnormal/tiny values.
        let mut x = -10.0f32;
        while x <= 10.0 {
            vals.push(x);
            x += 0.0013;
        }
        for v in [-100.0f32, -6.0, -5.999, -2.0001, -2.0, -1.9999, -1.0, -1e-30, -0.0, 0.0, 1e-30, 0.5, 1.9999, 2.0, 2.0001, 5.999, 6.0, 6.001, 100.0] {
            vals.push(v);
        }
        // pseudo-random values across typical projector activations.
        let mut s = 0x9e3779b9u32;
        for _ in 0..20000 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            vals.push(((s >> 8) as f32 / (1u32 << 23) as f32) * 80.0 - 40.0);
        }
        let b: Vec<f32> = vals.iter().map(|v| v * 0.1).collect();
        let mut got = vals.clone();
        unsafe {
            gelu_bias_row_avx2(got.as_mut_ptr(), b.as_ptr(), got.len());
        }
        for i in 0..vals.len() {
            let want = gelu(vals[i] + b[i]);
            assert_eq!(got[i].to_bits(), want.to_bits(), "gelu mismatch at idx {i} x={} bias={}: got {} want {}", vals[i], b[i], got[i], want);
        }
    }

    #[test]
    fn f16_conversion() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x3555), 0.33325195);
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7c00) > 0.0);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn f16_slice_matches_scalar_all_patterns() {
        // Every u16 bit pattern: F16C/scalar slice conversion must produce
        // bit-identical f32 values and finite flags vs `f16_to_f32`.
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let mut dst = vec![0f32; src.len()];
        let finite = f16_slice_to_f32(&src, &mut dst);
        assert!(!finite); // patterns with exp==0x1f exist
        for (i, &u) in src.iter().enumerate() {
            let want = f16_to_f32(u);
            if (u >> 10) & 0x1f == 0x1f {
                // inf/NaN patterns are rejected by the finite check and never
                // reach compute; F16C may quiet signaling NaNs, so only the
                // category (inf vs NaN, sign) must agree here.
                assert!(!dst[i].is_finite(), "pattern {u:#06x}");
                assert_eq!(dst[i].is_nan(), want.is_nan(), "pattern {u:#06x}");
                assert_eq!(dst[i].is_sign_positive(), want.is_sign_positive(), "pattern {u:#06x}");
            } else {
                assert_eq!(dst[i].to_bits(), want.to_bits(), "pattern {u:#06x}");
            }
        }
        // Finite-only subset reports finite=true.
        let src2: Vec<u16> = (0..=u16::MAX).filter(|&u| (u >> 10) & 0x1f != 0x1f).collect();
        let mut dst2 = vec![0f32; src2.len()];
        assert!(f16_slice_to_f32(&src2, &mut dst2));
    }

    #[test]
    fn qk_norm_rope_avx_matches_scalar_reference() {
        // Reference reimplementation of the scalar loop; qk_norm_rope (AVX2
        // when available) must match bit-for-bit.
        let (n, n_heads) = (6usize, 4usize);
        let stride = n_heads * HEAD_DIM;
        let mut state = 0x2545F491u32;
        let mut rnd = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1u32 << 23) as f32) * 4.0 - 2.0
        };
        let orig: Vec<f32> = (0..n * stride).map(|_| rnd()).collect();
        let norm_w: Vec<f32> = (0..HEAD_DIM).map(|_| rnd() * 0.5 + 1.0).collect();
        let mk = |f: &mut dyn FnMut() -> f32| {
            let t: Vec<f32> = (0..n * ROPE_FREQS).map(|_| f()).collect();
            t
        };
        let (mut ch_v, mut sh_v, mut cw_v, mut sw_v) = (mk(&mut rnd), mk(&mut rnd), mk(&mut rnd), mk(&mut rnd));
        for v in [&mut ch_v, &mut sh_v, &mut cw_v, &mut sw_v] {
            for x in v.iter_mut() {
                *x = *x * 0.25; // keep trig tables in a sane range
            }
        }
        let (eps) = 1e-5f32;
        let mut want = orig.clone();
        for p in 0..n {
            let (ch, sh) = (&ch_v[p * ROPE_FREQS..(p + 1) * ROPE_FREQS], &sh_v[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]);
            let (cw, sw) = (&cw_v[p * ROPE_FREQS..(p + 1) * ROPE_FREQS], &sw_v[p * ROPE_FREQS..(p + 1) * ROPE_FREQS]);
            for h in 0..n_heads {
                let x = &mut want[p * stride + h * HEAD_DIM..p * stride + (h + 1) * HEAD_DIM];
                let mut sumsq = 0f32;
                for d in 0..HEAD_DIM {
                    sumsq += x[d] * x[d];
                }
                let inv = 1.0f32 / (sumsq / HEAD_DIM as f32 + eps).sqrt();
                for k in 0..ROPE_FREQS {
                    let a = x[k] * inv * norm_w[k];
                    let b = x[k + HEAD_DIM / 2] * inv * norm_w[k + HEAD_DIM / 2];
                    x[k] = a * ch[k] - b * sh[k];
                    x[k + HEAD_DIM / 2] = b * ch[k] + a * sh[k];
                    let a = x[ROPE_FREQS + k] * inv * norm_w[ROPE_FREQS + k];
                    let b = x[ROPE_FREQS + HEAD_DIM / 2 + k] * inv * norm_w[ROPE_FREQS + HEAD_DIM / 2 + k];
                    x[ROPE_FREQS + k] = a * cw[k] - b * sw[k];
                    x[ROPE_FREQS + HEAD_DIM / 2 + k] = b * cw[k] + a * sw[k];
                }
            }
        }
        let rope = RopeTables { cos_h: &ch_v, sin_h: &sh_v, cos_w: &cw_v, sin_w: &sw_v };
        let mut got = orig.clone();
        qk_norm_rope(&mut got, n, n_heads, &norm_w, &rope, eps, 3);
        assert_eq!(got, want, "qk_norm_rope differs from scalar reference");
    }

    #[test]
    fn load_and_threads() {
        let Some(path) = mmproj_path() else {
            eprintln!("skipping load_and_threads: mmproj not found");
            return;
        };
        let t0 = Instant::now();
        let mut enc = VisionEncoder::load(&path).expect("load mmproj");
        eprintln!("loaded mmproj in {:.2}s, threads={}", t0.elapsed().as_secs_f64(), enc.num_threads());
        assert!(enc.num_threads() >= 1 && enc.num_threads() <= 8);
        enc.set_threads(3);
        assert_eq!(enc.num_threads(), 3);
        enc.set_threads(0);
        assert_eq!(enc.num_threads(), 1);
        assert_eq!(enc.layers.len(), N_LAYERS);
        let mut n_conv = 0;
        let mut n_attn = 0;
        for l in &enc.layers {
            match l.op {
                Op::Conv(_) => n_conv += 1,
                Op::Attn(_) => n_attn += 1,
            }
        }
        assert_eq!((n_conv, n_attn), (8, 6));
        // Layer types follow the reference: conv,conv,attn,conv,attn,...
        let expect_conv = [true, true, false, true, false, true, false, true, false, true, false, true, false, true];
        for (i, l) in enc.layers.iter().enumerate() {
            assert_eq!(matches!(l.op, Op::Conv(_)), expect_conv[i], "layer {i} type");
        }
        // Invalid inputs must error, not panic.
        let bad = VisionImage { grid_h: 3, grid_w: 2, patches: vec![0.0; 6 * PATCH_DIM] };
        assert!(enc.encode(&bad).is_err());
        let bad2 = VisionImage { grid_h: 2, grid_w: 2, patches: vec![0.0; 3 * PATCH_DIM] };
        assert!(enc.encode(&bad2).is_err());
        assert!(enc.encode_raster(&[], 0, 2).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp256_and_silu_accuracy() {
        use std::arch::x86_64::*;
        if !has_avx2_fma() {
            return;
        }
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x <= 20.0 {
            let want = x.exp();
            let mut got = [0f32; 8];
            unsafe {
                _mm256_storeu_ps(got.as_mut_ptr(), exp256_ps(_mm256_set1_ps(x)));
            }
            for g in got {
                if want > 1e-35 {
                    let rel = ((g - want).abs() as f64) / want as f64;
                    worst = worst.max(rel);
                    assert!(rel < 3e-6, "exp({x}): got {g}, want {want}, rel {rel}");
                }
            }
            x += 0.0137;
        }
        assert!(worst < 2e-6, "exp256 worst rel error {worst}");

        // SiLU * up vectorized vs scalar, including extreme magnitudes.
        let gs: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.1).chain([-100.0, 100.0, 0.0]).collect();
        let us: Vec<f32> = gs.iter().map(|g| 0.5 + 0.01 * g).collect();
        let mut out = vec![0f32; gs.len()];
        unsafe {
            silu_mul_row_avx2(gs.as_ptr(), us.as_ptr(), out.as_mut_ptr(), gs.len());
        }
        for i in 0..gs.len() {
            let want = gs[i] / (1.0 + (-gs[i]).exp()) * us[i];
            let got = out[i];
            let tol = 5e-6 * want.abs().max(us[i].abs().max(1e-6));
            assert!((got - want).abs() <= tol, "silu_mul({}, {}): got {got}, want {want}", gs[i], us[i]);
        }
    }

    #[test]
    fn invalid_files_error_cleanly() {
        let dir = std::env::temp_dir();
        let bad = dir.join(format!("brr_vision_bad_{}.gguf", std::process::id()));
        std::fs::write(&bad, b"not a gguf file at all").unwrap();
        assert!(VisionEncoder::load(&bad).is_err());
        // Truncated magic only.
        std::fs::write(&bad, b"GGUF").unwrap();
        assert!(VisionEncoder::load(&bad).is_err());
        let _ = std::fs::remove_file(&bad);
        assert!(VisionEncoder::load(Path::new("/nonexistent/nope.gguf")).is_err());
    }

    fn golden_case(tag: &str, gh: usize, gw: usize) {
        let Some(path) = mmproj_path() else {
            eprintln!("skipping golden {tag}: mmproj not found");
            return;
        };
        let Some(dir) = golden_dir() else {
            eprintln!("skipping golden {tag}: VISION_GOLDEN not set");
            return;
        };
        let enc = VisionEncoder::load(&path).expect("load mmproj");
        let pv = read_f32_file(&dir.join(format!("{tag}_pv.bin")));
        let n = gh * gw;
        assert_eq!(pv.len(), n * PATCH_DIM);

        let img = VisionImage { grid_h: gh, grid_w: gw, patches: pv.clone() };
        let emb = enc.encode(&img).expect("encode");

        // Re-run through the hooked path to compare every layer against HF.
        let x0 = merge_to_raster_patches(&pv, gh, gw);
        let mut layer_stats = Vec::new();
        let emb2 = enc.forward_from_raster_pixels(&x0, gh, gw, |li, h| {
            if li == usize::MAX {
                let want = read_f32_file(&dir.join(format!("{tag}_embnorm.bin")));
                let got = raster_to_merge_rows(h, gh, gw, HIDDEN);
                let st = diff_stats(&got, &want);
                layer_stats.push(("embnorm".to_string(), st));
                assert!(st.0 < 1e-5, "{tag} embnorm max_abs {} too large", st.0);
            } else {
                let want = read_f32_file(&dir.join(format!("{tag}_layer{li}.bin")));
                let got = raster_to_merge_rows(h, gh, gw, HIDDEN);
                let st = diff_stats(&got, &want);
                if li == N_LAYERS - 1 {
                    let want_hs = read_f32_file(&dir.join(format!("{tag}_hs.bin")));
                    let st_hs = diff_stats(&got, &want_hs);
                    eprintln!(
                        "{tag}: final hidden vs hs.bin: max_abs {:.3e} rel {:.3e}",
                        st_hs.0, st_hs.1
                    );
                    assert!(
                        st_hs.0 < 2e-3 && st_hs.1 < 5e-5,
                        "{tag} final hidden mismatch: max_abs {:.3e} rel {:.3e}",
                        st_hs.0,
                        st_hs.1
                    );
                }
                assert!(
                    st.0 < 2e-3 && st.1 < 5e-5,
                    "{tag} layer{li} mismatch: max_abs {:.3e} rel {:.3e}",
                    st.0,
                    st.1
                );
                layer_stats.push((format!("layer{li}"), st));
            }
        });
        assert_eq!(emb, emb2, "hooked path changed output");

        let want_emb = read_f32_file(&dir.join(format!("{tag}_emb.bin")));
        let st = diff_stats(&emb, &want_emb);
        eprintln!("{tag}: final embeddings: max_abs {:.3e} rel {:.3e} max_rel {:.3e}", st.0, st.1, st.2);
        for (name, (ma, rel, mr)) in &layer_stats {
            eprintln!("  {name:8}: max_abs {ma:.3e} rel {rel:.3e} max_rel {mr:.3e}");
        }
        assert!(st.0 < 2e-4, "{tag} embedding max_abs {:.3e} too large", st.0);
        assert!(st.1 < 3e-5, "{tag} embedding rel_l2 {:.3e} too large", st.1);
        assert!(emb.iter().all(|v| v.is_finite()));

        // encode_raster with raster-ordered patches must give the same result.
        let raster = merge_to_raster_patches(&pv, gh, gw);
        let emb_r = enc.encode_raster(&raster, gh, gw).expect("encode_raster");
        assert_eq!(emb, emb_r, "{tag}: encode vs encode_raster differ");

        // Determinism across thread counts (bitwise: each output element has a
        // fixed reduction order independent of thread scheduling).
        let mut enc1 = VisionEncoder::load(&path).expect("load");
        enc1.set_threads(1);
        let emb1 = enc1.encode(&img).expect("encode 1 thread");
        let d = diff_stats(&emb1, &emb);
        eprintln!("{tag}: 1-thread vs default-thread diff: max_abs {:.3e}", d.0);
        assert_eq!(emb1, emb, "{tag}: result depends on thread count");
    }

    #[test]
    fn golden_g2x2() {
        golden_case("g2x2", 2, 2);
    }

    #[test]
    fn golden_g4x6() {
        golden_case("g4x6", 4, 6);
    }

    #[test]
    fn golden_g4x4() {
        golden_case("g4x4", 4, 4);
    }

    #[test]
    fn golden_g6x10() {
        golden_case("g6x10", 6, 10);
    }

    #[test]
    fn golden_g8x8() {
        golden_case("g8x8", 8, 8);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pack_panels_and_bf16_avx2_match_scalar() {
        if !has_avx2_fma() {
            return;
        }
        let mut s = 0x12345678u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        for &(n, k) in &[(16usize, 16usize), (32, 64), (48, 1024), (32, 1536), (64, 2560)] {
            let raw: Vec<f32> = (0..n * k).map(|i| next() as f32 * 1e-7 + i as f32).collect();
            let got = pack_panels(&raw, n, k);
            let mut want = vec![0f32; n * k];
            for p in 0..n / 16 {
                for j in 0..16 {
                    for kk in 0..k {
                        want[p * k * 16 + kk * 16 + j] = raw[(p * 16 + j) * k + kk];
                    }
                }
            }
            if got != want {
                for i in 0..got.len() {
                    if got[i] != want[i] {
                        panic!("pack_panels mismatch {n}x{k} at {i}: got {} want {}", got[i], want[i]);
                    }
                }
            }
        }
        // BF16 conversion: compare SIMD vs scalar bits and finite detection.
        let vals: Vec<u16> = (0..4096u32).map(|i| (i as u16).wrapping_mul(40503) ^ 0x3c00).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0f32; vals.len()];
        let finite = unsafe { bf16_to_f32_avx2(&raw, &mut out) };
        let want_finite = vals.iter().all(|&u| f32::from_bits((u as u32) << 16).is_finite());
        assert_eq!(finite, want_finite, "bf16 finite flag");
        for (i, &u) in vals.iter().enumerate() {
            let want = f32::from_bits((u as u32) << 16).to_bits();
            if out[i].to_bits() != want {
                panic!("bf16 mismatch at {i}: u={u:#06x} got {:#010x} want {want:#010x}", out[i].to_bits());
            }
        }
        // All finite values must report finite.
        let finite_vals: Vec<u16> = vals.iter().map(|&u| u & 0x7bff).collect();
        let raw2: Vec<u8> = finite_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out2 = vec![0f32; finite_vals.len()];
        assert!(unsafe { bf16_to_f32_avx2(&raw2, &mut out2) });
    }

    #[test]
    fn add_rmsnorm_matches_separate() {
        if !has_avx2_fma() {
            return;
        }
        let d = 1024usize;
        let rows = 8usize;
        let mut s = 0xdeadbeefu32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0
        };
        let a: Vec<f32> = (0..rows * d).map(|_| next()).collect();
        let b: Vec<f32> = (0..rows * d).map(|_| next()).collect();
        let w: Vec<f32> = (0..d).map(|_| 0.5 + next()).collect();
        for &threads in &[1usize, 4] {
            let mut a1 = a.clone();
            add_inplace(&mut a1, &b, threads);
            let mut o1 = vec![0f32; rows * d];
            rmsnorm_into(&a1, &w, 1e-5, &mut o1, threads);
            let mut a2 = a.clone();
            let mut o2 = vec![0f32; rows * d];
            add_rmsnorm_into(&mut a2, &b, &w, 1e-5, &mut o2, threads);
            assert_eq!(a1, a2, "hidden differs after fused add");
            assert_eq!(o1, o2, "fused add+rmsnorm differs from separate");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gate_up_silu_fused_matches_separate() {
        if !has_avx2_fma() {
            return;
        }
        let ffn = 64usize;
        let k = 512usize;
        let m = 7usize;
        let mut s = 0xfeedbeefu32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let gate: Vec<f32> = (0..ffn * k).map(|_| next() * 0.2).collect();
        let up: Vec<f32> = (0..ffn * k).map(|_| next() * 0.2).collect();
        let gate_p = pack_panels(&gate, ffn, k);
        let up_p = pack_panels(&up, ffn, k);
        let inter_p = pack_gate_up_interleaved(&gate, &up, ffn, k);
        // Reference: old separate gate and up GEMMs + silu_mul_row_avx2.
        let mut gbuf = vec![0f32; m * ffn];
        let mut ubuf = vec![0f32; m * ffn];
        gemm(&x, m, k, &gate_p, ffn, &mut gbuf, 1, None);
        gemm(&x, m, k, &up_p, ffn, &mut ubuf, 1, None);
        let mut want = vec![0f32; m * ffn];
        unsafe {
            for t in 0..m {
                silu_mul_row_avx2(gbuf.as_ptr().add(t * ffn), ubuf.as_ptr().add(t * ffn), want.as_mut_ptr().add(t * ffn), ffn);
            }
        }
        let mut gu = vec![0f32; m * 2 * ffn];
        let mut got = vec![0f32; m * ffn];
        gemm_gate_up_silu_avx2(&x, m, k, &inter_p, ffn, &mut gu, &mut got, 4);
        for i in 0..want.len() {
            if got[i].to_bits() != want[i].to_bits() {
                panic!("fused gate_up silu mismatch at {i}: got {} want {}", got[i], want[i]);
            }
        }
        // Fallback path (interleaved columns -> pair_silu_gate_up).
        let mut gu2 = vec![0f32; m * 2 * ffn];
        let mut got2 = vec![0f32; m * ffn];
        gemm(&x, m, k, &inter_p, 2 * ffn, &mut gu2, 1, None);
        pair_silu_gate_up(&gu2, &mut got2, m, ffn, 1);
        assert_eq!(want, got2, "fallback pair_silu differs");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn proj_mm2_bias_fused_matches_separate() {
        if !has_avx2_fma() {
            return;
        }
        let mut s = 0xabcdef01u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0
        };
        // Shapes cover: single row, 5-row kernel multiples and tails,
        // k spanning several GEMM_KC blocks (partial add path), k not a
        // multiple of KC, and the projector's k=4096.
        for &(m, k, n) in &[(1usize, 16usize, 16usize), (4, 256, 32), (5, 300, 128), (7, 512, 64), (11, 1024, 256), (3, 4096, 32)] {
            let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| next() * 0.05).collect();
            let wp = pack_panels(&w, n, k);
            let bias: Vec<f32> = (0..n).map(|_| next() * 0.5).collect();
            let mut want = vec![0f32; m * n];
            gemm(&x, m, k, &wp, n, &mut want, 1, None);
            for i in 0..m {
                for j in 0..n {
                    want[i * n + j] += bias[j];
                }
            }
            let mut got = vec![0f32; m * n];
            gemm_bias_cpu(&x, m, k, &wp, n, &mut got, &bias, 4);
            for i in 0..want.len() {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "fused bias mismatch m={m} k={k} n={n} at {i}: got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn pack_bf16_panels_matches_scalar() {
        let mut s = 0x13579bdfu32;
        let mut rnd = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        // Finite BF16 patterns (exponent < 0xff) across signs/mantissas.
        let mk = |rnd: &mut dyn FnMut() -> u32, count: usize| -> Vec<u16> {
            (0..count)
                .map(|i| {
                    let v = rnd();
                    let sign = (v >> 31) & 1;
                    let exp = 60 + (v >> 16) % 150; // 60..=209, always finite
                    let mant = v & 0x7f;
                    let _ = i;
                    ((sign << 15) | (exp << 7) | mant) as u16
                })
                .collect()
        };
        for &(n, k) in &[(16usize, 8usize), (32, 16), (48, 64), (64, 512), (32, 20), (16, 1024)] {
            let vals = mk(&mut rnd, n * k);
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let got = pack_bf16_panels(&raw, n, k).expect("finite bf16 pack");
            assert_eq!(got.len(), n * k);
            for p in 0..n / PANEL {
                for j in 0..PANEL {
                    for kk in 0..k {
                        let want = f32::from_bits((vals[(p * PANEL + j) * k + kk] as u32) << 16);
                        let got_v = got[p * k * PANEL + kk * PANEL + j];
                        assert_eq!(
                            got_v.to_bits(),
                            want.to_bits(),
                            "bf16 pack mismatch n={n} k={k} p={p} j={j} kk={kk}"
                        );
                    }
                }
            }
        }
        // Non-finite BF16 patterns (inf / NaN) must be rejected.
        for bad in [0x7f80u16, 0x7fc0, 0xff80, 0xffff] {
            let mut vals = vec![0x3f80u16; 16 * 8];
            vals[37] = bad;
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert!(pack_bf16_panels(&raw, 16, 8).is_none(), "bad pattern {bad:#x} not rejected");
        }
    }

    #[test]
    fn attn_v2t_bit_exact_vs_v2() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx2_fma() {
                return;
            }
            // Deterministic pseudo-random inputs; non-production strides and
            // offsets (q_stride 96, kv_stride 64 = HEAD_DIM packed, out_off 8,
            // out_stride 128) plus n values that are multiples of 4 but not
            // all multiples of 8, to pin down tile-boundary handling.
            let mut s = 0x2545F491u32;
            let mut rnd = move || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            };
            for &n in &[4usize, 8, 12, 20, 36, 64] {
                let (q_stride, kv_stride, out_off, out_stride) = (96usize, HEAD_DIM, 8usize, 128usize);
                let q: Vec<f32> = (0..n * q_stride).map(|_| rnd()).collect();
                let k: Vec<f32> = (0..n * kv_stride).map(|_| rnd()).collect();
                let v: Vec<f32> = (0..n * kv_stride).map(|_| rnd()).collect();
                let scale = 0.125f32;
                let run = |mode: u8| -> Vec<f32> {
                    let mut out = vec![f32::NAN; n * out_stride];
                    let mut scores = vec![0f32; 8 * n];
                    unsafe {
                        if mode == 0 {
                            attn_head_v2_avx2(q.as_ptr(), k.as_ptr(), v.as_ptr(), n, q_stride, kv_stride, out_off, out.as_mut_ptr(), out_stride, scale, scores.as_mut_ptr());
                        } else {
                            attn_head_v2t_avx2(q.as_ptr(), k.as_ptr(), v.as_ptr(), n, q_stride, kv_stride, out_off, out.as_mut_ptr(), out_stride, scale, scores.as_mut_ptr());
                        }
                    }
                    out
                };
                let want = run(0);
                let got = run(1);
                for i in 0..got.len() {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "n={n} v2t mismatch at {i}: got {} want {}", got[i], want[i]);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gemm_bit_exact_vs_scalar_fma() {
        if !has_avx2_fma() {
            return;
        }
        let mut s = 0xabcdefu32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        // Shapes cover: 5-row groups + 1-row tails, multiple column tiles,
        // and multi-chunk k (k=300 > KC=256, odd k=257/130 tails)
        // exercising the accumulate path.
        for &(m, k, n) in &[(1usize, 300usize, 48usize), (3, 130, 16), (4, 300, 512), (5, 257, 64), (7, 512, 128), (9, 130, 1024), (100, 300, 512)] {
            let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let wp = pack_panels(&w, n, k);
            // Reference: sequential mul_add over k (same order as kernels).
            let mut want = vec![0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0f32;
                    for kk in 0..k {
                        acc = x[r * k + kk].mul_add(w[c * k + kk], acc);
                    }
                    want[r * n + c] = acc;
                }
            }
            for &threads in &[1usize, 4] {
                let mut got = vec![0f32; m * n];
                gemm(&x, m, k, &wp, n, &mut got, threads, None);
                for i in 0..want.len() {
                    assert!(got[i].to_bits() == want[i].to_bits(), "m={m} k={k} n={n} threads={threads} i={i}: got {} want {}", got[i], want[i]);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_breakdown() {
        let Some(path) = mmproj_path() else { return; };
        let mut enc = VisionEncoder::load(&path).expect("load");
        if let Ok(t) = std::env::var("VISION_THREADS") {
            if let Ok(t) = t.parse::<usize>() { enc.set_threads(t); }
        }
        let gh = std::env::var("VISION_GH").ok().and_then(|v| v.parse().ok()).unwrap_or(32usize);
        let gw = gh;
        let n = gh * gw;
        let mut s = 0x12345678u32;
        let mut pv = Vec::with_capacity(n * PATCH_DIM);
        for _ in 0..n * PATCH_DIM {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            pv.push((s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0);
        }
        // raster x0
        let x0 = pv;
        let mut last = Instant::now();
        let mut last_cpu = proc_cpu_secs();
        let mut layer_times: Vec<(f64, f64)> = Vec::new();
        let mut embed_time = (0.0, 0.0);
        let emb = enc.forward_from_raster_pixels(&x0, gh, gw, |li, _h| {
            let now = Instant::now();
            let cpu = proc_cpu_secs();
            let dt = (now.duration_since(last).as_secs_f64(), cpu - last_cpu);
            if li == usize::MAX { embed_time = dt; } else { layer_times.push(dt); }
            last = now;
            last_cpu = cpu;
        });
        let proj_time = (last.elapsed().as_secs_f64(), proc_cpu_secs() - last_cpu);
        eprintln!("grid {gh}x{gw} threads {}: embed wall {:.3}s cpu {:.2}s", enc.num_threads(), embed_time.0, embed_time.1);
        for (i, t) in layer_times.iter().enumerate() {
            let kind = if matches!(enc.layers[i].op, Op::Conv(_)) { "conv" } else { "attn" };
            eprintln!("  layer {i:2} ({kind}): wall {:.3}s cpu {:.2}s", t.0, t.1);
        }
        eprintln!("  projector: wall {:.3}s cpu {:.2}s", proj_time.0, proj_time.1);
        let wsum: f64 = layer_times.iter().map(|t| t.0).sum();
        let csum: f64 = layer_times.iter().map(|t| t.1).sum();
        eprintln!("  layer sum: wall {:.3}s cpu {:.2}s, total wall {:.3}s cpu {:.2}s, out {}", wsum, csum, embed_time.0 + wsum + proj_time.0, embed_time.1 + csum + proj_time.1, emb.len());
    }

    #[test]
    #[ignore]
    fn bench_gemm() {
        // Direct GEMM microbench over the shapes the tower actually runs.
        let threads: usize = std::env::var("VISION_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let shapes: &[(usize, usize, usize)] = &[
            (1024, 1024, 5120), (1024, 2560, 1024), (1024, 1024, 3072),
            (1024, 1024, 1024), (1024, 1024, 512), (1024, 1536, 1024),
            (256, 4096, 4096), (256, 4096, 2048),
        ];
        let mut s = 0x9e3779b9u32;
        let mut rnd = move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5 };
        for &(m, k, n) in shapes {
            let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
            let wp = pack_panels(&w, n, k);
            let mut y = vec![0f32; m * n];
            gemm(&x, m, k, &wp, n, &mut y, threads, None);
            let reps = (2_000_000_000usize / (m * k * n).max(1)).max(1);
            let t = Instant::now();
            for _ in 0..reps { gemm(&x, m, k, &wp, n, &mut y, threads, None); }
            let dt = t.elapsed().as_secs_f64();
            let gflops = 2.0 * (m * k * n) as f64 * reps as f64 / dt / 1e9;
            eprintln!("gemm m={m} k={k} n={n} threads={threads}: {:.3} ms/call, {:.1} GFLOP/s (y0={:.6})", dt * 1e3 / reps as f64, gflops, y[0]);
        }
    }

    #[test]
    #[ignore]
    fn bench_512() {
        let Some(path) = mmproj_path() else {
            eprintln!("skipping bench: mmproj not found");
            return;
        };
        let t0 = Instant::now();
        let mut enc = VisionEncoder::load(&path).expect("load");
        if let Ok(t) = std::env::var("VISION_THREADS") {
            if let Ok(t) = t.parse::<usize>() { enc.set_threads(t); }
        }
        let (rss, hwm) = proc_mem_mb();
        eprintln!(
            "load: {:.3}s, threads {}, RSS {:.0} MiB, peak RSS {:.0} MiB",
            t0.elapsed().as_secs_f64(),
            enc.num_threads(),
            rss,
            hwm
        );
        let gh = 32;
        let gw = 32;
        let n = gh * gw;
        // deterministic pseudo-random pixels in [-1, 1]
        let mut s = 0x12345678u32;
        let mut pv = Vec::with_capacity(n * PATCH_DIM);
        for _ in 0..n * PATCH_DIM {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            pv.push((s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0);
        }
        let img = VisionImage { grid_h: gh, grid_w: gw, patches: pv };
        let iters: usize = std::env::var("VISION_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        for it in 0..iters {
            let c0 = proc_cpu_secs();
            let t = Instant::now();
            let emb = enc.encode(&img).expect("encode");
            let dt = t.elapsed().as_secs_f64();
            let cpu = proc_cpu_secs() - c0;
            let absmax = emb.iter().fold(0f32, |a, &b| a.max(b.abs()));
            let norm: f64 = emb.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let (rss, _hwm) = proc_mem_mb();
            eprintln!(
                "512x512 ({} patches -> {} tokens) iter {it}: wall {:.3}s, cpu {:.2}s ({} threads), RSS {:.0} MiB, absmax {:.4}, l2 {:.4}",
                n,
                emb.len() / OUT_DIM,
                dt,
                cpu,
                enc.num_threads(),
                rss,
                absmax,
                norm
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn spatial_conv_col_ref_avx2(
        inp: *const f32,
        w_t: *const f32,
        proj: *const f32,
        r: usize,
        c: usize,
        gh: usize,
        gw: usize,
        out: *mut f32,
    ) {
        let op = out.add((r * gw + c) * HIDDEN);
        let cp = proj.add(((r * gw + c) * 3 + 1) * HIDDEN);
        let mut oc = 0usize;
        while oc < HIDDEN {
            let mut acc = _mm256_setzero_ps();
            for kh in 0..3 {
                let rr = r as isize + kh as isize - 1;
                if rr < 0 || rr >= gh as isize {
                    continue;
                }
                for kw in 0..3 {
                    let cc = c as isize + kw as isize - 1;
                    if cc < 0 || cc >= gw as isize {
                        continue;
                    }
                    let tap = kh * 3 + kw;
                    let ip = inp.add((rr as usize * gw + cc as usize) * HIDDEN + oc);
                    let wp = w_t.add(tap * HIDDEN + oc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wp), acc);
                }
            }
            _mm256_storeu_ps(op.add(oc), _mm256_mul_ps(acc, _mm256_loadu_ps(cp.add(oc))));
            oc += 8;
        }
    }

    #[test]
    fn spatial_conv_dw_gated_bit_exact_vs_col_ref() {
        // The channel-unrolled kernel must be bit-identical to computing
        // every pixel with the original per-column AVX2 loop:
        // same tap order, same FMA chain, same C-gate vector multiply.
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx2_fma() {
                return;
            }
            for &(gh, gw) in &[(1usize, 1usize), (1, 4), (4, 1), (2, 2), (3, 5), (5, 3), (4, 6), (6, 10), (8, 8), (7, 9), (32, 32)] {
                let n = gh * gw;
                let mut s = 0x2545f491u32 ^ (gh as u32) << 8 ^ gw as u32;
                let mut rnd = move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0 };
                let inp: Vec<f32> = (0..n * HIDDEN).map(|_| rnd()).collect();
                let proj: Vec<f32> = (0..n * 3 * HIDDEN).map(|_| rnd()).collect();
                let w: Vec<f32> = (0..9 * HIDDEN).map(|_| rnd() * 0.3).collect();
                let mut out_ref = vec![0f32; n * HIDDEN];
                unsafe {
                    for r in 0..gh {
                        for c in 0..gw {
                            spatial_conv_col_ref_avx2(inp.as_ptr(), w.as_ptr(), proj.as_ptr(), r, c, gh, gw, out_ref.as_mut_ptr());
                        }
                    }
                }
                for threads in [1usize, 4] {
                    let mut got = vec![0f32; n * HIDDEN];
                    spatial_conv_dw_gated(&inp, &w, &proj, gh, gw, &mut got, threads);
                    for (i, (&a, &b)) in got.iter().zip(&out_ref).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "spatial conv mismatch gh={gh} gw={gw} threads={threads} i={i}: {a} vs {b}");
                    }
                }
            }
        }
    }
}
