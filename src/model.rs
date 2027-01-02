//! LFM3-VL-2B language backbone: 24 layers mixing gated short convolutions,
//! sliding-window attention and global attention, with sandwich RMSNorm.
//!
//! The implementation is intentionally explicit: every step of the forward
//! pass (embeddings, short convolution state, QK-normalized partial RoPE
//! attention, SwiGLU FFN, tied LM head) lives in this file and is written
//! against the checkpoint's GGUF tensors.

use crate::gguf::{Gguf, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};
use crate::kernels::{dot_f32, AlignedBytes, Mat, MatData};
use crate::pool::Pool;
use crate::quant::{read_f16, QK_K};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub static PROF_NS: [AtomicU64; 20] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
#[inline]
fn prof_add(idx: usize, t0: std::time::Instant) {
    PROF_NS[idx].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
pub fn profile_take() -> Vec<(usize, f64)> {
    let mut v = Vec::new();
    for (i, a) in PROF_NS.iter().enumerate() {
        let ns = a.swap(0, Ordering::Relaxed);
        if ns > 0 { v.push((i, ns as f64 / 1e6)); }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Conv,
    Sliding,
    Full,
}

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta_full: f32,
    pub rope_theta_swa: f32,
    pub rope_partial_full: usize, // rotated pairs (32 of 64) for full attention
    pub sliding_window: usize,
    pub l_cache: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub bos_id: u32,
    pub eos_id: u32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let n_layer = g.meta_u64("lfm3.block_count").ok_or("missing block_count")? as usize;
        let n_embd = g.meta_u64("lfm3.embedding_length").ok_or("missing embedding_length")? as usize;
        let n_ff = g.meta_u64("lfm3.feed_forward_length").ok_or("missing feed_forward_length")? as usize;
        let n_head = g.meta_u64("lfm3.attention.head_count").ok_or("missing head_count")? as usize;
        let head_dim = g
            .meta("lfm3.attention.key_length")
            .and_then(|v| v.as_u64())
            .unwrap_or((n_embd / n_head) as u64) as usize;
        let eps = g.meta_f64("lfm3.attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let rope_theta_full = g.meta_f64("lfm3.rope.freq_base").unwrap_or(1_000_000.0) as f32;
        let rope_theta_swa = g.meta_f64("lfm3.rope.freq_base_swa").unwrap_or(10_000.0) as f32;
        let sliding_window = g.meta_u64("lfm3.attention.sliding_window").unwrap_or(256) as usize;
        let l_cache = g.meta_u64("lfm3.shortconv.l_cache").unwrap_or(7) as usize;
        let kv_heads = g
            .meta("lfm3.attention.head_count_kv")
            .and_then(|v| v.as_array())
            .ok_or("missing head_count_kv")?;
        let swa = g
            .meta("lfm3.attention.sliding_window_pattern")
            .and_then(|v| v.as_array())
            .ok_or("missing sliding_window_pattern")?;
        if kv_heads.len() != n_layer || swa.len() != n_layer {
            return Err("layer metadata length mismatch".into());
        }
        let mut layer_kinds = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let kvh = kv_heads[i].as_u64().unwrap_or(0);
            if kvh == 0 {
                layer_kinds.push(LayerKind::Conv);
            } else {
                let is_swa = swa[i].as_bool().unwrap_or(false);
                layer_kinds.push(if is_swa { LayerKind::Sliding } else { LayerKind::Full });
            }
        }
        let kv_list: Vec<u64> = kv_heads.iter().map(|v| v.as_u64().unwrap_or(0)).collect();
        let n_head_kv = *kv_list.iter().max().unwrap_or(&0) as usize;
        if n_head_kv == 0 {
            return Err("no attention layers".into());
        }
        let vocab = g.meta_u64("lfm3.vocab_size").unwrap_or(128000) as usize;
        let bos_id = g.meta_u64("tokenizer.ggml.bos_token_id").unwrap_or(124894) as u32;
        let eos_id = g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(124900) as u32;
        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab,
            eps,
            rope_theta_full,
            rope_theta_swa,
            rope_partial_full: 32,
            sliding_window,
            l_cache,
            layer_kinds,
            bos_id,
            eos_id,
        })
    }
}

struct ConvWeights {
    in_proj: Mat,  // [3*D, D]
    out_proj: Mat, // [D, D]
    /// transposed depthwise kernel: [K][D], k=0 oldest .. K-1 newest
    conv_w: Vec<f32>,
}

struct AttnWeights {
    q_proj: Mat, // [D, D]
    k_proj: Mat, // [KV*H, D]
    v_proj: Mat, // [KV*H, D]
    o_proj: Mat, // [D, D]
    gate_proj: Mat, // [n_head, D]
    q_norm: Vec<f32>, // [head_dim]
    k_norm: Vec<f32>, // [head_dim]
}

enum OpWeights {
    Conv(ConvWeights),
    Attn(AttnWeights),
}

struct Layer {
    kind: LayerKind,
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    ffn_gate: Mat, // [n_ff, D]
    ffn_up: Mat,   // [n_ff, D]
    ffn_down: Mat, // [D, n_ff]
    op: OpWeights,
}

/// KV cache for one attention layer. `k`/`v` are `[kv_head][cap][head_dim]`.
#[derive(Clone)]
struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    cap: usize,
}

#[derive(Clone)]
struct ConvState {
    /// `[K-1][D]`, oldest first.
    hist: Vec<f32>,
}

/// Vec of length `n` with uninitialized elements. Callers must
/// overwrite every element that can be read before it is read; here
/// the unread tail is stale cache space that attention never reads
/// before the append that reuses the slot (see `PrefixSnap::restore`
/// and `SeqState::clone_from_model`). Avoids zero-filling (and page
/// faults on) whole `cap`-sized KV slabs for short prompts.
fn uninit_f32_vec(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: capacity is `n`; any element read later is written first
    // (the written-before-read invariant of the KV caches above).
    unsafe { v.set_len(n) };
    v
}

/// Copy the first `valid` rows of each head slab from a strided
/// `[nkv][cap][hd]` cache buffer into a compact `[nkv][valid][hd]` vec.
fn compact_kv_rows(src: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(nkv * valid * hd);
    for hh in 0..nkv {
        let b = hh * cap * hd;
        out.extend_from_slice(&src[b..b + valid * hd]);
    }
    out
}

/// Inverse of [`compact_kv_rows`]: scatter a compact `[nkv][valid][hd]`
/// buffer back into slots `0..valid` of each head slab of a strided
/// `[nkv][cap][hd]` cache buffer. Slots at/after `valid` are untouched.
fn scatter_kv_rows(dst: &mut [f32], src: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize) {
    for hh in 0..nkv {
        let d = hh * cap * hd;
        let s = hh * valid * hd;
        dst[d..d + valid * hd].copy_from_slice(&src[s..s + valid * hd]);
    }
}

/// Copy the first `valid` rows of each head slab between two strided
/// `[nkv][cap][hd]` cache buffers (same `cap`). Rows at/after `valid`
/// in `dst` are left untouched.
fn copy_kv_valid_rows(dst: &mut [f32], src: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize) {
    for hh in 0..nkv {
        let b = hh * cap * hd;
        dst[b..b + valid * hd].copy_from_slice(&src[b..b + valid * hd]);
    }
}

/// Parallel K+V compact copy (see [`compact_kv_rows`]): one pool region
/// over head slabs when the copy is large, serial below the grain.
/// Pure copies into disjoint slabs — bit-identical for any pool size.
fn compact_kv_rows_par(src_k: &[f32], src_v: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize, pool: &Pool) -> (Vec<f32>, Vec<f32>) {
    let mut k = uninit_f32_vec(nkv * valid * hd);
    let mut v = uninit_f32_vec(nkv * valid * hd);
    let slab = valid * hd;
    if slab * nkv * 8 >= (1 << 20) && pool.threads() > 1 {
        let nt = pool.threads().min(nkv.max(1));
        let ka = src_k.as_ptr() as usize;
        let va = src_v.as_ptr() as usize;
        let kd = k.as_mut_ptr() as usize;
        let vd = v.as_mut_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (h0, h1) = crate::pool::split_range(nkv, nt, idx);
            for hh in h0..h1 {
                let s = hh * cap * hd;
                let d = hh * slab;
                unsafe {
                    std::ptr::copy_nonoverlapping((ka as *const f32).add(s), (kd as *mut f32).add(d), slab);
                    std::ptr::copy_nonoverlapping((va as *const f32).add(s), (vd as *mut f32).add(d), slab);
                }
            }
        });
    } else {
        for hh in 0..nkv {
            let b = hh * cap * hd;
            let d = hh * slab;
            k[d..d + slab].copy_from_slice(&src_k[b..b + slab]);
            v[d..d + slab].copy_from_slice(&src_v[b..b + slab]);
        }
    }
    (k, v)
}

/// Parallel K+V scatter copy (see [`scatter_kv_rows`]).
fn scatter_kv_rows_par(dst_k: &mut [f32], dst_v: &mut [f32], src_k: &[f32], src_v: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize, pool: &Pool) {
    let slab = valid * hd;
    if slab * nkv * 8 >= (1 << 20) && pool.threads() > 1 {
        let nt = pool.threads().min(nkv.max(1));
        let ka = src_k.as_ptr() as usize;
        let va = src_v.as_ptr() as usize;
        let kd = dst_k.as_mut_ptr() as usize;
        let vd = dst_v.as_mut_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (h0, h1) = crate::pool::split_range(nkv, nt, idx);
            for hh in h0..h1 {
                let s = hh * slab;
                let d = hh * cap * hd;
                unsafe {
                    std::ptr::copy_nonoverlapping((ka as *const f32).add(s), (kd as *mut f32).add(d), slab);
                    std::ptr::copy_nonoverlapping((va as *const f32).add(s), (vd as *mut f32).add(d), slab);
                }
            }
        });
    } else {
        for hh in 0..nkv {
            let d = hh * cap * hd;
            let s = hh * slab;
            dst_k[d..d + slab].copy_from_slice(&src_k[s..s + slab]);
            dst_v[d..d + slab].copy_from_slice(&src_v[s..s + slab]);
        }
    }
}

/// Parallel K+V strided valid-row copy (see [`copy_kv_valid_rows`]).
fn copy_kv_valid_rows_par(dst_k: &mut [f32], dst_v: &mut [f32], src_k: &[f32], src_v: &[f32], cap: usize, hd: usize, nkv: usize, valid: usize, pool: &Pool) {
    let slab = valid * hd;
    if slab * nkv * 8 >= (1 << 20) && pool.threads() > 1 {
        let nt = pool.threads().min(nkv.max(1));
        let ka = src_k.as_ptr() as usize;
        let va = src_v.as_ptr() as usize;
        let kd = dst_k.as_mut_ptr() as usize;
        let vd = dst_v.as_mut_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (h0, h1) = crate::pool::split_range(nkv, nt, idx);
            for hh in h0..h1 {
                let s = hh * cap * hd;
                unsafe {
                    std::ptr::copy_nonoverlapping((ka as *const f32).add(s), (kd as *mut f32).add(s), slab);
                    std::ptr::copy_nonoverlapping((va as *const f32).add(s), (vd as *mut f32).add(s), slab);
                }
            }
        });
    } else {
        for hh in 0..nkv {
            let b = hh * cap * hd;
            dst_k[b..b + slab].copy_from_slice(&src_k[b..b + slab]);
            dst_v[b..b + slab].copy_from_slice(&src_v[b..b + slab]);
        }
    }
}

/// Compact prefix snapshot for serve-mode KV reuse: KV rows for
/// positions `0..pos` only (full-attention layers), live ring slots
/// only (sliding layers), and short-conv histories. Restoring it into a
/// reset model reproduces the exact cache state after prefilling the
/// same `pos` tokens, so a request sharing that token prefix can skip
/// prefilling the prefix.
pub struct PrefixSnap {
    pub pos: usize,
    /// (layer, compact k `[n_kv][pos][hd]`, compact v) for Full layers.
    full: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// (layer, compact k `[n_kv][valid][hd]`, compact v) for Sliding
    /// layers, where `valid = min(pos, cap)`: the live ring slots are
    /// exactly slots `0..valid` (positions `0..pos` map to slots
    /// `j % cap`, which is `0..pos` when `pos <= cap` and every slot
    /// when `pos > cap`). Stale slots beyond `valid` are never read
    /// before being overwritten (attention reads only positions
    /// `<= current_pos`), so they are neither captured nor restored.
    ring: Vec<(usize, Vec<f32>, Vec<f32>)>,
    conv: Vec<Option<ConvState>>,
    /// LM-head logits of the last prompt token, set only for snapshots
    /// taken at a prompt's final position. Lets an exact repeat of that
    /// prompt skip prefill entirely and sample its first token from the
    /// stored logits (byte-identical to recomputing them).
    pub logits: Option<Vec<f32>>,
}

impl PrefixSnap {
    /// Capture the model's current cache state (at `model.pos`).
    pub fn capture(model: &Model) -> Self {
        let pos = model.pos;
        let hd = model.config.head_dim;
        let nkv = model.config.n_head_kv;
        let mut full = Vec::new();
        let mut ring = Vec::new();
        for (li, kind) in model.config.layer_kinds.iter().enumerate() {
            match kind {
                LayerKind::Full => {
                    let c = model.kv[li].as_ref().unwrap();
                    let (k, v) = compact_kv_rows_par(&c.k, &c.v, c.cap, hd, nkv, pos, &model.pool);
                    full.push((li, k, v));
                }
                LayerKind::Sliding => {
                    let c = model.kv[li].as_ref().unwrap();
                    let valid = pos.min(c.cap);
                    let (k, v) = compact_kv_rows_par(&c.k, &c.v, c.cap, hd, nkv, valid, &model.pool);
                    ring.push((li, k, v));
                }
                LayerKind::Conv => {}
            }
        }
        Self { pos, full, ring, conv: model.conv_states.clone(), logits: None }
    }

    /// Capture from a finished batched sequence's caches (multi-turn
    /// retention): same layout/invariants as [`PrefixSnap::capture`],
    /// sourced from `SeqState` KV instead of the single-seq model.
    /// `state.pos` tokens are in KV; the caller keys the snapshot by
    /// exactly those tokens.
    pub fn capture_from_seq(state: &SeqState, model: &Model) -> Self {
        let pos = state.pos;
        let hd = model.config.head_dim;
        let nkv = model.config.n_head_kv;
        let mut full = Vec::new();
        let mut ring = Vec::new();
        for (li, kind) in model.config.layer_kinds.iter().enumerate() {
            match kind {
                LayerKind::Full => {
                    let c = state.kv[li].as_ref().unwrap();
                    let (k, v) = compact_kv_rows_par(&c.k, &c.v, c.cap, hd, nkv, pos, &model.pool);
                    full.push((li, k, v));
                }
                LayerKind::Sliding => {
                    let c = state.kv[li].as_ref().unwrap();
                    let valid = pos.min(c.cap);
                    let (k, v) = compact_kv_rows_par(&c.k, &c.v, c.cap, hd, nkv, valid, &model.pool);
                    ring.push((li, k, v));
                }
                LayerKind::Conv => {}
            }
        }
        Self { pos, full, ring, conv: state.conv.clone(), logits: None }
    }

    /// Resident bytes a capture at `pos` would produce, computed from
    /// config/cache shapes without copying (budget pre-checks; must
    /// track [`PrefixSnap::approx_bytes`] of the captured snapshot).
    pub fn estimate_bytes(model: &Model, pos: usize, with_logits: bool) -> usize {
        let hd = model.config.head_dim;
        let nkv = model.config.n_head_kv;
        let mut n: usize = if with_logits { model.config.vocab } else { 0 };
        for (li, kind) in model.config.layer_kinds.iter().enumerate() {
            match kind {
                LayerKind::Full => n += 2 * nkv * pos * hd,
                LayerKind::Sliding => {
                    let cap = model.kv[li].as_ref().map_or(0, |c| c.cap);
                    n += 2 * nkv * pos.min(cap) * hd;
                }
                LayerKind::Conv => {}
            }
        }
        for c in model.conv_states.iter().flatten() {
            n += c.hist.len();
        }
        n * 4
    }

    /// Approximate resident bytes (KV + ring + conv histories + logits).
    pub fn approx_bytes(&self) -> usize {
        let mut n: usize = self.logits.as_ref().map_or(0, |l| l.len());
        for (_, k, v) in self.full.iter().chain(self.ring.iter()) {
            n += k.len() + v.len();
        }
        for c in self.conv.iter().flatten() {
            n += c.hist.len();
        }
        n * 4
    }

    /// Restore into `model`: live KV rows and conv histories are
    /// overwritten for captured layers and `pos` is set to the
    /// snapshot position. Stale KV slots outside the live rows are
    /// not written (see the invariant above).
    pub fn restore(&self, model: &mut Model) {
        let hd = model.config.head_dim;
        let nkv = model.config.n_head_kv;
        let pos = self.pos;
        // No need to zero the caches: attention only reads positions
        // `<= current_pos` that were either restored here or written by the
        // tokens appended after the restore (for full layers) / the live
        // sliding-window ring slots captured in the snapshot. Stale entries
        // outside the active window are never read before being overwritten.
        for (li, k, v) in &self.full {
            let c = model.kv[*li].as_mut().unwrap();
            scatter_kv_rows_par(&mut c.k, &mut c.v, k, v, c.cap, hd, nkv, pos, &model.pool);
        }
        for (li, k, v) in &self.ring {
            let c = model.kv[*li].as_mut().unwrap();
            // Compact live slots `0..valid` (see `ring` doc); the stale
            // tail of each head slab is left untouched and is never read
            // before the tokens that reuse those slots are appended.
            let valid = k.len() / (nkv * hd);
            scatter_kv_rows_par(&mut c.k, &mut c.v, k, v, c.cap, hd, nkv, valid, &model.pool);
        }
        model.conv_states = self.conv.clone();
        model.pos = pos;
    }
}

/// Per-sequence state for batched decoding: independent KV caches and
/// short-conv histories so many sequences can share one batched forward
/// (weights streamed once per step for the whole batch).
pub struct SeqState {
    kv: Vec<Option<KvCache>>,
    conv: Vec<Option<ConvState>>,
    pub pos: usize,
}

impl SeqState {
    /// Deep-copy the model's current single-sequence cache state.
    /// Only live rows are copied: for full layers slots `0..pos` per
    /// head, for sliding layers slots `0..min(pos, cap)` per head
    /// (positions `j < pos` live in slots `j % cap`). The remaining
    /// cache space is allocated uninitialized and never read before
    /// the append that writes it: batched pass 1 writes the token at
    /// each sequence's `pos` before pass 2 reads positions
    /// `j0..=pos` (`j0` is the sliding-window start). This avoids
    /// copying (and faulting in) whole `max_seq`-sized slabs when
    /// `pos << cap`, which is the common serve case. Values copied
    /// are bit-identical to the previous whole-cache clone, and every
    /// value the batched forward can read is among them.
    pub fn clone_from_model(model: &Model) -> Self {
        let hd = model.config.head_dim;
        let nkv = model.config.n_head_kv;
        let pos = model.pos;
        let mut kv: Vec<Option<KvCache>> = Vec::with_capacity(model.kv.len());
        for cache in model.kv.iter() {
            match cache {
                None => kv.push(None),
                Some(c) => {
                    let valid = pos.min(c.cap);
                    let n = nkv * c.cap * hd;
                    let mut k = uninit_f32_vec(n);
                    let mut v = uninit_f32_vec(n);
                    copy_kv_valid_rows_par(&mut k, &mut v, &c.k, &c.v, c.cap, hd, nkv, valid, &model.pool);
                    kv.push(Some(KvCache { k, v, cap: c.cap }));
                }
            }
        }
        Self { kv, conv: model.conv_states.clone(), pos }
    }
    /// Fresh empty caches sized for `max_seq` positions (see init_cache).
    pub fn new_empty(model: &Model, max_seq: usize) -> Self {
        let d = model.config.n_embd;
        let hd = model.config.head_dim;
        let mut kv = Vec::with_capacity(model.config.n_layer);
        let mut conv = Vec::with_capacity(model.config.n_layer);
        for i in 0..model.config.n_layer {
            match model.config.layer_kinds[i] {
                LayerKind::Conv => {
                    kv.push(None);
                    conv.push(Some(ConvState { hist: vec![0f32; (model.config.l_cache - 1) * d] }));
                }
                k => {
                    let cap = if k == LayerKind::Sliding { model.config.sliding_window } else { max_seq };
                    kv.push(Some(KvCache { k: vec![0f32; model.config.n_head_kv * cap * hd], v: vec![0f32; model.config.n_head_kv * cap * hd], cap }));
                    conv.push(None);
                }
            }
        }
        Self { kv, conv, pos: 0 }
    }
}

/// Short-conv state captured during a speculative verify forward, for
/// rollback after partial acceptance (see `Model::rollback_to`).
pub struct ConvSnap {
    /// Per-conv-layer `[K-1][D]` histories before the forward (layer order).
    pub pre_hist: Vec<Vec<f32>>,
    /// Per-token gated rows: `[n_conv][t][D]`.
    pub gated: Vec<f32>,
    pub n_conv: usize,
    pub t: usize,
}

/// Output of `Model::forward_embeddings_ex`.
pub struct ForwardExOut {
    /// Logits of the last row.
    pub logits: Vec<f32>,
    /// Per-row argmax over the LM head (only when all_logits was set).
    pub argmax_all: Vec<u32>,
    /// Target taps `[t][n_tap * D]` (empty unless tap_layers was non-empty).
    pub taps: Vec<f32>,
    /// Conv snapshot (only when capture_conv was set).
    pub conv_snap: Option<ConvSnap>,
}

/// Prefill chunk size from `BRR_PREFILL_CHUNK` (see `chunk_mode_for`).
/// There is deliberately no adaptive default chunking: wave-4
/// measurements (notes/w4_prefill_chunk.md) showed every chunking of a
/// >256-token prompt changes outputs versus the full forward — both
/// because chunk `t` changes GEMM dispatch/rounding (a
/// non-multiple-of-4 prompt at t>=256 falls to the fp32-panel path;
/// chunking it into the 8x8 regime is ~2x faster but flips greedy
/// trajectories on realistic long prompts, and staying in the panel
/// regime still flips them via the sliding-window ring semantics
/// below), and because sliding-layer pass 1 writes the whole ring
/// before pass 2 reads it, making full-forward sliding outputs
/// inherently chunk-size-dependent. So chunking is opt-in only,
/// matching `BRR_GEMM8X8_TAIL`/`BRR_W6` precedent for
/// rounding-changing fast paths (serve's scheduler chunks are the
/// existing shipped exception there).
///
/// Resolve the prefill chunk size for a forward of `t` tokens:
/// `BRR_PREFILL_CHUNK=n` (the same env `serve` uses for its scheduler
/// chunks) fixes the chunk size for `run`/`bench`/`bench-batch`/`probe`
/// prefills too; `n=0` or unset means one full forward (the default,
/// bit-identical to previous releases).
fn chunk_mode_for(t: usize) -> Option<usize> {
    if t <= 1 {
        return None;
    }
    let v = std::env::var("BRR_PREFILL_CHUNK").ok()?;
    match v.parse::<usize>() {
        Ok(0) => None,
        Ok(n) => Some(n.max(1)),
        Err(_) => None,
    }
}

/// Split `t` tokens into plain fixed-size chunks with a short tail.
fn chunk_plan(t: usize, chunk: usize) -> Vec<usize> {
    let mut plan = Vec::new();
    let mut rem = t;
    while rem > 0 {
        let c = chunk.min(rem);
        plan.push(c);
        rem -= c;
    }
    plan
}

/// Reusable forward-pass scratch buffers (taken out of `Model` for the
/// duration of a forward and put back afterwards). Avoids ~20 large
/// zero-initialized allocations (plus mmap/munmap churn and page faults)
/// per layer per forward; every buffer is fully overwritten by its kernel
/// before it is read.
#[derive(Default)]
struct ForwardWs {
    cur: Vec<f32>,
    h: Vec<f32>,
    op_out: Vec<f32>,
    bcx: Vec<f32>,
    y: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    tmp: Vec<f32>,
    h2: Vec<f32>,
    gate_f: Vec<f32>,
    up_f: Vec<f32>,
    down: Vec<f32>,
    tmp2: Vec<f32>,
    taps: Vec<f32>,
    hall: Vec<f32>,
    logits_all: Vec<f32>,
    gated: Vec<f32>,
    conv_out: Vec<f32>,
    rope_cos_full: Vec<f32>,
    rope_sin_full: Vec<f32>,
    rope_cos_swa: Vec<f32>,
    rope_sin_swa: Vec<f32>,
}

fn ensure_len(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

pub struct Model {
    pub config: Config,
    token_embd: Mat, // [vocab, D] (tied LM head)
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kv: Vec<Option<KvCache>>,
    conv_states: Vec<Option<ConvState>>,
    pub pos: usize,
    pub max_seq: usize,
    pub pool: Pool,
    ws: ForwardWs,
    /// inv_freq tables: [full 64][sliding 64]
    inv_freq_full: [f32; 64],
    inv_freq_swa: [f32; 64],
}

fn load_f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor_info(name)?;
    if t.ggml_type != GGML_TYPE_F32 {
        return Err(format!("{name}: expected F32, got type {}", t.ggml_type));
    }
    let b = g.tensor_bytes(name)?;
    let mut v = Vec::with_capacity(b.len() / 4);
    for c in b.chunks_exact(4) {
        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    g.release_range(t.offset, t.nbytes);
    Ok(v)
}

fn load_mat_expect(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    load_mat_expect_nt(g, name, rows, cols, 0)
}

/// Requantize a Q6_K tensor to Q4_K block-by-block (dequant + requantize).
/// Lossy: used only behind BRR_FFN_DOWN_Q4 opt-in for ffn_down tensors.
fn requant_q6_to_q4(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    let t = g.tensor_info(name)?;
    if t.ggml_type != GGML_TYPE_Q6_K || t.dims != vec![cols as u64, rows as u64] {
        return Err(format!("{name}: expected Q6_K [{cols},{rows}], got type {} dims {:?}", t.ggml_type, t.dims));
    }
    let raw = g.tensor_bytes(name)?;
    let total_blocks = rows * cols / QK_K;
    let mut packed = vec![0u8; total_blocks * crate::quant::Q4_K_PACKED_BYTES];
    let mut buf = [0f32; QK_K];
    for b in 0..total_blocks {
        crate::quant::dequant_q6k_block(&raw[b * crate::quant::Q6_K_BLOCK_BYTES..(b + 1) * crate::quant::Q6_K_BLOCK_BYTES], &mut buf);
        crate::quant::quantize_q4k_block(&buf, &mut packed[b * crate::quant::Q4_K_PACKED_BYTES..(b + 1) * crate::quant::Q4_K_PACKED_BYTES]);
    }
    g.release_range(t.offset, t.nbytes);
    Ok(Mat::from_q4k_quantized(rows, cols, packed))
}

fn load_mat_expect_nt(g: &Gguf, name: &str, rows: usize, cols: usize, rep_nt: usize) -> Result<Mat, String> {
    let t = g.tensor_info(name)?;
    if t.dims.len() != 2 {
        return Err(format!("{name}: expected 2D tensor, got {:?}", t.dims));
    }
    let (c, r) = (t.dims[0] as usize, t.dims[1] as usize);
    if r != rows || c != cols {
        return Err(format!("{name}: expected [{cols},{rows}], got [{c},{r}]"));
    }
    let b = g.tensor_bytes(name)?;
    let mat = match t.ggml_type {
        GGML_TYPE_F32 => {
            let mut v = Vec::with_capacity(rows * cols);
            for x in b.chunks_exact(4) {
                v.push(f32::from_le_bytes([x[0], x[1], x[2], x[3]]));
            }
            Mat::from_f32(rows, cols, v)
        }
        GGML_TYPE_Q4_K => Mat::from_q4k_raw_nt(rows, cols, b, rep_nt),
        GGML_TYPE_Q6_K => Mat::from_q6k_raw(rows, cols, b),
        ty => return Err(format!("{name}: unsupported ggml type {ty}")),
    };
    g.release_range(t.offset, t.nbytes);
    Ok(mat)
}

/// Load the conv kernel `[D, K]` from GGUF and transpose it to `[K][D]`.
fn load_conv_kernel(g: &Gguf, name: &str, d: usize, k: usize) -> Result<Vec<f32>, String> {
    let t = g.tensor_info(name)?;
    if t.dims != vec![k as u64, d as u64] {
        return Err(format!("{name}: expected dims [{k},{d}], got {:?}", t.dims));
    }
    let b = g.tensor_bytes(name)?;
    let mut out = vec![0f32; d * k];
    if t.ggml_type == GGML_TYPE_F32 {
        for ch in 0..d {
            for kk in 0..k {
                let o = (ch * k + kk) * 4;
                out[kk * d + ch] = f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
            }
        }
    } else if t.ggml_type == 1 {
        for ch in 0..d {
            for kk in 0..k {
                out[kk * d + ch] = read_f16(&b[(ch * k + kk) * 2..]);
            }
        }
    } else {
        return Err(format!("{name}: unsupported conv type {}", t.ggml_type));
    }
    g.release_range(t.offset, t.nbytes);
    Ok(out)
}

impl Model {
    /// Load all weights (GGUF read, repacking, head requantization) without
    /// allocating KV/conv caches. Call [`Model::init_cache`] once the prompt
    /// length (hence required capacity) is known; this split lets callers
    /// overlap weight loading with tokenizer parsing / image preparation.
    fn load_token_embd(g: &Gguf, cfg: &Config, threads: usize) -> Result<Mat, String> {
        let d = cfg.n_embd;
        // Tied embedding / LM head. When requantizing Q6_K -> Q4_K, work
        // block-by-block directly on the raw tensor bytes (no 215 MB Q6_K
        // Mat copy, no per-row Vec allocations): each 256-value block is
        // dequantized, requantized into its output slice, and the block
        // range is split across logical threads (this latency-bound phase
        // measured ~20% faster with 8 logical threads than 4).
        let head_q4 = !crate::kernels::env_on("BRR_HEAD_FP");
        let token_embd = if head_q4 {
            let info = g.tensor_info("token_embd.weight")?;
            let direct = info.ggml_type == GGML_TYPE_Q6_K
                && info.dims == vec![d as u64, cfg.vocab as u64];
            if direct {
                let t0h = std::time::Instant::now();
                let raw = g.tensor_bytes("token_embd.weight")?;
                let blocks_per_row = d / QK_K;
                let total_blocks = cfg.vocab * blocks_per_row;
                assert_eq!(raw.len(), total_blocks * crate::quant::Q6_K_BLOCK_BYTES);
                let mut packed = AlignedBytes::new(total_blocks * crate::quant::Q4_K_PACKED_BYTES);
                let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(threads);
                let nch = std::env::var("BRR_LOAD_HEAD_N").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).map(|n| n.min(32)).unwrap_or_else(|| logical.min(8)).max(1).min(total_blocks.max(1));
                let paddr = packed.as_mut_ptr() as usize;
                let base_off = info.offset;
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for ci in 0..nch {
                        let b0 = total_blocks * ci / nch;
                        let b1 = total_blocks * (ci + 1) / nch;
                        if b0 >= b1 {
                            continue;
                        }
                        handles.push(scope.spawn(move || {
                            for b in b0..b1 {
                                let out = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (paddr as *mut u8).add(b * crate::quant::Q4_K_PACKED_BYTES),
                                        crate::quant::Q4_K_PACKED_BYTES,
                                    )
                                };
                                crate::quant::requant_q6k_to_q4k_block(
                                    &raw[b * crate::quant::Q6_K_BLOCK_BYTES..(b + 1) * crate::quant::Q6_K_BLOCK_BYTES],
                                    out,
                                );
                            }
                            g.release_range(base_off + b0 * crate::quant::Q6_K_BLOCK_BYTES, (b1 - b0) * crate::quant::Q6_K_BLOCK_BYTES);
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
                eprintln!("[brr] tied LM head requantized Q6_K -> Q4_K in {:.2}s", t0h.elapsed().as_secs_f32());
                Mat::from_q4k_quantized(cfg.vocab, d, packed)
            } else {
                let emb = load_mat_expect(&g, "token_embd.weight", cfg.vocab, d)?;
                let t0h = std::time::Instant::now();
                let row_bytes = d / 256 * crate::quant::Q4_K_BLOCK_BYTES;
                let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(threads);
                let nch = std::env::var("BRR_LOAD_HEAD_N").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).map(|n| n.min(32)).unwrap_or_else(|| logical.min(8)).max(1).min(cfg.vocab.max(1));
                let chunk_rows = cfg.vocab.div_ceil(nch);
                let parts: Vec<Vec<u8>> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for ci in 0..nch {
                        let r0 = ci * chunk_rows;
                        let r1 = ((ci + 1) * chunk_rows).min(cfg.vocab);
                        if r0 >= r1 {
                            continue;
                        }
                        let emb = &emb;
                        handles.push(scope.spawn(move || {
                            let mut frow = vec![0f32; d];
                            let mut out = Vec::with_capacity((r1 - r0) * row_bytes);
                            for r in r0..r1 {
                                emb.dequant_row(r, &mut frow);
                                out.extend_from_slice(&crate::quant::quantize_q4k_row(&frow));
                            }
                            out
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut packed = Vec::with_capacity(cfg.vocab * row_bytes);
                for part in &parts {
                    packed.extend_from_slice(part);
                }
                eprintln!("[brr] tied LM head requantized Q6_K -> Q4_K in {:.2}s", t0h.elapsed().as_secs_f32());
                Mat::from_q4k_quantized(cfg.vocab, d, packed)
            }
        } else {
            load_mat_expect(&g, "token_embd.weight", cfg.vocab, d)?
        };
        Ok(token_embd)
    }

    fn load_layers(g: &Gguf, cfg: &Config, default_workers: usize) -> Result<Vec<Layer>, String> {
        // Layers are independent tensors in the already-read GGUF buffer:
        // load them concurrently (single-threaded repack per tensor, since
        // layer-level parallelism already provides the concurrency).
        // `default_workers` is chosen by the caller (see `load_weights`):
        // when the head requantization runs concurrently on all logical
        // threads, half the physical cores for layers measured fastest
        // (fewer concurrent mmap fault streams / less fault-lock and DRAM
        // contention); `BRR_LOAD_LAYERS_N` overrides either way.
        let prof = std::env::var_os("BRR_LOAD_PROFILE").is_some();
        let layer_times: std::sync::Mutex<Vec<(usize, f32)>> = std::sync::Mutex::new(Vec::new());
        let nworkers = std::env::var("BRR_LOAD_LAYERS_N").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).map(|n| n.min(32).max(1)).unwrap_or_else(|| default_workers.max(1)).min(cfg.n_layer.max(1));
        let slots: Vec<std::sync::Mutex<Option<Result<Layer, String>>>> =
            (0..cfg.n_layer).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..nworkers {
                let slots = &slots;
                let next = &next;
                let first_err = &first_err;
                let layer_times = &layer_times;
                let g = &g;
                let cfg = &cfg;
                scope.spawn(move || loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= cfg.n_layer {
                        break;
                    }
                    let t_layer = if prof { Some(std::time::Instant::now()) } else { None };
                    let res = Self::load_layer_at(g, cfg, i);
                    if let Some(t_layer) = t_layer {
                        layer_times.lock().unwrap().push((i, t_layer.elapsed().as_secs_f32()));
                    }
                    if let Err(e) = &res {
                        let mut er = first_err.lock().unwrap();
                        if er.is_none() {
                            *er = Some(e.clone());
                        }
                    }
                    *slots[i].lock().unwrap() = Some(res);
                });
            }
        });
        if prof {
            let mut lt = layer_times.into_inner().unwrap();
            lt.sort_by_key(|&(i, _)| i);
            let desc: Vec<String> = lt.iter().map(|(i, s)| format!("{i}:{s:.3}")).collect();
            eprintln!("[loadprof] layers nworkers={nworkers} per-layer(s) {}", desc.join(" "));
        }
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (i, slot) in slots.into_iter().enumerate() {
            let v = slot
                .into_inner()
                .unwrap()
                .ok_or_else(|| format!("model load layer {i} did not run"))?;
            layers.push(v?);
        }
        Ok(layers)
    }

    pub fn load_weights(path: &Path, threads: usize) -> Result<Self, String> {
        let prof = std::env::var_os("BRR_LOAD_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let g = Gguf::load(path)?;
        if prof {
            eprintln!("[loadprof] load_weights gguf+cfg start_after_gguf {:.3}s", t0.elapsed().as_secs_f32());
        }
        let cfg = Config::from_gguf(&g)?;
        if prof {
            eprintln!("[loadprof] load_weights after_cfg {:.3}s", t0.elapsed().as_secs_f32());
        }
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        // Head requantization is ALU-bound while per-layer Q4/Q6 loading is
        // memory/page-fault-bound; run them concurrently so the requantization
        // fills memory stalls instead of adding its wall time on top of the
        // layer loads (measured ~15% faster weight-load compute phase).
        let overlap = !crate::kernels::env_on("BRR_NO_OVERLAP");
        // Layer-worker count: with the concurrent head requantization
        // (all logical threads) running, half the physical cores measured
        // fastest for the layer repack streams (2 workers on this 4-core
        // machine: -17% probe / `run` load time vs 4 workers; 1 worker and
        // >4 workers were both slower). Without overlap (layers run alone
        // after the head) or with `BRR_HEAD_FP=1` (head is a plain
        // single-threaded Q6_K copy), all physical cores are used (capped
        // at 8, as before). `BRR_LOAD_LAYERS_N` overrides in all cases.
        let phys = crate::pool::physical_cores().min(8).max(1);
        let head_requant = !crate::kernels::env_on("BRR_HEAD_FP");
        let layer_workers = if overlap && head_requant { (phys / 2).max(1) } else { phys };
        let (token_embd, layers) = if overlap {
            std::thread::scope(|scope| -> Result<(Mat, Vec<Layer>), String> {
                let hh = scope.spawn(|| Self::load_token_embd(&g, &cfg, threads));
                let hl = scope.spawn(|| Self::load_layers(&g, &cfg, layer_workers));
                let te = hh.join().map_err(|_| "head load thread panicked".to_string())??;
                if prof {
                    eprintln!("[loadprof] head done at {:.3}s (layers may still run)", t0.elapsed().as_secs_f32());
                }
                let ls = hl.join().map_err(|_| "layer load thread panicked".to_string())??;
                if prof {
                    eprintln!("[loadprof] layers done at {:.3}s", t0.elapsed().as_secs_f32());
                }
                Ok((te, ls))
            })?
        } else {
            let te = Self::load_token_embd(&g, &cfg, threads)?;
            let ls = Self::load_layers(&g, &cfg, layer_workers)?;
            (te, ls)
        };
        let t_on = std::time::Instant::now();
        let output_norm = load_f32_vec(&g, "output_norm.weight")?;
        if prof {
            eprintln!("[loadprof] output_norm {:.3}s", t_on.elapsed().as_secs_f32());
        }
        let t_drop = std::time::Instant::now();
        drop(g);
        if prof {
            eprintln!("[loadprof] drop(gguf) {:.3}s", t_drop.elapsed().as_secs_f32());
        }

        let mut kv: Vec<Option<KvCache>> = Vec::with_capacity(cfg.n_layer);
        let mut conv_states: Vec<Option<ConvState>> = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            kv.push(None);
            conv_states.push(None);
        }

        let mut inv_freq_full = [0f32; 64];
        for i in 0..32 {
            inv_freq_full[i] = 1.0 / cfg.rope_theta_full.powf((2 * i) as f32 / hd as f32);
        }
        let mut inv_freq_swa = [0f32; 64];
        for i in 0..64 {
            inv_freq_swa[i] = 1.0 / cfg.rope_theta_swa.powf((2 * i) as f32 / hd as f32);
        }

        let t_pool = std::time::Instant::now();
        let pool = Pool::new(threads.max(1));
        if prof {
            eprintln!("[loadprof] pool_new {:.4}s", t_pool.elapsed().as_secs_f32());
        }
        let load_s = t0.elapsed().as_secs_f32();
        eprintln!(
            "[brr] loaded {} layers, embd {}, vocab {}, threads {} in {:.2}s",
            cfg.n_layer, d, cfg.vocab, threads, load_s
        );
        Ok(Self {
            config: cfg,
            token_embd,
            output_norm,
            layers,
            kv,
            conv_states,
            pos: 0,
            max_seq: 0,
            pool,
            ws: ForwardWs::default(),
            inv_freq_full,
            inv_freq_swa,
        })
    }

    fn load_layer_at(g: &Gguf, cfg: &Config, i: usize) -> Result<Layer, String> {
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.n_head_kv * hd;
        let kind = cfg.layer_kinds[i];
        let attn_norm = load_f32_vec(g, &format!("blk.{i}.attn_norm.weight"))?;
        let post_attn_norm = load_f32_vec(g, &format!("blk.{i}.post_attention_norm.weight"))?;
        let ffn_norm = load_f32_vec(g, &format!("blk.{i}.ffn_norm.weight"))?;
        let post_ffn_norm = load_f32_vec(g, &format!("blk.{i}.post_ffw_norm.weight"))?;
        let ffn_gate = load_mat_expect_nt(g, &format!("blk.{i}.ffn_gate.weight"), cfg.n_ff, d, 1)?;
        let ffn_up = load_mat_expect_nt(g, &format!("blk.{i}.ffn_up.weight"), cfg.n_ff, d, 1)?;
        let ffn_down_name = format!("blk.{i}.ffn_down.weight");
        let ffn_down = if std::env::var_os("BRR_FFN_DOWN_Q4").is_some()
            && g.tensor_info(&ffn_down_name).map(|t| t.ggml_type) == Ok(GGML_TYPE_Q6_K)
        {
            requant_q6_to_q4(g, &ffn_down_name, d, cfg.n_ff)?
        } else {
            load_mat_expect_nt(g, &ffn_down_name, d, cfg.n_ff, 1)?
        };
        let op = match kind {
            LayerKind::Conv => {
                let in_proj = load_mat_expect_nt(g, &format!("blk.{i}.shortconv.in_proj.weight"), 3 * d, d, 1)?;
                let out_proj = load_mat_expect_nt(g, &format!("blk.{i}.shortconv.out_proj.weight"), d, d, 1)?;
                let conv_w = load_conv_kernel(g, &format!("blk.{i}.shortconv.conv.weight"), d, cfg.l_cache)?;
                OpWeights::Conv(ConvWeights { in_proj, out_proj, conv_w })
            }
            LayerKind::Sliding | LayerKind::Full => {
                let q_proj = load_mat_expect_nt(g, &format!("blk.{i}.attn_q.weight"), d, d, 1)?;
                let k_proj = load_mat_expect_nt(g, &format!("blk.{i}.attn_k.weight"), kv_dim, d, 1)?;
                let v_proj = load_mat_expect_nt(g, &format!("blk.{i}.attn_v.weight"), kv_dim, d, 1)?;
                let o_proj = load_mat_expect_nt(g, &format!("blk.{i}.attn_output.weight"), d, d, 1)?;
                let gate_proj = load_mat_expect_nt(g, &format!("blk.{i}.attn_gate.weight"), cfg.n_head, d, 1)?;
                let q_norm = load_f32_vec(g, &format!("blk.{i}.attn_q_norm.weight"))?;
                let k_norm = load_f32_vec(g, &format!("blk.{i}.attn_k_norm.weight"))?;
                OpWeights::Attn(AttnWeights { q_proj, k_proj, v_proj, o_proj, gate_proj, q_norm, k_norm })
            }
        };
        Ok(Layer { kind, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm, ffn_gate, ffn_up, ffn_down, op })
    }

    /// Allocate KV/conv caches for up to `max_seq` positions. No-op when the
    /// current caches already cover `max_seq`.
    pub fn init_cache(&mut self, max_seq: usize) {
        if self.max_seq >= max_seq && self.kv.len() == self.config.n_layer && self.kv.iter().any(|k| k.is_some()) {
            return;
        }
        let d = self.config.n_embd;
        let hd = self.config.head_dim;
        let mut kv = Vec::with_capacity(self.config.n_layer);
        let mut conv_states = Vec::with_capacity(self.config.n_layer);
        for i in 0..self.config.n_layer {
            match self.config.layer_kinds[i] {
                LayerKind::Conv => {
                    kv.push(None);
                    conv_states.push(Some(ConvState { hist: vec![0f32; (self.config.l_cache - 1) * d] }));
                }
                k => {
                    let sliding = k == LayerKind::Sliding;
                    let cap = if sliding { self.config.sliding_window } else { max_seq };
                    kv.push(Some(KvCache { k: vec![0f32; self.config.n_head_kv * cap * hd], v: vec![0f32; self.config.n_head_kv * cap * hd], cap }));
                    conv_states.push(None);
                }
            }
        }
        self.kv = kv;
        self.conv_states = conv_states;
        self.max_seq = max_seq;
        self.pos = 0;
    }

    pub fn load(path: &Path, max_seq: usize, threads: usize) -> Result<Self, String> {
        let mut m = Self::load_weights(path, threads)?;
        m.init_cache(max_seq);
        Ok(m)
    }

    /// Eagerly build resident fp32 panels for all weight matrices
    /// (used by `serve`, where the one-time build amortizes over all
    /// requests). No-op for mats where panels are disabled/unavailable.
    pub fn build_all_panels(&self) {
        let _ = self.token_embd.panel();
        for layer in &self.layers {
            let _ = layer.ffn_gate.panel();
            let _ = layer.ffn_up.panel();
            let _ = layer.ffn_down.panel();
            match &layer.op {
                OpWeights::Conv(cw) => {
                    let _ = cw.in_proj.panel();
                    let _ = cw.out_proj.panel();
                }
                OpWeights::Attn(aw) => {
                    let _ = aw.q_proj.panel();
                    let _ = aw.k_proj.panel();
                    let _ = aw.v_proj.panel();
                    let _ = aw.o_proj.panel();
                    let _ = aw.gate_proj.panel();
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        let d = self.config.n_embd;
        let k = self.config.l_cache - 1;
        for cs in self.conv_states.iter_mut().flatten() {
            cs.hist.fill(0.0);
            let _ = (d, k);
        }
    }

    /// The tied token embedding / LM head matrix (shared with the DSpark
    /// drafter when speculative decoding is used).
    pub fn token_embd(&self) -> &Mat {
        &self.token_embd
    }

    /// Look up a token row from the tied embedding matrix into `out` (len D).
    pub fn embed_token(&self, id: u32, out: &mut [f32]) {
        assert_eq!(out.len(), self.config.n_embd);
        self.token_embd.dequant_row(id as usize, out);
    }

    /// Build embeddings for token ids: `[ids.len(), D]`.
    pub fn embed_ids(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.config.n_embd;
        let mut out = uninit_f32_vec(ids.len() * d);
        let nt = self.pool.threads().min(ids.len().max(1));
        if ids.len() >= 8 && nt > 1 {
            let out_addr = out.as_mut_ptr() as usize;
            let emb = &self.token_embd;
            self.pool.run(|idx| {
                if idx >= nt {
                    return;
                }
                let (a, b) = crate::pool::split_range(ids.len(), nt, idx);
                for i in a..b {
                    let row = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(i * d), d)
                    };
                    emb.dequant_row(ids[i] as usize, row);
                }
            });
        } else {
            for (i, &id) in ids.iter().enumerate() {
                self.token_embd.dequant_row(id as usize, &mut out[i * d..(i + 1) * d]);
            }
        }
        out
    }

    /// Run the transformer over `t` input embeddings (`[t, D]`), appending to
    /// the caches at `self.pos`, and return logits for the last position.
    pub fn forward_embeddings(&mut self, input: &[f32], t: usize) -> Vec<f32> {
        self.forward_embeddings_ex(input, t, &[], false, false).logits
    }

    /// Like [`Model::forward_embeddings`] but writes the logits into `out`
    /// (resized once to `vocab` and reused across decode steps).
    pub fn forward_embeddings_into(&mut self, input: &[f32], t: usize, out: &mut Vec<f32>) {
        let vocab = self.config.vocab;
        if out.len() != vocab {
            out.resize(vocab, 0.0);
        }
        let res = self.forward_core(input, t, &[], false, false, false, true, true, Some(&mut out[..vocab]));
        debug_assert!(res.logits.is_empty());
    }

    /// Run the backbone without the final norm / LM head (intermediate
    /// chunked-prefill chunks in `serve`, whose logits are discarded).
    pub fn forward_embeddings_hidden(&mut self, input: &[f32], t: usize) {
        let res = self.forward_core(input, t, &[], false, false, false, false, true, None);
        debug_assert!(res.logits.is_empty());
    }

    /// Prefill capturing DSpark target taps (residual stream entering each
    /// layer in `tap_layers`, per token). Returns (last-position logits,
    /// taps `[t, tap_layers.len() * D]`).
    pub fn prefill_taps(&mut self, input: &[f32], t: usize, tap_layers: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let out = self.forward_embeddings_ex(input, t, tap_layers, false, false);
        (out.logits, out.taps)
    }

    /// One speculative-verification forward over token `ids` (`[anchor,
    /// draft...]`): per-row argmax (greedy), taps for every row, and a conv
    /// snapshot for rollback (see `rollback_to`).
    pub fn forward_verify(&mut self, ids: &[u32], tap_layers: &[usize]) -> ForwardExOut {
        let emb = self.embed_ids(ids);
        self.forward_core(&emb, ids.len(), tap_layers, true, true, true, true, true, None)
    }

    /// Like [`Model::forward_verify`] but skips copying the last row of
    /// logits into `ForwardExOut::logits`; the all-rows logits remain in
    /// `last_logits_all` for penalty-aware verification.
    pub fn forward_verify_argmax(&mut self, ids: &[u32], tap_layers: &[usize], want_argmax: bool) -> ForwardExOut {
        let emb = self.embed_ids(ids);
        self.forward_core(&emb, ids.len(), tap_layers, true, true, false, true, want_argmax, None)
    }

    /// Raw logits for every row `[t, vocab]` of the most recent all-rows
    /// forward (i.e. the last `forward_verify` call with `t == ids.len()`).
    /// Borrowed from the reusable forward workspace; valid until the next
    /// forward pass. Used by penalty-aware exact speculative verification.
    pub fn last_logits_all(&self, t: usize) -> &[f32] {
        let n = t * self.config.vocab;
        assert!(self.ws.logits_all.len() >= n, "last_logits_all: no all-rows logits of t={t}");
        &self.ws.logits_all[..n]
    }

    /// Roll the caches back to `new_pos` after a verify forward: attention
    /// KV slots at positions >= new_pos are stale and overwritten on the
    /// next append; short-conv histories are rebuilt from the snapshot's
    /// pre-forward history plus the first `n_new` captured gated rows.
    pub fn rollback_to(&mut self, new_pos: usize, snap: &ConvSnap, n_new: usize) {
        assert!(n_new >= 1 && n_new <= snap.t, "rollback n_new {n_new} out of range");
        let d = self.config.n_embd;
        let km1 = self.config.l_cache - 1;
        let mut ci = 0usize;
        for li in 0..self.config.n_layer {
            if let Some(cs) = self.conv_states[li].as_mut() {
                let start_row = n_new; // index into [pre_hist (km1 rows) ++ gated (n_new rows)]
                for r in 0..km1 {
                    let s = start_row + r;
                    let src: &[f32] = if s < km1 {
                        &snap.pre_hist[ci][s * d..(s + 1) * d]
                    } else {
                        let gi = s - km1;
                        let base = (ci * snap.t + gi) * d;
                        &snap.gated[base..base + d]
                    };
                    cs.hist[r * d..(r + 1) * d].copy_from_slice(src);
                }
                ci += 1;
            }
        }
        assert_eq!(ci, snap.n_conv);
        self.pos = new_pos;
    }

    /// Extended forward: see `forward_embeddings`. With `tap_layers`
    /// non-empty, captures the residual stream at the top of each listed
    /// layer for every row. With `all_logits`, runs the LM head on every
    /// row and returns per-row argmax. With `capture_conv`, records
    /// short-conv histories/gated rows for `rollback_to`.
    pub fn forward_embeddings_ex(&mut self, input: &[f32], t: usize, tap_layers: &[usize], all_logits: bool, capture_conv: bool) -> ForwardExOut {
        self.forward_core(input, t, tap_layers, all_logits, capture_conv, true, true, true, None)
    }

    /// Forward over `t` embeddings, optionally split into sequential
    /// chunks (see `chunk_mode_for`). Intermediate chunks run without the
    /// LM head (their logits would be discarded anyway, exactly like
    /// serve's chunked prefill); only the last chunk computes it, and tap
    /// rows are concatenated in token order. Speculative-verify forwards
    /// (`all_logits`/`capture_conv`) and single-token decode are never
    /// chunked. Each chunk appends to the same KV/conv caches at
    /// `self.pos`, so chunk composition is the sequential prefill.
    #[allow(clippy::too_many_arguments)]
    fn forward_core(&mut self, input: &[f32], t: usize, tap_layers: &[usize], all_logits: bool, capture_conv: bool, want_last_logits: bool, compute_head: bool, want_argmax: bool, mut out_logits: Option<&mut [f32]>) -> ForwardExOut {
        let d = self.config.n_embd;
        assert_eq!(input.len(), t * d);
        if all_logits || capture_conv {
            return self.forward_core_once(input, t, tap_layers, all_logits, capture_conv, want_last_logits, compute_head, want_argmax, out_logits);
        }
        let Some(chunk) = chunk_mode_for(t) else {
            return self.forward_core_once(input, t, tap_layers, all_logits, capture_conv, want_last_logits, compute_head, want_argmax, out_logits);
        };
        let plan = chunk_plan(t, chunk);
        let mut off = 0usize;
        let mut logits = Vec::new();
        let mut taps_all: Vec<f32> = Vec::new();
        for c in plan {
            let last = off + c == t;
            let out = self.forward_core_once(
                &input[off * d..(off + c) * d],
                c,
                tap_layers,
                false,
                false,
                want_last_logits && last,
                compute_head && last,
                want_argmax,
                if last { out_logits.take() } else { None },
            );
            taps_all.extend(out.taps);
            if last {
                logits = out.logits;
            }
            off += c;
        }
        ForwardExOut { logits, argmax_all: Vec::new(), taps: taps_all, conv_snap: None }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_core_once(&mut self, input: &[f32], t: usize, tap_layers: &[usize], all_logits: bool, capture_conv: bool, want_last_logits: bool, compute_head: bool, want_argmax: bool, mut out_logits: Option<&mut [f32]>) -> ForwardExOut {
        let d = self.config.n_embd;
        assert_eq!(input.len(), t * d);
        if t == 0 {
            panic!("empty forward");
        }
        let start = self.pos;
        if start + t > self.max_seq {
            panic!("context overflow: {} + {} > {}", start, t, self.max_seq);
        }
        // Take scratch buffers out of self so they can be borrowed freely
        // alongside &self.layers / &mut self.kv during the forward.
        let ws = std::mem::take(&mut self.ws);
        let ForwardWs {
            cur: mut cur_v,
            h: mut h_v,
            op_out: mut op_out_v,
            bcx: mut bcx_v,
            y: mut y_v,
            q: mut q_v,
            k: mut k_v,
            v: mut v_v,
            gate: mut gate_v,
            attn_out: mut attn_out_v,
            tmp: mut tmp_v,
            h2: mut h2_v,
            gate_f: mut gate_f_v,
            up_f: mut up_f_v,
            down: mut down_v,
            tmp2: mut tmp2_v,
            taps: mut taps_v,
            hall: mut hall_v,
            logits_all: mut logits_all_v,
            gated: mut gated_v,
            conv_out: mut conv_out_v,
            rope_cos_full: mut rope_cos_full_v,
            rope_sin_full: mut rope_sin_full_v,
            rope_cos_swa: mut rope_cos_swa_v,
            rope_sin_swa: mut rope_sin_swa_v,
        } = ws;
        ensure_len(&mut cur_v, t * d);
        cur_v[..t * d].copy_from_slice(input);
        let cur: &mut [f32] = &mut cur_v[..t * d];
        // Precompute RoPE cos/sin once per forward for all attention layers.
        ensure_len(&mut rope_cos_full_v, t * 32);
        ensure_len(&mut rope_sin_full_v, t * 32);
        ensure_len(&mut rope_cos_swa_v, t * 64);
        ensure_len(&mut rope_sin_swa_v, t * 64);
        fill_rope_tables(
            start,
            t,
            &self.inv_freq_full,
            &self.inv_freq_swa,
            &mut rope_cos_full_v[..t * 32],
            &mut rope_sin_full_v[..t * 32],
            &mut rope_cos_swa_v[..t * 64],
            &mut rope_sin_swa_v[..t * 64],
            &self.pool,
        );
        // Tap capture setup: tap_map[li] = slot k in tap_layers, if any.
        let n_tap = tap_layers.len();
        let mut tap_map: Vec<Option<usize>> = vec![None; self.config.n_layer];
        for (k, &tl) in tap_layers.iter().enumerate() {
            assert!(tl < self.config.n_layer, "tap layer {tl} out of range");
            tap_map[tl] = Some(k);
        }
        ensure_len(&mut taps_v, t * n_tap * d);
        let taps: &mut [f32] = &mut taps_v[..t * n_tap * d];
        // Conv snapshot setup (speculative verify rollback).
        let n_conv = self.config.layer_kinds.iter().filter(|&&k| k == LayerKind::Conv).count();
        let conv_snap = if capture_conv {
            let pre_hist: Vec<Vec<f32>> = self
                .conv_states
                .iter()
                .flatten()
                .map(|cs| cs.hist.clone())
                .collect();
            assert_eq!(pre_hist.len(), n_conv);
            Some(ConvSnap { pre_hist, gated: vec![0f32; n_conv * t * d], n_conv, t })
        } else {
            None
        };
        let mut conv_snap = conv_snap;
        let mut conv_idx = 0usize;
        // Set when the previous layer's fused post-FFN add already computed
        // this layer's pre-norm into `h` (see the end of the loop body), so
        // the back-to-back norm pool region at the top can be skipped.
        let mut h_ready = false;
        // Env toggles resolved once per forward (were re-read per layer,
        // allocating an OsString each time); value-aware semantics.
        let no_blocked_attn = crate::kernels::env_on("BRR_NO_BLOCKED_ATTN");
        let no_attn_gqa = crate::kernels::env_on("BRR_NO_ATTN_GQA");
        let silu_fused_ok = !crate::kernels::env_on("BRR_NO_SILU_FUSED_XQ");
        let use_blocked_base = !no_blocked_attn && crate::kernels::has_avx2() && self.config.head_dim % 8 == 0;
        // Pass-2 LPT plans depend only on (t, start, sliding, win, nt,
        // use_blocked) — identical for every layer of a kind within this
        // forward — so build each kind once here instead of sorting and
        // greedily assigning tasks 24x per forward.
        let lpt_nt = self.pool.threads();
        let win_cfg = self.config.sliding_window;
        let build_lpt = |sliding: bool| -> Vec<Vec<(usize, usize)>> {
            let mut tasks: Vec<(usize, usize, u64)> = Vec::new();
            for wid in 0..lpt_nt {
                let (a, b) = crate::pool::split_range(t, lpt_nt, wid);
                if use_blocked_base {
                    let mut tb = a;
                    while tb + 8 <= b {
                        let p0 = start + tb;
                        let p7 = p0 + 7;
                        let j_lo = if sliding { (p0 + 1).saturating_sub(win_cfg) } else { 0 };
                        let cnt = (p7 - j_lo + 1) as u64;
                        tasks.push((tb, 8, cnt * 8));
                        tb += 8;
                    }
                    for ti in tb..b {
                        let p = start + ti;
                        let j0 = if sliding { (p + 1).saturating_sub(win_cfg) } else { 0 };
                        let npos = (p + 1 - j0) as u64;
                        tasks.push((ti, 1, npos * 2));
                    }
                } else {
                    for ti in a..b {
                        let p = start + ti;
                        let j0 = if sliding { (p + 1).saturating_sub(win_cfg) } else { 0 };
                        let npos = (p + 1 - j0) as u64;
                        tasks.push((ti, 1, npos * 2));
                    }
                }
            }
            let mut order: Vec<usize> = (0..tasks.len()).collect();
            order.sort_by(|&i, &j| tasks[j].2.cmp(&tasks[i].2));
            let mut loads = vec![0u64; lpt_nt];
            let mut assigns: Vec<Vec<(usize, usize)>> = vec![Vec::new(); lpt_nt];
            for &i in &order {
                let mut best = 0usize;
                for w in 1..lpt_nt {
                    if loads[w] < loads[best] {
                        best = w;
                    }
                }
                loads[best] += tasks[i].2;
                assigns[best].push((tasks[i].0, tasks[i].1));
            }
            assigns
        };
        let (lpt_full, lpt_sliding): (Option<Vec<Vec<(usize, usize)>>>, Option<Vec<Vec<(usize, usize)>>>) = if t >= 32 && lpt_nt > 1 {
            (Some(build_lpt(false)), Some(build_lpt(true)))
        } else {
            (None, None)
        };
        for li in 0..self.config.n_layer {
            if let Some(k) = tap_map[li] {
                for r in 0..t {
                    let src = &cur[r * d..(r + 1) * d];
                    taps[(r * n_tap + k) * d..(r * n_tap + k + 1) * d].copy_from_slice(src);
                }
            }
            // ---- operator pre-norm ----
            // Materialized into `h` lazily inside each arm: the 8x8 GEMM
            // arms fuse the norm into activation quantization instead
            // (see `Mat::matmul_rmsnorm` / `Mat::matmul_many_rmsnorm`).
            ensure_len(&mut h_v, t * d);
            let h: &mut [f32] = &mut h_v[..t * d];
            // Previous layer's fused post-FFN add+norm may already have
            // materialized this layer's pre-norm into `h` (attn-op layers
            // only); the lazy fallback materializations below skip when so.
            let h_precomputed = h_ready;
            h_ready = false;

            ensure_len(&mut op_out_v, t * d);
            let op_out: &mut [f32] = &mut op_out_v[..t * d];
            // Destructure to satisfy the borrow checker: we mutate caches while reading weights.
            let layer = &self.layers[li];
            match &layer.op {
                OpWeights::Conv(cw) => {
                    ensure_len(&mut bcx_v, t * 3 * d);
                    let bcx: &mut [f32] = &mut bcx_v[..t * 3 * d];
                    let tp = std::time::Instant::now();
                    let fused = cw.in_proj.matmul_rmsnorm(&cur, &layer.attn_norm, self.config.eps, t, &mut *bcx, &self.pool);
                    if !fused {
                        let tp_n = std::time::Instant::now();
                        if !h_precomputed {
                            rmsnorm_rows_par(&cur, t, d, &layer.attn_norm, self.config.eps, &mut *h, &self.pool);
                        }
                        prof_add(9, tp_n);
                        cw.in_proj.matmul(&h, t, &mut *bcx, &self.pool);
                    }
                    prof_add(0, tp);
                    ensure_len(&mut y_v, t * d);
                    let y: &mut [f32] = &mut y_v[..t * d];
                    let state = self.conv_states[li].as_mut().unwrap();
                    let ksize = self.config.l_cache;
                    ensure_len(&mut gated_v, t * d);
                    let gated: &mut [f32] = &mut gated_v[..t * d];
                    let tp_c = std::time::Instant::now();
                    shortconv_prefill(
                        &bcx,
                        t,
                        d,
                        &cw.conv_w,
                        ksize,
                        &mut state.hist,
                        gated,
                        y,
                        &self.pool,
                    );
                    if let Some(snap) = conv_snap.as_mut() {
                        let base = conv_idx * t * d;
                        snap.gated[base..base + t * d].copy_from_slice(&gated);
                    }
                    prof_add(14, tp_c);
                    let tp = std::time::Instant::now();
                    cw.out_proj.matmul(&y, t, &mut *op_out, &self.pool);
                    prof_add(1, tp);
                    conv_idx += 1;
                }
                OpWeights::Attn(aw) => {
                    let nq = self.config.n_head * self.config.head_dim;
                    let nkv = self.config.n_head_kv * self.config.head_dim;
                    let hd = self.config.head_dim;
                    assert_eq!(nq, d);
                    ensure_len(&mut q_v, t * nq);
                    let q: &mut [f32] = &mut q_v[..t * nq];
                    ensure_len(&mut k_v, t * nkv);
                    let k: &mut [f32] = &mut k_v[..t * nkv];
                    ensure_len(&mut v_v, t * nkv);
                    let v: &mut [f32] = &mut v_v[..t * nkv];
                    ensure_len(&mut gate_v, t * self.config.n_head);
                    let gate: &mut [f32] = &mut gate_v[..t * self.config.n_head];
                    let tp = std::time::Instant::now();
                    let fused = Mat::matmul_many_rmsnorm(
                        &[&aw.q_proj, &aw.k_proj, &aw.v_proj, &aw.gate_proj],
                        &cur,
                        &layer.attn_norm,
                        self.config.eps,
                        t,
                        &mut [&mut q[..], &mut k[..], &mut v[..], &mut gate[..]],
                        &self.pool,
                    );
                    if !fused {
                        let tp_n = std::time::Instant::now();
                        if !h_precomputed {
                            rmsnorm_rows_par(&cur, t, d, &layer.attn_norm, self.config.eps, &mut *h, &self.pool);
                        }
                        prof_add(9, tp_n);
                        Mat::matmul_many(
                            &[&aw.q_proj, &aw.k_proj, &aw.v_proj, &aw.gate_proj],
                            &h,
                            t,
                            &mut [&mut q[..], &mut k[..], &mut v[..], &mut gate[..]],
                            &self.pool,
                        );
                    }
                    prof_add(2, tp);

                    let tp_attn = std::time::Instant::now();
                    let sliding = layer.kind == LayerKind::Sliding;
                    let nrot = if sliding { 64 } else { 32 };
                    let win = self.config.sliding_window;
                    ensure_len(&mut attn_out_v, t * d);
                    let attn_out: &mut [f32] = &mut attn_out_v[..t * d];
                    let tp_p1 = std::time::Instant::now();
                    // Pass 1: Q/K RMSNorm + RoPE, append K/V to the cache.
                    let pass1_par = t >= 8 && self.pool.threads() > 1;
                    let (cos_tab, sin_tab): (&[f32], &[f32]) = if sliding {
                        (&rope_cos_swa_v[..t * 64], &rope_sin_swa_v[..t * 64])
                    } else {
                        (&rope_cos_full_v[..t * 32], &rope_sin_full_v[..t * 32])
                    };
                    if pass1_par {
                        let cache = self.kv[li].as_mut().unwrap();
                        let cap = cache.cap;
                        let nheads = self.config.n_head;
                        let nkv_heads = self.config.n_head_kv;
                        let eps = self.config.eps;
                        let qaddr = q.as_mut_ptr() as usize;
                        let kaddr = k.as_mut_ptr() as usize;
                        let vaddr = v.as_ptr() as usize;
                        let ckaddr = cache.k.as_mut_ptr() as usize;
                        let cvaddr = cache.v.as_mut_ptr() as usize;
                        let cos_addr = cos_tab.as_ptr() as usize;
                        let sin_addr = sin_tab.as_ptr() as usize;
                        let qn = aw.q_norm.as_slice();
                        let kn = aw.k_norm.as_slice();
                        // With a ring cache and t > cap, only the last cap
                        // tokens survive; write only those distinct slots so
                        // the parallel writes cannot race and the final cache
                        // matches the sequential overwrite order.
                        let first_write = if sliding && t > cap { t - cap } else { 0 };
                        let nt = self.pool.threads().min(t);
                        let pool = &self.pool;
                        pool.run(|wid| {
                            if wid >= nt {
                                return;
                            }
                            let (a, b) = crate::pool::split_range(t, nt, wid);
                            for ti in a..b {
                                let p = start + ti;
                                let cs = unsafe { std::slice::from_raw_parts((cos_addr as *const f32).add(ti * nrot), nrot) };
                                let sn = unsafe { std::slice::from_raw_parts((sin_addr as *const f32).add(ti * nrot), nrot) };
                                unsafe {
                                    let qbase = (qaddr as *mut f32).add(ti * nq);
                                    let qrow = std::slice::from_raw_parts_mut(qbase, nq);
                                    rmsnorm_heads8_inplace(qrow, nheads, hd, qn, eps);
                                    for hh in 0..nheads {
                                        apply_rope(&mut qrow[hh * hd..(hh + 1) * hd], cs, sn, nrot, hd);
                                    }
                                    if ti >= first_write {
                                        let kbase = (kaddr as *mut f32).add(ti * nkv);
                                        let krow = std::slice::from_raw_parts_mut(kbase, nkv);
                                        rmsnorm_heads8_inplace(krow, nkv_heads, hd, kn, eps);
                                        let slot = if sliding { p % cap } else { p };
                                        for hh in 0..nkv_heads {
                                            let kh = &mut krow[hh * hd..(hh + 1) * hd];
                                            apply_rope(kh, cs, sn, nrot, hd);
                                            let kdst = (hh * cap + slot) * hd;
                                            std::ptr::copy_nonoverlapping(
                                                kh.as_ptr(),
                                                (ckaddr as *mut f32).add(kdst),
                                                hd,
                                            );
                                            let vsrc = (vaddr as *const f32).add(ti * nkv + hh * hd);
                                            std::ptr::copy_nonoverlapping(
                                                vsrc,
                                                (cvaddr as *mut f32).add(kdst),
                                                hd,
                                            );
                                        }
                                    }
                                }
                            }
                        });
                    } else {
                        let cache = self.kv[li].as_mut().unwrap();
                        let cap = cache.cap;
                        for ti in 0..t {
                            let p = start + ti;
                            let cs = &cos_tab[ti * nrot..(ti + 1) * nrot];
                            let sn = &sin_tab[ti * nrot..(ti + 1) * nrot];
                            rmsnorm_heads8_inplace(
                                &mut q[ti * nq..(ti + 1) * nq],
                                self.config.n_head,
                                hd,
                                &aw.q_norm,
                                self.config.eps,
                            );
                            for hh in 0..self.config.n_head {
                                let qh = &mut q[ti * nq + hh * hd..ti * nq + (hh + 1) * hd];
                                apply_rope(qh, cs, sn, nrot, hd);
                            }
                            let slot = if sliding { p % cap } else { p };
                            rmsnorm_heads8_inplace(
                                &mut k[ti * nkv..(ti + 1) * nkv],
                                self.config.n_head_kv,
                                hd,
                                &aw.k_norm,
                                self.config.eps,
                            );
                            for hh in 0..self.config.n_head_kv {
                                let kh = &mut k[ti * nkv + hh * hd..ti * nkv + (hh + 1) * hd];
                                apply_rope(kh, cs, sn, nrot, hd);
                                let kdst = (hh * cap + slot) * hd;
                                cache.k[kdst..kdst + hd].copy_from_slice(kh);
                                let vsrc = &v[ti * nkv + hh * hd..ti * nkv + (hh + 1) * hd];
                                cache.v[kdst..kdst + hd].copy_from_slice(vsrc);
                            }
                        }
                    }
                    prof_add(16, tp_p1);
                    let tp_p2 = std::time::Instant::now();
                    // Pass 2: attention, parallel over query positions for prefill.
                    {
                        let cache: &KvCache = self.kv[li].as_ref().unwrap();
                        let cap = cache.cap;
                        let scale = 1.0f32 / (hd as f32).sqrt();
                        let nrep = self.config.n_head / self.config.n_head_kv;
                        let nheads = self.config.n_head;
                        let nkv_heads = self.config.n_head_kv;
                        let max_pos = start + t;
                        let max_npos = if sliding { win.min(max_pos) } else { max_pos };
                        let out_addr = attn_out.as_mut_ptr() as usize;
                        let use_blocked = use_blocked_base;
                        let attn_gqa = use_blocked && !no_attn_gqa;
                        // Scalar-tail queries (the `t % 8` remainder) go through
                        // the GQA-grouped kernels when eligible: each KV row is
                        // streamed once per 4-head group instead of once per
                        // head, and values accumulate in registers over tiled
                        // position ranges instead of load/storing the output
                        // row per position. Per-head arithmetic is unchanged
                        // from the scalar loop (`attn_scores_gqa` uses the exact
                        // `dot_f32` 32-wide accumulation tree and the value
                        // kernel keeps the per-position mul+add order of
                        // `axpy_f32`), so tail outputs stay bit-identical to
                        // the previous scalar tail (see `decode_gqa_matches_per_head`).
                        let tail_gqa = nrep == 4 && hd % 32 == 0 && crate::kernels::has_avx2() && !no_attn_gqa;
                        let scalar_one = |ti: usize, scores: &mut [f32]| {
                            attn_tail_range(q, gate, cache, nq, d, nheads, nrep, hd, start, ti, ti + 1, 0, nheads, sliding, win, scale, out_addr, scores, tail_gqa);
                        };
                        let worker_scalar = |t0: usize, t1: usize| {
                            with_score_scratch(&ATTN_SCORES, max_npos, |scores| {
                                for ti in t0..t1 {
                                    scalar_one(ti, scores);
                                }
                            });
                        };
                        // Blocked path: 8 consecutive queries share each K/V row
                        // load (and each V row is streamed once per block instead
                        // of once per query), which dominates at long context.
                        // Falls back to the scalar per-query loop for the tail.
                        let block_one = |tb: usize, scores8: &mut [f32]| {
                            let mut poses = [0usize; 8];
                            let mut j_lo_b = [0usize; 8];
                            for b in 0..8 {
                                poses[b] = start + tb + b;
                                j_lo_b[b] = if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 };
                            }
                            let j_lo = j_lo_b[0];
                            let j_hi = poses[7];
                            // Per-block stride: score kernels only write
                            // b*sstride + (j-j_lo) for j in j_lo..=j_hi
                            // (verified in kernels.rs), so early blocks of
                            // long prefills keep scores cache-local instead
                            // of striding over the whole prompt.
                            let sstride = ((j_hi - j_lo + 1) + 8).min(max_npos + 8);
                            for hh in 0..nheads {
                                let kvh = hh / nrep;
                                let kbase = kvh * cap * hd;
                                unsafe {
                                    crate::kernels::avx2::attn_scores_8q_v2(
                                        q.as_ptr().add(tb * nq),
                                        nq,
                                        hh * hd,
                                        cache.k.as_ptr().add(kbase),
                                        cap,
                                        sliding,
                                        hd,
                                        j_lo,
                                        &poses,
                                        &j_lo_b,
                                        scale,
                                        scores8.as_mut_ptr(),
                                        sstride,
                                    );
                                }
                                for b in 0..8 {
                                    let lo = b * sstride + (j_lo_b[b] - j_lo);
                                    let hi = b * sstride + (poses[b] - j_lo);
                                    crate::kernels::softmax_inplace(&mut scores8[lo..=hi]);
                                }
                                unsafe {
                                    crate::kernels::avx2::attn_values_8q_v2(
                                        cache.v.as_ptr().add(kbase),
                                        cap,
                                        sliding,
                                        hd,
                                        j_lo,
                                        j_hi,
                                        scores8.as_ptr(),
                                        sstride,
                                        (out_addr as *mut f32).add(tb * d),
                                        d,
                                        hh * hd,
                                    );
                                }
                                for b in 0..8 {
                                    let outh = unsafe {
                                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add((tb + b) * d + hh * hd), hd)
                                    };
                                    let g = sigmoid(gate[(tb + b) * nheads + hh]);
                                    for x in outh.iter_mut() {
                                        *x *= g;
                                    }
                                }
                            }
                        };
                        let worker_blocked = |t0: usize, t1: usize| {
                            let sstride = max_npos + 8;
                            with_score_scratch(&ATTN_SCORES8, 8 * sstride, |scores8| {
                                let mut tb = t0;
                                while tb + 8 <= t1 {
                                    block_one(tb, scores8);
                                    tb += 8;
                                }
                                if tb < t1 {
                                    worker_scalar(tb, t1);
                                }
                            });
                        };
                        // GQA-grouped blocked prefill path: process all query
                        // heads sharing a KV head together over position tiles
                        // so each K/V tile is loaded into L1 once per group
                        // instead of once per query head (up to 4x less KV
                        // traffic at long context). Each head's score/softmax/
                        // value math is unchanged and bit-identical to block_one.
                        let block_one_gqa = |tb: usize, scores_all: &mut [f32]| {
                            let mut poses = [0usize; 8];
                            let mut j_lo_b = [0usize; 8];
                            for b in 0..8 {
                                poses[b] = start + tb + b;
                                j_lo_b[b] = if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 };
                            }
                            let j_lo = j_lo_b[0];
                            let j_hi = poses[7];
                            let sstride = ((j_hi - j_lo + 1) + 8).min(max_npos + 8);
                            let shead = 8 * sstride;
                            const JT: usize = 48;
                            for kvh in 0..nkv_heads {
                                let h0 = kvh * nrep;
                                let kbase = kvh * cap * hd;
                                let mut jt = j_lo;
                                while jt <= j_hi {
                                    let je = (jt + JT - 1).min(j_hi);
                                    for gi in 0..nrep {
                                        let hh = h0 + gi;
                                        unsafe {
                                            crate::kernels::avx2::attn_scores_8q_range(
                                                q.as_ptr().add(tb * nq),
                                                nq,
                                                hh * hd,
                                                cache.k.as_ptr().add(kbase),
                                                cap,
                                                sliding,
                                                hd,
                                                j_lo,
                                                jt,
                                                je,
                                                &poses,
                                                &j_lo_b,
                                                scale,
                                                scores_all.as_mut_ptr().add(gi * shead),
                                                sstride,
                                            );
                                        }
                                    }
                                    jt = je + 1;
                                }
                                for gi in 0..nrep {
                                    let sb = gi * shead;
                                    for b in 0..8 {
                                        let lo = sb + b * sstride + (j_lo_b[b] - j_lo);
                                        let hi = sb + b * sstride + (poses[b] - j_lo);
                                        crate::kernels::softmax_inplace(&mut scores_all[lo..=hi]);
                                    }
                                }
                                let mut jt = j_lo;
                                let mut acc = false;
                                while jt <= j_hi {
                                    let je = (jt + JT - 1).min(j_hi);
                                    for gi in 0..nrep {
                                        let hh = h0 + gi;
                                        unsafe {
                                            crate::kernels::avx2::attn_values_8q_range(
                                                cache.v.as_ptr().add(kbase),
                                                cap,
                                                sliding,
                                                hd,
                                                j_lo,
                                                jt,
                                                je,
                                                scores_all.as_ptr().add(gi * shead),
                                                sstride,
                                                (out_addr as *mut f32).add(tb * d),
                                                d,
                                                hh * hd,
                                                acc,
                                            );
                                        }
                                    }
                                    acc = true;
                                    jt = je + 1;
                                }
                                for gi in 0..nrep {
                                    let hh = h0 + gi;
                                    for b in 0..8 {
                                        let outh = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (out_addr as *mut f32).add((tb + b) * d + hh * hd),
                                                hd,
                                            )
                                        };
                                        let g = sigmoid(gate[(tb + b) * nheads + hh]);
                                        for x in outh.iter_mut() {
                                            *x *= g;
                                        }
                                    }
                                }
                            }
                        };
                        // Split by head instead of by query: for small t
                        // (speculative verify t=6..10) splitting by query
                        // starves the blocked kernels (each slice <8
                        // queries); for large t (prefill) head-splitting
                        // streams each KV slab from exactly one thread,
                        // while query-splitting has every thread re-stream
                        // every slab through shared L3 (measured attn
                        // pass -15..25% at ctx 512/2048). Heads are
                        // independent given the read-only KV cache, and
                        // per-element accumulation order is unchanged.
                        let head_par_blocked = use_blocked && t >= 8 && t < 32 && self.pool.threads() > 1;
                        let head_par_scalar = t < 4 && t > 1 && self.pool.threads() > 1;
                        if t == 1 {
                            // Decode: one token per step. Group query heads by KV
                            // head so each K/V row is streamed once per GQA group
                            // instead of once per query head (4x less KV traffic
                            // at long context; same per-head dot/axpy order).
                            let nkv_heads = self.config.n_head_kv;
                            let tasks_per_kv = if nrep <= 1 {
                                1
                            } else {
                                ((self.pool.threads() + nkv_heads - 1) / nkv_heads).min(nrep).max(1)
                            };
                            let ntasks = nkv_heads * tasks_per_kv;
                            let nt = self.pool.threads().min(ntasks).max(1);
                            let p = start;
                            let j0 = if sliding { (p + 1).saturating_sub(win) } else { 0 };
                            let pool = &self.pool;
                            pool.run(|wid| {
                                if wid >= nt {
                                    return;
                                }
                                let (task0, task1) = crate::pool::split_range(ntasks, nt, wid);
                                ATTN_DECODE_SCORES.with(|cell| {
                                    let mut scores = cell.borrow_mut();
                                    for task in task0..task1 {
                                        let kvh = task / tasks_per_kv;
                                        let g = task % tasks_per_kv;
                                        let (a, b) = crate::pool::split_range(nrep, tasks_per_kv, g);
                                        if a >= b {
                                            continue;
                                        }
                                        let h0 = kvh * nrep + a;
                                        let h1 = kvh * nrep + b;
                                        let ng = h1 - h0;
                                        let out = unsafe {
                                            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(h0 * hd), ng * hd)
                                        };
                                        attention_decode_gqa(
                                            q, gate, cache, kvh, h0, h1, p, j0, sliding, scale, hd, out, &mut scores,
                                        );
                                    }
                                });
                            });
                        } else if head_par_blocked {
                            let nt = self.pool.threads().min(nheads);
                            let pool = &self.pool;
                            pool.run(|wid| {
                                if wid >= nt {
                                    return;
                                }
                                let (h0, h1) = crate::pool::split_range(nheads, nt, wid);
                                with_score_scratch(&ATTN_SCORES8, 8 * (max_npos + 8), |scores8| {
                                let mut tb = 0usize;
                                while tb + 8 <= t {
                                    let mut poses = [0usize; 8];
                                    let mut j_lo_b = [0usize; 8];
                                    for b in 0..8 {
                                        poses[b] = start + tb + b;
                                        j_lo_b[b] = if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 };
                                    }
                                    let j_lo = j_lo_b[0];
                                    let j_hi = poses[7];
                                    let sstride = ((j_hi - j_lo + 1) + 8).min(max_npos + 8);
                                    for hh in h0..h1 {
                                        let kvh = hh / nrep;
                                        let kbase = kvh * cap * hd;
                                        unsafe {
                                            crate::kernels::avx2::attn_scores_8q_v2(
                                                q.as_ptr().add(tb * nq),
                                                nq,
                                                hh * hd,
                                                cache.k.as_ptr().add(kbase),
                                                cap,
                                                sliding,
                                                hd,
                                                j_lo,
                                                &poses,
                                                &j_lo_b,
                                                scale,
                                                scores8.as_mut_ptr(),
                                                sstride,
                                            );
                                        }
                                        for b in 0..8 {
                                            let lo = b * sstride + (j_lo_b[b] - j_lo);
                                            let hi = b * sstride + (poses[b] - j_lo);
                                            crate::kernels::softmax_inplace(&mut scores8[lo..=hi]);
                                        }
                                        unsafe {
                                            crate::kernels::avx2::attn_values_8q_v2(
                                                cache.v.as_ptr().add(kbase),
                                                cap,
                                                sliding,
                                                hd,
                                                j_lo,
                                                j_hi,
                                                scores8.as_ptr(),
                                                sstride,
                                                (out_addr as *mut f32).add(tb * d),
                                                d,
                                                hh * hd,
                                            );
                                        }
                                        for b in 0..8 {
                                            let outh = unsafe {
                                                std::slice::from_raw_parts_mut((out_addr as *mut f32).add((tb + b) * d + hh * hd), hd)
                                            };
                                            let g = sigmoid(gate[(tb + b) * nheads + hh]);
                                            for x in outh.iter_mut() {
                                                *x *= g;
                                            }
                                        }
                                    }
                                    tb += 8;
                                }
                                with_score_scratch(&ATTN_SCORES, max_npos, |scores| {
                                    attn_tail_range(q, gate, cache, nq, d, nheads, nrep, hd, start, tb, t, h0, h1, sliding, win, scale, out_addr, scores, tail_gqa);
                                });
                                });
                            });
                        } else if head_par_scalar {
                            let nt = self.pool.threads().min(nheads);
                            let pool = &self.pool;
                            pool.run(|wid| {
                                if wid >= nt {
                                    return;
                                }
                                let (h0, h1) = crate::pool::split_range(nheads, nt, wid);
                                with_score_scratch(&ATTN_SCORES, max_npos, |scores| {
                                    attn_tail_range(q, gate, cache, nq, d, nheads, nrep, hd, start, 0, t, h0, h1, sliding, win, scale, out_addr, scores, tail_gqa);
                                });
                            });
                        } else if t >= 32 && self.pool.threads() > 1 {
                            // Prefill: workload-balance the 8-query blocks and
                            // scalar tails across workers. The task partition
                            // preserves the per-worker block grouping of the old
                            // contiguous split (bit-identical outputs); full
                            // attention causal cost grows with query position, so
                            // contiguous splits left the last worker ~1.75x over
                            // the ideal share.
                            let nt = lpt_nt;
                            let assigns = if sliding { lpt_sliding.as_ref() } else { lpt_full.as_ref() }.expect("lpt plan precomputed for t >= 32");
                            let pool = &self.pool;
                            pool.run(|wid| {
                                if wid >= nt {
                                    return;
                                }
                                let sstride = max_npos + 8;
                                let need8 = if attn_gqa { nrep * 8 * sstride } else { 8 * sstride };
                                with_score_scratch(&ATTN_SCORES8, need8, |scores8| {
                                    with_score_scratch(&ATTN_SCORES, max_npos, |scores| {
                                        for &(st, len) in &assigns[wid] {
                                            if len == 8 {
                                                if attn_gqa {
                                                    block_one_gqa(st, scores8);
                                                } else {
                                                    block_one(st, scores8);
                                                }
                                            } else {
                                                scalar_one(st, scores);
                                            }
                                        }
                                    });
                                });
                            });
                        } else if t >= 4 && self.pool.threads() > 1 {
                            let nt = self.pool.threads().min(t);
                            let pool = &self.pool;
                            pool.run(|wid| {
                                if wid < nt {
                                    let (a, b) = crate::pool::split_range(t, nt, wid);
                                    if use_blocked {
                                        worker_blocked(a, b);
                                    } else {
                                        worker_scalar(a, b);
                                    }
                                }
                            });
                        } else if use_blocked {
                            worker_blocked(0, t);
                        } else {
                            worker_scalar(0, t);
                        }
                    }
                    prof_add(17, tp_p2);
                    prof_add(3, tp_attn);
                    let tp = std::time::Instant::now();
                    aw.o_proj.matmul(&attn_out, t, &mut *op_out, &self.pool);
                    prof_add(4, tp);
                }
            }

            // sandwich post-attention norm + residual (the FFN pre-norm
            // below fuses into the 8x8 GEMM activation quantization when
            // eligible, so no separate norm pool region is charged here).
            ensure_len(&mut h2_v, t * d);
            let h2: &mut [f32] = &mut h2_v[..t * d];
            let tp_n = std::time::Instant::now();
            rmsnorm_add_rows_par(&op_out, t, d, &layer.post_attn_norm, self.config.eps, &mut *cur, &self.pool);
            prof_add(10, tp_n);
            let nf = self.config.n_ff;
            ensure_len(&mut gate_f_v, t * nf);
            let gate_f: &mut [f32] = &mut gate_f_v[..t * nf];
            ensure_len(&mut up_f_v, t * nf);
            let up_f: &mut [f32] = &mut up_f_v[..t * nf];
            let tp = std::time::Instant::now();
            let fused = Mat::matmul_many_rmsnorm(
                &[&layer.ffn_gate, &layer.ffn_up],
                &cur,
                &layer.ffn_norm,
                self.config.eps,
                t,
                &mut [&mut gate_f[..], &mut up_f[..]],
                &self.pool,
            );
            if !fused {
                let tp_n = std::time::Instant::now();
                rmsnorm_rows_par(&cur, t, d, &layer.ffn_norm, self.config.eps, &mut *h2, &self.pool);
                prof_add(12, tp_n);
                Mat::matmul_many(
                    &[&layer.ffn_gate, &layer.ffn_up],
                    &h2,
                    t,
                    &mut [&mut gate_f[..], &mut up_f[..]],
                    &self.pool,
                );
            }
            prof_add(5, tp);
            ensure_len(&mut down_v, t * d);
            let down: &mut [f32] = &mut down_v[..t * d];
            // Fused SiLU + activation quantization into the ffn_down 8x8
            // Q4_K GEMM (bit-identical to silu_mul_par + matmul); falls
            // back for Q6_K down / small t. BRR_NO_SILU_FUSED_XQ forces
            // the unfused pair.
            let tp_s = std::time::Instant::now();
            let fused_silu = silu_fused_ok
                && layer.ffn_down.matmul_silu_mul(&gate_f, &up_f, t, &mut *down, &self.pool);
            if fused_silu {
                prof_add(15, tp_s);
            } else {
                crate::kernels::silu_mul_par(&mut *gate_f, &up_f, &self.pool);
                prof_add(15, tp_s);
                let tp = std::time::Instant::now();
                layer.ffn_down.matmul(&gate_f, t, &mut *down, &self.pool);
                prof_add(6, tp);
            }
            // Post-FFN residual add fused with the NEXT layer's pre-norm
            // (one pool region instead of two back-to-back ones; identical
            // per-row arithmetic). When the next attention layer's
            // matmul_many_rmsnorm path is eligible it fuses the pre-norm
            // into activation quantization and never reads `h`, so skip the
            // now-unused norm pass (fallback recomputes it if the fused call
            // unexpectedly declines). Combined time is charged to slot 13.
            let tp_n = std::time::Instant::now();
            if li + 1 < self.config.n_layer && matches!(self.layers[li + 1].op, OpWeights::Attn(_)) {
                let next_fuses_norm = match &self.layers[li + 1].op {
                    OpWeights::Attn(aw) => Mat::matmul_many_rmsnorm_eligible(
                        &[&aw.q_proj, &aw.k_proj, &aw.v_proj, &aw.gate_proj],
                        d,
                        t,
                    ),
                    _ => false,
                };
                if next_fuses_norm {
                    rmsnorm_add_rows_par(&down, t, d, &layer.post_ffn_norm, self.config.eps, &mut *cur, &self.pool);
                } else {
                    ensure_len(&mut h_v, t * d);
                    rmsnorm_add_norm_rows_par(&down, t, d, &layer.post_ffn_norm, self.config.eps, &mut *cur, &self.layers[li + 1].attn_norm, &mut h_v[..t * d], &self.pool);
                    h_ready = true;
                }
            } else {
                rmsnorm_add_rows_par(&down, t, d, &layer.post_ffn_norm, self.config.eps, &mut *cur, &self.pool);
            }
            prof_add(13, tp_n);
        }
        self.pos += t;

        // final norm + LM head (last position, or all rows for verify)
        let tp = std::time::Instant::now();
        let (logits, argmax_all) = if all_logits {
            ensure_len(&mut hall_v, t * d);
            let hall: &mut [f32] = &mut hall_v[..t * d];
            rmsnorm_rows_par(&cur, t, d, &self.output_norm, self.config.eps, &mut *hall, &self.pool);
            let vocab = self.config.vocab;
            ensure_len(&mut logits_all_v, t * vocab);
            let logits_all: &mut [f32] = &mut logits_all_v[..t * vocab];
            self.token_embd.matmul(&hall, t, &mut *logits_all, &self.pool);
            prof_add(7, tp);
            let argmax_all: Vec<u32> = if !want_argmax {
                Vec::new()
            } else {
                let nt = self.pool.threads().min(vocab.max(1));
                if nt <= 1 || t == 0 {
                    (0..t).map(|r| crate::sampler::argmax(&logits_all[r * vocab..(r + 1) * vocab])).collect()
                } else {
                    // Per-worker local maxima per token, then an ordered
                    // reduction matching crate::sampler::argmax semantics
                    // (NaN skipped, ties to the lowest token id).
                    let mut local = vec![(f32::NEG_INFINITY, 0u32); nt * t];
                    let laddr = local.as_mut_ptr() as usize;
                    let gaddr = logits_all.as_ptr() as usize;
                    self.pool.run(|idx| {
                        if idx >= nt {
                            return;
                        }
                        let (v0, v1) = crate::pool::split_range(vocab, nt, idx);
                        for r in 0..t {
                            let row = unsafe { std::slice::from_raw_parts((gaddr as *const f32).add(r * vocab + v0), v1 - v0) };
                            let mut best = f32::NEG_INFINITY;
                            let mut bi = v0;
                            for (i, &v) in row.iter().enumerate() {
                                if v > best {
                                    best = v;
                                    bi = v0 + i;
                                }
                            }
                            unsafe {
                                *(((laddr as *mut (f32, u32)).add(idx * t + r))) = (best, bi as u32);
                            }
                        }
                    });
                    (0..t)
                        .map(|r| {
                            let mut best = f32::NEG_INFINITY;
                            let mut bi = 0u32;
                            for wi in 0..nt {
                                let (v, id) = local[wi * t + r];
                                if v > best {
                                    best = v;
                                    bi = id;
                                }
                            }
                            bi
                        })
                        .collect()
                }
            };
            let last_logits = if want_last_logits {
                logits_all[(t - 1) * vocab..t * vocab].to_vec()
            } else {
                Vec::new()
            };
            (last_logits, argmax_all)
        } else if !compute_head {
            (Vec::new(), Vec::new())
        } else {
            let last = &cur[(t - 1) * d..t * d];
            ensure_len(&mut h_v, d);
            rmsnorm_vec(last, &self.output_norm, self.config.eps, &mut h_v[..d]);
            let hlast: &[f32] = &h_v[..d];
            match out_logits.as_deref_mut() {
                Some(slot) => {
                    self.token_embd.matvec(hlast, slot, &self.pool);
                    prof_add(7, tp);
                    (Vec::new(), Vec::new())
                }
                None => {
                    let mut logits = vec![0f32; self.config.vocab];
                    self.token_embd.matvec(hlast, &mut logits, &self.pool);
                    prof_add(7, tp);
                    (logits, Vec::new())
                }
            }
        };
        let mut taps_out = std::mem::take(&mut taps_v);
        taps_out.truncate(t * n_tap * d);
        self.ws = ForwardWs {
            cur: cur_v,
            h: h_v,
            op_out: op_out_v,
            bcx: bcx_v,
            y: y_v,
            q: q_v,
            k: k_v,
            v: v_v,
            gate: gate_v,
            attn_out: attn_out_v,
            tmp: tmp_v,
            h2: h2_v,
            gate_f: gate_f_v,
            up_f: up_f_v,
            down: down_v,
            tmp2: tmp2_v,
            taps: Vec::new(),
            hall: hall_v,
            logits_all: logits_all_v,
            gated: gated_v,
            conv_out: conv_out_v,
            rope_cos_full: rope_cos_full_v,
            rope_sin_full: rope_sin_full_v,
            rope_cos_swa: rope_cos_swa_v,
            rope_sin_swa: rope_sin_swa_v,
        };
        ForwardExOut { logits, argmax_all, taps: taps_out, conv_snap }
    }

    /// Token-id prefill; returns logits of the final prompt token.
    pub fn prefill(&mut self, ids: &[u32]) -> Vec<f32> {
        let emb = self.embed_ids(ids);
        self.forward_embeddings(&emb, ids.len())
    }

    /// Decode a single token id; returns logits of that position.
    /// One batched decode step: every sequence in `seqs` advances by one
    /// token (`tokens[b]` is sequence b's token at its current position).
    /// All weight matrices are streamed once for the whole batch (the
    /// multi-token GEMM kernels do the work), so aggregate throughput
    /// scales with batch size until the GEMMs become compute-bound.
    /// Returns logits `[B, vocab]`; each sequence's `pos` advances by 1.
    pub fn forward_batch_step(&mut self, seqs: &mut [SeqState], tokens: &[u32]) -> Vec<f32> {
        let mut logits_out = Vec::new();
        self.forward_batch_step_into(seqs, tokens, &mut logits_out);
        logits_out
    }

    /// Batched decode step writing `[bsz, vocab]` logits into a caller-owned
    /// buffer reused across steps (avoids reallocating and re-faulting a
    /// multi-MB logits Vec on every batched decode step).
    pub fn forward_batch_step_into(&mut self, seqs: &mut [SeqState], tokens: &[u32], logits_out: &mut Vec<f32>) {
        let bsz = seqs.len();
        assert_eq!(tokens.len(), bsz);
        assert!(bsz > 0);
        let d = self.config.n_embd;
        // Take scratch buffers out (same pattern as forward_embeddings_ex).
        let ws = std::mem::take(&mut self.ws);
        let ForwardWs {
            cur: cur_v,
            h: h_v,
            op_out: op_out_v,
            bcx: bcx_v,
            y: y_v,
            q: q_v,
            k: k_v,
            v: v_v,
            gate: gate_v,
            attn_out: attn_out_v,
            tmp: tmp_v,
            h2: h2_v,
            gate_f: gate_f_v,
            up_f: up_f_v,
            down: down_v,
            tmp2: tmp2_v,
            taps: taps_v,
            hall: hall_v,
            logits_all: logits_all_v,
            gated: gated_v,
            conv_out: conv_out_v,
            rope_cos_full: mut rope_cos_full_v,
            rope_sin_full: mut rope_sin_full_v,
            rope_cos_swa: mut rope_cos_swa_v,
            rope_sin_swa: mut rope_sin_swa_v,
        } = ws;
        let mut cur_v = cur_v;
        let mut h_v = h_v;
        let mut op_out_v = op_out_v;
        let mut bcx_v = bcx_v;
        let mut y_v = y_v;
        let mut q_v = q_v;
        let mut k_v = k_v;
        let mut v_v = v_v;
        let mut gate_v = gate_v;
        let mut attn_out_v = attn_out_v;
        let mut tmp_v = tmp_v;
        let mut h2_v = h2_v;
        let mut gate_f_v = gate_f_v;
        let mut up_f_v = up_f_v;
        let mut down_v = down_v;
        let mut tmp2_v = tmp2_v;
        let mut hall_v = hall_v;
        let mut logits_all_v = logits_all_v;
        let mut gated_v = gated_v;
        let mut conv_out_v = conv_out_v;
        ensure_len(&mut cur_v, bsz * d);
        for (b, &tok) in tokens.iter().enumerate() {
            self.embed_token(tok, &mut cur_v[b * d..(b + 1) * d]);
        }
        let cur: &mut [f32] = &mut cur_v[..bsz * d];
        let positions: Vec<usize> = seqs.iter().map(|s| s.pos).collect();
        // Precompute RoPE cos/sin per sequence once for all attention layers.
        ensure_len(&mut rope_cos_full_v, bsz * 32);
        ensure_len(&mut rope_sin_full_v, bsz * 32);
        ensure_len(&mut rope_cos_swa_v, bsz * 64);
        ensure_len(&mut rope_sin_swa_v, bsz * 64);
        for b in 0..bsz {
            let p = positions[b];
            for i in 0..32 {
                let a = p as f32 * self.inv_freq_full[i];
                rope_cos_full_v[b * 32 + i] = a.cos();
                rope_sin_full_v[b * 32 + i] = a.sin();
            }
            for i in 0..64 {
                let a = p as f32 * self.inv_freq_swa[i];
                rope_cos_swa_v[b * 64 + i] = a.cos();
                rope_sin_swa_v[b * 64 + i] = a.sin();
            }
        }
        // See forward_core: previous layer's fused post-FFN add precomputes
        // this layer's pre-norm into `h` when set.
        let mut h_ready = false;
        for li in 0..self.config.n_layer {
            let layer = &self.layers[li];
            ensure_len(&mut h_v, bsz * d);
            let h: &mut [f32] = &mut h_v[..bsz * d];
            if !h_ready {
                rmsnorm_rows_par(cur, bsz, d, &layer.attn_norm, self.config.eps, &mut *h, &self.pool);
            }
            h_ready = false;
            ensure_len(&mut op_out_v, bsz * d);
            let op_out: &mut [f32] = &mut op_out_v[..bsz * d];
            match &layer.op {
                OpWeights::Conv(cw) => {
                    ensure_len(&mut bcx_v, bsz * 3 * d);
                    let bcx: &mut [f32] = &mut bcx_v[..bsz * 3 * d];
                    cw.in_proj.matmul_batch(h, bsz, &mut *bcx, &self.pool);
                    ensure_len(&mut y_v, bsz * d);
                    let y: &mut [f32] = &mut y_v[..bsz * d];
                    let ksize = self.config.l_cache;
                    let km1 = ksize - 1;
                    ensure_len(&mut gated_v, d);
                    ensure_len(&mut conv_out_v, d);
                    for b in 0..bsz {
                        let row = &bcx[b * 3 * d..(b + 1) * 3 * d];
                        let (bb, cc, xx) = (&row[0..d], &row[d..2 * d], &row[2 * d..3 * d]);
                        let gated: &mut [f32] = &mut gated_v[..d];
                        for j in 0..d {
                            gated[j] = bb[j] * xx[j];
                        }
                        let state = seqs[b].conv[li].as_mut().unwrap();
                        let conv_out: &mut [f32] = &mut conv_out_v[..d];
                        conv_depthwise(&state.hist, gated, &cw.conv_w, d, ksize, &mut *conv_out);
                        let ydst = &mut y[b * d..(b + 1) * d];
                        for j in 0..d {
                            ydst[j] = cc[j] * conv_out[j];
                        }
                        state.hist.copy_within(d..km1 * d, 0);
                        state.hist[(km1 - 1) * d..].copy_from_slice(gated);
                    }
                    cw.out_proj.matmul_batch(&*y, bsz, &mut *op_out, &self.pool);
                }
                OpWeights::Attn(aw) => {
                    let nq = self.config.n_head * self.config.head_dim;
                    let nkv = self.config.n_head_kv * self.config.head_dim;
                    let hd = self.config.head_dim;
                    ensure_len(&mut q_v, bsz * nq);
                    ensure_len(&mut k_v, bsz * nkv);
                    ensure_len(&mut v_v, bsz * nkv);
                    ensure_len(&mut gate_v, bsz * self.config.n_head);
                    let q: &mut [f32] = &mut q_v[..bsz * nq];
                    let k: &mut [f32] = &mut k_v[..bsz * nkv];
                    let v: &mut [f32] = &mut v_v[..bsz * nkv];
                    let gate: &mut [f32] = &mut gate_v[..bsz * self.config.n_head];
                    Mat::matmul_many_batch(
                        &[&aw.q_proj, &aw.k_proj, &aw.v_proj, &aw.gate_proj],
                        h,
                        bsz,
                        &mut [&mut q[..], &mut k[..], &mut v[..], &mut gate[..]],
                        &self.pool,
                    );
                    let sliding = layer.kind == LayerKind::Sliding;
                    let nrot = if sliding { 64 } else { 32 };
                    let win = self.config.sliding_window;
                    // Pass 1: per-seq Q/K norm + RoPE, append K/V to each seq cache.
                    for b in 0..bsz {
                        let p = positions[b];
                        let (cs, sn): (&[f32], &[f32]) = if sliding {
                            (&rope_cos_swa_v[b * 64..(b + 1) * 64], &rope_sin_swa_v[b * 64..(b + 1) * 64])
                        } else {
                            (&rope_cos_full_v[b * 32..(b + 1) * 32], &rope_sin_full_v[b * 32..(b + 1) * 32])
                        };
                        rmsnorm_heads8_inplace(
                            &mut q[b * nq..(b + 1) * nq],
                            self.config.n_head,
                            hd,
                            &aw.q_norm,
                            self.config.eps,
                        );
                        for hh in 0..self.config.n_head {
                            let qh = &mut q[b * nq + hh * hd..b * nq + (hh + 1) * hd];
                            apply_rope(qh, cs, sn, nrot, hd);
                        }
                        let cache = seqs[b].kv[li].as_mut().unwrap();
                        let cap = cache.cap;
                        let slot = if sliding { p % cap } else { p };
                        assert!(slot < cap, "batch seq context overflow at pos {p} cap {cap}");
                        rmsnorm_heads8_inplace(
                            &mut k[b * nkv..(b + 1) * nkv],
                            self.config.n_head_kv,
                            hd,
                            &aw.k_norm,
                            self.config.eps,
                        );
                        for hh in 0..self.config.n_head_kv {
                            let kh = &mut k[b * nkv + hh * hd..b * nkv + (hh + 1) * hd];
                            apply_rope(kh, cs, sn, nrot, hd);
                            let kdst = (hh * cap + slot) * hd;
                            cache.k[kdst..kdst + hd].copy_from_slice(kh);
                            let vsrc = &v[b * nkv + hh * hd..b * nkv + (hh + 1) * hd];
                            cache.v[kdst..kdst + hd].copy_from_slice(vsrc);
                        }
                    }
                    // Pass 2: attention parallel over (seq, kv-head) tasks,
                    // strided across workers so sequences with different
                    // context lengths are balanced. Each task computes the nrep
                    // query heads of one KV head, streaming each K/V row once
                    // for the whole GQA group; per-head dot / softmax / axpy
                    // order is unchanged, so results are bit-identical.
                    ensure_len(&mut attn_out_v, bsz * d);
                    let attn_out: &mut [f32] = &mut attn_out_v[..bsz * d];
                    {
                        let nheads = self.config.n_head;
                        let nkv_heads = self.config.n_head_kv;
                        let nrep = nheads / nkv_heads;
                        let scale = 1.0f32 / (hd as f32).sqrt();
                        let max_npos = positions
                            .iter()
                            .map(|&p| if sliding { win.min(p + 1) } else { p + 1 })
                            .max()
                            .unwrap_or(0);
                        let out_addr = attn_out.as_mut_ptr() as usize;
                        let q_ref: &[f32] = q;
                        let gate_ref: &[f32] = gate;
                        let ntasks = bsz * nkv_heads;
                        let nt = self.pool.threads().min(ntasks).max(1);
                        let pool = &self.pool;
                        pool.run(|wid| {
                            if wid >= nt {
                                return;
                            }
                            with_score_scratch(&ATTN_SCORES, nrep * max_npos, |scores| {
                                let mut task = wid;
                                while task < ntasks {
                                let b = task / nkv_heads;
                                let kvh = task % nkv_heads;
                                let p = positions[b];
                                let j0 = if sliding { (p + 1).saturating_sub(win) } else { 0 };
                                let npos = p + 1 - j0;
                                let cache = seqs[b].kv[li].as_ref().unwrap();
                                let cap = cache.cap;
                                let kbase = kvh * cap * hd;
                                let sc_all = &mut scores[..nrep * npos];
                                let kslab = &cache.k[kbase..kbase + cap * hd];
                                let vslab = &cache.v[kbase..kbase + cap * hd];
                                #[cfg(target_arch = "x86_64")]
                                let fused_scores = nrep == 4 && hd % 32 == 0 && crate::kernels::has_avx2();
                                #[cfg(not(target_arch = "x86_64"))]
                                let fused_scores = false;
                                #[cfg(target_arch = "x86_64")]
                                if fused_scores {
                                    unsafe {
                                        crate::kernels::avx2::attn_scores_gqa(
                                            q_ref.as_ptr().add(b * nq + kvh * nrep * hd),
                                            kslab.as_ptr(),
                                            cap,
                                            sliding,
                                            hd,
                                            j0,
                                            p,
                                            scale,
                                            sc_all.as_mut_ptr(),
                                            npos,
                                        );
                                    }
                                }
                                if !fused_scores {
                                    for (idx, j) in (j0..=p).enumerate() {
                                        let kslot = if sliding { j % cap } else { j };
                                        let kj = &kslab[kslot * hd..(kslot + 1) * hd];
                                        for gi in 0..nrep {
                                            let hh = kvh * nrep + gi;
                                            let qh = &q_ref[b * nq + hh * hd..b * nq + (hh + 1) * hd];
                                            sc_all[gi * npos + idx] = dot_f32(qh, kj) * scale;
                                        }
                                    }
                                }
                                for gi in 0..nrep {
                                    crate::kernels::softmax_inplace(&mut sc_all[gi * npos..(gi + 1) * npos]);
                                }
                                let out_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut f32).add(b * d + kvh * nrep * hd),
                                        nrep * hd,
                                    )
                                };
                                gqa_value_accumulate(out_slice, vslab, cap, sliding, j0, p, sc_all, npos, nrep, hd);
                                for gi in 0..nrep {
                                    let hh = kvh * nrep + gi;
                                    let g = sigmoid(gate_ref[b * nheads + hh]);
                                    for x in out_slice[gi * hd..(gi + 1) * hd].iter_mut() {
                                        *x *= g;
                                    }
                                }
                                task += nt;
                            }
                            });
                        });
                    }
                    aw.o_proj.matmul_batch(&attn_out[..bsz * d], bsz, &mut *op_out, &self.pool);
                }
            }
            ensure_len(&mut h2_v, bsz * d);
            let h2: &mut [f32] = &mut h2_v[..bsz * d];
            rmsnorm_add_norm_rows_par(op_out, bsz, d, &layer.post_attn_norm, self.config.eps, &mut *cur, &layer.ffn_norm, &mut *h2, &self.pool);
            let nf = self.config.n_ff;
            ensure_len(&mut gate_f_v, bsz * nf);
            ensure_len(&mut up_f_v, bsz * nf);
            let gate_f: &mut [f32] = &mut gate_f_v[..bsz * nf];
            let up_f: &mut [f32] = &mut up_f_v[..bsz * nf];
            Mat::matmul_many_batch(
                &[&layer.ffn_gate, &layer.ffn_up],
                h2,
                bsz,
                &mut [&mut gate_f[..], &mut up_f[..]],
                &self.pool,
            );
            crate::kernels::silu_mul_par(&mut *gate_f, up_f, &self.pool);
            ensure_len(&mut down_v, bsz * d);
            let down: &mut [f32] = &mut down_v[..bsz * d];
            layer.ffn_down.matmul_batch(gate_f, bsz, &mut *down, &self.pool);
            if li + 1 < self.config.n_layer {
                ensure_len(&mut h_v, bsz * d);
                rmsnorm_add_norm_rows_par(down, bsz, d, &layer.post_ffn_norm, self.config.eps, &mut *cur, &self.layers[li + 1].attn_norm, &mut h_v[..bsz * d], &self.pool);
                h_ready = true;
            } else {
                rmsnorm_add_rows_par(down, bsz, d, &layer.post_ffn_norm, self.config.eps, &mut *cur, &self.pool);
            }
        }
        for seq in seqs.iter_mut() {
            seq.pos += 1;
        }
        ensure_len(&mut hall_v, bsz * d);
        let hall: &mut [f32] = &mut hall_v[..bsz * d];
        rmsnorm_rows_par(cur, bsz, d, &self.output_norm, self.config.eps, &mut *hall, &self.pool);
        let vocab = self.config.vocab;
        let need = bsz * vocab;
        if logits_out.len() != need {
            logits_out.resize(need, 0.0);
        }
        let logits_all: &mut [f32] = &mut logits_out[..need];
        self.token_embd.matmul_batch(hall, bsz, &mut *logits_all, &self.pool);
        let _ = &logits_all_v;
        self.ws = ForwardWs {
            cur: cur_v,
            h: h_v,
            op_out: op_out_v,
            bcx: bcx_v,
            y: y_v,
            q: q_v,
            k: k_v,
            v: v_v,
            gate: gate_v,
            attn_out: attn_out_v,
            tmp: tmp_v,
            h2: h2_v,
            gate_f: gate_f_v,
            up_f: up_f_v,
            down: down_v,
            tmp2: tmp2_v,
            taps: taps_v,
            hall: hall_v,
            logits_all: logits_all_v,
            gated: gated_v,
            conv_out: conv_out_v,
            rope_cos_full: rope_cos_full_v,
            rope_sin_full: rope_sin_full_v,
            rope_cos_swa: rope_cos_swa_v,
            rope_sin_swa: rope_sin_swa_v,
        };
    }

    pub fn decode_one(&mut self, id: u32) -> Vec<f32> {
        let mut logits = Vec::new();
        self.decode_one_into(id, &mut logits);
        logits
    }

    /// Single-token decode writing logits into a caller-owned buffer that is
    /// resized once to `vocab` and reused across tokens (no per-token
    /// embedding/hlast/logits allocations).
    pub fn decode_one_into(&mut self, id: u32, logits: &mut Vec<f32>) {
        let d = self.config.n_embd;
        EMB_SCRATCH.with(|cell| {
            let mut emb = cell.borrow_mut();
            if emb.len() < d {
                emb.resize(d, 0.0);
            }
            self.embed_token(id, &mut emb[..d]);
            self.forward_embeddings_into(&emb[..d], 1, logits);
        });
    }
}

thread_local! {
    /// Per-thread softmax-score scratch for single-token decode attention,
    /// reused across layers/tokens (at 32k ctx a 4-head group is 512 KB; a
    /// fresh Vec per layer would mmap/fault repeatedly).
    static ATTN_DECODE_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread score scratch for prefill / batched attention workers
    /// (reused across layers and forward calls; at long context an 8-query
    /// score block is megabytes per prefill).
    static ATTN_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static ATTN_SCORES8: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread halo scratch for the fused shortconv phases (the few
    /// gated rows a worker's conv rows read from the previous worker).
    static SHORTCONV_HALO: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread embedding scratch for single-token decode.
    static EMB_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn with_score_scratch(
    key: &'static std::thread::LocalKey<std::cell::RefCell<Vec<f32>>>,
    need: usize,
    f: impl FnOnce(&mut [f32]),
) {
    key.with(|cell| {
        let mut v = cell.borrow_mut();
        if v.len() < need {
            v.resize(need, 0.0);
        }
        f(&mut v[..need]);
    });
}

/// Accumulate `out[gi*hd..(gi+1)*hd] += scores[gi*npos+idx] * vj` for all
/// `gi in 0..ng`. The common ng==4 case updates all four heads from one V
/// load with the same per-element mul+add order as `axpy_f32` (bit-exact).
#[inline]
fn gqa_axpy_heads(out: &mut [f32], vj: &[f32], scores: &[f32], npos: usize, idx: usize, ng: usize, hd: usize) {
    #[cfg(target_arch = "x86_64")]
    if ng == 4 && hd % 8 == 0 && crate::kernels::has_avx2() {
        unsafe {
            use std::arch::x86_64::*;
            let o = out.as_mut_ptr();
            let w0 = _mm256_set1_ps(*scores.get_unchecked(idx));
            let w1 = _mm256_set1_ps(*scores.get_unchecked(npos + idx));
            let w2 = _mm256_set1_ps(*scores.get_unchecked(2 * npos + idx));
            let w3 = _mm256_set1_ps(*scores.get_unchecked(3 * npos + idx));
            let vp = vj.as_ptr();
            let mut c = 0usize;
            while c + 8 <= hd {
                let vv = _mm256_loadu_ps(vp.add(c));
                let p0 = o.add(c);
                let p1 = o.add(hd + c);
                let p2 = o.add(2 * hd + c);
                let p3 = o.add(3 * hd + c);
                _mm256_storeu_ps(p0, _mm256_add_ps(_mm256_loadu_ps(p0), _mm256_mul_ps(w0, vv)));
                _mm256_storeu_ps(p1, _mm256_add_ps(_mm256_loadu_ps(p1), _mm256_mul_ps(w1, vv)));
                _mm256_storeu_ps(p2, _mm256_add_ps(_mm256_loadu_ps(p2), _mm256_mul_ps(w2, vv)));
                _mm256_storeu_ps(p3, _mm256_add_ps(_mm256_loadu_ps(p3), _mm256_mul_ps(w3, vv)));
                c += 8;
            }
            return;
        }
    }
    for gi in 0..ng {
        let w = scores[gi * npos + idx];
        axpy_f32(&mut out[gi * hd..(gi + 1) * hd], vj, w);
    }
}

/// Accumulate `out[gi*hd..(gi+1)*hd] += sum_idx scores[gi*npos+idx] * V[idx]`
/// for all `gi in 0..ng`, streaming each V row once in position order (same
/// per-element mul+add order as the per-position `axpy_f32` loop; bit-exact).
/// The 4-head AVX2 path processes all four query heads of a GQA group
/// together, two 8-float column chunks at a time, into registers held across
/// a 64-position tile (32 KB of V at hd=128, L1-resident; score broadcasts
/// and V cache-line loads are shared across all 4 heads; out is
/// loaded/stored once per tile). The 64-position tile measured ~10% faster
/// than 256 at ctx 1024-8192 in `gqa_values_long_microbench`.
fn gqa_value_accumulate(
    out: &mut [f32],
    vslab: &[f32],
    cap: usize,
    sliding: bool,
    j0: usize,
    p: usize,
    scores: &[f32],
    npos: usize,
    ng: usize,
    hd: usize,
) {
    gqa_value_accumulate_jt(out, vslab, cap, sliding, j0, p, scores, npos, ng, hd, 64)
}

#[allow(clippy::too_many_arguments)]
fn gqa_value_accumulate_jt(
    out: &mut [f32],
    vslab: &[f32],
    cap: usize,
    sliding: bool,
    j0: usize,
    p: usize,
    scores: &[f32],
    npos: usize,
    ng: usize,
    hd: usize,
    jt_tile: usize,
) {
    debug_assert_eq!(vslab.len(), cap * hd);
    debug_assert!(p + 1 >= j0 && p + 1 - j0 == npos);
    #[cfg(target_arch = "x86_64")]
    if ng == 4 && hd % 16 == 0 && crate::kernels::has_avx2() {
        unsafe {
            use std::arch::x86_64::*;
            let o = out.as_mut_ptr();
            let vp = vslab.as_ptr();
            let sc = scores.as_ptr();
            let s0 = sc;
            let s1 = sc.add(npos);
            let s2 = sc.add(2 * npos);
            let s3 = sc.add(3 * npos);
            let jt_cap = jt_tile.max(1);
            let mut jb = 0usize;
            let mut first = true;
            while jb < npos {
                let je = (jb + jt_cap).min(npos);
                let jstart = j0 + jb;
                let slot_tile = if sliding {
                    if jstart < cap { jstart } else { jstart % cap }
                } else {
                    jstart
                };
                let mut cp = 0usize;
                while cp + 16 <= hd {
                    let o0 = o.add(cp);
                    let o1 = o.add(hd + cp);
                    let o2 = o.add(2 * hd + cp);
                    let o3 = o.add(3 * hd + cp);
                    let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) = if first {
                        (
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        )
                    } else {
                        (
                            _mm256_loadu_ps(o0),
                            _mm256_loadu_ps(o0.add(8)),
                            _mm256_loadu_ps(o1),
                            _mm256_loadu_ps(o1.add(8)),
                            _mm256_loadu_ps(o2),
                            _mm256_loadu_ps(o2.add(8)),
                            _mm256_loadu_ps(o3),
                            _mm256_loadu_ps(o3.add(8)),
                        )
                    };
                    let mut vslot = slot_tile;
                    let mut idx = jb;
                    while idx < je {
                        let vv0 = _mm256_loadu_ps(vp.add(vslot * hd + cp));
                        let vv1 = _mm256_loadu_ps(vp.add(vslot * hd + cp + 8));
                        let w0 = _mm256_set1_ps(*s0.add(idx));
                        let w1 = _mm256_set1_ps(*s1.add(idx));
                        let w2 = _mm256_set1_ps(*s2.add(idx));
                        let w3 = _mm256_set1_ps(*s3.add(idx));
                        a00 = _mm256_add_ps(a00, _mm256_mul_ps(w0, vv0));
                        a01 = _mm256_add_ps(a01, _mm256_mul_ps(w0, vv1));
                        a10 = _mm256_add_ps(a10, _mm256_mul_ps(w1, vv0));
                        a11 = _mm256_add_ps(a11, _mm256_mul_ps(w1, vv1));
                        a20 = _mm256_add_ps(a20, _mm256_mul_ps(w2, vv0));
                        a21 = _mm256_add_ps(a21, _mm256_mul_ps(w2, vv1));
                        a30 = _mm256_add_ps(a30, _mm256_mul_ps(w3, vv0));
                        a31 = _mm256_add_ps(a31, _mm256_mul_ps(w3, vv1));
                        idx += 1;
                        vslot += 1;
                        if sliding && vslot == cap {
                            vslot = 0;
                        }
                    }
                    _mm256_storeu_ps(o0, a00);
                    _mm256_storeu_ps(o0.add(8), a01);
                    _mm256_storeu_ps(o1, a10);
                    _mm256_storeu_ps(o1.add(8), a11);
                    _mm256_storeu_ps(o2, a20);
                    _mm256_storeu_ps(o2.add(8), a21);
                    _mm256_storeu_ps(o3, a30);
                    _mm256_storeu_ps(o3.add(8), a31);
                    cp += 16;
                }
                first = false;
                jb = je;
            }
            return;
        }
    }
    for x in out.iter_mut() {
        *x = 0.0;
    }
    let mut vslot = if sliding {
        if j0 < cap {
            j0
        } else {
            j0 % cap
        }
    } else {
        j0
    };
    for idx in 0..npos {
        let vj = &vslab[vslot * hd..(vslot + 1) * hd];
        gqa_axpy_heads(out, vj, scores, npos, idx, ng, hd);
        vslot += 1;
        if sliding && vslot == cap {
            vslot = 0;
        }
    }
}

/// Single-token decode attention for query heads `h0..h1` sharing KV head
/// `kvh`: streams each K/V row once and applies it to every query head in the
/// group. Per-head dot/softmax/axpy order is unchanged, so outputs are
/// identical to the per-head loop; only KV cache traffic drops (by up to the
/// GQA group size, 4x here).
fn attention_decode_gqa(
    q: &[f32],
    gate: &[f32],
    cache: &KvCache,
    kvh: usize,
    h0: usize,
    h1: usize,
    p: usize,
    j0: usize,
    sliding: bool,
    scale: f32,
    hd: usize,
    out: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let ng = h1 - h0;
    let npos = p + 1 - j0;
    let cap = cache.cap;
    let kbase = kvh * cap * hd;
    let need = ng * npos;
    if scores.len() < need {
        scores.resize(need, 0.0);
    }
    let kslab = &cache.k[kbase..kbase + cap * hd];
    let vslab = &cache.v[kbase..kbase + cap * hd];
    // Fused 4-head AVX2 scores: one K load per 4 query heads, bit-identical
    // to the per-head `dot_f32` loop below (same 32-wide accumulation tree).
    #[cfg(target_arch = "x86_64")]
    let fused_scores = ng == 4 && hd % 32 == 0 && crate::kernels::has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let fused_scores = false;
    #[cfg(target_arch = "x86_64")]
    if fused_scores {
        unsafe {
            crate::kernels::avx2::attn_scores_gqa(
                q.as_ptr().add(h0 * hd),
                kslab.as_ptr(),
                cap,
                sliding,
                hd,
                j0,
                p,
                scale,
                scores.as_mut_ptr(),
                npos,
            );
        }
    }
    if !fused_scores {
        for (idx, j) in (j0..=p).enumerate() {
            let kslot = j % cap;
            let kj = &kslab[kslot * hd..(kslot + 1) * hd];
            for gi in 0..ng {
                let hh = h0 + gi;
                let qh = &q[hh * hd..(hh + 1) * hd];
                scores[gi * npos + idx] = dot_f32(qh, kj) * scale;
            }
        }
    }
    for gi in 0..ng {
        crate::kernels::softmax_inplace(&mut scores[gi * npos..(gi + 1) * npos]);
    }
    gqa_value_accumulate(out, vslab, cap, sliding, j0, p, scores, npos, ng, hd);
    for gi in 0..ng {
        let hh = h0 + gi;
        let g = sigmoid(gate[hh]);
        for x in out[gi * hd..(gi + 1) * hd].iter_mut() {
            *x *= g;
        }
    }
}

/// Prefill attention for query rows `t0..t1` and heads `h_lo..h_hi` that did
/// not fill an 8-query blocked block (the `t % 8` tail, small-`t` forwards,
/// and the no-blocked fallback). When `use_gqa` is set and a worker owns a
/// whole 4-head GQA group, the group goes through `attention_decode_gqa`
/// (each K/V row streamed once for all four heads, register-tiled values);
/// partially owned groups use the per-head scalar loop. Both paths execute
/// the identical per-head arithmetic as the original scalar tail --
/// `dot_f32` scores, `softmax_inplace`, per-position `axpy_f32` mul+add in
/// position order, then the sigmoid gate -- so outputs are bit-identical;
/// only loop order over independent queries/heads and KV traffic change.
/// `out_addr` is the base of the full `t * d` attention output; callers
/// partition (row x head) rectangles disjointly across workers.
#[allow(clippy::too_many_arguments)]
fn attn_tail_range(
    q: &[f32],
    gate: &[f32],
    cache: &KvCache,
    nq: usize,
    d: usize,
    nheads: usize,
    nrep: usize,
    hd: usize,
    start: usize,
    t0: usize,
    t1: usize,
    h_lo: usize,
    h_hi: usize,
    sliding: bool,
    win: usize,
    scale: f32,
    out_addr: usize,
    scores: &mut [f32],
    use_gqa: bool,
) {
    let cap = cache.cap;
    let nkv_heads = nheads / nrep;
    for kvh in 0..nkv_heads {
        let gh0 = kvh * nrep;
        let gh1 = gh0 + nrep;
        if gh1 <= h_lo || gh0 >= h_hi {
            continue;
        }
        if use_gqa && gh0 >= h_lo && gh1 <= h_hi {
            ATTN_DECODE_SCORES.with(|cell| {
                let mut sc = cell.borrow_mut();
                for ti in t0..t1 {
                    let p = start + ti;
                    let j0 = if sliding { (p + 1).saturating_sub(win) } else { 0 };
                    let out = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut f32).add(ti * d + gh0 * hd), nrep * hd) };
                    attention_decode_gqa(&q[ti * nq..(ti + 1) * nq], &gate[ti * nheads..(ti + 1) * nheads], cache, kvh, gh0, gh1, p, j0, sliding, scale, hd, out, &mut sc);
                }
            });
            continue;
        }
        let lo = gh0.max(h_lo);
        let hi = gh1.min(h_hi);
        let kbase = kvh * cap * hd;
        for hh in lo..hi {
            for ti in t0..t1 {
                let p = start + ti;
                let j0 = if sliding { (p + 1).saturating_sub(win) } else { 0 };
                let npos = p + 1 - j0;
                let qh = &q[ti * nq + hh * hd..ti * nq + (hh + 1) * hd];
                let sc = &mut scores[..npos];
                for (idx, j) in (j0..=p).enumerate() {
                    let kslot = if sliding { j % cap } else { j };
                    let kj = &cache.k[kbase + kslot * hd..kbase + (kslot + 1) * hd];
                    sc[idx] = dot_f32(qh, kj) * scale;
                }
                crate::kernels::softmax_inplace(sc);
                let outh = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut f32).add(ti * d + hh * hd), hd) };
                for x in outh.iter_mut() {
                    *x = 0.0;
                }
                for (idx, j) in (j0..=p).enumerate() {
                    let w = sc[idx];
                    let vslot = if sliding { j % cap } else { j };
                    let vj = &cache.v[kbase + vslot * hd..kbase + (vslot + 1) * hd];
                    axpy_f32(outh, vj, w);
                }
                let g = sigmoid(gate[ti * nheads + hh]);
                for x in outh.iter_mut() {
                    *x *= g;
                }
            }
        }
    }
}

/// Prefill short convolution over `t` rows in one shot: phase A computes
/// gated rows `b * x`, phase B runs the causal depthwise conv per output row
/// (independent across tokens given the gated rows and starting history),
/// and the history is advanced by `t` rows. Exact same per-element arithmetic
/// order as the sequential per-token loop (`conv_depthwise` + history shift), so
/// outputs and final history are bit-identical; rows and channels are
/// parallelized across the pool. For `t >= 48` both phases run in a single
/// pool region: each worker recomputes its `km1` halo gated rows into
/// thread-local scratch (identical b*x values) instead of needing a
/// barrier between the phases (measured -9% at t=16 but +9% at t=48, hence
/// the gate; see `conv_fused` below).
fn shortconv_prefill(
    bcx: &[f32],
    t: usize,
    d: usize,
    conv_w: &[f32],
    ksize: usize,
    hist: &mut [f32],
    gated: &mut [f32],
    y: &mut [f32],
    pool: &Pool,
) {
    let km1 = ksize - 1;
    debug_assert_eq!(hist.len(), km1 * d);
    debug_assert_eq!(gated.len(), t * d);
    debug_assert_eq!(y.len(), t * d);
    debug_assert_eq!(bcx.len(), t * 3 * d);
    debug_assert_eq!(conv_w.len(), ksize * d);
    let nt = pool.threads();
    let use_par = t >= 16 && nt > 1;
    let tp = use_par.then(|| nt.min(t));
    // The single-region fused phases below recompute `km1` halo gated rows
    // per worker instead of paying a second barrier. Interleaved A/B
    // (4 threads, same binary, runtime toggles) measured this at -9%
    // prefill tok/s for t=16 (worker row range 4 < km1 halo) but +9% at
    // t=48 and neutral at t=512, so fuse only from t=48 up and keep the
    // original two-phase parallel path below that.
    let conv_fused = tp.is_some() && t >= 48;
    // Phase A: gated = b * x.
    {
        let gaddr = gated.as_mut_ptr() as usize;
        let baddr = bcx.as_ptr() as usize;
        let do_gated = |t0: usize, t1: usize| {
            for ti in t0..t1 {
                unsafe {
                    let g = std::slice::from_raw_parts_mut((gaddr as *mut f32).add(ti * d), d);
                    let row = std::slice::from_raw_parts((baddr as *const f32).add(ti * 3 * d), 3 * d);
                    let b = &row[0..d];
                    let x = &row[2 * d..3 * d];
                    for j in 0..d {
                        g[j] = b[j] * x[j];
                    }
                }
            }
        };
        // Parallel fused path computes gated rows inside the single combined
        // pool region in Phase B below; unfused/serial paths compute here.
        if tp.is_none() {
            do_gated(0, t);
        } else if !conv_fused {
            let nt = tp.unwrap();
            pool.run(|wid| {
                if wid >= nt {
                    return;
                }
                let (a, b) = crate::pool::split_range(t, nt, wid);
                do_gated(a, b);
            });
        }
    }
    // Phase B: causal depthwise conv over [hist ++ gated] then multiply by c.
    // Per-row loop (see `shortconv_phase_b_row`); wave-4 tried row/channel
    // tiled variants with register accumulators here and they were
    // consistently slower (profile conv_loop ~50ms vs ~35ms at t=512), so
    // the original streaming loop stays. Details: README wave-4 shortconv.
    {
        let hist_addr = hist.as_ptr() as usize;
        let gaddr = gated.as_ptr() as usize;
        let baddr = bcx.as_ptr() as usize;
        let yaddr = y.as_mut_ptr() as usize;
        let w_addr = conv_w.as_ptr() as usize;
        let do_conv = |t0: usize, t1: usize| {
            for ti in t0..t1 {
                shortconv_phase_b_row(ti, d, km1, hist_addr, gaddr, baddr, yaddr, w_addr);
            }
        };
        if conv_fused {
            let nt = tp.unwrap();
            // Single pool region for phases A+B: each worker computes its
            // owned gated rows (into `gated`) plus the `km1` halo rows its
            // conv rows read from the previous worker's range (conv row
            // `ti` reads gated rows `ti-km1..ti-1` when `ti >= km1`; into a
            // per-thread scratch; same b*x values bit-for-bit), then runs
            // the conv for its rows. Saves one fork-join barrier per conv
            // layer; per-element arithmetic order is unchanged.
            let halo_rows = km1;
            let gaddr_mut = gated.as_mut_ptr() as usize;
            pool.run(|wid| {
                if wid >= nt {
                    return;
                }
                let (a, b) = crate::pool::split_range(t, nt, wid);
                let halo_start = a.saturating_sub(halo_rows);
                with_score_scratch(&SHORTCONV_HALO, halo_rows * d, |scratch| {
                    let saddr = scratch.as_mut_ptr() as usize;
                    for r in halo_start..a {
                        unsafe {
                            let g = std::slice::from_raw_parts_mut((saddr as *mut f32).add((r - halo_start) * d), d);
                            let row = std::slice::from_raw_parts((baddr as *const f32).add(r * 3 * d), 3 * d);
                            let bb = &row[0..d];
                            let x = &row[2 * d..3 * d];
                            for j in 0..d {
                                g[j] = bb[j] * x[j];
                            }
                        }
                    }
                    for ti in a..b {
                        unsafe {
                            let g = std::slice::from_raw_parts_mut((gaddr_mut as *mut f32).add(ti * d), d);
                            let row = std::slice::from_raw_parts((baddr as *const f32).add(ti * 3 * d), 3 * d);
                            let bb = &row[0..d];
                            let x = &row[2 * d..3 * d];
                            for j in 0..d {
                                g[j] = bb[j] * x[j];
                            }
                        }
                    }
                    for ti in a..b {
                        unsafe {
                            let ydst = std::slice::from_raw_parts_mut((yaddr as *mut f32).add(ti * d), d);
                            for j in 0..d {
                                ydst[j] = 0.0;
                            }
                            for k in 0..km1 {
                                let s = ti + k;
                                let xptr = if s < km1 {
                                    (hist_addr as *const f32).add(s * d)
                                } else {
                                    let r = s - km1;
                                    if r >= a {
                                        (gaddr as *const f32).add(r * d)
                                    } else {
                                        (saddr as *const f32).add((r - halo_start) * d)
                                    }
                                };
                                let w = std::slice::from_raw_parts((w_addr as *const f32).add(k * d), d);
                                let x = std::slice::from_raw_parts(xptr, d);
                                for j in 0..d {
                                    ydst[j] += x[j] * w[j];
                                }
                            }
                            {
                                let w = std::slice::from_raw_parts((w_addr as *const f32).add(km1 * d), d);
                                let x = std::slice::from_raw_parts((gaddr as *const f32).add(ti * d), d);
                                for j in 0..d {
                                    ydst[j] += x[j] * w[j];
                                }
                            }
                            let c = std::slice::from_raw_parts((baddr as *const f32).add(ti * 3 * d + d), d);
                            for j in 0..d {
                                ydst[j] = c[j] * ydst[j];
                            }
                        }
                    }
                });
            });
        } else if let Some(nt) = tp {
            pool.run(|wid| {
                if wid >= nt {
                    return;
                }
                let (a, b) = crate::pool::split_range(t, nt, wid);
                do_conv(a, b);
            });
        } else {
            do_conv(0, t);
        }
    }
    // Advance history: final km1 rows of [hist ++ gated].
    if t >= km1 {
        hist.copy_from_slice(&gated[(t - km1) * d..t * d]);
    } else {
        hist.copy_within(t * d..km1 * d, 0);
        hist[(km1 - t) * d..].copy_from_slice(&gated[..t * d]);
    }
}

/// Phase B for a single output row: the original per-row loop (zero the
/// accumulator row, then for each tap `acc += x * w`, then `acc = c * acc`).
/// This is the production Phase B body for every row (see `shortconv_prefill`).
#[inline]
fn shortconv_phase_b_row(
    ti: usize,
    d: usize,
    km1: usize,
    hist_addr: usize,
    gated_addr: usize,
    bcx_addr: usize,
    y_addr: usize,
    w_addr: usize,
) {
    unsafe {
        let ydst = std::slice::from_raw_parts_mut((y_addr as *mut f32).add(ti * d), d);
        for j in 0..d {
            ydst[j] = 0.0;
        }
        for k in 0..km1 {
            let s = ti + k;
            let xptr = if s < km1 {
                (hist_addr as *const f32).add(s * d)
            } else {
                (gated_addr as *const f32).add((s - km1) * d)
            };
            let w = std::slice::from_raw_parts((w_addr as *const f32).add(k * d), d);
            let x = std::slice::from_raw_parts(xptr, d);
            for j in 0..d {
                ydst[j] += x[j] * w[j];
            }
        }
        {
            let w = std::slice::from_raw_parts((w_addr as *const f32).add(km1 * d), d);
            let x = std::slice::from_raw_parts((gated_addr as *const f32).add(ti * d), d);
            for j in 0..d {
                ydst[j] += x[j] * w[j];
            }
        }
        let c = std::slice::from_raw_parts((bcx_addr as *const f32).add(ti * 3 * d + d), d);
        for j in 0..d {
            ydst[j] = c[j] * ydst[j];
        }
    }
}

/// Wave-4 experiment (test-only): Phase B for exactly `TILE` consecutive
/// output rows over one `CB`-channel tiling of the full width, with
/// accumulators in a fixed-size local array and each tap's weight block
/// loaded once per tile. Per-element arithmetic is exactly the per-row
/// loop's, so output is bit-identical, but the ignored microbench
/// `shortconv_phase_b_microbench` measured every tile shape slower than
/// `shortconv_phase_b_row` (best tiled 1045us vs 691us per call at
/// t=512/d=2048/4 threads; in-situ conv_loop ~50ms vs ~35ms), so this is
/// kept only as a harness for future attempts. See README wave-4 shortconv.
#[cfg(test)]
fn shortconv_phase_b_tiled<const TILE: usize, const CB: usize>(
    t0: usize,
    d: usize,
    km1: usize,
    hist_addr: usize,
    gated_addr: usize,
    bcx_addr: usize,
    y_addr: usize,
    w_addr: usize,
) {
    debug_assert_eq!(d % CB, 0);
    unsafe {
        for cb in (0..d).step_by(CB) {
            let mut acc = [[0f32; CB]; TILE];
            for k in 0..km1 {
                let mut wblk = [0f32; CB];
                let wsrc = (w_addr as *const f32).add(k * d + cb);
                for j in 0..CB {
                    wblk[j] = *wsrc.add(j);
                }
                for tt in 0..TILE {
                    let ti = t0 + tt;
                    let s = ti + k;
                    let xptr = if s < km1 {
                        (hist_addr as *const f32).add(s * d + cb)
                    } else {
                        (gated_addr as *const f32).add((s - km1) * d + cb)
                    };
                    for j in 0..CB {
                        acc[tt][j] += (*xptr.add(j)) * wblk[j];
                    }
                }
            }
            {
                let mut wblk = [0f32; CB];
                let wsrc = (w_addr as *const f32).add(km1 * d + cb);
                for j in 0..CB {
                    wblk[j] = *wsrc.add(j);
                }
                for tt in 0..TILE {
                    let ti = t0 + tt;
                    let xptr = (gated_addr as *const f32).add(ti * d + cb);
                    for j in 0..CB {
                        acc[tt][j] += (*xptr.add(j)) * wblk[j];
                    }
                }
            }
            for tt in 0..TILE {
                let ti = t0 + tt;
                let yptr = (y_addr as *mut f32).add(ti * d + cb);
                let cptr = (bcx_addr as *const f32).add(ti * 3 * d + d + cb);
                for j in 0..CB {
                    *yptr.add(j) = (*cptr.add(j)) * acc[tt][j];
                }
            }
        }
    }
}

/// out[d] = sum_{k=0..K-1} w_t[k][d] * window[k][d], where window is
/// [hist[0..K-1], current].
fn conv_depthwise(hist: &[f32], cur: &[f32], w_t: &[f32], d: usize, ksize: usize, out: &mut [f32]) {
    debug_assert_eq!(hist.len(), (ksize - 1) * d);
    debug_assert_eq!(w_t.len(), ksize * d);
    // k = 0..ksize-1 read history rows, k = ksize-1 reads current
    for j in 0..d {
        out[j] = 0.0;
    }
    let km1 = ksize - 1;
    for k in 0..km1 {
        let x = &hist[k * d..(k + 1) * d];
        let w = &w_t[k * d..(k + 1) * d];
        for j in 0..d {
            out[j] += x[j] * w[j];
        }
    }
    let w = &w_t[km1 * d..ksize * d];
    for j in 0..d {
        out[j] += cur[j] * w[j];
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    // LLVM auto-vectorizes this with AVX2+FMA under target-cpu=native.
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += *y;
    }
}

fn add_inplace_par(a: &mut [f32], b: &[f32], pool: &Pool) {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let nt = pool.threads();
    if nt <= 1 || n < 65536 {
        add_inplace(a, b);
        return;
    }
    let aaddr = a.as_mut_ptr() as usize;
    let baddr = b.as_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (s, e) = crate::pool::split_range(n, nt, idx);
        unsafe {
            let dst = std::slice::from_raw_parts_mut((aaddr as *mut f32).add(s), e - s);
            let src = std::slice::from_raw_parts((baddr as *const f32).add(s), e - s);
            add_inplace(dst, src);
        }
    });
}

fn apply_rope(v: &mut [f32], cos: &[f32], sin: &[f32], nrot: usize, head_dim: usize) {
    let half = head_dim / 2;
    for i in 0..nrot {
        let a = v[i];
        let b = v[i + half];
        v[i] = a * cos[i] - b * sin[i];
        v[i + half] = b * cos[i] + a * sin[i];
    }
}

pub fn rmsnorm_vec(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

pub fn rmsnorm_vec_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * w[i];
    }
}


/// Precompute RoPE cos/sin tables for positions `start..start+t` once per
/// forward: `*_full` holds 32 rotated pairs per token, `*_swa` 64 pairs.
/// Parallelized over positions for prefill; identical libm calls per
/// coefficient as computing them inside each attention layer.
fn fill_rope_tables(
    start: usize,
    t: usize,
    inv_full: &[f32; 64],
    inv_swa: &[f32; 64],
    cos_f: &mut [f32],
    sin_f: &mut [f32],
    cos_s: &mut [f32],
    sin_s: &mut [f32],
    pool: &Pool,
) {
    let cf = cos_f.as_mut_ptr() as usize;
    let sf = sin_f.as_mut_ptr() as usize;
    let cs = cos_s.as_mut_ptr() as usize;
    let ss = sin_s.as_mut_ptr() as usize;
    let do_range = |t0: usize, t1: usize| {
        for ti in t0..t1 {
            let p = start + ti;
            unsafe {
                let cfp = (cf as *mut f32).add(ti * 32);
                let sfp = (sf as *mut f32).add(ti * 32);
                let csp = (cs as *mut f32).add(ti * 64);
                let ssp = (ss as *mut f32).add(ti * 64);
                for i in 0..32 {
                    let a = p as f32 * inv_full[i];
                    *cfp.add(i) = a.cos();
                    *sfp.add(i) = a.sin();
                }
                for i in 0..64 {
                    let a = p as f32 * inv_swa[i];
                    *csp.add(i) = a.cos();
                    *ssp.add(i) = a.sin();
                }
            }
        }
    };
    if t >= 16 && pool.threads() > 1 {
        let nt = pool.threads().min(t);
        pool.run(|wid| {
            if wid >= nt {
                return;
            }
            let (a, b) = crate::pool::split_range(t, nt, wid);
            do_range(a, b);
        });
    } else {
        do_range(0, t);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose8x8_ps(r: [std::arch::x86_64::__m256; 8]) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let tt0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let tt1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let tt2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let tt3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let tt4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let tt5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let tt6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let tt7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
    [
        _mm256_permute2f128_ps::<0x20>(tt0, tt4),
        _mm256_permute2f128_ps::<0x20>(tt1, tt5),
        _mm256_permute2f128_ps::<0x20>(tt2, tt6),
        _mm256_permute2f128_ps::<0x20>(tt3, tt7),
        _mm256_permute2f128_ps::<0x31>(tt0, tt4),
        _mm256_permute2f128_ps::<0x31>(tt1, tt5),
        _mm256_permute2f128_ps::<0x31>(tt2, tt6),
        _mm256_permute2f128_ps::<0x31>(tt3, tt7),
    ]
}

/// 1 / sqrt(mean(x^2) + eps) for 8 rows at once: each AVX2 lane holds one
/// row and accumulates `ss += v*v` in the same element order as the scalar
/// rmsnorm, using mul+add (no FMA) so the result is bit-identical.
/// Requires `d % 8 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm8_inv(base: *const f32, stride: usize, d: usize, eps: f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    debug_assert_eq!(d % 8, 0);
    let mut acc = _mm256_setzero_ps();
    let mut c = 0usize;
    while c < d {
        let cols = transpose8x8_ps([
            _mm256_loadu_ps(base.add(c)),
            _mm256_loadu_ps(base.add(stride + c)),
            _mm256_loadu_ps(base.add(2 * stride + c)),
            _mm256_loadu_ps(base.add(3 * stride + c)),
            _mm256_loadu_ps(base.add(4 * stride + c)),
            _mm256_loadu_ps(base.add(5 * stride + c)),
            _mm256_loadu_ps(base.add(6 * stride + c)),
            _mm256_loadu_ps(base.add(7 * stride + c)),
        ]);
        for &col in cols.iter() {
            acc = _mm256_add_ps(acc, _mm256_mul_ps(col, col));
        }
        c += 8;
    }
    let nv = _mm256_set1_ps(d as f32);
    let epsv = _mm256_set1_ps(eps);
    let one = _mm256_set1_ps(1.0);
    _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_add_ps(_mm256_div_ps(acc, nv), epsv)))
}

/// out = (x * inv) * w for 8 rows; `inv` holds one inverse-RMS lane per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm8_apply_out(
    x: *const f32,
    out: *mut f32,
    stride: usize,
    d: usize,
    w: *const f32,
    inv: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let mut invs = [0f32; 8];
    _mm256_storeu_ps(invs.as_mut_ptr(), inv);
    for r in 0..8 {
        let iv = _mm256_set1_ps(invs[r]);
        let xr = x.add(r * stride);
        let or = out.add(r * stride);
        let mut i = 0usize;
        while i + 8 <= d {
            let xv = _mm256_loadu_ps(xr.add(i));
            let wv = _mm256_loadu_ps(w.add(i));
            let yv = _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv);
            _mm256_storeu_ps(or.add(i), yv);
            i += 8;
        }
        while i < d {
            let v = *xr.add(i);
            *or.add(i) = v * invs[r] * *w.add(i);
            i += 1;
        }
    }
}

/// cur += (x * inv) * w for 8 rows; identical rounding to computing the
/// normed row into a scratch buffer and adding it to `cur`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm8_apply_add(
    x: *const f32,
    cur: *mut f32,
    stride: usize,
    d: usize,
    w: *const f32,
    inv: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let mut invs = [0f32; 8];
    _mm256_storeu_ps(invs.as_mut_ptr(), inv);
    for r in 0..8 {
        let iv = _mm256_set1_ps(invs[r]);
        let xr = x.add(r * stride);
        let cr = cur.add(r * stride);
        let mut i = 0usize;
        while i + 8 <= d {
            let xv = _mm256_loadu_ps(xr.add(i));
            let wv = _mm256_loadu_ps(w.add(i));
            let tmp = _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv);
            let cv = _mm256_loadu_ps(cr.add(i));
            _mm256_storeu_ps(cr.add(i), _mm256_add_ps(cv, tmp));
            i += 8;
        }
        while i < d {
            let tmp = *xr.add(i) * invs[r] * *w.add(i);
            *cr.add(i) += tmp;
            i += 1;
        }
    }
}

/// 4-row version of `rmsnorm8_inv` using 128-bit lanes (for tail rows and
/// 4-head K norms); same exact accumulation order/rounding per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm4_inv(base: *const f32, stride: usize, d: usize, eps: f32) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    debug_assert_eq!(d % 4, 0);
    let mut acc = _mm_setzero_ps();
    let mut c = 0usize;
    while c < d {
        let r0 = _mm_loadu_ps(base.add(c));
        let r1 = _mm_loadu_ps(base.add(stride + c));
        let r2 = _mm_loadu_ps(base.add(2 * stride + c));
        let r3 = _mm_loadu_ps(base.add(3 * stride + c));
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        let c0 = _mm_movelh_ps(t0, t2);
        let c1 = _mm_movehl_ps(t2, t0);
        let c2 = _mm_movelh_ps(t1, t3);
        let c3 = _mm_movehl_ps(t3, t1);
        for col in [c0, c1, c2, c3] {
            acc = _mm_add_ps(acc, _mm_mul_ps(col, col));
        }
        c += 4;
    }
    let nv = _mm_set1_ps(d as f32);
    let epsv = _mm_set1_ps(eps);
    let one = _mm_set1_ps(1.0);
    _mm_div_ps(one, _mm_sqrt_ps(_mm_add_ps(_mm_div_ps(acc, nv), epsv)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm4_apply_out(
    x: *const f32,
    out: *mut f32,
    stride: usize,
    d: usize,
    w: *const f32,
    inv: std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let mut invs = [0f32; 4];
    _mm_storeu_ps(invs.as_mut_ptr(), inv);
    for r in 0..4 {
        let iv = _mm256_set1_ps(invs[r]);
        let xr = x.add(r * stride);
        let or = out.add(r * stride);
        let mut i = 0usize;
        while i + 8 <= d {
            let xv = _mm256_loadu_ps(xr.add(i));
            let wv = _mm256_loadu_ps(w.add(i));
            _mm256_storeu_ps(or.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv));
            i += 8;
        }
        while i < d {
            let v = *xr.add(i);
            *or.add(i) = v * invs[r] * *w.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm4_apply_add(
    x: *const f32,
    cur: *mut f32,
    stride: usize,
    d: usize,
    w: *const f32,
    inv: std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let mut invs = [0f32; 4];
    _mm_storeu_ps(invs.as_mut_ptr(), inv);
    for r in 0..4 {
        let iv = _mm256_set1_ps(invs[r]);
        let xr = x.add(r * stride);
        let cr = cur.add(r * stride);
        let mut i = 0usize;
        while i + 8 <= d {
            let xv = _mm256_loadu_ps(xr.add(i));
            let wv = _mm256_loadu_ps(w.add(i));
            let tmp = _mm256_mul_ps(_mm256_mul_ps(xv, iv), wv);
            let cv = _mm256_loadu_ps(cr.add(i));
            _mm256_storeu_ps(cr.add(i), _mm256_add_ps(cv, tmp));
            i += 8;
        }
        while i < d {
            let tmp = *xr.add(i) * invs[r] * *w.add(i);
            *cr.add(i) += tmp;
            i += 1;
        }
    }
}

/// RMSNorm + residual add in one pass (same per-element rounding as
/// `rmsnorm_vec` into scratch followed by `cur += tmp`).
pub fn rmsnorm_add_rows(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, cur: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        unsafe {
            let mut ti = 0usize;
            while ti + 8 <= t {
                let xp = x.as_ptr().add(ti * d);
                let inv = rmsnorm8_inv(xp, d, d, eps);
                rmsnorm8_apply_add(xp, cur.as_mut_ptr().add(ti * d), d, d, w.as_ptr(), inv);
                ti += 8;
            }
            while ti + 4 <= t {
                let xp = x.as_ptr().add(ti * d);
                let inv = rmsnorm4_inv(xp, d, d, eps);
                rmsnorm4_apply_add(xp, cur.as_mut_ptr().add(ti * d), d, d, w.as_ptr(), inv);
                ti += 4;
            }
            while ti < t {
                rmsnorm_vec_add(&x[ti * d..(ti + 1) * d], w, eps, &mut cur[ti * d..(ti + 1) * d]);
                ti += 1;
            }
        }
        return;
    }
    for ti in 0..t {
        rmsnorm_vec_add(&x[ti * d..(ti + 1) * d], w, eps, &mut cur[ti * d..(ti + 1) * d]);
    }
}

#[inline]
fn rmsnorm_vec_add(x: &[f32], w: &[f32], eps: f32, cur: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        let tmp = x[i] * inv * w[i];
        cur[i] += tmp;
    }
}

/// Parallel fused RMSNorm + residual add over token rows.
pub fn rmsnorm_add_rows_par(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, cur: &mut [f32], pool: &Pool) {
    let nt = pool.threads();
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        if t < 16 || nt <= 1 {
            rmsnorm_add_rows(x, t, d, w, eps, cur);
            return;
        }
        let nblk = t / 8;
        let tail0 = nblk * 8;
        let xaddr = x.as_ptr() as usize;
        let caddr = cur.as_mut_ptr() as usize;
        let waddr = w.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (b0, b1) = crate::pool::split_range(nblk, nt, idx);
            unsafe {
                for b in b0..b1 {
                    let xp = (xaddr as *const f32).add(b * 8 * d);
                    let cp = (caddr as *mut f32).add(b * 8 * d);
                    let inv = rmsnorm8_inv(xp, d, d, eps);
                    rmsnorm8_apply_add(xp, cp, d, d, waddr as *const f32, inv);
                }
            }
            if idx == nt - 1 {
                let mut ti = tail0;
                while ti + 4 <= t {
                    unsafe {
                        let xp = (xaddr as *const f32).add(ti * d);
                        let cp = (caddr as *mut f32).add(ti * d);
                        let inv = rmsnorm4_inv(xp, d, d, eps);
                        rmsnorm4_apply_add(xp, cp, d, d, waddr as *const f32, inv);
                    }
                    ti += 4;
                }
                while ti < t {
                    unsafe {
                        let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                        let cs = std::slice::from_raw_parts_mut((caddr as *mut f32).add(ti * d), d);
                        rmsnorm_vec_add(xs, w, eps, cs);
                    }
                    ti += 1;
                }
            }
        });
        return;
    }
    if t < 8 || nt <= 1 {
        rmsnorm_add_rows(x, t, d, w, eps, cur);
        return;
    }
    let xaddr = x.as_ptr() as usize;
    let caddr = cur.as_mut_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, b) = crate::pool::split_range(t, nt, idx);
        for ti in a..b {
            unsafe {
                let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                let cs = std::slice::from_raw_parts_mut((caddr as *mut f32).add(ti * d), d);
                rmsnorm_vec_add(xs, w, eps, cs);
            }
        }
    });
}

/// Fused `cur += rmsnorm(x, w_add)` followed by `out = rmsnorm(cur, w_norm)`
/// in ONE pool region instead of two back-to-back `rmsnorm_add_rows_par` +
/// `rmsnorm_rows_par` runs. Each row's two ops are independent of every
/// other row (the norm reads only that row of `cur` after its own add), and
/// the worker partition (8-row blocks, tail on the last worker) matches the
/// unfused pair exactly, so every element's arithmetic order and rounding
/// is unchanged; the only difference is one saved fork-join barrier and
/// that a block's `cur` rows are still cache-hot for the second op.
/// Serial fallbacks (small `t`, single thread) run the two existing
/// helpers back to back, i.e. the identical code path as before.
fn rmsnorm_add_norm_rows_par(x: &[f32], t: usize, d: usize, w_add: &[f32], eps: f32, cur: &mut [f32], w_norm: &[f32], out: &mut [f32], pool: &Pool) {
    let nt = pool.threads();
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        if t < 16 || nt <= 1 {
            rmsnorm_add_rows(x, t, d, w_add, eps, cur);
            rmsnorm_rows(cur, t, d, w_norm, eps, out);
            return;
        }
        let nblk = t / 8;
        let tail0 = nblk * 8;
        let xaddr = x.as_ptr() as usize;
        let caddr = cur.as_mut_ptr() as usize;
        let oaddr = out.as_mut_ptr() as usize;
        let wadd = w_add.as_ptr() as usize;
        let wnorm = w_norm.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (b0, b1) = crate::pool::split_range(nblk, nt, idx);
            unsafe {
                for b in b0..b1 {
                    let xp = (xaddr as *const f32).add(b * 8 * d);
                    let cp = (caddr as *mut f32).add(b * 8 * d);
                    let inv = rmsnorm8_inv(xp, d, d, eps);
                    rmsnorm8_apply_add(xp, cp, d, d, wadd as *const f32, inv);
                    let inv2 = rmsnorm8_inv(cp as *const f32, d, d, eps);
                    rmsnorm8_apply_out(cp as *const f32, (oaddr as *mut f32).add(b * 8 * d), d, d, wnorm as *const f32, inv2);
                }
            }
            if idx == nt - 1 {
                let mut ti = tail0;
                while ti + 4 <= t {
                    unsafe {
                        let xp = (xaddr as *const f32).add(ti * d);
                        let cp = (caddr as *mut f32).add(ti * d);
                        let inv = rmsnorm4_inv(xp, d, d, eps);
                        rmsnorm4_apply_add(xp, cp, d, d, wadd as *const f32, inv);
                        let inv2 = rmsnorm4_inv(cp as *const f32, d, d, eps);
                        rmsnorm4_apply_out(cp as *const f32, (oaddr as *mut f32).add(ti * d), d, d, wnorm as *const f32, inv2);
                    }
                    ti += 4;
                }
                while ti < t {
                    unsafe {
                        let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                        let cs = std::slice::from_raw_parts_mut((caddr as *mut f32).add(ti * d), d);
                        rmsnorm_vec_add(xs, w_add, eps, cs);
                        let os = std::slice::from_raw_parts_mut((oaddr as *mut f32).add(ti * d), d);
                        rmsnorm_vec(cs, w_norm, eps, os);
                    }
                    ti += 1;
                }
            }
        });
        return;
    }
    if t < 8 || nt <= 1 {
        rmsnorm_add_rows(x, t, d, w_add, eps, cur);
        rmsnorm_rows(cur, t, d, w_norm, eps, out);
        return;
    }
    let xaddr = x.as_ptr() as usize;
    let caddr = cur.as_mut_ptr() as usize;
    let oaddr = out.as_mut_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, b) = crate::pool::split_range(t, nt, idx);
        for ti in a..b {
            unsafe {
                let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                let cs = std::slice::from_raw_parts_mut((caddr as *mut f32).add(ti * d), d);
                rmsnorm_vec_add(xs, w_add, eps, cs);
                let os = std::slice::from_raw_parts_mut((oaddr as *mut f32).add(ti * d), d);
                rmsnorm_vec(cs, w_norm, eps, os);
            }
        }
    });
}

/// In-place RMSNorm over `nheads` contiguous heads (each `hd` values, same
/// weight vector). Processes 8 heads at a time with 8-row AVX2 lanes,
/// bit-identical to calling `rmsnorm_vec_inplace` per head.
pub(crate) fn rmsnorm_heads8_inplace(x: &mut [f32], nheads: usize, hd: usize, w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), nheads * hd);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && hd % 8 == 0 && hd >= 8 {
        unsafe {
            let mut hh = 0usize;
            while hh + 8 <= nheads {
                let base = x.as_mut_ptr().add(hh * hd);
                let inv = rmsnorm8_inv(base as *const f32, hd, hd, eps);
                rmsnorm8_apply_out(base as *const f32, base, hd, hd, w.as_ptr(), inv);
                hh += 8;
            }
            while hh + 4 <= nheads {
                let base = x.as_mut_ptr().add(hh * hd);
                let inv = rmsnorm4_inv(base as *const f32, hd, hd, eps);
                rmsnorm4_apply_out(base as *const f32, base, hd, hd, w.as_ptr(), inv);
                hh += 4;
            }
            while hh < nheads {
                rmsnorm_vec_inplace(&mut x[hh * hd..(hh + 1) * hd], w, eps);
                hh += 1;
            }
        }
        return;
    }
    for hh in 0..nheads {
        rmsnorm_vec_inplace(&mut x[hh * hd..(hh + 1) * hd], w, eps);
    }
}

/// RMSNorm over token rows, parallel over rows for larger `t` (falls back to
/// the serial loop for small `t` where a pool barrier would dominate).
/// AVX2 path processes 8 rows at a time with lane-per-row accumulation that
/// preserves the scalar sequential `ss += v*v` order bit-for-bit.
pub fn rmsnorm_rows_par(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32], pool: &Pool) {
    let nt = pool.threads();
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        if t < 16 || nt <= 1 {
            rmsnorm_rows(x, t, d, w, eps, out);
            return;
        }
        let nblk = t / 8;
        let tail0 = nblk * 8;
        let xaddr = x.as_ptr() as usize;
        let oaddr = out.as_mut_ptr() as usize;
        let waddr = w.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (b0, b1) = crate::pool::split_range(nblk, nt, idx);
            unsafe {
                for b in b0..b1 {
                    let xp = (xaddr as *const f32).add(b * 8 * d);
                    let op = (oaddr as *mut f32).add(b * 8 * d);
                    let inv = rmsnorm8_inv(xp, d, d, eps);
                    rmsnorm8_apply_out(xp, op, d, d, waddr as *const f32, inv);
                }
            }
            if idx == nt - 1 {
                let mut ti = tail0;
                while ti + 4 <= t {
                    unsafe {
                        let xp = (xaddr as *const f32).add(ti * d);
                        let op = (oaddr as *mut f32).add(ti * d);
                        let inv = rmsnorm4_inv(xp, d, d, eps);
                        rmsnorm4_apply_out(xp, op, d, d, waddr as *const f32, inv);
                    }
                    ti += 4;
                }
                while ti < t {
                    unsafe {
                        let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                        let os = std::slice::from_raw_parts_mut((oaddr as *mut f32).add(ti * d), d);
                        rmsnorm_vec(xs, w, eps, os);
                    }
                    ti += 1;
                }
            }
        });
        return;
    }
    if t < 8 || nt <= 1 {
        rmsnorm_rows(x, t, d, w, eps, out);
        return;
    }
    let xaddr = x.as_ptr() as usize;
    let oaddr = out.as_mut_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, b) = crate::pool::split_range(t, nt, idx);
        for ti in a..b {
            unsafe {
                let xs = std::slice::from_raw_parts((xaddr as *const f32).add(ti * d), d);
                let os = std::slice::from_raw_parts_mut((oaddr as *mut f32).add(ti * d), d);
                rmsnorm_vec(xs, w, eps, os);
            }
        }
    });
}

pub fn rmsnorm_rows(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        unsafe {
            let mut ti = 0usize;
            while ti + 8 <= t {
                let xp = x.as_ptr().add(ti * d);
                let inv = rmsnorm8_inv(xp, d, d, eps);
                rmsnorm8_apply_out(xp, out.as_mut_ptr().add(ti * d), d, d, w.as_ptr(), inv);
                ti += 8;
            }
            while ti + 4 <= t {
                let xp = x.as_ptr().add(ti * d);
                let inv = rmsnorm4_inv(xp, d, d, eps);
                rmsnorm4_apply_out(xp, out.as_mut_ptr().add(ti * d), d, d, w.as_ptr(), inv);
                ti += 4;
            }
            while ti < t {
                rmsnorm_vec(&x[ti * d..(ti + 1) * d], w, eps, &mut out[ti * d..(ti + 1) * d]);
                ti += 1;
            }
        }
        return;
    }
    for ti in 0..t {
        rmsnorm_vec(&x[ti * d..(ti + 1) * d], w, eps, &mut out[ti * d..(ti + 1) * d]);
    }
}

/// In-place [`rmsnorm_rows`]: identical kernels and rounding (each row's
/// `inv` is fully computed before its elements are overwritten, and the
/// apply step reads each element before storing it), so results are
/// bit-identical to norming into a separate output buffer.
pub fn rmsnorm_rows_inplace(x: &mut [f32], t: usize, d: usize, w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), t * d);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() && d % 8 == 0 && d >= 8 {
        unsafe {
            let mut ti = 0usize;
            while ti + 8 <= t {
                let xp = x.as_mut_ptr().add(ti * d);
                let inv = rmsnorm8_inv(xp, d, d, eps);
                rmsnorm8_apply_out(xp, xp, d, d, w.as_ptr(), inv);
                ti += 8;
            }
            while ti + 4 <= t {
                let xp = x.as_mut_ptr().add(ti * d);
                let inv = rmsnorm4_inv(xp, d, d, eps);
                rmsnorm4_apply_out(xp, xp, d, d, w.as_ptr(), inv);
                ti += 4;
            }
            while ti < t {
                rmsnorm_vec_inplace(&mut x[ti * d..(ti + 1) * d], w, eps);
                ti += 1;
            }
        }
        return;
    }
    for ti in 0..t {
        rmsnorm_vec_inplace(&mut x[ti * d..(ti + 1) * d], w, eps);
    }
}

// Helper used by `Mat::dequant_row`; kept here to avoid exposing internals.
impl Mat {
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows);
        assert_eq!(out.len(), self.cols);
        let cols = self.cols;
        match &self.data {
            MatData::F32(w) => out.copy_from_slice(&w[r * cols..(r + 1) * cols]),
            MatData::Q4K(w) => {
                let stride = cols / QK_K * crate::quant::Q4_K_PACKED_BYTES;
                let row = &w[r * stride..(r + 1) * stride];
                for (b, blk) in row.chunks_exact(crate::quant::Q4_K_PACKED_BYTES).enumerate() {
                    crate::quant::dequant_q4k_block_opt(blk, &mut out[b * QK_K..(b + 1) * QK_K]);
                }
            }
            MatData::Q6K(w) => {
                let stride = cols / QK_K * crate::quant::Q6_K_BLOCK_BYTES;
                let row = &w[r * stride..(r + 1) * stride];
                for (b, blk) in row.chunks_exact(crate::quant::Q6_K_BLOCK_BYTES).enumerate() {
                    crate::quant::dequant_q6k_block(blk, &mut out[b * QK_K..(b + 1) * QK_K]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `attention_decode_gqa` must be bit-identical to the per-head decode
    /// loop for both full (linear) and sliding-window (ring) caches.
    #[test]
    fn decode_gqa_matches_per_head() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for &hd in &[16usize, 128] {
        let nrep = 4usize;
        let nkv = 2usize;
        let nheads = nrep * nkv;
        for &(cap, sliding, p) in &[
            (64usize, false, 40usize),
            (16usize, true, 40usize),
            (1024usize, false, 600usize),
            (16usize, true, 400usize),
        ] {
            let q: Vec<f32> = (0..nheads * hd).map(|_| rnd()).collect();
            let gate: Vec<f32> = (0..nheads).map(|_| rnd()).collect();
            let k: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd()).collect();
            let v: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd()).collect();
            let cache = KvCache { k: k.clone(), v: v.clone(), cap };
            let j0 = if sliding { (p + 1).saturating_sub(cap) } else { 0 };
            let npos = p + 1 - j0;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut want = vec![0f32; nheads * hd];
            for hh in 0..nheads {
                let kvh = hh / nrep;
                let kbase = kvh * cap * hd;
                let mut sc = vec![0f32; npos];
                for (idx, j) in (j0..=p).enumerate() {
                    let slot = j % cap;
                    let kj = &k[kbase + slot * hd..kbase + (slot + 1) * hd];
                    sc[idx] = dot_f32(&q[hh * hd..(hh + 1) * hd], kj) * scale;
                }
                crate::kernels::softmax_inplace(&mut sc);
                let outh = &mut want[hh * hd..(hh + 1) * hd];
                for (idx, j) in (j0..=p).enumerate() {
                    let slot = j % cap;
                    let vj = &v[kbase + slot * hd..kbase + (slot + 1) * hd];
                    axpy_f32(outh, vj, sc[idx]);
                }
                let g = sigmoid(gate[hh]);
                for x in outh.iter_mut() {
                    *x *= g;
                }
            }
            let mut got = vec![0f32; nheads * hd];
            let mut scores = Vec::new();
            for kvh in 0..nkv {
                let h0 = kvh * nrep;
                let h1 = h0 + nrep;
                attention_decode_gqa(
                    &q, &gate, &cache, kvh, h0, h1, p, j0, sliding, scale, hd,
                    &mut got[h0 * hd..h1 * hd], &mut scores,
                );
            }
            for i in 0..want.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "hd={hd} mismatch at {i} (cap={cap} sliding={sliding})");
            }
        }
        }
    }
    /// `attn_tail_range` (GQA-grouped and partially-owned-group scalar paths)
    /// must be bit-identical to the per-head scalar reference for every
    /// query row / head in range, and must not touch out-of-range heads.
    #[test]
    fn attn_tail_range_matches_per_head() {
        let mut state = 0x51ab3c9d77e10f42u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        for &hd in &[128usize, 16] {
            let nrep = 4usize;
            let nkv = 2usize;
            let nheads = nrep * nkv;
            let nq = nheads * hd;
            let t = 5usize;
            let start = 37usize;
            for &(cap, sliding, win, use_gqa) in &[
                (64usize, false, 64usize, true),
                (16usize, true, 16, true),
                (64usize, true, 48, true),
                (64usize, false, 64, false),
            ] {
                let q: Vec<f32> = (0..t * nq).map(|_| rnd()).collect();
                let gate: Vec<f32> = (0..t * nheads).map(|_| rnd()).collect();
                let k: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd()).collect();
                let v: Vec<f32> = (0..nkv * cap * hd).map(|_| rnd()).collect();
                let cache = KvCache { k: k.clone(), v: v.clone(), cap };
                let scale = 1.0f32 / (hd as f32).sqrt();
                // Reference for all rows/heads; untouched cells keep sentinel.
                let sentinel = -12345.0f32;
                let mut want = vec![sentinel; t * nq];
                let mut max_npos = 0usize;
                for ti in 0..t {
                    let p = start + ti;
                    let j0 = if sliding { (p + 1).saturating_sub(win) } else { 0 };
                    let npos = p + 1 - j0;
                    max_npos = max_npos.max(npos);
                    for hh in 0..nheads {
                        let kvh = hh / nrep;
                        let kbase = kvh * cap * hd;
                        let qh = &q[ti * nq + hh * hd..ti * nq + (hh + 1) * hd];
                        let mut sc = vec![0f32; npos];
                        for (idx, j) in (j0..=p).enumerate() {
                            let slot = if sliding { j % cap } else { j };
                            sc[idx] = dot_f32(qh, &k[kbase + slot * hd..kbase + (slot + 1) * hd]) * scale;
                        }
                        crate::kernels::softmax_inplace(&mut sc);
                        let outh = &mut want[ti * nq + hh * hd..ti * nq + (hh + 1) * hd];
                        for x in outh.iter_mut() {
                            *x = 0.0;
                        }
                        for (idx, j) in (j0..=p).enumerate() {
                            let slot = if sliding { j % cap } else { j };
                            axpy_f32(outh, &v[kbase + slot * hd..kbase + (slot + 1) * hd], sc[idx]);
                        }
                        let g = sigmoid(gate[ti * nheads + hh]);
                        for x in outh.iter_mut() {
                            *x *= g;
                        }
                    }
                }
                for &(t0, t1, h_lo, h_hi) in &[(0usize, t, 0usize, nheads), (1, 4, 0, 4), (2, 5, 4, 8), (0, t, 2, 6), (3, 4, 1, 3)] {
                    let mut got = vec![sentinel; t * nq];
                    let mut scores = vec![0f32; max_npos];
                    attn_tail_range(&q, &gate, &cache, nq, nq, nheads, nrep, hd, start, t0, t1, h_lo, h_hi, sliding, win, scale, got.as_mut_ptr() as usize, &mut scores, use_gqa);
                    for ti in 0..t {
                        for hh in 0..nheads {
                            let in_range = ti >= t0 && ti < t1 && hh >= h_lo && hh < h_hi;
                            for c in 0..hd {
                                let i = ti * nq + hh * hd + c;
                                let w = if in_range { want[i] } else { sentinel };
                                assert_eq!(got[i].to_bits(), w.to_bits(), "hd={hd} cap={cap} sliding={sliding} win={win} gqa={use_gqa} ti={ti} hh={hh} c={c}");
                            }
                        }
                    }
                }
            }
        }
    }
    fn test_rnd(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*state >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    }

    fn rmsnorm_rows_scalar_ref(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
        for ti in 0..t {
            let xs = &x[ti * d..(ti + 1) * d];
            let os = &mut out[ti * d..(ti + 1) * d];
            let mut ss = 0f32;
            for &v in xs {
                ss += v * v;
            }
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for i in 0..d {
                os[i] = xs[i] * inv * w[i];
            }
        }
    }

    /// 8-row AVX2 RMSNorm (parallel and serial) must be bit-identical to the
    /// scalar per-row loop, including non-multiple-of-8 tails.
    #[test]
    fn rmsnorm_rows8_bit_parity() {
        let mut st = 0x1234_5678_9abc_def0u64;
        for &(t, d) in &[(19usize, 128usize), (23usize, 128usize), (32usize, 2048usize), (8usize, 96usize)] {
            let x: Vec<f32> = (0..t * d).map(|_| test_rnd(&mut st)).collect();
            let w: Vec<f32> = (0..d).map(|_| 0.5 + test_rnd(&mut st) * 0.5).collect();
            let eps = 1e-5f32;
            let mut want = vec![0f32; t * d];
            rmsnorm_rows_scalar_ref(&x, t, d, &w, eps, &mut want);
            let mut got = vec![0f32; t * d];
            rmsnorm_rows(&x, t, d, &w, eps, &mut got);
            for i in 0..want.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "serial norm mismatch at {i} (t={t}, d={d})");
            }
            let pool = Pool::new(4);
            got.fill(0.0);
            rmsnorm_rows_par(&x, t, d, &w, eps, &mut got, &pool);
            for i in 0..want.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "par norm mismatch at {i} (t={t}, d={d})");
            }
            // Fused norm + residual add must match norm-into-scratch then add.
            let cur0: Vec<f32> = (0..t * d).map(|_| test_rnd(&mut st)).collect();
            let mut want_add = cur0.clone();
            for i in 0..want_add.len() {
                want_add[i] += want[i];
            }
            let mut got_add = cur0.clone();
            rmsnorm_add_rows(&x, t, d, &w, eps, &mut got_add);
            for i in 0..want_add.len() {
                assert_eq!(got_add[i].to_bits(), want_add[i].to_bits(), "serial norm+add mismatch at {i}");
            }
            got_add = cur0.clone();
            rmsnorm_add_rows_par(&x, t, d, &w, eps, &mut got_add, &pool);
            for i in 0..want_add.len() {
                assert_eq!(got_add[i].to_bits(), want_add[i].to_bits(), "par norm+add mismatch at {i}");
            }
            // In-place rows norm must match out-of-place bit-for-bit.
            let mut got_ip = x.clone();
            rmsnorm_rows_inplace(&mut got_ip, t, d, &w, eps);
            for i in 0..want.len() {
                assert_eq!(got_ip[i].to_bits(), want[i].to_bits(), "inplace norm mismatch at {i} (t={t}, d={d})");
            }
        }
    }

    #[test]
    fn rmsnorm_add_norm_par_bit_parity() {
        // Fused add->norm must be bit-identical to the unfused pair
        // (rmsnorm_add_rows then rmsnorm_rows), for serial (t<16),
        // parallel-with-tail, and non-multiple-of-8 d cases.
        let mut st = 0xabcd_1234_5678_9ef0u64;
        for &(t, d) in &[(1usize, 128usize), (5, 128), (16, 128), (19, 128), (23, 128), (32, 2048), (33, 96), (21, 100)] {
            let x: Vec<f32> = (0..t * d).map(|_| test_rnd(&mut st)).collect();
            let w1: Vec<f32> = (0..d).map(|_| 0.5 + test_rnd(&mut st) * 0.5).collect();
            let w2: Vec<f32> = (0..d).map(|_| 0.5 + test_rnd(&mut st) * 0.5).collect();
            let cur0: Vec<f32> = (0..t * d).map(|_| test_rnd(&mut st)).collect();
            let eps = 1e-5f32;
            let mut cur_ref = cur0.clone();
            rmsnorm_add_rows(&x, t, d, &w1, eps, &mut cur_ref);
            let mut out_ref = vec![0f32; t * d];
            rmsnorm_rows(&cur_ref, t, d, &w2, eps, &mut out_ref);
            for &threads in &[1usize, 4usize] {
                let pool = Pool::new(threads);
                let mut cur_got = cur0.clone();
                let mut out_got = vec![0f32; t * d];
                rmsnorm_add_norm_rows_par(&x, t, d, &w1, eps, &mut cur_got, &w2, &mut out_got, &pool);
                for i in 0..cur_ref.len() {
                    assert_eq!(cur_got[i].to_bits(), cur_ref[i].to_bits(), "fused cur mismatch i={i} t={t} d={d} th={threads}");
                    assert_eq!(out_got[i].to_bits(), out_ref[i].to_bits(), "fused out mismatch i={i} t={t} d={d} th={threads}");
                }
            }
        }
    }

    #[test]
    fn rmsnorm_heads8_bit_parity() {
        let mut st = 0x0fed_cba9_8765_4321u64;
        for &(nheads, hd) in &[(16usize, 128usize), (12usize, 128usize)] {
            let x: Vec<f32> = (0..nheads * hd).map(|_| test_rnd(&mut st)).collect();
            let w: Vec<f32> = (0..hd).map(|_| 0.5 + test_rnd(&mut st) * 0.5).collect();
            let eps = 1e-5f32;
            let mut want = x.clone();
            for hh in 0..nheads {
                rmsnorm_vec_inplace(&mut want[hh * hd..(hh + 1) * hd], &w, eps);
            }
            let mut got = x.clone();
            rmsnorm_heads8_inplace(&mut got, nheads, hd, &w, eps);
            for i in 0..want.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "heads norm mismatch at {i}");
            }
        }
    }

    #[test]
    fn rope_tables_bit_parity() {
        let mut st = 0xdead_beef_cafe_babeu64;
        let mut inv_full = [0f32; 64];
        let mut inv_swa = [0f32; 64];
        for i in 0..64 {
            inv_full[i] = 0.5 + (i as f32) * 0.01;
            inv_swa[i] = 0.25 + (i as f32) * 0.005;
        }
        let start = 37usize;
        let t = 33usize;
        let mut cf = vec![0f32; t * 32];
        let mut sf = vec![0f32; t * 32];
        let mut cs = vec![0f32; t * 64];
        let mut ss = vec![0f32; t * 64];
        let pool = Pool::new(4);
        fill_rope_tables(start, t, &inv_full, &inv_swa, &mut cf, &mut sf, &mut cs, &mut ss, &pool);
        for ti in 0..t {
            let p = start + ti;
            for i in 0..32 {
                let a = p as f32 * inv_full[i];
                assert_eq!(cf[ti * 32 + i].to_bits(), a.cos().to_bits());
                assert_eq!(sf[ti * 32 + i].to_bits(), a.sin().to_bits());
            }
            for i in 0..64 {
                let a = p as f32 * inv_swa[i];
                assert_eq!(cs[ti * 64 + i].to_bits(), a.cos().to_bits());
                assert_eq!(ss[ti * 64 + i].to_bits(), a.sin().to_bits());
            }
        }
        let _ = test_rnd(&mut st);
    }

    #[test]
    fn shortconv_prefill_bit_parity() {
        let mut st = 0x55aa_55aa_1234_9876u64;
        let d = 64usize;
        let ksize = 7usize;
        let km1 = ksize - 1;
        for &t in &[7usize, 16, 17, 23, 64] {
            let bcx: Vec<f32> = (0..t * 3 * d).map(|_| test_rnd(&mut st)).collect();
            let conv_w: Vec<f32> = (0..ksize * d).map(|_| test_rnd(&mut st)).collect();
            let hist0: Vec<f32> = (0..km1 * d).map(|_| test_rnd(&mut st)).collect();
            // Sequential reference using the original per-token loop.
            let mut hist_ref = hist0.clone();
            let mut y_ref = vec![0f32; t * d];
            let mut gated_ref = vec![0f32; t * d];
            for ti in 0..t {
                let row = &bcx[ti * 3 * d..(ti + 1) * 3 * d];
                let (b, c, x) = (&row[0..d], &row[d..2 * d], &row[2 * d..3 * d]);
                let g = &mut gated_ref[ti * d..(ti + 1) * d];
                for j in 0..d {
                    g[j] = b[j] * x[j];
                }
                let mut conv_out = vec![0f32; d];
                conv_depthwise(&hist_ref, g, &conv_w, d, ksize, &mut conv_out);
                let ydst = &mut y_ref[ti * d..(ti + 1) * d];
                for j in 0..d {
                    ydst[j] = c[j] * conv_out[j];
                }
                hist_ref.copy_within(d..km1 * d, 0);
                hist_ref[(km1 - 1) * d..].copy_from_slice(g);
            }
            for &threads in &[1usize, 2, 4, 8] {
                let pool = Pool::new(threads);
                let mut hist = hist0.clone();
                let mut gated = vec![0f32; t * d];
                let mut y = vec![0f32; t * d];
                shortconv_prefill(&bcx, t, d, &conv_w, ksize, &mut hist, &mut gated, &mut y, &pool);
                for i in 0..y.len() {
                    assert_eq!(y[i].to_bits(), y_ref[i].to_bits(), "conv y mismatch i={i} t={t} th={threads}");
                }
                for i in 0..hist.len() {
                    assert_eq!(hist[i].to_bits(), hist_ref[i].to_bits(), "conv hist mismatch i={i} t={t}");
                }
                for i in 0..gated.len() {
                    assert_eq!(gated[i].to_bits(), gated_ref[i].to_bits(), "conv gated mismatch i={i} t={t}");
                }
            }
        }
    }

    /// Wave-4 microbench: Phase B tile shapes vs the original per-row loop
    /// at the real prefill shape (t=512, d=2048, k=7, 4 threads). Every
    /// variant is first checked bit-exact against the per-row reference;
    /// timing is interleaved round-robin so thermal drift hits all variants
    /// equally. Run: cargo test --release --lib shortconv_phase_b_microbench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn shortconv_phase_b_microbench() {
        let mut st = 0x1234_9876_55aa_55aa_u64;
        let (t, d, ksize) = (512usize, 2048usize, 7usize);
        let km1 = ksize - 1;
        let bcx: Vec<f32> = (0..t * 3 * d).map(|_| test_rnd(&mut st)).collect();
        let gated: Vec<f32> = (0..t * d).map(|_| test_rnd(&mut st)).collect();
        let conv_w: Vec<f32> = (0..ksize * d).map(|_| test_rnd(&mut st)).collect();
        let hist: Vec<f32> = (0..km1 * d).map(|_| test_rnd(&mut st)).collect();
        let (ha, ga, ba, wa) = (hist.as_ptr() as usize, gated.as_ptr() as usize, bcx.as_ptr() as usize, conv_w.as_ptr() as usize);
        // Reference: original per-row loop, sequential.
        let mut y_ref = vec![0f32; t * d];
        {
            let ya = y_ref.as_mut_ptr() as usize;
            for ti in 0..t { shortconv_phase_b_row(ti, d, km1, ha, ga, ba, ya, wa); }
        }
        let pool = Pool::new(4);
        let mut run_variant = |y: &mut [f32], mode: usize| {
            let ya = y.as_mut_ptr() as usize;
            pool.run(|wid| {
                let nt = 4usize;
                if wid >= nt { return; }
                let (a, b) = crate::pool::split_range(t, nt, wid);
                let mut ti = a;
                match mode {
                    0 => { while ti < b { shortconv_phase_b_row(ti, d, km1, ha, ga, ba, ya, wa); ti += 1; } }
                    1 => { while ti + 1 <= b { shortconv_phase_b_tiled::<1, 32>(ti, d, km1, ha, ga, ba, ya, wa); ti += 1; } }
                    2 => { while ti + 2 <= b { shortconv_phase_b_tiled::<2, 32>(ti, d, km1, ha, ga, ba, ya, wa); ti += 2; } }
                    3 => { while ti + 4 <= b { shortconv_phase_b_tiled::<4, 32>(ti, d, km1, ha, ga, ba, ya, wa); ti += 4; } }
                    4 => { while ti + 4 <= b { shortconv_phase_b_tiled::<4, 16>(ti, d, km1, ha, ga, ba, ya, wa); ti += 4; } }
                    5 => { while ti + 8 <= b { shortconv_phase_b_tiled::<8, 16>(ti, d, km1, ha, ga, ba, ya, wa); ti += 8; } }
                    6 => { while ti + 2 <= b { shortconv_phase_b_tiled::<2, 16>(ti, d, km1, ha, ga, ba, ya, wa); ti += 2; } }
                    _ => { while ti + 4 <= b { shortconv_phase_b_tiled::<4, 64>(ti, d, km1, ha, ga, ba, ya, wa); ti += 4; } }
                }
                while ti < b { shortconv_phase_b_row(ti, d, km1, ha, ga, ba, ya, wa); ti += 1; }
            });
        };
        let names = ["row", "t1c32", "t2c32", "t4c32", "t4c16", "t8c16", "t2c16", "t4c64"];
        let mut y = vec![0f32; t * d];
        for mode in 0..names.len() {
            run_variant(&mut y, mode);
            for i in 0..y.len() {
                assert_eq!(y[i].to_bits(), y_ref[i].to_bits(), "variant {} mismatch at {i}", names[mode]);
            }
        }
        let rounds = 120;
        let mut totals = [0f64; 8];
        for _ in 0..rounds {
            for mode in 0..names.len() {
                let t0 = std::time::Instant::now();
                run_variant(&mut y, mode);
                totals[mode] += t0.elapsed().as_secs_f64();
                std::hint::black_box(&y[..d]);
            }
        }
        for mode in 0..names.len() {
            println!("shortconv_phase_b {}: {:.1} us/call", names[mode], totals[mode] / rounds as f64 * 1e6);
        }
    }

    /// Live-rows invariant behind compact snapshot capture/restore and
    /// the partial `SeqState::clone_from_model`: copying only the first
    /// `min(pos, cap)` slots of each head slab reproduces every entry
    /// attention can read, bit-exactly, including after further appends
    /// reuse ring slots. Simulated cache: appends write a position-
    /// encoded row at slot `j % cap` (full layers use `cap > pos`, so
    /// `j % cap == j`).
    #[test]
    fn kv_live_rows_compact_roundtrip_bit_exact() {
        let (hd, nkv) = (4usize, 2usize);
        let enc = |hh: usize, slot: usize, dim: usize| ((hh * 100_000 + slot * 1_000 + dim) as f32);
        for &(cap, pos) in &[(8usize, 0usize), (8, 1), (8, 5), (8, 8), (8, 13), (256, 41), (256, 256), (256, 300)] {
            for &sliding in &[true, false] {
                let valid = if sliding { pos.min(cap) } else { pos };
                if !sliding && pos > cap {
                    continue;
                }
                // Reference cache after appending `pos` encoded rows.
                let mut src = vec![-1.0f32; nkv * cap * hd];
                let append = |cache: &mut [f32], j: usize| {
                    let slot = j % cap;
                    for hh in 0..nkv {
                        for dim in 0..hd {
                            cache[(hh * cap + slot) * hd + dim] = enc(hh, slot, dim) + j as f32;
                        }
                    }
                };
                for j in 0..pos {
                    append(&mut src, j);
                }
                // Compact (snapshot) and scatter (restore) round-trip.
                let compact = compact_kv_rows(&src, cap, hd, nkv, valid);
                assert_eq!(compact.len(), nkv * valid * hd, "cap={cap} pos={pos} sliding={sliding}");
                let mut dst = vec![-7.0f32; nkv * cap * hd];
                scatter_kv_rows(&mut dst, &compact, cap, hd, nkv, valid);
                for hh in 0..nkv {
                    for slot in 0..cap {
                        for dim in 0..hd {
                            let got = dst[(hh * cap + slot) * hd + dim];
                            if slot < valid {
                                let want = src[(hh * cap + slot) * hd + dim];
                                assert_eq!(got.to_bits(), want.to_bits(), "cap={cap} pos={pos} sliding={sliding} hh={hh} slot={slot} dim={dim}");
                            } else {
                                assert_eq!(got.to_bits(), (-7.0f32).to_bits(), "stale tail must be untouched");
                            }
                        }
                    }
                }
                // Readable entries after restore + 3 further appends:
                // full layers read `0..=p`, sliding reads the window
                // `p+1-cap..=p`. Every such slot must hold the row of
                // the position that wrote it last, exactly as in `src`
                // extended by the same appends.
                let readwant = |cache: &[f32], hh: usize, j: usize| cache[(hh * cap + (j % cap)) * hd..(hh * cap + (j % cap)) * hd + hd].to_vec();
                let mut want_cache = src.clone();
                for step in 0..3usize {
                    let p = pos + step;
                    append(&mut dst, p);
                    append(&mut want_cache, p);
                    let j0 = if sliding { (p + 1).saturating_sub(cap) } else { 0 };
                    for hh in 0..nkv {
                        for j in j0..=p {
                            assert_eq!(readwant(&dst, hh, j), readwant(&want_cache, hh, j), "cap={cap} pos={pos} sliding={sliding} p={p} j={j} hh={hh}");
                        }
                    }
                }
                // Partial clone (uninit dst + valid rows) matches too.
                let mut cloned = uninit_f32_vec(nkv * cap * hd);
                assert_eq!(cloned.len(), nkv * cap * hd);
                copy_kv_valid_rows(&mut cloned, &src, cap, hd, nkv, valid);
                for hh in 0..nkv {
                    for slot in 0..valid {
                        for dim in 0..hd {
                            let i = (hh * cap + slot) * hd + dim;
                            assert_eq!(cloned[i].to_bits(), src[i].to_bits(), "clone cap={cap} pos={pos} sliding={sliding}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gqa_values_variants_bit_exact() {
        if !crate::kernels::has_avx2() {
            return;
        }
        let mut s = 0x9e3779b9u64;
        for &(hd, cap, sliding, p) in &[
            (128usize, 8192usize, false, 8191usize),
            (128, 256, true, 5000usize),
            (64, 1024, false, 999usize),
            (128, 512, false, 37usize),
        ] {
            let j0 = if sliding { (p + 1).saturating_sub(cap) } else { 0 };
            let npos = p + 1 - j0;
            let vslab: Vec<f32> = (0..cap * hd).map(|_| test_rnd(&mut s)).collect();
            let scores: Vec<f32> = (0..4 * npos).map(|_| test_rnd(&mut s)).collect();
            let mut got_tiled = vec![0f32; 4 * hd];
            gqa_value_accumulate(&mut got_tiled, &vslab, cap, sliding, j0, p, &scores, npos, 4, hd);
            for &jt in &[1usize, 16, 48, 64, 128, 256, 512, 4096] {
                let mut got = vec![0f32; 4 * hd];
                gqa_value_accumulate_jt(&mut got, &vslab, cap, sliding, j0, p, &scores, npos, 4, hd, jt);
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got_tiled.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "jt={jt} hd={hd} sliding={sliding} p={p}");
            }
        }
    }

    #[test]
    #[ignore]
    fn gqa_values_long_microbench() {
        if !crate::kernels::has_avx2() {
            return;
        }
        let mut s = 0x1234567u64;
        let hd = 128usize;
        let cap = 8192usize;
        for &pos in &[1024usize, 4096, 8192] {
            let npos = pos;
            let p = pos - 1;
            let vslab: Vec<f32> = (0..cap * hd).map(|_| test_rnd(&mut s)).collect();
            let scores: Vec<f32> = (0..4 * npos).map(|_| test_rnd(&mut s)).collect();
            let mut out = vec![0f32; 4 * hd];
            let reps = (8_000_000 / pos).max(8);
            let kinds = ["jt64", "jt128", "jt256", "jt512", "jt16384"];
            let mut best = [f64::MAX; 5];
            for _round in 0..3 {
                for (ki, &name) in kinds.iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        let jt: usize = name[2..].parse().unwrap();
                        gqa_value_accumulate_jt(&mut out, &vslab, cap, false, 0, p, &scores, npos, 4, hd, jt);
                        std::hint::black_box(&out[..16]);
                    }
                    let t = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;
                    if t < best[ki] {
                        best[ki] = t;
                    }
                }
            }
            let line: Vec<String> = kinds.iter().enumerate().map(|(i, n)| format!("{n} {:.1}us", best[i])).collect();
            eprintln!("decode_values pos={pos}: {}", line.join("  "));
        }
    }

    #[test]
    fn chunked_conv_stack_bit_exact() {
        let mut st = 0x77aa55aa12345678u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        fn mkmat(rnd: &mut dyn FnMut() -> f32, rows: usize, cols: usize) -> Mat {
            Mat::from_f32(rows, cols, (0..rows * cols).map(|_| rnd() * 0.05).collect())
        }
        let build = |kinds: &[LayerKind], threads: usize, rnd: &mut dyn FnMut() -> f32| -> Model {
            let (d, hd, nh, nkv, nf, vocab, win) = (256usize, 128usize, 2usize, 1usize, 512usize, 64usize, 32usize);
            let cfg = Config {
                n_layer: kinds.len(), n_embd: d, n_ff: nf, n_head: nh, n_head_kv: nkv, head_dim: hd,
                vocab, eps: 1e-5, rope_theta_full: 10000.0, rope_theta_swa: 10000.0,
                rope_partial_full: 32, sliding_window: win, l_cache: 4,
                layer_kinds: kinds.to_vec(), bos_id: 0, eos_id: 1,
            };
            let nvec = |rnd: &mut dyn FnMut() -> f32, n: usize| -> Vec<f32> { (0..n).map(|_| 0.5 + rnd().abs() * 0.5).collect() };
            let layers: Vec<Layer> = kinds.iter().map(|&k| {
                let op = match k {
                    LayerKind::Conv => OpWeights::Conv(ConvWeights {
                        in_proj: mkmat(rnd, 3 * d, d), out_proj: mkmat(rnd, d, d),
                        conv_w: (0..4 * d).map(|_| rnd() * 0.1).collect(),
                    }),
                    _ => OpWeights::Attn(AttnWeights {
                        q_proj: mkmat(rnd, d, d), k_proj: mkmat(rnd, nkv * hd, d), v_proj: mkmat(rnd, nkv * hd, d),
                        gate_proj: mkmat(rnd, nh, d), o_proj: mkmat(rnd, d, d),
                        q_norm: nvec(rnd, hd), k_norm: nvec(rnd, hd),
                    }),
                };
                Layer { kind: k, attn_norm: nvec(rnd, d), post_attn_norm: nvec(rnd, d), ffn_norm: nvec(rnd, d), post_ffn_norm: nvec(rnd, d), ffn_gate: mkmat(rnd, nf, d), ffn_up: mkmat(rnd, nf, d), ffn_down: mkmat(rnd, d, nf), op }
            }).collect();
            let mut inv_full = [0f32; 64];
            for i in 0..32 { inv_full[i] = 1.0 / 10000f32.powf((2 * i) as f32 / hd as f32); }
            let mut inv_swa = [0f32; 64];
            for i in 0..64 { inv_swa[i] = 1.0 / 10000f32.powf((2 * i) as f32 / hd as f32); }
            let mut m = Model {
                config: cfg, token_embd: mkmat(rnd, vocab, d), output_norm: nvec(rnd, d), layers,
                kv: Vec::new(), conv_states: Vec::new(), pos: 0, max_seq: 0,
                pool: Pool::new(threads), ws: ForwardWs::default(), inv_freq_full: inv_full, inv_freq_swa: inv_swa,
            };
            m.init_cache(600);
            m
        };
        let (t, d) = (302usize, 256usize);
        let input: Vec<f32> = (0..t * d).map(|_| rnd()).collect();
        // Chunked composition must be bit-identical for conv-only
        // stacks (per-token short-conv math + history carry). Attention
        // stacks are deliberately not asserted here: blocked-attention
        // kernels differ from the scalar path at ulp level depending
        // on chunk-local block grouping, and sliding-layer ring
        // writes make full-forward outputs chunk-size-dependent for
        // t > window (see notes/w4_prefill_chunk.md).
        let compare = |kinds: &[LayerKind], threads: usize, chunks: &[usize]| {
            let mut st2 = 0xabcdef0123456789u64;
            let mut r2 = move || { st2 = st2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((st2 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 };
            let mut m = build(kinds, threads, &mut r2);
            let whole = m.forward_core_once(&input, t, &[], false, false, true, true, true, None).logits;
            m.reset();
            let mut chunked = Vec::new();
            let mut off = 0usize;
            for &c in chunks {
                let last = off + c == t;
                let out = m.forward_core_once(&input[off * d..(off + c) * d], c, &[], false, false, last, last, true, None);
                if last { chunked = out.logits; }
                off += c;
            }
            for i in 0..whole.len() {
                assert_eq!(whole[i].to_bits(), chunked[i].to_bits(), "chunk composition mismatch th={threads} chunks={chunks:?} i={i}");
            }
        };
        for th in [1usize, 4] {
            compare(&[LayerKind::Conv, LayerKind::Conv], th, &[150, 152]);
            compare(&[LayerKind::Conv, LayerKind::Conv], th, &[258, 44]);
            compare(&[LayerKind::Conv, LayerKind::Conv], th, &[302]);
        }
    }

    #[test]
    fn chunk_plan_is_plain_fixed_tiling() {
        assert_eq!(chunk_plan(1000, 256), vec![256, 256, 256, 232]);
        assert_eq!(chunk_plan(1024, 256), vec![256, 256, 256, 256]);
        assert_eq!(chunk_plan(7, 256), vec![7]);
        assert_eq!(chunk_plan(258, 258), vec![258]);
        assert_eq!(chunk_plan(259, 258), vec![258, 1]);
    }
}
