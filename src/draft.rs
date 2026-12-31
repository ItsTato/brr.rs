//! DSpark speculative drafter for LFM3-VL-2B (LiquidAI LFM3-VL-2B-DSpark GGUF).
//!
//! This module is self-contained: it loads the `dflash`-architecture drafter
//! GGUF (Q4_K_M: `LFM3-VL-2B-DSpark-Q4_K_M.gguf`), runs the 5-layer Qwen3-style
//! backbone over a block of `[anchor, MASK, ..., MASK]` tokens conditioned on
//! target hidden states injected into its KV cache, and applies the greedy
//! Markov head (+ confidence head) to produce up to `block_size = 9` draft
//! tokens in a single parallel pass.
//!
//! It borrows the target model's token embedding and LM head (`&Mat`) at call
//! time: the drafter GGUF ships neither tensor (it shares the target's tied
//! Q6_K `token_embd.weight`).
//!
//! # Exact contract (validated against llama.cpp `src/models/dflash.cpp`,
//! `src/models/dspark.cpp` and `common/speculative.cpp`)
//!
//! * Draft layers (5): pre-norm RMSNorm -> GQA attention (16 q / 4 kv heads,
//!   head_dim 128, per-head q/k RMSNorm, full NeoX RoPE theta=1e6, non-causal
//!   attention over `context[0..pos)` + the whole block) -> residual ->
//!   pre-norm RMSNorm -> SwiGLU FFN (6144, SiLU(gate)*up) -> residual.
//!   Final RMSNorm (`output_norm`).
//! * The GGUF Q/K (and q_norm/k_norm) weights were permuted by the converter
//!   from the checkpoint's interleaved (GPT-J) RoPE layout into NeoX layout
//!   (`[even dims | odd dims]` per head), so plain NeoX RoPE on all 128 dims
//!   with 64 frequencies reproduces the reference exactly.
//! * Target conditioning (injection): for every committed context position
//!   `p` the target's residual-stream inputs to target layers `[3,7,11,19,23]`
//!   (= outputs of blocks 2,6,10,18,22) are concatenated to 10240 values,
//!   projected by `fc.weight` (10240 -> 2048, Q4_K), RMSNormed with
//!   `enc.output_norm`, then each layer `l` derives context K/V with
//!   `blk.l.attn_k/attn_v`; K gets per-head `attn_k_norm` + RoPE at position
//!   `p`, V is stored raw. There is no `attn_norm` before `wk`/`wv` here.
//! * Block: for `sample_from_anchor = true`, `n_draft` tokens per block:
//!   block token 0 = anchor token at position `pos`, block tokens 1..n_draft =
//!   `mask_token_id` (124893) at positions `pos+1..pos+n_draft`. Embeddings are
//!   raw rows of the target `token_embd` (no norm, no scale).
//! * Markov head (greedy, `markov_head_type = vanilla`, no rnn context):
//!   `prev = anchor`; for each draft slot `i`: `m = markov_w1[prev]` (rank 256
//!   embedding row), `bias = markov_w2 * m` (128000 logits), draft token =
//!   argmax(`base_logits[i] + bias`), then `prev = draft token`. The LM-head
//!   logits `base_logits[i]` are the shared target LM head applied to the
//!   final-normed hidden state of block slot `i`.
//! * Confidence head: `conf[i] = sigmoid(conf_w . [hidden_i ; m_i] + conf_b)`
//!   with `conf_w` shape [2304] (`n_embd + rank`), BF16 in the GGUF.
//!
//! The caller (target model + engine loop) is responsible for verification;
//! [`greedy_verify`] implements the exact greedy acceptance rule.

use crate::gguf::{
    Gguf, MetaValue, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
};
use crate::kernels::{dot_f32, Mat, MatData};
use crate::pool::{split_range, Pool};
use crate::quant::{
    dequant_q4k_block_opt, dequant_q6k_block, read_bf16, read_f16, Q4_K_PACKED_BYTES,
    Q6_K_BLOCK_BYTES, QK_K,
};
use std::path::Path;

thread_local! {
    /// Per-thread draft attention score scratch, reused across layers and
    /// drafting rounds (size grows with context; avoids reallocating every
    /// layer).
    static DRAFT_ATTN_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Architecture / layout parameters read from the drafter GGUF.
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Draft vocabulary size (== target vocab; `markov_w1` rows).
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub markov_rank: usize,
    /// Target layer-input ids, in feature-concatenation order. The GGUF value is
    /// `[3, 7, 11, 19, 23]`, i.e. the residual stream entering those blocks =
    /// hidden states after target blocks 2, 6, 10, 18, 22 (HF `target_layer_ids`).
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
}

impl DraftConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let arch = g.meta("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "dflash" {
            return Err(format!("draft: expected general.architecture 'dflash', got '{arch}'"));
        }
        let need_u64 = |k: &str| -> Result<u64, String> {
            g.meta_u64(k).ok_or_else(|| format!("draft: missing metadata '{k}'"))
        };
        let n_layer = need_u64("dflash.block_count")? as usize;
        let n_embd = need_u64("dflash.embedding_length")? as usize;
        let n_ff = need_u64("dflash.feed_forward_length")? as usize;
        let n_head = need_u64("dflash.attention.head_count")? as usize;
        let n_head_kv = match g.meta("dflash.attention.head_count_kv") {
            Some(MetaValue::Array(a)) => a
                .first()
                .and_then(|v| v.as_u64())
                .ok_or("draft: bad dflash.attention.head_count_kv")? as usize,
            Some(v) => v.as_u64().ok_or("draft: bad dflash.attention.head_count_kv")? as usize,
            None => return Err("draft: missing metadata 'dflash.attention.head_count_kv'".into()),
        };
        let head_dim = g
            .meta_u64("dflash.attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| n_embd / n_head);
        let eps = g.meta_f64("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let rope_theta = g.meta_f64("dflash.rope.freq_base").unwrap_or(1_000_000.0) as f32;
        let block_size = g.meta_u64("dflash.block_size").unwrap_or(9) as usize;
        let mask_token_id = g
            .meta_u64("tokenizer.ggml.mask_token_id")
            .or_else(|| g.meta_u64("dflash.mask_token_id"))
            .unwrap_or(124893) as u32;
        let sample_from_anchor = g
            .meta("dflash.sample_from_anchor")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true")))
            .unwrap_or(true);
        let target_layers: Vec<usize> = g
            .meta("dflash.target_layers")
            .and_then(|v| v.as_array())
            .ok_or("draft: missing metadata 'dflash.target_layers'")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let markov = g.tensor_info("markov_w1.weight")?;
        if markov.dims.len() < 2 {
            return Err("draft: markov_w1.weight must be 2D [rank, vocab]".into());
        }
        let markov_rank = markov.dims[0] as usize;
        let vocab = markov.dims[1] as usize;
        let has_conf = g.tensors.contains_key("conf_proj.weight");

        if n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err("draft: degenerate architecture dimensions".into());
        }
        if n_embd % QK_K != 0 || n_ff % QK_K != 0 || head_dim % 2 != 0 {
            return Err("draft: dimensions incompatible with QK_K / RoPE".into());
        }
        if n_head * head_dim != n_embd {
            return Err(format!(
                "draft: n_head*head_dim ({}*{}) != n_embd ({})",
                n_head, head_dim, n_embd
            ));
        }
        if n_head % n_head_kv != 0 {
            return Err("draft: n_head not divisible by n_head_kv".into());
        }
        if target_layers.is_empty() {
            return Err("draft: empty target_layers".into());
        }
        if block_size == 0 {
            return Err("draft: block_size must be >= 1".into());
        }
        // Unsupported variants: fail loudly instead of mis-loading.
        for t in ["joint_proj.weight", "markov_ctx_mix.weight", "mask_embd.weight", "d2t"] {
            if g.tensors.contains_key(t) {
                return Err(format!("draft: unsupported DSpark variant (tensor '{t}' present)"));
            }
        }
        if let Some(true) = g
            .meta("dflash.has_markov_context")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true")))
        {
            return Err("draft: unsupported DSpark variant (has_markov_context=true)".into());
        }
        if let Some(v) = g.meta_u64("dflash.rope.dimension_count") {
            if v as usize != head_dim {
                return Err(format!("draft: partial RoPE ({v} of {head_dim}) unsupported"));
            }
        }
        if let Some(true) = g
            .meta("dflash.attention.causal")
            .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true")))
        {
            return Err("draft: causal draft attention unsupported".into());
        }
        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab,
            eps,
            rope_theta,
            block_size,
            markov_rank,
            target_layers,
            mask_token_id,
            sample_from_anchor,
            has_confidence_head: has_conf,
        })
    }
}

struct DraftLayer {
    attn_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
}

/// Result of one drafting pass (greedy decode of the block + Markov chain).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftOutput {
    /// Draft token ids `d_0..d_{n-1}` (`n <= block_size`).
    pub tokens: Vec<u32>,
    /// Confidence per draft token in `(0, 1)` (`sigmoid` output); all `1.0`
    /// when the model has no confidence head.
    pub conf: Vec<f32>,
}

/// DSpark drafter with its feature-derived context KV cache.
pub struct DraftModel {
    pub config: DraftConfig,
    pool: Pool,
    /// Ring capacity of the feature-derived context KV cache (positions).
    cap: usize,
    /// Number of valid context positions `0..ctx_len`.
    ctx_len: usize,
    fast_gemm: bool,
    fc: Mat,
    /// Optional per-target-layer RMSNorm applied before `fc` (absent in LFM3).
    fc_norm: Option<Vec<f32>>,
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Vec<DraftLayer>,
    markov_w1: Mat, // [vocab, rank]
    markov_w2: Mat, // [vocab, rank]
    markov_w2_b: Option<Vec<f32>>,
    conf_w: Option<Vec<f32>>, // [rank + n_embd]
    conf_b: f32,
    inv_freq: Vec<f32>, // [head_dim / 2]
    /// Per layer: `[n_head_kv][cap][head_dim]`, K already normed + RoPE'd.
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    /// Reusable scratch buffers (base logits are vocab-sized per draft).
    ws_base: Vec<f32>,
    ws_bias: Vec<f32>,
    ws_m: Vec<f32>,
    ws_xnorm: Vec<f32>,
    ws_g: Vec<f32>,
    ws_kbuf: Vec<f32>,
    ws_vbuf: Vec<f32>,
    /// Reusable per-pass backbone scratch for `draft()` (taken out at pass
    /// start and returned at pass end, like `ws_base`/`ws_m`).
    ws_cur: Vec<f32>,
    ws_h: Vec<f32>,
    ws_q: Vec<f32>,
    ws_k: Vec<f32>,
    ws_v: Vec<f32>,
    ws_attn: Vec<f32>,
    ws_op: Vec<f32>,
    ws_h2: Vec<f32>,
    ws_gate: Vec<f32>,
    ws_up: Vec<f32>,
    ws_down: Vec<f32>,
    ws_hfin: Vec<f32>,
    /// Precomputed RoPE cos/sin tables sized [cap][head_dim/2] (identical
    /// f32 values to computing sin_cos per call).
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn load_vec(g: &Gguf, name: &str, expect_len: usize) -> Result<Vec<f32>, String> {
    let t = g.tensor_info(name)?;
    let ne: u64 = t.dims.iter().product();
    if ne as usize != expect_len {
        return Err(format!("{name}: expected {expect_len} values, got dims {:?}", t.dims));
    }
    let b = g.tensor_bytes(name)?;
    let mut v = Vec::with_capacity(expect_len);
    match t.ggml_type {
        GGML_TYPE_F32 => {
            if b.len() != expect_len * 4 {
                return Err(format!("{name}: bad F32 byte length"));
            }
            for c in b.chunks_exact(4) {
                v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        GGML_TYPE_BF16 => {
            if b.len() != expect_len * 2 {
                return Err(format!("{name}: bad BF16 byte length"));
            }
            for c in b.chunks_exact(2) {
                v.push(read_bf16(c));
            }
        }
        GGML_TYPE_F16 => {
            if b.len() != expect_len * 2 {
                return Err(format!("{name}: bad F16 byte length"));
            }
            for c in b.chunks_exact(2) {
                v.push(read_f16(c));
            }
        }
        ty => return Err(format!("{name}: unsupported vector ggml type {ty}")),
    }
    Ok(v)
}

fn load_mat(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    let t = g.tensor_info(name)?;
    if t.dims.len() < 2 || t.dims[0] as usize != cols || t.dims[1] as usize != rows {
        return Err(format!("{name}: expected dims [{cols}, {rows}], got {:?}", t.dims));
    }
    if t.dims.iter().skip(2).any(|&d| d != 1) {
        return Err(format!("{name}: expected 2D matrix, got dims {:?}", t.dims));
    }
    let b = g.tensor_bytes(name)?;
    match t.ggml_type {
        GGML_TYPE_F32 => {
            if b.len() != rows * cols * 4 {
                return Err(format!("{name}: bad F32 byte length"));
            }
            let mut v = Vec::with_capacity(rows * cols);
            for c in b.chunks_exact(4) {
                v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(Mat::from_f32(rows, cols, v))
        }
        GGML_TYPE_Q4_K => {
            if cols % QK_K != 0 {
                return Err(format!("{name}: Q4_K cols {cols} not multiple of 256"));
            }
            Ok(Mat::from_q4k_raw(rows, cols, b))
        }
        GGML_TYPE_Q6_K => {
            if cols % QK_K != 0 {
                return Err(format!("{name}: Q6_K cols {cols} not multiple of 256"));
            }
            Ok(Mat::from_q6k_raw(rows, cols, b))
        }
        ty => Err(format!("{name}: unsupported matrix ggml type {ty} (F32/Q4_K/Q6_K only)")),
    }
}

/// Dequantize one matrix row into `out` (exact f32).
fn dequant_row_into(mat: &Mat, r: usize, out: &mut [f32]) {
    assert!(r < mat.rows);
    let cols = mat.cols;
    assert_eq!(out.len(), cols);
    match &mat.data {
        MatData::F32(w) => out.copy_from_slice(&w[r * cols..(r + 1) * cols]),
        MatData::Q4K(w) => {
            // MatData::Q4K holds the packed 160-byte blocks (8 f16 scales,
            // 8 f16 mins, 128 interleaved nibbles).
            let stride = cols / QK_K * Q4_K_PACKED_BYTES;
            let row = &w[r * stride..(r + 1) * stride];
            for (b, blk) in row.chunks_exact(Q4_K_PACKED_BYTES).enumerate() {
                dequant_q4k_block_opt(blk, &mut out[b * QK_K..(b + 1) * QK_K]);
            }
        }
        MatData::Q6K(w) => {
            let stride = cols / QK_K * Q6_K_BLOCK_BYTES;
            let row = &w[r * stride..(r + 1) * stride];
            for (b, blk) in row.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
                dequant_q6k_block(blk, &mut out[b * QK_K..(b + 1) * QK_K]);
            }
        }
    }
}

/// Batched `y[t][rows] = W[rows, cols] * x[t][cols]` (row-major `x`, `y`).
///
/// `fast = true`: delegates to [`Mat::matmul`], which reads every weight row
/// once and uses the engine's int8-activation AVX2 kernels for all `t`
/// activation rows (Q4_K uses 8-row accumulator kernels there).
/// `fast = false`: exact f32 reference (dequantize row once, `dot_f32` per row)
/// — slow, used as the numerical reference in tests and debugging.
fn matmul_rows(mat: &Mat, x: &[f32], t: usize, y: &mut [f32], pool: &Pool, fast: bool) {
    let rows = mat.rows;
    let cols = mat.cols;
    if t == 0 || rows == 0 {
        return;
    }
    assert_eq!(x.len(), t * cols);
    assert_eq!(y.len(), t * rows);
    if fast {
        mat.matmul(x, t, y, pool);
        return;
    }
    let nthreads = pool.threads().min(rows).max(1);
    let yaddr = y.as_mut_ptr() as usize;
    pool.run(|idx| {
        if idx >= nthreads {
            return;
        }
        let (r0, r1) = split_range(rows, nthreads, idx);
        let yp = yaddr as *mut f32;
        let mut wrow = vec![0f32; cols];
        for r in r0..r1 {
            dequant_row_into(mat, r, &mut wrow);
            for tt in 0..t {
                let v = dot_f32(&wrow, &x[tt * cols..(tt + 1) * cols]);
                unsafe { *yp.add(tt * rows + r) = v };
            }
        }
    });
}

/// Batched matmuls for several matrices sharing one activation input,
/// quantized once and issued as a single pool region (one barrier instead
/// of one per matrix) via [`Mat::matmul_many`]. Guarded to the small-t
/// generic int8 path (`t <= 16`, W6 opt-in off): there `matmul_many` runs
/// exactly the same per-matrix `matmul_rows` kernels as sequential
/// [`matmul_rows`] calls, so outputs are bit-identical; larger `t` (e.g.
/// prefill injection) keeps the per-matrix calls and their GEMM dispatch.
fn matmul_many_rows(mats: &[&Mat], x: &[f32], t: usize, ys: &mut [&mut [f32]], pool: &Pool, fast: bool) {
    if fast && t <= 16 && std::env::var_os("BRR_W6").is_none() {
        Mat::matmul_many(mats, x, t, ys, pool);
        return;
    }
    for (m, y) in mats.iter().zip(ys.iter_mut()) {
        matmul_rows(m, x, t, y, pool, fast);
    }
}

#[inline]
fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    let mut ss = 0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * w[i];
    }
}

/// NeoX-style RoPE on `v` (len `head_dim`), full rotation, at absolute `pos`.
/// `inv_freq[i] = theta^(-2i/head_dim)` for `i in 0..head_dim/2`.
#[inline]
fn apply_rope_neox(v: &mut [f32], inv_freq: &[f32], pos: usize) {
    let hd = v.len();
    let half = hd / 2;
    debug_assert_eq!(inv_freq.len(), half);
    for i in 0..half {
        let angle = pos as f32 * inv_freq[i];
        let (s, c) = angle.sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

#[inline]
fn apply_rope_tbl(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let hd = v.len();
    let half = hd / 2;
    for i in 0..half {
        let a = v[i];
        let b = v[i + half];
        v[i] = a * cos[i] - b * sin[i];
        v[i + half] = b * cos[i] + a * sin[i];
    }
}

/// Apply RoPE using precomputed tables when `pos < cap`, else direct
/// sin_cos computation (identical f32 values either way).
fn rope_apply(v: &mut [f32], pos: usize, cap: usize, rope_cos: &[f32], rope_sin: &[f32], inv_freq: &[f32]) {
    let half = v.len() / 2;
    if pos < cap {
        apply_rope_tbl(v, &rope_cos[pos * half..(pos + 1) * half], &rope_sin[pos * half..(pos + 1) * half]);
    } else {
        apply_rope_neox(v, inv_freq, pos);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}




/// Parallel argmax of `base[i] + bias[i] (+ bias_b[i])` over the vocab.
/// Semantics match the serial scan (NaN skipped, ties to lowest id).
fn argmax_base_bias(base: &[f32], bias: &[f32], bias_b: Option<&[f32]>, pool: &Pool) -> u32 {
    debug_assert_eq!(base.len(), bias.len());
    let vocab = base.len();
    let nt = pool.threads().min(vocab.max(1));
    if nt <= 1 || vocab < 16384 {
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0usize;
        for i in 0..vocab {
            let z = base[i] + bias[i] + bias_b.map_or(0.0, |b| b[i]);
            if z > best {
                best = z;
                bi = i;
            }
        }
        return bi as u32;
    }
    let mut local = vec![(f32::NEG_INFINITY, 0u32); nt];
    let laddr = local.as_mut_ptr() as usize;
    let baddr = base.as_ptr() as usize;
    let biasaddr = bias.as_ptr() as usize;
    let bbaddr = bias_b.map_or(0usize, |b| b.as_ptr() as usize);
    let has_bb = bias_b.is_some();
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (v0, v1) = split_range(vocab, nt, idx);
        let mut best = f32::NEG_INFINITY;
        let mut bi = v0;
        for i in v0..v1 {
            let z = unsafe {
                *(((baddr as *const f32).add(i))) + *(((biasaddr as *const f32).add(i)))
                    + if has_bb { *(((bbaddr as *const f32).add(i))) } else { 0.0 }
            };
            if z > best {
                best = z;
                bi = i;
            }
        }
        unsafe {
            *(((laddr as *mut (f32, u32)).add(idx))) = (best, bi as u32);
        }
    });
    let mut best = f32::NEG_INFINITY;
    let mut bi = 0u32;
    for wi in 0..nt {
        let (v, id) = local[wi];
        if v > best {
            best = v;
            bi = id;
        }
    }
    bi
}

/// Per-layer inject post-processing: K RMSNorm (in place on the projected
/// rows) + RoPE, then copy K/V rows into the layer's ring cache slots.
/// `k_all`/`v_all` are `[n_pos, nkv]` row-major projected rows.
#[allow(clippy::too_many_arguments)]
fn inject_post_layer(
    k_all: &mut [f32],
    v_all: &[f32],
    kc: &mut [f32],
    vc: &mut [f32],
    n_pos: usize,
    nkv: usize,
    n_head_kv: usize,
    hd: usize,
    k_norm: &[f32],
    eps: f32,
    pos0: usize,
    cap: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
    inv_freq: &[f32],
) {
    for r in 0..n_pos {
        let p = pos0 + r;
        let slot = p % cap;
        let krow_all = &mut k_all[r * nkv..(r + 1) * nkv];
        crate::model::rmsnorm_heads8_inplace(krow_all, n_head_kv, hd, k_norm, eps);
        for kvh in 0..n_head_kv {
            let krow = &mut krow_all[kvh * hd..(kvh + 1) * hd];
            rope_apply(krow, p, cap, rope_cos, rope_sin, inv_freq);
            let dst = (kvh * cap + slot) * hd;
            kc[dst..dst + hd].copy_from_slice(krow);
            let vrow = &v_all[r * nkv + kvh * hd..r * nkv + (kvh + 1) * hd];
            vc[dst..dst + hd].copy_from_slice(vrow);
        }
    }
}

impl DraftModel {
    /// Load the drafter GGUF. `max_seq` bounds the feature-derived context KV
    /// ring (positions `0..max_seq` are kept; older positions are dropped from
    /// attention once the ring wraps). `threads` sizes the internal pool.
    pub fn load(path: &Path, max_seq: usize, threads: usize) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let g = Gguf::load(path)?;
        let cfg = DraftConfig::from_gguf(&g)?;
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.n_head_kv * hd;
        let n_target = cfg.target_layers.len();

        let fc = load_mat(&g, "fc.weight", d, n_target * d)?;
        let fc_norm = if g.tensors.contains_key("fc_norm.weight") {
            Some(load_vec(&g, "fc_norm.weight", n_target * d)?)
        } else {
            None
        };
        let enc_norm = load_vec(&g, "enc.output_norm.weight", d)?;
        let out_norm = load_vec(&g, "output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let layer = DraftLayer {
                attn_norm: load_vec(&g, &p("attn_norm.weight"), d)?,
                wq: load_mat(&g, &p("attn_q.weight"), d, d)?,
                wk: load_mat(&g, &p("attn_k.weight"), kv_dim, d)?,
                wv: load_mat(&g, &p("attn_v.weight"), kv_dim, d)?,
                wo: load_mat(&g, &p("attn_output.weight"), d, d)?,
                q_norm: load_vec(&g, &p("attn_q_norm.weight"), hd)?,
                k_norm: load_vec(&g, &p("attn_k_norm.weight"), hd)?,
                ffn_norm: load_vec(&g, &p("ffn_norm.weight"), d)?,
                ffn_gate: load_mat(&g, &p("ffn_gate.weight"), cfg.n_ff, d)?,
                ffn_up: load_mat(&g, &p("ffn_up.weight"), cfg.n_ff, d)?,
                ffn_down: load_mat(&g, &p("ffn_down.weight"), d, cfg.n_ff)?,
            };
            layers.push(layer);
        }

        let markov_w1 = load_mat(&g, "markov_w1.weight", cfg.vocab, cfg.markov_rank)?;
        let markov_w2 = load_mat(&g, "markov_w2.weight", cfg.vocab, cfg.markov_rank)?;
        let markov_w2_b = if g.tensors.contains_key("markov_w2.bias") {
            Some(load_vec(&g, "markov_w2.bias", cfg.vocab)?)
        } else {
            None
        };
        let (conf_w, conf_b) = if cfg.has_confidence_head {
            let w = load_vec(&g, "conf_proj.weight", d + cfg.markov_rank)?;
            let b = if g.tensors.contains_key("conf_proj.bias") {
                load_vec(&g, "conf_proj.bias", 1)?[0]
            } else {
                0.0
            };
            (Some(w), b)
        } else {
            (None, 0.0)
        };
        drop(g);

        let cap = max_seq.max(1);
        let kv_len = cfg.n_head_kv * cap * hd;
        let mut kv_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_v = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            kv_k.push(vec![0f32; kv_len]);
            kv_v.push(vec![0f32; kv_len]);
        }
        let mut inv_freq = vec![0f32; hd / 2];
        for (i, f) in inv_freq.iter_mut().enumerate() {
            *f = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
        }

        let pool = Pool::new(threads.max(1));
        eprintln!(
            "[draft] loaded {} layers, embd {}, vocab {}, block_size {}, rank {}, target_layers {:?}, kv_cap {}, threads {} in {:.2}s",
            cfg.n_layer, d, cfg.vocab, cfg.block_size, cfg.markov_rank, cfg.target_layers, cap, pool.threads(), t0.elapsed().as_secs_f32()
        );
        let half = hd / 2;
        let mut rope_cos = vec![0f32; cap * half];
        let mut rope_sin = vec![0f32; cap * half];
        for p in 0..cap {
            for i in 0..half {
                let (sn, cs) = (p as f32 * inv_freq[i]).sin_cos();
                rope_cos[p * half + i] = cs;
                rope_sin[p * half + i] = sn;
            }
        }
        Ok(Self {
            config: cfg,
            pool,
            cap,
            ctx_len: 0,
            fast_gemm: true,
            fc,
            fc_norm,
            enc_norm,
            out_norm,
            layers,
            markov_w1,
            markov_w2,
            markov_w2_b,
            conf_w,
            conf_b,
            inv_freq,
            kv_k,
            kv_v,
            ws_base: Vec::new(),
            ws_bias: Vec::new(),
            ws_m: Vec::new(),
            ws_xnorm: Vec::new(),
            ws_g: Vec::new(),
            ws_kbuf: Vec::new(),
            ws_vbuf: Vec::new(),
            ws_cur: Vec::new(),
            ws_h: Vec::new(),
            ws_q: Vec::new(),
            ws_k: Vec::new(),
            ws_v: Vec::new(),
            ws_attn: Vec::new(),
            ws_op: Vec::new(),
            ws_h2: Vec::new(),
            ws_gate: Vec::new(),
            ws_up: Vec::new(),
            ws_down: Vec::new(),
            ws_hfin: Vec::new(),
            rope_cos,
            rope_sin,
        })
    }

    /// Use the int8-activation GEMM kernels (default `true`). `false` switches
    /// every quantized matmul to the exact f32 dequant reference path (for
    /// numerical tests / debugging).
    pub fn set_fast_gemm(&mut self, on: bool) {
        self.fast_gemm = on;
    }

    pub fn fast_gemm(&self) -> bool {
        self.fast_gemm
    }

    /// Number of committed context positions whose target features have been
    /// injected (positions `0..ctx_len`).
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn kv_cap(&self) -> usize {
        self.cap
    }

    /// Number of f32 values expected per injected token row:
    /// `target_layers.len() * n_embd`.
    pub fn tap_width(&self) -> usize {
        self.config.target_layers.len() * self.config.n_embd
    }

    /// Forget the whole draft context.
    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Logical rollback of the draft context to `n` positions (ring slots are
    /// simply overwritten by the next `inject` at `pos0 == n`).
    pub fn truncate(&mut self, n: usize) {
        self.ctx_len = self.ctx_len.min(n);
    }

    /// Inject target hidden-state taps for newly committed context positions.
    ///
    /// * `taps`: `n_pos` rows of `tap_width()` f32 values; row `r` holds, for
    ///   token position `pos0 + r`, the concatenation over
    ///   `config.target_layers` (in that order) of the target residual stream
    ///   *entering* those layers (`target_layers[k] == 0` means the token
    ///   embedding row).
    /// * `pos0` must equal the current `ctx_len()` (append-only). After
    ///   verification of a block anchored at `P` with `a` accepted drafts,
    ///   inject `a + 1` rows starting at `P` (anchor + accepted drafts); the
    ///   trailing bonus token is the next anchor and stays out of the context.
    pub fn inject(&mut self, taps: &[f32], pos0: usize, n_pos: usize) -> Result<(), String> {
        let c = &self.config;
        let d = c.n_embd;
        let hd = c.head_dim;
        let n_target = c.target_layers.len();
        if taps.len() != n_pos * n_target * d {
            return Err(format!(
                "draft::inject: taps len {} != {} rows * {}",
                taps.len(),
                n_pos,
                n_target * d
            ));
        }
        if pos0 != self.ctx_len {
            return Err(format!("draft::inject: pos0 {} != ctx_len {}", pos0, self.ctx_len));
        }
        if n_pos == 0 {
            return Ok(());
        }

        // Optional phase profiling: BRR_DRAFT_INJECT_PROF=1 prints one line
        // per inject (used by the wave-4 inject A/B measurements).
        let prof = std::env::var_os("BRR_DRAFT_INJECT_PROF").is_some();
        let t_start = std::time::Instant::now();

        // Optional per-target-layer RMSNorm before fc. When absent (the
        // shipped LFM3 drafter), borrow `taps` directly instead of copying
        // what can be tens of MB on a long prefill. When present, norm into
        // the reusable `ws_xnorm` scratch instead of allocating per call
        // (same scalar rmsnorm_inplace arithmetic as before).
        let mut x_scratch = std::mem::take(&mut self.ws_xnorm);
        let x: &[f32] = if let Some(fnw) = &self.fc_norm {
            if x_scratch.len() < taps.len() {
                x_scratch.resize(taps.len(), 0.0);
            }
            x_scratch[..taps.len()].copy_from_slice(taps);
            for r in 0..n_pos {
                for k in 0..n_target {
                    let off = (r * n_target + k) * d;
                    rmsnorm_inplace(&mut x_scratch[off..off + d], &fnw[k * d..(k + 1) * d], c.eps);
                }
            }
            &x_scratch[..taps.len()]
        } else {
            taps
        };

        // Feature fusion: fc -> enc.output_norm. g: [n_pos, d]. The norm is
        // applied in place (bit-identical kernels to the out-of-place form;
        // see `model::rmsnorm_rows_inplace`) instead of copying/allocating g.
        let mut g_v = std::mem::take(&mut self.ws_g);
        if g_v.len() < n_pos * d {
            g_v.resize(n_pos * d, 0.0);
        }
        let g: &mut [f32] = &mut g_v[..n_pos * d];
        matmul_rows(&self.fc, x, n_pos, g, &self.pool, self.fast_gemm);
        self.ws_xnorm = x_scratch;
        let t_fc = t_start.elapsed();
        crate::model::rmsnorm_rows_inplace(g, n_pos, d, &self.enc_norm, c.eps);
        let t_norm = t_start.elapsed();

        // Per-layer K/V projection into stacked [layer][n_pos][nkv] buffers,
        // then K norm/RoPE + cache copy (`inject_post_layer`). Small-t fast
        // path (`n_pos <= 16`, the same guard as `matmul_many_rows`): one
        // `Mat::matmul_many` over every layer's wk/wv (all share the normed
        // input `g` and cols) instead of one quant build + barrier per
        // layer; each matrix still runs its identical generic kernel.
        // Larger t (prefill injection) keeps the per-layer calls and their
        // default GEMM dispatch exactly as before (measured neutral at
        // t=512: fused multi-GEMM panel contention offsets the shared ActB
        // build). The slow f32 reference path and opt-in W6 also stay
        // sequential.
        let nkv = c.n_head_kv * hd;
        let cap = self.cap;
        let nl = c.n_layer;
        let per = n_pos * nkv;
        let mut kbuf_v = std::mem::take(&mut self.ws_kbuf);
        let mut vbuf_v = std::mem::take(&mut self.ws_vbuf);
        if kbuf_v.len() < nl * per {
            kbuf_v.resize(nl * per, 0.0);
        }
        if vbuf_v.len() < nl * per {
            vbuf_v.resize(nl * per, 0.0);
        }
        let fused_all = self.fast_gemm
            && n_pos <= 16
            && std::env::var_os("BRR_W6").is_none()
            && std::env::var_os("BRR_DRAFT_INJECT_SEQ").is_none();
        let t_wkwv;
        let t_post;
        if fused_all && nl > 0 {
            let mut mats: Vec<&Mat> = Vec::with_capacity(2 * nl);
            for layer in &self.layers {
                mats.push(&layer.wk);
                mats.push(&layer.wv);
            }
            let mut ys: Vec<&mut [f32]> = Vec::with_capacity(2 * nl);
            {
                let mut kch = kbuf_v[..nl * per].chunks_mut(per);
                let mut vch = vbuf_v[..nl * per].chunks_mut(per);
                for _ in 0..nl {
                    ys.push(kch.next().expect("kbuf chunk"));
                    ys.push(vch.next().expect("vbuf chunk"));
                }
            }
            Mat::matmul_many(&mats, g, n_pos, &mut ys, &self.pool);
        } else if nl > 0 {
            for l in 0..nl {
                let layer = &self.layers[l];
                let k_l = &mut kbuf_v[l * per..(l + 1) * per];
                let v_l = &mut vbuf_v[l * per..(l + 1) * per];
                matmul_many_rows(
                    &[&layer.wk, &layer.wv],
                    g,
                    n_pos,
                    &mut [k_l, v_l],
                    &self.pool,
                    self.fast_gemm,
                );
            }
        }
        let t_wk = t_start.elapsed();
        t_wkwv = t_wk - t_norm;
        // Cache-write post-processing. Serial for small injects; parallel
        // over (layer,row) tasks for large ones (prefill), where the serial
        // norm+RoPE+copy otherwise costs several ms single-threaded. Each
        // task runs the identical per-row arithmetic on disjoint rows/slots
        // (slots are distinct iff `n_pos <= cap`, hence that guard), so the
        // resulting KV cache is bit-identical either way.
        let post_tasks = nl * n_pos;
        let post_parallel = post_tasks * nkv >= 65536
            && n_pos <= cap
            && self.pool.threads() > 1
            && std::env::var_os("BRR_DRAFT_INJECT_SEQPOST").is_none();
        if post_parallel {
            let nt = self.pool.threads().min(post_tasks).max(1);
            let kaddr = kbuf_v.as_mut_ptr() as usize;
            let vaddr = vbuf_v.as_ptr() as usize;
            let kc_ptrs: Vec<usize> = self.kv_k.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
            let vc_ptrs: Vec<usize> = self.kv_v.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
            let kn_ptrs: Vec<usize> = self.layers.iter().map(|l| l.k_norm.as_ptr() as usize).collect();
            let cosaddr = self.rope_cos.as_ptr() as usize;
            let sinaddr = self.rope_sin.as_ptr() as usize;
            let invaddr = self.inv_freq.as_ptr() as usize;
            let eps = c.eps;
            let n_head_kv = c.n_head_kv;
            self.pool.run(|idx| {
                if idx >= nt {
                    return;
                }
                let (t0, t1) = split_range(post_tasks, nt, idx);
                for task in t0..t1 {
                    let l = task / n_pos;
                    let r = task % n_pos;
                    let p = pos0 + r;
                    let slot = p % cap;
                    unsafe {
                        let krow_all = std::slice::from_raw_parts_mut((kaddr as *mut f32).add(l * per + r * nkv), nkv);
                        let kn = std::slice::from_raw_parts(kn_ptrs[l] as *const f32, hd);
                        crate::model::rmsnorm_heads8_inplace(krow_all, n_head_kv, hd, kn, eps);
                        let cos = std::slice::from_raw_parts(cosaddr as *const f32, cap * (hd / 2));
                        let sin = std::slice::from_raw_parts(sinaddr as *const f32, cap * (hd / 2));
                        let invf = std::slice::from_raw_parts(invaddr as *const f32, hd / 2);
                        let kc = kc_ptrs[l] as *mut f32;
                        let vc = vc_ptrs[l] as *mut f32;
                        for kvh in 0..n_head_kv {
                            let krow = &mut krow_all[kvh * hd..(kvh + 1) * hd];
                            rope_apply(krow, p, cap, cos, sin, invf);
                            let dst = (kvh * cap + slot) * hd;
                            std::ptr::copy_nonoverlapping(krow.as_ptr(), kc.add(dst), hd);
                            let vrow = (vaddr as *const f32).add(l * per + r * nkv + kvh * hd);
                            std::ptr::copy_nonoverlapping(vrow, vc.add(dst), hd);
                        }
                    }
                }
            });
        } else {
            for l in 0..nl {
                let kc = &mut self.kv_k[l];
                let vc = &mut self.kv_v[l];
                let k_norm = &self.layers[l].k_norm;
                let k_all = &mut kbuf_v[l * per..(l + 1) * per];
                let v_all = &vbuf_v[l * per..(l + 1) * per];
                inject_post_layer(
                    k_all, v_all, kc, vc, n_pos, nkv, c.n_head_kv, hd, k_norm, c.eps, pos0, cap,
                    &self.rope_cos, &self.rope_sin, &self.inv_freq,
                );
            }
        }
        t_post = t_start.elapsed() - t_wk;
        if prof {
            let t_end = t_start.elapsed();
            eprintln!(
                "[inject prof] n_pos={} fused={} fc {:.3} ms, norm {:.3} ms, wk_wv {:.3} ms, post {:.3} ms, total {:.3} ms",
                n_pos,
                fused_all,
                t_fc.as_secs_f32() * 1e3,
                (t_norm - t_fc).as_secs_f32() * 1e3,
                t_wkwv.as_secs_f32() * 1e3,
                t_post.as_secs_f32() * 1e3,
                t_end.as_secs_f32() * 1e3
            );
        }
        self.ws_g = g_v;
        self.ws_kbuf = kbuf_v;
        self.ws_vbuf = vbuf_v;
        self.ctx_len += n_pos;
        Ok(())
    }

    /// One drafting pass: propose `n_draft` tokens (`1..=block_size`) for the
    /// block anchored at `anchor_id` / position `pos` (`pos` must equal
    /// `ctx_len()`). Greedy Markov decoding; also returns the confidence head
    /// output per draft token. `token_embd` (`[vocab, n_embd]`) and `lm_head`
    /// (`[vocab, n_embd]`) are the target's shared embedding / output matrices.
    pub fn draft(
        &mut self,
        token_embd: &Mat,
        lm_head: &Mat,
        anchor_id: u32,
        pos: usize,
        n_draft: usize,
        pmin: f32,
    ) -> Result<DraftOutput, String> {
        let c = &self.config;
        let d = c.n_embd;
        let hd = c.head_dim;
        let nq = c.n_head * hd;
        let nkv = c.n_head_kv * hd;
        if n_draft == 0 || n_draft > c.block_size {
            return Err(format!(
                "draft::draft: n_draft {} out of range 1..={}",
                n_draft, c.block_size
            ));
        }
        if pos != self.ctx_len {
            return Err(format!("draft::draft: pos {} != ctx_len {}", pos, self.ctx_len));
        }
        if token_embd.cols != d || lm_head.cols != d || lm_head.rows != c.vocab {
            return Err(format!(
                "draft::draft: shared matrices have wrong shape: token_embd [{},{}], lm_head [{},{}] (need cols {} and lm_head rows {})",
                token_embd.rows, token_embd.cols, lm_head.rows, lm_head.cols, d, c.vocab
            ));
        }
        if anchor_id as usize >= token_embd.rows || c.mask_token_id as usize >= token_embd.rows {
            return Err("draft::draft: token id out of embedding range".into());
        }

        // sample_from_anchor = true: block = [anchor, mask x (n-1)], every slot
        // yields a draft. false (EAGLE3-style bonus-anchor): block = [anchor,
        // mask x n], slot 0 is a bonus slot and slots 1..=n yield the drafts.
        let first_slot = if c.sample_from_anchor { 0 } else { 1 };
        let n_block = n_draft + first_slot;

        // Optional phase profiling: set BRR_DRAFT_PROF=1 to print one line per pass.
        let prof = std::env::var_os("BRR_DRAFT_PROF").is_some();
        let t_start = std::time::Instant::now();

        // 1. Block embeddings (raw target token_embd rows, no norm/scale).
        // Scratch buffers are reused across passes (taken out here,
        // returned at the end); every element is overwritten below.
        let mut cur = std::mem::take(&mut self.ws_cur);
        cur.resize(n_block * d, 0.0);
        dequant_row_into(token_embd, anchor_id as usize, &mut cur[..d]);
        if n_block > 1 {
            // All mask slots share one embedding row: dequantize once and
            // copy the identical row into the remaining slots.
            dequant_row_into(token_embd, c.mask_token_id as usize, &mut cur[d..2 * d]);
            for i in 2..n_block {
                cur.copy_within(d..2 * d, i * d);
            }
        }
        let t_embed = t_start.elapsed();

        // 2. Draft backbone.
        let scale = 1.0 / (hd as f32).sqrt();
        let nrep = c.n_head / c.n_head_kv;
        let cap = self.cap;
        let ctx_lo = self.ctx_len.saturating_sub(cap);
        let n_ctx = self.ctx_len - ctx_lo;
        // Reused per-layer scratch (avoids ~50 zero-initialized allocations
        // per drafting pass; every buffer is fully overwritten or zeroed).
        let nf = c.n_ff;
        let mut h = std::mem::take(&mut self.ws_h);
        h.resize(n_block * d, 0.0);
        let mut q = std::mem::take(&mut self.ws_q);
        q.resize(n_block * nq, 0.0);
        let mut k = std::mem::take(&mut self.ws_k);
        k.resize(n_block * nkv, 0.0);
        let mut v = std::mem::take(&mut self.ws_v);
        v.resize(n_block * nkv, 0.0);
        let mut attn = std::mem::take(&mut self.ws_attn);
        attn.resize(n_block * nq, 0.0);
        let mut op = std::mem::take(&mut self.ws_op);
        op.resize(n_block * d, 0.0);
        let mut h2 = std::mem::take(&mut self.ws_h2);
        h2.resize(n_block * d, 0.0);
        let mut gate = std::mem::take(&mut self.ws_gate);
        gate.resize(n_block * nf, 0.0);
        let mut up = std::mem::take(&mut self.ws_up);
        up.resize(n_block * nf, 0.0);
        let mut down = std::mem::take(&mut self.ws_down);
        down.resize(n_block * d, 0.0);
        for l in 0..c.n_layer {
            let layer = &self.layers[l];

            // pre-attn norm + q/k/v projections
            crate::model::rmsnorm_rows(&cur, n_block, d, &layer.attn_norm, c.eps, &mut h);
            matmul_many_rows(
                &[&layer.wq, &layer.wk, &layer.wv],
                &h,
                n_block,
                &mut [&mut q, &mut k, &mut v],
                &self.pool,
                self.fast_gemm,
            );
            // per-head q/k RMSNorm + full NeoX RoPE at pos+i
            for i in 0..n_block {
                let p = pos + i;
                let qrow = &mut q[i * nq..(i + 1) * nq];
                crate::model::rmsnorm_heads8_inplace(qrow, c.n_head, hd, &layer.q_norm, c.eps);
                for hh in 0..c.n_head {
                    let qh = &mut qrow[hh * hd..(hh + 1) * hd];
                    rope_apply(qh, p, cap, &self.rope_cos, &self.rope_sin, &self.inv_freq);
                }
                let krow = &mut k[i * nkv..(i + 1) * nkv];
                crate::model::rmsnorm_heads8_inplace(krow, c.n_head_kv, hd, &layer.k_norm, c.eps);
                for kvh in 0..c.n_head_kv {
                    let kh = &mut krow[kvh * hd..(kvh + 1) * hd];
                    rope_apply(kh, p, cap, &self.rope_cos, &self.rope_sin, &self.inv_freq);
                }
            }

            // Non-causal attention over [context 0..ctx_len) + whole block,
            // organized by KV head: each K/V row is streamed from DRAM once
            // per KV head and reused from cache for all block queries and
            // query heads in the group (previously every (token,head) task
            // re-scanned the whole context). Parallel over KV heads.
            let kc = &self.kv_k[l];
            let vc = &self.kv_v[l];
            attn.fill(0.0);
            {
                let npos = n_ctx + n_block;
                let nt = self.pool.threads().min(c.n_head_kv).max(1);
                let out_addr = attn.as_mut_ptr() as usize;
                let q_ref: &[f32] = &q;
                let k_ref: &[f32] = &k;
                let v_ref: &[f32] = &v;
                let ctx_len = self.ctx_len;
                let pool = &self.pool;
                pool.run(|wid| {
                    if wid >= nt {
                        return;
                    }
                    let (kvh0, kvh1) = split_range(c.n_head_kv, nt, wid);
                    let nrows = n_block * nrep;
                    DRAFT_ATTN_SCORES.with(|cell| {
                    let mut scores_buf = cell.borrow_mut();
                    let need = nrows * npos;
                    if scores_buf.len() < need {
                        scores_buf.resize(need, 0.0);
                    }
                    let scores: &mut [f32] = &mut scores_buf[..need];
                    for kvh in kvh0..kvh1 {
                        let kb = kvh * cap * hd;
                        // Scores for ctx positions.
                        for (idx, j) in (ctx_lo..ctx_len).enumerate() {
                            let slot = j % cap;
                            let kj = &kc[kb + slot * hd..kb + (slot + 1) * hd];
                            for i in 0..n_block {
                                for hl in 0..nrep {
                                    let hh = kvh * nrep + hl;
                                    let qh = &q_ref[i * nq + hh * hd..i * nq + (hh + 1) * hd];
                                    scores[(i * nrep + hl) * npos + idx] = dot_f32(qh, kj) * scale;
                                }
                            }
                        }
                        // Scores for block positions.
                        for i2 in 0..n_block {
                            let idx = n_ctx + i2;
                            let kj = &k_ref[i2 * nkv + kvh * hd..i2 * nkv + (kvh + 1) * hd];
                            for i in 0..n_block {
                                for hl in 0..nrep {
                                    let hh = kvh * nrep + hl;
                                    let qh = &q_ref[i * nq + hh * hd..i * nq + (hh + 1) * hd];
                                    scores[(i * nrep + hl) * npos + idx] = dot_f32(qh, kj) * scale;
                                }
                            }
                        }
                        for row in scores.chunks_mut(npos) {
                            crate::kernels::softmax_inplace(row);
                        }
                        // Weighted V accumulation (attn is zero-initialized).
                        for (idx, j) in (ctx_lo..ctx_len).enumerate() {
                            let slot = j % cap;
                            let vj = &vc[kb + slot * hd..kb + (slot + 1) * hd];
                            for i in 0..n_block {
                                for hl in 0..nrep {
                                    let hh = kvh * nrep + hl;
                                    let w = scores[(i * nrep + hl) * npos + idx];
                                    let outh = unsafe {
                                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(i * nq + hh * hd), hd)
                                    };
                                    for x in 0..hd {
                                        outh[x] += w * vj[x];
                                    }
                                }
                            }
                        }
                        for i2 in 0..n_block {
                            let idx = n_ctx + i2;
                            let vj = &v_ref[i2 * nkv + kvh * hd..i2 * nkv + (kvh + 1) * hd];
                            for i in 0..n_block {
                                for hl in 0..nrep {
                                    let hh = kvh * nrep + hl;
                                    let w = scores[(i * nrep + hl) * npos + idx];
                                    let outh = unsafe {
                                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(i * nq + hh * hd), hd)
                                    };
                                    for x in 0..hd {
                                        outh[x] += w * vj[x];
                                    }
                                }
                            }
                        }
                    }
                    });
                });
            }

            // output projection + residual
            matmul_rows(&layer.wo, &attn, n_block, &mut op, &self.pool, self.fast_gemm);
            for (x, y) in cur.iter_mut().zip(op.iter()) {
                *x += *y;
            }

            // FFN: pre-norm -> silu(gate) * up -> down + residual
            crate::model::rmsnorm_rows(&cur, n_block, d, &layer.ffn_norm, c.eps, &mut h2);
            matmul_many_rows(
                &[&layer.ffn_gate, &layer.ffn_up],
                &h2,
                n_block,
                &mut [&mut gate, &mut up],
                &self.pool,
                self.fast_gemm,
            );
            crate::kernels::silu_mul_par(&mut gate, &up, &self.pool);
            matmul_rows(&layer.ffn_down, &gate, n_block, &mut down, &self.pool, self.fast_gemm);
            for (x, y) in cur.iter_mut().zip(down.iter()) {
                *x += *y;
            }
        }

        let t_layers = t_start.elapsed();

        // 3. Final norm for every block slot.
        let mut hfin = std::mem::take(&mut self.ws_hfin);
        hfin.resize(n_block * d, 0.0);
        crate::model::rmsnorm_rows(&cur, n_block, d, &self.out_norm, c.eps, &mut hfin);
        let t_norm = t_start.elapsed();

        // 4. Shared LM head on the draft-yielding slots -> base logits [n_draft, vocab].
        let vocab = c.vocab;
        let mut base_v = std::mem::take(&mut self.ws_base);
        if base_v.len() < n_draft * vocab {
            base_v.resize(n_draft * vocab, 0.0);
        }
        let base: &mut [f32] = &mut base_v[..n_draft * vocab];
        {
            let hsel = &hfin[first_slot * d..(first_slot + n_draft) * d];
            matmul_rows(lm_head, hsel, n_draft, base, &self.pool, self.fast_gemm);
        }
        let t_lm = t_start.elapsed();

        // 5. Greedy Markov chain (+ confidence head).
        let mut tokens = Vec::with_capacity(n_draft);
        let mut conf = Vec::with_capacity(n_draft);
        let mut prev = anchor_id;
        let mut m_v = std::mem::take(&mut self.ws_m);
        if m_v.len() < c.markov_rank {
            m_v.resize(c.markov_rank, 0.0);
        }
        let m: &mut [f32] = &mut m_v[..c.markov_rank];
        let mut bias_v = std::mem::take(&mut self.ws_bias);
        if bias_v.len() < vocab {
            bias_v.resize(vocab, 0.0);
        }
        let bias: &mut [f32] = &mut bias_v[..vocab];
        for k in 0..n_draft {
            let slot = k + first_slot;
            // m = markov_w1[prev]
            if prev as usize >= c.vocab {
                return Err("draft::draft: prev token out of vocab range".into());
            }
            dequant_row_into(&self.markov_w1, prev as usize, &mut *m);
            // bias = markov_w2 * m (+ optional bias)
            self.markov_w2.matvec(m, &mut *bias, &self.pool);
            // argmax(base_k + bias (+ optional bias)) fused/parallel; the
            // optional markov bias add is folded into the scan.
            let base_k = &base[k * vocab..(k + 1) * vocab];
            let best = argmax_base_bias(base_k, bias, self.markov_w2_b.as_deref(), &self.pool) as usize;
            // confidence = sigmoid(w . [h_final(slot) ; m] + b)
            let cf = if let Some(cw) = &self.conf_w {
                let hk = &hfin[slot * d..(slot + 1) * d];
                let s = self.conf_b
                    + dot_f32(&cw[..d], hk)
                    + dot_f32(&cw[d..d + c.markov_rank], &m);
                sigmoid(s)
            } else {
                1.0
            };
            tokens.push(best as u32);
            conf.push(cf);
            prev = best as u32;
            // Confidence early-stop: once a slot falls below `pmin`, further
            // Markov matvecs (18 MB each) would only be truncated by the
            // caller, so stop the chain here (first token is always kept,
            // matching the caller's max(1) truncation semantics).
            if pmin > 0.0 && cf < pmin {
                break;
            }
        }
        if prof {
            let t_end = t_start.elapsed();
            eprintln!(
                "[draft prof] n={} fast={} total {:.1} ms: embed {:.1}, layers {:.1}, norm {:.1}, lm_head {:.1}, markov {:.1}",
                n_draft,
                self.fast_gemm,
                t_end.as_secs_f32() * 1e3,
                t_embed.as_secs_f32() * 1e3,
                (t_layers - t_embed).as_secs_f32() * 1e3,
                (t_norm - t_layers).as_secs_f32() * 1e3,
                (t_lm - t_norm).as_secs_f32() * 1e3,
                (t_end - t_lm).as_secs_f32() * 1e3
            );
        }
        self.ws_base = base_v;
        self.ws_bias = bias_v;
        self.ws_m = m_v;
        self.ws_cur = cur;
        self.ws_h = h;
        self.ws_q = q;
        self.ws_k = k;
        self.ws_v = v;
        self.ws_attn = attn;
        self.ws_op = op;
        self.ws_h2 = h2;
        self.ws_gate = gate;
        self.ws_up = up;
        self.ws_down = down;
        self.ws_hfin = hfin;
        Ok(DraftOutput { tokens, conf })
    }
}

/// Exact greedy verification of a draft block.
///
/// `target_next[i]` is the target model's greedy next token at verification row
/// `i` (`0..=draft.len()`), where target row 0 is the anchor token and row `i`
/// (`i >= 1`) is `draft[i-1]`. Returns `(accepted, ids)`:
/// * `accepted` = number of leading draft tokens that match the target argmax,
/// * `ids` = accepted drafts followed by the target's own next token (the
///   bonus / correction token). `ids.len() == accepted + 1`.
///
/// After a verified block anchored at position `P`: `ids[..accepted]` are the
/// drafts that become committed context at `P+1..=P+accepted`, `ids.last()` is
/// the new anchor at position `P + accepted + 1`, and the target context should
/// be rewound to `P + accepted + 1`. The context rows to inject into the
/// drafter are rows `0..=accepted` starting at `P` (anchor + accepted drafts).
pub fn greedy_verify(draft: &[u32], target_next: &[u32]) -> (usize, Vec<u32>) {
    assert_eq!(target_next.len(), draft.len() + 1, "need one target row per draft token + bonus row");
    let mut accepted = 0usize;
    while accepted < draft.len() && draft[accepted] == target_next[accepted] {
        accepted += 1;
    }
    let mut ids = Vec::with_capacity(accepted + 1);
    ids.extend_from_slice(&draft[..accepted]);
    ids.push(target_next[accepted]);
    (accepted, ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_verify_partial_and_full() {
        // First mismatch at index 0: no drafts accepted, bonus = target argmax.
        let (a, ids) = greedy_verify(&[5, 6, 7], &[9, 1, 2, 3]);
        assert_eq!(a, 0);
        assert_eq!(ids, vec![9]);
        // Mismatch at index 2.
        let (a, ids) = greedy_verify(&[5, 6, 7], &[5, 6, 9, 1]);
        assert_eq!(a, 2);
        assert_eq!(ids, vec![5, 6, 9]);
        // All drafts accepted: bonus comes from the last target row.
        let (a, ids) = greedy_verify(&[5, 6, 7], &[5, 6, 7, 4]);
        assert_eq!(a, 3);
        assert_eq!(ids, vec![5, 6, 7, 4]);
    }

    #[test]
    fn rope_neox_matches_reference_formula() {
        // For i < half, pair (v[i], v[i+half]) is rotated by pos * theta^(-2i/hd).
        let hd = 8usize;
        let theta = 1_000_000.0f32;
        let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32)).collect();
        let mut v = vec![0.3f32, -1.2, 0.7, 2.0, 0.5, 0.25, -0.9, 1.5];
        let orig = v.clone();
        apply_rope_neox(&mut v, &inv, 7);
        for i in 0..hd / 2 {
            let ang = 7.0f32 * inv[i];
            let (s, c) = ang.sin_cos();
            let a = orig[i];
            let b = orig[i + hd / 2];
            assert!((v[i] - (a * c - b * s)).abs() < 1e-6);
            assert!((v[i + hd / 2] - (b * c + a * s)).abs() < 1e-6);
        }
        // Round-trip at pos 0 is identity.
        let mut w = orig.clone();
        apply_rope_neox(&mut w, &inv, 0);
        for i in 0..hd {
            assert!((w[i] - orig[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn rmsnorm_basic() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0f32; 4];
        rmsnorm_into(&x, &w, 1e-6, &mut out);
        // mean square = 7.5
        let inv = 1.0 / (7.5f32 + 1e-6).sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] * inv).abs() < 1e-6);
        }
    }

    /// Deterministic synthetic target-feature rows (broadcast over 5 layers).
    fn synth_taps(n_pos: usize, n_target: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut out = vec![0f32; n_pos * n_target * d];
        for (i, v) in out.iter_mut().enumerate() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
            let layer = (i / d) % n_target;
            *v = u * (0.5 + 0.1 * layer as f32);
        }
        out
    }

    /// Build a tiny synthetic DraftModel (F32 weights) for inject tests.
    fn synth_draft_model(n_pool: usize) -> DraftModel {
        let (nl, d, nkvh, hd, nff) = (2usize, 256usize, 2usize, 64usize, 512usize);
        let nkv = nkvh * hd;
        let cap = 512usize;
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u64 << 24) as f32)) * 0.2 - 0.1
        };
        let rand_mat = |rows: usize, cols: usize, rnd: &mut dyn FnMut() -> f32| {
            Mat::from_f32(rows, cols, (0..rows * cols).map(|_| rnd()).collect())
        };
        let rand_vec = |n: usize, rnd: &mut dyn FnMut() -> f32| (0..n).map(|_| rnd() + 0.5).collect::<Vec<f32>>();
        let mut layers = Vec::new();
        for _ in 0..nl {
            layers.push(DraftLayer {
                attn_norm: rand_vec(d, &mut rnd),
                wq: rand_mat(d, d, &mut rnd),
                wk: rand_mat(nkv, d, &mut rnd),
                wv: rand_mat(nkv, d, &mut rnd),
                wo: rand_mat(d, d, &mut rnd),
                q_norm: rand_vec(hd, &mut rnd),
                k_norm: rand_vec(hd, &mut rnd),
                ffn_norm: rand_vec(d, &mut rnd),
                ffn_gate: rand_mat(nff, d, &mut rnd),
                ffn_up: rand_mat(nff, d, &mut rnd),
                ffn_down: rand_mat(d, nff, &mut rnd),
            });
        }
        let theta = 1_000_000.0f32;
        let inv_freq: Vec<f32> = (0..hd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32)).collect();
        let half = hd / 2;
        let mut rope_cos = vec![0f32; cap * half];
        let mut rope_sin = vec![0f32; cap * half];
        for p in 0..cap {
            for i in 0..half {
                let (sn, cs) = (p as f32 * inv_freq[i]).sin_cos();
                rope_cos[p * half + i] = cs;
                rope_sin[p * half + i] = sn;
            }
        }
        let kv_len = nkvh * cap * hd;
        DraftModel {
            config: DraftConfig {
                n_layer: nl,
                n_embd: d,
                n_ff: nff,
                n_head: 4,
                n_head_kv: nkvh,
                head_dim: hd,
                vocab: 50,
                eps: 1e-5,
                rope_theta: theta,
                block_size: 4,
                markov_rank: 16,
                target_layers: vec![0, 1],
                mask_token_id: 1,
                sample_from_anchor: true,
                has_confidence_head: false,
            },
            pool: Pool::new(n_pool),
            cap,
            ctx_len: 0,
            fast_gemm: true,
            fc: rand_mat(d, 2 * d, &mut rnd),
            fc_norm: None,
            enc_norm: rand_vec(d, &mut rnd),
            out_norm: rand_vec(d, &mut rnd),
            layers,
            markov_w1: rand_mat(50, 16, &mut rnd),
            markov_w2: rand_mat(50, 16, &mut rnd),
            markov_w2_b: None,
            conf_w: None,
            conf_b: 0.0,
            inv_freq,
            kv_k: (0..nl).map(|_| vec![0f32; kv_len]).collect(),
            kv_v: (0..nl).map(|_| vec![0f32; kv_len]).collect(),
            ws_base: Vec::new(),
            ws_bias: Vec::new(),
            ws_m: Vec::new(),
            ws_xnorm: Vec::new(),
            ws_g: Vec::new(),
            ws_kbuf: Vec::new(),
            ws_vbuf: Vec::new(),
            ws_cur: Vec::new(),
            ws_h: Vec::new(),
            ws_q: Vec::new(),
            ws_k: Vec::new(),
            ws_v: Vec::new(),
            ws_attn: Vec::new(),
            ws_op: Vec::new(),
            ws_h2: Vec::new(),
            ws_gate: Vec::new(),
            ws_up: Vec::new(),
            ws_down: Vec::new(),
            ws_hfin: Vec::new(),
            rope_cos,
            rope_sin,
        }
    }

    /// Inject at a size that triggers the parallel post path must produce a
    /// bit-identical KV cache to the serial per-layer reference computed
    /// with the same kernels (fc -> inplace norm -> per-layer wk/wv ->
    /// `inject_post_layer`).
    #[test]
    fn inject_parallel_post_matches_serial_ref() {
        let (d, hd, nkvh) = (256usize, 64usize, 2usize);
        let nkv = nkvh * hd;
        let (nl, n_pos, cap) = (2usize, 300usize, 512usize);
        let taps = synth_taps(n_pos, 2, d, 29);
        let mut draft = synth_draft_model(4);
        draft.inject(&taps, 0, n_pos).expect("inject 300");
        assert_eq!(draft.ctx_len(), n_pos);

        // Serial reference with the same fast kernels.
        let mut g = vec![0f32; n_pos * d];
        matmul_rows(&draft.fc, &taps, n_pos, &mut g, &draft.pool, true);
        crate::model::rmsnorm_rows_inplace(&mut g, n_pos, d, &draft.enc_norm, draft.config.eps);
        let mut kk = vec![vec![0f32; nkvh * cap * hd]; nl];
        let mut vv = vec![vec![0f32; nkvh * cap * hd]; nl];
        for l in 0..nl {
            let layer = &draft.layers[l];
            let mut kb = vec![0f32; n_pos * nkv];
            let mut vb = vec![0f32; n_pos * nkv];
            matmul_many_rows(&[&layer.wk, &layer.wv], &g, n_pos, &mut [&mut kb, &mut vb], &draft.pool, true);
            inject_post_layer(
                &mut kb, &vb, &mut kk[l], &mut vv[l], n_pos, nkv, nkvh, hd, &layer.k_norm,
                draft.config.eps, 0, cap, &draft.rope_cos, &draft.rope_sin, &draft.inv_freq,
            );
        }
        for l in 0..nl {
            for i in 0..draft.kv_k[l].len() {
                assert_eq!(draft.kv_k[l][i].to_bits(), kk[l][i].to_bits(), "kv_k mismatch layer {l} idx {i}");
                assert_eq!(draft.kv_v[l][i].to_bits(), vv[l][i].to_bits(), "kv_v mismatch layer {l} idx {i}");
            }
        }
        // Small inject (serial post, fused wk/wv path) must also match the
        // same reference computed for 3 rows at pos0 = n_pos.
        let taps3 = synth_taps(3, 2, d, 31);
        draft.inject(&taps3, n_pos, 3).expect("inject 3 more");
        let mut g3 = vec![0f32; 3 * d];
        matmul_rows(&draft.fc, &taps3, 3, &mut g3, &draft.pool, true);
        crate::model::rmsnorm_rows_inplace(&mut g3, 3, d, &draft.enc_norm, draft.config.eps);
        for l in 0..nl {
            let layer = &draft.layers[l];
            let mut kb = vec![0f32; 3 * nkv];
            let mut vb = vec![0f32; 3 * nkv];
            matmul_many_rows(&[&layer.wk, &layer.wv], &g3, 3, &mut [&mut kb, &mut vb], &draft.pool, true);
            let mut rk = vec![0f32; nkvh * cap * hd];
            let mut rv = vec![0f32; nkvh * cap * hd];
            inject_post_layer(
                &mut kb, &vb, &mut rk, &mut rv, 3, nkv, nkvh, hd, &layer.k_norm,
                draft.config.eps, n_pos, cap, &draft.rope_cos, &draft.rope_sin, &draft.inv_freq,
            );
            for kvh in 0..nkvh {
                for r in 0..3usize {
                    let slot = (n_pos + r) % cap;
                    let base = (kvh * cap + slot) * hd;
                    for x in 0..hd {
                        assert_eq!(draft.kv_k[l][base + x].to_bits(), rk[base + x].to_bits(), "small kv_k l{l} h{kvh} r{r} x{x}");
                        assert_eq!(draft.kv_v[l][base + x].to_bits(), rv[base + x].to_bits(), "small kv_v l{l} h{kvh} r{r} x{x}");
                    }
                }
            }
        }
    }

    /// Integration test against the real drafter GGUF. Skipped unless
    /// `BRR_DSPARK_GGUF` points to `LFM3-VL-2B-DSpark-Q4_K_M.gguf`; the target
    /// token_embd matrix is taken from `BRR_TARGET_GGUF` (default
    /// `$HOME/brr-models/LFM3-VL-2B-Q4_K_M.gguf`).
    #[test]
    fn real_gguf_dspark_smoke() {
        let path = match std::env::var("BRR_DSPARK_GGUF") {
            Ok(p) => p,
            Err(_) => return,
        };
        let target_path = std::env::var("BRR_TARGET_GGUF").unwrap_or_else(|_| {
            format!("{}/brr-models/LFM3-VL-2B-Q4_K_M.gguf", std::env::var("HOME").unwrap_or_default())
        });
        let mut draft = DraftModel::load(Path::new(&path), 64, 4).expect("load drafter");
        let c = draft.config.clone();
        assert_eq!(c.n_layer, 5);
        assert_eq!(c.n_embd, 2048);
        assert_eq!(c.n_head, 16);
        assert_eq!(c.n_head_kv, 4);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.block_size, 9);
        assert_eq!(c.markov_rank, 256);
        assert_eq!(c.vocab, 128000);
        assert_eq!(c.target_layers, vec![3, 7, 11, 19, 23]);
        assert!(c.sample_from_anchor);
        assert!(c.has_confidence_head);
        assert_eq!(c.mask_token_id, 124893);

        // Shared target matrices (token_embd is tied LM head, Q6_K [128000, 2048]).
        let mg = Gguf::load(Path::new(&target_path)).expect("load target gguf");
        let token_embd = load_mat(&mg, "token_embd.weight", 128000, 2048).expect("token_embd");
        drop(mg);

        // Context of 3 synthetic positions.
        let taps = synth_taps(3, c.target_layers.len(), c.n_embd, 7);
        draft.inject(&taps, 0, 3).expect("inject 3");
        assert_eq!(draft.ctx_len(), 3);
        // Position mismatch must fail.
        assert!(draft.draft(&token_embd, &token_embd, 42, 2, 9, 0.0).is_err());
        assert!(draft.draft(&token_embd, &token_embd, 42, 3, 10, 0.0).is_err());

        // Draft block anchored at pos 3 (anchor token 42).
        let t0 = std::time::Instant::now();
        let out_fast = draft.draft(&token_embd, &token_embd, 42, 3, 9, 0.0).expect("draft fast");
        let fast_ms = t0.elapsed().as_secs_f32() * 1e3;
        assert_eq!(out_fast.tokens.len(), 9);
        assert_eq!(out_fast.conf.len(), 9);
        for &t in &out_fast.tokens {
            assert!((t as usize) < c.vocab);
        }
        for &p in &out_fast.conf {
            assert!(p > 0.0 && p < 1.0, "confidence {p} out of range");
        }
        eprintln!(
            "[draft test] fast: {:.1} ms, tokens {:?}, conf {:?}",
            fast_ms,
            out_fast.tokens,
            out_fast.conf.iter().map(|p| (p * 1000.0).round() / 1000.0).collect::<Vec<_>>()
        );

        // Deterministic: a second identical pass returns identical output.
        let out_fast2 = draft.draft(&token_embd, &token_embd, 42, 3, 9, 0.0).expect("draft fast 2");
        assert_eq!(out_fast, out_fast2);
        // Drafting must not mutate the context.
        assert_eq!(draft.ctx_len(), 3);

        // Exact f32 reference path: compare with the fast int8 path.
        draft.set_fast_gemm(false);
        let t0 = std::time::Instant::now();
        let out_ref = draft.draft(&token_embd, &token_embd, 42, 3, 9, 0.0).expect("draft ref");
        let ref_ms = t0.elapsed().as_secs_f32() * 1e3;
        draft.set_fast_gemm(true);
        let same = out_fast.tokens.iter().zip(&out_ref.tokens).filter(|(a, b)| a == b).count();
        let max_dconf = out_fast
            .conf
            .iter()
            .zip(&out_ref.conf)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "[draft test] ref: {:.1} ms, tokens {:?}, agreeing {}/9, max |dconf| {:.4}",
            ref_ms, out_ref.tokens, same, max_dconf
        );
        assert!(same >= 7, "fast and f32 paths disagree on too many draft tokens: {same}/9");
        assert!(max_dconf < 0.05, "confidence gap too large: {max_dconf}");

        // Append 2 more positions, rollback to 4, append 1 -> ctx_len 5.
        let taps2 = synth_taps(2, c.target_layers.len(), c.n_embd, 11);
        draft.inject(&taps2, 3, 2).expect("inject 2");
        assert_eq!(draft.ctx_len(), 5);
        draft.truncate(4);
        assert_eq!(draft.ctx_len(), 4);
        let taps3 = synth_taps(1, c.target_layers.len(), c.n_embd, 13);
        draft.inject(&taps3, 4, 1).expect("inject 1");
        assert_eq!(draft.ctx_len(), 5);
        assert!(draft.inject(&taps3, 0, 1).is_err(), "append-only inject");
        let out5 = draft.draft(&token_embd, &token_embd, 7, 5, 5, 0.0).expect("draft 5");
        assert_eq!(out5.tokens.len(), 5);
    }
}
