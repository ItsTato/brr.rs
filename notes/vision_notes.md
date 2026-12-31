# LFM3-VL-2B vision encoder + multimodal projector (`src/vision.rs`)

Self-contained module (std only, no crate dependencies). Everything lives in
`brr.rs/src/vision.rs`; this note is the only extra file.

## Public API

```rust
pub struct VisionImage { pub grid_h: usize, pub grid_w: usize, pub patches: Vec<f32> }
impl VisionImage { pub fn num_image_tokens(&self) -> usize; }

pub struct VisionEncoder { /* weights + cached scratch workspace */ }
impl VisionEncoder {
    pub fn load(mmproj_gguf: &std::path::Path) -> Result<Self, String>;
    pub fn encode(&self, image: &VisionImage) -> Result<Vec<f32>, String>;
    pub fn encode_raster(&self, patches_raster: &[f32], grid_h: usize, grid_w: usize)
        -> Result<Vec<f32>, String>;
    pub fn num_threads(&self) -> usize;
    pub fn set_threads(&mut self, n: usize);
}
```

* `VisionImage::patches`: HF `pixel_values` order — `grid_h * grid_w` patches of
  1536 f32, merge-block order `(bh, bw, mh, mw)`, each patch flattened
  `(channel, temporal, patch_y, patch_x)`. For a still image both temporal
  slices are the same pixels.
* `encode` reorders merge-block -> raster, runs the tower, reorders back and
  projects; returns `[grid_h/2 * grid_w/2, 2048]` row-major (one row per LM image
  token, block order `(bh, bw)`).
* `encode_raster` is the same computation taking patches already in raster order
  (`p = row * grid_w + col`). Output is bitwise identical to `encode`.
* `grid_h`, `grid_w` must be even and non-zero; `num_patches <= 65536`.
* Default threads = physical core count clamped to 1..=8 (4 on Che; 8 logical/SMT does not help f32 GEMMs and uses ~2x CPU time).
  `set_threads` changes it. Results are bitwise identical for any thread count
  (1 vs 8 verified); the scratch workspace is behind a `Mutex` so `encode(&self)`
  is `Sync` and concurrent calls are serialized safely.
* `BRR_VISION_SCALAR=1` forces scalar fallbacks (used to test both paths).

## GGUF loading (private reader inside `vision.rs`)

Reads GGUF v2/v3 from `File` with seek (no 379 MB resident copy). Validates:
architecture `clip`, type `mmproj`, `projector_type=lfm3vl`, embedding 1024,
ffn 2560, 14 blocks, heads 16 / kv 8, patch 16, merge 2, projection 2048, norm
eps from `clip.vision.attention.layer_norm_epsilon` (1e-5). Layer types are
inferred from tensors (`conv2d_in_proj` vs `attn_q`) and must be 8 conv + 6 attn.
Every required tensor is checked for exact GGUF dims (ne order), and converted
from F32/F16/BF16 to f32 (rejecting non-finite values).

Weight mapping (GGUF dims are reversed vs C-order; all tensors are used as
stored once dtype is converted; no index permutation is needed):

| GGUF tensor (dims ne) | use |
|---|---|
| `v.patch_embd.weight`, `.1` `[16,16,3,1024]` F16 | temporal slice 0 / 1 of patchifier |
| `v.embedding_norm.weight [1024]` | embedding RMSNorm |
| `v.blk.N.ln1/ln2.weight [1024]` | pre-op / pre-FFN RMSNorm |
| `v.blk.N.ffn_gate/up.weight [1024,2560]`, `ffn_down [2560,1024]` | w1 gate, w3 up, w2 down |
| `v.blk.N.conv2d_in_proj.weight [1024,3072]`, `conv2d_out_proj [1024,1024]` | conv block |
| `v.blk.N.conv2d_spatial.weight [3,3,1,1024]` F32 | depthwise 3x3 `[oc][kh][kw]` |
| `v.blk.N.attn_q/out [1024,1024]`, `attn_k/v [1024,512]`, `attn_q/k_norm [64]` | attention block |
| `mm.input_norm.weight/bias [1024]` | projector LayerNorm (eps 1e-6) |
| `mm.0.weight [4096,4096]`, `mm.0.bias [4096]` | projector linear_1 + bias |
| `mm.2.weight [4096,2048]`, `mm.2.bias [2048]` | projector linear_2 + bias |

Patch embedding layout (confirmed against llama.cpp `conversion/lfm3.py`):
HF `patchifier.weight` is viewed `[out, 3, 2, 16, 16]` and slice `t` is exported
as GGUF kernel `[kw,kh,c,out]`; HF flatten is `(c, t, ph, pw)`. The loader
therefore builds `[out, 1536]` with `[c][t=0 256 values][t=1 256 values]` per
channel. (Still images have identical slices; general 1536 input is handled
exactly like HF.)

## Pipeline (raster order inside the tower)

1. Merge-block patches -> raster tokens; patch embedding `1536 -> 1024`
   (f32 GEMM), embedding RMSNorm (eps 1e-5).
2. Precompute axial RoPE tables per raster token: `inv_freq[k] = 1 / 1e6^(2k/32)`,
   k=0..15; `cos/sin(row * inv_freq)`, `cos/sin(col * inv_freq)`.
3. 14 layers `conv, conv, attn, conv, attn, ..., conv` (conv: 0,1,3,5,7,9,11,13;
   attn: 2,4,6,8,10,12):
   * Conv: RMSNorm -> `in_proj` 1024->3072 -> chunks `B | C | X` ->
     `gated = B * X` -> depthwise 3x3 cross-correlation zero-padded by 1 per
     channel over the raster grid -> `C * conv(gated)` -> `out_proj` -> residual.
   * Attention: RMSNorm -> q 1024->1024, k/v 1024->512 -> per-head RMSNorm (64,
     eps 1e-5) on q/k -> axial RoPE per head: pairs `(k, k+32)` by row for
     k=0..15 and `(16+k, 48+k)` by col -> bidirectional GQA (q head h uses kv
     head h/2, scale 1/8, softmax over all patches of the image) -> `out_proj`
     -> residual.
   * Both: RMSNorm -> `down(silu(gate) * up)` (1024->2560->1024) -> residual.
     Gate and up GEMMs are fused (`[5120, 1024]`).
4. Projector: LayerNorm (learned affine, eps 1e-6) per 1024-token -> reorder to
   merge-block order and concatenate each 2x2 block in `(mh, mw)` order to 4096
   -> linear 4096->4096 + bias -> exact GELU `0.5*x*(1+erf(x/sqrt2))` (erf via
   Maclaurin series for |x|<2 and erfc continued fraction for |x|>=2, f64,
   ~1e-15) -> linear 4096->2048 + bias.

Running layers in raster order instead of HF's merge-block order is exactly
permutation-equivariant; conv layers convert order explicitly and attention uses
per-token (row, col) RoPE, so per-token results match HF (verified layer by layer).

## Numerical validation (golden activations from the official HF model)

On Che, `torch 2.16.0+cpu` + `transformers 5.27.1` were installed in
`~/visionwork/venv`. `~/visionwork/hfref/` contains the reference HF Python
files (`reference/*.py` + `config.json`); `~/visionwork/ref_forward.py` loads
the mmproj GGUF weights into the real `Lfm3VlVisionModel` +
`Lfm3VlMultiModalProjector` classes and dumps inputs/activations to
`~/visionwork/golden/` (all scratch lives on Che, not in the repo).
Cases: random pixels in [-1,1] for grids 2x2, 4x4, 4x6, 6x10, 8x8 (merges 1,
4, 6, 15, 16 tokens; all axes even/odd combinations).

Rust tests (`VISION_GOLDEN=~/visionwork/golden ./vision_test golden --nocapture`)
compare, for every case: embedding-norm output, all 14 layer outputs, final
hidden state, final projected embeddings, plus `encode` vs `encode_raster`
(bitwise), 1-thread vs default-thread (bitwise), determinism.

Measured max differences vs HF f32 (worst over the 5 grids):

* embedding norm output: max_abs <= 2.3e-8, rel_l2 <= 7.8e-7
* every layer output: max_abs <= 2.6e-4 (layer 13, whose activation max is ~20),
  rel_l2 <= 4.5e-6 (assert thresholds: max_abs < 2e-3, rel_l2 < 5e-5)
* final embeddings: max_abs <= 2.4e-6, rel_l2 <= 6.1e-6 (thresholds 2e-4, 3e-5)

Other tests: erf/gelu accuracy (vs torch float32 gelu), exp256/silu vectorized
accuracy, f16 conversion, GGUF metadata/tensor validation and error paths,
invalid file handling. Scalar fallback (`BRR_VISION_SCALAR=1`) verified on g6x10:
max_abs 5.1e-7, rel_l2 3.0e-6 vs HF.

## Performance / memory (Laptop Che: i5-10310U, 4 cores / 8 threads, AVX2+FMA)

Che is a shared machine (other agents' llama-server/rustc jobs caused load
averages 5-20 during development), so wall times vary a lot. Numbers:

* GEMM microbench (under load ~9): 1024x1024x3072 = 46 GFLOP/s single thread,
  96 GFLOP/s at 8 threads; 256x4096x4096 = 38 / 92 GFLOP/s.
* 512x512 image (grid 32x32 = 1024 patches -> 256 image tokens), best observed
  when the machine was relatively quiet (load ~5.7):
  * 4 threads: **2.09 s wall**, 8.13 s CPU total (embed 0.012 s, conv layers
    ~0.105 s, attn layers ~0.130 s, projector ~0.10 s, layer sum 1.98 s).
  * 8 threads: 2.13 s wall (4 physical cores saturate; SMT only doubles CPU
    accounting). Under heavy external load wall rose to 3.5-10 s.
  * Before the packed-panel GEMM + workspace reuse it was ~30 s under load /
    ~9.6 s at load 8; CPU-time efficiency is now ~42 GFLOP per CPU-second.
* Load: ~1.3-2.0 s (I/O + BF16/F16 conversion + panel packing).
* Memory: RSS 819 MiB after load (peak RSS 850 MiB during load), 881 MiB during
  512x512 encode (weights 756 MiB + pack temp + workspace).

Optimizations in final code:
* Weights converted to f32 at load and packed into 16-column panels
  `[n/16][k][16]`; AVX2+FMA `kernel_6x16` (6 token rows x 16 outputs, 12 ymm
  accumulators, scalar broadcast of x, no horizontal reductions) with
  K-blocking (`KC=256`) and 96x32 tiles distributed over threads; scalar
  fallback in the same tiled framework.
* Attention: 8 queries share each K row in the score phase; 8 queries x 8 dims
  share each V row in the output phase; vectorized softmax with a Cephes-style
  `exp256_ps` (rel err < 2e-6); scalar fallback.
* Vectorized SiLU*up for the FFN, AVX2 RMSNorm, AVX2 depthwise spatial conv.
* Cached `Workspace` inside the encoder (behind a `Mutex`) avoids ~1 GB of
  per-image allocations/page faults and per-layer buffer churn.

## Unresolved risks / notes for integration

* Processed image ordering is the caller's contract: `patches` must be HF
  merge-block order. If `image.rs` produces raster order, use `encode_raster`.
* All golden validation used HF reference code + GGUF weights converted by my
  mapping; the mapping was cross-checked against llama.cpp's `conversion/lfm3.py`
  and `lfm3vl.cpp` (patchifier split, spatial conv, RoPE sections {16,16,0,0},
  projector interleave), but end-to-end LM caption quality still depends on the
  lead's integration test against Ollama.
* 4 threads match or beat 8 threads on this 4-core laptop; default is now the
  physical core count (4) and can be changed via `set_threads(n)`.
* Non-x86_64 builds use the scalar path (compiled only on x86_64 here; scalar
  path was exercised via `BRR_VISION_SCALAR=1` on x86_64).

## Wave-3 kernel measurements (2026-12-31, HEAD 85887f2)

Phase profile of one 512x512 encode (4 threads, wall ~2.1 s): GEMM ~1.6-1.7 s
(80%), attention kernel ~0.27-0.30 s (scores ~110 ms, value ~125 ms, softmax
~30 ms), everything else ~0.18 s (rmsnorm 24 ms, conv_dw 15 ms, qk_norm_rope
9 ms, kv_pack 6 ms). A direct GEMM microbench (`vision::tests::bench_gemm`,
ignored) puts the 5x16 kernel at ~230-300 GFLOP/s across tower shapes
(~80 GFLOP/s single-thread). Measured negative results (all bit-identical,
reverted): 4x32 and 5x32 two-panel kernels (register spills, 1.5x slower),
4x16 kernel (slower), row-block-outer tile order, KC=64..2048 / RB=32..192 /
NC=64..128 blocking sweeps (all within noise; KC=2048 occasionally thrashes
for k=2560), 8-query x 16-dim value phase (neutral), 8-thread GEMM (neutral).
The 5x16 kernel + KC=256/RB=96/NC=32 blocking from wave 2 is at its local
optimum on this CPU; the remaining kernel time is broadcast/FMA-port bound.

Kept exact micro-wins: `rmsnorm_inplace` no longer allocates a Vec per row
(pass 1 completes before writes; pass 2 is index-wise in-place safe), and
the axial RoPE tables compute each distinct (row,k)/(col,k) sin_cos once
instead of once per token (97% fewer sin_cos calls, bit-identical tables).
Parity: lib tests 145 passed (incl. HF golden activations with
VISION_GOLDEN set), bench_512 absmax/l2 unchanged (0.2820 / 19.4678), and
e2e greedy generated_ids identical to the pre-change binary on
shapes.png and cat_couch.png.

## Wave-4 kernel measurements (2026-12-31, base 694a4ea)

Standalone in-process microbench (every candidate bitwise-verified vs the
5x16 kernel over m in {1,2,3,4,5,7,16,37,96,100,256}, k in {16,130,257,1024},
n in {16,32,48,64,512,1024}, interleaved rotation medians) plus production
`bench_gemm` interleaved A/B against a saved baseline test binary
(alternating order). All candidates preserve the per-element sequential-k
accumulation order, so correctness was bit-exact throughout; none beat
5x16 at the default 4 threads, so none shipped:

* **3x32** (3 rows x 2 panels, 12 accumulators, KC=256 or 128): -20..-26% at
  4 threads and -37..-42% at 1 thread. Register spills (12 accumulators +
  4 weight streams cannot stay live). Rejected in the microbench.
* **pack5** (X packed once per row-tile into interleaved [k][5 rows] so the
  kernel broadcasts from one contiguous stream): -2..-15% at 4 threads for
  n <= 3072 (pack cost dominates smaller shapes; the kernel itself was only
  ~+1% at n=5120 where pack cost is most amortized). Rejected.
* **4x24** (4 rows x 3 ymm streams spanning panel boundaries, 12
  accumulators, also implemented with a fused-SiLU epilogue): genuinely
  faster per-core - microbench 1-thread +3..+9% on every tower shape,
  production `bench_gemm` 1-thread +7..+18% (e.g. n=5120: 84.6 -> 92.8
  GFLOP/s median). But at 4 threads production lost: with NC=192,
  m=1024/n=1024 has 66 tiles and the contiguous tile assignment gives
  thread 3 only 169,984 work units vs 301,056 for thread 1 (the last
  64-column tile lands entirely on one thread; ~87% utilisation ceiling),
  measuring -5..-39% by shape. NC=128 (balanced for every tower shape;
  8-column tail segments per tile) recovered the imbalance yet still
  measured -1..-8% on m=1024 shapes at 4 threads (+3..+5% on the m=256
  projector shapes); NC=96 and RB=64/32 variants were no better.
  `bench_512` encode wall was neutral within noise for every config
  (2.08-2.16 s). Not shipped: the default thread count is the physical
  core count (4), where 4x24 does not beat 5x16, and a threads==1-only
  dispatch for a configuration production never uses is not worth the
  code. If the tile scheduler ever becomes work-balanced, 4x24 is the
  shape to retest first.

While prototyping 4x24 (plain and fused-SiLU variants, both panel
offsets, 8/16-column tails, multi-chunk k) was bit-identical to 5x16
everywhere: new `gemm_bit_exact_vs_scalar_fma` unit test (kept),
`gate_up_silu_fused_matches_separate`, full lib suite (158 passed), text
parity 27/27 vs `brr_final6`, image generated_ids identical on
shapes.png/cat_couch.png, bench_512 absmax/l2 unchanged. The kernels and
the NC=128 -> 192 change were reverted; only the test and this note remain.
* `encode` holds the workspace mutex for the whole call, so concurrent encodes
  from multiple threads serialize (safe, no aliasing).

## Wave-4 vision attention scores (2026-12-31)

Scores-phase experiment: the v2 kernel (4-query x 2-key tiles) finishes each
tile with 8 independent `hsum256` reductions (extract + hadd + hadd each,
shuffle-port heavy). `hsum8_batched_avx2` transposes the 8x8 (dot x lane)
accumulator matrix once (`transpose8_avx2`) and applies the identical
pairwise tree `((a0+a4)+(a1+a5))+((a2+a6)+(a3+a7))` elementwise across dots,
so every score is bit-identical to v2 (vector adds preserve per-dot order).
This is now the default for `n % 4 == 0` via `attn_head_v2t_avx2` (same
tiles, softmax, and value phase as v2); `BRR_VISION_SCORES=v2` restores the
per-dot hsum path. Bit-exactness: standalone scores microbench (0 mismatches
vs v2 over 4096 scores), `attn_v2t_bit_exact_vs_v2` unit test (full-head
outputs, several n/strides), HF golden activations all 5 grids unchanged,
bench_512 invariants unchanged (absmax 0.2820, l2 19.4678), image/text
generated_ids identical to the pre-wave-4 binary.

Measurements (i5-10310U, 4 threads, interleaved same-window):
- Scores microbench (n=1024): 1 thread ms/head-pass v2 2.593 vs 4x2t 2.408
  (-7%); 4 threads/16 heads 17.92 vs 17.76 ms.
- bench_512 focused A/B (attn.heads x6 per encode, 4 paired rounds):
  new 0.2455 s vs v2 0.2530 s median (-3.0%); per-round paired medians
  -8.8% / -3.8% / -4.7% / -2.0%; encode wall median 2.092 vs 2.127 s.

Negative results (all bit-identical scores, not shipped): 2x4 transpose
tiling with 128-bit stores (micro 4T +9%, encode mean neutral; dropped),
1x8 transpose (much slower, Q-load bound), 2x4 with scalar hsums (control,
slower). A no-hsum "ceiling" probe was invalid (compiler DCE'd unused FMA
chains) and is not used as evidence. Prior known losers (8-query attention
v3, 8-query value phase) were not retried.

## Wave-4 projector audit (2026-12-31)

Baseline phase profile of one 512x512 encode (32x32 grid, 4 threads,
projector wall 0.102 s): `proj.mm0` 0.0530 s, `proj.mm2` 0.0229 s,
`proj.gelu` 0.0192 s, `proj.merge_ln` 0.0018 s, `proj.bias` 0.0004 s.
The two projector GEMMs plus the (already AVX2-exact) GELU are ~93% of
projector time; the elementwise passes are negligible.

Kept, bit-identical:

* mm.2 bias fused into the final GEMM K-block (AVX2 CPU path only): the
  bias add is applied to the identical accumulator values with a single
  f32 add per element, exactly like the separate pass, and the output
  buffer skips zero-init (tiled GEMM writes every element). GPU/scalar
  paths keep the separate bias pass. Bitwise vs gemm+bias in
  `proj_mm2_bias_fused_matches_separate` (shapes incl. k=4096, k not a
  multiple of KC, 1/4/5/7/11 rows, 1 vs 4 threads).
* Projector weights load first: the parallel loader fetched `mm.0`/`mm.2`
  last, so the largest single tensor (w0, 4096x4096) packed alone on the
  tail while other workers idled. Tasks are now fetched w0, w2, patch,
  embed, proj-small, layers.
* BF16->panel-pack fused for the projector weights (`tensor_packed_file`):
  BF16 widening (exact <<16, fused finite check) happens inside the AVX2
  8x8 transpose, eliminating the intermediate f32 Vec pass over DRAM.
  Non-BF16 tensors fall back to convert-then-pack; bit-identical,
  unit-tested in `pack_bf16_panels_matches_scalar` (incl. inf/NaN
  rejection).

Measured negative results (not shipped):

* GEMM tile sweep for the projector shapes (256x4096x4096 and
  256x4096x2048, 4 threads, two interleaved rounds on the baseline
  harness): (RB,NC) combined mm0+mm2 medians were (96,128) 41.5+20.5,
  (256,128) 45.8+19.1, (128,128) 40.2+19.6, (128,256) 37.8+19.7 (round 2
  mm0 an outlier at 64.4 ms), (64,128) 43.0+21.7, (256,256) 39.1+19.3 ms —
  all within noise of the default. Default tiles kept.
* merge_ln (1.8 ms) is dominated by the scalar sequential sum/var
  reductions, which must stay sequential for bit-exactness; vectorizing
  the affine tail would save <0.2 ms. GELU epilogue fusion into mm0 was
  not attempted: it saves only z-traffic (~4 MB read+write at m=256) while
  the f64-erf compute is unchanged, and live accumulators across the erf
  call risk spills. The mm2+bias pass measured 0.4 ms, bounding any
  epilogue-pass saving at ~1% of projector time.

Interleaved A/B (baseline harness `vision_addacae_test` vs candidate, same
window, 4 threads):

* mmproj load (`load_and_threads`, 4 rounds alternating): base
  0.39/0.38/0.38/0.39 s (median 0.385), candidate 0.30/0.31/0.30/0.30 s
  (median 0.30) — **−22% load time**, consistent in every round.
* Projector wall (`bench_breakdown` + vprof, 3 rounds alternating): base
  0.099/0.099/0.096 s (median 0.099), candidate 0.103/0.095/0.092 s
  (median 0.095). mm2+bias combined median 23.9 ms base vs 22.7 ms
  candidate (separate 0.4 ms bias pass eliminated); mm0/GELU vary by the
  same ±5% thermal noise between runs, so the encode-side win is ~1%
  and not separately resolved from noise.
* bench_512 invariants unchanged on both binaries: absmax 0.2820,
  l2 19.4678. HF golden g4x4 final embeddings max_abs 7.153e-7
  (baseline ~7e-7), rel 4.0e-6. Image generated_ids identical to
  `brr_final6` on shapes.png / chart_sales.png / cat_couch.png; lib
  tests 159 passed.

## Wave-4 spatial conv measurements (2026-12-31, base 694a4ea)

Profile first (`BRR_VISION_PROFILE=1 bench_breakdown`, 32x32, 4 threads):
`conv.spatial` 0.0207 s and `conv.gate` 0.0108 s of a 2.50 s vprof total
(~1.2% of encode). The spatial conv has only 9 taps, so it is
load/latency-bound rather than FMA-bound: the original loop carries a
single 9-deep dependent FMA chain per 8-channel vector.

Isolated kernel microbench (32x32, interleaved rounds, medians; every
variant first verified bitwise against the original per-column loop):

| variant | 1 thread | 4 threads |
|---|---|---|
| original (1 vector/col) | 3.208 ms | 1.450 ms |
| **oc4: 4 channel vectors (landed)** | **1.434 ms (-55%)** | **1.128 ms (-22%)** |
| cb2kw (2-col kw-loop) | 1.254 ms (-61%) | 1.233 ms (-15%) |
| cb4kw / cb4oc2 | 1.50-1.52 ms | 1.35 ms (-7%) |
| cb4reuse (4-col, input-vector reuse) | 1.602 ms (-50%) | 1.377 ms (-5%) |
| cb4reuse + channel tiles 32/64/128 | 1.60-1.73 ms | 1.41-1.47 ms (neutral) |
| r2cb4reuse (two output rows) | 1.459 ms (-55%) | 1.484 ms (+2%) |
| cb8kw | 1.769 ms | 1.399 ms (-4%) |

Landed: unroll the channel loop by 4 vectors (32 channels, four
accumulator chains) in `spatial_conv_row_avx2`, keeping the original loop
as the tail. Per-output tap order, FMA chain and C-gate multiply are
unchanged (bit-identical; new unit test
`spatial_conv_dw_gated_bit_exact_vs_col_ref`, 11 shapes 1x1..32x32 at 1
and 4 threads, vs the original per-column loop kept as the test
reference). Column blocking did not pay at 4 threads: explicit
input-vector reuse needs 4 accumulators + 3 weights + 6 live inputs and
spills, and at 4 threads the kernel is aggregate-bandwidth-bound so
load-count reductions mostly stop mattering, while the extra
independent accumulator chains directly hide FMA latency.

In-situ ABBA A/B vs a fresh unmodified-694a4ea build (8 runs/side,
`bench_breakdown`, 4 threads): `conv.spatial` median 0.0146 -> 0.0111 s
(-24%), encode layer-sum wall 1.988 -> 1.974 s (-0.7%), layer CPU
7.615 -> 7.590 s. `bench_512` (2 ABBA rounds x 5 iters): median wall
2.125 -> 2.102 s (-1.1%), absmax/l2 identical (0.2820 / 19.4678). A
4-column-reuse variant measured in-situ during development
(`conv.spatial` -12%) was superseded by the channel unroll. The
separate scalar-autovectorized `B*X` gate pass and the fused C-gate
multiply in the conv are unchanged; on-the-fly gated recomputation was
not pursued because explicit AVX gated-mul previously regressed vs the
autovectorized scalar loop.

Verification: lib tests 158 passed / 0 failed / 4 ignored, HF golden
vision 5/5, text parity 27/27 and image parity 3/3 vs `brr_final6`.
