# brr.rs

A from-scratch, dependency-free Rust inference engine for **LFM3-VL-2B** (`lfm3` language backbone + Liquid hybrid vision encoder + projector), targeting CPU-only laptops.

`brr` implements the whole stack itself — no `llama.cpp`, `ggml`, `candle`, `burn`, tokenizers, image crates or BLAS:

- GGUF v3 reader (metadata + tensors, skips the 128k tokenizer arrays)
- Byte-level BPE tokenizer with hand-written LFM2/LLaMA3 pre-tokenizer regex and Unicode 16.0 tables
- Quantized compute kernels: compact **144-byte Q4_K** (native size, nibble-repacked, vectorized 6-bit header decode), **Q6_K**, AVX2 `vpmaddubsw`/`vpmaddwd` int8 dot products with per-group dynamic int8 activations, f32 fallbacks
- 24-layer LFM3 backbone: gated short convolutions (width 7), sliding-window (256) + global GQA attention with QK-RMSNorm, partial RoPE and per-head sigmoid gate, sandwich RMSNorm, SwiGLU, tied LM head
- LFM3-VL vision tower: 14 layers (8 gated depthwise 3×3 conv + 6 bidirectional GQA attention), 2D axial RoPE, 2×2 patch merge and GELU projector
- Image loading/preprocessing: PNG (pure Rust inflate + all filters/interlace), PPM, BMP, bicubic resize matching torchvision (0 differing pixels on the validation set), ImageMagick fallback for JPEG/GIF/WebP
- Chat template (byte-exact port of the checkpoint's Jinja template, thinking on/off, multi-turn), sampler (temperature, top-k, top-p, min-p, repetition/presence/frequency penalties, deterministic SplitMix64 RNG, greedy)
- Sample-major KV cache with a 256-entry ring for sliding-window layers, persistent fork-join thread pool, transparent huge-page hints for weight buffers

## Build

```bash
cargo build --release --bin brr
```

`.cargo/config.toml` sets `target-cpu=native`; x86-64 AVX2 + FMA + F16C gets the fast kernels. Non-AVX2 targets compile a slower scalar path.

## Model files

Download the Ollama `lfm3-vl:2b` blobs (or use the official [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) checkpoints):

- Language model: `LFM3-VL-2B-Q4_K_M.gguf` (1.1 GB) — `sha256:56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb` from `registry.ollama.ai/v2/library/lfm3-vl/blobs/...`
- Vision projector: `mmproj-LFM3-VL-2B-BF16.gguf` (379 MB) — `sha256:8e75a88afc0e6a3bcd637becbe720447ea0794934b7b417a1f42d5cfe0d9c288`

## Usage

```bash
# Text chat (thinking is off by default; add --think for reasoning)
brr run --model LFM3-VL-2B-Q4_K_M.gguf --prompt "What is the capital of France?" --max-tokens 64 --threads 4

# Greedy, no repetition penalty, raw JSON output
brr run --model LFM3-VL-2B-Q4_K_M.gguf --prompt "Count from 1 to 60, separated by commas." \
  --greedy --repeat-penalty 1.0 --json --quiet

# Raw completion (BOS prepended automatically) and exact token ids
brr run --model model.gguf --raw --prompt "The capital of France is" --max-tokens 16
brr run --model model.gguf --ids 124894,597,5205,302,3980,355 --max-tokens 16

# Vision (PNG/PPM/BMP natively; JPEG/GIF/WebP need `magick` or `convert` in PATH)
brr run --model model.gguf --mmproj mmproj.gguf --image validation/images/shapes.png \
  --prompt "How many shapes are in the image? Answer with a number." --max-tokens 8 --greedy --repeat-penalty 1.0

# Multi-user serving (batched decode; POST /completion, GET /health)
brr serve --model LFM3-VL-2B-Q4_K_M.gguf --port 8080 --seqs 8 --ctx 2048 --threads 4

# Throughput benchmark
brr bench --model model.gguf --tokens 512 --max-tokens 64 --runs 2 --warmup 1 \
  --greedy --repeat-penalty 1.0 --ignore-eos --threads 4

# Speculative decoding with the DSpark drafter (exact greedy verification, any penalty)
brr run --model model.gguf --draft LFM3-VL-2B-DSpark-Q4_K_M.gguf \
  --prompt "Count from 1 to 60, separated by commas." --max-tokens 64 --greedy

# Model inspection
brr info --model model.gguf --mmproj mmproj.gguf [--json]
```

Useful flags: `--system`, `--default-system`, `--think/--no-think` (default `--no-think`), `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`, `--ctx`, `--stop-ids`, `--stats`, `--json`, `--quiet`, `--dump-tokens`.
Environment: `BRR_HEAD_FP=1` keeps the tied LM head in Q6_K instead of requantizing it to Q4_K; `BRR_PROFILE=1` prints per-op timings for `bench`; `BRR_VISION_SCALAR=1` forces the scalar vision path; `BRR_DRAFT_N`/`BRR_DRAFT_PMIN` tune speculative rounds (defaults 5/0); `BRR_LOOKUP_N` sets prompt-lookup max draft (default 5); `BRR_LOOKUP_MISSES` sets how many consecutive no-candidate rounds early-disable lookup-only drafting (default 3); `BRR_GEMM8X8_MIN_T` sets the Q4 8x8 GEMM threshold (default 64; values 16-63 use the 8-token kernel path); `BRR_W6=1` enables the optional Q6_K W6 GEMM for `t < 512` (default off; see wave 2 notes); `BRR_F32_NC` sets the f32-panel output-column tile (default 256); `BRR_NO_BLOCKED_ATTN=1` forces the scalar attention loop; `BRR_GPU=1` (or `BRR_GPU_FRAC=<pct>`) forces the optional runtime-loaded OpenCL GPU offload for vision GEMMs, `BRR_GPU=0`/`BRR_NO_GPU=1` disables it (auto-enabled only for vision with <=2 CPU threads); `BRR_NO_OVERLAP=1` disables startup load overlap (tokenizer/weights/vision, including head-requant/layer loading concurrency); `brr serve` batches concurrent sequences (measured 48.8 tok/s aggregate x8 clients vs Ollama 13.2 tok/s with its `-np 1` runner — see `notes/serving.md`); `--lookup` (or `BRR_LOOKUP=1`) enables prompt-lookup speculative drafting without draft weights (opt-in; exact-verified against the batched target, early-disabled on non-repetitive prompts; default off preserves exact plain-decode trajectories).

Recommended defaults: threads default to the physical core count (4 on this 4-core/8-thread laptop). SMT/8 logical threads consistently regress LM prefill/decode and vision encode (~5-18% slower), so all 8 logical threads are used only where they genuinely help: the one-time LM-head Q6_K->Q4_K requantization, parallel vision tensor loading, parallel GGUF read/repack, and overlapping model loading with vision encoding for image requests. Use greedy or the model-card sampler (`temp 0.1, top-k 50, top-p 1.0, min-p 0, repeat-penalty 1.1`).

## Performance (dev machine)

Machine: Intel i5-10310U (4 cores / 8 threads, Comet Lake, AVX2/FMA/F16C, no AVX-512/VNNI), 14 GB RAM, Ubuntu; governor `performance`. Ollama 0.40.21 `lfm3-vl:2b` runner (`llama.cpp`, 4 threads, 128k ctx, f16 KV) as reference. Interleaved runs in the same window via [`scripts/fair_bench.py`](scripts/fair_bench.py); unique nonce prompts so Ollama's prompt cache cannot hide prefill; greedy (`temp 0`, `repeat_penalty=1.0`, `think=false`, 64 generated tokens); `brr` with 4 threads. Thermal state moves absolute tok/s by ±30%; use the interleaved same-window deltas.

Final interleaved results vs Ollama (3 rounds, 2026-12-31):

| Workload | Ollama | brr |
|---|---|---|
| Short prompt (~27–29 tok) prefill | 53.4–61.6 tok/s (median 61.1) | 57.9–59.4 tok/s (median 58.9; brr wins round 0, within thermal noise) |
| Short prompt decode | 16.03–16.19 tok/s (median 16.17) | **17.02–17.09 tok/s (median 17.07)** |
| Long prompt (718 vs 512 tok) prefill | 69.7–70.9 tok/s (median 70.9) | **101.7–102.2 tok/s (median 102.0, +45%)** |
| Long prompt decode | n/a (1 token measured) | **16.74–16.83 tok/s** |

Standalone interleaved A/B vs base `b3e69e6` (`brr bench`, 4 threads, medians): steady 512-token prefill **66.6 → 110.7 tok/s (+66%)**, cold first 512 prefill **60.9 → 98.6 tok/s (+62%)**, cold 128 prefill **49.9 → 74.2 tok/s (+49%)**, cold 27/32/64/192 prefill **+13.9% / +7.6% / +21.6% / +56%**, 512-ctx decode **16.36 → 16.71 tok/s (+2.1%)**; cold 512 wall **10.9 → 7.4 s**, cold 128 wall **6.8 → 6.0 s**. Exact dense single-stream decode remains bounded by the 17–19 GB/s DRAM ceiling (~16–17 tok/s); the large end-to-end multipliers are prefill, exact-verified speculative decoding (`--lookup`/`--draft`, up to ~30–37 tok/s on repetitive/counting prompts) and batched `serve` (~3.7× Ollama aggregate).

Historical optimization passes below are kept as a measurement log; the final integrated state is summarized in **Mega-swarm wave 2 final state** and **Validation**.

### Thread / iGPU / algorithmic pass (2026-12-30, later)

- **Threads**: 4 physical cores is optimal for LM and vision compute; 8 logical threads is +2-12% slower prefill, +9-18% slower decode, and ~8% slower vision encode, while selective SMT (5/6) and pinning are neutral/slower. All 8 logical threads are now used for the one-time head requantization (~20% faster phase) and parallel vision tensor loading; GGUF read/Q4_K repack are capped at physical cores. Vision encoder defaults to physical threads. Image runs overlap model loading with vision encoding (~0.2 s wall saved on the 30x40 cat image).
- **Vision load**: parallel per-layer tensor reads/conversion/packing (379 MB -> packed panels) cut load **1.18 s -> ~0.52 s** with identical outputs.
- **Q6_K tails**: Q6_K matmul tails `<8` tokens now use exact per-token dots instead of padded 8-token tiles (t=10 Q6_K 2048x7680 ~2.14 ms vs 2.72 ms before; ~20% less spec-verify tail work).
- **iGPU**: runtime OpenCL/Vulkan investigation found the Intel UHD GT2 usable (OpenCL f32 GEMM ~55-79 GFLOP/s; Vulkan f16 ~107 GFLOP/s) but it shares DRAM bandwidth/TDP with the CPU: under GPU stress CPU clocks drop 3.2 -> 1.7 GHz and a 1.62 s CPU vision encode becomes 2.5-4.8 s. Mixed CPU+GPU vision GEMM therefore does **not** improve default 4-thread latency; an optional runtime-loaded OpenCL offload is present (`BRR_GPU=1`, auto-enabled only for <=2 CPU threads where GPU share is useful; falls back silently without OpenCL). Definitive check with production kernels (Ollama's bundled `llama-server` + `libggml-vulkan.so`, `-dev Vulkan0`, same GGUF, interleaved vs its CPU backend): Vulkan prefill 31-32 tok/s and decode 8.5 tok/s vs CPU 70.5 tok/s and 15.2 tok/s — the iGPU as main inference force is ~2x **slower** in both regimes (f16 ALU ceiling ~121 GFLOP/s and ~11 GB/s read bandwidth vs CPU int8 ~250-280 GFLOP/s and 17-19 GB/s).

- **Exact-size GEMM tails**: Q4_K/Q6_K kernels for every tail width 2-7 (one unpack pass instead of 4+2+1 re-unpacks); BIG Q4_K t=6 ~168 -> ~263 GFLOP/s.
- **Fused epilogues**: shared-XQuant multi-matmul for QKV+gate and FFN gate+up (one barrier set), parallel RMSNorm/SwiGLU/argmax, head-parallel attention for decode/verify small t (ctx512 decode 15.5 -> 16.3 tok/s interleaved), forward/draft workspace reuse (mmap/munmap syscalls 1476 -> 624 on a 128-token bench).
- **Speculative mix**: prompt-lookup n-gram drafting tried before DSpark (free, exact-verified), confidence early-stop in the Markov chain, and early-disable of failing sources with a cheap plain fallback. Copy prompt: plain 16.2 -> lookup-only ~31.5 tok/s, DSpark 22.8 -> DSpark+lookup ~34.5 tok/s (identical ids); counting DSpark ~24.6 -> ~30.1 tok/s cumulative; low-acceptance filler no longer pays the old ~0.5x speculative penalty beyond ~2 detection rounds.
- **Draft attention**: parallel over KV heads with each K/V row streamed once per group (was a single-threaded rescan per block token/head); draft layers at ctx2048 ~131 -> ~71 ms. Precomputed RoPE tables and parallel fused Markov argmax.
- **Startup**: GGUF files are mmaped (no 1.1 GB read copy), layers load concurrently, the Q6_K->Q4_K head requant works block-by-block on raw bytes, and tokenizer parsing overlaps weight/vision loading. Model load 0.68 -> 0.31 s (mmap + AVX requant/dequant/repack); short-run wall ~1.6 -> ~1.1 s and image wall ~10.8 -> ~10.1 s interleaved vs the pre-pass binary.
- **Negative results (measured, not shipped)**: inline software prefetch (-2-4% decode), pre-unpacked int8 weight format for prefill GEMM (0.90-0.95x), larger GEMM row-block budget (neutral), 8-thread draft pool (slower), iGPU offload at 4 threads (TDP throttling; kept opt-in for <=2 threads only), confidence-adaptive verify-length sizing (measured ~0% net; draft-pass cost dominates), fused in-worker SiLU epilogue (0.75-0.96x in isolated bench).
- **Load-path vectorization**: AVX2 Q4_K block quantizer (byte-identical to scalar, proven over all 2^32 f32 rounding patterns), AVX2 Q6_K dequantizer and Q4_K nibble repack (both bit-identical vs scalar in unit tests), and blocked group-major activations for the Q4 multi-token GEMM (+8.5-9.8% in-process panel benchmark).

### Optimization pass (2026-12-30)

A series of measured, committed optimizations (see `git log` on `edge`): fused 8-token Q6_K kernel (Q6_K GEMM 140→178 GFLOP/s at t=64 in `kbench`); vectorized polynomial-exp softmax in LM attention; 8-query blocked attention sharing K/V row loads (attn profile 5.64s→2.68s at 2048-token prefill, prefill 43.5→46.1 tok/s in the same thermal window); spin-then-sleep thread pool (empty fork-join 8.8µs→0.85µs at 4 threads, decode +\~2%); default threads = physical cores (256-token prefill 49→61–70 tok/s vs 8 logical threads); heap+linked-list BPE with identical output (pathological single-word prompts 1.8s→~1ms); parallel GGUF read/repack/head-requantize (model load 1.65s→0.78s, short-run wall clock ~3.2s→1.75s); DSpark speculative decoding behind `--draft` (greedy-only, exact vs the batched target forward; acceptance is prompt-dependent: chat counting accepted 55/55 drafts at 6.0 tok/round, ~1.4× decode, while the synthetic filler bench accepted 33/155 at 2.1 tok/round, ~0.5× decode — tune with `BRR_DRAFT_N`/`BRR_DRAFT_PMIN`, a `[brr] spec:` stats line is printed per run); exact-size 4t/2t Q4_K tail kernels (spec decode +8% interleaved A/B). Decode remains DRAM-bandwidth-bound (the 1.091 GB checkpoint at 5.05 bits/weight against a measured 17–19 GB/s streaming ceiling caps it at ~15.6–17.4 tok/s), so these are the real, smaller wins: faster long-context prefill, faster startup, and removal of pathological cases. Note the sustained-load thermal state of this laptop moves absolute tok/s by ±30% between cold and heat-soaked runs; deltas above are interleaved same-window A/B measurements.

### Swarm optimization pass (2026-12-30, later)

Six parallel agents (three on Muse Ember 1.1 via Pi, three on OpenCode) plus follow-up kernel work, all under a shared serialized build/benchmark lock; quality constraint: no lossy weight/KV quantization or approximate math (exact greedy/sample parity checked after every change).

- **Q4 8x8 GEMM epilogue repack** (`kernels.rs`): both 4-row halves now pack into one 8-lane accumulator (`maddubs`/`madd_epi16`/`hadd`/`blend`), halving f32 epilogue work and freeing registers; row order is folded into the W8 build. W8 build also unpacks nibbles with 64-bit stores and parses each block once. 512-token prefill improved **~17%** versus the previous 8x8 tile alone; combined with fused/shared `XQuant` + parallel ActB build and wide 256-column f32-panel tiles (reusing each x k-chunk across 16 Q6 panels), interleaved same-window A/B vs base `b3e69e6`: steady 512 prefill **65.8 -> 83.1 tok/s (+26%)**, cold first 512 prefill **57.7 -> 74.4 tok/s (+29%)**, decode **16.25 -> 16.58 tok/s (+2.0%)**, 128-token cold prefill 47.9 -> 49.0 (+2.3%). Short fresh-process prefill (~32 tok) still trails a warm Ollama server slightly; warm brr short prefill is ~75 tok/s.
- **Decode**: 2 MB-aligned `MADV_HUGEPAGE` weight mappings before first touch (**92% AnonHugePages** vs 0; decode +1-3.5% on hot ops, load +0.05 s), and exact GQA-grouped decode attention (reads each K/V row once per KV head; bit-identical unit test, +2.6% decode at 512 ctx, larger expected at 8k-32k).
- **Spec / serving**: adaptive DSpark draft length (prose 14.8 -> 16.0 tok/s, counting unchanged ~28 tok/s; exact-verified ids), prompt-lookup default N=5 (repeat-sentence 26.3 -> 31.3 tok/s, +19%), removed unused eager fp32 panels in `serve` (startup to `/health` 1.2-1.7 s -> 0.45 s, RSS 4.97 GB -> 1.05 GB; 4-client contents identical).
- **Exact greedy spec at any penalty (wave 2)**: `Sampler::greedy_verify_rows` verifies each draft row with the sampler's exact greedy rule (repetition/presence/frequency penalties applied against the full history through that row, no RNG draw), removing the `repeat_penalty == 1.0` restriction; `--draft` and lookup work under `--greedy`/`--temp 0` with any `--repeat-penalty` (including the default greedy 1.1). Prompt lookup is opt-in (`--lookup` or `BRR_LOOKUP=1`) and uses an incremental 3-gram hash index (`src/lookup.rs`: same proposals as the old scan, O(1) probes for long histories), early-disabling after no-candidate rounds (`BRR_LOOKUP_MISSES` default 3) or low acceptance; lookup and DSpark draft lengths are decoupled, and DSpark keeps lookup active across missed probes. Interleaved same-window A/B (greedy rp 1.1, explicit `--lookup`): copy prompt plain 16.72 -> lookup 34.05 tok/s (**+104%**, 55/55 drafts accepted, 4.8 tok/round) and DSpark+lookup 36.68 tok/s (**+119%**, 50 lookup + 5 DSpark drafts, 11 rounds); counting with DSpark 16.79 -> 29.54 tok/s (**+76%**, 55/55, 6.0 tok/round); prose math 16.66 -> 16.57 tok/s (no lookup drafts; miss early-disable keeps plain speed) and synthetic 128-token bench 16.69 -> 16.65 tok/s (unchanged). Tuning sweep: DSpark N=5 default beat N=3 on count (23.6 tok/s) and math (20.1 vs 21.1 tok/s); N=7 reached 29.7 tok/s on counting in a single thermal-noisy run, and `BRR_DRAFT_PMIN=0.5` changed nothing on these prompts, so defaults stay N=5/pmin=0 (adaptive length remains). Auto-enabling lookup by default was reverted after it flipped outputs on the `zh` validation prompt via batched-vs-t=1 verify rounding; explicit lookup/DSpark remain exact-verified against the target forward.
- **Wave-2 parity**: default paths produce identical `generated_ids` on all 27 greedy/greedy-penalty/seed-42 validation checks vs base; explicit `--lookup` is exact against the batched target forward but can differ from plain t=1 decode on rare near-ties (batched-vs-t=1 rounding), and DSpark keeps the same documented caveat on low-acceptance prompts. `cargo test --release --lib`: **145 passed, 0 failed, 2 ignored** (incl. lookup-index equivalence and greedy-penalty verify tests).
- **Interleaved vs Ollama** (`scripts/fair_bench.py`, 3 rounds): brr long-prompt prefill median **76.9 tok/s vs Ollama 70.5 (+9%)**; decode median **16.48 vs 16.14 tok/s**. Fresh-process short-prompt prefill remains **~53 vs ~65 tok/s** (cold process + 8-token kernel path; warm brr ~75). Exact greedy `--lookup` and DSpark give ~31-34 tok/s on repetitive/counting prompts vs Ollama ~16; batched `serve` remains ~3.7x Ollama's single-slot aggregate (see `notes/serving.md`). Exact dense single-stream decode remains bounded by the 17-19 GB/s DRAM ceiling (~16-17 tok/s); a 3-10x decode win at same quality is physically impossible on this machine (`proofs/Roofline.lean`).
- **Regression check**: 27 greedy/greedy-penalty/seed-42 text parity checks (8 short prompts + long-summary prompt, 48-64 tokens) and both vision images produced **identical generated_ids** vs `b3e69e6`; `cargo test --release --lib`: **129 passed, 0 failed, 2 ignored** (default env; the optional `BRR_DSPARK_GGUF` smoke test remains a pre-existing fast-vs-f32 draft-reference disagreement on synthetic taps). Vision persistent-pool experiment was neutral-to-worse and reverted.
- **Non-matmul prefill/decode pass (wave 2)** (`model.rs`, `kernels.rs`, `draft.rs`): rebased onto `1b7ff16`; preserves upstream's 4-k W8/ActB + opt-in W6 Q6_K kernels, lock-free pool, parallel Pass1 and small-t head-split attention, GQA decode fused scores, penalty-aware spec and serve prefix cache. Adds: RoPE cos/sin tables computed once per forward (parallel for prefill, per-position for batch decode) instead of per layer; 8-row AVX2 lane-per-row RMSNorm (4-row SSE tail, 4-head K norm) preserving the exact scalar `ss += v*v` order, plus fused post-attention/post-FFN RMSNorm+residual add; phased token-parallel short-conv prefill (gated-row and depthwise phases, no per-token history memmove); incrementing ring-slot counters in the 8q/GQA attention kernels and decode value loop (no per-position `% cap`); fused 4-head decode value axpy; DSpark loop uses AVX2 batched norms/SwiGLU, thread-local score scratch, hoisted layer scratch and preallocated buffers. Fused gate+up SwiGLU epilogue/XQuant helpers were ported to the new 4-k/Broadcast ActB layout with bit-identical tests, but disabled in the hot path after measurement regressed `ffn_gate_up+ffn_down` by ~300 ms at 512 tokens vs upstream W8 multi-GEMM + `silu_mul_par` (consistent with the earlier negative result). Same-window pinned probe ABBA at 512 tokens: base **5.133 / 5.108 s** vs new **5.063 / 5.060 s (~1.3%)**; op profile: attention **177 -> 163 ms**, Pass1 ~12 ms, fused norms ~85 ms total; standalone single-pair bench 101.9 vs 100.9 tok/s (thermal noise). Exact parity vs the `1b7ff16` binary on greedy france, greedy rp1.1 lookup counting, long-summary greedy, and `--draft` greedy ids; `cargo test --release --lib`: **145 passed, 0 failed, 2 ignored** (new bit-parity tests for 8/4-row RMSNorm, fused norm+add, RoPE tables, short-conv phases, fused SiLU quantization/epilogue), plus `real_gguf_dspark_smoke` fast ~65 ms and 8/9 agreement vs f32 reference.
- **W6 Q6_K GEMM (opt-in: `BRR_W6=1`)** (`kernels.rs`, wave 2): Q6_K mats are lazily repacked (SWAR unpack, ~4 ms per 15.7M-weight mat) into an 8-row x 4-token int8 layout mirroring the Q4 W8 tile — unsigned 6-bit values as bytes, signed per-group scales folded into integer `madd_epi16`, the -32 weight offset applied as an f32 correction. It is **disabled by default** because its summation regrouping changed penalized/sample greedy trajectories on `math`/`zh` validation prompts (default output is bit-parity with the per-row kernel); the differential unit test exercises the direct W6 kernel. When enabled for `4 <= t < 512` (`BRR_NO_W6=1` disables, `BRR_W6_MIN_T`/`BRR_W6_MAX_T` retune; at t>=512 the resident fp32 panel stays): ffn_down (2048x7680) 83->176 GFLOP/s at t=64 and 80->184 at t=128; prefill 128 tok **47.9 -> 54.4 tok/s (+14%)**, 32 tok **+12%**, 512 tok unchanged (panel path); bench-batch aggregate decode +3-11% at 4-8 seqs.

### Q4_K 8x8 GEMM wave 2 (2026-12-30, later)

- **4-k chunk layout + broadcast activations** (`kernels.rs`): the 8x8 Q4_K tile previously loaded weights as two 4-row x 8-k halves and needed `vpmaddwd` x2 + `vphaddd`/`blend` per token per group to reduce partial sums, with 8 live i16 accumulators (6 spill stores/group). It now packs each 32-byte weight vector as all 8 rows x 4 k, so one `vpbroadcastd` (4-byte activation slice) feeds one `vpmaddubsw`; `vpmaddwd` with paired per-row scales yields all 8 row sums in row order with no horizontal add, and only 4 i16 accumulators stay live (1 spill/group). The ActB layout is 128 B/group (4-k slices), paired `scale_i16` halves W8's scale array (W8 ~9% smaller), and the W8 build uses AVX2 nibble expand + 8x8 u32 transpose with 32 B stores instead of scalar stores. Integer pair sums and f32 FMA order are unchanged: real-model matmul output hashes match the old layout bit-for-bit, and 12 greedy/greedy-penalty/sample parity cases vs the `7f23da4` binary have identical token ids.
  - Interleaved same-window A/B vs `7f23da4` binary (4 threads, `taskset -c 0-3`): `kbench` BIG Q4_K 7680x2048 t=512 **52.9/53.0 ms -> 39.3/39.0 ms (304 -> 411 GFLOP/s, +35%)**; cold first 512-token prefill (warmup 0, includes W8 build) **71.9/76.6 -> 90.7/90.6 tok/s (+22-26%)** in the final window (earlier window 70.5 -> 92.1 tok/s, +31%); steady 512 prefill **77.6 -> 100.0 tok/s (+29%)** in one 3-round interleaved window and **83.4 -> 89.5 tok/s** in a later heat-soaked window (pooled 6 alternating pairs ~+17-19%); 128-token cold prefill unchanged (~48.3 vs 48.9 tok/s; t<256 still uses the 8-token path) and decode unchanged. Tests: `cargo test --release --lib` **129 passed, 0 failed, 2 ignored** (the gemm8x8 unit test now always exercises the direct kernel entry point).
  - Negative results: weight-tile-outer loop order (keeps the 22.8 KB W8 tile L1-resident but scatters y writes over token rows) regressed single t=512 41.2 -> 48.1 ms; 16-tile panels were 15-20% slower than 8-tile panels (4-tile was within noise, kept 8).

### Scheduling / thread-pool pass (2026-12-30, later)

All changes preserve bit-identical outputs (exact block grouping, same per-element arithmetic; `run` outputs identical token ids for greedy/sample and a 506-token raw prompt):

- **Prefill attention** (`model.rs`): pass 2 now distributes the existing 8-query blocks and scalar tails by estimated causal cost (LPT over the exact old per-worker block partition) instead of contiguous query ranges. Full-attention causal cost made the last worker ~1.75× over the ideal share; attention (including pass 1) dropped ~251→150 ms at 512 tokens in the profile window. Pass 1 Q/K RMSNorm+RoPE now runs in parallel over tokens (ring cache writes only the final `cap` slots so writes are race-free and final state matches the sequential overwrite order), ~41→16 ms. Upstream's per-thread score scratch reuse (`with_score_scratch` / `ATTN_SCORES*`) is preserved in all prefill and batch paths.
- **Short-conv elementwise** (`model.rs`): prefill depthwise conv/gating/state shift is split across channel slices for `t>=16`, bit-identical arithmetic (~67→27 ms at 512).
- **Residual add** (`model.rs`): `add_inplace_par` splits the 65536+-element residual adds across the pool.
- **Pool fast path** (`pool.rs`): async function-pointer publication + cache-line-padded `generation`/`done`/`start_waiters`; spinning workers wait on the generation without locking the mutex, the caller notifies `start_cv` only if a helper is parked, and the last helper notifies `done_cv` only if the caller timed out spinning. Added tests for the condvar sleep/wake path and slow-helper caller wait.
- **Fused Q4 multi-GEMM** (`kernels.rs`): panels are assigned by tile count (LPT) instead of panel count on the 4-k-chunk W8 layout; fixes the partial 16-row attention-gate panel starving/overloading a worker (output identical).
- **Batched serve attention** (`model.rs`): on top of edge's GQA-grouped batch attention (`779c389`), `(seq, kv-head)` tasks are distributed strided across workers instead of contiguous chunks, balancing mixed sequence lengths while keeping each worker on whole GQA groups.
- **Measured** (interleaved same-window A/B vs edge `3516fd6`, fresh processes, 4T): 512-token prefill median **93.4→102.6 tok/s (+9.8%)**, 32-token prefill **50.0→52.8 tok/s (+5.5%)**; decode **16.80→16.87 tok/s** at 32 tokens and **16.36→16.40** in the 512 mix (neutral/tiny gain). Thermal noise on this laptop (±30% absolute) dominates single runs; both paired rounds favored the candidate by ~9-10% on 512 prefill.
- **Negative results (reverted/not shipped)**: core pinning via `taskset` to physical CPUs 0-3 or 4-7 was neutral (medians 75.79/75.86/75.55 tok/s free/0-3/4-7); a selective 8-logical-thread pool for wide Q4 GEMMs was slower overall (512 prefill 6.09s→6.93s; SMT contention/TDP on this 4c/8t laptop), so not kept. Beware binary code alignment: adding ~30 KB of code shifted the hot Q4 GEMM closure by 32 bytes and cost ~3-5% on unrelated GEMMs; final source keeps the favorable layout.

### Mega-swarm wave 2 final state (2026-12-30, later)

Twelve parallel agents (six on Muse Ember 1.1 via Pi, six on OpenCode) plus follow-up integration/parity fixes; all heavy runs serialized through a lock. All agents’ work is on `edge` (commits `63e0429`..`c85d025`), with parity-restoring defaults kept strict: auto-lookup, W6, and KV head-split-for-all-t were **rejected as defaults** after parity tests caught output flips; explicit `--lookup`/`BRR_W6=1` remain as opt-ins.

- **Final interleaved same-window A/B vs base `b3e69e6`** (`bench`, 4 threads, medians): steady 512-token prefill **66.6 -> 110.7 tok/s (+66%)**; cold first 512 prefill **60.9 -> 98.6 tok/s (+62%)**; cold 128 prefill **49.9 -> 74.2 tok/s (+49%)**; cold 27/32/64/192 prefill **+13.9% / +7.6% / +21.6% / +56%**; decode **16.36 -> 16.71 tok/s (+2.1%)** at ctx512. Cold first 512 wall **10.9 -> 7.4 s**; cold 128 wall **6.8 -> 6.0 s**.
- **`fair_bench.py` vs Ollama, 3 rounds**: long-prompt prefill **101.7-102.2 tok/s vs Ollama 69.7-70.9 (+45%)**; long decode **16.74-16.83 vs 16.17-16.19 tok/s (+4%)**; fresh-process short prefill **57.9-59.4 vs Ollama 53.4-61.6 tok/s** (brr wins round 0, median 58.9 vs 61.1, within thermal noise; standalone cold 27/32-token prefill is +14% / +7.6% over base). Exact dense single-stream decode remains bounded by the 17-19 GB/s DRAM ceiling (`proofs/Roofline.lean`); exact `--lookup`/DSpark and batched `serve` remain the large decode multipliers.
- **Landed wins**: 4-k-chunk Q4 8x8 GEMM (`610bf`); W8/W6/panel THP + XQuant scratch + logits reuse (`3516fd6`); parallel prefill attention/shortconv/norm fusion (`90b458f`); GQA fused decode scores (`0b60dcc`); balanced attention/pool spinner fast path (`f0ac998`); short-prompt scale-broadcast + shared-XQuant + fused f32 panel (`5517268`); 5x16 vision GEMM + packed K/V attention (`1b7ff16`); PNG/resize/patchify (`e055f97`); serve admission-start LRU prefix cache, exact-repeat snapshots, adaptive 256/64 chunks, GQA batch attention (`779c389`); Q4 GEMM8X8 threshold now 64 (`c85d025`) after the vectorized W8 builder made it win 64-255 tokens cold/warm.
- **Verification**: `cargo test --release --lib`: **145 passed, 0 failed, 2 ignored**; **27/27** greedy / greedy-penalty(1.1) / seed-42 parity checks identical `generated_ids` vs base `b3e69e6` across 8 short prompts + long-summary; greedy vision `shapes.png`/`cat_couch.png` ids identical; exact `--ids` checks across W8/W6/panel paths and token lengths.

### Mega-swarm wave 3 startup / tokenizer pass (2026-12-31)

- **Tokenizer parse** (`src/tokenizer.rs`): `Tokenizer::from_gguf` now mmaps the GGUF metadata and parses it directly from slices (no 1 MB `BufReader` with per-string read buffers, no `Vec<String>` copy of the merge table). Token strings are packed into one contiguous arena with `(offset,len)` spans; the vocab index is an open-addressed 16-byte-slot table storing the first 8 key bytes inline plus packed `(offset,len,id)` (preserving first-id-wins duplicate semantics), and BPE merges use an open-addressed `u64 -> (rank,merged_id)` table instead of SipHash `HashMap`s; merge lookups prefetch their three vocab slots. Token ids/decode are unchanged (reference vectors + 27/27 parity). Old parse was 0.42-0.44 s of startup (0.11 s metadata + 0.31 s SipHash/vocab build) and was the critical path; new standalone parse is ~0.05-0.08 s, and its merge-build phase takes 0.16-0.22 s while weight loading streams DRAM (tokenizer join ~0.25-0.33 s, in line with the ~0.30-0.35 s weight load).
- **Head requant + load overlap** (`src/quant.rs`, `src/model.rs`): `requant_q6k_to_q4k_block` fuses the Q6_K->Q4_K block dequant/quantize path (byte-identical to the two-step path, new unit test). Head requantization is ALU-bound while per-layer Q4/Q6 loading is memory/page-fault-bound, so the two now run concurrently inside `load_weights`; layer loading and head requant slow individually but total weight-load compute drops ~15% (also disabled by `BRR_NO_OVERLAP=1`).
- **Interleaved same-window A/B vs base `85887f2`** (fresh processes, 4 threads, 4 ABBA pairs, medians): short-prompt (`What is the capital of France?`, 4 greedy tokens) **wall 0.964 -> 0.878 s (-8.9%)**, reported **load 0.416 -> 0.345 s (-17.1%)**, reported total 0.935 -> 0.863 s; prefill unchanged within noise (0.338 vs 0.336 s). `brr info` wall **0.160 -> 0.092 s (-42%)**; cold 32-token `bench` load **0.411 -> 0.340 s (-17%)**. Exact parity: **147 passed, 0 failed, 2 ignored**; **27/27** greedy/greedy-penalty(1.1)/seed-42 validation checks identical `generated_ids`/`prompt_ids`/text; greedy vision `shapes.png` generated and prompt ids identical (`4`); `brr info --json` identical.
- **Negative/neutral results**: non-temporal (`movntdq`) Q4_K repack stores for freshly faulted huge-page destinations were neutral (layers median 0.224 vs 0.222 s; likely page-zeroing/DRAM bound) and were reverted; overlapping with only 4 head-requant threads was slower than the default 8 (total weight compute ~0.304 vs ~0.284 s); file-backed THP (`madvise(MADV_HUGEPAGE)` on the model mmap) produced no `FilePmdMapped` pages on this kernel, so zero-copy mmap Q6 tensors were not pursued (4 KB TLB risk on decode).
### Wave-3 attention kernel pass (2026-12-31, later)

- **Blocked prefill attention** (`kernels.rs`): `attn_scores_8q_v2` processes two adjacent K positions against four query rows per pass, reusing each loaded Q chunk for both K rows and halving Q load-port traffic (bit-identical per-score FMA/hsum order); `attn_values_8q_v2` tiles 4 queries x 2 8-dim chunks so each score weight feeds two V vectors and each 64-byte V cache line is consumed together (bit-identical per-element FMA order, same tail path). Single-thread kernel microbench (`cargo test --release --lib attn_v2_microbench -- --ignored --nocapture`): scores **26.0->20.2us (-22%) at 512**, **91.3->81.3us (-11%) at 2048**, **402.4->347.4us (-14%) at 8192**; values **23.0->21.2us (-8%) at 512**, 125.9->127.9us (+1.6%) at 2048, **708.0->677.4us (-4%) at 8192** per 8-query block. Interleaved same-window A/B vs `/tmp/opencode/brr_final6` (`run --ids`, 4 threads): 512-token prefill **92.3->98.8 tok/s (+7%, single pair)**, 2048-token prefill 99.0 vs 96.9 tok/s (neutral/slower, 2 rounds, thermal noise; attention is only ~8% of prefill there), 8192-token prefill **71.7->73.2 tok/s (114.3->111.9s, +2.1%)**; decode code unchanged (512/2048/8192 generated-token ids parity OK). Exact parity: **27/27** greedy / greedy-penalty(1.1) / seed-42 validation cases + long-context 512/2048/8192 `--ids` checks vs baseline, `cargo test --release --lib`: **146 passed, 0 failed, 3 ignored**.
- **Negative results (measured, reverted)**: parity-safe head-split prefill for `t>=32` (each worker owns a contiguous query-head slice and replays the baseline 8-query block/scalar task partition, bit-identical) regressed attention pass ~+18% at ctx 2048 and end-to-end prefill because LPT query-split workers process adjacent blocks in lockstep and share each K/V line through L3, whereas head-split partitions workers onto different KV slabs; a spill-free 2-head-at-a-time decode score kernel re-read K from L1 for the second pair and was +2.3%/+13.7% slower in microbench at 2048/8192; dimension-paired decode value accumulation (`4 heads x 2 c-chunks`) was -30% at ctx 512 and neutral at 2048 but +26% slower at 8192 because strided 64-byte V slices defeat sequential DRAM streaming, so decode keeps the row-streaming `gqa_axpy_heads` path.

## Validation

- `cargo test --release --lib` on the dev machine: **145 passed, 0 failed, 2 ignored** (the two `vision::bench_*` benches). Includes tokenizer reference vectors, chat-template byte parity, sampler parity tests, image codec/resize tests, vision golden activations, quant/kernel checks, blocked-attention and fused-kernel differential tests, and DSpark unit tests.
- Greedy text outputs match the Ollama oracle exactly on the tested prompts (e.g. `What is the capital of France?` → `The capital of France is Paris.` with the same token ids), and with `--think` the model produces a reasoning trace and a parsed answer.
- Vision: `validation/images/shapes.png` → `4`; `chart_sales.png` and `validation/images/cat_couch.png` (PNG copy of the COCO cats JPEG) produce correct descriptions. See `validation/README.md` and `notes/vision_notes.md`.
- Developer checks: `src/bin/selftest.rs` (K4 header vector decode vs scalar, Q4/Q6 dot vs exact f32), `src/bin/kbench.rs` (kernel throughput), `src/bin/probe.rs` (token-id prompts + profile breakdown).

## Layout

```
src/gguf.rs      GGUF v3 parser
src/quant.rs     f16/f32, Q4_K repack + f32→Q4_K quantizer, Q6_K dequant
src/kernels.rs   Mat storage, int8 activation quantization, repacked Q4/Q6 GEMM, f32 panel GEMM, fast SiLU, aligned THP buffers
src/pool.rs      persistent lock-free-spinner fork-join thread pool + physical-core detection
src/opencl.rs    optional runtime-loaded OpenCL vision-GEMM offload (off by default at >=3 threads)
src/draft.rs     DSpark drafter for speculative decoding (--draft)
src/lookup.rs    incremental 3-gram index for prompt-lookup speculative drafting
src/model.rs     LFM3 backbone, KV/SWA cache, short-conv state, forward/batch pass, prefix snapshots, profiling hooks
src/vision.rs    vision encoder + projector (self-contained mmproj loader)
src/image.rs     PNG/PPM/BMP decoders, smart resize, bicubic resize, patchify, positions
src/tokenizer.rs byte-level BPE tokenizer with embedded Unicode 16 tables
src/chat.rs      Jinja chat-template port
src/sampler.rs   sampler + RNG + exact greedy penalty verification
src/main.rs      CLI: run / bench / bench-batch / serve / info
notes/           performance roofline, DSpark plan, vision and oracle notes
validation/      prompts, images, oracle capture script
scripts/         fair_bench.py (interleaved Ollama vs brr benchmark)
```

## Limitations

- Fast path needs AVX2+FMA+F16C (Haswell or newer); scalar fallback is correct but slow. Aligned huge-page allocation is Linux-only; other platforms fall back to `Vec`.
- `brr serve` exposes the raw `POST /completion` endpoint (non-streaming; no OpenAI-compatible chat endpoint) and batches up to `--seqs` concurrent sequences.
- JPEG/GIF/WebP decoding requires an external ImageMagick `magick`/`convert` (PNG/PPM/BMP are built in).
- Exact dense single-stream decode is DRAM-bandwidth-bound (~16–17 tok/s on this machine); `BRR_W6=1` enables an optional faster Q6_K multi-token GEMM whose summation regrouping can flip near-tie greedy/sampled trajectories, so it is off by default to preserve exact output parity.
- The LM head is requantized to Q4_K by default; pass `BRR_HEAD_FP=1` for the original Q6_K head (slightly slower, bit-closer to the GGUF weights).
