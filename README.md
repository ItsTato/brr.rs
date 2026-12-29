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

# Throughput benchmark
brr bench --model model.gguf --tokens 512 --max-tokens 64 --runs 2 --warmup 1 \
  --greedy --repeat-penalty 1.0 --ignore-eos --threads 4

# Model inspection
brr info --model model.gguf --mmproj mmproj.gguf [--json]
```

Useful flags: `--system`, `--default-system`, `--think/--no-think` (default `--no-think`), `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`, `--ctx`, `--stop-ids`, `--stats`, `--json`, `--quiet`, `--dump-tokens`.
Environment: `BRR_HEAD_FP=1` keeps the tied LM head in Q6_K instead of requantizing it to Q4_K; `BRR_PROFILE=1` prints per-op timings for `bench`; `BRR_VISION_SCALAR=1` forces the scalar vision path.

Recommended defaults: `--threads 4` (one per physical core; SMT hurts both decode and prefill here), greedy or the model-card sampler (`temp 0.1, top-k 50, top-p 1.0, min-p 0, repeat-penalty 1.1`).

## Performance on Laptop Che (measured)

Machine: Intel i5-10310U (4 cores / 8 threads, Comet Lake, AVX2/FMA/F16C, no AVX-512/VNNI), 14 GB RAM, Ubuntu, CPU governor `powersave`. Ollama 0.40.21 `lfm3-vl:2b` runner (`llama.cpp`, 4 threads, 128k ctx, f16 KV) as reference. Interleaved runs in the same window via [`scripts/fair_bench.py`](scripts/fair_bench.py); unique nonce prompts so Ollama's prompt cache cannot hide prefill; greedy (`temp 0`, `repeat_penalty=1.0`, `think=false`, 64 generated tokens); `brr` with 4 threads.

| Workload | Ollama (2 rounds) | brr (2 rounds) |
|---|---|---|
| Short prompt (~27 tok) prefill | 82.6 / 64.9 tok/s | **69.6 / 67.0 tok/s** |
| Short prompt decode | 16.28 / 16.09 tok/s | **16.79 / 16.14 tok/s** |
| Long prompt (719 vs 512 tok) prefill | **79.4 / 70.9 tok/s** | 48.4 / 48.6 tok/s |
| Long prompt decode | n/a (1 token measured) | 14.99 / 15.04 tok/s |

Our standalone best-case runs (higher CPU clock) reached **~63 tok/s prefill on 512 tokens** and **~15–16.5 tok/s decode**; the 300-image-token cat image ran at **~67 tok/s** LLM prefill (vision encode + load + prefill + answer ≈ 8.0 s total with cold caches, answer correct: two tabby cats sleeping on a pink blanket plus two remote controls).

### About the "~3x faster in Rust" claim

It is **not true for Q4_K_M decode on this laptop**, and this project proves why rather than hiding it:

- The checkpoint is 1.091 GB (5.05 bits/weight); every decoded token must stream essentially all of it from DRAM. Che's measured streaming read ceiling is **17–19 GB/s** (4 physical cores; SMT adds nothing). That caps decode at **15.6–17.4 tok/s**.
- Ollama already runs at **16.1–16.3 tok/s** (~92–100 % of the bandwidth roofline). No kernel work can triple that without cutting bytes/token to ~0.40 GB (≈1.6 bits/weight, e.g. IQ1-class quantization with quality loss) or speculative decoding with high acceptance.
- `brr` reduces bytes/token below Ollama (compact 144-byte Q4_K blocks, tied head requantized Q6_K→Q4_K: **1.024 GB** of weights vs 1.091 GB, verified to give identical greedy tokens on 5/7 validation prompts and only synonym-level differences on the rest). It matches/edges Ollama's decode (16.1–16.8 vs 16.1–16.3 tok/s) and short-prompt prefill, while using ~1.1 GB RSS for text (vs Ollama's ~3.1 GB with a 128k-entry f16 KV cache).
- Fast prefill is compute-bound (≈3.46 GFLOPs/token). Our int8 kernels sustain ~250–260 GFLOP/s on large Q4_K GEMMs; Ollama's tuned llama.cpp + Q4_K repack + f16 KV reaches higher effective throughput on long prompts. `brr` is still **~1.5× slower on long-prompt prefill**; realistic remaining headroom is in a register-tiled multi-row Q4_K GEMM and a fused multi-token Q6_K FFN-down kernel (see `notes/perf_baseline.md` for the roofline, microbenchmarks and levers, and `notes/dspark_plan.md` for the speculative-decoding route).
- Speculative decoding was evaluated: the bundled llama.cpp DSpark drafter loads and runs with this target, but observed acceptance was low (mean accepted length 2.3/9 in one probe; docs warn quantized CPU targets see little/no gain). A 3× speedup would require sustained accepted length ≥4 with a fast batched verify; that is future work, not a current result.

## Validation

- `cargo test --release --lib` on Laptop Che: **109 passed, 0 failed, 2 ignored** (the two `vision::bench_*` benches). Includes tokenizer reference vectors, chat-template byte parity, sampler parity tests, image codec/resize tests, vision golden activations, quant/kernel checks.
- Greedy text outputs match the Ollama oracle exactly on the tested prompts (e.g. `What is the capital of France?` → `The capital of France is Paris.` with the same token ids), and with `--think` the model produces a reasoning trace and a parsed answer.
- Vision: `validation/images/shapes.png` → `4`; `chart_sales.png` and `validation/images/cat_couch.png` (PNG copy of the COCO cats JPEG) produce correct descriptions. See `validation/README.md` and `notes/vision_notes.md`.
- Developer checks: `src/bin/selftest.rs` (K4 header vector decode vs scalar, Q4/Q6 dot vs exact f32), `src/bin/kbench.rs` (kernel throughput), `src/bin/probe.rs` (token-id prompts + profile breakdown).

## Layout

```
src/gguf.rs      GGUF v3 parser
src/quant.rs     f16/f32, Q4_K repack + f32→Q4_K quantizer, Q6_K dequant
src/kernels.rs   Mat storage, int8 activation quantization, AVX2 kernels, cache-blocked GEMM, fast SiLU, THP hints
src/pool.rs      persistent fork-join thread pool
src/model.rs     LFM3 backbone, KV/SWA cache, short-conv state, forward pass, profiling hooks
src/vision.rs    vision encoder + projector (self-contained mmproj loader)
src/image.rs     PNG/PPM/BMP decoders, smart resize, bicubic resize, patchify, positions
src/tokenizer.rs byte-level BPE tokenizer with embedded Unicode 16 tables
src/chat.rs      Jinja chat-template port
src/sampler.rs   sampler + RNG
src/main.rs      CLI: run / bench / info
notes/           performance roofline, DSpark plan, vision and oracle notes
validation/      prompts, images, oracle capture script
scripts/         fair_bench.py (interleaved Ollama vs brr benchmark)
```

## Limitations

- Fast path needs AVX2+FMA+F16C (Haswell or newer); scalar fallback is correct but slow. Only Linux THP hinting is implemented (optional).
- Single sequence at a time (no batching, no continuous batching, no server API).
- JPEG/GIF/WebP decoding requires an external ImageMagick `magick`/`convert` (PNG/PPM/BMP are built in).
- Text and vision prefill are optimized for correctness first; Q6_K multi-token FFN-down and a register-tiled multi-row Q4_K GEMM remain the main performance opportunities.
- The LM head is requantized to Q4_K by default; pass `BRR_HEAD_FP=1` for the original Q6_K head (slightly slower, bit-closer to the GGUF weights).
