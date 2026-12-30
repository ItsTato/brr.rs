# AGENTS.md

`brr` is a from-scratch, dependency-free Rust CPU inference engine for LFM3-VL-2B.

## Hard constraints

- **Keep it dependency-free**: no third-party crates (no `cargo add`). GGUF parsing, tokenizer, kernels, image codecs, HTTP server, and thread pool are all std-only in-tree. External tools (ImageMagick `magick`/`convert`, OpenCL via runtime `dlopen`) are optional runtime fallbacks, not build deps.
- Single crate, no `build.rs`, no CI, no formatter/linter config or pre-commit hooks. Source is hand-formatted with long lines; avoid repo-wide `cargo fmt`/clippy sweeps.
- Default branch is `edge` (no `main`).
- `.cargo/config.toml` sets `-C target-cpu=native`; release binaries are machine-specific. Always build/test with `--release` (debug kernel tests are extremely slow).

## Commands

```bash
cargo build --release --bin brr
cargo test --release --lib                    # main suite (~128 tests, 2 ignored vision benches)
cargo test --release --lib vision::tests::golden_g4x4 -- --nocapture   # single test
cargo test --release --lib vision::tests::bench_ -- --ignored --nocapture
./target/release/brr --help                   # run | bench | bench-batch | serve | info
```

Manual diagnostic binaries (take a model GGUF path; not part of `cargo test`):

```bash
cargo run --release --bin selftest -- MODEL.gguf   # Q4_K/Q6_K kernel checks
cargo run --release --bin kbench -- MODEL.gguf     # kernel throughput
cargo run --release --bin probe -- MODEL.gguf --ids 1,2,3 --steps N [--threads N]
```

## Models and model-gated tests

Model GGUF files are not committed. README documents the `LFM3-VL-2B-Q4_K_M.gguf` and mmproj downloads/SHAs; common local paths are `~/brr-models/...` and `models/lfm3-vl-2b/...`.

Several tests **silently return/pass when models or fixtures are missing**; check stderr (`--nocapture`):

- `BRR_GGUF` (or `BRR_GGUF_PATH` / `LFM3_GGUF`): enables `tokenizer::tests::gguf_tokenizer_reference_vectors`; default lookup includes `$HOME/brr-models/LFM3-VL-2B-Q4_K_M.gguf`.
- `VISION_MMPROJ` (default `$HOME/brr-models/mmproj-LFM3-VL-2B-BF16.gguf`): enables vision load/golden tests. Golden activation tests also need `VISION_GOLDEN=<dir>` with external `*_pv.bin`/`*_emb.bin`/`*_layer*.bin` dumps (not in repo).
- `BRR_DSPARK_GGUF` (+ `BRR_TARGET_GGUF`, default `$HOME/brr-models/LFM3-VL-2B-Q4_K_M.gguf`): enables `draft::tests::real_gguf_dspark_smoke` with the DSpark drafter GGUF.

## Docs that are stale

Trust `src/main.rs` usage and the code over the README where they conflict:

- README "Limitations" still claims no batching/server; `brr serve` (std-only HTTP: `GET /health`, `POST /completion`) and `brr bench-batch` exist. See `notes/serving.md` for the real batched scheduler/prefix-cache/chunked-prefill design.
- `validation/README.md` references `brr validate-one` and `brr tokenize`, which are not implemented, and its golden response files (`text_golden.json`, etc.) are not captured yet (`validation/golden/` only has requests/meta/log).
- README lists only some env toggles; `grep -rn 'env::var' src/` for the full `BRR_*` set (e.g. `BRR_PREFIX_CACHE`, `BRR_PREFILL_CHUNK`, `BRR_FFN_DOWN_Q4`, `BRR_F32GEMM_MIN_T`, `BRR_NO_GEMM8X8`). `BRR_PREFIX_CACHE` is on by default in `serve`.

## Architecture map

- `src/main.rs`: hand-rolled CLI parsing, commands, HTTP server; `src/lib.rs` exports the library modules.
- `src/model.rs`: LFM3 backbone, KV/SWA cache, short-conv state, single-seq `prefill`/`decode_one`, batched `forward_batch_step` + `SeqState` (serve/bench-batch). No unit tests in this file; verify changes with real weights via CLI/bench/oracle.
- `src/kernels.rs` + `src/quant.rs`: matrix storage (`Mat`/`MatData`), `XQuant` int8 activations, cache-blocked GEMMs, AVX2 and scalar paths. Vectorized quant/repack paths are tested bit-/byte-identical to scalar references; keep both paths in sync and preserve numerical behavior unless an intentional numerics change is measured.
- `src/vision.rs`: self-contained mmproj GGUF loader + vision tower/projector (separate from `src/gguf.rs`); `src/image.rs`: PNG/PPM/BMP decoders and resize/patchify (JPEG/GIF/WebP via ImageMagick fallback).
- `src/chat.rs`: byte-exact port of the checkpoint's Jinja template (whitespace-sensitive, parity tests); `src/tokenizer.rs` embeds pre-tokenizer/Unicode tables; `src/sampler.rs` RNG + sampling.
- `src/draft.rs`: DSpark drafter/speculative decoding; `src/opencl.rs`: optional runtime-loaded OpenCL vision GEMM offload; `src/pool.rs`: persistent fork-join pool and `physical_cores()`.

## Performance work

- Default threads = physical cores; 8 logical threads consistently regress LM prefill/decode and vision encode. SMT is only used in specific load phases.
- Performance claims are measurement-driven: absolute tok/s varies ±30% with thermal state on the dev laptop, so use interleaved same-window A/B comparisons. `scripts/fair_bench.py --model ~/brr-models/LFM3-VL-2B-Q4_K_M.gguf` compares against a live Ollama (benchmarking, not CI).
- Decode is DRAM-bandwidth-bound on the target laptop; see `notes/perf_baseline.md`, `proofs/Roofline.lean`, and README "Optimization pass" (includes measured negative results). Updates usually record measurement plus negative results in README/notes.
- `notes/vision_notes.md`, `notes/oracle_report.md`, and `notes/dspark_plan.md` hold the reference details for their subsystems.
