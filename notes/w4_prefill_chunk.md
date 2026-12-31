# Wave 4: prefill chunk scheduling (run/bench full-prompt vs serve chunks) — negative result for a default, env opt-in shipped

## Question

`run`/`bench`/`bench-batch` prefill the whole prompt in one
`forward_embeddings` call; `serve` prefilled in 256-token chunks (64 inside a
shared prefix). Does chunking long prompts in the single-sequence path speed
up prefill, and can it ship as the default while keeping output identical to
the wave-3 baseline (`694a4ea`, `/tmp/opencode/brr_final6`)?

## Why prompt length mod 4 matters (dispatch map, default envs, AVX2)

Per matmul, `t` = chunk size selects the kernel:

- Q4_K, `t>=64 && t%4==0`: 8x8 GEMM (fast, ~100 tok/s end-to-end).
- Q4_K, `t%4!=0 && t>=256`: fused fp32 panel (t<2048) / resident panel
  (t>=2048) — measured ~2x slower end-to-end.
- Q6_K, `64<=t<256`: bit-exact repacked GEMM; `t>=256`: resident fp32 panel.
- Q4/Q6 `t<64` or non-multiple-of-4 below 256: generic int8 row kernels.

So a 1022-token prompt (the `bench --tokens 1024` synthetic prompt is 1022
tokens after the chat template) runs every Q4_K matmul through the panel
path, while 512- and 4096-token prompts run the 8x8 GEMM. Baseline profile
(`BRR_PROFILE=1`, 4 threads):

| tokens | prefill | ffn_gate_up | ffn_down | conv_in |
|---|---|---|---|---|
| 1022 | 20.7 s (49 tok/s) | 10.1 s | 5.1 s | 2.6 s |
| 4096 | 41.3 s (99 tok/s) | 14.8 s | 7.6 s | 3.2 s |

## Measurements (interleaved same-window, medians, 4 threads)

Chunking implemented env-first in `Model::forward_core` (intermediate chunks
skip the LM head, taps concatenated; verify/decode paths untouched), so all
below are one binary with `BRR_PREFILL_CHUNK` variants.

Cold (fresh process, `bench --tokens N --max-tokens 1`), tok/s medians:

| prompt tokens | full | c32 | c64 | c128 | c256 | c512 | adaptive-256+residue |
|---|---|---|---|---|---|---|---|
| 512 (%4=0) | 103.3 | – | – | – | 101.4 | – | (=full) |
| 1022 (%4=2) | 49.2 | 54.2 | 91.5 | 88.0 | 85.0 | 76.5 | 96.7 |
| 1025 (%4=1) | 48.6 | – | – | – | 104.7 | – | – |
| 4096 (%4=0) | 102.1 | – | 91.0 | 92.5 | 99.3 | – | (=full) |

Warm (warmup=1) at 1022: full 50.5, c64 93.0, adaptive 100.5 tok/s.

Two adaptive plans were tried as defaults and **both rejected**:

1. **8x8-regime plan** (256-token chunks + final 64..256 chunk + residue
   ≤63; +96% cold at 1022, +69% at 513): changes GEMM dispatch vs the
   panel baseline. 24/27 parity (the suite's 514-token `long` prompt flips
   in greedy-penalty and sampled modes, and at generated token 5 in greedy).
   Raising the threshold to ≥1024 makes 27/27 + synthetic long `--ids`
   pass, but a realistic-prompt flip probe (long_summary repeated ×2/×3/×4
   continuations, 1026–2034 tokens) flips **4/4 prompts within 5 greedy
   tokens** — panel f32 vs int8-activation rounding is ~1e-2 relative, not
   ulp-level. Not exact.
2. **Panel-regime plan** (258-token chunks, all ≥256 and %4≠0, staying in
   the full prompt's fused/resident-panel dispatch; +26% at 1022, +5.6% at
   4095): passes 27/27 and synthetic long `--ids`, but the same realistic
   flip probe still flips 4/4, and probe logits differ materially
   (0.1–0.35 absolute). Isolation envs (`BRR_NO_BLOCKED_ATTN`,
   `BRR_NO_ATTN_GQA`, `BRR_NO_PANELS`, `--threads 1`) all still differ.

## Root cause: sliding-window ring semantics make any chunking inexact

A tiny synthetic-model bisect (F32 mats, `forward_core_once` whole vs
256/150-token splits, tap capture) isolated it:

- Conv-only stacks: **bit-exact** under chunking (shipped as a unit test,
  `chunked_conv_stack_bit_exact`).
- Full/sliding attention stacks: ulp-level diffs (~2e-7; blocked-kernel vs
  scalar grouping).
- `[Sliding → Full]`: material diffs (0.53). Tap bisect: after the sliding
  layer, tokens in the *first* chunk differ by ~5.0, later tokens match.

Mechanism (pre-existing baseline semantics, not introduced here): sliding
pass 1 writes **all** tokens' K/V into the 256-slot ring — for `t > 256`
later tokens overwrite earlier slots — and only then does pass 2 attend.
Early queries in a long single forward therefore read later positions' K/V
from their window slots. Chunked forwards (≤256/chunk, as in serve) read
the correct recent K/V instead. Kernel-level t-split invariance holds
(`matmul_split_t_bit_parity` in `kernels.rs`: single matmuls and
`matmul_many` are bit-identical whole-vs-split at model shapes in the
8x8/panel/resident regimes), but model-level chunking of >256-token
prompts cannot be bit-identical to the full forward while this semantics
stands — for any chunk size.

Fixing the sliding pass (wave-by-wave pass1/pass2 interleaving, or
attending from a per-forward K/V buffer for overwritten slots) is a
separate correctness change: it would change full-forward outputs for
>256-token prompts versus `brr_final6` (27-case parity would need
re-baselining) and belongs to an attention-scoped task, not this one.

## Shipped

- `BRR_PREFILL_CHUNK=n` now also chunks `run`/`bench`/`bench-batch`/`probe`
  prefills (fixed tiling; unset/`0` = full forward, the unchanged default).
  This is the same opt-in class as serve's chunks and `BRR_GEMM8X8_TAIL`:
  expect ~1.7–2× prefill on long non-multiple-of-4 prompts (e.g. 1022 tok:
  49→85 tok/s at chunk=256, 49→92 at chunk=64) with possible near-tie token
  flips versus the full forward. Speculative-verify and decode forwards are
  never chunked; DSpark tap capture is chunk-concatenated.
- No default chunking. `%4==0` prompts measured neutral-to-negative under
  chunking anyway (4096: c256 −2.7%, c64 −10.9% vs full).
- Tests: `chunk_plan_is_plain_fixed_tiling`, `chunked_conv_stack_bit_exact`
  (model.rs), `matmul_split_t_bit_parity` (kernels.rs, kernel-level only).
  Full suite, 27-case parity vs `brr_final6`, and long `--ids`
  (512/1022/1025/2047/4095/4096) all pass with the default (unchanged path);
  realistic-prompt flip probe is identical under the default.

## Risks / next steps

- The sliding ring overwrite-in-pass1 semantics deserve an owner decision:
  correct (wave-interleaved) sliding attention will change long-prompt
  outputs vs every shipped binary to date. Serve already diverges from
  `run` here for >256-token prompts.
- If that is ever fixed, panel-regime chunking (+26% at 1022) still faces
  blocked-vs-scalar ulp grouping in attention, so exactness would remain
  suite-level, not bit-level.
