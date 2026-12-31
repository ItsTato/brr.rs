# Multi-user serving for brr.rs (`brr serve` + batched decode)

## Why concurrency is the multiplier

Single-sequence decode streams ~1.02 GB of weights per token from DRAM
(17 GB/s ceiling => ~16 tok/s). That cost is *per forward*, not per token:
one batched forward at batch B streams the same weights once for B tokens
and turns the step into a GEMM. Measured with `brr bench-batch`
(same prompt prefilled once, state cloned per sequence, greedy decode):

| sequences | aggregate decode | per-seq |
|---|---|---|
| 1 | 16.7 tok/s | 16.7 tok/s |
| 4 | 37.5 tok/s | 9.4 tok/s |
| 16 | 44.0 tok/s | 2.8 tok/s |

Aggregate saturates around batch 16–32 when the batched GEMMs become
compute-bound (~170–250 GFLOP/s effective depending on Q4/Q6 mix and
thermal state); per-user latency drops accordingly. This is the standard
continuous-batching trade: throughput up ~3x, per-user token latency down.

Ollama's runner does not batch: its llama-server is launched with `-np 1`
(single sequence slot), so concurrent `/api/chat` requests queue serially.
Measured 2026-12-30, 8 concurrent greedy requests (48 max tokens each):

| server | wall | aggregate |
|---|---|---|
| Ollama (llm3-vl:2b, `-np 1`) | 15.3 s (202 tok) | 13.2 tok/s |
| brr serve `--seqs 8` | 6.9 s (336 tok) | **48.8 tok/s** |
| brr serve `--seqs 4` | 10.3 s (336 tok) | 32.6 tok/s |

So under multi-user load brr's batched serving is ~3.7x Ollama's aggregate
throughput on this machine, even though single-user long-prompt prefill
still trails (see README performance table).

## Design (`src/main.rs` `cmd_serve`, `src/model.rs` batch core)

- `SeqState`: per-sequence KV caches + short-conv histories + pos.
  `Model::forward_batch_step(seqs, tokens)` advances every sequence by one
  token in a single forward: fused QKV/gate+up matmuls at `t = B`,
  per-sequence RoPE/KV append in pass 1 (RoPE tables once per forward),
  attention parallel over `(sequence x kv_head)` GQA tasks in pass 2 (each
  task streams K/V rows once for its head group, exact per-head order),
  LM head over `[B, vocab]`.
- Scheduler (owns the model on one thread): admits requests while
  `active < --seqs`; admission = tokenize (raw completion, BOS prepended),
  single-sequence prefill, clone KV/conv state into a `SeqState`, sample
  first token with that sequence's own `Sampler`. Each step: one batched
  forward, sample per sequence (penalties use per-seq history), finish on
  EOS/stop-id or `--max-tokens`, reply to the waiting connection thread.
  Requests beyond `--seqs` queue in the channel.
- Front end: std-only HTTP/1.1, thread per connection.
  `GET /health` -> `{"status":"ok"}`;
  `POST /completion` JSON `{prompt, max_tokens|n_predict, temperature,
  top_k, repeat_penalty, seed}` -> `{content, tokens_predicted,
  finish_reason}`. No streaming yet; no OpenAI chat endpoint yet.

## Wave 2: admission-start prefix cache, adaptive chunks (2026-12-30)

- **Lazy prefix lookup.** The prefix-cache lookup and restore now happen
  when an admission reaches the head of the pending queue, not at ingest.
  Concurrent clients sharing a system prompt are all ingested before any
  prefill starts, so ingest-time lookup missed for every follower; now
  follower admissions reuse snapshots taken during earlier prefills.
- **Non-destructive LRU cache.** The old ingest path pruned every
  snapshot not matching the newest prompt (alternating prefixes evicted
  each other) and only cached multiples of 128 up to 1024 tokens, max 8
  entries. Now: LRU-ordered (hits touched), snapshots every 64 tokens at
  any length up to ctx plus a final-position snapshot storing the last
  token's logits — an exact repeat skips prefill entirely and samples
  from the stored logits. Budgeted by entries (`BRR_PREFIX_MAX`,
  default 32) and bytes (`BRR_PREFIX_CACHE_MB`, default 384 MiB).
  Restore/locate math is the same cache state as prefilling those
  tokens, so outputs are unchanged apart from the usual batch-timing
  near-tie flips (see parity below).
- **Adaptive prefill chunk.** Default chunk is 256 tokens (t=256 reaches
  the fast 8x8 Q4 GEMM path), refined to 64 while the head admission is
  inside a prefix shared with a queued admission, so followers restore
  on a fine grid. `BRR_PREFILL_CHUNK` still fixes the size.
- **GQA-grouped batch attention.** `forward_batch_step` pass 2 now tasks
  over (seq, kv-head) groups and streams each K/V row once per group
  instead of once per query head (per-head dot/softmax/axpy order is
  unchanged — bit-identical results). Measured neutral at ctx 512 /
  batch 16 (`bench-batch` aggregate median 39.8 vs 39.1 tok/s
  interleaved; GEMM-bound there), expected to help at long ctx.

Measured interleaved same-window (greedy, `--seqs 8 --ctx 2048`,
16 max tokens/request, wall time):

| scenario | before | after |
|---|---|---|
| shared8 first wave (~450 tok shared prefix + unique suffix x8) | 84.1 s | 27.7 s |
| shared8 second wave (same prompts again) | 18.9 s | 3.3 s |
| mixed16 (interleaved medians, 2 rounds each) | 55.6 s | 37.2 s (-33%) |
| shortshared8 (<64 tok shared prefix), repeat wave | 11.3 s | 3.3 s |

(Note: chunk=256 alone on the old binary measured 35.7 s on mixed16 vs
52.6 s at chunk=128, i.e. most of the mixed gain is the chunk size; the
shared-prefix gains are the lookup/cache redesign.) First-wave
shortshared is unchanged (shared prefix below the 64-token snapshot
grid). Parity: 8/8 sequential factual prompts byte-identical contents
vs the 7f23da4 binary, shortshared concurrent hashes identical,
`cargo test --release --lib` 129 passed. Degenerate repetitive prompts
show near-tie token flips under concurrency (the old binary also flips
against itself between rounds there, since batch composition timing
changes GEMM rounding).

## Wave 3: batched-decode W8, short shared-prefix snapshots (2026-12-31)

- **Batched-decode Q4 8x8 GEMM** (`Mat::matmul_batch` / `Mat::matmul_many_batch`):
  `forward_batch_step` previously used the generic per-row 8t/nt int8 kernels
  for all batch sizes <64, while the Q4 8x8 `W8` GEMM was already built during
  serve prefill (chunk 256/64) for most matrices. Batch decode now dispatches
  to W8 from 8 tokens up (`BRR_BATCH_GEMM8X8_MIN_T`, default 8), with the
  repack built lazily only once `t >= 12` (at `t = 8` it is used only if
  prefill already built it; `BRR_NO_BATCH_GEMM8X8=1` opts out). Odd batch
  sizes >=12 run W8 on the 4-aligned prefix and the exact generic kernels on
  the 1-3 row tail. `bench-batch` interleaved (tokens 64, max 12, 4 threads):
  seqs 8 **42.98 -> 49.34 tok/s (+14.8%)**, seqs 16 **44.79 -> 64.54 tok/s
  (+44.1%)**; short-prompt 16-way (tokens 16, max 8, includes the 0.33 s
  one-time W8 repack) **44.62 -> 55.04 tok/s (+23.4%)**. At seqs 4 the W8
  repack is bandwidth-bound (1.9 GB vs 0.86 GB weights, ~20% slower), so
  `t < 8` stays on per-row kernels. W8 changes the f32 summation order
  relative to the per-row kernels (same int8 weight/activation math), like the
  existing prefill W8 path; validation parity is checked below.
- **Short shared-prefix snapshots**: the chunked-prefill scheduler split
  shared prefixes only on a 64-token grid, so a shared short system prompt
  (<64 tokens) had no snapshot and every follower re-prefilled it. When the
  head admission shares 16-63 tokens with a queued admission, it now splits
  exactly at that boundary and snapshots it (`shared_boundary`); followers
  restore it and prefill only their unique suffix. `PrefixSnap::restore` also
  skips zero-filling whole KV caches (attention only reads active positions).
- **Exact batch GQA attention**: batch pass 2 uses `attn_scores_gqa` and
  `gqa_axpy_heads` (bit-identical to per-head `dot_f32`/`axpy_f32`, unit
  tests cover them) to stream each K/V row once per 4-head group.
- **Measured interleaved same-window serve mixed workload** (half shared-prefix
  requests, quarter short, quarter medium; `serve --seqs N --ctx 2048 --threads
  4`, greedy rp1.1, max 16/24 tokens, 2 rounds each, server restarted per run):

| concurrent | base wall (med) | cand wall (med) | base agg | cand agg | delta |
|---|---|---|---|---|---|
| 4 | 4.417 s | 3.722 s | 11.06 tok/s | 12.94 tok/s | **+17.0%** |
| 8 | 8.812 s | 6.405 s | 12.73 tok/s | 17.69 tok/s | **+39.0%** |
| 16 | 19.56 s | 12.66 s | 17.63 tok/s | 26.92 tok/s | **+52.7%** |

- **Parity**: `cargo test --release --lib` 145 passed, 0 failed, 2 ignored;
  serve sequential validation prompts identical; 16-way concurrent validation
  prompts (deterministic staggered arrival, duplicates exercise prefix cache)
  identical for default W8 and `BRR_NO_BATCH_GEMM8X8=1` and candidate
  self-repeat; concurrent long-summary mix identical; `brr run` 27-case
  greedy/greedy-penalty/seed-42 parity identical (default run paths unchanged).
  On mixed custom prompts with shared prefixes, outputs can differ from the
  uncached baseline at near-ties because splitting the prefill changes chunk
  boundaries/kernel paths (existing chunked prefill/prefix cache has the same
  property) and arrival-order changes which leader runs B=1 steps.
- **Risks / next**: W8 extra RSS ~1.9 GB when built (already paid by any
  prompt >=64 tokens in baseline prefill; short 8-way batches avoid it via the
  lazy build gate). Batch sizes 13-15 use W8 prefix + generic tail; only exact
  multiples of 4 (8,12,16,...) have zero tail weight-pass cost. The seqs 4
  `bench-batch` path (W8 disabled) measured 38.30/38.82 base vs 37.79/37.30
  tok/s candidate in the final interleaved pair (-2.6%, code-layout noise
  range); serve n=4 still gains +17% from shared-prefix snapshots.

## Limits / next steps

- Admission prefill blocks the batch (a 512-token prefill stalls other
  sequences for ~7 s cold). Chunked prefill (token-budget per step shared
  with decode) is the natural next step.
- KV memory per sequence: ~24 KB/token for full-attention layers
  (6 layers x 4 KV heads x 128 dims x 2 (K+V) x 4 B) + SWA ring.
  At `--ctx 2048` that's ~50 MB/sequence; `--seqs` should be sized to RAM.
- Sampling is per-sequence full `Sampler` (temp/top-k/penalties supported
  via request fields); speculative decoding is not used in serve mode
  (batching already amortizes weight reads; DSpark would need per-seq
  draft state).
- Identical prompts in bench-batch share the first sampled token; the
  scheduler path samples per sequence from its own logits, so real
  clients diverge as their prompts/history diverge.
