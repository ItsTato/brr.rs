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
  finish_reason}`. (OpenAI- and Ollama-compatible endpoints were added
  later — see the wave-5 section at the end of this file.)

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
  on a fine grid. `BRR_PREFILL_CHUNK` still fixes the size (wave 4:
  the same env now also fixes the chunk size for `run`/`bench` prefills
  as an opt-in; it is not a default there — see
  `notes/w4_prefill_chunk.md`).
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

## Wave 4: serve admission restore (2026-12-31)

Audit of the remaining admission/restore overhead on top of wave 3, against a
fresh build of unmodified `694a4ea` as base (`cargo test --release --lib`: 158
passed, 0 failed, 4 ignored, incl. two new bit-exact KV-copy tests):

- **Exact shared-boundary split for shared prefixes >= 64 tokens.** Wave 3
  split 16-63 token shared prefixes exactly at the boundary, but >= 64 still
  crawled through the shared segment in 64-token chunks (each capturing a
  full snapshot that was then mostly evicted by the byte budget) while
  unique segments used 256-token chunks. The head admission now splits at
  the shared boundary for any shared prefix >= 16 tokens, in chunks of at
  most 256 (the final chunk extends to 320 when that finishes the segment in
  one chunk instead of leaving a tiny tail), and snapshots the boundary.
  Followers restore the exact system-prompt length and prefill only their
  suffix; intermediate snapshots land only at 256-token chunk ends.
- **Compact sliding-ring snapshots.** `PrefixSnap` captured/restored whole
  256-slot ring buffers per sliding layer (~12 MB at any `pos`), although
  at `pos < 256` only slots `0..pos` are live and at `pos >= 256` every slot
  is. Capture/restore now move only the live slots `0..min(pos, cap)` per
  head (the same written-before-read invariant wave 3 used to drop the
  zero-fill on restore; every attention reader respects its `j0..=p`
  window). Snapshot byte accounting drops accordingly, so short-prefix
  snapshots cost ~3 MB instead of ~14 MB against the 384 MiB budget.
- **Partial `SeqState::clone_from_model`.** Admission cloned whole
  `max_seq`-sized KV slabs (~63 MB at `--ctx 2048`) per sequence, including
  stale slots past `pos` that batched pass 2 never reads before pass 1
  overwrites them. It now allocates the slabs uninitialized and copies only
  live rows (full: `0..pos`, sliding: `0..min(pos, cap)`), bit-identical for
  every readable entry. This also speeds `bench-batch`'s per-sequence clones.
- **Measured interleaved same-window serve A/B** (`serve --seqs N --ctx 2048
  --threads 4`, greedy rp1.1, server restarted per run, order alternated):

| workload | base wall (med) | cand wall (med) | delta |
|---|---|---|---|
| longshared16 (813-tok shared prefix + suffix, mixed shorts/mediums, 3 rounds) | 24.44 s | 18.91 s | **-22.6% wall (+29.2% agg)** |
| longunique8 (813 shared + ~576 unique per prompt, 1389 tok, 2 rounds) | 65.37 s | 59.11 s | **-9.6% wall (+10.6% agg)** |
| wave-3 mixed16 (41-tok shared, 2 rounds) | 11.86 s | 11.56 s | -2.5% (noise; ranges overlap) |
| wave-3 mixed8 (2 rounds) | 5.60 s | 5.80 s | +3.5% wall (noise; ranges overlap) |

  The wave-3 mixed workloads have < 64-token shared prefixes, so the chunk
  split is unchanged there and only the copy reductions apply: no measurable
  delta beyond noise (their walls overlap), i.e. the copies were already
  small next to GEMM time for short prompts, and now cost strictly less
  memory traffic. The prefill kernel curve is unchanged (`bench` 256 tok:
  112.6 vs 112.9 tok/s base/cand), confirming `run` paths are untouched;
  capture counts on long prompts drop sharply (longunique: 50 snapshot log
  lines -> 18).
- **Parity**: `brr run` 27/27 greedy/greedy-penalty/seed-42 identical vs
  `brr_final6`; serve sequential, concurrent-8 and concurrent-long validation
  prompts identical vs `brr_final6`; sequential long-shared restore
  (813-token leader/follower/exact-repeat) identical vs both fresh base and
  `brr_final6`; longunique concurrent contents identical round 0. On the
  degenerate repetitive longshared prompts, concurrent contents differ
  between base and candidate — but the base binary also differs against
  itself between fresh-server repeats (1/8 requests; candidate 4/8), the
  documented timing-dependent batch-composition near-tie flips. Splitting a
  >= 64-token shared prefill at a different chunk boundary is the same class
  as the existing chunked-prefill/prefix-cache and wave-3 short-shared
  behaviour; deterministic (sequential `serve`, `run`) outputs are unchanged.
- **Audited, not shipped**: raising the default prefix entry cap (32) — the
  byte budget already bounds default memory use, and with
  `BRR_PREFIX_CACHE_MB=0` (unlimited bytes) the entry cap is the only guard
  against multi-GB retention of long snapshots; deferring prompt embedding
  from ingest to admission (only the suffix is needed after a restore) —
  dequantizing ~800 embedding rows is ~7 MB of writes against seconds of
  prefill; caching the per-chunk `common_prefix_len` scan — at most
  15 x prompt-length u32 compares per chunk, microseconds next to a chunk
  forward; parallelizing restore/capture copies — single-thread memcpy of
  the live rows is ~1 ms at 450 tokens against ~50-100 ms saved per restored
  chunk pass it replaces.

## Wave 4: small-batch (seqs 2/3/4) dispatch tuning — measured negatives (2026-12-31)

All experiments below were bit-exact vs the generic per-row kernels
(unit tests asserted `to_bits` equality) and measured interleaved
same-window with `bench-batch` (tokens 64, max 33, 4 threads, medians
of 3 alternating rounds) against the wave-3 final binary. None beat
the current dispatch (per-row generic kernels below the W8 batch
threshold of 8), so no defaults changed:

- **Multi-row Q4 tiles in `matmul_rows`** (existing bench kernels
  `dot_q4k_4rows_q8_2t` / `dot_q4k_2rows_q8_4t`, plus a new
  2rows x 3t variant sharing activation loads across rows):
  seqs2 **27.00 -> 21.71 tok/s (-19.6%)**, seqs3 **32.04 -> 27.99
  (-12.6%)**, seqs4 **37.81 -> 31.80 (-15.9%)**; seqs8/16 neutral
  (path inactive). Interleaving 2-4 weight-row streams defeats the
  sequential-stream prefetch the per-row panel loop relies on, and
  the saved activation loads were mostly L1 hits already.
- **Bit-exact Q6 repack (`W6E`) at batch t=2..4**
  (`BRR_BATCH_Q6EXACT_MIN_T=2`, kernel generalized to partial
  4-token groups; bit-identical to the generic nt kernels at every
  t, unit-tested): seqs2 **-3.5%**, seqs3 **+0.5%**, seqs4 **+1.1%**
  vs generic on the same binary — noise at best. The 1.25 B/weight
  repack footprint (vs 0.82 packed) and per-token panel re-reads
  offset the saved unpack at tiny t.
- **Q4 scales/mins cache** (lazy per-row cache of decoded f32
  scales+mins, 0.25 B/weight; the 2t/3t/4t kernels load two vectors
  instead of re-decoding the shuffle-heavy packed header per row per
  call; bit-exact unit tests passed): seqs2 **27.01 -> 22.00
  (-18.6%)**, seqs3 **31.13 -> 29.95 (-3.8%)**, seqs4 **38.35 ->
  36.47 (-4.9%)** vs wave-3 final; same-binary scales-off was
  +22/+9/+8% faster. The extra streamed bytes outweigh the header
  shuffle savings — at t<=4 the step is sensitive to footprint.

Conclusion: the wave-3 split (per-row generic below 8, W8 at >=8)
is already the right small-batch dispatch on this machine; further
wins need kernels that cut *both* instruction count and streamed
bytes at t=2..4, not either alone.

## Wave 5 (2027-01-01): OpenAI + Ollama compatible APIs, multimodal serve, 128k systemd hosting

The same batched scheduler now fronts three API surfaces (connection
handlers only translate/validate; generation, prefix cache, chunked
prefill, and stop handling are shared):

- **Legacy brr**: `GET /health`, `POST /completion` (raw prompt,
  greedy-by-default sampler fields, unchanged wire format/output).
- **OpenAI-compatible**: `GET /v1/models`, `GET /v1/models/{id}`,
  `POST /v1/chat/completions`, `POST /v1/completions`. Model id is `LFM3-VL:2B` for the
  LFM3-VL-2B checkpoint (GGUF file stem otherwise); the request `model` field
  is accepted and ignored
  (the loaded model always serves). Chat rendering goes through the
  byte-exact Jinja port (`chat::render_chat`, thinking on by default; an
  Ollama `"think": false` disables it). Sampling fields map onto the serve
  `SamplerConfig` (temperature/top-k/top-p/min-p/repeat/presence/
  frequency penalties + seed; absent fields default to the model card
  temp 0.1/top-k 50, repeat penalty 1.1 Ollama-style / 1.0 OpenAI-style).
  Prompt-token counts come from the scheduler (`prompt_ntok` carried
  through admission), so `usage` blocks are exact.
- **Ollama-compatible**: `GET /api/tags|version|ps`, `POST
  /api/show|chat|generate`, with Ollama `options` (top-level or nested)
  and `done_reason`/`prompt_eval_count`/`eval_count` populated from the
  same counters. `GET /` answers `brr is running` for the usual
  reachability probe.
- **Stop strings** (`stop` in either API) are applied client-side in
  the connection handler (truncate at the earliest match, finish
  becomes `stop`) — generation itself still stops on model stop tokens.
- **Streaming is token-by-token**: requests with `stream: true` get a
  `ServeEvent::Token` event per sampled token (scheduler decodes the
  running output and emits the stable newly-decoded suffix, holding
  back a trailing U+FFFD from multi-byte characters split across
  tokens); the connection handler flushes each SSE/NDJSON chunk
  immediately. Headers are sent lazily on the first chunk so
  pre-generation errors (bad prompt, vision encode failure) still
  return a real HTTP error status. Stop strings are applied in the
  handler with suffix holdback (bytes that could still become a stop
  match are withheld until the next piece decides), so streamed text
  never emits a stop sequence. The scheduler also masks stop tokens
  until the first visible (non-whitespace) answer token after
  `</think>` is sampled, preventing empty-answer endings when the
  model emits a newline after the close tag and then EOS; reasoning
  is also force-closed past `BRR_REASONING_MAX_TOKENS` (default 1024,
  0 = unlimited) by substituting the close token for the sampled one. Token events are tagged reasoning vs
  answer by think state in the scheduler (the `</think>` close token's
  own piece is suppressed — it is not detokenizer-skipped), so OpenAI
  streams carry `reasoning_content` deltas separate from `content`,
  and Ollama streams carry `message.thinking` separate from
  `message.content`; non-streaming `Done` splits by the same boundary.
  Absent `max_tokens`/`num_predict` means unbounded (until EOS,
  clamped to remaining context at ingest) — the previous 128-token
  default truncated replies mid-thought once thinking was enabled.
- **Tool calling**: chat requests may carry `tools` (OpenAI or Ollama
  shape). Definitions are injected into the system prompt in the
  `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`
  format this checkpoint emits; generated tool blocks are parsed back
  into structured calls (`tool_calls` on both APIs, finish reason
  `tool_calls` on OpenAI), stripped from `content`, and history
  assistant `tool_calls` round-trip into the same text form. In
  streaming mode the answer phase is buffered when tools are present
  so tool-call text never leaks into the content channel (reasoning
  still streams live); non-tool streams are unaffected. `/api/show`
  advertises `capabilities` incl. `tools`/`thinking`/`vision`
  (vision only with `--mmproj`) and `lfm3-vl.context_length` from
  `--ctx`.
- **Multimodal**: with `--mmproj`, chat endpoints accept images —
  OpenAI `image_url` parts carrying base64 `data:` URLs (remote URLs
  are rejected, never fetched) and Ollama per-message `images` base64
  arrays. The handler decodes (native PNG/BMP/PPM only — no JPEG in
  the API path), preprocesses (`image::preprocess_image`), and the
  scheduler expands each `<|image|>` span to its grid token count and
  substitutes vision features at ingest (`build_embeddings`, the same
  path as `run --image`), so prefix snapshots work unchanged. Without
  `--mmproj`, image requests fail fast with a 400 in the caller's API
  error shape. Encoding happens on the scheduler thread at ingest
  (a ~2 s encode for 512² stalls admissions, same trade as prefill).
- **JSON** is a small hand-rolled recursive-descent parser in
  `main.rs` (the crate stays dependency-free); output escaping reuses
  the existing `jesc`.
- **Hosting**: `--host`/`--port` flags (default `127.0.0.1:8080`); the
  deployed user unit runs `--host 0.0.0.0 --port 11444 --ctx 128000
  --seqs 4` with the mmproj loaded. 128k context is demand-paged:
  full-layer KV slabs are allocated uninitialized/zero-page backed and
  only touched rows become resident (~24 KB/token/sequence for full
  layers), so idle RSS stays ~1.8 GB and grows with context actually
  used (4.7 GB after the verification suite incl. a 2200-token prompt
  and image requests). `--seqs 4` bounds worst-case simultaneous
  128k-context memory on the 14 GB dev machine; raise it only with
  RAM headroom. Linger is enabled so the user service survives logout.

Verified 2027-01-01 against the systemd-hosted instance: 20/20 checks
pass (health/root, OpenAI list/get/404/chat/chat-stream/completions,
Ollama tags/version/ps/show/chat/chat-stream/generate, legacy
`/completion`, OpenAI + Ollama image chat answering `4` on
`shapes.png`, a 2200-token prompt accepted under `--ctx 128000`, CORS
preflight). `cargo test --release --lib`: 180 passed.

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
