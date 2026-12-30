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
