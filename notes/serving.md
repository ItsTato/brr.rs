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
  per-sequence RoPE/KV append in pass 1, attention parallel over
  (sequence x head) tasks in pass 2, LM head over `[B, vocab]`.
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
