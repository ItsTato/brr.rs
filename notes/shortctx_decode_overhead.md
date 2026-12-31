# Wave-4 short-ctx decode overhead (ctx 27–512): profiled, fusions not shipped

Scope: `decode_one` per-token overhead in `src/model.rs` at short context
(pool barriers, norm/argmax/residual sections, small-op scheduling).
All measurements 4 threads, same-window interleaved where comparative.

## Decode-only profile (baseline 694a4ea, `probe`, 32 decode steps each)

Per-token ~60 ms at both ctx32 and ctx512 (DRAM-bound weight streaming;
~1.09 GB/token). Section sums over 32 decode steps (ms):

| section | ctx32 | ctx512 | notes |
|---|---:|---:|---|
| conv_in / conv_out | 172.1 / 59.2 | 171.3 / 58.9 | matvec barriers |
| qkv_gate | 75.9 | 75.5 | matmul_many (1 barrier) |
| attn (pass1+pass2) | 7.3 | 39.7 | pass2 dominates at 512 (KV stream) |
| o_proj | 48.8 | 50.0 | matvec barrier |
| ffn_gate_up | 773.6 | 772.9 | incl. serial XQuant of h2 |
| ffn_down | 481.0 | 479.0 | incl. serial XQuant of silu row (7680) |
| lm_head | 264.7 | 263.5 | matvec barrier |
| 4× RMSNorms (attn/post_attn/ffn/post_ffn) | 12.5 total | 12.4 total | serial scalar ss chains at t=1 |
| conv_loop (shortconv) | 4.3 | 4.3 | serial at t=1 |
| silu | 4.9 | 5.0 | serial AVX2 (`silu_mul_par` <16K threshold) |
| pass1 (Q/K norm+RoPE+append) | 2.2 | 2.0 | serial at t=1, helpers idle |
| pass2 | 5.0 | 37.6 | |

Addressable serial overhead is small: silu 0.15 ms/token (0.25%),
pass1 0.07 ms/token (0.12%), norms 0.39 ms/token (0.65%, but the
single-row ss chain cannot be parallelized bit-exactly — any
split/chunked reduction regroups the summation, which stays opt-in
only), shortconv 0.14 ms/token. Pool barriers themselves (~105/token:
matmul_many already shares one barrier across its matrices at t=1)
cost well under the matvec work they dispatch. Ceiling for all
bit-exact fusions below: ≲0.5% at ctx32, less at ctx512.

## Fusions tried (bit-exact, guarded; reverted after measurement)

1. **FFN t=1**: `Mat::matmul_gate_up_silu_down_t1` — gate/up matvecs with
   SwiGLU epilogue in each worker's row chunk + chunk-wise group-16
   quantization of the activated row into ffn_down's buffers in the same
   pool region, then down matvec with prebuilt XQuant
   (`matvec_with_xq`, `XQuant::new_empty_pooled`). Q6_K-down layers only;
   fallback returns false untouched. Removed the serial silu pass and
   serial down-quantize pass between barriers.
2. **Attention t=1**: pass1 (Q/K RMSNorm+RoPE, KV append) executed inside
   the pass2 pool region per KV-group task (valid when
   `tasks_per_kv == 1`), instead of serially on the caller between the
   QKV and pass2 barriers. Identical per-element math; pass1 profile
   index dropped 2.2 ms → 0.04 ms (time moved into pass2).

Correctness during the trial: new unit test
`gate_up_silu_down_t1_matches_unfused` (bit-exact vs
matmul_many+silu_mul+matvec, 1 and 4 threads, guard fallback) passed;
full `cargo test --release --lib`: 158 passed, 4 ignored; parity vs
`/tmp/opencode/brr_final6`: all 27 cases OK
(`parity_check.py --mode parity`, sky/planets/math/primes/code/zh/count/
france/long × greedy/greedy_pen/sample).

## Interleaved A/B (6 rounds, alternating order, medians, 4 threads)

`bench --tokens {32,512} --max-tokens 96 --warmup 1 --runs 1`:

| ctx | base decode | cand decode | delta | prefill control (identical path) |
|---|---:|---:|---:|---:|
| 32 | 16.727 tok/s | 16.877 tok/s | +0.90% | +0.48% |
| 512 | 16.549 tok/s | 16.601 tok/s | +0.31% | +0.45% |

The prefill control uses code paths the fusions do not touch (t>1) yet
shows the same +0.45% — that is the measurement floor here. Cand won
4/6 rounds at ctx32 and 3/6 at ctx512. The deltas are consistent with
the profile-bounded ceiling (≲0.5%) plus noise; they are **not a
measurable win** at either context.

## Conclusion

Not shipped (reverted). At short ctx the remaining serial sections are
either sub-0.25% each (silu, pass1, shortconv) or fundamentally serial
under bit-exactness (single-row RMSNorm ss latency chains,
~0.39 ms/token across 96 norms). Dense decode at ctx32–512 is
DRAM-bound at ~16.5–16.9 tok/s; overhead work cannot move it beyond
noise without regrouping summation (opt-in only) or cutting bytes
token (quantization/speculation, other waves).
