# Ollama / LFM3‑VL‑2B performance baseline, roofline, and levers on Laptop Che

Scope: establish a reproducible Ollama baseline for `lfm3-vl:2b` (Q4_K_M 1.1 GB + mmproj 379 MB) on Laptop Che, explain where the time goes, and quantify what a custom Rust engine can realistically gain (especially the "~3x with Rust" claim).
All experiments were run on Che (`ssh 192.168.31.162`) between 11:06 and 11:32 UTC on 2026‑12‑29. **Che was heavily oversubscribed by teammates for almost the entire window** (concurrent Ollama `capture.py` validation job doing back‑to‑back `/api/chat` requests, `vision_test bench_*`, `brr run`, cargo/rustc builds, and teammate‑launched `llama-server` spec probes). Every number below says whether it is clean or contended, and records load/frequency or contention evidence. No Ollama service was killed or reconfigured; the only background things I started were stopped and my 0.5 GB of downloads were deleted when wrapping up.

---

## 1. TL;DR

* **Assets (verified)**: 4 physical cores / 8 threads (Comet Lake i5‑10310U, AVX2+FMA, **no AVX‑512, no VNNI**), 14 GB RAM, ~17–19 GB/s sustained DRAM read bandwidth, CPU governor `powersave` (intel_pstate): short bursts reach 3.4–4.0 GHz, sustained 4‑thread load sits at **2.2–2.8 GHz**.
* **Model**: 1.73 B params, 1,099,627,808 B GGUF (weights 1,040.82 MiB = **1091.38 MB**, 5.05 bpw): Q4_K 682.5 MiB + Q6_K 356.8 MiB + F32 1.48 MiB. 24 layers = **13 short‑conv (gated depthwise conv, cache 7) + 6 full‑attention + 5 sliding‑window(256) attention**; hidden 2048, FFN 7680, 16 Q heads / 4 KV heads, head_dim 128, vocab 128k, tied embeddings. Linear FLOPs **3.46 GFLOPs/token** (3.51 incl. attention at 827 ctx).
* **Ollama baseline numbers** (default runner = 4 threads, 128k ctx, flash‑attn on, f16 KV, no mmap):
  * decode: **~15.8 t/s** (given baseline, consistent with ours), **17.4–18.0 t/s** short 8‑token bursts at 3.4–4.0 GHz with 19/23 prompt tokens cached, **11.9–12.6 t/s** sustained 160‑token decode at 2.7–2.8 GHz while teammates used ~4 other CPUs; under extreme load 7.4–14.2 t/s.
  * prefill (~827‑token prompt, uncached, 4 threads): **65.9 t/s** (12.55 s) under ~4‑CPU contention; clean typical 80–100 t/s (per brief; we could not get a quiet window to re‑measure clean).
  * TTFT (client, no queue): short prompt **~0.08 s**; 827‑token prompt = prefill time (~8–12.5 s). Thinking on/off does not change per‑token speed; it changes how many tokens are generated (112 vs 12 in our count test) because Ollama defaults `think=true` for this model.
  * sampling overhead (temp 0.1/top_k 50/repeat 1.1 vs greedy) is unmeasurable (<1 ms/token); greedy temp 0 is used in llama.cpp's chain as canonical greedy.
* **Why Ollama is what it is**: default runner is `llama-server … -c 128000 -np 1 --load-mode none --flash-attn auto -b 2048 -ub 2048` (no `-t` → llama.cpp default **4 threads**; `--load-mode none` = mmap disabled, weights loaded into anon RAM). All Q4_K tensors (682.51 MiB) are repacked to `q4_K_8x8_q8_K`; **Q6_K tensors (356.84 MiB, including the 205 MiB tied output head = 19.7 % of bytes/token) are NOT repacked on x86** in this build. KV cache is f16: 1500 MiB (6 full layers @ 128k) + 22.5 MiB SWA + 0.61 MiB conv state; compute buffer 769 MiB → RSS ≈ 3.1 GB.
* **Roofline**: at 17–19 GB/s streaming read, a 1091 MB model + 12.8 MB KV traffic at 827 ctx has a **hard ceiling of 15.6–17.4 t/s decode**. Ollama's steady-state 15.8 t/s effective bytes = 17.4 GB/s ≈ **already at the memory‑bandwidth roofline**. 4‑thread decode is bandwidth‑bound; 8 threads (SMT) give no extra bandwidth.
* **3x claim**: not achievable for decode at Q4_K_M quality by kernel work alone (max realistic gain ≈ 1.05–1.15x, +6 % from quantizing the tied head). 3x decode (~47 t/s) requires cutting bytes/token to ≈0.40 GB: either **IQ2/IQ1‑class quant** (severe quality risk; measured ceiling: Q2_K 30–33 t/s, IQ2_XXS 38–41 t/s, IQ1_S 50–54 t/s) or **speculative decoding with high acceptance** (DSpark/DFlash2 exist; our DSpark acceptance on one prompt was only mean len 2.33, 8/40 accepted, and docs warn quantized target on CPU gets little/no speedup). **Prefill** has the most real headroom (1.3–1.8x plausible via int8 GEMM + tiling + SMT/8 threads; 3x is unlikely without very high IPC int8 kernels). End‑to‑end chat with an 827‑token prompt and 128‑token answer can plausibly improve **1.3–1.8x**, not 3x.

---

## 2. Machine state and interference during measurements

* `uptime` load average oscillated **5 → 21 → 7**; `/proc/pressure/cpu` `some avg60` 19–32 %.
* Other CPU users observed via `ps` during runs (all on Che, mostly teammates):
  * `python3 -u scripts/capture.py --base-url http://127.0.0.1:11434 --model lfm3-vl:2b` — continuous `/api/chat` oracle capture, ~2–23 files/requests, **1112 s+**, keeping the single Ollama slot busy almost the whole window (queue waits for our requests 2.5–22 s).
  * `./target/release/brr run --model /home/tato/brr-models/LFM3-VL-2B-Q4_K_M.gguf …`, `./target/release/probe …`, `./vision_test bench_512|bench_parts|golden`, cargo/rustc builds (1–4 CPUs each).
  * Teammate‑launched `llama-server … -md …/DSpark… --spec-type draft-dspark` on ports 18080/18081 (not mine; left running).
* Contention metric used in scripts: `/proc/stat` total busy jiffies **minus** Ollama `llama-server` process jiffies, sampled every 0.2–0.35 s → "other CPUs busy". Clean = other ≤ 0.6–0.75 CPUs during the relevant window. **No long Ollama‑API run ever got a fully clean window**: all `/api/chat` rows in my final data are flagged `other_cpu(s)` 3.9–4.5 (or `other_prefill/other_decode` 4.0–4.5) except a few short bursts with `other=0.43`.
* CPU frequency (`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`, governor `powersave`, `no_turbo=0`): idle ~0.8–1.2 GHz; short requests 3.4–4.0 GHz; sustained 4C load 2.2–2.8 GHz. SMT sibling pairs: (0,4), (1,5), (2,6), (3,7).
* End state: **my processes stopped** (`bench2/3.py`, `llama_direct.py`, port 38081 servers all gone; remaining llama-servers are Ollama 741690 and teammate ports 18080/18081). My downloads (`/home/tato/perf/draft/{DSpark,DFlash2}` 406 MB, `/home/tato/perf/llama_prebuilt` 24 MB tar + ~60 MB extracted) deleted; `/tmp` scripts deleted. Raw data archived locally in `/tmp/opencode/perf/che_data/`.

---

## 3. Model byte budget and computed ceilings (static analysis of the GGUF)

Local GGUF (`models/lfm3-vl-2b/LFM3-VL-2B-Q4_K_M.gguf`, sha256 `56dac2e1…21eb`, identical to Che's Ollama blob) parsed with a standalone GGUF reader:

| Role | Bytes | MB | % bytes/token | Quant |
|---|---:|---:|---:|---|
| `token_embd.weight` (tied = output head, read every token) | 205.08 MiB | 215.04 | **19.7 %** | Q6_K |
| `ffn_down` (24 layers) | 248.91 MiB | 261.00 | 23.9 % | 12×Q6_K + 12×Q4_K |
| `ffn_gate` (24 layers) | 202.50 MiB | 212.34 | 19.5 % | Q4_K |
| `ffn_up` (24 layers) | 202.50 MiB | 212.34 | 19.5 % | Q4_K |
| `shortconv` in/out proj (13 layers) | 117.72 MiB | 123.43 | 11.3 % | Q4_K |
| attention q/k/v/o/gate (11 layers) | 63.55 MiB | 66.64 | 6.1 % | mostly Q4_K, 5×v Q6_K |
| norms, conv kernels, rope (F32/small) | 1.48 MiB | 1.55 | 0.1 % | F32 |
| **Total tensors** | **1040.82 MiB** | **1091.38** | 100 % | 5.05 bpw |

* File size 1,099,627,808 B (header/tokenizer ~8.2 MB). Block weights = 876.33 MB; head = 215.04 MB.
* **KV traffic per generated token** (f16, 6 full layers, K+V, 4 KV heads × 128): **12,288 B × context length** + 2.62 MB for the 5 SWA layers (window 256). At ctx 827: +12.8 MB (**+1.2 %**); at 4k: +5 %; 8k: **+9.5 %**; 32k: **+37 %**; 128k: **+144 %** (Ollama's 1500 MiB f16 KV is actually read at long ctx!). Quantized KV (q8_0) halves these numbers; SWA ring buffer keeps 5/11 attention layers O(1).
* **FLOPs/token**: head 0.524 + FFN 2.265 + shortconv 0.436 + attn projections 0.231 = **3.457 GFLOPs**; +0.051 GFLOPs attention at ctx 827 → **3.51 GFLOPs/token**.
* **FLOPs for an 827‑token prefill**: 827 × 3.46 + quadratic attention ≈ **2.9 TFLOPs**. 4 cores at 2.8 GHz fp32 peak (32 FLOPs/cycle/core) = 358 GFLOPS → **ideal 102 t/s**; at 3.2 GHz 117 t/s. Observed Ollama prefill 65.9 t/s under contention = 232 GFLOPS ≈ 65 % of fp32 peak.
* **Decode ceiling = B / (1.091 GB + KV)**:

| Quant (all weights, 1.73 B params) | bpw | MB | ceiling @17.5 GB/s | @19 GB/s | vs 15.8 t/s |
|---|---:|---:|---:|---:|---:|
| Q4_K_M actual (1.091 GB) | 5.05 | 1092 | 15.8 t/s | 17.2 t/s | 1.00x |
| Q4_0 QAD official (1.050 GB) | 4.82 | 1042 | 16.6 | 18.0 | 1.05x |
| Q4_K_S | 4.58 | 990 | 17.5 | 19.0 | 1.10x |
| IQ4_XS | 4.25 | 918 | 18.8 | 20.4 | 1.19x |
| Q3_K_M | 3.91 | 845 | 20.4 | 22.2 | 1.29x |
| IQ3_XXS | 3.06 | 662 | 25.9 | 28.2 | 1.64x |
| Q2_K | 2.62 | 567 | 30.2 | 32.8 | 1.91x |
| IQ2_XXS | 2.06 | 446 | 38.2 | 41.4 | 2.42x |
| IQ1_S | 1.56 | 338 | 49.9 | 54.2 | **3.16x** |

(These are theoretical ceilings at full bandwidth, not measured model speeds; official LiquidAI repo only ships Q4_K_M / QAD‑Q4_0 / Q5_K_M / Q6_K / Q8_0 / F16 / BF16 / NVFP4 — no sub‑4‑bit GGUFs; a lower‑bit test would need requantization and quality evaluation.)

---

## 4. What Ollama actually runs (from `journalctl -u ollama` and `/proc`)

Default runner cmdline (observed 11:11:43, 4 threads):

```
/usr/local/lib/ollama/llama-server --model /usr/share/ollama/.ollama/models/blobs/sha256-56dac2e1… \
  --port <ephemeral> --host 127.0.0.1 --no-webui --offline -c 128000 -np 1 --log-verbosity 4 \
  --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml \
  --mmproj …/sha256-8e75a88a… (mmproj-LFM3-VL-2B-BF16) \
  --load-mode none --flash-attn auto -b 2048 -ub 2048
```
(no `-t` unless the request passes `options.num_thread`; `-t 2` was sticky from a prior tester at 11:06 until a default request reloaded it.)

* `load_backend: loaded CPU backend from /usr/local/lib/ollama/libggml-cpu-haswell.so`; `system_info: n_threads = 4 (n_threads_batch = 4) / 8 | AVX2=1 F16C=1 FMA=1 BMI2=1 LLAMAFILE=1 REPACK=1`. Thread probe during decode: exactly 4 threads at 100 % CPU (main + 3 workers), no affinity (all 0–7).
* `disabling mmap for llama-server load by default` → `--load-mode none`, `load_tensors: load_mode = none`: `CPU model buffer size = 358.32 MiB` (Q6_K 356.84 + F32 1.48) + `CPU_REPACK model buffer size = 682.51 MiB` (= exactly the Q4_K tensors; repacked to `q4_K_8x8_q8_K` because AVX2 + rows%8==0). **Q6_K is not repacked on x86** in this build (repack traits only enable Q6_K_8x8 for ARM NEON), so the 205 MiB output head and all Q6_K `ffn_down`/`attn_v` use the generic `ggml_vec_dot_q6_K_q8_K` path.
* Context: `n_seq_max=1, n_batch=2048, n_ubatch=2048, flash_attn=auto`; `llama_kv_cache: 1500.00 MiB (128000 cells, 6 layers) K(f16) 750 MiB + V(f16) 750 MiB`; `SWA KV cache 22.50 MiB (2304 cells, 5 layers)`; `llama_memory_recurrent 0.61 MiB`; `CPU compute buffer size = 769.10 MiB`; graph 1038 nodes; warmup reports flash attention enabled. Memory breakdown at load: Host 2650 MiB + CPU_REPACK 682 MiB; RSS ~3.1 GB.
* Sampling chain logged by Ollama: greedy (`temperature=0`) → `… top-k → … top-p → min-p → xtc → temp-ext → greedy`; recommended defaults: `repeat_last_n=128000, repeat_penalty=1.1, top_k=50, top_p=1.0, min_p=0.0, temp=0.1`.
* Prompt cache: server runs with prompt cache enabled (limit 8192 MiB) + context checkpoints. Repeated identical prefixes are reused: `prompt_eval_cached_count=823/827`, `prompt_eval_count=827`, and `prompt_eval_duration` only covers the **4 new tokens** (132–166 ms). Naive `prompt_eval_count/duration` then reports a bogus 5,000–6,200 tok/s. **Always compute prefill rate as `(prompt_eval_count − prompt_eval_cached_count)/prompt_eval_duration` and put a unique nonce in the prompt when benchmarking full prefill.**
* Runner reloads on runner‑option changes (`num_thread`, `num_ctx`, …): `reloading model reason="runner options changed"`; reload took 0.7–14 s under load (2.5 s idle start). Because `OLLAMA_KEEP_ALIVE=-1`, the last request's runner options persist for the next client until someone sends different options. Avoid changing `num_thread` in Ollama while other clients are active — every alternation reloads the 1.1 GB model.
* Modelfile params (`ollama show`): top_p 1, repeat_last_n −1→128000, repeat_penalty 1.1, temperature 0.1, top_k 50; capabilities completion, vision, tools, thinking (default true).

---

## 5. Memory bandwidth measurements (`bwbench.c`, 1 GiB anonymous buffer, MADV_HUGEPAGE, AVX2 128 B/iter read+accumulate, 7 reps × 2 runs, load average 5–8 during run)

Run at 11:17:40–11:17:57 UTC (still contended; *max* column is the best rep, closest to quiet capability):

| Threads | pin mode | median GB/s (10⁹ B/s) | best rep GB/s |
|---:|---|---:|---:|
| 1 | free | 13.04 | 13.84 |
| 2 | free | 15.15 | 16.75 |
| 4 | free | 17.07 | 17.24 |
| 6 | free | 17.16 | **18.77** |
| 8 | free | 16.44 | 18.10 |
| 1 | physical 0-3 | 11.99 | 14.14 |
| 2 | physical 0-3 | 15.17 | 15.47 |
| 4 | physical 0-3 | 16.25 | 17.14 |
| 8 | physical 0-3 | 15.41 | 16.37 |
| 2 | SMT pairs (0,4) | 5.26 | 9.64 |
| 4 | SMT pairs (0,4,1,5) | 11.28 | 12.64 |
| 8 | SMT pairs | 7.42 | 8.78 |

Conclusions:
* Sustained DRAM read bandwidth: ~13–14 GB/s with 1 thread, ~15–17 with 2, **~17–19 GB/s with 4 physical cores**, **no gain from SMT (6/8 threads)**; pinning to physical cores 0–3 ≈ free scheduling; pinning SMT siblings is catastrophic. First run (more contended) gave 4 threads 16.8–17.0, 8 threads 17.1.
* This matches Che's ~19 GB/s note (our 1 GiB streaming kernel best 18.8–19 GB/s with 6 threads; shared-machine median 17.1). Use **17–19 GB/s** as the practical bandwidth envelope.
* `cache` / pointer-chase latency kernels and the prebuilt `llama-bench` runs were prepared (prebuilt `llama-b13368-bin-ubuntu-x64` [v1.2.0-dev, build 13368, commit 7b923e60a] was downloaded to `/home/tato/perf/llama_prebuilt`, verified to load `libggml-cpu-haswell.so`) but **could not be run cleanly before wrap-up and were deleted**.

---

## 6. Ollama `/api/chat` baseline data actually collected

All via streaming `/api/chat` with `stream:true`, unique nonce prompt (except where noted), `num_predict` 128–160, measuring client TTFT/wall and server `prompt_eval_*`/`eval_*` from the final SSE chunk. Raw JSONL archived locally in `/tmp/opencode/perf/che_data/` (`ollama_baseline.jsonl` = v1 run, `r_smoke.jsonl`, `ollama_v2.jsonl`, `ollama_default*.jsonl`).

### 6.1 Best/edge numbers (short burst, 11:12–11:13 UTC; teammates using ~4 other CPUs, 3.4–4.0 GHz bursts, 827‑token prefill uncached)

| Config (all `num_thread` default = 4) | prompt tok (cached) | eval tok | prefill tok/s | decode tok/s | client TTFT | freq mean/max | notes |
|---|---:|---:|---:|---:|---:|---|---|
| short_off (rec) ×3 | 23 (19) | 8 | 304 / 310 / 314 *(4 new tok)* | **17.93 / 17.97 / 17.37** | 78 / 76 / 75 ms | 2.5–2.7 / 3.4–4.0 GHz | 4 uncached tokens only; 8‑token decode noisy, burst clock |
| short_on (think) ×3 | 22 (19) | 112 | 236 / 161 / 192 *(3 new)* | 14.47 / 14.05 / 14.56 | 96 / 143 / 118 ms | 2.4–2.9 / 3.3–4.0 GHz | think=true produced 112 tokens then stop |
| long_off rep0 | 827 (0) | 160 | **65.89** (12,551 ms) | **11.90** (13,446 ms) | 12.77 s | 2225 / 2903 | full uncached prefill, `other=3.97` CPUs |
| long_on rep0 | 826 (823) | 160 | *(cached)* | 12.52 (12,777 ms) | 1.89 s (q) | 2700 / 2804 | 823/826 cached; 3 new |
| greedy_short_off ×3 | 23 (19/0) | 8 | 24/140/151 | 10.63 / 12.49 / 13.26 | 1.70 / 0.75 / 0.16 s | 2.5–2.6 / 2.6–2.7 GHz | greedy stopped at 8 tokens (“Paris.”‑style short answer) |
| greedy_long_off rep0–1 | 827 (823) | 116 | *(cached)* | 11.32 / 10.01 | — | 2.5 / 2.8 GHz | greedy stopped at 116 tokens |

### 6.2 First bench run (11:12–11:14, long prompt repeated identically → prompt cache bug exposed)

| mode | rep | prompt_eval_count (cached) | prompt_eval ms | reported prefill tok/s (raw) | eval tok | decode tok/s | other CPUs | freq mean/max |
|---|---:|---|---:|---:|---:|---:|---:|---|
| long_off | 0 | 827 (0) | 12551 | 65.9 | 160 | 11.90 | 3.97 | 2225/2903 |
| long_off | 1 | 827 (823) | 166 | 4970 (bogus) | 160 | 12.04 | 3.94 | 2641/2800 |
| long_off | 2 | 827 (823) | 133 | 6240 (bogus) | 160 | 12.57 | 3.95 | 2702/2802 |
| long_on | 0 | 826 (823) | 130 | 6333 (bogus) | 160 | 12.52 | 3.91 | 2700/2804 |
| long_on | 1 | 826 (823) | 133 | 6203 (bogus) | 160 | 12.40 | 3.93 | 2701/2804 |
| long_on | 2 | 826 (823) | 142 | 5801 (bogus) | 160 | 12.13 | 3.93 | 2659/2800 |

Decode is identical with think on/off (12.0–12.6 t/s). This is the cleanest demonstration that sustained decode drops from ~17–18 to ~12 t/s at 2.7–2.8 GHz all‑core clock under 4‑CPU external load (11.9 t/s × 1.091 GB ≈ 13.0 GB/s effective — well below the 17–19 GB/s bandwidth ceiling because 4 cores are shared with ~4 other busy logical CPUs).

### 6.3 Final default‑thread run (11:26–11:31) — `other_cpus` 4.1–4.5 throughout (teammates running `capture.py`, `vision_test bench_512/parts`, `brr run`, rustc)

| Run / row | mode | rep/attempt | prompt tok (cached) | eval tok | prefill tok/s | decode tok/s | client TTFT | queue wait | freq mean/max | `other` CPUs (during decode) | dirty reasons |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| run1 att0 | short_off | 0/0 | 35 (0) | 128 | 25.39 | 9.66 | 3.86 s | 2.48 s | 2275/2500 | 4.15 | other_cpu |
| run1 att1 | short_off | 0/1 | 34 (0) | 12 | 34.59 | 11.05 | 16.19 s | 15.2 s | 2317/2704 | 4.09 | other_cpu, short_eval |
| run2 att0 | short_off | 0/0 | 35 (0) | 128 | 33.10 | 14.01 | 23.35 s | 22.3 s | 2298/2705 | 4.07 | other_cpu |
| run3 att0 | short_off | 0/0 | 35 (0) | 128 | 26.82 | 7.66 | 9.79 s | 8.48 s | 2431/2600 | 4.46 | other_decode, other_prefill |
| run3 att1 | short_off | 0/1 | 35 (0) | 12 | 33.85 | 14.22 | 17.84 s | 16.8 s | 2293/2702 | 3.97 | short_eval, other_* |

(Ollama runner CPU share was 3.85–4.0 cores during our requests; the remaining ~4 CPUs were teammates' processes, total ~7.9/8 busy.) **No clean Ollama long‑prompt run could be obtained**; the final adaptive bench was stopped at the lead's request with only 2 attempts recorded.

### 6.4 `num_thread` variations via `/api/chat` (incomplete, contended)

| `num_thread` | Evidence | Result |
|---|---|---|
| default (unset → `-t` absent → 4) | runs above | 11.9–17.9 t/s depending on clock/contention; prefill 65.9 t/s (827 tok, contended) |
| 2 | smoke rep at 11:11 (load ~5, `other` not instrumented) | runner cmdline `-t 2` (load_ms 8.8–14.1 s reload); `short_off` 23 prompt tokens uncached prefill **33.9 tok/s**, decode **7.11 t/s** (8 tok; warmup 12.67 t/s); earlier persistent runner at session start was `-t 2` from another tester |
| 4 (explicit) | smoke rep at 11:11 | runner `-t 4` (reload 3.3 s); prefill 247 tok/s (4 uncached), decode 14.73–17.79 t/s (8 tok) |
| 8 | smoke at 11:11–11:13 | runner `-t 8` (reload 6–7.3 s); **cleanest row**: `other=0.43`, short prompt 23 (19 cached), decode **12.11 t/s** (8 tok, 2.3–3.0 GHz), prefill 74.7 tok/s uncached (23 tok) in another row; slower than 4 threads on both smoke rows — consistent with bwbench showing SMT gives no memory‑bandwidth gain and adds sync overhead |

The `num_thread=2/4/8` full matrix was not completed cleanly; the incomplete evidence + bandwidth data + direct llama.cpp defaults all point to 4 physical cores being optimal for decode and 8 threads not helping.

---

## 7. Direct llama-server, DSpark/DFlash2, prebuilt llama.cpp

Bundled llama-server version: `1.1.0-dev (build 1, commit 59b716523)`; supports `-md`, `--spec-type draft-dspark|draft-dflash2|draft-simple|…`, `--spec-draft-n-max`, `-fa`, `-lm/--load-mode`, `--repack` etc.

### 7.1 Draft models downloaded (to `/home/tato/perf/draft/`, deleted after)

| Drafter | File size | Tensor bytes | Metadata |
|---|---:|---:|---|
| `LFM3-VL-2B-DSpark-Q4_K_M.gguf` | 199,691,072 B (200 MB) | 191.46 MB (Q4_K 168.98 + Q6_K 22.36 + F32 0.10 + BF16) | arch `dflash`, 5 layers, hidden 2048, FFN 6144, GQA 16/4, block_size **9**, `has_confidence_head=true`, `target_layers=[3,7,11,19,23]`, `sample_from_anchor=true`, no token_embd (shares target head) |
| `LFM3-VL-2B-DFlash2-Q4_K_M.gguf` | 206,208,800 B (206 MB) | 197.97 MB (Q4_K 175.18 + Q6_K 22.36 + F32 0.43) | arch `dflash`, 5 layers, block_size **16**, selector rank 256 / top_k 16, conv kernel 2, `target_layers=[3,7,11,19,23]`, no token_embd |

### 7.2 Direct-server probe results (my isolated server on port 38081, `-c 4096 -np 1 -t 4 -b 2048 -ub 2048 -fa on --load-mode none`, greedy/temp 0, `ignore_eos=true`, while machine load was 17–21!)

* **DSpark** (`-md …DSpark-Q4_K_M.gguf --spec-type draft-dspark --spec-draft-n-max 9`):
  * Server loads and registers: `common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dspark'`, `- n_max=9, n_min=0, p_min=0.00`, `- block_size=9, mask_token_id=124893, n_extract=5`, `common_speculative_impl_draft_dspark: - sample_from_anchor=true, has_markov_context=false`.
  * Warmup request (prompt 17 tokens, 16 predicted): prompt_ms 13,087, predicted_ms 53,079 (≈0.30 t/s — meaningless for throughput due to load 17–21 and ~5+ competing CPUs; **do not use as speed**).
  * **Draft acceptance = 0.20000 (8 accepted / 40 generated), mean accepted length 2.33** (block 9) on the `"Count from 1 to 60…"` greedy prompt. Very low acceptance; at ≤2.3 tokens per verify pass the target must do a ~3.3‑token batch forward per 2.3 tokens → compute cost ~1.4× the FLOPs of plain decode with no memory saving (verify still reads all 1.09 GB weights), so **no speedup / likely slower on this CPU**. (Docs: "quantized target may give little or no speedup on CPU".)
* **DFlash2** (`-md …DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15`):
  * Server loads (9.2 s under load), registers `adding speculative implementation 'draft-dflash2'`, `n_max=15, n_min=0, p_min=0.00`, `block_size=16, mask_token_id=124893, n_extract=5`, `DFlash target features via device buffer`.
  * First warmup request did **not finish within the 110 s timeout** under load 17–21 (script killed; server cleaned up). **No throughput or acceptance number obtained** — only verified that the drafter loads and registers in the bundled llama-server. (The docs' own llama.cpp numbers for DFlash2 are 3.18–3.24 accepted tokens per draft on Q4_K_M with a QAD-Q4_0 target using a 16-block chain; note llama.cpp verifies a single chain, not Liquid's full tree, and requires `-fa on`.)
* Direct-server/llama-bench sweeps (prebuilt `b13368` v1.2.0-dev with `llama-bench` and `llama-server`, flags `-lm none|mmap`, `-t 4,8`, `-ub 512,1024,2048`, `--repack 0,1`, `-ctk/-ctv q8_0`, `-fa off`) were prepared but **not executed** because the machine never became quiet before wrap‑up; prebuilt binary was deleted.
* No newer official llama.cpp binary was benchmarked: Ollama's bundled llama.cpp is already recent (`REPACK`/`LLAMAFILE`/DSpark/DFlash2/prompt-cache-ram), the local `reference/llama.cpp` checkout is master `b13797` (52df7c2, Dec 29 2026), and GitHub's v1.2.0 release only ships a `nightly-tag.txt` (nightly build `b13368` 24.5 MB tar is downloadable and ran `--version`, but was not benchmarked). The only x86‑relevant post‑bundled CPU change visible in the changelog is prefetching for tg (`#34580`); AVX‑VNNI Q4_K GEMM (`#33343`) does not apply to Comet Lake (no VNNI).

---

## 8. Why Ollama decode is what it is — and realistic levers

### 8.1 Is decode already bandwidth‑bound? Yes, at steady state on 4 cores.

* Per token bytes ≈ **1.091 GB weights + 0.013 GB KV (ctx 827)** = 1.104 GB. At 15.8 t/s → **17.4 GB/s effective**, i.e. **92–100 % of our measured 17–19 GB/s streaming ceiling**. Short 8‑token bursts hit 17.4–18.0 t/s (19.0–19.9 GB/s effective) because the clock boosts to 3.4–4.0 GHz and estimation over 8 tokens includes first‑token/quant effects — not sustainable.
* Ollama already: uses 4 threads (right choice), haswell AVX2 backend with `REPACK` (Q4_K 8x8 interleaved, Q8_K activation quant), llamafile sgemm for batched prefill, flash attention, fused graphs (1038 nodes; graphs reused 1966+ times), only computes logits for the last token during prefill (`inp_out_ids`), keeps model resident, 3.1 GB RSS.
* What Ollama does *not* do well / leaves on the table:
  1. **Q6_K not repacked on x86**: 356.84 MiB (32.7 % of weights) including the 205 MiB output head runs through generic dot kernels. Repacking Q6_K or quantizing the head to Q4_K/Q5_K (saves ~68–90 MB = +6–9 % decode) is a concrete custom-engine win.
  2. **128k f16 KV cache always allocated** (1500 MiB full + 22.5 MiB SWA) and **read in full at long context** (+9.5 % bytes at 8k, +37 % at 32k, +144 % at 128k). Custom engine can keep f16/q8_0 KV only for 6 full layers, ring‑buffer SWA(256) for 5 layers, tiny conv state for 13 layers, and default to 4–8k ctx.
  3. **769 MiB compute buffer / ub=2048** – wasteful RAM, prefill cache behavior untested vs 512; reload 2.5–14 s and 3 GB RSS footprint.
  4. **Thread barriers / graph overhead**: ~250 separate matmuls per token with threadpool sync; at 60–90 ms/token sync is small but kernel efficiency on Q6_K/attention/shortconv + sampling add up slightly (15.8 vs 17.4 ceiling).
  5. **No 8‑thread/SMT tuning for prefill**, no in‑engine speculative decoding wired for LFM3 GGUF (Ollama runner has no `-md`; would need direct llama-server or custom engine), no KV quantization configured, and runner‑option reload thrash in multi‑client use.

### 8.2 Quantified levers

| Lever | Realistic gain | Evidence / reasoning |
|---|---|---|
| Faster decode kernels / thread tuning | **1.03–1.10x** | Already at 92–100 % of 17–19 GB/s roofline; repack Q6_K + reduce overhead |
| Head-only lower quant (Q6_K→Q4_K) | +6.2 % bytes (~+1 t/s) | 215.04→147.46 MB |
| All‑weight Q4_K_S / IQ4_XS / Q3_K_M | 1.10x / 1.19x / 1.29x ceiling | table §3; quality must be validated (requantization from Q4_K_M or QAD‑Q4_0 1.05 GB ≈ 1.05x) |
| Q2_K / IQ2_XXS | 1.9x / 2.4x ceiling | quality likely unacceptable; 3x still not reached |
| **Speculative decoding (DSpark/DFlash2)** | unknown; docs say little/no on CPU quantized target; our DSpark acceptance 2.33 | Needs ≥3–4 accepted tokens + fast batched verify; per cycle bytes = 1.30 GB target + 0.2 GB draft ≈ 1.5 GB for (1+accepted) tokens; at accepted=2.3 → 0.45 GB/token (2.4x byte reduction) but verify FLOPs = (k+1)×3.5 GFLOP and draft FLOPs add compute; could reach ~1.3–1.8x *if* acceptance ≥3 and custom batched GEMM is fast, otherwise slower. Not a quick 3x. |
| Prefill improvements | **1.3–1.8x** plausible | Ollama 65.9 t/s contended ≈ 232 GFLOPS (65 % of 2.8 GHz fp32 peak 358 GFLOPS); int8 dot (`vpmaddubsw`+`vpmaddwd`), better GEMM tiling, 8 threads (SMT) and ub tuning could reach 85–120 t/s clean; 3x (≈250 t/s) needs >850 GFLOPS, unlikely on 4 Comet Lake cores |
| Long context (8k→32k) | up to 1.3–2x vs Ollama at 32k+ | KV q8_0 + SWA ring + shorter default ctx |
| Vision (mmproj) | not measured | mmproj BF16 379 MB (official Q8_0 203 MB available); separate encoder, worth its own benchmark |

### 8.3 What "3x" would actually require

* **Decode**: 3 × 15.8 = **47.4 t/s**. At 19 GB/s max bandwidth that allows **≤ 0.40 GB of memory traffic per token** (vs 1.10 GB today). No quantization above ~1.6 bpw gets there; spec decoding needs accepted length ≥ 3–4 with verify overhead amortized; or pruning/sparsity/early-exit (not lossless). **Do not claim 3x decode** without one of those and quality verification.
* **Prefill**: 3 × ~90 = 270 t/s on 827 tokens would require ~950 GFLOPS = 2.65× fp32 peak (int8 only, near‑ideal IPC) — very unlikely; realistic target 120–160 t/s.
* **End‑to‑end** (827‑token prompt + 128‑token answer): Ollama clean ≈ 8.3–10 s prefill + 8.1 s decode ≈ 16–18 s. Custom same‑quant optimized ≈ 6–7 s + 7.4 s ≈ 13.5–14.5 s (1.15–1.3x). With plausible prefill 1.5x + decode 1.15x ≈ 11 s (1.5–1.6x). To get 3x end‑to‑end (~5.5 s) you need both a 2x+ prefill and 2x+ decode (e.g. IQ3/2‑bit quant or high‑acceptance spec decode) — possible in theory, quality‑risky, and not from kernel work on Q4_K_M.
* Honest framing: a Rust engine can be **~1.1–1.2x decode**, **~1.3–1.8x prefill**, **~1.3–1.6x end‑to‑end at the same quant**, plus large memory/long‑context wins. A 3x claim should be qualified as prefill‑only/approximate or backed by a specific lossy quant/spec‑decode experiment with quality numbers.

---

## 9. Concrete engineering recommendations for the Rust engine

1. **Threads / affinity**
   * Decode: **4 worker threads**, one per physical core (CPUs 0–3 or 4–7, or leave unpinned). Do **not** pin SMT pairs; do **not** use 8 threads for GEMV (bwbench: 4T 17.1 vs 8T 16.4 GB/s median; smoke test: 8T 12.1 vs 4T 14.7–17.8 t/s). Only try 8 threads for **prefill** (compute‑bound GEMM) and keep it only if measured faster.
   * Avoid a global barrier per matmul: with 250+ matmuls/token, fuse (gate+up in one pass, QKV/shortconv in_proj, norm+quantize, SiLU·up) and split output rows into large chunks (e.g. 8–16 rows/block) per thread, work‑stealing or static even splits; keep a spin‑then‑futex pool. Barrier cost target < 3 µs.
2. **Quantization / weight layout**
   * Baseline format: **Q4_K blocks of 256 → 8×8 interleaved repacked layout** per matrix (rows grouped in 8s, blocks interleaved so one 256‑elem activation vector × 8 output rows is one sequential weight stream), activation quantized to **Q8_K** (int8 + per‑256 scale, 4‑byte f16 block sums pattern) once per matmul input. AVX2 inner loop: `vpmaddubsw` + `vpmaddwd` (no VNNI on Comet Lake), 8 accumulators, 32–64 B/cycle loads.
   * **Repack Q6_K too** (llama.cpp x86 doesn't): 356.84 MiB = head 205.08 + 12×ffn_down 147.6 + 5×attn_v 4.1. Same 8×8 trick or convert these tensors to Q5_K/Q4_K *if* quality checks pass; head‑only Q4_K saves 67.6 MB (6.2 %).
   * Layout order: keep hot FFN/shortconv matrices contiguous per layer; align 64 B (2 MB huge pages via `madvise(MADV_HUGEPAGE)`); no mmap needed (mmap vs anon doesn't change bandwidth; Ollama disables mmap for load).
   * Use Q8_0 quantized KV for the 6 full‑attention layers when context > ~2–4k (halves KV traffic; at 32k saves ~20 % of total bytes/token); keep 5 SWA layers in a 256‑entry ring buffer, 13 conv layers only 6×2048 f32 state each; f16 KV is fine below 4k.
3. **Per‑token graph (decode)**
   * Per layer: RMSNorm+quantize once → FFN gate+up fused (same quantized input, two row ranges streamed together) → SiLU·up → down → residual+post‑norm (sandwich norm) → shortconv or attention → residual+post‑norm. Shortconv layer: one 2048→6144 in_proj (b,c,x in one pass), elementwise b*x, 7‑tap depthwise conv from state, c*gate, 2048→2048 out_proj; update 6‑step state. Attention: fused QKV (q 2048, k 512, v 512 + gate 16, q/k RMSNorm, partial RoPE 64 dims, full layers θ=1e6, SWA θ=1e4), flash‑style online softmax decode; 5 SWA layers only scan last 256 tokens.
   * Output head: single GEMV 128k×2048 over the tied (or separate Q4_K) head; optimize this kernel specially (it is 19.7 % of all bytes); consider fusing argmax/top‑k extraction of logits into chunks to avoid a second pass over 512 KB logits and thread‑barrier for sampling (sampling itself is <1 ms).
4. **Prefill**
   * Batch 512–2048 tokens; use GEMM kernel (int8 weights × int8/f32 activations) with register tiling (e.g. 4×8/6×16 f32 accumulators), packing weights on load; 4 threads baseline, test 8 (SMT can help compute‑bound GEMM 10–25 %); do attention with causal flash‑style blocking + SWA clipping; avoid the 769 MiB ub=2048 buffer unless it measures faster (test ub 256/512/1024/2048).
   * Expected: 80–100 t/s clean copy of Ollama; target 120–160 t/s with good int8 GEMM; if you hit ≥150 t/s on 800‑token prompts that is a credible 1.5–2x prefill win.
5. **Vision & context**
   * mmproj is 379 MB BF16 (official Q8_0 203 MB) — separate encoder; benchmark image prefill separately (not done here due to load). Default `num_ctx` 4k–8k instead of Ollama's fixed 128k saves 1.5 GB RAM and keeps long‑context decode from collapsing (+144 % KV bytes at 128k).
6. **Honest benchmark protocol (what to report and pitfalls to avoid)**
   * Use **unique nonce prompt per request**; compute prefill rate as `(prompt_eval_count − prompt_eval_cached_count)/prompt_eval_duration`; Ollama caches 823/827 tokens otherwise and reports 5–6k tok/s bogus.
   * Report **server‑side timings** (prefill/decode) and **client TTFT** separately; queue wait inflates client TTFT when other clients hit the single Ollama slot (observed 2.5–22 s waits) but does not change server prefill/eval durations.
   * Fix `num_predict` ≥128 (≥160 for 5 % stability), warm the runner, never change `num_thread` while other clients use Ollama (3–14 s runner reload; last options stick).
   * Test short (~30 tok) and ~827‑tok prompt, think on/off, greedy (temp 0) and recommended (temp 0.1, top_k 50, top_p 1.0, min_p 0, repeat_penalty 1.1), at least 3 reps; report mean ± sd, min–max, n, and per‑run `/proc/loadavg` + CPU freq + other‑CPU usage (teammates!). Interleave Rust engine and Ollama in the same time window for fair comparison; state Ollama default is `-t 4`, 128k ctx, f16 KV, flash‑attn on, no mmap.
   * For clean numbers, run when `other_cpus < 0.5` (check `/proc/stat` minus llama-server) — on this shared Che session that window never exceeded ~30 s.

---

## 10. Reproduction commands

All commands run on Che (`ssh 192.168.31.162`). Paths: model blob `/usr/share/ollama/.ollama/models/blobs/sha256-56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb`; local GGUF identical sha256.

**Inspect Ollama runner & config**
```bash
curl -s localhost:11434/api/ps
pgrep -af 'ollama/llama-server'
journalctl -u ollama --no-pager --since '11:11:00' --until '11:11:55' | \
  grep -E 'system_info|load_mode|load_tensors|n_threads|n_batch|n_ubatch|flash_attn|type_k|type_v|llama_kv_cache|compute buffer|CPU_REPACK|memory_breakdown|disabling mmap|common_speculative'
LD_LIBRARY_PATH=/usr/local/lib/ollama /usr/local/lib/ollama/llama-server --version   # 1.1.0-dev build 1, commit 59b716523
```
**Bandwidth bench** (`bwbench.c` built with `gcc -O3 -march=native -pthread -o bwbench bwbench.c`; core kernel):
```c
// each thread owns a contiguous partition of a 1 GiB MADV_HUGEPAGE anon buffer
__m256i a0=zero,a1=zero,a2=zero,a3=zero;
for (size_t i=0; i+128<=n; i+=128) {
  a0=_mm256_add_epi64(a0,_mm256_load_si256((const __m256i*)(p+i)));
  a1=_mm256_add_epi64(a1,_mm256_load_si256((const __m256i*)(p+i+32)));
  a2=_mm256_add_epi64(a2,_mm256_load_si256((const __m256i*)(p+i+64)));
  a3=_mm256_add_epi64(a3,_mm256_load_si256((const __m256i*)(p+i+96)));
}
```
```bash
./bwbench 1024 7 avx2     # threads 1,2,4,6,8 × pin modes free / CPUs 0..T-1 / SMT pairs (0,4,1,5,..)
```
**Ollama `/api/chat` streaming benchmark (exact script logic used; full v3 at `/tmp/opencode/perf/bench3.py`, raw JSONL in `/tmp/opencode/perf/che_data/`)**:
```python
import json, time, urllib.request, uuid, statistics
API = "http://127.0.0.1:11434/api/chat"
def run(prompt, think, temp, top_k, num_predict, num_thread=None):
    prompt = f"[{uuid.uuid4().hex[:8]}] " + prompt          # defeats prompt-prefix cache
    opts = {"num_predict": num_predict, "seed": 42, "temperature": temp,
            "top_k": top_k, "top_p": 1.0, "repeat_penalty": 1.1}
    if num_thread: opts["num_thread"] = num_thread
    body = {"model": "lfm3-vl:2b", "messages": [{"role": "user", "content": prompt}],
            "stream": True, "think": think, "options": opts}
    req = urllib.request.Request(API, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; final = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            o = json.loads(line)
            tok = (o.get("message", {}).get("content") or o.get("message", {}).get("thinking") or "")
            if tok and t_first is None: t_first = time.time()
            if o.get("done"): final = o
    t1 = time.time()
    pe_c, pe_ns = final["prompt_eval_count"], final["prompt_eval_duration"]
    ev_c, ev_ns = final["eval_count"], final["eval_duration"]
    cached = final.get("prompt_eval_cached_count", 0) or 0
    return {"prompt_tok": pe_c, "cached": cached, "eval_tok": ev_c,
            "prefill_tps": (pe_c - cached) / (pe_ns / 1e9) if pe_ns else None,
            "decode_tps": ev_c / (ev_ns / 1e9) if ev_ns else None,
            "server_ttft_ms": (final["load_duration"] + pe_ns) / 1e6,
            "client_ttft_s": t_first - t0, "client_total_s": t1 - t0,
            "queue_delay_ms": (t_first - t0) * 1000 - (final["load_duration"] + pe_ns) / 1e6,
            "load_ms": final["load_duration"] / 1e6}
```
* Prompts: short `"Count from 1 to 60, separated by commas. Do not stop early."`; long = 3× a 5‑sentence paragraph on memory bandwidth (~827 prompt tokens with chat template). Recommended sampling = `temp 0.1, top_k 50`; greedy = `temp 0.0, top_k 1`; `think` true/false; `num_predict` 128–160; 2–3 reps after a warmup request per runner config. My final `bench3.py` additionally sampled `/proc/stat` minus `llama-server` CPU every 0.2 s and flagged rows where `other_decode` / `other_prefill` > 0.6 CPUs (every `/api/chat` row in §6.3 failed that check).
* Direct llama-server (DSpark/DFlash2) probe command:
```bash
LD_LIBRARY_PATH=/usr/local/lib/ollama /usr/local/lib/ollama/llama-server \
  -m /usr/share/ollama/.ollama/models/blobs/sha256-56dac2e1… \
  -md /home/tato/perf/draft/LFM3-VL-2B-DSpark-Q4_K_M.gguf \
  --spec-type draft-dspark --spec-draft-n-max 9 \
  -ngl 0 -t 4 -c 4096 -b 2048 -ub 2048 -fa on --load-mode none \
  --host 127.0.0.1 --port 38081 --no-webui --offline -np 1
# POST /completion {"prompt":"Count from 1 to 60...","n_predict":16,"temperature":0,"top_k":1,"ignore_eos":true,"cache_prompt":false}
# DFlash2: same with -md …DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15
```
* Server logs showing registration and acceptance are `/tmp/opencode/perf/che_data/direct_dspark.log` and `direct_dflash2.log`.

---

## 11. Open items (blocked by machine load, not by tooling)

1. Clean (other_cpus < 0.5) Ollama `/api/chat` matrix including `num_thread` 2/4/8, long prompt, think on/off, 3 reps — scripts ready (`bench3.py` archived locally); needs ~10 min of exclusivity on Ollama or at least a quiet 4‑CPU machine.
2. Direct llama-server / prebuilt `llama-bench` (v1.2.0‑dev b13368) sweep: `-t 4,8`, `-ub 512,1024,2048`, `--repack 0,1`, `-ctk/-ctv q8_0`, `-fa off`, `-lm none|mmap` — binary verified working; deleted after wrap‑up.
3. DSpark/DFlash2 throughput & acceptance on clean machine (DSpark registered, acceptance 2.33/9 observed on one prompt; DFlash2 registered but warmup not completed under load 17–21).
4. Low‑bit quant and KV‑q8 model benchmarks (requires requantized model + quality eval; roofline table in §3 gives expected ceilings), plus vision/mmproj prefill timing.
