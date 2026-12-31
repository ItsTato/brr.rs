# DSpark speculative decoding for LFM3-VL-2B (plan + drafter reference)

Owner: speculative-decoding specialist. Scope: `notes/dspark_plan.md` and `src/draft.rs`
(self-contained drafter module). Status: drafter GGUF inspected, llama.cpp algorithm
reverse-engineered, llama.cpp feasibility measured on Laptop Che, `src/draft.rs`
implemented and smoke-tested against the real Q4_K_M drafter + target token embedding on Che.
Integration into `model.rs` / the decode loop is left to the lead.

---

## 0. TL;DR

* The official drafter `LFM3-VL-2B-DSpark-Q4_K_M.gguf` (199,691,072 B, downloaded to
  `~/brr-models/` on Che, md5 prefix `bc16c505d1b0`) is a `dflash`-architecture GGUF:
  5 Qwen3-style layers + a 10240→2048 feature-fusion `fc` + rank-256 greedy Markov head
  + a 2304→1 confidence head. It has **no own token embedding and no own LM head**: both
  are borrowed from the target (`token_embd.weight`, Q6_K, tied).
* Conditioning: target residual-stream states *entering* target layers `[3,7,11,19,23]`
  (= outputs of blocks 2, 6, 10, 18, 22, before the next block's pre-norm) are
  concatenated (5×2048 = 10240), projected by `fc` → 2048, `enc.output_norm` → `g`.
  Per draft layer, `g` produces `K = rope(k_norm(wk g))`, `V = wv g`, stored in the
  draft KV cache at the target token's position. No draft attention is computed in this
  "injection" pass.
* Drafting: one 9-token block `[anchor, mask×8]` (mask = 124893 = pad id) at positions
  `pos..pos+8` is run in parallel through the 5 layers with **non-causal attention over
  context KV + the whole block**. Shared LM head gives base logits per slot (9 rows).
  Then a sequential greedy Markov chain over slots 0..8: `m = markov_w1[prev]`,
  `bias = markov_w2 m`, `draft = argmax(base_logits[slot] + bias)`, `prev = draft`;
  confidence = `sigmoid(conf_w · [hidden_slot ; m] + conf_b)`. `sample_from_anchor=true`
  (no bonus anchor slot). 9 draft tokens per single parallel draft pass.
* Verification: target runs **one forward over `[anchor, d0..d8]` (10 rows)**, greedy
  acceptance compares target argmax at row `i` with `d_i` for `i=0..8`; all matching →
  also emit argmax of row 9 (bonus). Tokens per round = accepted + 1 (1..10).
  Per round: 1 target verify forward (10 rows), 1 draft pass, 1 injection pass
  (10 rows through `fc` + 5×(wk,wv)), 9 Markov matvecs.
* llama.cpp feasibility on Che: `/usr/local/lib/ollama/llama-server` (llama.cpp
  `1.1.0-dev`, build 1, commit 59b716523) supports `--spec-type draft-dspark` and loaded
  the drafter with our Q4_K_M target. On one chat-formatted reasoning prompt (greedy):
  **draft acceptance 0.655 (19/29), mean accepted length 5.75, 5.24 tok/s vs 2.84 tok/s
  baseline (1.84×)** — measured while the machine was at load average ~11 with another
  llama-server + rustc running, so absolute numbers are ~5-6× slower than idle; the
  *relative* gain is meaningful. Output was identical to baseline. README caveat: Liquid
  measured ~2× with an F16 target on M5 Max and *no* speedup with a Q4_0 target in
  llama.cpp. So 3× from DSpark is not guaranteed; acceptance ~65-85 % is the realistic
  range, and our speedup will be set by batched-GEMM efficiency (see §6).
* `src/draft.rs` is complete for greedy drafting: loads the GGUF, `inject(...)` fills
  the feature-derived KV cache, `draft(...) -> DraftOutput { tokens, conf }`,
  `greedy_verify(...)`. Real-GGUF test on Che passes: 9-token draft pass ≈ 85-93 ms
  at load ~3.5 (layers 37-46 ms + shared LM head 36 ms + Markov 11.5 ms; 144-160 ms
  when load was 6-9), n=5 pass ≈ 50 ms; int8 fast path and exact-f32 reference agree
  9/9 draft tokens (max Δconf 0.025).

---

## 1. Drafter GGUF: metadata and tensors (complete)

Dumped on Che with the team's `notes/dump_gguf.py`. File: 199,691,072 bytes,
`general.architecture = "dflash"`, `general.name = "LFM3 VL 2B DSpark"`,
`general.size_label = "328M"`, alignment 32, data start 8,234,272.

### Metadata (non-tokenizer)

| key | value |
|---|---|
| `dflash.block_count` | 5 |
| `dflash.context_length` | 128000 |
| `dflash.embedding_length` | 2048 |
| `dflash.feed_forward_length` | 6144 |
| `dflash.attention.head_count` | 16 |
| `dflash.attention.head_count_kv` | 4 (scalar) |
| `dflash.attention.key_length` / `value_length` | 128 / 128 |
| `dflash.attention.layer_norm_rms_epsilon` | 1e-5 (9.9999997e-6) |
| `dflash.rope.freq_base` | 1e6 |
| `dflash.block_size` | 9 |
| `dflash.target_layers` | `[3, 7, 11, 19, 23]` |
| `dflash.sample_from_anchor` | `true` |
| `dflash.has_confidence_head` | `true` |
| `tokenizer.ggml.mask_token_id` / `padding_token_id` | 124893 |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` | 124894 / 124900 |

Absent keys that llama.cpp checks: `dflash.rope.dimension_count` (→ full-head RoPE,
128 dims), `dflash.attention.causal` (→ non-causal default false), `dflash.has_markov_context`
(→ false, vanilla Markov, no RNN), `dflash.attention.sliding_window` (none, all 5 layers
full attention), `dflash.final_logit_softcapping`, `dflash.logit_scale`,
`dflash.embedding_scale`, `dflash.attention.scale`, `dflash.attention.value_scale`,
`dflash.rope.scaling.*` (none; plain RoPE), `dflash.rope.dimension_sections` (→ llama.cpp
rope type is NeoX, see RoPE note below).

### Tensors (GGUF dims are `[ne0, ne1]` = `[cols, rows]`; count: 67)

| tensor | dims (ne0, ne1) | type | ≈bytes | role |
|---|---|---|---|---|
| `fc.weight` | [10240, 2048] | Q4_K | 11.80 MB | feature fusion 5×2048 → 2048 |
| `enc.output_norm.weight` | [2048] | F32 | 8 KB | RMSNorm after `fc` |
| `output_norm.weight` | [2048] | F32 | 8 KB | final draft RMSNorm |
| `markov_w1.weight` | [256, 128000] | Q4_K | 18.43 MB | embedding lookup by previous token → rank-256 state `m` |
| `markov_w2.weight` | [256, 128000] | Q4_K | 18.43 MB | `bias[vocab] = W2 · m` |
| `conf_proj.weight` | [2304, 1] | **BF16** | 4.6 KB | confidence head: `[hidden(2048); m(256)] → 1` |
| `conf_proj.bias` | [1] | F32 | 4 B | confidence bias |
| `blk.{0..4}.attn_norm.weight` | [2048] | F32 | 8 KB | pre-attn RMSNorm |
| `blk.{i}.attn_q.weight` | [2048, 2048] | Q4_K | 2.36 MB | Q proj (permuted to NeoX layout) |
| `blk.{i}.attn_k.weight` | [2048, 512] | Q4_K | 0.59 MB | K proj (permuted) |
| `blk.{i}.attn_v.weight` | [2048, 512] | Q4_K (layers 0,1,3), **Q6_K** (layers 2,4) | 0.59 / 0.86 MB | V proj |
| `blk.{i}.attn_output.weight` | [2048, 2048] | Q4_K | 2.36 MB | O proj |
| `blk.{i}.attn_q_norm.weight` | [128] | F32 | 512 B | per-head Q RMSNorm (permuted) |
| `blk.{i}.attn_k_norm.weight` | [128] | F32 | 512 B | per-head K RMSNorm (permuted) |
| `blk.{i}.ffn_norm.weight` | [2048] | F32 | 8 KB | pre-FFN RMSNorm |
| `blk.{i}.ffn_gate.weight` | [2048, 6144] | Q4_K | 7.08 MB | SwiGLU gate proj |
| `blk.{i}.ffn_up.weight` | [2048, 6144] | Q4_K | 7.08 MB | SwiGLU up proj |
| `blk.{i}.ffn_down.weight` | [6144, 2048] | Q4_K (layers 0,1,3), **Q6_K** (layers 2,4) | 7.08 / 10.32 MB | SwiGLU down proj |

**Not present** (all handled as "absent = disabled" in llama.cpp): `token_embd.weight`,
`output.weight` (both shared from target; `token_embd.weight` is Q6_K [2048, 128000],
215,040,000 B, tied LM head), `mask_embd.weight` (→ mask rows are the *target* token
embedding of token 124893), `fc_norm.weight` (no pre-fc per-layer norm),
`token_embd_norm.weight` (no embedding norm), `markov_w2.bias`, `markov_w1.bias`,
`joint_proj.*` / `markov_ctx_*` (not an RNN-head variant), `d2t` (full 128000 draft
vocab), `blk.*.attn_{q,k,v,output}.bias`, `blk.*.attn_post_norm`, `blk.*.ffn_post_norm`,
`blk.*.layer_out_scale`, `blk.*.attn_sinks`, `blk.*.attn_gate`, `blk.*.rope_freqs`.

### Target layers and RoPE: two details that are easy to get wrong

1. **`target_layers = [3,7,11,19,23]` are *layer-input* indices, not HF output indices.**
   HF `config.json` has `dflash_config.target_layer_ids = [2,6,10,18,22]`; the converter
   writes `[i + 1 for i in target_layer_ids]` and llama.cpp extracts the **input** to
   decoder layers 3,7,11,19,23 (llama.cpp `t_layer_inp[il] = inpL` before layer `il`'s
   `attn_norm`; checked in `src/models/lfm3.cpp`). In `brr.rs`'s `Model::forward_embeddings`
   this is exactly the value of `cur` at the **top of the layer loop** for
   `li ∈ {3,7,11,19,23}`, i.e. the residual stream after blocks 2, 6, 10, 18, 22
   (after their `post_ffw_norm` + residual add). Feature row layout = concatenation in
   the GGUF `target_layers` order: `[tap(3) | tap(7) | tap(11) | tap(19) | tap(23)]`,
   each 2048 f32. (Verified also for the DSpark converter in `conversion/qwen.py`.)
2. **RoPE is plain NeoX on the GGUF weights.** HF config says
   `rope_is_neox_style = false` (interleaved GPT-J RoPE), but `conversion/qwen.py`
   (`DFlashModel.modify_tensors`, `_ROPE_PERMUTE_SUFFIXES`) permutes `attn_q`, `attn_k`,
   `attn_q_norm`, `attn_k_norm` from interleaved to NeoX layout:
   `reshape(-1, 64, 2).transpose(1,2).reshape(shape)` → per head `[even dims(0,2,..126) |
   odd dims(1,3,..127)]`. Therefore on the GGUF weights: **full-head (128 dim) NeoX RoPE,
   64 frequencies, `inv_freq[i] = 1e6^(-2i/128)`, pairs `(v[i], v[i+64])`**, applied to Q
   and K *after* per-head RMSNorm. `attn_output` is not permuted (attention output only
   uses V, so this is consistent). Do **not** use the target's partial-RoPE scheme here.

---

## 2. Reference algorithm (from llama.cpp HEAD)

Sources (repo at `reference/llama.cpp`, HEAD `52df7c2`):
`src/models/dflash.cpp` (`graph_base`, `graph_dspark`), `src/models/dspark.cpp`
(`load_tensors_dspark`, `build_dspark_markov_head`, `graph_dspark`),
`common/speculative.cpp` (`common_speculative_impl_draft_dflash`,
`common_speculative_impl_draft_dspark`), `tools/server/server-context.cpp` (round loop),
`conversion/qwen.py` (DSparkModel/DFlashModel), `src/models/lfm3.cpp` (taps).

Let `D = 2048`, `H = 16`, `HKV = 4`, `hd = 128`, `FF = 6144`, `V = 128000`, `R = 256`,
`BS = 9`, `T = target_layers = [3,7,11,19,23]`, `eps = 1e-5`, `theta = 1e6`.

### 2.1 Injection pass (target features → draft context KV)

Run once per target batch (prefill rows and every verify batch), on the rows whose
positions become committed context. For each row `r` with absolute position `p` and
target taps `x_r = concat_{k=0..4} tap_k(r) ∈ R^10240`:

```
g_r = enc.output_norm( rmsnorm( fc · x_r ) )          ∈ R^2048      (fc: [2048, 10240], RMSNorm no weight-less eps=1e-5)
for each draft layer l = 0..4:
    k = wk_l · g_r                                     ∈ R^512   (wk: [512, 2048], no pre-norm!)
    v = wv_l · g_r                                     ∈ R^512   (wv: [512, 2048])
    reshape k, v as [4 kv heads][128]
    for kvh in 0..4:  k_kvh = rope_neox( rmsnorm(k_kvh, k_norm_l), p )
    store K_l[kvh][p] = k_kvh,  V_l[kvh][p] = v_kvh    (raw V, no norm, no RoPE)
```

No attention is computed in injection; no `attn_norm`/`ffn_norm` is involved. Positions
`p` are absolute token positions. In llama.cpp this is the "embd batch" branch of
`graph_dspark`: `build_inject` → `build_inject_inp` → `store_inject_kv`. `fc_norm` would
apply an RMSNorm per target layer before `fc` (tensor absent here). Draft KV cache holds
**only** these feature-derived context K/V; block K/V (below) are transient.

### 2.2 Draft pass (one parallel block, greedy)

Inputs: anchor token id (last committed/sampled token, not yet in target KV),
`anchor_pos = P` (= position of anchor = number of context positions whose K/V is
injected), `n_draft = n` (1..=9; llama.cpp clamps `n_max` to 9 and runs `n` block tokens
when `sample_from_anchor=true`).

```
block tokens:  t_0 = anchor at pos P,  t_i = MASK(124893) at pos P+i, i=1..n-1   (n tokens)
embeddings:    cur_i = target_token_embd[t_i]  (f32 dequant of target Q6_K row; no norm/scale)
for layer l = 0..4:
    h  = rmsnorm(cur, attn_norm_l)                       # per token
    q  = wq_l · h   [n, 2048];  k = wk_l · h [n, 512];  v = wv_l · h [n, 512]
    for each token i (pos P+i), each q head hh:  q_i,hh = rope_neox(rmsnorm(q_i,hh, q_norm_l), P+i)
    for each token i, each kv head kh:           k_i,kh = rope_neox(rmsnorm(k_i,kh, k_norm_l), P+i)
    # non-causal attention: block query i attends EVERY context position and EVERY block token
    for i in 0..n, hh in 0..16:   kvh = hh / 4   (nrep = 4, contiguous GQA groups)
        keys   = context K_l[kvh][j] for j in window(ctx_len..)   ∪  { k_{i2,kvh} : i2 in 0..n }
        scores = (q_i,hh · key) / sqrt(128)
        out    = sum_j softmax(scores)_j * V[kvh][j]   (context V from cache, block V above)
    attn = [out_i,hh] concatenated per token → [n, 2048]
    cur += wo_l · attn
    h2   = rmsnorm(cur, ffn_norm_l)
    cur += ffn_down_l · ( silu(ffn_gate_l · h2) * (ffn_up_l · h2) )
h_final_i = rmsnorm(cur_i, output_norm)                  # [n, 2048], post-norm hidden
base_logits_i = shared_lm_head · h_final_i               # [n, 128000], target token_embd
```

Context window: llama.cpp keeps all positions (KV cache grows); mlx-dspark notes
DeepSpec-style heads lose acceptance beyond ~4096 context rows and windows them. Our
`DraftModel` uses a ring of `cap = max_seq` positions (pass e.g. 4096).

Then the **Markov head + confidence head** (greedy, `vanilla`, no rnn state; from
`build_dspark_markov_head` with `sample_from_anchor=true`, `has_conf=true`,
no `markov_w2.bias`, no softcap, no d2t):

```
prev = anchor
for slot i = 0..n-1:
    m      = markov_w1[prev]                 # dequant row of [128000, 256] Q4_K → R^256   (no activation)
    bias   = markov_w2 · m                   # [128000, 256]^T · R^256 → R^128000
    col    = base_logits_i + bias            # [128000]
    d_i    = argmax(col)                     # greedy; llama.cpp uses in-graph argmax as next prev
    conf_i = sigmoid( conf_w · [ h_final_i ; m ] + conf_b )       # conf_w: [2304] BF16, concat hidden then m
    prev   = d_i
```

`n_draft = 9` for the full block → 9 draft tokens `d_0..d_8`. llama.cpp's draft-side
sampler is top-k(10) without temperature/dist → argmax; the server loop only reads
confidence when `--spec-draft-p-min > 0` (default 0): it stops adding drafts at the first
slot whose `conf_i < p_min`. For `sample_from_anchor=false` (EAGLE3-style, not this
checkpoint) the block is `[anchor, mask×n]`, slot 0 is a bonus slot whose base logits
pass through unbiased, and drafts come from slots `1..n`; `DraftModel` supports both.

### 2.3 Verification, acceptance, and state bookkeeping (greedy)

Target batch (llama.cpp `handle_last_sampled_token` + `common_sampler_sample_and_accept_n`):

```
tokens    = [anchor, d_0, d_1, ..., d_{n-1}]           # n+1 rows (10 for n=9)
positions = [P,      P+1, P+2, ..., P+n]
target forward → logits for every row (rows 0..n) + taps for every row
target_next[i] = argmax(logits[i])                     # prediction for position P+i+1
accepted = 0
while accepted < n and target_next[accepted] == d[accepted]: accepted += 1
ids = [d_0 .. d_{accepted-1}, target_next[accepted]]   # accepted drafts + bonus/correction
```

* Emitted tokens this round = `ids` (`accepted + 1` tokens). `ids.last()` becomes the
  **new anchor**; the rest are committed.
* New anchor position `P' = P + accepted + 1`. Rewind target `pos` to `P'`.
* Context positions whose target features must be injected into the drafter:
  **rows `0..=accepted` of the verify batch, starting at `P`** (`accepted + 1` rows:
  the old anchor at `P` plus the accepted drafts at `P+1..P+accepted`). The bonus token
  at `P'` is the next anchor and is not injected yet. So
  `draft.inject(&taps[0 .. accepted+1], P, accepted+1)` brings `ctx_len` to `P'`.
* Example `n=9, accepted=2`: target processed 10 rows; commit `[anchor, d0, d1]` at
  `P..P+2` (3 context rows injected), `P' = P+3`, anchor = `target_next[2]`; the target
  KV entries for positions `P+3..P+9` are stale and get overwritten.
* Initial round after prefill of tokens `0..N-1`: `target.pos = N`; the first generated
  token `g0` is anchored at `P = N`; inject the prefill taps (rows `0..N-1`, positions
  `0..N-1`) so `ctx_len = N`.

Sampled/temperature decoding needs lossless rejection sampling (llama.cpp
`common_sampler_sample_and_accept_n_rejection` + per-position draft distributions `q`
from DSpark's rnn-state path); out of scope for v1 — greedy is exact and matches
llama.cpp's default greedy flow.

### 2.4 Attention-mask / KV-cache details (llama.cpp)

* `llama_set_causal_attn(ctx_dft, false)` for all DFlash/DSpark drafts: block queries
  attend the **whole block** (anchors + masks see each other) and all context K/V.
  Positional information comes only from RoPE on Q and K (block token `i` at `P+i`,
  injected K roped at target position `p`).
* Draft KV cache after `process(batch_inject)` contains injected context K/V at
  positions `p`. During `draft()` the block K/V are written at `P..P+n-1` and removed
  again after the pass (`seq_rm(ctx_dft, ckpt.pos_max+1, -1)`), i.e. they are transient.
  `DraftModel` never stores block K/V in the cache (computes them per pass), which is
  equivalent and avoids rollback.
* Target context rollback: llama.cpp checkpoints/restores the target context on partial
  acceptance. In `brr.rs` our target attention layers (2, 6, 10, 14, 18, 22) are **all
  full-attention** (the SWA pattern flags are only true on indices 4, 8, 12, 16, 20,
  which are conv layers with `head_count_kv=0`), so the KV cache is indexed by absolute
  position `p` (non-ring) and stale future positions are overwritten before use →
  **KV rollback is just `pos = P'`**. Only the 18 conv layers' `hist` state needs a
  snapshot (see §4.2).
* No Markov state is carried across rounds (no rnn context in this checkpoint); the
  only persistent drafter state is the feature-derived KV cache (and `ctx_len`).

---

## 3. llama.cpp feasibility on Laptop Che

Binary: `/usr/local/lib/ollama/llama-server` (Ollama 0.40.21's bundled llama.cpp,
`version: 1.1.0-dev (build 1, commit 59b716523)`, source paths
`/build/llama-server-cpu/_deps/llama_cpp-src/...`), run with
`LD_LIBRARY_PATH=/usr/local/lib/ollama`. Help lists
`--spec-type ...,draft-dflash,draft-dspark,...` and `libllama-common` contains
`common_speculative_impl_draft_dspark`.

Smoke test (text only, no mmproj):

```bash
LD_LIBRARY_PATH=/usr/local/lib/ollama /usr/local/lib/ollama/llama-server \
  -m ~/brr-models/LFM3-VL-2B-Q4_K_M.gguf \
  -md ~/brr-models/LFM3-VL-2B-DSpark-Q4_K_M.gguf \
  --spec-type draft-dspark --spec-draft-n-max 9 \
  -ngl 0 -t 4 --host 127.0.0.1 --port 18080 -c 2048
# POST /v1/chat/completions {"messages":[...],"max_tokens":24,"temperature":0,"top_k":1}
```

Log confirms: `block_size=9, mask_token_id=124893, n_extract=5`,
`sample_from_anchor=true, has_markov_context=false`, `DFlash target features via device
buffer`.

| run (load avg) | prompt | decode tok/s | draft accepted / generated | mean len |
|---|---|---|---|---|
| baseline server (no `-md`), load ~11 | chat "capital of France…" | 2.84 | — | — |
| DSpark server, load ~11 | same prompt, greedy, 24 tok | **5.24 (1.84×)** | 19 / 29 = 0.655 | 5.75 |
| DSpark, raw completion "The capital of France is" (degenerate " is is is" loop) | 8 tok | 0.52 | 0 / 21 | 1.00 |

* Outputs identical between baseline and DSpark (same reasoning prefix, both truncated
  at 24 tokens of thinking). The first rule-based 0-acceptance run was a degenerate raw
  prompt that loops " is"; with the chat template the drafter works.
* Absolute tok/s were heavily distorted by load average ~11 (another llama-server at
  291 % CPU + rustc); the 1.84× ratio is the useful number. 3× was **not** observed on
  Che/Q4_K_M; expectation should be ~1.5-2.5× with tuned block length and fast GEMM.
* README of the GGUF repo says Liquid measured ~2.0× with an **F16 target** on M5 Max
  and **no speedup with a Q4_0 target** in llama.cpp (lossless single-path verify).
  Acceptance table (HF model card): 4.86 mean accepted drafts on VQA with 4-bit target
  (their own runtime, draft tree 15), 4.5-5.5 plausible for llama.cpp single path.

---

## 4. Integration plan for `brr.rs`

### 4.1 `DraftModel` API (implemented in `src/draft.rs`)

```rust
pub struct DraftConfig { n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, vocab,
                         eps, rope_theta, block_size, markov_rank, target_layers,
                         mask_token_id, sample_from_anchor, has_confidence_head }
pub struct DraftOutput { pub tokens: Vec<u32>, pub conf: Vec<f32> }   // greedy drafts + confidence

impl DraftModel {
    pub fn load(path: &Path, max_seq: usize, threads: usize) -> Result<Self, String>;
    pub fn set_fast_gemm(&mut self, on: bool);      // false = exact f32 reference path
    pub fn ctx_len(&self) -> usize;                 // == next anchor position
    pub fn tap_width(&self) -> usize;               // target_layers.len() * n_embd = 10240
    pub fn reset(&mut self);
    pub fn truncate(&mut self, n: usize);           // logical rollback (see caveat in code)
    /// taps: n_pos rows x 10240, row = [tap(target_layers[0]) | ... | tap(target_layers[4])]
    /// positions pos0..pos0+n_pos-1; pos0 must equal ctx_len().
    pub fn inject(&mut self, taps: &[f32], pos0: usize, n_pos: usize) -> Result<(), String>;
    /// One block draft: anchor token `anchor_id` at position `pos` (must equal ctx_len()),
    /// n_draft <= block_size. token_embd/lm_head = target's tied Q6_K [128000, 2048] Mat.
    pub fn draft(&mut self, token_embd: &Mat, lm_head: &Mat, anchor_id: u32, pos: usize, n_draft: usize)
        -> Result<DraftOutput, String>;
}

/// Exact greedy verification: target_next.len() == draft.len()+1; returns (accepted, ids=accepted drafts + bonus).
pub fn greedy_verify(draft: &[u32], target_next: &[u32]) -> (usize, Vec<u32>);
```

Add `pub mod draft;` to `src/lib.rs`. The module only uses `crate::gguf`, `crate::kernels`
(`Mat`, `MatData`, `dot_f32`), `crate::pool`, `crate::quant` (incl. `Q4_K_PACKED_BYTES`
for `MatData::Q4K` rows — keep this in sync if the Q4_K packed layout changes again).
Set `BRR_DRAFT_PROF=1` to print per-phase timings (embed/layers/norm/lm_head/markov).

### 4.2 Target `Model` changes (`src/model.rs`)

1. **Accessors**: `pub fn token_embd(&self) -> &Mat` (tied LM head; already a field).
2. **Taps + multi-row logits in the forward.** Refactor `forward_embeddings` (or add a
   sibling `forward_embeddings_ex`) with options:
   * `tap_layers: &[usize]` — at the **top of the layer loop** for layer `li`, if
     `li == tap_layers[k]`, copy `cur` (all `t` rows) into
     `taps[r * n_tap * D + k * D .. + D]` for `r in 0..t`. (Use GGUF `target_layers`
     `[3,7,11,19,23]`; layer 0 would mean the input embedding rows.)
   * `all_logits: bool` — after the final `output_norm` per row, run the LM head on all
     `t` rows: `token_embd.matmul(&h_norm_all, t, &mut logits, &self.pool)` →
     `[t, vocab]`; return argmax per row for greedy verify (`Vec<u32>` length `t`) or
     the full logits if sampling. Current `Mat::matmul` (Q6_K) loops `dot_q6k_row_q8`
     per `tt`; a Q6_K multi-t kernel like the lead's new Q4_K `dot_q4k_row_q8_8t`
     would cut the LM head's verify cost substantially.
   * Keep the existing t=1 path untouched for plain decode.
3. **Conv-state snapshot/rollback.** Verified verify batch tokens `0..n_new-1`
   (`n_new = accepted + 1`): after the verify forward, the 18 conv layers' `hist`
   contain the last `K-1 = 6` gated rows of all `t` verify tokens; if `n_new < t` they
   are wrong. Two clean options:
   * *Per-token snapshots*: before running verify, save the pre-verify `hist` per conv
     layer; inside `conv_depthwise`/loop, record each token's `gated` vector `[t][D]`
     per conv layer (18·10·2048·4 = 1.5 MB) and after verification rebuild
     `hist_new = last K-1 rows of [hist_pre ; gated_0..n_new-1]` (drop the
     `copy_within` state mutation concerns by rebuilding; `hist_pre` copy is 0.88 MB).
     Equivalent: snapshot `hist` after every token (8.8 MB copies).
   * Simpler but slower: restore pre-verify snapshot and re-run the verify batch
     truncated to `n_new` rows (costs one extra partial forward — avoid).
4. **Position rewind**: set `self.pos = P + accepted + 1`; full-attention KV slots
   ≥ that are stale and overwritten on next append (no copying). `conv_states` restored
   as above.
5. **Guard**: verify forward needs `t = n_draft + 1 <= 10` rows and `pos + t <= max_seq`;
   shrink `n_draft` or fall back to plain decode near the context limit.

Sketch:

```rust
pub struct VerifyOut {
    pub next: Vec<u32>,        // argmax per row [t] (or logits [t, vocab] if sampling)
    pub taps: Vec<f32>,        // [t, n_tap * D] row-major
    // conv per-token gated / snapshots captured internally
}
impl Model {
    pub fn forward_verify(&mut self, ids: &[u32], tap_layers: &[usize]) -> VerifyOut;
    pub fn rollback_to(&mut self, new_pos: usize, conv_gated: &ConvGated, n_new: usize);
}
```

`forward_verify` builds embeddings via `embed_ids(ids)`, runs the refactored forward at
`start = self.pos`, returns `next[r] = argmax(logits[r])`, `taps`; saves pre-verify conv
history + per-token gated rows in a small struct; `rollback_to(P + accepted + 1, …)`
restores `pos` and rebuilds conv `hist` from the first `accepted + 1` gated rows.

### 4.3 Engine loop (greedy, exact)

```
setup:
  draft = DraftModel::load(dspark_path, max_seq.min(4096), threads)?;   // cap 4096 is enough
  // prefill returns logits + taps for all N prompt positions (taps enabled)
  logits = model.prefill_taps(&prompt_ids, &mut prefill_taps);
  draft.inject(&prefill_taps, 0, N)?;          // ctx_len = N
  anchor = argmax(logits); emit(anchor);
  while !stop(anchor) && generated < budget:
      P = model.pos;                            // == draft.ctx_len() == N initially
      n = (budget - generated).min(9).min(max_seq - 1 - P);
      if n == 0 || confidence_disabled:  plain decode path
      out = draft.draft(&model.token_embd(), &model.token_embd(), anchor, P, n)?;
      // optional confidence truncation before verify:
      let d = out.tokens.iter().zip(&out.conf).take_while(|(_,c)| **c >= p_min).count();  // d >= 1
      if d == 0 { plain decode / draft again } // or keep 1
      verify_in = [anchor] ++ out.tokens[..d];
      P = model.pos;
      vo = model.forward_verify(&verify_in, &draft.config.target_layers);
      (accepted, ids) = greedy_verify(&out.tokens[..d], &vo.next);   // ids.len() = accepted+1
      model.rollback_to(P + accepted + 1, &vo, accepted + 1);        // conv hist + pos
      draft.inject(&vo.taps[.. (accepted+1) * tap_width], P, accepted + 1)?;  // ctx_len = P+accepted+1
      for tok in &ids { emit(tok); if is_eog(tok) { stop } }
      anchor = *ids.last().unwrap();
```

Notes:
* `accepted + 1` rows injected = `ids.len()` (anchor + accepted drafts); the bonus token
  is the new anchor at position `P + accepted + 1`. In the EOG case stop before next
  draft; injection is harmless.
* Draft is pure greedy; if the engine supports sampled decoding, keep plain decode for
  non-greedy until rejection sampling is implemented (or use greedy draft + target
  rejection with q = softmax(top-k of draft logits); not required for v1).
* Prefill taps: `n_tap` taps must be collected for prompt tokens during prefill; this
  is free-ish (copies of 5×N×2048 f32) but `prefill_taps` buffer is N×10240 f32
  (e.g. 40 MB at N=1024). Inject prompt taps in chunks or all at once (`inject` is
  batched over rows; 31.5M params × N rows ≈ small vs target prefill).
* Multimodal: image/video soft tokens are just prompt rows with positions; the target
  forward produces taps for them like text tokens. M-RoPE is not used by LFM3.
* Budget/context: `n <= budget-1`? With `ids.len() = accepted+1` you may overshoot
  budget by up to `n-1` unless you cap `n = remaining`; cap `n = (budget - generated)`
  and emit only until budget (overshoot at most 0). If EOG appears mid-`ids`, stop and
  discard later ids (do not feed them as context).

---

## 5. Expected speedup on Laptop Che

Baseline: 15.8 tok/s decode ≈ **63 ms per plain token** (bandwidth-bound: 1.1 GB target
weights / 63 ms ≈ 17.5 GB/s). Per spec round: `T_verify(n+1) + T_draft(n) + T_inject(n+1)`,
yielding `1 + E[accepted]` tokens. Break-even: round cost < `(1+E[acc]) * 63 ms`.
With observed acceptance (mean len 5.75 at n=9) the budget is ~362 ms.

### Measured costs (Che; machine shared, load-dependent, treat as ranges)

`src/draft.rs` real-GGUF pass (n=9, cap=64, 4 threads), latest kernels:
**85-93 ms at load ~3.5** = layers 37-46 ms (5 layers, 9 rows) + shared LM head 36 ms
(Q6_K [128000,2048], 9 rows) + Markov 11.5 ms (9 × markov_w2 matvec [128000,256] +
dequant w1 rows + argmax + conf); **144-160 ms at load 6-9** (layers 64-66, LM head
62-70, Markov 15-24); one 475 ms outlier during a load spike. n=5 pass ≈ **50 ms**
(layers 21, LM head 22, Markov 7). Injection(10 rows): `fc` 3-10 ms + 5×2 `wk/wv`
3-7 ms ≈ **6-17 ms**.

Shape benchmark, 4 threads, load ~3.8, latest kernels (Q4_K 8-t + Q6_K kernels):
Q6_K LM head t=1 15.7 ms, **t=9 66 ms, t=10 103 ms** at load ~7 (some runs 34-40 ms at
load ~3.8); target t=10 estimate = 24×FFN (gate+up+down, 7.1-9.5 ms/layer) + 18×conv
(in/out, 2.3-2.4 ms/layer) + 6×attn (q,k,v,o, 1.6 ms/layer) + LM head 38-40 ms =
**262-315 ms**; the same shape-sum run earlier at load ~4.1 with another `brr` process
at 324 % CPU gave 480-710 ms. Threads 8 ≈ threads 4 at load ~3.8 (262 vs 315 ms;
within noise), worse under contention. Target t=1 single FFN layer ≈ 1.6 ms vs t=10
7.1-9.5 ms → per-token verify compute is ~4.5-6× a plain FFN decode step.

### Conclusion

E[accepted]+1 = 5.75 observed at n=9 (llama.cpp, Q4_K_M target). Budget to beat plain
decode at 63 ms/token: round < 362 ms. With per-position acceptance ≈ 0.86 (consistent
with 4.75 accepted drafts at n=9), n=5 gives E[acc]+1 ≈ 4.6.

| scenario | verify(n+1) | draft(n) | inject | round | tok/s (E) | vs 15.8 |
|---|---|---|---|---|---|---|
| current kernels, load ~4, n=9 | 262-315 ms | 76-93 ms | 6 ms | 344-414 ms | 14-17 (5.75) | **0.9-1.06×** |
| current kernels, load ~4, n=5 | ~160-190 ms | 50 ms | 4 ms | 214-244 ms | 19-21 (4.6) | **1.2-1.35×** |
| current kernels, contended, n=9 | 480-710 ms | 150-270 ms | 12 ms | 0.65-0.99 s | 6-9 (5.75) | **0.4-0.6× (loss)** |
| optimized GEMM (2×) n=9 | 130-155 ms | 45-55 ms | 6 ms | 180-215 ms | 27-32 (5.75) | **1.7-2.0×** |
| optimized GEMM (2×) n=5, E~4.6 | 80-95 ms | 25-30 ms | 4 ms | 110-130 ms | 35-42 (4.6) | **2.2-2.6×** |
| optimistic (GEMM 2.5-3×, len ~7) | 80-100 ms | 30-40 ms | 6 ms | 120-145 ms | 48-58 (7.0) | 3.0-3.7× |

**Full 9-token blocks with the current kernels are roughly break-even (0.9-1.1×) at
best and a loss under CPU contention**: the target verify forward is compute-bound at
t=10 (~30 GFLOP) while plain decode is bandwidth-bound. A shorter block (n=5) already
helps (~1.2-1.35×) because verify + draft compute scale with block width while
acceptance is front-loaded. Levers, in order of impact:

1. **Batched GEMM efficiency** (both target verify and draft LM head):
   * Q6_K multi-row kernel (8-row accumulators like the lead's Q4_K
     `dot_q4k_row_q8_8t`); the LM head is [128000, 2048] Q6_K and costs 62-115 ms at
     t=9/10 vs 15.7 ms at t=1. Target verify LM head (10 rows) and draft LM head (9 rows)
     are the single biggest kernels.
   * Q4_K 8-t kernel already exists for `dot_q4k_row_q8_8t`; check 8 threads vs 4 and
     thread pinning; measured int8 GEMM ≈ 44 GFLOP/s under load vs AVX2 potential
     ~200-300 GFLOP/s on 4 cores — large headroom (tile 2 weight rows × 8 t rows, avoid
     per-call `XQuant` rebuilds, avoid per-row `f32` converts).
   * Avoid `Mat::matmul` t=1 fallback to `matvec` re-quantizing per call for tiny mats;
     keep buffers allocated (currently each matmul allocates `wrow`/outputs).
2. **Tune draft length `n` (start 4-6 instead of 9).** Costs scale roughly linearly in
   `t` for verify and draft (LM head rows, block tokens), acceptance is front-loaded.
   With per-position acceptance ~0.86 (to match E=4.75 at n=9): n=5 gives
   E[acc]+1 ≈ 4.6 with ~0.58× round cost → ~1.35× better tok/s than n=9. Measure
   acceptance per position with `BRR_DRAFT_PROF`/stats and pick per-model best; DSpark
   confidence head can truncate low-confidence blocks before verify (`p_min`).
3. **Reduce fixed draft overhead**: Markov chain = 9 sequential `markov_w2` matvecs
   (18.4 MB each → 166 MB traffic, 13-24 ms); argmax over 128000 can be fused with the
   bias add; confidence only if truncating (skip dot otherwise); LM head only on slots
   that survive confidence truncation (`draft()` currently computes all n; a
   `n_draft`-limited call or early confidence stop is easy).
4. **Draft attention**: at cap=4096 each layer does `n × 16 × (ctx+block) × 128` MACs
   in f32; negligible at short context, at 4096 ctx ≈ 5×9×16×4096×128×2 ≈ 0.75 GFLOP
   per pass (~10-20 ms). Window cap to 4096 (acceptance floor), vectorize later if needed.
5. **Acceptance**: depends on prompt type (chat/reasoning vs code/copy). Observed 0.655
   for a Q4_K_M target on a reasoning prompt. Measure `accepted`, `n_verif_steps` in the
   engine stats; consider disabling spec on prompts where acceptance is poor.

Memory: drafter weights 199.5 MB (of which Markov 36.9 MB, fc 11.8 MB, 5 layers
148.6 MB) + shared LM head read 215 MB (no extra RAM: target's `token_embd`). Draft KV
cache f32 = 5 layers × 2 × 4 kv × 128 hd × 4 B × cap = 20 KB/pos → 84 MB at cap=4096,
1.3 MB at 64. Verify logits buffer `[10, 128000]` f32 = 5.1 MB; taps 0.4 MB/10 rows;
base logits in draft 4.6 MB.

---

## 6. `src/draft.rs` status

Implemented (self-contained, std-only + `crate::{gguf,kernels,pool,quant}`):
* `DraftConfig::from_gguf` with strict validation and explicit rejection of unsupported
  DSpark variants (`joint_proj`, `markov_ctx_*`, `mask_embd`, `d2t`, `has_markov_context`,
  causal attention, partial RoPE, qwen-MoE etc.).
* Loader for F32/BF16/F16 vectors and F32/Q4_K/Q6_K matrices; optional `fc_norm`,
  `markov_w2.bias` handled.
* `inject`: batched feature fusion (`fc` → `enc.output_norm`) + per-layer `wk`/`wv` →
  per-head `k_norm` + NeoX RoPE at absolute position → ring KV cache (`cap = max_seq`).
* `draft`: block embeddings from shared target `token_embd`; 5-layer forward with GQA,
  q/k RMSNorm, full NeoX RoPE, non-causal attention over context + block, SwiGLU FFN;
  shared LM head on draft-yielding slots; greedy Markov chain; confidence head.
  Supports `sample_from_anchor` true/false. `fast_gemm` switch: `Mat::matmul` int8 path
  (default) vs exact-f32 reference path. `BRR_DRAFT_PROF=1` prints phase timings.
* `greedy_verify(draft, target_next) -> (accepted, ids)`, unit tests for verify, RoPE
  formula, RMSNorm, and gated real-GGUF integration test
  (`BRR_DSPARK_GGUF=... BRR_TARGET_GGUF=... cargo test --release real_gguf -- --nocapture`).

Tests run on Che (isolated crate copy at `/tmp/opencode/drafttest`, current workspace
sources for gguf/quant/kernels/pool):
* `cargo test --release`: 4/4 pass (unit + real-GGUF smoke).
* Real-GGUF smoke (3 synthetic context rows, anchor 42 at pos 3, n=9): 9 tokens,
  confidences in [0.29, 0.52]; fast vs f32-reference agree **9/9** tokens, max |Δconf|
  0.0246; deterministic second pass identical; `ctx_len` unchanged by drafting;
  append/truncate/error paths pass. Draft pass 85-93 ms (load ~3.5) / 144-159 ms
  (load ~6-9), 4 threads; n=5 pass ≈ 50 ms.
* Not yet validated end-to-end against llama.cpp draft tokens on a real prompt (needs
  target taps from brr's own forward; oracle would be llama.cpp debug logs). Numerical
  validation so far: tensor mapping/RoPE/normalization checked line-by-line against
  `dflash.cpp`/`dspark.cpp`/`conversion/qwen.py`; fast-vs-exact agreement on the real
  weights.

Known limitations / follow-ups for lead:
* Greedy only (no draft distributions / rejection sampling; no confidence truncation
  inside `draft()` — caller can use `conf` to truncate, or add `n_draft` cap; partial
  blocks with `n_draft < 9` are supported and produce attention over only `n_draft`
  block tokens, which is exactly llama.cpp's `n_block_tokens = n_max` behavior).
* Only the Q4_K_M LFM3-VL-2B-DSpark layout (base `dflash` backbone, Q4_K/Q6_K/F32/BF16,
  no `d2t`, no `mask_embd`, no rnn head, no qwen-MoE/DSV4 backbones). Fails loudly
  otherwise.
* `truncate()` is only safe for rolling back the most recent `inject` when the ring
  wrapped (integration loop should never need it: inject only accepted rows after
  verification); with `cap >= max_seq` it is always safe.
* `MatData::Q4K` rows use the packed 160-byte block layout (`Q4_K_PACKED_BYTES`) from
  the current `quant.rs`; if that layout changes, update `dequant_row_into` (the int8
  matmul path goes through `Mat::matmul` and is unaffected).
* `draft()` currently materializes `base` logits `[n_draft, 128000]` and runs the full
  LM head for all `n_draft` slots before the Markov chain; a confidence-first pass
  (compute slot 0 logits + conf, decide whether to continue) could save work when
  truncating.

Next steps:
1. Lead: add `pub mod draft;` to `lib.rs`, `token_embd()` accessor, tap capture +
   all-row LM head + conv snapshot/rollback in `model.rs`, wire the loop from §4.3.
2. Add acceptance/round stats (`accepted`, `n`, `t_verify`, `t_draft`, `t_inject`).
3. Optimize batched GEMM (Q6_K multi-t kernel first) and sweep `n ∈ {3,4,5,6,7,9}` with
   `p_min` confidence truncation on a few prompts; pick per-mode defaults.
4. Validate greedy outputs vs baseline and acceptance vs llama.cpp on 2-3 prompts
   (chat, code, copy).

## Wave-4 drafter-loop overhead pass (negative result, reverted)

Profile first (`BRR_DRAFT_PROF=1`, spec mode, 4 threads, counting prompt, baseline
`brr_finalw3`): one `draft()` pass (n=5) ≈ 45 ms = backbone layers ≈20 ms +
shared LM head ≈16 ms + Markov chain ≈7 ms (≈1.3 ms/slot: 18 MB Q4_K `markov_w2`
stream + argmax scan). Markov is ~15% of the draft pass, which is ~40% of a spec
round, so the whole Markov loop is ~6% of spec decode time; only an exact
slot-skipping win there can matter.

Tried (then reverted, see measurements): confidence-first early exit in the Markov
loop. `conf[k]` depends only on `markov_w1[prev]` and the final hidden state, not
on slot k's bias/argmax, so compute it before the matvec; for `k >= 1` with
`cf < pmin` the caller (`SpecGen::step`, `take_while(cf >= pmin).max(1)`) always
truncates that token, so skip its matvec+argmax and break without pushing it.
Also bundled: `OnceLock`-cached `BRR_W6` (in `matmul_many_rows`) and
`BRR_DRAFT_PROF` env checks (scrutiny: the only `env::set_var` in `src/` is a
kernels test setting `BRR_NO_GEMM8X8`; nothing changes these two vars mid-process,
so caching was safe, but worth only microseconds per pass).

Exactness (verified before reverting): `cargo test --release --lib` 157 passed
incl. `real_gguf_dspark_smoke` with new assertions that pmin>0 results are exact
prefixes of the pmin=0 run (tokens and confs bit-equal); end-to-end spec parity
vs `brr_final6` on count+math × pmin∈{0, 0.5}: `generated_ids` identical and
`[brr] spec:` rounds/drafted/accepted identical in all 4 cases.

Interleaved same-window A/B vs `brr_finalw3` (4 rounds each, alternating order,
medians, 4 threads) showed **no consistent win**, so the change was reverted
rather than shipped as noise:

| prompt | pmin | base tok/s | cand tok/s | Δ |
|---|---|---|---|---|
| count | 0 | 30.96 | 31.60 | +2.04% |
| count | 0.5 | 30.40 | 30.77 | +1.22% |
| math | 0 | 21.41 | 20.86 | −2.60% |
| math | 0.5 | 21.30 | 20.69 | −2.87% |

Why so small: the mechanism only fires when the chain breaks at k≥1 — 0/20 rounds
on counting (confidences stay ≥0.5 within the adaptive draft length), and 5/30
rounds on math at pmin=0.5 (drafted 90 vs 95). Each firing saves exactly one
matvec+argmax (~1.3 ms; the baseline already breaks after the truncated slot), so
the expected decode saving is ≈0.1% where it triggers at all — under the ±2–3%
same-window noise seen above. At the default pmin=0 it never fires.

Other loop overheads considered and rejected without prototyping, by arithmetic:
prev-repeat bias caching (counting cycle `20,229,26,...` has no consecutive
repeats; prose repeats are rarer still — expected hit rate ≈0); lazy per-slot LM
head after a confidence break (re-streams the ~147 MB head per slot vs once for
the batched GEMM — loses unless the chain almost always stops at slot 1);
`inject()`'s `g.to_vec()` copy (≤48 KB/round vs an ~11 MB `fc` stream).
Fused Markov matvec+argmax remains avoided (measured +6% regression in earlier
waves). Conclusion: no measurable exact win remains in the Markov-loop overheads;
the draft pass cost is dominated by the (amortized, batched) backbone+LM-head
weight streams, and draft-length waste is already handled by the caller's adaptive
`ds_n` and the existing post-push confidence break.
