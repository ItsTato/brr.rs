# Audit-200 synthesis — implementation record

137 of 200 audits landed (all 100 Muse + 37 DeepSeek); the remaining 63
DeepSeek audits were not launched per owner instruction to stop the swarm
and start implementing. Reports are in this directory (`NNN.md`).

Implemented (each batch built/tested under flock, parity-checked vs
`/tmp/opencode/brr_final6`, committed and pushed to `origin/edge`):

- A1 (`f3b9d0b`): disabled-pool `run()` covers all worker indices;
  dedicated flat-only `XQuant::new_q6e` (dead group-major transposes
  removed from the default Q6E path); `gemm_panel_tiles` sizing for
  W6/Q6E GEMMs; Q4_K quantizer preserves `mn` on constant-negative
  zero-range groups (scalar+AVX2, regression test); penalty-aware
  verify skips the discarded `argmax_all` scan.
- A2 (`24dff89`): value-parsed env booleans (`BRR_W6=0` no longer
  enables W6) across kernels/vision/OpenCL gates; prefix cache isolated
  from image admissions (no hit, no capture — silent wrong-image bug);
  OpenCL exact `clSetKernelArg` sizes, no fast-relaxed-math, GPU opt-in
  (`BRR_GPU=1`) until bitwise-proven; lookup chain-walk budget + index
  release on disable + miss-gate fix; `serve --image` no longer loads a
  second unused encoder.
- B1 (`897098d`): pool-parallel KV compact/scatter/clone in prefix
  capture/restore and `SeqState::clone_from_model`; capture dedup-check
  before copying and no-copy budget pre-check at the serve capture site.
- B2 (`6126c68`): incremental sampler penalty tally (delta on
  append-only contexts, exact-recount fallback) — removes the
  O(context) recount per token/verify row.
- B3 (`2e08057`): quantize+ActB fill fused into one pool region for the
  8x8/Q6 GEMM activation builders (byte-identical, guarded by existing
  equality tests).
- B4 (`28104d9`): `/v1/completions` submit-all for multi-choice
  (scheduler-batched) with per-choice seed derivation.
- B5 (`84676cc`): API images encoded on connection threads (shared
  `Arc<VisionEncoder>`), not the scheduler thread; `--threads` applied
  to the serve encoder.
- B6 (`e9138cf`): finished-sequence KV retention — multi-turn chats
  prefill only the new suffix (verified: 22/39-token hit on turn 2).
- B7 (`774fb59`): `BRR_HEAD_FP`/`BRR_NO_OVERLAP` value-aware.
- B8 (`e58d6a8`): tokenizer thread-local encode scratch, small-n stack
  BPE, predecoded decode arena + move-based UTF-8 conversion.
- B9 (`ef61c39`): vision parallel regions on a thread-local persistent
  pool instead of per-region scoped-thread spawns.
- B10 (`3786d82`): per-block attention score stride (long-context
  cache locality), LPT plan built once per forward per layer kind,
  per-forward env-toggle resolution.

Measured (interleaved same-window A/B vs `brr_final6`, wave-4):
short prefill 53 → 58 tok/s (+9%), long (2001 tok) prefill
37.7 → 41.0 tok/s (+9%), single-stream decode unchanged (~17.0, DRAM
bound), bench-batch aggregate unchanged (~37.5). Per-batch measures are
in the commit messages.

Measured negative: parallelizing embed/RoPE + shortconv across
sequences in `forward_batch_step` was ~3–4% *slower* at seqs=4
(barriers > serial savings) — implemented, measured, reverted (not in
tree).

Key decisions / deferred:

- Lossless Q6_K LM head (58/96/184): measured decode 15.9 vs 17.0 tok/s
  (−6.5%) and greedy divergence from the Q4-head baseline. Default
  kept Q4_K (parity contract + speed goal); raw-head opt-in remains
  `BRR_HEAD_FP=1` (now value-aware). Owner decision if fidelity should
  override.
- Batched/spec-verify vs `decode_one` accumulation parity (82/86/94):
  documented divergence exists (ambient W8 readiness, t>1 kernels);
  unification is a deliberate numerics change needing its own
  measurement cycle — not shipped here.
- Sliding-attention chunk-size dependence on long prefills
  (065/067/085/185): known, oracle decision required; unchanged.
- Big structural routes not attempted this pass: multi-phase pool
  sessions (197), ragged mixed prefill+decode (186), paged prefix
  cache (187), serve-side speculative drafting (195/194), FFN mega-tile
  fusion (185), BF16-direct mmproj packing (load is ~1.2 s of a ~5 s
  image run; encode dominates), lock-free pool barrier (017,
  unmeasured, concurrency risk).
- 63 unlanded DeepSeek audits (listed in the swarm log) can be resumed
  later with the same briefs; grids are in the reports' titles.
