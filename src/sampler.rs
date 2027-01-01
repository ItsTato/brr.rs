//! CPU token sampling for the brr inference engine.
//!
//! [`Sampler`] turns a vector of logits into a token id. It implements the
//! standard llama.cpp / Hugging Face style pipeline:
//!
//! 1. **Penalties** on tokens that occur in the supplied `context`:
//!    repetition penalty (multiplicative, applied once per distinct token),
//!    then presence penalty (subtracted once) and frequency penalty
//!    (subtracted per occurrence). Penalties are applied in greedy mode too.
//! 2. **Greedy shortcut**: if [`SamplerConfig::greedy`] is set, or the
//!    temperature is `<= 0` or non-finite (NaN / +/-inf), return
//!    [`argmax`] of the penalized logits.
//! 3. **Temperature** scaling (`logit / temperature`, in place).
//! 4. **Top-k** truncation (`top_k == 0` or `top_k >= vocab` disables it;
//!    `top_k == 1` is pure argmax).
//! 5. **Top-p** (nucleus) truncation on the softmax probabilities of the
//!    top-k survivors. `top_p >= 1.0` disables it; `top_p <= 0` keeps only
//!    the most likely token. The token that crosses `top_p` is kept.
//! 6. **Min-p** truncation: drop tokens whose probability is below
//!    `min_p * p_max`. `min_p <= 0` disables it; `min_p >= 1` keeps only
//!    the most likely token(s).
//! 7. **Softmax** over the survivors and one draw from a deterministic PRNG.
//!
//! Recommended LFM3-VL-2B settings (from the checkpoint's
//! `generation_config.json`, the `general.sampling.*` keys in the GGUF and
//! the model card: `--temp 0.1 --top-k 50 --top-p 1.0 --min-p 0.0
//! --repeat-penalty 1.1`) are the values of [`SamplerConfig::default`].
//!
//! # Determinism
//!
//! The PRNG is SplitMix64. Given the same configuration, the same sequence
//! of `(logits, context)` calls produces the same samples. The PRNG is only
//! advanced when a random draw actually happens: greedy calls, a single
//! surviving candidate (`top_k == 1`, `top_p == 0`, ...), empty logits and
//! degenerate all-`-inf` guard paths do **not** consume randomness.
//!
//! # Degenerate inputs
//!
//! * Empty `logits` returns token `0`.
//! * `NaN` and `-inf` logits are treated as impossible tokens and ignored
//!   when sampling. If nothing finite remains, `sample` returns
//!   [`argmax`] of the logits (`0` for empty / all-`-inf` / all-`NaN`).
//! * `+inf` logits are handled deterministically: the lowest-index `+inf`
//!   token wins (also when scaling by a tiny temperature overflows).
//! * Out-of-range context token ids are ignored (never panic).

use std::cmp::Ordering;

/// Fallback token id returned for empty logits and degenerate all-`-inf` /
/// all-`NaN` inputs.
const EMPTY_TOKEN: u32 = 0;

/// Deterministic 64-bit PRNG (SplitMix64 by Steele, Lea & Flood).
///
/// Chosen because it is tiny, has no bad seeds (every `u64` is a valid seed,
/// including `0`), passes BigCrush and produces identical streams on every
/// platform using only wrapping integer arithmetic.
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    /// Reset the stream to `seed` (the next value is SplitMix64(seed)).
    #[inline]
    fn reseed(&mut self, seed: u64) {
        self.state = seed;
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform floating-point value in `[0, 1)` with 53 bits of precision.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        // 2^53 = 9_007_199_254_740_992
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Sampling hyper-parameters.
///
/// The fields are public so callers can tweak or replace the whole config.
/// Construct with `..Default::default()` for the recommended LFM3-VL values.
///
/// Field semantics:
/// * `temperature`: softmax temperature. `<= 0` or non-finite means greedy.
/// * `top_k`: keep only the `k` most likely tokens; `0` disables top-k.
/// * `top_p`: nucleus threshold in `(0, 1]`; `>= 1.0` disables top-p, `<= 0`
///   keeps only the top token. `NaN` disables it.
/// * `min_p`: minimum probability relative to the top token; `0` disables it.
/// * `repetition_penalty`: `> 1.0` discourages tokens in the context
///   (positive logits are divided, negative logits are multiplied). Values
///   `<= 0`, `1.0`, or non-finite disable it.
/// * `presence_penalty`: subtracted once from the logit of every token that
///   occurs in the context (OpenAI convention; `0` disables).
/// * `frequency_penalty`: subtracted from the logit once per occurrence in
///   the context (OpenAI convention; `0` disables).
/// * `seed`: seed for the deterministic SplitMix64 PRNG.
/// * `greedy`: force argmax even when `temperature > 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub greedy: bool,
}

impl Default for SamplerConfig {
    /// LFM3-VL-2B recommended defaults: temperature 0.1, top-k 50, top-p 1.0,
    /// min-p 0.0, repetition penalty 1.1, no additive penalties, seed 0,
    /// sampling (non-greedy) mode.
    fn default() -> Self {
        SamplerConfig {
            temperature: 0.1,
            top_k: 50,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            greedy: false,
        }
    }
}

/// Index of the largest logit. Ties go to the lowest index; `NaN` entries are
/// skipped. Returns `0` for an empty slice or when no entry compares greater
/// than `-inf` (e.g. all `-inf` or all `NaN`).
#[inline]
pub fn argmax(logits: &[f32]) -> u32 {
    // Four independent lane maxima break the single compare-and-select chain
    // of the scalar scan; the final reduction picks the lowest index among
    // the lanes achieving the maximum value, which is exactly the scalar
    // first-maximum semantics (NaN entries never update a lane, and a lane
    // only updates on a strictly greater value, so each lane holds its own
    // first maximum). The tail (< 4 entries, all past every chunk index) is
    // folded into lane 0 with `>`, preserving first-maximum order.
    let (mut v0, mut i0) = (f32::NEG_INFINITY, 0usize);
    let (mut v1, mut i1) = (f32::NEG_INFINITY, 1usize);
    let (mut v2, mut i2) = (f32::NEG_INFINITY, 2usize);
    let (mut v3, mut i3) = (f32::NEG_INFINITY, 3usize);
    let mut chunks = logits.chunks_exact(4);
    for (ci, c) in chunks.by_ref().enumerate() {
        let b = ci * 4;
        if c[0] > v0 {
            v0 = c[0];
            i0 = b;
        }
        if c[1] > v1 {
            v1 = c[1];
            i1 = b + 1;
        }
        if c[2] > v2 {
            v2 = c[2];
            i2 = b + 2;
        }
        if c[3] > v3 {
            v3 = c[3];
            i3 = b + 3;
        }
    }
    let rem_start = logits.len() - chunks.remainder().len();
    for (off, &v) in chunks.remainder().iter().enumerate() {
        if v > v0 {
            v0 = v;
            i0 = rem_start + off;
        }
    }
    let mut best_val = v0;
    let mut best = i0;
    if v1 > best_val || (v1 == best_val && i1 < best) {
        best_val = v1;
        best = i1;
    }
    if v2 > best_val || (v2 == best_val && i2 < best) {
        best_val = v2;
        best = i2;
    }
    if v3 > best_val || (v3 == best_val && i3 < best) {
        best = i3;
    }
    best as u32
}

/// True when `a` sorts after `b` in the descending-logit / ascending-token
/// order used for sampling candidates.
#[inline]
fn topk_worse(a: &(u32, f32), b: &(u32, f32)) -> bool {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)) == Ordering::Greater
}

/// Sift the entry at `i` down until every child is better than its parent
/// (worst entry at the root).
fn topk_sift_down(heap: &mut [(u32, f32)], mut i: usize) {
    let n = heap.len();
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut worst = i;
        if l < n && topk_worse(&heap[l], &heap[worst]) {
            worst = l;
        }
        if r < n && topk_worse(&heap[r], &heap[worst]) {
            worst = r;
        }
        if worst == i {
            break;
        }
        heap.swap(i, worst);
        i = worst;
    }
}

/// Heapify so the worst survivor sits at the root.
fn topk_heapify(heap: &mut [(u32, f32)]) {
    if heap.len() < 2 {
        return;
    }
    for i in (0..heap.len() / 2).rev() {
        topk_sift_down(heap, i);
    }
}

/// Token sampler with reusable scratch buffers and a deterministic PRNG.
///
/// The sampler itself keeps no token history: penalties are always derived
/// from the `context` slice handed to [`Sampler::sample`], which must be the
/// full sequence of tokens the model has seen (prompt + generated so far,
/// e.g. `prompt_ids ++ generated_ids`). Because of that, `sample` is a pure
/// function of `(config, rng state, logits, context)` and is easy to test.
#[derive(Clone, Debug)]
pub struct Sampler {
    config: SamplerConfig,
    rng: Rng,
    /// Occurrence counts for the tokens touched by the current context.
    /// Dense for O(1) lookups with a vocab of 128k (512 KiB), cleared through
    /// `touched` so a call costs O(context + distinct tokens), not O(vocab).
    /// Retained across calls: contexts grow append-only in every caller,
    /// so each call only tallies the delta (see `pen_history`).
    counts: Vec<u32>,
    touched: Vec<u32>,
    /// Last context tallied into `counts` and the vocab it was tallied
    /// against; a new context extends it (delta tally) or mismatches
    /// (full recount).
    pen_history: Vec<u32>,
    pen_vocab: usize,
    /// `(token id, scaled logit)` candidates for the current draw, ordered by
    /// descending logit (ties: ascending token id) after sorting.
    candidates: Vec<(u32, f32)>,
    /// Bounded top-k heap (root = worst survivor) for the common sampling
    /// path; holds at most `top_k` entries and is reused across calls.
    topk_heap: Vec<(u32, f32)>,
    /// Softmax probabilities parallel to `candidates[..keep]`.
    probs: Vec<f32>,
    /// Reusable row buffer for speculative greedy verification.
    verify_scratch: Vec<f32>,
}

impl Sampler {
    /// Create a sampler from `config`. No allocation happens until the first
    /// call to [`Sampler::sample`]; buffers then grow to the vocabulary size
    /// once and are reused for every subsequent token.
    pub fn new(config: SamplerConfig) -> Self {
        let rng = Rng::new(config.seed);
        Sampler {
            config,
            rng,
            counts: Vec::new(),
            touched: Vec::new(),
            pen_history: Vec::new(),
            pen_vocab: 0,
            candidates: Vec::new(),
            topk_heap: Vec::new(),
            probs: Vec::new(),
            verify_scratch: Vec::new(),
        }
    }

    /// The active configuration.
    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Whether the configured penalties can change greedy argmax (same
    /// enable conditions as [`Sampler::apply_penalties`]).
    pub fn greedy_penalties_active(&self) -> bool {
        let c = &self.config;
        let rep = c.repetition_penalty;
        let rep_on = rep.is_finite() && rep > 0.0 && rep != 1.0;
        let freq_on = c.frequency_penalty.is_finite() && c.frequency_penalty != 0.0;
        let pres_on = c.presence_penalty.is_finite() && c.presence_penalty != 0.0;
        rep_on || freq_on || pres_on
    }

    /// Exact greedy verification of a speculative draft for arbitrary
    /// repetition/presence/frequency penalties.
    ///
    /// `logits_rows` holds `draft.len() + 1` contiguous raw target logits
    /// rows of `vocab` entries: row `r` is the model output after `history`
    /// followed by `draft[..r]` (so row 0 is the anchor row). Each row is
    /// evaluated with the same greedy sampling rule as [`Sampler::sample`]
    /// (penalties applied against the full token history through that row,
    /// then argmax). Returns `(accepted, ids)` with the same contract as
    /// `draft::greedy_verify`: `accepted` leading drafts that match, then
    /// the target's own next token (bonus or correction); `ids.len() ==
    /// accepted + 1`. This is identical to sampling the rows sequentially
    /// with a fresh sampler state and accepts a draft prefix only while it
    /// matches the true greedy trajectory.
    pub fn greedy_verify_rows(&mut self, logits_rows: &[f32], draft: &[u32], history: &[u32]) -> (usize, Vec<u32>) {
        let rows = draft.len() + 1;
        assert!(rows > 0 && logits_rows.len() % rows == 0, "greedy_verify_rows: bad row layout");
        let vocab = logits_rows.len() / rows;
        let greedy = self.config.greedy
            || !(self.config.temperature > 0.0)
            || !self.config.temperature.is_finite();
        assert!(greedy, "greedy_verify_rows requires greedy sampling");
        let mut accepted = 0usize;
        let mut ids = Vec::with_capacity(rows);
        if !self.greedy_penalties_active() {
            for r in 0..rows {
                let tok = argmax(&logits_rows[r * vocab..(r + 1) * vocab]);
                ids.push(tok);
                if r < draft.len() && tok == draft[r] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            return (accepted, ids);
        }
        let mut ctx: Vec<u32> = Vec::with_capacity(history.len() + draft.len());
        ctx.extend_from_slice(history);
        let mut scratch = std::mem::take(&mut self.verify_scratch);
        scratch.resize(vocab, 0.0);
        for r in 0..rows {
            let row = &logits_rows[r * vocab..(r + 1) * vocab];
            scratch.copy_from_slice(row);
            let tok = self.sample(&mut scratch, &ctx);
            ids.push(tok);
            if r < draft.len() && tok == draft[r] {
                accepted += 1;
                ctx.push(tok);
            } else {
                break;
            }
        }
        self.verify_scratch = scratch;
        (accepted, ids)
    }

    /// Replace the configuration. The PRNG is re-seeded from the new
    /// `config.seed` (equivalent to calling [`Sampler::reset`]).
    pub fn set_config(&mut self, config: SamplerConfig) {
        self.config = config;
        self.reset();
    }

    /// Restore the initial sampling state: re-seed the PRNG from
    /// `config.seed` and drop any scratch counts. The configuration is not
    /// changed. After `reset`, replaying the same sequence of `sample` calls
    /// yields the same tokens as a freshly constructed sampler.
    pub fn reset(&mut self) {
        self.rng.reseed(self.config.seed);
        for &tok in &self.touched {
            let idx = tok as usize;
            if let Some(c) = self.counts.get_mut(idx) {
                *c = 0;
            }
        }
        self.touched.clear();
        self.pen_history.clear();
        self.pen_vocab = 0;
    }

    /// Apply repetition, presence and frequency penalties in place to the
    /// logits of tokens present in `context`.
    fn apply_penalties(&mut self, logits: &mut [f32], context: &[u32]) {
        let rep = self.config.repetition_penalty;
        let freq = self.config.frequency_penalty;
        let pres = self.config.presence_penalty;

        let rep_on = rep.is_finite() && rep > 0.0 && rep != 1.0;
        let freq_on = freq.is_finite() && freq != 0.0;
        let pres_on = pres.is_finite() && pres != 0.0;

        let vocab = logits.len();
        if context.is_empty() || vocab == 0 || (!rep_on && !freq_on && !pres_on) {
            return;
        }

        if self.counts.len() < vocab {
            self.counts.resize(vocab, 0);
        }

        // Tally occurrences, remembering the first time each token is seen.
        // Incremental: when the new context extends the last tallied one
        // (append-only growth in every caller) at the same vocab, only
        // the delta is tallied — integer counts make this exactly
        // equivalent to a full recount. Any mismatch (rollback, new
        // prompt, vocab change) falls back to a full recount.
        let extend = vocab == self.pen_vocab
            && context.len() >= self.pen_history.len()
            && context.starts_with(&self.pen_history);
        let tally_from = if extend {
            self.pen_history.len()
        } else {
            for &tok in &self.touched {
                self.counts[tok as usize] = 0;
            }
            self.touched.clear();
            0
        };
        for &tok in &context[tally_from..] {
            let idx = tok as usize;
            if idx < vocab {
                let c = &mut self.counts[idx];
                if *c == 0 {
                    self.touched.push(tok);
                }
                *c = c.saturating_add(1);
            }
        }
        self.pen_vocab = vocab;
        self.pen_history.clear();
        self.pen_history.extend_from_slice(context);

        for &tok in &self.touched {
            let idx = tok as usize;
            let count = self.counts[idx];
            let logit = &mut logits[idx];
            // Non-finite logits (-inf, +inf, NaN) cannot be scaled meaningfully
            // and are left untouched so the later guards still see them.
            if logit.is_finite() {
                if rep_on {
                    // llama.cpp / HF RepetitionPenaltyLogitsProcessor convention:
                    // positive logits are divided, negative logits multiplied.
                    if *logit > 0.0 {
                        *logit /= rep;
                    } else {
                        *logit *= rep;
                    }
                }
                if pres_on {
                    *logit -= pres;
                }
                if freq_on {
                    *logit -= freq * count as f32;
                }
            }
        }
        // counts/touched are retained: the next call tallies only the
        // context delta (see above) instead of recounting from scratch.
    }

    /// Sample a token id from `logits`.
    ///
    /// * `logits` are modified in place: penalties are applied, and (unless
    ///   the greedy path is taken) the logits are divided by `temperature`.
    ///   Pass a copy if the raw logits are needed afterwards.
    /// * `context` is the full token history (prompt + generated tokens so
    ///   far) used for the penalties. Token ids `>= logits.len()` are ignored.
    /// * The PRNG advances only when an actual random choice among two or
    ///   more candidates is made.
    pub fn sample(&mut self, logits: &mut [f32], context: &[u32]) -> u32 {
        let n = logits.len();
        if n == 0 {
            return EMPTY_TOKEN;
        }

        self.apply_penalties(logits, context);

        // Greedy: forced flag, temperature <= 0, or non-finite temperature.
        let temp = self.config.temperature;
        if self.config.greedy || !(temp > 0.0) || !temp.is_finite() {
            return argmax(logits);
        }

        // Scale by temperature in place and retain only the top-k survivors.
        //
        // Sort descending by logit, ties broken by ascending token id. The
        // index tie-break makes the order total and therefore the selection
        // and sampling fully deterministic.
        let order = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        let top_k = self.config.top_k;
        // Common case (`1 <= top_k <= 1024`): a bounded heap whose root is the
        // worst survivor, so the scan costs one compare against the current
        // threshold per entry instead of materializing a candidate pair for
        // every vocabulary entry and selecting over all of them. Membership is
        // exact: the scan runs in ascending token id, so an entry displaces
        // the root iff its scaled logit is strictly greater (an equal logit
        // loses the id tie-break against every current survivor). top_k == 0
        // (disabled) and very large top_k keep the collect-then-select path.
        const TOPK_BOUNDED_MAX: usize = 1024;
        self.candidates.clear();
        let mut max_scaled = f32::NEG_INFINITY;
        if top_k >= 1 && top_k <= TOPK_BOUNDED_MAX {
            let heap = &mut self.topk_heap;
            heap.clear();
            let mut valid = 0usize;
            let mut first_valid = 0u32;
            let mut first_inf: Option<u32> = None;
            let mut worst_val = f32::INFINITY;
            for (i, v) in logits.iter_mut().enumerate() {
                let x = *v;
                if x.is_nan() || x == f32::NEG_INFINITY {
                    continue;
                }
                let scaled = x / temp;
                *v = scaled;
                if scaled.is_nan() {
                    continue;
                }
                if valid == 0 {
                    first_valid = i as u32;
                }
                valid += 1;
                if scaled > max_scaled {
                    max_scaled = scaled;
                    if scaled == f32::INFINITY && first_inf.is_none() {
                        first_inf = Some(i as u32);
                    }
                }
                if first_inf.is_some() {
                    continue;
                }
                if heap.len() < top_k {
                    heap.push((i as u32, scaled));
                    if heap.len() == top_k {
                        topk_heapify(heap);
                        worst_val = heap[0].1;
                    }
                } else if scaled > worst_val {
                    heap[0] = (i as u32, scaled);
                    topk_sift_down(heap, 0);
                    worst_val = heap[0].1;
                }
            }

            // Guard: every logit was -inf or NaN.
            if valid == 0 {
                return EMPTY_TOKEN;
            }
            // Guard: at least one +inf (possibly produced by overflow). The
            // lowest token id among the +inf candidates wins: it is recorded
            // the first time the running maximum reaches +inf, and every
            // logit has still been scaled in place above.
            if let Some(idx) = first_inf {
                return idx;
            }
            // Guard: every candidate underflowed to -inf (tiny temperature on
            // very negative logits). They are all tied; return the lowest id.
            if max_scaled == f32::NEG_INFINITY {
                return first_valid;
            }
            // The heap holds exactly the top-min(top_k, valid) entries under
            // the total order; sorting them yields the same survivor list as
            // collect-then-select (ids are unique, so the order is total).
            self.candidates.append(heap);
            self.candidates.sort_unstable_by(order);
        } else {
            for (i, v) in logits.iter_mut().enumerate() {
                let x = *v;
                if x.is_nan() || x == f32::NEG_INFINITY {
                    continue;
                }
                let scaled = x / temp;
                *v = scaled;
                if scaled.is_nan() {
                    continue;
                }
                if scaled > max_scaled {
                    max_scaled = scaled;
                }
                self.candidates.push((i as u32, scaled));
            }

            // Guard: every logit was -inf or NaN.
            if self.candidates.is_empty() {
                return EMPTY_TOKEN;
            }
            // Guard: at least one +inf (possibly produced by overflow). The
            // lowest token id among the +inf candidates wins; candidates are
            // in ascending token-id order because we scanned left to right.
            if max_scaled == f32::INFINITY {
                for &(idx, l) in &self.candidates {
                    if l == f32::INFINITY {
                        return idx;
                    }
                }
            }
            // Guard: every candidate underflowed to -inf (tiny temperature on
            // very negative logits). They are all tied; return lowest id.
            if max_scaled == f32::NEG_INFINITY {
                return self.candidates[0].0;
            }

            if top_k >= 1 && top_k < self.candidates.len() {
                // O(vocab) partial selection of the top-k, then sort only those k.
                self.candidates.select_nth_unstable_by(top_k - 1, order);
                self.candidates[..top_k].sort_unstable_by(order);
                self.candidates.truncate(top_k);
            } else {
                // top_k == 0 (disabled) or top_k >= candidates: full sort.
                self.candidates.sort_unstable_by(order);
            }
        }

        let len = self.candidates.len();
        if len == 1 {
            return self.candidates[0].0;
        }

        // Softmax over the top-k survivors. `max_scaled` is finite here: +inf
        // and all--inf cases returned above. Weights are computed in f64.
        let max = max_scaled as f64;
        self.probs.clear();
        let mut sum = 0.0f64;
        for &(_, l) in &self.candidates {
            let w = ((l as f64) - max).exp();
            sum += w;
            self.probs.push(w as f32);
        }
        // The max logit contributes exp(0) = 1, so `sum >= 1.0` always holds
        // for a finite max; this guard is purely defensive.
        if !(sum > 0.0) || !sum.is_finite() {
            return self.candidates[0].0;
        }
        for p in self.probs.iter_mut() {
            *p = (*p as f64 / sum) as f32;
        }

        // Top-p (nucleus): keep the shortest prefix (in descending probability
        // order) whose cumulative probability reaches top_p. A token i is kept
        // when the probability mass strictly before it is <= top_p; this keeps
        // the token that crosses the threshold and always keeps the first.
        let mut keep = len;
        let top_p = self.config.top_p;
        if top_p.is_finite() && top_p < 1.0 {
            let top_p = if top_p < 0.0 { 0.0 } else { top_p } as f64;
            let mut prefix = 0.0f64;
            for i in 0..len {
                if i > 0 && prefix > top_p {
                    keep = i;
                    break;
                }
                prefix += self.probs[i] as f64;
            }
        }

        // Min-p: keep tokens with p >= min_p * p_max. The most likely token is
        // always kept (min_p > 1 collapses to the top token).
        let min_p = self.config.min_p;
        if min_p > 0.0 && min_p.is_finite() {
            let threshold = min_p as f64 * self.probs[0] as f64;
            let mut m = 0usize;
            while m < keep && (self.probs[m] as f64) >= threshold {
                m += 1;
            }
            if m == 0 {
                m = 1;
            }
            if m < keep {
                keep = m;
            }
        }

        // Deterministic collapse to a single token: no RNG consumption.
        if keep <= 1 {
            return self.candidates[0].0;
        }

        // One draw. `total` is the surviving mass (1.0 up to rounding when
        // neither top-p nor min-p cut anything).
        let mut total = 0.0f64;
        for &p in &self.probs[..keep] {
            total += p as f64;
        }
        let r = self.rng.next_f64() * total;
        let mut acc = 0.0f64;
        for i in 0..keep {
            acc += self.probs[i] as f64;
            if r < acc {
                return self.candidates[i].0;
            }
        }
        // Floating-point fallback: only reachable if r lands in the last ulp.
        self.candidates[keep - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Config that samples with the given temperature and no truncation.
    fn plain(temp: f32, seed: u64) -> SamplerConfig {
        SamplerConfig {
            temperature: temp,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
            greedy: false,
        }
    }

    fn greedy_cfg() -> SamplerConfig {
        SamplerConfig {
            greedy: true,
            ..SamplerConfig::default()
        }
    }

    /// logits = ln(probs), so softmax at temperature 1 recovers `probs`.
    fn log_probs(probs: &[f32]) -> Vec<f32> {
        probs.iter().map(|p| p.ln()).collect()
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(approx(a, b, eps), "expected {a} ~= {b} (eps {eps})");
    }

    /// Count how often each token id is returned over `n` draws.
    fn hist(cfg: SamplerConfig, base_logits: &[f32], context: &[u32], n: usize) -> Vec<usize> {
        let mut s = Sampler::new(cfg);
        let mut counts = vec![0usize; base_logits.len()];
        let mut logits = vec![0.0f32; base_logits.len()];
        for _ in 0..n {
            logits.copy_from_slice(base_logits);
            let t = s.sample(&mut logits, context) as usize;
            assert!(t < counts.len(), "token {t} out of range");
            counts[t] += 1;
        }
        counts
    }

    // ---------------------------------------------------------------- defaults

    #[test]
    fn default_config_is_lfm3_recommended() {
        let c = SamplerConfig::default();
        assert_eq!(c.temperature, 0.1);
        assert_eq!(c.top_k, 50);
        assert_eq!(c.top_p, 1.0);
        assert_eq!(c.min_p, 0.0);
        assert_eq!(c.repetition_penalty, 1.1);
        assert_eq!(c.presence_penalty, 0.0);
        assert_eq!(c.frequency_penalty, 0.0);
        assert_eq!(c.seed, 0);
        assert!(!c.greedy);
    }

    // ------------------------------------------------------------------ argmax

    #[test]
    fn argmax_basic_and_ties() {
        assert_eq!(argmax(&[0.1, 0.9, 0.5]), 1);
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-5.0, -2.0, -3.0]), 1);
        // Ties go to the lowest index.
        assert_eq!(argmax(&[2.0, 2.0, 1.0]), 0);
        assert_eq!(argmax(&[1.0, 2.0, 2.0, 2.0]), 1);
        // Single token.
        assert_eq!(argmax(&[0.0]), 0);
        assert_eq!(argmax(&[-100.0]), 0);
    }

    #[test]
    fn argmax_matches_scalar_reference() {
        fn reference(logits: &[f32]) -> u32 {
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best = i;
                }
            }
            best as u32
        }
        let mut x = 0xA076_1D64_78BD_642Fu64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Quantized values force plenty of ties (incl. at lane boundaries);
        // specials exercise NaN / -inf handling. Lengths sweep the chunk and
        // remainder paths.
        let specials = [f32::NEG_INFINITY, f32::NAN, -0.0f32, 0.0];
        for len in 0..=130usize {
            for _case in 0..8 {
                let mut logits: Vec<f32> = (0..len)
                    .map(|_| {
                        let r = next();
                        if r % 7 == 0 {
                            specials[(r % specials.len() as u64) as usize]
                        } else {
                            ((r >> 40) % 5) as f32 - 2.0
                        }
                    })
                    .collect();
                if len > 3 {
                    logits[len - 1] = logits[0];
                    logits[len - 2] = f32::NAN;
                }
                assert_eq!(argmax(&logits), reference(&logits), "len {len}");
            }
        }
    }

    #[test]
    fn bounded_topk_matches_full_sort_reference() {
        // Independent reference for the plain sampling path (no penalties,
        // top_p = 1, min_p = 0, finite logits): collect every scaled logit,
        // full-sort by (logit desc, id asc), truncate to top_k, softmax in
        // f64 (probabilities rounded through f32), one SplitMix64 draw. The
        // bounded-heap selection in `sample` must reproduce it exactly,
        // including tie membership at the top_k boundary.
        fn expected(base: &[f32], temp: f32, top_k: usize, seed: u64) -> u32 {
            let mut cands: Vec<(u32, f32)> = base
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v / temp))
                .collect();
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cands.truncate(top_k.max(1));
            if cands.len() == 1 {
                return cands[0].0;
            }
            let max = cands[0].1 as f64;
            let mut sum = 0.0f64;
            let mut probs: Vec<f32> = Vec::with_capacity(cands.len());
            for &(_, l) in &cands {
                let w = (l as f64 - max).exp();
                sum += w;
                probs.push(w as f32);
            }
            for p in probs.iter_mut() {
                *p = (*p as f64 / sum) as f32;
            }
            let mut total = 0.0f64;
            for &p in &probs {
                total += p as f64;
            }
            let mut rng = Rng::new(seed);
            let r = rng.next_f64() * total;
            let mut acc = 0.0f64;
            for (i, &p) in probs.iter().enumerate() {
                acc += p as f64;
                if r < acc {
                    return cands[i].0;
                }
            }
            cands[cands.len() - 1].0
        }
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for &temp in &[0.1f32, 1.0, 2.0] {
            for &top_k in &[1usize, 2, 5, 50] {
                for case in 0..12u64 {
                    let vocab = 300usize;
                    // Quantize to a handful of distinct values so ties straddle
                    // the top_k boundary.
                    let base: Vec<f32> = (0..vocab)
                        .map(|_| ((next() >> 33) % 9) as f32 * 0.5 - 2.0)
                        .collect();
                    let seed = 1000 * case + top_k as u64;
                    let mut cfg = SamplerConfig {
                        temperature: temp,
                        top_k,
                        top_p: 1.0,
                        min_p: 0.0,
                        repetition_penalty: 1.0,
                        ..SamplerConfig::default()
                    };
                    cfg.seed = seed;
                    let mut s = Sampler::new(cfg);
                    let mut logits = base.clone();
                    let got = s.sample(&mut logits, &[]);
                    assert_eq!(got, expected(&base, temp, top_k, seed), "temp {temp} top_k {top_k} case {case}");
                    // In-place scaling is part of the contract.
                    for (i, &v) in base.iter().enumerate() {
                        assert_eq!(logits[i].to_bits(), (v / temp).to_bits(), "scaled[{i}] temp {temp}");
                    }
                }
            }
        }
    }

    #[test]
    fn argmax_degenerate_inputs() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 4]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax(&[f32::NAN, 1.0, f32::NAN]), 1);
        assert_eq!(argmax(&[1.0, f32::NAN, 2.0]), 2);
        assert_eq!(argmax(&[1.0, f32::INFINITY, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, -0.5, f32::NEG_INFINITY]), 1);
    }

    // ------------------------------------------------------------------ greedy

    #[test]
    fn greedy_flag_ignores_temperature_and_rng() {
        let logits0 = [0.2f32, 0.9, 0.4, 0.8];
        let mut s = Sampler::new(greedy_cfg());
        let mut logits = logits0;
        assert_eq!(s.sample(&mut logits, &[]), 1);
        // Logits are penalized but not temperature-scaled on the greedy path.
        assert_eq!(logits, logits0);

        // Greedy with GPU-style tie: lowest index wins.
        let mut s = Sampler::new(greedy_cfg());
        let mut logits = [1.0f32, 1.0, 2.0, 2.0];
        assert_eq!(s.sample(&mut logits, &[]), 2);
    }

    #[test]
    fn zero_negative_and_nonfinite_temperature_are_greedy() {
        for &t in &[0.0f32, -0.0, -1.0, -1e-9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut s = Sampler::new(SamplerConfig {
                temperature: t,
                seed: 99,
                ..SamplerConfig::default()
            });
            // Argmax moves between calls; every call must follow it.
            for (logits, expected) in [
                ([0.5f32, 1.5, 1.4], 1u32),
                ([0.5, 1.0, 1.2], 2),
                ([2.0, 1.0, 1.9], 0),
                ([1.0, 2.0, 3.0], 2),
            ] {
                let mut l = logits;
                assert_eq!(s.sample(&mut l, &[]), expected, "temperature {t} should be greedy");
                // Greedy does not divide logits by temperature.
                assert_eq!(l, logits);
            }
            // None of those calls consumed randomness.
            assert_eq!(s.rng.state, 99, "temperature {t} greedy path consumed RNG");
        }
    }

    #[test]
    fn greedy_paths_do_not_advance_rng() {
        // Sampler A does greedy calls first, sampler B does not. Their first
        // random draw must be identical, i.e. greedy did not consume RNG.
        let mut a = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            seed: 4242,
            ..SamplerConfig::default()
        });
        let mut b = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            seed: 4242,
            ..SamplerConfig::default()
        });
        let rng_state = |s: &Sampler| s.rng.state;
        let mut l = [0.1f32, 0.9, 0.2];
        let _ = a.sample(&mut l, &[]);
        let mut l2 = [0.3f32, 0.1, 0.2];
        let _ = a.sample(&mut l2, &[]);
        assert_eq!(rng_state(&a), rng_state(&b), "top_k=1 must not draw");

        // top_p = 0 also collapses to one candidate without drawing.
        let mut c = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.0,
            repetition_penalty: 1.0,
            seed: 7,
            ..SamplerConfig::default()
        });
        let mut d = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.0,
            repetition_penalty: 1.0,
            seed: 7,
            ..SamplerConfig::default()
        });
        let mut l = [0.5f32, 2.0, 0.1];
        assert_eq!(c.sample(&mut l, &[]), 1);
        assert_eq!(rng_state(&c), rng_state(&d));
        assert_eq!(c.sample(&mut l, &[]), 1);
        assert_eq!(rng_state(&c), rng_state(&d));

        // Both can now sample; identical seeds and untouched RNG -> same token.
        for s in [&mut a, &mut b, &mut c, &mut d] {
            let mut l = [0.2f32, 0.7, 0.4];
            let _ = s.sample(&mut l, &[]);
        }
        assert_eq!(rng_state(&a), rng_state(&b));
        assert_eq!(rng_state(&c), rng_state(&d));
    }

    // --------------------------------------------------------------- penalties

    #[test]
    fn repetition_penalty_positive_logits_are_divided() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            ..greedy_cfg()
        });
        // Without the penalty token 0 (3.0) beats token 1 (2.0).
        let mut logits = [3.0f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[]), 0);
        // With token 0 in the context: 3.0 / 2.0 = 1.5 < 2.0.
        let mut logits = [3.0f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[0]), 1);
        assert_close(logits[0], 1.5, 1e-6);
        assert_eq!(logits[1], 2.0);
    }

    #[test]
    fn repetition_penalty_negative_logits_are_multiplied() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            ..greedy_cfg()
        });
        // -1.0 is the max, but penalized becomes -2.0 < -1.4.
        let mut logits = [-1.0f32, -1.4];
        assert_eq!(s.sample(&mut logits, &[0]), 1);
        assert_close(logits[0], -2.0, 1e-6);
        // Zero stays zero.
        let mut logits = [0.0f32, -0.5];
        assert_eq!(s.sample(&mut logits, &[0]), 0);
        assert_eq!(logits[0], 0.0);
    }

    #[test]
    fn repetition_penalty_is_once_per_distinct_token() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            ..greedy_cfg()
        });
        let mut logits = [3.0f32, 2.0];
        // Token 0 appears three times but is penalized a single time.
        assert_eq!(s.sample(&mut logits, &[0, 0, 0]), 1);
        assert_close(logits[0], 1.5, 1e-6);
    }

    #[test]
    fn repetition_penalty_disabled_values_are_noops() {
        for &rep in &[1.0f32, 0.0, -2.0, f32::NAN, f32::INFINITY] {
            let mut s = Sampler::new(SamplerConfig {
                repetition_penalty: rep,
                ..greedy_cfg()
            });
            let mut logits = [3.0f32, 2.0, -1.0];
            assert_eq!(s.sample(&mut logits, &[0, 1, 2]), 0);
            assert_eq!(logits, [3.0, 2.0, -1.0], "penalty {rep} should be ignored");
        }
    }

    #[test]
    fn repetition_penalty_does_not_touch_absent_tokens() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            ..greedy_cfg()
        });
        let mut logits = [1.0f32, 5.0, 0.25];
        // Token 1 is the max but is not in the context, so it stays 5.0.
        assert_eq!(s.sample(&mut logits, &[0, 2]), 1);
        assert_close(logits[0], 0.5, 1e-6);
        assert_eq!(logits[1], 5.0);
        assert_close(logits[2], 0.125, 1e-6);
    }

    #[test]
    fn presence_and_frequency_penalties() {
        // logits [3,2,1,5], context [0,0,1]; rep disabled.
        let cfg = SamplerConfig {
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            ..SamplerConfig {
                repetition_penalty: 1.0,
                ..greedy_cfg()
            }
        };
        let mut s = Sampler::new(cfg);
        let mut logits = [3.0f32, 2.0, 1.0, 5.0];
        assert_eq!(s.sample(&mut logits, &[0, 0, 1]), 3);
        assert_close(logits[0], 3.0 - (1.0 + 0.5 * 2.0), 1e-6); // 1.0
        assert_close(logits[1], 2.0 - (1.0 + 0.5 * 1.0), 1e-6); // 0.5
        assert_eq!(logits[2], 1.0); // absent: untouched
        assert_eq!(logits[3], 5.0); // absent: untouched
    }

    #[test]
    fn frequency_penalty_alone_flips_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            frequency_penalty: 1.0,
            ..SamplerConfig {
                repetition_penalty: 1.0,
                ..greedy_cfg()
            }
        });
        let mut logits = [3.0f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[]), 0);
        let mut logits = [3.0f32, 2.0];
        // Token 0 appears twice: 3.0 - 2 * 1.0 = 1.0 < 2.0.
        assert_eq!(s.sample(&mut logits, &[0, 0]), 1);
        assert_close(logits[0], 1.0, 1e-6);
    }

    #[test]
    fn presence_penalty_alone_flips_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            presence_penalty: 1.0,
            ..SamplerConfig {
                repetition_penalty: 1.0,
                ..greedy_cfg()
            }
        });
        let mut logits = [2.5f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[0]), 1);
        assert_close(logits[0], 1.5, 1e-6);
        // Repeated occurrences still cost presence only once.
        let mut logits = [2.5f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[0, 0, 0, 0]), 1);
        assert_close(logits[0], 1.5, 1e-6);
    }

    #[test]
    fn repetition_and_frequency_stack() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.5,
            ..greedy_cfg()
        });
        let mut logits = [4.0f32, 3.0];
        // token 0: 4.0 / 2.0 = 2.0, then - 0.5 * 2 = 1.0 < 3.0
        assert_eq!(s.sample(&mut logits, &[0, 0]), 1);
        assert_close(logits[0], 1.0, 1e-6);
        assert_eq!(logits[1], 3.0);
    }

    #[test]
    fn out_of_range_and_empty_context_are_ignored() {
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            ..greedy_cfg()
        });
        let mut logits = [3.0f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[]), 0);
        assert_eq!(logits, [3.0, 2.0]);

        let mut logits = [3.0f32, 2.0];
        assert_eq!(s.sample(&mut logits, &[2, 3, u32::MAX, 1000]), 0);
        assert_eq!(logits, [3.0, 2.0]);
    }

    #[test]
    fn penalties_apply_in_sampling_mode_and_with_nonfinite_logits() {
        // Repetition penalty pushes token 0 down; with temperature 1 the
        // resulting probability of token 0 is 1/(1+e) ~ 0.269.
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 2.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 11,
            greedy: false,
        };
        let n = 20_000;
        let counts = hist(cfg, &[2.0, 2.0], &[0], n);
        let p0 = counts[0] as f64 / n as f64;
        assert!((p0 - 0.2689).abs() < 0.02, "p0 = {p0}");

        // Non-finite logits survive penalties untouched.
        let mut s = Sampler::new(SamplerConfig {
            repetition_penalty: 2.0,
            presence_penalty: 1.0,
            frequency_penalty: 1.0,
            ..SamplerConfig {
                greedy: false,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                ..SamplerConfig::default()
            }
        });
        let mut logits = [f32::INFINITY, 1.0, f32::NEG_INFINITY, f32::NAN];
        assert_eq!(s.sample(&mut logits, &[0, 1, 2, 3]), 0);
        assert_eq!(logits[0], f32::INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert!(logits[3].is_nan());
    }

    // ------------------------------------------------------------- top-k / top-p

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            seed: 3,
            ..SamplerConfig::default()
        });
        for _ in 0..100 {
            let mut logits = log_probs(&[0.1, 0.2, 0.4, 0.2, 0.1]);
            assert_eq!(s.sample(&mut logits, &[]), 2);
        }
        // Equal logits: lowest id wins deterministically.
        for _ in 0..20 {
            let mut logits = [1.0f32; 8];
            assert_eq!(s.sample(&mut logits, &[]), 0);
        }
    }

    #[test]
    fn top_k_limits_candidates_to_k_best() {
        // probs 0.4, 0.3, 0.2, 0.1 ; top_k = 2 keeps tokens 0 and 1.
        let cfg = SamplerConfig {
            top_k: 2,
            ..plain(1.0, 2024)
        };
        let n = 8000;
        let counts = hist(cfg, &log_probs(&[0.4, 0.3, 0.2, 0.1]), &[], n);
        assert_eq!(counts[2], 0);
        assert_eq!(counts[3], 0);
        assert!(counts[0] > 0 && counts[1] > 0);
        // Renormalized: p0 = 0.4/0.7 = 0.5714, p1 = 0.4286.
        let p0 = counts[0] as f64 / n as f64;
        assert!((p0 - 0.5714).abs() < 0.03, "p0 = {p0}");
    }

    #[test]
    fn top_k_zero_and_large_disable_truncation() {
        let base = log_probs(&[0.4, 0.3, 0.2, 0.1]);
        let n = 8000;
        for top_k in [0usize, 4, 5, 1000, usize::MAX] {
            let cfg = SamplerConfig {
                top_k,
                ..plain(1.0, 5)
            };
            let counts = hist(cfg, &base, &[], n);
            assert!(counts.iter().all(|&c| c > 0), "top_k={top_k} should keep all");
            // All four tokens have expected counts 3200, 2400, 1600, 800.
            assert!((counts[3] as f64 / n as f64 - 0.1).abs() < 0.02);
        }
    }

    #[test]
    fn top_k_ties_are_resolved_by_lowest_token_id() {
        // All logits equal, top_k = 50: only tokens 0..50 may ever be sampled.
        let cfg = SamplerConfig::default();
        let mut s = Sampler::new(cfg);
        let mut logits = vec![0.0f32; 1000];
        let mut seen = vec![false; 1000];
        for _ in 0..2000 {
            logits.iter_mut().for_each(|v| *v = 0.0);
            let t = s.sample(&mut logits, &[]) as usize;
            assert!(t < 50, "token {t} outside deterministic top-50 tie block");
            seen[t] = true;
        }
        assert!(seen[..50].iter().all(|&x| x), "all 50 tied tokens should appear");
    }

    #[test]
    fn top_p_nucleus_keeps_the_crossing_token() {
        // probs 0.5, 0.3, 0.15, 0.05 (cumulative 0.5, 0.8, 0.95, 1.0).
        let base = log_probs(&[0.5, 0.3, 0.15, 0.05]);

        // top_p = 0.7: tokens 0 (0.5) and 1 (0.3 -> cum 0.8 crosses 0.7) kept.
        let cfg = SamplerConfig {
            top_p: 0.7,
            ..plain(1.0, 77)
        };
        let n = 8000;
        let counts = hist(cfg, &base, &[], n);
        assert!(counts[2] == 0 && counts[3] == 0, "counts = {counts:?}");
        let p0 = counts[0] as f64 / n as f64;
        let p1 = counts[1] as f64 / n as f64;
        assert!((p0 - 0.625).abs() < 0.03, "p0 = {p0}");
        assert!((p1 - 0.375).abs() < 0.03, "p1 = {p1}");

        // top_p = 0.85: prefix before token 3 is 0.95 > 0.85, so {0,1,2} kept.
        let cfg = SamplerConfig {
            top_p: 0.85,
            ..plain(1.0, 78)
        };
        let counts = hist(cfg, &base, &[], n);
        assert!(counts[3] == 0 && counts[2] > 0, "counts = {counts:?}");

        // top_p = 0.45: token 0 alone (0.5 >= 0.45); deterministic, no RNG.
        let cfg = SamplerConfig {
            top_p: 0.45,
            ..plain(1.0, 79)
        };
        let counts = hist(cfg, &base, &[], 100);
        assert_eq!(counts, vec![100, 0, 0, 0]);
    }

    #[test]
    fn top_p_extremes() {
        let base = log_probs(&[0.5, 0.3, 0.15, 0.05]);
        // top_p = 1.0 (and > 1, NaN) disables filtering.
        for top_p in [1.0f32, 1.5, f32::NAN] {
            let cfg = SamplerConfig {
                top_p,
                ..plain(1.0, 123)
            };
            let counts = hist(cfg, &base, &[], 8000);
            assert!(counts[3] > 0, "top_p={top_p} should keep the 5% tail");
        }
        // top_p <= 0 keeps only the single most likely token.
        for top_p in [0.0f32, -0.5] {
            let cfg = SamplerConfig {
                top_p,
                ..plain(1.0, 123)
            };
            let counts = hist(cfg, &base, &[], 200);
            assert_eq!(counts, vec![200, 0, 0, 0]);
        }
    }

    #[test]
    fn top_p_is_computed_after_top_k_renormalization() {
        // Raw probs 0.5, 0.3, 0.15, 0.05. With top_k = 3 the survivors are
        // renormalized to 0.5263, 0.3158, 0.1579; prefix before token 2 is
        // 0.8421 > 0.7, so top_p = 0.7 keeps only tokens 0 and 1.
        let cfg = SamplerConfig {
            top_k: 3,
            top_p: 0.7,
            ..plain(1.0, 31)
        };
        let counts = hist(cfg, &log_probs(&[0.5, 0.3, 0.15, 0.05]), &[], 8000);
        assert_eq!(counts[2], 0);
        assert_eq!(counts[3], 0);
        assert!(counts[0] > 0 && counts[1] > 0);
        let p0 = counts[0] as f64 / 8000.0;
        // 0.5263 / (0.5263 + 0.3158) = 0.625
        assert!((p0 - 0.625).abs() < 0.03, "p0 = {p0}");
    }

    // ------------------------------------------------------------------- min-p

    #[test]
    fn min_p_filters_relative_to_top_probability() {
        let base = log_probs(&[0.5, 0.3, 0.15, 0.05]);
        let n = 8000;

        // min_p = 0.35 -> threshold 0.175: keep {0, 1}.
        let cfg = SamplerConfig {
            min_p: 0.35,
            ..plain(1.0, 501)
        };
        let counts = hist(cfg, &base, &[], n);
        assert!(counts[2] == 0 && counts[3] == 0, "counts = {counts:?}");
        let p0 = counts[0] as f64 / n as f64;
        assert!((p0 - 0.625).abs() < 0.03, "p0 = {p0}");

        // min_p = 0.25 -> threshold 0.125: keep {0, 1, 2}, drop token 3.
        let cfg = SamplerConfig {
            min_p: 0.25,
            ..plain(1.0, 502)
        };
        let counts = hist(cfg, &base, &[], n);
        assert!(counts[2] > 0 && counts[3] == 0, "counts = {counts:?}");

        // min_p = 0.0 disables the filter: every token can appear.
        let cfg = SamplerConfig {
            min_p: 0.0,
            ..plain(1.0, 503)
        };
        let counts = hist(cfg, &base, &[], n);
        assert!(counts.iter().all(|&c| c > 0), "counts = {counts:?}");
    }

    #[test]
    fn min_p_extremes_collapse_to_top_token() {
        let base = log_probs(&[0.5, 0.3, 0.15, 0.05]);
        for min_p in [1.0f32, 1.5, 2.0, 10.0] {
            let cfg = SamplerConfig {
                min_p,
                ..plain(1.0, 504)
            };
            let counts = hist(cfg, &base, &[], 100);
            assert_eq!(counts, vec![100, 0, 0, 0], "min_p={min_p}");
        }
        // Non-finite min_p is ignored (keeps all tokens).
        for min_p in [f32::NAN, f32::INFINITY] {
            let cfg = SamplerConfig {
                min_p,
                ..plain(1.0, 505)
            };
            let counts = hist(cfg, &base, &[], 8000);
            assert!(counts[3] > 0, "min_p={min_p} should be ignored");
        }
    }

    #[test]
    fn min_p_keeps_ties_at_the_top() {
        // Two tokens tied at p = 0.5: min_p = 1.0 keeps both.
        let cfg = SamplerConfig {
            min_p: 1.0,
            ..plain(1.0, 506)
        };
        let counts = hist(cfg, &[0.0, 0.0, -5.0], &[], 200);
        assert!(counts[0] > 0 && counts[1] > 0);
        assert_eq!(counts[2], 0);
    }

    #[test]
    fn top_p_and_min_p_combine() {
        // probs 0.5, 0.3, 0.15, 0.05.
        // top_p = 0.85 -> {0,1,2}; min_p = 0.35 -> {0,1}; union rules: both
        // filters apply, survivors {0,1}.
        let cfg = SamplerConfig {
            top_p: 0.85,
            min_p: 0.35,
            ..plain(1.0, 601)
        };
        let counts = hist(cfg, &log_probs(&[0.5, 0.3, 0.15, 0.05]), &[], 8000);
        assert!(counts[0] > 0 && counts[1] > 0);
        assert!(counts[2] == 0 && counts[3] == 0, "counts = {counts:?}");

        // top_p = 0.55 -> {0,1} (0.5, 0.8 crosses), min_p = 0.65 ->
        // threshold 0.325 keeps {0,1} too. Result {0,1}.
        let cfg = SamplerConfig {
            top_p: 0.55,
            min_p: 0.65,
            ..plain(1.0, 602)
        };
        let counts = hist(cfg, &log_probs(&[0.5, 0.3, 0.15, 0.05]), &[], 8000);
        assert!(counts[2] == 0 && counts[3] == 0, "counts = {counts:?}");
        assert!(counts[0] > counts[1]);
    }

    // -------------------------------------------------------------- temperature

    #[test]
    fn temperature_shapes_the_distribution() {
        // Two tokens with logits [1.0, 0.0]: p0 = sigmoid(1/T).
        let n = 20_000;
        for &(temp, expected_p0, tol) in &[
            (1.0f32, 0.7310586f64, 0.025),
            (0.5f32, 0.8807971f64, 0.02),
            (2.0f32, 0.6224593f64, 0.025),
            (4.0f32, 0.5621765f64, 0.025),
        ] {
            let cfg = plain(temp, 9001);
            let counts = hist(cfg, &[1.0, 0.0], &[], n);
            let p0 = counts[0] as f64 / n as f64;
            assert!((p0 - expected_p0).abs() < tol, "temp={temp}: p0={p0}, expected {expected_p0}");
        }
    }

    #[test]
    fn temperature_is_applied_in_place_to_logits() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.25,
            top_k: 1, // deterministic token 0, still temperature-scales logits
            repetition_penalty: 1.0,
            ..SamplerConfig::default()
        });
        let mut logits = [1.0f32, 0.0, -0.5];
        assert_eq!(s.sample(&mut logits, &[]), 0);
        assert_close(logits[0], 4.0, 1e-6);
        assert_close(logits[1], 0.0, 1e-6);
        assert_close(logits[2], -2.0, 1e-6);
    }

    // ---------------------------------------------------- distribution sanity

    #[test]
    fn uniform_logits_sample_uniformly() {
        let n = 30_000;
        let counts = hist(plain(1.0, 31337), &[0.0, 0.0], &[], n);
        let p0 = counts[0] as f64 / n as f64;
        assert!((p0 - 0.5).abs() < 0.02, "p0 = {p0}");

        let counts = hist(plain(1.0, 31338), &[0.0, 0.0, 0.0], &[], n);
        for (t, &c) in counts.iter().enumerate() {
            let p = c as f64 / n as f64;
            assert!((p - 1.0 / 3.0).abs() < 0.02, "token {t}: p = {p}");
        }
    }

    #[test]
    fn softmax_matches_known_probabilities() {
        // probs 0.4, 0.3, 0.2, 0.1
        let base = log_probs(&[0.4, 0.3, 0.2, 0.1]);
        let n = 30_000;
        let counts = hist(plain(1.0, 2718), &base, &[], n);
        for (t, &expected) in [0.4f64, 0.3, 0.2, 0.1].iter().enumerate() {
            let p = counts[t] as f64 / n as f64;
            assert!((p - expected).abs() < 0.02, "token {t}: p = {p}, expected {expected}");
        }
    }

    #[test]
    fn sharpened_peak_is_almost_deterministic() {
        // Very low temperature on [3.0, 2.0, 1.0, 0.0]: p0 ~= 0.99995.
        let counts = hist(plain(0.05, 404), &[3.0, 2.0, 1.0, 0.0], &[], 2000);
        assert!(counts[0] >= 1998, "counts = {counts:?}");
    }

    // -------------------------------------------------------------- determinism

    #[test]
    fn same_seed_same_sequence_different_seed_differs() {
        let mut cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 50,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.1,
            frequency_penalty: 0.05,
            seed: 0xDEAD_BEEF_CAFE_F00D,
            greedy: false,
        };
        // Deterministic pseudo-vocab of 2048 logits.
        let vocab = 2048usize;
        let mut base = vec![0.0f32; vocab];
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for v in base.iter_mut() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((x >> 33) as f32 / (1u64 << 31) as f32) * 10.0 - 9.0;
        }

        let run = |cfg: SamplerConfig| -> Vec<u32> {
            let mut s = Sampler::new(cfg);
            let mut context: Vec<u32> = Vec::new();
            let mut out = Vec::new();
            for step in 0..64 {
                let mut logits = base.clone();
                for (i, l) in logits.iter_mut().enumerate() {
                    *l += ((i * 7 + step * 13) % 17) as f32 * 0.01;
                }
                let t = s.sample(&mut logits, &context);
                context.push(t);
                out.push(t);
            }
            out
        };

        let a = run(cfg.clone());
        let b = run(cfg.clone());
        assert_eq!(a, b, "same seed must reproduce the same sequence");

        // Same seed, different temperature -> different sequence.
        let mut cfg_alt = cfg.clone();
        cfg_alt.temperature = 1.3;
        assert_ne!(run(cfg_alt), a);

        cfg.seed = cfg.seed.wrapping_add(1);
        let c = run(cfg.clone());
        assert_ne!(a, c, "different seed should give a different sequence");

        // A fresh sampler with the original seed reproduces `a` exactly.
        cfg.seed = cfg.seed.wrapping_sub(1);
        assert_eq!(run(cfg), a);
    }

    #[test]
    fn reset_replays_the_same_sequence() {
        let cfg = SamplerConfig {
            temperature: 0.9,
            top_k: 20,
            top_p: 0.9,
            seed: 555,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(cfg);
        let mut base = vec![0.0f32; 64];
        for (i, v) in base.iter_mut().enumerate() {
            *v = (i as f32 * 0.37).sin() * 3.0;
        }
        let draw = |s: &mut Sampler| -> Vec<u32> {
            let mut logits = base.clone();
            let mut ctx = Vec::new();
            let mut out = Vec::new();
            for _ in 0..32 {
                let t = s.sample(&mut logits, &ctx);
                ctx.push(t);
                out.push(t);
            }
            out
        };
        let first = draw(&mut s);
        // Advance the RNG with unrelated draws, then reset.
        let _ = draw(&mut s);
        s.reset();
        let second = draw(&mut s);
        assert_eq!(first, second, "reset() must re-seed the PRNG");
        assert_eq!(s.config().seed, 555, "reset() must not change the config");
    }

    #[test]
    fn set_config_reseeds_and_replaces_config() {
        let cfg1 = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 10,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(cfg1.clone());
        let l = [0.0f32, 0.0, 0.0];
        let first: Vec<u32> = (0..10)
            .map(|_| {
                let mut x = l;
                s.sample(&mut x, &[])
            })
            .collect();

        // Burn some RNG with a different config, then restore cfg1.
        s.set_config(SamplerConfig { seed: 99, ..cfg1.clone() });
        let _ = s.sample(&mut [0.0f32, 0.0], &[]);
        s.set_config(cfg1.clone());
        assert_eq!(s.config(), &cfg1);
        let second: Vec<u32> = (0..10)
            .map(|_| {
                let mut x = l;
                s.sample(&mut x, &[])
            })
            .collect();
        assert_eq!(first, second);
    }

    // ---------------------------------------------------------------- guards

    #[test]
    fn empty_logits_returns_zero() {
        let mut s = Sampler::new(SamplerConfig::default());
        assert_eq!(s.sample(&mut [], &[]), 0);
        let mut g = Sampler::new(greedy_cfg());
        assert_eq!(g.sample(&mut [], &[1, 2, 3]), 0);
        assert_eq!(s.rng.state, SamplerConfig::default().seed);
    }

    #[test]
    fn all_negative_infinity_is_guarded() {
        // Greedy: argmax -> 0.
        let mut g = Sampler::new(greedy_cfg());
        let mut logits = [f32::NEG_INFINITY; 6];
        assert_eq!(g.sample(&mut logits, &[]), 0);

        // Sampling: no candidate survives -> 0, no RNG consumption.
        let mut s = Sampler::new(plain(1.0, 42));
        let mut logits = [f32::NEG_INFINITY; 6];
        assert_eq!(s.sample(&mut logits, &[]), 0);
        assert_eq!(s.rng.state, 42);
    }

    #[test]
    fn all_nan_is_guarded() {
        let mut g = Sampler::new(greedy_cfg());
        assert_eq!(g.sample(&mut [f32::NAN; 4], &[]), 0);
        let mut s = Sampler::new(plain(1.0, 43));
        assert_eq!(s.sample(&mut [f32::NAN; 4], &[]), 0);
        assert_eq!(s.rng.state, 43);
    }

    #[test]
    fn nonfinite_entries_are_skipped_when_sampling() {
        // Only tokens 0 and 1 are valid.
        let cfg = plain(1.0, 808);
        let counts = hist(
            cfg,
            &[1.0, 0.0, f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY],
            &[],
            8000,
        );
        assert_eq!(counts[2], 0);
        assert_eq!(counts[3], 0);
        assert_eq!(counts[4], 0);
        let p0 = counts[0] as f64 / 8000.0;
        // e / (e + 1) = 0.7311
        assert!((p0 - 0.7310586).abs() < 0.025, "p0 = {p0}");

        // Skipping the trailing garbage must be equivalent to the clean case.
        let mut s = Sampler::new(plain(1.0, 909));
        let mut s_clean = Sampler::new(plain(1.0, 909));
        for _ in 0..200 {
            let mut a = [1.0f32, 0.0, f32::NEG_INFINITY, f32::NAN];
            let mut b = [1.0f32, 0.0];
            assert_eq!(s.sample(&mut a, &[]), s_clean.sample(&mut b, &[]));
        }
    }

    #[test]
    fn positive_infinity_wins_deterministically() {
        // Greedy and sampling both pick the lowest-index +inf.
        let mut g = Sampler::new(greedy_cfg());
        let mut l = [1.0f32, f32::INFINITY, 2.0, f32::INFINITY];
        assert_eq!(g.sample(&mut l, &[]), 1);

        let mut s = Sampler::new(plain(1.0, 1212));
        for _ in 0..50 {
            let mut l = [1.0f32, f32::INFINITY, 2.0, f32::INFINITY];
            assert_eq!(s.sample(&mut l, &[]), 1);
        }
        assert_eq!(s.rng.state, 1212, "+inf shortcut must not consume RNG");

        // -inf entries are simply skipped: with top_k = 1 the finite maximum
        // is returned deterministically.
        let mut top1 = Sampler::new(SamplerConfig {
            top_k: 1,
            ..plain(1.0, 1213)
        });
        for _ in 0..50 {
            let mut x = [f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY, 4.0];
            assert_eq!(top1.sample(&mut x, &[]), 1);
        }
        assert_eq!(top1.rng.state, 1213);

        // Overflow from scaling a huge logit by a tiny temperature behaves
        // like +inf: the scaled -inf tail must not produce NaN.
        let mut tiny = Sampler::new(plain(1e-30, 1214));
        let mut x = [f32::MAX, 1.0];
        assert_eq!(tiny.sample(&mut x, &[]), 0);
        assert_eq!(x[0], f32::INFINITY);
        let mut x = [1.0, f32::MAX, 0.0];
        assert_eq!(tiny.sample(&mut x, &[]), 1);
        // Two overflowed +inf candidates: lowest token id wins.
        let mut x = [f32::MAX, f32::MAX, 0.0];
        assert_eq!(tiny.sample(&mut x, &[]), 0);
        assert_eq!(tiny.rng.state, 1214, "+inf shortcuts must not consume RNG");
    }

    #[test]
    fn single_candidate_shortcuts() {
        // Single-token vocab always returns 0.
        let mut s = Sampler::new(plain(1.0, 1));
        for _ in 0..10 {
            assert_eq!(s.sample(&mut [7.5f32], &[]), 0);
        }
        // Only one finite logit among -inf entries.
        let mut s = Sampler::new(plain(1.0, 2));
        for _ in 0..10 {
            let mut l = [f32::NEG_INFINITY, f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY];
            assert_eq!(s.sample(&mut l, &[]), 2);
        }
        assert_eq!(s.rng.state, 2, "single-candidate shortcut must not draw");
    }

    // ------------------------------------------------------------- large vocab

    #[test]
    fn default_sampler_on_128k_vocab() {
        // 128,000 logits (the LFM3 vocabulary size), one clear peak; the
        // default top_k = 50 must keep the peak and never emit garbage.
        let vocab = 128_000usize;
        let mut base = vec![-8.0f32; vocab];
        base[100_000] = 12.0;
        base[99_999] = 9.0;
        let mut s = Sampler::new(SamplerConfig {
            seed: 2026,
            ..SamplerConfig::default()
        });
        let mut logits = base.clone();
        let mut context: Vec<u32> = vec![1, 2, 3];
        use std::collections::HashSet;
        let mut seen = HashSet::new();
        for _ in 0..500 {
            logits.copy_from_slice(&base);
            let t = s.sample(&mut logits, &context);
            assert!(t == 100_000 || t == 99_999 || base[t as usize] > -8.0, "unexpected token {t}");
            seen.insert(t);
            context.push(t);
        }
        // With temperature 0.1 the peak (12.0) dominates: expected ~all 500
        // draws are token 100_000 or (rarely, after repetition penalty) 99_999.
        assert!(seen.contains(&100_000));
        for t in &seen {
            assert!(*t == 100_000 || *t == 99_999, "tail token {t} sampled with default config");
        }
        // Scratch buffers are reused and stay bounded: `counts` grows to the
        // vocab size once; the bounded top-k path keeps only the top_k
        // survivors in `candidates`/`topk_heap`, not the whole vocabulary.
        assert!(s.candidates.capacity() >= 50);
        assert!(s.topk_heap.capacity() >= 50);
        assert_eq!(s.counts.len(), vocab);
    }

    #[test]
    fn large_vocab_uniform_top_k_covers_only_top_block() {
        // Equal logits across 128k, top_k = 50 -> deterministic ids 0..50.
        let vocab = 128_000usize;
        let mut logits = vec![0.0f32; vocab];
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(cfg);
        for _ in 0..200 {
            logits.iter_mut().for_each(|v| *v = 0.0);
            let t = s.sample(&mut logits, &[]);
            assert!(t < 50, "got {t}");
        }
    }

    #[test]
    fn repeated_calls_do_not_require_reallocation() {
        // Warm up with the worst-case shape for this workload (full vocab
        // logits, a context covering 512 distinct ids), then confirm the
        // scratch buffers are reused without reallocating across many calls.
        let vocab = 4096usize;
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.7,
            repetition_penalty: 1.1,
            seed: 4,
            ..SamplerConfig::default()
        });
        let mut logits = vec![0.0f32; vocab];
        let mut ctx: Vec<u32> = (0..512u32).map(|i| (i * 37) % vocab as u32).collect();
        let t = s.sample(&mut logits, &ctx);
        // Rotate one slot at a time with sampled tokens (still < vocab), so
        // the number of distinct context ids never exceeds 512.
        let caps = (s.counts.capacity(), s.touched.capacity(), s.candidates.capacity(), s.probs.capacity());
        let ptrs = (s.counts.as_ptr(), s.touched.as_ptr(), s.candidates.as_ptr(), s.probs.as_ptr());
        for step in 0..300 {
            let slot = (step * 13) % ctx.len();
            ctx[slot] = t;
            let t2 = s.sample(&mut logits, &ctx);
            // keep `t` alive/used
            assert!((t2 as usize) < vocab);
        }
        assert!(s.counts.len() == vocab);
        assert_eq!(s.counts.capacity(), caps.0);
        assert_eq!(s.touched.capacity(), caps.1);
        assert_eq!(s.candidates.capacity(), caps.2);
        assert_eq!(s.probs.capacity(), caps.3);
        assert_eq!(s.counts.as_ptr(), ptrs.0);
        assert_eq!(s.touched.as_ptr(), ptrs.1);
        assert_eq!(s.candidates.as_ptr(), ptrs.2);
        assert_eq!(s.probs.as_ptr(), ptrs.3);
    }

    #[test]
    fn penalty_tally_incremental_matches_fresh_recount() {
        let cfg = SamplerConfig {
            greedy: true,
            repetition_penalty: 1.3,
            presence_penalty: 0.2,
            frequency_penalty: 0.05,
            ..Default::default()
        };
        let vocab = 16;
        let base: Vec<f32> = (0..vocab).map(|i| 3.0 - (i as f32) * 0.3).collect();
        let history: Vec<u32> = vec![1, 2, 3, 2, 4, 2, 3, 5, 2, 6, 7, 2];
        let mut inc = Sampler::new(cfg.clone());
        for end in 1..=history.len() {
            let mut logits = base.clone();
            let tok = inc.sample(&mut logits, &history[..end]);
            let mut fresh = Sampler::new(cfg.clone());
            let mut expected_logits = base.clone();
            let expected = fresh.sample(&mut expected_logits, &history[..end]);
            assert_eq!(tok, expected, "prefix {end}");
            assert_eq!(logits, expected_logits, "penalized logits at prefix {end}");
        }
        // Rollback to a shorter prefix forces a recount; regrowth after
        // that must still match a fresh sampler exactly.
        let mut logits = base.clone();
        let tok = inc.sample(&mut logits, &history[..3]);
        let mut fresh = Sampler::new(cfg.clone());
        let mut expected_logits = base.clone();
        assert_eq!(tok, fresh.sample(&mut expected_logits, &history[..3]));
        assert_eq!(logits, expected_logits);
        let mut logits = base.clone();
        let tok = inc.sample(&mut logits, &history);
        let mut expected_logits = base.clone();
        assert_eq!(tok, fresh.sample(&mut expected_logits, &history));
        assert_eq!(logits, expected_logits);
    }

    #[test]
    fn sample_never_panics_on_randomized_inputs() {
        // Small deterministic fuzz over shapes, special values and configs.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for case in 0..40 {
            let vocab = (next() % 24) as usize;
            let specials = [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.0,
                -0.0,
                1e30,
                -1e30,
                f32::MIN_POSITIVE,
            ];
            let logits: Vec<f32> = (0..vocab)
                .map(|_| {
                    let r = next();
                    if r % 5 == 0 {
                        specials[(r % specials.len() as u64) as usize]
                    } else {
                        ((r >> 40) as f32 / 16_777_216.0) * 20.0 - 10.0
                    }
                })
                .collect();
            let ctx: Vec<u32> = (0..(next() % 40))
                .map(|_| (next() % 30) as u32)
                .collect();
            let cfg = SamplerConfig {
                temperature: [0.0f32, 0.1, 0.7, 1.0, 2.0, -1.0, f32::NAN, 1e-30][(next() % 8) as usize],
                top_k: [0usize, 1, 2, 5, 50, usize::MAX][(next() % 6) as usize],
                top_p: [0.0f32, 0.3, 0.9, 1.0, 1.5, f32::NAN, -1.0][(next() % 7) as usize],
                min_p: [0.0f32, 0.05, 0.5, 1.0, 2.0, f32::NAN][(next() % 6) as usize],
                repetition_penalty: [1.0f32, 1.1, 2.0, 0.5, 0.0][(next() % 5) as usize],
                presence_penalty: [0.0f32, 0.5, -0.5][(next() % 3) as usize],
                frequency_penalty: [0.0f32, 0.5, -0.25][(next() % 3) as usize],
                seed: next(),
                greedy: next() % 4 == 0,
            };
            let mut s = Sampler::new(cfg);
            let mut buf = logits.clone();
            for _ in 0..8 {
                buf.copy_from_slice(&logits);
                let t = s.sample(&mut buf, &ctx);
                if vocab > 0 {
                    assert!((t as usize) < vocab, "case {case}: token {t} out of range 0..{vocab}");
                } else {
                    assert_eq!(t, 0);
                }
            }
        }
    }

    #[test]
    fn greedy_verify_rows_matches_sequential_penalized_greedy() {
        let vocab = 48usize;
        let mut x = 0xDEAD_BEEF_CAFE_1234u64;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let configs = [
            SamplerConfig { greedy: true, repetition_penalty: 1.0, ..SamplerConfig::default() },
            SamplerConfig { greedy: true, repetition_penalty: 1.1, ..SamplerConfig::default() },
            SamplerConfig { greedy: true, repetition_penalty: 1.75, ..SamplerConfig::default() },
            SamplerConfig { greedy: false, temperature: 0.0, repetition_penalty: 1.1, ..SamplerConfig::default() },
            SamplerConfig {
                greedy: true,
                repetition_penalty: 1.1,
                presence_penalty: 0.4,
                frequency_penalty: 0.15,
                ..SamplerConfig::default()
            },
            SamplerConfig { greedy: true, repetition_penalty: 0.8, ..SamplerConfig::default() },
        ];
        for (ci, cfg) in configs.iter().enumerate() {
            let penalties = {
                let s = Sampler::new(cfg.clone());
                s.greedy_penalties_active()
            };
            assert_eq!(penalties, ci != 0, "config {ci} penalty detection");
            for case in 0..60 {
                let hist_len = (rng() as usize) % 20;
                let history: Vec<u32> = (0..hist_len).map(|_| (rng() as usize % 14) as u32).collect();
                let dlen = (rng() as usize) % 6;
                let rows = dlen + 1;
                // Random rows; bias a few entries upward so tokens repeat and
                // history penalties matter for argmax.
                let mut logits = vec![0f32; rows * vocab];
                for r in 0..rows {
                    for v in 0..vocab {
                        let raw = ((rng() >> 33) as f32 / (1u64 << 31) as f32) * 4.0 - 2.0;
                        logits[r * vocab + v] = raw;
                    }
                    for _ in 0..3 {
                        let v = (rng() as usize) % 14;
                        logits[r * vocab + v] += 2.5;
                    }
                }
                // Sequential greedy reference: row r sees history + tokens[..r].
                let mut seq = Sampler::new(cfg.clone());
                let mut ctx = history.clone();
                let mut target = Vec::new();
                for r in 0..rows {
                    let mut row = logits[r * vocab..(r + 1) * vocab].to_vec();
                    let tok = seq.sample(&mut row, &ctx);
                    target.push(tok);
                    if r + 1 < rows {
                        ctx.push(tok);
                    }
                }
                // Pick a draft that matches the true prefix partially, then
                // diverges: matches for a random k leading rows (clamped to
                // dlen), with the rest random.
                let match_k = (rng() as usize) % (dlen + 1);
                let mut draft: Vec<u32> = (0..dlen)
                    .map(|i| if i < match_k { target[i] } else { (rng() as usize % 14) as u32 })
                    .collect();
                // Make a mismatch where expected so acceptance is exact.
                if match_k < dlen {
                    let mut wrong = (rng() as usize % 14) as u32;
                    while wrong == target[match_k] {
                        wrong = (rng() as usize % 14) as u32;
                    }
                    draft[match_k] = wrong;
                }
                let mut accepted_ref = 0usize;
                while accepted_ref < dlen && draft[accepted_ref] == target[accepted_ref] {
                    accepted_ref += 1;
                }
                let mut want_ids: Vec<u32> = draft[..accepted_ref].to_vec();
                want_ids.push(target[accepted_ref]);

                let mut ver = Sampler::new(cfg.clone());
                let rng_before = ver.rng.state;
                let (acc, ids) = ver.greedy_verify_rows(&logits, &draft, &history);
                assert_eq!(ver.rng.state, rng_before, "greedy verify must not consume RNG");
                assert_eq!(acc, accepted_ref, "config {ci} case {case} accepted");
                assert_eq!(ids, want_ids, "config {ci} case {case} ids");
            }
        }
    }

    #[test]
    fn greedy_verify_rows_penalty_changes_acceptance() {
        // vocab 3. Row 0 raw argmax is token 0 (3.0), but history contains
        // token 0 => with repeat penalty 2.0 it becomes 1.5 < 2.0 (token 1).
        // Draft guesses token 0, so it must be rejected and corrected to 1.
        let cfg = SamplerConfig {
            greedy: true,
            repetition_penalty: 2.0,
            ..SamplerConfig::default()
        };
        let rows = [3.0f32, 2.0, 1.0, 3.0, 2.0, 1.0];
        let mut s = Sampler::new(cfg.clone());
        let (acc, ids) = s.greedy_verify_rows(&rows, &[0], &[0]);
        assert_eq!(acc, 0);
        assert_eq!(ids, vec![1]);
        // Without the penalty, token 0 is accepted.
        let mut s = Sampler::new(SamplerConfig { repetition_penalty: 1.0, ..cfg.clone() });
        let (acc, ids) = s.greedy_verify_rows(&rows, &[0], &[0]);
        assert_eq!(acc, 1);
        assert_eq!(ids, vec![0, 0]);
        // Empty draft: just the bonus token from row 0.
        let mut s = Sampler::new(cfg);
        let (acc, ids) = s.greedy_verify_rows(&[3.0f32, 2.0, 1.0], &[], &[0]);
        assert_eq!(acc, 0);
        assert_eq!(ids, vec![1]);
    }
}
