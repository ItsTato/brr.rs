//! Incremental n-gram index for prompt-lookup speculative drafting.
//!
//! [`PromptLookup::propose`] returns the same proposal as the original
//! quadratic scan: the longest suffix of the history (length 3..=8, with at
//! least 3 continuation tokens available) that occurred earlier in the
//! history, and the tokens that followed that earlier occurrence (up to
//! `max_n`). A hash index over 3-grams turns the per-round search from
//! O(history length) over all start positions into O(1) map lookups plus
//! verification of the few matching candidates, while keeping the exact
//! newest-occurrence/longest-suffix preference. Proposals are only drafts:
//! the caller verifies every token exactly against the target model.
//!
//! Index layout: an open-addressing table keyed by the packed 3-gram
//! (17 bits per token id; ids at/above 2^17 are folded into 17 bits, which
//! can only add extra candidates, since equal token triples always pack to
//! the same key and every candidate is still verified token-by-token).
//! Each table slot holds the newest start position for its key; start
//! positions are chained newest-to-oldest through a `prev` link array
//! indexed by position, so insertion is one table probe plus one array
//! append (no per-bucket allocation) and a probe walks the chain in
//! exactly the old newest-first bucket order.

#[inline]
fn pack3(a: u32, b: u32, c: u32) -> u64 {
    (((a as u64) & 0x1_FFFF) << 34)
        | (((b as u64) & 0x1_FFFF) << 17)
        | ((c as u64) & 0x1_FFFF)
}

/// Sentinel for "no position" in table heads and prev links. Start
/// positions come from history lengths, far below u32::MAX.
const NONE: u32 = u32::MAX;

/// Incremental 3-gram position index over an append-only token history.
#[derive(Default)]
pub struct PromptLookup {
    /// Next 3-gram start position to insert (positions `0..indexed` covered).
    indexed: usize,
    /// History length covered by the current index; a shrink forces a rebuild.
    history_len: usize,
    /// Open-addressing slots (power-of-two capacity): packed 3-gram key.
    /// Meaningful only where `heads` is not `NONE`.
    keys: Vec<u64>,
    /// Newest start position per slot, or `NONE` for an empty slot.
    heads: Vec<u32>,
    /// `link[j]` = previous start position with the same 3-gram as `j`,
    /// or `NONE`. Appended in increasing `j`, so `link.len() == indexed`.
    link: Vec<u32>,
    mask: usize,
    /// Table index shift for Fibonacci hashing: `64 - log2(capacity)`.
    shift: u32,
    /// Number of occupied slots (distinct keys).
    count: usize,
}

impl PromptLookup {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn slot_index(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize & self.mask
    }

    /// First slot for `key`: the matching slot, or the first empty slot on
    /// its probe chain. Requires a non-empty table (load factor < 1 keeps
    /// an empty slot reachable).
    #[inline]
    fn find_slot(&self, key: u64) -> usize {
        let mut idx = self.slot_index(key);
        loop {
            if self.heads[idx] == NONE || self.keys[idx] == key {
                return idx;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Drop all indexed positions (capacity is retained for reuse).
    fn clear(&mut self) {
        self.heads.iter_mut().for_each(|h| *h = NONE);
        self.count = 0;
        self.link.clear();
    }

    /// Drop all retained index memory (called when lookup is disabled
    /// for the rest of a run, so long generations don't keep the
    /// table + link arrays alive for nothing).
    pub fn release(&mut self) {
        *self = Self::default();
    }

    fn grow(&mut self, new_cap: usize) {
        let old_keys = std::mem::replace(&mut self.keys, vec![0u64; new_cap]);
        let old_heads = std::mem::replace(&mut self.heads, vec![NONE; new_cap]);
        self.mask = new_cap - 1;
        self.shift = 64 - new_cap.trailing_zeros();
        for (i, &h) in old_heads.iter().enumerate() {
            if h != NONE {
                let k = old_keys[i];
                let mut idx = self.slot_index(k);
                while self.heads[idx] != NONE {
                    idx = (idx + 1) & self.mask;
                }
                self.keys[idx] = k;
                self.heads[idx] = h;
            }
        }
    }

    /// Index start position `j` (inserted in increasing order) under `key`.
    fn insert(&mut self, j: u32, key: u64) {
        if self.keys.is_empty() {
            let cap = 256usize;
            self.keys = vec![0u64; cap];
            self.heads = vec![NONE; cap];
            self.mask = cap - 1;
            self.shift = 64 - cap.trailing_zeros();
        }
        let mut idx = self.find_slot(key);
        if self.heads[idx] == NONE {
            if (self.count + 1) * 10 > self.keys.len() * 7 {
                self.grow(self.keys.len() * 2);
                idx = self.find_slot(key);
            }
            self.keys[idx] = key;
            self.heads[idx] = j;
            self.count += 1;
            self.link.push(NONE);
        } else {
            self.link.push(self.heads[idx]);
            self.heads[idx] = j;
        }
    }

    /// Index newly appended 3-grams. The history must be append-only for the
    /// incremental path; a shrinking/short history rebuilds from scratch.
    fn sync(&mut self, history: &[u32]) {
        let n = history.len();
        if n < 3 {
            self.clear();
            self.indexed = 0;
            self.history_len = n;
            return;
        }
        if n < self.history_len {
            self.clear();
            self.indexed = 0;
        }
        self.history_len = n;
        let end = n - 2; // 3-gram start positions are 0..=n-3
        if self.indexed > end {
            // Unreachable through the state machine above (indexed is only
            // ever set to a previous `end`, and n >= that history length
            // here); rebuild rather than keep a stale chain.
            self.clear();
            self.indexed = 0;
        }
        for j in self.indexed..end {
            let k = pack3(history[j], history[j + 1], history[j + 2]);
            self.insert(j as u32, k);
        }
        self.indexed = end;
    }

    /// See module docs. Equivalent to scanning all earlier start positions
    /// from newest to oldest for suffix lengths `min(8, n-1)..=3`.
    pub fn propose(&mut self, history: &[u32], max_n: usize) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 6 || max_n < 3 {
            return None;
        }
        self.sync(history);
        if self.keys.is_empty() {
            return None;
        }
        let max_l = 8usize.min(n - 1);
        // Bound total chain-walk work per call: on pathological
        // repetitive histories the newest-first chains can be O(n) per
        // suffix length. Proposals are draft-only (exact verify
        // downstream), so giving up here cannot change emitted tokens.
        let mut visits = 0usize;
        for l in (3..=max_l).rev() {
            let s = n - l;
            let key = pack3(history[s], history[s + 1], history[s + 2]);
            let idx = self.find_slot(key);
            if self.heads[idx] == NONE {
                continue;
            }
            // Chains are newest-first: walking links from the head
            // reproduces the original scan from newest to oldest.
            let mut jj = self.heads[idx];
            while jj != NONE {
                visits += 1;
                if visits > 512 {
                    return None;
                }
                let j = jj as usize;
                if j < s {
                    // A continuation of at least 3 tokens must already exist
                    // in the history (max_n >= 3, so cont_end == n is enough).
                    if j + l + 3 <= n {
                        // Compare from the far end: the packed key already
                        // covers the first 3 tokens for in-vocab ids, so a
                        // mismatch usually shows up at the tail first. The
                        // full-token check keeps >2^17 ids exact too.
                        let mut ok = true;
                        let mut t = l;
                        while t > 0 {
                            t -= 1;
                            if history[j + t] != history[s + t] {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let cont_end = (j + l + max_n).min(n);
                            return Some(history[j + l..cont_end].to_vec());
                        }
                    }
                }
                jj = self.link[j];
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Original O(history * max_l) scan, kept as the semantics reference.
    fn reference(history: &[u32], max_n: usize) -> Option<Vec<u32>> {
        let n = history.len();
        if n < 6 || max_n < 3 {
            return None;
        }
        let max_l = 8usize.min(n - 1);
        for l in (3..=max_l).rev() {
            let suffix = &history[n - l..];
            for j in (0..n - l).rev() {
                if &history[j..j + l] == suffix {
                    let cont_end = (j + l + max_n).min(n);
                    if cont_end >= j + l + 3 {
                        return Some(history[j + l..cont_end].to_vec());
                    }
                }
            }
        }
        None
    }

    #[test]
    fn matches_reference_on_repetitive_and_mixed_histories() {
        let mut histories: Vec<Vec<u32>> = Vec::new();
        histories.push(vec![1, 2, 3, 4, 5, 6]);
        histories.push(vec![1, 2, 3, 1, 2, 3, 4, 5, 6, 7]);
        histories.push(vec![7; 40]);
        histories.push(vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
        // Pseudo-random vocabulary-6 histories (many repeated 3-grams).
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for len in [0usize, 1, 2, 5, 6, 9, 17, 64, 200] {
            histories.push((0..len).map(|_| (next() % 6) as u32).collect());
        }
        for n in 0..80usize {
            histories.push((0..n).map(|i| ((i * 7 + i / 5) % 11) as u32).collect());
        }
        for h in &histories {
            for max_n in [0usize, 1, 2, 3, 4, 5, 9, 16] {
                let mut idx = PromptLookup::new();
                let got = idx.propose(h, max_n);
                let want = reference(h, max_n);
                assert_eq!(got, want, "history={h:?} max_n={max_n}");
            }
        }
    }

    #[test]
    fn incremental_index_matches_reference_as_history_grows() {
        let base: Vec<u32> = vec![
            4, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 7, 8, 9, 1, 2, 3, 4, 5, 6,
        ];
        let mut hist: Vec<u32> = Vec::new();
        let mut idx = PromptLookup::new();
        for &t in &base {
            hist.push(t);
            let got = idx.propose(&hist, 5);
            assert_eq!(got, reference(&hist, 5), "len={}", hist.len());
        }
        // Appending one token at a time must keep finding the same match as a
        // fresh index built over the full history.
        for &t in &[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 8] {
            hist.push(t);
            let got = idx.propose(&hist, 6);
            assert_eq!(got, reference(&hist, 6));
            let mut fresh = PromptLookup::new();
            assert_eq!(got, fresh.propose(&hist, 6));
        }
        // Shrinking the history forces a rebuild that still matches.
        hist.truncate(9);
        assert_eq!(idx.propose(&hist, 6), reference(&hist, 6));
        hist.extend_from_slice(&[4, 5, 6, 1, 2, 3]);
        assert_eq!(idx.propose(&hist, 6), reference(&hist, 6));
    }

    #[test]
    fn matches_reference_with_large_token_ids() {
        // Ids at/above 2^17 fold in the packed key; proposals must stay exact.
        let big = 1u32 << 17;
        let histories: Vec<Vec<u32>> = vec![
            vec![big, big + 1, big + 2, 7, 8, big, big + 1, big + 2, 9, 10, 11],
            vec![big + 5, 1, 2, 3, big + 5, 1, 2, 3, 4, 5, 6],
            vec![u32::MAX, 0, 1, 2, u32::MAX, 0, 1, 2, 3, 4],
            vec![big, big, big, big, big, big, big, big],
        ];
        for h in &histories {
            for max_n in [3usize, 5, 9] {
                let mut idx = PromptLookup::new();
                assert_eq!(idx.propose(h, max_n), reference(h, max_n), "history={h:?}");
            }
        }
    }

    #[test]
    fn short_and_tiny_inputs_are_rejected() {
        let mut idx = PromptLookup::new();
        assert_eq!(idx.propose(&[], 5), None);
        assert_eq!(idx.propose(&[1, 2, 3, 4, 5], 5), None);
        assert_eq!(idx.propose(&[1, 2, 3, 1, 2, 3], 2), None);
        assert_eq!(idx.propose(&[1, 2, 3, 1, 2, 3], 3), Some(vec![1, 2, 3]));
    }
}
