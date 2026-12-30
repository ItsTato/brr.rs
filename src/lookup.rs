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

use std::collections::HashMap;

#[inline]
fn key3(a: u32, b: u32, c: u32) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h = h.rotate_left(29) ^ (c as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^ (h >> 32)
}

/// Incremental 3-gram position index over an append-only token history.
#[derive(Default)]
pub struct PromptLookup {
    /// Next 3-gram start position to insert (positions `0..indexed` covered).
    indexed: usize,
    /// History length covered by the current index; a shrink forces a rebuild.
    history_len: usize,
    /// Hash(3-gram) -> start positions in increasing order.
    buckets: HashMap<u64, Vec<u32>>,
}

impl PromptLookup {
    pub fn new() -> Self {
        Self::default()
    }

    /// Index newly appended 3-grams. The history must be append-only for the
    /// incremental path; a shrinking/short history rebuilds from scratch.
    fn sync(&mut self, history: &[u32]) {
        let n = history.len();
        if n < 3 {
            self.buckets.clear();
            self.indexed = 0;
            self.history_len = n;
            return;
        }
        if n < self.history_len {
            self.buckets.clear();
            self.indexed = 0;
        }
        self.history_len = n;
        let end = n - 2; // 3-gram start positions are 0..=n-3
        if self.indexed > end {
            self.indexed = end;
        }
        for j in self.indexed..end {
            let k = key3(history[j], history[j + 1], history[j + 2]);
            self.buckets.entry(k).or_default().push(j as u32);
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
        let max_l = 8usize.min(n - 1);
        for l in (3..=max_l).rev() {
            let s = n - l;
            let key = key3(history[s], history[s + 1], history[s + 2]);
            let Some(bucket) = self.buckets.get(&key) else {
                continue;
            };
            // Buckets are appended in increasing position order: reverse scan
            // reproduces the original scan from newest to oldest.
            for &jj in bucket.iter().rev() {
                let j = jj as usize;
                if j >= s {
                    continue;
                }
                // A continuation of at least 3 tokens must already exist in
                // the history (max_n >= 3, so cont_end == n is sufficient).
                if j + l + 3 > n {
                    continue;
                }
                if history[j..j + l] == history[s..n] {
                    let cont_end = (j + l + max_n).min(n);
                    return Some(history[j + l..cont_end].to_vec());
                }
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
