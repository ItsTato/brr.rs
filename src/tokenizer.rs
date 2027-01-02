//! Tokenizer for LFM3-VL-2B.
//!
//! This is a self-contained, zero-dependency implementation of the tokenizer
//! stored in the LFM3-VL-2B GGUF file:
//!
//! * GGUF `tokenizer.ggml.*` metadata is read directly from the model file.
//! * The model is GPT-2 style ByteLevel BPE (`tokenizer.ggml.model = "gpt2"`)
//!   with the `lfm2` / llama3 regex pre-tokenizer:
//!
//!   ```text
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//!   ```
//!
//!   The regex is evaluated by hand (no regex crate) against Unicode 16.0
//!   general-category tables (`\p{L}`, `\p{N}`, `\s` = `White_Space`).
//! * Added tokens (GGUF `CONTROL` and `USER_DEFINED` token types, e.g.
//!   `<|startoftext|>`, `<|im_start|>`, ` thinking`, `<|image|>`) are matched
//!   literally, leftmost-longest, before pre-tokenization / BPE.
//! * `encode` never adds BOS. The chat template is expected to contain
//!   `<|startoftext|>` literally, which `encode` then recognizes.
//! * Decoding maps the GPT-2 byte-level alphabet back to bytes across the
//!   whole token sequence before doing a lossy UTF-8 conversion, so tokens
//!   that split a multi-byte character round-trip correctly.

use std::fs::File;
use std::io::Read;
use std::path::Path;

// ---------------------------------------------------------------------------
// GGUF metadata reader (minimal, private)
// ---------------------------------------------------------------------------

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

fn fixed_type_size(ty: u32) -> Option<usize> {
    match ty {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

/// Slice-backed GGUF metadata cursor: no per-value allocations unless the
/// caller copies the value out.
struct SliceCur<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceCur<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "GGUF seek overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!("unexpected EOF at {} (need {} bytes)", self.pos, n));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    /// Raw string bytes (length prefix consumed, no copy, no UTF-8 check).
    fn string_bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.u64()?;
        if len > (1u64 << 31) {
            return Err(format!("GGUF string too large ({len} bytes)"));
        }
        self.take(len as usize)
    }
}

fn skip_value_slice(cur: &mut SliceCur, ty: u32) -> Result<(), String> {
    if let Some(size) = fixed_type_size(ty) {
        cur.take(size)?;
        return Ok(());
    }
    match ty {
        GGUF_TYPE_STRING => {
            let len = cur.u64()?;
            if len > i64::MAX as u64 {
                return Err(format!("GGUF value too large to skip ({len} bytes)"));
            }
            cur.take(len as usize)?;
        }
        GGUF_TYPE_ARRAY => {
            let elem_ty = cur.u32()?;
            let len = cur.u64()?;
            if let Some(size) = fixed_type_size(elem_ty) {
                let total = (size as u64)
                    .checked_mul(len)
                    .ok_or_else(|| "GGUF array size overflow".to_string())?;
                if total > usize::MAX as u64 {
                    return Err("GGUF array size overflow".to_string());
                }
                cur.take(total as usize)?;
            } else if elem_ty == GGUF_TYPE_STRING {
                if len > (1u64 << 30) {
                    return Err(format!("GGUF string array too large ({len} elements)"));
                }
                for _ in 0..len {
                    let n = cur.u64()?;
                    if n > i64::MAX as u64 {
                        return Err(format!("GGUF value too large to skip ({n} bytes)"));
                    }
                    cur.take(n as usize)?;
                }
            } else {
                for _ in 0..len {
                    skip_value_slice(cur, elem_ty)?;
                }
            }
        }
        _ => return Err(format!("unsupported GGUF value type {ty}")),
    }
    Ok(())
}

/// Read-only file bytes: mmap on Unix (metadata pages fault in on demand,
/// zero copy, no read syscalls), falling back to a full read elsewhere.
struct MappedFile {
    #[cfg(unix)]
    mmap: Option<(*mut u8, usize)>,
    v: Vec<u8>,
}

impl MappedFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(addr: *mut std::ffi::c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            let ptr = unsafe { mmap(std::ptr::null_mut(), file_len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
            if ptr != (-1isize) as *mut std::ffi::c_void && !ptr.is_null() {
                let _ = munmap;
                return Ok(Self { mmap: Some((ptr as *mut u8, file_len)), v: Vec::new() });
            }
        }
        let mut v = Vec::with_capacity(file_len);
        f.read_to_end(&mut v).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if v.len() != file_len {
            return Err(format!("{}: file size changed while reading", path.display()));
        }
        Ok(Self { mmap: None, v })
    }
    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        if let Some((ptr, len)) = self.mmap {
            return unsafe { std::slice::from_raw_parts(ptr, len) };
        }
        &self.v
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if let Some((ptr, len)) = self.mmap.take() {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            unsafe {
                let _ = munmap(ptr as *mut std::ffi::c_void, len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compact string-token vocab index and BPE merge table
// ---------------------------------------------------------------------------

#[inline]
fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words with a final avalanche (keys are short).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (b.len() as u64);
    let mut i = 0usize;
    while i + 8 <= b.len() {
        let w = u64::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7]]);
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
        i += 8;
    }
    if i < b.len() {
        let mut w = 0u64;
        for &x in &b[i..] {
            w = (w << 8) | x as u64;
        }
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ (h >> 32)
}

#[inline]
fn mix_u64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Open-addressed token-string -> id table. Each 16-byte slot stores the
/// first 8 bytes of the key inline plus packed `(arena offset, length,
/// id + 1)` so most lookups resolve with a single random cache-line read
/// instead of chaining slots -> spans -> arena (the merge-parse loop does
/// ~900k lookups at startup and is latency-bound when weight loading is
/// streaming DRAM). `meta == 0` marks an empty slot.
///
/// meta layout: off (32 bits) | len capped to 12 bits (0xfff = long) |
/// (id + 1) (20 bits, so vocab size must be < 2^20).
#[derive(Clone, Copy)]
struct VSlot {
    key: u64,
    meta: u64,
}

const VSLOT_LEN_MASK: u64 = 0xfff;
const VSLOT_LEN_LONG: u64 = 0xfff;
const VSLOT_ID_SHIFT: u32 = 44;

#[inline]
fn first8(b: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    let n = b.len().min(8);
    a[..n].copy_from_slice(&b[..n]);
    u64::from_le_bytes(a)
}

#[inline]
fn first8_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let na = a.len().min(8);
    buf[..na].copy_from_slice(&a[..na]);
    if na < 8 {
        let nb = b.len().min(8 - na);
        buf[na..na + nb].copy_from_slice(&b[..nb]);
    }
    u64::from_le_bytes(buf)
}

/// `hash_bytes(a ++ b)` without materializing the concatenation (the
/// 8-byte chunking and the big-endian tail packing match `hash_bytes`
/// exactly, including a chunk that straddles the `a`/`b` boundary).
#[inline]
fn hash_bytes_pair(a: &[u8], b: &[u8]) -> u64 {
    let total = a.len() + b.len();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (total as u64);
    let mut pos = 0usize;
    while pos + 8 <= total {
        let w = if pos + 8 <= a.len() {
            u64::from_le_bytes(a[pos..pos + 8].try_into().unwrap())
        } else if pos >= a.len() {
            let p = pos - a.len();
            u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
        } else {
            let mut buf = [0u8; 8];
            let na = a.len() - pos;
            buf[..na].copy_from_slice(&a[pos..]);
            buf[na..].copy_from_slice(&b[..8 - na]);
            u64::from_le_bytes(buf)
        };
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
        pos += 8;
    }
    if pos < total {
        let mut w = 0u64;
        let mut i = pos;
        while i < total {
            w = (w << 8) | (if i < a.len() { a[i] } else { b[i - a.len()] }) as u64;
            i += 1;
        }
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ (h >> 32)
}

struct VocabIndex {
    slots: Vec<VSlot>,
    mask: usize,
}

impl VocabIndex {
    fn with_capacity(n: usize) -> Self {
        let cap = n.saturating_mul(2).max(16).next_power_of_two();
        Self { slots: vec![VSlot { key: 0, meta: 0 }; cap], mask: cap - 1 }
    }
    #[inline]
    fn slot_matches_arena(&self, arena: &[u8], spans: &[(u32, u32)], s: VSlot, key: &[u8]) -> bool {
        let slen = ((s.meta >> 32) & VSLOT_LEN_MASK) as usize;
        let id = ((s.meta >> VSLOT_ID_SHIFT) as u32) - 1;
        let off = (s.meta & 0xffff_ffff) as usize;
        let full_len = if slen as u64 == VSLOT_LEN_LONG { spans[id as usize].1 as usize } else { slen };
        if full_len != key.len() {
            return false;
        }
        &arena[off..off + full_len] == key
    }
    #[inline]
    fn slot_of(&self, key: &[u8]) -> usize {
        (hash_bytes(key) as usize) & self.mask
    }
    #[inline]
    fn slot_of_pair(&self, a: &[u8], b: &[u8]) -> usize {
        (hash_bytes_pair(a, b) as usize) & self.mask
    }
    fn get(&self, arena: &[u8], spans: &[(u32, u32)], key: &[u8]) -> Option<u32> {
        self.get_at(arena, spans, key, self.slot_of(key))
    }
    /// Lookup starting at a precomputed slot (see `slot_of`): the hash is
    /// paid once even when the slot was prefetched ahead of the lookup.
    fn get_at(&self, arena: &[u8], spans: &[(u32, u32)], key: &[u8], mut i: usize) -> Option<u32> {
        let qk = first8(key);
        let qlen = key.len();
        loop {
            let s = self.slots[i];
            if s.meta == 0 {
                return None;
            }
            if s.key == qk && qlen < VSLOT_LEN_LONG as usize {
                let slen = ((s.meta >> 32) & VSLOT_LEN_MASK) as usize;
                if slen == qlen {
                    if qlen <= 8 {
                        return Some(((s.meta >> VSLOT_ID_SHIFT) as u32) - 1);
                    }
                    let id = ((s.meta >> VSLOT_ID_SHIFT) as u32) - 1;
                    let off = (s.meta & 0xffff_ffff) as usize;
                    if &arena[off + 8..off + qlen] == &key[8..] {
                        return Some(id);
                    }
                }
            } else if self.slot_matches_arena(arena, spans, s, key) {
                return Some(((s.meta >> VSLOT_ID_SHIFT) as u32) - 1);
            }
            i = (i + 1) & self.mask;
        }
    }
    /// Lookup of the concatenation `a ++ b` starting at a precomputed slot
    /// (see `slot_of_pair`): identical results to `get` on the concatenated
    /// key, without materializing it. Used for merge-result lookups, whose
    /// key is the concatenation of the two merge operands.
    fn get_pair_at(&self, arena: &[u8], spans: &[(u32, u32)], a: &[u8], b: &[u8], mut i: usize) -> Option<u32> {
        let qk = first8_pair(a, b);
        let qlen = a.len() + b.len();
        loop {
            let s = self.slots[i];
            if s.meta == 0 {
                return None;
            }
            if s.key == qk && qlen < VSLOT_LEN_LONG as usize {
                let slen = ((s.meta >> 32) & VSLOT_LEN_MASK) as usize;
                if slen == qlen {
                    if qlen <= 8 {
                        return Some(((s.meta >> VSLOT_ID_SHIFT) as u32) - 1);
                    }
                    let id = ((s.meta >> VSLOT_ID_SHIFT) as u32) - 1;
                    let off = (s.meta & 0xffff_ffff) as usize;
                    // Compare arena[off+8..off+qlen] with (a ++ b)[8..]: the
                    // first 8 key bytes may end inside `a` or inside `b`.
                    let skip = a.len().min(8);
                    let a_rem = &a[skip..];
                    let seg = &arena[off + 8..off + qlen];
                    if &seg[..a_rem.len()] == a_rem && &seg[a_rem.len()..] == &b[8 - skip..] {
                        return Some(id);
                    }
                }
            } else {
                let slen = ((s.meta >> 32) & VSLOT_LEN_MASK) as usize;
                let id = ((s.meta >> VSLOT_ID_SHIFT) as u32) - 1;
                let off = (s.meta & 0xffff_ffff) as usize;
                let full_len = if slen as u64 == VSLOT_LEN_LONG { spans[id as usize].1 as usize } else { slen };
                if full_len == qlen {
                    let seg = &arena[off..off + full_len];
                    if &seg[..a.len()] == a && &seg[a.len()..] == b {
                        // The slot's first-8 equality was not established on
                        // this path (first8 mismatch is impossible here: a
                        // full match implies equal first 8), so the full
                        // comparison above is the match test.
                        return Some(id);
                    }
                }
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline]
    fn prefetch_slot(&self, i: usize) {
        let _ = i;
        #[cfg(target_arch = "x86_64")]
        {
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    self.slots.as_ptr().add(i) as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
    }
    /// Insert unless an equal key is already present (first id wins).
    fn insert(&mut self, arena: &[u8], spans: &[(u32, u32)], key: &[u8], id: u32) {
        let off = spans[id as usize].0 as u64;
        let capped = key.len().min(VSLOT_LEN_LONG as usize) as u64;
        let meta = off | (capped << 32) | (((id as u64) + 1) << VSLOT_ID_SHIFT);
        let k = first8(key);
        let mut i = (hash_bytes(key) as usize) & self.mask;
        loop {
            let s = self.slots[i];
            if s.meta == 0 {
                self.slots[i] = VSlot { key: k, meta };
                return;
            }
            if s.key == k && self.slot_matches_arena(arena, spans, s, key) {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Open-addressed `(left_id << 32 | right_id) -> (rank, merged_id)` table.
/// Ranks are u32, so `rank == u32::MAX` marks an empty slot; no SipHash.
/// Key and value share one 16-byte slot so a probe touches a single cache
/// line (the previous split `keys`/`vals` arrays cost two lines per probe).
#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged: u32,
}

struct MergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
}

impl MergeTable {
    fn with_capacity(n: usize) -> Self {
        // ~1.5x sizing (load factor <= 2/3) instead of 2x rounded up to a
        // power of two (load factor as low as 0.28 for 293,320 merges):
        // half the footprint for this vocab, shorter DRAM reach per probe.
        let cap = (n / 2).saturating_add(n).max(16).next_power_of_two();
        Self { slots: vec![MergeSlot { key: 0, rank: u32::MAX, merged: 0 }; cap], mask: cap - 1 }
    }
    #[inline]
    fn get(&self, key: u64) -> Option<(u32, u32)> {
        let mut i = (mix_u64(key) as usize) & self.mask;
        loop {
            let s = &self.slots[i];
            if s.rank == u32::MAX {
                return None;
            }
            if s.key == key {
                return Some((s.rank, s.merged));
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline]
    fn insert_first(&mut self, key: u64, rank: u32, merged: u32) {
        let mut i = (mix_u64(key) as usize) & self.mask;
        loop {
            let s = &mut self.slots[i];
            if s.rank == u32::MAX {
                s.key = key;
                s.rank = rank;
                s.merged = merged;
                return;
            }
            if s.key == key {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

// ---------------------------------------------------------------------------
// GPT-2 byte-level alphabet
// ---------------------------------------------------------------------------

/// GPT-2 maps each byte to a printable unicode code point. Bytes that are
/// printable ASCII / Latin-1 map to themselves; the remaining 68 bytes map to
/// U+0100..=U+0143 in increasing byte order.
fn gpt2_byte_to_char(b: u8) -> char {
    let v = b as u32;
    if (33..=126).contains(&v) || (161..=172).contains(&v) || (174..=255).contains(&v) {
        char::from_u32(v).unwrap()
    } else {
        let extra = if b <= 32 {
            v
        } else if b <= 160 {
            33 + (v - 127)
        } else {
            // 173 is the only byte between 161 and 255 that maps to itself
            // outside the direct ranges.
            67
        };
        char::from_u32(256 + extra).unwrap()
    }
}

/// Inverse of [`gpt2_byte_to_char`].
fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let v = ch as u32;
    if (33..=126).contains(&v) || (161..=172).contains(&v) || (174..=255).contains(&v) {
        Some(v as u8)
    } else if (256..=323).contains(&v) {
        let extra = v - 256;
        Some(if extra < 33 {
            extra as u8
        } else if extra < 67 {
            (127 + extra - 33) as u8
        } else {
            173
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Unicode classification tables and the lfm2 / llama3 pre-tokenizer
// ---------------------------------------------------------------------------

#[inline]
fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `\p{L}` (Unicode general category Letter).
#[inline]
fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_ranges(LETTER_RANGES, c as u32)
    }
}

/// `\p{N}` (Unicode general category Number).
#[inline]
fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(NUMBER_RANGES, c as u32)
    }
}

/// `\s` (Unicode `White_Space` property).
#[inline]
fn is_whitespace(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
    } else {
        in_ranges(WHITESPACE_RANGES, c as u32)
    }
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// `[^\s\p{L}\p{N}]`
#[inline]
fn is_other(c: char) -> bool {
    !is_whitespace(c) && !is_letter(c) && !is_number(c)
}

/// Case-insensitive `'s|'t|'re|'ve|'m|'ll|'d` match length (2 or 3), or 0.
/// `chars[0]` must be the apostrophe. Only ASCII case folding applies, which
/// matches the reference tokenizer (`(?i)` does not fold e.g. U+017F to 's').
fn contraction_len(chars: &[char]) -> usize {
    if chars.len() < 2 {
        return 0;
    }
    let c1 = chars[1].to_ascii_lowercase();
    match c1 {
        's' | 't' | 'm' | 'd' => 2,
        'r' | 'v' => {
            if chars.len() >= 3 && chars[2].to_ascii_lowercase() == 'e' {
                3
            } else {
                0
            }
        }
        'l' => {
            if chars.len() >= 3 && chars[2].to_ascii_lowercase() == 'l' {
                3
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Split `chars` into pre-token spans `(start, end)` (char indices).
///
/// Hand evaluation of:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with leftmost-first alternation and greedy quantifiers.
fn pretokenize(chars: &[char], spans: &mut Vec<(usize, usize)>) {
    spans.clear();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let ch = chars[i];

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == '\'' {
            let m = contraction_len(&chars[i..]);
            if m > 0 {
                spans.push((i, i + m));
                i += m;
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(ch) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }
        if !is_crlf(ch) && !is_number(ch) && i + 1 < n && is_letter(chars[i + 1]) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }

        // 3. \p{N}{1,3}
        if is_number(ch) {
            let mut j = i + 1;
            while j < n && j - i < 3 && is_number(chars[j]) {
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let x_start = if ch == ' ' {
            if i + 1 < n && is_other(chars[i + 1]) {
                Some(i + 1)
            } else {
                None
            }
        } else if is_other(ch) {
            Some(i)
        } else {
            None
        };
        if let Some(start) = x_start {
            let mut j = start;
            while j < n && is_other(chars[j]) {
                j += 1;
            }
            while j < n && is_crlf(chars[j]) {
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }

        // The remaining alternatives all start with whitespace.
        debug_assert!(is_whitespace(ch));
        let mut j = i + 1;
        while j < n && is_whitespace(chars[j]) {
            j += 1;
        }

        // 5. \s*[\r\n]+ : matches through the last CR/LF in this whitespace run.
        let mut last_crlf = None;
        let mut k = j;
        while k > i {
            k -= 1;
            if is_crlf(chars[k]) {
                last_crlf = Some(k);
                break;
            }
        }
        if let Some(k) = last_crlf {
            let end = k + 1;
            spans.push((i, end));
            i = end;
            continue;
        }

        // 6. \s+(?!\S) : if the run is followed by non-whitespace, give back
        // one whitespace char (or fail for a single whitespace char).
        if j == n {
            spans.push((i, j));
            i = j;
            continue;
        }
        if j - i >= 2 {
            spans.push((i, j - 1));
            i = j - 1;
            continue;
        }

        // 7. \s+
        spans.push((i, j));
        i = j;
    }
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TokenKind {
    Normal,
    Added,
    Unused,
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(char, usize)>,
    token: Option<u32>,
}

/// Added tokens that the reference HuggingFace tokenizer marks as
/// `special: false`, so they are *kept* by `decode(..., skip_special_tokens =
/// true)`. The GGUF only stores `CONTROL` (3) / `USER_DEFINED` (4) token
/// types; all 14 type-4 tokens are in this list, plus the two tool-call
/// delimiters that the model was converted with as control tokens.
const NON_SPECIAL_ADDED: [&str; 16] = [
    " thinking",
    "</think>",
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<tool_response>",
    "</tool_response>",
    "<additional_tools>",
    "</additional_tools>",
];

/// Build the vocab index and per-id metadata from parsed token/type arrays.
/// Returns `(vocab, kinds, skip_on_decode_special, added_ids)`.
fn build_vocab_index(
    arena: &[u8],
    spans: &[(u32, u32)],
    token_types: &[u32],
) -> Result<(VocabIndex, Vec<TokenKind>, Vec<bool>, Vec<u32>), String> {
    let n = spans.len();
    let mut kinds = Vec::with_capacity(n);
    let mut skip_on_decode_special = vec![false; n];
    let mut vocab = VocabIndex::with_capacity(n);
    let mut added_ids: Vec<u32> = Vec::new();
    for (i, &ty) in token_types.iter().enumerate() {
        let id = i as u32;
        let (o, l) = spans[i];
        let tb = &arena[o as usize..(o + l) as usize];
        match ty {
            1 => {
                // NORMAL
                kinds.push(TokenKind::Normal);
                vocab.insert(arena, spans, tb, id);
            }
            5 => {
                // UNUSED (padding slot; not a token)
                kinds.push(TokenKind::Unused);
            }
            _ => {
                // CONTROL (3), USER_DEFINED (4), and anything else is
                // matched literally before BPE.
                kinds.push(TokenKind::Added);
                vocab.insert(arena, spans, tb, id);
                added_ids.push(id);
                // Validated when the token array was parsed.
                let s = unsafe { std::str::from_utf8_unchecked(tb) };
                let special = ty != 4 && !NON_SPECIAL_ADDED.contains(&s);
                skip_on_decode_special[i] = special;
            }
        }
    }
    Ok((vocab, kinds, skip_on_decode_special, added_ids))
}

/// Build the merge table from the `tokenizer.ggml.merges` string array at
/// `merges_start` in `data`. Returns the table and the number of bytes the
/// array occupied (so a caller that encountered merges mid metadata-scan
/// can resume its cursor right after the array). Lookups are processed in
/// batches: all slots of a batch are hashed and prefetched before any of
/// them is resolved, so up to 3*batch vocab-slot misses are in flight at
/// once instead of being serialized one lookup at a time.
fn build_merge_table(
    data: &[u8],
    merges_start: usize,
    merges_count: usize,
    vocab: &VocabIndex,
    arena: &[u8],
    spans: &[(u32, u32)],
) -> Result<(MergeTable, usize), String> {
    let mut merges = MergeTable::with_capacity(merges_count);
    let mut mr = SliceCur::new(&data[merges_start..]);
    const BATCH: usize = 16;
    let mut pairs: [(&str, &str); BATCH] = [("", ""); BATCH];
    let mut ia = [0usize; BATCH];
    let mut ib = [0usize; BATCH];
    let mut im = [0usize; BATCH];
    let mut rank = 0usize;
    while rank < merges_count {
        let n = BATCH.min(merges_count - rank);
        for k in 0..n {
            let r = rank + k;
            let mb = mr.string_bytes()?;
            let m = std::str::from_utf8(mb).map_err(|e| format!("GGUF string is not valid UTF-8: {e}"))?;
            let (a, b) = m
                .split_once(' ')
                .ok_or_else(|| format!("malformed merge #{r}: {m:?}"))?;
            pairs[k] = (a, b);
        }
        for k in 0..n {
            let (a, b) = pairs[k];
            ia[k] = vocab.slot_of(a.as_bytes());
            vocab.prefetch_slot(ia[k]);
            ib[k] = vocab.slot_of(b.as_bytes());
            vocab.prefetch_slot(ib[k]);
            im[k] = vocab.slot_of_pair(a.as_bytes(), b.as_bytes());
            vocab.prefetch_slot(im[k]);
        }
        for k in 0..n {
            let r = rank + k;
            let (a, b) = pairs[k];
            let left = vocab
                .get_at(arena, spans, a.as_bytes(), ia[k])
                .ok_or_else(|| format!("merge #{r} references unknown token {a:?}"))?;
            let right = vocab
                .get_at(arena, spans, b.as_bytes(), ib[k])
                .ok_or_else(|| format!("merge #{r} references unknown token {b:?}"))?;
            let merged_id = vocab.get_pair_at(arena, spans, a.as_bytes(), b.as_bytes(), im[k]).ok_or_else(|| {
                let mut mm = String::with_capacity(a.len() + b.len());
                mm.push_str(a);
                mm.push_str(b);
                format!("merge #{r} result {mm:?} is not in the vocabulary")
            })?;
            let key = ((left as u64) << 32) | right as u64;
            merges.insert_first(key, r as u32, merged_id);
        }
        rank += n;
    }
    Ok((merges, mr.pos))
}

/// Incremental streaming decoder for an append-only token-id sequence.
///
/// Decoding the whole generated sequence on every token is O(L^2) work; the
/// state here remembers the last id index whose decoded bytes ended on a
/// stable UTF-8 boundary and re-decodes only the small unstable tail. A
/// trailing U+FFFD is held back (it may be an incomplete multi-byte sequence
/// split across token byte spans), matching the previous
/// `decode(&ids).trim_end_matches('\u{FFFD}')` streaming behavior exactly.
#[derive(Clone, Debug, Default)]
pub struct StreamDecoder {
    start: usize,
    emitted_in_segment: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.start = 0;
        self.emitted_in_segment = 0;
    }

    /// Decode any newly appended ids and return the newly stable suffix.
    pub fn push(&mut self, tok: &Tokenizer, ids: &[u32]) -> String {
        if ids.len() < self.start {
            self.reset();
        }
        if self.start >= ids.len() {
            return String::new();
        }
        let sub = tok.decode(&ids[self.start..], true);
        let held = sub.ends_with('\u{FFFD}');
        let stable = if held { sub.trim_end_matches('\u{FFFD}') } else { sub.as_str() };
        let piece = if stable.len() > self.emitted_in_segment {
            stable[self.emitted_in_segment..].to_string()
        } else {
            String::new()
        };
        if held {
            self.emitted_in_segment = stable.len();
        } else {
            self.start = ids.len();
            self.emitted_in_segment = 0;
        }
        piece
    }
}

pub struct Tokenizer {
    /// All raw token strings packed contiguously (normal tokens are in GPT-2
    /// byte-level unicode form; added tokens are literal). `spans[id]` is the
    /// `(offset, len)` range within `arena`.
    arena: Vec<u8>,
    spans: Vec<(u32, u32)>,
    /// Decoded bytes per token, packed like `arena` (Normal: GPT-2
    /// byte-level chars mapped back to raw bytes; Added: literal bytes).
    /// Built once at load so `decode` copies spans instead of converting
    /// char-by-char on every call.
    dec_arena: Vec<u8>,
    dec_spans: Vec<(u32, u32)>,
    /// Token bytes -> id index (normal and added tokens; unused padding slots
    /// are not included).
    vocab: VocabIndex,
    /// Kind of each token id.
    kinds: Vec<TokenKind>,
    /// Whether `decode(..., skip_special_tokens = true)` skips this token.
    skip_on_decode_special: Vec<bool>,
    /// Char trie of added token strings (leftmost-longest literal matching).
    trie: Vec<TrieNode>,
    /// BPE merges keyed by `(left_id << 32) | right_id` -> `(rank, merged_id)`.
    merges: MergeTable,
    /// GPT-2 byte -> byte-level unicode char.
    byte_to_char: [char; 256],
    /// Single-byte token id for each byte value.
    byte_to_id: [u32; 256],
}

thread_local! {
    /// Reusable encode scratch (chars, byte positions, pretoken spans).
    /// `encode_normal` never re-enters itself (added-token scanning calls
    /// it sequentially), so one buffer set per thread is safe.
    static ENC_SCRATCH: std::cell::RefCell<(Vec<char>, Vec<usize>, Vec<(usize, usize)>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

impl Tokenizer {
    /// Parse GGUF metadata (`tokenizer.ggml.tokens`, `.token_type`, `.merges`)
    /// directly from the model file. Only the metadata section is read; tensor
    /// data is never touched. The file is mmap'd and parsed in place so the
    /// token/merge arrays need no per-string allocation (only the token string
    /// bytes are packed into `arena`; merge strings are consumed as slices).
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let mapped = MappedFile::open(path)?;
        let data = mapped.bytes();
        let mut r = SliceCur::new(data);

        let magic = r.take(4).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if magic != b"GGUF" {
            return Err(format!("{} is not a GGUF file", path.display()));
        }
        let version = r.u32().map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let _tensor_count = r.u64()?;
        let kv_count = r.u64()?;

        let mut arena: Vec<u8> = Vec::new();
        let mut token_spans: Option<Vec<(u32, u32)>> = None;
        let mut token_types_raw: Option<Vec<u32>> = None;
        // `tokenizer.ggml.merges` needs the vocabulary for its id lookups;
        // record the byte range of the array now and parse it after the loop
        // (metadata keys may appear in any order).
        let mut merges_span: Option<(usize, usize)> = None;
        let mut tokenizer_model: Option<String> = None;
        // Fast path: when merges appears after tokens+token_type in the
        // metadata (the LFM3 layout), build the vocab and merge table right
        // there and resume the scan after the array, instead of recording
        // the span and walking the array twice. A later duplicate
        // tokens/token_type key invalidates both (see those branches).
        let mut built_vocab: Option<(VocabIndex, Vec<TokenKind>, Vec<bool>, Vec<u32>)> = None;
        let mut built_merges: Option<MergeTable> = None;

        for _ in 0..kv_count {
            let key_b = r.string_bytes()?;
            let key = std::str::from_utf8(key_b).map_err(|e| format!("tokenizer metadata key is not valid UTF-8: {e}"))?;
            let vtype = r.u32()?;
            match key {
                "tokenizer.ggml.tokens" => {
                    if vtype != GGUF_TYPE_ARRAY {
                        return Err(format!("{key}: expected array, got value type {vtype}"));
                    }
                    let elem_ty = r.u32()?;
                    if elem_ty != GGUF_TYPE_STRING {
                        return Err(format!("expected string array, got element type {elem_ty}"));
                    }
                    let len = r.u64()?;
                    if len > (1u64 << 30) {
                        return Err(format!("GGUF string array too large ({len} elements)"));
                    }
                    let len = len as usize;
                    arena.clear();
                    arena.reserve(len * 8);
                    let mut spans = Vec::with_capacity(len);
                    for _ in 0..len {
                        let sb = r.string_bytes()?;
                        std::str::from_utf8(sb).map_err(|e| format!("GGUF string is not valid UTF-8: {e}"))?;
                        let off = arena.len();
                        if off > u32::MAX as usize || sb.len() > u32::MAX as usize {
                            return Err("tokenizer vocabulary metadata too large".into());
                        }
                        arena.extend_from_slice(sb);
                        spans.push((off as u32, sb.len() as u32));
                    }
                    token_spans = Some(spans);
                    built_vocab = None;
                    built_merges = None;
                }
                "tokenizer.ggml.token_type" => {
                    if vtype != GGUF_TYPE_ARRAY {
                        return Err(format!("{key}: expected array, got value type {vtype}"));
                    }
                    let elem_ty = r.u32()?;
                    let elem_size = match elem_ty {
                        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 => 1usize,
                        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => 2,
                        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 => 4,
                        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 => 8,
                        _ => return Err(format!("expected integer array, got element type {elem_ty}")),
                    };
                    let len = r.u64()?;
                    if len > (1u64 << 30) {
                        return Err(format!("GGUF integer array too large ({len} elements)"));
                    }
                    let len = len as usize;
                    let nbytes = len.checked_mul(elem_size).ok_or("GGUF array size overflow")?;
                    let raw = r.take(nbytes)?;
                    let mut out = Vec::with_capacity(len);
                    match elem_size {
                        1 => for &b in raw { out.push(b as u32); },
                        2 => for c in raw.chunks_exact(2) { out.push(u16::from_le_bytes([c[0], c[1]]) as u32); },
                        4 => for c in raw.chunks_exact(4) { out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]])); },
                        _ => for c in raw.chunks_exact(8) {
                            out.push(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as u32);
                        },
                    }
                    token_types_raw = Some(out);
                    built_vocab = None;
                    built_merges = None;
                }
                "tokenizer.ggml.merges" => {
                    if vtype != GGUF_TYPE_ARRAY {
                        return Err(format!("{key}: expected array, got value type {vtype}"));
                    }
                    let elem_ty = r.u32()?;
                    if elem_ty != GGUF_TYPE_STRING {
                        return Err(format!("expected string array, got element type {elem_ty}"));
                    }
                    let len = r.u64()?;
                    if len > (1u64 << 30) {
                        return Err(format!("GGUF string array too large ({len} elements)"));
                    }
                    let start = r.pos;
                    let fast = match (&token_spans, &token_types_raw) {
                        (Some(sp), Some(ty)) => {
                            ty.len() == sp.len() && !sp.is_empty() && sp.len() < (1usize << 20)
                        }
                        _ => false,
                    };
                    merges_span = Some((start, len as usize));
                    if fast {
                        // Vocab and types are already parsed: build the
                        // merge table in place and resume the scan after
                        // the array (no second walk over it).
                        let sp = token_spans.as_ref().unwrap();
                        let ty = token_types_raw.as_ref().unwrap();
                        let vb = build_vocab_index(&arena, sp, ty)?;
                        let (mt, consumed) = build_merge_table(data, start, len as usize, &vb.0, &arena, sp)?;
                        r.pos = start + consumed;
                        built_vocab = Some(vb);
                        built_merges = Some(mt);
                    } else {
                        for _ in 0..len {
                            let n = r.u64()?;
                            if n > (1u64 << 31) {
                                return Err(format!("GGUF string too large ({n} bytes)"));
                            }
                            r.take(n as usize)?;
                        }
                    }
                }
                "tokenizer.ggml.model" => {
                    if vtype != GGUF_TYPE_STRING {
                        return Err(format!("{key}: expected string, got value type {vtype}"));
                    }
                    let sb = r.string_bytes()?;
                    let s = std::str::from_utf8(sb).map_err(|e| format!("GGUF string is not valid UTF-8: {e}"))?;
                    tokenizer_model = Some(s.to_string());
                }
                _ => skip_value_slice(&mut r, vtype).map_err(|e| format!("{key}: {e}"))?,
            }
        }

        if let Some(model) = &tokenizer_model {
            if model != "gpt2" {
                return Err(format!(
                    "unsupported tokenizer.ggml.model {model:?} (only \"gpt2\" is supported)"
                ));
            }
        }
        let spans = token_spans.ok_or_else(|| "GGUF is missing tokenizer.ggml.tokens".to_string())?;
        let token_types =
            token_types_raw.ok_or_else(|| "GGUF is missing tokenizer.ggml.token_type".to_string())?;
        let (merges_start, merges_count) =
            merges_span.ok_or_else(|| "GGUF is missing tokenizer.ggml.merges".to_string())?;
        let n = spans.len();
        if n == 0 {
            return Err("GGUF vocabulary is empty".to_string());
        }
        if n >= (1usize << 20) {
            return Err("GGUF vocabulary is too large".to_string());
        }
        if token_types.len() != n {
            return Err(format!(
                "tokenizer.ggml.token_type has {} entries but tokenizer.ggml.tokens has {n}",
                token_types.len()
            ));
        }

        fn token_str<'a>(arena: &'a [u8], spans: &[(u32, u32)], id: u32) -> &'a str {
            let (o, l) = spans[id as usize];
            // Validated when the token array was parsed.
            unsafe { std::str::from_utf8_unchecked(&arena[o as usize..(o + l) as usize]) }
        }

        let (vocab, kinds, skip_on_decode_special, added_ids) = match built_vocab {
            Some(v) => v,
            None => build_vocab_index(&arena, &spans, &token_types)?,
        };

        // Byte-level alphabet tables.
        let mut byte_to_char = ['\0'; 256];
        let mut byte_to_id = [u32::MAX; 256];
        for b in 0..256usize {
            let ch = gpt2_byte_to_char(b as u8);
            byte_to_char[b] = ch;
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            match vocab.get(&arena, &spans, s.as_bytes()) {
                Some(id) if kinds[id as usize] == TokenKind::Normal => byte_to_id[b] = id,
                _ => {
                    return Err(format!(
                        "vocabulary is missing the GPT-2 byte token for byte 0x{b:02x}"
                    ))
                }
            }
        }

        // Added-token trie.
        let mut trie = vec![TrieNode::default()];
        for &id in &added_ids {
            let content = token_str(&arena, &spans, id);
            if content.is_empty() {
                return Err(format!("added token {id} has empty content"));
            }
            let mut node = 0usize;
            for ch in content.chars() {
                let next = match trie[node].children.iter().find(|&&(c, _)| c == ch) {
                    Some(&(_, next)) => next,
                    None => {
                        let next = trie.len();
                        trie.push(TrieNode::default());
                        trie[node].children.push((ch, next));
                        next
                    }
                };
                node = next;
            }
            if trie[node].token.is_some() {
                return Err(format!("duplicate added token {content:?}"));
            }
            trie[node].token = Some(id);
        }

        // Merges: pair of token ids -> (rank, merged id). Already built by
        // the inline fast path when merges followed tokens+token_type.
        let merges = match built_merges {
            Some(m) => m,
            None => build_merge_table(data, merges_start, merges_count, &vocab, &arena, &spans)?.0,
        };
        // Predecoded byte arena for fast `decode` (see field docs).
        let mut dec_arena: Vec<u8> = Vec::with_capacity(arena.len());
        let mut dec_spans: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
        for (id, &(off, len)) in spans.iter().enumerate() {
            let start = dec_arena.len() as u32;
            let raw = &arena[off as usize..(off + len) as usize];
            if kinds[id] == TokenKind::Normal {
                // Token strings were UTF-8 validated at parse time.
                let s = unsafe { std::str::from_utf8_unchecked(raw) };
                for ch in s.chars() {
                    match gpt2_char_to_byte(ch) {
                        Some(b) => dec_arena.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            dec_arena.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            } else {
                dec_arena.extend_from_slice(raw);
            }
            dec_spans.push((start, dec_arena.len() as u32 - start));
        }
        drop(mapped);
        Ok(Tokenizer {
            arena,
            spans,
            dec_arena,
            dec_spans,
            vocab,
            kinds,
            skip_on_decode_special,
            trie,
            merges,
            byte_to_char,
            byte_to_id,
        })
    }

    /// Encode text, recognizing added / special tokens that occur literally in
    /// the text. Does not add BOS.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 4);
        self.encode_into(text, &mut out);
        out
    }

    /// Decode token ids to UTF-8 text. Bytes from all normal tokens are
    /// concatenated before a lossy UTF-8 conversion. Unused padding ids are
    /// ignored. With `skip_special_tokens`, control/added tokens flagged
    /// special are dropped.
    #[inline]
    fn token_bytes(&self, idx: usize) -> &[u8] {
        let (o, l) = self.spans[idx];
        &self.arena[o as usize..(o + l) as usize]
    }

    #[inline]
    fn token_str(&self, idx: usize) -> &str {
        // Every token string was UTF-8 validated at parse time.
        unsafe { std::str::from_utf8_unchecked(self.token_bytes(idx)) }
    }

    #[inline]
    fn lookup_token(&self, token: &str) -> Option<u32> {
        self.vocab.get(&self.arena, &self.spans, token.as_bytes())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.spans.len() {
                continue;
            }
            match self.kinds[idx] {
                TokenKind::Unused => {}
                TokenKind::Added => {
                    if skip_special_tokens && self.skip_on_decode_special[idx] {
                        continue;
                    }
                    let (o, l) = self.dec_spans[idx];
                    bytes.extend_from_slice(&self.dec_arena[o as usize..(o + l) as usize]);
                }
                TokenKind::Normal => {
                    let (o, l) = self.dec_spans[idx];
                    bytes.extend_from_slice(&self.dec_arena[o as usize..(o + l) as usize]);
                }
            }
        }
        match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }

    /// Look up a token id by its exact token string (GPT-2 byte-level form for
    /// normal tokens, literal form for added tokens).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.lookup_token(token)
    }

    /// Token string for an id, or `None` for out-of-range and unused padding
    /// ids.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        match self.kinds.get(idx) {
            Some(TokenKind::Normal) | Some(TokenKind::Added) => Some(self.token_str(idx)),
            _ => None,
        }
    }

    /// Number of token ids in the GGUF vocabulary (including added tokens and
    /// unused padding slots; 128000 for LFM3-VL-2B).
    pub fn vocab_size(&self) -> usize {
        self.spans.len()
    }

    // -- internals ---------------------------------------------------------

    fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut normal_start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let ch = match text[i..].chars().next() {
                Some(c) => c,
                None => break,
            };
            // Fast path: check the trie root for this char.
            if let Some(&(_, first)) = self.trie[0].children.iter().find(|&&(c, _)| c == ch) {
                let mut node = first;
                let mut j = i + ch.len_utf8();
                let mut best: Option<(u32, usize)> = self.trie[node].token.map(|id| (id, j));
                while j < text.len() {
                    let c2 = match text[j..].chars().next() {
                        Some(c) => c,
                        None => break,
                    };
                    match self.trie[node].children.iter().find(|&&(c, _)| c == c2) {
                        Some(&(_, next)) => {
                            node = next;
                            j += c2.len_utf8();
                            if let Some(id) = self.trie[node].token {
                                best = Some((id, j));
                            }
                        }
                        None => break,
                    }
                }
                if let Some((id, end)) = best {
                    if i > normal_start {
                        self.encode_normal(&text[normal_start..i], out);
                    }
                    out.push(id);
                    i = end;
                    normal_start = end;
                    continue;
                }
            }
            i += ch.len_utf8();
        }
        if normal_start < text.len() {
            self.encode_normal(&text[normal_start..], out);
        }
    }

    fn encode_normal(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // Reusable per-thread scratch (cleared per call): the char/byte-pos
        // vectors were fresh allocations on every encode before.
        ENC_SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let (chars, byte_pos, spans) = &mut *s;
            chars.clear();
            byte_pos.clear();
            spans.clear();
            chars.reserve(text.len());
            byte_pos.reserve(text.len() + 1);
            for (b, ch) in text.char_indices() {
                chars.push(ch);
                byte_pos.push(b);
            }
            byte_pos.push(text.len());
            pretokenize(chars, spans);
            for &(a, b) in spans.iter() {
                let piece = &text[byte_pos[a]..byte_pos[b]];
                self.bpe(piece, out);
            }
        });
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        // Byte-level unicode form of the piece.
        let mut encoded = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            encoded.push(self.byte_to_char[b as usize]);
        }
        // `ignore_merges`: a pre-token that is itself a vocabulary token is
        // emitted directly, without consulting merges.
        if let Some(id) = self.lookup_token(encoded.as_str()) {
            if self.kinds[id as usize] == TokenKind::Normal {
                out.push(id);
                return;
            }
        }

        let syms: Vec<u32> = bytes
            .iter()
            .map(|&b| self.byte_to_id[b as usize])
            .collect();
        if syms.len() <= 1 {
            out.extend_from_slice(&syms);
            return;
        }
        if syms.len() <= 16 {
            // Small-n reference merge on a stack buffer: same
            // lowest-rank/leftmost semantics as the heap path below,
            // without its four allocations for the common tiny pieces.
            let mut ids = [0u32; 16];
            ids[..syms.len()].copy_from_slice(&syms);
            let mut len = syms.len();
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for k in 0..len - 1 {
                    let key = ((ids[k] as u64) << 32) | ids[k + 1] as u64;
                    if let Some((rank, merged)) = self.merges.get(key) {
                        let better = match best {
                            None => true,
                            Some((br, _, _)) => rank < br,
                        };
                        if better {
                            best = Some((rank, k, merged));
                        }
                    }
                }
                let Some((_, k, merged)) = best else { break };
                ids[k] = merged;
                ids.copy_within(k + 2..len, k + 1);
                len -= 1;
            }
            out.extend_from_slice(&ids[..len]);
            return;
        }
        // Exact leftmost-lowest-rank one-at-a-time merging (the reference
        // BPE semantics for this merge table, whose ranks are not in
        // creation order, so merging all occurrences of a pair per pass
        // would change the result), implemented with a lazy priority queue
        // over a doubly-linked list: O((n + merges) log n) instead of the
        // previous O(n) rescan + O(n) remove per merge (O(n^2) per
        // pretoken; seconds on a 20k-char single word). Heap order is
        // (rank, left index), matching the old left-to-right scan's
        // lowest-rank, leftmost-on-ties choice; stale entries are skipped
        // by revalidating the pair at pop time.
        let n = syms.len();
        const NONE: usize = usize::MAX;
        let mut ids = syms;
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { NONE }).collect();
        let mut alive = vec![true; n];
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::new();
        let pair_key = |a: u32, b: u32| -> u64 { ((a as u64) << 32) | b as u64 };
        for k in 0..n - 1 {
            if let Some((rank, _)) = self.merges.get(pair_key(ids[k], ids[k + 1])) {
                heap.push(std::cmp::Reverse((rank, k)));
            }
        }
        while let Some(std::cmp::Reverse((rank, k))) = heap.pop() {
            if !alive[k] {
                continue;
            }
            let r = next[k];
            if r == NONE {
                continue;
            }
            let merged = match self.merges.get(pair_key(ids[k], ids[r])) {
                Some((r2, merged)) if r2 == rank => merged,
                _ => continue,
            };
            // Merge r into k and relink.
            ids[k] = merged;
            alive[r] = false;
            let rr = next[r];
            next[k] = rr;
            if rr != NONE {
                prev[rr] = k;
            }
            let p = prev[k];
            if p != NONE {
                if let Some((rk, _)) = self.merges.get(pair_key(ids[p], ids[k])) {
                    heap.push(std::cmp::Reverse((rk, p)));
                }
            }
            if rr != NONE {
                if let Some((rk, _)) = self.merges.get(pair_key(ids[k], ids[rr])) {
                    heap.push(std::cmp::Reverse((rk, k)));
                }
            }
        }
        // Node 0 is always the head: the leftmost node is never unlinked.
        let mut cur = 0usize;
        while cur != NONE {
            out.push(ids[cur]);
            cur = next[cur];
        }
    }
}

// ---------------------------------------------------------------------------
// Unicode tables and embedded reference vectors
// ---------------------------------------------------------------------------

// Generated from Unicode 16.0.0 general categories (Python unicodedata).
// LETTER_RANGES: \p{L}; NUMBER_RANGES: \p{N}; WHITESPACE_RANGES: \s (White_Space).

static LETTER_RANGES: &[(u32, u32)] = &[
    (0x0041, 0x005a), (0x0061, 0x007a), (0x00aa, 0x00aa), (0x00b5, 0x00b5),
    (0x00ba, 0x00ba), (0x00c0, 0x00d6), (0x00d8, 0x00f6), (0x00f8, 0x02c1),
    (0x02c6, 0x02d1), (0x02e0, 0x02e4), (0x02ec, 0x02ec), (0x02ee, 0x02ee),
    (0x0370, 0x0374), (0x0376, 0x0377), (0x037a, 0x037d), (0x037f, 0x037f),
    (0x0386, 0x0386), (0x0388, 0x038a), (0x038c, 0x038c), (0x038e, 0x03a1),
    (0x03a3, 0x03f5), (0x03f7, 0x0481), (0x048a, 0x052f), (0x0531, 0x0556),
    (0x0559, 0x0559), (0x0560, 0x0588), (0x05d0, 0x05ea), (0x05ef, 0x05f2),
    (0x0620, 0x064a), (0x066e, 0x066f), (0x0671, 0x06d3), (0x06d5, 0x06d5),
    (0x06e5, 0x06e6), (0x06ee, 0x06ef), (0x06fa, 0x06fc), (0x06ff, 0x06ff),
    (0x0710, 0x0710), (0x0712, 0x072f), (0x074d, 0x07a5), (0x07b1, 0x07b1),
    (0x07ca, 0x07ea), (0x07f4, 0x07f5), (0x07fa, 0x07fa), (0x0800, 0x0815),
    (0x081a, 0x081a), (0x0824, 0x0824), (0x0828, 0x0828), (0x0840, 0x0858),
    (0x0860, 0x086a), (0x0870, 0x0887), (0x0889, 0x088e), (0x08a0, 0x08c9),
    (0x0904, 0x0939), (0x093d, 0x093d), (0x0950, 0x0950), (0x0958, 0x0961),
    (0x0971, 0x0980), (0x0985, 0x098c), (0x098f, 0x0990), (0x0993, 0x09a8),
    (0x09aa, 0x09b0), (0x09b2, 0x09b2), (0x09b6, 0x09b9), (0x09bd, 0x09bd),
    (0x09ce, 0x09ce), (0x09dc, 0x09dd), (0x09df, 0x09e1), (0x09f0, 0x09f1),
    (0x09fc, 0x09fc), (0x0a05, 0x0a0a), (0x0a0f, 0x0a10), (0x0a13, 0x0a28),
    (0x0a2a, 0x0a30), (0x0a32, 0x0a33), (0x0a35, 0x0a36), (0x0a38, 0x0a39),
    (0x0a59, 0x0a5c), (0x0a5e, 0x0a5e), (0x0a72, 0x0a74), (0x0a85, 0x0a8d),
    (0x0a8f, 0x0a91), (0x0a93, 0x0aa8), (0x0aaa, 0x0ab0), (0x0ab2, 0x0ab3),
    (0x0ab5, 0x0ab9), (0x0abd, 0x0abd), (0x0ad0, 0x0ad0), (0x0ae0, 0x0ae1),
    (0x0af9, 0x0af9), (0x0b05, 0x0b0c), (0x0b0f, 0x0b10), (0x0b13, 0x0b28),
    (0x0b2a, 0x0b30), (0x0b32, 0x0b33), (0x0b35, 0x0b39), (0x0b3d, 0x0b3d),
    (0x0b5c, 0x0b5d), (0x0b5f, 0x0b61), (0x0b71, 0x0b71), (0x0b83, 0x0b83),
    (0x0b85, 0x0b8a), (0x0b8e, 0x0b90), (0x0b92, 0x0b95), (0x0b99, 0x0b9a),
    (0x0b9c, 0x0b9c), (0x0b9e, 0x0b9f), (0x0ba3, 0x0ba4), (0x0ba8, 0x0baa),
    (0x0bae, 0x0bb9), (0x0bd0, 0x0bd0), (0x0c05, 0x0c0c), (0x0c0e, 0x0c10),
    (0x0c12, 0x0c28), (0x0c2a, 0x0c39), (0x0c3d, 0x0c3d), (0x0c58, 0x0c5a),
    (0x0c5d, 0x0c5d), (0x0c60, 0x0c61), (0x0c80, 0x0c80), (0x0c85, 0x0c8c),
    (0x0c8e, 0x0c90), (0x0c92, 0x0ca8), (0x0caa, 0x0cb3), (0x0cb5, 0x0cb9),
    (0x0cbd, 0x0cbd), (0x0cdd, 0x0cde), (0x0ce0, 0x0ce1), (0x0cf1, 0x0cf2),
    (0x0d04, 0x0d0c), (0x0d0e, 0x0d10), (0x0d12, 0x0d3a), (0x0d3d, 0x0d3d),
    (0x0d4e, 0x0d4e), (0x0d54, 0x0d56), (0x0d5f, 0x0d61), (0x0d7a, 0x0d7f),
    (0x0d85, 0x0d96), (0x0d9a, 0x0db1), (0x0db3, 0x0dbb), (0x0dbd, 0x0dbd),
    (0x0dc0, 0x0dc6), (0x0e01, 0x0e30), (0x0e32, 0x0e33), (0x0e40, 0x0e46),
    (0x0e81, 0x0e82), (0x0e84, 0x0e84), (0x0e86, 0x0e8a), (0x0e8c, 0x0ea3),
    (0x0ea5, 0x0ea5), (0x0ea7, 0x0eb0), (0x0eb2, 0x0eb3), (0x0ebd, 0x0ebd),
    (0x0ec0, 0x0ec4), (0x0ec6, 0x0ec6), (0x0edc, 0x0edf), (0x0f00, 0x0f00),
    (0x0f40, 0x0f47), (0x0f49, 0x0f6c), (0x0f88, 0x0f8c), (0x1000, 0x102a),
    (0x103f, 0x103f), (0x1050, 0x1055), (0x105a, 0x105d), (0x1061, 0x1061),
    (0x1065, 0x1066), (0x106e, 0x1070), (0x1075, 0x1081), (0x108e, 0x108e),
    (0x10a0, 0x10c5), (0x10c7, 0x10c7), (0x10cd, 0x10cd), (0x10d0, 0x10fa),
    (0x10fc, 0x1248), (0x124a, 0x124d), (0x1250, 0x1256), (0x1258, 0x1258),
    (0x125a, 0x125d), (0x1260, 0x1288), (0x128a, 0x128d), (0x1290, 0x12b0),
    (0x12b2, 0x12b5), (0x12b8, 0x12be), (0x12c0, 0x12c0), (0x12c2, 0x12c5),
    (0x12c8, 0x12d6), (0x12d8, 0x1310), (0x1312, 0x1315), (0x1318, 0x135a),
    (0x1380, 0x138f), (0x13a0, 0x13f5), (0x13f8, 0x13fd), (0x1401, 0x166c),
    (0x166f, 0x167f), (0x1681, 0x169a), (0x16a0, 0x16ea), (0x16f1, 0x16f8),
    (0x1700, 0x1711), (0x171f, 0x1731), (0x1740, 0x1751), (0x1760, 0x176c),
    (0x176e, 0x1770), (0x1780, 0x17b3), (0x17d7, 0x17d7), (0x17dc, 0x17dc),
    (0x1820, 0x1878), (0x1880, 0x1884), (0x1887, 0x18a8), (0x18aa, 0x18aa),
    (0x18b0, 0x18f5), (0x1900, 0x191e), (0x1950, 0x196d), (0x1970, 0x1974),
    (0x1980, 0x19ab), (0x19b0, 0x19c9), (0x1a00, 0x1a16), (0x1a20, 0x1a54),
    (0x1aa7, 0x1aa7), (0x1b05, 0x1b33), (0x1b45, 0x1b4c), (0x1b83, 0x1ba0),
    (0x1bae, 0x1baf), (0x1bba, 0x1be5), (0x1c00, 0x1c23), (0x1c4d, 0x1c4f),
    (0x1c5a, 0x1c7d), (0x1c80, 0x1c8a), (0x1c90, 0x1cba), (0x1cbd, 0x1cbf),
    (0x1ce9, 0x1cec), (0x1cee, 0x1cf3), (0x1cf5, 0x1cf6), (0x1cfa, 0x1cfa),
    (0x1d00, 0x1dbf), (0x1e00, 0x1f15), (0x1f18, 0x1f1d), (0x1f20, 0x1f45),
    (0x1f48, 0x1f4d), (0x1f50, 0x1f57), (0x1f59, 0x1f59), (0x1f5b, 0x1f5b),
    (0x1f5d, 0x1f5d), (0x1f5f, 0x1f7d), (0x1f80, 0x1fb4), (0x1fb6, 0x1fbc),
    (0x1fbe, 0x1fbe), (0x1fc2, 0x1fc4), (0x1fc6, 0x1fcc), (0x1fd0, 0x1fd3),
    (0x1fd6, 0x1fdb), (0x1fe0, 0x1fec), (0x1ff2, 0x1ff4), (0x1ff6, 0x1ffc),
    (0x2071, 0x2071), (0x207f, 0x207f), (0x2090, 0x209c), (0x2102, 0x2102),
    (0x2107, 0x2107), (0x210a, 0x2113), (0x2115, 0x2115), (0x2119, 0x211d),
    (0x2124, 0x2124), (0x2126, 0x2126), (0x2128, 0x2128), (0x212a, 0x212d),
    (0x212f, 0x2139), (0x213c, 0x213f), (0x2145, 0x2149), (0x214e, 0x214e),
    (0x2183, 0x2184), (0x2c00, 0x2ce4), (0x2ceb, 0x2cee), (0x2cf2, 0x2cf3),
    (0x2d00, 0x2d25), (0x2d27, 0x2d27), (0x2d2d, 0x2d2d), (0x2d30, 0x2d67),
    (0x2d6f, 0x2d6f), (0x2d80, 0x2d96), (0x2da0, 0x2da6), (0x2da8, 0x2dae),
    (0x2db0, 0x2db6), (0x2db8, 0x2dbe), (0x2dc0, 0x2dc6), (0x2dc8, 0x2dce),
    (0x2dd0, 0x2dd6), (0x2dd8, 0x2dde), (0x2e2f, 0x2e2f), (0x3005, 0x3006),
    (0x3031, 0x3035), (0x303b, 0x303c), (0x3041, 0x3096), (0x309d, 0x309f),
    (0x30a1, 0x30fa), (0x30fc, 0x30ff), (0x3105, 0x312f), (0x3131, 0x318e),
    (0x31a0, 0x31bf), (0x31f0, 0x31ff), (0x3400, 0x4dbf), (0x4e00, 0xa48c),
    (0xa4d0, 0xa4fd), (0xa500, 0xa60c), (0xa610, 0xa61f), (0xa62a, 0xa62b),
    (0xa640, 0xa66e), (0xa67f, 0xa69d), (0xa6a0, 0xa6e5), (0xa717, 0xa71f),
    (0xa722, 0xa788), (0xa78b, 0xa7cd), (0xa7d0, 0xa7d1), (0xa7d3, 0xa7d3),
    (0xa7d5, 0xa7dc), (0xa7f2, 0xa801), (0xa803, 0xa805), (0xa807, 0xa80a),
    (0xa80c, 0xa822), (0xa840, 0xa873), (0xa882, 0xa8b3), (0xa8f2, 0xa8f7),
    (0xa8fb, 0xa8fb), (0xa8fd, 0xa8fe), (0xa90a, 0xa925), (0xa930, 0xa946),
    (0xa960, 0xa97c), (0xa984, 0xa9b2), (0xa9cf, 0xa9cf), (0xa9e0, 0xa9e4),
    (0xa9e6, 0xa9ef), (0xa9fa, 0xa9fe), (0xaa00, 0xaa28), (0xaa40, 0xaa42),
    (0xaa44, 0xaa4b), (0xaa60, 0xaa76), (0xaa7a, 0xaa7a), (0xaa7e, 0xaaaf),
    (0xaab1, 0xaab1), (0xaab5, 0xaab6), (0xaab9, 0xaabd), (0xaac0, 0xaac0),
    (0xaac2, 0xaac2), (0xaadb, 0xaadd), (0xaae0, 0xaaea), (0xaaf2, 0xaaf4),
    (0xab01, 0xab06), (0xab09, 0xab0e), (0xab11, 0xab16), (0xab20, 0xab26),
    (0xab28, 0xab2e), (0xab30, 0xab5a), (0xab5c, 0xab69), (0xab70, 0xabe2),
    (0xac00, 0xd7a3), (0xd7b0, 0xd7c6), (0xd7cb, 0xd7fb), (0xf900, 0xfa6d),
    (0xfa70, 0xfad9), (0xfb00, 0xfb06), (0xfb13, 0xfb17), (0xfb1d, 0xfb1d),
    (0xfb1f, 0xfb28), (0xfb2a, 0xfb36), (0xfb38, 0xfb3c), (0xfb3e, 0xfb3e),
    (0xfb40, 0xfb41), (0xfb43, 0xfb44), (0xfb46, 0xfbb1), (0xfbd3, 0xfd3d),
    (0xfd50, 0xfd8f), (0xfd92, 0xfdc7), (0xfdf0, 0xfdfb), (0xfe70, 0xfe74),
    (0xfe76, 0xfefc), (0xff21, 0xff3a), (0xff41, 0xff5a), (0xff66, 0xffbe),
    (0xffc2, 0xffc7), (0xffca, 0xffcf), (0xffd2, 0xffd7), (0xffda, 0xffdc),
    (0x10000, 0x1000b), (0x1000d, 0x10026), (0x10028, 0x1003a), (0x1003c, 0x1003d),
    (0x1003f, 0x1004d), (0x10050, 0x1005d), (0x10080, 0x100fa), (0x10280, 0x1029c),
    (0x102a0, 0x102d0), (0x10300, 0x1031f), (0x1032d, 0x10340), (0x10342, 0x10349),
    (0x10350, 0x10375), (0x10380, 0x1039d), (0x103a0, 0x103c3), (0x103c8, 0x103cf),
    (0x10400, 0x1049d), (0x104b0, 0x104d3), (0x104d8, 0x104fb), (0x10500, 0x10527),
    (0x10530, 0x10563), (0x10570, 0x1057a), (0x1057c, 0x1058a), (0x1058c, 0x10592),
    (0x10594, 0x10595), (0x10597, 0x105a1), (0x105a3, 0x105b1), (0x105b3, 0x105b9),
    (0x105bb, 0x105bc), (0x105c0, 0x105f3), (0x10600, 0x10736), (0x10740, 0x10755),
    (0x10760, 0x10767), (0x10780, 0x10785), (0x10787, 0x107b0), (0x107b2, 0x107ba),
    (0x10800, 0x10805), (0x10808, 0x10808), (0x1080a, 0x10835), (0x10837, 0x10838),
    (0x1083c, 0x1083c), (0x1083f, 0x10855), (0x10860, 0x10876), (0x10880, 0x1089e),
    (0x108e0, 0x108f2), (0x108f4, 0x108f5), (0x10900, 0x10915), (0x10920, 0x10939),
    (0x10980, 0x109b7), (0x109be, 0x109bf), (0x10a00, 0x10a00), (0x10a10, 0x10a13),
    (0x10a15, 0x10a17), (0x10a19, 0x10a35), (0x10a60, 0x10a7c), (0x10a80, 0x10a9c),
    (0x10ac0, 0x10ac7), (0x10ac9, 0x10ae4), (0x10b00, 0x10b35), (0x10b40, 0x10b55),
    (0x10b60, 0x10b72), (0x10b80, 0x10b91), (0x10c00, 0x10c48), (0x10c80, 0x10cb2),
    (0x10cc0, 0x10cf2), (0x10d00, 0x10d23), (0x10d4a, 0x10d65), (0x10d6f, 0x10d85),
    (0x10e80, 0x10ea9), (0x10eb0, 0x10eb1), (0x10ec2, 0x10ec4), (0x10f00, 0x10f1c),
    (0x10f27, 0x10f27), (0x10f30, 0x10f45), (0x10f70, 0x10f81), (0x10fb0, 0x10fc4),
    (0x10fe0, 0x10ff6), (0x11003, 0x11037), (0x11071, 0x11072), (0x11075, 0x11075),
    (0x11083, 0x110af), (0x110d0, 0x110e8), (0x11103, 0x11126), (0x11144, 0x11144),
    (0x11147, 0x11147), (0x11150, 0x11172), (0x11176, 0x11176), (0x11183, 0x111b2),
    (0x111c1, 0x111c4), (0x111da, 0x111da), (0x111dc, 0x111dc), (0x11200, 0x11211),
    (0x11213, 0x1122b), (0x1123f, 0x11240), (0x11280, 0x11286), (0x11288, 0x11288),
    (0x1128a, 0x1128d), (0x1128f, 0x1129d), (0x1129f, 0x112a8), (0x112b0, 0x112de),
    (0x11305, 0x1130c), (0x1130f, 0x11310), (0x11313, 0x11328), (0x1132a, 0x11330),
    (0x11332, 0x11333), (0x11335, 0x11339), (0x1133d, 0x1133d), (0x11350, 0x11350),
    (0x1135d, 0x11361), (0x11380, 0x11389), (0x1138b, 0x1138b), (0x1138e, 0x1138e),
    (0x11390, 0x113b5), (0x113b7, 0x113b7), (0x113d1, 0x113d1), (0x113d3, 0x113d3),
    (0x11400, 0x11434), (0x11447, 0x1144a), (0x1145f, 0x11461), (0x11480, 0x114af),
    (0x114c4, 0x114c5), (0x114c7, 0x114c7), (0x11580, 0x115ae), (0x115d8, 0x115db),
    (0x11600, 0x1162f), (0x11644, 0x11644), (0x11680, 0x116aa), (0x116b8, 0x116b8),
    (0x11700, 0x1171a), (0x11740, 0x11746), (0x11800, 0x1182b), (0x118a0, 0x118df),
    (0x118ff, 0x11906), (0x11909, 0x11909), (0x1190c, 0x11913), (0x11915, 0x11916),
    (0x11918, 0x1192f), (0x1193f, 0x1193f), (0x11941, 0x11941), (0x119a0, 0x119a7),
    (0x119aa, 0x119d0), (0x119e1, 0x119e1), (0x119e3, 0x119e3), (0x11a00, 0x11a00),
    (0x11a0b, 0x11a32), (0x11a3a, 0x11a3a), (0x11a50, 0x11a50), (0x11a5c, 0x11a89),
    (0x11a9d, 0x11a9d), (0x11ab0, 0x11af8), (0x11bc0, 0x11be0), (0x11c00, 0x11c08),
    (0x11c0a, 0x11c2e), (0x11c40, 0x11c40), (0x11c72, 0x11c8f), (0x11d00, 0x11d06),
    (0x11d08, 0x11d09), (0x11d0b, 0x11d30), (0x11d46, 0x11d46), (0x11d60, 0x11d65),
    (0x11d67, 0x11d68), (0x11d6a, 0x11d89), (0x11d98, 0x11d98), (0x11ee0, 0x11ef2),
    (0x11f02, 0x11f02), (0x11f04, 0x11f10), (0x11f12, 0x11f33), (0x11fb0, 0x11fb0),
    (0x12000, 0x12399), (0x12480, 0x12543), (0x12f90, 0x12ff0), (0x13000, 0x1342f),
    (0x13441, 0x13446), (0x13460, 0x143fa), (0x14400, 0x14646), (0x16100, 0x1611d),
    (0x16800, 0x16a38), (0x16a40, 0x16a5e), (0x16a70, 0x16abe), (0x16ad0, 0x16aed),
    (0x16b00, 0x16b2f), (0x16b40, 0x16b43), (0x16b63, 0x16b77), (0x16b7d, 0x16b8f),
    (0x16d40, 0x16d6c), (0x16e40, 0x16e7f), (0x16f00, 0x16f4a), (0x16f50, 0x16f50),
    (0x16f93, 0x16f9f), (0x16fe0, 0x16fe1), (0x16fe3, 0x16fe3), (0x17000, 0x187f7),
    (0x18800, 0x18cd5), (0x18cff, 0x18d08), (0x1aff0, 0x1aff3), (0x1aff5, 0x1affb),
    (0x1affd, 0x1affe), (0x1b000, 0x1b122), (0x1b132, 0x1b132), (0x1b150, 0x1b152),
    (0x1b155, 0x1b155), (0x1b164, 0x1b167), (0x1b170, 0x1b2fb), (0x1bc00, 0x1bc6a),
    (0x1bc70, 0x1bc7c), (0x1bc80, 0x1bc88), (0x1bc90, 0x1bc99), (0x1d400, 0x1d454),
    (0x1d456, 0x1d49c), (0x1d49e, 0x1d49f), (0x1d4a2, 0x1d4a2), (0x1d4a5, 0x1d4a6),
    (0x1d4a9, 0x1d4ac), (0x1d4ae, 0x1d4b9), (0x1d4bb, 0x1d4bb), (0x1d4bd, 0x1d4c3),
    (0x1d4c5, 0x1d505), (0x1d507, 0x1d50a), (0x1d50d, 0x1d514), (0x1d516, 0x1d51c),
    (0x1d51e, 0x1d539), (0x1d53b, 0x1d53e), (0x1d540, 0x1d544), (0x1d546, 0x1d546),
    (0x1d54a, 0x1d550), (0x1d552, 0x1d6a5), (0x1d6a8, 0x1d6c0), (0x1d6c2, 0x1d6da),
    (0x1d6dc, 0x1d6fa), (0x1d6fc, 0x1d714), (0x1d716, 0x1d734), (0x1d736, 0x1d74e),
    (0x1d750, 0x1d76e), (0x1d770, 0x1d788), (0x1d78a, 0x1d7a8), (0x1d7aa, 0x1d7c2),
    (0x1d7c4, 0x1d7cb), (0x1df00, 0x1df1e), (0x1df25, 0x1df2a), (0x1e030, 0x1e06d),
    (0x1e100, 0x1e12c), (0x1e137, 0x1e13d), (0x1e14e, 0x1e14e), (0x1e290, 0x1e2ad),
    (0x1e2c0, 0x1e2eb), (0x1e4d0, 0x1e4eb), (0x1e5d0, 0x1e5ed), (0x1e5f0, 0x1e5f0),
    (0x1e7e0, 0x1e7e6), (0x1e7e8, 0x1e7eb), (0x1e7ed, 0x1e7ee), (0x1e7f0, 0x1e7fe),
    (0x1e800, 0x1e8c4), (0x1e900, 0x1e943), (0x1e94b, 0x1e94b), (0x1ee00, 0x1ee03),
    (0x1ee05, 0x1ee1f), (0x1ee21, 0x1ee22), (0x1ee24, 0x1ee24), (0x1ee27, 0x1ee27),
    (0x1ee29, 0x1ee32), (0x1ee34, 0x1ee37), (0x1ee39, 0x1ee39), (0x1ee3b, 0x1ee3b),
    (0x1ee42, 0x1ee42), (0x1ee47, 0x1ee47), (0x1ee49, 0x1ee49), (0x1ee4b, 0x1ee4b),
    (0x1ee4d, 0x1ee4f), (0x1ee51, 0x1ee52), (0x1ee54, 0x1ee54), (0x1ee57, 0x1ee57),
    (0x1ee59, 0x1ee59), (0x1ee5b, 0x1ee5b), (0x1ee5d, 0x1ee5d), (0x1ee5f, 0x1ee5f),
    (0x1ee61, 0x1ee62), (0x1ee64, 0x1ee64), (0x1ee67, 0x1ee6a), (0x1ee6c, 0x1ee72),
    (0x1ee74, 0x1ee77), (0x1ee79, 0x1ee7c), (0x1ee7e, 0x1ee7e), (0x1ee80, 0x1ee89),
    (0x1ee8b, 0x1ee9b), (0x1eea1, 0x1eea3), (0x1eea5, 0x1eea9), (0x1eeab, 0x1eebb),
    (0x20000, 0x2a6df), (0x2a700, 0x2b739), (0x2b740, 0x2b81d), (0x2b820, 0x2cea1),
    (0x2ceb0, 0x2ebe0), (0x2ebf0, 0x2ee5d), (0x2f800, 0x2fa1d), (0x30000, 0x3134a),
    (0x31350, 0x323af),
];

static NUMBER_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039), (0x00b2, 0x00b3), (0x00b9, 0x00b9), (0x00bc, 0x00be),
    (0x0660, 0x0669), (0x06f0, 0x06f9), (0x07c0, 0x07c9), (0x0966, 0x096f),
    (0x09e6, 0x09ef), (0x09f4, 0x09f9), (0x0a66, 0x0a6f), (0x0ae6, 0x0aef),
    (0x0b66, 0x0b6f), (0x0b72, 0x0b77), (0x0be6, 0x0bf2), (0x0c66, 0x0c6f),
    (0x0c78, 0x0c7e), (0x0ce6, 0x0cef), (0x0d58, 0x0d5e), (0x0d66, 0x0d78),
    (0x0de6, 0x0def), (0x0e50, 0x0e59), (0x0ed0, 0x0ed9), (0x0f20, 0x0f33),
    (0x1040, 0x1049), (0x1090, 0x1099), (0x1369, 0x137c), (0x16ee, 0x16f0),
    (0x17e0, 0x17e9), (0x17f0, 0x17f9), (0x1810, 0x1819), (0x1946, 0x194f),
    (0x19d0, 0x19da), (0x1a80, 0x1a89), (0x1a90, 0x1a99), (0x1b50, 0x1b59),
    (0x1bb0, 0x1bb9), (0x1c40, 0x1c49), (0x1c50, 0x1c59), (0x2070, 0x2070),
    (0x2074, 0x2079), (0x2080, 0x2089), (0x2150, 0x2182), (0x2185, 0x2189),
    (0x2460, 0x249b), (0x24ea, 0x24ff), (0x2776, 0x2793), (0x2cfd, 0x2cfd),
    (0x3007, 0x3007), (0x3021, 0x3029), (0x3038, 0x303a), (0x3192, 0x3195),
    (0x3220, 0x3229), (0x3248, 0x324f), (0x3251, 0x325f), (0x3280, 0x3289),
    (0x32b1, 0x32bf), (0xa620, 0xa629), (0xa6e6, 0xa6ef), (0xa830, 0xa835),
    (0xa8d0, 0xa8d9), (0xa900, 0xa909), (0xa9d0, 0xa9d9), (0xa9f0, 0xa9f9),
    (0xaa50, 0xaa59), (0xabf0, 0xabf9), (0xff10, 0xff19), (0x10107, 0x10133),
    (0x10140, 0x10178), (0x1018a, 0x1018b), (0x102e1, 0x102fb), (0x10320, 0x10323),
    (0x10341, 0x10341), (0x1034a, 0x1034a), (0x103d1, 0x103d5), (0x104a0, 0x104a9),
    (0x10858, 0x1085f), (0x10879, 0x1087f), (0x108a7, 0x108af), (0x108fb, 0x108ff),
    (0x10916, 0x1091b), (0x109bc, 0x109bd), (0x109c0, 0x109cf), (0x109d2, 0x109ff),
    (0x10a40, 0x10a48), (0x10a7d, 0x10a7e), (0x10a9d, 0x10a9f), (0x10aeb, 0x10aef),
    (0x10b58, 0x10b5f), (0x10b78, 0x10b7f), (0x10ba9, 0x10baf), (0x10cfa, 0x10cff),
    (0x10d30, 0x10d39), (0x10d40, 0x10d49), (0x10e60, 0x10e7e), (0x10f1d, 0x10f26),
    (0x10f51, 0x10f54), (0x10fc5, 0x10fcb), (0x11052, 0x1106f), (0x110f0, 0x110f9),
    (0x11136, 0x1113f), (0x111d0, 0x111d9), (0x111e1, 0x111f4), (0x112f0, 0x112f9),
    (0x11450, 0x11459), (0x114d0, 0x114d9), (0x11650, 0x11659), (0x116c0, 0x116c9),
    (0x116d0, 0x116e3), (0x11730, 0x1173b), (0x118e0, 0x118f2), (0x11950, 0x11959),
    (0x11bf0, 0x11bf9), (0x11c50, 0x11c6c), (0x11d50, 0x11d59), (0x11da0, 0x11da9),
    (0x11f50, 0x11f59), (0x11fc0, 0x11fd4), (0x12400, 0x1246e), (0x16130, 0x16139),
    (0x16a60, 0x16a69), (0x16ac0, 0x16ac9), (0x16b50, 0x16b59), (0x16b5b, 0x16b61),
    (0x16d70, 0x16d79), (0x16e80, 0x16e96), (0x1ccf0, 0x1ccf9), (0x1d2c0, 0x1d2d3),
    (0x1d2e0, 0x1d2f3), (0x1d360, 0x1d378), (0x1d7ce, 0x1d7ff), (0x1e140, 0x1e149),
    (0x1e2f0, 0x1e2f9), (0x1e4f0, 0x1e4f9), (0x1e5f1, 0x1e5fa), (0x1e8c7, 0x1e8cf),
    (0x1e950, 0x1e959), (0x1ec71, 0x1ecab), (0x1ecad, 0x1ecaf), (0x1ecb1, 0x1ecb4),
    (0x1ed01, 0x1ed2d), (0x1ed2f, 0x1ed3d), (0x1f100, 0x1f10c), (0x1fbf0, 0x1fbf9),
];

static WHITESPACE_RANGES: &[(u32, u32)] = &[
    (0x0009, 0x000d), (0x0020, 0x0020), (0x0085, 0x0085), (0x00a0, 0x00a0),
    (0x1680, 0x1680), (0x2000, 0x200a), (0x2028, 0x2029), (0x202f, 0x202f),
    (0x205f, 0x205f), (0x3000, 0x3000),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    // Generated on Che with HuggingFace `tokenizers` (tokenizer.json, gpt2/lfm2 ByteLevel BPE).
    // Each entry is (text, expected ids). proto implementation verified == HF for all entries.
    const REF_CASES: &[(&str, &[u32])] = &[
        ("", &[]),
        ("Hello world", &[35808, 1530]),
        ("Hello, world!", &[35808, 20, 1530, 9]),
        ("hello", &[52071]),
        ("The quick brown fox jumps over the lazy dog.", &[597, 4104, 10299, 35886, 56085, 890, 278, 45698, 4448, 22]),
        ("<|startoftext|>Hello", &[124894, 35808]),
        ("<|im_start|>user\nHello<|im_end|>", &[124899, 5922, 207, 35808, 124900]),
        ("<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", &[124894, 124899, 23630, 207, 3582, 437, 11037, 22, 124900, 207, 124899, 5922, 207, 41619, 124900, 207, 124899, 63514, 207]),
        ("<think>Let me think.\n</think>\n\nAnswer: 42", &[124901, 7731, 622, 2038, 318, 124902, 8, 39630, 34, 229, 3843]),
        ("a<think>b</think>c", &[73, 124901, 74, 124902, 75]),
        ("<think><think></think></think>", &[124901, 124901, 124902, 124902]),
        ("<|image|><|vision_start|><|vision_end|><|video|><|img_row_1_col_1|><|img_row_10_col_10|>", &[125030, 125009, 125010, 125029, 124908, 125007]),
        ("<image>x<|image|>", &[124907, 96, 125030]),
        ("<|tool_list_start|><tools><tool_call><function=foo><parameter=x>1</parameter></function></tool_call></tools><|tool_list_end|>", &[124903, 125017, 125019, 125021, 20406, 38, 125023, 96, 38, 25, 125024, 125022, 125020, 125018, 124904]),
        ("<|tool_call_start|>x<|tool_call_end|>", &[124905, 96, 124906]),
        ("<|pad|><|endoftext|>a<|endoftext|><|pad|>", &[124893, 124895, 73, 124895, 124893]),
        ("x<|im_start|>y<|im_end|>z", &[96, 124899, 97, 124900, 98]),
        ("prefix<|im_end|>suffix", &[62584, 124900, 91, 57152]),
        ("a<|im_start|>b<|im_start|>c", &[73, 124899, 74, 124899, 75]),
        ("no<|im_start|>no", &[2243, 124899, 2243]),
        ("broken <|im_star and <|im_start and <|im_start| and <|im_start|", &[61574, 927, 100, 333, 9535, 287, 309, 927, 100, 333, 35670, 309, 927, 100, 333, 35670, 100, 309, 927, 100, 333, 35670, 100]),
        ("don't", &[15702, 1400]),
        ("DON'T", &[44, 1831, 32139]),
        ("Don'T", &[9626, 32139]),
        ("it's", &[284, 589]),
        ("IT'S", &[3029, 23905]),
        ("I'm", &[49, 5716]),
        ("I'M", &[49, 50750]),
        ("we've", &[711, 5901]),
        ("WE'VE", &[23934, 15, 41471]),
        ("they're", &[22640, 4143]),
        ("THEY'RE", &[24714, 65, 15, 2776]),
        ("I'll", &[49, 5515]),
        ("I'LL", &[49, 15, 4591]),
        ("I'd", &[49, 5850]),
        ("I'D", &[49, 39880]),
        ("can't've", &[6056, 1400, 5901]),
        ("y'all'd've", &[97, 38696, 5850, 5901]),
        ("x's", &[96, 589]),
        ("'s", &[589]),
        ("'S", &[23905]),
        ("'re", &[4143]),
        ("'RE", &[15, 2776]),
        ("it'\u{17f}", &[284, 15, 138, 132]),
        ("rock'n'roll", &[18535, 40730, 15, 2252]),
        ("a'b'c", &[73, 15, 74, 15, 75]),
        ("'", &[15]),
        ("''", &[7191]),
        ("'re'", &[4143, 15]),
        ("a'lll", &[73, 5515, 84]),
        (" ", &[229]),
        ("  ", &[266]),
        ("   ", &[360]),
        (" a", &[267]),
        ("  a", &[229, 267]),
        ("   a", &[266, 267]),
        ("a ", &[73, 229]),
        ("a  ", &[73, 266]),
        ("a b", &[73, 293]),
        ("a  b", &[73, 229, 293]),
        ("\t", &[206]),
        ("\tabc", &[206, 48140]),
        ("a\tb", &[73, 34475]),
        ("\n", &[207]),
        ("\n\n", &[8]),
        ("\r\n", &[52099]),
        ("a\n\nb", &[73, 8, 74]),
        ("a\r\nb", &[73, 52099, 74]),
        ("a\rb", &[73, 210, 74]),
        ("a \n b", &[73, 469, 293]),
        ("a\n  b", &[73, 207, 229, 293]),
        ("  \n  ", &[3103, 266]),
        (" \n \n abc", &[92260, 93183]),
        (" \n \n ", &[92260, 229]),
        ("\u{a0}abc", &[718, 48140]),
        ("a\u{a0}b", &[73, 718, 74]),
        ("a\u{2003}b", &[73, 11061, 74]),
        ("a\u{3000}b", &[73, 10794, 74]),
        ("a\u{200b}b", &[73, 20574, 74]),
        ("a\u{2028}b", &[73, 343, 110, 74]),
        ("a\u{2029}b", &[73, 343, 111, 74]),
        ("a\u{85}b", &[73, 135, 236, 74]),
        ("a\u{1680}b", &[73, 66909, 231, 74]),
        ("a\u{205f}b", &[73, 41061, 262, 74]),
        ("a\u{1c}b", &[73, 225, 74]),
        ("a\u{b}b", &[73, 208, 74]),
        ("a\u{c}b", &[73, 209, 74]),
        ("12345", &[9792, 2136]),
        ("1", &[25]),
        ("12", &[873]),
        ("123", &[9792]),
        ("1234", &[9792, 28]),
        ("1234567890", &[9792, 25677, 23944, 24]),
        ("abc123def", &[48140, 9792, 3162]),
        ("3.14", &[27, 22, 1035]),
        ("\u{661}\u{662}\u{663}\u{664}", &[71062, 71727, 101606, 101978]),
        ("\u{2160}\u{2161}\u{2162}\u{2163}", &[46236, 263, 46236, 103, 46236, 104, 46236, 105]),
        ("\u{b2}\u{b3}\u{b9}", &[8387, 36744, 87990]),
        ("a1b2c3", &[73, 25, 74, 26, 75, 27]),
        ("caf\u{e9} na\u{ef}ve", &[75, 1804, 359, 1615, 6337, 623]),
        ("\u{dc}bermensch", &[46064, 85, 8377]),
        ("stra\u{df}e", &[17102]),
        ("e\u{301}", &[77, 9685]),
        ("\u{301}abc", &[9685, 48140]),
        ("a\u{301}bc", &[73, 9685, 32495]),
        ("\u{4e2d}\u{6587}\u{6d4b}\u{8bd5}", &[108820, 57331]),
        ("\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}", &[62005, 583, 3873, 89301]),
        ("\u{d55c}\u{ad6d}\u{c5b4}", &[60581, 4692]),
        ("\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}", &[17880, 2262, 68059, 103296, 19557]),
        ("\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{43c}\u{438}\u{440}", &[6744, 12827, 48681]),
        ("\u{395}\u{3bb}\u{3bb}\u{3b7}\u{3bd}\u{3b9}\u{3ba}\u{3ac}", &[84574, 83716, 86424, 85528]),
        ("\u{1f600}\u{1f680}", &[71778, 231, 90062, 231]),
        ("a\u{1f600}b", &[73, 71778, 231, 74]),
        ("\u{1f44d}\u{1f3fd}", &[89996, 244, 89853, 130]),
        ("\u{1d575}\u{1d58a}\u{1d591}\u{1d591}\u{1d594}", &[49270, 252, 122, 49270, 253, 241, 49270, 253, 248, 49270, 253, 248, 49270, 253, 251]),
        ("\u{3000}\u{4f60}\u{597d}\u{3000}", &[10794, 11253, 5899, 10794]),
        ("\u{ff21}\u{ff22}\u{ff23}\u{ff11}\u{ff12}\u{ff13}", &[70368, 110353, 72199, 18898, 23676, 33488]),
        ("\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}", &[72936, 73174, 73547, 61680]),
        ("\u{e20}\u{e32}\u{e29}\u{e32}\u{e44}\u{e17}\u{e22}", &[111064, 73809]),
        ("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", &[87294, 83860]),
        ("\u{fb01}le", &[117923, 298]),
        ("\u{130}stanbul", &[77965, 34673]),
        ("\u{e01}\u{e33}", &[73621]),
        ("\u{3042}\u{3044}\u{3046}", &[1817, 21207]),
        ("\u{ac00}\u{b098}\u{b2e4}", &[2950, 5931, 1578]),
        ("\u{794}\u{786}\u{72d}", &[163, 251, 163, 237, 161, 264]),
        ("!!!", &[36043]),
        ("???", &[16767, 39]),
        ("...", &[2096]),
        (" ...", &[6186]),
        (" ...\n", &[9253]),
        ("a...b", &[73, 2096, 74]),
        ("a.\n\nb", &[73, 63908, 74]),
        ("!!!\n\n", &[36043, 8]),
        ("()[]{}", &[65504, 6607, 101]),
        ("foo.bar", &[20406, 99477]),
        ("a/b=c", &[73, 10784, 93356]),
        ("->", &[1540]),
        ("\"quoted\"", &[10, 361, 9691, 10]),
        ("\u{2014}em\u{2014}dash", &[923, 369, 923, 66081]),
        ("well-known", &[6848, 15596]),
        ("1,000,000.50", &[25, 20, 1372, 20, 1372, 22, 1337]),
        ("https://example.com/path?q=1&r=2#frag", &[6351, 1928, 11230, 1949, 105019, 39, 89, 37, 25, 14, 90, 37, 26, 105518, 1878]),
        ("\tpubli", &[63926]),
        (" impleme", &[64091]),
        ("nclu", &[64112]),
        ("nstruct", &[86, 6800]),
        ("tegory", &[64208]),
        (".annotatio", &[64274]),
        (".Collectio", &[64289]),
        (" represe", &[64421]),
        (".loa", &[64424]),
        (" struc", &[64447]),
        ("User: What is the capital of France?\nAssistant: The capital of France is Paris.\nUser: \u{8bf7}\u{7528}\u{4e2d}\u{6587}\u{56de}\u{7b54}\u{3002}\nAssistant: \u{6cd5}\u{56fd}\u{7684}\u{9996}\u{90fd}\u{662f}\u{5df4}\u{9ece}\u{3002}", &[8914, 34, 3246, 355, 278, 5205, 302, 3980, 1283, 9385, 13374, 34, 440, 5205, 302, 3980, 355, 4741, 318, 8914, 34, 229, 16490, 2027, 108820, 49809, 1279, 9385, 13374, 34, 229, 3986, 2468, 816, 14137, 31125, 26087, 109633, 646]),
        ("def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fib(i) for i in range(10)])\n", &[3162, 8474, 7946, 4673, 360, 267, 20, 293, 550, 229, 24, 20, 229, 25, 207, 360, 374, 1830, 296, 3294, 7946, 4673, 463, 267, 20, 293, 550, 293, 20, 267, 1510, 293, 207, 360, 1288, 267, 8, 5176, 19031, 116793, 14398, 17, 374, 723, 296, 3294, 16, 654, 98912]),
        ("{\"name\": \"brr\", \"version\": 1, \"tags\": [\"rust\", \"llm\"], \"nested\": {\"x\": true, \"y\": null, \"z\": [1, 2, 3]}}", &[38184, 2554, 6380, 496, 2052, 90, 1377, 496, 6297, 6380, 229, 25, 20, 496, 30356, 6380, 34564, 4151, 1377, 496, 712, 85, 62544, 496, 86, 7774, 6380, 36579, 96, 6380, 2846, 20, 496, 97, 6380, 3495, 20, 496, 98, 6380, 1106, 25, 20, 229, 26, 20, 229, 27, 69, 2107]),
        ("The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. The rain in Spain falls mainly on the plain. ", &[597, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 440, 7624, 296, 11097, 14420, 8750, 383, 278, 15175, 22, 229]),
        ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", &[105743, 105743, 105743, 105743, 105743, 105743, 105743, 105743, 105743, 105743]),
        ("                              x                              ", &[65489, 2552, 65728]),
        ("\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n", &[0, 0]),
        ("11111111111111111111111111111111111111111111111111", &[8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 8438, 1131]),
        ("..........................................................................................", &[118008, 77769, 118339]),
        ("\u{1f469}\u{200d}\u{1f4bb}", &[89996, 111, 89615, 72885, 128]),
        ("\u{1f1fa}\u{1f1f8} flag", &[115684, 127, 115684, 125, 11483]),
        ("\u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629}\u{64f}", &[103258, 35608, 12592]),
        ("\u{e9}\u{301} 12\u{b3} \u{4e09} 4567 \u{1f600}", &[359, 9685, 229, 873, 36744, 124078, 229, 25677, 31, 53841, 231]),
    ];

    fn piece_strings(s: &str) -> Vec<String> {
        let chars: Vec<char> = s.chars().collect();
        let mut spans = Vec::new();
        pretokenize(&chars, &mut spans);
        spans
            .into_iter()
            .map(|(a, b)| chars[a..b].iter().collect())
            .collect()
    }

    #[test]
    fn unicode_classification_samples() {
        assert!(is_letter('a') && is_letter('Z') && is_letter('é') && is_letter('中') && is_letter('א'));
        assert!(!is_letter('1') && !is_letter('_') && !is_letter('\u{0301}') && !is_letter('!'));
        assert!(is_number('0') && is_number('٩') && is_number('Ⅻ') && is_number('²'));
        assert!(!is_number('a') && !is_number('一'));
        assert!(is_whitespace(' ') && is_whitespace('\n') && is_whitespace('\u{00a0}') && is_whitespace('\u{3000}'));
        assert!(!is_whitespace('\u{200b}') && !is_whitespace('\u{001c}') && !is_whitespace('\u{feff}'));
        // ASCII byte-level alphabet roundtrip.
        for b in 0..=255u8 {
            let c = gpt2_byte_to_char(b);
            assert_eq!(gpt2_char_to_byte(c), Some(b));
        }
        assert_eq!(gpt2_byte_to_char(b' '), 'Ġ');
        assert_eq!(gpt2_byte_to_char(b'\n'), 'Ċ');
    }

    #[test]
    fn vocab_index_and_merge_table_match_map() {
        // Pack a small arena and compare the open-addressed tables to std maps.
        let strings = ["a", "b", "ab", "ba", "abc", "Ġ", "hello", "world", "a", "xyz"];
        let mut arena = Vec::new();
        let mut spans = Vec::new();
        for s in strings {
            spans.push((arena.len() as u32, s.len() as u32));
            arena.extend_from_slice(s.as_bytes());
        }
        let mut idx = VocabIndex::with_capacity(strings.len());
        for (i, s) in strings.iter().enumerate() {
            idx.insert(&arena, &spans, s.as_bytes(), i as u32);
        }
        assert_eq!(idx.get(&arena, &spans, b"a"), Some(0)); // first id wins on duplicate
        assert_eq!(idx.get(&arena, &spans, b"abc"), Some(4));
        assert_eq!(idx.get(&arena, &spans, "Ġ".as_bytes()), Some(5));
        assert_eq!(idx.get(&arena, &spans, b"xyz"), Some(9));
        assert_eq!(idx.get(&arena, &spans, b"missing"), None);
        assert_eq!(idx.get(&arena, &spans, b""), None);
        // Pair lookup/hash must agree with the concatenated-key lookup for
        // every split, including splits straddling the 8-byte boundary.
        for &(x, y) in &[("a", "b"), ("ab", "c"), ("abc", ""), ("", "a"), ("hello", "world"), ("helloworld", "!"), ("a", "bcdefghij")] {
            let cat = format!("{x}{y}");
            assert_eq!(hash_bytes_pair(x.as_bytes(), y.as_bytes()), hash_bytes(cat.as_bytes()));
            assert_eq!(first8_pair(x.as_bytes(), y.as_bytes()), first8(cat.as_bytes()));
            assert_eq!(
                idx.get_pair_at(&arena, &spans, x.as_bytes(), y.as_bytes(), idx.slot_of_pair(x.as_bytes(), y.as_bytes())),
                idx.get(&arena, &spans, cat.as_bytes())
            );
        }

        let mut mt = MergeTable::with_capacity(4);
        mt.insert_first((1 << 32) | 2, 7, 100);
        mt.insert_first((3 << 32) | 4, 8, 101);
        mt.insert_first((1 << 32) | 2, 99, 102); // duplicate key: first wins
        assert_eq!(mt.get((1 << 32) | 2), Some((7, 100)));
        assert_eq!(mt.get((3 << 32) | 4), Some((8, 101)));
        assert_eq!(mt.get((2 << 32) | 1), None);
    }

    #[test]
    fn pretokenizer_spans() {
        assert_eq!(piece_strings("  abc"), vec![" ", " abc"]);
        assert_eq!(piece_strings("   abc"), vec!["  ", " abc"]);
        assert_eq!(piece_strings("a\n\nb"), vec!["a", "\n\n", "b"]);
        assert_eq!(piece_strings(" ...\n"), vec![" ...\n"]);
        assert_eq!(piece_strings("  \n  "), vec!["  \n", "  "]);
        assert_eq!(piece_strings("a \n b"), vec!["a", " \n", " b"]);
        assert_eq!(piece_strings("don't"), vec!["don", "'t"]);
        assert_eq!(piece_strings("DON'T"), vec!["DON", "'T"]);
        assert_eq!(piece_strings("12345"), vec!["123", "45"]);
        assert_eq!(piece_strings("a\r\nb"), vec!["a", "\r\n", "b"]);
        assert_eq!(piece_strings("a\rb"), vec!["a", "\r", "b"]);
        assert_eq!(piece_strings("hello"), vec!["hello"]);
        assert_eq!(piece_strings(""), Vec::<String>::new());
        assert_eq!(piece_strings("x  y"), vec!["x", " ", " y"]);
        assert_eq!(piece_strings(" \n \n abc"), vec![" \n \n", " abc"]);
        assert_eq!(piece_strings("a\n  b"), vec!["a", "\n", " ", " b"]);
    }

    #[test]
    fn encode_decode_without_model_uses_reference_vectors_when_available() {
        // Encoding requires the vocabulary; those checks live in the GGUF
        // test below. This placeholder keeps test names stable.
        assert_eq!(contraction_len(&['\'', 'S']), 2);
        assert_eq!(contraction_len(&['\'', 'l', 'L']), 3);
        assert_eq!(contraction_len(&['\'', 'r', 'E']), 3);
        assert_eq!(contraction_len(&['\'', 'r']), 0);
        assert_eq!(contraction_len(&['\'', 'x']), 0);
        assert_eq!(contraction_len(&['\'', '\u{017f}']), 0);
    }

    fn find_model() -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        for key in ["BRR_GGUF", "BRR_GGUF_PATH", "LFM3_GGUF"] {
            if let Ok(p) = std::env::var(key) {
                if !p.is_empty() {
                    candidates.push(PathBuf::from(p));
                }
            }
        }
        let rel = "models/lfm3-vl-2b/LFM3-VL-2B-Q4_K_M.gguf";
        if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
            let base = PathBuf::from(manifest);
            candidates.push(base.join(rel));
            candidates.push(base.join("..").join(rel));
            candidates.push(base.join("..").join("..").join(rel));
        }
        candidates.push(PathBuf::from(rel));
        candidates.push(PathBuf::from("../").join(rel));
        if let Ok(home) = std::env::var("HOME") {
            candidates.push(PathBuf::from(home).join("brr-models/LFM3-VL-2B-Q4_K_M.gguf"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    #[test]
    fn gguf_tokenizer_reference_vectors() {
        let Some(path) = find_model() else {
            eprintln!(
                "skipping GGUF tokenizer test: models/lfm3-vl-2b/LFM3-VL-2B-Q4_K_M.gguf not found \
                 (set BRR_GGUF=/path/to/LFM3-VL-2B-Q4_K_M.gguf to enable it)"
            );
            return;
        };
        let tk = Tokenizer::from_gguf(&path).expect("failed to load tokenizer from GGUF");

        assert_eq!(tk.vocab_size(), 128000);
        assert_eq!(tk.token_to_id("<|pad|>"), Some(124893));
        assert_eq!(tk.token_to_id("<|startoftext|>"), Some(124894));
        assert_eq!(tk.token_to_id("<|endoftext|>"), Some(124895));
        assert_eq!(tk.token_to_id("<|im_start|>"), Some(124899));
        assert_eq!(tk.token_to_id("<|im_end|>"), Some(124900));
        assert_eq!(tk.token_to_id("\u{3c}think\u{3e}"), Some(124901));
        assert_eq!(tk.token_to_id("\u{3c}/think\u{3e}"), Some(124902));
        assert_eq!(tk.token_to_id("<image>"), Some(124907));
        assert_eq!(tk.token_to_id("<|vision_start|>"), Some(125009));
        assert_eq!(tk.token_to_id("<|vision_end|>"), Some(125010));
        assert_eq!(tk.token_to_id("<|image|>"), Some(125030));
        assert_eq!(tk.token_to_id("Hello"), Some(35808));
        assert_eq!(tk.token_to_id("Ġworld"), Some(1530));
        assert_eq!(tk.token_to_id("no-such-token"), None);
        assert_eq!(tk.id_to_token(124894), Some("<|startoftext|>"));
        assert_eq!(tk.id_to_token(35808), Some("Hello"));
        assert_eq!(tk.id_to_token(125031), None); // unused padding slot
        assert_eq!(tk.id_to_token(127999), None);
        assert_eq!(tk.token_to_id("[PAD125031]"), None);
        assert_eq!(tk.token_to_id("[PAD127999]"), None);

        for &(text, expected) in REF_CASES {
            let got = tk.encode(text);
            assert_eq!(got, expected, "encode mismatch for {text:?}");
        }

        for &(text, ids) in REF_CASES {
            // `decode(skip_special_tokens=false)` is lossless for every input.
            assert_eq!(tk.decode(ids, false), text, "roundtrip mismatch for {text:?}");
        }

        // Special-token skipping on decode.
        assert_eq!(tk.decode(&[124893, 35808, 124900], true), "Hello");
        assert_eq!(
            tk.decode(&[124893, 35808, 124900], false),
            "<|pad|>Hello<|im_end|>"
        );
        assert_eq!(
            tk.decode(&[124901, 35808, 124902], true),
            "\u{3c}think\u{3e}Hello\u{3c}/think\u{3e}"
        );
        assert_eq!(
            tk.decode(&[124905, 96, 124906], true),
            "<|tool_call_start|>x<|tool_call_end|>"
        );
        assert_eq!(tk.decode(&[125031, 127999, 999999], false), "");
        assert_eq!(tk.decode(&[], false), "");
        // Bytes are concatenated across tokens before UTF-8 validation.
        assert_eq!(tk.decode(&[138, 132], false), "ſ");

        // Incremental streaming decode must equal the old full-decode
        // prefix-stripped behavior at every step (including tokens that
        // split a multi-byte character across byte spans, and a held-back
        // trailing U+FFFD that later becomes part of a complete char).
        for &(text, ids) in REF_CASES {
            let mut dec = StreamDecoder::new();
            let mut acc = String::new();
            for n in 1..=ids.len() {
                let piece = dec.push(&tk, &ids[..n]);
                acc.push_str(&piece);
                let full = tk.decode(&ids[..n], true);
                let want = full.trim_end_matches('\u{FFFD}');
                assert_eq!(acc, want, "incremental decode mismatch at {n} for {text:?}");
            }
        }
        {
            let ids = [138u32, 132, 73, 138, 132];
            let mut dec = StreamDecoder::new();
            let mut acc = String::new();
            for n in 1..=ids.len() {
                acc.push_str(&dec.push(&tk, &ids[..n]));
                let full = tk.decode(&ids[..n], true);
                let want = full.trim_end_matches('\u{FFFD}');
                assert_eq!(acc, want, "incremental split-char mismatch at {n}");
            }
        }
    }
}
