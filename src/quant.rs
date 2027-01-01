//! Quantized block formats used by the LFM3-VL GGUF checkpoint.
//!
//! Q4_K super-blocks are repacked once at load time into a nibble-interleaved
//! layout (same 144-byte size) that lets the AVX2 kernels expand 16 bytes into
//! 32 floats with one `cvtepu8_epi16` step. Q6_K is consumed in its native
//! layout.

pub const QK_K: usize = 256;
/// Original GGUF Q4_K block size.
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Repacked Q4_K block: same 144 bytes as GGUF (16-byte header + 128 bytes of
/// nibble-interleaved quants, so no bandwidth overhead versus native Q4_K).
pub const Q4_K_PACKED_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// IEEE-754 binary16 -> binary32 (exact, including subnormals).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
pub fn read_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
pub fn read_bf16(b: &[u8]) -> f32 {
    bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// Round-to-nearest-even f32 -> f16 (finite values; saturates to inf on overflow).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        // inf / NaN
        return sign | 0x7c00 | if mant != 0 { 0x200 | (mant >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        let rem = (mant | 0x0080_0000) & ((1u32 << (14 - e)) - 1);
        let half = 1u32 << (13 - e);
        let mut r = m;
        if rem > half || (rem == half && (r & 1) != 0) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut h = (e as u32) << 10 | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | h as u16
}

/// Convert 8 f32 values into 8 f16 values, using F16C when available.
#[inline]
pub fn f32x8_to_f16x8(v: &[f32; 8]) -> [u16; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
            unsafe {
                use std::arch::x86_64::*;
                let y = _mm256_loadu_ps(v.as_ptr());
                let h = _mm256_cvtps_ph::<{_MM_FROUND_TO_NEAREST_INT}>(y);
                let mut out = [0u16; 8];
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, h);
                return out;
            }
        }
    }
    let mut out = [0u16; 8];
    for i in 0..8 {
        out[i] = f32_to_f16(v[i]);
    }
    out
}

/// Decode the 8 scale and 8 min values of a Q4_K super-block header.
#[inline(always)]
pub fn q4k_scale_min(block: &[u8]) -> ([f32; 8], [f32; 8]) {
    let d = read_f16(&block[0..2]);
    let dmin = read_f16(&block[2..4]);
    let q = &block[4..16];
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    for j in 0..8 {
        let (sc, m) = if j < 4 {
            ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
        } else {
            (
                ((q[j + 4] & 0x0f) as u32) | (((q[j - 4] >> 6) as u32) << 4),
                ((q[j + 4] >> 4) as u32) | (((q[j] >> 6) as u32) << 4),
            )
        };
        scales[j] = d * sc as f32;
        mins[j] = dmin * m as f32;
    }
    (scales, mins)
}

/// Repack a whole Q4_K tensor (load-time): keep the 16-byte header untouched
/// and reorder the nibbles so each 32-value sub-block is 16 bytes with its
/// first 16 elements in the low nibbles and its last 16 in the high nibbles.
/// Block size stays 144 bytes, so there is zero memory-bandwidth overhead.
fn repack_blocks(src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            unsafe { repack_blocks_avx2(src, dst) };
            return;
        }
    }
    repack_blocks_scalar(src, dst)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sse4.1")]
unsafe fn repack_blocks_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    assert_eq!(src.len(), dst.len());
    assert!(src.len() % Q4_K_BLOCK_BYTES == 0);
    let m0f = _mm_set1_epi8(0x0f);
    for (sb, db) in src.chunks_exact(Q4_K_BLOCK_BYTES).zip(dst.chunks_exact_mut(Q4_K_BLOCK_BYTES)) {
        db[..16].copy_from_slice(&sb[..16]);
        let sq = &sb[16..144];
        let dq = &mut db[16..144];
        for p in 0..4 {
            let pair = &sq[p * 32..p * 32 + 32];
            let x0 = _mm_loadu_si128(pair.as_ptr() as *const __m128i);
            let x1 = _mm_loadu_si128(pair.as_ptr().add(16) as *const __m128i);
            // Packed first half: low nibbles of elements 0..16 | (low nibbles
            // of elements 16..32 << 4). epi16 left shift is clean here
            // because masked values are < 16 (no cross-byte contamination).
            let p0 = _mm_or_si128(
                _mm_and_si128(x0, m0f),
                _mm_slli_epi16(_mm_and_si128(x1, m0f), 4),
            );
            // Packed second half: high nibbles similarly. srli_epi16 by 4
            // pulls bits from the next byte into the high nibble, masked
            // away by & 0x0f.
            let p1 = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(x0, 4), m0f),
                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(x1, 4), m0f), 4),
            );
            _mm_storeu_si128(dq.as_mut_ptr().add(32 * p) as *mut __m128i, p0);
            _mm_storeu_si128(dq.as_mut_ptr().add(32 * p + 16) as *const __m128i as *mut __m128i, p1);
        }
    }
}

fn repack_blocks_scalar(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    assert!(src.len() % Q4_K_BLOCK_BYTES == 0);
    for (sb, db) in src.chunks_exact(Q4_K_BLOCK_BYTES).zip(dst.chunks_exact_mut(Q4_K_BLOCK_BYTES)) {
        db[..16].copy_from_slice(&sb[..16]);
        let sq = &sb[16..144];
        let dq = &mut db[16..144];
        for p in 0..4 {
            let pair = &sq[p * 32..p * 32 + 32];
            for i in 0..16 {
                let a0 = pair[i] & 0x0f;
                let a1 = pair[i + 16] & 0x0f;
                dq[32 * p + i] = a0 | (a1 << 4);
                let b0 = pair[i] >> 4;
                let b1 = pair[i + 16] >> 4;
                dq[32 * p + 16 + i] = b0 | (b1 << 4);
            }
        }
    }
}

pub fn repack_q4k(src: &[u8]) -> crate::kernels::AlignedBytes {
    repack_q4k_nt(src, 0)
}

/// `nthreads == 0` selects the physical-core default for large tensors;
/// `1` forces single-threaded repacking (used when the caller already runs
/// several tensors concurrently, to avoid nested oversubscription).
///
/// The destination is a 2 MB-aligned, hugepage-hinted mapping (see
/// `AlignedBytes`), so the repack writes fault transparent huge pages
/// directly instead of leaving the weight stream backed by 4 KB pages.
pub fn repack_q4k_nt(src: &[u8], nthreads_req: usize) -> crate::kernels::AlignedBytes {
    assert!(src.len() % Q4_K_BLOCK_BYTES == 0);
    let mut dst = crate::kernels::AlignedBytes::new(src.len());
    // Large tensors (hundreds of MB at load) repack in parallel across
    // block-aligned chunks; small ones stay single-threaded.
    let nthreads = if nthreads_req > 0 {
        nthreads_req.min(8).max(1)
    } else if src.len() >= (4 << 20) {
        crate::pool::physical_cores().min(8).max(1)
    } else {
        1
    };
    if nthreads <= 1 {
        repack_blocks(src, &mut dst);
        return dst;
    }
    let nblocks = src.len() / Q4_K_BLOCK_BYTES;
    let chunk_bytes = nblocks.div_ceil(nthreads) * Q4_K_BLOCK_BYTES;
    std::thread::scope(|scope| {
        for (s, d) in src.chunks(chunk_bytes).zip(dst.chunks_mut(chunk_bytes)) {
            scope.spawn(move || repack_blocks(s, d));
        }
    });
    dst
}

/// Dequantize one packed Q4_K block (144 bytes) into 256 f32 values.
pub fn dequant_q4k_block_opt(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), Q4_K_BLOCK_BYTES);
    debug_assert!(out.len() >= QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            unsafe { dequant4_avx2::dequant_q4k_block_avx2(block, out) };
            return;
        }
    }
    dequant_q4k_block_opt_scalar(block, out)
}

#[cfg(target_arch = "x86_64")]
mod dequant4_avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    unsafe fn store8_deq(ptr: *mut f32, bytes: __m128i, sc: f32, mn: f32) {
        // 8 nibble values (bytes < 16) -> sc*v - mn with separate mul/sub
        // (matches scalar rounding exactly).
        let v = _mm256_cvtepu8_epi32(bytes);
        let f = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(sc)), _mm256_set1_ps(mn));
        _mm256_storeu_ps(ptr, f);
    }

    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn dequant_q4k_block_avx2(block: &[u8], out: &mut [f32]) {
        let (scales, mins) = q4k_scale_min(block);
        let qs = block.as_ptr().add(16);
        let m0f = _mm_set1_epi8(0x0f);
        let hi_idx = _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
        for j in 0..8 {
            let sc = scales[j];
            let mn = mins[j];
            let g = _mm_loadu_si128(qs.add(j * 16) as *const __m128i);
            let lo = _mm_and_si128(g, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16(g, 4), m0f);
            let op = out.as_mut_ptr().add(j * 32);
            store8_deq(op, lo, sc, mn);
            store8_deq(op.add(8), _mm_shuffle_epi8(lo, hi_idx), sc, mn);
            store8_deq(op.add(16), hi, sc, mn);
            store8_deq(op.add(24), _mm_shuffle_epi8(hi, hi_idx), sc, mn);
        }
    }
}

pub fn dequant_q4k_block_opt_scalar(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), Q4_K_BLOCK_BYTES);
    debug_assert!(out.len() >= QK_K);
    let (scales, mins) = q4k_scale_min(block);
    let qs = &block[16..144];
    for j in 0..8 {
        let sc = scales[j];
        let mn = mins[j];
        let g = &qs[j * 16..j * 16 + 16];
        let o = &mut out[j * 32..j * 32 + 32];
        for i in 0..16 {
            o[i] = sc * (g[i] & 0x0f) as f32 - mn;
            o[i + 16] = sc * (g[i] >> 4) as f32 - mn;
        }
    }
}

/// Dequantize one native (unrepacked) Q4_K block (for tests).
pub fn dequant_q4k_block_native(block: &[u8], out: &mut [f32]) {
    let (scales, mins) = q4k_scale_min(block);
    let qs = &block[16..144];
    for p in 0..4 {
        let pair = &qs[p * 32..p * 32 + 32];
        let s0 = scales[2 * p];
        let m0 = mins[2 * p];
        let s1 = scales[2 * p + 1];
        let m1 = mins[2 * p + 1];
        let (o0, o1) = out[(2 * p) * 32..(2 * p + 2) * 32].split_at_mut(32);
        for l in 0..32 {
            o0[l] = s0 * (pair[l] & 0x0f) as f32 - m0;
            o1[l] = s1 * (pair[l] >> 4) as f32 - m1;
        }
    }
}

/// Dequantize one native Q6_K super-block (210 bytes) into 256 f32 values.
pub fn dequant_q6k_block_scalar(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), Q6_K_BLOCK_BYTES);
    debug_assert!(out.len() >= QK_K);
    let d = read_f16(&block[208..210]);
    let sc = &block[192..208];
    for half in 0..2 {
        let ql = &block[half * 64..half * 64 + 64];
        let qh = &block[128 + half * 32..128 + half * 32 + 32];
        let s = &sc[half * 8..half * 8 + 8];
        let o = &mut out[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0f) as i32 | (((qh[l] >> 0) & 3) as i32) << 4) - 32;
            let q2 = ((ql[l + 32] & 0x0f) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
            let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
            let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
            o[l] = d * (s[is] as i8 as f32) * q1 as f32;
            o[l + 32] = d * (s[is + 2] as i8 as f32) * q2 as f32;
            o[l + 64] = d * (s[is + 4] as i8 as f32) * q3 as f32;
            o[l + 96] = d * (s[is + 6] as i8 as f32) * q4 as f32;
        }
    }
}

/// Dequantize one native Q6_K block (210 bytes) into 256 f32 values.
/// Dispatches to the AVX2 implementation when available (bit-identical
/// to the scalar reference: exact integer unpack/subtract plus a single
/// f32 multiply by the same per-group scale product).
pub fn dequant_q6k_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), Q6_K_BLOCK_BYTES);
    debug_assert!(out.len() >= QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            unsafe { dequant6_avx2::dequant_q6k_block_avx2(block, out) };
            return;
        }
    }
    dequant_q6k_block_scalar(block, out)
}

#[cfg(target_arch = "x86_64")]
mod dequant6_avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    unsafe fn store8_q(ptr: *mut f32, qbytes: __m128i, scale: f32) {
        // qbytes: 8 unsigned 6-bit values in low 64 bits -> f32 via
        // cvtepu8_epi32 + sub 32 + mul by scale (single f32 mul, same
        // rounding as scalar `d * (sc as f32) * (q as f32)` evaluated
        // left-to-right: ((d*sc) * q) with scale=(d*sc) precomputed in f32).
        // NOTE: _mm_cvtepu8_epi32 (128-bit form) converts only 4 bytes;
        // the 256-bit _mm256_cvtepu8_epi32 converts the low 8 bytes to
        // 8 epi32 lanes.
        let v = _mm256_sub_epi32(
            _mm256_cvtepu8_epi32(qbytes),
            _mm256_set1_epi32(32),
        );
        let f = _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(scale));
        _mm256_storeu_ps(ptr, f);
    }

    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn dequant_q6k_block_avx2(block: &[u8], out: &mut [f32]) {
        let d = read_f16(&block[208..210]);
        let sc = &block[192..208];
        let m0f = _mm256_set1_epi8(0x0f);
        let m3 = _mm256_set1_epi8(0x03);
        for half in 0..2 {
            let ql = block.as_ptr().add(half * 64);
            let qh = block.as_ptr().add(128 + half * 32);
            let s = &sc[half * 8..half * 8 + 8];
            let op = out.as_mut_ptr().add(half * 128);
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let qhb = _mm256_loadu_si256(qh as *const __m256i);
            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhb, m3), 4));
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, m0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), m3), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), m3), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), m3), 4),
            );
            let quads = [q1, q2, q3, q4];
            for (qi, qv) in quads.iter().enumerate() {
                for lane in 0..2 {
                    let b128 = if lane == 0 {
                        _mm256_castsi256_si128(*qv)
                    } else {
                        _mm256_extracti128_si256::<1>(*qv)
                    };
                    let is = lane;
                    let scale = d * (s[is + qi * 2] as i8 as f32);
                    let dst = op.add(qi * 32 + lane * 16);
                    store8_q(dst, b128, scale);
                    let hi128 = _mm_shuffle_epi8(
                        b128,
                        _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1),
                    );
                    store8_q(dst.add(8), hi128, scale);
                }
            }
        }
    }
}

/// Dequantize a full Q6_K matrix row-major into `out` (len = nblocks*256).
pub fn dequant_q6k_all(src: &[u8], out: &mut [f32]) {
    let nb = src.len() / Q6_K_BLOCK_BYTES;
    assert_eq!(out.len(), nb * QK_K);
    for i in 0..nb {
        dequant_q6k_block(&src[i * Q6_K_BLOCK_BYTES..], &mut out[i * QK_K..(i + 1) * QK_K]);
    }
}

/// Round-trip check of the Q4_K repack: packed blocks should match the native
/// dequantization up to f16 rounding of the per-group scales/mins.
pub fn verify_repack_block(native: &[u8]) -> bool {
    let r = repack_q4k(native);
    let mut a = [0f32; QK_K];
    let mut b = [0f32; QK_K];
    dequant_q4k_block_native(native, &mut a);
    dequant_q4k_block_opt(&r, &mut b);
    let mut max_rel = 0f32;
    for i in 0..QK_K {
        let err = (a[i] - b[i]).abs();
        let denom = a[i].abs().max(1e-3);
        if err / denom > max_rel {
            max_rel = err / denom;
        }
    }
    max_rel < 0.01
}

/// Quantize one 256-value block into a compact 144-byte Q4_K block.
/// Dispatches to the AVX2 implementation when available (byte-identical
/// to the scalar reference, including exact round-half-away semantics);
/// falls back to [`quantize_q4k_block_scalar`] otherwise.
pub fn quantize_q4k_block(src: &[f32], out: &mut [u8]) {
    assert_eq!(src.len(), QK_K);
    assert_eq!(out.len(), Q4_K_BLOCK_BYTES);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            let s256: &[f32; 256] = src.try_into().unwrap();
            let o144: &mut [u8; 144] = out.try_into().unwrap();
            unsafe { quant_avx2::quantize_q4k_block_avx2_inner(s256, o144) };
            return;
        }
    }
    quantize_q4k_block_scalar(src, out)
}

/// Quantize one f32 row (length divisible by 256) into compact Q4_K blocks
/// (144 bytes each) with the interleaved nibble layout used by the kernels.
/// Per-32-value groups get an affine 4-bit scale/offset; the 8 groups of a
/// 256-value super-block are then compressed into the native Q4_K 6-bit header.
/// Quantize one 256-value f32 block into a compact 144-byte Q4_K block
/// (identical math to [`quantize_q4k_row`], without allocation).
pub fn quantize_q4k_block_scalar(src: &[f32], out: &mut [u8]) {
    assert_eq!(src.len(), QK_K);
    assert_eq!(out.len(), Q4_K_BLOCK_BYTES);
    let x = src;
    let mut sc_f = [0f32; 8];
    let mut mn_f = [0f32; 8];
    for g in 0..8 {
        let xg = &x[g * 32..(g + 1) * 32];
        let mut mx = f32::NEG_INFINITY;
        let mut mi = f32::INFINITY;
        for &v in xg {
            if v > mx {
                mx = v;
            }
            if v < mi {
                mi = v;
            }
        }
        let mn = (-mi).max(0.0);
        let sc = (mx + mn).max(0.0) / 15.0;
        if sc <= 1e-12 {
            // Zero-range group: the scale collapses, but a constant-
            // negative group still carries its offset (dequantizes to
            // -mn, not 0). Only the non-finite case zeroes both.
            sc_f[g] = 0.0;
            mn_f[g] = mn;
        } else if !sc.is_finite() {
            sc_f[g] = 0.0;
            mn_f[g] = 0.0;
        } else {
            sc_f[g] = sc;
            mn_f[g] = mn;
        }
    }
    // Compress scales into d * sc6 (6-bit unsigned)
    let max_sc = sc_f.iter().cloned().fold(0f32, f32::max);
    let d_h = if max_sc > 0.0 { f32_to_f16(max_sc / 63.0) } else { 0 };
    let d_act = f16_to_f32(d_h);
    let mut sc6 = [0u8; 8];
    for g in 0..8 {
        sc6[g] = if d_act > 0.0 { ((sc_f[g] / d_act).round() as i32).clamp(0, 63) as u8 } else { 0 };
    }
    let max_mn = mn_f.iter().cloned().fold(0f32, f32::max);
    let dm_h = if max_mn > 0.0 { f32_to_f16(max_mn / 63.0) } else { 0 };
    let dm_act = f16_to_f32(dm_h);
    let mut m6 = [0u8; 8];
    for g in 0..8 {
        m6[g] = if dm_act > 0.0 { ((mn_f[g] / dm_act).round() as i32).clamp(0, 63) as u8 } else { 0 };
    }
    let mut qv = [0u8; QK_K];
    for g in 0..8 {
        let sc = d_act * sc6[g] as f32;
        let mn = dm_act * m6[g] as f32;
        let xg = &x[g * 32..(g + 1) * 32];
        if sc <= 0.0 {
            for i in 0..32 {
                qv[g * 32 + i] = 0;
            }
        } else {
            let inv = 1.0 / sc;
            for i in 0..32 {
                qv[g * 32 + i] = ((xg[i] + mn) * inv).round().clamp(0.0, 15.0) as u8;
            }
        }
    }
    let b = out;
    b[0..2].copy_from_slice(&d_h.to_le_bytes());
    b[2..4].copy_from_slice(&dm_h.to_le_bytes());
    for j in 0..4 {
        b[4 + j] = (sc6[j] & 0x3f) | ((sc6[j + 4] >> 4) << 6);
        b[8 + j] = (m6[j] & 0x3f) | ((m6[j + 4] >> 4) << 6);
        b[12 + j] = (sc6[j + 4] & 0x0f) | ((m6[j + 4] & 0x0f) << 4);
    }
    let qs = &mut b[16..144];
    for p in 0..4 {
        let g0 = 2 * p;
        let g1 = 2 * p + 1;
        for i in 0..16 {
            qs[32 * p + i] = (qv[g0 * 32 + i] & 0x0f) | ((qv[g0 * 32 + 16 + i] & 0x0f) << 4);
            qs[32 * p + 16 + i] = (qv[g1 * 32 + i] & 0x0f) | ((qv[g1 * 32 + 16 + i] & 0x0f) << 4);
        }
    }

}

pub fn quantize_q4k_row(src: &[f32]) -> Vec<u8> {
    assert!(src.len() % QK_K == 0);
    let nb = src.len() / QK_K;
    let mut out = vec![0u8; nb * Q4_K_BLOCK_BYTES];
    for bi in 0..nb {
        quantize_q4k_block(&src[bi * QK_K..(bi + 1) * QK_K], &mut out[bi * Q4_K_BLOCK_BYTES..(bi + 1) * Q4_K_BLOCK_BYTES]);
    }
    out
}
/// Quantize a row-major f32 matrix into compact Q4_K blocks.
pub fn quantize_q4k_matrix(data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(data.len(), rows * cols);
    let row_bytes = cols / QK_K * Q4_K_BLOCK_BYTES;
    let mut out = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        out.extend_from_slice(&quantize_q4k_row(&data[r * cols..(r + 1) * cols]));
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod quant_avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// 8 f32 t-values -> 8 u8 quants packed in low 64 bits, exactly
    /// matching `t.round().clamp(0,15) as u8` for every f32 t:
    ///   c = min(max(t, 0), 15)        (MAXPS(t,0): NaN -> 0, 2nd operand;
    ///                                  t<0 -> 0, t>15/inf -> 15: all final-
    ///                                  clamp-equivalent, see below)
    ///   y = c + 0.5f                  (f32!)
    ///   q = trunc(y)                  (cvttps; y in [0,15.5], trunc=floor)
    /// with ONE corrective blend: c == 0x3EFFFFFF (0.5-2^-25, the largest
    /// f32 below 0.5) gives y rounded (nearest-even; spacing doubles
    /// across 1.0) to 1.0 and trunc=1, but round(c)=0. Those lanes are
    /// zeroed by an eq-compare/andnot before conversion.
    ///
    /// Why that is the ONLY wrong pattern in c in [0,15] (also proven
    /// exhaustively over all 2^32 f32 bit patterns in
    /// `run_exhaustive all` (clamped domain [0,15] is the subtle part)):
    /// y=fl32(c+0.5) can cross an integer boundary
    /// wrongly only if fl32 rounding moves y across integer k while the
    /// exact sum c+0.5 is on the other side. Within one binade,
    /// spacing(c) == spacing(y) and c+0.5 is representable, so no error.
    /// Crossing a binade at y=2^m (m>=1: t just below/above m-0.5):
    /// spacing below m-0.5 equals spacing of y below m (both the binade
    /// below m), so sums below m are exact; sums just above m are
    /// halfway cases that round-to-even DOWN to m, and trunc=m is the
    /// correct round-up (c>m-0.5). The single mismatch is y=1.0: c in
    /// [0.25,0.5) has spacing 2^-25 but y in [0.5,1) has spacing 2^-24;
    /// c=0.5-2^-25 has exact sum 1-2^-25, the midpoint between
    /// 1-2^-24 and 1.0, and nearest-even picks 1.0 (even mantissa).
    /// (c values two+ ulp below 0.5 are <= midpoint to a sub-1.0 grid
    /// point, trunc still 0.) Outside [0,15] the clamp makes the final
    /// result identical: t<0 -> c=0 -> q=0 = clamp(round(t)); t>15 ->
    /// c=15 -> q=15 = clamp(round(t)) (incl. t=15.5 -> round=16 -> 15);
    /// NaN -> c=0 -> q=0 = (NaN.round().clamp(..) as u8).
    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn t8_to_q8(t: __m256) -> __m128i {
        let c = _mm256_min_ps(_mm256_max_ps(t, _mm256_setzero_ps()), _mm256_set1_ps(15.0));
        let y = _mm256_add_ps(c, _mm256_set1_ps(0.5));
        let bad = _mm256_cmp_ps::<{_CMP_EQ_OQ}>(c, _mm256_set1_ps(f32::from_bits(0x3EFFFFFF)));
        let y = _mm256_andnot_ps(bad, y);
        let i = _mm256_cvttps_epi32(y);
        let lo = _mm256_castsi256_si128(i);
        let hi = _mm256_extractf128_si256::<1>(i);
        let p16 = _mm_packus_epi32(lo, hi);
        _mm_packus_epi16(p16, _mm_setzero_si128())
    }

    /// Horizontal max of 8 lanes. Precondition: no lane is NaN (the
    /// lane-wise accumulation below guarantees this).
    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn hmax_ps(v: __m256) -> f32 {
        let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
        _mm_cvtss_f32(m)
    }

    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn hmin_ps(v: __m256) -> f32 {
        let m = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let m = _mm_min_ps(m, _mm_movehl_ps(m, m));
        let m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 0x55));
        _mm_cvtss_f32(m)
    }

    /// Pack 16 nibbles: out[i] = a[i] | (b[i] << 4), a[i],b[i] in [0,15].
    #[inline]
    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn pack_nibbles16(a: *const u8, b: *const u8, out: *mut u8) {
        let av = _mm_loadu_si128(a as *const __m128i);
        let bv = _mm_loadu_si128(b as *const __m128i);
        let zero = _mm_setzero_si128();
        let alo = _mm_or_si128(_mm_unpacklo_epi8(av, zero), _mm_slli_epi16(_mm_unpacklo_epi8(bv, zero), 4));
        let ahi = _mm_or_si128(_mm_unpackhi_epi8(av, zero), _mm_slli_epi16(_mm_unpackhi_epi8(bv, zero), 4));
        _mm_storeu_si128(out as *mut __m128i, _mm_packus_epi16(alo, ahi));
    }

    #[target_feature(enable = "avx2,sse4.1")]
    pub unsafe fn quantize_q4k_block_avx2_inner(src: &[f32; 256], out: &mut [u8; 144]) {
        // --- header: scalar source identical to quantize_q4k_block except
        //     min/max reduction, which is vectorized NaN-aware (below). ---
        let x = src;
        let mut sc_f = [0f32; 8];
        let mut mn_f = [0f32; 8];
        for g in 0..8 {
            // Scalar: mx=-inf; for v { if v>mx {mx=v} } (and dually mi).
            // That is max over non-NaN v, or -inf if there are none
            // (comparisons with NaN are false, NaNs are ignored).
            // Vector form: acc = max_ps(v, acc) -- MAXPS returns its second
            // operand (acc) when v is NaN, so NaN lanes are ignored and acc
            // lanes are never NaN; a lane all-NaN stays -inf. Horizontal
            // max over lanes (none NaN) = scalar mx. Dually for mi.
            // (-0/+0 lane winners can differ from scalar's first-wins, but
            // mx/mn are only used in (mx+mn) where +-0 are indistinguishable
            // after .max(0.0); all-zero groups are zeroed below anyway.)
            let p = x.as_ptr().add(g * 32);
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            let v2 = _mm256_loadu_ps(p.add(16));
            let v3 = _mm256_loadu_ps(p.add(24));
            let mut mxv = _mm256_max_ps(v0, _mm256_set1_ps(f32::NEG_INFINITY));
            let mut miv = _mm256_min_ps(v0, _mm256_set1_ps(f32::INFINITY));
            mxv = _mm256_max_ps(v1, mxv);
            miv = _mm256_min_ps(v1, miv);
            mxv = _mm256_max_ps(v2, mxv);
            miv = _mm256_min_ps(v2, miv);
            mxv = _mm256_max_ps(v3, mxv);
            miv = _mm256_min_ps(v3, miv);
            let mx = hmax_ps(mxv);
            let mi = hmin_ps(miv);
            let mn = (-mi).max(0.0);
            let sc = (mx + mn).max(0.0) / 15.0;
            if sc <= 1e-12 {
                sc_f[g] = 0.0;
                mn_f[g] = mn;
            } else if !sc.is_finite() {
                sc_f[g] = 0.0;
                mn_f[g] = 0.0;
            } else {
                sc_f[g] = sc;
                mn_f[g] = mn;
            }
        }
        let max_sc = sc_f.iter().cloned().fold(0f32, f32::max);
        let d_h = if max_sc > 0.0 { f32_to_f16(max_sc / 63.0) } else { 0 };
        let d_act = f16_to_f32(d_h);
        let mut sc6 = [0u8; 8];
        for g in 0..8 {
            sc6[g] = if d_act > 0.0 { ((sc_f[g] / d_act).round() as i32).clamp(0, 63) as u8 } else { 0 };
        }
        let max_mn = mn_f.iter().cloned().fold(0f32, f32::max);
        let dm_h = if max_mn > 0.0 { f32_to_f16(max_mn / 63.0) } else { 0 };
        let dm_act = f16_to_f32(dm_h);
        let mut m6 = [0u8; 8];
        for g in 0..8 {
            m6[g] = if dm_act > 0.0 { ((mn_f[g] / dm_act).round() as i32).clamp(0, 63) as u8 } else { 0 };
        }
        // --- quants: AVX2; t=(x+mn)*inv with plain add/mul (no FMA),
        //     exactly the scalar f32 ops; rounding via t8_to_q8. ---
        let mut qv = [0u8; QK_K];
        for g in 0..8 {
            let sc = d_act * sc6[g] as f32;
            let mn = dm_act * m6[g] as f32;
            if !(sc > 0.0) {
                // sc<=0: scalar writes 0.
                // sc=NaN (only via d_act=inf, sc6=0): scalar takes the else
                // branch, inv=NaN, t=NaN for every x, round/clamp/as u8 = 0.
                // So skipping (qv already 0) is byte-identical in both cases.
                continue;
            }
            let inv = 1.0 / sc;
            let mnv = _mm256_set1_ps(mn);
            let invv = _mm256_set1_ps(inv);
            let base = g * 32;
            for c in 0..4 {
                let v = _mm256_loadu_ps(x.as_ptr().add(base + c * 8));
                let t = _mm256_mul_ps(_mm256_add_ps(v, mnv), invv);
                let q = t8_to_q8(t);
                _mm_storel_epi64(qv.as_mut_ptr().add(base + c * 8) as *mut __m128i, q);
            }
        }
        // --- header pack: identical scalar source; nibble pack: AVX ---
        let b = out;
        b[0..2].copy_from_slice(&d_h.to_le_bytes());
        b[2..4].copy_from_slice(&dm_h.to_le_bytes());
        for j in 0..4 {
            b[4 + j] = (sc6[j] & 0x3f) | ((sc6[j + 4] >> 4) << 6);
            b[8 + j] = (m6[j] & 0x3f) | ((m6[j + 4] >> 4) << 6);
            b[12 + j] = (sc6[j + 4] & 0x0f) | ((m6[j + 4] & 0x0f) << 4);
        }
        let qs = &mut b[16..144];
        for p in 0..4 {
            let g0 = 2 * p;
            let g1 = 2 * p + 1;
            // out[i] = qv[g0+i] | qv[g0+16+i]<<4 etc. qv values are <=15
            // (packus-saturated from clamp), so unpacklo/hi zero-extend,
            // <<4 in epi16, or, and packus_epi16 (values <=255) is exact.
            pack_nibbles16(qv.as_ptr().add(g0 * 32), qv.as_ptr().add(g0 * 32 + 16), qs.as_mut_ptr().add(32 * p));
            pack_nibbles16(qv.as_ptr().add(g1 * 32), qv.as_ptr().add(g1 * 32 + 16), qs.as_mut_ptr().add(32 * p + 16));
        }
    }
}

pub fn quantize_q4k_block_avx2(src: &[f32; 256], out: &mut [u8; 144]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            unsafe { quant_avx2::quantize_q4k_block_avx2_inner(src, out) };
            return;
        }
    }
    quantize_q4k_block_scalar(&src[..], &mut out[..])
}

/// Fused Q6_K -> Q4_K block requantization, byte-identical to
/// `dequant_q6k_block` followed by `quantize_q4k_block`. Used by the
/// one-time tied-LM-head pass at model load; hoisting the ISA check out of
/// the per-block loop avoids ~1M repeated dispatches.
#[inline]
pub fn requant_q6k_to_q4k_block(block: &[u8], out: &mut [u8]) {
    debug_assert_eq!(block.len(), Q6_K_BLOCK_BYTES);
    debug_assert_eq!(out.len(), Q4_K_PACKED_BYTES);
    let mut buf = [0f32; QK_K];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("sse4.1") {
            unsafe { requant6_avx2(block, out, &mut buf) };
            return;
        }
    }
    dequant_q6k_block_scalar(block, &mut buf);
    quantize_q4k_block_scalar(&buf, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sse4.1")]
unsafe fn requant6_avx2(block: &[u8], out: &mut [u8], buf: &mut [f32; QK_K]) {
    dequant6_avx2::dequant_q6k_block_avx2(block, buf);
    let o: &mut [u8; Q4_K_PACKED_BYTES] = (&mut out[..Q4_K_PACKED_BYTES]).try_into().unwrap();
    quant_avx2::quantize_q4k_block_avx2_inner(buf, o);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_q6k_avx_matches_scalar() {
        let mut st = 0x9e37_79b9u64;
        let mut next = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u8
        };
        for _ in 0..2000 {
            let mut blk = [0u8; Q6_K_BLOCK_BYTES];
            for b in blk.iter_mut() {
                *b = next();
            }
            // Keep d finite-ish (any bits are fine for equality, but avoid
            // inf/nan scale products masking int-path differences in bulk;
            // a few raw blocks above already cover arbitrary d bits).
            let mut a = [0f32; QK_K];
            let mut b = [0f32; QK_K];
            dequant_q6k_block_scalar(&blk, &mut a);
            dequant_q6k_block(&blk, &mut b);
            for i in 0..QK_K {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "q6 dequant mismatch at {i}");
            }
        }
    }

    #[test]
    fn repack_matches_scalar() {
        let mut st = 0xabcdef01u64;
        let mut src = vec![0u8; Q4_K_BLOCK_BYTES * 257];
        for b in src.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (st >> 33) as u8;
        }
        let mut a = vec![0u8; src.len()];
        let mut b = vec![0u8; src.len()];
        repack_blocks_scalar(&src, &mut a);
        repack_blocks(&src, &mut b);
        assert_eq!(a, b);
        // repack_q4k_nt single-threaded must match too.
        assert_eq!(&*repack_q4k_nt(&src, 1), &a[..]);
    }

    #[test]
    fn dequant_q4k_avx_matches_scalar() {
        let mut st = 0x51ab3c9du64;
        let mut next = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u8
        };
        for trial in 0..2000 {
            let mut blk = [0u8; Q4_K_BLOCK_BYTES];
            if trial % 2 == 0 {
                // Valid packed block from quantizer (finite scales).
                let mut x = [0f32; QK_K];
                for v in x.iter_mut() {
                    *v = ((next() as f32) - 128.0) * 0.01;
                }
                let packed = quantize_q4k_row(&x);
                blk.copy_from_slice(&packed[..Q4_K_BLOCK_BYTES]);
            } else {
                for b in blk.iter_mut() {
                    *b = next();
                }
            }
            let mut a = [0f32; QK_K];
            let mut b = [0f32; QK_K];
            dequant_q4k_block_opt_scalar(&blk, &mut a);
            dequant_q4k_block_opt(&blk, &mut b);
            for i in 0..QK_K {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "q4 dequant trial {trial} idx {i}");
            }
        }
    }

    #[test]
    fn quantize_block_matches_row() {
        let mut st = 0x1234_5678u64;
        let mut x = vec![0f32; QK_K * 3];
        for v in x.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let row = quantize_q4k_row(&x);
        for bi in 0..3 {
            let mut blk = [0u8; Q4_K_BLOCK_BYTES];
            quantize_q4k_block(&x[bi * QK_K..(bi + 1) * QK_K], &mut blk);
            let mut blk_s = [0u8; Q4_K_BLOCK_BYTES];
            quantize_q4k_block_scalar(&x[bi * QK_K..(bi + 1) * QK_K], &mut blk_s);
            assert_eq!(blk, blk_s, "dispatch vs scalar block {bi}");
            assert_eq!(&row[bi * Q4_K_BLOCK_BYTES..(bi + 1) * Q4_K_BLOCK_BYTES], &blk[..]);
            // Round-trip error stays within the 4-bit affine bound.
            let mut dq = [0f32; QK_K];
            dequant_q4k_block_opt(&blk, &mut dq);
            for i in 0..QK_K {
                assert!((dq[i] - x[bi * QK_K + i]).abs() < 0.2, "roundtrip {} {}", dq[i], x[bi * QK_K + i]);
            }
        }
    }

    #[test]
    fn quantize_block_constant_negative_roundtrip() {
        // Regression: a constant-negative group collapses sc to 0; the
        // offset mn must survive so dequant returns the constant, not 0.
        let mut blk = [0u8; Q4_K_BLOCK_BYTES];
        quantize_q4k_block_scalar(&[-1.0f32; QK_K], &mut blk);
        let mut dq = [0f32; QK_K];
        dequant_q4k_block_opt(&blk, &mut dq);
        for (i, &v) in dq.iter().enumerate() {
            assert!((v + 1.0).abs() < 0.01, "const -1 group idx {i}: got {v}");
        }
        // Mixed block: one constant-negative group among varied groups.
        let mut x = [0f32; QK_K];
        for i in 0..QK_K {
            x[i] = ((i * 37 % 101) as f32 - 50.0) * 0.02;
        }
        for i in 0..32 {
            x[i] = -2.5;
        }
        let mut blk2 = [0u8; Q4_K_BLOCK_BYTES];
        quantize_q4k_block_scalar(&x, &mut blk2);
        dequant_q4k_block_opt(&blk2, &mut dq);
        for i in 0..32 {
            assert!((dq[i] + 2.5).abs() < 0.08, "mixed const group idx {i}: got {}", dq[i]);
        }
    }

    #[test]
    fn requant_q6_to_q4_fused_matches_two_step() {
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        for trial in 0..32 {
            let mut blk = [0u8; Q6_K_BLOCK_BYTES];
            for i in 0..Q6_K_BLOCK_BYTES {
                // Mix random bit patterns with plausible f16 scales.
                blk[i] = if i >= 208 { (next() & 0xff) as u8 } else if trial % 4 == 0 { next() as u8 } else { ((next() % 61) as i32 - 30 + 32) as u8 };
            }
            if trial % 4 != 0 {
                // Valid-ish small f16 scale in the last two bytes.
                let v = f32_to_f16(0.01 * (trial as f32 + 1.0));
                blk[208..210].copy_from_slice(&v.to_le_bytes());
            }
            let mut f = [0f32; QK_K];
            dequant_q6k_block(&blk, &mut f);
            let mut expect = [0u8; Q4_K_PACKED_BYTES];
            quantize_q4k_block(&f, &mut expect);
            let mut got = [0u8; Q4_K_PACKED_BYTES];
            requant_q6k_to_q4k_block(&blk, &mut got);
            assert_eq!(got, expect, "requant mismatch trial {trial}");
        }
    }
}
