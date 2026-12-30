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

pub fn repack_q4k(src: &[u8]) -> Vec<u8> {
    repack_q4k_nt(src, 0)
}

/// `nthreads == 0` selects the physical-core default for large tensors;
/// `1` forces single-threaded repacking (used when the caller already runs
/// several tensors concurrently, to avoid nested oversubscription).
pub fn repack_q4k_nt(src: &[u8], nthreads_req: usize) -> Vec<u8> {
    assert!(src.len() % Q4_K_BLOCK_BYTES == 0);
    let mut dst = vec![0u8; src.len()];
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
pub fn dequant_q6k_block(block: &[u8], out: &mut [f32]) {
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

/// Quantize one f32 row (length divisible by 256) into compact Q4_K blocks
/// (144 bytes each) with the interleaved nibble layout used by the kernels.
/// Per-32-value groups get an affine 4-bit scale/offset; the 8 groups of a
/// 256-value super-block are then compressed into the native Q4_K 6-bit header.
/// Quantize one 256-value f32 block into a compact 144-byte Q4_K block
/// (identical math to [`quantize_q4k_row`], without allocation).
pub fn quantize_q4k_block(src: &[f32], out: &mut [u8]) {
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
        if sc <= 1e-12 || !sc.is_finite() {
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

#[cfg(test)]
mod tests {
    use super::*;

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
            assert_eq!(&row[bi * Q4_K_BLOCK_BYTES..(bi + 1) * Q4_K_BLOCK_BYTES], &blk[..]);
            // Round-trip error stays within the 4-bit affine bound.
            let mut dq = [0f32; QK_K];
            dequant_q4k_block_opt(&blk, &mut dq);
            for i in 0..QK_K {
                assert!((dq[i] - x[bi * QK_K + i]).abs() < 0.2, "roundtrip {} {}", dq[i], x[bi * QK_K + i]);
            }
        }
    }
}
