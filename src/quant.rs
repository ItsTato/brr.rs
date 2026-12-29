//! Quantized block formats used by the LFM3-VL GGUF checkpoint.
//!
//! Q4_K super-blocks are repacked once at load time into a nibble-interleaved
//! layout (same 144-byte size) that lets the AVX2 kernels expand 16 bytes into
//! 32 floats with one `cvtepu8_epi16` step. Q6_K is consumed in its native
//! layout.

pub const QK_K: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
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

/// Decode the 8 scale and 8 min values of a Q4_K super-block header.
#[inline]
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

/// Repack a whole Q4_K tensor (load-time) into the interleaved-nibble layout.
pub fn repack_q4k(src: &[u8]) -> Vec<u8> {
    assert!(src.len() % Q4_K_BLOCK_BYTES == 0);
    let mut dst = vec![0u8; src.len()];
    for (sb, db) in src.chunks_exact(Q4_K_BLOCK_BYTES).zip(dst.chunks_exact_mut(Q4_K_BLOCK_BYTES)) {
        // header (d, dmin, scales) is untouched
        db[..16].copy_from_slice(&sb[..16]);
        let sq = &sb[16..144];
        let dq = &mut db[16..144];
        for p in 0..4 {
            let pair = &sq[p * 32..p * 32 + 32];
            for i in 0..16 {
                // sub-block 2p: low nibbles become elems 0..15, high nibbles 16..31
                let a0 = pair[i] & 0x0f;
                let a1 = pair[i + 16] & 0x0f;
                dq[32 * p + i] = a0 | (a1 << 4);
                // sub-block 2p+1: originally the high nibbles of the same 32 bytes
                let b0 = pair[i] >> 4;
                let b1 = pair[i + 16] >> 4;
                dq[32 * p + 16 + i] = b0 | (b1 << 4);
            }
        }
    }
    dst
}

/// Dequantize one repacked Q4_K super-block into 256 f32 values.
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

/// Round-trip check of the Q4_K repack: dequantizing repacked blocks must match
/// dequantizing native blocks bit-for-bit.
pub fn verify_repack_block(native: &[u8]) -> bool {
    let mut r = vec![0u8; native.len()];
    let mut a = [0f32; QK_K];
    let mut b = [0f32; QK_K];
    dequant_q4k_block_native(native, &mut a);
    // repack just this block by calling repack_q4k on a one-block slice
    r.copy_from_slice(&repack_q4k(native));
    dequant_q4k_block_opt(&r, &mut b);
    a == b
}
