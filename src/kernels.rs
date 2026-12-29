//! Matrix storage and compute kernels: f32, interleaved Q4_K and native Q6_K.
//!
//! Matrices are row-major `[rows, cols]` (y = W x).
//!
//! Fast path (AVX2): activations are dynamically quantized to int8 in small
//! groups (32 values for Q4_K, 16 for Q6_K) and the dot products run through
//! `vpmaddubsw`/`vpmaddwd`, the same general strategy used by production CPU
//! runtimes. Weights stay quantized: 4-bit Q4_K values are expanded from their
//! interleaved nibbles to 32 unsigned bytes, and 6-bit Q6_K values to 16
//! unsigned bytes, then multiplied by signed int8 activations. Per-group
//! scales/mins are applied in f32.
//!
//! Fallback (non-AVX2): scalar integer kernels using the same quantized
//! activations, so both paths are numerically comparable.

use crate::pool::{split_range, Pool};
use crate::quant::*;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static F: OnceLock<bool> = OnceLock::new();
        *F.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub enum MatData {
    F32(Vec<f32>),
    Q4K(Vec<u8>),
    Q6K(Vec<u8>),
}

/// Dynamically quantized int8 activations for all fast-path kernels.
pub struct XQuant {
    pub t: usize,
    pub cols: usize,
    /// Per-32-group int8 activations (Q4_K), row-major `[t, cols]`.
    pub q32: Vec<i8>,
    pub s32: Vec<f32>,
    pub sum32: Vec<f32>,
    /// Per-16-group int8 activations (Q6_K), row-major `[t, cols]`.
    pub q16: Vec<i8>,
    pub s16: Vec<f32>,
    pub sum16: Vec<f32>,
}

fn quantize_groups(x: &[f32], t: usize, cols: usize, group: usize, q: &mut Vec<i8>, s: &mut Vec<f32>, sum: &mut Vec<f32>) {
    let ng = cols / group;
    q.resize(t * cols, 0);
    s.resize(t * ng, 0.0);
    sum.resize(t * ng, 0.0);
    for ti in 0..t {
        let row = &x[ti * cols..(ti + 1) * cols];
        for g in 0..ng {
            let xg = &row[g * group..(g + 1) * group];
            let mut maxabs = 0f32;
            let mut sx = 0f32;
            for &v in xg {
                let a = v.abs();
                if a > maxabs {
                    maxabs = a;
                }
                sx += v;
            }
            let idx = ti * ng + g;
            sum[idx] = sx;
            if maxabs == 0.0 {
                s[idx] = 0.0;
                for j in 0..group {
                    q[ti * cols + g * group + j] = 0;
                }
            } else {
                let scale = maxabs / 127.0;
                let inv = 127.0 / maxabs;
                s[idx] = scale;
                for j in 0..group {
                    let v = (xg[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    q[ti * cols + g * group + j] = v;
                }
            }
        }
    }
}

impl XQuant {
    pub fn new(x: &[f32], t: usize, cols: usize, need32: bool, need16: bool) -> Self {
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
        };
        if need32 {
            quantize_groups(x, t, cols, 32, &mut out.q32, &mut out.s32, &mut out.sum32);
        }
        if need16 {
            quantize_groups(x, t, cols, 16, &mut out.q16, &mut out.s16, &mut out.sum16);
        }
        out
    }
}

pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: MatData,
}

impl Mat {
    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data: MatData::F32(data) }
    }
    /// `raw` is native GGUF Q4_K bytes; repacked to the interleaved layout.
    pub fn from_q4k_raw(rows: usize, cols: usize, raw: &[u8]) -> Self {
        assert_eq!(cols % QK_K, 0);
        assert_eq!(raw.len(), rows * cols / QK_K * Q4_K_BLOCK_BYTES);
        Self { rows, cols, data: MatData::Q4K(repack_q4k(raw)) }
    }
    pub fn from_q6k_raw(rows: usize, cols: usize, raw: &[u8]) -> Self {
        assert_eq!(cols % QK_K, 0);
        assert_eq!(raw.len(), rows * cols / QK_K * Q6_K_BLOCK_BYTES);
        Self { rows, cols, data: MatData::Q6K(raw.to_vec()) }
    }

    fn need32(&self) -> bool {
        matches!(self.data, MatData::Q4K(_))
    }
    fn need16(&self) -> bool {
        matches!(self.data, MatData::Q6K(_))
    }

    /// y[0..rows] = W * x. Parallel across output rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32], pool: &Pool) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let xq = if self.need32() || self.need16() {
            Some(XQuant::new(x, 1, self.cols, self.need32(), self.need16()))
        } else {
            None
        };
        let xqr = xq.as_ref();
        let rows = self.rows;
        let nthreads = pool.threads().min(rows.max(1));
        let yaddr = y.as_mut_ptr() as usize;
        pool.run(|idx| {
            if idx >= nthreads {
                return;
            }
            let (r0, r1) = split_range(rows, nthreads, idx);
            let yp = yaddr as *mut f32;
            unsafe {
                self.matvec_rows_into(x, xqr, yp, r0, r1);
            }
        });
    }

    /// Add W * x to y (y is not zeroed). Parallel across rows.
    pub fn matvec_add(&self, x: &[f32], y: &mut [f32], pool: &Pool) {
        let xq = if self.need32() || self.need16() {
            Some(XQuant::new(x, 1, self.cols, self.need32(), self.need16()))
        } else {
            None
        };
        let xqr = xq.as_ref();
        let rows = self.rows;
        let nthreads = pool.threads().min(rows.max(1));
        let yaddr = y.as_mut_ptr() as usize;
        pool.run(|idx| {
            if idx >= nthreads {
                return;
            }
            let (r0, r1) = split_range(rows, nthreads, idx);
            let yp = yaddr as *mut f32;
            for r in r0..r1 {
                let v = self.row_dot(x, xqr, r);
                unsafe {
                    *yp.add(r) += v;
                }
            }
        });
    }

    fn row_dot(&self, x: &[f32], xq: Option<&XQuant>, r: usize) -> f32 {
        match &self.data {
            MatData::F32(w) => dot_f32(&w[r * self.cols..(r + 1) * self.cols], x),
            MatData::Q4K(w) => {
                let stride = self.cols / QK_K * Q4_K_BLOCK_BYTES;
                dot_q4k_row_q8(&w[r * stride..(r + 1) * stride], xq.unwrap(), 0)
            }
            MatData::Q6K(w) => {
                let stride = self.cols / QK_K * Q6_K_BLOCK_BYTES;
                dot_q6k_row_q8(&w[r * stride..(r + 1) * stride], xq.unwrap(), 0)
            }
        }
    }

    /// # Safety: `[r0, r1)` must not overlap with another concurrent writer.
    unsafe fn matvec_rows_into(&self, x: &[f32], xq: Option<&XQuant>, y: *mut f32, r0: usize, r1: usize) {
        let cols = self.cols;
        match &self.data {
            MatData::F32(w) => {
                for r in r0..r1 {
                    *y.add(r) = dot_f32(&w[r * cols..(r + 1) * cols], x);
                }
            }
            MatData::Q4K(w) => {
                let stride = cols / QK_K * Q4_K_BLOCK_BYTES;
                let xq = xq.unwrap();
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    *y.add(r) = dot_q4k_row_q8(row, xq, 0);
                }
            }
            MatData::Q6K(w) => {
                let stride = cols / QK_K * Q6_K_BLOCK_BYTES;
                let xq = xq.unwrap();
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    *y.add(r) = dot_q6k_row_q8(row, xq, 0);
                }
            }
        }
    }

    /// Batched matrix multiply: x is `[t, cols]`, y is `[t, rows]` row-major.
    /// y is overwritten.
    pub fn matmul(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(y.len(), t * self.rows);
        if t == 1 {
            self.matvec(x, y, pool);
            return;
        }
        let rows = self.rows;
        let nthreads = pool.threads().min(rows.max(1));
        let yaddr = y.as_mut_ptr() as usize;
        // Pre-quantize activations for the int8 path.
        let xq = if self.need32() || self.need16() {
            Some(XQuant::new(x, t, self.cols, self.need32(), self.need16()))
        } else {
            None
        };
        let xqr = xq.as_ref();
        pool.run(|idx| {
            if idx >= nthreads {
                return;
            }
            let (r0, r1) = split_range(rows, nthreads, idx);
            let yp = yaddr as *mut f32;
            unsafe {
                self.matmul_rows(x, xqr, t, yp, r0, r1);
            }
        });
    }

    /// Generic batched matmul. Uses f32 weight-row dequant + f32 dots over the
    /// original activations for now; Q4_K/Q6_K have specialized tiled kernels
    /// elsewhere once prefill performance matters.
    unsafe fn matmul_rows(&self, x: &[f32], _xq: Option<&XQuant>, t: usize, yp: *mut f32, r0: usize, r1: usize) {
        let cols = self.cols;
        let rows = self.rows;
        match &self.data {
            MatData::F32(w) => {
                for r in r0..r1 {
                    let row = &w[r * cols..(r + 1) * cols];
                    for tt in 0..t {
                        *yp.add(tt * rows + r) = dot_f32(row, &x[tt * cols..(tt + 1) * cols]);
                    }
                }
            }
            MatData::Q4K(w) => {
                let nblk = cols / QK_K;
                let stride = nblk * Q4_K_BLOCK_BYTES;
                let mut wrow = vec![0f32; cols];
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    for b in 0..nblk {
                        dequant_q4k_block_opt(&row[b * Q4_K_BLOCK_BYTES..], &mut wrow[b * QK_K..(b + 1) * QK_K]);
                    }
                    for tt in 0..t {
                        *yp.add(tt * rows + r) = dot_f32(&wrow, &x[tt * cols..(tt + 1) * cols]);
                    }
                }
            }
            MatData::Q6K(w) => {
                let nblk = cols / QK_K;
                let stride = nblk * Q6_K_BLOCK_BYTES;
                let mut wrow = vec![0f32; cols];
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    for b in 0..nblk {
                        dequant_q6k_block(&row[b * Q6_K_BLOCK_BYTES..], &mut wrow[b * QK_K..(b + 1) * QK_K]);
                    }
                    for tt in 0..t {
                        *yp.add(tt * rows + r) = dot_f32(&wrow, &x[tt * cols..(tt + 1) * cols]);
                    }
                }
            }
        }
    }
}

/// Sum each contiguous group of 32 activation values.
pub fn group32_sums(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len() / 32];
    for (i, o) in out.iter_mut().enumerate() {
        let g = &x[i * 32..i * 32 + 32];
        let mut s = 0f32;
        for &v in g {
            s += v;
        }
        *o = s;
    }
    out
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::dot_f32(a, b) };
    }
    scalar::dot_f32(a, b)
}

pub fn dot_q4k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
    if cfg!(target_arch = "x86_64") && has_avx2() {
        #[cfg(target_arch = "x86_64")]
        return unsafe { avx2::dot_q4k_row_q8(row, xq, ti) };
    }
    scalar::dot_q4k_row_q8(row, xq, ti)
}

pub fn dot_q6k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
    if cfg!(target_arch = "x86_64") && has_avx2() {
        #[cfg(target_arch = "x86_64")]
        return unsafe { avx2::dot_q6k_row_q8(row, xq, ti) };
    }
    scalar::dot_q6k_row_q8(row, xq, ti)
}

mod scalar {
    use super::*;

    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        let mut s3 = 0f32;
        let n = a.len();
        let mut i = 0;
        while i + 4 <= n {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        while i < n {
            s0 += a[i] * b[i];
            i += 1;
        }
        (s0 + s1) + (s2 + s3)
    }

    pub fn dot_q4k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q4_K_BLOCK_BYTES * QK_K;
        let xbase = ti * cols;
        let mut total = 0f32;
        for (b, block) in row.chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
            let (scales, mins) = q4k_scale_min(block);
            let qs = &block[16..144];
            for j in 0..8 {
                let g = b * 8 + j;
                let gb = &qs[j * 16..j * 16 + 16];
                let xg = &xq.q32[xbase + g * 32..xbase + g * 32 + 32];
                let mut d = 0i32;
                for i in 0..16 {
                    d += (gb[i] & 0x0f) as i32 * xg[i] as i32;
                    d += (gb[i] >> 4) as i32 * xg[i + 16] as i32;
                }
                total += scales[j] * xq.s32[ti * (cols / 32) + g] * d as f32 - mins[j] * xq.sum32[ti * (cols / 32) + g];
            }
        }
        total
    }

    pub fn dot_q6k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q6_K_BLOCK_BYTES * QK_K;
        let xbase = ti * cols;
        let ng = cols / 16;
        let mut total = 0f32;
        for (b, block) in row.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
            let d = read_f16(&block[208..210]);
            let sc = &block[192..208];
            for half in 0..2 {
                let ql = &block[half * 64..half * 64 + 64];
                let qh = &block[128 + half * 32..128 + half * 32 + 32];
                let s = &sc[half * 8..half * 8 + 8];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0f) as u32 | (((qh[l] >> 0) & 3) as u32) << 4) as i32;
                    let q2 = ((ql[l + 32] & 0x0f) as u32 | (((qh[l] >> 2) & 3) as u32) << 4) as i32;
                    let q3 = ((ql[l] >> 4) as u32 | (((qh[l] >> 4) & 3) as u32) << 4) as i32;
                    let q4 = ((ql[l + 32] >> 4) as u32 | (((qh[l] >> 6) & 3) as u32) << 4) as i32;
                    let base = b * 16 + half * 8 + l / 16 * 2;
                    let (g1, g2, g3, g4) = (base + 0, base + 2, base + 4, base + 6);
                    let _ = is;
                    let xi1 = xq.q16[xbase + (b * 256 + half * 128 + l) as usize] as i32;
                    let xi2 = xq.q16[xbase + (b * 256 + half * 128 + 32 + l) as usize] as i32;
                    let xi3 = xq.q16[xbase + (b * 256 + half * 128 + 64 + l) as usize] as i32;
                    let xi4 = xq.q16[xbase + (b * 256 + half * 128 + 96 + l) as usize] as i32;
                    let _ = (q1, q2, q3, q4, xi1, xi2, xi3, xi4, g1, g2, g3, g4);
                }
                for lb in 0..2 {
                    for (qi, qoff) in [0usize, 2, 4, 6].iter().enumerate() {
                        let g16 = (b * 16 + half * 8 + lb + qoff) as usize;
                        let sx = xq.s16[ti * ng + g16];
                        let xsum = xq.sum16[ti * ng + g16];
                        let xoff = xbase + g16 * 16;
                        let mut dint = 0i32;
                        for l in 0..16 {
                            let ll = lb * 16 + l;
                            let qv = match qi {
                                0 => (ql[ll] & 0x0f) as i32 | (((qh[ll] >> 0) & 3) as i32) << 4,
                                1 => (ql[ll + 32] & 0x0f) as i32 | (((qh[ll] >> 2) & 3) as i32) << 4,
                                2 => (ql[ll] >> 4) as i32 | (((qh[ll] >> 4) & 3) as i32) << 4,
                                _ => (ql[ll + 32] >> 4) as i32 | (((qh[ll] >> 6) & 3) as i32) << 4,
                            };
                            dint += qv * xq.q16[xoff + l] as i32;
                        }
                        let scale = d * (s[lb + qoff] as i8 as f32);
                        total += scale * (sx * dint as f32 - 32.0 * xsum);
                    }
                }
            }
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hsum128(v: __m128) -> f32 {
        let s = _mm_hadd_ps(v, v);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut i = 0;
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), s3);
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let mut sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        if i < n {
            let mut tail = 0f32;
            while i < n {
                tail += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            sum = _mm256_add_ps(sum, _mm256_set1_ps(tail));
        }
        hsum256(sum)
    }

    /// Q4_K (interleaved nibbles) dot int8 activations, per 32-value groups.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q4_K_BLOCK_BYTES * QK_K;
        let xbase = ti * cols;
        let nblk = row.len() / Q4_K_BLOCK_BYTES;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut vacc0 = _mm256_setzero_ps();
        let mut vacc1 = _mm256_setzero_ps();
        let mut minacc = 0f32;
        let xq_ptr = xq.q32.as_ptr().add(xbase);
        let xs_ptr = xq.s32.as_ptr().add(ti * (cols / 32));
        let xsum_ptr = xq.sum32.as_ptr().add(ti * (cols / 32));
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_BLOCK_BYTES;
            let (scales, mins) = q4k_scale_min(std::slice::from_raw_parts(block, 16));
            for j in 0..8 {
                let g = b * 8 + j;
                let bytes = _mm_loadu_si128(block.add(16 + j * 16) as *const __m128i);
                let lo = _mm_and_si128(bytes, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
                let q32 = _mm256_set_m128i(hi, lo);
                let x32 = _mm256_loadu_si256(xq_ptr.add(g * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(q32, x32);
                let p32 = _mm256_madd_epi16(p16, ones16);
                let pf = _mm256_cvtepi32_ps(p32);
                let sc = scales[j] * *xs_ptr.add(g);
                let v = _mm256_mul_ps(pf, _mm256_set1_ps(sc));
                if j & 1 == 0 {
                    vacc0 = _mm256_add_ps(vacc0, v);
                } else {
                    vacc1 = _mm256_add_ps(vacc1, v);
                }
                minacc -= mins[j] * *xsum_ptr.add(g);
            }
        }
        hsum256(_mm256_add_ps(vacc0, vacc1)) + minacc
    }

    /// Q6_K dot int8 activations, per 16-value groups. 128-bit q unpacking.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q6_K_BLOCK_BYTES * QK_K;
        let nblk = row.len() / Q6_K_BLOCK_BYTES;
        let ng = cols / 16;
        let xbase = ti * cols;
        let qbase = xq.q16.as_ptr().add(xbase);
        let sbase = xq.s16.as_ptr().add(ti * ng);
        let sumbase = xq.sum16.as_ptr().add(ti * ng);
        let m0f = _mm_set1_epi8(0x0f);
        let m3 = _mm_set1_epi8(0x03);
        let ones16 = _mm_set1_epi16(1);
        let mut vacc = _mm_setzero_ps();
        let mut minacc = 0f32;
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q6_K_BLOCK_BYTES;
            let d = read_f16(std::slice::from_raw_parts(block.add(208), 2));
            let sc = block.add(192);
            for half in 0..2 {
                let ql = block.add(half * 64);
                let qh = block.add(128 + half * 32);
                let s = sc.add(half * 8);
                for lb in 0..2 {
                    let ql0 = _mm_loadu_si128(ql.add(lb * 16) as *const __m128i);
                    let ql1 = _mm_loadu_si128(ql.add(32 + lb * 16) as *const __m128i);
                    let qhb = _mm_loadu_si128(qh.add(lb * 16) as *const __m128i);
                    let q1 = _mm_or_si128(_mm_and_si128(ql0, m0f), _mm_slli_epi16(_mm_and_si128(qhb, m3), 4));
                    let q2 = _mm_or_si128(
                        _mm_and_si128(ql1, m0f),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 2), m3), 4),
                    );
                    let q3 = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql0, 4), m0f),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 4), m3), 4),
                    );
                    let q4 = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql1, 4), m0f),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 6), m3), 4),
                    );
                    let gbase = b * 16 + half * 8 + lb;
                    let qs = [q1, q2, q3, q4];
                    let goffs = [0usize, 2, 4, 6];
                    for qi in 0..4 {
                        let g = gbase + goffs[qi];
                        let xv = _mm_loadu_si128(qbase.add(g * 16) as *const __m128i);
                        let p16 = _mm_maddubs_epi16(qs[qi], xv);
                        let p32 = _mm_madd_epi16(p16, ones16);
                        let pf = _mm_cvtepi32_ps(p32);
                        let scale = d * (*s.add(lb + goffs[qi]) as i8 as f32);
                        vacc = _mm_fmadd_ps(pf, _mm_set1_ps(scale * *sbase.add(g)), vacc);
                        minacc -= scale * 32.0 * *sumbase.add(g);
                    }
                }
            }
        }
        hsum128(vacc) + minacc
    }
}
