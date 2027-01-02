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
/// Value-aware boolean env gate: true when the variable is present and
/// not explicitly off (`0`/`false`/`off`/`no`, case-insensitive, trimmed).
/// Unset = false. This makes `BRR_W6=0` disable the path instead of
/// silently enabling it (the presence-only trap).
pub fn env_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            !(v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no"))
        }
        Err(_) => false,
    }
}

pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static F: OnceLock<bool> = OnceLock::new();
        *F.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub enum MatData {
    F32(Vec<f32>),
    Q4K(AlignedBytes),
    Q6K(AlignedBytes),
}

/// Dynamically quantized int8 activations for all fast-path kernels.
pub struct XQuant {
    pub t: usize,
    pub cols: usize,
    /// Per-32-group int8 activations (Q4_K), row-major `[t, cols]`.
    pub q32: Vec<i8>,
    /// Blocked group-major copy of `q32` for multi-token kernels:
    /// `[token-tile][g][k][32]` with 8-token tiles (`k = t % 8`, t padded
    /// to `tpad`). Lets an 8-token tile load its 8 activation vectors for
    /// one group from one sequential 256-byte run inside a single
    /// contiguous 16 KB (cols=2048) tile, instead of 8 lines strided by
    /// `cols` bytes. Blocking by token-tile keeps the tile TLB/L1-local
    /// for large t (a plain `[g][t][32]` layout strides groups by
    /// `tpad*32` bytes and measured slower at t=512). Built only when
    /// `t > 1`; the multi-token kernels use displacement addressing on
    /// this layout when `t0 % 8 == 0` (always true from `matmul_rows`)
    /// and fall back to per-token tile addressing otherwise.
    pub q32_gm: Vec<i8>,
    /// Blocked activation repack for the 8x8 GEMM kernel (built when
    /// need32 && t>=4; 128 B per 4-token tile per 32-value group).
    pub actb: ActB,
    /// Blocked activation repack for the 8x4 Q6_K GEMM kernel (built by
    /// `new_gemm6`; per-16-group, 2 chunks of 8 repeated to 32 B).
    pub actb6: ActB,
    pub s32: Vec<f32>,
    pub sum32: Vec<f32>,
    /// Per-16-group int8 activations (Q6_K), row-major `[t, cols]`.
    pub q16: Vec<i8>,
    /// Blocked group-major copy of `q16` for multi-token kernels:
    /// `[token-tile][8-group block][k][128]` with 8-token tiles (see
    /// `q32_gm`); one token's 8 groups are contiguous (128 B).
    pub q16_gm: Vec<i8>,
    pub s16: Vec<f32>,
    pub sum16: Vec<f32>,
    /// Group-major copies for multi-token kernels: `[group][t]`, zero padded to
    /// a multiple of 8 tokens per group.
    pub s32_g: Vec<f32>,
    pub sum32_g: Vec<f32>,
    pub s16_g: Vec<f32>,
    pub sum16_g: Vec<f32>,
    pub ng32: usize,
    pub ng16: usize,
    pub tpad: usize,
}

fn quantize_groups(x: &[f32], t: usize, cols: usize, group: usize, q: &mut Vec<i8>, s: &mut Vec<f32>, sum: &mut Vec<f32>) {
    let ng = cols / group;
    debug_assert_eq!(q.len(), t * cols);
    debug_assert_eq!(s.len(), t * ng);
    debug_assert_eq!(sum.len(), t * ng);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe {
            avx2::quantize_groups_avx2(x, t, ng, cols, group, q.as_mut_ptr(), s.as_mut_ptr(), sum.as_mut_ptr());
        }
        return;
    }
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

/// Slice-based clone of [`quantize_groups`]' scalar loop (reached only
/// when AVX2 is unavailable, matching that path's math exactly) for use
/// on sub-ranges inside fused quantize+fill regions.
fn quantize_groups_slice(x: &[f32], t: usize, cols: usize, group: usize, q: &mut [i8], s: &mut [f32], sum: &mut [f32]) {
    let ng = cols / group;
    debug_assert_eq!(q.len(), t * cols);
    debug_assert_eq!(s.len(), t * ng);
    debug_assert_eq!(sum.len(), t * ng);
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

fn fill_group_major(v: &[f32], ng: usize, t: usize, tpad: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), ng * tpad);
    for g in 0..ng {
        let dst = &mut out[g * tpad..(g + 1) * tpad];
        for ti in 0..t {
            dst[ti] = v[ti * ng + g];
        }
        for ti in t..tpad {
            dst[ti] = 0.0;
        }
    }
}

/// Transpose token-major q32 `[t][cols]` into blocked group-major
/// `[tile][g][k][32]` (8 tokens per tile) in cache-blocked tiles
/// (8 groups x 32 tokens). Padding slots are zeroed explicitly.
fn fill_group_major_q32(q: &[i8], t: usize, tpad: usize, cols: usize, out: &mut [i8]) {
    let ng = cols / 32;
    debug_assert_eq!(out.len(), ng * tpad * 32);
    for gb in (0..ng).step_by(8) {
        let ge = ng.min(gb + 8);
        for tb in (0..tpad).step_by(32) {
            let te = tpad.min(tb + 32);
            for g in gb..ge {
                for tk in tb..te {
                    let dst = ((tk >> 3) * ng + g) * 256 + (tk & 7) * 32;
                    if tk < t {
                        let src = tk * cols + g * 32;
                        out[dst..dst + 32].copy_from_slice(&q[src..src + 32]);
                    } else {
                        out[dst..dst + 32].fill(0);
                    }
                }
            }
        }
    }
}

/// Transpose token-major q16 `[t][cols]` into blocked group-major
/// `[tile][g16][k][16]` (8 tokens per tile) in cache-blocked tiles.
fn fill_group_major_q16(q: &[i8], t: usize, tpad: usize, cols: usize, out: &mut [i8]) {
    // Layout: [token-tile][8-group block][k][128] - one token's 8 groups
    // (128 bytes) are contiguous so the Q6 kernel's four 32-byte loads
    // (group pairs) are sequential within one 128-byte run.
    let ng = cols / 16;
    let ngb = ng / 8;
    debug_assert_eq!(out.len(), ng * tpad * 16);
    for gb in (0..ng).step_by(8) {
        let ge = ng.min(gb + 8);
        for tb in (0..tpad).step_by(32) {
            let te = tpad.min(tb + 32);
            for g in gb..ge {
                for tk in tb..te {
                    let dst = (((tk >> 3) * ngb + (g >> 3)) * 8 + (tk & 7)) * 128 + (g & 7) * 16;
                    if tk < t {
                        let src = tk * cols + g * 16;
                        out[dst..dst + 16].copy_from_slice(&q[src..src + 16]);
                    } else {
                        out[dst..dst + 16].fill(0);
                    }
                }
            }
        }
    }
}

fn fill_group_major_par(
    v: &[f32], ng: usize, t: usize, tpad: usize, out: &mut [f32], pool: &Pool,
) {
    debug_assert_eq!(out.len(), ng * tpad);
    let nt = pool.threads().min(ng).max(1);
    if t < 8 || nt <= 1 {
        fill_group_major(v, ng, t, tpad, out);
        return;
    }
    let addr = out.as_mut_ptr() as usize;
    let vaddr = v.as_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (g0, g1) = split_range(ng, nt, idx);
        unsafe {
            for g in g0..g1 {
                let dst = (addr as *mut f32).add(g * tpad);
                for ti in 0..t {
                    *dst.add(ti) = *(vaddr as *const f32).add(ti * ng + g);
                }
                for ti in t..tpad {
                    *dst.add(ti) = 0.0;
                }
            }
        }
    });
}

fn fill_group_major_q32_par(
    q: &[i8], t: usize, tpad: usize, cols: usize, out: &mut [i8], pool: &Pool,
) {
    let ng = cols / 32;
    debug_assert_eq!(out.len(), ng * tpad * 32);
    let nblocks = (ng + 7) / 8;
    let nt = pool.threads().min(nblocks).max(1);
    if t < 8 || nt <= 1 {
        fill_group_major_q32(q, t, tpad, cols, out);
        return;
    }
    let outaddr = out.as_mut_ptr() as usize;
    let qaddr = q.as_ptr() as usize;
    let qlen = q.len();
    let outlen = out.len();
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (b0, b1) = split_range(nblocks, nt, idx);
        unsafe {
            let out = std::slice::from_raw_parts_mut(outaddr as *mut i8, outlen);
            let q = std::slice::from_raw_parts(qaddr as *const i8, qlen);
            for blk in b0..b1 {
                let gb = blk * 8;
                let ge = (gb + 8).min(ng);
                for tb in (0..tpad).step_by(32) {
                    let te = tpad.min(tb + 32);
                    for g in gb..ge {
                        for tk in tb..te {
                            let dst = ((tk >> 3) * ng + g) * 256 + (tk & 7) * 32;
                            if tk < t {
                                let src = tk * cols + g * 32;
                                out[dst..dst + 32].copy_from_slice(&q[src..src + 32]);
                            } else {
                                out[dst..dst + 32].fill(0);
                            }
                        }
                    }
                }
            }
        }
    });
}

fn fill_group_major_q16_par(
    q: &[i8], t: usize, tpad: usize, cols: usize, out: &mut [i8], pool: &Pool,
) {
    let ng = cols / 16;
    let ngb = ng / 8;
    debug_assert_eq!(out.len(), ng * tpad * 16);
    let nt = pool.threads().min(ngb).max(1);
    if t < 8 || nt <= 1 {
        fill_group_major_q16(q, t, tpad, cols, out);
        return;
    }
    let outaddr = out.as_mut_ptr() as usize;
    let qaddr = q.as_ptr() as usize;
    let qlen = q.len();
    let outlen = out.len();
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (gb0, gb1) = split_range(ngb, nt, idx);
        unsafe {
            let out = std::slice::from_raw_parts_mut(outaddr as *mut i8, outlen);
            let q = std::slice::from_raw_parts(qaddr as *const i8, qlen);
            for gb in gb0..gb1 {
                for tk in 0..tpad {
                    let dst = (((tk >> 3) * ngb + gb) * 8 + (tk & 7)) * 128;
                    if tk < t {
                        let src = tk * cols + gb * 128;
                        out[dst..dst + 128].copy_from_slice(&q[src..src + 128]);
                    } else {
                        out[dst..dst + 128].fill(0);
                    }
                }
            }
        }
    });
}

/// Per-thread reusable XQuant/ActB buffers. Runtime tensors quantize the
/// same handful of activation shapes on every layer/matmul/decode step;
/// keeping the backing allocations alive avoids mmap/munmap churn and
/// repeated page faults (fresh multi-MB ActB buffers were mapped and
/// faulted for every fused GEMM at prefill).
#[derive(Default)]
struct XQPool {
    q32: Vec<Vec<i8>>,
    q32_gm: Vec<Vec<i8>>,
    actb_b: Vec<Vec<i8>>,
    actb6_b: Vec<Vec<i8>>,
    q16: Vec<Vec<i8>>,
    q16_gm: Vec<Vec<i8>>,
    s32: Vec<Vec<f32>>,
    sum32: Vec<Vec<f32>>,
    s16: Vec<Vec<f32>>,
    sum16: Vec<Vec<f32>>,
    s32_g: Vec<Vec<f32>>,
    sum32_g: Vec<Vec<f32>>,
    s16_g: Vec<Vec<f32>>,
    sum16_g: Vec<Vec<f32>>,
}
const XQ_POOL_MAX: usize = 4;
thread_local! {
    static XQ_POOL: std::cell::RefCell<XQPool> = std::cell::RefCell::new(XQPool::default());
    /// Per-thread f32 weight panel scratch for `matmul_f32_panel`
    /// (64 rows x cols), reused across calls.
    static F32_PANEL: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Scratch rows for tiled dequantize+transpose into panel layout.
    static DEQUANT_ROWS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn take_vec<T>(list: &mut Vec<Vec<T>>, len: usize) -> Vec<T> {
    let mut v = list.pop().unwrap_or_default();
    if v.capacity() < len {
        v.reserve(len - v.len());
    }
    // Safety: callers overwrite every element before any read (quantizers
    // and group-major fills write the full requested range).
    unsafe { v.set_len(len) };
    v
}

#[inline]
fn put_vec<T>(list: &mut Vec<Vec<T>>, v: Vec<T>) {
    if list.len() < XQ_POOL_MAX && v.capacity() > 0 {
        list.push(v);
    }
}

/// Shared budget (bytes) for resident fp32 panels + W8 repacks:
/// at most half of currently-available RAM, capped at 8 GiB.
static EXTRA_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn extra_budget_claim(bytes: usize) -> bool {
    // Query MemAvailable once: lazy W8/W6/panel builds call this once per
    // matrix (hundreds of times on the first long prefill), and re-reading
    // /proc/meminfo each time is pure startup latency.
    static AVAIL: OnceLock<u64> = OnceLock::new();
    let avail: u64 = *AVAIL.get_or_init(|| {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("MemAvailable:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
                    .map(|kb| kb * 1024)
            })
            .unwrap_or(8 * 1024 * 1024 * 1024)
    });
    let budget = ((avail / 2) as usize).min(8 * 1024 * 1024 * 1024);
    if EXTRA_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed) + bytes > budget {
        EXTRA_BYTES.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
        false
    } else {
        true
    }
}

struct W8 {
    rows: usize,
    cols: usize,
    nb: usize,   // superblocks per row (cols/256)
    nwt: usize,  // 8-row tiles
    /// Per tile/superblock/group: 8 chunks of 4 k; each 32-byte chunk holds
    /// all 8 rows x 4 k values (byte 4*r + j = row r, k=4c+j).
    a: AlignedVec<u8>,          // nwt*nb*8 groups*256 B
    /// Per tile/superblock/group: 16 i16 = [s(row0),s(row0),...,s(row7),s(row7)].
    scale_i16: AlignedVec<i16>, // nwt*nb*8 groups*16
    wmin: AlignedVec<f32>,      // nwt*nb*8 groups*8 rows (dmin*min, lane-packed)
    wd: AlignedVec<f32>,        // nwt*nb*8 rows (superblock d, lane-packed)
}

#[inline]
fn scale_min_ints(block: &[u8]) -> ([i32; 8], [i32; 8]) {
    // Same decoding as crate::quant::q4k_scale_min (returns f32 d*int).
    let q = &block[4..16];
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for j in 0..8 {
        if j < 4 {
            sc[j] = (q[j] & 63) as i32;
            mn[j] = (q[j + 4] & 63) as i32;
        } else {
            sc[j] = ((q[j + 4] & 0x0f) as i32) | (((q[j - 4] >> 6) as i32) << 4);
            mn[j] = ((q[j + 4] >> 4) as i32) | (((q[j] >> 6) as i32) << 4);
        }
    }
    (sc, mn)
}

unsafe fn build_w8_range(
    ap: usize,
    sp: usize,
    wmp: usize,
    wdp: usize,
    pp: usize,
    nb: usize,
    stride: usize,
    w0: usize,
    w1: usize,
) {
    let a = ap as *mut u8;
    let si = sp as *mut i16;
    let wm = wmp as *mut f32;
    let wd = wdp as *mut f32;
    let pk = pp as *const u8;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        pack_w8_tiles_avx2(pk, a, si, wm, wd, w0, w1, nb, stride);
        return;
    }
    const M: u32 = 0x0f0f_0f0f;
    for wt in w0..w1 {
        for b in 0..nb {
            let block_base = (wt * nb + b) * 8;
            for r in 0..8 {
                let actual = wt * 8 + r;
                let block = std::slice::from_raw_parts(pk.add(actual * stride + b * 144), 144);
                let (sci, mni) = scale_min_ints(block);
                let dv = crate::quant::read_f16(&block[0..2]);
                let dmin = crate::quant::read_f16(&block[2..4]);
                let mnf = core::array::from_fn::<f32, 8, _>(|g| dmin * mni[g] as f32);
                wd.add((wt * nb + b) * 8 + r).write(dv);
                for g in 0..8 {
                    let grp = block_base + g;
                    let sv = sci[g] as i16;
                    si.add(grp * 16 + 2 * r).write(sv);
                    si.add(grp * 16 + 2 * r + 1).write(sv);
                    wm.add(grp * 8 + r).write(mnf[g]);
                    let qp = block.as_ptr().add(16 + g * 16);
                    let r0 = u64::from_le(std::ptr::read_unaligned(qp as *const u64));
                    let r1 = u64::from_le(std::ptr::read_unaligned(qp.add(8) as *const u64));
                    let l0 = (r0 as u32) & M;
                    let l1 = ((r0 >> 32) as u32) & M;
                    let l2 = (r1 as u32) & M;
                    let l3 = ((r1 >> 32) as u32) & M;
                    let h0 = ((r0 >> 4) as u32) & M;
                    let h1 = ((r0 >> 36) as u32) & M;
                    let h2 = ((r1 >> 4) as u32) & M;
                    let h3 = ((r1 >> 36) as u32) & M;
                    let chunks = [l0, l1, l2, l3, h0, h1, h2, h3];
                    let abase = a.add(grp * 256 + r * 4);
                    for c in 0..8 {
                        std::ptr::write_unaligned(abase.add(c * 32) as *mut u32, chunks[c].to_le());
                    }
                }
            }
        }
    }
}

fn build_w8(packed: &[u8], rows: usize, cols: usize, nthreads: usize, pool: Option<&Pool>) -> W8 {
    // 4-k-chunk layout: one 32-byte chunk holds all 8 rows x 4 k values,
    // so vpmaddubsw(weights, broadcast4k) yields 16 i16 =
    // [row0p0,row0p1,row1p0,...] and vpmaddwd(e, scale_i16) produces all 8
    // row sums in row order with no vphaddd.
    let nb = cols / 256;
    let nwt = rows / 8;
    let stride = nb * 144;
    let mut w = W8 {
        rows,
        cols,
        nb,
        nwt,
        a: AlignedVec::new(nwt * nb * 8 * 256),
        scale_i16: AlignedVec::new(nwt * nb * 8 * 16),
        wmin: AlignedVec::new(nwt * nb * 8 * 8),
        wd: AlignedVec::new(nwt * nb * 8),
    };
    let ap = (&mut *w.a).as_mut_ptr() as usize;
    let sp = (&mut *w.scale_i16).as_mut_ptr() as usize;
    let wmp = (&mut *w.wmin).as_mut_ptr() as usize;
    let wdp = (&mut *w.wd).as_mut_ptr() as usize;
    let pp = packed.as_ptr() as usize;
    let nt = nthreads.min(nwt.max(1));
    match pool {
        Some(p) => p.run(|tid| {
            if tid < nt {
                let (w0, w1) = split_range(nwt, nt, tid);
                unsafe { build_w8_range(ap, sp, wmp, wdp, pp, nb, stride, w0, w1); }
            }
        }),
        None => {
            if nt <= 1 {
                let (w0, w1) = split_range(nwt, 1, 0);
                unsafe { build_w8_range(ap, sp, wmp, wdp, pp, nb, stride, w0, w1); }
            } else {
                std::thread::scope(|scope| {
                    for tid in 0..nt {
                        let (w0, w1) = split_range(nwt, nt, tid);
                        scope.spawn(move || unsafe {
                            build_w8_range(ap, sp, wmp, wdp, pp, nb, stride, w0, w1);
                        });
                    }
                });
            }
        }
    }
    w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_w8_tiles_avx2(
    pk: *const u8,
    a: *mut u8,
    si: *mut i16,
    wm: *mut f32,
    wd: *mut f32,
    w0: usize,
    w1: usize,
    nb: usize,
    stride: usize,
) {
    let m0f = _mm_set1_epi8(0x0f);
    for wt in w0..w1 {
        for b in 0..nb {
            let block_base = (wt * nb + b) * 8;
            // Scales/mins/d per row for all 8 groups of this superblock.
            for r in 0..8 {
                let actual = wt * 8 + r;
                let block = std::slice::from_raw_parts(pk.add(actual * stride + b * 144), 144);
                let (sci, mni) = scale_min_ints(block);
                let dv = crate::quant::read_f16(&block[0..2]);
                let dmin = crate::quant::read_f16(&block[2..4]);
                let mnf = core::array::from_fn::<f32, 8, _>(|g| dmin * mni[g] as f32);
                wd.add((wt * nb + b) * 8 + r).write(dv);
                for g in 0..8 {
                    let grp = block_base + g;
                    let sv = sci[g] as i16;
                    si.add(grp * 16 + 2 * r).write(sv);
                    si.add(grp * 16 + 2 * r + 1).write(sv);
                    wm.add(grp * 8 + r).write(mnf[g]);
                }
            }
            // Unpack + transpose 8 rows x 8 chunks (u32) per group, 32B stores.
            for g in 0..8 {
                let mut rr = [_mm256_setzero_si256(); 8];
                let qbase = b * 144 + 16 + g * 16;
                for r in 0..8 {
                    let actual = wt * 8 + r;
                    let qp = pk.add(actual * stride + qbase);
                    let x = _mm_loadu_si128(qp as *const __m128i);
                    let lo = _mm_and_si128(x, m0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
                    rr[r] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                }
                let t0 = _mm256_unpacklo_epi32(rr[0], rr[1]);
                let t1 = _mm256_unpackhi_epi32(rr[0], rr[1]);
                let t2 = _mm256_unpacklo_epi32(rr[2], rr[3]);
                let t3 = _mm256_unpackhi_epi32(rr[2], rr[3]);
                let t4 = _mm256_unpacklo_epi32(rr[4], rr[5]);
                let t5 = _mm256_unpackhi_epi32(rr[4], rr[5]);
                let t6 = _mm256_unpacklo_epi32(rr[6], rr[7]);
                let t7 = _mm256_unpackhi_epi32(rr[6], rr[7]);
                let u0 = _mm256_unpacklo_epi64(t0, t2);
                let u1 = _mm256_unpackhi_epi64(t0, t2);
                let u2 = _mm256_unpacklo_epi64(t1, t3);
                let u3 = _mm256_unpackhi_epi64(t1, t3);
                let u4 = _mm256_unpacklo_epi64(t4, t6);
                let u5 = _mm256_unpackhi_epi64(t4, t6);
                let u6 = _mm256_unpacklo_epi64(t5, t7);
                let u7 = _mm256_unpackhi_epi64(t5, t7);
                let base = a.add((block_base + g) * 256);
                let outs = [
                    _mm256_permute2x128_si256::<0x20>(u0, u4),
                    _mm256_permute2x128_si256::<0x20>(u1, u5),
                    _mm256_permute2x128_si256::<0x20>(u2, u6),
                    _mm256_permute2x128_si256::<0x20>(u3, u7),
                    _mm256_permute2x128_si256::<0x31>(u0, u4),
                    _mm256_permute2x128_si256::<0x31>(u1, u5),
                    _mm256_permute2x128_si256::<0x31>(u2, u6),
                    _mm256_permute2x128_si256::<0x31>(u3, u7),
                ];
                for c in 0..8 {
                    _mm256_storeu_si256(base.add(c * 32) as *mut __m256i, outs[c]);
                }
            }
        }
    }
}

/// Row-pair mapping used by the W6 Q6_K tile's hadd/blend epilogue: internal
/// half/row `(h, wi)` holds actual tile row `MAP[h][wi]`.
#[inline]
fn w8_row_map(h: usize, wi: usize) -> usize {
    const MAP: [[usize; 4]; 2] = [[0, 1, 4, 5], [2, 3, 6, 7]];
    MAP[h][wi]
}

/// 8-row x 4-token repacked Q6_K weights (analogue of `W8` for Q4_K).
/// `a`: unsigned 6-bit values (0..63, i.e. dequantized value + 32) as u8,
/// laid out `[wt][b][g16][h][c][wi][8]` (h/wi map via `w8_row_map`).
/// `scale_i16`: per (wt,b,g16,h) the signed Q6 scale byte replicated for
/// the tile rows; `wcorr`: per (wt,b,g16) the 8-lane f32 coefficient
/// `32 * (d * sc)` in output-row order; `wd`: per (wt,b) the 8-lane block
/// scale `d` in output-row order.
struct W6 {
    rows: usize,
    cols: usize,
    nb: usize,
    nwt: usize,
    a: AlignedVec<u8>,
    scale_i16: AlignedVec<i16>,
    wcorr: AlignedVec<f32>,
    wd: AlignedVec<f32>,
}

fn build_w6(packed: &[u8], rows: usize, cols: usize, nthreads: usize, pool: Option<&Pool>) -> W6 {
    let nb = cols / 256;
    let nwt = rows / 8;
    let stride = nb * Q6_K_BLOCK_BYTES;
    let mut w = W6 {
        rows,
        cols,
        nb,
        nwt,
        a: AlignedVec::new(nwt * nb * 16 * 128),
        scale_i16: AlignedVec::new(nwt * nb * 16 * 2 * 16),
        wcorr: AlignedVec::new(nwt * nb * 16 * 8),
        wd: AlignedVec::new(nwt * nb * 8),
    };
    let ap = (&mut *w.a).as_mut_ptr() as usize;
    let sp = (&mut *w.scale_i16).as_mut_ptr() as usize;
    let wcp = (&mut *w.wcorr).as_mut_ptr() as usize;
    let wdp = (&mut *w.wd).as_mut_ptr() as usize;
    let pp = packed.as_ptr() as usize;
    let nt = nthreads.min(nwt.max(1));
    let work = |tid: usize| unsafe {
                let (w0, w1) = split_range(nwt, nt, tid);
                let a = ap as *mut u8;
                let si = sp as *mut i16;
                let wc = wcp as *mut f32;
                let wd = wdp as *mut f32;
                let pk = pp as *const u8;
                for wt in w0..w1 {
                    for b in 0..nb {
                        let block_idx = (wt * nb + b) * 16;
                        for h in 0..2 {
                            for wi in 0..4 {
                                let out_row = w8_row_map(h, wi);
                                let r = wt * 8 + out_row;
                                let block = pk.add(r * stride + b * Q6_K_BLOCK_BYTES);
                                let d = crate::quant::read_f16(std::slice::from_raw_parts(block.add(208), 2));
                                if h == 0 && wi == 0 {
                                    for orow in 0..8 {
                                        let rr = wt * 8 + orow;
                                        let bb = pk.add(rr * stride + b * Q6_K_BLOCK_BYTES);
                                        wd.add((wt * nb + b) * 8 + orow).write(crate::quant::read_f16(std::slice::from_raw_parts(bb.add(208), 2)));
                                    }
                                }
                                for g16 in 0..16 {
                                    let sci = (*block.add(192 + g16) as i8) as i16;
                                    let sbase = (block_idx + g16) * 2 * 16 + h * 16;
                                    for kp in 0..4 {
                                        si.add(sbase + wi * 4 + kp).write(sci);
                                    }
                                    let dsc = d * (sci as f32);
                                    wc.add((block_idx + g16) * 8 + out_row).write(32.0 * dsc);
                                    // Unpack this row's 16 unsigned 6-bit values.
                                    let half = g16 >> 3;
                                    let gg = g16 & 7;
                                    let sub = gg >> 1;
                                    let within = gg & 1;
                                    let ql_base = block.add(half * 64 + (sub & 1) * 32);
                                    let qh_base = block.add(128 + half * 32);
                                    let shift = (sub * 2) as u32;
                                    let abase = (block_idx + g16) * 128 + h * 32 + wi * 8;
                                    // SWAR unpack of 8 values at a time: byte p of
                                    // the u64 holds value p's unsigned 6-bit quant.
                                    for chunk in 0..2usize {
                                        let l0 = within * 16 + chunk * 8;
                                        let ql64 = u64::from_le(std::ptr::read_unaligned(ql_base.add(l0) as *const u64));
                                        let qh64 = u64::from_le(std::ptr::read_unaligned(qh_base.add(l0) as *const u64));
                                        let lo = if sub < 2 { ql64 & 0x0f0f0f0f0f0f0f0f } else { (ql64 >> 4) & 0x0f0f0f0f0f0f0f0f };
                                        let hi = ((qh64 >> shift) & 0x0303030303030303) << 4;
                                        std::ptr::write_unaligned(a.add(abase + chunk * 64) as *mut u64, (lo | hi).to_le());
                                    }
                                }
                            }
                        }
                    }
                }
    };
    match pool {
        Some(p) => p.run(|tid| {
            if tid < nt {
                work(tid);
            }
        }),
        None => {
            if nt <= 1 {
                work(0);
            } else {
                std::thread::scope(|scope| {
                    for tid in 0..nt {
                        scope.spawn(move || work(tid));
                    }
                });
            }
        }
    }
    w
}

/// 8-row repacked Q6_K weights for the bit-exact GEMM below.
/// `a`: unsigned 6-bit values (0..63) as u8, laid out
/// `[wt][b][h][m][r][4]` (m = 4-wide k-chunk within the 128-wide half,
/// r = row in the 8-row tile); `dsc`: per (wt,b,g16,r) f32 combined
/// scale `d * sc` precomputed with the same f32 multiply the generic
/// per-row kernel performs (`dsc[g] = d * (sc[g] as i8 as f32)`).
struct W6E {
    rows: usize,
    cols: usize,
    nb: usize,
    nwt: usize,
    a: AlignedVec<u8>,
    dsc: AlignedVec<f32>,
}

fn build_w6e(packed: &[u8], rows: usize, cols: usize, nthreads: usize, pool: Option<&Pool>) -> W6E {
    let nb = cols / 256;
    let nwt = rows / 8;
    let stride = nb * Q6_K_BLOCK_BYTES;
    let mut w = W6E {
        rows,
        cols,
        nb,
        nwt,
        a: AlignedVec::new(nwt * nb * 2 * 32 * 32),
        dsc: AlignedVec::new(nwt * nb * 16 * 8),
    };
    let ap = (&mut *w.a).as_mut_ptr() as usize;
    let dp = (&mut *w.dsc).as_mut_ptr() as usize;
    let pp = packed.as_ptr() as usize;
    let nt = nthreads.min(nwt.max(1));
    let work = |tid: usize| unsafe {
        let (w0, w1) = split_range(nwt, nt, tid);
        let a = ap as *mut u8;
        let dc = dp as *mut f32;
        let pk = pp as *const u8;
        let mut tmp = [0u8; 256];
        for wt in w0..w1 {
            for r in 0..8 {
                let row = wt * 8 + r;
                for b in 0..nb {
                    let block = pk.add(row * stride + b * Q6_K_BLOCK_BYTES);
                    let d = crate::quant::read_f16(std::slice::from_raw_parts(block.add(208), 2));
                    for g16 in 0..16 {
                        let sci = (*block.add(192 + g16) as i8) as f32;
                        dc.add(((wt * nb + b) * 16 + g16) * 8 + r).write(d * sci);
                    }
                    // Scalar Q6_K unpack (mirrors quant.rs scalar reference),
                    // keeping the raw unsigned 6-bit values.
                    for half in 0..2 {
                        let ql = block.add(half * 64);
                        let qh = block.add(128 + half * 32);
                        for l in 0..32 {
                            tmp[half * 128 + l] = (*ql.add(l) & 0x0f) | (((*qh.add(l)) & 3) << 4);
                            tmp[half * 128 + l + 32] = (*ql.add(l + 32) & 0x0f) | (((*qh.add(l) >> 2) & 3) << 4);
                            tmp[half * 128 + l + 64] = (*ql.add(l) >> 4) | (((*qh.add(l) >> 4) & 3) << 4);
                            tmp[half * 128 + l + 96] = (*ql.add(l + 32) >> 4) | (((*qh.add(l) >> 6) & 3) << 4);
                        }
                    }
                    let abase = (wt * nb + b) * 2048;
                    for k in 0..256 {
                        let h = k >> 7;
                        let m = (k & 127) >> 2;
                        let sub = k & 3;
                        *a.add(abase + (h * 32 + m) * 32 + r * 4 + sub) = tmp[k];
                    }
                }
            }
        }
    };
    match pool {
        Some(p) => p.run(|tid| {
            if tid < nt {
                work(tid);
            }
        }),
        None => {
            if nt <= 1 {
                work(0);
            } else {
                std::thread::scope(|scope| {
                    for tid in 0..nt {
                        scope.spawn(move || work(tid));
                    }
                });
            }
        }
    }
    w
}

#[derive(Default)]
struct ActB {
    t: usize,
    cols: usize,
    ng: usize,
    ntt: usize, // 4-token tiles
    /// [ttile][group][chunk c (0..8)][token (0..4)][4 B] = 128 B/group;
    /// each 4-byte chunk is one 4-k activation slice, broadcast by the kernel.
    b: Vec<i8>,
}

fn fill_actb_range(q32: &[i8], t: usize, cols: usize, ng: usize, tt0: usize, tt1: usize, b: *mut i8) {
    unsafe {
        for tt in tt0..tt1 {
            for g in 0..ng {
                let base = b.add((tt * ng + g) * 128);
                for tok in 0..4 {
                    let token = tt * 4 + tok;
                    if token < t {
                        let src = q32.as_ptr().add(token * cols + g * 32) as *const u32;
                        for c in 0..8 {
                            let v = std::ptr::read_unaligned(src.add(c));
                            std::ptr::write_unaligned(base.add(c * 16 + tok * 4) as *mut u32, v);
                        }
                    } else {
                        for c in 0..8 {
                            std::ptr::write_unaligned(base.add(c * 16 + tok * 4) as *mut u32, 0u32);
                        }
                    }
                }
            }
        }
    }
}

fn fill_actb(q32: &[i8], t: usize, cols: usize, ng: usize, ntt: usize, b: &mut [i8]) {
    debug_assert_eq!(b.len(), ntt * ng * 128);
    fill_actb_range(q32, t, cols, ng, 0, ntt, b.as_mut_ptr());
}

fn fill_actb6_range(q16: &[i8], t: usize, cols: usize, ng: usize, tt0: usize, tt1: usize, b: *mut i8) {
    unsafe {
        for tt in tt0..tt1 {
            for g in 0..ng {
                for c in 0..2 {
                    for tok in 0..4 {
                        let token = tt * 4 + tok;
                        let dst = (((tt * ng + g) * 2 + c) * 4 + tok) * 32;
                        if token < t {
                            let src = q16.as_ptr().add(token * cols + g * 16 + c * 8) as *const u64;
                            let v = std::ptr::read_unaligned(src);
                            for rep in 0..4 {
                                std::ptr::write_unaligned(b.add(dst + rep * 8) as *mut u64, v);
                            }
                        } else {
                            for j in 0..32 {
                                *b.add(dst + j) = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn fill_actb6_par(q16: &[i8], t: usize, cols: usize, ng: usize, ntt: usize, pool: &Pool, b: &mut [i8]) {
    debug_assert_eq!(b.len(), ntt * ng * 2 * 4 * 32);
    let nt = pool.threads().min(ntt.max(1));
    if nt <= 1 || ntt < 2 {
        fill_actb6_range(q16, t, cols, ng, 0, ntt, b.as_mut_ptr());
    } else {
        let baddr = b.as_mut_ptr() as usize;
        let qaddr = q16.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (a, e) = split_range(ntt, nt, idx);
            unsafe {
                let q = std::slice::from_raw_parts(qaddr as *const i8, q16.len());
                fill_actb6_range(q, t, cols, ng, a, e, baddr as *mut i8);
            }
        });
    }
}

fn fill_actb_par(q32: &[i8], t: usize, cols: usize, ng: usize, ntt: usize, pool: &Pool, b: &mut [i8]) {
    debug_assert_eq!(b.len(), ntt * ng * 128);
    let nt = pool.threads().min(ntt.max(1));
    if nt <= 1 || ntt < 2 {
        fill_actb_range(q32, t, cols, ng, 0, ntt, b.as_mut_ptr());
    } else {
        let baddr = b.as_mut_ptr() as usize;
        let qaddr = q32.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (a, e) = split_range(ntt, nt, idx);
            unsafe {
                let q = std::slice::from_raw_parts(qaddr as *const i8, q32.len());
                fill_actb_range(q, t, cols, ng, a, e, baddr as *mut i8);
            }
        });
    }
}

/// Fused quantize + ActB fill for the 8x8 Q4_K GEMM activation: one
/// pool region partitioned by 4-token tiles — each worker quantizes its
/// tokens, then fills their ActB tiles from its own quantized rows.
/// Per-token/per-tile math is the existing quantizer/`fill_actb_range`
/// code verbatim, so the buffers are byte-identical to the two-region
/// build (`quantize_groups_par` + `fill_actb_par`); small shapes keep
/// the two-region path. Removes one fork-join barrier (and the cold
/// q32 re-read between regions) per GEMM activation build.
fn quantize_fill_gemm8x8(x: &[f32], t: usize, cols: usize, ng32: usize, ntt: usize, q32: &mut Vec<i8>, s32: &mut Vec<f32>, sum32: &mut Vec<f32>, b: &mut [i8], pool: &Pool) {
    let nt = pool.threads().min(ntt.max(1));
    if nt <= 1 || ntt < 2 {
        quantize_groups_par(x, t, cols, 32, q32, s32, sum32, pool);
        fill_actb_par(q32, t, cols, ng32, ntt, pool, b);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    let qaddr = q32.as_mut_ptr() as usize;
    let saddr = s32.as_mut_ptr() as usize;
    let sumaddr = sum32.as_mut_ptr() as usize;
    let xaddr = x.as_ptr() as usize;
    let baddr = b.as_mut_ptr() as usize;
    let qlen = q32.len();
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, e) = split_range(ntt, nt, idx);
        let t0 = a * 4;
        let t1 = (e * 4).min(t);
        if t0 >= t1 {
            return;
        }
        unsafe {
            let xs = std::slice::from_raw_parts((xaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
            let qp = (qaddr as *mut i8).add(t0 * cols);
            let sp = (saddr as *mut f32).add(t0 * ng32);
            let sup = (sumaddr as *mut f32).add(t0 * ng32);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                avx2::quantize_groups_avx2(xs, t1 - t0, ng32, cols, 32, qp, sp, sup);
            } else {
                quantize_groups_slice(
                    xs,
                    t1 - t0,
                    cols,
                    32,
                    &mut *std::ptr::slice_from_raw_parts_mut(qp as *mut i8, (t1 - t0) * cols),
                    &mut *std::ptr::slice_from_raw_parts_mut(sp, (t1 - t0) * ng32),
                    &mut *std::ptr::slice_from_raw_parts_mut(sup, (t1 - t0) * ng32),
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            quantize_groups_slice(
                xs,
                t1 - t0,
                cols,
                32,
                &mut *std::ptr::slice_from_raw_parts_mut(qp as *mut i8, (t1 - t0) * cols),
                &mut *std::ptr::slice_from_raw_parts_mut(sp, (t1 - t0) * ng32),
                &mut *std::ptr::slice_from_raw_parts_mut(sup, (t1 - t0) * ng32),
            );
            let q = std::slice::from_raw_parts(qaddr as *const i8, qlen);
            fill_actb_range(q, t, cols, ng32, a, e, baddr as *mut i8);
        }
    });
}

/// Fused quantize + ActB6 fill for the 8x4 Q6_K GEMM activation; see
/// [`quantize_fill_gemm8x8`] (same one-region tile partitioning).
fn quantize_fill_gemm6(x: &[f32], t: usize, cols: usize, ng16: usize, ntt: usize, q16: &mut Vec<i8>, s16: &mut Vec<f32>, sum16: &mut Vec<f32>, b: &mut [i8], pool: &Pool) {
    let nt = pool.threads().min(ntt.max(1));
    if nt <= 1 || ntt < 2 {
        quantize_groups_par(x, t, cols, 16, q16, s16, sum16, pool);
        fill_actb6_par(q16, t, cols, ng16, ntt, pool, b);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    let qaddr = q16.as_mut_ptr() as usize;
    let saddr = s16.as_mut_ptr() as usize;
    let sumaddr = sum16.as_mut_ptr() as usize;
    let xaddr = x.as_ptr() as usize;
    let baddr = b.as_mut_ptr() as usize;
    let qlen = q16.len();
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, e) = split_range(ntt, nt, idx);
        let t0 = a * 4;
        let t1 = (e * 4).min(t);
        if t0 >= t1 {
            return;
        }
        unsafe {
            let xs = std::slice::from_raw_parts((xaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
            let qp = (qaddr as *mut i8).add(t0 * cols);
            let sp = (saddr as *mut f32).add(t0 * ng16);
            let sup = (sumaddr as *mut f32).add(t0 * ng16);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                avx2::quantize_groups_avx2(xs, t1 - t0, ng16, cols, 16, qp, sp, sup);
            } else {
                quantize_groups_slice(
                    xs,
                    t1 - t0,
                    cols,
                    16,
                    &mut *std::ptr::slice_from_raw_parts_mut(qp as *mut i8, (t1 - t0) * cols),
                    &mut *std::ptr::slice_from_raw_parts_mut(sp, (t1 - t0) * ng16),
                    &mut *std::ptr::slice_from_raw_parts_mut(sup, (t1 - t0) * ng16),
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            quantize_groups_slice(
                xs,
                t1 - t0,
                cols,
                16,
                &mut *std::ptr::slice_from_raw_parts_mut(qp as *mut i8, (t1 - t0) * cols),
                &mut *std::ptr::slice_from_raw_parts_mut(sp, (t1 - t0) * ng16),
                &mut *std::ptr::slice_from_raw_parts_mut(sup, (t1 - t0) * ng16),
            );
            let q = std::slice::from_raw_parts(qaddr as *const i8, qlen);
            fill_actb6_range(q, t, cols, ng16, a, e, baddr as *mut i8);
        }
    });
}

/// Parallel per-group quantization into pre-sized flat buffers.
fn quantize_groups_par(x: &[f32], t: usize, cols: usize, group: usize, q: &mut Vec<i8>, s: &mut Vec<f32>, sum: &mut Vec<f32>, pool: &Pool) {
    let ng = cols / group;
    debug_assert_eq!(q.len(), t * cols);
    debug_assert_eq!(s.len(), t * ng);
    debug_assert_eq!(sum.len(), t * ng);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && t >= 8 && pool.threads() > 1 {
        let nt = pool.threads().min(t);
        let qaddr = q.as_mut_ptr() as usize;
        let saddr = s.as_mut_ptr() as usize;
        let sumaddr = sum.as_mut_ptr() as usize;
        let xaddr = x.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (t0, t1) = split_range(t, nt, idx);
            unsafe {
                let xs = std::slice::from_raw_parts((xaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
                avx2::quantize_groups_avx2(
                    xs,
                    t1 - t0,
                    ng,
                    cols,
                    group,
                    (qaddr as *mut i8).add(t0 * cols),
                    (saddr as *mut f32).add(t0 * ng),
                    (sumaddr as *mut f32).add(t0 * ng),
                );
            }
        });
        return;
    }
    quantize_groups(x, t, cols, group, q, s, sum);
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_8x4(
    w: &W8,
    act: &ActB,
    xq: &XQuant,
    y: *mut f32,
    wt: usize,
    token0: usize,
) {
    // token0 is 4-aligned w.r.t. the ActB token tile.
    // One 8-lane accumulator per token: lanes are rows 0..8 in order.
    let rows = w.rows;
    let nb = w.nb;
    let ng = act.ng;
    let tt = token0 / 4;
    let mut acc = [_mm256_setzero_ps(); 4];
    let a_wt = w.a.as_ptr().add(wt * nb * 8 * 256);
    let si_wt = w.scale_i16.as_ptr().add(wt * nb * 8 * 16);
    let wm_wt = w.wmin.as_ptr().add(wt * nb * 8 * 8);
    let wd_wt = w.wd.as_ptr().add(wt * nb * 8);
    let b_base_all = act.b.as_ptr();

    for b in 0..nb {
        // Per-row superblock scale d for all 8 tile rows in output order.
        let wsv = _mm256_loadu_ps(wd_wt.add(b * 8));
        for g in 0..8 {
            let grp = b * 8 + g;
            let a_grp = a_wt.add(grp * 256);
            let b_grp = b_base_all.add((tt * ng + grp) * 128);
            // e[i] holds 16 i16 = [row0p0,row0p1,row1p0,...,row7p0,row7p1].
            let mut e = [_mm256_setzero_si256(); 4];
            for c in 0..8 {
                let aw = _mm256_loadu_si256(a_grp.add(c * 32) as *const __m256i);
                let bp = b_grp.add(c * 16);
                for i in 0..4 {
                    let bv = _mm256_set1_epi32(std::ptr::read_unaligned(bp.add(i * 4) as *const i32));
                    let p = _mm256_maddubs_epi16(aw, bv);
                    if c == 0 {
                        e[i] = p;
                    } else {
                        e[i] = _mm256_add_epi16(e[i], p);
                    }
                }
            }
            let si = _mm256_loadu_si256(si_wt.add(grp * 16) as *const __m256i);
            let wmv = _mm256_loadu_ps(wm_wt.add(grp * 8));
            for i in 0..4 {
                let s = _mm256_madd_epi16(e[i], si);
                let xs = *xq.s32.get_unchecked((token0 + i) * ng + grp);
                let xsum = *xq.sum32.get_unchecked((token0 + i) * ng + grp);
                acc[i] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(s),
                    _mm256_mul_ps(wsv, _mm256_set1_ps(xs)),
                    acc[i],
                );
                acc[i] = _mm256_fnmadd_ps(wmv, _mm256_set1_ps(xsum), acc[i]);
            }
        }
    }
    for i in 0..4 {
        _mm256_storeu_ps(y.add((token0 + i) * rows + wt * 8), acc[i]);
    }
}



#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_8x4_to_scratch(
    w: &W8,
    act: &ActB,
    xq: &XQuant,
    out: *mut f32,
    wt: usize,
    token0: usize,
) {
    // token0 is 4-aligned w.r.t. the ActB token tile.
    // One 8-lane accumulator per token: lanes are rows 0..8 in order.
    let nb = w.nb;
    let ng = act.ng;
    let tt = token0 / 4;
    let mut acc = [_mm256_setzero_ps(); 4];
    let a_wt = w.a.as_ptr().add(wt * nb * 8 * 256);
    let si_wt = w.scale_i16.as_ptr().add(wt * nb * 8 * 16);
    let wm_wt = w.wmin.as_ptr().add(wt * nb * 8 * 8);
    let wd_wt = w.wd.as_ptr().add(wt * nb * 8);
    let b_base_all = act.b.as_ptr();

    for b in 0..nb {
        // Per-row superblock scale d for all 8 tile rows in output order.
        let wsv = _mm256_loadu_ps(wd_wt.add(b * 8));
        for g in 0..8 {
            let grp = b * 8 + g;
            let a_grp = a_wt.add(grp * 256);
            let b_grp = b_base_all.add((tt * ng + grp) * 128);
            // e[i] holds 16 i16 = [row0p0,row0p1,row1p0,...,row7p0,row7p1].
            let mut e = [_mm256_setzero_si256(); 4];
            for c in 0..8 {
                let aw = _mm256_loadu_si256(a_grp.add(c * 32) as *const __m256i);
                let bp = b_grp.add(c * 16);
                for i in 0..4 {
                    let bv = _mm256_set1_epi32(std::ptr::read_unaligned(bp.add(i * 4) as *const i32));
                    let p = _mm256_maddubs_epi16(aw, bv);
                    if c == 0 {
                        e[i] = p;
                    } else {
                        e[i] = _mm256_add_epi16(e[i], p);
                    }
                }
            }
            let si = _mm256_loadu_si256(si_wt.add(grp * 16) as *const __m256i);
            let wmv = _mm256_loadu_ps(wm_wt.add(grp * 8));
            for i in 0..4 {
                let s = _mm256_madd_epi16(e[i], si);
                let xs = *xq.s32.get_unchecked((token0 + i) * ng + grp);
                let xsum = *xq.sum32.get_unchecked((token0 + i) * ng + grp);
                acc[i] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(s),
                    _mm256_mul_ps(wsv, _mm256_set1_ps(xs)),
                    acc[i],
                );
                acc[i] = _mm256_fnmadd_ps(wmv, _mm256_set1_ps(xsum), acc[i]);
            }
        }
    }
    for i in 0..4 {
        _mm256_storeu_ps(out.add(i * 8), acc[i]);
    }
}


/// 8-row x 4-token Q6_K tile on the `W6` repack. Integer math mirrors
/// `tile_8x4`: per 16-group, `e` epi16 accumulates the two 8-wide chunks
/// (pair sums |u*q| <= 2*63*127, two chunks <= 32004 < i16::MAX, so no
/// saturation/wrap), then `madd_epi16` by the signed scale byte and the
/// hadd/blend epilogue pack the 8 rows. The `-32` weight offset is applied
/// in f32 as `fnmadd(wcorr, xsum)` with `wcorr = 32*d*sc` per row.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_8x4_q6(w: &W6, act: &ActB, xq: &XQuant, y: *mut f32, wt: usize, token0: usize) {
    let rows = w.rows;
    let nb = w.nb;
    let ng = act.ng;
    let tt = token0 / 4;
    let mut acc = [_mm256_setzero_ps(); 4];
    let a_wt = w.a.as_ptr().add(wt * nb * 16 * 128);
    let si_wt = w.scale_i16.as_ptr().add(wt * nb * 16 * 2 * 16);
    let wc_wt = w.wcorr.as_ptr().add(wt * nb * 16 * 8);
    let wd_wt = w.wd.as_ptr().add(wt * nb * 8);
    let b_base_all = act.b.as_ptr();
    for b in 0..nb {
        let wsv = _mm256_loadu_ps(wd_wt.add(b * 8));
        for g in 0..16 {
            let grp = b * 16 + g;
            let a_grp = a_wt.add(grp * 128);
            let mut e = [_mm256_setzero_si256(); 8];
            for c in 0..2 {
                let alo = _mm256_loadu_si256(a_grp.add(c * 64) as *const __m256i);
                let ahi = _mm256_loadu_si256(a_grp.add(c * 64 + 32) as *const __m256i);
                for i in 0..4 {
                    let bv = _mm256_loadu_si256(b_base_all.add(((tt * ng + grp) * 256) + i * 32 + c * 128) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(alo, bv);
                    let p1 = _mm256_maddubs_epi16(ahi, bv);
                    if c == 0 {
                        e[i * 2] = p0;
                        e[i * 2 + 1] = p1;
                    } else {
                        e[i * 2] = _mm256_add_epi16(e[i * 2], p0);
                        e[i * 2 + 1] = _mm256_add_epi16(e[i * 2 + 1], p1);
                    }
                }
            }
            let si0 = _mm256_loadu_si256(si_wt.add((grp * 2) * 16) as *const __m256i);
            let si1 = _mm256_loadu_si256(si_wt.add((grp * 2 + 1) * 16) as *const __m256i);
            let wcv = _mm256_loadu_ps(wc_wt.add(grp * 8));
            for i in 0..4 {
                let m0 = _mm256_madd_epi16(e[i * 2], si0);
                let m1 = _mm256_madd_epi16(e[i * 2 + 1], si1);
                let h0 = _mm256_hadd_epi32(m0, m0);
                let h1 = _mm256_hadd_epi32(m1, m1);
                let s = _mm256_blend_epi32::<0xCC>(h0, h1);
                let xs = *xq.s16.get_unchecked((token0 + i) * ng + grp);
                let xsum = *xq.sum16.get_unchecked((token0 + i) * ng + grp);
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(wsv, _mm256_set1_ps(xs)), acc[i]);
                acc[i] = _mm256_fnmadd_ps(wcv, _mm256_set1_ps(xsum), acc[i]);
            }
        }
    }
    for i in 0..4 {
        _mm256_storeu_ps(y.add((token0 + i) * rows + wt * 8), acc[i]);
    }
}

/// Batched Q6_K GEMM dispatch on the W6 repack. Requires t % 4 == 0,
/// rows % 8 == 0, cols % 256 == 0 (gate in caller). The caller passes
/// exactly `t` tokens with `xq` built by `XQuant::new_gemm6`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_q6k_gemm8x4(pool: &Pool, w: &W6, act: &ActB, xq: &XQuant, _t: usize, y: &mut [f32]) {
    let nt = pool.threads().min(w.nwt.max(1));
    let yaddr = y.as_mut_ptr() as usize;
    let waddr = w as *const W6 as usize;
    let actaddr = act as *const ActB as usize;
    let xaddr = xq as *const XQuant as usize;
    pool.run(|idx| {
        if idx >= nt { return; }
        let (w0, w1) = split_range(w.nwt, nt, idx);
        let w = &*(waddr as *const W6);
        let act = &*(actaddr as *const ActB);
        let xq = &*(xaddr as *const XQuant);
        let yp = yaddr as *mut f32;
        let mut pstart = w0;
        while pstart < w1 {
            let pend = (pstart + gemm_panel_tiles(w.nb)).min(w1);
            for tt in 0..act.ntt {
                for wt in pstart..pend {
                    tile_8x4_q6(w, act, xq, yp, wt, tt * 4);
                }
            }
            pstart = pend;
        }
    });
}

/// One (8-row tile, one token) tile of the bit-exact Q6_K GEMM.
/// For each output (row r, token tok) this replicates the generic
/// multi-token per-row kernel (`dot_q6k_row_q8_8t`) arithmetic exactly:
/// integer partials are the same dot-over-4k values (exact in i32),
/// combined scales are the same f32 products `dsc * xs`, accumulators
/// follow the same lane assignment (lane l = 4k-chunk l within each
/// 32-wide sub-chunk, added in (block, half, sub-chunk) order), the
/// -32 min term accumulates in the same group order, and the final
/// reduction uses the same tree as `hsum256`. Only the vectorization
/// axis differs (lanes = weight rows via broadcast activations, with
/// pre-unpacked weight bytes), so outputs are bit-identical.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_8x1_q6e(w: &W6E, xq: &XQuant, y: *mut f32, wt: usize, tok: usize) {
    let rows = w.rows;
    let nb = w.nb;
    let cols = w.cols;
    let ng16 = cols / 16;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut minacc = _mm256_setzero_ps();
    let ones16 = _mm256_set1_epi16(1);
    let c32 = _mm256_set1_ps(32.0);
    let a_wt = w.a.as_ptr().add(wt * nb * 2048);
    let dsc_wt = w.dsc.as_ptr().add(wt * nb * 128);
    let q_tok = xq.q16.as_ptr().add(tok * cols);
    let s_tok = xq.s16.as_ptr().add(tok * ng16);
    let sum_tok = xq.sum16.as_ptr().add(tok * ng16);
    for b in 0..nb {
        for h in 0..2 {
            for c in 0..4 {
                let g0 = b * 16 + h * 8 + c * 2;
                for l in 0..8 {
                    let m = c * 8 + l;
                    let gv = g0 + (l >> 2);
                    let wv = _mm256_loadu_si256(a_wt.add((b * 2 + h) * 1024 + m * 32) as *const __m256i);
                    let kpos = b * 256 + h * 128 + m * 4;
                    let act4 = std::ptr::read_unaligned(q_tok.add(kpos) as *const u32);
                    let av = _mm256_set1_epi32(act4 as i32);
                    let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wv, av), ones16));
                    let sv = _mm256_mul_ps(_mm256_loadu_ps(dsc_wt.add(gv * 8)), _mm256_set1_ps(*s_tok.add(gv)));
                    acc[l] = _mm256_fmadd_ps(p, sv, acc[l]);
                }
                for gg in 0..2 {
                    let gv = g0 + gg;
                    let wc = _mm256_mul_ps(_mm256_loadu_ps(dsc_wt.add(gv * 8)), c32);
                    minacc = _mm256_fnmadd_ps(wc, _mm256_set1_ps(*sum_tok.add(gv)), minacc);
                }
            }
        }
    }
    let mut tmp = [0f32; 64];
    for l in 0..8 {
        _mm256_storeu_ps(tmp.as_mut_ptr().add(l * 8), acc[l]);
    }
    let mut mn = [0f32; 8];
    _mm256_storeu_ps(mn.as_mut_ptr(), minacc);
    for r in 0..8 {
        // Same tree as avx2::hsum256: ((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7)).
        let t01 = tmp[r] + tmp[32 + r];
        let t11 = tmp[8 + r] + tmp[40 + r];
        let t21 = tmp[16 + r] + tmp[48 + r];
        let t31 = tmp[24 + r] + tmp[56 + r];
        let total = (t01 + t11) + (t21 + t31);
        *y.add(tok * rows + wt * 8 + r) = total + mn[r];
    }
}

/// Half of `tile_8x2_q6e`: the four 4-wide k-chunks (`l = OFF*4..OFF*4+4`)
/// belonging to one 16-wide group per (block, half, sub-chunk), for two
/// tokens at once. `OFF = 0` also accumulates the -32 min term for *both*
/// groups of each sub-chunk in the original (block, half, sub-chunk, gg)
/// order (reusing the just-loaded scale vector for gg=0), so the min
/// accumulator sequence is exactly `tile_8x1_q6e`'s. Each `acc[tok*4+lsub]`
/// sees its fmadds in (block, half, sub-chunk) order, as in `tile_8x1_q6e`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6e_8x2_half<const OFF: usize, const DO_MIN: bool>(
    w: &W6E,
    wt: usize,
    q_tok: &[*const i8; 2],
    s_tok: &[*const f32; 2],
    sum_tok: &[*const f32; 2],
    ones16: __m256i,
    c32: __m256,
) -> ([__m256; 8], [__m256; 2]) {
    let nb = w.nb;
    let a_wt = w.a.as_ptr().add(wt * nb * 2048);
    let dsc_wt = w.dsc.as_ptr().add(wt * nb * 128);
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut minacc = [_mm256_setzero_ps(); 2];
    for b in 0..nb {
        for h in 0..2 {
            for c in 0..4 {
                let g0 = b * 16 + h * 8 + c * 2;
                let gv = g0 + OFF;
                let dscv = _mm256_loadu_ps(dsc_wt.add(gv * 8));
                let sv0 = _mm256_mul_ps(dscv, _mm256_set1_ps(*s_tok[0].add(gv)));
                let sv1 = _mm256_mul_ps(dscv, _mm256_set1_ps(*s_tok[1].add(gv)));
                for lsub in 0..4usize {
                    let m = c * 8 + OFF * 4 + lsub;
                    let wv = _mm256_loadu_si256(a_wt.add((b * 2 + h) * 1024 + m * 32) as *const __m256i);
                    let kpos = b * 256 + h * 128 + m * 4;
                    let act0 = std::ptr::read_unaligned(q_tok[0].add(kpos) as *const u32);
                    let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_set1_epi32(act0 as i32)), ones16));
                    acc[lsub] = _mm256_fmadd_ps(p0, sv0, acc[lsub]);
                    let act1 = std::ptr::read_unaligned(q_tok[1].add(kpos) as *const u32);
                    let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wv, _mm256_set1_epi32(act1 as i32)), ones16));
                    acc[4 + lsub] = _mm256_fmadd_ps(p1, sv1, acc[4 + lsub]);
                }
                if DO_MIN {
                    let wc0 = _mm256_mul_ps(dscv, c32);
                    minacc[0] = _mm256_fnmadd_ps(wc0, _mm256_set1_ps(*sum_tok[0].add(g0)), minacc[0]);
                    minacc[1] = _mm256_fnmadd_ps(wc0, _mm256_set1_ps(*sum_tok[1].add(g0)), minacc[1]);
                    let wc1 = _mm256_mul_ps(_mm256_loadu_ps(dsc_wt.add((g0 + 1) * 8)), c32);
                    minacc[0] = _mm256_fnmadd_ps(wc1, _mm256_set1_ps(*sum_tok[0].add(g0 + 1)), minacc[0]);
                    minacc[1] = _mm256_fnmadd_ps(wc1, _mm256_set1_ps(*sum_tok[1].add(g0 + 1)), minacc[1]);
                }
            }
        }
    }
    (acc, minacc)
}

/// Two-token counterpart of `tile_8x1_q6e`: computes the same 8-row tile for
/// tokens `tok` and `tok + 1`, loading each repacked weight vector (and each
/// per-group scale vector) once for both tokens. Per-output arithmetic is
/// unchanged: the same i32 partials feed the same scale products `dsc * xs`
/// into the same accumulator lanes in the same (block, half, sub-chunk)
/// order, the min term accumulates in the same group order, and the final
/// reduction uses the same tree as `hsum256`. Only the loop nesting differs
/// (four accumulator lanes per token live at a time, in two passes), so all
/// fmadd sequences, and therefore every output bit, match `tile_8x1_q6e`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_8x2_q6e(w: &W6E, xq: &XQuant, y: *mut f32, wt: usize, tok: usize) {
    let rows = w.rows;
    let cols = w.cols;
    let ng16 = cols / 16;
    let ones16 = _mm256_set1_epi16(1);
    let c32 = _mm256_set1_ps(32.0);
    let q_tok = [xq.q16.as_ptr().add(tok * cols), xq.q16.as_ptr().add((tok + 1) * cols)];
    let s_tok = [xq.s16.as_ptr().add(tok * ng16), xq.s16.as_ptr().add((tok + 1) * ng16)];
    let sum_tok = [xq.sum16.as_ptr().add(tok * ng16), xq.sum16.as_ptr().add((tok + 1) * ng16)];
    let mut tmp = [[0f32; 64]; 2];
    let mut mn = [[0f32; 8]; 2];
    let (acc0, minacc) = q6e_8x2_half::<0, true>(w, wt, &q_tok, &s_tok, &sum_tok, ones16, c32);
    _mm256_storeu_ps(mn[0].as_mut_ptr(), minacc[0]);
    _mm256_storeu_ps(mn[1].as_mut_ptr(), minacc[1]);
    for lsub in 0..4 {
        _mm256_storeu_ps(tmp[0].as_mut_ptr().add(lsub * 8), acc0[lsub]);
        _mm256_storeu_ps(tmp[1].as_mut_ptr().add(lsub * 8), acc0[4 + lsub]);
    }
    let (acc1, _) = q6e_8x2_half::<1, false>(w, wt, &q_tok, &s_tok, &sum_tok, ones16, c32);
    for lsub in 0..4 {
        _mm256_storeu_ps(tmp[0].as_mut_ptr().add((4 + lsub) * 8), acc1[lsub]);
        _mm256_storeu_ps(tmp[1].as_mut_ptr().add((4 + lsub) * 8), acc1[4 + lsub]);
    }
    for ti in 0..2 {
        let tref = &tmp[ti];
        for r in 0..8 {
            // Same tree as avx2::hsum256: ((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7)).
            let t01 = tref[r] + tref[32 + r];
            let t11 = tref[8 + r] + tref[40 + r];
            let t21 = tref[16 + r] + tref[48 + r];
            let t31 = tref[24 + r] + tref[56 + r];
            let total = (t01 + t11) + (t21 + t31);
            *y.add((tok + ti) * rows + wt * 8 + r) = total + mn[ti][r];
        }
    }
}

/// Batched bit-exact repacked Q6_K GEMM (see `tile_8x1_q6e`). Processes
/// exactly `t` tokens (t % 4 == 0) with `xq` built by
/// `XQuant::new_no_actb_par(.., need16=true)` on the same token slice.
/// Outputs are bit-identical to the generic multi-token int8 rows path.
/// `BRR_Q6E_1TOK=1` selects the one-token tile (measurement control).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_q6k_exact(pool: &Pool, w: &W6E, xq: &XQuant, t: usize, y: &mut [f32]) {
    debug_assert_eq!(t % 4, 0);
    let nt = pool.threads().min(w.nwt.max(1));
    let yaddr = y.as_mut_ptr() as usize;
    let waddr = w as *const W6E as usize;
    let xaddr = xq as *const XQuant as usize;
    let one_tok = env_on("BRR_Q6E_1TOK");
    pool.run(|idx| {
        if idx >= nt { return; }
        let (w0, w1) = split_range(w.nwt, nt, idx);
        let w = &*(waddr as *const W6E);
        let xq = &*(xaddr as *const XQuant);
        let yp = yaddr as *mut f32;
        let mut pstart = w0;
        while pstart < w1 {
            let pend = (pstart + gemm_panel_tiles(w.nb)).min(w1);
            for tt in 0..(t / 4) {
                for wt in pstart..pend {
                    if one_tok {
                        for tok in 0..4 {
                            tile_8x1_q6e(w, xq, yp, wt, tt * 4 + tok);
                        }
                    } else {
                        tile_8x2_q6e(w, xq, yp, wt, tt * 4);
                        tile_8x2_q6e(w, xq, yp, wt, tt * 4 + 2);
                    }
                }
            }
            pstart = pend;
        }
    });
}

/// Fused gate+up GEMM epilogue: computes matching 8-row panels of `wg` and
/// `wu` (same shape) and writes `silu(gate) * up` for their elements directly
/// to `y` (`[t, rows]`), using the exact AVX2 expression of
/// `silu_mul_avx2` on the same 8-lane groups as the unfused flat pass.
/// Bit-identical to two GEMMs followed by `silu_mul`, while skipping the
/// up output buffer and the extra f32 pass over both outputs.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_q4k_gemm8x8_silu_pair(pool: &Pool, wg: &W8, wu: &W8, act: &ActB, xq: &XQuant, yaddr: usize) {
    debug_assert_eq!(wg.rows, wu.rows);
    debug_assert_eq!(wg.nwt, wu.nwt);
    debug_assert_eq!(wg.nb, wu.nb);
    let rows = wg.rows;
    let nwt = wg.nwt;
    let npanels = nwt.div_ceil(8).max(1);
    let nt = pool.threads().min(npanels);
    let wgaddr = wg as *const W8 as usize;
    let wuaddr = wu as *const W8 as usize;
    let actaddr = act as *const ActB as usize;
    let xaddr = xq as *const XQuant as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (p0, p1) = split_range(npanels, nt, idx);
        let wg = &*(wgaddr as *const W8);
        let wu = &*(wuaddr as *const W8);
        let act = &*(actaddr as *const ActB);
        let xq = &*(xaddr as *const XQuant);
        let yp = yaddr as *mut f32;
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        for p in p0..p1 {
            let wt0 = p * 8;
            let wt1 = (wt0 + 8).min(nwt);
            for tt in 0..act.ntt {
                for wt in wt0..wt1 {
                    // Write the gate tile to y (its final location, hot in L1),
                    // then compute the up tile into registers (no live gate
                    // accumulators across the up GEMM, avoiding register
                    // spills), and overwrite y in place with silu(gate)*up.
                    tile_8x4(wg, act, xq, yp, wt, tt * 4);
                    let mut up_tile = [0f32; 32];
                    tile_8x4_to_scratch(wu, act, xq, up_tile.as_mut_ptr(), wt, tt * 4);
                    for i in 0..4 {
                        let gp = yp.add((tt * 4 + i) * rows + wt * 8);
                        let gx = _mm256_loadu_ps(gp);
                        let ux = _mm256_loadu_ps(up_tile.as_ptr().add(i * 8));
                        let ex = avx2::exp_ps_avx2(_mm256_sub_ps(zero, gx));
                        let denom = _mm256_add_ps(one, ex);
                        let res = _mm256_div_ps(_mm256_mul_ps(gx, ux), denom);
                        _mm256_storeu_ps(gp, res);
                    }
                }
            }
        }
    });
}

/// Row-tile panel size for the Q4_K 8x8 GEMM: aim for a ~128 KiB weight
/// panel (8 tiles at cols=2048, the common case) so the panel stays
/// L2-resident across token tiles, shrinking to 2 tiles on wide matrices
/// (cols=6144/7680) whose 8-tile panel (384-480 KiB) exceeds the 256 KiB
/// per-core L2. Only loop grouping changes; per-tile arithmetic is
/// identical for every panel size.
fn gemm_panel_tiles(nb: usize) -> usize {
    (131072 / (nb.max(1) * 2048)).clamp(1, 8)
}

/// Batched GEMM dispatch (NT=4 instantiation measured fastest).
/// Requires t % 4 == 0, rows % 8 == 0, cols % 256 == 0 (gate in caller).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_q4k_gemm8x8(pool: &Pool, w: &W8, act: &ActB, xq: &XQuant, t: usize, y: &mut [f32]) {
    let nt = pool.threads().min(w.nwt.max(1));
    let yaddr = y.as_mut_ptr() as usize;
    let waddr = w as *const W8 as usize;
    let actaddr = act as *const ActB as usize;
    let xaddr = xq as *const XQuant as usize;
    pool.run(|idx| {
        if idx >= nt { return; }
        let (w0, w1) = split_range(w.nwt, nt, idx);
        let w = &*(waddr as *const W8);
        let act = &*(actaddr as *const ActB);
        let xq = &*(xaddr as *const XQuant);
        let yp = yaddr as *mut f32;
        // Row-tile panels (see `gemm_panel_tiles`): the weights panel
        // stays in L2 across token tiles.
        let pstep = gemm_panel_tiles(w.nb);
        let mut pstart = w0;
        while pstart < w1 {
            let pend = (pstart + pstep).min(w1);
            for tt in 0..act.ntt {
                for wt in pstart..pend {
                    tile_8x4(w, act, xq, yp, wt, tt * 4);
                }
            }
            pstart = pend;
        }
    });
}

/// Fused multi-matrix 8x8 Q4_K GEMM sharing one activation quantization and a
/// single pool region. Outputs are bit-identical to calling
/// `matmul_q4k_gemm8x8` per matrix. Requires `t % 4 == 0` and matching cols.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_q4k_gemm8x8_multi(pool: &Pool, ws: &[&W8], yaddrs: &[usize], xq: &XQuant, _t: usize) {
    let act = &xq.actb;
    let mut panels: Vec<(usize, usize, usize)> = Vec::new();
    for (mi, w) in ws.iter().enumerate() {
        let pstep = gemm_panel_tiles(w.nb);
        let mut ps = 0usize;
        while ps < w.nwt {
            let pe = (ps + pstep).min(w.nwt);
            panels.push((mi, ps, pe));
            ps = pe;
        }
    }
    let npanels = panels.len();
    if npanels == 0 {
        return;
    }
    let nt = pool.threads().min(npanels);
    let wptrs: Vec<*const W8> = ws.iter().map(|w| *w as *const W8).collect();
    let paddr = panels.as_ptr() as usize;
    let waddr = wptrs.as_ptr() as usize;
    let yaddr = yaddrs.as_ptr() as usize;
    let mut wpanels: Vec<Vec<usize>> = vec![Vec::new(); nt];
    let mut loads = vec![0usize; nt];
    for (pi, &(_, ps, pe)) in panels.iter().enumerate() {
        let len = pe - ps;
        let mut best = 0usize;
        for w in 1..nt {
            if loads[w] < loads[best] {
                best = w;
            }
        }
        loads[best] += len;
        wpanels[best].push(pi);
    }
    let wplen: Vec<usize> = wpanels.iter().map(|v| v.len()).collect();
    let wpanels: Vec<usize> = wpanels.into_iter().flatten().collect();
    let wpoff: Vec<usize> = wplen.iter().scan(0usize, |acc, &l| { let s = *acc; *acc += l; Some(s) }).collect();
    let wpanels_addr = wpanels.as_ptr() as usize;
    let wpoff_addr = wpoff.as_ptr() as usize;
    let wplen_addr = wplen.as_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let pbase = paddr as *const (usize, usize, usize);
        let wp = waddr as *const *const W8;
        let yp = yaddr as *const usize;
        let off = *((wpoff_addr as *const usize).add(idx));
        let len = *((wplen_addr as *const usize).add(idx));
        let wps = wpanels_addr as *const usize;
        for k in 0..len {
            let pi = *wps.add(off + k);
            let (mi, ps, pe) = *pbase.add(pi);
            let w = &**wp.add(mi);
            let y = *yp.add(mi) as *mut f32;
            for tt in 0..act.ntt {
                for wt in ps..pe {
                    tile_8x4(w, act, xq, y, wt, tt * 4);
                }
            }
        }
    });
}

impl XQuant {
    pub fn new(x: &[f32], t: usize, cols: usize, need32: bool, need16: bool) -> Self {
        Self::new_inner(x, t, cols, need32, need16, true, None)
    }

    /// Generic multi-token int8 kernels read the group-major buffers
    /// (`q32_gm`/`q16_gm`, scales) and never touch `actb` (only the 8x8
    /// GEMM does); skip building the ActB tile for that path.
    pub fn new_no_actb(x: &[f32], t: usize, cols: usize, need32: bool, need16: bool) -> Self {
        Self::new_inner(x, t, cols, need32, need16, false, None)
    }

    /// Like `new_no_actb`, but parallelizes group quantization and the
    /// group-major/scale transposes over `pool` for t >= 8.
    fn new_no_actb_par(x: &[f32], t: usize, cols: usize, need32: bool, need16: bool, pool: &Pool) -> Self {
        Self::new_inner(x, t, cols, need32, need16, false, Some(pool))
    }

    fn new_inner(
        x: &[f32], t: usize, cols: usize, need32: bool, need16: bool, want_actb: bool,
        pool: Option<&Pool>,
    ) -> Self {
        let ng32 = cols / 32;
        let ng16 = cols / 16;
        let tpad = (t + 7) / 8 * 8 + 8;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32,
            ng16,
            tpad,
        };
        if need32 {
            let ntt = (t + 3) / 4;
            XQ_POOL.with(|p| {
                let mut p = p.borrow_mut();
                out.q32 = take_vec(&mut p.q32, t * cols);
                out.s32 = take_vec(&mut p.s32, t * ng32);
                out.sum32 = take_vec(&mut p.sum32, t * ng32);
                if t > 1 {
                    out.q32_gm = take_vec(&mut p.q32_gm, ng32 * tpad * 32);
                    out.s32_g = take_vec(&mut p.s32_g, ng32 * tpad);
                    out.sum32_g = take_vec(&mut p.sum32_g, ng32 * tpad);
                }
                if t >= 4 && want_actb {
                    out.actb = ActB { t, cols, ng: ng32, ntt, b: take_vec(&mut p.actb_b, ntt * ng32 * 128) };
                }
            });
            match pool {
                Some(p) => quantize_groups_par(x, t, cols, 32, &mut out.q32, &mut out.s32, &mut out.sum32, p),
                None => quantize_groups(x, t, cols, 32, &mut out.q32, &mut out.s32, &mut out.sum32),
            }
            if t > 1 {
                match pool {
                    Some(p) => fill_group_major_q32_par(&out.q32, t, tpad, cols, &mut out.q32_gm, p),
                    None => fill_group_major_q32(&out.q32, t, tpad, cols, &mut out.q32_gm),
                }
            }
            if t >= 4 && want_actb {
                fill_actb(&out.q32, t, cols, ng32, ntt, &mut out.actb.b);
            }
            if t > 1 {
                match pool {
                    Some(p) => {
                        fill_group_major_par(&out.s32, ng32, t, tpad, &mut out.s32_g, p);
                        fill_group_major_par(&out.sum32, ng32, t, tpad, &mut out.sum32_g, p);
                    }
                    None => {
                        fill_group_major(&out.s32, ng32, t, tpad, &mut out.s32_g);
                        fill_group_major(&out.sum32, ng32, t, tpad, &mut out.sum32_g);
                    }
                }
            }
        }
        if need16 {
            XQ_POOL.with(|p| {
                let mut p = p.borrow_mut();
                out.q16 = take_vec(&mut p.q16, t * cols);
                out.s16 = take_vec(&mut p.s16, t * ng16);
                out.sum16 = take_vec(&mut p.sum16, t * ng16);
                if t > 1 {
                    out.q16_gm = take_vec(&mut p.q16_gm, ng16 * tpad * 16);
                    out.s16_g = take_vec(&mut p.s16_g, ng16 * tpad);
                    out.sum16_g = take_vec(&mut p.sum16_g, ng16 * tpad);
                }
            });
            match pool {
                Some(p) => quantize_groups_par(x, t, cols, 16, &mut out.q16, &mut out.s16, &mut out.sum16, p),
                None => quantize_groups(x, t, cols, 16, &mut out.q16, &mut out.s16, &mut out.sum16),
            }
            if t > 1 {
                match pool {
                    Some(p) => fill_group_major_q16_par(&out.q16, t, tpad, cols, &mut out.q16_gm, p),
                    None => fill_group_major_q16(&out.q16, t, tpad, cols, &mut out.q16_gm),
                }
                match pool {
                    Some(p) => {
                        fill_group_major_par(&out.s16, ng16, t, tpad, &mut out.s16_g, p);
                        fill_group_major_par(&out.sum16, ng16, t, tpad, &mut out.sum16_g, p);
                    }
                    None => {
                        fill_group_major(&out.s16, ng16, t, tpad, &mut out.s16_g);
                        fill_group_major(&out.sum16, ng16, t, tpad, &mut out.sum16_g);
                    }
                }
            }
        }
        out
    }

    /// XQuant for the 8x8-repacked Q4_K GEMM only: builds flat per-32-group
    /// scale/sum and the 4-token ActB tile directly, skipping the group-major
    /// buffers (`q32_gm`, `s32_g`, `sum32_g`) that the GEMM kernel never reads.
    /// Bit-identical to `XQuant::new(x, t, cols, true, false)` for all inputs
    /// consumed by `tile_8x4` (`actb`, `s32`, `sum32`).
    pub fn new_gemm8x8(x: &[f32], t: usize, cols: usize, pool: &Pool) -> Self {
        let ng32 = cols / 32;
        let tpad = (t + 7) / 8 * 8 + 8;
        let ntt = (t + 3) / 4;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32,
            ng16: cols / 16,
            tpad,
        };
        XQ_POOL.with(|p| {
            let mut p = p.borrow_mut();
            out.q32 = take_vec(&mut p.q32, t * cols);
            out.s32 = take_vec(&mut p.s32, t * ng32);
            out.sum32 = take_vec(&mut p.sum32, t * ng32);
            out.actb = ActB { t, cols, ng: ng32, ntt, b: take_vec(&mut p.actb_b, ntt * ng32 * 128) };
        });
        quantize_fill_gemm8x8(x, t, cols, ng32, ntt, &mut out.q32, &mut out.s32, &mut out.sum32, &mut out.actb.b, pool);
        out
    }

    /// XQuant for the 8x4-repacked Q6_K GEMM only (see `new_gemm8x8`).
    pub fn new_gemm6(x: &[f32], t: usize, cols: usize, pool: &Pool) -> Self {
        let ng16 = cols / 16;
        let tpad = (t + 7) / 8 * 8 + 8;
        let ntt = (t + 3) / 4;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32: cols / 32,
            ng16,
            tpad,
        };
        XQ_POOL.with(|p| {
            let mut p = p.borrow_mut();
            out.q16 = take_vec(&mut p.q16, t * cols);
            out.s16 = take_vec(&mut p.s16, t * ng16);
            out.sum16 = take_vec(&mut p.sum16, t * ng16);
            out.actb6 = ActB { t, cols, ng: ng16, ntt, b: take_vec(&mut p.actb6_b, ntt * ng16 * 2 * 4 * 32) };
        });
        quantize_fill_gemm6(x, t, cols, ng16, ntt, &mut out.q16, &mut out.s16, &mut out.sum16, &mut out.actb6.b, pool);
        out
    }

    /// XQuant for the bit-exact Q6E GEMM only: flat per-16-group
    /// `q16`/`s16`/`sum16`, skipping the group-major buffers
    /// (`q16_gm`, `s16_g`, `sum16_g`) and ActB6 that `tile_8x1_q6e`
    /// never reads. The flat fields are byte-identical to
    /// `XQuant::new_no_actb_par(x, t, cols, false, true, pool)` (same
    /// `quantize_groups_par` math); only the dead transposes are omitted.
    pub fn new_q6e(x: &[f32], t: usize, cols: usize, pool: &Pool) -> Self {
        let ng16 = cols / 16;
        let tpad = (t + 7) / 8 * 8 + 8;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32: cols / 32,
            ng16,
            tpad,
        };
        XQ_POOL.with(|p| {
            let mut p = p.borrow_mut();
            out.q16 = take_vec(&mut p.q16, t * cols);
            out.s16 = take_vec(&mut p.s16, t * ng16);
            out.sum16 = take_vec(&mut p.sum16, t * ng16);
        });
        quantize_groups_par(x, t, cols, 16, &mut out.q16, &mut out.s16, &mut out.sum16, pool);
        out
    }
    /// Fused `silu_mul(gate, up)` + [`XQuant::new_gemm8x8`] activation build:
    /// bit-identical to calling `silu_mul` on `gate` and then building the
    /// 8x8 GEMM activation, without materializing the intermediate f32 row.
    pub fn new_gemm8x8_silu_mul(gate: &[f32], up: &[f32], t: usize, cols: usize, pool: &Pool) -> Self {
        assert_eq!(gate.len(), t * cols);
        assert_eq!(up.len(), t * cols);
        let ng32 = cols / 32;
        let tpad = (t + 7) / 8 * 8 + 8;
        let ntt = (t + 3) / 4;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32,
            ng16: cols / 16,
            tpad,
        };
        XQ_POOL.with(|p| {
            let mut p = p.borrow_mut();
            out.q32 = take_vec(&mut p.q32, t * cols);
            out.s32 = take_vec(&mut p.s32, t * ng32);
            out.sum32 = take_vec(&mut p.sum32, t * ng32);
            out.actb = ActB { t, cols, ng: ng32, ntt, b: take_vec(&mut p.actb_b, ntt * ng32 * 128) };
        });
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let qaddr = out.q32.as_mut_ptr() as usize;
            let saddr = out.s32.as_mut_ptr() as usize;
            let sumaddr = out.sum32.as_mut_ptr() as usize;
            if t >= 8 && pool.threads() > 1 {
                let nt = pool.threads().min(t);
                let gaddr = gate.as_ptr() as usize;
                let uaddr = up.as_ptr() as usize;
                pool.run(|idx| {
                    if idx >= nt {
                        return;
                    }
                    let (t0, t1) = split_range(t, nt, idx);
                    unsafe {
                        let gs = std::slice::from_raw_parts((gaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
                        let us = std::slice::from_raw_parts((uaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
                        avx2::quantize_groups_silu_mul_avx2(
                            gs,
                            us,
                            t1 - t0,
                            ng32,
                            cols,
                            (qaddr as *mut i8).add(t0 * cols),
                            (saddr as *mut f32).add(t0 * ng32),
                            (sumaddr as *mut f32).add(t0 * ng32),
                        );
                    }
                });
            } else {
                unsafe {
                    avx2::quantize_groups_silu_mul_avx2(
                        gate, up, t, ng32, cols,
                        qaddr as *mut i8, saddr as *mut f32, sumaddr as *mut f32,
                    );
                }
            }
            fill_actb_par(&out.q32, t, cols, ng32, ntt, pool, &mut out.actb.b);
            return out;
        }
        let mut tmp = gate.to_vec();
        silu_mul(&mut tmp, up);
        quantize_groups(&tmp, t, cols, 32, &mut out.q32, &mut out.s32, &mut out.sum32);
        fill_actb_par(&out.q32, t, cols, ng32, ntt, pool, &mut out.actb.b);
        out
    }

    /// Fused RMSNorm + [`XQuant::new_gemm8x8`] activation build:
    /// bit-identical to RMSNorming `x` into an f32 buffer (same scalar
    /// `ss += v*v` order and per-element `x * inv * w` rounding) and then
    /// building the 8x8 GEMM activation from it, without materializing
    /// the normed f32 rows.
    pub fn new_gemm8x8_rmsnorm(x: &[f32], w: &[f32], eps: f32, t: usize, cols: usize, pool: &Pool) -> Self {
        assert_eq!(x.len(), t * cols);
        assert_eq!(w.len(), cols);
        assert_eq!(cols % 32, 0);
        let ng32 = cols / 32;
        let tpad = (t + 7) / 8 * 8 + 8;
        let ntt = (t + 3) / 4;
        let mut out = XQuant {
            t,
            cols,
            q32: Vec::new(),
            q32_gm: Vec::new(),
            actb: ActB::default(),
            actb6: ActB::default(),
            s32: Vec::new(),
            sum32: Vec::new(),
            q16: Vec::new(),
            q16_gm: Vec::new(),
            s16: Vec::new(),
            sum16: Vec::new(),
            s32_g: Vec::new(),
            sum32_g: Vec::new(),
            s16_g: Vec::new(),
            sum16_g: Vec::new(),
            ng32,
            ng16: cols / 16,
            tpad,
        };
        XQ_POOL.with(|p| {
            let mut p = p.borrow_mut();
            out.q32 = take_vec(&mut p.q32, t * cols);
            out.s32 = take_vec(&mut p.s32, t * ng32);
            out.sum32 = take_vec(&mut p.sum32, t * ng32);
            out.actb = ActB { t, cols, ng: ng32, ntt, b: take_vec(&mut p.actb_b, ntt * ng32 * 128) };
        });
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let qaddr = out.q32.as_mut_ptr() as usize;
            let saddr = out.s32.as_mut_ptr() as usize;
            let sumaddr = out.sum32.as_mut_ptr() as usize;
            if t >= 8 && pool.threads() > 1 {
                let nblk = t / 8;
                let nt = pool.threads().min(nblk).max(1);
                let xaddr = x.as_ptr() as usize;
                pool.run(|idx| {
                    if idx >= nt {
                        return;
                    }
                    let (b0, b1) = split_range(nblk, nt, idx);
                    let t0 = b0 * 8;
                    let t1 = if idx == nt - 1 { t } else { b1 * 8 };
                    unsafe {
                        let xs = std::slice::from_raw_parts((xaddr as *const f32).add(t0 * cols), (t1 - t0) * cols);
                        avx2::quantize_groups_rmsnorm_avx2(
                            xs,
                            w,
                            eps,
                            t1 - t0,
                            ng32,
                            cols,
                            (qaddr as *mut i8).add(t0 * cols),
                            (saddr as *mut f32).add(t0 * ng32),
                            (sumaddr as *mut f32).add(t0 * ng32),
                        );
                    }
                });
            } else {
                unsafe {
                    avx2::quantize_groups_rmsnorm_avx2(
                        x, w, eps, t, ng32, cols,
                        qaddr as *mut i8, saddr as *mut f32, sumaddr as *mut f32,
                    );
                }
            }
            fill_actb_par(&out.q32, t, cols, ng32, ntt, pool, &mut out.actb.b);
            return out;
        }
        // Scalar fallback (non-AVX2): materialize the normed rows with the
        // exact scalar RMSNorm expression, then quantize as usual.
        let mut tmp = vec![0f32; t * cols];
        for ti in 0..t {
            let row = &x[ti * cols..(ti + 1) * cols];
            let mut ss = 0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
            for i in 0..cols {
                tmp[ti * cols + i] = row[i] * inv * w[i];
            }
        }
        quantize_groups(&tmp, t, cols, 32, &mut out.q32, &mut out.s32, &mut out.sum32);
        fill_actb_par(&out.q32, t, cols, ng32, ntt, pool, &mut out.actb.b);
        out
    }
}

impl Drop for XQuant {
    fn drop(&mut self) {
        XQ_POOL.with(|p| {
            if let Ok(mut p) = p.try_borrow_mut() {
                put_vec(&mut p.q32, std::mem::take(&mut self.q32));
                put_vec(&mut p.q32_gm, std::mem::take(&mut self.q32_gm));
                put_vec(&mut p.actb_b, std::mem::take(&mut self.actb.b));
                put_vec(&mut p.actb6_b, std::mem::take(&mut self.actb6.b));
                put_vec(&mut p.s32, std::mem::take(&mut self.s32));
                put_vec(&mut p.sum32, std::mem::take(&mut self.sum32));
                put_vec(&mut p.q16, std::mem::take(&mut self.q16));
                put_vec(&mut p.q16_gm, std::mem::take(&mut self.q16_gm));
                put_vec(&mut p.s16, std::mem::take(&mut self.s16));
                put_vec(&mut p.sum16, std::mem::take(&mut self.sum16));
                put_vec(&mut p.s32_g, std::mem::take(&mut self.s32_g));
                put_vec(&mut p.sum32_g, std::mem::take(&mut self.sum32_g));
                put_vec(&mut p.s16_g, std::mem::take(&mut self.s16_g));
                put_vec(&mut p.sum16_g, std::mem::take(&mut self.sum16_g));
            }
        });
    }
}

/// Ask Linux to back this buffer with transparent huge pages. Weight streaming
/// touches ~1 GB per token; 2 MB pages remove most TLB misses. Harmless no-op
/// elsewhere or if THP is disabled.
#[cfg(target_os = "linux")]
fn hugepage_hint(ptr: *const u8, len: usize) {
    extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    let page = 4096usize;
    let start = (ptr as usize) & !(page - 1);
    let end = ((ptr as usize) + len + page - 1) & !(page - 1);
    if end > start {
        unsafe {
            let _ = madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn hugepage_hint(_ptr: *const u8, _len: usize) {}

/// 2 MB-aligned, zero-initialized byte buffer for quantized weights.
///
/// On Linux the buffer is a private anonymous mapping trimmed to a 2 MB-aligned
/// VMA with `MADV_HUGEPAGE` set *before* any writes, so the kernel populates
/// it with transparent huge pages on first touch. The older flow (allocate
/// `Vec<u8>`, write it, then call `madvise`) never got huge pages because the
/// pages were already faulted as 4 KB and the VMA was not 2 MB-aligned; that
/// left ~260k TLB entries per 1 GB weight stream. The mapping is zero-filled
/// lazily by the kernel, so no zeroing memset is needed before the caller
/// overwrites it.
pub struct AlignedBytes {
    #[cfg(target_os = "linux")]
    ptr: *mut u8,
    #[cfg(target_os = "linux")]
    len: usize,
    #[cfg(target_os = "linux")]
    mapped: usize,
    #[cfg(not(target_os = "linux"))]
    v: Vec<u8>,
}

// The buffer owns its mapping and is only accessed through &self/&mut self.
unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

#[cfg(target_os = "linux")]
impl AlignedBytes {
    const ALIGN: usize = 2 * 1024 * 1024;

    /// Allocate a zero-initialized buffer of `len` bytes whose data pointer is
    /// 2 MB aligned and whose VMA is `MADV_HUGEPAGE`-hinted before first touch.
    pub fn new(len: usize) -> Self {
        if len == 0 {
            // Non-null dangling pointer is valid for empty slices; no mapping.
            return Self { ptr: 1 as *mut u8, len: 0, mapped: 0 };
        }
        extern "C" {
            fn mmap(addr: *mut core::ffi::c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut core::ffi::c_void;
            fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
            fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_ANONYMOUS: i32 = 0x20;
        const MADV_HUGEPAGE: i32 = 14;
        const PAGE: usize = 4096;
        let mapped_len = (len + PAGE - 1) & !(PAGE - 1);
        let total = mapped_len.checked_add(Self::ALIGN).expect("aligned buffer size overflow");
        let p = unsafe { mmap(std::ptr::null_mut(), total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
        if p.is_null() || p as usize == usize::MAX {
            panic!("AlignedBytes: mmap({total}) failed");
        }
        let base = p as usize;
        let aligned = (base + Self::ALIGN - 1) & !(Self::ALIGN - 1);
        let mapped_end = base + total;
        let aligned_end = aligned + mapped_len;
        unsafe {
            if aligned > base {
                let _ = munmap(base as *mut core::ffi::c_void, aligned - base);
            }
            if mapped_end > aligned_end {
                let _ = munmap(aligned_end as *mut core::ffi::c_void, mapped_end - aligned_end);
            }
        }
        if len >= Self::ALIGN {
            unsafe {
                let _ = madvise(aligned as *mut core::ffi::c_void, len, MADV_HUGEPAGE);
            }
        }
        Self { ptr: aligned as *mut u8, len, mapped: mapped_len }
    }

    /// Copy `src` into a fresh aligned, hugepage-backed buffer.
    pub fn from_slice(src: &[u8]) -> Self {
        let mut b = Self::new(src.len());
        b.copy_from_slice(src);
        b
    }
}

#[cfg(not(target_os = "linux"))]
impl AlignedBytes {
    pub fn new(len: usize) -> Self {
        Self { v: vec![0u8; len] }
    }
    pub fn from_slice(src: &[u8]) -> Self {
        Self { v: src.to_vec() }
    }
}

#[cfg(target_os = "linux")]
impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.mapped > 0 {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
            }
            unsafe {
                let _ = munmap(self.ptr as *mut core::ffi::c_void, self.mapped);
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl std::ops::Deref for AlignedBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
}

#[cfg(target_os = "linux")]
impl std::ops::DerefMut for AlignedBytes {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        if self.len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
    }
}

#[cfg(not(target_os = "linux"))]
impl std::ops::Deref for AlignedBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.v
    }
}

#[cfg(not(target_os = "linux"))]
impl std::ops::DerefMut for AlignedBytes {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.v
    }
}

impl From<Vec<u8>> for AlignedBytes {
    fn from(v: Vec<u8>) -> Self {
        let mut b = Self::new(v.len());
        b.copy_from_slice(&v);
        b
    }
}

/// Typed view over a 2 MB-aligned, hugepage-hinted `AlignedBytes` mapping.
/// Used for large resident kernel buffers (W8/W6 weight repacks and fp32
/// panels) so their multi-hundred-MB streaming reads use 2 MB TLB entries
/// instead of 4 KB pages.
pub struct AlignedVec<T> {
    b: AlignedBytes,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}
impl<T> AlignedVec<T> {
    pub fn new(len: usize) -> Self {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("AlignedVec size overflow");
        Self { b: AlignedBytes::new(bytes), len, _marker: std::marker::PhantomData }
    }
    pub fn as_ptr(&self) -> *const T {
        if self.len == 0 { std::ptr::NonNull::<T>::dangling().as_ptr() } else { self.b.as_ptr() as *const T }
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        if self.len == 0 { std::ptr::NonNull::<T>::dangling().as_ptr() } else { self.b.as_mut_ptr() as *mut T }
    }
}
impl<T> std::ops::Deref for AlignedVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.b.as_ptr() as *const T, self.len) } }
    }
}
impl<T> std::ops::DerefMut for AlignedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        if self.len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(self.b.as_mut_ptr() as *mut T, self.len) } }
    }
}

pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: MatData,
    /// Lazily-built dequantized fp32 panel `[panel16][k][16]` for large-t
    /// GEMMs (built once on first large-t use; ~4 bytes/weight). None when
    /// panels are disabled/unavailable.
    panel: std::sync::OnceLock<Option<AlignedVec<f32>>>,
    /// Lazily-built 8x8-blocked int8 weight repack for the GEMM kernel.
    w8: std::sync::OnceLock<Option<W8>>,
    /// Lazily-built 8x4-repacked Q6_K weights for the W6 GEMM kernel.
    w6: std::sync::OnceLock<Option<W6>>,
    /// Lazily-built 8-row repacked Q6_K weights for the bit-exact GEMM.
    q6e: std::sync::OnceLock<Option<W6E>>,
}


/// Minimum batch size for the 8x8 Q4_K GEMM path. Can be tuned with
/// `BRR_GEMM8X8_MIN_T` (default 256); the W8 repack is built lazily and
/// amortizes over t tokens.
fn gemm8x8_min_t() -> usize {
    std::env::var("BRR_GEMM8X8_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
}

/// Minimum token count for the Q4_K 8x8 GEMM on the batched decode path
/// (`forward_batch_step`, used by `serve` and `bench-batch`). Batched
/// decode runs at t = batch size (4..32): the W8 repack is already built by
/// prefill for prompts >=64 tokens, and at t >= 8 the GEMM beats the
/// per-row 8t kernel while t=4 is bandwidth-bound on the larger W8 layout
/// (measured ~20% slower). Default 8; `BRR_NO_BATCH_GEMM8X8=1` falls back
/// to `BRR_GEMM8X8_MIN_T`; `BRR_BATCH_GEMM8X8_MIN_T` overrides.
fn batch_gemm8x8_min_t() -> usize {
    if env_on("BRR_NO_BATCH_GEMM8X8") {
        return gemm8x8_min_t();
    }
    std::env::var("BRR_BATCH_GEMM8X8_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
}

/// Minimum batch size for the W6 Q6_K GEMM path (`BRR_W6_MIN_T`,
/// default 4); the repack is built lazily and amortizes over tokens.
/// W6 path is used for t < BRR_W6_MAX_T (default 512): at larger t the
/// resident fp32-panel kernel matches/beats it on wide mats (measured
/// ffn_down 2048x7680 t=512: panel ~193 GFLOP/s vs W6 ~182).
fn gemm6_max_t() -> usize {
    std::env::var("BRR_W6_MAX_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512)
}

fn gemm6_min_t() -> usize {
    std::env::var("BRR_W6_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
}

/// W6 is opt-in: it changes Q6 summation grouping, which can flip greedy /
/// penalized / sampled trajectories on near-tie prompts. Set `BRR_W6=1` to
/// enable it explicitly; default output stays bit-parity with the row kernel.
fn w6_enabled() -> bool {
    env_on("BRR_W6") && !env_on("BRR_NO_W6")
}

/// Token prefix length eligible for the 8x8 Q4_K GEMM (0 = not eligible).
/// Handles every token count at/above the threshold: non-multiples of 4
/// run the 8x8 GEMM on the `t & !3` prefix and the exact-size generic
/// int8 kernels on the 1-3 token remainder. This is the default because
/// the alternative — letting `t % 4` select the much slower fp32-panel
/// (t>=256) or generic-row (t<256) kernels — made ~75% of prompt lengths
/// pay 2-3.5x prefill for no quality rule: multiples of 4 already used
/// the int8 8x8 numerics at every t>=64, so numerics class was a lottery
/// on prompt length mod 4. For t>=256 the prefix tokens switch from
/// panel-f32 to the same int8 numerics %4==0 prompts already ship (the
/// Q6_K panel gate is unaffected). Opt out with `BRR_NO_GEMM8X8_TAIL=1`
/// or `BRR_GEMM8X8_TAIL=0` to restore the panel/generic dispatch.
fn gemm8x8_tq(t: usize) -> usize {
    let min_t = gemm8x8_min_t();
    if t % 4 == 0 {
        if t >= min_t { t } else { 0 }
    } else if t >= min_t
        && !env_on("BRR_NO_GEMM8X8_TAIL")
        && !matches!(std::env::var("BRR_GEMM8X8_TAIL"), Ok(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
    {
        let tq = t & !3;
        if tq >= min_t && tq >= 4 { tq } else { 0 }
    } else {
        0
    }
}

/// Bit-exact repacked Q6_K GEMM gate: on by default (outputs are
/// bit-identical to the generic multi-token int8 rows kernel; see
/// `tile_8x1_q6e`), disabled with `BRR_NO_Q6EXACT=1`. Minimum token
/// count via `BRR_Q6EXACT_MIN_T` (default 64). At t=32..63 the GEMM
/// saves ~10-17% of ffn_down per warm prefill, but the one-time repack
/// build (~65 ms for all Q6_K mats here) loses ~19% on a cold first
/// 32-token prompt (0.503 vs 0.405 s interleaved, 4 threads) and ~4%
/// at t=48, while warm gains are only ~3-6% end-to-end; keep 64 as the
/// default for one-shot prompts and set `BRR_Q6EXACT_MIN_T=32` for
/// repeated/serve workloads.
fn q6e_enabled() -> bool {
    !env_on("BRR_NO_Q6EXACT")
}

/// Call counter gating the small-t Q6E path below: the repack build
/// (~65 ms over all Q6_K mats) must not be paid by one-shot t=4/8
/// prompts, so small-t eligibility starts only after this many
/// eligible matmul calls in the process (a spec-verify loop or
/// batched decode crosses it within the first few rounds/steps;
/// each round/step contributes one call per Q6_K mat).
static Q6E_SMALLT_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const Q6E_SMALLT_MIN_CALLS: usize = 96;

fn q6e_min_t() -> usize {
    std::env::var("BRR_Q6EXACT_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
}

/// Large-t fp32-panel GEMM gate: enabled for t >= BRR_F32GEMM_MIN_T
/// (default 256) on Q4/Q6 mats with AVX2, unless BRR_NO_F32GEMM is set.
fn f32_gemm_enabled(t: usize, quantized: bool) -> bool {
    if !quantized || env_on("BRR_NO_F32GEMM") {
        return false;
    }
    let min_t: usize = std::env::var("BRR_F32GEMM_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    t >= min_t && has_avx2()
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose8_rows_avx2(src: *const f32, row_stride: usize, kk: usize) -> [__m256; 8] {
    let r0 = _mm256_loadu_ps(src.add(kk));
    let r1 = _mm256_loadu_ps(src.add(row_stride + kk));
    let r2 = _mm256_loadu_ps(src.add(2 * row_stride + kk));
    let r3 = _mm256_loadu_ps(src.add(3 * row_stride + kk));
    let r4 = _mm256_loadu_ps(src.add(4 * row_stride + kk));
    let r5 = _mm256_loadu_ps(src.add(5 * row_stride + kk));
    let r6 = _mm256_loadu_ps(src.add(6 * row_stride + kk));
    let r7 = _mm256_loadu_ps(src.add(7 * row_stride + kk));
    let t0 = _mm256_unpacklo_ps(r0, r1);
    let t1 = _mm256_unpackhi_ps(r0, r1);
    let t2 = _mm256_unpacklo_ps(r2, r3);
    let t3 = _mm256_unpackhi_ps(r2, r3);
    let t4 = _mm256_unpacklo_ps(r4, r5);
    let t5 = _mm256_unpackhi_ps(r4, r5);
    let t6 = _mm256_unpacklo_ps(r6, r7);
    let t7 = _mm256_unpackhi_ps(r6, r7);
    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xee>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xee>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xee>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xee>(t5, t7);
    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_16x256_avx2(src: *const f32, dst: *mut f32) {
    let mut kk = 0usize;
    while kk < 256 {
        let lo = transpose8_rows_avx2(src, 256, kk);
        let hi = transpose8_rows_avx2(src.add(8 * 256), 256, kk);
        for c in 0..8 {
            _mm256_storeu_ps(dst.add((kk + c) * 16), lo[c]);
            _mm256_storeu_ps(dst.add((kk + c) * 16 + 8), hi[c]);
        }
        kk += 8;
    }
}

/// Transpose a 16-row x 256-col row-major block into `[col][16 rows]`.
fn pack_panel16(src: &[f32], dst: &mut [f32]) {
    debug_assert!(src.len() >= 16 * 256);
    debug_assert!(dst.len() >= 16 * 256);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { transpose_16x256_avx2(src.as_ptr(), dst.as_mut_ptr()) };
        return;
    }
    for kk in 0..256 {
        let d = &mut dst[kk * 16..(kk + 1) * 16];
        for j in 0..16 {
            d[j] = src[j * 256 + kk];
        }
    }
}

/// Dequantize up to 16 rows into `[cols][16]` fp32 panel layout.
/// Uses 16x256 block tiles so the dequantized block rows stay in L1 and
/// each 64-byte output chunk is written sequentially (instead of the
/// strided row scatter, which thrashed L2 on wide FFN panels).
fn transpose_panel16(rows: &[f32], cols: usize, dst: &mut [f32]) {
    debug_assert_eq!(rows.len(), 16 * cols);
    debug_assert_eq!(dst.len(), 16 * cols);
    let mut tile = [0f32; 256];
    let mut kb = 0usize;
    while kb < cols {
        let kc = (cols - kb).min(16);
        if kc == 16 {
            for j in 0..16 {
                let src = &rows[j * cols + kb..j * cols + kb + 16];
                for t in 0..16 {
                    tile[t * 16 + j] = src[t];
                }
            }
            dst[kb * 16..kb * 16 + 256].copy_from_slice(&tile);
        } else {
            for j in 0..16 {
                for t in 0..kc {
                    dst[(kb + t) * 16 + j] = rows[j * cols + kb + t];
                }
            }
        }
        kb += 16;
    }
}

fn dequant_panel16(mat: &Mat, r0: usize, nr: usize, cols: usize, dst: &mut [f32]) {
    debug_assert!(nr <= 16);
    debug_assert_eq!(dst.len(), cols * 16);
    if cols % QK_K != 0 {
        // Non-QK_K-multiple f32 mat (not used by model weights): row-wise fallback.
        DEQUANT_ROWS.with(|cell| {
            let mut rows_v = cell.borrow_mut();
            let need = 16 * cols;
            if rows_v.len() < need {
                rows_v.resize(need, 0.0);
            }
            let rows = &mut rows_v[..need];
            for j in 0..nr {
                mat.dequant_row(r0 + j, &mut rows[j * cols..(j + 1) * cols]);
            }
            if nr < 16 {
                rows[nr * cols..].fill(0.0);
            }
            transpose_panel16(rows, cols, dst);
        });
        return;
    }
    let blocks = cols / QK_K;
    DEQUANT_ROWS.with(|cell| {
        let mut blocks_v = cell.borrow_mut();
        let need = 16 * QK_K;
        if blocks_v.len() < need {
            blocks_v.resize(need, 0.0);
        }
        let blk_rows = &mut blocks_v[..need];
        let stride4 = blocks * Q4_K_PACKED_BYTES;
        let stride6 = blocks * Q6_K_BLOCK_BYTES;
        for bi in 0..blocks {
            for j in 0..nr {
                let out = &mut blk_rows[j * QK_K..(j + 1) * QK_K];
                match &mat.data {
                    MatData::Q4K(w) => {
                        let off = (r0 + j) * stride4 + bi * Q4_K_PACKED_BYTES;
                        crate::quant::dequant_q4k_block_opt(&w[off..off + Q4_K_PACKED_BYTES], out);
                    }
                    MatData::Q6K(w) => {
                        let off = (r0 + j) * stride6 + bi * Q6_K_BLOCK_BYTES;
                        crate::quant::dequant_q6k_block(&w[off..off + Q6_K_BLOCK_BYTES], out);
                    }
                    MatData::F32(w) => {
                        let off = (r0 + j) * cols + bi * QK_K;
                        out.copy_from_slice(&w[off..off + QK_K]);
                    }
                }
            }
            if nr < 16 {
                for j in nr..16 {
                    blk_rows[j * QK_K..(j + 1) * QK_K].fill(0.0);
                }
            }
            let off = bi * QK_K * 16;
            let dst_blk = &mut dst[off..off + QK_K * 16];
            pack_panel16(blk_rows, dst_blk);
        }
    });
}

fn fill_panel_range(mat: &Mat, paddr: usize, p0: usize, p1: usize, cols: usize, rows: usize) {
    for p in p0..p1 {
        let r0 = p * 16;
        let nr = (rows - r0).min(16);
        let dst = unsafe { std::slice::from_raw_parts_mut((paddr as *mut f32).add(p * cols * 16), cols * 16) };
        dequant_panel16(mat, r0, nr, cols, dst);
    }
}

impl Mat {
    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        hugepage_hint(data.as_ptr() as *const u8, data.len() * 4);
        Self { rows, cols, data: MatData::F32(data) , panel: std::sync::OnceLock::new(), w8: std::sync::OnceLock::new(), w6: std::sync::OnceLock::new(), q6e: std::sync::OnceLock::new() }
    }
    /// `raw` is native GGUF Q4_K bytes; repacked to the interleaved layout.
    pub fn from_q4k_raw(rows: usize, cols: usize, raw: &[u8]) -> Self {
        Self::from_q4k_raw_nt(rows, cols, raw, 0)
    }
    /// Like [`Mat::from_q4k_raw`] with an explicit repack thread count
    /// (`0` = physical-core default, `1` = single-threaded; used when the
    /// caller already parallelizes across tensors).
    pub fn from_q4k_raw_nt(rows: usize, cols: usize, raw: &[u8], nthreads: usize) -> Self {
        assert_eq!(cols % QK_K, 0);
        assert_eq!(raw.len(), rows * cols / QK_K * Q4_K_BLOCK_BYTES);
        let packed = repack_q4k_nt(raw, nthreads);
        Self { rows, cols, data: MatData::Q4K(packed) , panel: std::sync::OnceLock::new(), w8: std::sync::OnceLock::new(), w6: std::sync::OnceLock::new(), q6e: std::sync::OnceLock::new() }
    }
    pub fn from_q6k_raw(rows: usize, cols: usize, raw: &[u8]) -> Self {
        assert_eq!(cols % QK_K, 0);
        assert_eq!(raw.len(), rows * cols / QK_K * Q6_K_BLOCK_BYTES);
        let v = AlignedBytes::from_slice(raw);
        Self { rows, cols, data: MatData::Q6K(v) , panel: std::sync::OnceLock::new(), w8: std::sync::OnceLock::new(), w6: std::sync::OnceLock::new(), q6e: std::sync::OnceLock::new() }
    }
    /// Build a Q4_K matrix from an already-packed f32 quantization. Accepts
    /// either an `AlignedBytes` buffer (no copy, hugepage-backed) or a `Vec`
    /// (copied into an aligned hugepage-backed buffer).
    pub fn from_q4k_quantized(rows: usize, cols: usize, packed: impl Into<AlignedBytes>) -> Self {
        assert_eq!(cols % QK_K, 0);
        let packed = packed.into();
        assert_eq!(packed.len(), rows * cols / QK_K * Q4_K_PACKED_BYTES);
        Self { rows, cols, data: MatData::Q4K(packed) , panel: std::sync::OnceLock::new(), w8: std::sync::OnceLock::new(), w6: std::sync::OnceLock::new(), q6e: std::sync::OnceLock::new() }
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
                let stride = self.cols / QK_K * Q4_K_PACKED_BYTES;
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
                let stride = cols / QK_K * Q4_K_PACKED_BYTES;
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

    /// Large-t GEMM via per-block dequantized f32 panels: for each block
    /// of 64 weight rows, dequantize once into a thread-local panel
    /// `[4 panels][k][16]` and run the fp32 FMA 6x16 kernel over all
    /// tokens. Avoids activation quantization entirely (exact f32
    /// activations and dequantized weights); wins at large t because
    /// dequantization amortizes over tokens and the FMA kernel has no
    /// cvt/permute port bottleneck. Numerics differ slightly from the
    /// int8-activation path (closer to true f32 W.x).
    /// Lazily build (once, in parallel) the dequantized fp32 panel for
    /// this matrix: `[panel16][k][16]` f32, 4 bytes per weight. Returns
    /// None when panels are disabled (BRR_NO_PANELS) or the global panel
    /// memory budget (8 GiB) would be exceeded.
    /// True once the 8x8 Q4_K repack has been built (or disabled) for this
    /// matrix. The batched-decode path only builds it lazily from 12 tokens
    /// up, so tiny batches on short prompts do not pay the one-time repack
    /// cost; at 8 tokens it is used only when prefill already built it.
    fn w8_ready(&self) -> bool {
        matches!(self.w8.get(), Some(Some(_)))
    }

    /// Lazily-built 8x8-repacked int8 weights for the GEMM8X8 kernel.
    pub fn w8(&self) -> Option<&W8> {
        self.w8_inner(None).as_ref()
    }

    fn w8_with_pool(&self, pool: &Pool) -> Option<&W8> {
        self.w8_inner(Some(pool)).as_ref()
    }

    fn w8_inner(&self, pool: Option<&Pool>) -> &Option<W8> {
        self.w8.get_or_init(|| {
            if env_on("BRR_NO_PANELS") {
                return None;
            }
            let MatData::Q4K(packed) = &self.data else {
                return None;
            };
            let bytes = (self.rows / 8) * (self.cols / 256) * (8 * 256 + 8 * 16 * 2 + 8 * 8 * 4 + 8 * 4);
            if !extra_budget_claim(bytes) {
                return None;
            }
            let nt = match pool {
                Some(p) => p.threads().min(8).max(1),
                None => crate::pool::physical_cores().min(8).max(1),
            };
            Some(build_w8(packed, self.rows, self.cols, nt, pool))
        })
    }

    /// Lazily-built 8x4-repacked Q6_K weights for the W6 GEMM kernel.
    pub fn w6(&self) -> Option<&W6> {
        self.w6_inner(None).as_ref()
    }

    fn w6_with_pool(&self, pool: &Pool) -> Option<&W6> {
        self.w6_inner(Some(pool)).as_ref()
    }

    fn w6_inner(&self, pool: Option<&Pool>) -> &Option<W6> {
        self.w6.get_or_init(|| {
            if env_on("BRR_NO_PANELS") || env_on("BRR_NO_W6") {
                return None;
            }
            let MatData::Q6K(packed) = &self.data else {
                return None;
            };
            if self.rows % 8 != 0 || self.cols % 256 != 0 {
                return None;
            }
            // a (1 B/w) + scale_i16 (0.5 B/w) + wcorr (0.25 B/w) + wd.
            let bytes = self.rows * self.cols * 7 / 4;
            if !extra_budget_claim(bytes) {
                return None;
            }
            let nt = match pool {
                Some(p) => p.threads().min(8).max(1),
                None => crate::pool::physical_cores().min(8).max(1),
            };
            Some(build_w6(packed, self.rows, self.cols, nt, pool))
        })
    }

    /// Lazily-built 8-row repacked Q6_K weights for the bit-exact GEMM.
    pub fn q6e(&self) -> Option<&W6E> {
        self.q6e_inner(None).as_ref()
    }

    fn q6e_with_pool(&self, pool: &Pool) -> Option<&W6E> {
        self.q6e_inner(Some(pool)).as_ref()
    }

    fn q6e_inner(&self, pool: Option<&Pool>) -> &Option<W6E> {
        self.q6e.get_or_init(|| {
            if env_on("BRR_NO_PANELS") || env_on("BRR_NO_Q6EXACT") {
                return None;
            }
            let MatData::Q6K(packed) = &self.data else {
                return None;
            };
            if self.rows % 8 != 0 || self.cols % 256 != 0 {
                return None;
            }
            // a (1 B/w) + dsc (0.25 B/w).
            let bytes = self.rows * self.cols * 5 / 4;
            if !extra_budget_claim(bytes) {
                return None;
            }
            let nt = match pool {
                Some(p) => p.threads().min(8).max(1),
                None => crate::pool::physical_cores().min(8).max(1),
            };
            Some(build_w6e(packed, self.rows, self.cols, nt, pool))
        })
    }

    pub fn panel(&self) -> Option<&[f32]> {
        self.panel_inner(None).as_deref()
    }

    fn panel_with_pool(&self, pool: &Pool) -> Option<&[f32]> {
        self.panel_inner(Some(pool)).as_deref()
    }

    fn panel_inner(&self, pool: Option<&Pool>) -> &Option<AlignedVec<f32>> {
        self.panel.get_or_init(|| {
            if env_on("BRR_NO_PANELS") {
                return None;
            }
            let bytes = self.rows * self.cols * 4;
            if !extra_budget_claim(bytes) {
                return None;
            }
            let panels = self.rows.div_ceil(16);
            let mut panel = AlignedVec::<f32>::new(panels * self.cols * 16);
            let nt = match pool {
                Some(p) => p.threads().min(8).max(1).min(panels.max(1)),
                None => crate::pool::physical_cores().min(8).max(1).min(panels.max(1)),
            };
            let paddr = panel.as_mut_ptr() as usize;
            let cols = self.cols;
            let rows = self.rows;
            match pool {
                Some(p) => p.run(|wid| {
                    if wid >= nt {
                        return;
                    }
                    let (p0, p1) = split_range(panels, nt, wid);
                    fill_panel_range(self, paddr, p0, p1, cols, rows);
                }),
                None => {
                    if nt <= 1 {
                        let (p0, p1) = split_range(panels, 1, 0);
                        fill_panel_range(self, paddr, p0, p1, cols, rows);
                    } else {
                        std::thread::scope(|scope| {
                            for wid in 0..nt {
                                let (p0, p1) = split_range(panels, nt, wid);
                                scope.spawn(move || {
                                    fill_panel_range(self, paddr, p0, p1, cols, rows);
                                });
                            }
                        });
                    }
                }
            }
            Some(panel)
        })
    }

    fn panel_min_t(&self) -> usize {
        if let Ok(v) = std::env::var("BRR_F32GEMM_MIN_T") {
            if let Ok(n) = v.parse::<usize>() {
                return n;
            }
        }
        match &self.data {
            // Q6 int8 GEMM is slow (~125 GFLOP/s), so panel build
            // amortizes already at t=512; Q4 int8 GEMM is fast, so the
            // resident panel only wins within a single prefill at t>=2048
            // (below that the per-call dequant panel path is used).
            // Q6 uses the same f32-panel math from t>=256 (f32_gemm_enabled);
            // at t>=256 the resident panel is bit-identical to the per-call
            // fused dequant panel but reuses it across token/chunk calls
            // (e.g. serve's 256-token prefill chunks) without re-streaming
            // activations per 16-row panel.
            MatData::Q6K(_) => 256,
            _ => 2048,
        }
    }

    /// Large-t GEMM over the resident fp32 panel (no per-call dequant).
    /// Shape-adaptive tiling (wave 4, measured interleaved on real
    /// blk.0/head shapes): cols<=2048 uses RB=48 with dynamic task
    /// fetching (emb/head/v/gate +2..+8% GFLOP/s), wider mats (ffn_down
    /// cols=7680) keep RB=96 with static col-major tasks (the 48/dynamic
    /// config loses ~3% there); NC=256/KC=256 everywhere (512/1024 and
    /// 64/full sweeps lost). Every configuration keeps each output
    /// element's ascending-k FMA sequence identical to the 6x16 kernel
    /// (only the visit order of independent output tiles moves), so
    /// results are bit-identical. `BRR_F32_RB` / `BRR_F32_KC` /
    /// `BRR_F32_NC` override the tiles. Wave-4 Q6_K baked rules
    /// (t<=1024: ffn_down KC=1024/NC=512 at <=4 threads, square
    /// RB=192/KC=512, attn_v KC=512/NC=64) take precedence over the
    /// cols rule; `BRR_F32_SCHED` selects static (0), stride (1) or
    /// LPT (2) assignment, unset uses dynamic fetching for
    /// cols<=2048 non-baked shapes and static ranges otherwise.
    pub fn matmul_f32_prebuilt(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        let panel = self.panel_with_pool(pool).expect("panel built");
        let rows = self.rows;
        let cols = self.cols;
        // Tile defaults per shape (env BRR_F32_RB/KC/NC override). Only
        // tile sizes/task assignment vary; every output still accumulates
        // its k chunks in ascending order, so results are bit-identical.
        // Wave-4 sweeps: Q6_K baked rules at t<=1024 (ffn_down [2048x7680]
        // KC=1024/NC=512 gated to <=4 pool threads, square [2048x2048]
        // RB=192/KC=512, attn_v [512x2048] KC=512/NC=64 for task balance);
        // otherwise cols<=2048 uses RB=48 (see fn doc).
        let baked: Option<(usize, usize, usize)> = if matches!(self.data, MatData::Q6K(_)) && t <= 1024 {
            match (rows, cols) {
                (2048, 7680) if pool.threads() <= 4 => Some((96, 1024, 512)),
                (2048, 2048) => Some((192, 512, 256)),
                (512, 2048) => Some((96, 512, 64)),
                _ => None,
            }
        } else {
            None
        };
        let (def_rb, def_kc, def_nc) = baked.unwrap_or((if cols <= 2048 { 48 } else { 96 }, 256, 256));
        let rb: usize = std::env::var("BRR_F32_RB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(def_rb)
            .max(6);
        // Wide column tiles: one task reuses each x k-chunk across 16 output
        // panels (256 cols) instead of reloading x once per 16-col panel, while
        // the 6x16 kernel keeps its exact per-output FMA order.
        let nc: usize = std::env::var("BRR_F32_NC")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(def_nc)
            .max(16);
        let kc_blk: usize = std::env::var("BRR_F32_KC")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(def_kc)
            .max(1);
        let sched_env: Option<usize> = std::env::var("BRR_F32_SCHED").ok().and_then(|v| v.parse().ok());
        let dynamic: bool = match sched_env {
            Some(_) => false,
            None => baked.is_none() && cols <= 2048,
        };
        let row_tiles = t.div_ceil(rb).max(1);
        let col_tiles = rows.div_ceil(nc).max(1);
        let total = row_tiles * col_tiles;
        let nt = pool.threads().min(total).max(1);
        let yaddr = y.as_mut_ptr() as usize;
        let xaddr = x.as_ptr() as usize;
        let paddr = panel.as_ptr() as usize;
        let counter = std::sync::atomic::AtomicUsize::new(0);
        // Optional stride/LPT assignment (disjoint tiles, bit-identical):
        // BRR_F32_SCHED=1 stride, =2 LPT greedy by tile cost (rm*cn).
        // Unset/0 uses dynamic fetching or static ranges (see above).
        let mut assignments: Vec<Vec<usize>> = Vec::new();
        if matches!(sched_env, Some(1) | Some(2)) {
            assignments = vec![Vec::new(); nt];
            if sched_env == Some(1) {
                for task in 0..total {
                    assignments[task % nt].push(task);
                }
            } else {
                let mut costs: Vec<(usize, usize)> = (0..total)
                    .map(|task| {
                        let cp = task / row_tiles;
                        let rt = task % row_tiles;
                        let rm = rb.min(t - rt * rb);
                        let cn = nc.min(rows - cp * nc);
                        (rm * cn, task)
                    })
                    .collect();
                costs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut loads = vec![0usize; nt];
                for (cost, task) in costs {
                    let w = loads.iter().enumerate().min_by_key(|&(_, &l)| l).map(|(i, _)| i).unwrap_or(0);
                    loads[w] += cost;
                    assignments[w].push(task);
                }
            }
        }
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let do_task = |task: usize| {
                let (cp, rt) = (task / row_tiles, task % row_tiles);
                let r0 = rt * rb;
                let rm = rb.min(t - r0);
                let c0 = cp * nc;
                let cn = nc.min(rows - c0);
                let nfull = cn / 16;
                let pcn = cn % 16;
                unsafe {
                    let xp = xaddr as *const f32;
                    let yp = yaddr as *mut f32;
                    let pp0 = paddr as *const f32;
                    // One 6-row group (or single-row tail) x 16 cols x kc,
                    // ascending k: bit-identical in every loop order.
                    let kern = |wp: *const f32, grow: usize, gn: usize, pc: usize, kb: usize, kc: usize, add: bool| {
                        if gn >= 6 {
                            avx2::f32_kernel_6x16(xp.add(grow * cols + kb), cols, wp, kc, yp.add(grow * rows + pc), rows, add);
                        } else {
                            let mut r = grow;
                            while r < grow + gn {
                                avx2::f32_kernel_1x16(xp.add(r * cols + kb), wp, kc, yp.add(r * rows + pc), add);
                                r += 1;
                            }
                        }
                    };
                    // kb > pp > rr: the x k-chunk is reused across all
                    // panels of the tile while each weight panel chunk
                    // stays hot across the rr loop (measured best of the
                    // kb/pp/rr orders; pp-outer variants lost 2-12%).
                    let mut kb = 0usize;
                    while kb < cols {
                        let kc = kc_blk.min(cols - kb);
                        let add = kb > 0;
                        for pp in 0..nfull {
                            let pc = c0 + pp * 16;
                            let wp = pp0.add((pc / 16) * cols * 16 + kb * 16);
                            let mut rr = 0usize;
                            while rr < rm {
                                let gn = 6usize.min(rm - rr);
                                kern(wp, r0 + rr, gn, pc, kb, kc, add);
                                rr += gn;
                            }
                        }
                        kb += kc_blk;
                    }
                    if pcn > 0 {
                        // Partial last 16-col panel: scalar dots over panel columns.
                        let pc = c0 + nfull * 16;
                        let wp = (paddr as *const f32).add((pc / 16) * cols * 16);
                        for tt in r0..r0 + rm {
                            for j in 0..pcn {
                                let mut acc = 0f32;
                                for kk in 0..cols {
                                    let xv = *xp.add(tt * cols + kk);
                                    let wv = *wp.add(kk * 16 + j);
                                    acc += xv * wv;
                                }
                                *yp.add(tt * rows + pc + j) = acc;
                            }
                        }
                    }
                }
            };
            if !assignments.is_empty() {
                for &task in &assignments[idx] {
                    do_task(task);
                }
            } else if dynamic {
                loop {
                    let task = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if task >= total {
                        break;
                    }
                    do_task(task);
                }
            } else {
                let start = total * idx / nt;
                let end = total * (idx + 1) / nt;
                for task in start..end {
                    do_task(task);
                }
            }
        });
    }

    /// Fused per-chunk f32 panel GEMM for quantized matrices with 16-row
    /// panels (all model/draft weights): dequantize one 16x256 block into a
    /// 16 KB L1-resident chunk with the AVX2 transpose and apply it to a
    /// cache-sized token tile. Bit-identical to the old full-panel
    /// `gemm_tile_f32_panel` / resident-panel GEMM for full 16-row panels.
    ///
    /// The previous loop order was panel-outer: every 16-row panel streamed
    /// the whole `[t, cols]` activation matrix again, so for `t >= 512` and
    /// `cols >= 2048` the activation matrix (>L3) was re-read from DRAM once
    /// per panel (e.g. 960 panels x 8 MB for FFN gate+up at t=1022), leaving
    /// the fused f32 panel path memory-bound at ~175 GFLOP/s. We now tile
    /// both tokens (`TB`) and 16-row panels (`PB`), loop `bi` outside the
    /// panel block and keep the token-tile activation slice hot in L2 across
    /// `PB` panels while each panel's output tile stays in L2 across `bi`.
    /// Quantized weights are re-dequantized once per token tile; that is a
    /// tiny stream (0.56 B/weight) compared with the eliminated activation
    /// re-reads. Per output element the ascending-`bi` partial accumulation
    /// order is unchanged, so results stay bit-identical to the old loop.
    fn matmul_f32_panel_fused(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(y.len(), t * self.rows);
        let rows = self.rows;
        let cols = self.cols;
        let npanels = rows / 16;
        let nblk = cols / QK_K;
        // Cache tiling: x slice for one 256-col block is TB*1 KiB, and the
        // panel-block output tile is TB*PB*64 B; the active set (x slice +
        // y tile + 16 KiB weight chunk) fits a core's 256 KiB L2. Larger
        // token tiles amortize repeated weight dequant for long prompts.
        // When the whole activation matrix already fits comfortably in L3
        // (<=3 MiB), keep the original panel-outer loop (TB>=t, PB=1) so
        // small prefills pay no repeated dequant at all. Env overrides are
        // for A/B tuning.
        let (def_tb, def_pb) = if t.saturating_mul(cols) <= (3 << 20) / 4 {
            (t.max(1), 1usize)
        } else if t >= 768 {
            (192usize, 4usize)
        } else if t >= 384 {
            (160, 4)
        } else {
            (128, 8)
        };
        let tb: usize = std::env::var("BRR_F32_PANEL_TB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(def_tb);
        let pb: usize = std::env::var("BRR_F32_PANEL_PB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(def_pb)
            .min(npanels.max(1));
        let npb = npanels.div_ceil(pb).max(1);
        let nt = pool.threads().min(npb).max(1);
        let yaddr = y.as_mut_ptr() as usize;
        let xaddr = x.as_ptr() as usize;
        let stride4 = nblk * Q4_K_PACKED_BYTES;
        let stride6 = nblk * Q6_K_BLOCK_BYTES;
        let mut t0 = 0usize;
        while t0 < t {
            let tlen = tb.min(t - t0);
            pool.run(|idx| {
                if idx >= nt {
                    return;
                }
                let (b0, b1) = split_range(npb, nt, idx);
                let mut chunk = [0f32; 16 * 256];
                DEQUANT_ROWS.with(|cell| {
                    let mut rows_v = cell.borrow_mut();
                    let need = 16 * QK_K;
                    if rows_v.len() < need {
                        rows_v.resize(need, 0.0);
                    }
                    let blk_rows = &mut rows_v[..need];
                    for b in b0..b1 {
                        let p0 = b * pb;
                        let p1 = (p0 + pb).min(npanels);
                        for bi in 0..nblk {
                            let kb = bi * QK_K;
                            let add = bi > 0;
                            for p in p0..p1 {
                                let r0 = p * 16;
                                for j in 0..16 {
                                    let out = &mut blk_rows[j * QK_K..(j + 1) * QK_K];
                                    match &self.data {
                                        MatData::Q4K(w) => {
                                            let off = (r0 + j) * stride4 + bi * Q4_K_PACKED_BYTES;
                                            crate::quant::dequant_q4k_block_opt(&w[off..off + Q4_K_PACKED_BYTES], out);
                                        }
                                        MatData::Q6K(w) => {
                                            let off = (r0 + j) * stride6 + bi * Q6_K_BLOCK_BYTES;
                                            crate::quant::dequant_q6k_block(&w[off..off + Q6_K_BLOCK_BYTES], out);
                                        }
                                        MatData::F32(_) => unreachable!("fused f32 panel path is for quantized mats"),
                                    }
                                }
                                pack_panel16(blk_rows, &mut chunk);
                                unsafe {
                                    let xp = xaddr as *const f32;
                                    let yp = yaddr as *mut f32;
                                    let mut tt = 0usize;
                                    while tt + 6 <= tlen {
                                        avx2::f32_kernel_6x16(
                                            xp.add((t0 + tt) * cols + kb),
                                            cols,
                                            chunk.as_ptr(),
                                            QK_K,
                                            yp.add((t0 + tt) * rows + r0),
                                            rows,
                                            add,
                                        );
                                        tt += 6;
                                    }
                                    while tt < tlen {
                                        avx2::f32_kernel_1x16(
                                            xp.add((t0 + tt) * cols + kb),
                                            chunk.as_ptr(),
                                            QK_K,
                                            yp.add((t0 + tt) * rows + r0),
                                            add,
                                        );
                                        tt += 1;
                                    }
                                }
                            }
                        }
                    }
                });
            });
            t0 += tlen;
        }
    }

    pub fn matmul_f32_panel(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(y.len(), t * self.rows);
        let rows = self.rows;
        let cols = self.cols;
        if rows % 16 == 0
            && cols % QK_K == 0
            && matches!(self.data, MatData::Q4K(_) | MatData::Q6K(_))
            && has_avx2()
        {
            self.matmul_f32_panel_fused(x, t, y, pool);
            return;
        }
        let nblocks = rows.div_ceil(64).max(1);
        let nt = pool.threads().min(nblocks.max(1));
        let yaddr = y.as_mut_ptr() as usize;
        let xaddr = x.as_ptr() as usize;
        pool.run(|idx| {
            if idx >= nt {
                return;
            }
            let (b0, b1) = split_range(nblocks, nt, idx);
            F32_PANEL.with(|cell| {
                let mut panel = cell.borrow_mut();
                let need = 64 * cols;
                if panel.len() < need {
                    panel.resize(need, 0.0);
                }
                for blk in b0..b1 {
                    let r0 = blk * 64;
                    let nr = (r0 + 64).min(rows) - r0;
                    // Dequantize up to 64 rows into 4 local panels (tiled
                    // transpose; partial panels zero rows >= pn).
                    for p in 0..4 {
                        let pr0 = r0 + p * 16;
                        if pr0 >= r0 + nr {
                            break;
                        }
                        let pn = 16usize.min(r0 + nr - pr0);
                        let pptr = unsafe { panel.as_mut_ptr().add(p * cols * 16) };
                        let dst = unsafe { std::slice::from_raw_parts_mut(pptr, cols * 16) };
                        dequant_panel16(self, pr0, pn, cols, dst);
                    }
                    // GEMM: one 16-col panel at a time.
                    for p in 0..4 {
                        let pr0 = r0 + p * 16;
                        if pr0 >= rows {
                            break;
                        }
                        let cn = 16usize.min(rows - pr0);
                        let wp = unsafe { panel.as_ptr().add(p * cols * 16) };
                        // Tile with bounded column count: reuse panel tile
                        // fn but only store cn columns by processing the
                        // full 16-wide kernel into a scratch row when
                        // cn < 16 is NOT safe for the last token row...
                        // Instead: when cn==16 use the fast tile; else use
                        // per-token dot_f32 over the dequantized panel row.
                        if cn == 16 {
                            unsafe {
                                avx2::gemm_tile_f32_panel(
                                    xaddr as *const f32,
                                    cols,
                                    wp,
                                    rows,
                                    yaddr as *mut f32,
                                    0,
                                    t,
                                    pr0,
                                );
                            }
                        } else {
                            for tt in 0..t {
                                for j in 0..cn {
                                    let acc: f32;
                                    let xr = unsafe { std::slice::from_raw_parts((xaddr as *const f32).add(tt * cols), cols) };
                                    let mut prow = vec![0f32; cols];
                                    for kk in 0..cols {
                                        prow[kk] = unsafe { *wp.add(kk * 16 + j) };
                                    }
                                    acc = dot_f32(&prow, xr);
                                    unsafe { *((yaddr as *mut f32).add(tt * rows + pr0 + j)) = acc; }
                                }
                            }
                        }
                    }
                }
            });
        });
    }

    /// Batched matrix multiply: x is `[t, cols]`, y is `[t, rows]` row-major.
    /// y is overwritten.
    /// Fused gate+up 8x8 Q4_K GEMMs with SwiGLU epilogue: writes
    /// `gate_out = silu(gate_matmul) * up_matmul`, bit-identical to
    /// `Mat::matmul_many([gate, up])` followed by `silu_mul(gate_out, up_out)`.
    /// Returns `false` (without touching `gate_out`) when either matrix would
    /// not take the 8x8 Q4_K path; caller then uses the unfused path.
    /// Non-multiple-of-4 t (tail enabled, the default) fuses the
    /// 4-aligned prefix and runs the 1-3 remainder rows through the
    /// unfused dispatch + standalone `silu_mul_par`, exactly like
    /// `matmul_dispatch`'s own tail recursion.
    pub fn matmul_many_gate_silu_mul(gate: &Mat, up: &Mat, x: &[f32], t: usize, gate_out: &mut [f32], pool: &Pool) -> bool {
        if gate.rows != up.rows || gate.cols != up.cols {
            return false;
        }
        assert_eq!(x.len(), t * gate.cols);
        assert_eq!(gate_out.len(), t * gate.rows);
        let tq = gemm8x8_tq(t);
        if !(tq > 0
            && gate.rows % 8 == 0
            && gate.cols % 256 == 0
            && matches!(gate.data, MatData::Q4K(_))
            && matches!(up.data, MatData::Q4K(_))
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8"))
        {
            return false;
        }
        let (Some(wg), Some(wu)) = (gate.w8_with_pool(pool), up.w8_with_pool(pool)) else {
            return false;
        };
        let xq = XQuant::new_gemm8x8(&x[..tq * gate.cols], tq, gate.cols, pool);
        unsafe { matmul_q4k_gemm8x8_silu_pair(pool, wg, wu, &xq.actb, &xq, gate_out.as_mut_ptr() as usize) };
        if tq < t {
            let tail = t - tq;
            let xt = &x[tq * gate.cols..];
            let mut g = vec![0f32; tail * gate.rows];
            let mut u = vec![0f32; tail * up.rows];
            gate.matmul_dispatch(xt, tail, &mut g, pool, gemm8x8_min_t(), false);
            up.matmul_dispatch(xt, tail, &mut u, pool, gemm8x8_min_t(), false);
            silu_mul_par(&mut g, &u, pool);
            gate_out[tq * gate.rows..].copy_from_slice(&g);
        }
        true
    }

    /// Fused RMSNorm + `self.matmul(x, t, y)` for the 8x8 Q4_K GEMM path
    /// only: quantizes `rmsnorm(x) * norm_w` activations on the fly (see
    /// `XQuant::new_gemm8x8_rmsnorm`) instead of materializing the normed
    /// activations first. Returns `false` (without touching `y`) when this
    /// matrix would not take that path; the caller must then materialize
    /// the normed activations and call `self.matmul(...)`. When it returns
    /// `true`, outputs are bit-identical to the unfused pair.
    pub fn matmul_rmsnorm(&self, x: &[f32], norm_w: &[f32], eps: f32, t: usize, y: &mut [f32], pool: &Pool) -> bool {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(norm_w.len(), self.cols);
        assert_eq!(y.len(), t * self.rows);
        let tq = gemm8x8_tq(t);
        if !(tq > 0
            && self.rows % 8 == 0
            && self.cols % 256 == 0
            && matches!(self.data, MatData::Q4K(_))
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8"))
        {
            return false;
        }
        let Some(w8) = self.w8_with_pool(pool) else {
            return false;
        };
        let xq = XQuant::new_gemm8x8_rmsnorm(&x[..tq * self.cols], norm_w, eps, tq, self.cols, pool);
        unsafe { matmul_q4k_gemm8x8(pool, w8, &xq.actb, &xq, tq, &mut y[..tq * self.rows]) };
        if tq < t {
            // 1-3 remainder rows: materialize their normed activations
            // (the caller's own unfused buffer/kernel, same bits) and
            // run the generic dispatch on them.
            let tail = t - tq;
            let mut tmp = vec![0f32; tail * self.cols];
            crate::model::rmsnorm_rows(&x[tq * self.cols..], tail, self.cols, norm_w, eps, &mut tmp);
            self.matmul_dispatch(&tmp, tail, &mut y[tq * self.rows..], pool, gemm8x8_min_t(), false);
        }
        true
    }

    /// Shape/env eligibility predicate shared by [`Mat::matmul_many_rmsnorm`]
    /// and callers that want to skip materializing a pre-norm that the fused
    /// path will recompute from the un-normed input anyway. Pure function of
    /// matrix metadata and `t`; a later `false` from the actual fused call
    /// (e.g. repack memory budget) is safe because callers fall back to the
    /// normal materialize-then-matmul path.
    pub fn matmul_many_rmsnorm_eligible(mats: &[&Mat], cols: usize, t: usize) -> bool {
        gemm8x8_tq(t) > 0
            && mats.len() >= 2
            && cols % 256 == 0
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8")
            && mats.iter().all(|m| m.cols == cols && matches!(m.data, MatData::Q4K(_)) && m.rows % 8 == 0)
    }

    /// Fused RMSNorm + multi-matrix 8x8 Q4_K GEMM over `mats` sharing one
    /// activation input: same contract as `matmul_rmsnorm` for
    /// `Mat::matmul_many`. Returns `false` (without touching any `ys`)
    /// unless every matrix would take the 8x8 Q4_K multi path.
    pub fn matmul_many_rmsnorm(mats: &[&Mat], x: &[f32], norm_w: &[f32], eps: f32, t: usize, ys: &mut [&mut [f32]], pool: &Pool) -> bool {
        assert!(!mats.is_empty() && mats.len() == ys.len());
        let cols = mats[0].cols;
        for (m, y) in mats.iter().zip(ys.iter()) {
            assert_eq!(m.cols, cols);
            assert_eq!(y.len(), t * m.rows);
        }
        assert_eq!(x.len(), t * cols);
        assert_eq!(norm_w.len(), cols);
        let tq = gemm8x8_tq(t);
        if !Mat::matmul_many_rmsnorm_eligible(mats, cols, t) {
            return false;
        }
        let mut ws: Vec<&W8> = Vec::with_capacity(mats.len());
        for m in mats.iter() {
            match m.w8_with_pool(pool) {
                Some(w) => ws.push(w),
                None => return false,
            }
        }
        let xq = XQuant::new_gemm8x8_rmsnorm(&x[..tq * cols], norm_w, eps, tq, cols, pool);
        let yaddrs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
        unsafe { matmul_q4k_gemm8x8_multi(pool, &ws, &yaddrs, &xq, tq) };
        if tq < t {
            let tail = t - tq;
            let mut tmp = vec![0f32; tail * cols];
            crate::model::rmsnorm_rows(&x[tq * cols..], tail, cols, norm_w, eps, &mut tmp);
            for (m, y) in mats.iter().zip(ys.iter_mut()) {
                let rows = m.rows;
                m.matmul_dispatch(&tmp, tail, &mut y[tq * rows..], pool, gemm8x8_min_t(), false);
            }
        }
        true
    }

    /// Fused SwiGLU + `self.matmul(gate, t, y)` for the 8x8 Q4_K GEMM path
    /// only. Returns `false` (without touching `y` or consuming `gate`) when
    /// `self` would not take that path; the caller must then run
    /// `silu_mul_par(gate, up, pool)` followed by `self.matmul(...)`.
    /// When it returns `true`, outputs are bit-identical to the unfused pair.
    pub fn matmul_silu_mul(&self, gate: &[f32], up: &[f32], t: usize, y: &mut [f32], pool: &Pool) -> bool {
        assert_eq!(gate.len(), t * self.cols);
        assert_eq!(up.len(), t * self.cols);
        assert_eq!(y.len(), t * self.rows);
        let tq = gemm8x8_tq(t);
        if !(tq > 0
            && self.rows % 8 == 0
            && self.cols % 256 == 0
            && matches!(self.data, MatData::Q4K(_))
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8"))
        {
            return false;
        }
        let Some(w8) = self.w8_with_pool(pool) else {
            return false;
        };
        let xq = XQuant::new_gemm8x8_silu_mul(&gate[..tq * self.cols], &up[..tq * self.cols], tq, self.cols, pool);
        unsafe { matmul_q4k_gemm8x8(pool, w8, &xq.actb, &xq, tq, &mut y[..tq * self.rows]) };
        if tq < t {
            let tail = t - tq;
            let mut g = gate[tq * self.cols..].to_vec();
            silu_mul_par(&mut g, &up[tq * self.cols..], pool);
            self.matmul_dispatch(&g, tail, &mut y[tq * self.rows..], pool, gemm8x8_min_t(), false);
        }
        true
    }

    pub fn matmul(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        self.matmul_dispatch(x, t, y, pool, gemm8x8_min_t(), false)
    }

    /// Batched-decode matmul entry: same numerics as `matmul` on each path,
    /// but dispatches eligible Q4_K matrices to the 8x8 GEMM from
    /// `batch_gemm8x8_min_t()` tokens up (with an exact-size tail via the
    /// generic kernels for non-multiple-of-4 batch sizes >= 12).
    pub fn matmul_batch(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool) {
        self.matmul_dispatch(x, t, y, pool, batch_gemm8x8_min_t(), true)
    }

    fn matmul_dispatch(&self, x: &[f32], t: usize, y: &mut [f32], pool: &Pool, min_w8: usize, split_w8_tail: bool) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(y.len(), t * self.rows);
        if t == 1 {
            self.matvec(x, y, pool);
            return;
        }
        // 8x8-repacked int8 GEMM (Q4_K): epi16 accumulation across
        // sub-blocks, activation vectors reused across 8 weight rows.
        let tq = t & !3;
        let force_small_build = std::env::var_os("BRR_BATCH_GEMM8X8_MIN_T").is_some();
        let t8 = if split_w8_tail {
            // Batched-decode path: W8 from batch_gemm8x8_min_t(); at t=8 only
            // when already built/forced, lazy build from 12; 4-aligned prefix
            // for odd batches >= 12.
            let use_w8 = (t >= min_w8
                && t % 4 == 0
                && (t >= 12 || force_small_build || self.w8_ready()))
                || (tq >= min_w8 && t >= 12 && tq >= 4);
            if use_w8 { tq } else { 0 }
        } else {
            gemm8x8_tq(t)
        };
        if matches!(self.data, MatData::Q4K(_))
            && t8 > 0
            && self.rows % 8 == 0
            && self.cols % 256 == 0
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8")
        {
            if let Some(w8) = self.w8_with_pool(pool) {
                let cols = self.cols;
                let rows = self.rows;
                if t8 == t {
                    let xq = XQuant::new_gemm8x8(x, t, cols, pool);
                    unsafe { matmul_q4k_gemm8x8(pool, w8, &xq.actb, &xq, t, y) };
                    return;
                }
                let (x8, xtail) = x.split_at(t8 * cols);
                let (y8, ytail) = y.split_at_mut(t8 * rows);
                let xq = XQuant::new_gemm8x8(x8, t8, cols, pool);
                unsafe { matmul_q4k_gemm8x8(pool, w8, &xq.actb, &xq, t8, y8) };
                self.matmul_dispatch(xtail, t - t8, ytail, pool, min_w8, split_w8_tail);
                return;
            }
        }
        // Repacked W6 int8 GEMM (Q6_K): 8 rows x 4 tokens, integer dot
        // math identical to the per-row int8 kernel (scales folded into
        // the integer epilogue). Remainder tokens (t % 4) recurse into
        // the exact-size small-t paths below.
        if matches!(self.data, MatData::Q6K(_))
            && has_avx2()
            && w6_enabled()
            && t >= gemm6_min_t()
            && t < gemm6_max_t()
            // Very large mats (LM head, 262M weights): the one-time repack
            // only amortizes at larger t; small-t calls keep the per-row
            // int8 kernel (no build) instead of paying seconds to build.
            && (self.rows * self.cols <= (64 << 20) || t >= 8)
        {
            let tq = t & !3;
            if tq >= 4 && tq >= gemm6_min_t() {
                if let Some(w6) = self.w6_with_pool(pool) {
                    let cols = self.cols;
                    let rows = self.rows;
                    let (y1, y2) = y.split_at_mut(tq * rows);
                    let xq = XQuant::new_gemm6(&x[..tq * cols], tq, cols, pool);
                    unsafe { matmul_q6k_gemm8x4(pool, w6, &xq.actb6, &xq, tq, y1) };
                    if t > tq {
                        self.matmul(&x[tq * cols..], t - tq, y2, pool);
                    }
                    return;
                }
            }
        }
        // Bit-exact repacked Q6_K GEMM: pre-unpacked 8-row tiles that
        // replicate the generic multi-token int8 kernel's arithmetic
        // bit-for-bit (see tile_8x1_q6e). Restricted to the token range
        // where the baseline dispatch uses that generic kernel (below
        // the fp32-panel thresholds), so default outputs are unchanged;
        // at/above those thresholds the panel paths below still apply.
        // Remainder tokens (t % 4) recurse into the exact small-t paths.
        // Small-t exact-multiple gate (wave-4): at t=4/8 the bit-exact
        // Q6E tile covers every token with no generic tail re-read of
        // all weights, which measured faster than the 1-row nt kernel
        // in streaming microbenches; at t=5..7 the tail re-read makes
        // Q6E slower (wave-3: +4% layers at t=5), so those stay on the
        // generic kernels. The repack build is gated behind a global
        // call counter (see Q6E_SMALLT_CALLS) so one-shot prompts
        // never pay it. Outputs are bit-identical either way.
        let q6e_smallt = matches!(self.data, MatData::Q6K(_))
            && (t == 4 || t == 8)
            && self.rows % 8 == 0
            && self.cols % 256 == 0
            && self.rows * self.cols <= (64 << 20)
            && !f32_gemm_enabled(t, true);
        let q6e_ok = q6e_enabled()
            && (self.q6_exact_eligible(t)
                || (q6e_smallt
                    && Q6E_SMALLT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        >= Q6E_SMALLT_MIN_CALLS));
        if matches!(self.data, MatData::Q6K(_)) && has_avx2() && q6e_ok {
            let tq = t & !3;
            if tq >= q6e_min_t() || q6e_smallt {
                if let Some(w6e) = self.q6e_with_pool(pool) {
                    let cols = self.cols;
                    let rows = self.rows;
                    let (y1, y2) = y.split_at_mut(tq * rows);
                    let xq = XQuant::new_q6e(&x[..tq * cols], tq, cols, pool);
                    unsafe { matmul_q6k_exact(pool, w6e, &xq, tq, y1) };
                    if t > tq {
                        self.matmul(&x[tq * cols..], t - tq, y2, pool);
                    }
                    return;
                }
            }
        }
        // Large-t prefill/verify batches: resident fp32 panel GEMM when
        // built (built lazily on first large-t use; ~4 bytes/weight RAM),
        // else per-call dequantized-panel GEMM.
        if t >= self.panel_min_t()
            && matches!(self.data, MatData::Q4K(_) | MatData::Q6K(_))
            && has_avx2()
            && self.panel_with_pool(pool).is_some()
        {
            self.matmul_f32_prebuilt(x, t, y, pool);
            return;
        }
        if !env_on("BRR_NO_PANELS")
            && f32_gemm_enabled(t, matches!(self.data, MatData::Q4K(_) | MatData::Q6K(_)))
        {
            self.matmul_f32_panel(x, t, y, pool);
            return;
        }
        let rows = self.rows;
        let nthreads = pool.threads().min(rows.max(1));
        let yaddr = y.as_mut_ptr() as usize;
        // Pre-quantize activations for the int8 path (actb unused here).
        let need32 = self.need32();
        let need16 = self.need16();
        let run = |xqr: Option<&XQuant>| {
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
        };
        if need32 || need16 {
            let xq = XQuant::new_no_actb_par(x, t, self.cols, need32, need16, pool);
            run(Some(&xq));
        } else {
            run(None);
        }
    }

    /// Whether the bit-exact repacked Q6_K GEMM applies at token count
    /// `t`: Q6_K data, AVX2, shape guards for the repack, and `t` in the
    /// range where the baseline dispatch uses the generic multi-token
    /// int8 rows kernel (below both fp32-panel thresholds). The huge
    /// LM-head-sized mats are excluded (repack would not amortize).
    fn q6_exact_eligible(&self, t: usize) -> bool {
        matches!(self.data, MatData::Q6K(_))
            && has_avx2()
            && q6e_enabled()
            && t >= q6e_min_t()
            && t < self.panel_min_t()
            && !f32_gemm_enabled(t, true)
            && self.rows % 8 == 0
            && self.cols % 256 == 0
            && self.rows * self.cols <= (64 << 20)
    }

    /// Whether `matmul` will dispatch to one of its own fast paths (Q4_K
    /// 8x8 GEMM, Q6_K W6 GEMM, resident fp32 panel, or f32 panel) instead
    /// of the generic multi-token int8 rows. Used by `matmul_many` to keep
    /// fast paths per-matrix while sharing one XQuant across the rest.
    fn uses_own_matmul_fast_path(&self, t: usize, min_w8: usize) -> bool {
        if !has_avx2() {
            return false;
        }
        match &self.data {
            MatData::Q4K(_) => {
                let t8_ok = if t % 4 == 0 {
                    t >= min_w8
                } else {
                    min_w8 == gemm8x8_min_t() && gemm8x8_tq(t) > 0
                };
                if t8_ok
                    && self.rows % 8 == 0
                    && self.cols % 256 == 0
                    && !env_on("BRR_NO_GEMM8X8")
                    && !env_on("BRR_NO_PANELS")
                {
                    return true;
                }
            }
            MatData::Q6K(_) => {
                // Bit-exact repack: delegate to matmul()'s own dispatch
                // (same quantized activations, bit-identical outputs).
                if self.q6_exact_eligible(t) && !w6_enabled() {
                    return true;
                }
                let tq = t & !3;
                if w6_enabled()
                    && !env_on("BRR_NO_PANELS")
                    && self.rows % 8 == 0
                    && self.cols % 256 == 0
                    && t >= gemm6_min_t()
                    && t < gemm6_max_t()
                    && (self.rows * self.cols <= (64 << 20) || t >= 8)
                    && tq >= 4
                    && tq >= gemm6_min_t()
                {
                    return true;
                }
            }
            _ => return false,
        }
        if matches!(self.data, MatData::Q4K(_) | MatData::Q6K(_)) {
            if t >= self.panel_min_t() && !env_on("BRR_NO_PANELS") {
                return true;
            }
            if !env_on("BRR_NO_PANELS") && f32_gemm_enabled(t, true) {
                return true;
            }
        }
        false
    }

    /// Batched matmul for several matrices sharing one activation input:
    /// quantizes `x` once and issues a single pool region (one barrier)
    /// instead of one XQuant + barrier per matrix. `ys[i]` must be
    /// `[t, mats[i].rows]`. All matrices must share `cols`.
    pub fn matmul_many(mats: &[&Mat], x: &[f32], t: usize, ys: &mut [&mut [f32]], pool: &Pool) {
        Self::matmul_many_dispatch(mats, x, t, ys, pool, gemm8x8_min_t(), false);
    }

    /// Batched-decode multi-matmul: uses the Q4_K 8x8 GEMM from
    /// `batch_gemm8x8_min_t()` tokens. For batch sizes not divisible by 4
    /// each matrix falls back to `matmul_batch` (W8 on the 4-aligned prefix,
    /// exact generic kernels on the 1-3 row tail) instead of sharing one
    /// XQuant across matrices, only for the odd-sized steps.
    pub fn matmul_many_batch(mats: &[&Mat], x: &[f32], t: usize, ys: &mut [&mut [f32]], pool: &Pool) {
        let min_w8 = batch_gemm8x8_min_t();
        if t >= min_w8 && t % 4 != 0 && t >= 12 && has_avx2() && !env_on("BRR_NO_GEMM8X8") {
            for (m, y) in mats.iter().zip(ys.iter_mut()) {
                assert_eq!(m.cols, mats[0].cols);
                m.matmul_batch(x, t, y, pool);
            }
            return;
        }
        Self::matmul_many_dispatch(mats, x, t, ys, pool, min_w8, true);
    }

    fn matmul_many_dispatch(mats: &[&Mat], x: &[f32], t: usize, ys: &mut [&mut [f32]], pool: &Pool, min_w8: usize, batch_path: bool) {
        assert!(!mats.is_empty() && mats.len() == ys.len());
        let cols = mats[0].cols;
        for (m, y) in mats.iter().zip(ys.iter()) {
            assert_eq!(m.cols, cols);
            assert_eq!(y.len(), t * m.rows);
        }
        assert_eq!(x.len(), t * cols);
        // Fused multi-matrix 8x8 Q4_K GEMM: share one XQuant + ActB build and
        // one pool region across all eligible matrices (e.g. FFN gate+up,
        // QKV+attention gate). Outputs identical to per-matrix matmul.
        let t8 = if batch_path {
            if t >= min_w8 && t % 4 == 0 { t } else { 0 }
        } else {
            gemm8x8_tq(t)
        };
        if t8 > 0
            && has_avx2()
            && !env_on("BRR_NO_GEMM8X8")
        {
            let mut elig: Vec<(usize, &W8)> = Vec::new();
            let allow_build = !batch_path
                || t >= 12
                || std::env::var_os("BRR_BATCH_GEMM8X8_MIN_T").is_some();
            for (mi, m) in mats.iter().enumerate() {
                if matches!(m.data, MatData::Q4K(_))
                    && m.rows % 8 == 0
                    && m.cols % 256 == 0
                    && (allow_build || m.w8_ready())
                {
                    if let Some(w) = m.w8_with_pool(pool) {
                        elig.push((mi, w));
                    }
                }
            }
            if elig.len() >= 2 {
                let (x8, xtail) = x.split_at(t8 * cols);
                let xq = XQuant::new_gemm8x8(x8, t8, cols, pool);
                let ws: Vec<&W8> = elig.iter().map(|&(_, w)| w).collect();
                let yaddrs: Vec<usize> = elig.iter().map(|&(mi, _)| ys[mi].as_mut_ptr() as usize).collect();
                unsafe { matmul_q4k_gemm8x8_multi(pool, &ws, &yaddrs, &xq, t8) };
                let all = elig.len() == mats.len() && t8 == t;
                if all {
                    return;
                }
                for (mi, m) in mats.iter().enumerate() {
                    if elig.iter().any(|&(ei, _)| ei == mi) {
                        if t8 < t {
                            let rows = m.rows;
                            m.matmul_dispatch(xtail, t - t8, &mut ys[mi][t8 * rows..], pool, min_w8, batch_path);
                        }
                    } else {
                        m.matmul_dispatch(x, t, ys[mi], pool, min_w8, batch_path);
                    }
                }
                return;
            }
        }
        if t >= 128
            && !env_on("BRR_NO_F32GEMM")
            && mats.iter().all(|m| matches!(m.data, MatData::Q4K(_) | MatData::Q6K(_)))
            && has_avx2()
        {
            // Keep each matrix's own fast path (Q6_K W6 GEMM, Q4_K 8x8 GEMM,
            // resident/f32 panel) while sharing one XQuant + pool region for
            // the remaining generic int8 matrices. Previously every matrix
            // at t>=128 built its own XQuant even when none used it.
            let mut slow: Vec<usize> = Vec::with_capacity(mats.len());
            for (mi, m) in mats.iter().enumerate() {
                if m.uses_own_matmul_fast_path(t, min_w8) {
                    m.matmul_dispatch(x, t, ys[mi], pool, min_w8, batch_path);
                } else {
                    slow.push(mi);
                }
            }
            if slow.is_empty() {
                return;
            }
            let need32 = slow.iter().any(|&mi| mats[mi].need32());
            let need16 = slow.iter().any(|&mi| mats[mi].need16());
            let yaddrs: Vec<usize> = slow.iter().map(|&mi| ys[mi].as_mut_ptr() as usize).collect();
            let nt_global = pool.threads();
            let run = |xqr: Option<&XQuant>| {
                pool.run(|idx| {
                    for (k, &mi) in slow.iter().enumerate() {
                        let mat = mats[mi];
                        let rows = mat.rows;
                        let nt = nt_global.min(rows.max(1));
                        if idx >= nt {
                            continue;
                        }
                        let (r0, r1) = split_range(rows, nt, idx);
                        let yp = yaddrs[k] as *mut f32;
                        unsafe {
                            mat.matmul_rows(x, xqr, t, yp, r0, r1);
                        }
                    }
                });
            };
            if need32 || need16 {
                let xq = XQuant::new_no_actb_par(x, t, cols, need32, need16, pool);
                run(Some(&xq));
            } else {
                run(None);
            }
            return;
        }
        let need32 = mats.iter().any(|m| m.need32());
        let need16 = mats.iter().any(|m| m.need16());
        let yaddrs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
        let nt_global = pool.threads();
        let run = |xqr: Option<&XQuant>| {
            pool.run(|idx| {
                for (mi, mat) in mats.iter().enumerate() {
                    let rows = mat.rows;
                    let nt = nt_global.min(rows.max(1));
                    if idx >= nt {
                        continue;
                    }
                    let (r0, r1) = split_range(rows, nt, idx);
                    let yp = yaddrs[mi] as *mut f32;
                    unsafe {
                        mat.matmul_rows(x, xqr, t, yp, r0, r1);
                    }
                }
            });
        };
        if need32 || need16 {
            let xq = XQuant::new_no_actb_par(x, t, cols, need32, need16, pool);
            run(Some(&xq));
        } else {
            run(None);
        }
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
                let stride = cols / QK_K * Q4_K_PACKED_BYTES;
                let xq = _xq.expect("quantized activations required");
                if cfg!(target_arch = "x86_64") && has_avx2() && t > 1 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        // Cache-blocked: keep a row panel's packed weights and an 8-token
                        // activation tile resident in L1/L2 while streaming outputs.
                        let x_tile = 8 * cols;
                        let budget = 176 * 1024usize;
                        let rb_max = ((budget.saturating_sub(x_tile) / stride).max(4) / 4 * 4).min(64);
                        let mut rb = r0;
                        while rb < r1 {
                            let nr = rb_max.min(r1 - rb);
                            let mut tt = 0usize;
                            while tt < t {
                                // Tail tiles use exact-size kernels so odd t
                                // (e.g. t=6,10 verify) does not pay padded-row
                                // compute in the 8-token kernel.
                                let rem = t - tt;
                                let nt = if rem >= 8 { 8 } else if rem == 7 { 7 } else if rem == 6 { 6 } else if rem == 5 { 5 } else if rem >= 4 { 4 } else if rem == 3 { 3 } else if rem >= 2 { 2 } else { 1 };
                                for r in rb..rb + nr {
                                    let row = &w[r * stride..(r + 1) * stride];
                                    match nt {
                                        8 => {
                                            let mut out = [0f32; 8];
                                            avx2::dot_q4k_row_q8_8t(row, xq, tt, &mut out);
                                            for k in 0..8 {
                                                *yp.add((tt + k) * rows + r) = out[k];
                                            }
                                        }
                                        7 | 6 | 5 | 3 => {
                                            let mut out = [0f32; 8];
                                            match nt {
                                                7 => avx2::dot_q4k_row_q8_nt::<7>(row, xq, tt, &mut out),
                                                6 => avx2::dot_q4k_row_q8_nt::<6>(row, xq, tt, &mut out),
                                                5 => avx2::dot_q4k_row_q8_nt::<5>(row, xq, tt, &mut out),
                                                _ => avx2::dot_q4k_row_q8_nt::<3>(row, xq, tt, &mut out),
                                            }
                                            for k in 0..nt {
                                                *yp.add((tt + k) * rows + r) = out[k];
                                            }
                                        }
                                        4 => {
                                            let mut out = [0f32; 4];
                                            avx2::dot_q4k_row_q8_4t(row, xq, tt, &mut out);
                                            for k in 0..4 {
                                                *yp.add((tt + k) * rows + r) = out[k];
                                            }
                                        }
                                        2 => {
                                            let mut out = [0f32; 2];
                                            avx2::dot_q4k_row_q8_2t(row, xq, tt, &mut out);
                                            for k in 0..2 {
                                                *yp.add((tt + k) * rows + r) = out[k];
                                            }
                                        }
                                        _ => {
                                            *yp.add(tt * rows + r) = dot_q4k_row_q8(row, xq, tt);
                                        }
                                    }
                                }
                                tt += nt;
                            }
                            rb += nr;
                        }
                        return;
                    }
                }
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    for tt in 0..t {
                        *yp.add(tt * rows + r) = dot_q4k_row_q8(row, xq, tt);
                    }
                }
            }
            MatData::Q6K(w) => {
                let stride = cols / QK_K * Q6_K_BLOCK_BYTES;
                let xq = _xq.expect("quantized activations required");
                if cfg!(target_arch = "x86_64") && has_avx2() && t > 1 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        // Cache-blocked fused kernel: each weight row is unpacked
                        // once and applied to 8 tokens at a time. Tails
                        // smaller than 8 tokens use exact-size nt kernels
                        // (one unpack pass) instead of padded 8t tiles.
                        let x_tile = 8 * cols;
                        let budget = 176 * 1024usize;
                        let rb_max = ((budget.saturating_sub(x_tile) / stride).max(4) / 4 * 4).min(64);
                        let mut rb = r0;
                        while rb < r1 {
                            let nr = rb_max.min(r1 - rb);
                            let mut tt = 0usize;
                            while tt < t {
                                let rem = t - tt;
                                if rem >= 8 {
                                    for r in rb..rb + nr {
                                        let row = &w[r * stride..(r + 1) * stride];
                                        let mut out = [0f32; 8];
                                        avx2::dot_q6k_row_q8_8t(row, xq, tt, &mut out);
                                        for k in 0..8 {
                                            *yp.add((tt + k) * rows + r) = out[k];
                                        }
                                    }
                                    tt += 8;
                                } else if rem == 1 {
                                    for r in rb..rb + nr {
                                        let row = &w[r * stride..(r + 1) * stride];
                                        *yp.add(tt * rows + r) = dot_q6k_row_q8(row, xq, tt);
                                    }
                                    tt += 1;
                                } else {
                                    for r in rb..rb + nr {
                                        let row = &w[r * stride..(r + 1) * stride];
                                        let mut out = [0f32; 8];
                                        match rem {
                                            7 => avx2::dot_q6k_row_q8_nt::<7>(row, xq, tt, &mut out),
                                            6 => avx2::dot_q6k_row_q8_nt::<6>(row, xq, tt, &mut out),
                                            5 => avx2::dot_q6k_row_q8_nt::<5>(row, xq, tt, &mut out),
                                            4 => avx2::dot_q6k_row_q8_nt::<4>(row, xq, tt, &mut out),
                                            3 => avx2::dot_q6k_row_q8_nt::<3>(row, xq, tt, &mut out),
                                            _ => avx2::dot_q6k_row_q8_nt::<2>(row, xq, tt, &mut out),
                                        }
                                        for k in 0..rem {
                                            *yp.add((tt + k) * rows + r) = out[k];
                                        }
                                    }
                                    tt += rem;
                                }
                            }
                            rb += nr;
                        }
                        return;
                    }
                }
                let x_tile = 8 * cols;
                let budget = 176 * 1024usize;
                let rb_max = ((budget.saturating_sub(x_tile) / stride).max(4) / 4 * 4).min(64);
                let mut rb = r0;
                while rb < r1 {
                    let nr = rb_max.min(r1 - rb);
                    let mut tt = 0usize;
                    while tt < t {
                        let nt = (t - tt).min(8);
                        for r in rb..rb + nr {
                            let row = &w[r * stride..(r + 1) * stride];
                            for k in 0..nt {
                                let v = if cfg!(target_arch = "x86_64") && has_avx2() {
                                    #[cfg(target_arch = "x86_64")]
                                    {
                                        avx2::dot_q6k_row_q8(row, xq, tt + k)
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    {
                                        dot_q6k_row_q8(row, xq, tt + k)
                                    }
                                } else {
                                    dot_q6k_row_q8(row, xq, tt + k)
                                };
                                *yp.add((tt + k) * rows + r) = v;
                            }
                        }
                        tt += 8;
                    }
                    rb += nr;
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
        let cols = row.len() / Q4_K_PACKED_BYTES * QK_K;
        let xbase = ti * cols;
        let ng = cols / 32;
        let mut total = 0f32;
        for (b, block) in row.chunks_exact(Q4_K_PACKED_BYTES).enumerate() {
            let (scales, mins) = q4k_scale_min(block);
            let qs = &block[16..144];
            for j in 0..8 {
                let g = b * 8 + j;
                let sc = scales[j];
                let mn = mins[j];
                let gb = &qs[j * 16..j * 16 + 16];
                let xg = &xq.q32[xbase + g * 32..xbase + g * 32 + 32];
                let mut d = 0i32;
                for i in 0..16 {
                    d += (gb[i] & 0x0f) as i32 * xg[i] as i32;
                    d += (gb[i] >> 4) as i32 * xg[i + 16] as i32;
                }
                total += sc * xq.s32[ti * ng + g] * d as f32 - mn * xq.sum32[ti * ng + g];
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
#[doc(hidden)]
pub mod avx2 {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hmax256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let mut x = _mm_max_ps(_mm256_castps256_ps128(v), hi);
        x = _mm_max_ps(x, _mm_movehl_ps(x, x));
        x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 0x55));
        _mm_cvtss_f32(x)
    }

    /// Vectorized exp(x) for 8 f32 lanes. Degree-5 exp2 polynomial on
    /// [-0.5, 0.5] with exact power-of-two scaling; max relative error ~2e-6
    /// for x in [-87, 87]; larger |x| saturates (exp under/overflows to a
    /// finite extreme instead of 0/inf).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let c5 = _mm256_set1_ps(0.00133335581);
        let c4 = _mm256_set1_ps(0.00961812911);
        let c3 = _mm256_set1_ps(0.05550410866);
        let c2 = _mm256_set1_ps(0.24022650696);
        let c1 = _mm256_set1_ps(0.69314718056);
        let one = _mm256_set1_ps(1.0);
        let lo = _mm256_set1_ps(-126.0);
        let hi = _mm256_set1_ps(127.0);
        let y = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, log2e), lo), hi);
        let n_i = _mm256_round_ps::<{_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC}>(y);
        let r = _mm256_sub_ps(y, n_i);
        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, one);
        let ni = _mm256_cvtps_epi32(n_i);
        let bits = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
        _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
    }

    /// `exp_ps_avx2` specialized for `x <= 0` (softmax arguments `score - max`):
    /// identical polynomial and lane-wise arithmetic, with two bit-identical
    /// simplifications. (1) The upper clamp `min(y, 127)` is dropped: for
    /// finite `x <= 0`, `y = x * log2e <= 0` so the clamp is the identity;
    /// for `x = -inf` the lower clamp already yields -126 before the upper
    /// clamp would run; for a NaN lane `_mm256_max_ps(NaN, -126)` returns
    /// the second operand (-126), again making it a no-op. (2) The integer
    /// part is produced directly by `_mm256_cvtps_epi32(y)` (reusing it for
    /// the power-of-two bits and, via `_mm256_cvtepi32_ps`, for `r = y - n`)
    /// instead of `round_ps` + a second convert: on the clamped range
    /// `y in [-126, 0]` cvtps rounds nearest-even (the default MXCSR mode
    /// this codebase relies on throughout, e.g. activation quantization),
    /// exactly like `round_ps` with TO_NEAREST_INT, and the int->float
    /// back-convert is exact, so `n` and `r` are bit-identical. One
    /// instruction and one constant register fewer per vector than (1)
    /// alone, two fewer than `exp_ps_avx2`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps_avx2_nonpos(x: __m256) -> __m256 {
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let c5 = _mm256_set1_ps(0.00133335581);
        let c4 = _mm256_set1_ps(0.00961812911);
        let c3 = _mm256_set1_ps(0.05550410866);
        let c2 = _mm256_set1_ps(0.24022650696);
        let c1 = _mm256_set1_ps(0.69314718056);
        let one = _mm256_set1_ps(1.0);
        let lo = _mm256_set1_ps(-126.0);
        let y = _mm256_max_ps(_mm256_mul_ps(x, log2e), lo);
        let ni = _mm256_cvtps_epi32(y);
        let r = _mm256_sub_ps(y, _mm256_cvtepi32_ps(ni));
        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, one);
        let bits = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
        _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
    }

    /// Softmax over a slice in place: max-subtract, vectorized exp, normalize.
    /// Degenerate inputs (non-finite max) fall back to the scalar formula so
    /// NaN/-inf propagation matches the scalar reference exactly.
    ///
    /// Exactness: the max reduction uses four accumulators combined as
    /// `max(max(v0, v1), max(v2, v3))` over consecutive 32-element blocks.
    /// Max is associative for finite values, and with `_mm256_max_ps`
    /// returning its second operand on NaN the combine order also preserves
    /// the original single-accumulator NaN behavior lane-wise (a NaN lane
    /// survives iff it sits in the chronologically last vector, exactly as
    /// before). The exp sum keeps the original single `vsum` accumulator
    /// and add order, and the tail/normalize arithmetic is unchanged, so
    /// outputs are bit-identical to the previous implementation.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_inplace_avx2(v: &mut [f32]) {
        let n = v.len();
        if n == 0 {
            return;
        }
        let p = v.as_mut_ptr();
        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let (mut v0, mut v1, mut v2, mut v3) = (neg_inf, neg_inf, neg_inf, neg_inf);
        let mut j = 0usize;
        while j + 32 <= n {
            v0 = _mm256_max_ps(v0, _mm256_loadu_ps(p.add(j)));
            v1 = _mm256_max_ps(v1, _mm256_loadu_ps(p.add(j + 8)));
            v2 = _mm256_max_ps(v2, _mm256_loadu_ps(p.add(j + 16)));
            v3 = _mm256_max_ps(v3, _mm256_loadu_ps(p.add(j + 24)));
            j += 32;
        }
        let mut vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        while j + 8 <= n {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p.add(j)));
            j += 8;
        }
        let mut mx = hmax256(vmax);
        while j < n {
            mx = mx.max(*p.add(j));
            j += 1;
        }
        if !mx.is_finite() {
            // Scalar fallback (all -inf / NaN / +inf max).
            let mut s = 0f32;
            for x in v.iter_mut() {
                let e = (*x - mx).exp();
                *x = e;
                s += e;
            }
            let inv = 1.0 / s;
            for x in v.iter_mut() {
                *x *= inv;
            }
            return;
        }
        let vmx = _mm256_set1_ps(mx);
        let mut vsum = _mm256_setzero_ps();
        j = 0;
        while j + 8 <= n {
            let e = exp_ps_avx2_nonpos(_mm256_sub_ps(_mm256_loadu_ps(p.add(j)), vmx));
            _mm256_storeu_ps(p.add(j), e);
            vsum = _mm256_add_ps(vsum, e);
            j += 8;
        }
        let mut sum = hsum256(vsum);
        while j < n {
            let e = (*p.add(j) - mx).exp();
            *p.add(j) = e;
            sum += e;
            j += 1;
        }
        let vinv = _mm256_set1_ps(1.0 / sum);
        j = 0;
        while j + 8 <= n {
            _mm256_storeu_ps(p.add(j), _mm256_mul_ps(_mm256_loadu_ps(p.add(j)), vinv));
            j += 8;
        }
        while j < n {
            *p.add(j) = *p.add(j) * (1.0 / sum);
            j += 1;
        }
    }

    /// One 8-lane SwiGLU step: `(gv * uv) / (1 + exp(-gv))` with the exact
    /// [`exp_ps_avx2`] polynomial and IEEE division rounding of the original
    /// scalar-lane loop. Scheduling several steps per iteration (below) only
    /// reorders independent lanes, so results are bit-identical.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul_step_avx2(gv: __m256, uv: __m256) -> __m256 {
        let ex = exp_ps_avx2(_mm256_sub_ps(_mm256_setzero_ps(), gv));
        _mm256_div_ps(_mm256_mul_ps(gv, uv), _mm256_add_ps(_mm256_set1_ps(1.0), ex))
    }

    /// Vectorized exp(-x) based SwiGLU.
    ///
    /// Wave-4 standalone pass: 4 independent 8-lane steps per iteration
    /// (32 elements) for instruction-level parallelism. Every lane computes
    /// exactly the original [`silu_mul_step_avx2`] expression and the scalar
    /// tail below is unchanged, so output is bit-identical to the previous
    /// one-lane-at-a-time loop (see `silu_mul_avx2_bit_exact` test).
    /// Software prefetch, non-temporal stores, and magic/cvt rounding
    /// variants of the exp were measured and rejected (see README wave-4
    /// note): prefetch helped only the isolated DRAM-streaming microbench
    /// and did not reproduce in the model's interleaved profile.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32]) {
        let n = gate.len();
        let gp = gate.as_mut_ptr();
        let upp = up.as_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let g0 = _mm256_loadu_ps(gp.add(i));
            let g1 = _mm256_loadu_ps(gp.add(i + 8));
            let g2 = _mm256_loadu_ps(gp.add(i + 16));
            let g3 = _mm256_loadu_ps(gp.add(i + 24));
            let u0 = _mm256_loadu_ps(upp.add(i));
            let u1 = _mm256_loadu_ps(upp.add(i + 8));
            let u2v = _mm256_loadu_ps(upp.add(i + 16));
            let u3 = _mm256_loadu_ps(upp.add(i + 24));
            let r0 = silu_mul_step_avx2(g0, u0);
            let r1 = silu_mul_step_avx2(g1, u1);
            let r2 = silu_mul_step_avx2(g2, u2v);
            let r3 = silu_mul_step_avx2(g3, u3);
            _mm256_storeu_ps(gp.add(i), r0);
            _mm256_storeu_ps(gp.add(i + 8), r1);
            _mm256_storeu_ps(gp.add(i + 16), r2);
            _mm256_storeu_ps(gp.add(i + 24), r3);
            i += 32;
        }
        while i + 8 <= n {
            let gv = _mm256_loadu_ps(gp.add(i));
            let uv = _mm256_loadu_ps(upp.add(i));
            let res = silu_mul_step_avx2(gv, uv);
            _mm256_storeu_ps(gp.add(i), res);
            i += 8;
        }
        while i < n {
            let g = *gp.add(i);
            *gp.add(i) = (g / (1.0 + (-g).exp())) * *upp.add(i);
            i += 1;
        }
    }

    /// Decode a packed 144-byte Q4_K header into 8 f32 scales and 8 f32 mins.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn q4k_header_f32(block: *const u8) -> (__m256, __m256) {
        let h = _mm_loadu_si128(block as *const __m128i);
        // q0..q11 in low 12 bytes
        let q = _mm_shuffle_epi8(
            h,
            _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1),
        );
        let hi2 = _mm_and_si128(_mm_srli_epi16(q, 6), _mm_set1_epi8(3));
        // scales: j<4 -> q[j] & 63; j>=4 -> (q[j+4] & 15) | ((q[j-4] >> 6) << 4)
        let sc_g = _mm_shuffle_epi8(q, _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1));
        let sc_mask = _mm_setr_epi8(0x3f, 0x3f, 0x3f, 0x3f, 0x0f, 0x0f, 0x0f, 0x0f, 0, 0, 0, 0, 0, 0, 0, 0);
        let ex_sc = _mm_shuffle_epi8(hi2, _mm_setr_epi8(-1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1));
        let ex_sc4 = _mm_and_si128(_mm_slli_epi16(ex_sc, 4), _mm_set1_epi8(0x30));
        let sc_bytes = _mm_or_si128(_mm_and_si128(sc_g, sc_mask), ex_sc4);
        // mins: j<4 -> q[j+4] & 63; j>=4 -> (q[j+4] >> 4) | ((q[j] >> 6) << 4)
        let mn_lo = _mm_and_si128(
            _mm_shuffle_epi8(q, _mm_setr_epi8(4, 5, 6, 7, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1)),
            _mm_setr_epi8(0x3f, 0x3f, 0x3f, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        );
        // j>=4: high nibble of q[8..11] = (q >> 4) & 0x0f
        let q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0f));
        let mn_hi = _mm_shuffle_epi8(q_hi, _mm_setr_epi8(-1, -1, -1, -1, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1));
        let ex_mn = _mm_shuffle_epi8(hi2, _mm_setr_epi8(-1, -1, -1, -1, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1));
        let ex_mn4 = _mm_and_si128(_mm_slli_epi16(ex_mn, 4), _mm_set1_epi8(0x30));
        let mn_bytes = _mm_or_si128(_mm_or_si128(mn_lo, mn_hi), ex_mn4);
        // d, dmin are the first two f16 values
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128((block as *const u32).read_unaligned() as i32));
        let d = _mm_shuffle_ps(dm, dm, 0x00);
        let dmin = _mm_shuffle_ps(dm, dm, 0x55);
        let d8 = _mm256_insertf128_ps(_mm256_castps128_ps256(d), d, 1);
        let dm8 = _mm256_insertf128_ps(_mm256_castps128_ps256(dmin), dmin, 1);
        let sc_i = _mm256_cvtepu8_epi32(sc_bytes);
        let mn_i = _mm256_cvtepu8_epi32(mn_bytes);
        let scales = _mm256_mul_ps(_mm256_cvtepi32_ps(sc_i), d8);
        let mins = _mm256_mul_ps(_mm256_cvtepi32_ps(mn_i), dm8);
        (scales, mins)
    }

    /// Vectorized per-group dynamic int8 quantization (groups of 32 or 16).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_groups_avx2(
        x: &[f32],
        t: usize,
        ng: usize,
        cols: usize,
        group: usize,
        qp: *mut i8,
        sp: *mut f32,
        sump: *mut f32,
    ) {
        let lo_v = _mm256_set1_ps(-127.0);
        let hi_v = _mm256_set1_ps(127.0);
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let zero = _mm256_setzero_si256();
        for ti in 0..t {
            let row = x.as_ptr().add(ti * cols);
            if group == 32 {
                for g in 0..ng {
                    let xp = row.add(g * 32);
                    let v0 = _mm256_loadu_ps(xp);
                    let v1 = _mm256_loadu_ps(xp.add(8));
                    let v2 = _mm256_loadu_ps(xp.add(16));
                    let v3 = _mm256_loadu_ps(xp.add(24));
                    let m01 = _mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask));
                    let m23 = _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask));
                    let mx = hmax256(_mm256_max_ps(m01, m23));
                    let sx = hsum256(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
                    *sump.add(ti * ng + g) = sx;
                    let dst = qp.add(ti * cols + g * 32);
                    if mx == 0.0 {
                        *sp.add(ti * ng + g) = 0.0;
                        _mm256_storeu_si256(dst as *mut __m256i, zero);
                    } else {
                        *sp.add(ti * ng + g) = mx / 127.0;
                        let inv = _mm256_set1_ps(127.0 / mx);
                        let c0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), lo_v), hi_v));
                        let c1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), lo_v), hi_v));
                        let c2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv), lo_v), hi_v));
                        let c3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv), lo_v), hi_v));
                        let p16 = _mm256_packs_epi32(c0, c1);
                        let p23 = _mm256_packs_epi32(c2, c3);
                        let p8 = _mm256_packs_epi16(p16, p23);
                        let out = _mm256_permutevar8x32_epi32(p8, idx);
                        _mm256_storeu_si256(dst as *mut __m256i, out);
                    }
                }
            } else {
                for g in 0..ng {
                    let xp = row.add(g * 16);
                    let v0 = _mm256_loadu_ps(xp);
                    let v1 = _mm256_loadu_ps(xp.add(8));
                    let mx = hmax256(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)));
                    let sx = hsum256(_mm256_add_ps(v0, v1));
                    *sump.add(ti * ng + g) = sx;
                    let dst = qp.add(ti * cols + g * 16);
                    if mx == 0.0 {
                        *sp.add(ti * ng + g) = 0.0;
                        _mm_storeu_si128(dst as *mut __m128i, _mm_setzero_si128());
                    } else {
                        *sp.add(ti * ng + g) = mx / 127.0;
                        let inv = _mm256_set1_ps(127.0 / mx);
                        let c0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), lo_v), hi_v));
                        let c1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), lo_v), hi_v));
                        let p16 = _mm256_packs_epi32(c0, c1);
                        let p16p = _mm256_permute4x64_epi64::<0xd8>(p16);
                        let lo = _mm256_castsi256_si128(p16p);
                        let hi = _mm256_extracti128_si256(p16p, 1);
                        let p8 = _mm_packs_epi16(lo, hi);
                        _mm_storeu_si128(dst as *mut __m128i, p8);
                    }
                }
            }
        }
    }

    /// Fused SwiGLU + per-32-group dynamic int8 quantization. Computes the
    /// exact same AVX2 SiLU-mul expression as `silu_mul_avx2` on the fly and
    /// feeds those f32 values into the quantization math of
    /// `quantize_groups_avx2`, producing byte-identical `q`/`s`/`sum` to
    /// running `silu_mul` over a buffer then quantizing it, while skipping the
    /// extra gate/up stream through memory.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_groups_silu_mul_avx2(
        gate: &[f32],
        up: &[f32],
        t: usize,
        ng: usize,
        cols: usize,
        qp: *mut i8,
        sp: *mut f32,
        sump: *mut f32,
    ) {
        debug_assert_eq!(gate.len(), t * cols);
        debug_assert_eq!(up.len(), t * cols);
        debug_assert_eq!(cols % 32, 0);
        let lo_v = _mm256_set1_ps(-127.0);
        let hi_v = _mm256_set1_ps(127.0);
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_ps(1.0);
        let zero_f = _mm256_setzero_ps();
        for ti in 0..t {
            let grow = gate.as_ptr().add(ti * cols);
            let urow = up.as_ptr().add(ti * cols);
            for g in 0..ng {
                let xp = grow.add(g * 32);
                let up_p = urow.add(g * 32);
                let gx0 = _mm256_loadu_ps(xp);
                let gx1 = _mm256_loadu_ps(xp.add(8));
                let gx2 = _mm256_loadu_ps(xp.add(16));
                let gx3 = _mm256_loadu_ps(xp.add(24));
                let e0 = exp_ps_avx2(_mm256_sub_ps(zero_f, gx0));
                let e1 = exp_ps_avx2(_mm256_sub_ps(zero_f, gx1));
                let e2 = exp_ps_avx2(_mm256_sub_ps(zero_f, gx2));
                let e3 = exp_ps_avx2(_mm256_sub_ps(zero_f, gx3));
                let v0 = _mm256_div_ps(_mm256_mul_ps(gx0, _mm256_loadu_ps(up_p)), _mm256_add_ps(one, e0));
                let v1 = _mm256_div_ps(_mm256_mul_ps(gx1, _mm256_loadu_ps(up_p.add(8))), _mm256_add_ps(one, e1));
                let v2 = _mm256_div_ps(_mm256_mul_ps(gx2, _mm256_loadu_ps(up_p.add(16))), _mm256_add_ps(one, e2));
                let v3 = _mm256_div_ps(_mm256_mul_ps(gx3, _mm256_loadu_ps(up_p.add(24))), _mm256_add_ps(one, e3));
                let m01 = _mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask));
                let m23 = _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask));
                let mx = hmax256(_mm256_max_ps(m01, m23));
                let sx = hsum256(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
                *sump.add(ti * ng + g) = sx;
                let dst = qp.add(ti * cols + g * 32);
                if mx == 0.0 {
                    *sp.add(ti * ng + g) = 0.0;
                    _mm256_storeu_si256(dst as *mut __m256i, zero);
                } else {
                    *sp.add(ti * ng + g) = mx / 127.0;
                    let inv = _mm256_set1_ps(127.0 / mx);
                    let c0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), lo_v), hi_v));
                    let c1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), lo_v), hi_v));
                    let c2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv), lo_v), hi_v));
                    let c3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv), lo_v), hi_v));
                    let p16 = _mm256_packs_epi32(c0, c1);
                    let p23 = _mm256_packs_epi32(c2, c3);
                    let p8 = _mm256_packs_epi16(p16, p23);
                    let out = _mm256_permutevar8x32_epi32(p8, idx);
                    _mm256_storeu_si256(dst as *mut __m256i, out);
                }
            }
        }
    }

    /// One row of fused RMSNorm + per-32-group quantization. The f32
    /// values fed into the quantization math are `(x * inv) * w` computed
    /// with separate muls, identical to the materialized RMSNorm row.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn quantize_row_rmsnorm32_avx2(
        row: *const f32,
        w: *const f32,
        inv: f32,
        ng: usize,
        qp: *mut i8,
        sp: *mut f32,
        sump: *mut f32,
    ) {
        let lo_v = _mm256_set1_ps(-127.0);
        let hi_v = _mm256_set1_ps(127.0);
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let zero = _mm256_setzero_si256();
        let invv = _mm256_set1_ps(inv);
        for g in 0..ng {
            let xp = row.add(g * 32);
            let wp = w.add(g * 32);
            let v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp), invv), _mm256_loadu_ps(wp));
            let v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(8)), invv), _mm256_loadu_ps(wp.add(8)));
            let v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(16)), invv), _mm256_loadu_ps(wp.add(16)));
            let v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(24)), invv), _mm256_loadu_ps(wp.add(24)));
            let m01 = _mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask));
            let m23 = _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask));
            let mx = hmax256(_mm256_max_ps(m01, m23));
            let sx = hsum256(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
            *sump.add(g) = sx;
            let dst = qp.add(g * 32);
            if mx == 0.0 {
                *sp.add(g) = 0.0;
                _mm256_storeu_si256(dst as *mut __m256i, zero);
            } else {
                *sp.add(g) = mx / 127.0;
                let invq = _mm256_set1_ps(127.0 / mx);
                let c0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, invq), lo_v), hi_v));
                let c1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, invq), lo_v), hi_v));
                let c2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, invq), lo_v), hi_v));
                let c3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, invq), lo_v), hi_v));
                let p16 = _mm256_packs_epi32(c0, c1);
                let p23 = _mm256_packs_epi32(c2, c3);
                let p8 = _mm256_packs_epi16(p16, p23);
                let out = _mm256_permutevar8x32_epi32(p8, idx);
                _mm256_storeu_si256(dst as *mut __m256i, out);
            }
        }
    }

    /// Fused RMSNorm + per-32-group dynamic int8 quantization for `t` rows
    /// of `x` (row-major, `cols` each) with norm weight `w`. The inverse
    /// RMS per row uses the same lane-per-row accumulation as
    /// `rmsnorm8_inv` in model.rs (8 rows at a time, `ss += v*v` in
    /// column order with separate mul/add), and tail rows use the exact
    /// scalar loop, so `q`/`s`/`sum` are byte-identical to materializing
    /// the RMSNorm output with `rmsnorm_rows` and then running
    /// `quantize_groups_avx2` (group 32) on it.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_groups_rmsnorm_avx2(
        x: &[f32],
        w: &[f32],
        eps: f32,
        t: usize,
        ng: usize,
        cols: usize,
        qp: *mut i8,
        sp: *mut f32,
        sump: *mut f32,
    ) {
        debug_assert_eq!(x.len(), t * cols);
        debug_assert_eq!(w.len(), cols);
        debug_assert_eq!(cols % 32, 0);
        debug_assert_eq!(ng, cols / 32);
        let one = _mm256_set1_ps(1.0);
        let nv = _mm256_set1_ps(cols as f32);
        let epsv = _mm256_set1_ps(eps);
        let wp = w.as_ptr();
        let mut ti = 0usize;
        while ti + 8 <= t {
            let base = x.as_ptr().add(ti * cols);
            let mut acc = _mm256_setzero_ps();
            let mut c = 0usize;
            while c < cols {
                let cols8 = transpose8_rows_avx2(base, cols, c);
                for &col in cols8.iter() {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(col, col));
                }
                c += 8;
            }
            let inv_vec = _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_add_ps(_mm256_div_ps(acc, nv), epsv)));
            let mut invs = [0f32; 8];
            _mm256_storeu_ps(invs.as_mut_ptr(), inv_vec);
            for r in 0..8 {
                quantize_row_rmsnorm32_avx2(
                    base.add(r * cols),
                    wp,
                    invs[r],
                    ng,
                    qp.add((ti + r) * cols),
                    sp.add((ti + r) * ng),
                    sump.add((ti + r) * ng),
                );
            }
            ti += 8;
        }
        while ti < t {
            let row = std::slice::from_raw_parts(x.as_ptr().add(ti * cols), cols);
            let mut ss = 0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
            quantize_row_rmsnorm32_avx2(
                row.as_ptr(),
                wp,
                inv,
                ng,
                qp.add(ti * cols),
                sp.add(ti * ng),
                sump.add(ti * ng),
            );
            ti += 1;
        }
    }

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

    /// Q4_K packed blocks (f16 scales/mins + interleaved nibbles) dot int8 activations.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q4_K_PACKED_BYTES * QK_K;
        let xbase = ti * cols;
        let nblk = row.len() / Q4_K_PACKED_BYTES;
        let ng = cols / 32;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut vacc0 = _mm256_setzero_ps();
        let mut vacc1 = _mm256_setzero_ps();
        let mut vacc2 = _mm256_setzero_ps();
        let mut vacc3 = _mm256_setzero_ps();
        let mut minvacc = _mm256_setzero_ps();
        let xq_ptr = xq.q32.as_ptr().add(xbase);
        let xs_ptr = xq.s32.as_ptr().add(ti * ng);
        let xsum_ptr = xq.sum32.as_ptr().add(ti * ng);
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_PACKED_BYTES;
            let (scales, mins) = q4k_header_f32(block);
            let xs8 = _mm256_loadu_ps(xs_ptr.add(b * 8));
            let xsum8 = _mm256_loadu_ps(xsum_ptr.add(b * 8));
            minvacc = _mm256_fmadd_ps(mins, xsum8, minvacc);
            let sv = _mm256_mul_ps(scales, xs8);
            let mut sc_arr = [0f32; 8];
            _mm256_storeu_ps(sc_arr.as_mut_ptr(), sv);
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
                let v = _mm256_mul_ps(pf, _mm256_set1_ps(*sc_arr.get_unchecked(j)));
                match j & 3 {
                    0 => vacc0 = _mm256_add_ps(vacc0, v),
                    1 => vacc1 = _mm256_add_ps(vacc1, v),
                    2 => vacc2 = _mm256_add_ps(vacc2, v),
                    _ => vacc3 = _mm256_add_ps(vacc3, v),
                }
            }
        }
        let acc = _mm256_add_ps(_mm256_add_ps(vacc0, vacc1), _mm256_add_ps(vacc2, vacc3));
        hsum256(acc) - hsum256(minvacc)
    }

    /// Two weight rows x four tokens. Each row's unpacked weight group is
    /// reused across four token vectors; activation vectors are shared by both
    /// rows through L1/L2 cache. Explicit register accumulators (8 ymm).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_2rows_q8_4t(
        base: *const u8,
        stride: usize,
        xq: &XQuant,
        t0: usize,
        out: &mut [[f32; 4]; 2],
    ) {
        let row0 = base;
        let row1 = base.add(stride);
        let nblk = stride / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a02 = _mm256_setzero_ps();
        let mut a03 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a12 = _mm256_setzero_ps();
        let mut a13 = _mm256_setzero_ps();
        let mut m0 = _mm_setzero_ps();
        let mut m1 = _mm_setzero_ps();
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        debug_assert_eq!(t0 % 8, 0, "2rows/4rows bench kernels assume 8-aligned t0");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        for b in 0..nblk {
            let b0 = row0.add(b * Q4_K_PACKED_BYTES);
            let b1 = row1.add(b * Q4_K_PACKED_BYTES);
            let mut sc0 = [0f32; 8];
            let mut mn0 = [0f32; 8];
            let mut sc1 = [0f32; 8];
            let mut mn1 = [0f32; 8];
            let (s0, m0v) = q4k_header_f32(b0);
            let (s1, m1v) = q4k_header_f32(b1);
            _mm256_storeu_ps(sc0.as_mut_ptr(), s0);
            _mm256_storeu_ps(mn0.as_mut_ptr(), m0v);
            _mm256_storeu_ps(sc1.as_mut_ptr(), s1);
            _mm256_storeu_ps(mn1.as_mut_ptr(), m1v);
            for j in 0..8 {
                let g = b * 8 + j;
                let mut xs = [0f32; 4];
                _mm_storeu_ps(xs.as_mut_ptr(), _mm_loadu_ps(s_g.add(g * tpad + t0)));
                let xsum4 = _mm_loadu_ps(sum_g.add(g * tpad + t0));
                let m0j = *mn0.get_unchecked(j);
                let m1j = *mn1.get_unchecked(j);
                m0 = _mm_fnmadd_ps(_mm_set1_ps(m0j), xsum4, m0);
                m1 = _mm_fnmadd_ps(_mm_set1_ps(m1j), xsum4, m1);
                // row 0
                let bytes = _mm_loadu_si128(b0.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                let scj = *sc0.get_unchecked(j);
                macro_rules! tok {
                    ($qv:expr, $sc:expr, $k:expr, $acc:ident) => {{
                        let xk = _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + $k * 32) as *const __m256i);
                        let pk = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16($qv, xk), ones16));
                        $acc = _mm256_fmadd_ps(pk, _mm256_set1_ps($sc * xs[$k]), $acc);
                    }};
                }
                tok!(q, scj, 0, a00);
                tok!(q, scj, 1, a01);
                tok!(q, scj, 2, a02);
                tok!(q, scj, 3, a03);
                // row 1
                let bytes = _mm_loadu_si128(b1.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                let scj = *sc1.get_unchecked(j);
                tok!(q, scj, 0, a10);
                tok!(q, scj, 1, a11);
                tok!(q, scj, 2, a12);
                tok!(q, scj, 3, a13);
            }
        }
        let mut mm0 = [0f32; 4];
        let mut mm1 = [0f32; 4];
        _mm_storeu_ps(mm0.as_mut_ptr(), m0);
        _mm_storeu_ps(mm1.as_mut_ptr(), m1);
        out[0][0] = hsum256(a00) + mm0[0];
        out[0][1] = hsum256(a01) + mm0[1];
        out[0][2] = hsum256(a02) + mm0[2];
        out[0][3] = hsum256(a03) + mm0[3];
        out[1][0] = hsum256(a10) + mm1[0];
        out[1][1] = hsum256(a11) + mm1[1];
        out[1][2] = hsum256(a12) + mm1[2];
        out[1][3] = hsum256(a13) + mm1[3];
    }

    /// Four weight rows x two tokens per pass. Every unpacked weight group
    /// feeds both tokens, and every activation vector is shared by four rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_4rows_q8_2t(
        base: *const u8,
        stride: usize,
        xq: &XQuant,
        t0: usize,
        out: &mut [[f32; 2]; 4],
    ) {
        let row0 = base;
        let row1 = base.add(stride);
        let row2 = base.add(stride * 2);
        let row3 = base.add(stride * 3);
        let rlen = stride;
        let nblk = rlen / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a20 = _mm256_setzero_ps();
        let mut a21 = _mm256_setzero_ps();
        let mut a30 = _mm256_setzero_ps();
        let mut a31 = _mm256_setzero_ps();
        let mut m00 = 0f32;
        let mut m01 = 0f32;
        let mut m10 = 0f32;
        let mut m11 = 0f32;
        let mut m20 = 0f32;
        let mut m21 = 0f32;
        let mut m30 = 0f32;
        let mut m31 = 0f32;
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        debug_assert_eq!(t0 % 8, 0, "2rows/4rows bench kernels assume 8-aligned t0");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        for b in 0..nblk {
            let b0 = row0.add(b * Q4_K_PACKED_BYTES);
            let b1 = row1.add(b * Q4_K_PACKED_BYTES);
            let b2 = row2.add(b * Q4_K_PACKED_BYTES);
            let b3 = row3.add(b * Q4_K_PACKED_BYTES);
            let mut sc0 = [0f32; 8];
            let mut sc1 = [0f32; 8];
            let mut sc2 = [0f32; 8];
            let mut sc3 = [0f32; 8];
            let mut mn0 = [0f32; 8];
            let mut mn1 = [0f32; 8];
            let mut mn2 = [0f32; 8];
            let mut mn3 = [0f32; 8];
            _mm256_storeu_ps(sc0.as_mut_ptr(), q4k_header_f32(b0).0);
            _mm256_storeu_ps(mn0.as_mut_ptr(), q4k_header_f32(b0).1);
            _mm256_storeu_ps(sc1.as_mut_ptr(), q4k_header_f32(b1).0);
            _mm256_storeu_ps(mn1.as_mut_ptr(), q4k_header_f32(b1).1);
            _mm256_storeu_ps(sc2.as_mut_ptr(), q4k_header_f32(b2).0);
            _mm256_storeu_ps(mn2.as_mut_ptr(), q4k_header_f32(b2).1);
            _mm256_storeu_ps(sc3.as_mut_ptr(), q4k_header_f32(b3).0);
            _mm256_storeu_ps(mn3.as_mut_ptr(), q4k_header_f32(b3).1);
            for j in 0..8 {
                let g = b * 8 + j;
                let x0 = _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256) as *const __m256i);
                let x1 = _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + 32) as *const __m256i);
                let xs0 = *s_g.add(g * tpad + t0);
                let xs1 = *s_g.add(g * tpad + t0 + 1);
                let xsum0 = *sum_g.add(g * tpad + t0);
                let xsum1 = *sum_g.add(g * tpad + t0 + 1);
                macro_rules! rowstep {
                    ($b:expr, $sc:expr, $mn:expr, $a0:ident, $a1:ident, $m0:ident, $m1:ident) => {{
                        let bytes = _mm_loadu_si128($b.add(16 + j * 16) as *const __m128i);
                        let q = _mm256_set_m128i(
                            _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                            _mm_and_si128(bytes, mask0f),
                        );
                        let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, x0), ones16));
                        $a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(*$sc.get_unchecked(j) * xs0), $a0);
                        let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, x1), ones16));
                        $a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(*$sc.get_unchecked(j) * xs1), $a1);
                        $m0 -= *$mn.get_unchecked(j) * xsum0;
                        $m1 -= *$mn.get_unchecked(j) * xsum1;
                    }};
                }
                rowstep!(b0, sc0, mn0, a00, a01, m00, m01);
                rowstep!(b1, sc1, mn1, a10, a11, m10, m11);
                rowstep!(b2, sc2, mn2, a20, a21, m20, m21);
                rowstep!(b3, sc3, mn3, a30, a31, m30, m31);
            }
        }
        out[0][0] = hsum256(a00) + m00;
        out[1][0] = hsum256(a10) + m10;
        out[2][0] = hsum256(a20) + m20;
        out[3][0] = hsum256(a30) + m30;
        out[0][1] = hsum256(a01) + m01;
        out[1][1] = hsum256(a11) + m11;
        out[2][1] = hsum256(a21) + m21;
        out[3][1] = hsum256(a31) + m31;
    }

    /// Fused Q4_K dot for 8 tokens (padded XQuant rows). Each weight group is
    /// unpacked once and multiplied against 8 quantized activation vectors.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_row_q8_8t(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        if t0 % 8 == 0 {
            dot_q4k_row_q8_8t_impl::<true>(row, xq, t0, out)
        } else {
            dot_q4k_row_q8_8t_impl::<false>(row, xq, t0, out)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k_row_q8_8t_impl<const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        let nblk = row.len() / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let mut minv = _mm256_setzero_ps();
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        let mut sv_arr = [0f32; 8];
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_PACKED_BYTES;
            let mut sc_blk = [0f32; 8];
            let mut mn_blk = [0f32; 8];
            let (scales, mins) = q4k_header_f32(block);
            _mm256_storeu_ps(sc_blk.as_mut_ptr(), scales);
            _mm256_storeu_ps(mn_blk.as_mut_ptr(), mins);
            for j in 0..8 {
                let g = b * 8 + j;
                let bytes = _mm_loadu_si128(block.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                let xsum8 = _mm256_loadu_ps(sum_g.add(g * tpad + t0));
                minv = _mm256_fnmadd_ps(_mm256_set1_ps(*mn_blk.get_unchecked(j)), xsum8, minv);
                let xs8 = _mm256_loadu_ps(s_g.add(g * tpad + t0));
                _mm256_storeu_ps(sv_arr.as_mut_ptr(), _mm256_mul_ps(xs8, _mm256_set1_ps(*sc_blk.get_unchecked(j))));
                macro_rules! tok {
                    ($k:expr, $acc:ident) => {{
                        let xk = if ALIGNED {
                            _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + $k * 32) as *const __m256i)
                        } else {
                            let tk = t0 + $k;
                            _mm256_loadu_si256(xq_base.add(((tk >> 3) * ng + g) * 256 + (tk & 7) * 32) as *const __m256i)
                        };
                        let pk = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, xk), ones16));
                        let sv = std::ptr::read_volatile(sv_arr.as_ptr().add($k));
                        $acc = _mm256_fmadd_ps(pk, _mm256_set1_ps(sv), $acc);
                    }};
                }
                tok!(0, a0);
                tok!(1, a1);
                tok!(2, a2);
                tok!(3, a3);
                tok!(4, a4);
                tok!(5, a5);
                tok!(6, a6);
                tok!(7, a7);
            }
        }
        let mut mn = [0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), minv);
        out[0] = hsum256(a0) + mn[0];
        out[1] = hsum256(a1) + mn[1];
        out[2] = hsum256(a2) + mn[2];
        out[3] = hsum256(a3) + mn[3];
        out[4] = hsum256(a4) + mn[4];
        out[5] = hsum256(a5) + mn[5];
        out[6] = hsum256(a6) + mn[6];
        out[7] = hsum256(a7) + mn[7];
    }


    /// Fused Q4_K dot for `NT` tokens (2..=7; padded XQuant rows). Same
    /// unpack-once structure as the 8t kernel; used for exact tail tiles so
    /// odd token counts (t=3,5,6,7 verify/prefill tails) do not re-unpack
    /// weight rows over multiple 4t/2t/1t passes. Only `out[..NT]` is written.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_row_q8_nt<const NT: usize>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        if t0 % 8 == 0 {
            dot_q4k_row_q8_nt_impl::<NT, true>(row, xq, t0, out)
        } else {
            dot_q4k_row_q8_nt_impl::<NT, false>(row, xq, t0, out)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k_row_q8_nt_impl<const NT: usize, const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        debug_assert!((2..=7).contains(&NT));
        let nblk = row.len() / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut minv = _mm256_setzero_ps();
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        let mut sv_arr = [0f32; 8];
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_PACKED_BYTES;
            let mut sc_blk = [0f32; 8];
            let mut mn_blk = [0f32; 8];
            let (scales, mins) = q4k_header_f32(block);
            _mm256_storeu_ps(sc_blk.as_mut_ptr(), scales);
            _mm256_storeu_ps(mn_blk.as_mut_ptr(), mins);
            for j in 0..8 {
                let g = b * 8 + j;
                let bytes = _mm_loadu_si128(block.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                let xsum8 = _mm256_loadu_ps(sum_g.add(g * tpad + t0));
                minv = _mm256_fnmadd_ps(_mm256_set1_ps(*mn_blk.get_unchecked(j)), xsum8, minv);
                let xs8 = _mm256_loadu_ps(s_g.add(g * tpad + t0));
                _mm256_storeu_ps(sv_arr.as_mut_ptr(), _mm256_mul_ps(xs8, _mm256_set1_ps(*sc_blk.get_unchecked(j))));
                for k in 0..NT {
                    let xk = if ALIGNED {
                        _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + k * 32) as *const __m256i)
                    } else {
                        let tk = t0 + k;
                        _mm256_loadu_si256(xq_base.add(((tk >> 3) * ng + g) * 256 + (tk & 7) * 32) as *const __m256i)
                    };
                    let pk = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, xk), ones16));
                    let a = acc.get_unchecked_mut(k);
                    let sv = std::ptr::read_volatile(sv_arr.as_ptr().add(k));
                    *a = _mm256_fmadd_ps(pk, _mm256_set1_ps(sv), *a);
                }
            }
        }
        let mut mn = [0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), minv);
        for k in 0..NT {
            out[k] = hsum256(*acc.get_unchecked(k)) + mn[k];
        }
    }

    /// Fused Q4_K dot for 4 tokens. See `dot_q4k_row_q8_8t`; used for
    /// tail tiles so odd token counts (e.g. t=6 verify = 4+2) do not pay
    /// padded-row compute in the 8-token kernel.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_row_q8_4t(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 4]) {
        if t0 % 8 == 0 {
            dot_q4k_row_q8_4t_impl::<true>(row, xq, t0, out)
        } else {
            dot_q4k_row_q8_4t_impl::<false>(row, xq, t0, out)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k_row_q8_4t_impl<const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 4]) {
        let nblk = row.len() / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut minv = _mm_setzero_ps();
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        let mut sv_arr = [0f32; 4];
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_PACKED_BYTES;
            let mut sc_blk = [0f32; 8];
            let mut mn_blk = [0f32; 8];
            let (scales, mins) = q4k_header_f32(block);
            _mm256_storeu_ps(sc_blk.as_mut_ptr(), scales);
            _mm256_storeu_ps(mn_blk.as_mut_ptr(), mins);
            for j in 0..8 {
                let g = b * 8 + j;
                let bytes = _mm_loadu_si128(block.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                let xsum4 = _mm_loadu_ps(sum_g.add(g * tpad + t0));
                minv = _mm_fnmadd_ps(_mm_set1_ps(*mn_blk.get_unchecked(j)), xsum4, minv);
                let xs4 = _mm_loadu_ps(s_g.add(g * tpad + t0));
                _mm_storeu_ps(sv_arr.as_mut_ptr(), _mm_mul_ps(xs4, _mm_set1_ps(*sc_blk.get_unchecked(j))));
                macro_rules! tok {
                    ($k:expr, $acc:ident) => {{
                        let xk = if ALIGNED {
                            _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + $k * 32) as *const __m256i)
                        } else {
                            let tk = t0 + $k;
                            _mm256_loadu_si256(xq_base.add(((tk >> 3) * ng + g) * 256 + (tk & 7) * 32) as *const __m256i)
                        };
                        let pk = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, xk), ones16));
                        let sv = std::ptr::read_volatile(sv_arr.as_ptr().add($k));
                        $acc = _mm256_fmadd_ps(pk, _mm256_set1_ps(sv), $acc);
                    }};
                }
                tok!(0, a0);
                tok!(1, a1);
                tok!(2, a2);
                tok!(3, a3);
            }
        }
        let mut mn = [0f32; 4];
        _mm_storeu_ps(mn.as_mut_ptr(), minv);
        out[0] = hsum256(a0) + mn[0];
        out[1] = hsum256(a1) + mn[1];
        out[2] = hsum256(a2) + mn[2];
        out[3] = hsum256(a3) + mn[3];
    }

    /// Fused Q4_K dot for 2 tokens. See `dot_q4k_row_q8_4t`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_row_q8_2t(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 2]) {
        if t0 % 8 == 0 {
            dot_q4k_row_q8_2t_impl::<true>(row, xq, t0, out)
        } else {
            dot_q4k_row_q8_2t_impl::<false>(row, xq, t0, out)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k_row_q8_2t_impl<const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 2]) {
        let nblk = row.len() / Q4_K_PACKED_BYTES;
        let tpad = xq.tpad;
        let mask0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut minv = _mm_setzero_ps();
        let xq_base = xq.q32_gm.as_ptr();
        debug_assert!(!xq.q32_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ng = nblk * 8;
        let s_g = xq.s32_g.as_ptr();
        let sum_g = xq.sum32_g.as_ptr();
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q4_K_PACKED_BYTES;
            let mut sc_blk = [0f32; 8];
            let mut mn_blk = [0f32; 8];
            let (scales, mins) = q4k_header_f32(block);
            _mm256_storeu_ps(sc_blk.as_mut_ptr(), scales);
            _mm256_storeu_ps(mn_blk.as_mut_ptr(), mins);
            for j in 0..8 {
                let g = b * 8 + j;
                let bytes = _mm_loadu_si128(block.add(16 + j * 16) as *const __m128i);
                let q = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f),
                    _mm_and_si128(bytes, mask0f),
                );
                // Lanes 2,3 read zero padding in the group-major buffers.
                let xsum2 = _mm_loadu_ps(sum_g.add(g * tpad + t0));
                minv = _mm_fnmadd_ps(_mm_set1_ps(*mn_blk.get_unchecked(j)), xsum2, minv);
                let xs2 = _mm_loadu_ps(s_g.add(g * tpad + t0));
                let mut sc_arr = [0f32; 4];
                _mm_storeu_ps(sc_arr.as_mut_ptr(), _mm_mul_ps(xs2, _mm_set1_ps(*sc_blk.get_unchecked(j))));
                macro_rules! tok {
                    ($k:expr, $acc:ident) => {{
                        let xk = if ALIGNED {
                            _mm256_loadu_si256(xq_base.add(((t0 >> 3) * ng + g) * 256 + $k * 32) as *const __m256i)
                        } else {
                            let tk = t0 + $k;
                            _mm256_loadu_si256(xq_base.add(((tk >> 3) * ng + g) * 256 + (tk & 7) * 32) as *const __m256i)
                        };
                        let pk = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q, xk), ones16));
                        let sv = std::ptr::read_volatile(sc_arr.as_ptr().add($k));
                        $acc = _mm256_fmadd_ps(pk, _mm256_set1_ps(sv), $acc);
                    }};
                }
                tok!(0, a0);
                tok!(1, a1);
            }
        }
        let mut mn = [0f32; 4];
        _mm_storeu_ps(mn.as_mut_ptr(), minv);
        out[0] = hsum256(a0) + mn[0];
        out[1] = hsum256(a1) + mn[1];
    }

    /// Q6_K dot int8 activations. Processes 32 values (two 16-value scale
    /// groups) per AVX2 vector, four vectors per 128-value half.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8(row: &[u8], xq: &XQuant, ti: usize) -> f32 {
        let cols = row.len() / Q6_K_BLOCK_BYTES * QK_K;
        let nblk = row.len() / Q6_K_BLOCK_BYTES;
        let ng = cols / 16;
        let xbase = ti * cols;
        let qbase = xq.q16.as_ptr().add(xbase);
        let sbase = xq.s16.as_ptr().add(ti * ng);
        let sumbase = xq.sum16.as_ptr().add(ti * ng);
        let m0f = _mm256_set1_epi8(0x0f);
        let m3 = _mm256_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let mut vacc0 = _mm256_setzero_ps();
        let mut vacc1 = _mm256_setzero_ps();
        let mut minacc = _mm_setzero_ps();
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
                let gbase = b * 16 + half * 8;
                let sc8 = _mm_loadl_epi64(s as *const __m128i);
                let dsc8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8)), _mm256_set1_ps(d));
                let dlo = _mm256_castps256_ps128(dsc8);
                let dhi = _mm256_extractf128_ps(dsc8, 1);
                let xlo = _mm_loadu_ps(sbase.add(gbase));
                let xhi = _mm_loadu_ps(sbase.add(gbase + 4));
                minacc = _mm_fmadd_ps(dlo, _mm_loadu_ps(sumbase.add(gbase)), minacc);
                minacc = _mm_fmadd_ps(dhi, _mm_loadu_ps(sumbase.add(gbase + 4)), minacc);
                let sv_lo = _mm_mul_ps(dlo, xlo);
                let sv_hi = _mm_mul_ps(dhi, xhi);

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
                // q1 uses scale lanes 0,1; q2 lanes 2,3; q3 lanes 4,5; q4 lanes 6,7.
                let v1 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_permute_ps(sv_lo, 0x00)),
                    _mm_permute_ps(sv_lo, 0x55),
                    1,
                );
                let v2 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_permute_ps(sv_lo, 0xaa)),
                    _mm_permute_ps(sv_lo, 0xff),
                    1,
                );
                let v3 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_permute_ps(sv_hi, 0x00)),
                    _mm_permute_ps(sv_hi, 0x55),
                    1,
                );
                let v4 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_permute_ps(sv_hi, 0xaa)),
                    _mm_permute_ps(sv_hi, 0xff),
                    1,
                );
                let x1 = _mm256_loadu_si256(qbase.add(gbase * 16) as *const __m256i);
                let x2 = _mm256_loadu_si256(qbase.add((gbase + 2) * 16) as *const __m256i);
                let x3 = _mm256_loadu_si256(qbase.add((gbase + 4) * 16) as *const __m256i);
                let x4 = _mm256_loadu_si256(qbase.add((gbase + 6) * 16) as *const __m256i);
                let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16));
                let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), ones16));
                let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), ones16));
                let p4 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), ones16));
                vacc0 = _mm256_add_ps(vacc0, _mm256_mul_ps(p1, v1));
                vacc1 = _mm256_add_ps(vacc1, _mm256_mul_ps(p2, v2));
                vacc0 = _mm256_add_ps(vacc0, _mm256_mul_ps(p3, v3));
                vacc1 = _mm256_add_ps(vacc1, _mm256_mul_ps(p4, v4));
            }
        }
        hsum256(_mm256_add_ps(vacc0, vacc1)) - 32.0 * hsum128(minacc)
    }

    /// Fused Q6_K dot for 8 tokens (padded XQuant rows). Each weight group is
    /// unpacked once and multiplied against 8 quantized activation vectors;
    /// per-token scale/min terms are folded into one ymm each (lanes = tokens
    /// for the min accumulator, sub-chunk partials for the main accumulators).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8_8t(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        if t0 % 8 == 0 {
            dot_q6k_row_q8_nt_impl_v2::<8, true>(row, xq, t0, out)
        } else {
            dot_q6k_row_q8_nt_impl_v2::<8, false>(row, xq, t0, out)
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8_8t_impl_legacy<const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        let nblk = row.len() / Q6_K_BLOCK_BYTES;
        let tpad = xq.tpad;
        let m0f = _mm256_set1_epi8(0x0f);
        let m3 = _mm256_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let mut minv = _mm256_setzero_ps();
        let xq_base = xq.q16_gm.as_ptr();
        debug_assert!(!xq.q16_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ngb = nblk * 2;
        let s_g = xq.s16_g.as_ptr();
        let sum_g = xq.sum16_g.as_ptr();
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q6_K_BLOCK_BYTES;
            let d = read_f16(std::slice::from_raw_parts(block.add(208), 2));
            let sc = block.add(192);
            // Per-group combined scales d * sc_i8[g].
            let mut dsc = [0f32; 16];
            for g in 0..16 {
                dsc[g] = d * (*sc.add(g) as i8 as f32);
            }
            for half in 0..2 {
                let gbase = b * 16 + half * 8;
                let ql = block.add(half * 64);
                let qh = block.add(128 + half * 32);
                // Unpack the four 32-weight registers once for all 8 tokens:
                // q1 = groups +0,+1; q2 = +2,+3; q3 = +4,+5; q4 = +6,+7.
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
                // Combined scale per (group, token): dsc[g] * xs[g][t], and the
                // min accumulator update -32 * dsc[g] * xsum[g][t].
                let mut comb = [0f32; 64];
                for gg in 0..8 {
                    let g = gbase + gg;
                    let xs8 = _mm256_loadu_ps(s_g.add(g * tpad + t0));
                    let dscg = *dsc.get_unchecked(half * 8 + gg);
                    _mm256_storeu_ps(comb.as_mut_ptr().add(gg * 8), _mm256_mul_ps(xs8, _mm256_set1_ps(dscg)));
                    let xsum8 = _mm256_loadu_ps(sum_g.add(g * tpad + t0));
                    minv = _mm256_fnmadd_ps(_mm256_set1_ps(32.0 * dscg), xsum8, minv);
                }
                macro_rules! tok {
                    ($k:expr, $acc:ident) => {{
                        let abase = if ALIGNED {
                            xq_base.add((((t0 >> 3) * ngb + (gbase >> 3)) * 8 + $k) * 128)
                        } else {
                            let tk = t0 + $k;
                            xq_base.add((((tk >> 3) * ngb + (gbase >> 3)) * 8 + (tk & 7)) * 128)
                        };
                        let x1 = _mm256_loadu_si256(abase as *const __m256i);
                        let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16));
                        let sv1 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked($k))),
                            _mm_set1_ps(*comb.get_unchecked(8 + $k)),
                            1,
                        );
                        $acc = _mm256_fmadd_ps(p1, sv1, $acc);
                        let x2 = _mm256_loadu_si256(abase.add(32) as *const __m256i);
                        let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), ones16));
                        let sv2 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(16 + $k))),
                            _mm_set1_ps(*comb.get_unchecked(24 + $k)),
                            1,
                        );
                        $acc = _mm256_fmadd_ps(p2, sv2, $acc);
                        let x3 = _mm256_loadu_si256(abase.add(64) as *const __m256i);
                        let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), ones16));
                        let sv3 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(32 + $k))),
                            _mm_set1_ps(*comb.get_unchecked(40 + $k)),
                            1,
                        );
                        $acc = _mm256_fmadd_ps(p3, sv3, $acc);
                        let x4 = _mm256_loadu_si256(abase.add(96) as *const __m256i);
                        let p4 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), ones16));
                        let sv4 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(48 + $k))),
                            _mm_set1_ps(*comb.get_unchecked(56 + $k)),
                            1,
                        );
                        $acc = _mm256_fmadd_ps(p4, sv4, $acc);
                    }};
                }
                tok!(0, a0);
                tok!(1, a1);
                tok!(2, a2);
                tok!(3, a3);
                tok!(4, a4);
                tok!(5, a5);
                tok!(6, a6);
                tok!(7, a7);
            }
        }
        let mut mn = [0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), minv);
        out[0] = hsum256(a0) + mn[0];
        out[1] = hsum256(a1) + mn[1];
        out[2] = hsum256(a2) + mn[2];
        out[3] = hsum256(a3) + mn[3];
        out[4] = hsum256(a4) + mn[4];
        out[5] = hsum256(a5) + mn[5];
        out[6] = hsum256(a6) + mn[6];
        out[7] = hsum256(a7) + mn[7];
    }


    /// Fused Q6_K dot for `NT` tokens (1..=7; padded XQuant rows). Same
    /// unpack-once structure as the 8t kernel; used for exact tail tiles so
    /// odd token counts do not re-unpack weight rows per token. Only
    /// `out[..NT]` is written.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8_nt<const NT: usize>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        if t0 % 8 == 0 {
            dot_q6k_row_q8_nt_impl_v2::<NT, true>(row, xq, t0, out)
        } else {
            dot_q6k_row_q8_nt_impl_v2::<NT, false>(row, xq, t0, out)
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k_row_q8_nt_impl_legacy<const NT: usize, const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        debug_assert!((1..=7).contains(&NT));
        let nblk = row.len() / Q6_K_BLOCK_BYTES;
        let tpad = xq.tpad;
        let m0f = _mm256_set1_epi8(0x0f);
        let m3 = _mm256_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut minv = _mm256_setzero_ps();
        let xq_base = xq.q16_gm.as_ptr();
        debug_assert!(!xq.q16_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ngb = nblk * 2;
        let s_g = xq.s16_g.as_ptr();
        let sum_g = xq.sum16_g.as_ptr();
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q6_K_BLOCK_BYTES;
            let d = read_f16(std::slice::from_raw_parts(block.add(208), 2));
            let sc = block.add(192);
            let mut dsc = [0f32; 16];
            for g in 0..16 {
                dsc[g] = d * (*sc.add(g) as i8 as f32);
            }
            for half in 0..2 {
                let gbase = b * 16 + half * 8;
                let ql = block.add(half * 64);
                let qh = block.add(128 + half * 32);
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
                let mut comb = [0f32; 64];
                for gg in 0..8 {
                    let g = gbase + gg;
                    let xs8 = _mm256_loadu_ps(s_g.add(g * tpad + t0));
                    let dscg = *dsc.get_unchecked(half * 8 + gg);
                    _mm256_storeu_ps(comb.as_mut_ptr().add(gg * 8), _mm256_mul_ps(xs8, _mm256_set1_ps(dscg)));
                    let xsum8 = _mm256_loadu_ps(sum_g.add(g * tpad + t0));
                    minv = _mm256_fnmadd_ps(_mm256_set1_ps(32.0 * dscg), xsum8, minv);
                }
                for k in 0..NT {
                    let abase = if ALIGNED {
                        xq_base.add((((t0 >> 3) * ngb + (gbase >> 3)) * 8 + k) * 128)
                    } else {
                        let tk = t0 + k;
                        xq_base.add((((tk >> 3) * ngb + (gbase >> 3)) * 8 + (tk & 7)) * 128)
                    };
                    let a = acc.get_unchecked_mut(k);
                    let x1 = _mm256_loadu_si256(abase as *const __m256i);
                    let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16));
                    let sv1 = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(k))),
                        _mm_set1_ps(*comb.get_unchecked(8 + k)),
                        1,
                    );
                    *a = _mm256_fmadd_ps(p1, sv1, *a);
                    let x2 = _mm256_loadu_si256(abase.add(32) as *const __m256i);
                    let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), ones16));
                    let sv2 = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(16 + k))),
                        _mm_set1_ps(*comb.get_unchecked(24 + k)),
                        1,
                    );
                    *a = _mm256_fmadd_ps(p2, sv2, *a);
                    let x3 = _mm256_loadu_si256(abase.add(64) as *const __m256i);
                    let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), ones16));
                    let sv3 = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(32 + k))),
                        _mm_set1_ps(*comb.get_unchecked(40 + k)),
                        1,
                    );
                    *a = _mm256_fmadd_ps(p3, sv3, *a);
                    let x4 = _mm256_loadu_si256(abase.add(96) as *const __m256i);
                    let p4 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), ones16));
                    let sv4 = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(*comb.get_unchecked(48 + k))),
                        _mm_set1_ps(*comb.get_unchecked(56 + k)),
                        1,
                    );
                    *a = _mm256_fmadd_ps(p4, sv4, *a);
                }
            }
        }
        let mut mn = [0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), minv);
        for k in 0..NT {
            out[k] = hsum256(*acc.get_unchecked(k)) + mn[k];
        }
    }

    /// Optimized multi-token Q6_K row dot (bit-identical to the legacy
    /// `_legacy` kernels above). Per half-block it converts the 8 signed scale
    /// bytes straight to an f32 vector, broadcasts each token's 8 group scales
    /// from row-major `s16` (one vector mul + one `vpermps` per group-pair)
    /// instead of materializing a 64-float per-token comb scratch array on the
    /// stack, and hoists the token-tile base pointer out of the K loop.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_q6k_row_q8_nt_impl_v2<const NT: usize, const ALIGNED: bool>(row: &[u8], xq: &XQuant, t0: usize, out: &mut [f32; 8]) {
        debug_assert!((1..=8).contains(&NT));
        let nblk = row.len() / Q6_K_BLOCK_BYTES;
        let tpad = xq.tpad;
        let ng = xq.ng16;
        let m0f = _mm256_set1_epi8(0x0f);
        let m3 = _mm256_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let idx1 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        let idx2 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
        let idx3 = _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5);
        let idx4 = _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7);
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut minv = _mm256_setzero_ps();
        let xq_base = xq.q16_gm.as_ptr();
        debug_assert!(!xq.q16_gm.is_empty(), "multi-token kernels require t>1 XQuant");
        let ngb = nblk * 2;
        let sum_g = xq.sum16_g.as_ptr();
        let s16 = xq.s16.as_ptr();
        let tile_base = xq_base.add((t0 >> 3) * ngb * 8 * 128);
        let mut boff = 0usize;
        for b in 0..nblk {
            let block = row.as_ptr().add(boff);
            boff += Q6_K_BLOCK_BYTES;
            let d = read_f16(std::slice::from_raw_parts(block.add(208), 2));
            let sc = block.add(192);
            for half in 0..2 {
                let gblock = b * 2 + half;
                let gbase = gblock * 8;
                let sc8 = _mm_loadl_epi64(sc.add(half * 8) as *const __m128i);
                let dsc8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8)), _mm256_set1_ps(d));
                let mut dsc = [0f32; 8];
                _mm256_storeu_ps(dsc.as_mut_ptr(), dsc8);
                for gg in 0..8 {
                    let g = gbase + gg;
                    let xsum8 = _mm256_loadu_ps(sum_g.add(g * tpad + t0));
                    minv = _mm256_fnmadd_ps(_mm256_set1_ps(32.0 * dsc[gg]), xsum8, minv);
                }
                let ql = block.add(half * 64);
                let qh = block.add(128 + half * 32);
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
                for k in 0..NT {
                    let abase = if ALIGNED {
                        tile_base.add((gblock * 8 + k) * 128)
                    } else {
                        let tk = t0 + k;
                        xq_base.add((((tk >> 3) * ngb + gblock) * 8 + (tk & 7)) * 128)
                    };
                    let c8 = _mm256_mul_ps(_mm256_loadu_ps(s16.add((t0 + k) * ng + gbase)), dsc8);
                    let a = acc.get_unchecked_mut(k);
                    let x1 = _mm256_loadu_si256(abase as *const __m256i);
                    let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16));
                    let sv1 = _mm256_permutevar8x32_ps(c8, idx1);
                    *a = _mm256_fmadd_ps(p1, sv1, *a);
                    let x2 = _mm256_loadu_si256(abase.add(32) as *const __m256i);
                    let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), ones16));
                    let sv2 = _mm256_permutevar8x32_ps(c8, idx2);
                    *a = _mm256_fmadd_ps(p2, sv2, *a);
                    let x3 = _mm256_loadu_si256(abase.add(64) as *const __m256i);
                    let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), ones16));
                    let sv3 = _mm256_permutevar8x32_ps(c8, idx3);
                    *a = _mm256_fmadd_ps(p3, sv3, *a);
                    let x4 = _mm256_loadu_si256(abase.add(96) as *const __m256i);
                    let p4 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), ones16));
                    let sv4 = _mm256_permutevar8x32_ps(c8, idx4);
                    *a = _mm256_fmadd_ps(p4, sv4, *a);
                }
            }
        }
        let mut mn = [0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), minv);
        for k in 0..NT {
            out[k] = hsum256(*acc.get_unchecked(k)) + mn[k];
        }
    }

#[target_feature(enable = "avx2,fma")]
pub unsafe fn f32_kernel_6x16(
    x: *const f32,
    ldx: usize,
    wp: *const f32,
    kc: usize,
    y: *mut f32,
    ldy: usize,
    add: bool,
) {
    let x0 = x;
    let x1 = x.add(ldx);
    let x2 = x.add(2 * ldx);
    let x3 = x.add(3 * ldx);
    let x4 = x.add(4 * ldx);
    let x5 = x.add(5 * ldx);

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();
    if add {
        let mut yp = y;
        c00 = _mm256_loadu_ps(yp);
        c01 = _mm256_loadu_ps(yp.add(8));
        yp = yp.add(ldy);
        c10 = _mm256_loadu_ps(yp);
        c11 = _mm256_loadu_ps(yp.add(8));
        yp = yp.add(ldy);
        c20 = _mm256_loadu_ps(yp);
        c21 = _mm256_loadu_ps(yp.add(8));
        yp = yp.add(ldy);
        c30 = _mm256_loadu_ps(yp);
        c31 = _mm256_loadu_ps(yp.add(8));
        yp = yp.add(ldy);
        c40 = _mm256_loadu_ps(yp);
        c41 = _mm256_loadu_ps(yp.add(8));
        yp = yp.add(ldy);
        c50 = _mm256_loadu_ps(yp);
        c51 = _mm256_loadu_ps(yp.add(8));
    }

    // Unroll k by 6: the six weight pairs are loaded before the FMAs
    // so the scheduler can keep FMA ports fed without stalling on load
    // latency. Each accumulator still applies its FMAs in strictly
    // ascending k order, so results are bit-identical to the k-by-1 loop.
    let mut p = wp;
    let mut kk = 0usize;
    while kk + 6 <= kc {
        let w00 = _mm256_loadu_ps(p.add(0));
        let w01 = _mm256_loadu_ps(p.add(8));
        let w10 = _mm256_loadu_ps(p.add(16));
        let w11 = _mm256_loadu_ps(p.add(24));
        let w20 = _mm256_loadu_ps(p.add(32));
        let w21 = _mm256_loadu_ps(p.add(40));
        let w30 = _mm256_loadu_ps(p.add(48));
        let w31 = _mm256_loadu_ps(p.add(56));
        let w40 = _mm256_loadu_ps(p.add(64));
        let w41 = _mm256_loadu_ps(p.add(72));
        let w50 = _mm256_loadu_ps(p.add(80));
        let w51 = _mm256_loadu_ps(p.add(88));
        let b = _mm256_broadcast_ss(&*x0.add(kk + 0));
        c00 = _mm256_fmadd_ps(b, w00, c00);
        c01 = _mm256_fmadd_ps(b, w01, c01);
        let b = _mm256_broadcast_ss(&*x0.add(kk + 1));
        c00 = _mm256_fmadd_ps(b, w10, c00);
        c01 = _mm256_fmadd_ps(b, w11, c01);
        let b = _mm256_broadcast_ss(&*x0.add(kk + 2));
        c00 = _mm256_fmadd_ps(b, w20, c00);
        c01 = _mm256_fmadd_ps(b, w21, c01);
        let b = _mm256_broadcast_ss(&*x0.add(kk + 3));
        c00 = _mm256_fmadd_ps(b, w30, c00);
        c01 = _mm256_fmadd_ps(b, w31, c01);
        let b = _mm256_broadcast_ss(&*x0.add(kk + 4));
        c00 = _mm256_fmadd_ps(b, w40, c00);
        c01 = _mm256_fmadd_ps(b, w41, c01);
        let b = _mm256_broadcast_ss(&*x0.add(kk + 5));
        c00 = _mm256_fmadd_ps(b, w50, c00);
        c01 = _mm256_fmadd_ps(b, w51, c01);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 0));
        c10 = _mm256_fmadd_ps(b, w00, c10);
        c11 = _mm256_fmadd_ps(b, w01, c11);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 1));
        c10 = _mm256_fmadd_ps(b, w10, c10);
        c11 = _mm256_fmadd_ps(b, w11, c11);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 2));
        c10 = _mm256_fmadd_ps(b, w20, c10);
        c11 = _mm256_fmadd_ps(b, w21, c11);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 3));
        c10 = _mm256_fmadd_ps(b, w30, c10);
        c11 = _mm256_fmadd_ps(b, w31, c11);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 4));
        c10 = _mm256_fmadd_ps(b, w40, c10);
        c11 = _mm256_fmadd_ps(b, w41, c11);
        let b = _mm256_broadcast_ss(&*x1.add(kk + 5));
        c10 = _mm256_fmadd_ps(b, w50, c10);
        c11 = _mm256_fmadd_ps(b, w51, c11);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 0));
        c20 = _mm256_fmadd_ps(b, w00, c20);
        c21 = _mm256_fmadd_ps(b, w01, c21);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 1));
        c20 = _mm256_fmadd_ps(b, w10, c20);
        c21 = _mm256_fmadd_ps(b, w11, c21);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 2));
        c20 = _mm256_fmadd_ps(b, w20, c20);
        c21 = _mm256_fmadd_ps(b, w21, c21);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 3));
        c20 = _mm256_fmadd_ps(b, w30, c20);
        c21 = _mm256_fmadd_ps(b, w31, c21);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 4));
        c20 = _mm256_fmadd_ps(b, w40, c20);
        c21 = _mm256_fmadd_ps(b, w41, c21);
        let b = _mm256_broadcast_ss(&*x2.add(kk + 5));
        c20 = _mm256_fmadd_ps(b, w50, c20);
        c21 = _mm256_fmadd_ps(b, w51, c21);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 0));
        c30 = _mm256_fmadd_ps(b, w00, c30);
        c31 = _mm256_fmadd_ps(b, w01, c31);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 1));
        c30 = _mm256_fmadd_ps(b, w10, c30);
        c31 = _mm256_fmadd_ps(b, w11, c31);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 2));
        c30 = _mm256_fmadd_ps(b, w20, c30);
        c31 = _mm256_fmadd_ps(b, w21, c31);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 3));
        c30 = _mm256_fmadd_ps(b, w30, c30);
        c31 = _mm256_fmadd_ps(b, w31, c31);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 4));
        c30 = _mm256_fmadd_ps(b, w40, c30);
        c31 = _mm256_fmadd_ps(b, w41, c31);
        let b = _mm256_broadcast_ss(&*x3.add(kk + 5));
        c30 = _mm256_fmadd_ps(b, w50, c30);
        c31 = _mm256_fmadd_ps(b, w51, c31);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 0));
        c40 = _mm256_fmadd_ps(b, w00, c40);
        c41 = _mm256_fmadd_ps(b, w01, c41);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 1));
        c40 = _mm256_fmadd_ps(b, w10, c40);
        c41 = _mm256_fmadd_ps(b, w11, c41);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 2));
        c40 = _mm256_fmadd_ps(b, w20, c40);
        c41 = _mm256_fmadd_ps(b, w21, c41);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 3));
        c40 = _mm256_fmadd_ps(b, w30, c40);
        c41 = _mm256_fmadd_ps(b, w31, c41);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 4));
        c40 = _mm256_fmadd_ps(b, w40, c40);
        c41 = _mm256_fmadd_ps(b, w41, c41);
        let b = _mm256_broadcast_ss(&*x4.add(kk + 5));
        c40 = _mm256_fmadd_ps(b, w50, c40);
        c41 = _mm256_fmadd_ps(b, w51, c41);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 0));
        c50 = _mm256_fmadd_ps(b, w00, c50);
        c51 = _mm256_fmadd_ps(b, w01, c51);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 1));
        c50 = _mm256_fmadd_ps(b, w10, c50);
        c51 = _mm256_fmadd_ps(b, w11, c51);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 2));
        c50 = _mm256_fmadd_ps(b, w20, c50);
        c51 = _mm256_fmadd_ps(b, w21, c51);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 3));
        c50 = _mm256_fmadd_ps(b, w30, c50);
        c51 = _mm256_fmadd_ps(b, w31, c51);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 4));
        c50 = _mm256_fmadd_ps(b, w40, c50);
        c51 = _mm256_fmadd_ps(b, w41, c51);
        let b = _mm256_broadcast_ss(&*x5.add(kk + 5));
        c50 = _mm256_fmadd_ps(b, w50, c50);
        c51 = _mm256_fmadd_ps(b, w51, c51);
        p = p.add(96);
        kk += 6;
    }
    while kk < kc {
        let w0 = _mm256_loadu_ps(p);
        let w1 = _mm256_loadu_ps(p.add(8));
        let b = _mm256_broadcast_ss(&*x0.add(kk));
        c00 = _mm256_fmadd_ps(b, w0, c00);
        c01 = _mm256_fmadd_ps(b, w1, c01);
        let b = _mm256_broadcast_ss(&*x1.add(kk));
        c10 = _mm256_fmadd_ps(b, w0, c10);
        c11 = _mm256_fmadd_ps(b, w1, c11);
        let b = _mm256_broadcast_ss(&*x2.add(kk));
        c20 = _mm256_fmadd_ps(b, w0, c20);
        c21 = _mm256_fmadd_ps(b, w1, c21);
        let b = _mm256_broadcast_ss(&*x3.add(kk));
        c30 = _mm256_fmadd_ps(b, w0, c30);
        c31 = _mm256_fmadd_ps(b, w1, c31);
        let b = _mm256_broadcast_ss(&*x4.add(kk));
        c40 = _mm256_fmadd_ps(b, w0, c40);
        c41 = _mm256_fmadd_ps(b, w1, c41);
        let b = _mm256_broadcast_ss(&*x5.add(kk));
        c50 = _mm256_fmadd_ps(b, w0, c50);
        c51 = _mm256_fmadd_ps(b, w1, c51);
        p = p.add(16);
        kk += 1;
    }

    let mut yp = y;
    _mm256_storeu_ps(yp, c00);
    _mm256_storeu_ps(yp.add(8), c01);
    yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c10);
    _mm256_storeu_ps(yp.add(8), c11);
    yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c20);
    _mm256_storeu_ps(yp.add(8), c21);
    yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c30);
    _mm256_storeu_ps(yp.add(8), c31);
    yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c40);
    _mm256_storeu_ps(yp.add(8), c41);
    yp = yp.add(ldy);
    _mm256_storeu_ps(yp, c50);
    _mm256_storeu_ps(yp.add(8), c51);
}

/// 1 token row x 16 output columns (tail rows, or entire small-M GEMMs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn f32_kernel_1x16(x: *const f32, wp: *const f32, kc: usize, y: *mut f32, add: bool) {
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    if add {
        c0 = _mm256_loadu_ps(y);
        c1 = _mm256_loadu_ps(y.add(8));
    }
    let mut p = wp;
    let mut kk = 0usize;
    while kk < kc {
        let b = _mm256_broadcast_ss(&*x.add(kk));
        c0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p), c0);
        c1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(p.add(8)), c1);
        p = p.add(16);
        kk += 1;
    }
    _mm256_storeu_ps(y, c0);
    _mm256_storeu_ps(y.add(8), c1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]


    /// One 16-column panel tile: tokens `[r0, r0+rm)` x cols `[c0, c0+16)`,
    /// weights panel-packed `[k][16]` for this panel only.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_tile_f32_panel(x: *const f32, k: usize, wp: *const f32, n: usize, y: *mut f32, r0: usize, rm: usize, c0: usize) {
        const KC: usize = 256;
        let mut kb = 0usize;
        while kb < k {
            let kc = KC.min(k - kb);
            let add = kb > 0;
            let chunk = wp.add(kb * 16);
            let mut rr = 0usize;
            while rr + 6 <= rm {
                f32_kernel_6x16(x.add((r0 + rr) * k + kb), k, chunk, kc, y.add((r0 + rr) * n + c0), n, add);
                rr += 6;
            }
            while rr < rm {
                f32_kernel_1x16(x.add((r0 + rr) * k + kb), chunk, kc, y.add((r0 + rr) * n + c0), add);
                rr += 1;
            }
            kb += KC;
        }
    }

    /// Blocked attention scores over a position sub-range `j_start..=j_end`:
    /// 8 consecutive query rows (same head) share every K row load. Query b's
    /// head slice starts at `q + b*q_stride + head_off`; K row for position j
    /// is at `k_slab + slot(j)*hd` with `slot(j) = j % cap` if `sliding` else
    /// `j`. Writes `scores[b*scores_stride + (j-j_base)] = dot(q_b,k_j)*scale`
    /// for `j_lo_b[b] <= j <= poses[b]` and 0 outside. Splitting the position
    /// range into tiles lets several query heads of one GQA group reuse the
    /// same L1-resident K tile. Requires hd % 8 == 0.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_scores_8q_range(
        q: *const f32,
        q_stride: usize,
        head_off: usize,
        k_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_base: usize,
        j_start: usize,
        j_end: usize,
        poses: &[usize; 8],
        j_lo_b: &[usize; 8],
        scale: f32,
        scores: *mut f32,
        scores_stride: usize,
    ) {
        debug_assert_eq!(hd % 8, 0);
        let qp0 = q.add(head_off);
        let qp1 = q.add(q_stride + head_off);
        let qp2 = q.add(2 * q_stride + head_off);
        let qp3 = q.add(3 * q_stride + head_off);
        let qp4 = q.add(4 * q_stride + head_off);
        let qp5 = q.add(5 * q_stride + head_off);
        let qp6 = q.add(6 * q_stride + head_off);
        let qp7 = q.add(7 * q_stride + head_off);
        let mut j = j_start;
        let mut slot = if sliding { j_start % cap } else { j_start };
        // Process two K rows at a time: each query load feeds both rows, so
        // per 2 rows x 8 queries the kernel issues 12 loads + 16 FMAs instead
        // of 18 loads + 16 FMAs. The per-(query,K) FMA order and hsum are
        // unchanged, so results are bit-identical to the single-row loop.
        while j < j_end {
            let slot1 = if sliding {
                if slot + 1 == cap { 0 } else { slot + 1 }
            } else {
                slot + 1
            };
            let idx = j - j_base;
            // Query rows 0..4.
            {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c < hd {
                    let kv0 = _mm256_loadu_ps(k_slab.add(slot * hd + c));
                    let kv1 = _mm256_loadu_ps(k_slab.add(slot1 * hd + c));
                    let q0 = _mm256_loadu_ps(qp0.add(c));
                    let q1 = _mm256_loadu_ps(qp1.add(c));
                    let q2 = _mm256_loadu_ps(qp2.add(c));
                    let q3 = _mm256_loadu_ps(qp3.add(c));
                    a0 = _mm256_fmadd_ps(q0, kv0, a0);
                    a1 = _mm256_fmadd_ps(q0, kv1, a1);
                    a2 = _mm256_fmadd_ps(q1, kv0, a2);
                    a3 = _mm256_fmadd_ps(q1, kv1, a3);
                    a4 = _mm256_fmadd_ps(q2, kv0, a4);
                    a5 = _mm256_fmadd_ps(q2, kv1, a5);
                    a6 = _mm256_fmadd_ps(q3, kv0, a6);
                    a7 = _mm256_fmadd_ps(q3, kv1, a7);
                    c += 8;
                }
                *scores.add(idx) = if j >= j_lo_b[0] && j <= poses[0] { hsum256(a0) * scale } else { 0.0 };
                *scores.add(idx + 1) = if j + 1 >= j_lo_b[0] && j + 1 <= poses[0] { hsum256(a1) * scale } else { 0.0 };
                *scores.add(scores_stride + idx) = if j >= j_lo_b[1] && j <= poses[1] { hsum256(a2) * scale } else { 0.0 };
                *scores.add(scores_stride + idx + 1) = if j + 1 >= j_lo_b[1] && j + 1 <= poses[1] { hsum256(a3) * scale } else { 0.0 };
                *scores.add(2 * scores_stride + idx) = if j >= j_lo_b[2] && j <= poses[2] { hsum256(a4) * scale } else { 0.0 };
                *scores.add(2 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[2] && j + 1 <= poses[2] { hsum256(a5) * scale } else { 0.0 };
                *scores.add(3 * scores_stride + idx) = if j >= j_lo_b[3] && j <= poses[3] { hsum256(a6) * scale } else { 0.0 };
                *scores.add(3 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[3] && j + 1 <= poses[3] { hsum256(a7) * scale } else { 0.0 };
            }
            // Query rows 4..8.
            {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c < hd {
                    let kv0 = _mm256_loadu_ps(k_slab.add(slot * hd + c));
                    let kv1 = _mm256_loadu_ps(k_slab.add(slot1 * hd + c));
                    let q0 = _mm256_loadu_ps(qp4.add(c));
                    let q1 = _mm256_loadu_ps(qp5.add(c));
                    let q2 = _mm256_loadu_ps(qp6.add(c));
                    let q3 = _mm256_loadu_ps(qp7.add(c));
                    a0 = _mm256_fmadd_ps(q0, kv0, a0);
                    a1 = _mm256_fmadd_ps(q0, kv1, a1);
                    a2 = _mm256_fmadd_ps(q1, kv0, a2);
                    a3 = _mm256_fmadd_ps(q1, kv1, a3);
                    a4 = _mm256_fmadd_ps(q2, kv0, a4);
                    a5 = _mm256_fmadd_ps(q2, kv1, a5);
                    a6 = _mm256_fmadd_ps(q3, kv0, a6);
                    a7 = _mm256_fmadd_ps(q3, kv1, a7);
                    c += 8;
                }
                *scores.add(4 * scores_stride + idx) = if j >= j_lo_b[4] && j <= poses[4] { hsum256(a0) * scale } else { 0.0 };
                *scores.add(4 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[4] && j + 1 <= poses[4] { hsum256(a1) * scale } else { 0.0 };
                *scores.add(5 * scores_stride + idx) = if j >= j_lo_b[5] && j <= poses[5] { hsum256(a2) * scale } else { 0.0 };
                *scores.add(5 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[5] && j + 1 <= poses[5] { hsum256(a3) * scale } else { 0.0 };
                *scores.add(6 * scores_stride + idx) = if j >= j_lo_b[6] && j <= poses[6] { hsum256(a4) * scale } else { 0.0 };
                *scores.add(6 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[6] && j + 1 <= poses[6] { hsum256(a5) * scale } else { 0.0 };
                *scores.add(7 * scores_stride + idx) = if j >= j_lo_b[7] && j <= poses[7] { hsum256(a6) * scale } else { 0.0 };
                *scores.add(7 * scores_stride + idx + 1) = if j + 1 >= j_lo_b[7] && j + 1 <= poses[7] { hsum256(a7) * scale } else { 0.0 };
            }
            j += 2;
            if sliding {
                let mut s = slot + 2;
                if s >= cap {
                    s -= cap;
                }
                if s >= cap {
                    s -= cap;
                }
                slot = s;
            } else {
                slot += 2;
            }
        }
        if j <= j_end {
            let kp = k_slab.add(slot * hd);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut c = 0usize;
            while c < hd {
                let kv = _mm256_loadu_ps(kp.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(c)), kv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(c)), kv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2.add(c)), kv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3.add(c)), kv, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(qp4.add(c)), kv, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(qp5.add(c)), kv, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(qp6.add(c)), kv, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(qp7.add(c)), kv, a7);
                c += 8;
            }
            let idx = j - j_base;
            *scores.add(idx) = if j >= j_lo_b[0] && j <= poses[0] { hsum256(a0) * scale } else { 0.0 };
            *scores.add(scores_stride + idx) = if j >= j_lo_b[1] && j <= poses[1] { hsum256(a1) * scale } else { 0.0 };
            *scores.add(2 * scores_stride + idx) = if j >= j_lo_b[2] && j <= poses[2] { hsum256(a2) * scale } else { 0.0 };
            *scores.add(3 * scores_stride + idx) = if j >= j_lo_b[3] && j <= poses[3] { hsum256(a3) * scale } else { 0.0 };
            *scores.add(4 * scores_stride + idx) = if j >= j_lo_b[4] && j <= poses[4] { hsum256(a4) * scale } else { 0.0 };
            *scores.add(5 * scores_stride + idx) = if j >= j_lo_b[5] && j <= poses[5] { hsum256(a5) * scale } else { 0.0 };
            *scores.add(6 * scores_stride + idx) = if j >= j_lo_b[6] && j <= poses[6] { hsum256(a6) * scale } else { 0.0 };
            *scores.add(7 * scores_stride + idx) = if j >= j_lo_b[7] && j <= poses[7] { hsum256(a7) * scale } else { 0.0 };
        }
    }

    /// Blocked attention scores over the full `j_lo..=poses[7]` range.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_scores_8q(
        q: *const f32,
        q_stride: usize,
        head_off: usize,
        k_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_lo: usize,
        poses: &[usize; 8],
        j_lo_b: &[usize; 8],
        scale: f32,
        scores: *mut f32,
        scores_stride: usize,
    ) {
        attn_scores_8q_range(
            q, q_stride, head_off, k_slab, cap, sliding, hd, j_lo, j_lo, poses[7], poses, j_lo_b, scale,
            scores, scores_stride,
        );
    }

    /// Blocked attention values over a position sub-range `j_start..=j_end`:
    /// 8 query rows share every V row load. `scores` rows hold softmax weights
    /// indexed by `j - j_base`; starts from zero unless `accumulate` is set,
    /// in which case it adds onto the existing `out` (same per-element FMA
    /// order as a single full-range pass, so tiled calls are bit-identical).
    /// Writes `out + b*out_stride + head_off` for each query b. Requires
    /// hd % 8 == 0.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_values_8q_range(
        v_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_base: usize,
        j_start: usize,
        j_end: usize,
        scores: *const f32,
        scores_stride: usize,
        out: *mut f32,
        out_stride: usize,
        head_off: usize,
        accumulate: bool,
    ) {
        debug_assert_eq!(hd % 8, 0);
        let mut c = 0usize;
        // Process two 8-float column chunks at once for 4 query rows: each
        // score broadcast feeds both V chunks, cutting score-broadcast
        // instructions in half (28 vs 34 instructions per row per 2 chunks).
        // Per-element FMA order over positions is unchanged (bit-identical).
        while c + 16 <= hd {
            // Query rows 0..4, column chunks c and c+8.
            {
                let o0 = out.add(head_off + c);
                let o1 = out.add(out_stride + head_off + c);
                let o2 = out.add(2 * out_stride + head_off + c);
                let o3 = out.add(3 * out_stride + head_off + c);
                let s0 = scores;
                let s1 = scores.add(scores_stride);
                let s2 = scores.add(2 * scores_stride);
                let s3 = scores.add(3 * scores_stride);
                let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) = if accumulate {
                    (
                        _mm256_loadu_ps(o0),
                        _mm256_loadu_ps(o0.add(8)),
                        _mm256_loadu_ps(o1),
                        _mm256_loadu_ps(o1.add(8)),
                        _mm256_loadu_ps(o2),
                        _mm256_loadu_ps(o2.add(8)),
                        _mm256_loadu_ps(o3),
                        _mm256_loadu_ps(o3.add(8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let mut j = j_start;
                let mut slot = if sliding { j_start % cap } else { j_start };
                while j <= j_end {
                    let vv0 = _mm256_loadu_ps(v_slab.add(slot * hd + c));
                    let vv1 = _mm256_loadu_ps(v_slab.add(slot * hd + c + 8));
                    let idx = j - j_base;
                    let w0 = _mm256_broadcast_ss(&*s0.add(idx));
                    let w1 = _mm256_broadcast_ss(&*s1.add(idx));
                    let w2 = _mm256_broadcast_ss(&*s2.add(idx));
                    let w3 = _mm256_broadcast_ss(&*s3.add(idx));
                    a00 = _mm256_fmadd_ps(w0, vv0, a00);
                    a01 = _mm256_fmadd_ps(w0, vv1, a01);
                    a10 = _mm256_fmadd_ps(w1, vv0, a10);
                    a11 = _mm256_fmadd_ps(w1, vv1, a11);
                    a20 = _mm256_fmadd_ps(w2, vv0, a20);
                    a21 = _mm256_fmadd_ps(w2, vv1, a21);
                    a30 = _mm256_fmadd_ps(w3, vv0, a30);
                    a31 = _mm256_fmadd_ps(w3, vv1, a31);
                    j += 1;
                    slot += 1;
                    if sliding && slot == cap {
                        slot = 0;
                    }
                }
                _mm256_storeu_ps(o0, a00);
                _mm256_storeu_ps(o0.add(8), a01);
                _mm256_storeu_ps(o1, a10);
                _mm256_storeu_ps(o1.add(8), a11);
                _mm256_storeu_ps(o2, a20);
                _mm256_storeu_ps(o2.add(8), a21);
                _mm256_storeu_ps(o3, a30);
                _mm256_storeu_ps(o3.add(8), a31);
            }
            // Query rows 4..8, column chunks c and c+8.
            {
                let o0 = out.add(4 * out_stride + head_off + c);
                let o1 = out.add(5 * out_stride + head_off + c);
                let o2 = out.add(6 * out_stride + head_off + c);
                let o3 = out.add(7 * out_stride + head_off + c);
                let s0 = scores.add(4 * scores_stride);
                let s1 = scores.add(5 * scores_stride);
                let s2 = scores.add(6 * scores_stride);
                let s3 = scores.add(7 * scores_stride);
                let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) = if accumulate {
                    (
                        _mm256_loadu_ps(o0),
                        _mm256_loadu_ps(o0.add(8)),
                        _mm256_loadu_ps(o1),
                        _mm256_loadu_ps(o1.add(8)),
                        _mm256_loadu_ps(o2),
                        _mm256_loadu_ps(o2.add(8)),
                        _mm256_loadu_ps(o3),
                        _mm256_loadu_ps(o3.add(8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let mut j = j_start;
                let mut slot = if sliding { j_start % cap } else { j_start };
                while j <= j_end {
                    let vv0 = _mm256_loadu_ps(v_slab.add(slot * hd + c));
                    let vv1 = _mm256_loadu_ps(v_slab.add(slot * hd + c + 8));
                    let idx = j - j_base;
                    let w0 = _mm256_broadcast_ss(&*s0.add(idx));
                    let w1 = _mm256_broadcast_ss(&*s1.add(idx));
                    let w2 = _mm256_broadcast_ss(&*s2.add(idx));
                    let w3 = _mm256_broadcast_ss(&*s3.add(idx));
                    a00 = _mm256_fmadd_ps(w0, vv0, a00);
                    a01 = _mm256_fmadd_ps(w0, vv1, a01);
                    a10 = _mm256_fmadd_ps(w1, vv0, a10);
                    a11 = _mm256_fmadd_ps(w1, vv1, a11);
                    a20 = _mm256_fmadd_ps(w2, vv0, a20);
                    a21 = _mm256_fmadd_ps(w2, vv1, a21);
                    a30 = _mm256_fmadd_ps(w3, vv0, a30);
                    a31 = _mm256_fmadd_ps(w3, vv1, a31);
                    j += 1;
                    slot += 1;
                    if sliding && slot == cap {
                        slot = 0;
                    }
                }
                _mm256_storeu_ps(o0, a00);
                _mm256_storeu_ps(o0.add(8), a01);
                _mm256_storeu_ps(o1, a10);
                _mm256_storeu_ps(o1.add(8), a11);
                _mm256_storeu_ps(o2, a20);
                _mm256_storeu_ps(o2.add(8), a21);
                _mm256_storeu_ps(o3, a30);
                _mm256_storeu_ps(o3.add(8), a31);
            }
            c += 16;
        }
        while c < hd {
            let (mut o0, mut o1, mut o2, mut o3, mut o4, mut o5, mut o6, mut o7) = if accumulate {
                (
                    _mm256_loadu_ps(out.add(head_off + c)),
                    _mm256_loadu_ps(out.add(out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(2 * out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(3 * out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(4 * out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(5 * out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(6 * out_stride + head_off + c)),
                    _mm256_loadu_ps(out.add(7 * out_stride + head_off + c)),
                )
            } else {
                (
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                )
            };
            let mut j = j_start;
            let mut slot = if sliding { j_start % cap } else { j_start };
            while j <= j_end {
                let vv = _mm256_loadu_ps(v_slab.add(slot * hd + c));
                let idx = j - j_base;
                o0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(idx)), vv, o0);
                o1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(scores_stride + idx)), vv, o1);
                o2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(2 * scores_stride + idx)), vv, o2);
                o3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(3 * scores_stride + idx)), vv, o3);
                o4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(4 * scores_stride + idx)), vv, o4);
                o5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(5 * scores_stride + idx)), vv, o5);
                o6 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(6 * scores_stride + idx)), vv, o6);
                o7 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(7 * scores_stride + idx)), vv, o7);
                j += 1;
                slot += 1;
                if sliding && slot == cap {
                    slot = 0;
                }
            }
            _mm256_storeu_ps(out.add(head_off + c), o0);
            _mm256_storeu_ps(out.add(out_stride + head_off + c), o1);
            _mm256_storeu_ps(out.add(2 * out_stride + head_off + c), o2);
            _mm256_storeu_ps(out.add(3 * out_stride + head_off + c), o3);
            _mm256_storeu_ps(out.add(4 * out_stride + head_off + c), o4);
            _mm256_storeu_ps(out.add(5 * out_stride + head_off + c), o5);
            _mm256_storeu_ps(out.add(6 * out_stride + head_off + c), o6);
            _mm256_storeu_ps(out.add(7 * out_stride + head_off + c), o7);
            c += 8;
        }
    }

    /// Blocked attention values over the full `j_lo..=j_hi` range.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_values_8q(
        v_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_lo: usize,
        j_hi: usize,
        scores: *const f32,
        scores_stride: usize,
        out: *mut f32,
        out_stride: usize,
        head_off: usize,
    ) {
        attn_values_8q_range(
            v_slab, cap, sliding, hd, j_lo, j_lo, j_hi, scores, scores_stride, out, out_stride, head_off,
            false,
        );
    }

    /// Same output as `attn_scores_8q` (bit-identical), but processes two
    /// adjacent K positions per pass over four queries: each query chunk is
    /// loaded once and applied to both K rows, cutting Q load-port traffic
    /// (6 loads / 8 FMAs vs 9 / 8). Accumulation order per score is unchanged.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_scores_8q_v2(
        q: *const f32,
        q_stride: usize,
        head_off: usize,
        k_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_lo: usize,
        poses: &[usize; 8],
        j_lo_b: &[usize; 8],
        scale: f32,
        scores: *mut f32,
        scores_stride: usize,
    ) {
        debug_assert_eq!(hd % 8, 0);
        let qps = [
            q.add(head_off),
            q.add(q_stride + head_off),
            q.add(2 * q_stride + head_off),
            q.add(3 * q_stride + head_off),
            q.add(4 * q_stride + head_off),
            q.add(5 * q_stride + head_off),
            q.add(6 * q_stride + head_off),
            q.add(7 * q_stride + head_off),
        ];
        let j_hi = poses[7];
        let mut j = j_lo;
        let mut slot = if sliding { j_lo % cap } else { j_lo };
        while j + 1 <= j_hi {
            let kp0 = k_slab.add(slot * hd);
            let mut slot1 = slot + 1;
            if sliding && slot1 == cap {
                slot1 = 0;
            }
            let kp1 = k_slab.add(slot1 * hd);
            for half in 0..2 {
                let base = half * 4;
                let mut a0 = [_mm256_setzero_ps(); 4];
                let mut a1 = [_mm256_setzero_ps(); 4];
                let mut c = 0usize;
                while c < hd {
                    let k0 = _mm256_loadu_ps(kp0.add(c));
                    let k1 = _mm256_loadu_ps(kp1.add(c));
                    for qi in 0..4 {
                        let qv = _mm256_loadu_ps(qps[base + qi].add(c));
                        a0[qi] = _mm256_fmadd_ps(qv, k0, a0[qi]);
                        a1[qi] = _mm256_fmadd_ps(qv, k1, a1[qi]);
                    }
                    c += 8;
                }
                let idx = j - j_lo;
                for qi in 0..4 {
                    let b = base + qi;
                    let s0 = hsum256(a0[qi]) * scale;
                    let s1 = hsum256(a1[qi]) * scale;
                    let lo = *j_lo_b.get_unchecked(b);
                    let hi = *poses.get_unchecked(b);
                    *scores.add(b * scores_stride + idx) = if j >= lo && j <= hi { s0 } else { 0.0 };
                    *scores.add(b * scores_stride + idx + 1) = if j + 1 >= lo && j + 1 <= hi { s1 } else { 0.0 };
                }
            }
            j += 2;
            slot += 2;
            if sliding {
                while slot >= cap {
                    slot -= cap;
                }
            }
        }
        if j <= j_hi {
            let kp = k_slab.add(slot * hd);
            let mut a = [_mm256_setzero_ps(); 8];
            let mut c = 0usize;
            while c < hd {
                let kv = _mm256_loadu_ps(kp.add(c));
                for b in 0..8 {
                    a[b] = _mm256_fmadd_ps(_mm256_loadu_ps(qps[b].add(c)), kv, a[b]);
                }
                c += 8;
            }
            let idx = j - j_lo;
            for b in 0..8 {
                let s = hsum256(a[b]) * scale;
                let lo = *j_lo_b.get_unchecked(b);
                let hi = *poses.get_unchecked(b);
                *scores.add(b * scores_stride + idx) = if j >= lo && j <= hi { s } else { 0.0 };
            }
        }
    }

    /// Same output as `attn_values_8q` (bit-identical per-element FMA order),
    /// tiling 4 queries x 2 c-chunks (16 dims) so each score weight feeds two
    /// V vectors and each 64-byte V cache line is consumed together: 6 loads
    /// per 8 FMAs vs 9 per 8, with half the score broadcasts. Requires hd % 8 == 0.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_values_8q_v2(
        v_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j_lo: usize,
        j_hi: usize,
        scores: *const f32,
        scores_stride: usize,
        out: *mut f32,
        out_stride: usize,
        head_off: usize,
    ) {
        debug_assert_eq!(hd % 8, 0);
        let mut c = 0usize;
        while c + 16 <= hd {
            for half in 0..2 {
                let base = half * 4;
                let mut o0 = [_mm256_setzero_ps(); 4];
                let mut o1 = [_mm256_setzero_ps(); 4];
                let mut j = j_lo;
                let mut slot = if sliding { j_lo % cap } else { j_lo };
                while j <= j_hi {
                    let vp = v_slab.add(slot * hd + c);
                    let v0 = _mm256_loadu_ps(vp);
                    let v1 = _mm256_loadu_ps(vp.add(8));
                    let idx = j - j_lo;
                    for qi in 0..4 {
                        let b = base + qi;
                        let w = _mm256_broadcast_ss(&*scores.add(b * scores_stride + idx));
                        o0[qi] = _mm256_fmadd_ps(w, v0, o0[qi]);
                        o1[qi] = _mm256_fmadd_ps(w, v1, o1[qi]);
                    }
                    j += 1;
                    slot += 1;
                    if sliding && slot == cap {
                        slot = 0;
                    }
                }
                for qi in 0..4 {
                    let b = base + qi;
                    _mm256_storeu_ps(out.add(b * out_stride + head_off + c), o0[qi]);
                    _mm256_storeu_ps(out.add(b * out_stride + head_off + c + 8), o1[qi]);
                }
            }
            c += 16;
        }
        while c < hd {
            let mut o = [_mm256_setzero_ps(); 8];
            let mut j = j_lo;
            let mut slot = if sliding { j_lo % cap } else { j_lo };
            while j <= j_hi {
                let vv = _mm256_loadu_ps(v_slab.add(slot * hd + c));
                let idx = j - j_lo;
                for b in 0..8 {
                    o[b] = _mm256_fmadd_ps(_mm256_broadcast_ss(&*scores.add(b * scores_stride + idx)), vv, o[b]);
                }
                j += 1;
                slot += 1;
                if sliding && slot == cap {
                    slot = 0;
                }
            }
            for b in 0..8 {
                _mm256_storeu_ps(out.add(b * out_stride + head_off + c), o[b]);
            }
            c += 8;
        }
    }

    /// Decode attention scores for a full GQA group of 4 query heads sharing
    /// one KV head: every K row is loaded once and applied to all 4 queries
    /// (vs. 4 separate `dot_f32` calls re-loading K from L1). The 32-wide
    /// step and `(s0+s1)+(s2+s3)` tree match `dot_f32` exactly, so scores
    /// are bit-identical. `q` points at the group's first head (heads are
    /// consecutive, stride `hd`); writes `scores[g*npos + (j-j0)]` for
    /// `j0 <= j <= p`. Requires `hd % 32 == 0`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_scores_gqa(
        q: *const f32,
        k_slab: *const f32,
        cap: usize,
        sliding: bool,
        hd: usize,
        j0: usize,
        p: usize,
        scale: f32,
        scores: *mut f32,
        npos: usize,
    ) {
        debug_assert_eq!(hd % 32, 0);
        let mut slot = if sliding {
            if j0 < cap { j0 } else { j0 % cap }
        } else {
            j0
        };
        for idx in 0..npos {
            let j = j0 + idx;
            debug_assert!(j <= p);
            let kp = k_slab.add(slot * hd);
            let mut a = [_mm256_setzero_ps(); 16];
            let mut c = 0usize;
            while c + 32 <= hd {
                let k0 = _mm256_loadu_ps(kp.add(c));
                let k1 = _mm256_loadu_ps(kp.add(c + 8));
                let k2 = _mm256_loadu_ps(kp.add(c + 16));
                let k3 = _mm256_loadu_ps(kp.add(c + 24));
                for g in 0..4 {
                    let qp = q.add(g * hd + c);
                    a[g * 4] = _mm256_fmadd_ps(_mm256_loadu_ps(qp), k0, a[g * 4]);
                    a[g * 4 + 1] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(8)), k1, a[g * 4 + 1]);
                    a[g * 4 + 2] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(16)), k2, a[g * 4 + 2]);
                    a[g * 4 + 3] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(24)), k3, a[g * 4 + 3]);
                }
                c += 32;
            }
            for g in 0..4 {
                *scores.add(g * npos + idx) =
                    hsum256(_mm256_add_ps(_mm256_add_ps(a[g * 4], a[g * 4 + 1]), _mm256_add_ps(a[g * 4 + 2], a[g * 4 + 3]))) * scale;
            }
            slot += 1;
            if sliding && slot == cap {
                slot = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn attn_scores_gqa_matches_dot_f32() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x5eed1234u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for &(hd, cap, sliding, j0, p) in &[
            (128usize, 512usize, false, 0usize, 300usize),
            (128, 512, false, 200, 511),
            (128, 256, true, 900, 1100),
            (64, 128, false, 0, 5),
            (32, 64, true, 63, 100),
        ] {
            let npos = p + 1 - j0;
            let mut q = vec![0f32; 4 * hd];
            for v in q.iter_mut() {
                *v = rnd();
            }
            let mut k = vec![0f32; cap * hd];
            for v in k.iter_mut() {
                *v = rnd();
            }
            let scale = 0.37f32;
            let mut scores = vec![-1f32; 4 * npos];
            unsafe {
                avx2::attn_scores_gqa(q.as_ptr(), k.as_ptr(), cap, sliding, hd, j0, p, scale, scores.as_mut_ptr(), npos);
            }
            for (idx, j) in (j0..=p).enumerate() {
                let slot = if sliding { j % cap } else { j };
                let kj = &k[slot * hd..(slot + 1) * hd];
                for g in 0..4 {
                    let want = dot_f32(&q[g * hd..(g + 1) * hd], kj) * scale;
                    let got = scores[g * npos + idx];
                    assert_eq!(got.to_bits(), want.to_bits(), "hd={hd} cap={cap} sliding={sliding} j={j} g={g}");
                }
            }
        }
    }

    #[test]
    fn fused_q6k_8t_matches_single_token() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x12345678u64;
        let cols = 2048usize;
        let nblk = cols / QK_K;
        // Fabricate a Q6_K row: random quant bytes, finite scale d = 0.5.
        let mut row = vec![0u8; nblk * Q6_K_BLOCK_BYTES];
        for b in row.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..nblk {
            row[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        let mut x = vec![0f32; 8 * cols];
        for v in x.iter_mut() {
            *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let xq = XQuant::new(&x, 8, cols, false, true);
        let mut out = [0f32; 8];
        unsafe { avx2::dot_q6k_row_q8_8t(&row, &xq, 0, &mut out) };
        let mut maxref = 0f32;
        let mut maxdiff = 0f32;
        for k in 0..8 {
            let r = dot_q6k_row_q8(&row, &xq, k);
            maxref = maxref.max(r.abs());
            maxdiff = maxdiff.max((out[k] - r).abs());
        }
        assert!(maxdiff <= 1e-3 + 1e-4 * maxref, "q6k 8t maxdiff {maxdiff} vs maxref {maxref}");
    }

    #[test]
    fn q6k_nt_v2_bit_exact_vs_legacy() {
        if !has_avx2() {
            return;
        }
        let mut s = 0xfeedfaceu64;
        let cols = 1024usize;
        let nblk = cols / QK_K;
        let mut row = vec![0u8; nblk * Q6_K_BLOCK_BYTES];
        for b in row.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..nblk {
            // varied finite f16 scales (0x3800=0.5, 0x3c00=1.0, 0x3400=0.25, 0x2000~2^-15).
            let d: u16 = [0x3800u16, 0x3c00, 0x3400, 0x2000][blk % 4];
            row[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&d.to_le_bytes());
        }
        let t = 17usize;
        let mut x = vec![0f32; t * cols];
        for v in x.iter_mut() {
            *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let xq = XQuant::new(&x, t, cols, false, true);
        for &t0 in &[0usize, 8, 3, 11] {
            for nt in 2..=8usize {
                if t0 + nt > t { continue; }
                let mut new = [0f32; 8];
                let mut old = [0f32; 8];
                unsafe {
                    match nt {
                        8 => {
                            avx2::dot_q6k_row_q8_8t(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_8t_impl_legacy::<true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_8t_impl_legacy::<false>(&row, &xq, t0, &mut old); }
                        }
                        7 => {
                            avx2::dot_q6k_row_q8_nt::<7>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<7, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<7, false>(&row, &xq, t0, &mut old); }
                        }
                        6 => {
                            avx2::dot_q6k_row_q8_nt::<6>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<6, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<6, false>(&row, &xq, t0, &mut old); }
                        }
                        5 => {
                            avx2::dot_q6k_row_q8_nt::<5>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<5, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<5, false>(&row, &xq, t0, &mut old); }
                        }
                        4 => {
                            avx2::dot_q6k_row_q8_nt::<4>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<4, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<4, false>(&row, &xq, t0, &mut old); }
                        }
                        3 => {
                            avx2::dot_q6k_row_q8_nt::<3>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<3, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<3, false>(&row, &xq, t0, &mut old); }
                        }
                        _ => {
                            avx2::dot_q6k_row_q8_nt::<2>(&row, &xq, t0, &mut new);
                            if t0 % 8 == 0 { avx2::dot_q6k_row_q8_nt_impl_legacy::<2, true>(&row, &xq, t0, &mut old); }
                            else { avx2::dot_q6k_row_q8_nt_impl_legacy::<2, false>(&row, &xq, t0, &mut old); }
                        }
                    }
                }
                for k in 0..nt {
                    assert_eq!(new[k].to_bits(), old[k].to_bits(), "t0={t0} nt={nt} k={k}: new={} old={}", new[k], old[k]);
                }
            }
        }
    }

    #[test]
    fn w6_gemm_matches_row_kernel() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x9abcdef0u64;
        let rows = 32usize;
        let cols = 512usize;
        let nblk = cols / QK_K;
        let mut raw = vec![0u8; rows * nblk * Q6_K_BLOCK_BYTES];
        for b in raw.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..rows * nblk {
            raw[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        let mat = Mat::from_q6k_raw(rows, cols, &raw);
        let pool = Pool::new(4);
        let w6 = mat.w6().expect("W6 repack available (opt-in path tested directly)");
        for &t in &[4usize, 8, 12] {
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let mut y = vec![0f32; t * rows];
            let xq6 = XQuant::new_gemm6(&x, t, cols, &pool);
            unsafe { matmul_q6k_gemm8x4(&pool, w6, &xq6.actb6, &xq6, t, &mut y) };
            // Reference: per-token single-row int8 kernel (same quantized
            // activations / scales, different summation grouping).
            let xq = XQuant::new(&x, t, cols, false, true);
            let stride = nblk * Q6_K_BLOCK_BYTES;
            let mut maxdiff = 0f32;
            let mut maxref = 0f32;
            for ti in 0..t {
                for r in 0..rows {
                    let row = &raw[r * stride..(r + 1) * stride];
                    let rf = dot_q6k_row_q8(row, &xq, ti);
                    maxref = maxref.max(rf.abs());
                    maxdiff = maxdiff.max((y[ti * rows + r] - rf).abs());
                }
            }
            assert!(maxdiff <= 1e-3 + 1e-4 * maxref, "w6 t={t} maxdiff {maxdiff} vs maxref {maxref}");
        }
    }

    #[test]
    fn q6_exact_matches_generic_bits() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x51ab3d9u64;
        let rows = 32usize;
        let cols = 512usize;
        let nblk = cols / QK_K;
        // Random scale bytes too (not just d), to exercise dsc products.
        let mut raw = vec![0u8; rows * nblk * Q6_K_BLOCK_BYTES];
        for b in raw.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..rows * nblk {
            raw[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
            // Keep scale bytes finite/moderate like real checkpoints.
            for g in 0..16 {
                raw[blk * Q6_K_BLOCK_BYTES + 192 + g] = ((lcg(&mut s) % 41) as i32 - 20) as u8;
            }
        }
        let mat = Mat::from_q6k_raw(rows, cols, &raw);
        let pool = Pool::new(4);
        let w6e = mat.q6e().expect("bit-exact Q6 repack available");
        for &t in &[4usize, 8, 12, 16, 20, 24] {
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let mut y = vec![0f32; t * rows];
            let xq = XQuant::new_no_actb_par(&x, t, cols, false, true, &pool);
            unsafe { matmul_q6k_exact(&pool, w6e, &xq, t, &mut y) };
            // Reference: generic multi-token kernel tiling (8t tiles plus
            // exact-size nt tails), same XQuant instance.
            let stride = nblk * Q6_K_BLOCK_BYTES;
            let mut want = vec![0f32; t * rows];
            let mut t0 = 0usize;
            while t0 < t {
                let rem = (t - t0).min(8);
                for r in 0..rows {
                    let row = &raw[r * stride..(r + 1) * stride];
                    let mut out = [0f32; 8];
                    unsafe {
                        match rem {
                            8 => avx2::dot_q6k_row_q8_8t(row, &xq, t0, &mut out),
                            4 => avx2::dot_q6k_row_q8_nt::<4>(row, &xq, t0, &mut out),
                            n => {
                                for k in 0..n {
                                    out[k] = dot_q6k_row_q8(row, &xq, t0 + k);
                                }
                            }
                        }
                    }
                    for k in 0..rem {
                        want[(t0 + k) * rows + r] = out[k];
                    }
                }
                t0 += rem;
            }
            for i in 0..t * rows {
                assert_eq!(
                    y[i].to_bits(),
                    want[i].to_bits(),
                    "q6_exact bits t={t} i={i} got {} want {}",
                    y[i], want[i]
                );
            }
            // Same bits when driving the two-token tile directly (token
            // pairs (0,1), (2,3), ... over every 8-row tile), independent
            // of the dispatch/panel loop in `matmul_q6k_exact`.
            let mut y2 = vec![0f32; t * rows];
            for wt in 0..rows / 8 {
                let mut tok = 0usize;
                while tok < t {
                    unsafe { tile_8x2_q6e(w6e, &xq, y2.as_mut_ptr(), wt, tok) };
                    tok += 2;
                }
            }
            for i in 0..t * rows {
                assert_eq!(
                    y2[i].to_bits(),
                    want[i].to_bits(),
                    "q6_exact 8x2 bits t={t} i={i} got {} want {}",
                    y2[i], want[i]
                );
            }
        }
    }

    #[test]
    fn gemm8x8_fast_xquant_matches_full() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x1234abcdu64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let pool = Pool::new(4);
        for &(t, cols) in &[(16usize, 256usize), (4, 512), (68, 2048)] {
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = rnd();
            }
            let full = XQuant::new(&x, t, cols, true, false);
            let fast = XQuant::new_gemm8x8(&x, t, cols, &pool);
            assert_eq!(fast.s32, full.s32, "s32 t={t} cols={cols}");
            assert_eq!(fast.sum32, full.sum32, "sum32 t={t} cols={cols}");
            assert_eq!(fast.actb.ng, full.actb.ng);
            assert_eq!(fast.actb.ntt, full.actb.ntt);
            assert_eq!(fast.actb.b, full.actb.b, "actb t={t} cols={cols}");
        }
    }

    #[test]
    fn gemm8x8_matches_single_token() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x77aa55u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for &(rows, cols, t) in &[(16usize, 256usize, 8usize), (64, 512, 16), (128, 2048, 64)] {
            let mut data = Vec::new();
            for _ in 0..rows {
                let mut fr = vec![0f32; cols];
                for v in fr.iter_mut() {
                    *v = rnd() * 0.1;
                }
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let mat = Mat::from_q4k_quantized(rows, cols, data);
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = rnd();
            }
            let pool = Pool::new(4);
            let mut y = vec![0f32; t * rows];
            mat.matmul(&x, t, &mut y, &pool);
            // Also always exercise the 8x8-kernel entry point directly
            // (mat.matmul only selects it above BRR_GEMM8X8_MIN_T).
            let xq_g = XQuant::new_gemm8x8(&x, t, cols, &pool);
            let mut yg = vec![0f32; t * rows];
            unsafe {
                matmul_q4k_gemm8x8(&pool, mat.w8().expect("w8"), &xq_g.actb, &xq_g, t, &mut yg);
            }
            // Reference via single-token int8 dots (same quantized
            // activations as the 8x8 kernel).
            let xq = XQuant::new(&x, t, cols, true, false);
            let MatData::Q4K(w) = &mat.data else { unreachable!() };
            let stride = cols / QK_K * Q4_K_PACKED_BYTES;
            for r in 0..rows {
                let row = &w[r * stride..(r + 1) * stride];
                for tt in 0..t {
                    let want = dot_q4k_row_q8(row, &xq, tt);
                    let got = y[tt * rows + r];
                    assert!(
                        (got - want).abs() <= 1e-3 + 1e-4 * want.abs(),
                        "gemm8x8 rows={rows} cols={cols} t={t} r={r} tt={tt} got {got} want {want}"
                    );
                    let got8 = yg[tt * rows + r];
                    assert!(
                        (got8 - want).abs() <= 1e-3 + 1e-4 * want.abs(),
                        "gemm8x8-direct rows={rows} cols={cols} t={t} r={r} tt={tt} got {got8} want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm8x8_dispatch_bit_exact_vs_tile_8x4() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x2468ace0u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for &(rows, cols, t) in &[(8usize, 256usize, 8usize), (16, 256, 12), (24, 512, 8), (40, 512, 16), (64, 2048, 8), (32, 7680, 8)] {
            let mut data = Vec::new();
            for _ in 0..rows {
                let mut fr = vec![0f32; cols];
                for v in fr.iter_mut() {
                    *v = rnd() * 0.1;
                }
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let mat = Mat::from_q4k_quantized(rows, cols, data);
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = rnd();
            }
            let pool = Pool::new(4);
            let xq = XQuant::new_gemm8x8(&x, t, cols, &pool);
            let w8 = mat.w8().expect("w8");
            let mut got = vec![0f32; t * rows];
            unsafe { matmul_q4k_gemm8x8(&pool, w8, &xq.actb, &xq, t, &mut got); }
            let mut want = vec![0f32; t * rows];
            unsafe {
                for tt in 0..xq.actb.ntt {
                    for wt in 0..w8.nwt {
                        tile_8x4(w8, &xq.actb, &xq, want.as_mut_ptr(), wt, tt * 4);
                    }
                }
            }
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "dispatch bit mismatch rows={rows} cols={cols} t={t} i={i} got {} want {}", got[i], want[i]);
            }
            let mut gotm = vec![0f32; t * rows];
            unsafe { matmul_q4k_gemm8x8_multi(&pool, &[w8], &[gotm.as_mut_ptr() as usize], &xq, t); }
            for i in 0..got.len() {
                assert_eq!(gotm[i].to_bits(), want[i].to_bits(), "multi bit mismatch rows={rows} cols={cols} t={t} i={i}");
            }
        }
    }

    #[test]
    fn f32_panel_matmul_matches_dequant_dot() {
        if !has_avx2() {
            return;
        }
        // Exercise the panel path specifically, calling it directly:
        // going through `matmul` dispatch would need BRR_NO_GEMM8X8=1,
        // a process-global env var that races with parallel tests
        // setting/removing it (observed flaky failure in the full
        // parallel suite; passes isolated and serial).
        let mut st = 0xc0ffeeu64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        // Q4_K mat 48x512 (not multiple of 64 rows: exercises partial panel)
        let (rows, cols, t) = (48usize, 512usize, 256usize);
        let mut x = vec![0f32; t * cols];
        for v in x.iter_mut() {
            *v = rnd();
        }
        let mut frow = vec![0f32; cols];
        for v in frow.iter_mut() {
            *v = rnd() * 0.1;
        }
        let packed = crate::quant::quantize_q4k_row(&frow);
        let mut data = Vec::new();
        for _ in 0..rows {
            let mut fr = vec![0f32; cols];
            for v in fr.iter_mut() {
                *v = rnd() * 0.1;
            }
            data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
        }
        let mat = Mat::from_q4k_quantized(rows, cols, data.clone());
        let pool = Pool::new(4);
        let mut y = vec![0f32; t * rows];
        mat.matmul_f32_panel(&x, t, &mut y, &pool);
        // Reference: dequantized f32 dots.
        let mut wr = vec![0f32; cols];
        for r in 0..rows {
            // dequant row r from packed data via Mat::dequant_row (model.rs impl is on Mat in model.rs; use quantize inverse here via dequant blocks)
            let stride = cols / QK_K * Q4_K_PACKED_BYTES;
            let row = &data[r * stride..(r + 1) * stride];
            for (bi, blk) in row.chunks_exact(Q4_K_PACKED_BYTES).enumerate() {
                crate::quant::dequant_q4k_block_opt(blk, &mut wr[bi * QK_K..(bi + 1) * QK_K]);
            }
            for tt in 0..t {
                let want = dot_f32(&wr, &x[tt * cols..(tt + 1) * cols]);
                let got = y[tt * rows + r];
                assert!((got - want).abs() <= 1e-3 + 1e-4 * want.abs(), "f32panel q4 r={r} tt={tt} got {got} want {want}");
            }
        }
        let _ = packed;
    }

    #[test]
    fn f32_panel_fused_matches_prebuilt_bitwise() {
        if !has_avx2() {
            return;
        }
        let pool = Pool::new(4);
        // Small (one panel block) and large t (multiple token/panel blocks)
        // shapes; the tiled fused loop must stay bit-identical to the
        // resident-panel reference for every tile boundary.
        for &(rows, cols, t) in &[(48usize, 512usize, 130usize), (192, 512, 300), (192, 2048, 300), (192, 2048, 800)] {
            let mut st = 0xfeedfaceu64;
            let mut rnd = move || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            };
            let mut data = Vec::new();
            for _ in 0..rows {
                let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let mat = Mat::from_q4k_quantized(rows, cols, data);
            let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
            let mut y1 = vec![0f32; t * rows];
            let mut y2 = vec![0f32; t * rows];
            mat.matmul_f32_panel(&x, t, &mut y1, &pool);
            mat.matmul_f32_prebuilt(&x, t, &mut y2, &pool);
            assert!(
                y1.iter().zip(y2.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                "fused f32 panel vs prebuilt bitwise mismatch rows={rows} cols={cols} t={t}"
            );
        }
    }

    /// Kernel-level t-split invariance: splitting one `matmul` of `t`
    /// tokens into sequential chunks (256-token chunks, final chunk
    /// merged to 256..=512, all multiples of 4; plus panel-regime
    /// %4!=0 splits) is bit-identical to the whole call for the
    /// dispatch regimes covered: Q4_K 8x8 GEMM (t>=64, t%4==0),
    /// resident Q6_K fp32 panel (t>=256), and Q4_K fused/resident
    /// panels. NOTE: model-level chunked prefill is still not
    /// bit-identical to a full forward — sliding-window ring writes
    /// and blocked-attention grouping are chunk-sensitive (see
    /// notes/w4_prefill_chunk.md); this test covers matmul kernels only.
    #[test]
    fn matmul_split_t_bit_parity() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x5eed_1234_abcd_9876u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let pool = Pool::new(4);
        // Q4_K (8x8 GEMM regime).
        {
            let (rows, cols) = (64usize, 512usize);
            let mut data = Vec::new();
            for _ in 0..rows {
                let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let mat = Mat::from_q4k_quantized(rows, cols, data);
            let mut mat2_data = Vec::new();
            for _ in 0..rows {
                let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                mat2_data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let mat2 = Mat::from_q4k_quantized(rows, cols, mat2_data);
            for &(t, splits) in &[(512usize, &[256usize, 256][..]), (768, &[256, 512]), (1024, &[256, 256, 512])] {
                let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
                let mut whole = vec![0f32; t * rows];
                mat.matmul(&x, t, &mut whole, &pool);
                let mut chunked = vec![0f32; t * rows];
                let mut off = 0usize;
                for &c in splits {
                    mat.matmul(&x[off * cols..(off + c) * cols], c, &mut chunked[off * rows..(off + c) * rows], &pool);
                    off += c;
                }
                assert_eq!(off, t);
                for i in 0..t * rows {
                    assert_eq!(whole[i].to_bits(), chunked[i].to_bits(), "Q4 split bits t={t} i={i}");
                }
                // matmul_many (fused Q4 multi-GEMM) splits identically.
                let mut whole0 = vec![0f32; t * rows];
                let mut whole1 = vec![0f32; t * rows];
                Mat::matmul_many(&[&mat, &mat2], &x, t, &mut [&mut whole0, &mut whole1], &pool);
                let mut chunked0 = vec![0f32; t * rows];
                let mut chunked1 = vec![0f32; t * rows];
                let mut off = 0usize;
                for &c in splits {
                    Mat::matmul_many(
                        &[&mat, &mat2],
                        &x[off * cols..(off + c) * cols],
                        c,
                        &mut [&mut chunked0[off * rows..(off + c) * rows], &mut chunked1[off * rows..(off + c) * rows]],
                        &pool,
                    );
                    off += c;
                }
                for i in 0..t * rows {
                    assert_eq!(whole0[i].to_bits(), chunked0[i].to_bits(), "Q4 many[0] split bits t={t} i={i}");
                    assert_eq!(whole1[i].to_bits(), chunked1[i].to_bits(), "Q4 many[1] split bits t={t} i={i}");
                }
            }
            // Tail-regime splits (t%4!=0, t>=256): dispatch now runs the
            // 8x8 GEMM on the `t&!3` prefix plus generic tail tokens by
            // default (see `gemm8x8_tq`), so whole-vs-split invariance
            // holds for splits aligned to multiples of 4 (tile grouping
            // and tail placement are then identical); unaligned splits
            // move tail tokens between the 8x8 and generic kernels,
            // whose groupings differ by a few ulp. The fp32-panel kernels
            // themselves remain split-invariant at any boundary (direct
            // calls below; fused == prebuilt bits are covered by
            // `f32_panel_fused_matches_prebuilt_bitwise`).
            for &(t, splits) in &[(1022usize, &[260usize, 260, 502][..]), (4098, &[2048, 2050])] {
                let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
                let mut whole = vec![0f32; t * rows];
                mat.matmul(&x, t, &mut whole, &pool);
                let mut chunked = vec![0f32; t * rows];
                let mut off = 0usize;
                for &c in splits {
                    mat.matmul(&x[off * cols..(off + c) * cols], c, &mut chunked[off * rows..(off + c) * rows], &pool);
                    off += c;
                }
                assert_eq!(off, t);
                for i in 0..t * rows {
                    assert_eq!(whole[i].to_bits(), chunked[i].to_bits(), "Q4 panel split bits t={t} i={i}");
                }
            }
            // Direct fp32-panel split invariance at unaligned boundaries.
            {
                let (t, splits) = (1022usize, &[258usize, 258, 506][..]);
                let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
                let mut whole = vec![0f32; t * rows];
                mat.matmul_f32_panel(&x, t, &mut whole, &pool);
                let mut chunked = vec![0f32; t * rows];
                let mut off = 0usize;
                for &c in splits {
                    mat.matmul_f32_panel(&x[off * cols..(off + c) * cols], c, &mut chunked[off * rows..(off + c) * rows], &pool);
                    off += c;
                }
                assert_eq!(off, t);
                for i in 0..t * rows {
                    assert_eq!(whole[i].to_bits(), chunked[i].to_bits(), "Q4 f32-panel split bits t={t} i={i}");
                }
            }
        }
        // Q6_K (resident panel regime at t>=256).
        {
            let (rows, cols) = (32usize, 512usize);
            let nblk = cols / QK_K;
            let mut raw = vec![0u8; rows * nblk * Q6_K_BLOCK_BYTES];
            for b in raw.iter_mut() {
                *b = (rnd().to_bits() & 0xff) as u8;
            }
            for blk in 0..rows * nblk {
                raw[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
                for g in 0..16 {
                    raw[blk * Q6_K_BLOCK_BYTES + 192 + g] = ((rnd().to_bits() % 41) as i32 - 20) as u8;
                }
            }
            let mat = Mat::from_q6k_raw(rows, cols, &raw);
            for &(t, splits) in &[(512usize, &[256usize, 256][..]), (768, &[256, 512]), (1022, &[258, 258, 506])] {
                let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
                let mut whole = vec![0f32; t * rows];
                mat.matmul(&x, t, &mut whole, &pool);
                let mut chunked = vec![0f32; t * rows];
                let mut off = 0usize;
                for &c in splits {
                    mat.matmul(&x[off * cols..(off + c) * cols], c, &mut chunked[off * rows..(off + c) * rows], &pool);
                    off += c;
                }
                for i in 0..t * rows {
                    assert_eq!(whole[i].to_bits(), chunked[i].to_bits(), "Q6 split bits t={t} i={i}: {} vs {}", whole[i], chunked[i]);
                }
            }
        }
    }

    #[test]
    fn f32_panel_q6_baked_shape_matches_fused_bitwise() {
        if !has_avx2() {
            return;
        }
        // Exercises the wave-4 baked Q6 tile defaults for [512x2048]
        // (NC=64/KC=512) at t=300 (RB=96 tiles + 12-row tail): the
        // resident-panel result must stay bit-identical to the fused
        // per-call panel path.
        let (rows, cols, t) = (512usize, 2048usize, 300usize);
        let nblk = cols / QK_K;
        let mut s = 0x1234_5678u64;
        let mut raw = vec![0u8; rows * nblk * Q6_K_BLOCK_BYTES];
        for b in raw.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        for blk in 0..rows * nblk {
            raw[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        let mat = Mat::from_q6k_raw(rows, cols, &raw);
        let mut x = vec![0f32; t * cols];
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let pool = Pool::new(4);
        let mut y1 = vec![0f32; t * rows];
        let mut y2 = vec![0f32; t * rows];
        mat.matmul_f32_panel(&x, t, &mut y1, &pool);
        mat.matmul_f32_prebuilt(&x, t, &mut y2, &pool);
        assert!(
            y1.iter().zip(y2.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
            "Q6 baked-shape prebuilt vs fused bitwise mismatch"
        );
    }

    #[test]
    fn f32_prebuilt_panel_matches_dequant_dot() {
        if !has_avx2() {
            return;
        }
        let mut st = 0xbeefcafeu64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        // rows=40 exercises both full 16-col panels and the partial tail;
        // t=300 exercises both 96-token row tiles and their 12-row tail.
        let (rows, cols, t) = (40usize, 512usize, 300usize);
        let mut data = Vec::new();
        for _ in 0..rows {
            let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
            data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
        }
        let mat = Mat::from_q4k_quantized(rows, cols, data);
        let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
        let pool = Pool::new(4);
        let mut y = vec![0f32; t * rows];
        assert!(mat.panel().is_some());
        mat.matmul_f32_prebuilt(&x, t, &mut y, &pool);
        let mut wr = vec![0f32; cols];
        for r in 0..rows {
            mat.dequant_row(r, &mut wr);
            for tt in 0..t {
                let want = dot_f32(&wr, &x[tt * cols..(tt + 1) * cols]);
                let got = y[tt * rows + r];
                assert!(
                    (got - want).abs() <= 1e-3 + 1e-4 * want.abs(),
                    "prebuilt panel r={r} tt={tt} got {got} want {want}"
                );
            }
        }
    }

    #[test]
    fn fused_nt_matches_single_token() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x5eed1234u64;
        let cols = 2048usize;
        // Q6_K row
        let nblk6 = cols / QK_K;
        let mut row6 = vec![0u8; nblk6 * Q6_K_BLOCK_BYTES];
        for b in row6.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..nblk6 {
            row6[blk * Q6_K_BLOCK_BYTES + 208..blk * Q6_K_BLOCK_BYTES + 210].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        // Q4_K packed row
        let nblk4 = cols / QK_K;
        let mut raw4 = vec![0u8; nblk4 * Q4_K_BLOCK_BYTES];
        for b in raw4.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..nblk4 {
            let o = blk * Q4_K_BLOCK_BYTES;
            raw4[o..o + 2].copy_from_slice(&0x3800u16.to_le_bytes());
            raw4[o + 2..o + 4].copy_from_slice(&0x3400u16.to_le_bytes());
        }
        let row4 = repack_q4k(&raw4);
        let mut x = vec![0f32; 16 * cols];
        for v in x.iter_mut() {
            *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let xq4 = XQuant::new(&x, 16, cols, true, false);
        let xq6 = XQuant::new(&x, 16, cols, false, true);
        macro_rules! check_nt {
            ($nt:literal, $t0:expr) => {{
                let mut out = [0f32; 8];
                unsafe { avx2::dot_q4k_row_q8_nt::<$nt>(&row4, &xq4, $t0, &mut out) };
                for k in 0..$nt {
                    let r = dot_q4k_row_q8(&row4, &xq4, $t0 + k);
                    assert!((out[k] - r).abs() <= 1e-3 + 1e-4 * r.abs(), "q4k nt={} t0={} k={} diff {}", $nt, $t0, k, (out[k] - r).abs());
                }
                let mut out6 = [0f32; 8];
                unsafe { avx2::dot_q6k_row_q8_nt::<$nt>(&row6, &xq6, $t0, &mut out6) };
                for k in 0..$nt {
                    let r = dot_q6k_row_q8(&row6, &xq6, $t0 + k);
                    assert!((out6[k] - r).abs() <= 1e-3 + 1e-4 * r.abs(), "q6k nt={} t0={} k={} diff {}", $nt, $t0, k, (out6[k] - r).abs());
                }
            }};
        }
        for &t0 in &[0usize, 3, 8] {
            check_nt!(3, t0);
            check_nt!(5, t0);
            check_nt!(6, t0);
            check_nt!(7, t0);
            check_nt!(2, t0);
            check_nt!(4, t0);
        }
    }

    #[test]
    fn softmax_avx2_matches_scalar() {
        let mut s = 0xabcdef01u64;
        let mut v: Vec<f32> = (0..1000).map(|_| ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 20.0 - 10.0).collect();
        let mut want = v.clone();
        // Scalar reference.
        {
            let m = want.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for x in want.iter_mut() {
                *x = (*x - m).exp();
                sum += *x;
            }
            for x in want.iter_mut() {
                *x /= sum;
            }
        }
        softmax_inplace(&mut v);
        let maxdiff = v.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let sum: f32 = v.iter().sum();
        assert!(maxdiff < 1e-5, "softmax maxdiff {maxdiff}");
        assert!((sum - 1.0).abs() < 1e-5, "softmax sum {sum}");
        // Degenerate inputs keep scalar semantics.
        let mut neg = vec![f32::NEG_INFINITY; 16];
        softmax_inplace(&mut neg);
        assert!(neg.iter().all(|x| x.is_nan()));
        let mut one = vec![3.25f32];
        softmax_inplace(&mut one);
        assert_eq!(one[0], 1.0);
    }

    /// The multi-accumulator max + nonpos-exp softmax must be bit-identical
    /// to the previous single-accumulator implementation (full-clamp exp)
    /// for every size/distribution, including degenerate and NaN inputs.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn softmax_bit_exact_vs_previous_impl() {
        if !has_avx2() {
            return;
        }
        use std::arch::x86_64::*;
        // Replica of the pre-change softmax_inplace_avx2.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn reference(v: &mut [f32]) {
            let n = v.len();
            if n == 0 {
                return;
            }
            let p = v.as_mut_ptr();
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut j = 0usize;
            while j + 8 <= n {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p.add(j)));
                j += 8;
            }
            let mut mx = avx2::hmax256(vmax);
            while j < n {
                mx = mx.max(*p.add(j));
                j += 1;
            }
            if !mx.is_finite() {
                let mut s = 0f32;
                for x in v.iter_mut() {
                    let e = (*x - mx).exp();
                    *x = e;
                    s += e;
                }
                let inv = 1.0 / s;
                for x in v.iter_mut() {
                    *x *= inv;
                }
                return;
            }
            let vmx = _mm256_set1_ps(mx);
            let mut vsum = _mm256_setzero_ps();
            j = 0;
            while j + 8 <= n {
                let e = avx2::exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(j)), vmx));
                _mm256_storeu_ps(p.add(j), e);
                vsum = _mm256_add_ps(vsum, e);
                j += 8;
            }
            let mut sum = avx2::hsum256(vsum);
            while j < n {
                let e = (*p.add(j) - mx).exp();
                *p.add(j) = e;
                sum += e;
                j += 1;
            }
            let vinv = _mm256_set1_ps(1.0 / sum);
            j = 0;
            while j + 8 <= n {
                _mm256_storeu_ps(p.add(j), _mm256_mul_ps(_mm256_loadu_ps(p.add(j)), vinv));
                j += 8;
            }
            while j < n {
                *p.add(j) = *p.add(j) * (1.0 / sum);
                j += 1;
            }
        }
        fn check(orig: &[f32]) {
            let mut got = orig.to_vec();
            let mut want = orig.to_vec();
            softmax_inplace(&mut got);
            unsafe { reference(&mut want) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "softmax bit mismatch n={} i={} orig={} got={} want={}", orig.len(), i, orig[i], g, w);
            }
        }
        let mut s = 0x1234_5678_9abc_def0u64;
        let rnd = |s: &mut u64| ((lcg(s) as f32) / (1u64 << 31) as f32);
        for &n in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 512, 1000, 1024, 4096, 8192] {
            for &(scale, off) in &[(20.0f32, 10.0f32), (2.0, 0.7), (400.0, 140.0), (0.02, 0.007)] {
                let v: Vec<f32> = (0..n).map(|_| rnd(&mut s) * scale - off).collect();
                check(&v);
            }
            if n > 0 {
                check(&vec![0.0f32; n]);
                let mut v: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.37).collect();
                check(&v);
                v[0] = 30.0;
                check(&v);
                // Sprinkle -inf (masked-entry-like) through a finite row.
                let mut v: Vec<f32> = (0..n).map(|_| rnd(&mut s) * 8.0 - 3.0).collect();
                for i in (0..n).step_by(17) {
                    v[i] = f32::NEG_INFINITY;
                }
                check(&v);
            }
        }
        // NaN position sweep: single-NaN rows at two sizes.
        for &n in &[64usize, 255] {
            for pos in 0..n {
                let mut v = vec![1.0f32; n];
                v[pos] = f32::NAN;
                check(&v);
            }
        }
        check(&vec![f32::NEG_INFINITY; 64]);
        check(&vec![f32::INFINITY; 64]);
        check(&vec![f32::NAN; 64]);
    }

    /// `exp_ps_avx2_nonpos` must be bit-identical to `exp_ps_avx2` for every
    /// `x <= 0` input: dense sweep plus the exact rounding-tie points
    /// `(k +/- 0.5) / log2(e)` (and +/-1 ulp) where cvtps vs round_ps could
    /// in principle disagree on ties.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_nonpos_matches_exp() {
        if !has_avx2() {
            return;
        }
        use std::arch::x86_64::*;
        #[target_feature(enable = "avx2,fma")]
        unsafe fn check8(xs: [f32; 8]) {
            let x = _mm256_setr_ps(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7]);
            let a = avx2::exp_ps_avx2(x);
            let b = avx2::exp_ps_avx2_nonpos(x);
            let mut oa = [0f32; 8];
            let mut ob = [0f32; 8];
            _mm256_storeu_ps(oa.as_mut_ptr(), a);
            _mm256_storeu_ps(ob.as_mut_ptr(), b);
            for i in 0..8 {
                assert_eq!(oa[i].to_bits(), ob[i].to_bits(), "exp mismatch x={} got={} want={}", xs[i], ob[i], oa[i]);
            }
        }
        // Dense sweep over the softmax-reachable range, in 8-wide chunks.
        let mut chunk = [0f32; 8];
        let mut idx = 0usize;
        let mut x = -200.0f32;
        while x <= 0.0 {
            chunk[idx] = x;
            idx += 1;
            if idx == 8 {
                unsafe { check8(chunk) };
                idx = 0;
            }
            x += 0.001;
        }
        if idx > 0 {
            while idx < 8 {
                chunk[idx] = 0.0;
                idx += 1;
            }
            unsafe { check8(chunk) };
        }
        // Rounding ties and integer boundaries, +-1 ulp each.
        let mut pts: Vec<f32> = Vec::new();
        for k in -126..=0i32 {
            for &c in &[k as f32 - 0.5, k as f32, k as f32 + 0.5] {
                let v = c / std::f32::consts::LOG2_E;
                pts.push(v);
                pts.push(f32::from_bits(v.to_bits().wrapping_add(1)));
                pts.push(f32::from_bits(v.to_bits().wrapping_sub(1)));
            }
        }
        pts.extend_from_slice(&[0.0, -0.0, f32::NEG_INFINITY, f32::NAN, -87.4, -126.0, -1e30, -1e-30]);
        for c in pts.chunks(8) {
            let mut chunk = [0.0f32; 8];
            chunk[..c.len()].copy_from_slice(c);
            unsafe { check8(chunk) };
        }
    }

    #[test]
    fn attn_block8_matches_scalar() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x777abc42u64;
        let hd = 128usize;
        let q_stride = 256usize;
        let head_off = 128usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for &(cap, sliding, poses) in &[
            (512usize, false, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (16usize, true, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (512usize, false, [0usize, 1, 2, 3, 4, 5, 6, 7]),
        ] {
            let win = 16usize;
            let mut q = vec![0f32; 8 * q_stride];
            for v in q.iter_mut() {
                *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let mut k = vec![0f32; cap * hd];
            let mut v = vec![0f32; cap * hd];
            for x in k.iter_mut().chain(v.iter_mut()) {
                *x = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let j_lo_b: [usize; 8] = std::array::from_fn(|b| if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 });
            let j_lo = j_lo_b[0];
            let j_hi = poses[7];
            let sstride = 600usize;
            let mut scores = vec![0f32; 8 * sstride];
            unsafe {
                avx2::attn_scores_8q(q.as_ptr(), q_stride, head_off, k.as_ptr(), cap, sliding, hd, j_lo, &poses, &j_lo_b, scale, scores.as_mut_ptr(), sstride);
            }
            // Expected scores + softmax (scalar).
            let mut expect = vec![vec![0f32; j_hi - j_lo + 1]; 8];
            for b in 0..8 {
                for j in j_lo_b[b]..=poses[b] {
                    let slot = if sliding { j % cap } else { j };
                    let mut d = 0f32;
                    for c in 0..hd {
                        d += q[b * q_stride + head_off + c] * k[slot * hd + c];
                    }
                    expect[b][j - j_lo] = d * scale;
                }
            }
            for b in 0..8 {
                let got = &scores[b * sstride..b * sstride + (j_hi - j_lo + 1)];
                for (i, &e) in expect[b].iter().enumerate() {
                    let j = j_lo + i;
                    if j >= j_lo_b[b] && j <= poses[b] {
                        assert!((got[i] - e).abs() < 1e-4, "score b={b} j={j} got {} want {e}", got[i]);
                    } else {
                        assert_eq!(got[i], 0.0, "score outside valid b={b} j={j}");
                    }
                }
            }
            // Softmax rows (valid slices), then values.
            for b in 0..8 {
                let lo = b * sstride + (j_lo_b[b] - j_lo);
                let hi = b * sstride + (poses[b] - j_lo);
                softmax_inplace(&mut scores[lo..=hi]);
                let m = expect[b][j_lo_b[b] - j_lo..=poses[b] - j_lo].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for x in expect[b][j_lo_b[b] - j_lo..=poses[b] - j_lo].iter_mut() {
                    *x = (*x - m).exp();
                    sum += *x;
                }
                for x in expect[b][j_lo_b[b] - j_lo..=poses[b] - j_lo].iter_mut() {
                    *x /= sum;
                }
            }
            let out_stride = 256usize;
            let mut out = vec![0f32; 8 * out_stride];
            unsafe {
                avx2::attn_values_8q(v.as_ptr(), cap, sliding, hd, j_lo, j_hi, scores.as_ptr(), sstride, out.as_mut_ptr(), out_stride, head_off);
            }
            for b in 0..8 {
                for c in 0..hd {
                    let mut acc = 0f32;
                    for j in j_lo_b[b]..=poses[b] {
                        let slot = if sliding { j % cap } else { j };
                        acc += expect[b][j - j_lo] * v[slot * hd + c];
                    }
                    let got = out[b * out_stride + head_off + c];
                    assert!((got - acc).abs() < 1e-5, "value b={b} c={c} got {got} want {acc} (cap={cap} sliding={sliding})");
                }
            }
        }
    }

    /// Tiled position ranges shared across a 4-head GQA group must be
    /// bit-identical to the full-range per-head blocked kernels.
    #[test]
    fn attn_block8_tiled_gqa_matches_full() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x1234abcu64;
        let hd = 128usize;
        let q_stride = 512usize;
        let nrep = 4usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for &(cap, sliding, poses, win) in &[
            (1024usize, false, [100usize, 101, 102, 103, 104, 105, 106, 107], 0usize),
            (128usize, true, [300usize, 301, 302, 303, 304, 305, 306, 307], 48usize),
        ] {
            let j_lo_b: [usize; 8] = std::array::from_fn(|b| if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 });
            let j_lo = j_lo_b[0];
            let j_hi = poses[7];
            let sstride = 1100usize;
            let shead = 8 * sstride;
            // One GQA group: 4 heads at contiguous 128-wide slices of a 256-wide row.
            let mut q = vec![0f32; 8 * q_stride];
            for v in q.iter_mut() {
                *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let mut k = vec![0f32; cap * hd];
            let mut v = vec![0f32; cap * hd];
            for x in k.iter_mut().chain(v.iter_mut()) {
                *x = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
            }
            let out_stride = 512usize;
            let mut out_full = vec![0f32; 8 * out_stride];
            let mut out_tiled = vec![0f32; 8 * out_stride];
            let mut scores_all = vec![0f32; nrep * shead];
            let mut scores_full = vec![0f32; 8 * sstride];
            for gi in 0..nrep {
                let head_off = gi * 128;
                scores_full.fill(0.0);
                unsafe {
                    avx2::attn_scores_8q(
                        q.as_ptr(), q_stride, head_off, k.as_ptr(), cap, sliding, hd, j_lo, &poses, &j_lo_b, scale,
                        scores_full.as_mut_ptr(), sstride,
                    );
                }
                for b in 0..8 {
                    let lo = b * sstride + (j_lo_b[b] - j_lo);
                    let hi = b * sstride + (poses[b] - j_lo);
                    softmax_inplace(&mut scores_full[lo..=hi]);
                }
                unsafe {
                    avx2::attn_values_8q(
                        v.as_ptr(), cap, sliding, hd, j_lo, j_hi, scores_full.as_ptr(), sstride,
                        out_full.as_mut_ptr(), out_stride, head_off,
                    );
                }
                // Tiled version: scores and values over 17-position tiles.
                let mut jt = j_lo;
                while jt <= j_hi {
                    let je = (jt + 16).min(j_hi);
                    unsafe {
                        avx2::attn_scores_8q_range(
                            q.as_ptr(), q_stride, head_off, k.as_ptr(), cap, sliding, hd, j_lo, jt, je,
                            &poses, &j_lo_b, scale, scores_all.as_mut_ptr().add(gi * shead), sstride,
                        );
                    }
                    jt = je + 1;
                }
                // Bit-exact score reference: single-accumulator FMA chain over
                // c (same order as the original per-K-row kernel).
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    use std::arch::x86_64::*;
                    for b in 0..8 {
                        let qp = q.as_ptr().add(b * q_stride + head_off);
                        for j in j_lo_b[b]..=poses[b] {
                            let slot = if sliding { j % cap } else { j };
                            let kp = k.as_ptr().add(slot * hd);
                            let mut a = _mm256_setzero_ps();
                            let mut c = 0usize;
                            while c < hd {
                                a = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(c)), _mm256_loadu_ps(kp.add(c)), a);
                                c += 8;
                            }
                            let want = avx2::hsum256(a) * scale;
                            let got = scores_all[gi * shead + b * sstride + (j - j_lo)];
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "score mismatch gi={gi} b={b} j={j} sliding={sliding}"
                            );
                        }
                    }
                }
                for b in 0..8 {
                    let lo = gi * shead + b * sstride + (j_lo_b[b] - j_lo);
                    let hi = gi * shead + b * sstride + (poses[b] - j_lo);
                    softmax_inplace(&mut scores_all[lo..=hi]);
                }
                let mut acc = false;
                let mut jt = j_lo;
                while jt <= j_hi {
                    let je = (jt + 16).min(j_hi);
                    unsafe {
                        avx2::attn_values_8q_range(
                            v.as_ptr(), cap, sliding, hd, j_lo, jt, je,
                            scores_all.as_ptr().add(gi * shead), sstride,
                            out_tiled.as_mut_ptr(), out_stride, head_off, acc,
                        );
                    }
                    acc = true;
                    jt = je + 1;
                }
                // Bit-exact value reference: FMA chain over the full position
                // range with the (zero-padded) softmaxed scores.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    use std::arch::x86_64::*;
                    for b in 0..8 {
                        let sbase = scores_all.as_ptr().add(gi * shead + b * sstride);
                        for c0 in (0..hd).step_by(8) {
                            let mut a = _mm256_setzero_ps();
                            let mut slot = if sliding { j_lo % cap } else { j_lo };
                            let mut j = j_lo;
                            while j <= j_hi {
                                let w = _mm256_set1_ps(*sbase.add(j - j_lo));
                                let vv = _mm256_loadu_ps(v.as_ptr().add(slot * hd + c0));
                                a = _mm256_fmadd_ps(w, vv, a);
                                j += 1;
                                slot += 1;
                                if sliding && slot == cap {
                                    slot = 0;
                                }
                            }
                            let mut tmp = [0f32; 8];
                            _mm256_storeu_ps(tmp.as_mut_ptr(), a);
                            for k in 0..8 {
                                let got = out_tiled[b * out_stride + head_off + c0 + k];
                                assert_eq!(
                                    got.to_bits(),
                                    tmp[k].to_bits(),
                                    "value ref mismatch gi={gi} b={b} c={} sliding={sliding}",
                                    c0 + k
                                );
                            }
                        }
                    }
                }
                for b in 0..8 {
                    for c in 0..hd {
                        let i = b * out_stride + head_off + c;
                        assert_eq!(
                            out_tiled[i].to_bits(),
                            out_full[i].to_bits(),
                            "tiled value mismatch gi={gi} b={b} c={c} sliding={sliding}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn attn_v2_bit_exact_vs_v1() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x1234abcd9876fedcu64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for &(hd, cap, sliding, win, poses) in &[
            (128usize, 512usize, false, 256usize, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (128, 16, true, 16, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (128, 18, true, 18, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (24, 512, false, 256, [0usize, 1, 2, 3, 4, 5, 6, 7]),
            (24, 64, true, 30, [100usize, 101, 102, 103, 104, 105, 106, 107]),
            (8, 512, false, 256, [40usize, 41, 42, 43, 44, 45, 46, 47]),
        ] {
            let q_stride = 2 * hd;
            let head_off = hd / 2;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let j_lo_b: [usize; 8] = std::array::from_fn(|b| if sliding { (poses[b] + 1).saturating_sub(win) } else { 0 });
            let j_lo = j_lo_b[0];
            let j_hi = poses[7];
            let q: Vec<f32> = (0..8 * q_stride).map(|_| rnd()).collect();
            let k: Vec<f32> = (0..cap * hd).map(|_| rnd()).collect();
            let v: Vec<f32> = (0..cap * hd).map(|_| rnd()).collect();
            let sstride = j_hi - j_lo + 9;
            let mut sc1 = vec![-3.0f32; 8 * sstride];
            let mut sc2 = vec![-3.0f32; 8 * sstride];
            unsafe {
                avx2::attn_scores_8q(q.as_ptr(), q_stride, head_off, k.as_ptr(), cap, sliding, hd, j_lo, &poses, &j_lo_b, scale, sc1.as_mut_ptr(), sstride);
                avx2::attn_scores_8q_v2(q.as_ptr(), q_stride, head_off, k.as_ptr(), cap, sliding, hd, j_lo, &poses, &j_lo_b, scale, sc2.as_mut_ptr(), sstride);
            }
            for i in 0..sc1.len() {
                assert_eq!(sc1[i].to_bits(), sc2[i].to_bits(), "scores hd={hd} cap={cap} sliding={sliding} i={i}");
            }
            for b in 0..8 {
                let lo = b * sstride + (j_lo_b[b] - j_lo);
                let hi = b * sstride + (poses[b] - j_lo);
                softmax_inplace(&mut sc1[lo..=hi]);
                softmax_inplace(&mut sc2[lo..=hi]);
            }
            for i in 0..sc1.len() {
                assert_eq!(sc1[i].to_bits(), sc2[i].to_bits(), "softmax hd={hd} i={i}");
            }
            let ostride = 3 * hd;
            let ooff = hd;
            let mut out1 = vec![0f32; 8 * ostride];
            let mut out2 = vec![0f32; 8 * ostride];
            unsafe {
                avx2::attn_values_8q(v.as_ptr(), cap, sliding, hd, j_lo, j_hi, sc1.as_ptr(), sstride, out1.as_mut_ptr(), ostride, ooff);
                avx2::attn_values_8q_v2(v.as_ptr(), cap, sliding, hd, j_lo, j_hi, sc2.as_ptr(), sstride, out2.as_mut_ptr(), ostride, ooff);
            }
            for i in 0..out1.len() {
                assert_eq!(out1[i].to_bits(), out2[i].to_bits(), "values hd={hd} cap={cap} sliding={sliding} i={i}");
            }
        }
    }

    #[test]
    #[ignore]
    fn attn_v2_microbench() {
        if !has_avx2() {
            return;
        }
        let mut st = 0xabcdef123456789u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let hd = 128usize;
        let cap = 8192usize;
        let q_stride = 2048usize;
        let q: Vec<f32> = (0..8 * q_stride).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..cap * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..cap * hd).map(|_| rnd()).collect();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let total = std::time::Instant::now();
        for &pos in &[512usize, 2048, 8192] {
            let poses = [pos - 8, pos - 7, pos - 6, pos - 5, pos - 4, pos - 3, pos - 2, pos - 1];
            let j_lo_b = [0usize; 8];
            let j_hi = pos - 1;
            let sstride = pos + 8;
            let reps = (4_000_000 / pos).max(4);
            let mut sc = vec![0f32; 8 * sstride];
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                unsafe { avx2::attn_scores_8q(q.as_ptr(), q_stride, 0, k.as_ptr(), cap, false, hd, 0, &poses, &j_lo_b, scale, sc.as_mut_ptr(), sstride); }
            }
            let s1 = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                unsafe { avx2::attn_scores_8q_v2(q.as_ptr(), q_stride, 0, k.as_ptr(), cap, false, hd, 0, &poses, &j_lo_b, scale, sc.as_mut_ptr(), sstride); }
            }
            let s2 = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;
            for b in 0..8 {
                for j in 0..pos {
                    sc[b * sstride + j] = 1.0 / pos as f32;
                }
            }
            let mut out = vec![0f32; 8 * (3 * hd)];
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                unsafe { avx2::attn_values_8q(v.as_ptr(), cap, false, hd, 0, j_hi, sc.as_ptr(), sstride, out.as_mut_ptr(), 3 * hd, hd); }
                std::hint::black_box(&out[..]);
            }
            let v1 = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                unsafe { avx2::attn_values_8q_v2(v.as_ptr(), cap, false, hd, 0, j_hi, sc.as_ptr(), sstride, out.as_mut_ptr(), 3 * hd, hd); }
                std::hint::black_box(&out[..]);
            }
            let v2 = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;
            eprintln!("attn_micro pos={pos}: s8q {s1:.1}->{s2:.1}us ({:+.1}%) vals8q {v1:.1}->{v2:.1}us ({:+.1}%)", 100.0*(s2/s1-1.0), 100.0*(v2/v1-1.0));
        }
        let _ = total.elapsed();
    }

    #[test]
    fn fused_q4k_8t_matches_single_token() {
        if !has_avx2() {
            return;
        }
        let mut s = 0x87654321u64;
        let cols = 2048usize;
        let nblk = cols / QK_K;
        // Fabricate native Q4_K blocks with finite d/dmin, then repack.
        let mut raw = vec![0u8; nblk * Q4_K_BLOCK_BYTES];
        for b in raw.iter_mut() {
            *b = (lcg(&mut s) & 0xff) as u8;
        }
        for blk in 0..nblk {
            let o = blk * Q4_K_BLOCK_BYTES;
            raw[o..o + 2].copy_from_slice(&0x3800u16.to_le_bytes());
            raw[o + 2..o + 4].copy_from_slice(&0x3400u16.to_le_bytes());
        }
        let row = repack_q4k(&raw);
        let mut x = vec![0f32; 8 * cols];
        for v in x.iter_mut() {
            *v = ((lcg(&mut s) as f32) / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let xq = XQuant::new(&x, 8, cols, true, false);
        let mut out = [0f32; 8];
        unsafe { avx2::dot_q4k_row_q8_8t(&row, &xq, 0, &mut out) };
        let mut maxref = 0f32;
        let mut maxdiff = 0f32;
        for k in 0..8 {
            let r = dot_q4k_row_q8(&row, &xq, k);
            maxref = maxref.max(r.abs());
            maxdiff = maxdiff.max((out[k] - r).abs());
        }
        assert!(maxdiff <= 1e-3 + 1e-4 * maxref, "q4k 8t maxdiff {maxdiff} vs maxref {maxref}");
        for &t0 in &[0usize, 4] {
            let mut out4 = [0f32; 4];
            unsafe { avx2::dot_q4k_row_q8_4t(&row, &xq, t0, &mut out4) };
            for k in 0..4 {
                let r = dot_q4k_row_q8(&row, &xq, t0 + k);
                assert!((out4[k] - r).abs() <= 1e-3 + 1e-4 * r.abs(), "q4k 4t t0={t0} k={k} diff {}", (out4[k] - r).abs());
            }
        }
        for &t0 in &[0usize, 2, 4, 6] {
            let mut out2 = [0f32; 2];
            unsafe { avx2::dot_q4k_row_q8_2t(&row, &xq, t0, &mut out2) };
            for k in 0..2 {
                let r = dot_q4k_row_q8(&row, &xq, t0 + k);
                assert!((out2[k] - r).abs() <= 1e-3 + 1e-4 * r.abs(), "q4k 2t t0={t0} k={k} diff {}", (out2[k] - r).abs());
            }
        }
    }
    #[test]
    fn silu_mul_avx2_bit_exact() {
        if !has_avx2() {
            return;
        }
        // Reference: the original one-lane-at-a-time loop -- exp_ps_avx2 step
        // in 8-wide groups plus the scalar libm tail -- reimplemented here so
        // any future change to silu_mul_avx2's scheduling, exp, or divisions
        // must preserve bits exactly or fail this test.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn ref_silu(gate: &[f32], up: &[f32], out: &mut [f32]) {
            use std::arch::x86_64::*;
            let n = gate.len();
            let mut i = 0usize;
            while i + 8 <= n {
                let gv = _mm256_loadu_ps(gate.as_ptr().add(i));
                let uv = _mm256_loadu_ps(up.as_ptr().add(i));
                let ex = avx2::exp_ps_avx2(_mm256_sub_ps(_mm256_setzero_ps(), gv));
                let r = _mm256_div_ps(_mm256_mul_ps(gv, uv), _mm256_add_ps(_mm256_set1_ps(1.0), ex));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
                i += 8;
            }
            while i < n {
                let g = gate[i];
                out[i] = (g / (1.0 + (-g).exp())) * up[i];
                i += 1;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let check = |gate0: &[f32], up: &[f32]| {
                let mut want = vec![0f32; gate0.len()];
                unsafe { ref_silu(gate0, up, &mut want) };
                let mut got = gate0.to_vec();
                silu_mul(&mut got, up);
                for i in 0..gate0.len() {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "silu mismatch at {i} gate={:?}", gate0[i]);
                }
            };
            let mut st = 0x5101u64;
            let mut rnd_gate = |st: &mut u64| ((lcg(st) % 60000) as f32) * 0.001 - 30.0;
            let mut rnd_up = |st: &mut u64| ((lcg(st) % 10000) as f32) * 0.001 - 5.0;
            // Sizes covering the u4 main loop, the 8-wide remainder loop, and
            // the scalar tail.
            for &n in &[0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 100003] {
                let gate0: Vec<f32> = (0..n).map(|_| rnd_gate(&mut st)).collect();
                let up: Vec<f32> = (0..n).map(|_| rnd_up(&mut st)).collect();
                check(&gate0, &up);
            }
            // Dense sweep over the exp clamp range and beyond.
            let m = 400_001usize;
            let gate0: Vec<f32> = (0..m).map(|i| (i as f32) * 0.001 - 200.0).collect();
            let up: Vec<f32> = (0..m).map(|i| ((i % 7919) as f32) * 0.01 - 40.0).collect();
            check(&gate0, &up);
            // Special values: zeros, subnormals, clamp boundaries, extremes,
            // non-finite (must match the reference lane-for-lane).
            let specials = [
                0.0f32, -0.0, 1e-42, -1e-42, f32::from_bits(1), 1e-38, -87.0, -88.0, -100.0, 100.0, 127.0, -127.0, 1000.0, -1000.0, f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.5, -0.5, 87.336, -87.336,
            ];
            let reps = 64usize;
            let gate0: Vec<f32> = specials.iter().copied().cycle().take(specials.len() * reps).collect();
            let up: Vec<f32> = (0..gate0.len()).map(|i| ((i % 7) as f32) - 3.0).collect();
            check(&gate0, &up);
            // Parallel path on a size divisible by every worker's 32-wide
            // loop (no per-chunk scalar tails): must match the reference.
            let n = 98304usize;
            let gate0: Vec<f32> = (0..n).map(|_| rnd_gate(&mut st)).collect();
            let up: Vec<f32> = (0..n).map(|_| rnd_up(&mut st)).collect();
            let mut want = vec![0f32; n];
            unsafe { ref_silu(&gate0, &up, &mut want) };
            let mut got = gate0.clone();
            silu_mul_par(&mut got, &up, &Pool::new(4));
            for i in 0..n {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "silu_mul_par mismatch at {i}");
            }
        }
    }

    #[test]
    fn xquant_silu_mul_matches_unfused() {
        if !has_avx2() {
            return;
        }
        let mut st = 0xabcdef01u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u64 << 24) as f32)) * 4.0 - 2.0
        };
        let t = 16usize;
        let cols = 512usize;
        let gate: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
        let up: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
        let pool = Pool::new(4);
        let fused = XQuant::new_gemm8x8_silu_mul(&gate, &up, t, cols, &pool);
        let mut tmp = gate.clone();
        silu_mul(&mut tmp, &up);
        let refq = XQuant::new_gemm8x8(&tmp, t, cols, &pool);
        assert_eq!(fused.q32.len(), refq.q32.len());
        assert_eq!(fused.q32, refq.q32, "q32 mismatch");
        for i in 0..refq.s32.len() {
            assert_eq!(fused.s32[i].to_bits(), refq.s32[i].to_bits(), "s32 mismatch at {i}");
            assert_eq!(fused.sum32[i].to_bits(), refq.sum32[i].to_bits(), "sum32 mismatch at {i}");
        }
        assert_eq!(fused.actb.b, refq.actb.b, "actb mismatch");
    }

    #[test]
    fn xquant_rmsnorm_matches_unfused() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x2545f491u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u64 << 24) as f32)) * 4.0 - 2.0
        };
        let pool = Pool::new(4);
        let eps = 1e-5f32;
        for &(t, cols) in &[(1usize, 256usize), (3, 512), (8, 512), (19, 2048), (37, 2048), (64, 2048)] {
            let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..cols).map(|_| 0.5 + rnd().abs()).collect();
            // Reference: scalar rmsnorm (same expression/order as
            // `rmsnorm_vec`) materialized, then the regular GEMM XQuant.
            let mut h = vec![0f32; t * cols];
            for ti in 0..t {
                let row = &x[ti * cols..(ti + 1) * cols];
                let mut ss = 0f32;
                for &v in row {
                    ss += v * v;
                }
                let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
                for i in 0..cols {
                    h[ti * cols + i] = row[i] * inv * w[i];
                }
            }
            let refq = XQuant::new_gemm8x8(&h, t, cols, &pool);
            let fused = XQuant::new_gemm8x8_rmsnorm(&x, &w, eps, t, cols, &pool);
            assert_eq!(fused.q32, refq.q32, "q32 mismatch t={t} cols={cols}");
            for i in 0..refq.s32.len() {
                assert_eq!(fused.s32[i].to_bits(), refq.s32[i].to_bits(), "s32 mismatch t={t} at {i}");
                assert_eq!(fused.sum32[i].to_bits(), refq.sum32[i].to_bits(), "sum32 mismatch t={t} at {i}");
            }
            assert_eq!(fused.actb.b, refq.actb.b, "actb mismatch t={t} cols={cols}");
        }
    }

    #[test]
    fn matmul_rmsnorm_matches_unfused() {
        if !has_avx2() {
            return;
        }
        // This test asserts the dispatch-level fused entries are taken;
        // normalize the env gates other tests mutate, then restore.
        std::env::remove_var("BRR_NO_GEMM8X8");
        std::env::set_var("BRR_GEMM8X8_MIN_T", "64");
        let mut st = 0x51ab3c9u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let pool = Pool::new(4);
        let eps = 1e-5f32;
        let (rows, cols, t) = (64usize, 512usize, 64usize);
        let mkmat = |rnd: &mut dyn FnMut() -> f32| {
            let mut data = Vec::new();
            for _ in 0..rows {
                let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            Mat::from_q4k_quantized(rows, cols, data)
        };
        let m0 = mkmat(&mut rnd);
        let m1 = mkmat(&mut rnd);
        let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
        let w: Vec<f32> = (0..cols).map(|_| 0.5 + rnd().abs()).collect();
        let mut h = vec![0f32; t * cols];
        for ti in 0..t {
            let row = &x[ti * cols..(ti + 1) * cols];
            let mut ss = 0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
            for i in 0..cols {
                h[ti * cols + i] = row[i] * inv * w[i];
            }
        }
        // Single-matrix fused entry.
        let mut y_ref = vec![0f32; t * rows];
        m0.matmul(&h, t, &mut y_ref, &pool);
        let mut y_got = vec![0f32; t * rows];
        assert!(m0.matmul_rmsnorm(&x, &w, eps, t, &mut y_got, &pool), "single rmsnorm matmul should fuse at t=64");
        for i in 0..y_ref.len() {
            assert_eq!(y_got[i].to_bits(), y_ref[i].to_bits(), "single matmul_rmsnorm mismatch at {i}");
        }
        // Multi-matrix fused entry.
        let mut yr0 = vec![0f32; t * rows];
        let mut yr1 = vec![0f32; t * rows];
        Mat::matmul_many(&[&m0, &m1], &h, t, &mut [&mut yr0[..], &mut yr1[..]], &pool);
        let mut yg0 = vec![0f32; t * rows];
        let mut yg1 = vec![0f32; t * rows];
        assert!(Mat::matmul_many_rmsnorm(&[&m0, &m1], &x, &w, eps, t, &mut [&mut yg0[..], &mut yg1[..]], &pool), "many rmsnorm matmul should fuse at t=64");
        for i in 0..yr0.len() {
            assert_eq!(yg0[i].to_bits(), yr0[i].to_bits(), "many matmul_rmsnorm[0] mismatch at {i}");
            assert_eq!(yg1[i].to_bits(), yr1[i].to_bits(), "many matmul_rmsnorm[1] mismatch at {i}");
        }
    }

    #[test]
    fn fused_helpers_tail_matches_unfused() {
        if !has_avx2() {
            return;
        }
        // Tail must be enabled (default); clear any opt-out a sibling
        // test may have left, restore MIN_T=64 like the %4==0 test.
        std::env::remove_var("BRR_NO_GEMM8X8");
        std::env::remove_var("BRR_NO_GEMM8X8_TAIL");
        std::env::remove_var("BRR_GEMM8X8_TAIL");
        std::env::set_var("BRR_GEMM8X8_MIN_T", "64");
        let mut st = 0x2c3d4e5fu64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let pool = Pool::new(4);
        let eps = 1e-5f32;
        let (rows, cols) = (64usize, 512usize);
        let mkmat = |rnd: &mut dyn FnMut() -> f32| {
            let mut data = Vec::new();
            for _ in 0..rows {
                let fr: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                data.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            Mat::from_q4k_quantized(rows, cols, data)
        };
        let m0 = mkmat(&mut rnd);
        let m1 = mkmat(&mut rnd);
        let w: Vec<f32> = (0..cols).map(|_| 0.5 + rnd().abs()).collect();
        for t in [65usize, 66, 67, 130] {
            let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
            let gate: Vec<f32> = (0..t * cols).map(|_| rnd() * 2.0).collect();
            let up: Vec<f32> = (0..t * cols).map(|_| rnd() * 2.0).collect();
            // --- matmul_rmsnorm (single) tail vs unfused ---
            let mut h = vec![0f32; t * cols];
            crate::model::rmsnorm_rows(&x, t, cols, &w, eps, &mut h);
            let mut y_ref = vec![0f32; t * rows];
            m0.matmul(&h, t, &mut y_ref, &pool);
            let mut y_got = vec![0f32; t * rows];
            assert!(m0.matmul_rmsnorm(&x, &w, eps, t, &mut y_got, &pool), "rmsnorm tail should fuse at t={t}");
            for i in 0..y_ref.len() {
                assert_eq!(y_got[i].to_bits(), y_ref[i].to_bits(), "matmul_rmsnorm tail mismatch t={t} at {i}");
            }
            // --- matmul_many_rmsnorm tail vs unfused ---
            let mut yr0 = vec![0f32; t * rows];
            let mut yr1 = vec![0f32; t * rows];
            Mat::matmul_many(&[&m0, &m1], &h, t, &mut [&mut yr0[..], &mut yr1[..]], &pool);
            let mut yg0 = vec![0f32; t * rows];
            let mut yg1 = vec![0f32; t * rows];
            assert!(Mat::matmul_many_rmsnorm(&[&m0, &m1], &x, &w, eps, t, &mut [&mut yg0[..], &mut yg1[..]], &pool), "many rmsnorm tail should fuse at t={t}");
            for i in 0..yr0.len() {
                assert_eq!(yg0[i].to_bits(), yr0[i].to_bits(), "many rmsnorm tail[0] mismatch t={t} at {i}");
                assert_eq!(yg1[i].to_bits(), yr1[i].to_bits(), "many rmsnorm tail[1] mismatch t={t} at {i}");
            }
            // --- matmul_silu_mul tail vs unfused ---
            let mut g_ref = gate.clone();
            silu_mul_par(&mut g_ref, &up, &pool);
            let mut ys_ref = vec![0f32; t * rows];
            m0.matmul(&g_ref, t, &mut ys_ref, &pool);
            let mut ys_got = vec![0f32; t * rows];
            assert!(m0.matmul_silu_mul(&gate, &up, t, &mut ys_got, &pool), "silu tail should fuse at t={t}");
            for i in 0..ys_ref.len() {
                assert_eq!(ys_got[i].to_bits(), ys_ref[i].to_bits(), "matmul_silu_mul tail mismatch t={t} at {i}");
            }
            // --- gate+up silu pair tail vs unfused ---
            let mut gg_ref = vec![0f32; t * rows];
            let mut uu_ref = vec![0f32; t * rows];
            Mat::matmul_many(&[&m0, &m1], &x, t, &mut [&mut gg_ref[..], &mut uu_ref[..]], &pool);
            silu_mul_par(&mut gg_ref, &uu_ref, &pool);
            let mut gg_got = vec![0f32; t * rows];
            assert!(Mat::matmul_many_gate_silu_mul(&m0, &m1, &x, t, &mut gg_got, &pool), "gate silu pair tail should fuse at t={t}");
            for i in 0..gg_ref.len() {
                assert_eq!(gg_got[i].to_bits(), gg_ref[i].to_bits(), "gate silu pair tail mismatch t={t} at {i}");
            }
        }
        // Opt-out restores the false fallback (no writes) for tails.
        std::env::set_var("BRR_NO_GEMM8X8_TAIL", "1");
        let t = 65usize;
        let x: Vec<f32> = (0..t * cols).map(|_| rnd()).collect();
        let mut y = vec![7f32; t * rows];
        assert!(!m0.matmul_rmsnorm(&x, &w, eps, t, &mut y, &pool), "tail opt-out must not fuse");
        assert!(y.iter().all(|&v| v == 7.0), "opt-out must not touch y");
        std::env::remove_var("BRR_NO_GEMM8X8_TAIL");
    }

    #[test]
    fn gemm8x8_silu_pair_matches_unfused() {
        if !has_avx2() {
            return;
        }
        let mut st = 0x31415926u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let pool = Pool::new(4);
        for &(rows, cols, t) in &[(32usize, 256usize, 16usize), (64, 512, 32)] {
            let mut dg = Vec::new();
            let mut du = Vec::new();
            for _ in 0..rows {
                let mut fr = vec![0f32; cols];
                for v in fr.iter_mut() {
                    *v = rnd() * 0.1;
                }
                dg.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
                for v in fr.iter_mut() {
                    *v = rnd() * 0.1;
                }
                du.extend_from_slice(&crate::quant::quantize_q4k_row(&fr));
            }
            let gate = Mat::from_q4k_quantized(rows, cols, dg);
            let up = Mat::from_q4k_quantized(rows, cols, du);
            let mut x = vec![0f32; t * cols];
            for v in x.iter_mut() {
                *v = rnd();
            }
            let xq = XQuant::new_gemm8x8(&x, t, cols, &pool);
            let wg = gate.w8().unwrap();
            let wu = up.w8().unwrap();
            let mut got = vec![0f32; t * rows];
            unsafe {
                matmul_q4k_gemm8x8_silu_pair(&pool, wg, wu, &xq.actb, &xq, got.as_mut_ptr() as usize);
            }
            let mut yg = vec![0f32; t * rows];
            let mut yu = vec![0f32; t * rows];
            unsafe {
                matmul_q4k_gemm8x8(&pool, wg, &xq.actb, &xq, t, &mut yg);
                matmul_q4k_gemm8x8(&pool, wu, &xq.actb, &xq, t, &mut yu);
            }
            silu_mul(&mut yg, &yu);
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), yg[i].to_bits(), "silu pair mismatch at {i} rows={rows} cols={cols} t={t}");
            }
        }
    }

}

/// In-place softmax (max-subtracted). AVX2 polynomial exp on x86_64 with
/// AVX2+FMA, scalar libm exp fallback elsewhere.
pub fn softmax_inplace(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe {
            avx2::softmax_inplace_avx2(v);
        }
        return;
    }
    if v.is_empty() {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > m {
            m = x;
        }
    }
    let mut s = 0f32;
    for x in v.iter_mut() {
        let e = (*x - m).exp();
        *x = e;
        s += e;
    }
    let inv = 1.0 / s;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Parallel SwiGLU over flat element ranges (falls back to serial
/// [`silu_mul`] for small inputs or single-threaded pools).
pub fn silu_mul_par(gate: &mut [f32], up: &[f32], pool: &Pool) {
    debug_assert_eq!(gate.len(), up.len());
    let nt = pool.threads();
    if nt <= 1 || gate.len() < 16384 {
        silu_mul(gate, up);
        return;
    }
    let n = gate.len();
    let gaddr = gate.as_mut_ptr() as usize;
    let uaddr = up.as_ptr() as usize;
    pool.run(|idx| {
        if idx >= nt {
            return;
        }
        let (a, b) = split_range(n, nt, idx);
        if a >= b {
            return;
        }
        unsafe {
            let g = std::slice::from_raw_parts_mut((gaddr as *mut f32).add(a), b - a);
            let u = std::slice::from_raw_parts((uaddr as *const f32).add(a), b - a);
            silu_mul(g, u);
        }
    });
}

/// In-place SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe {
            avx2::silu_mul_avx2(gate, up);
        }
        return;
    }
    for i in 0..gate.len() {
        let g = gate[i];
        gate[i] = (g / (1.0 + (-g).exp())) * up[i];
    }
}
