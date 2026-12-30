use brr::gguf::Gguf;
use brr::kernels::{dot_f32, dot_q4k_row_q8, dot_q6k_row_q8, Mat, XQuant};
use brr::quant::*;
use std::path::Path;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let g = Gguf::load(Path::new(&path)).unwrap();
    let mut x = vec![0f32; 2048];
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for v in x.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
    }
    // Q4_K
    let raw = g.tensor_bytes("blk.0.ffn_gate.weight").unwrap();
    let rep = repack_q4k(&raw[..4 * 2048 / 256 * 144]);
    let nbad = 0usize;
    let mut a = [0f32; 256];
    let mut b = [0f32; 256];
    let mut maxrel = 0f32;
    for i in 0..8 {
        dequant_q4k_block_native(&raw[i * 144..(i + 1) * 144], &mut a);
        dequant_q4k_block_opt(&rep[i * 144..(i + 1) * 144], &mut b);
        for j in 0..256 {
            let e = (a[j] - b[j]).abs();
            if e > maxrel { maxrel = e; }
        }
    }
    let _ = nbad;
    println!("q4k packed vs native max abs dequant diff: {maxrel}");
    let xq4 = XQuant::new(&x, 1, 2048, true, false);
    let got4 = dot_q4k_row_q8(&rep[..2048 / 256 * 144], &xq4, 0);
    let mut exact4 = 0f32;
    let mut wb = [0f32; 256];
    for blk in 0..8 {
        dequant_q4k_block_native(&raw[blk * 144..(blk + 1) * 144], &mut wb);
        exact4 += dot_f32(&wb, &x[blk * 256..(blk + 1) * 256]);
    }
    println!("q4k q8 dot avx2={} exact_f32={} diff={} rel={:.4}%", got4, exact4, got4 - exact4, (got4 - exact4).abs() / exact4.abs() * 100.0);

    // Q6_K
    let raw6 = g.tensor_bytes("token_embd.weight").unwrap();
    let row6 = &raw6[..2048 / 256 * 210];
    let xq6 = XQuant::new(&x, 1, 2048, false, true);
    let got6 = dot_q6k_row_q8(row6, &xq6, 0);
    let mut exact6 = 0f32;
    for blk in 0..8 {
        dequant_q6k_block(&row6[blk * 210..(blk + 1) * 210], &mut wb);
        exact6 += dot_f32(&wb, &x[blk * 256..(blk + 1) * 256]);
    }
    println!("q6k q8 dot avx2={} exact_f32={} diff={} rel={:.4}%", got6, exact6, got6 - exact6, (got6 - exact6).abs() / exact6.abs() * 100.0);
    if brr::kernels::has_avx2() {
        let mut hbad = 0usize;
        for bi in 0..1000usize {
            let off = bi * 144;
            if off + 144 > raw.len() { break; }
            let (sc_ref, mn_ref) = q4k_scale_min(&raw[off..off + 144]);
            let (sc_v, mn_v) = unsafe { brr::kernels::avx2::q4k_header_f32(raw.as_ptr().add(off)) };
            let mut sv = [0f32; 8]; let mut mv = [0f32; 8];
            unsafe { std::arch::x86_64::_mm256_storeu_ps(sv.as_mut_ptr(), sc_v); std::arch::x86_64::_mm256_storeu_ps(mv.as_mut_ptr(), mn_v); }
            for j in 0..8 { if (sv[j] - sc_ref[j]).abs() > 1e-5 || (mv[j] - mn_ref[j]).abs() > 1e-5 { hbad += 1; if hbad < 4 { println!("hdr mismatch blk {bi} j {j}: {:?} vs {:?} mn {:?} vs {:?}", sv[j], sc_ref[j], mv[j], mn_ref[j]); } } }
        }
        println!("q4k header vector decode mismatches: {hbad}");
    }

    // Matvec Q4K vs scalar reference rows (first 4 rows, AVX2 path)
    let mat16 = Mat::from_q4k_raw(16, 2048, &raw[..16 * 2048 / 256 * 144]);
    let pool = brr::pool::Pool::new(4);
    let mut y = vec![0f32; 16];
    mat16.matvec(&x, &mut y, &pool);
    for r in 0..4 {
        let rowoff = r * 2048 / 256 * 144;
        let got = dot_q4k_row_q8(&rep[rowoff..rowoff + 8 * 144], &xq4, 0);
        let mut refv = 0f32;
        for blk in 0..8 {
            let off = rowoff + blk * 144;
            dequant_q4k_block_native(&raw[off..off + 144], &mut wb);
            refv += dot_f32(&wb, &x[blk * 256..(blk + 1) * 256]);
        }
        println!("matvec row {r}: got={} row_dot={} exact_f32={}", y[r], got, refv);
    }
}
