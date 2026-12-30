use brr::gguf::Gguf;
use brr::kernels::{dot_q4k_row_q8, dot_q6k_row_q8, Mat, XQuant};
use std::path::Path;

fn bench(name: &str, bytes: usize, weights: usize, iters: usize, mut f: impl FnMut() -> f32) {
    for _ in 0..5 {
        std::hint::black_box(f());
    }
    let t0 = std::time::Instant::now();
    let mut acc = 0f32;
    for _ in 0..iters {
        acc += f();
    }
    let dt = t0.elapsed().as_secs_f64();
    std::hint::black_box(acc);
    println!(
        "{name}: {:.1} ns/call, {:.1} GB/s effective, {:.1} Gweights/s",
        dt / iters as f64 * 1e9,
        bytes as f64 * iters as f64 / dt / 1e9,
        weights as f64 * iters as f64 / dt / 1e9
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("model");
    let g = Gguf::load(Path::new(&path)).unwrap();
    let mut x = vec![0f32; 2048];
    let mut s: u64 = 0x123456789abcdef0;
    for v in x.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
    }
    let raw4 = g.tensor_bytes("blk.0.ffn_gate.weight").unwrap();
    let native_row = 2048 / 256 * 144;
    let rb4 = 2048 / 256 * 144;
    let rep = brr::quant::repack_q4k(&raw4[..native_row]);
    let raw6 = g.tensor_bytes("token_embd.weight").unwrap();
    let row6 = &raw6[..2048 / 256 * 210];
    let xq4 = XQuant::new(&x, 1, 2048, true, false);
    let xq6 = XQuant::new(&x, 1, 2048, false, true);
    bench("q4k-q8 hot 2048", rb4, 2048, 300_000, || dot_q4k_row_q8(&rep, &xq4, 0));
    bench("q6k-q8 hot 2048", row6.len(), 2048, 200_000, || dot_q6k_row_q8(row6, &xq6, 0));

    for &threads in &[1usize, 2, 4, 8] {
        let nrows = 4096usize;
        // need 4096 rows of data; ffn_gate has 7680 rows => use slice of raw bytes
        let mat = Mat::from_q4k_raw(nrows, 2048, &raw4[..nrows * native_row]);
        let pool = brr::pool::Pool::new(threads);
        let mut y = vec![0f32; nrows];
        let _ = mat.matvec(&x, &mut y, &pool);
        let iters = 50;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            mat.matvec(&x, &mut y, &pool);
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&y);
        println!(
            "q4k matvec {} rows {} threads: {:.2} ms/call, {:.1} GB/s, {:.1} Gweights/s",
            nrows,
            threads,
            dt / iters as f64 * 1e3,
            nrows as f64 * rb4 as f64 * iters as f64 / dt / 1e9,
            nrows as f64 * 2048.0 * iters as f64 / dt / 1e9
        );
    }

    // Prefill GEMM throughput: 7680 rows x 2048 cols, t tokens
    for &t in &[8usize, 64, 130] {
        let rows = 256usize;
        let mat = Mat::from_q4k_raw(rows, 2048, &raw4[..rows * native_row]);
        let mut xm = vec![0f32; t * 2048];
        let mut s2: u64 = 99;
        for v in xm.iter_mut() {
            s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s2 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let pool = brr::pool::Pool::new(4);
        let mut ym = vec![0f32; t * rows];
        mat.matmul(&xm, t, &mut ym, &pool);
        let iters = 20;
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            mat.matmul(&xm, t, &mut ym, &pool);
            sink += std::hint::black_box(ym[0]);
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        let wts = rows as f64 * 2048.0 * t as f64 * iters as f64;
        println!("q4k matmul {}x2048 t={} 4T: {:.2} ms/call, {:.1} Gweights-tokens/s, {:.1} GFLOP/s", rows, t, dt / iters as f64 * 1e3, wts / dt / 1e9, 2.0 * wts / dt / 1e9);
    }

    // Fused micro-kernel microbenchmarks (hot L1 data): 8 tokens x 1 row, and 4 rows x 2 tokens
    if brr::kernels::has_avx2() {
        unsafe {
            let xq8 = XQuant::new(&vec![0.01f32; 8 * 2048], 8, 2048, true, false);
            let mut out8 = [0f32; 8];
            let iters = 300_000usize;
            let t0 = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..iters {
                brr::kernels::avx2::dot_q4k_row_q8_8t(&rep, &xq8, 0, &mut out8);
                acc += out8[0];
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(acc);
            println!("fused 1row x 8tok hot 2048: {:.1} ns/row, {:.1} Gweights-tokens/s, {:.1} GFLOP/s (1 thread)", dt / iters as f64 * 1e9, 2048.0 * 8.0 * iters as f64 / dt / 1e9, 2.0 * 2048.0 * 8.0 * iters as f64 / dt / 1e9);

            let xq2 = XQuant::new(&vec![0.01f32; 2 * 2048], 2, 2048, true, false);
            // contiguous 4 fake rows: clone packed row 4x
            let mut four = Vec::new();
            for _ in 0..4 { four.extend_from_slice(&rep); }
            let mut out42 = [[0f32; 2]; 4];
            let t0 = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..iters {
                brr::kernels::avx2::dot_q4k_4rows_q8_2t(four.as_ptr(), rb4, &xq2, 0, &mut out42);
                acc += out42[0][0];
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(acc);
            println!("fused 4row x 2tok hot 2048: {:.1} ns/call, {:.1} Gweights-tokens/s, {:.1} GFLOP/s (1 thread)", dt / iters as f64 * 1e9, 4.0 * 2048.0 * 2.0 * iters as f64 / dt / 1e9, 2.0 * 4.0 * 2048.0 * 2.0 * iters as f64 / dt / 1e9);
        }
    }

    if brr::kernels::has_avx2() {
        unsafe {
            let xq4 = XQuant::new(&vec![0.01f32; 4 * 2048], 4, 2048, true, false);
            let mut four = Vec::new();
            for _ in 0..2 { four.extend_from_slice(&rep); }
            let mut out24 = [[0f32; 4]; 2];
            let iters = 300_000usize;
            let t0 = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..iters {
                brr::kernels::avx2::dot_q4k_2rows_q8_4t(four.as_ptr(), rb4, &xq4, 0, &mut out24);
                acc += out24[0][0];
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(acc);
            println!("fused 2row x 4tok hot 2048: {:.1} ns/call, {:.1} Gweights-tokens/s, {:.1} GFLOP/s (1 thread)", dt / iters as f64 * 1e9, 2.0 * 2048.0 * 4.0 * iters as f64 / dt / 1e9, 2.0 * 2.0 * 2048.0 * 4.0 * iters as f64 / dt / 1e9);
        }
    }
    // XQuant construction cost (currently paid inside every matmul)
    for &(t, cols) in &[(1usize, 2048usize), (130, 2048), (130, 7680)] {
        let xv = vec![0.01f32; t * cols];
        let it = if t == 1 { 20000 } else { 50 };
        let t0 = std::time::Instant::now();
        for _ in 0..it {
            let q = XQuant::new(&xv, t, cols, true, true);
            std::hint::black_box(&q);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("XQuant::new t={} cols={}: {:.3} ms/call", t, cols, dt / it as f64 * 1e3);
    }

    // Large FFN-sized matmul 7680x2048, 4 threads
    for &t in &[6usize, 10, 64, 130, 512] {
        let rows = 7680usize;
        let mat = Mat::from_q4k_raw(rows, 2048, &raw4[..rows * native_row]);
        let mut xm = vec![0f32; t * 2048];
        let mut s2: u64 = 7;
        for v in xm.iter_mut() {
            s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s2 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let pool = brr::pool::Pool::new(4);
        let mut ym = vec![0f32; t * rows];
        mat.matmul(&xm, t, &mut ym, &pool);
        let iters = if t == 512 { 2 } else if t <= 10 { 50 } else { 4 };
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            mat.matmul(&xm, t, &mut ym, &pool);
            sink += std::hint::black_box(ym[0]);
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        let wts = rows as f64 * 2048.0 * t as f64 * iters as f64;
        println!("BIG q4k matmul 7680x2048 t={} 4T: {:.1} ms/call, {:.1} Gweights-tokens/s, {:.1} GFLOP/s", t, dt / iters as f64 * 1e3, wts / dt / 1e9, 2.0 * wts / dt / 1e9);
    }

    // Large Q6_K matmul (token_embd rows), fused 8-token kernel
    for &t in &[8usize, 64, 512] {
        let rows = 2048usize;
        let mat = Mat::from_q6k_raw(rows, 2048, &raw6[..rows * (2048 / 256 * 210)]);
        let mut xm = vec![0f32; t * 2048];
        let mut s2: u64 = 11;
        for v in xm.iter_mut() {
            s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s2 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
        }
        let pool = brr::pool::Pool::new(4);
        let mut ym = vec![0f32; t * rows];
        mat.matmul(&xm, t, &mut ym, &pool);
        // Cross-check batched output against per-token matvec rows.
        let mut y1 = vec![0f32; rows];
        mat.matvec(&xm[..2048], &mut y1, &pool);
        let maxd = (0..rows).map(|r| (ym[r] - y1[r]).abs()).fold(0f32, f32::max);
        let iters = if t == 512 { 2 } else { 4 };
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            mat.matmul(&xm, t, &mut ym, &pool);
            sink += std::hint::black_box(ym[0]);
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        let wts = rows as f64 * 2048.0 * t as f64 * iters as f64;
        println!("BIG q6k matmul {}x2048 t={} 4T: {:.1} ms/call, {:.1} Gweights-tokens/s, {:.1} GFLOP/s (matmul-vs-matvec maxdiff {:.2e})", rows, t, dt / iters as f64 * 1e3, wts / dt / 1e9, 2.0 * wts / dt / 1e9, maxd);
    }
}
