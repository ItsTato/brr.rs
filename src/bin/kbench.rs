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
    let rb4 = 2048 / 256 * 144;
    let rep = brr::quant::repack_q4k(&raw4[..rb4]);
    let raw6 = g.tensor_bytes("token_embd.weight").unwrap();
    let row6 = &raw6[..2048 / 256 * 210];
    let xq4 = XQuant::new(&x, 1, 2048, true, false);
    let xq6 = XQuant::new(&x, 1, 2048, false, true);
    bench("q4k-q8 hot 2048", rb4, 2048, 300_000, || dot_q4k_row_q8(&rep, &xq4, 0));
    bench("q6k-q8 hot 2048", row6.len(), 2048, 200_000, || dot_q6k_row_q8(row6, &xq6, 0));

    for &threads in &[1usize, 2, 4, 8] {
        let nrows = 4096usize;
        // need 4096 rows of data; ffn_gate has 7680 rows => use slice of raw bytes
        let mat = Mat::from_q4k_raw(nrows, 2048, &raw4[..nrows * rb4]);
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
}
