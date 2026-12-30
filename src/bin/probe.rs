use brr::model::Model;
use std::path::Path;

fn print_prof(tag: &str) {
    let names = ["conv_in","conv_out","qkv_gate","attn","o_proj","ffn_gate_up","ffn_down","lm_head","unused8","norm_attn","norm_post_attn","add","norm_ffn","norm_post_ffn","conv_loop","silu","pass1","pass2","embed"];
    for (idx, ms) in brr::model::profile_take() {
        let name = names.get(idx).copied().unwrap_or("other");
        eprintln!("{tag} {name}: {:.2} ms", ms);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: probe MODEL --ids 1,2,3 [--steps N]");
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let mut ids: Vec<u32> = Vec::new();
    let mut steps = 1usize;
    let mut threads = 8usize;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--ids" => {
                i += 1;
                ids = args[i].split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<u32>().unwrap()).collect();
            }
            "--steps" => {
                i += 1;
                steps = args[i].parse().unwrap();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let max_seq = ids.len() + steps + 16;
    let mut model = Model::load(model_path, max_seq, threads).unwrap();
    eprintln!("prompt ids: {:?}", ids);
    let t0 = std::time::Instant::now();
    let mut logits = model.prefill(&ids);
    eprintln!("prefill {} tokens in {:.2} ms", ids.len(), t0.elapsed().as_secs_f64() * 1000.0);
    print_prof("PREF");
    let mut generated = Vec::new();
    for s in 0..steps {
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut sum = 0f64;
        for &x in logits.iter() {
            sum += (x as f64).exp();
        }
        let _ = sum;
        // logsumexp
        let mx = top[0].1;
        let lse = mx + logits.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln() as f32;
        eprintln!(
            "step {}: top5 {:?}",
            s,
            top.iter().take(5).map(|&(id, v)| (id, (v * 1000.0).round() / 1000.0, ((v - lse) * 100.0).exp().round() / 100.0)).collect::<Vec<_>>()
        );
        let next = top[0].0 as u32;
        generated.push(next);
        if s + 1 < steps {
            let td = std::time::Instant::now();
            logits = model.decode_one(next);
            eprintln!("  decode in {:.2} ms", td.elapsed().as_secs_f64() * 1000.0);
        }
    }
    print_prof("DEC");
    println!("{}", generated.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
}
