//! brr command line interface: single-turn chat / raw completion / benchmark.

use brr::chat::{self, ChatMessage, ChatOptions};
use brr::draft::{greedy_verify, DraftModel};
use brr::image::{self, RgbImage};
use brr::lookup::PromptLookup;
use brr::model::{Config, Model, PrefixSnap, SeqState};
use brr::sampler::{Sampler, SamplerConfig};
use brr::tokenizer::{StreamDecoder, Tokenizer};
use brr::vision::{VisionEncoder, VisionImage};
use std::io::Write;
use std::path::{Path, PathBuf};

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct Common {
    model: PathBuf,
    mmproj: Option<PathBuf>,
    draft: Option<PathBuf>,
    lookup: bool,
    prompt: Option<String>,
    system: Option<String>,
    default_system: bool,
    images: Vec<PathBuf>,
    max_tokens: usize,
    threads: usize,
    ctx: Option<usize>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    seed: u64,
    greedy: bool,
    think: bool,
    raw: bool,
    no_bos: bool,
    ids: Option<Vec<u32>>,
    stop_ids: Vec<u32>,
    stats: bool,
    json: bool,
    quiet: bool,
    dump_tokens: bool,
    runs: usize,
    warmup: usize,
    bench_tokens: Option<usize>,
    seqs: usize,
    host: String,
    port: usize,
    ignore_eos: bool,
}

/// Default worker-thread count: physical cores when detectable. SMT
/// siblings share memory bandwidth, and on this class of laptop 8 logical
/// threads measured *slower* than 4 physical cores for prefill
/// (49 vs 61 tok/s at 256 tokens) with no decode gain.
fn default_threads() -> usize {
    brr::pool::physical_cores()
}

impl Default for Common {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            mmproj: None,
            draft: None,
            lookup: false,
            prompt: None,
            system: None,
            default_system: false,
            images: Vec::new(),
            max_tokens: 128,
            threads: default_threads(),
            ctx: None,
            temperature: 0.1,
            top_k: 50,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.1,
            seed: 0,
            greedy: false,
            think: false,
            raw: false,
            no_bos: false,
            ids: None,
            stop_ids: Vec::new(),
            stats: false,
            json: false,
            quiet: false,
            dump_tokens: false,
            runs: 1,
            warmup: 0,
            bench_tokens: None,
            seqs: 8,
            host: "127.0.0.1".to_string(),
            port: 8080,
            ignore_eos: false,
        }
    }
}

fn usage() {
    println!(
        r#"brr {VERSION} — from-scratch CPU inference engine for LFM3-VL-2B

USAGE:
    brr run   --model <gguf> [options]      Chat / raw completion
    brr bench --model <gguf> [options]      Prefill + decode throughput benchmark
    brr bench-batch --model <gguf> [options]  Concurrent-sequence batched decode throughput (--seqs N)
    brr serve --model <gguf> [options]        HTTP server: POST /completion, GET /health, OpenAI (/v1/models, /v1/chat/completions, /v1/completions) + Ollama (/api/tags, /api/chat, /api/generate) APIs (--host, --port, --seqs)
    brr info  --model <gguf> [--mmproj <mmproj.gguf>]

COMMON OPTIONS:
    --model <path>            Language model GGUF (required)
    --mmproj <path>           Vision projector GGUF (required for --image)
    --draft <path>            DSpark drafter GGUF for speculative decoding (greedy, any penalty)
    --lookup                  Prompt-lookup drafting (exact verify; auto in greedy mode)
    --prompt <text>           User prompt (chat mode) or raw text (--raw)
    --system <text>           Optional system message
    --default-system          Use Liquid's default system message
    --image <path>            Attach an image (repeatable)
    --max-tokens <n>          Maximum new tokens (default 128)
    --threads <n>             Worker threads (default: physical cores)
    --ctx <n>                 KV cache capacity (default: prompt + max-tokens + margin)
    --think / --no-think      Enable/disable reasoning (default: --no-think)
    --raw                     No chat template; feed prompt as raw completion
    --ids a,b,c               Exact prompt token ids (skips template/tokenizer)
    --greedy                  Argmax sampling (same as --temp 0)
    --temp <f>                Temperature (default 0.1)
    --top-k <n>               Top-k (default 50, 0 = off)
    --top-p <f>               Top-p (default 1.0)
    --min-p <f>               Min-p (default 0.0)
    --repeat-penalty <f>      Repetition penalty (default 1.1)
    --seed <n>                RNG seed (default 0)
    --stop-ids a,b            Extra stop token ids
    --ignore-eos              Do not stop on EOS (benchmarking / debugging)
    --stats                   Print timing to stderr
    --json                    Print final result as JSON
    --quiet                   Suppress banner/stats
    --dump-tokens             Print prompt token ids to stderr
    --host <addr>             Serve bind address (default: 127.0.0.1)
    --port <n>                Serve port (default: 8080)

BENCH OPTIONS (brr bench):
    --max-tokens <n>          New tokens per run (default 128)
    --runs <n>                Timed runs (default 1)
    --warmup <n>              Warmup runs (default 0)
    --tokens <n>              Synthetic prompt of about n tokens instead of --prompt
    --seqs <n>                Concurrent sequences for bench-batch (default 8)
    --greedy / --temp ...     Sampling options apply
"#
    );
}

fn parse_common(args: &[String]) -> Result<Common, String> {
    let mut c = Common::default();
    let mut i = 0;
    let next = |i: &mut usize, name: &str| -> Result<String, String> {
        *i += 1;
        if *i >= args.len() {
            return Err(format!("missing value for {name}"));
        }
        Ok(args[*i].clone())
    };
    while i < args.len() {
        let a = args[i].clone();
        let (key, inline_val) = match a.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (a.clone(), None),
        };
        let val = |i: &mut usize| -> Result<String, String> {
            match &inline_val {
                Some(v) => Ok(v.clone()),
                None => next(i, &key),
            }
        };
        match key.as_str() {
            "--model" | "-m" => c.model = PathBuf::from(val(&mut i)?),
            "--mmproj" => c.mmproj = Some(PathBuf::from(val(&mut i)?)),
            "--draft" => c.draft = Some(PathBuf::from(val(&mut i)?)),
            "--lookup" => c.lookup = true,
            "--prompt" | "-p" => c.prompt = Some(val(&mut i)?),
            "--system" => c.system = Some(val(&mut i)?),
            "--default-system" => c.default_system = true,
            "--image" | "-i" => c.images.push(PathBuf::from(val(&mut i)?)),
            "--max-tokens" | "-n" => c.max_tokens = val(&mut i)?.parse().map_err(|_| "bad --max-tokens")?,
            "--threads" | "-t" => c.threads = val(&mut i)?.parse().map_err(|_| "bad --threads")?,
            "--ctx" => c.ctx = Some(val(&mut i)?.parse().map_err(|_| "bad --ctx")?),
            "--temp" | "--temperature" => c.temperature = val(&mut i)?.parse().map_err(|_| "bad --temp")?,
            "--top-k" => c.top_k = val(&mut i)?.parse().map_err(|_| "bad --top-k")?,
            "--top-p" => c.top_p = val(&mut i)?.parse().map_err(|_| "bad --top-p")?,
            "--min-p" => c.min_p = val(&mut i)?.parse().map_err(|_| "bad --min-p")?,
            "--repeat-penalty" => c.repetition_penalty = val(&mut i)?.parse().map_err(|_| "bad --repeat-penalty")?,
            "--seed" => c.seed = val(&mut i)?.parse().map_err(|_| "bad --seed")?,
            "--greedy" => c.greedy = true,
            "--think" => c.think = true,
            "--no-think" => c.think = false,
            "--raw" => c.raw = true,
            "--no-bos" => c.no_bos = true,
            "--ids" => {
                let s = val(&mut i)?;
                let ids = s
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(|x| x.trim().parse::<u32>().map_err(|_| format!("bad token id '{x}'")))
                    .collect::<Result<Vec<_>, _>>()?;
                c.ids = Some(ids);
            }
            "--stop-ids" => {
                let s = val(&mut i)?;
                for x in s.split(',').filter(|x| !x.trim().is_empty()) {
                    c.stop_ids.push(x.trim().parse::<u32>().map_err(|_| format!("bad stop id '{x}'"))?);
                }
            }
            "--stats" => c.stats = true,
            "--json" => c.json = true,
            "--quiet" | "-q" => c.quiet = true,
            "--dump-tokens" => c.dump_tokens = true,
            "--runs" => c.runs = val(&mut i)?.parse().map_err(|_| "bad --runs")?,
            "--warmup" => c.warmup = val(&mut i)?.parse().map_err(|_| "bad --warmup")?,
            "--tokens" => c.bench_tokens = Some(val(&mut i)?.parse().map_err(|_| "bad --tokens")?),
            "--seqs" => c.seqs = val(&mut i)?.parse().map_err(|_| "bad --seqs")?,
            "--host" => c.host = val(&mut i)?,
            "--port" => c.port = val(&mut i)?.parse().map_err(|_| "bad --port")?,
            "--ignore-eos" => c.ignore_eos = true,
            "--help" | "-h" => {
                usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    Ok(c)
}

fn jesc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

struct PromptInfo {
    prompt_ids: Vec<u32>,
    image_features: Vec<f32>, // [total_image_tokens, D] if images
    num_image_tokens: usize,
    image_sizes: Vec<(usize, usize)>,
}

fn preprocess_image_paths(paths: &[PathBuf]) -> Result<Vec<image::ProcessedImage>, String> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let img = RgbImage::load_with_fallback(p).map_err(|e| format!("image {}: {e}", p.display()))?;
        let proc = image::preprocess_image(&img).map_err(|e| format!("preprocess {}: {e}", p.display()))?;
        out.push(proc);
    }
    Ok(out)
}

fn prepare_prompt(
    c: &Common,
    tok: &Tokenizer,
    pre: Option<Vec<image::ProcessedImage>>,
) -> Result<(PromptInfo, Vec<VisionImage>), String> {
    let mut pending: Vec<VisionImage> = Vec::new();
    let mut grid_sizes = Vec::new();
    let mut total_img_tokens = 0usize;
    if !c.images.is_empty() {
        let procs = match pre {
            Some(v) => v,
            None => preprocess_image_paths(&c.images)?,
        };
        if procs.len() != c.images.len() {
            return Err("internal: preprocessed image count mismatch".into());
        }
        for proc in procs {
            let gh = proc.grid_h;
            let gw = proc.grid_w;
            total_img_tokens += proc.num_image_tokens;
            grid_sizes.push((gh, gw));
            pending.push(VisionImage { grid_h: gh, grid_w: gw, patches: proc.pixel_values });
        }
    }
    let ids;
    if let Some(ids0) = &c.ids {
        ids = ids0.clone();
    } else if c.raw {
        let p = c.prompt.clone().unwrap_or_default();
        let mut t = String::new();
        if !c.no_bos {
            t.push_str("<|startoftext|>");
        }
        t.push_str(&p);
        ids = tok.encode(&t);
    } else {
        let prompt = c.prompt.clone().ok_or("missing --prompt (or --raw/--ids)")?;
        let mut img_spans = String::new();
        for _ in 0..c.images.len() {
            img_spans.push_str("<|vision_start|><|image|><|vision_end|>");
        }
        let user_content = format!("{img_spans}{prompt}");
        let mut msgs: Vec<ChatMessage> = Vec::new();
        if let Some(sys) = &c.system {
            msgs.push(ChatMessage::system(sys.clone()));
        } else if c.default_system {
            msgs.push(ChatMessage::system(chat::DEFAULT_SYSTEM_PROMPT.to_string()));
        }
        msgs.push(ChatMessage::user(user_content));
        let opts = ChatOptions { add_generation_prompt: true, enable_thinking: c.think, preserve_thinking: false };
        let text = chat::render_chat(&msgs, &opts)?;
        let mut raw_ids = tok.encode(&text);
        if c.images.is_empty() {
            ids = raw_ids;
        } else {
            let img_tok = tok.token_to_id("<|image|>").ok_or("tokenizer has no <|image|> token")?;
            let per_image: Vec<usize> = grid_sizes.iter().map(|&(gh, gw)| gh * gw / 4).collect();
            let mut out = Vec::with_capacity(raw_ids.len() + total_img_tokens);
            let mut img_idx = 0usize;
            for id in raw_ids.drain(..) {
                if id == img_tok {
                    if img_idx >= per_image.len() {
                        return Err("more image placeholders than images".into());
                    }
                    for _ in 0..per_image[img_idx] {
                        out.push(img_tok);
                    }
                    img_idx += 1;
                } else {
                    out.push(id);
                }
            }
            if img_idx != per_image.len() {
                return Err(format!("found {img_idx} image placeholders for {} images", per_image.len()));
            }
            ids = out;
        }
    }
    if c.dump_tokens {
        eprintln!("prompt ids ({}): {}", ids.len(), ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    }
    Ok((PromptInfo { prompt_ids: ids, image_features: Vec::new(), num_image_tokens: total_img_tokens, image_sizes: grid_sizes }, pending))
}

fn build_prompt(c: &Common, tok: &Tokenizer, encoder: Option<&VisionEncoder>) -> Result<PromptInfo, String> {
    let (mut pinfo, pending) = prepare_prompt(c, tok, None)?;
    if !pending.is_empty() {
        let enc = encoder.ok_or("--image requires --mmproj <path>")?;
        let mut feats = Vec::new();
        for (i, vi) in pending.into_iter().enumerate() {
            let t0 = std::time::Instant::now();
            let f = enc.encode(&vi).map_err(|e| format!("vision encode: {e}"))?;
            let path = c.images.get(i).map(|p| p.display().to_string()).unwrap_or_default();
            if !c.quiet && !c.json {
                eprintln!(
                    "[brr] image {}: {}x{} patches ({} tokens) encoded in {:.2}s",
                    path,
                    vi.grid_h,
                    vi.grid_w,
                    vi.grid_h * vi.grid_w / 4,
                    t0.elapsed().as_secs_f64()
                );
            }
            feats.extend_from_slice(&f);
        }
        pinfo.image_features = feats;
    }
    Ok(pinfo)
}

fn build_embeddings(model: &Model, p: &PromptInfo, tok: &Tokenizer) -> Vec<f32> {
    let d = model.config.n_embd;
    // Parallel row-dequant for every token, then overwrite the image
    // placeholder rows with their vision features. The overwritten rows are
    // bit-identical to the previous per-token fallback path; extra features
    // beyond the placeholder count are ignored and a missing feature keeps
    // its token embedding exactly as before.
    let mut emb = model.embed_ids(&p.prompt_ids);
    if p.num_image_tokens > 0 {
        let img_tok = tok.token_to_id("<|image|>").unwrap_or(125030);
        let n_feat = p.image_features.len() / d;
        let mut fi = 0usize;
        for (ti, &id) in p.prompt_ids.iter().enumerate() {
            if id == img_tok && fi < n_feat {
                let dst = &mut emb[ti * d..(ti + 1) * d];
                let src = &p.image_features[fi * d..(fi + 1) * d];
                dst.copy_from_slice(src);
                fi += 1;
            }
        }
    }
    emb
}

/// Speculative decoding is exact for greedy argmax verification, including
/// with repetition/presence/frequency penalties: each verification row is
/// sampled greedily against the exact token history up to that row (see
/// `Sampler::greedy_verify_rows`), so speculative ids are identical to plain
/// greedy decoding under any penalty configuration. Non-greedy sampling falls
/// back to plain decoding.
fn spec_eligible(c: &Common) -> bool {
    c.greedy || !(c.temperature > 0.0) || !c.temperature.is_finite()
}

fn draft_n() -> usize {
    std::env::var("BRR_DRAFT_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5)
        .clamp(1, 9)
}

fn draft_pmin() -> f32 {
    std::env::var("BRR_DRAFT_PMIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

fn lookup_requested(c: &Common) -> bool {
    c.lookup
        || std::env::var("BRR_LOOKUP")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false)
}

fn lookup_max_n() -> usize {
    // Default 5 (was 9): measured +15-20% decode tok/s on repetitive
    // prompts (verify-batch rows grow with draft length while
    // acceptance is front-loaded), identical greedy ids on the
    // repeat-sentence validation prompt at N=3/4/5/9. Env overrides.
    std::env::var("BRR_LOOKUP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5)
        .clamp(1, 16)
}

/// Consecutive prompt-lookup attempts without any repeated-span candidate
/// before lookup is early-disabled for the rest of the generation. Avoids
/// any per-round lookup overhead on non-repetitive prose. Env overrides.
fn lookup_miss_limit() -> u32 {
    std::env::var("BRR_LOOKUP_MISSES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

/// One speculative-decoding session: owns the target/draft borrows and the
/// round statistics. Sources, in order: prompt-lookup (free), then the
/// DSpark drafter when present and not early-disabled. Invariant at `step`
/// entry: `model.pos == draft.ctx_len()` (when a drafter is present) == P,
/// and `anchor` is the last emitted token in `history`, not yet fed to
/// either model (its position is P).
struct SpecGen<'a> {
    model: &'a mut Model,
    draft: Option<&'a mut DraftModel>,
    tap_layers: Vec<usize>,
    lookup: bool,
    rounds: u64,
    drafted: u64,
    accepted: u64,
    lk_rounds: u64,
    lk_drafted: u64,
    lk_accepted: u64,
    ds_rounds: u64,
    ds_drafted: u64,
    ds_accepted: u64,
    dspark_off: bool,
    lookup_off: bool,
    /// Reused logits buffer for the plain-decode fallback.
    logits_buf: Vec<f32>,
    /// Hash index for prompt-lookup over the append-only history.
    lookup_index: PromptLookup,
    lk_misses: u32,
    /// Miss/attempt limits cached from env at session start.
    lk_miss_limit: u32,
    lk_n: usize,
    ds_cap: usize,
    pmin: f32,
    /// Adaptive DSpark draft length: starts at `draft_n()`, shrinks to
    /// `accepted+1` after a partial rejection, regrows by 1 on full
    /// acceptance (capped at `draft_n()`). Acceptance is bimodal in
    /// practice (~100% on counting/copy vs first-token-only on prose);
    /// a fixed n=5 wastes a t=6 verify + t=5 draft pass to yield ~2
    /// tokens on prose, where n=2 yields the same 2 tokens cheaper.
    ds_n: usize,
}

impl<'a> SpecGen<'a> {
    fn new(model: &'a mut Model, draft: Option<&'a mut DraftModel>, lookup: bool) -> Self {
        let tap_layers = draft
            .as_ref()
            .map(|d| d.config.target_layers.clone())
            .unwrap_or_default();
        let ds_cap = draft_n();
        Self {
            model,
            draft,
            tap_layers,
            lookup,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            lk_rounds: 0,
            lk_drafted: 0,
            lk_accepted: 0,
            ds_rounds: 0,
            ds_drafted: 0,
            ds_accepted: 0,
            dspark_off: false,
            lookup_off: false,
            logits_buf: Vec::new(),
            lookup_index: PromptLookup::new(),
            lk_misses: 0,
            lk_miss_limit: lookup_miss_limit(),
            lk_n: lookup_max_n(),
            ds_cap,
            pmin: draft_pmin(),
            ds_n: ds_cap,
        }
    }

    /// One round: draft via lookup or DSpark, verify with one batched target
    /// forward, roll back to the accepted prefix + bonus, and inject taps.
    /// Falls back to a single-token verify (plain decode) when no drafter
    /// source is available/enabled. Returns tokens to emit. `sampler` must
    /// be in greedy mode and supplies the exact penalty-aware argmax for
    /// verification (the plain-decode fallback uses `sampler.sample`).
    fn step(&mut self, anchor: u32, history: &[u32], sampler: &mut Sampler) -> Result<Vec<u32>, String> {
        let p = self.model.pos;
        if let Some(d) = &self.draft {
            if !self.dspark_off {
                debug_assert_eq!(p, d.ctx_len());
            }
        }
        debug_assert_eq!(history.last(), Some(&anchor));
        let room = self.model.max_seq.saturating_sub(p + 1);
        if room == 0 {
            return Ok(Vec::new());
        }
        let ds_want = match &self.draft {
            Some(d) => self.ds_n.min(d.config.block_size).min(room),
            None => 0,
        };
        let lk_want = self.lk_n.min(room);

        let mut draft_tokens: Option<Vec<u32>> = None;
        let mut from_lookup = false;
        if self.lookup && !self.lookup_off && lk_want >= 3 {
            if let Some(cand) = self.lookup_index.propose(history, lk_want) {
                if cand.len() >= 3 {
                    draft_tokens = Some(cand);
                    from_lookup = true;
                    self.lk_misses = 0;
                }
            }
        }
        if self.lookup && !self.lookup_off && !from_lookup {
            self.lk_misses += 1;
            // Without a drafter, early-disable lookup on prompts with no
            // repeated spans so the fallback is plain decode with no scan
            // overhead. With DSpark active a missed lookup is a single hash
            // probe per round, so keep it enabled for late repetitions.
            if (self.draft.is_none() || self.dspark_off) && self.lk_misses >= self.lk_miss_limit {
                self.lookup_off = true;
                self.lookup_index.release();
            }
        }
        if draft_tokens.is_none() && self.draft.is_some() && !self.dspark_off && ds_want > 0 {
            let pmin = self.pmin;
            let outd = {
                let d = self.draft.as_deref_mut().unwrap();
                d.draft(self.model.token_embd(), self.model.token_embd(), anchor, p, ds_want, pmin)?
            };
            let dlen = if pmin > 0.0 {
                outd.tokens
                    .iter()
                    .zip(&outd.conf)
                    .take_while(|(_, cf)| **cf >= pmin)
                    .count()
                    .max(1)
                    .min(outd.tokens.len())
            } else {
                outd.tokens.len()
            };
            draft_tokens = Some(outd.tokens[..dlen].to_vec());
        }

        let Some(draft_tokens) = draft_tokens else {
            self.rounds += 1;
            if self.draft.is_none() || self.dspark_off {
                // No drafter will be consulted again (none present, or
                // early-disabled): plain decode without tap capture/inject.
                self.model.decode_one_into(anchor, &mut self.logits_buf);
                return Ok(vec![sampler.sample(&mut self.logits_buf, history)]);
            }
            // DSpark still active: one-row verify keeps model/draft
            // positions in sync (captures taps for injection).
            let pen = sampler.greedy_penalties_active();
            let vo = self.model.forward_verify_argmax(&[anchor], &self.tap_layers, !pen);
            let tok = if pen {
                let (_, ids) = sampler.greedy_verify_rows(self.model.last_logits_all(1), &[], history);
                ids[0]
            } else {
                vo.argmax_all[0]
            };
            let ids = vec![tok];
            let snap = vo.conv_snap.as_ref().expect("verify captures conv snapshot");
            self.model.rollback_to(p + 1, snap, 1);
            if let Some(d) = self.draft.as_deref_mut() {
                let tw = d.tap_width();
                d.inject(&vo.taps[..tw], p, 1)?;
            }
            return Ok(ids);
        };

        let dlen = draft_tokens.len();
        self.drafted += dlen as u64;
        self.rounds += 1;
        if from_lookup {
            self.lk_rounds += 1;
            self.lk_drafted += dlen as u64;
        } else {
            self.ds_rounds += 1;
            self.ds_drafted += dlen as u64;
        }
        let mut verify_in = vec![anchor];
        verify_in.extend_from_slice(&draft_tokens);
        let want_taps = self.draft.is_some() && !self.dspark_off;
        let tap_arg: &[usize] = if want_taps { &self.tap_layers } else { &[] };
        let pen = sampler.greedy_penalties_active();
        let vo = self.model.forward_verify_argmax(&verify_in, tap_arg, !pen);
        let (accepted, ids) = if pen {
            let t = verify_in.len();
            sampler.greedy_verify_rows(self.model.last_logits_all(t), &draft_tokens, history)
        } else {
            greedy_verify(&draft_tokens, &vo.argmax_all)
        };
        self.accepted += accepted as u64;
        if from_lookup {
            self.lk_accepted += accepted as u64;
        } else {
            self.ds_accepted += accepted as u64;
        }
        let snap = vo.conv_snap.as_ref().expect("verify captures conv snapshot");
        self.model.rollback_to(p + ids.len(), snap, ids.len());
        if want_taps {
            if let Some(d) = self.draft.as_deref_mut() {
                let tw = d.tap_width();
                d.inject(&vo.taps[..ids.len() * tw], p, ids.len())?;
            }
        }
        // Adapt DSpark draft length to the last round (lookup rounds
        // do not drive it): full acceptance regrows toward the cap,
        // partial acceptance sets n = accepted+1 (the first rejected
        // position), zero acceptance collapses to n=1.
        if !from_lookup {
            let cap = self.ds_cap;
            if accepted >= dlen {
                self.ds_n = (self.ds_n + 1).min(cap);
            } else {
                self.ds_n = (accepted + 1).clamp(1, cap);
            }
        }
        // Early-disable failing sources so a bad prompt degrades to plain
        // decode speed instead of paying draft+verify overhead every round.
        if !from_lookup
            && ((self.ds_rounds >= 2 && self.ds_drafted >= 10 && self.ds_accepted == 0)
                || (self.ds_rounds >= 2
                    && self.ds_drafted >= 12
                    && (self.ds_accepted as f64) < 0.35 * (self.ds_drafted as f64))
                || (self.ds_rounds >= 8 && (self.ds_accepted as f64) < 0.5 * (self.ds_rounds as f64)))
        {
            self.dspark_off = true;
        }
        if from_lookup
            && ((self.lk_rounds >= 1 && self.lk_drafted >= 3 && self.lk_accepted == 0)
                || (self.lk_rounds >= 2
                    && self.lk_drafted >= 6
                    && (self.lk_accepted as f64) < 0.34 * (self.lk_drafted as f64))
                || (self.lk_rounds >= 4
                    && self.lk_drafted >= 8
                    && (self.lk_accepted as f64) < 0.5 * (self.lk_drafted as f64)))
        {
            self.lookup_off = true;
            self.lookup_index.release();
        }
        Ok(ids)
    }

    fn stats_line(&self) -> String {
        let per_round = if self.rounds > 0 {
            (self.accepted + self.rounds) as f64 / self.rounds as f64
        } else {
            0.0
        };
        let mut s = format!(
            "[brr] spec: rounds={} drafted={} accepted={} ({:.2} tok/round)",
            self.rounds, self.drafted, self.accepted, per_round
        );
        if self.lk_rounds > 0 {
            s.push_str(&format!(
                " lookup={}/{} ({:.2}/round{})",
                self.lk_accepted,
                self.lk_drafted,
                (self.lk_accepted as f64 + self.lk_rounds as f64) / self.lk_rounds as f64,
                if self.lookup_off { ",off" } else { "" }
            ));
        }
        if self.dspark_off {
            s.push_str(" dspark=off");
        }
        s
    }
}

/// Load the drafter when requested and eligible; warn and disable otherwise.
fn load_draft(c: &Common, max_seq: usize) -> Result<Option<DraftModel>, String> {
    match &c.draft {
        None => Ok(None),
        Some(p) => {
            if !spec_eligible(c) {
                eprintln!("[brr] warning: --draft needs greedy sampling (--greedy or --temp 0); using plain decoding");
                return Ok(None);
            }
            let dthreads = std::env::var("BRR_DRAFT_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(c.threads)
                .max(1);
            Ok(Some(DraftModel::load(p, max_seq.min(4096), dthreads)?))
        }
    }
}

fn stream_print(tok: &Tokenizer, generated: &[u32], dec: &mut StreamDecoder, quiet: bool, json: bool) {
    if !json && !quiet {
        let piece = dec.push(tok, generated);
        if !piece.is_empty() {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        }
    }
}

fn sampler_config(c: &Common) -> SamplerConfig {
    SamplerConfig {
        temperature: c.temperature,
        top_k: c.top_k,
        top_p: c.top_p,
        min_p: c.min_p,
        repetition_penalty: c.repetition_penalty,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: c.seed,
        greedy: c.greedy,
    }
}

fn cmd_info(c: &Common, tok: &Tokenizer, model_path: &Path, mmproj: Option<&Path>) -> Result<(), String> {
    let g = brr::gguf::Gguf::load(model_path)?;
    let cfg = Config::from_gguf(&g)?;
    let mut n_q4 = 0usize;
    let mut b_q4 = 0usize;
    let mut n_q6 = 0usize;
    let mut b_q6 = 0usize;
    let mut n_f32 = 0usize;
    let mut b_f32 = 0usize;
    let mut total_bytes = 0usize;
    for t in g.tensors.values() {
        total_bytes += t.nbytes;
        match t.ggml_type {
            12 => {
                n_q4 += 1;
                b_q4 += t.nbytes;
            }
            14 => {
                n_q6 += 1;
                b_q6 += t.nbytes;
            }
            _ => {
                n_f32 += 1;
                b_f32 += t.nbytes;
            }
        }
    }
    let mut obj = String::new();
    obj.push('{');
    obj.push_str(&format!("\"model\":\"{}\",", jesc(&model_path.display().to_string())));
    obj.push_str(&format!("\"version\":\"{VERSION}\","));
    obj.push_str(&format!("\"architecture\":\"lfm3-vl\",\"layers\":{},\"hidden_size\":{},\"ffn_size\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"vocab\":{},\"sliding_window\":{},\"shortconv_cache\":{},\"max_context\":{},",
        cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.vocab, cfg.sliding_window, cfg.l_cache, g.meta_u64("lfm3.context_length").unwrap_or(128000)));
    obj.push_str(&format!("\"threads\":{},\"tensor_bytes\":{},\"q4_k_tensors\":{},\"q4_k_bytes\":{},\"q6_k_tensors\":{},\"q6_k_bytes\":{},\"f32_tensors\":{},\"f32_bytes\":{},\"tokenizer_vocab\":{}",
        c.threads, total_bytes, n_q4, b_q4, n_q6, b_q6, n_f32, b_f32, tok.vocab_size()));
    if let Some(mp) = mmproj {
        let gm = brr::gguf::Gguf::load(mp)?;
        let mb: usize = gm.tensors.values().map(|t| t.nbytes).sum();
        obj.push_str(&format!(",\"mmproj\":\"{}\",\"mmproj_bytes\":{},\"vision_layers\":{},\"vision_hidden\":{},\"vision_heads\":{},\"patch_size\":{},\"spatial_merge\":{}",
            jesc(&mp.display().to_string()), mb,
            gm.meta_u64("clip.vision.block_count").unwrap_or(0),
            gm.meta_u64("clip.vision.embedding_length").unwrap_or(0),
            gm.meta_u64("clip.vision.attention.head_count").unwrap_or(0),
            gm.meta_u64("clip.vision.patch_size").unwrap_or(0),
            gm.meta_u64("clip.vision.spatial_merge_size").unwrap_or(0)));
    }
    obj.push('}');
    if c.json {
        println!("{obj}");
    } else {
        println!("brr {VERSION} — LFM3-VL-2B inference engine");
        println!("model        : {}", model_path.display());
        println!("language     : {} layers, d={}, ffn={}, heads={}/{} kv, head_dim={}", cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        println!("sliding win  : {}, shortconv width {}", cfg.sliding_window, cfg.l_cache);
        println!("context max  : {}", g.meta_u64("lfm3.context_length").unwrap_or(128000));
        println!("vocab        : {}", tok.vocab_size());
        println!("weights      : {:.1} MB ({} Q4_K tensors/{:.1} MB, {} Q6_K/{:.1} MB, {} f32/{:.1} MB)", total_bytes as f64 / 1e6, n_q4, b_q4 as f64 / 1e6, n_q6, b_q6 as f64 / 1e6, n_f32, b_f32 as f64 / 1e6);
        if let Some(mp) = mmproj {
            let gm = brr::gguf::Gguf::load(mp)?;
            let mb: usize = gm.tensors.values().map(|t| t.nbytes).sum();
            println!("mmproj       : {} ({:.1} MB), {} vision layers, d={}, heads={}, patch={}, merge={}", mp.display(), mb as f64 / 1e6,
                gm.meta_u64("clip.vision.block_count").unwrap_or(0), gm.meta_u64("clip.vision.embedding_length").unwrap_or(0),
                gm.meta_u64("clip.vision.attention.head_count").unwrap_or(0), gm.meta_u64("clip.vision.patch_size").unwrap_or(0),
                gm.meta_u64("clip.vision.spatial_merge_size").unwrap_or(0));
        }
    }
    Ok(())
}

fn cmd_run(
    c: &Common,
    tok_handle: std::thread::JoinHandle<Result<Tokenizer, String>>,
    encoder: Option<&VisionEncoder>,
    pre_images: Option<std::thread::JoinHandle<Result<Vec<image::ProcessedImage>, String>>>,
) -> Result<(), String> {
    // Overlap weight loading with tokenizer parsing and prompt/image
    // preparation: spawn weight loads first, then join the tokenizer.
    let overlap = std::env::var_os("BRR_NO_OVERLAP").is_none();
    let lm_path = c.model.clone();
    let load_threads = c.threads;
    let load0 = std::time::Instant::now();
    let weights_handle = if overlap {
        let p = lm_path.clone();
        Some(std::thread::spawn(move || Model::load_weights(&p, load_threads)))
    } else {
        None
    };
    let draft_handle = if overlap && c.draft.is_some() && spec_eligible(c) {
        let p = c.draft.clone().unwrap();
        let dthreads = std::env::var("BRR_DRAFT_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(c.threads)
            .max(1);
        Some(std::thread::spawn(move || DraftModel::load(&p, 4096, dthreads)))
    } else {
        None
    };
    let tok = tok_handle.join().map_err(|_| "tokenizer thread panicked".to_string())??;
    let pre = match pre_images {
        Some(h) => Some(h.join().map_err(|_| "image preprocess thread panicked".to_string())??),
        None => None,
    };
    let (mut pinfo, pending) = prepare_prompt(c, &tok, pre)?;
    if pinfo.prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    let need_ctx = pinfo.prompt_ids.len() + c.max_tokens + 8;
    let max_seq = c.ctx.unwrap_or(0).max(need_ctx);
    if !pending.is_empty() {
        let enc = encoder.ok_or("--image requires --mmproj <path>")?;
        let mut feats = Vec::new();
        for (i, vi) in pending.into_iter().enumerate() {
            let t0 = std::time::Instant::now();
            let f = enc.encode(&vi).map_err(|e| format!("vision encode: {e}"))?;
            let path = c.images.get(i).map(|p| p.display().to_string()).unwrap_or_default();
            if !c.quiet && !c.json {
                eprintln!(
                    "[brr] image {}: {}x{} patches ({} tokens) encoded in {:.2}s",
                    path,
                    vi.grid_h,
                    vi.grid_w,
                    vi.grid_h * vi.grid_w / 4,
                    t0.elapsed().as_secs_f64()
                );
            }
            feats.extend_from_slice(&f);
        }
        pinfo.image_features = feats;
    }
    let mut model = match weights_handle {
        Some(h) => h.join().map_err(|_| "model load thread panicked".to_string())??,
        None => Model::load_weights(&lm_path, c.threads)?,
    };
    model.init_cache(max_seq);
    let load_s = load0.elapsed().as_secs_f64();
    let mut draft_model = match draft_handle {
        Some(h) => Some(h.join().map_err(|_| "draft load thread panicked".to_string())??),
        None => load_draft(c, max_seq)?,
    };
    let emb = build_embeddings(&model, &pinfo, &tok);

    // Stops: model EOS, <|im_end|>, <|endoftext|>, plus explicit ids.
    let mut stops = vec![model.config.eos_id];
    for t in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok.token_to_id(t) {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    }
    stops.extend_from_slice(&c.stop_ids);

    let mut sampler = Sampler::new(sampler_config(c));
    let mut all_ids = pinfo.prompt_ids.clone();
    let mut generated: Vec<u32> = Vec::new();
    let mut stream_dec = StreamDecoder::new();

    let t_prefill = std::time::Instant::now();
    let mut logits = if let Some(dm) = draft_model.as_mut() {
        let tl = dm.config.target_layers.clone();
        let (lg, taps) = model.prefill_taps(&emb, pinfo.prompt_ids.len(), &tl);
        dm.inject(&taps, 0, pinfo.prompt_ids.len())?;
        lg
    } else {
        model.forward_embeddings(&emb, pinfo.prompt_ids.len())
    };
    let prefill_s = t_prefill.elapsed().as_secs_f64();
    let ttft0 = t_prefill;
    let mut first_token_s = None;
    let mut decode_s = 0f64;
    let mut stop_reason = "length";
    let lookup_on = lookup_requested(c);
    let spec_active = draft_model.is_some() || (lookup_on && spec_eligible(c));
    if spec_active {
        // Speculative path (DSpark and/or prompt-lookup): first token from
        // prefill logits, then draft/verify rounds. Greedy eligibility was
        // checked at load.
        let first = sampler.sample(&mut logits, &all_ids);
        if stops.contains(&first) {
            stop_reason = "stop";
        } else {
            generated.push(first);
            all_ids.push(first);
            first_token_s = Some(ttft0.elapsed().as_secs_f64());
            stream_print(&tok, &generated, &mut stream_dec, c.quiet, c.json);
            let mut anchor = first;
            let mut spec = SpecGen::new(&mut model, draft_model.as_mut(), lookup_on);
            'spec_loop: while generated.len() < c.max_tokens {
                let td = std::time::Instant::now();
                let ids = spec.step(anchor, &all_ids, &mut sampler)?;
                decode_s += td.elapsed().as_secs_f64();
                if ids.is_empty() {
                    break 'spec_loop;
                }
                for id in ids {
                    if generated.len() >= c.max_tokens {
                        break 'spec_loop;
                    }
                    if stops.contains(&id) {
                        stop_reason = "stop";
                        break 'spec_loop;
                    }
                    generated.push(id);
                    all_ids.push(id);
                    anchor = id;
                    stream_print(&tok, &generated, &mut stream_dec, c.quiet, c.json);
                }
            }
            if spec.drafted > 0 || spec.draft.is_some() {
                eprintln!("{}", spec.stats_line());
            }
        }
    } else {
        for step in 0..c.max_tokens {
            let td = std::time::Instant::now();
            let next = sampler.sample(&mut logits, &all_ids);
            if stops.contains(&next) {
                stop_reason = "stop";
                break;
            }
            generated.push(next);
            all_ids.push(next);
            if first_token_s.is_none() {
                first_token_s = Some(ttft0.elapsed().as_secs_f64());
            }
            stream_print(&tok, &generated, &mut stream_dec, c.quiet, c.json);
            if step + 1 >= c.max_tokens {
                break;
            }
            model.decode_one_into(next, &mut logits);
            decode_s += td.elapsed().as_secs_f64();
        }
    }
    if !c.json && !c.quiet {
        println!();
    }
    let text = tok.decode(&generated, true);
    let (thinking, answer) = chat::split_thinking(&text);
    let prefill_tps = if prefill_s > 0.0 { pinfo.prompt_ids.len() as f64 / prefill_s } else { 0.0 };
    let decode_tps = if decode_s > 0.0 && generated.len() > 1 { (generated.len() - 1) as f64 / decode_s } else { 0.0 };
    let ttft = first_token_s.unwrap_or(0.0);
    if c.json {
        println!(
            "{{\"text\":\"{}\",\"answer\":\"{}\",\"thinking\":\"{}\",\"prompt_tokens\":{},\"generated_tokens\":{},\"finish_reason\":\"{}\",\"prompt_ids\":[{}],\"generated_ids\":[{}],\"load_seconds\":{:.6},\"prefill_seconds\":{:.6},\"prefill_tokens_per_second\":{:.3},\"decode_seconds\":{:.6},\"decode_tokens_per_second\":{:.3},\"ttft_seconds\":{:.6},\"total_seconds\":{:.6},\"image_tokens\":{},\"image_grids\":[{}],\"threads\":{}}}",
            jesc(&text), jesc(&answer), jesc(&thinking), pinfo.prompt_ids.len(), generated.len(), stop_reason,
            pinfo.prompt_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
            generated.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
            load_s, prefill_s, prefill_tps, decode_s, decode_tps, ttft, load0.elapsed().as_secs_f64(),
            pinfo.num_image_tokens, pinfo.image_sizes.iter().map(|(h, w)| format!("[{h},{w}]")).collect::<Vec<_>>().join(","), c.threads
        );
    } else if c.stats && !c.quiet {
        eprintln!(
            "[brr] prompt {} tok, generated {} tok ({}), load {:.2}s, prefill {:.2}s ({:.1} tok/s), decode {:.2}s ({:.1} tok/s), ttft {:.2}s",
            pinfo.prompt_ids.len(), generated.len(), stop_reason, load_s, prefill_s, prefill_tps, decode_s, decode_tps, ttft
        );
    }
    Ok(())
}

fn synthetic_chat_tokens(tok: &Tokenizer, target: usize, think: bool) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    ids.push(tok.token_to_id("<|startoftext|>").unwrap_or(124894));
    ids.push(tok.token_to_id("<|im_start|>").unwrap_or(124899));
    ids.extend(tok.encode("user\n"));
    let base = ids.len();
    let filler = tok.encode("The quick brown fox jumps over the lazy dog while engineers measure memory bandwidth and cache locality on laptop processors. ");
    if !filler.is_empty() {
        while ids.len() < target.saturating_sub(8) {
            ids.extend_from_slice(&filler);
        }
    }
    // trim filler overshoot to land near target
    let tail = {
        let mut t = Vec::new();
        t.push(tok.token_to_id("<|im_end|>").unwrap_or(124900));
        t.push(tok.token_to_id("<|im_start|>").unwrap_or(124899));
        t.extend(tok.encode("assistant\n"));
        if think {
            t.push(tok.token_to_id(" thinking").unwrap_or(124901));
        } else {
            t.push(tok.token_to_id(" thinking").unwrap_or(124901));
            t.push(tok.token_to_id("</think>").unwrap_or(124902));
        }
        t
    };
    let want_body = target.saturating_sub(base + tail.len()).max(1);
    while ids.len() > base + want_body && ids.len() > base {
        ids.pop();
    }
    ids.extend_from_slice(&tail);
    let _ = think;
    ids
}

/// Concurrent-sequence decode throughput: prefill one prompt with the
/// single-sequence path, clone its KV/conv state per sequence, then run
/// batched decode steps (one weight stream per step for all sequences).
/// Greedy only; sequences start identical (throughput measurement).
fn cmd_bench_batch(c: &Common, tok_handle: std::thread::JoinHandle<Result<Tokenizer, String>>, encoder: Option<&VisionEncoder>) -> Result<(), String> {
    let overlap = std::env::var_os("BRR_NO_OVERLAP").is_none();
    let lm_path = c.model.clone();
    let load_threads = c.threads;
    let load0 = std::time::Instant::now();
    let weights_handle = if overlap {
        let p = lm_path.clone();
        Some(std::thread::spawn(move || Model::load_weights(&p, load_threads)))
    } else {
        None
    };
    let tok = tok_handle.join().map_err(|_| "tokenizer thread panicked".to_string())??;
    let pinfo = if let Some(n) = c.bench_tokens {
        let ids = synthetic_chat_tokens(&tok, n, c.think);
        PromptInfo { prompt_ids: ids, image_features: Vec::new(), num_image_tokens: 0, image_sizes: Vec::new() }
    } else {
        build_prompt(c, &tok, encoder)?
    };
    if pinfo.prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    let need_ctx = pinfo.prompt_ids.len() + c.max_tokens + 8;
    let max_seq = c.ctx.unwrap_or(0).max(need_ctx);
    let mut model = match weights_handle {
        Some(h) => h.join().map_err(|_| "model load thread panicked".to_string())??,
        None => Model::load_weights(&lm_path, c.threads)?,
    };
    model.init_cache(max_seq);
    let load_s = load0.elapsed().as_secs_f64();
    if !c.greedy && c.temperature > 0.0 {
        eprintln!("[brr] bench-batch: forcing greedy decoding for throughput measurement");
    }
    let emb = build_embeddings(&model, &pinfo, &tok);
    let tp = std::time::Instant::now();
    let logits = model.forward_embeddings(&emb, pinfo.prompt_ids.len());
    let prefill_s = tp.elapsed().as_secs_f64();
    let nseqs = c.seqs.max(1);
    let mut seqs: Vec<SeqState> = (0..nseqs).map(|_| SeqState::clone_from_model(&model)).collect();
    let vocab = model.config.vocab;
    let first = brr::sampler::argmax(&logits);
    let mut tokens_b = vec![first; nseqs];
    let mut gen_per_seq = 1usize; // first token from prefill logits
    let mut decode_s = 0f64;
    let mut logits_all: Vec<f32> = Vec::new();
    while gen_per_seq < c.max_tokens {
        let td = std::time::Instant::now();
        model.forward_batch_step_into(&mut seqs, &tokens_b, &mut logits_all);
        decode_s += td.elapsed().as_secs_f64();
        for (b, row) in logits_all.chunks_exact(vocab).enumerate() {
            tokens_b[b] = brr::sampler::argmax(row);
        }
        gen_per_seq += 1;
    }
    let steps = gen_per_seq.saturating_sub(1) as f64;
    let agg_tps = if decode_s > 0.0 { nseqs as f64 * steps / decode_s } else { 0.0 };
    let per_seq_tps = agg_tps / nseqs as f64;
    if c.json {
        println!(
            "{{\"prompt_tokens\":{},\"seqs\":{},\"max_tokens\":{},\"threads\":{},\"load_seconds\":{:.6},\"prefill_seconds\":{:.6},\"prefill_tokens_per_second\":{:.3},\"decode_seconds\":{:.6},\"aggregate_decode_tokens_per_second\":{:.3},\"per_seq_decode_tokens_per_second\":{:.3}}}",
            pinfo.prompt_ids.len(),
            nseqs,
            c.max_tokens,
            c.threads,
            load_s,
            prefill_s,
            pinfo.prompt_ids.len() as f64 / prefill_s.max(1e-9),
            decode_s,
            agg_tps,
            per_seq_tps
        );
    } else {
        println!("brr bench-batch: prompt {} tokens, seqs {}, max_new {}, threads {}, load {:.2}s", pinfo.prompt_ids.len(), nseqs, c.max_tokens, c.threads, load_s);
        println!("  prefill {:.3}s ({:.1} tok/s)", prefill_s, pinfo.prompt_ids.len() as f64 / prefill_s.max(1e-9));
        println!(
            "  decode {} steps in {:.3}s: aggregate {:.1} tok/s ({:.2} tok/s per seq)",
            steps as usize, decode_s, agg_tps, per_seq_tps
        );
    }
    Ok(())
}

fn cmd_bench(c: &Common, tok_handle: std::thread::JoinHandle<Result<Tokenizer, String>>, encoder: Option<&VisionEncoder>) -> Result<(), String> {
    // Overlap weight loading with tokenizer parsing (see cmd_run).
    let overlap = std::env::var_os("BRR_NO_OVERLAP").is_none();
    let lm_path = c.model.clone();
    let load_threads = c.threads;
    let load0 = std::time::Instant::now();
    let weights_handle = if overlap {
        let p = lm_path.clone();
        Some(std::thread::spawn(move || Model::load_weights(&p, load_threads)))
    } else {
        None
    };
    let draft_handle = if overlap && c.draft.is_some() && spec_eligible(c) {
        let p = c.draft.clone().unwrap();
        let dthreads = std::env::var("BRR_DRAFT_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(c.threads)
            .max(1);
        Some(std::thread::spawn(move || DraftModel::load(&p, 4096, dthreads)))
    } else {
        None
    };
    let tok = tok_handle.join().map_err(|_| "tokenizer thread panicked".to_string())??;
    let pinfo = if let Some(n) = c.bench_tokens {
        let ids = synthetic_chat_tokens(&tok, n, c.think);
        PromptInfo { prompt_ids: ids, image_features: Vec::new(), num_image_tokens: 0, image_sizes: Vec::new() }
    } else {
        build_prompt(c, &tok, encoder)?
    };
    let need_ctx = pinfo.prompt_ids.len() + c.max_tokens + 8;
    let max_seq = c.ctx.unwrap_or(0).max(need_ctx);
    let mut model = match weights_handle {
        Some(h) => h.join().map_err(|_| "model load thread panicked".to_string())??,
        None => Model::load_weights(&lm_path, c.threads)?,
    };
    model.init_cache(max_seq);
    let load_s = load0.elapsed().as_secs_f64();
    let mut draft_model = match draft_handle {
        Some(h) => Some(h.join().map_err(|_| "draft load thread panicked".to_string())??),
        None => load_draft(c, max_seq)?,
    };
    let emb = build_embeddings(&model, &pinfo, &tok);
    let mut stops = vec![model.config.eos_id];
    for t in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok.token_to_id(t) {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    }
    stops.extend_from_slice(&c.stop_ids);
    let mut results: Vec<(f64, f64, usize, f64, f64)> = Vec::new(); // prefill_s, decode_s, gen, prefill_tps, decode_tps
    let total_runs = c.warmup + c.runs;
    for r in 0..total_runs {
        model.reset();
        if let Some(dm) = draft_model.as_mut() {
            dm.reset();
        }
        let mut sampler = Sampler::new(sampler_config(c));
        let mut all_ids = pinfo.prompt_ids.clone();
        let mut gen = 0usize;
        let tp = std::time::Instant::now();
        let mut logits = if let Some(dm) = draft_model.as_mut() {
            let tl = dm.config.target_layers.clone();
            let (lg, taps) = model.prefill_taps(&emb, pinfo.prompt_ids.len(), &tl);
            dm.inject(&taps, 0, pinfo.prompt_ids.len())?;
            lg
        } else {
            model.forward_embeddings(&emb, pinfo.prompt_ids.len())
        };
        let prefill_s = tp.elapsed().as_secs_f64();
        let mut decode_s = 0f64;
        let mut reason = "length";
        let lookup_on = lookup_requested(c);
        let spec_active = draft_model.is_some() || (lookup_on && spec_eligible(c));
        if spec_active {
            let first = sampler.sample(&mut logits, &all_ids);
            if !c.ignore_eos && stops.contains(&first) {
                reason = "stop";
            } else {
                gen += 1;
                all_ids.push(first);
                let mut anchor = first;
                let mut spec = SpecGen::new(&mut model, draft_model.as_mut(), lookup_on);
                'spec_bench: while gen < c.max_tokens {
                    let td = std::time::Instant::now();
                    let ids = spec.step(anchor, &all_ids, &mut sampler)?;
                    decode_s += td.elapsed().as_secs_f64();
                    if ids.is_empty() {
                        break 'spec_bench;
                    }
                    for id in ids {
                        if gen >= c.max_tokens {
                            break 'spec_bench;
                        }
                        if !c.ignore_eos && stops.contains(&id) {
                            reason = "stop";
                            break 'spec_bench;
                        }
                        gen += 1;
                        all_ids.push(id);
                        anchor = id;
                    }
                }
                if spec.drafted > 0 || spec.draft.is_some() {
                    eprintln!("{}", spec.stats_line());
                }
            }
        } else {
            for step in 0..c.max_tokens {
                let next = sampler.sample(&mut logits, &all_ids);
                if !c.ignore_eos && stops.contains(&next) {
                    reason = "stop";
                    break;
                }
                gen += 1;
                all_ids.push(next);
                if step + 1 >= c.max_tokens {
                    break;
                }
                let td = std::time::Instant::now();
                model.decode_one_into(next, &mut logits);
                decode_s += td.elapsed().as_secs_f64();
            }
        }
        if std::env::var_os("BRR_PROFILE").is_some() {
            let names = ["conv_in", "conv_out", "qkv_gate", "attn", "o_proj", "ffn_gate_up", "ffn_down", "lm_head", "unused8", "norm_attn", "norm_post_attn", "add", "norm_ffn", "norm_post_ffn", "conv_loop", "silu", "pass1", "pass2", "embed"];
            let mut line = String::from("[prof]");
            for (idx, ms) in brr::model::profile_take() {
                line.push_str(&format!(" {}={:.1}ms", names.get(idx).copied().unwrap_or("other"), ms));
            }
            eprintln!("{line}");
        }
        let prefill_tps = pinfo.prompt_ids.len() as f64 / prefill_s;
        let decode_tps = if decode_s > 0.0 && gen > 1 { (gen - 1) as f64 / decode_s } else { 0.0 };
        let _ = reason;
        if r >= c.warmup {
            results.push((prefill_s, decode_s, gen, prefill_tps, decode_tps));
        }
    }
    let prompt_n = pinfo.prompt_ids.len();
    let (mut sp, mut sd, mut sg) = (0f64, 0f64, 0usize);
    for &(p, d, g, _, _) in &results {
        sp += p;
        sd += d;
        sg += g;
    }
    let n = results.len().max(1) as f64;
    let avg_prefill_s = sp / n;
    let avg_decode_s = sd / n;
    let avg_prefill_tps = prompt_n as f64 / avg_prefill_s;
    let avg_decode_tps = if avg_decode_s > 0.0 { (sg as f64 / n - 1.0).max(0.0) / avg_decode_s } else { 0.0 };
    if c.json {
        let runs_json: Vec<String> = results
            .iter()
            .map(|&(p, d, g, pp, dd)| {
                format!("{{\"prefill_seconds\":{p:.6},\"decode_seconds\":{d:.6},\"generated_tokens\":{g},\"prefill_tokens_per_second\":{pp:.3},\"decode_tokens_per_second\":{dd:.3}}}")
            })
            .collect();
        println!(
            "{{\"prompt_tokens\":{prompt_n},\"max_tokens\":{},\"threads\":{},\"load_seconds\":{load_s:.6},\"avg_prefill_seconds\":{avg_prefill_s:.6},\"avg_prefill_tokens_per_second\":{avg_prefill_tps:.3},\"avg_decode_seconds\":{avg_decode_s:.6},\"avg_decode_tokens_per_second\":{avg_decode_tps:.3},\"runs\":[{}]}}",
            c.max_tokens, c.threads, runs_json.join(",")
        );
    } else {
        println!("brr bench: prompt {} tokens, max_new {}, threads {}, load {:.2}s", prompt_n, c.max_tokens, c.threads, load_s);
        for (i, &(p, d, g, pp, dd)) in results.iter().enumerate() {
            println!("  run {}: prefill {:.3}s ({:.1} tok/s), decode {} tok in {:.3}s ({:.1} tok/s)", i + 1, p, pp, g.saturating_sub(1), d, dd);
        }
        println!("  avg  : prefill {:.1} tok/s, decode {:.1} tok/s", avg_prefill_tps, avg_decode_tps);
    }
    Ok(())
}


// ---------------------------------------------------------------------------
// `brr serve`: multi-user HTTP serving over the batched decode core.
//
// Design: one scheduler thread owns the model and all sequence states;
// connection threads only parse HTTP/JSON, enqueue a request, and wait for
// the scheduler's reply. New requests enter a pending queue and are
// prefilled in chunks (adaptive: 256 tokens per scheduler step,
// split exactly at a prefix shared with a queued admission; env
// BRR_PREFILL_CHUNK fixes the size) interleaved with batched decode
// steps for active sequences, so a long admission no longer stalls the
// batch for its whole prefill; KV/conv state is cloned into a SeqState
// only when the final chunk completes. A prefix KV cache (LRU,
// BRR_PREFIX_CACHE_MB / BRR_PREFIX_MAX) is consulted when an admission
// reaches the head of the pending queue, and snapshots are taken every
// 64 prefilled tokens plus at each prompt's end (with final logits, so
// exact repeats skip prefill entirely). Requests beyond --seqs
// (actives + pendings) queue in the channel.
/// Scheduler -> connection-handler events for one request. `Done`
/// always carries the full text (non-streaming handlers use it
/// directly); `Token` pieces are emitted only for streaming requests.
enum ServeEvent {
    /// (text piece, is_reasoning)
    Token(String, bool),
    Done { text: String, reasoning: String, completion_tokens: usize, prompt_tokens: usize, finish: String },
}

struct ServeReq {
    /// Prompt token ids already encoded on the connection-handler thread so
    /// long prompt tokenization never stalls the scheduler's decode loop.
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: u64,
    /// Vision features encoded on the connection thread, in placeholder
    /// order, flattened `[total_image_tokens, embd]`; empty for text-only.
    image_feats: Vec<f32>,
    /// Per-image expanded token counts (grid_h*grid_w/4 each).
    image_token_counts: Vec<usize>,
    streaming: bool,
    /// Chat request rendered with thinking enabled (generation prompt
    /// ends with THINK_OPEN); scheduler tags reasoning pieces and
    /// splits them from the answer in `Done`.
    thinking: bool,
    reply: std::sync::mpsc::Sender<Result<ServeEvent, String>>,
}

struct ActiveMeta {
    pending: u32,
    out_ids: Vec<u32>,
    history: Vec<u32>,
    sampler: Sampler,
    max_tokens: usize,
    prompt_ntok: usize,
    streaming: bool,
    thinking: bool,
    in_think: bool,
    answer_started: bool,
    reasoning_ids: Vec<u32>,
    /// Image admission: excluded from finished-KV retention (its
    /// embeddings are not determined by token ids alone).
    has_images: bool,
    /// Decoded text already emitted as `Token` events, tracked
    /// separately for the reasoning and answer phases (stable prefixes
    /// of each phase's decoded ids, trailing U+FFFD held back). A single
    /// shared tracker breaks at the </think> boundary: the answer
    /// prefix can never match the reasoning-prefixed stream, so answer
    /// tokens pile up and flush as one chunk at `Done`.
    sent_reasoning: String,
    sent_answer: String,
    /// Incremental decoders for the two phases: avoid re-decoding the
    /// whole growing sequence (O(L^2)) on every streamed token.
    dec_reasoning: StreamDecoder,
    dec_answer: StreamDecoder,
    /// Index in `out_ids` where the answer phase starts: `Some(0)` for
    /// non-thinking replies, `Some(i+1)` after a `</think>` token at
    /// index `i`, `None` while the think block is still open.
    answer_start: Option<usize>,
    reply: std::sync::mpsc::Sender<Result<ServeEvent, String>>,
}

/// Admission whose prompt is being (or is about to be) prefilled in
/// chunks. `emb` holds the full `[prompt_len, D]` embedding matrix built
/// once at ingest; `offset` counts tokens already run through
/// `forward_embeddings` (== `model.pos` while this entry is the
/// in-flight head of the pending queue). Only the head entry is
/// mid-forward: the model's single-seq caches are the staging area, so
/// chunks of different admissions cannot be interleaved without a
/// cache swap (see report risks).
struct PendingPrefill {
    prompt_ids: Vec<u32>,
    /// Full embedding matrix for multimodal admissions only. Text-only
    /// admissions embed each prefill chunk on demand from `prompt_ids`
    /// instead of materializing `len * D * 4` bytes at ingest (which
    /// blocked the scheduler and held hundreds of MB for long prompts).
    emb: Option<Vec<f32>>,
    offset: usize,
    /// Prefix-cache lookup+restore happens lazily when this admission
    /// reaches the head of the pending queue (not at ingest), so
    /// snapshots captured while earlier admissions prefilled — e.g. a
    /// shared system prompt from concurrent clients — are usable.
    restored: bool,
    /// Image admissions embed vision features that token ids alone do
    /// not determine, so they must neither hit nor populate the prefix
    /// cache (a hit would silently restore another request's image state).
    has_images: bool,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: u64,
    streaming: bool,
    thinking: bool,
    reply: std::sync::mpsc::Sender<Result<ServeEvent, String>>,
}

/// Length of the common token prefix of two prompts.
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn json_extract_string(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let start = body.find(&pat)? + pat.len();
    let rest = body[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'u' => {
                    let h1: String = chars.by_ref().take(4).collect();
                    let mut cp = u32::from_str_radix(&h1, 16).ok()?;
                    if (0xD800..0xDC00).contains(&cp) {
                        // Surrogate pair: expect \uDC00..\uDFFF next.
                        let mut it = chars.clone();
                        if it.next() == Some('\\') && it.next() == Some('u') {
                            let h2: String = it.by_ref().take(4).collect();
                            if let Ok(lo) = u32::from_str_radix(&h2, 16) {
                                if (0xDC00..0xE000).contains(&lo) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                    // Advance the real iterator past the pair.
                                    let _ = chars.next();
                                    let _ = chars.next();
                                    for _ in 0..4 {
                                        chars.next();
                                    }
                                }
                            }
                        }
                    }
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn json_extract_f64(body: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let start = body.find(&pat)? + pat.len();
    let rest = body[start..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(kvs) => kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&Vec<Json>> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        JsonParser { b: s.as_bytes(), i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn parse(&mut self) -> Option<Json> {
        let v = self.value()?;
        self.ws();
        if self.i == self.b.len() {
            Some(v)
        } else {
            None
        }
    }
    fn lit(&mut self, s: &str) -> Option<()> {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            Some(())
        } else {
            None
        }
    }
    fn value(&mut self) -> Option<Json> {
        self.ws();
        match self.peek()? {
            b'n' => self.lit("null").map(|_| Json::Null),
            b't' => self.lit("true").map(|_| Json::Bool(true)),
            b'f' => self.lit("false").map(|_| Json::Bool(false)),
            b'"' => self.string().map(Json::Str),
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Some(Json::Arr(arr));
                }
                loop {
                    arr.push(self.value()?);
                    self.ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
                Some(Json::Arr(arr))
            }
            b'{' => {
                self.i += 1;
                let mut obj = Vec::new();
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Some(Json::Obj(obj));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        return None;
                    }
                    self.i += 1;
                    let v = self.value()?;
                    obj.push((k, v));
                    self.ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
                Some(Json::Obj(obj))
            }
            b'-' | b'0'..=b'9' => {
                let st = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                std::str::from_utf8(&self.b[st..self.i]).ok()?.parse::<f64>().ok().map(Json::Num)
            }
            _ => None,
        }
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.b.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = *self.b.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i)?;
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp)
                                && self.b.get(self.i) == Some(&b'\\')
                                && self.b.get(self.i + 1) == Some(&b'u')
                            {
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xDC00..0xE000).contains(&lo) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                }
                            }
                            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return None,
                    }
                }
                _ => out.push(c),
            }
        }
        Some(String::from_utf8_lossy(&out).into_owned())
    }
}

fn json_parse(s: &str) -> Option<Json> {
    JsonParser::new(s).parse()
}

/// Static model metadata for the OpenAI/Ollama compatibility endpoints.
struct ServeApiInfo {
    model_id: String,
    model_path: String,
    size_bytes: u64,
    modified_unix: i64,
    quant: String,
    has_vision: bool,
    context_length: i64,
    /// Shared vision encoder for API images; connections encode on
    /// their own threads so the scheduler never stalls on tower compute.
    encoder: Option<std::sync::Arc<VisionEncoder>>,
    /// Immutable tokenizer shared with connection threads for prompt encode.
    tokenizer: std::sync::Arc<Tokenizer>,
    no_bos: bool,
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn rfc3339(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86400);
    let secs = unix_secs.rem_euclid(86400);
    let (hh, mm, ss) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or(""), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Sampling parameters shared by all serve endpoints.
struct GenParams {
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: u64,
    stops: Vec<String>,
}

/// Extract generation params from a request object (top-level fields, or
/// Ollama-style nested `options`). Absent fields default to the model-card
/// sampler (temp 0.1, top-k 50) except repeat penalty (1.1 Ollama-style,
/// 1.0 OpenAI-style) and max tokens (128, capped at 8192).
fn gen_params_from(v: &Json, ollama: bool) -> GenParams {
    let opt = v.get("options");
    let num = |keys: &[&str]| -> Option<f64> {
        for k in keys {
            if let Some(x) = v.get(k).and_then(|x| x.as_f64()) {
                return Some(x);
            }
        }
        if let Some(o) = opt {
            for k in keys {
                if let Some(x) = o.get(k).and_then(|x| x.as_f64()) {
                    return Some(x);
                }
            }
        }
        None
    };
    let stops_of = |src: Option<&Json>| -> Vec<String> {
        match src.and_then(|x| x.get("stop")) {
            Some(Json::Str(s)) => vec![s.clone()],
            Some(Json::Arr(a)) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
            _ => Vec::new(),
        }
    };
    let mut stops = stops_of(Some(v));
    if stops.is_empty() {
        stops = stops_of(opt);
    }
    GenParams {
        // Absent/zero = unbounded (until EOS, clamped to remaining
        // context at ingest) — no arbitrary 128-token default, which
        // truncated replies mid-thought once thinking was enabled.
        max_tokens: num(&["max_completion_tokens", "max_tokens", "num_predict"]).map(|x| x.max(0.0) as usize).unwrap_or(0),
        temperature: num(&["temperature"]).map(|x| x.max(0.0) as f32).unwrap_or(0.1),
        top_k: num(&["top_k"]).map(|x| x.max(0.0) as usize).unwrap_or(50),
        top_p: num(&["top_p"]).map(|x| (x.clamp(0.0, 1.0)) as f32).unwrap_or(1.0),
        min_p: num(&["min_p"]).map(|x| x.max(0.0) as f32).unwrap_or(0.0),
        repeat_penalty: num(&["repeat_penalty"]).map(|x| x.max(0.01) as f32).unwrap_or(if ollama { 1.1 } else { 1.0 }),
        presence_penalty: num(&["presence_penalty"]).unwrap_or(0.0) as f32,
        frequency_penalty: num(&["frequency_penalty"]).unwrap_or(0.0) as f32,
        seed: num(&["seed"]).map(|x| x.max(0.0) as u64).unwrap_or(0),
        stops,
    }
}

fn b64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut vals: Vec<u8> = Vec::with_capacity(s.len());
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        vals.push(val(c)?);
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    for ch in vals.chunks(4) {
        match ch.len() {
            4 => {
                let n = ((ch[0] as u32) << 18) | ((ch[1] as u32) << 12) | ((ch[2] as u32) << 6) | ch[3] as u32;
                out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
            }
            3 => {
                let n = ((ch[0] as u32) << 18) | ((ch[1] as u32) << 12) | ((ch[2] as u32) << 6);
                out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8]);
            }
            2 => {
                let n = ((ch[0] as u32) << 18) | ((ch[1] as u32) << 12);
                out.push((n >> 16) as u8);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Decode an image payload supplied as a base64 data URL (OpenAI style)
/// or a raw base64 string (Ollama style).
fn decode_image_payload(s: &str) -> Result<Vec<u8>, String> {
    let b64 = if let Some(rest) = s.strip_prefix("data:") {
        let comma = rest.find(',').ok_or("malformed data URL")?;
        if !rest[..comma].to_ascii_lowercase().contains("base64") {
            return Err("only base64 data URLs are supported for images".to_string());
        }
        &rest[comma + 1..]
    } else if s.starts_with("http://") || s.starts_with("https://") {
        return Err("remote image URLs are not fetched; send base64 data URLs".to_string());
    } else {
        s
    };
    b64_decode(b64).ok_or_else(|| "invalid base64 image payload".to_string())
}

fn payload_to_vision_image(bytes: &[u8]) -> Result<VisionImage, String> {
    let img = RgbImage::load_bytes_with_fallback(bytes).map_err(|e| format!("image decode: {e}"))?;
    let proc = image::preprocess_image(&img).map_err(|e| format!("image preprocess: {e}"))?;
    Ok(VisionImage { grid_h: proc.grid_h, grid_w: proc.grid_w, patches: proc.pixel_values })
}

const IMAGE_SPAN: &str = "<|vision_start|><|image|><|vision_end|>";

fn json_render(v: &Json) -> String {
    match v {
        Json::Null => "null".to_string(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 9e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Json::Str(s) => format!("\"{}\"", jesc(s)),
        Json::Arr(a) => format!("[{}]", a.iter().map(json_render).collect::<Vec<_>>().join(",")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, val)| format!("\"{}\":{}", jesc(k), json_render(val))).collect::<Vec<_>>().join(",")),
    }
}

/// Parse one `<tool_call>...<function=NAME>...` block body into
/// (name, arguments-JSON-string). Parameter values keep JSON typing
/// (numbers/bools/objects/arrays round-trip; anything else is a string).
fn parse_one_tool_block(inner: &str, names: &[String]) -> Option<(String, String)> {
    let fstart = inner.find("<function=")?;
    let after = &inner[fstart + "<function=".len()..];
    let name_end = after.find('>')?;
    let name = after[..name_end].trim();
    if !names.iter().any(|n| n == name) {
        return None;
    }
    let mut params: Vec<(String, String)> = Vec::new();
    let mut rest = &after[name_end + 1..];
    while let Some(ps) = rest.find("<parameter=") {
        let a2 = &rest[ps + "<parameter=".len()..];
        let kend = a2.find('>')?;
        let key = a2[..kend].trim();
        let vstart = kend + 1;
        let vend = a2[vstart..].find("</parameter>")?;
        let raw = a2[vstart..vstart + vend].trim();
        let rendered = match json_parse(raw) {
            Some(Json::Num(_)) | Some(Json::Bool(_)) | Some(Json::Arr(_)) | Some(Json::Obj(_)) => raw.to_string(),
            _ => format!("\"{}\"", jesc(raw)),
        };
        if !key.is_empty() {
            params.push((key.to_string(), rendered));
        }
        rest = &a2[vstart + vend + "</parameter>".len()..];
    }
    let args = format!("{{{}}}", params.iter().map(|(k, v)| format!("\"{}\":{}", jesc(k), v)).collect::<Vec<_>>().join(","));
    Some((name.to_string(), args))
}

/// Extract tool calls from generated answer text: `<tool_call>` blocks
/// (the format this checkpoint emits), with a whole-text JSON
/// `{name, arguments}` fallback. Only names from the request's tool
/// list are accepted. Returns (calls, text with tool blocks removed).
fn extract_tool_calls(text: &str, names: &[String]) -> (Vec<(String, String)>, String) {
    if names.is_empty() {
        return (Vec::new(), text.to_string());
    }
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;
    loop {
        match rest.find("<tool_call>") {
            Some(s) => {
                cleaned.push_str(&rest[..s]);
                let after = &rest[s + "<tool_call>".len()..];
                match after.find("</tool_call>") {
                    Some(e) => {
                        if let Some(call) = parse_one_tool_block(&after[..e], names) {
                            calls.push(call);
                        }
                        rest = &after[e + "</tool_call>".len()..];
                    }
                    None => {
                        cleaned.push_str(&rest[s..]);
                        break;
                    }
                }
            }
            None => {
                cleaned.push_str(rest);
                break;
            }
        }
    }
    if calls.is_empty() {
        let t = text.trim();
        if t.starts_with('{') {
            if let Some(v) = json_parse(t) {
                if let Some(name) = v.get("name").and_then(|x| x.as_str()) {
                    if names.iter().any(|n| n == name) {
                        let args = match v.get("arguments") {
                            Some(a @ Json::Obj(_)) => json_render(a),
                            Some(Json::Str(s)) => {
                                if json_parse(s).is_some() {
                                    s.clone()
                                } else {
                                    "{}".to_string()
                                }
                            }
                            _ => "{}".to_string(),
                        };
                        calls.push((name.to_string(), args));
                        return (calls, String::new());
                    }
                }
            }
        }
        return (calls, text.to_string());
    }
    (calls, cleaned.trim().to_string())
}

/// Tool names + prompt text describing them, from a request `tools`
/// array (OpenAI or Ollama shape). Empty when no tools were supplied.
fn tools_text_from(v: &Json) -> (Vec<String>, String) {
    let Some(arr) = v.get("tools").and_then(|x| x.as_arr()) else {
        return (Vec::new(), String::new());
    };
    let mut names: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|x| x.as_str()) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        names.push(name.to_string());
        let desc = f.get("description").and_then(|x| x.as_str()).unwrap_or("");
        let params = f.get("parameters");
        let required: Vec<String> = params
            .and_then(|p| p.get("required"))
            .and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let mut plist: Vec<String> = Vec::new();
        if let Some(Json::Obj(props)) = params.and_then(|p| p.get("properties")) {
            for (k, pv) in props {
                let ty = pv.get("type").and_then(|x| x.as_str()).unwrap_or("any");
                let mut p = format!("{k}: {ty}");
                if required.iter().any(|r| r == k) {
                    p.push_str(" (required)");
                }
                plist.push(p);
            }
        }
        if plist.is_empty() {
            lines.push(format!("- {name}(): {desc}"));
        } else {
            lines.push(format!("- {name}({}): {desc}", plist.join(", ")));
        }
    }
    if names.is_empty() {
        return (Vec::new(), String::new());
    }
    let text = format!(
        "Available tools:\n{}\nWhen you need a tool, reply with exactly one block and nothing after it: <tool_call><function=TOOL_NAME><parameter=PARAMETER_NAME>VALUE</parameter></function></tool_call> (one <parameter> element per argument; omit <parameter> elements entirely for tools with no arguments).",
        lines.join("\n")
    );
    (names, text)
}

/// Extract chat messages from an OpenAI/Ollama `messages` array. Text
/// content parts are concatenated; image parts (OpenAI `image_url` data
/// URLs, Ollama `images` base64 arrays) are decoded/preprocessed here and
/// their `<|image|>` spans inserted in content order (mirroring `run
/// --image`); the scheduler expands each span to its grid token count and
/// substitutes vision features at ingest.
fn extract_chat_messages(v: &Json) -> Result<(Vec<ChatMessage>, Vec<VisionImage>), String> {
    let arr = v.get("messages").and_then(|x| x.as_arr()).ok_or("missing array field \"messages\"")?;
    if arr.is_empty() {
        return Err("messages array is empty".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut images: Vec<VisionImage> = Vec::new();
    for (i, m) in arr.iter().enumerate() {
        let role_raw = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
        let role = if role_raw == "developer" { "system" } else { role_raw };
        let mut content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Arr(parts)) => {
                let mut text = String::new();
                for part in parts {
                    let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("text");
                    match ptype {
                        "text" | "input_text" => {
                            if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                                text.push_str(t);
                            }
                        }
                        "image_url" | "input_image" | "image" => {
                            let url = part
                                .get("image_url")
                                .and_then(|u| u.get("url"))
                                .and_then(|x| x.as_str())
                                .or_else(|| part.get("image_url").and_then(|x| x.as_str()))
                                .or_else(|| part.get("url").and_then(|x| x.as_str()))
                                .ok_or_else(|| format!("chat message {i}: image part missing url"))?;
                            let bytes = decode_image_payload(url).map_err(|e| format!("chat message {i}: {e}"))?;
                            images.push(payload_to_vision_image(&bytes).map_err(|e| format!("chat message {i}: {e}"))?);
                            text.push_str(IMAGE_SPAN);
                        }
                        _ => {}
                    }
                }
                text
            }
            _ => return Err(format!("chat message {i}: missing string/array content")),
        };
        if let Some(imgs) = m.get("images").and_then(|x| x.as_arr()) {
            if !imgs.is_empty() {
                let mut spans = String::new();
                for img in imgs {
                    let s = img.as_str().ok_or_else(|| format!("chat message {i}: images entries must be strings"))?;
                    let bytes = decode_image_payload(s).map_err(|e| format!("chat message {i}: {e}"))?;
                    images.push(payload_to_vision_image(&bytes).map_err(|e| format!("chat message {i}: {e}"))?);
                    spans.push_str(IMAGE_SPAN);
                }
                content = format!("{spans}{content}");
            }
        }
        if let Some(calls) = m.get("tool_calls").and_then(|x| x.as_arr()) {
            for call in calls {
                let f = call.get("function").unwrap_or(call);
                let Some(name) = f.get("name").and_then(|x| x.as_str()) else {
                    continue;
                };
                if name.is_empty() {
                    continue;
                }
                let mut block = format!("<tool_call>\n<function={name}>\n");
                let args_val = f.get("arguments").or_else(|| call.get("arguments"));
                let obj: Vec<(String, Json)> = match args_val {
                    Some(Json::Obj(o)) => o.clone(),
                    Some(Json::Str(s)) => match json_parse(s) {
                        Some(Json::Obj(o)) => o,
                        _ => Vec::new(),
                    },
                    _ => Vec::new(),
                };
                for (k, val) in &obj {
                    block.push_str(&format!("<parameter={k}>{}</parameter>\n", json_render(val)));
                }
                block.push_str("</function>\n</tool_call>");
                content.push_str(&block);
            }
        }
        out.push(ChatMessage::new(role, content));
    }
    Ok((out, images))
}

/// Length of the longest suffix of `buf` that is a proper prefix of any
/// stop string (those bytes must be held back until more text arrives,
/// so a stop sequence split across streamed pieces is never emitted).
fn stream_holdback_len(buf: &str, stops: &[String]) -> usize {
    let mut hold = 0usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let sb = stop.as_bytes();
        let bb = buf.as_bytes();
        let maxk = sb.len().saturating_sub(1).min(bb.len());
        for k in (1..=maxk).rev() {
            if stop.is_char_boundary(k) && bb.ends_with(&sb[..k]) && buf.is_char_boundary(bb.len() - k) {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

/// Drive one streaming response: forwards scheduler `Token` events as
/// formatted chunks (flushed per token, stop-string holdback applied),
/// then exactly one final chunk from the `Done` event. HTTP headers are
/// sent lazily on the first chunk so pre-generation errors (bad prompt,
/// vision encode failure) can still return a proper HTTP error status.
/// `headers_sent` is shared across calls for multi-choice streams.
/// Returns Err only when the error arrived before headers were sent.
fn drive_stream(
    stream: &mut std::net::TcpStream,
    rx: std::sync::mpsc::Receiver<Result<ServeEvent, String>>,
    prm: &GenParams,
    ctype: &str,
    headers_sent: &mut bool,
    tool_mode: bool,
    tool_names: &[String],
    on_piece: &mut dyn FnMut(&str, bool, bool) -> String,
    on_final: &mut dyn FnMut(&str, usize, usize, &[(String, String)]) -> String,
) -> Result<(), String> {
    use std::io::Write;
    fn send_headers(stream: &mut std::net::TcpStream, ctype: &str, sent: &mut bool) {
        if *sent {
            return;
        }
        *sent = true;
        let _ = stream.write_all(
            format!("HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n").as_bytes(),
        );
    }
    let mut buffer = String::new();
    let mut answer_buf = String::new();
    let mut buffer_reasoning = false;
    let mut buffer_started = false;
    let mut stopped = false;
    let mut first_piece = true;
    loop {
        match rx.recv() {
            Ok(Ok(ServeEvent::Token(piece, reasoning))) => {
                if stopped {
                    continue;
                }
                if tool_mode && !reasoning {
                    // Buffer the answer phase: if it turns out to be a
                    // tool call it must not leak into the content channel.
                    answer_buf.push_str(&piece);
                    for stop in &prm.stops {
                        if !stop.is_empty() {
                            if let Some(idx) = answer_buf.find(stop.as_str()) {
                                answer_buf.truncate(idx);
                                stopped = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                if buffer_started && reasoning != buffer_reasoning && !buffer.is_empty() {
                    // Tag boundary (</think> consumed in the scheduler):
                    // flush held bytes under their own tag first (stop
                    // truncation still applies within the buffer).
                    let mut emit_end = buffer.len();
                    let mut hit = false;
                    for stop in &prm.stops {
                        if !stop.is_empty() {
                            if let Some(idx) = buffer.find(stop.as_str()) {
                                if idx < emit_end {
                                    emit_end = idx;
                                }
                                hit = true;
                            }
                        }
                    }
                    if emit_end > 0 {
                        let out: String = buffer.drain(..emit_end).collect();
                        send_headers(stream, ctype, headers_sent);
                        let chunk = on_piece(&out, first_piece, buffer_reasoning);
                        first_piece = false;
                        let _ = stream.write_all(chunk.as_bytes());
                        let _ = stream.flush();
                    }
                    buffer.clear();
                    buffer_started = false;
                    if hit {
                        stopped = true;
                        continue;
                    }
                }
                if !buffer_started {
                    buffer_reasoning = reasoning;
                    buffer_started = true;
                }
                buffer.push_str(&piece);
                let mut emit_end = buffer.len();
                let mut hit = false;
                for stop in &prm.stops {
                    if !stop.is_empty() {
                        if let Some(idx) = buffer.find(stop.as_str()) {
                            if idx < emit_end {
                                emit_end = idx;
                            }
                            hit = true;
                        }
                    }
                }
                if hit {
                    stopped = true;
                } else {
                    emit_end -= stream_holdback_len(&buffer, &prm.stops);
                }
                if emit_end > 0 {
                    let out: String = buffer.drain(..emit_end).collect();
                    send_headers(stream, ctype, headers_sent);
                    let chunk = on_piece(&out, first_piece, buffer_reasoning);
                    first_piece = false;
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                }
                if buffer.is_empty() {
                    buffer_started = false;
                }
            }
            Ok(Ok(ServeEvent::Done { finish, completion_tokens, prompt_tokens, .. })) => {
                send_headers(stream, ctype, headers_sent);
                if !stopped && !buffer.is_empty() {
                    let out = std::mem::take(&mut buffer);
                    let chunk = on_piece(&out, first_piece, buffer_reasoning);
                    first_piece = false;
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                }
                let calls: Vec<(String, String)> = if tool_mode { extract_tool_calls(&answer_buf, tool_names).0 } else { Vec::new() };
                if tool_mode && calls.is_empty() && !answer_buf.is_empty() {
                    let out = std::mem::take(&mut answer_buf);
                    let chunk = on_piece(&out, first_piece, false);
                    first_piece = false;
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                }
                let chunk = on_final(&finish, completion_tokens, prompt_tokens, &calls);
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }
            Ok(Err(e)) => {
                if !*headers_sent {
                    return Err(e);
                }
                eprintln!("[brr] serve stream error: {e}");
                let chunk = on_final("stop", 0, 0, &[]);
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }
            Err(_) => {
                if *headers_sent {
                    let chunk = on_final("stop", 0, 0, &[]);
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                }
                return Ok(());
            }
        }
    }
}

fn serve_handle_conn(mut stream: std::net::TcpStream, tx: std::sync::mpsc::Sender<ServeReq>, api: std::sync::Arc<ServeApiInfo>) {
    use std::io::{Read, Write};
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(120)));
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            return;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = header_text.lines();
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len: usize = 0;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    if content_len > 8 * 1024 * 1024 {
        let _ = stream.write_all(b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }
    let mut body_bytes: Vec<u8> = buf[header_end..].to_vec();
    while body_bytes.len() < content_len {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body_bytes.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
    }
    body_bytes.truncate(content_len);
    let body = String::from_utf8_lossy(&body_bytes).to_string();

    let respond = |stream: &mut std::net::TcpStream, code: u16, text: &str| {
        let status = match code {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            500 => "Internal Server Error",
            _ => "OK",
        };
        let resp = format!(
            "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n{}",
            text.len(),
            text
        );
        let _ = stream.write_all(resp.as_bytes());
    };
    let respond_ct = |stream: &mut std::net::TcpStream, code: u16, ctype: &str, text: &str| {
        let status = match code {
            200 => "OK",
            204 => "No Content",
            400 => "Bad Request",
            404 => "Not Found",
            413 => "Payload Too Large",
            500 => "Internal Server Error",
            _ => "OK",
        };
        let resp = format!(
            "HTTP/1.1 {code} {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n{}",
            text.len(),
            text
        );
        let _ = stream.write_all(resp.as_bytes());
    };

    let p = path.split('?').next().unwrap_or("").to_string();
    if method == "OPTIONS" {
        let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }
    // Shared generation plumbing for every endpoint: submit one request
    // to the batched scheduler, then apply stop-string truncation
    // (earliest match wins) client-side. Returns (text, completion
    // tokens, prompt tokens, finish_reason).
    let submit = |prompt: String, chat_rendered: bool, prm: &GenParams, images: Vec<VisionImage>, streaming: bool, thinking: bool| -> Result<std::sync::mpsc::Receiver<Result<ServeEvent, String>>, String> {
        // Encode vision inputs on this connection thread: the tower
        // compute (~seconds for large images) must not stall the
        // scheduler thread that batched decode depends on.
        let mut image_feats: Vec<f32> = Vec::new();
        let mut image_token_counts: Vec<usize> = Vec::with_capacity(images.len());
        if !images.is_empty() {
            let enc = api.encoder.as_ref().ok_or("multimodal input requires serve started with --mmproj")?;
            for vi in &images {
                image_token_counts.push(vi.grid_h * vi.grid_w / 4);
                image_feats.extend_from_slice(&enc.encode(vi).map_err(|e| format!("vision encode: {e}"))?);
            }
        }
        let text = if chat_rendered || api.no_bos {
            prompt
        } else {
            format!("<|startoftext|>{prompt}")
        };
        let prompt_ids = api.tokenizer.encode(&text);
        drop(text);
        let (rtx, rrx) = std::sync::mpsc::channel();
        let req = ServeReq {
            prompt_ids,
            max_tokens: prm.max_tokens,
            temperature: prm.temperature,
            top_k: prm.top_k,
            top_p: prm.top_p,
            min_p: prm.min_p,
            repeat_penalty: prm.repeat_penalty,
            presence_penalty: prm.presence_penalty,
            frequency_penalty: prm.frequency_penalty,
            seed: prm.seed,
            image_feats,
            image_token_counts,
            streaming,
            thinking,
            reply: rtx,
        };
        tx.send(req).map_err(|_| "server shutting down".to_string())?;
        Ok(rrx)
    };
    let collect_gen = |rrx: std::sync::mpsc::Receiver<Result<ServeEvent, String>>, prm: &GenParams| -> Result<(String, String, usize, usize, String), String> {
        let (mut text, reasoning, ntok, prompt_ntok, mut finish) = match rrx.recv() {
            Ok(Ok(ServeEvent::Done { text, reasoning, completion_tokens, prompt_tokens, finish })) => (text, reasoning, completion_tokens, prompt_tokens, finish),
            Ok(Ok(ServeEvent::Token(..))) => return Err("unexpected token event on non-streaming request".to_string()),
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err("server shut down mid-request".to_string()),
        };
        let mut cut: Option<usize> = None;
        for stop in &prm.stops {
            if !stop.is_empty() {
                if let Some(idx) = text.find(stop.as_str()) {
                    cut = Some(cut.map_or(idx, |c: usize| c.min(idx)));
                }
            }
        }
        if let Some(idx) = cut {
            text.truncate(idx);
            finish = "stop".to_string();
        }
        Ok((text, reasoning, ntok, prompt_ntok, finish))
    };
    let run_gen = |prompt: String, chat_rendered: bool, prm: &GenParams, images: Vec<VisionImage>, thinking: bool| -> Result<(String, String, usize, usize, String), String> {
        let rrx = submit(prompt, chat_rendered, prm, images, false, thinking)?;
        collect_gen(rrx, prm)
    };
    let openai_err = |stream: &mut std::net::TcpStream, code: u16, msg: &str, typ: &str| {
        respond(stream, code, &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"param\":null,\"code\":null}}}}", jesc(msg), typ));
    };
    let plain_err = |stream: &mut std::net::TcpStream, code: u16, msg: &str| {
        respond(stream, code, &format!("{{\"error\":\"{}\"}}", jesc(msg)));
    };
    let details_json = format!("{{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":\"lfm3\",\"families\":[\"lfm3\"],\"parameter_size\":\"2B\",\"quantization_level\":\"{}\"}}", jesc(&api.quant));

    if method == "GET" && (p == "/health" || p == "/healthz") {
        respond(&mut stream, 200, "{\"status\":\"ok\"}");
        return;
    }
    if method == "GET" && p == "/" {
        respond_ct(&mut stream, 200, "text/plain; charset=utf-8", "brr is running\n");
        return;
    }
    // ---- OpenAI-compatible endpoints ----
    if method == "GET" && p == "/v1/models" {
        respond(&mut stream, 200, &format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"brr\"}}]}}", jesc(&api.model_id), api.modified_unix));
        return;
    }
    if method == "GET" && p.starts_with("/v1/models/") {
        let id = pct_decode(p.trim_start_matches("/v1/models/").trim_end_matches('/'));
        if id == api.model_id {
            respond(&mut stream, 200, &format!("{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"brr\"}}", jesc(&api.model_id), api.modified_unix));
        } else {
            openai_err(&mut stream, 404, &format!("model '{id}' not found"), "invalid_request_error");
        }
        return;
    }
    if method == "POST" && p == "/v1/chat/completions" {
        let v = match json_parse(&body) {
            Some(v) => v,
            None => {
                openai_err(&mut stream, 400, "invalid JSON body", "invalid_request_error");
                return;
            }
        };
        let (mut msgs, msg_images) = match extract_chat_messages(&v) {
            Ok(m) => m,
            Err(e) => {
                openai_err(&mut stream, 400, &e, "invalid_request_error");
                return;
            }
        };
        if !msg_images.is_empty() && !api.has_vision {
            openai_err(&mut stream, 400, "multimodal input requires the server to be started with --mmproj", "invalid_request_error");
            return;
        }
        let (tool_names, tools_text) = tools_text_from(&v);
        if !tools_text.is_empty() {
            if msgs.first().map(|m| m.role == "system").unwrap_or(false) {
                msgs[0].content.push_str("\n\n");
                msgs[0].content.push_str(&tools_text);
            } else {
                msgs.insert(0, ChatMessage::system(tools_text));
            }
        }
        let opts = ChatOptions { add_generation_prompt: true, enable_thinking: true, preserve_thinking: false };
        let rendered = match chat::render_chat(&msgs, &opts) {
            Ok(r) => r,
            Err(e) => {
                openai_err(&mut stream, 400, &e, "invalid_request_error");
                return;
            }
        };
        let prm = gen_params_from(&v, false);
        let stream_flag = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
        if stream_flag {
            match submit(rendered, true, &prm, msg_images, true, true) {
                Ok(rx) => {
                    let cid = format!("chatcmpl-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
                    let model = api.model_id.clone();
                    let mut headers_sent = false;
                    let mut fmt_piece = |out: &str, first: bool, reasoning: bool| -> String {
                        let delta = if reasoning {
                            if first { format!("{{\"role\":\"assistant\",\"reasoning_content\":\"{}\"}}", jesc(out)) } else { format!("{{\"reasoning_content\":\"{}\"}}", jesc(out)) }
                        } else if first {
                            format!("{{\"role\":\"assistant\",\"content\":\"{}\"}}", jesc(out))
                        } else {
                            format!("{{\"content\":\"{}\"}}", jesc(out))
                        };
                        format!("data: {{\"id\":\"{cid}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null}}]}}\n\n", unix_now(), jesc(&model))
                    };
                    let mut fmt_final = |finish: &str, _ntok: usize, _pntok: usize, calls: &[(String, String)]| -> String {
                        if !calls.is_empty() {
                            let tc: Vec<String> = calls.iter().enumerate().map(|(i, (name, args))| format!("{{\"index\":{i},\"id\":\"call_{}_{i}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}", unix_now(), jesc(name), jesc(args))).collect();
                            format!("data: {{\"id\":\"{cid}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n", unix_now(), jesc(&model), tc.join(","))
                        } else {
                            format!("data: {{\"id\":\"{cid}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}]}}\n\ndata: [DONE]\n\n", unix_now(), jesc(&model))
                        }
                    };
                    if let Err(e) = drive_stream(&mut stream, rx, &prm, "text/event-stream", &mut headers_sent, !tool_names.is_empty(), &tool_names, &mut fmt_piece, &mut fmt_final) {
                        openai_err(&mut stream, 500, &e, "server_error");
                    }
                }
                Err(e) => openai_err(&mut stream, 500, &e, "server_error"),
            }
            return;
        }
        match run_gen(rendered, true, &prm, msg_images, true) {
            Ok((text, reasoning, ntok, pntok, finish)) => {
                let now = unix_now();
                let cid = format!("chatcmpl-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
                let reasoning_field = if reasoning.is_empty() { String::new() } else { format!(",\"reasoning_content\":\"{}\"", jesc(&reasoning)) };
                let (calls, content_out) = extract_tool_calls(&text, &tool_names);
                let finish_out = if calls.is_empty() { finish.clone() } else { "tool_calls".to_string() };
                let tool_calls_field = if calls.is_empty() {
                    String::new()
                } else {
                    format!(",\"tool_calls\":[{}]", calls.iter().enumerate().map(|(i, (n, a))| format!("{{\"id\":\"call_{now}_{i}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}", jesc(n), jesc(a))).collect::<Vec<_>>().join(","))
                };
                respond(&mut stream, 200, &format!("{{\"id\":\"{cid}\",\"object\":\"chat.completion\",\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{reasoning_field}{tool_calls_field}}},\"finish_reason\":\"{finish_out}\"}}],\"usage\":{{\"prompt_tokens\":{pntok},\"completion_tokens\":{ntok},\"total_tokens\":{}}}}}", jesc(&api.model_id), jesc(&content_out), pntok + ntok));
            }
            Err(e) => openai_err(&mut stream, 500, &e, "server_error"),
        }
        return;
    }
    if method == "POST" && p == "/v1/completions" {
        let v = match json_parse(&body) {
            Some(v) => v,
            None => {
                openai_err(&mut stream, 400, "invalid JSON body", "invalid_request_error");
                return;
            }
        };
        let prompts: Vec<String> = match v.get("prompt") {
            Some(Json::Str(s)) => vec![s.clone()],
            Some(Json::Arr(a)) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
            _ => {
                openai_err(&mut stream, 400, "missing string field \"prompt\"", "invalid_request_error");
                return;
            }
        };
        if prompts.is_empty() || prompts.len() > 16 {
            openai_err(&mut stream, 400, "prompt array must contain 1..16 prompts", "invalid_request_error");
            return;
        }
        let n_choices = v.get("n").and_then(|x| x.as_f64()).map(|x| (x as usize).clamp(1, 4)).unwrap_or(1);
        let prm = gen_params_from(&v, false);
        let stream_flag = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
        let now = unix_now();
        let cid = format!("cmpl-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        if stream_flag {
            let mut headers_sent = false;
            let mut idx = 0usize;
            for prompt in &prompts {
                for _ in 0..n_choices {
                    match submit(prompt.clone(), false, &prm, Vec::new(), true, false) {
                        Ok(rx) => {
                            let model = api.model_id.clone();
                            let mut fmt_piece = |out: &str, _first: bool, _reasoning: bool| -> String {
                                format!("data: {{\"id\":\"{cid}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":{idx},\"finish_reason\":null}}]}}\n\n", unix_now(), jesc(&model), jesc(out))
                            };
                            let mut fmt_final = |finish: &str, _ntok: usize, _pntok: usize, _calls: &[(String, String)]| -> String {
                                format!("data: {{\"id\":\"{cid}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"\",\"index\":{idx},\"finish_reason\":\"{finish}\"}}]}}\n\n", unix_now(), jesc(&model))
                            };
                            if let Err(e) = drive_stream(&mut stream, rx, &prm, "text/event-stream", &mut headers_sent, false, &[], &mut fmt_piece, &mut fmt_final) {
                                if !headers_sent {
                                    openai_err(&mut stream, 500, &e, "server_error");
                                }
                                return;
                            }
                            idx += 1;
                        }
                        Err(e) => {
                            if !headers_sent {
                                openai_err(&mut stream, 500, &e, "server_error");
                            }
                            return;
                        }
                    }
                }
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = std::io::Write::flush(&mut stream);
            return;
        }
        // Submit every choice up front so the scheduler can batch them
        // (was one blocking round-trip per choice). Per-choice seeds are
        // derived from the request seed (choice 0 keeps it unchanged) so
        // sampled multi-choice requests don't return identical duplicates.
        let mut pending: Vec<(std::sync::mpsc::Receiver<Result<ServeEvent, String>>, GenParams)> = Vec::new();
        let mut choice_idx = 0usize;
        for prompt in &prompts {
            for _ in 0..n_choices {
                let prm_i = GenParams {
                    max_tokens: prm.max_tokens,
                    temperature: prm.temperature,
                    top_k: prm.top_k,
                    top_p: prm.top_p,
                    min_p: prm.min_p,
                    repeat_penalty: prm.repeat_penalty,
                    presence_penalty: prm.presence_penalty,
                    frequency_penalty: prm.frequency_penalty,
                    seed: prm.seed ^ (choice_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    stops: prm.stops.clone(),
                };
                choice_idx += 1;
                match submit(prompt.clone(), false, &prm_i, Vec::new(), false, false) {
                    Ok(rx) => pending.push((rx, prm_i)),
                    Err(e) => {
                        openai_err(&mut stream, 500, &e, "server_error");
                        return;
                    }
                }
            }
        }
        let mut choices: Vec<String> = Vec::new();
        let mut usage_p = 0usize;
        let mut usage_c = 0usize;
        for (rx, prm_i) in pending {
            match collect_gen(rx, &prm_i) {
                Ok((text, _reasoning, ntok, pntok, finish)) => {
                    usage_p += pntok;
                    usage_c += ntok;
                    let idx = choices.len();
                    choices.push(format!("{{\"text\":\"{}\",\"index\":{idx},\"finish_reason\":\"{finish}\"}}", jesc(&text)));
                }
                Err(e) => {
                    openai_err(&mut stream, 500, &e, "server_error");
                    return;
                }
            }
        }
        respond(&mut stream, 200, &format!("{{\"id\":\"{cid}\",\"object\":\"text_completion\",\"created\":{now},\"model\":\"{}\",\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{usage_p},\"completion_tokens\":{usage_c},\"total_tokens\":{}}}}}", jesc(&api.model_id), choices.join(","), usage_p + usage_c));
        return;
    }
    // ---- Ollama-compatible endpoints ----
    if method == "GET" && p == "/api/tags" {
        respond(&mut stream, 200, &format!("{{\"models\":[{{\"name\":\"{}\",\"model\":\"{}\",\"modified_at\":\"{}\",\"size\":{},\"digest\":\"\",\"details\":{}}}]}}", jesc(&api.model_id), jesc(&api.model_path), rfc3339(api.modified_unix), api.size_bytes, details_json));
        return;
    }
    if method == "GET" && p == "/api/version" {
        respond(&mut stream, 200, &format!("{{\"version\":\"{VERSION}\"}}"));
        return;
    }
    if method == "GET" && p == "/api/ps" {
        respond(&mut stream, 200, &format!("{{\"models\":[{{\"name\":\"{}\",\"model\":\"{}\",\"size\":{},\"digest\":\"\",\"details\":{},\"expires_at\":\"{}\"}}]}}", jesc(&api.model_id), jesc(&api.model_path), api.size_bytes, details_json, rfc3339(unix_now() + 3600)));
        return;
    }
    if method == "POST" && p == "/api/show" {
        let caps = if api.has_vision { "[\"completion\",\"tools\",\"thinking\",\"vision\"]" } else { "[\"completion\",\"tools\",\"thinking\"]" };
        respond(&mut stream, 200, &format!("{{\"license\":\"\",\"capabilities\":{caps},\"modelfile\":\"# brr (LFM3-VL-2B)\\n\",\"parameters\":\"\",\"template\":\"\",\"details\":{},\"model_info\":{{\"general.architecture\":\"lfm3-vl\",\"general.name\":\"{}\",\"lfm3-vl.context_length\":{}}}}}", details_json, jesc(&api.model_id), api.context_length));
        return;
    }
    if method == "POST" && p == "/api/chat" {
        let v = match json_parse(&body) {
            Some(v) => v,
            None => {
                plain_err(&mut stream, 400, "invalid JSON body");
                return;
            }
        };
        let (mut msgs, msg_images) = match extract_chat_messages(&v) {
            Ok(m) => m,
            Err(e) => {
                plain_err(&mut stream, 400, &e);
                return;
            }
        };
        if !msg_images.is_empty() && !api.has_vision {
            plain_err(&mut stream, 400, "multimodal input requires the server to be started with --mmproj");
            return;
        }
        let (tool_names, tools_text) = tools_text_from(&v);
        if !tools_text.is_empty() {
            if msgs.first().map(|m| m.role == "system").unwrap_or(false) {
                msgs[0].content.push_str("\n\n");
                msgs[0].content.push_str(&tools_text);
            } else {
                msgs.insert(0, ChatMessage::system(tools_text));
            }
        }
        let think = v.get("think").and_then(|x| x.as_bool()).unwrap_or(true);
        let opts = ChatOptions { add_generation_prompt: true, enable_thinking: think, preserve_thinking: false };
        let rendered = match chat::render_chat(&msgs, &opts) {
            Ok(r) => r,
            Err(e) => {
                plain_err(&mut stream, 400, &e);
                return;
            }
        };
        let prm = gen_params_from(&v, true);
        let stream_flag = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(true);
        let t0 = std::time::Instant::now();
        if stream_flag {
            match submit(rendered, true, &prm, msg_images, true, think) {
                Ok(rx) => {
                    let model = api.model_id.clone();
                    let mut headers_sent = false;
                    let mut fmt_piece = |out: &str, _first: bool, reasoning: bool| -> String {
                        if reasoning {
                            format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"thinking\":\"{}\"}},\"done\":false}}\n", jesc(&model), rfc3339(unix_now()), jesc(out))
                        } else {
                            format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":false}}\n", jesc(&model), rfc3339(unix_now()), jesc(out))
                        }
                    };
                    let mut fmt_final = |finish: &str, ntok: usize, pntok: usize, calls: &[(String, String)]| -> String {
                        let total_ns = t0.elapsed().as_nanos() as u64;
                        let tc_field = if calls.is_empty() {
                            String::new()
                        } else {
                            format!(",\"tool_calls\":[{}]", calls.iter().map(|(n, a)| format!("{{\"function\":{{\"name\":\"{}\",\"arguments\":{}}}}}", jesc(n), a)).collect::<Vec<_>>().join(","))
                        };
                        format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\"{tc_field}}},\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":0,\"eval_count\":{},\"eval_duration\":{}}}\n", jesc(&model), rfc3339(unix_now()), finish, total_ns, pntok, ntok, total_ns)
                    };
                    if let Err(e) = drive_stream(&mut stream, rx, &prm, "application/x-ndjson", &mut headers_sent, !tool_names.is_empty(), &tool_names, &mut fmt_piece, &mut fmt_final) {
                        plain_err(&mut stream, 500, &e);
                    }
                }
                Err(e) => plain_err(&mut stream, 500, &e),
            }
            return;
        }
        match run_gen(rendered, true, &prm, msg_images, think) {
            Ok((text, reasoning, ntok, pntok, finish)) => {
                let total_ns = t0.elapsed().as_nanos() as u64;
                let thinking_field = if reasoning.is_empty() { String::new() } else { format!(",\"thinking\":\"{}\"", jesc(&reasoning)) };
                let (calls, content_out) = extract_tool_calls(&text, &tool_names);
                let tool_calls_field = if calls.is_empty() {
                    String::new()
                } else {
                    format!(",\"tool_calls\":[{}]", calls.iter().map(|(n, a)| format!("{{\"function\":{{\"name\":\"{}\",\"arguments\":{}}}}}", jesc(n), a)).collect::<Vec<_>>().join(","))
                };
                let resp = format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{thinking_field}{tool_calls_field}}},\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":0,\"eval_count\":{},\"eval_duration\":{}}}", jesc(&api.model_id), rfc3339(unix_now()), jesc(&content_out), finish, total_ns, pntok, ntok, total_ns);
                respond(&mut stream, 200, &resp);
            }
            Err(e) => plain_err(&mut stream, 500, &e),
        }
        return;
    }
    if method == "POST" && p == "/api/generate" {
        let v = match json_parse(&body) {
            Some(v) => v,
            None => {
                plain_err(&mut stream, 400, "invalid JSON body");
                return;
            }
        };
        let prompt = match v.get("prompt").and_then(|x| x.as_str()) {
            Some(s) => s.to_string(),
            None => {
                plain_err(&mut stream, 400, "missing string field \"prompt\"");
                return;
            }
        };
        let prm = gen_params_from(&v, true);
        let stream_flag = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(true);
        let t0 = std::time::Instant::now();
        if stream_flag {
            match submit(prompt, false, &prm, Vec::new(), true, false) {
                Ok(rx) => {
                    let model = api.model_id.clone();
                    let mut headers_sent = false;
                    let mut fmt_piece = |out: &str, _first: bool, _reasoning: bool| -> String {
                        format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"response\":\"{}\",\"done\":false}}\n", jesc(&model), rfc3339(unix_now()), jesc(out))
                    };
                    let mut fmt_final = |finish: &str, ntok: usize, pntok: usize, _calls: &[(String, String)]| -> String {
                        let total_ns = t0.elapsed().as_nanos() as u64;
                        format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"response\":\"\",\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":0,\"eval_count\":{},\"eval_duration\":{}}}\n", jesc(&model), rfc3339(unix_now()), finish, total_ns, pntok, ntok, total_ns)
                    };
                    if let Err(e) = drive_stream(&mut stream, rx, &prm, "application/x-ndjson", &mut headers_sent, false, &[], &mut fmt_piece, &mut fmt_final) {
                        plain_err(&mut stream, 500, &e);
                    }
                }
                Err(e) => plain_err(&mut stream, 500, &e),
            }
            return;
        }
        match run_gen(prompt, false, &prm, Vec::new(), false) {
            Ok((text, _reasoning, ntok, pntok, finish)) => {
                let total_ns = t0.elapsed().as_nanos() as u64;
                let resp = format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"response\":\"{}\",\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":0,\"eval_count\":{},\"eval_duration\":{}}}", jesc(&api.model_id), rfc3339(unix_now()), jesc(&text), finish, total_ns, pntok, ntok, total_ns);
                respond(&mut stream, 200, &resp);
            }
            Err(e) => plain_err(&mut stream, 500, &e),
        }
        return;
    }
    // ---- Legacy brr endpoint (unchanged wire format) ----
    if method == "POST" && p == "/completion" {
        let prompt = match json_extract_string(&body, "prompt") {
            Some(p) => p,
            None => {
                respond(&mut stream, 400, "{\"error\":\"missing string field \\\"prompt\\\"\"}");
                return;
            }
        };
        let prm = GenParams {
            max_tokens: json_extract_f64(&body, "max_tokens").or_else(|| json_extract_f64(&body, "n_predict")).map(|v| v.max(0.0) as usize).unwrap_or(0),
            temperature: json_extract_f64(&body, "temperature").unwrap_or(0.0) as f32,
            top_k: json_extract_f64(&body, "top_k").map(|v| v.max(0.0) as usize).unwrap_or(0),
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: json_extract_f64(&body, "repeat_penalty").unwrap_or(1.0) as f32,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: json_extract_f64(&body, "seed").map(|v| v.max(0.0) as u64).unwrap_or(0),
            stops: Vec::new(),
        };
        match run_gen(prompt, false, &prm, Vec::new(), false) {
            Ok((text, _reasoning, ntok, _, finish)) => {
                respond(&mut stream, 200, &format!("{{\"content\":\"{}\",\"tokens_predicted\":{},\"finish_reason\":\"{}\"}}", jesc(&text), ntok, finish));
            }
            Err(e) => plain_err(&mut stream, 500, &e),
        }
        return;
    }
    if p.starts_with("/v1/") {
        openai_err(&mut stream, 404, "not found", "invalid_request_error");
    } else {
        respond(&mut stream, 404, "{\"error\":\"not found (use POST /completion, POST /v1/chat/completions, POST /api/chat, or GET /health)\"}");
    }
}

fn cmd_serve(c: &Common, tok_handle: std::thread::JoinHandle<Result<Tokenizer, String>>) {
    // This function loops forever serving; it returns only on fatal setup errors.
    fn run(c: &Common, tok_handle: std::thread::JoinHandle<Result<Tokenizer, String>>) -> Result<(), String> {
        let overlap = std::env::var_os("BRR_NO_OVERLAP").is_none();
        let lm_path = c.model.clone();
        let load_threads = c.threads;
        let weights_handle = if overlap {
            let p = lm_path.clone();
            Some(std::thread::spawn(move || Model::load_weights(&p, load_threads)))
        } else {
            None
        };
        let tok = std::sync::Arc::new(tok_handle.join().map_err(|_| "tokenizer thread panicked".to_string())??);
        let max_seq = c.ctx.unwrap_or(2048);
        let mut model = match weights_handle {
            Some(h) => h.join().map_err(|_| "model load thread panicked".to_string())??,
            None => Model::load_weights(&lm_path, c.threads)?,
        };
        model.init_cache(max_seq);
        // Optional vision encoder for multimodal API requests. Images are
        // encoded on connection-handler threads (shared via Arc; encode
        // takes &self) so tower compute never stalls the scheduler.
        let encoder: Option<std::sync::Arc<VisionEncoder>> = match &c.mmproj {
            Some(p) => {
                let mut enc = VisionEncoder::load(p).map_err(|e| format!("vision load {}: {e}", p.display()))?;
                enc.set_threads(c.threads.max(1));
                Some(std::sync::Arc::new(enc))
            }
            None => None,
        };
        // No eager fp32-panel build: serve matmuls run at t=B<=seqs
        // (decode) and t=prefill_chunk (default 256), far below the
        // resident-panel thresholds (Q6 t>=512, Q4 t>=2048), so eager
        // panels (~4 B/weight, measured 3.9 GB RSS, 0.6 s) were never
        // read. Mat::matmul still builds a panel lazily (identical
        // dequantized contents) on the first call at/above threshold,
        // e.g. with a very large BRR_PREFILL_CHUNK. Numerics unchanged.
        let mut stops = vec![model.config.eos_id];
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tok.token_to_id(t) {
                if !stops.contains(&id) {
                    stops.push(id);
                }
            }
        }
        stops.extend_from_slice(&c.stop_ids);
        let think_close_id: Option<u32> = tok.token_to_id(chat::THINK_CLOSE);
        // Reasoning-token budget: force-close the think block (inject
        // the close token) past this many reasoning tokens so runaway
        // reasoning still hands over to an answer. 0 = unlimited.
        let reasoning_cap: usize = std::env::var("BRR_REASONING_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let max_seqs = c.seqs.max(1);
        let stem = c.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "lfm3-vl-2b".to_string());
        let model_id = if stem.to_lowercase().starts_with("lfm3-vl-2b") { "LFM3-VL:2B".to_string() } else { stem.clone() };
        let (size_bytes, modified_unix) = std::fs::metadata(&c.model)
            .map(|m| {
                (
                    m.len(),
                    m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0),
                )
            })
            .unwrap_or((0, 0));
        let quant = if stem.contains("Q4_K_M") {
            "Q4_K_M".to_string()
        } else if stem.contains("Q4_K") {
            "Q4_K".to_string()
        } else {
            "unknown".to_string()
        };
        let api = std::sync::Arc::new(ServeApiInfo {
            model_id,
            model_path: c.model.to_string_lossy().into_owned(),
            size_bytes,
            modified_unix,
            quant,
            has_vision: encoder.is_some(),
            context_length: max_seq as i64,
            encoder: encoder.clone(),
            tokenizer: std::sync::Arc::clone(&tok),
            no_bos: c.no_bos,
        });
        let listener = std::net::TcpListener::bind((c.host.as_str(), c.port as u16))
            .map_err(|e| format!("bind {}:{}: {e}", c.host, c.port))?;
        eprintln!("[brr] serve: listening on {}:{} (max_seqs={}, ctx={})", c.host, c.port, max_seqs, max_seq);
        let (req_tx, req_rx) = std::sync::mpsc::channel::<ServeReq>();
        {
            let tx = req_tx.clone();
            let api = std::sync::Arc::clone(&api);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    match stream {
                        Ok(s) => {
                            let tx2 = tx.clone();
                            let api2 = std::sync::Arc::clone(&api);
                            std::thread::spawn(move || serve_handle_conn(s, tx2, api2));
                        }
                        Err(_) => break,
                    }
                }
            });
        }
        drop(req_tx);
        let vocab = model.config.vocab;
        let mut states: Vec<SeqState> = Vec::new();
        let mut metas: Vec<ActiveMeta> = Vec::new();

        // Chunked-prefill prototype: admissions are tokenized/embedded once
        // into a FIFO pending queue, then prefilled one chunk per scheduler
        // iteration interleaved with one batched decode step. The in-flight
        // partial prefill lives in the model's single-seq caches
        // (model.kv/conv_states with model.pos == head.offset);
        // forward_batch_step only touches per-seq SeqState clones and never
        // model.kv/pos/conv_states, so decode steps between chunks cannot
        // disturb it. The state is cloned into a SeqState only when the
        // final chunk completes (matching the previous whole-prefill admit).
        // BRR_PREFILL_CHUNK overrides the chunk size. Without it the
        // chunk adapts (see the admission block): 256 tokens normally
        // (t=256 reaches the fast 8x8 Q4 GEMM path; measured mixed-16
        // wall 52.6s at chunk=128 vs 35.7s at 256), split exactly at
        // the boundary of a prefix shared with a queued admission so
        // one snapshot there serves all followers.
        let prefill_chunk_env: Option<usize> = std::env::var("BRR_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).map(|v: usize| v.max(1));
        let prefill_log = std::env::var_os("BRR_PREFILL_LOG").is_some();
        let serve_t0 = std::time::Instant::now();
        let embd = model.config.n_embd;
        let prefix_cache_on = std::env::var("BRR_PREFIX_CACHE").map(|v| v != "0").unwrap_or(true);
        // Retain finished sequences' KV as prefix snapshots for
        // multi-turn reuse (next turn prefills only its new suffix).
        let retain_kv = !brr::kernels::env_on("BRR_NO_RETAIN_KV");
        let prefix_log = std::env::var_os("BRR_PREFIX_LOG").is_some();
        // LRU-ordered (oldest first) prefix snapshots: (token prefix,
        // cache state at its end). Lookup is non-destructive — entries
        // for other branches stay cached — and hits move to the back.
        // Budgeted by entry count and approximate bytes (a snapshot at
        // pos P costs ~24KB*P of full-attn KV + sliding rings).
        let mut prefix_snaps: Vec<(Vec<u32>, PrefixSnap)> = Vec::new();
        let prefix_max_entries: usize = std::env::var("BRR_PREFIX_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        let prefix_budget_bytes: usize = std::env::var("BRR_PREFIX_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(384usize) * 1024 * 1024;
        let mut pending: std::collections::VecDeque<PendingPrefill> = std::collections::VecDeque::new();
        let mut batch_logits: Vec<f32> = Vec::new();
        eprintln!("[brr] serve: chunked prefill enabled{} (prefix_cache={})", prefill_chunk_env.map(|n| format!(" (chunk_tokens={n})")).unwrap_or_default(), prefix_cache_on);

        // Ingest one request into the pending queue (no forward yet).
        // Prompt tokenization happened on the connection thread; text-only
        // embeddings are deferred to each prefill chunk below so ingest is
        // O(1) and long prompts do not allocate or block on a full embedding
        // matrix. Image admissions still build their feature-blended matrix
        // here (vision features are not recoverable from token ids alone).
        macro_rules! ingest {
            ($req:expr) => {{
                let mut req = $req;
                let raw_ids = req.prompt_ids;
                // Build (prompt_ids, embeddings). Multimodal: expand each
                // single <|image|> placeholder into its grid token count
                // and substitute vision features (mirrors prepare_prompt +
                // build_prompt + build_embeddings for `run`). No prefix
                // lookup here: it runs when this admission reaches the
                // head of the pending queue, where it can also use
                // snapshots taken during earlier admissions' prefills
                // (concurrent clients sharing a system prompt all pass
                // through ingest before any prefill).
                let image_feats = std::mem::take(&mut req.image_feats);
                let image_token_counts = std::mem::take(&mut req.image_token_counts);
                let has_image_feats = !image_feats.is_empty();
                let built: Result<(Vec<u32>, Option<Vec<f32>>), String> = (|| {
                    if !has_image_feats {
                        if raw_ids.is_empty() || raw_ids.len() >= max_seq {
                            return Err(format!("prompt too long or empty ({} tokens, ctx {})", raw_ids.len(), max_seq));
                        }
                        return Ok((raw_ids, None));
                    }
                    // Features were encoded on the connection thread.
                    let feats = image_feats;
                    let per_image = image_token_counts;
                    let img_tok = tok.token_to_id("<|image|>").ok_or("tokenizer has no <|image|> token")?;
                    let total_img: usize = per_image.iter().sum();
                    let mut ids = Vec::with_capacity(raw_ids.len() + total_img);
                    let mut img_idx = 0usize;
                    for id in raw_ids {
                        if id == img_tok {
                            if img_idx >= per_image.len() {
                                return Err("more image placeholders than images".to_string());
                            }
                            for _ in 0..per_image[img_idx] {
                                ids.push(img_tok);
                            }
                            img_idx += 1;
                        } else {
                            ids.push(id);
                        }
                    }
                    if img_idx != per_image.len() {
                        return Err(format!("found {img_idx} image placeholders for {} images", per_image.len()));
                    }
                    if ids.is_empty() || ids.len() >= max_seq {
                        return Err(format!("prompt too long or empty ({} tokens, ctx {})", ids.len(), max_seq));
                    }
                    let pinfo = PromptInfo { prompt_ids: ids.clone(), image_features: feats, num_image_tokens: total_img, image_sizes: Vec::new() };
                    let emb = build_embeddings(&model, &pinfo, &tok);
                    Ok((ids, Some(emb)))
                })();
                match built {
                    Ok((prompt_ids, emb)) => {
                        // max_tokens == 0 means unbounded (until EOS);
                        // either way clamp to the remaining context so
                        // generation can never write past the KV cap.
                        let eff_max = if req.max_tokens == 0 {
                            max_seq - prompt_ids.len()
                        } else {
                            req.max_tokens.min(max_seq - prompt_ids.len())
                        };
                        pending.push_back(PendingPrefill {
                            prompt_ids,
                            emb,
                            offset: 0,
                            restored: false,
                            has_images: has_image_feats,
                            max_tokens: eff_max,
                            temperature: req.temperature,
                            top_k: req.top_k,
                            top_p: req.top_p,
                            min_p: req.min_p,
                            repeat_penalty: req.repeat_penalty,
                            presence_penalty: req.presence_penalty,
                            frequency_penalty: req.frequency_penalty,
                            seed: req.seed,
                            streaming: req.streaming,
                            thinking: req.thinking,
                            reply: req.reply,
                        });
                    }
                    Err(e) => {
                        let _ = req.reply.send(Err(e));
                    }
                }
            }};
        }

        loop {
            // Fill reserved slots (actives + pendings) from the channel
            // without blocking; excess requests queue in the channel.
            while metas.len() + pending.len() < max_seqs {
                match req_rx.try_recv() {
                    Ok(req) => ingest!(req),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                }
            }
            if metas.is_empty() && pending.is_empty() {
                match req_rx.recv() {
                    Ok(req) => {
                        ingest!(req);
                        continue;
                    }
                    Err(_) => break,
                }
            }
            // One prefill chunk for the head pending admission. Chunks are
            // slices of the precomputed embedding matrix; forward appends
            // them at model.pos (== offset) and advances pos by the chunk.
            if !pending.is_empty() {
                // Lazy prefix-cache lookup at admission start (not at
                // ingest): longest snapshot whose token prefix matches
                // this prompt; an exact-length snapshot is usable only
                // when it stored final-token logits. Hits are touched
                // (LRU back); other branches' entries are left alone.
                // This lets concurrent clients that were all ingested
                // before any prefill still share a system prompt: only
                // the first pays for the shared prefix.
                let mut exact_logits: Option<Vec<f32>> = None;
                if !pending[0].restored {
                    pending[0].restored = true;
                    let plen = pending[0].prompt_ids.len();
                    let mut best: Option<usize> = None;
                    if prefix_cache_on && !pending[0].has_images {
                        for (idx, (pre, snap)) in prefix_snaps.iter().enumerate() {
                            if snap.pos > plen || snap.pos == 0 || pending[0].prompt_ids[..snap.pos] != pre[..] {
                                continue;
                            }
                            if snap.pos == plen && snap.logits.is_none() {
                                continue;
                            }
                            let better = match best {
                                Some(b) => snap.pos > prefix_snaps[b].1.pos,
                                None => true,
                            };
                            if better {
                                best = Some(idx);
                            }
                        }
                    }
                    match best {
                        Some(idx) => {
                            let (pre, snap) = prefix_snaps.remove(idx);
                            let pos = snap.pos;
                            if pos == plen {
                                exact_logits = snap.logits.clone();
                            }
                            snap.restore(&mut model);
                            prefix_snaps.push((pre, snap));
                            pending[0].offset = pos;
                            if prefix_log {
                                eprintln!("[prefix] {}hit {} tok for prompt {} tok", if exact_logits.is_some() { "exact " } else { "" }, pos, plen);
                            }
                        }
                        None => model.reset(),
                    }
                }
                assert_eq!(model.pos, pending[0].offset, "chunked prefill: model.pos drifted from pending offset");
                let start = pending[0].offset;
                let plen = pending[0].prompt_ids.len();
                let was_exact = exact_logits.is_some();
                // Longest prefix shared with any other queued admission.
                let mut shared = 0usize;
                if !was_exact && pending.len() > 1 {
                    for other in pending.iter().skip(1) {
                        shared = shared.max(common_prefix_len(&pending[0].prompt_ids, &other.prompt_ids));
                    }
                }
                let mut shared_boundary = false;
                let (end, mut logits) = if let Some(l) = exact_logits {
                    // Exact repeat: state restored, first token sampled
                    // from the snapshot's stored logits below.
                    (plen, l)
                } else {
                    let chunk_tokens = match prefill_chunk_env {
                        Some(n) => n,
                        None => {
                            // While this admission is still inside a
                            // prefix shared with a queued admission, split
                            // exactly at the shared boundary (in chunks
                            // of at most 256 tokens, extending the last
                            // chunk to 320 when that finishes the shared
                            // segment in one chunk instead of leaving a
                            // tiny final chunk) so one snapshot at the
                            // boundary serves all followers instead of
                            // each re-prefilling the shared prefix.
                            // Previously shared prefixes >=64 tokens used
                            // 64-token chunks throughout, which crawled
                            // through a long shared system prompt at
                            // t=64 GEMM efficiency and captured (then
                            // mostly evicted) a snapshot every 64 tokens;
                            // the exact split reaches the t>=256 fast
                            // paths and captures only at 256-token chunk
                            // ends plus the boundary itself. Elsewhere
                            // 256-token chunks reach the fast GEMM paths.
                            if shared >= 16 && start < shared {
                                let rem = shared - start;
                                if rem <= 320 { rem } else { 256 }
                            } else {
                                256
                            }
                        }
                    };
                    let end = (start + chunk_tokens).min(plen);
                    shared_boundary = shared >= 16 && start < shared && end == shared && end < plen;
                    let mut logits = Vec::new();
                    let chunk_emb: Vec<f32>;
                    let input: &[f32] = if let Some(emb) = pending[0].emb.as_deref() {
                        &emb[start * embd..end * embd]
                    } else {
                        chunk_emb = model.embed_ids(&pending[0].prompt_ids[start..end]);
                        &chunk_emb
                    };
                    if end == plen {
                        model.forward_embeddings_into(input, end - start, &mut logits);
                    } else {
                        model.forward_embeddings_hidden(input, end - start);
                    }
                    (end, logits)
                };
                pending[0].offset = end;
                if prefix_cache_on && !pending[0].has_images && !was_exact && ((end >= 64 && end % 64 == 0) || end == plen || shared_boundary) {
                    let prefix: Vec<u32> = pending[0].prompt_ids[..end].to_vec();
                    // Dedup before copying: an identical (pos, prefix)
                    // snapshot (with logits when this capture would carry
                    // them) already exists — refresh its LRU position
                    // instead of paying a full KV copy.
                    if let Some(idx) = prefix_snaps.iter().position(|(pre, s)| s.pos == end && *pre == prefix && (end < plen || s.logits.is_some())) {
                        let entry = prefix_snaps.remove(idx);
                        prefix_snaps.push(entry);
                    } else if prefix_budget_bytes == 0 || PrefixSnap::estimate_bytes(&model, end, end == plen) <= prefix_budget_bytes {
                        // Budget pre-check: a snapshot that alone exceeds
                        // the budget would be evicted right after capture;
                        // skip the copy entirely.
                        let mut snap = PrefixSnap::capture(&model);
                        if end == plen {
                            snap.logits = Some(logits.clone());
                        }
                        if let Some(idx) = prefix_snaps.iter().position(|(pre, s)| s.pos == end && *pre == prefix) {
                            prefix_snaps.remove(idx);
                        }
                        prefix_snaps.push((prefix, snap));
                        while prefix_snaps.len() > prefix_max_entries.max(1)
                            || (prefix_budget_bytes > 0 && prefix_snaps.iter().map(|(_, s)| s.approx_bytes()).sum::<usize>() > prefix_budget_bytes)
                        {
                            prefix_snaps.remove(0);
                        }
                        if prefix_log {
                            eprintln!("[prefix] snapshot at {} tok ({} cached)", end, prefix_snaps.len());
                        }
                    }
                }
                if prefill_log {
                    eprintln!("[chunked] t={:.2}s prefill {}/{} tok done (actives={}, pending={})", serve_t0.elapsed().as_secs_f64(), end, pending[0].prompt_ids.len(), metas.len(), pending.len());
                }
                if end == pending[0].prompt_ids.len() {
                    let p = pending.pop_front().unwrap();
                    let cfg = SamplerConfig {
                        temperature: p.temperature,
                        top_k: p.top_k,
                        top_p: p.top_p,
                        min_p: p.min_p,
                        repetition_penalty: p.repeat_penalty,
                        presence_penalty: p.presence_penalty,
                        frequency_penalty: p.frequency_penalty,
                        seed: p.seed,
                        greedy: c.greedy || !(p.temperature > 0.0),
                    };
                    let mut sampler = Sampler::new(cfg);
                    let mut history = p.prompt_ids.clone();
                    let first = sampler.sample(&mut logits, &history);
                    history.push(first);
                    if stops.contains(&first) {
                        let _ = p.reply.send(Ok(ServeEvent::Done { text: String::new(), reasoning: String::new(), completion_tokens: 0, prompt_tokens: p.prompt_ids.len(), finish: "stop".to_string() }));
                    } else if p.max_tokens <= 1 {
                        let txt = tok.decode(&[first], true);
                        let is_close = think_close_id == Some(first);
                        if p.streaming && !txt.is_empty() && !is_close {
                            let _ = p.reply.send(Ok(ServeEvent::Token(txt.clone(), p.thinking)));
                        }
                        let (ans, reasoning) = if is_close {
                            (String::new(), String::new())
                        } else if p.thinking {
                            (String::new(), txt)
                        } else {
                            (txt, String::new())
                        };
                        let _ = p.reply.send(Ok(ServeEvent::Done { text: ans, reasoning, completion_tokens: 1, prompt_tokens: p.prompt_ids.len(), finish: "length".to_string() }));
                    } else if states.len() < max_seqs {
                        states.push(SeqState::clone_from_model(&model));
                        let reply_tx = p.reply.clone();
                        let streaming = p.streaming;
                        let is_close = think_close_id == Some(first);
                        let in_think = p.thinking && !is_close;
                        let reasoning_ids: Vec<u32> = if in_think { vec![first] } else { Vec::new() };
                        let mut dec_reasoning = StreamDecoder::new();
                        let mut dec_answer = StreamDecoder::new();
                        let first_stable = if in_think {
                            dec_reasoning.push(&tok, &reasoning_ids)
                        } else if is_close {
                            String::new()
                        } else {
                            dec_answer.push(&tok, &[first])
                        };
                        let (sent_reasoning, sent_answer) = if in_think {
                            (first_stable.clone(), String::new())
                        } else if is_close {
                            (String::new(), String::new())
                        } else {
                            (String::new(), first_stable.clone())
                        };
                        let answer_start = if p.thinking {
                            if is_close { Some(1) } else { None }
                        } else if is_close {
                            Some(1)
                        } else {
                            Some(0)
                        };
                        metas.push(ActiveMeta {
                            pending: first,
                            out_ids: vec![first],
                            history,
                            sampler,
                            max_tokens: p.max_tokens,
                            prompt_ntok: p.prompt_ids.len(),
                            streaming,
                            thinking: p.thinking,
                            in_think,
                            answer_started: false,
                            reasoning_ids,
                            has_images: p.has_images,
                            sent_reasoning,
                            sent_answer,
                            dec_reasoning,
                            dec_answer,
                            answer_start,
                            reply: p.reply,
                        });
                        if streaming && !first_stable.is_empty() && !is_close {
                            let _ = reply_tx.send(Ok(ServeEvent::Token(first_stable, in_think)));
                        }
                        if prefill_log {
                            eprintln!("[chunked] t={:.2}s admission complete ({} tok prefilled, actives={})", serve_t0.elapsed().as_secs_f64(), p.prompt_ids.len(), metas.len());
                        }
                    } else {
                        // Should not happen (admission gated by reserved
                        // slots), but finish with the first token.
                        let txt = tok.decode(&[first], true);
                        let is_close = think_close_id == Some(first);
                        if p.streaming && !txt.is_empty() && !is_close {
                            let _ = p.reply.send(Ok(ServeEvent::Token(txt.clone(), p.thinking)));
                        }
                        let (ans, reasoning) = if is_close {
                            (String::new(), String::new())
                        } else if p.thinking {
                            (String::new(), txt)
                        } else {
                            (txt, String::new())
                        };
                        let _ = p.reply.send(Ok(ServeEvent::Done { text: ans, reasoning, completion_tokens: 1, prompt_tokens: p.prompt_ids.len(), finish: "length".to_string() }));
                    }
                }
            }
            if metas.is_empty() {
                // Nothing to decode: take the next prefill chunk now.
                continue;
            }
            let tokens_b: Vec<u32> = metas.iter().map(|m| m.pending).collect();
            model.forward_batch_step_into(&mut states, &tokens_b, &mut batch_logits);
            let mut finished: Vec<usize> = Vec::new();
            for b in 0..metas.len() {
                let row = &mut batch_logits[b * vocab..(b + 1) * vocab];
                let hist = std::mem::take(&mut metas[b].history);
                if metas[b].thinking && !metas[b].in_think && !metas[b].answer_started {
                    // The model sometimes emits EOS immediately after
                    // </think>, ending the reply with an empty answer.
                    // Mask stop tokens until the first answer token exists
                    // so a thinking reply always yields an answer.
                    for &sid in &stops {
                        if (sid as usize) < row.len() {
                            row[sid as usize] = f32::NEG_INFINITY;
                        }
                    }
                }
                let mut next = metas[b].sampler.sample(row, &hist);
                if metas[b].thinking && metas[b].in_think && reasoning_cap > 0 && metas[b].reasoning_ids.len() >= reasoning_cap {
                    if let Some(close_id) = think_close_id {
                        next = close_id;
                    }
                }
                metas[b].history = hist;
                metas[b].history.push(next);
                if stops.contains(&next) {
                    finished.push(b);
                } else {
                    metas[b].out_ids.push(next);
                    metas[b].pending = next;
                    {
                        let is_close = think_close_id == Some(next);
                        let reasoning_piece = metas[b].in_think && !is_close;
                        if reasoning_piece {
                            metas[b].reasoning_ids.push(next);
                        }
                        if is_close {
                            metas[b].in_think = false;
                            // Record the first close boundary once, matching
                            // the old linear `position(|id| close)` scan.
                            if metas[b].answer_start.is_none() || metas[b].answer_start == Some(0) {
                                metas[b].answer_start = Some(metas[b].out_ids.len());
                            }
                        }
                        if !metas[b].in_think && !is_close && !metas[b].answer_started {
                            // Only a visible (non-whitespace) answer token
                            // lifts the stop mask: models often emit a
                            // newline right after </think> and then EOS,
                            // which previously satisfied the guard and
                            // still ended with a blank answer.
                            let piece = tok.decode(&[next], true);
                            if piece.chars().any(|c| !c.is_whitespace()) {
                                metas[b].answer_started = true;
                            }
                        }
                        if metas[b].streaming && !is_close {
                            // Emit the new stable suffix of the *current
                            // phase's* decoded stream (reasoning ids while
                            // in think, answer ids after), decoding only the
                            // new/unstable tail via StreamDecoder.
                            if reasoning_piece {
                                let mb = &mut metas[b];
                                let piece = mb.dec_reasoning.push(&tok, &mb.reasoning_ids);
                                if !piece.is_empty() {
                                    mb.sent_reasoning.push_str(&piece);
                                    let _ = mb.reply.send(Ok(ServeEvent::Token(piece, true)));
                                }
                            } else {
                                let mb = &mut metas[b];
                                let start = mb.answer_start.unwrap_or(0);
                                let piece = mb.dec_answer.push(&tok, &mb.out_ids[start..]);
                                if !piece.is_empty() {
                                    mb.sent_answer.push_str(&piece);
                                    let _ = mb.reply.send(Ok(ServeEvent::Token(piece, false)));
                                }
                            }
                        }
                    }
                    if metas[b].out_ids.len() >= metas[b].max_tokens {
                        finished.push(b);
                    }
                }
            }
            // Remove finished sequences (descending index keeps indices valid).
            finished.sort_unstable_by(|a, b| b.cmp(a));
            for b in finished {
                let meta = metas.swap_remove(b);
                let st = states.swap_remove(b);
                // Multi-turn retention: keep the finished sequence's KV
                // as a prefix snapshot keyed by the tokens actually in
                // KV (history[..st.pos]; the last sampled token was
                // never forwarded), so the next turn — same history plus
                // a new user message — prefills only its new suffix.
                // Text-only and budget-gated like chunk captures.
                if retain_kv && prefix_cache_on && !meta.has_images {
                    let est = PrefixSnap::estimate_bytes(&model, st.pos, false);
                    if prefix_budget_bytes == 0 || est <= prefix_budget_bytes {
                        let snap = PrefixSnap::capture_from_seq(&st, &model);
                        let key: Vec<u32> = meta.history[..st.pos].to_vec();
                        if let Some(idx) = prefix_snaps.iter().position(|(pre, s)| s.pos == snap.pos && *pre == key) {
                            prefix_snaps.remove(idx);
                        }
                        prefix_snaps.push((key, snap));
                        while prefix_snaps.len() > prefix_max_entries.max(1)
                            || (prefix_budget_bytes > 0 && prefix_snaps.iter().map(|(_, s)| s.approx_bytes()).sum::<usize>() > prefix_budget_bytes)
                        {
                            prefix_snaps.remove(0);
                        }
                        if prefix_log {
                            eprintln!("[prefix] retained finished seq ({} tok, {} cached)", st.pos, prefix_snaps.len());
                        }
                    }
                }
                let text = tok.decode(&meta.out_ids, true);
                let answer_ids: &[u32] = match meta.answer_start {
                    Some(o) if o <= meta.out_ids.len() => &meta.out_ids[o..],
                    _ => &[],
                };
                if meta.streaming {
                    // Final flush of any unsent tail in the phase the
                    // sequence ended in (held back only by a split-char
                    // U+FFFD or an empty suffix).
                    let (phase_text, sent) = if meta.in_think {
                        (tok.decode(&meta.reasoning_ids, true), &meta.sent_reasoning)
                    } else if meta.thinking {
                        (tok.decode(answer_ids, true), &meta.sent_answer)
                    } else {
                        (text.clone(), &meta.sent_answer)
                    };
                    if let Some(piece) = phase_text.strip_prefix(sent.as_str()) {
                        if !piece.is_empty() {
                            let _ = meta.reply.send(Ok(ServeEvent::Token(piece.to_string(), meta.in_think)));
                        }
                    }
                }
                let finish = if meta.out_ids.len() >= meta.max_tokens { "length" } else { "stop" };
                let (ans_text, reasoning) = if meta.thinking {
                    let rtext = if meta.reasoning_ids.is_empty() { String::new() } else { tok.decode(&meta.reasoning_ids, true) };
                    (tok.decode(answer_ids, true), rtext)
                } else {
                    (text, String::new())
                };
                let _ = meta.reply.send(Ok(ServeEvent::Done { text: ans_text, reasoning, completion_tokens: meta.out_ids.len(), prompt_tokens: meta.prompt_ntok, finish: finish.to_string() }));
            }
        }
        Ok(())
    }
    if let Err(e) = run(c, tok_handle) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        usage();
        return;
    }
    if args[0] == "--version" || args[0] == "-V" {
        println!("brr {VERSION}");
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let c = match parse_common(rest) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if c.model.as_os_str().is_empty() {
        eprintln!("error: --model <path> is required");
        std::process::exit(2);
    }
    let run = || -> Result<(), String> {
        // Parse the tokenizer on a background thread so it overlaps the
        // vision-encoder load (here) and target/draft weight loads (in
        // cmd_run/cmd_bench). Tokenizer parse is 0.2-0.5 s of startup.
        let tok_path = c.model.clone();
        let tok_handle = std::thread::spawn(move || Tokenizer::from_gguf(&tok_path));
        if cmd == "info" {
            let tok = tok_handle.join().map_err(|_| "tokenizer thread panicked".to_string())??;
            return cmd_info(&c, &tok, &c.model, c.mmproj.as_deref());
        }
        // Start image loading/preprocessing concurrently with the vision
        // encoder weight load (and tokenizer parse) so it is hidden behind
        // startup rather than added before the vision forward.
        let pre_images = if cmd == "run" && !c.images.is_empty() {
            let paths = c.images.clone();
            Some(std::thread::spawn(move || preprocess_image_paths(&paths)))
        } else {
            None
        };
        // serve loads its own encoder in cmd_serve (for API-carried
        // images); the CLI --image flag has no effect there, so don't
        // load a second (unused) encoder copy for it.
        if cmd == "serve" && !c.images.is_empty() {
            eprintln!("[brr] warning: --image is ignored by serve (send images via the chat APIs)");
        }
        let mut encoder = match &c.mmproj {
            Some(p) if !c.images.is_empty() && cmd != "serve" => Some(VisionEncoder::load(p)?),
            _ => None,
        };
        if let Some(enc) = encoder.as_mut() {
            enc.set_threads(c.threads.max(1));
        }
        match cmd {
            "run" => {
                if !c.quiet && !c.json {
                    eprintln!("[brr] {} — LFM3-VL-2B, {} threads", VERSION, c.threads);
                }
                cmd_run(&c, tok_handle, encoder.as_ref(), pre_images)
            }
            "bench" => cmd_bench(&c, tok_handle, encoder.as_ref()),
            "bench-batch" => cmd_bench_batch(&c, tok_handle, encoder.as_ref()),
            "serve" => { cmd_serve(&c, tok_handle); Ok(()) }
            other => Err(format!("unknown command '{other}' (try --help)")),
        }
    };
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
