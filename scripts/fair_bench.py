#!/usr/bin/env python3
"""Interleaved Ollama vs brr benchmark (run on Laptop Che).

Measures the same machine in the same window:
  * Ollama `/api/chat` with think=false, greedy, unique nonce prompt so the
    prompt cache cannot hide prefill cost.
  * `brr bench` with greedy sampling and --ignore-eos.
The Ollama assistant turn is pre-filled with the empty thinking block, so the
only text difference from brr is the missing optional system prompt; both do
the same model FLOPs per token.

Usage (from the built repo on Laptop Che):
    python3 scripts/fair_bench.py --model ~/brr-models/LFM3-VL-2B-Q4_K_M.gguf
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid

API = "http://127.0.0.1:11434/api/chat"
PARA = (
    "The quick brown fox jumps over the lazy dog while the engineer measures "
    "memory bandwidth and cache locality on the laptop processor. "
)


def cpu_mhz():
    try:
        v = [float(x.split(":")[1]) for x in open("/proc/cpuinfo") if x.startswith("cpu MHz")]
        return sum(v) / len(v)
    except Exception:
        return 0.0


def ollama_chat(model, prompt, npred):
    opts = {"num_predict": npred, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "think": False,
        "options": opts,
        "keep_alive": "10m",
    }
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    final = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            o = json.loads(line)
            if o.get("done"):
                final = o
    dt = time.time() - t0
    pe = final["prompt_eval_count"]
    cached = final.get("prompt_eval_cached_count", 0) or 0
    return {
        "prompt_tokens": pe,
        "cached": cached,
        "prefill_tps": (pe - cached) / (final["prompt_eval_duration"] / 1e9),
        "eval_tokens": final["eval_count"],
        "decode_tps": final["eval_count"] / (final["eval_duration"] / 1e9),
        "wall_s": dt,
    }


def brr_bench(brr_bin, model, tokens, npred, threads):
    env = dict(os.environ)
    env.pop("BRR_PROFILE", None)
    ctx = int(tokens) + int(npred) + 32
    cmd = [
        brr_bin, "bench", "--model", model, "--tokens", str(tokens),
        "--max-tokens", str(npred), "--ctx", str(ctx), "--runs", "1", "--warmup", "0",
        "--greedy", "--repeat-penalty", "1.0", "--ignore-eos",
        "--threads", str(threads), "--json", "--quiet",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("brr bench failed:\n" + r.stderr)
    return json.loads(r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to LFM3-VL-2B-Q4_K_M.gguf")
    ap.add_argument("--ollama-model", default="lfm3-vl:2b")
    ap.add_argument("--brr", default="./target/release/brr")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--long-tokens", type=int, default=512)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lines = []

    def emit(s):
        print(s, flush=True)
        lines.append(s)

    # warm both engines
    ollama_chat(args.ollama_model, "warmup " + uuid.uuid4().hex[:6], 4)
    brr_bench(args.brr, args.model, 32, 4, args.threads)

    for rnd in range(args.rounds):
        f0 = cpu_mhz()
        o_short = ollama_chat(args.ollama_model, "[" + uuid.uuid4().hex[:6] + "] Count from 1 to 60 separated by commas.", 64)
        b_short = brr_bench(args.brr, args.model, 32, 64, args.threads)
        long_prompt = "[" + uuid.uuid4().hex[:6] + "] " + PARA * 30 + " Summarize the passage in one sentence. " + uuid.uuid4().hex[:4]
        o_long = ollama_chat(args.ollama_model, long_prompt, 1)
        b_long = brr_bench(args.brr, args.model, args.long_tokens, 64, args.threads)
        f1 = cpu_mhz()
        emit("ROUND %d  avg cpu MHz (all logical cpus, incl. idle): %.0f -> %.0f" % (rnd, f0, f1))
        emit("  ollama short: tokens=%d prefill=%.1f tok/s decode=%.2f tok/s" % (o_short["prompt_tokens"], o_short["prefill_tps"], o_short["decode_tps"]))
        emit("  brr    short: prefill=%.1f tok/s decode=%.2f tok/s" % (b_short["avg_prefill_tokens_per_second"], b_short["avg_decode_tokens_per_second"]))
        emit("  ollama long : tokens=%d cached=%d prefill=%.1f tok/s" % (o_long["prompt_tokens"], o_long["cached"], o_long["prefill_tps"]))
        emit("  brr    long : tokens=%d prefill=%.1f tok/s decode=%.2f tok/s" % (b_long["prompt_tokens"], b_long["avg_prefill_tokens_per_second"], b_long["avg_decode_tokens_per_second"]))
    if args.out:
        open(args.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
