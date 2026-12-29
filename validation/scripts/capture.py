#!/usr/bin/env python3
"""Capture golden validation data from a live Ollama server (the oracle).

Run this on the machine that hosts Ollama (Laptop Che) with the `validation/`
directory copied there. It regenerates everything under `validation/golden/`
(and the synthetic images in `validation/images/`; the COCO cat is downloaded
if missing).

    python3 scripts/capture.py --base-url http://127.0.0.1:11434 --model lfm3-vl:2b

Stdlib only. Talks to:
  * Ollama HTTP API             (/api/version, /api/show, /api/chat, /api/generate)
  * Ollama's llama-server child (/tokenize, /detokenize), whose port is discovered
    from `ps` on the same host. With --no-llama-server the tokenizer data,
    template checks and raw-prompt token counts are skipped.

Why two endpoints for tokenization? Ollama 0.40.21 has no /api/tokenize (404);
the llama-server child process that Ollama spawns exposes llama.cpp's /tokenize.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.dirname(HERE)

sys.path.insert(0, HERE)
import make_images  # noqa: E402

# LFM3 special tokens. NOTE: no space between '<' and 'think' in the token strings.
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/think" + ">"
BOS = "<|startoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
HF_IMAGE = "<|vision_start|><|image|><|vision_end|>"
IMAGE_MARKER = "[img-0]"
CAT_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
TEMPLATE_CHECK_IDS = ["factual_sky", "math_bookstore", "multilingual_zh"]


# --------------------------------------------------------------------------- utils
def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_json(url, body=None, timeout=900, retries=3):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            if attempt + 1 < retries:
                time.sleep(2 + 2 * attempt)
    raise last


def dump_json(path, obj, compact=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.write("\n")


def find_llama_server():
    """Find Ollama's llama-server child process on this host. Returns dict or None."""
    try:
        out = subprocess.run(["ps", "-eo", "pid,etimes,args"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    found = []
    for line in out.splitlines():
        m = re.search(r"^\s*(\d+)\s+(\d+)\s+(/usr/local/lib/ollama/llama-server --model \S+ .*--port (\d+).*)$", line)
        if m:
            found.append({"pid": int(m.group(1)), "etimes": int(m.group(2)), "port": int(m.group(4)), "cmdline": m.group(3).strip()})
    if not found:
        return None
    return sorted(found, key=lambda x: x["pid"])[-1]  # newest instance is the active one


def llama_call(path, body, timeout=120):
    srv = find_llama_server()
    if not srv:
        raise RuntimeError("no llama-server process found (is the model loaded?)")
    return http_json("http://127.0.0.1:%d%s" % (srv["port"], path), body, timeout=timeout)


def tokenize(text):
    return llama_call("/tokenize", {"content": text})["tokens"]


def detokenize(tokens):
    return llama_call("/detokenize", {"tokens": tokens}).get("content", "")


def ensure_images(root, log):
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    make_images.write_all(img_dir)
    cat = os.path.join(img_dir, "cat_couch.jpg")
    if not os.path.exists(cat) or os.path.getsize(cat) < 10000:
        log("downloading %s" % CAT_URL)
        tmp = cat + ".part"
        req = urllib.request.Request(CAT_URL, headers={"User-Agent": "brr-validation/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, cat)
    return img_dir


# --------------------------------------------------------------------------- template
def render_lfm3(messages, think, image_prefix=""):
    """Reproduce Ollama 0.40.21's built-in `lfm3` renderer for plain conversations.

    Verified against Ollama's `_debug_render_only: true` output on every captured
    prompt. image_prefix is prepended to the first user message (Ollama uses
    '[img-0]'; HF uses '<|vision_start|><|image|><|vision_end|>').
    """
    out = [BOS]
    first = 0
    if messages and messages[0]["role"] == "system":
        out.append(IM_START + "system\n" + messages[0]["content"] + IM_END + "\n")
        first = 1
    for i, m in enumerate(messages[first:], start=first):
        content = m["content"]
        if i == first and image_prefix:
            content = image_prefix + content
        out.append(IM_START + m["role"] + "\n" + content + IM_END + "\n")
    out.append(IM_START + "assistant\n" + THINK_OPEN)
    if not think:
        out.append(THINK_CLOSE)
    return "".join(out)


# --------------------------------------------------------------------------- ollama client
class Ollama:
    def __init__(self, base_url, model):
        self.base = base_url.rstrip("/")
        self.model = model

    def version(self):
        return http_json(self.base + "/api/version", timeout=30)

    def show(self):
        return http_json(self.base + "/api/show", {"model": self.model}, timeout=60)

    def debug_render(self, messages, think, images=None):
        msgs = []
        for m in messages:
            mm = {"role": m["role"], "content": m["content"]}
            if images is not None and m["role"] == "user":
                mm["images"] = images
            msgs.append(mm)
        body = {"model": self.model, "messages": msgs, "stream": False, "think": bool(think), "_debug_render_only": True}
        d = http_json(self.base + "/api/chat", body, timeout=120)
        return d.get("_debug_info") or {}

    def chat(self, messages, think, options, images=None):
        msgs = []
        for m in messages:
            mm = {"role": m["role"], "content": m["content"]}
            if images is not None and m["role"] == "user":
                mm["images"] = images
            msgs.append(mm)
        body = {"model": self.model, "messages": msgs, "stream": False, "think": bool(think), "options": options}
        t0 = time.time()
        d = http_json(self.base + "/api/chat", body, timeout=1200)
        wall = time.time() - t0
        msg = d.get("message") or {}
        return {
            "content": msg.get("content") or "",
            "thinking": msg.get("thinking") or "",
            "done_reason": d.get("done_reason"),
            "prompt_eval_count": d.get("prompt_eval_count"),
            "prompt_eval_cached_count": d.get("prompt_eval_cached_count"),
            "eval_count": d.get("eval_count"),
            "prompt_eval_duration_ms": round((d.get("prompt_eval_duration") or 0) / 1e6, 1),
            "eval_duration_ms": round((d.get("eval_duration") or 0) / 1e6, 1),
            "total_duration_ms": round((d.get("total_duration") or 0) / 1e6, 1),
            "load_duration_ms": round((d.get("load_duration") or 0) / 1e6, 1),
            "wall_ms": round(wall * 1000, 1),
        }, body

    def generate_raw(self, prompt, think, options):
        body = {"model": self.model, "prompt": prompt, "raw": True, "stream": False, "think": bool(think), "options": options}
        d = http_json(self.base + "/api/generate", body, timeout=1200)
        return {
            "response": d.get("response") or "",
            "thinking": d.get("thinking") or "",
            "done_reason": d.get("done_reason"),
            "prompt_eval_count": d.get("prompt_eval_count"),
            "eval_count": d.get("eval_count"),
        }


def resolve_num_predict(prompt_def, mode):
    return prompt_def["num_predict_think"] if mode["think"] else prompt_def["num_predict"]


def finalize_options(mode, num_predict):
    opts = dict(mode["options"])
    opts["num_predict"] = num_predict
    return opts


# --------------------------------------------------------------------------- capture: text
def capture_text_prompts(ollama, text_def, root, log, use_llama, entries, template_checks, on_progress):
    golden_dir = os.path.join(root, "golden")
    tok_prompts, count_checks = [], []
    for p in text_def["prompts"]:
        pid = p["id"]
        toks_by_think = {}
        for think in (False, True):
            rendered = render_lfm3(p["messages"], think)
            dbg = ollama.debug_render(p["messages"], think)
            if dbg.get("rendered_template") != rendered:
                raise RuntimeError("template mismatch for %s think=%s:\n mine=%r\n ollama=%r" % (pid, think, rendered, dbg.get("rendered_template")))
            if use_llama:
                toks = tokenize(rendered)
                toks_by_think[think] = toks
                tok_prompts.append({"id": pid, "think": think, "rendered_prompt": rendered, "tokens": toks})

        for mode in text_def["modes"]:
            npred = resolve_num_predict(p, mode)
            options = finalize_options(mode, npred)
            think = bool(mode["think"])
            runs, stored_body = [], None
            for ri in range(mode["runs"]):
                t0 = time.time()
                run, body = ollama.chat(p["messages"], think, options)
                if stored_body is None:
                    stored_body = body
                runs.append(run)
                log("text %-18s %-18s run %d/%d pe=%-4s ev=%-4s done=%-6s %5.1fs content=%r" % (
                    pid, mode["id"], ri + 1, mode["runs"], run["prompt_eval_count"], run["eval_count"],
                    run["done_reason"], time.time() - t0, run["content"][:64]))
            req_rel = "requests/text__%s__%s.json" % (pid, mode["id"])
            dump_json(os.path.join(golden_dir, req_rel), stored_body, compact=True)
            rendered = render_lfm3(p["messages"], think)
            entry = {
                "id": pid,
                "kind": "text",
                "category": p.get("category"),
                "mode": mode["id"],
                "think": think,
                "check": mode.get("check", "exact"),
                "options": options,
                "messages": p["messages"],
                "rendered_prompt": rendered,
                "rendered_prompt_tokens": toks_by_think.get(think, []),
                "request_file": req_rel,
                "runs": runs,
            }
            if len(runs) > 1:
                eq = {
                    "content": all(r["content"] == runs[0]["content"] for r in runs),
                    "thinking": all(r["thinking"] == runs[0]["thinking"] for r in runs),
                    "eval_count": all(r["eval_count"] == runs[0]["eval_count"] for r in runs),
                }
                entry["runs_equal"] = eq
                entry["deterministic"] = all(eq.values())
                if not entry["deterministic"]:
                    log("  !! NON-DETERMINISTIC runs for %s %s: %s" % (pid, mode["id"], eq))
            entries.append(entry)
            on_progress("text")
            if use_llama and mode.get("check") == "exact" and runs[0]["prompt_eval_count"] is not None:
                tc = len(toks_by_think[think])
                cc = {
                    "id": pid, "mode": mode["id"], "think": think,
                    "rendered_token_count": tc,
                    "prompt_eval_count": runs[0]["prompt_eval_count"],
                    "match": tc == runs[0]["prompt_eval_count"],
                }
                count_checks.append(cc)
                if not cc["match"] and mode["id"] in ("greedy", "greedy_think"):
                    log("  !! token count mismatch %s %s: tokenizer=%d prompt_eval_count=%s" % (pid, mode["id"], tc, runs[0]["prompt_eval_count"]))

        if use_llama and pid in TEMPLATE_CHECK_IDS:
            for think in (False, True):
                rendered = render_lfm3(p["messages"], think)
                npred = 24
                opts = {"temperature": 0, "top_k": 50, "top_p": 1.0, "repeat_penalty": 1.1, "repeat_last_n": -1, "num_predict": npred}
                chat_run, _ = ollama.chat(p["messages"], think, opts)
                raw_run = ollama.generate_raw(rendered, think, opts)
                raw_equals_chat = raw_run["response"] == chat_run["thinking"] + chat_run["content"]
                raw_equals_tagged = raw_run["response"] == THINK_OPEN + chat_run["thinking"] + THINK_CLOSE + chat_run["content"]
                template_checks.append({
                    "id": pid, "think": think, "options": opts,
                    "rendered_prompt": rendered,
                    "chat": {k: chat_run[k] for k in ("content", "thinking", "done_reason", "prompt_eval_count", "eval_count")},
                    "raw_generate": raw_run,
                    "raw_equals_chat_thinking_plus_content": raw_equals_chat,
                    "raw_equals_tagged_chat": raw_equals_tagged,
                    "counts_equal": (chat_run["prompt_eval_count"] == raw_run["prompt_eval_count"] and chat_run["eval_count"] == raw_run["eval_count"]),
                })
                log("template-check %-16s think=%-5s raw==chat:%s raw==tagged:%s counts_equal:%s" % (
                    pid, think, raw_equals_chat, raw_equals_tagged, template_checks[-1]["counts_equal"]))
                on_progress("template")
    return tok_prompts, count_checks


# --------------------------------------------------------------------------- capture: images
def capture_image_cases(ollama, img_def, root, log, use_llama, entries, on_progress):
    golden_dir = os.path.join(root, "golden")
    img_dir = os.path.join(root, "images")
    tok_img, count_checks = [], []
    for case in img_def["cases"]:
        cid = case["id"]
        img_path = os.path.join(img_dir, case["image"])
        with open(img_path, "rb") as f:
            raw = f.read()
        b64 = base64.b64encode(raw).decode("ascii")
        messages = [{"role": "user", "content": case["prompt"]}]
        think = bool(case["think"])
        opts = dict(case["options"])
        rendered_ollama = render_lfm3(messages, think, image_prefix=IMAGE_MARKER)
        rendered_plain = render_lfm3(messages, think, image_prefix="")
        rendered_hf = render_lfm3(messages, think, image_prefix=HF_IMAGE)
        dbg = ollama.debug_render(messages, think, images=[b64])
        if dbg.get("rendered_template") != rendered_ollama:
            raise RuntimeError("image template mismatch for %s:\n mine=%r\n ollama=%r" % (cid, rendered_ollama, dbg.get("rendered_template")))
        if dbg.get("image_count") != 1:
            raise RuntimeError("image_count != 1 for %s: %r" % (cid, dbg.get("image_count")))
        toks_marker, toks_plain, toks_hf = [], [], []
        if use_llama:
            toks_marker = tokenize(rendered_ollama)
            toks_plain = tokenize(rendered_plain)
            toks_hf = tokenize(rendered_hf)
        runs, stored_body = [], None
        for ri in range(case.get("runs", 1)):
            t0 = time.time()
            run, body = ollama.chat(messages, think, opts, images=[b64])
            if stored_body is None:
                stored_body = body
            runs.append(run)
            log("image %-19s run %d/%d pe=%-4s ev=%-4s done=%-6s %5.1fs content=%r" % (
                cid, ri + 1, case.get("runs", 1), run["prompt_eval_count"], run["eval_count"], run["done_reason"],
                time.time() - t0, run["content"][:64]))
        req_rel = "requests/image__%s.json" % cid
        dump_json(os.path.join(golden_dir, req_rel), stored_body, compact=True)
        entry = {
            "id": cid,
            "kind": "image",
            "image": case["image"],
            "image_sha256": hashlib.sha256(raw).hexdigest(),
            "mode": "greedy_think" if think else "greedy",
            "think": think,
            "check": case.get("check", "exact"),
            "options": opts,
            "messages": messages,
            "rendered_prompt_ollama": rendered_ollama,
            "rendered_prompt_ollama_tokens": toks_marker,
            "rendered_prompt_plain": rendered_plain,
            "rendered_prompt_plain_tokens": toks_plain,
            "rendered_prompt_hf": rendered_hf,
            "rendered_prompt_hf_tokens": toks_hf,
            "request_file": req_rel,
            "runs": runs,
        }
        if len(runs) > 1:
            eq = {
                "content": all(r["content"] == runs[0]["content"] for r in runs),
                "thinking": all(r["thinking"] == runs[0]["thinking"] for r in runs),
                "eval_count": all(r["eval_count"] == runs[0]["eval_count"] for r in runs),
            }
            entry["runs_equal"] = eq
            entry["deterministic"] = all(eq.values())
            if not entry["deterministic"]:
                log("  !! NON-DETERMINISTIC image runs for %s: %s" % (cid, eq))
        entries.append(entry)
        on_progress("image")
        if use_llama and runs[0]["prompt_eval_count"] is not None:
            count_checks.append({
                "id": cid, "think": think,
                "plain_text_token_count": len(toks_plain),
                "marker_text_token_count": len(toks_marker),
                "hf_placeholder_text_token_count": len(toks_hf),
                "prompt_eval_count": runs[0]["prompt_eval_count"],
                "inferred_image_tokens": runs[0]["prompt_eval_count"] - len(toks_plain),
            })
    return tok_img, count_checks


# --------------------------------------------------------------------------- tokenizer golden
def build_tokenizer_golden(tok_prompts, tok_img, count_checks):
    specials = [BOS, IM_START, IM_END, THINK_OPEN, THINK_CLOSE, "<|vision_start|>", "<|image|>", "<|vision_end|>", "<|endoftext|>"]
    special_tokens = []
    for s in specials:
        try:
            t = tokenize(s)
            pieces = [detokenize([x]) for x in t] if len(t) <= 2 else []
            special_tokens.append({"text": s, "tokens": t, "pieces": pieces})
        except Exception as e:  # pragma: no cover
            special_tokens.append({"text": s, "error": str(e)})
    samples_text = [
        "Hello world",
        "The quick brown fox jumps over the lazy dog.",
        "  leading spaces and\ttabs\nnewlines",
        "don't stop; it's 3.14159!",
        "café naïve résumé",
        "你好世界",
        "Hello 世界! café",
        "def is_palindrome(s):\n    return s == s[::-1]\n",
        "1234567890 1,000,000 $4.50 17*23=391",
        "\n\n",
        "",
        THINK_OPEN + THINK_CLOSE,
    ]
    samples = []
    for s in samples_text:
        t = tokenize(s)
        samples.append({"text": s, "tokens": t, "pieces": [detokenize([x]) for x in t]})
    return {
        "meta": {
            "generated_at": now_iso(),
            "source": "Ollama llama-server /tokenize and /detokenize (default add_special=false; same result with add_special=true)",
            "note": "Token IDs from the GGUF tokenizer served by Ollama's llama-server (vocab 128000, gpt2 BPE pre=lfm2). <|startoftext|> (124894) is NOT auto-added; it is part of the rendered prompt.",
        },
        "special_tokens": special_tokens,
        "samples": samples,
        "prompts": tok_prompts,
        "image_text": tok_img,
        "count_checks": count_checks,
    }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="lfm3-vl:2b")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="validation/ directory (default: parent of scripts/)")
    ap.add_argument("--no-llama-server", action="store_true", help="skip llama-server tokenizer/template checks")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    golden_dir = os.path.join(root, "golden")
    os.makedirs(golden_dir, exist_ok=True)
    use_llama = not args.no_llama_server
    lines = []

    def log(msg):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        lines.append(line)

    text_def = json.load(open(os.path.join(root, "prompts", "text_prompts.json"), encoding="utf-8"))
    img_def = json.load(open(os.path.join(root, "prompts", "image_prompts.json"), encoding="utf-8"))
    ollama = Ollama(args.base_url, args.model)

    version = ollama.version()
    log("Ollama version: %s, model: %s" % (version.get("version"), args.model))
    show = ollama.show()
    ensure_images(root, log)

    srv_info = None
    if use_llama:
        warm, _ = ollama.chat([{"role": "user", "content": "Say hi."}], False, {"temperature": 0, "num_predict": 1})
        log("warmup prompt_eval_count=%s eval_count=%s" % (warm["prompt_eval_count"], warm["eval_count"]))
        srv = find_llama_server()
        if not srv:
            raise SystemExit("could not find Ollama llama-server process; rerun with --no-llama-server to skip tokenizer parts")
        srv_info = {"pid": srv["pid"], "port": srv["port"], "cmdline": srv["cmdline"]}
        log("llama-server pid=%d port=%d" % (srv["pid"], srv["port"]))

    meta = {
        "generated_at": now_iso(),
        "ollama_version": version.get("version"),
        "model_requested": args.model,
        "base_url": args.base_url,
        "llama_server": srv_info,
        "show_trimmed": trim_show(show),
    }
    dump_json(os.path.join(golden_dir, "ollama_meta.json"), meta)

    entries, template_checks, img_entries = [], [], []

    def write_text_golden():
        # Written incrementally after every entry so an interrupted capture still
        # leaves usable partial golden data (tokenizer_golden.json is written once
        # at the end; oracle.py treats it as optional).
        dump_json(os.path.join(golden_dir, "text_golden.json"), {
            "meta": {
                "generated_at": now_iso(),
                "ollama_version": version.get("version"),
                "model": args.model,
                "renderer": show.get("renderer"),
                "parser": show.get("parser"),
                "note": "Expected output for each (case, mode) is runs[0]. 'check': 'exact' == deterministic equality check, 'reference' == sampling reference only. For think=true, thinking is compared in addition to content.",
            },
            "entries": entries,
            "template_checks": template_checks,
        })

    def write_image_golden():
        dump_json(os.path.join(golden_dir, "image_golden.json"), {
            "meta": {
                "generated_at": now_iso(),
                "ollama_version": version.get("version"),
                "model": args.model,
                "note": "Images are in ../images/. request_file holds the exact /api/chat request JSON including base64 image data. rendered_prompt_ollama contains Ollama's '[img-0]' marker; rendered_prompt_hf uses '<|vision_start|><|image|><|vision_end|>'.",
            },
            "entries": img_entries,
        })

    def on_progress(what):
        if what in ("text", "template"):
            write_text_golden()
        elif what == "image":
            write_image_golden()

    log("capturing text prompts...")
    tok_prompts, count_checks = capture_text_prompts(ollama, text_def, root, log, use_llama, entries, template_checks, on_progress)
    log("capturing image cases...")
    tok_img, img_count_checks = capture_image_cases(ollama, img_def, root, log, use_llama, img_entries, on_progress)

    write_text_golden()
    write_image_golden()
    if use_llama:
        log("building tokenizer golden...")
        tok_golden = build_tokenizer_golden(tok_prompts, tok_img, count_checks + img_count_checks)
        dump_json(os.path.join(golden_dir, "tokenizer_golden.json"), tok_golden)

    nondet = [e for e in entries + img_entries if e.get("deterministic") is False]
    mism = [c for c in count_checks if not c["match"]]
    log("SUMMARY: %d text entries, %d image entries, %d non-deterministic, %d text token-count mismatches" % (
        len(entries), len(img_entries), len(nondet), len(mism)))
    for c in count_checks:
        log("  count-check %-18s %-18s tok=%-3d pe=%-3s match=%s" % (c["id"], c["mode"], c["rendered_token_count"], c["prompt_eval_count"], c["match"]))
    for c in img_count_checks:
        log("  image-count %-18s plain=%-3d marker=%-3d hf=%-3d pe=%-4s inferred_image_tokens=%d" % (
            c["id"], c["plain_text_token_count"], c["marker_text_token_count"], c["hf_placeholder_text_token_count"],
            c["prompt_eval_count"], c["inferred_image_tokens"]))
    for tc in template_checks:
        log("  template-check %-16s think=%-5s raw==chat:%s raw==tagged:%s counts_equal:%s" % (
            tc["id"], tc["think"], tc["raw_equals_chat_thinking_plus_content"], tc["raw_equals_tagged_chat"], tc["counts_equal"]))
    with open(os.path.join(golden_dir, "capture.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def trim_show(show):
    out = {}
    for k, v in show.items():
        if k == "model_info" and isinstance(v, dict):
            mi = {}
            for mk, mv in v.items():
                if mk in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
                    mi[mk] = "<%d entries omitted>" % len(mv) if isinstance(mv, list) else mv
                elif mk == "general.license" or mk.startswith("general.license"):
                    continue
                else:
                    mi[mk] = mv
            out[k] = mi
        elif k in ("license", "licenses"):
            out[k] = "<omitted>"
        elif k == "modelfile":
            mf = v
            idx = mf.find('LICENSE """')
            out[k] = (mf[:idx] + 'LICENSE """<omitted>"""\n') if idx >= 0 else mf
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    main()
