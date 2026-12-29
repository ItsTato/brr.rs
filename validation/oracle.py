#!/usr/bin/env python3
"""Validate LFM3-VL-2B inference output against captured Ollama golden data.

Two modes:

  ollama   Replay the golden requests against a live Ollama server and check that
           it still reproduces the captured golden outputs (sanity check of the
           oracle / environment).

  cmd      Run your own engine CLI as a subprocess for every golden case and
           compare stdout against the golden output.

Stdlib only. Run `python3 oracle.py <mode> --help` for options.

Engine CLI contract for `cmd` mode (all information is passed via environment
variables; the golden request JSON is available through BRR_REQUEST_FILE too):

  BRR_CASE_ID            e.g. "factual_sky"
  BRR_KIND               "text" or "image"
  BRR_MODE               "greedy", "greedy_think", "greedy_pure", "greedy_pure_think",
                         "sample", "sample_think", "greedy_think" (image)
  BRR_THINK              "1" or "0"
  BRR_IMAGE              absolute path to the image file ("" for text cases)
  BRR_PROMPT             last user message text
  BRR_MESSAGES           JSON array of messages [{"role": ..., "content": ...}] (no base64)
  BRR_RENDERED_PROMPT    prompt as Ollama renders it (image cases contain "[img-0]")
  BRR_RENDERED_PROMPT_HF image cases: same prompt with "<|vision_start|><|image|><|vision_end|>"
  BRR_PROMPT_FILE        temp file containing BRR_RENDERED_PROMPT (exact bytes, no added newline)
  BRR_REQUEST_FILE       path to the exact Ollama /api/chat request JSON for this case
  BRR_OPTIONS_JSON       full options dict (temperature, top_k, top_p, repeat_penalty,
                         repeat_last_n, num_predict, optional seed)
  BRR_TEMPERATURE, BRR_TOP_K, BRR_TOP_P, BRR_REPEAT_PENALTY, BRR_REPEAT_LAST_N,
  BRR_NUM_PREDICT, BRR_SEED ("", or integer)
  BRR_OUTPUT_JSON        always "1": hint that structured JSON stdout is welcome

Stdout is either plain generated text (one trailing newline is stripped), or a
single JSON object with at least {"content": "..."} and optionally
{"thinking": "...", "prompt_tokens": [...], "output_tokens": [...],
 "prompt_eval_count": int, "eval_count": int, "done_reason": "..."}.

Tokenizer checks (`--tokenize-cmd "brr tokenize"`): text is fed on stdin as UTF-8;
stdout must be JSON {"tokens": [int, ...]} or a JSON array of ints, or whitespace
separated integers.

Exit code: 0 if every deterministic ("exact") check passed, 1 otherwise.
Reference-only sampled entries are reported as REF and never fail the run.
"""
import argparse
import difflib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = HERE


# --------------------------------------------------------------------------- helpers
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def first_diff(expected, got):
    n = min(len(expected), len(got))
    for i in range(n):
        if expected[i] != got[i]:
            return i
    if len(expected) != len(got):
        return n
    return -1


def ctx(s, i, radius=40):
    a = max(0, i - radius)
    b = min(len(s), i + radius)
    pre = "..." if a > 0 else ""
    post = "..." if b < len(s) else ""
    return pre + s[a:b] + post


def text_diff_detail(expected, got, diff_lines=14):
    i = first_diff(expected, got)
    if i < 0:
        return None
    parts = ["first mismatch at char %d (expected len %d, got len %d)" % (i, len(expected), len(got))]
    parts.append("  expected: %r" % ctx(expected, i))
    parts.append("  got     : %r" % ctx(got, i))
    if diff_lines > 0:
        d = list(difflib.unified_diff(expected.splitlines(keepends=True), got.splitlines(keepends=True),
                                      fromfile="golden", tofile="got", n=1))
        if d:
            if len(d) > diff_lines:
                d = d[:diff_lines] + ["... (%d more diff lines)\n" % (len(d) - diff_lines)]
            parts.append("".join("  " + line if line.endswith("\n") else "  " + line + "\n" for line in d).rstrip("\n"))
    return "\n".join(parts)


def int_list_diff_detail(expected, got):
    i = first_diff(expected, got)
    if i < 0:
        return None
    exp = expected[max(0, i - 3):i + 4]
    g = got[max(0, i - 3):i + 4]
    return "first mismatch at index %d (expected len %d, got len %d): expected[%d:%d]=%s got[%d:%d]=%s" % (
        i, len(expected), len(got), max(0, i - 3), i + 4, exp, max(0, i - 3), i + 4, g)


class Result:
    def __init__(self, kind, case_id, mode, check):
        self.kind = kind
        self.case_id = case_id
        self.mode = mode
        self.check = check  # exact | reference
        self.checks = []    # (name, ok: bool|None, detail: str)
        self.status = "PASS"
        self.note = ""
        self.elapsed = 0.0

    @property
    def label(self):
        return "%s/%s/%s" % (self.kind, self.case_id, self.mode)

    def add(self, name, ok, detail="", warn=False):
        self.checks.append((name, ok, detail, warn))
        if ok is False and not warn:
            self.status = "FAIL"
        elif ok is False and warn and self.status != "FAIL":
            self.status = "WARN"

    def finish(self):
        # Sampled ("reference") entries are allowed to differ; mark them REF unless
        # an actual hard failure happened (request error -> status already FAIL).
        if self.check == "reference" and self.status == "PASS":
            self.status = "REF"
        return self


# --------------------------------------------------------------------------- golden loading
def load_golden(root):
    gdir = os.path.join(root, "golden")
    tg = load_json(os.path.join(gdir, "text_golden.json"))
    ig = load_json(os.path.join(gdir, "image_golden.json"))
    tok_path = os.path.join(gdir, "tokenizer_golden.json")
    tok = load_json(tok_path) if os.path.exists(tok_path) else None
    entries = []
    for e in tg["entries"]:
        e = dict(e)
        e["kind"] = "text"
        entries.append(e)
    for e in ig["entries"]:
        e = dict(e)
        e["kind"] = "image"
        entries.append(e)
    return entries, tok, gdir, tg


def filter_entries(entries, args):
    kind = getattr(args, "kind", "all")
    only = [s.strip() for s in (args.only or "").split(",") if s.strip()]
    modes = [s.strip() for s in (args.modes or "").split(",") if s.strip()]
    out = []
    for e in entries:
        label = "%s/%s/%s" % (e["kind"], e["id"], e["mode"])
        if kind != "all" and e["kind"] != kind:
            continue
        if modes and e["mode"] not in modes:
            continue
        if only and not any(p in label for p in only):
            continue
        out.append(e)
    return out


# --------------------------------------------------------------------------- comparison core
def compare_generation(res, entry, got, args):
    """got: dict with content, thinking, optional prompt_eval_count/eval_count/prompt_tokens/output_tokens."""
    exp = entry["runs"][0]
    exact = entry.get("check", "exact") == "exact"

    if exact:
        ok = got["content"] == exp["content"]
        detail = "" if ok else text_diff_detail(exp["content"], got["content"], args.diff_lines)
        if ok:
            detail = "len=%d" % len(exp["content"])
        res.add("content", ok, detail)
    else:
        same = got["content"] == exp["content"]
        res.add("content(ref)", None, "identical to golden" if same else "differs from golden (expected for sampling; reference only)")

    if entry["think"] and not args.no_check_thinking:
        et = exp.get("thinking") or ""
        gt = got.get("thinking") or ""
        if exact:
            ok = gt == et
            detail = ("len=%d" % len(et)) if ok else ("engine did not report thinking (expected len %d)" % len(et) if not gt else text_diff_detail(et, gt, args.diff_lines))
            res.add("thinking", ok, detail)
        else:
            res.add("thinking(ref)", None, "identical to golden" if gt == et else "differs from golden (reference only)")

    # prompt token / count checks
    if entry["kind"] == "text":
        want = entry.get("rendered_prompt_tokens") or []
        if got.get("prompt_tokens") is not None and want:
            pt = got["prompt_tokens"]
            ok = pt == want
            res.add("prompt_tokens", ok, ("n=%d" % len(want)) if ok else int_list_diff_detail(want, pt))
        elif got.get("prompt_eval_count") is not None and exp.get("prompt_eval_count") is not None:
            ok = got["prompt_eval_count"] == exp["prompt_eval_count"]
            res.add("prompt_eval_count", ok if exact else None,
                    "n=%d" % exp["prompt_eval_count"] if ok else "expected %d got %d" % (exp["prompt_eval_count"], got["prompt_eval_count"]))
    else:
        if got.get("prompt_tokens") is not None and exp.get("prompt_eval_count") is not None:
            n = len(got["prompt_tokens"])
            ok = n == exp["prompt_eval_count"]
            res.add("prompt_token_count(image included)", ok if exact else None,
                    "n=%d" % n if ok else "expected %d (from Ollama prompt_eval_count) got %d" % (exp["prompt_eval_count"], n))
        elif got.get("prompt_eval_count") is not None and exp.get("prompt_eval_count") is not None:
            ok = got["prompt_eval_count"] == exp["prompt_eval_count"]
            res.add("prompt_eval_count", ok if exact else None,
                    "n=%d" % exp["prompt_eval_count"] if ok else "expected %d got %d" % (exp["prompt_eval_count"], got["prompt_eval_count"]))

    if got.get("eval_count") is not None and exp.get("eval_count") is not None:
        ok = got["eval_count"] == exp["eval_count"]
        res.add("eval_count", ok if exact else None,
                "n=%d" % exp["eval_count"] if ok else "expected %d got %d" % (exp["eval_count"], got["eval_count"]), warn=not exact)


# --------------------------------------------------------------------------- ollama adapter
def ollama_post(base, path, body, timeout=1800):
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_ollama(args, entries, root):
    results = []
    for entry in entries:
        res = Result(entry["kind"], entry["id"], entry["mode"], entry.get("check", "exact"))
        req = load_json(os.path.join(root, "golden", entry["request_file"]))
        if args.model:
            req["model"] = args.model
        if args.options_override:
            req["options"].update(json.loads(args.options_override))
        t0 = time.time()
        try:
            d = ollama_post(args.base_url, "/api/chat", req)
            msg = d.get("message") or {}
            got = {
                "content": msg.get("content") or "",
                "thinking": msg.get("thinking") or "",
                "prompt_eval_count": d.get("prompt_eval_count"),
                "eval_count": d.get("eval_count"),
                "done_reason": d.get("done_reason"),
            }
            compare_generation(res, entry, got, args)
        except Exception as e:  # network / HTTP error
            res.add("request", False, "request failed: %r" % (e,))
        res.elapsed = time.time() - t0
        results.append(res.finish())
        print_result(res, args)
    return results


# --------------------------------------------------------------------------- cmd adapter
def parse_engine_output(stdout, stderr, returncode):
    if returncode != 0:
        raise RuntimeError("engine exited with code %d; stderr: %s" % (returncode, (stderr or "").strip()[:500]))
    stripped = stdout.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("content"), str):
                return {
                    "content": obj["content"],
                    "thinking": obj.get("thinking") or "",
                    "prompt_tokens": obj.get("prompt_tokens"),
                    "output_tokens": obj.get("output_tokens"),
                    "prompt_eval_count": obj.get("prompt_eval_count"),
                    "eval_count": obj.get("eval_count"),
                    "done_reason": obj.get("done_reason"),
                }
        except json.JSONDecodeError:
            pass
    if not stripped.startswith("{") and stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list) and all(isinstance(x, int) for x in obj):
                raise RuntimeError("engine printed a JSON token-id list, but a text generation command was expected (check --cmd / --tokenize-cmd)")
        except json.JSONDecodeError:
            pass
    content = stdout[:-1] if stdout.endswith("\n") else stdout
    return {"content": content, "thinking": "", "prompt_tokens": None, "output_tokens": None, "prompt_eval_count": None, "eval_count": None, "done_reason": None}


def build_env(entry, root, tmpdir):
    req_path = os.path.abspath(os.path.join(root, "golden", entry["request_file"]))
    prompt_file = os.path.join(tmpdir, "%s__%s.prompt" % (entry["id"], entry["mode"]))
    if entry["kind"] == "text":
        rendered = entry["rendered_prompt"]
        rendered_hf = rendered
        image_path = ""
    else:
        rendered = entry["rendered_prompt_ollama"]
        rendered_hf = entry["rendered_prompt_hf"]
        image_path = os.path.abspath(os.path.join(root, "images", entry["image"]))
    with open(prompt_file, "w", encoding="utf-8", newline="") as f:
        f.write(rendered)
    opts = entry["options"]
    env = dict(os.environ)
    env.update({
        "BRR_CASE_ID": entry["id"],
        "BRR_KIND": entry["kind"],
        "BRR_MODE": entry["mode"],
        "BRR_THINK": "1" if entry["think"] else "0",
        "BRR_IMAGE": image_path,
        "BRR_PROMPT": entry["messages"][-1]["content"],
        "BRR_MESSAGES": json.dumps(entry["messages"], ensure_ascii=False),
        "BRR_RENDERED_PROMPT": rendered,
        "BRR_RENDERED_PROMPT_HF": rendered_hf,
        "BRR_PROMPT_FILE": prompt_file,
        "BRR_REQUEST_FILE": req_path,
        "BRR_OPTIONS_JSON": json.dumps(opts, ensure_ascii=False),
        "BRR_TEMPERATURE": str(opts.get("temperature", "")),
        "BRR_TOP_K": str(opts.get("top_k", "")),
        "BRR_TOP_P": str(opts.get("top_p", "")),
        "BRR_REPEAT_PENALTY": str(opts.get("repeat_penalty", "")),
        "BRR_REPEAT_LAST_N": str(opts.get("repeat_last_n", "")),
        "BRR_NUM_PREDICT": str(opts.get("num_predict", "")),
        "BRR_SEED": "" if opts.get("seed") is None else str(opts["seed"]),
        "BRR_OUTPUT_JSON": "1",
    })
    return env


def run_cmd(args, entries, root):
    results = []
    tmpdir = tempfile.mkdtemp(prefix="brr-oracle-")
    for entry in entries:
        res = Result(entry["kind"], entry["id"], entry["mode"], entry.get("check", "exact"))
        env = build_env(entry, root, tmpdir)
        if args.print_env:
            print("### %s" % res.label)
            for k in sorted(env):
                if k.startswith("BRR_"):
                    v = env[k]
                    print("  %s=%s" % (k, v if len(v) < 200 else v[:200] + "...<%d bytes>" % len(v)))
            continue
        t0 = time.time()
        try:
            p = subprocess.run(args.cmd, shell=True, cwd=root, env=env, capture_output=True, text=True, timeout=args.timeout)
            got = parse_engine_output(p.stdout, p.stderr, p.returncode)
            if args.verbose and p.stderr.strip():
                res.note = "stderr: " + p.stderr.strip().replace("\n", " | ")[:300]
            compare_generation(res, entry, got, args)
        except subprocess.TimeoutExpired:
            res.add("request", False, "engine timed out after %ss" % args.timeout)
        except Exception as e:
            res.add("request", False, "engine failed: %s" % (e,))
        res.elapsed = time.time() - t0
        results.append(res.finish())
        print_result(res, args)
    return results


# --------------------------------------------------------------------------- tokenizer checks
def parse_token_output(stdout, stderr, returncode):
    if returncode != 0:
        raise RuntimeError("tokenizer cmd exited %d; stderr: %s" % (returncode, (stderr or "").strip()[:300]))
    s = stdout.strip()
    if s.startswith("{") or s.startswith("["):
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("tokens"), list):
            return [int(x) for x in obj["tokens"]]
        if isinstance(obj, list):
            return [int(x) for x in obj]
    parts = [x for x in re.split(r"[\s,]+", s) if x]
    return [int(x) for x in parts]


def run_tokenizer_checks(args, tok, root):
    if tok is None:
        print("tokenizer: no golden/tokenizer_golden.json; skipped")
        return []
    cases = []  # (label, text, expected_tokens)
    for sp in tok.get("special_tokens", []):
        if "tokens" in sp:
            cases.append(("special:%r" % sp["text"], sp["text"], sp["tokens"]))
    for i, s in enumerate(tok.get("samples", [])):
        cases.append(("sample[%d]:%r" % (i, s["text"][:32]), s["text"], s["tokens"]))
    for p in tok.get("prompts", []):
        cases.append(("prompt:%s:think=%s" % (p["id"], p["think"]), p["rendered_prompt"], p["tokens"]))
    for it in tok.get("image_text", []):
        cases.append(("image_text:%s:ollama_marker" % it["id"], it["rendered_prompt_ollama"], it["rendered_prompt_ollama_tokens"]))
        cases.append(("image_text:%s:plain" % it["id"], it["rendered_prompt_plain"], it["rendered_prompt_plain_tokens"]))
        cases.append(("image_text:%s:hf_placeholder" % it["id"], it["rendered_prompt_hf"], it["rendered_prompt_hf_tokens"]))
    if args.only:
        pats = [s.strip() for s in args.only.split(",") if s.strip()]
        cases = [c for c in cases if any(p in c[0] for p in pats)]

    failures = []
    if args.mode == "ollama":
        srv = None
        out = subprocess.run(["ps", "-eo", "pid,etimes,args"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.search(r"(/usr/local/lib/ollama/llama-server .*--port (\d+))", line)
            if m:
                srv = (int(m.group(2)), m.group(1))
        if not srv:
            print("tokenizer: could not find local Ollama llama-server process; skipped")
            return []
        base = "http://127.0.0.1:%d" % srv[0]

        def run_tok(text):
            return ollama_post(base, "/tokenize", {"content": text}, timeout=120)["tokens"]
    else:
        if not args.tokenize_cmd:
            return []

        def run_tok(text):
            p = subprocess.run(args.tokenize_cmd, shell=True, cwd=root, input=text, capture_output=True, text=True, timeout=args.timeout)
            return parse_token_output(p.stdout, p.stderr, p.returncode)

    passed = 0
    for label, text, expected in cases:
        try:
            got = run_tok(text)
            if got == expected:
                passed += 1
            else:
                failures.append((label, expected, got))
        except Exception as e:
            failures.append((label, expected, ["ERROR: %s" % e]))
    print("tokenizer: %d/%d passed" % (passed, len(cases)))
    for label, expected, got in failures[:args.max_tokenizer_diffs]:
        print("FAIL  tokenizer/%s" % label)
        if isinstance(got, list) and got and isinstance(got[0], int) and expected:
            print("      " + int_list_diff_detail(expected, got))
        else:
            print("      expected %s got %s" % (expected[:20], got))
    if len(failures) > args.max_tokenizer_diffs:
        print("  ... and %d more tokenizer failures" % (len(failures) - args.max_tokenizer_diffs))
    return failures


# --------------------------------------------------------------------------- reporting
def print_result(res, args):
    line = "%-4s %-58s %6.1fs" % (res.status, res.label, res.elapsed)
    summary = []
    for name, ok, detail, warn in res.checks:
        if ok is None:
            summary.append("%s: %s" % (name, detail.splitlines()[0] if detail else "info"))
        elif ok:
            summary.append("%s ok" % name)
        else:
            summary.append("%s FAILED" % name)
    print(line + "  " + "; ".join(summary))
    if res.note and args.verbose:
        print("      " + res.note)
    if res.status in ("FAIL", "WARN", "REF") or args.verbose:
        for name, ok, detail, warn in res.checks:
            if ok is False or args.verbose:
                if detail:
                    tag = "FAIL" if ok is False else ("WARN" if ok is None else "ok")
                    for ln in detail.splitlines():
                        print("      [%s %s] %s" % (tag, name, ln))
        if res.status == "REF" and args.verbose:
            for name, ok, detail, warn in res.checks:
                if ok is None and detail:
                    print("      [ref %s] %s" % (name, detail))


def print_summary(results, tok_failures, args):
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_ref = sum(1 for r in results if r.status == "REF")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_warn = sum(1 for r in results if r.status == "WARN")
    print("-" * 100)
    print("SUMMARY: %d PASS, %d FAIL, %d WARN, %d REF (reference-only sampled), %d total entries; tokenizer failures: %d" % (
        n_pass, n_fail, n_warn, n_ref, len(results), len(tok_failures or [])))
    if n_fail:
        print("FAILED: " + ", ".join(r.label for r in results if r.status == "FAIL"))
    return 1 if (n_fail or tok_failures) else 0


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_common(p):
        p.add_argument("--root", default=DEFAULT_ROOT, help="validation/ directory (default: script directory)")
        p.add_argument("--kind", choices=["text", "image", "all"], default="all")
        p.add_argument("--only", default="", help="comma-separated substrings matched against kind/id/mode label")
        p.add_argument("--modes", default="", help="comma-separated mode ids to include")
        p.add_argument("--no-check-thinking", action="store_true", help="ignore the thinking field for think=true cases")
        p.add_argument("--diff-lines", type=int, default=14, help="max unified diff lines shown for a text mismatch (0 = none)")
        p.add_argument("--verbose", "-v", action="store_true")
        p.add_argument("--json-report", default="", help="write full results to this JSON file")

    po = sub.add_parser("ollama", help="replay golden requests against a live Ollama server")
    add_common(po)
    po.add_argument("--base-url", default="http://127.0.0.1:11434")
    po.add_argument("--model", default="", help="override model name in requests (default: as captured)")
    po.add_argument("--options-override", default="", help="JSON object merged into options (debugging)")
    po.add_argument("--check-tokenizer", action="store_true", help="also check tokenizer via local Ollama llama-server")

    pc = sub.add_parser("cmd", help="run an external engine CLI for each golden case")
    add_common(pc)
    pc.add_argument("--cmd", required=True, help="shell command to run for one generation (see env contract in --help)")
    pc.add_argument("--tokenize-cmd", default="", help="shell command reading text on stdin and printing token ids")
    pc.add_argument("--timeout", type=float, default=900.0)
    pc.add_argument("--print-env", action="store_true", help="only print the environment for selected entries, run nothing")
    pc.add_argument("--max-tokenizer-diffs", type=int, default=10)

    args = ap.parse_args()
    root = os.path.abspath(args.root)
    try:
        entries, tok, gdir, tg = load_golden(root)
    except FileNotFoundError as e:
        print("ERROR: missing golden data under %s: %s" % (os.path.join(root, "golden"), e))
        print("       The response golden JSONs have not been captured yet (interrupted capture).")
        print("       Run validation/scripts/capture.py on the machine hosting Ollama to generate them;")
        print("       see validation/README.md ('Current status' and 'Reproducing the golden capture').")
        return 2
    selected = filter_entries(entries, args)

    if args.mode == "ollama":
        print("Replaying %d golden entries against %s%s" % (len(selected), args.base_url, (" model=" + args.model) if args.model else ""))
        results = run_ollama(args, selected, root)
        tok_failures = run_tokenizer_checks(args, tok, root) if args.check_tokenizer else []
    else:
        if not args.print_env:
            print("Running %d golden entries with command: %s" % (len(selected), args.cmd))
        results = run_cmd(args, selected, root)
        if args.print_env:
            return 0
        tok_failures = run_tokenizer_checks(args, tok, root) if args.tokenize_cmd else []

    if args.json_report:
        report = {
            "mode": args.mode,
            "results": [
                {"label": r.label, "status": r.status, "check": r.check, "elapsed_s": round(r.elapsed, 2),
                 "checks": [{"name": n, "ok": ok, "detail": d, "warn": w} for n, ok, d, w in r.checks]}
                for r in results
            ],
            "tokenizer_failures": len(tok_failures or []),
        }
        with open(args.json_report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    return print_summary(results, tok_failures, args)


if __name__ == "__main__":
    sys.exit(main())
