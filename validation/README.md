# Validation suite: `lfm3-vl:2b` (brr.rs) vs Ollama oracle

Small, reproducible validation set for checking generated text, thinking and vision
against Ollama 0.40.21 running `lfm3-vl:2b` (Q4_K_M + BF16 mmproj) on Laptop Che.

**Current status: PARTIAL capture (interrupted to free Ollama for benchmarks).**
Everything else (prompts, images, requests, scripts) is complete and usable.

| Artifact | Status |
|---|---|
| `prompts/text_prompts.json` (7 prompts) | complete |
| `prompts/image_prompts.json` (7 cases, 3 images) | complete |
| `images/` (`cat_couch.jpg`, `chart_sales.png`, `shapes.png`) | complete |
| `golden/requests/` (46 exact `/api/chat` request JSONs) | complete: all 42 text requests + 4 image requests (`cat_describe`, `cat_count`, `cat_describe_think`, `chart_read`) |
| `golden/ollama_meta.json` | complete (version, trimmed `/api/show`, llama-server cmdline) |
| `golden/capture.log` | complete log of everything that ran (content previews truncated to 64 chars; no thinking text) |
| `golden/text_golden.json`, `golden/image_golden.json`, `golden/tokenizer_golden.json` | **missing** - the capture script wrote them only at the end and was killed first (it now checkpoints after every entry) |
| 3 remaining image cases (`chart_highest`, `shapes_count`, `shapes_list`) | not run |

To finish: copy `validation/` to Che and run `python3 scripts/capture.py` (see below).
On a quiet machine expect ~4-6 minutes; the interrupted run took ~13 minutes because
Che was under heavy compile load. Re-running overwrites `golden/` deterministically
(same prompts/settings); it is safe to delete `golden/requests` first.

## Layout

```
validation/
├── README.md
├── oracle.py                  # stdlib-only checker (Ollama replay or subprocess engine)
├── prompts/
│   ├── text_prompts.json      # 7 prompts x 6 modes (greedy, greedy_pure, sample; think on/off)
│   └── image_prompts.json     # 3 images, 7 cases
├── images/
│   ├── cat_couch.jpg          # COCO val2017 000000039769 (640x480, 173 KB)
│   ├── chart_sales.png        # generated: "SALES 2024", Q1=12 Q2=25 Q3=18 Q4=30 (640x480)
│   └── shapes.png             # generated: red circle, blue square, green triangle, yellow star (512x384)
├── golden/
│   ├── ollama_meta.json
│   ├── capture.log
│   └── requests/              # exact request bodies (images inline as base64)
└── scripts/
    ├── make_images.py         # pure-stdlib PNG writer + 5x7 bitmap font (no PIL/ImageMagick)
    └── capture.py             # regenerates golden/ from a live Ollama (run on Che)
```

## Prompts and modes

Text prompts (`prompts/text_prompts.json`), each run with `think=false` and `think=true`:

| id | category | what it tests | num_predict (no-think / think) |
|---|---|---|---|
| `factual_sky` | factual | one-word factual answer | 16 / 96 |
| `general_planets` | factual | two facts in one sentence | 48 / 128 |
| `math_bookstore` | math | 3 notebooks @ $4 + 5 pens @ $2 | 128 / 192 |
| `instruction_primes` | instruction | exactly three primes > 10, comma separated | 48 / 160 |
| `code_palindrome` | code | Python `is_palindrome(s)`, code only | 144 / 256 |
| `multilingual_zh` | multilingual | Simplified Chinese question | 80 / 160 |
| `long_summary` | long | ~490-token passage + "summarize in <=3 sentences" (rendered prompt 514/513 tokens, exceeds the 256-token sliding window) | 112 / 192 |

Modes per prompt (options are explicit in every request):

* `greedy` / `greedy_think` - `temperature=0, top_k=50, top_p=1.0, repeat_penalty=1.1, repeat_last_n=-1`, **run twice** for a determinism check. `check: exact`.
* `greedy_pure` / `greedy_pure_think` - same but `repeat_penalty=1.0`: pure argmax, no repetition penalty. `check: exact`.
* `sample` / `sample_think` - recommended sampling `temperature=0.1, top_k=50, top_p=1.0, repeat_penalty=1.1`, `seed=42` so Ollama replay is reproducible. `check: reference` (sampling cannot be an equality check for another engine).

Image cases (`prompts/image_prompts.json`, greedy think=false unless noted):

| id | image | question | num_predict |
|---|---|---|---|
| `cat_describe` (x2 determinism) | `cat_couch.jpg` | Describe this image in one or two sentences. | 80 |
| `cat_count` | `cat_couch.jpg` | How many cats are in the image? Answer with a single number. | 16 |
| `cat_describe_think` (think=true) | `cat_couch.jpg` | Describe this image in one or two sentences. | 160 |
| `chart_read` | `chart_sales.png` | Read the title and all labels with numbers from this chart. | 96 |
| `chart_highest` | `chart_sales.png` | Which quarter has the highest sales, and what is its value? | 48 |
| `shapes_count` | `shapes.png` | How many shapes are in this image? Answer with a single number. | 16 |
| `shapes_list` | `shapes.png` | List each shape and its color. | 96 |

## Oracle facts (see `../notes/oracle_report.md` for details)

* Ollama 0.40.21 uses its built-in Go `lfm3` renderer/parser, not a Jinja template:
  `/api/show` reports `template: "{{ .Prompt }}"`, `renderer: "lfm3"`, `parser: "lfm3"`.
  The prompt actually sent for a single user message is
  `<|startoftext|><|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n` followed by
  ` thinking` (think on) or ` thinking</think>` (think off). **No space** before ` thinking`.
* `_debug_render_only: true` on `/api/chat` returns the rendered prompt (and image count);
  every captured prompt was asserted equal to `render_lfm3()` in `capture.py`.
* Images: Ollama renders `[img-0]` before the text (leading media), then llama-server
  swaps it for image embeddings. The HF reference processor uses
  `<|vision_start|><|image|><|vision_end|>`. `cat_couch.jpg` (640x480) costs 300 image
  tokens: 322 `prompt_eval_count` - 22 text tokens (computed from `prompt_eval_plain`).
* `/api/tokenize` does not exist (404). Token IDs come from the `llama-server` child
  process that Ollama spawns (`/tokenize`, `/detokenize`, port discovered from `ps`).
  `capture.py` stores them in `tokenizer_golden.json` (not yet generated - run pending).
* Greedy quirk: `temperature=0` still runs the `penalties` sampler with the Modelfile
  default `repeat_penalty=1.1` and `repeat_last_n=-1` -> full 128000-token window.
  So "greedy" is argmax of penalty-adjusted logits; `greedy_pure` (repeat_penalty=1.0)
  is the true argmax. They produce different text (e.g. `math_bookstore`,
  `multilingual_zh`), so both are captured.
* EOS is `<|im_end|>` (id 124900); it is not included in `content`. `eval_count`
  counts generated tokens including the stop token.

## Reproducing / finishing the golden capture (on Che)

Prereqs: Ollama running with `lfm3-vl:2b`, Python 3 stdlib, internet for the COCO cat
(already committed in `images/`), `ps`/`journalctl` readable for the same user.

```bash
# 1. copy validation/ to Che (any directory works)
rsync -a --exclude golden brr.rs/validation/ 192.168.31.162:/tmp/valwork/validation/

# 2. run the capture on Che (Ollama must be idle; writes checkpointed golden files)
ssh 192.168.31.162 'cd /tmp/valwork/validation && python3 scripts/capture.py \
    --base-url http://127.0.0.1:11434 --model lfm3-vl:2b'

# 3. copy results back
scp -r 192.168.31.162:/tmp/valwork/validation/golden/. brr.rs/validation/golden/
scp 192.168.31.162:/tmp/valwork/validation/images/* brr.rs/validation/images/
```

`capture.py` options: `--no-llama-server` (skip tokenizer/template checks if the
llama-server port cannot be discovered), `--root DIR`, `--base-url`, `--model`.
`make_images.py --out DIR` regenerates the two synthetic PNGs (pure stdlib; the chart
uses a 5x7 bitmap font, the shapes image is flat polygons).

`tokenizer_golden.json` contains: special-token ids, 12 raw tokenizer samples with
per-token detokenized pieces, the full token-id sequence of every rendered prompt
(text and image variants), and `count_checks` comparing tokenizer counts with
`prompt_eval_count` (which matched on every captured run; e.g. `factual_sky` 27/26,
`math_bookstore` 59/58, `long_summary` 514/513).

## Running `oracle.py`

```bash
# replay golden requests against a live Ollama (sanity check of oracle / determinism)
python3 validation/oracle.py ollama --base-url http://127.0.0.1:11434 \
    --only math_bookstore --modes greedy,greedy_think
python3 validation/oracle.py ollama --check-tokenizer          # also compare token ids (needs local llama-server)

# run your engine CLI against golden data
python3 validation/oracle.py cmd --cmd './target/release/brr validate-one' \
    --tokenize-cmd './target/release/brr tokenize'

# print the environment oracle passes for selected cases, run nothing
python3 validation/oracle.py cmd --cmd true --print-env --only chart_read
```

Filters: `--only` (comma-separated substrings of `kind/id/mode`), `--kind text|image`,
`--modes greedy,greedy_think,...`. Other flags: `--no-check-thinking`, `--diff-lines N`,
`--verbose`, `--json-report FILE`, `--timeout SECONDS` (cmd), `--max-tokenizer-diffs N`.
Exit code 0 iff every `exact` entry (and every requested tokenizer check) passed.
`REF` entries (sampled modes) are informational and never fail the run.

### `cmd` mode engine contract

The command is run with `shell=True`, cwd = `validation/`, once per golden entry, with:

| env var | meaning |
|---|---|
| `BRR_CASE_ID`, `BRR_KIND`, `BRR_MODE`, `BRR_THINK` | e.g. `math_bookstore`, `text`, `greedy_think`, `1` |
| `BRR_IMAGE` | absolute image path for image cases, `""` for text |
| `BRR_PROMPT` | last user message text |
| `BRR_MESSAGES` | JSON array of `{role, content}` messages (no base64) |
| `BRR_RENDERED_PROMPT` | Ollama-rendered prompt (`[img-0]` for image cases) |
| `BRR_RENDERED_PROMPT_HF` | image cases: HF form with `<|vision_start|><|image|><|vision_end|>` |
| `BRR_PROMPT_FILE` | file containing `BRR_RENDERED_PROMPT` exactly (no added newline) |
| `BRR_REQUEST_FILE` | path to the exact Ollama `/api/chat` request JSON (images inline as base64) |
| `BRR_OPTIONS_JSON` and `BRR_TEMPERATURE`, `BRR_TOP_K`, `BRR_TOP_P`, `BRR_REPEAT_PENALTY`, `BRR_REPEAT_LAST_N`, `BRR_NUM_PREDICT`, `BRR_SEED` | resolved options |
| `BRR_OUTPUT_JSON=1` | hint that JSON stdout is welcome |

Stdout is either plain generated text (one trailing `\n` is stripped), or a JSON object:

```json
{"content": "...", "thinking": "...", "prompt_tokens": [124894, 124899, ...],
 "output_tokens": [123, ...], "prompt_eval_count": 59, "eval_count": 97, "done_reason": "stop"}
```

Only `content` is required; the rest enables extra checks: `prompt_tokens` is compared
element-by-element against the golden rendered prompt ids (text cases) or by length against
Ollama's `prompt_eval_count` (image cases, includes image tokens); `eval_count` must match
for exact entries. For `think=true`, `thinking` is compared too (disable with
`--no-check-thinking`); an empty/missing `thinking` fails when the golden thinking is non-empty.

Tokenizer command (`--tokenize-cmd`): text on stdin as UTF-8; stdout JSON
`{"tokens": [ints]}` (or a JSON int array, or whitespace/comma separated ints). It is
checked against all entries of `tokenizer_golden.json` (specials, samples, rendered
prompts, image prompt variants).

### Comparison semantics

* `check: exact` entries: `content` must equal golden `runs[0].content` byte-for-byte;
  on mismatch the first differing char index and a short unified diff are printed.
* `check: reference` entries (sampled): reported as `REF`, with identical/differs note.
* Missing golden files: `oracle.py` prints a clear message telling you to run
  `scripts/capture.py` (needs the pending capture described above).

## Caveats / open issues

* **Partial golden data**: response JSONs are not saved yet (see status table).
  `golden/capture.log` has all text runs and 4 image runs with 64-char previews.
* **Greedy is not always bit-reproducible on Ollama**: in the interrupted run, repeat
  greedy pairs differed for `instruction_primes` think=true (thinking only),
  `code_palindrome` think=true (thinking + content) and `long_summary` no-think
  (content); all other 11 repeated pairs matched exactly (including `cat_describe`).
  Re-run to compare; treat `greedy`/`greedy_think` golden as "Ollama's first greedy run"
  and use `greedy_pure` for clean argmax debugging. Likely cause: prompt-cache reuse
  changing prefill batch shapes / floating-point reduction order under CPU load.
* Long thinking runs often hit `num_predict` before `</think>` (`done_reason: "length"`,
  `content: ""`, everything in `thinking`); that is valid golden data but tests the
  thinking parser rather than the final answer.
* Wall-clock times in golden data are informational only (Che was compiling under load
  during capture).
