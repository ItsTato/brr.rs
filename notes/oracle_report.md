# Oracle report: Ollama 0.40.21 `lfm3-vl:2b` vs brr.rs validation

Status: **partial capture** (interrupted on request to free Ollama for benchmarks).
Full artifacts live in `validation/`; see `validation/README.md` for usage.
This file records what was learned about the oracle and what data was saved.

## 1. What is saved now

* `validation/prompts/text_prompts.json` - 7 prompts x 6 modes (greedy, greedy think,
  greedy_pure, greedy_pure think, sample, sample think).
* `validation/prompts/image_prompts.json` - 3 images, 7 cases.
* `validation/images/` - `cat_couch.jpg` (COCO val2017 000000039769, 640x480, 173 KB),
  `chart_sales.png` (640x480, "SALES 2024", Q1=12 Q2=25 Q3=18 Q4=30, y-axis 0..30),
  `shapes.png` (512x384, red circle, blue square, green triangle, yellow star).
  Synthetics generated on Che by `scripts/make_images.py` (stdlib only).
* `validation/golden/requests/` - 46 exact `/api/chat` request JSONs (42 text = 7x6,
  plus image `cat_describe`, `cat_count`, `cat_describe_think`, `chart_read`; images
  inlined as base64).
* `validation/golden/ollama_meta.json` - Ollama version, trimmed `/api/show`
  (renderer/parser/params/model_info, license + vocab arrays omitted), llama-server pid/port/cmdline.
* `validation/golden/capture.log` - full progress log: every run's `prompt_eval_count`,
  `eval_count`, `done_reason`, wall time, and first 64 chars of `content`
  (thinking text was never logged).
* **Missing**: `text_golden.json`, `image_golden.json`, `tokenizer_golden.json`
  (capture wrote them only at the end; process was killed ~20 s before finishing),
  and the last 3 image cases (`chart_highest`, `shapes_count`, `shapes_list`).
  `scripts/capture.py` now checkpoints `text_golden.json` / `image_golden.json` after
  every entry; a re-run on an idle machine should take ~4-6 min (the logged run took
  ~13 min because Che was compiling under load average ~20).

## 2. Oracle identity

* Ollama `0.40.21`; model `lfm3-vl:2b`, digest `00ca45bf...`, parent `LFM3-VL-2B-Q4_K_M.gguf`,
  runner `llamacpp` (llama-server 1.1.0-dev, build 1, commit 59b716523).
* Service env: `OLLAMA_CONTEXT_LENGTH=131072`, `OLLAMA_KEEP_ALIVE=-1`, host `0.0.0.0:11434`.
  Runner loads with `-c 128000 -np 1 --no-jinja --chat-template chatml --mmproj <BF16> --flash-attn auto -b 2048 -ub 2048 --log-verbosity 4`.
* Modelfile capabilities: `completion, vision, tools, thinking`; default params
  `temperature=0.1, top_k=50, top_p=1, repeat_penalty=1.1, repeat_last_n=-1`.
* `/api/show`: `template: "{{ .Prompt }}"` (stub), `renderer: "lfm3"`, `parser: "lfm3"`.
  Ollama uses a built-in Go renderer/parser (source in ollama v0.40.21:
  `model/renderers/lfm3.go`, `model/parsers/lfm3.go`), not the HF jinja at runtime.
  The HF-style `reference/chat_template.jinja` agrees on the trailing tag bytes for
  simple messages.

## 3. Exact chat template / prompt

For our cases (system optional, then user turn), Ollama renders:

```
<|startoftext|><|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n [think-open]
```

where `[think-open]` is the 1-token string ` thinking` (id 124901) when `think=true`,
or ` thinking` + `</think>` (ids 124901, 124902) when `think=false`.
**There is no space before either tag** (the GGUF vocab spells the specials without a
leading space even though detokenized normal text `" thinking"` tokenizes to 6416).

* Verified against Ollama itself: `_debug_render_only: true` on `/api/chat` returns
  `_debug_info.rendered_template`; `capture.py` asserts equality with `render_lfm3()`
  for every prompt and both think settings. Examples:
  * "Hi", think=false -> `<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n thinking</think>` (82 bytes)
  * "Hi", think=true  -> `...<|im_start|>assistant\n thinking` (74 bytes)
  * image case -> `<|startoftext|><|im_start|>user\n[img-0]Describe this image...<|im_end|>\n<|im_start|>assistant\n thinking` (Ollama marker `[img-0]`; `_debug_info.image_count=1`).
* Empirical check: `/api/generate` with `raw: true` and the hand-rendered prompt
  matches `/api/chat` exactly (content + thinking + counts) for 6 checks
  (`factual_sky`, `math_bookstore`, `multilingual_zh` x think false/true), e.g.
  `factual_sky` think=false both return `Blue`, `prompt_eval_count=27, eval_count=2`.
  So `/api/chat` is equivalent to feeding the rendered prompt raw (plus parser).
* `/api/generate` non-raw wraps the prompt in the template too; `raw: true` is the
  only bypass. `/api/chat` has no raw switch.

## 4. Tokenization

* `/api/tokenize` is **404** in this Ollama build. Token IDs come from Ollama's
  `llama-server` child on `127.0.0.1:<port>` (`/tokenize`, `/detokenize`), port found
  from `ps`. Vocab 128000, gpt2 BPE pre=`lfm2`, no auto-BOS.
* Special ids (llama-server `/tokenize` + `/detokenize`):
  * `<|startoftext|>` = 124894, `<|im_start|>` = 124899, `<|im_end|>` = 124900 (EOS)
  * ` thinking` = 124901, `</think>` = 124902
  * `<|vision_start|>` = 125009, `<|image|>` = 125030, `<|vision_end|>` = 125010
* Sample tokenizations: `"Hello world"` -> `[35808, 1530]`; `café naïve` ->
  `[75, 1804, 359, 1615, 6337, 623]`; `你好世界` -> `[11253, 5899, 10869]`.
  Full rendered prompt for "What is 17 * 23? Answer with the number only.":
  think=false 25 tokens ending `[124900, 207, 124899, 63514, 207, 124901, 124902]`,
  think=true 24 tokens ending `..., 124901]` (`\n`=207, `assistant`=63514).
* Tokenizer count == `prompt_eval_count` for every captured run, e.g.
  `factual_sky` 27/26, `general_planets` 33/32, `math_bookstore` 59/58,
  `instruction_primes` 29/28, `code_palindrome` 44/43, `multilingual_zh` 24/23,
  `long_summary` 514/513 (rendered prompt; the passage itself ~490 tokens, inside the 400-800 target).
* Images: 640x480 `cat_couch.jpg` costs **300 image tokens** = (640/16)*(480/16)/4
  with `patch_size=16, merge_size=2, temporal_patch_size=2`; `prompt_eval_count`:
  `cat_describe` 322 (=22 text + 300), `cat_describe_think` 321 (1 fewer text token),
  `cat_count` 327, `chart_read` 325. The GGUF image marker is `[img-0]` in the
  rendered prompt and is replaced by llama-server mtmd embeddings. `tokenizer_golden.json`
  (pending capture) stores token ids for all rendered prompts and image variants.

## 5. Greedy / sampling behavior and quirks

* **Repetition penalty is active even at temperature 0.** The llama-server sampler
  chain is `logits -> penalties -> ... -> top-k -> ... -> top-p -> min-p -> xtc -> temp-ext -> greedy`
  with `repeat_last_n=128000, repeat_penalty=1.1` (Modelfile defaults) and `temp=0`.
  So Ollama "greedy" = argmax of penalty-adjusted logits over the whole context.
  Confirmed by comparing with `repeat_penalty=1.0` (`greedy_pure`):
  * `math_bookstore` no-think: greedy 1.1 -> "To find the total cost:\n1. Calculate..." (97 tok, stop);
    pure 1.0 -> "To find the total cost, we calculate..." (128 tok, length).
  * `multilingual_zh`: greedy "天空看起来蓝是因为..." vs pure "天空是蓝色的，因为阳光...".
  * `general_planets` pure gives a different 21-token sentence vs greedy 17-token.
  Capture both; use `greedy_pure` (temp 0, repeat_penalty 1.0) for clean argmax debugging
  and `greedy` for Ollama parity.
* **Recommended sampling** (temp 0.1, top_k 50, top_p 1.0, repeat_penalty 1.1) with
  `seed=42` is captured as reference-only. Without a seed it is non-deterministic across runs.
* **Greedy determinism**: 11 of 14 repeated greedy pairs matched exactly. Mismatches in
  this run (same request twice, identical `prompt_eval_count`/`eval_count`):
  * `instruction_primes` greedy_think: content equal (`""` at length 160), thinking differed.
  * `code_palindrome` greedy_think: thinking differed and content differed (run1 ended
    with a partial code block, run2 content `""`), both at length 256.
  * `long_summary` greedy: content differed within 112 generated tokens (first 64 chars
    identical), both `done_reason=length`.
  The matching pairs included all short no-think prompts, both long running lengths for
  `factual_sky`/`math_bookstore`/`multilingual_zh`, and image `cat_describe` (twice identical).
  Likely cause: prompt-cache reuse (2nd run has `prompt_eval_cached_count>0` and different
  prefill batching) plus CPU float reduction order under load; not checked further.
  Treat exact-match checks on long generations as best-effort and re-run capture on an
  idle machine to see how many mismatches persist.
* **Thinking parser**: with `think=true`, text before `</think>` is returned in
  `message.thinking` (not in `content`). Long think runs often hit `num_predict` while
  still inside thinking: `done_reason="length"`, `content=""`, all text in `thinking`
  (e.g. `general_planets`, `math_bookstore`, `long_summary`, `cat_describe_think`).
  `factual_sky` greedy_think finished at ev=92/stop with thinking + content `Blue`.
  `/api/generate` raw returns raw text without splitting (response == thinking+content
  in checked cases).
* **EOS / stop**: generation stops on `<|im_end|>` (124900); it is stripped from content.
  `eval_count` includes generated tokens; e.g. "Blue" ev=2 (token + EOS), "2" ev=2.
  `done_reason` is `stop` for EOS or `length` for `num_predict`.
* **Image answers observed**: `cat_describe` -> "Two cats are sleeping on a pink blanket
  with two remote controls. The cat on the left is wearing a green collar." (25 tok, stop, twice identical);
  `cat_count` -> "2"; `cat_describe_think` -> length at 160 inside thinking, content "";
  `chart_read` -> starts "The title of the chart is Sales 2024. The labels on the x-axis a..." (51 tok, stop).

## 6. Suggested next steps

1. On an idle Che, finish capture (`validation/scripts/capture.py`, ~4-6 min): produces
   the three golden JSONs with checkpointing; verify which greedy pairs still mismatch.
2. Wire the engine CLI to the `oracle.py cmd` env contract (or a thin wrapper script) and
   start with `--modes greedy_pure,greedy_pure_think --kind text` for template/tokenizer
   correctness (compare `prompt_tokens` first, then `content`), then `greedy`, then images.
3. If `greedy` (rp=1.1) mismatches while `greedy_pure` matches, the engine's repetition
   penalty (range=whole context, applied to prompt+generated tokens) is the first suspect.
