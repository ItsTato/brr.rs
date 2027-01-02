//! LFM3-VL chat prompt rendering (ChatML).
//!
//! This module is a faithful, byte-for-byte port of the checkpoint
//! `chat_template.jinja` (LiquidAI/LFM3-VL-2B) restricted to what a
//! [`ChatMessage`] can express: a `role` and plain-text `content`.
//!
//! # What the template produces
//!
//! ```text
//! <|startoftext|>                          BOS_TOKEN
//! <|im_start|>system\n{sys}<|im_end|>\n    only if the first message is a non-empty system message
//! <|im_start|>user\n{user}<|im_end|>\n
//! <|im_start|>assistant\n{asst}<|im_end|>\n
//! ...
//! <|im_start|>assistant\n + THINK_OPEN     generation prompt, thinking on
//! <|im_start|>assistant\n + THINK_EMPTY    generation prompt, thinking off
//! ```
//!
//! [`THINK_OPEN`] is the opening reasoning tag, [`THINK_CLOSE`] the closing
//! tag, and [`THINK_EMPTY`] the empty closed block (`THINK_OPEN` immediately
//! followed by `THINK_CLOSE`).
//!
//! Details that matter and are reproduced exactly:
//!
//! * The output always starts with [`BOS_TOKEN`] (`<|startoftext|>`).
//! * **There is no implicit system prompt.** The Jinja template contains no
//!   default system text: if the first message is not a `system` message, no
//!   `system` block is emitted at all. The LFM3-VL model card and Liquid's
//!   docs pass [`DEFAULT_SYSTEM_PROMPT`] explicitly as the first message, so
//!   this module exposes it as a constant plus the convenience helpers
//!   [`with_default_system`] and [`render_chat_with_default_system`].
//! * Only a *leading* `system` message is special: it is hoisted into the
//!   system block when its content is non-empty, and dropped even when its
//!   content is empty. A `system` message anywhere else renders generically
//!   (`<|im_start|>system\n{content}<|im_end|>\n`), exactly like the template.
//!   An empty leading system message produces no system block.
//! * No escaping or rewriting is applied to `content`: `<|image|>`,
//!   `<|vision_start|>`, literal `<|im_end|>` etc. pass through untouched.
//!   Image placeholders are the caller's responsibility: either pre-expand
//!   them yourself with [`VISION_IMAGE`], or call
//!   [`expand_media_placeholders`] (converts bare `<|image|>` / `<|video|>`
//!   markers into `<|vision_start|><|image|><|vision_end|>` and the video
//!   equivalent, leaving already-expanded markers alone).
//! * Assistant turns implement the template's thinking logic:
//!   - `keep_thinking = preserve_thinking || assistant_index > last_user_index`
//!     (the index is among the messages after the leading system message).
//!     Reasoning in assistant turns at or before the latest user turn is
//!     dropped unless `preserve_thinking` is set.
//!   - With `keep_thinking == false` the content is cut after the **last**
//!     [`THINK_CLOSE`] and the tail is trimmed; [`THINK_EMPTY`] is then put in
//!     front of the trimmed tail.
//!   - With `keep_thinking == true`, content that contains no [`THINK_CLOSE`]
//!     gets [`THINK_EMPTY`] in front; content that already contains one is
//!     kept as-is (so it must carry its own [`THINK_OPEN`] if the reasoning
//!     should be shown; see below).
//!   - The generation-prompt prefill ([`THINK_OPEN`] when thinking is on,
//!     [`THINK_EMPTY`] when off) is emitted outside the recorded assistant
//!     content: if the content starts with the prefill, the prefill is
//!     stripped from the content and emitted once.
//! * The generation prompt is `<|im_start|>assistant\n` followed by
//!   [`THINK_OPEN`] (thinking on) or [`THINK_EMPTY`] (thinking off), with
//!   **no trailing newline** after it.
//! * `tool` messages are wrapped as
//!   `<tool_response>\n{content}\n</tool_response>` unless the content
//!   already contains `<tool_response>`, in which case it is emitted verbatim.
//!   (Because [`ChatMessage`] has no `tool_call_id` or `additional_tools`, the
//!   template's merging of consecutive tool messages with the same
//!   `tool_call_id` cannot apply: every tool message renders as its own block.
//!   The template itself does not merge tool messages that lack
//!   `tool_call_id` either.)
//!
//! # Storing assistant history with reasoning
//!
//! The template accepts reasoning either in separate `thinking` / `reasoning` /
//! `reasoning_content` fields or inline in `content`. [`ChatMessage`] has only
//! `content`, so reasoning is carried inline, which the template supports
//! through its [`THINK_OPEN`] / [`THINK_CLOSE`] markers:
//!
//! * Thinking-enabled generation returns raw text of the form
//!   `{reasoning}\n{answer}`: the reasoning, then [`THINK_CLOSE`], then the
//!   answer (the prompt supplied `THINK_OPEN` already). Store it with the
//!   opening tag: `content = THINK_OPEN + raw`. Re-rendering then reproduces
//!   `THINK_OPEN + reasoning + THINK_CLOSE + answer` when the reasoning is
//!   kept, and `THINK_EMPTY + answer` when it is stripped.
//! * A plain answer with no think markers (e.g. from a thinking-disabled
//!   generation) needs no decoration: the template renders it in history as
//!   `THINK_EMPTY + answer`.
//!
//! # Template features outside this port
//!
//! `tools`, structured content parts (images/videos/text mappings),
//! `tool_calls`, `additional_tools`, `tool_references`, separate
//! `thinking`/`reasoning` fields and the internal
//! `CONTINUE_FINAL_MESSAGE_TAG` handling (a no-op for messages without
//! `tool_calls`) are not representable with a two-field [`ChatMessage`]. For
//! plain-text conversations without tool calling this port produces the same
//! bytes as the Jinja template; the test module contains golden outputs
//! rendered from `reference/chat_template.jinja` with Jinja2.
//!
//! # Errors
//!
//! [`render_chat`] returns `Err` when a message has a role other than
//! `system`, `user`, `assistant` or `tool`. Everything else is infallible.

/// Beginning-of-sequence token that opens every prompt (`bos_token`).
pub const BOS_TOKEN: &str = "<|startoftext|>";
/// ChatML message start marker.
pub const IM_START: &str = "<|im_start|>";
/// ChatML message end marker (`eos_token` in `tokenizer_config.json`).
pub const IM_END: &str = "<|im_end|>";
/// Opening reasoning tag.
pub const THINK_OPEN: &str = "\x3cthink>";
/// Closing reasoning tag.
pub const THINK_CLOSE: &str = "</think>";
/// Empty, closed reasoning block (`THINK_OPEN` followed by `THINK_CLOSE`).
pub const THINK_EMPTY: &str = "\x3cthink>\x3c/think>";
/// Bare image placeholder (replaced by image tokens by the vision processor).
pub const IMAGE_TOKEN: &str = "<|image|>";
/// Bare video placeholder.
pub const VIDEO_TOKEN: &str = "<|video|>";
/// Start of a vision span.
pub const VISION_START: &str = "<|vision_start|>";
/// End of a vision span.
pub const VISION_END: &str = "<|vision_end|>";
/// Expanded image span emitted by the template for an image content part.
pub const VISION_IMAGE: &str = "<|vision_start|><|image|><|vision_end|>";
/// Expanded video span emitted by the template for a video content part.
pub const VISION_VIDEO: &str = "<|vision_start|><|video|><|vision_end|>";
/// System prompt recommended by the LFM3-VL model card and Liquid docs.
///
/// Note: this exact string is **not** inserted by `chat_template.jinja`; pass
/// it as the first message (or use [`with_default_system`] /
/// [`render_chat_with_default_system`]) to obtain the model-card prompt.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant trained by Liquid AI.";

/// One plain-text chat message.
///
/// `role` must be one of `system`, `user`, `assistant`, `tool` (checked by
/// [`render_chat`]). `content` is passed through verbatim; it may contain
/// special-token text such as `<|vision_start|><|image|><|vision_end|>` that
/// the caller already expanded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    /// Build a message from any string-like role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    /// A `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// A `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// An `assistant` message (reasoning, if any, goes inline in `content`).
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// A `tool` message (tool result text).
    pub fn tool(content: impl Into<String>) -> Self {
        Self::new("tool", content)
    }
}

/// Rendering options.
///
/// [`ChatOptions::default`] mirrors the Jinja template's own defaults:
/// `add_generation_prompt = false`, `enable_thinking = true`,
/// `preserve_thinking = false`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatOptions {
    /// Append `<|im_start|>assistant\n` (+ think prefill) after the messages.
    pub add_generation_prompt: bool,
    /// `true`: generation prompt ends with [`THINK_OPEN`] (reasoning enabled).
    /// `false`: it ends with [`THINK_EMPTY`] (reasoning disabled).
    pub enable_thinking: bool,
    /// Keep reasoning from assistant turns at or before the latest user turn.
    /// Reasoning after the latest user turn is always kept.
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions {
            add_generation_prompt: false,
            enable_thinking: true,
            preserve_thinking: false,
        }
    }
}

impl ChatOptions {
    /// Defaults plus `add_generation_prompt = true` (thinking on, no
    /// preservation of older reasoning).
    pub fn generation() -> Self {
        ChatOptions {
            add_generation_prompt: true,
            ..ChatOptions::default()
        }
    }
}

/// Roles accepted by [`render_chat`].
const ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

fn validate_messages(messages: &[ChatMessage]) -> Result<(), String> {
    for (i, m) in messages.iter().enumerate() {
        if !ROLES.contains(&m.role.as_str()) {
            return Err(format!(
                "chat message {i}: invalid role {:?} (expected one of \"system\", \"user\", \"assistant\", \"tool\")",
                m.role
            ));
        }
    }
    Ok(())
}

/// Render `messages` into the LFM3-VL ChatML prompt, matching
/// `chat_template.jinja` byte for byte.
///
/// Returns an error if any message has a role outside
/// `system` / `user` / `assistant` / `tool`.
///
/// The output always starts with [`BOS_TOKEN`]. No system prompt is added
/// implicitly: include a `ChatMessage::system(DEFAULT_SYSTEM_PROMPT)` first
/// (or call [`render_chat_with_default_system`]) for the prompt shown on the
/// model card. See the [module documentation](self) for the exact rules.
pub fn render_chat(messages: &[ChatMessage], opts: &ChatOptions) -> Result<String, String> {
    validate_messages(messages)?;

    let mut out = String::with_capacity(
        32 + messages
            .iter()
            .map(|m| m.role.len() + m.content.len() + 32)
            .sum::<usize>(),
    );
    out.push_str(BOS_TOKEN);

    // 1. Hoist a leading system message (if any) into the system block. The
    //    message is removed from the conversation loop even when empty.
    let (system_prompt, rest): (&str, &[ChatMessage]) = match messages.first() {
        Some(first) if first.role == "system" => (first.content.as_str(), &messages[1..]),
        _ => ("", messages),
    };
    if !system_prompt.is_empty() {
        out.push_str(IM_START);
        out.push_str("system\n");
        out.push_str(system_prompt);
        out.push_str(IM_END);
        out.push('\n');
    }

    // 2. Index of the last user turn in `rest`, -1 when there is none. This is
    //    the template's `ns.last_user_index`.
    let mut last_user_index: isize = -1;
    for (i, m) in rest.iter().enumerate() {
        if m.role == "user" {
            last_user_index = i as isize;
        }
    }

    // 3. Render every remaining message.
    for (i, m) in rest.iter().enumerate() {
        out.push_str(IM_START);
        out.push_str(&m.role);
        out.push('\n');

        match m.role.as_str() {
            "assistant" => {
                // Keep reasoning from the latest assistant turn (after the
                // last user message) or from every turn when asked to.
                let keep_thinking =
                    opts.preserve_thinking || (i as isize) > last_user_index;
                let original = m.content.as_str();
                // The template's `content` variable. parse_content() is the
                // identity on strings; an empty string never enters it.
                let mut content = original.to_owned();

                if !keep_thinking {
                    // Drop reasoning like the template: split on THINK_CLOSE
                    // and keep the last piece, trimmed.
                    if let Some(pos) = content.rfind(THINK_CLOSE) {
                        let tail = content[pos + THINK_CLOSE.len()..].to_owned();
                        content = tail.trim().to_owned();
                    }
                    content.insert_str(0, THINK_EMPTY);
                }
                // No separate `thinking` / `reasoning` field exists on
                // ChatMessage, so the template's "thinking is defined" branch
                // never applies. Its fallback adds an empty think block when
                // the kept content has no closing tag.
                if keep_thinking && !original.contains(THINK_CLOSE) {
                    content.insert_str(0, THINK_EMPTY);
                }

                // Prefill handling: `prefill` is THINK_EMPTY only when
                // thinking is disabled and the content starts with a closed
                // empty think block; otherwise it is THINK_OPEN. If content
                // starts with the prefill, the prefill is emitted once here
                // and stripped from the content.
                let prefill = if !opts.enable_thinking && content.starts_with(THINK_EMPTY) {
                    THINK_EMPTY
                } else {
                    THINK_OPEN
                };
                if let Some(tail) = content.strip_prefix(prefill) {
                    out.push_str(prefill);
                    out.push_str(tail);
                } else {
                    out.push_str(&content);
                }

                out.push_str(IM_END);
                out.push('\n');
            }
            "tool" => {
                // render_tool_response() for plain string content.
                let wrapped = !m.content.contains("<tool_response>");
                if wrapped {
                    out.push_str("<tool_response>\n");
                }
                out.push_str(&m.content);
                if wrapped {
                    out.push_str("\n</tool_response>");
                }
                out.push_str(IM_END);
                out.push('\n');
            }
            // "user" and any non-leading "system" message: the template's
            // generic `else` branch.
            _ => {
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                }
                out.push_str(IM_END);
                out.push('\n');
            }
        }
    }

    // 4. Generation prompt. Note: no trailing newline after the think prefill.
    if opts.add_generation_prompt {
        out.push_str(IM_START);
        out.push_str("assistant\n");
        out.push_str(if opts.enable_thinking {
            THINK_OPEN
        } else {
            THINK_EMPTY
        });
    }

    Ok(out)
}

/// Return `messages` with a system prompt guaranteed in front.
///
/// * If the first message is a `system` message with non-empty content, the
///   messages are returned unchanged.
/// * If the first message is a `system` message with empty content (which the
///   template would silently drop), its content is replaced with
///   [`DEFAULT_SYSTEM_PROMPT`].
/// * Otherwise [`ChatMessage::system(DEFAULT_SYSTEM_PROMPT)`] is inserted as
///   the first message.
///
/// `render_chat(&with_default_system(m), opts)` is equivalent to
/// `render_chat_with_default_system(m, opts)`.
pub fn with_default_system(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = messages.to_vec();
    match out.first_mut() {
        Some(first) if first.role == "system" => {
            if first.content.is_empty() {
                first.content = DEFAULT_SYSTEM_PROMPT.to_owned();
            }
        }
        _ => out.insert(0, ChatMessage::system(DEFAULT_SYSTEM_PROMPT)),
    }
    out
}

/// Render with the LFM3 default system prompt guaranteed: identical to
/// [`render_chat`] except that [`with_default_system`] is applied first.
///
/// Use this when you want the prompt shown on the LFM3-VL model card
/// (`<|startoftext|><|im_start|>system\nYou are a helpful assistant trained
/// by Liquid AI.<|im_end|>\n...`) even if the caller did not supply a system
/// message. [`render_chat`] itself never inserts a system prompt.
pub fn render_chat_with_default_system(
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, String> {
    validate_messages(messages)?;
    let with_system = with_default_system(messages);
    render_chat(&with_system, opts)
}

/// Expand bare `<|image|>` and `<|video|>` markers into the full vision spans
/// the template emits for image/video content parts.
///
/// `<|image|>` becomes [`VISION_IMAGE`] and `<|video|>` becomes
/// [`VISION_VIDEO`], unless the marker is already wrapped in
/// `<|vision_start|>...<|vision_end|>` (so the function is idempotent). Text
/// without markers is returned unchanged. [`render_chat`] does not call this;
/// it passes content through as-is.
pub fn expand_media_placeholders(text: &str) -> String {
    fn expand_one(text: &str, token: &str, wrapped: &str) -> String {
        if !text.contains(token) {
            return text.to_owned();
        }
        let mut out = String::with_capacity(text.len() + 24);
        let mut i = 0usize;
        while let Some(rel) = text[i..].find(token) {
            let pos = i + rel;
            out.push_str(&text[i..pos]);
            let after = pos + token.len();
            let already_wrapped = text[..pos].ends_with(VISION_START)
                && text[after..].starts_with(VISION_END);
            out.push_str(if already_wrapped { token } else { wrapped });
            i = after;
        }
        out.push_str(&text[i..]);
        out
    }
    let step = expand_one(text, IMAGE_TOKEN, VISION_IMAGE);
    expand_one(&step, VIDEO_TOKEN, VISION_VIDEO)
}

/// Split model output into `(reasoning, answer)` at the first [`THINK_CLOSE`].
///
/// * If a closing tag is present, `reasoning` is everything before it with an
///   optional leading ` thinking` removed, and `answer` is everything after
///   it. Both are trimmed of surrounding whitespace.
/// * If no closing tag is present, `reasoning` is empty and `answer` is the
///   text with an optional leading ` thinking` removed and surrounding
///   whitespace trimmed (a truncated reasoning trace is indistinguishable
///   from an answer, so it is returned as the answer).
///
/// This is a display/parsing helper for generated text; it does not affect
/// [`render_chat`], which follows the template's own (different) rules: the
/// template strips at the *last* closing tag and keeps whitespace.
///
/// ```
/// # use brr::chat::{split_thinking, THINK_CLOSE};
/// let text = format!("1 + 1 = 2.\n\n{THINK_CLOSE}2");
/// let (thinking, answer) = split_thinking(&text);
/// assert_eq!(thinking, "1 + 1 = 2.");
/// assert_eq!(answer, "2");
/// ```
pub fn split_thinking(text: &str) -> (String, String) {
    match text.find(THINK_CLOSE) {
        Some(pos) => {
            let mut thinking = &text[..pos];
            if let Some(rest) = thinking.strip_prefix(THINK_OPEN) {
                thinking = rest;
            }
            let answer = &text[pos + THINK_CLOSE.len()..];
            (thinking.trim().to_owned(), answer.trim().to_owned())
        }
        None => {
            let answer = text.strip_prefix(THINK_OPEN).unwrap_or(text);
            (String::new(), answer.trim().to_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------ constants

    #[test]
    fn constants_have_expected_values() {
        assert_eq!(BOS_TOKEN, "<|startoftext|>");
        assert_eq!(IM_START, "<|im_start|>");
        assert_eq!(IM_END, "<|im_end|>");
        assert_eq!(THINK_OPEN, "\x3cthink>");
        assert_eq!(THINK_CLOSE, "\x3c/think>");
        assert_eq!(THINK_EMPTY, "\x3cthink>\x3c/think>");
        assert_eq!(THINK_EMPTY, format!("{THINK_OPEN}{THINK_CLOSE}"));
        assert_eq!(DEFAULT_SYSTEM_PROMPT, "You are a helpful assistant trained by Liquid AI.");
        assert_eq!(VISION_START, "<|vision_start|>");
        assert_eq!(VISION_END, "<|vision_end|>");
        assert_eq!(IMAGE_TOKEN, "<|image|>");
        assert_eq!(VIDEO_TOKEN, "<|video|>");
        assert_eq!(VISION_IMAGE, "<|vision_start|><|image|><|vision_end|>");
        assert_eq!(VISION_VIDEO, "<|vision_start|><|video|><|vision_end|>");
    }

    #[test]
    fn message_constructors() {
        assert_eq!(ChatMessage::new("user", "hi"), ChatMessage { role: "user".into(), content: "hi".into() });
        assert_eq!(ChatMessage::system("s").role, "system");
        assert_eq!(ChatMessage::user("u").role, "user");
        assert_eq!(ChatMessage::assistant("a").role, "assistant");
        assert_eq!(ChatMessage::tool("t").role, "tool");
        assert_eq!(ChatMessage::user("u").content, "u");
        // Owned Strings work as well as &str.
        let owned = String::from("hello");
        assert_eq!(ChatMessage::assistant(owned.clone()).content, owned);
    }

    #[test]
    fn options_defaults_match_template_defaults() {
        let d = ChatOptions::default();
        assert!(!d.add_generation_prompt);
        assert!(d.enable_thinking);
        assert!(!d.preserve_thinking);
        let g = ChatOptions::generation();
        assert!(g.add_generation_prompt);
        assert!(g.enable_thinking);
        assert!(!g.preserve_thinking);
    }

    // ------------------------------------------------------------ exact prompts

    #[test]
    fn empty_messages() {
        let o = ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false };
        assert_eq!(render_chat(&[], &o).unwrap(), BOS_TOKEN);
        let got = render_chat(&[], &ChatOptions::generation()).unwrap();
        assert_eq!(got, [BOS_TOKEN, "<|im_start|>assistant\n", THINK_OPEN].concat());

        // Thinking off with no messages: generation prompt ends with the empty block.
        let o = ChatOptions { add_generation_prompt: true, enable_thinking: false, preserve_thinking: false };
        assert_eq!(
            render_chat(&[], &o).unwrap(),
            [BOS_TOKEN, "<|im_start|>assistant\n", THINK_EMPTY].concat()
        );
    }

    #[test]
    fn minimal_user_prompt_has_no_implicit_system_message() {
        // Confirmed against Jinja: with no leading system message the template
        // emits NO system block at all (the default system prompt on the model
        // card is passed explicitly by the caller).
        let messages = [ChatMessage::user("Hello")];
        let got = render_chat(&messages, &ChatOptions::generation()).unwrap();
        let expected = [
            BOS_TOKEN,
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(got, expected);
        assert!(!got.contains("system"));
        // The thinking prompt ends with " thinking" and NO trailing newline.
        assert!(got.ends_with("<|im_start|>assistant\n\x3cthink>"));
        assert!(!got.ends_with('\n'));
    }

    #[test]
    fn system_user_generation_prompt_thinking_on_off() {
        let messages = [ChatMessage::system(DEFAULT_SYSTEM_PROMPT), ChatMessage::user("Hello")];

        let on = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: true, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        let expected_on = [
            BOS_TOKEN,
            "<|im_start|>system\n",
            DEFAULT_SYSTEM_PROMPT,
            "<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(on, expected_on);
        assert!(on.starts_with("<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n"));
        assert!(on.ends_with("<|im_start|>assistant\n\x3cthink>"));
        assert!(!on.ends_with('\n'));

        let off = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: true, enable_thinking: false, preserve_thinking: false },
        )
        .unwrap();
        let expected_off = [
            BOS_TOKEN,
            "<|im_start|>system\n",
            DEFAULT_SYSTEM_PROMPT,
            "<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_EMPTY,
        ]
        .concat();
        assert_eq!(off, expected_off);
        assert!(off.ends_with("<|im_start|>assistant\n\x3cthink>\x3c/think>"));
        assert!(!off.ends_with('\n'));
        assert_eq!(on.strip_suffix(THINK_OPEN), off.strip_suffix(THINK_EMPTY));
    }

    #[test]
    fn generation_prompt_is_optional() {
        let messages = [ChatMessage::system(DEFAULT_SYSTEM_PROMPT), ChatMessage::user("Hello")];
        for enable in [true, false] {
            let got = render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: enable, preserve_thinking: false },
            )
            .unwrap();
            let expected = [
                BOS_TOKEN,
                "<|im_start|>system\n",
                DEFAULT_SYSTEM_PROMPT,
                "<|im_end|>\n",
                "<|im_start|>user\nHello<|im_end|>\n",
            ]
            .concat();
            assert_eq!(got, expected);
            assert!(got.ends_with("<|im_end|>\n"));
            assert!(!got.contains("<|im_start|>assistant"));
        }
    }

    #[test]
    fn multi_turn_reasoning_strip_and_keep_exact() {
        let messages = [
            ChatMessage::system(DEFAULT_SYSTEM_PROMPT),
            ChatMessage::user("What is 2+2?"),
            ChatMessage::assistant(format!("{THINK_OPEN}2 + 2 = 4.{THINK_CLOSE}4")),
            ChatMessage::user("And times 3?"),
        ];

        // Default preservation: old reasoning is replaced by an empty block.
        let stripped = render_chat(&messages, &ChatOptions::generation()).unwrap();
        let expected_stripped = [
            BOS_TOKEN,
            "<|im_start|>system\n",
            DEFAULT_SYSTEM_PROMPT,
            "<|im_end|>\n",
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_EMPTY,
            "4<|im_end|>\n",
            "<|im_start|>user\nAnd times 3?<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(stripped, expected_stripped);

        // preserve_thinking: old reasoning is kept verbatim.
        let kept = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: true, enable_thinking: true, preserve_thinking: true },
        )
        .unwrap();
        let expected_kept = [
            BOS_TOKEN,
            "<|im_start|>system\n",
            DEFAULT_SYSTEM_PROMPT,
            "<|im_end|>\n",
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
            "2 + 2 = 4.",
            THINK_CLOSE,
            "4<|im_end|>\n",
            "<|im_start|>user\nAnd times 3?<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(kept, expected_kept);

        // Thinking off changes only the final generation-prompt prefill.
        let off = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: true, enable_thinking: false, preserve_thinking: false },
        )
        .unwrap();
        assert_eq!(off.strip_suffix(THINK_EMPTY), stripped.strip_suffix(THINK_OPEN));
    }

    #[test]
    fn plain_assistant_history_gets_empty_think_block() {
        let messages = [
            ChatMessage::system(DEFAULT_SYSTEM_PROMPT),
            ChatMessage::user("Hi"),
            ChatMessage::assistant("Hello! How can I help?"),
            ChatMessage::user("What is 2+2?"),
        ];
        let got = render_chat(&messages, &ChatOptions::generation()).unwrap();
        assert!(got.contains(&format!(
            "<|im_start|>assistant\n{THINK_EMPTY}Hello! How can I help?<|im_end|>\n"
        )));
        // Also when the plain assistant message is the newest turn (index > last_user).
        let messages = [ChatMessage::user("Hi"), ChatMessage::assistant("Hello!")];
        let got = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        assert!(got.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}Hello!<|im_end|>\n")));
        // Thinking off renders the same assistant block.
        let off = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: false, preserve_thinking: false },
        )
        .unwrap();
        assert_eq!(got, off);
    }

    // -------------------------------------------------- assistant edge cases

    #[test]
    fn strip_uses_last_close_tag_and_trims() {
        let content = format!("a{THINK_CLOSE}b{THINK_CLOSE}c");
        let messages = [
            ChatMessage::user("q1"),
            ChatMessage::assistant(content.clone()),
            ChatMessage::user("q2"),
        ];
        let strip = |preserve| {
            render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: preserve },
            )
            .unwrap()
        };
        let out = strip(false);
        assert!(out.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}c<|im_end|>\n")));
        // Kept: content already has a closing tag, so it is passed through raw.
        let out = strip(true);
        assert!(out.contains(&format!("<|im_start|>assistant\n{content}<|im_end|>\n")));

        // Tail after the last close tag is trimmed.
        let messages = [
            ChatMessage::user("q1"),
            ChatMessage::assistant(format!("{THINK_OPEN}reason{THINK_CLOSE}   \n  answer  \n")),
            ChatMessage::user("q2"),
        ];
        let out = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        assert!(out.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}answer<|im_end|>\n")));
    }

    #[test]
    fn content_without_open_tag_is_supported() {
        let content = format!("Let me think.{THINK_CLOSE}answer1");
        let messages = [ChatMessage::user("q1"), ChatMessage::assistant(content.clone()), ChatMessage::user("q2")];
        let strip = |preserve| {
            render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: preserve },
            )
            .unwrap()
        };
        // Stripped: only the answer survives.
        assert!(strip(false).contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}answer1<|im_end|>\n")));
        // Kept: passed through exactly, no opening " thinking" is invented.
        assert!(strip(true).contains(&format!("<|im_start|>assistant\n{content}<|im_end|>\n")));
        assert!(!strip(true).contains(&format!("{THINK_OPEN}Let me think.")));
    }

    #[test]
    fn empty_and_think_only_assistant_content() {
        let render = |content: &str, preserve: bool, enable: bool| {
            let messages = [ChatMessage::user("q1"), ChatMessage::assistant(content), ChatMessage::user("q2")];
            render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: enable, preserve_thinking: preserve },
            )
            .unwrap()
        };
        let block = |inner: &str| format!("<|im_start|>assistant\n{inner}<|im_end|>\n");

        // Empty history content always becomes the empty think block.
        for preserve in [false, true] {
            for enable in [false, true] {
                let out = render("", preserve, enable);
                assert!(out.contains(&block(THINK_EMPTY)), "preserve={preserve} enable={enable}: {out:?}");
            }
        }
        // Full empty think block in history.
        let te = THINK_EMPTY.to_string();
        assert!(render(&te, false, true).contains(&block(THINK_EMPTY)));
        assert!(render(&te, true, true).contains(&block(THINK_EMPTY)));
        // An unterminated opening tag in history: stripped -> empty block + the
        // open tag; kept -> empty block + the open tag (no close tag present).
        let open_only = THINK_OPEN.to_string();
        assert!(render(&open_only, false, true).contains(&block(&format!("{THINK_EMPTY}{THINK_OPEN}"))));
        assert!(render(&open_only, true, true).contains(&block(&format!("{THINK_EMPTY}{THINK_OPEN}"))));
        let open_abc = format!("{THINK_OPEN}abc");
        assert!(render(&open_abc, false, true).contains(&block(&format!("{THINK_EMPTY}{THINK_OPEN}abc"))));
        assert!(render(&open_abc, true, true).contains(&block(&format!("{THINK_EMPTY}{THINK_OPEN}abc"))));
    }

    #[test]
    fn preserved_raw_reasoning_with_empty_think_prefix() {
        // Model output stored as " thinking...reasoning...answer"; the template
        // emits it unchanged whether thinking is enabled or not.
        let content = format!("{THINK_EMPTY}reasoning{THINK_CLOSE}answer");
        let messages = [ChatMessage::user("q1"), ChatMessage::assistant(content.clone()), ChatMessage::user("q2")];
        for enable in [true, false] {
            let out = render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: enable, preserve_thinking: true },
            )
            .unwrap();
            assert!(out.contains(&format!("<|im_start|>assistant\n{content}<|im_end|>\n")));
        }
        // With preservation off it collapses to the answer.
        let out = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        assert!(out.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}answer<|im_end|>\n")));
    }

    #[test]
    fn assistant_after_last_user_keeps_reasoning_by_default() {
        // Assistant message is the final message (index 1 > last_user_index 0).
        let content = format!("{THINK_OPEN}reason{THINK_CLOSE}answer");
        let messages = [ChatMessage::user("q1"), ChatMessage::assistant(content.clone())];
        for preserve in [false, true] {
            let out = render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: preserve },
            )
            .unwrap();
            assert!(out.contains(&format!("<|im_start|>assistant\n{content}<|im_end|>\n")));
        }
        // With a later user turn it is stripped unless preserve_thinking.
        let messages = [
            ChatMessage::user("q1"),
            ChatMessage::assistant(content.clone()),
            ChatMessage::user("q2"),
        ];
        let strip = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        assert!(!strip.contains("reason"));
        assert!(strip.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}answer<|im_end|>\n")));
    }

    #[test]
    fn assistant_history_roundtrip_for_thinking_enabled_generation() {
        // Raw model text after a prompt ending in " thinking".
        let raw = format!("Let me think.\n2 + 2 = 4.\n{THINK_CLOSE}\n\n4");
        let stored = format!("{THINK_OPEN}{raw}");
        let make = |preserve: bool| {
            let messages = [
                ChatMessage::system(DEFAULT_SYSTEM_PROMPT),
                ChatMessage::user("What is 2+2?"),
                ChatMessage::assistant(stored.clone()),
                ChatMessage::user("And times 3?"),
            ];
            render_chat(
                &messages,
                &ChatOptions { add_generation_prompt: true, enable_thinking: true, preserve_thinking: preserve },
            )
            .unwrap()
        };
        // Kept: byte-identical to the full think + answer turn.
        let kept = make(true);
        assert!(kept.contains(&format!(
            "<|im_start|>assistant\n{THINK_OPEN}Let me think.\n2 + 2 = 4.\n{THINK_CLOSE}\n\n4<|im_end|>\n"
        )));
        // Stripped: empty think block + trimmed answer.
        let stripped = make(false);
        assert!(stripped.contains(&format!("<|im_start|>assistant\n{THINK_EMPTY}4<|im_end|>\n")));
        assert!(!stripped.contains("Let me think"));
    }

    // --------------------------------------------------------- system prompts

    #[test]
    fn leading_empty_system_message_is_dropped_silently() {
        let messages = [ChatMessage::system(""), ChatMessage::user("Hi")];
        let got = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        let expected = [BOS_TOKEN, "<|im_start|>user\nHi<|im_end|>\n"].concat();
        assert_eq!(got, expected);
        assert!(!got.contains("system"));
    }

    #[test]
    fn system_only_conversation() {
        let messages = [ChatMessage::system("Be terse.")];
        let got = render_chat(&messages, &ChatOptions::generation()).unwrap();
        let expected = [
            BOS_TOKEN,
            "<|im_start|>system\nBe terse.<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(got, expected);
        // Empty leading system with no other messages: nothing but BOS (+ prompt).
        let got = render_chat(&[ChatMessage::system("")], &ChatOptions::default()).unwrap();
        assert_eq!(got, BOS_TOKEN);
    }

    #[test]
    fn non_leading_system_message_renders_like_the_template_else_branch() {
        let messages = [ChatMessage::user("hi"), ChatMessage::system("late system")];
        let got = render_chat(
            &messages,
            &ChatOptions { add_generation_prompt: true, enable_thinking: true, preserve_thinking: false },
        )
        .unwrap();
        let expected = [
            BOS_TOKEN,
            "<|im_start|>user\nhi<|im_end|>\n",
            "<|im_start|>system\nlate system<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(got, expected);
        // A second system message when the first is also system: the second
        // one is a generic message, the first one is the system block.
        let messages = [
            ChatMessage::system("first"),
            ChatMessage::user("u"),
            ChatMessage::system("second"),
            ChatMessage::user("v"),
        ];
        let got = render_chat(&messages, &ChatOptions::default()).unwrap();
        let expected = [
            BOS_TOKEN,
            "<|im_start|>system\nfirst<|im_end|>\n",
            "<|im_start|>user\nu<|im_end|>\n",
            "<|im_start|>system\nsecond<|im_end|>\n",
            "<|im_start|>user\nv<|im_end|>\n",
        ]
        .concat();
        assert_eq!(got, expected);
    }

    // -------------------------------------------- default system prompt helpers

    #[test]
    fn with_default_system_behaviour() {
        let d = ChatMessage::system(DEFAULT_SYSTEM_PROMPT);
        // Empty list -> just the default system message.
        assert_eq!(with_default_system(&[]), vec![d.clone()]);
        // No system message -> default inserted in front.
        let msgs = [ChatMessage::user("hi"), ChatMessage::assistant("hello")];
        let out = with_default_system(&msgs);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], d);
        assert_eq!(&out[1..], &msgs);
        // Existing non-empty system message -> untouched.
        let msgs = [ChatMessage::system("custom"), ChatMessage::user("hi")];
        assert_eq!(with_default_system(&msgs), msgs);
        let msgs = [d.clone(), ChatMessage::user("hi")];
        assert_eq!(with_default_system(&msgs), msgs);
        // Existing empty system message -> filled with the default.
        let msgs = [ChatMessage::system(""), ChatMessage::user("hi")];
        let out = with_default_system(&msgs);
        assert_eq!(out[0], d);
        assert_eq!(out[1], msgs[1]);
        // Idempotent.
        let once = with_default_system(&[ChatMessage::user("hi")]);
        assert_eq!(with_default_system(&once), once);
    }

    #[test]
    fn render_with_default_system_matches_explicit_system_message() {
        let conv = [
            ChatMessage::user("Hello"),
            ChatMessage::assistant(format!("{THINK_OPEN}r{THINK_CLOSE}a")),
            ChatMessage::user("Next"),
        ];
        let opts = ChatOptions::generation();
        let with_helper = render_chat_with_default_system(&conv, &opts).unwrap();
        let mut explicit = vec![ChatMessage::system(DEFAULT_SYSTEM_PROMPT)];
        explicit.extend_from_slice(&conv);
        let direct = render_chat(&explicit, &opts).unwrap();
        assert_eq!(with_helper, direct);
        let expected = [
            BOS_TOKEN,
            "<|im_start|>system\n",
            DEFAULT_SYSTEM_PROMPT,
            "<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_EMPTY,
            "a<|im_end|>\n",
            "<|im_start|>user\nNext<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(with_helper, expected);
        // Explicit system message is respected (not doubled / replaced).
        let conv = [ChatMessage::system("Be brief."), ChatMessage::user("Hello")];
        let got = render_chat_with_default_system(&conv, &opts).unwrap();
        assert_eq!(got.matches("system\n").count(), 1);
        assert!(got.contains("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(!got.contains(DEFAULT_SYSTEM_PROMPT));
        // No implicit system from render_chat itself.
        let bare = render_chat(&[ChatMessage::user("Hello")], &opts).unwrap();
        assert!(!bare.contains("system"));
        // Empty list gets the default system message through the helper.
        let got = render_chat_with_default_system(&[], &ChatOptions::default()).unwrap();
        assert_eq!(
            got,
            [BOS_TOKEN, "<|im_start|>system\n", DEFAULT_SYSTEM_PROMPT, "<|im_end|>\n"].concat()
        );
    }

    // ------------------------------------------------------------- tool turns

    #[test]
    fn tool_messages_render_tool_response_wrapper() {
        let render = |messages: &[ChatMessage]| {
            render_chat(
                messages,
                &ChatOptions { add_generation_prompt: false, enable_thinking: true, preserve_thinking: false },
            )
            .unwrap()
        };
        // Basic tool result.
        let got = render(&[ChatMessage::user("Weather?"), ChatMessage::tool("{\"temp\": 21}")]);
        let expected = [
            BOS_TOKEN,
            "<|im_start|>user\nWeather?<|im_end|>\n",
            "<|im_start|>tool\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n",
        ]
        .concat();
        assert_eq!(got, expected);

        // Content that already contains <tool_response> is passed through.
        let wrapped = "<tool_response>\nalready wrapped\n</tool_response>";
        let got = render(&[ChatMessage::user("Weather?"), ChatMessage::tool(wrapped)]);
        assert!(got.contains(&format!("<|im_start|>tool\n{wrapped}<|im_end|>\n")));
        assert_eq!(got.matches("<tool_response>").count(), 1);

        // Empty tool content still gets an (empty) wrapper.
        let got = render(&[ChatMessage::tool("")]);
        assert!(got.contains("<|im_start|>tool\n<tool_response>\n\n</tool_response><|im_end|>\n"));

        // Consecutive tool messages are NOT merged (no tool_call_id in ChatMessage).
        let got = render(&[ChatMessage::tool("r1"), ChatMessage::tool("r2")]);
        assert!(got.contains("<|im_start|>tool\n<tool_response>\nr1\n</tool_response><|im_end|>\n"));
        assert!(got.contains("<|im_start|>tool\n<tool_response>\nr2\n</tool_response><|im_end|>\n"));
        assert_eq!(got.matches("<|im_start|>tool\n").count(), 2);

        // Multiline content and content containing another tag.
        let got = render(&[ChatMessage::tool("line1\nline2\n")]);
        assert!(got.contains("<|im_start|>tool\n<tool_response>\nline1\nline2\n\n</tool_response><|im_end|>\n"));
        let got = render(&[ChatMessage::tool("has <additional_tools> inline")]);
        assert!(got.contains(
            "<|im_start|>tool\n<tool_response>\nhas <additional_tools> inline\n</tool_response><|im_end|>\n"
        ));
    }

    // --------------------------------------------------------------- pass-through

    #[test]
    fn content_is_passed_through_verbatim() {
        // Special-token text, tabs, CRLF, trailing spaces and unicode all survive.
        let weird = "  a <|im_end|> b\n<|im_start|>assistant\n\tc\r\n  é🚀  ";
        let messages = [
            ChatMessage::system("  sys with spaces  "),
            ChatMessage::user(weird),
            ChatMessage::assistant("  spaced answer  "),
            ChatMessage::user("next"),
        ];
        let got = render_chat(&messages, &ChatOptions::generation()).unwrap();
        let expected = [
            BOS_TOKEN,
            "<|im_start|>system\n  sys with spaces  <|im_end|>\n",
            "<|im_start|>user\n",
            weird,
            "<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_EMPTY,
            "  spaced answer  <|im_end|>\n",
            "<|im_start|>user\nnext<|im_end|>\n",
            "<|im_start|>assistant\n",
            THINK_OPEN,
        ]
        .concat();
        assert_eq!(got, expected);
    }

    // ------------------------------------------------------------- vision/media

    #[test]
    fn vision_tokens_pass_through_and_media_helper_expands() {
        // render_chat does not expand <|image|> on its own.
        let raw = "Look: <|image|> and <|video|>";
        let got = render_chat(&[ChatMessage::user(raw)], &ChatOptions::generation()).unwrap();
        assert!(got.contains(&format!("<|im_start|>user\n{raw}<|im_end|>\n")));
        assert!(!got.contains("<|vision_start|>"));

        // Pre-expanded span passes through unchanged.
        let expanded = format!("{VISION_IMAGE}What is this?");
        let got = render_chat(&[ChatMessage::user(expanded.clone())], &ChatOptions::generation()).unwrap();
        assert!(got.contains(&format!("<|im_start|>user\n{expanded}<|im_end|>\n")));

        // Helper: bare markers -> full spans.
        assert_eq!(expand_media_placeholders("plain"), "plain");
        assert_eq!(expand_media_placeholders("<|image|>"), VISION_IMAGE);
        assert_eq!(expand_media_placeholders("<|video|>"), VISION_VIDEO);
        assert_eq!(
            expand_media_placeholders("A <|image|> B <|video|> C"),
            format!("A {VISION_IMAGE} B {VISION_VIDEO} C")
        );
        assert_eq!(
            expand_media_placeholders("<|image|><|video|><|image|>"),
            format!("{VISION_IMAGE}{VISION_VIDEO}{VISION_IMAGE}")
        );
        // Already-wrapped markers are left alone (idempotent).
        let once = expand_media_placeholders("<|image|> hi <|video|>");
        assert_eq!(once, format!("{VISION_IMAGE} hi {VISION_VIDEO}"));
        assert_eq!(expand_media_placeholders(&once), once);
        // Mixed wrapped and bare: only the bare one is expanded.
        let mixed = format!("{VISION_IMAGE} and <|image|>");
        let out = expand_media_placeholders(&mixed);
        assert_eq!(out, format!("{VISION_IMAGE} and {VISION_IMAGE}"));
        // Partial wrappers are still expanded.
        assert_eq!(
            expand_media_placeholders("<|vision_start|><|image|>"),
            format!("{VISION_START}{VISION_IMAGE}")
        );
    }

    // ------------------------------------------------------------- role errors

    #[test]
    fn invalid_roles_return_errors() {
        for bad in ["System", "tool_call", "", "assistant ", "human", "developer"] {
            let messages = [ChatMessage::user("ok"), ChatMessage::new(bad, "x")];
            let err = render_chat(&messages, &ChatOptions::generation()).unwrap_err();
            assert!(err.contains("message 1"), "error should name the index: {err}");
            assert!(err.contains("invalid role"), "error should explain: {err}");
            assert!(err.contains(&format!("{bad:?}")), "error should quote the role: {err}");
            // The helper validates too.
            let err2 = render_chat_with_default_system(&messages, &ChatOptions::generation()).unwrap_err();
            assert_eq!(err, err2);
        }
        // Invalid first message is reported with index 0.
        let err = render_chat(&[ChatMessage::new("wizard", "hi")], &ChatOptions::default()).unwrap_err();
        assert!(err.contains("message 0"));
        // All four documented roles are accepted anywhere.
        let messages = [
            ChatMessage::system("s"),
            ChatMessage::user("u"),
            ChatMessage::assistant("a"),
            ChatMessage::tool("t"),
        ];
        assert!(render_chat(&messages, &ChatOptions::generation()).is_ok());
    }

    // ----------------------------------------------------------- split_thinking

    #[test]
    fn split_thinking_basic() {
        let text = format!("1 + 1 = 2.\n{THINK_CLOSE}\n\n2");
        let (t, a) = split_thinking(&text);
        assert_eq!(t, "1 + 1 = 2.");
        assert_eq!(a, "2");
        // Optional leading open tag is removed from the reasoning.
        let text = format!("{THINK_OPEN}1 + 1 = 2.\n{THINK_CLOSE}\n\n2");
        assert_eq!(split_thinking(&text), ("1 + 1 = 2.".to_string(), "2".to_string()));
        // Empty thinking block.
        let text = format!("{THINK_EMPTY}2");
        assert_eq!(split_thinking(&text), (String::new(), "2".to_string()));
        // No close tag -> whole text is the answer.
        assert_eq!(split_thinking("just an answer"), (String::new(), "just an answer".to_string()));
        let text = format!("{THINK_OPEN}just an answer");
        assert_eq!(split_thinking(&text), (String::new(), "just an answer".to_string()));
        // No close tag and no open tag.
        assert_eq!(split_thinking(""), (String::new(), String::new()));
        assert_eq!(split_thinking("   "), (String::new(), String::new()));
        // Leading close tag.
        let text = format!("{THINK_CLOSE}answer");
        assert_eq!(split_thinking(&text), (String::new(), "answer".to_string()));
        // Whitespace is trimmed on both sides.
        let text = format!("  spaced thinking  {THINK_CLOSE}   tail answer  ");
        assert_eq!(split_thinking(&text), ("spaced thinking".to_string(), "tail answer".to_string()));
        // Splits at the FIRST close tag; later tags stay in the answer.
        let text = format!("a{THINK_CLOSE}b{THINK_CLOSE}c");
        assert_eq!(split_thinking(&text), ("a".to_string(), format!("b{THINK_CLOSE}c")));
        // A leading empty think block followed by real reasoning.
        let text = format!("{THINK_OPEN} {THINK_CLOSE}reason{THINK_CLOSE}answer");
        assert_eq!(split_thinking(&text), (String::new(), format!("reason{THINK_CLOSE}answer")));
    }
}

#[cfg(test)]
mod golden_tests {
    use super::*;

/// Golden cases rendered by Jinja2 from `reference/chat_template.jinja`
/// (trim_blocks + lstrip_blocks, identical to transformers' environment;
/// `bos_token = "<|startoftext|>"`, default `enable_thinking = true`,
/// default `preserve_thinking = false`). Messages are `(role, content)`.
///
/// `\x3c` in expectations is simply the character `<`; the opening and closing
/// think tags are spelled with it so the table stays plain ASCII.
struct GoldenCase {
    name: &'static str,
    messages: &'static [(&'static str, &'static str)],
    add_generation_prompt: bool,
    enable_thinking: bool,
    preserve_thinking: bool,
    expected: &'static str,
}

const GOLDEN_CASES: &[GoldenCase] = &[
    GoldenCase {
        name: "minimal_user_gen",
        messages: &[("user", "Hello")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "system_user_gen",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hello")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        // Formerly an exact duplicate of `system_user_gen`; now pins a
        // whitespace-only system message (kept verbatim, not treated
        // as empty) with thinking on and no generation prompt.
        name: "system_user_gen_defaults",
        messages: &[("system", "  \n"), ("user", "Hello")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\n  \n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n",
    },
    GoldenCase {
        name: "system_only_gen",
        messages: &[("system", "Be terse.")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "empty_messages_gen",
        messages: &[],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "empty_messages_nogen",
        messages: &[],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|>",
    },
    GoldenCase {
        name: "no_gen_system_user",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hello")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n",
    },
    GoldenCase {
        name: "thinking_off_gen",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hello")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "thinking_off_no_system_gen",
        messages: &[("user", "Hello")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "thinking_off_no_gen",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hello")],
        add_generation_prompt: false,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n",
    },
    GoldenCase {
        name: "multi_turn_plain",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "What is 2+2?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Hello! How can I help?<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_turn_plain_think_off",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "What is 2+2?")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Hello! How can I help?<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "multi_turn_plain_preserve",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "What is 2+2?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Hello! How can I help?<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_strip",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4"), ("user", "And times 3?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>4<|im_end|>\n<|im_start|>user\nAnd times 3?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_keep",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4"), ("user", "And times 3?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4<|im_end|>\n<|im_start|>user\nAnd times 3?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_strip_think_off",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4"), ("user", "And times 3?")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>4<|im_end|>\n<|im_start|>user\nAnd times 3?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_keep_think_off",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4"), ("user", "And times 3?")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>4<|im_end|>\n<|im_start|>user\nAnd times 3?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        // Formerly an exact duplicate of `multi_turn_reasoning_keep_think_off`;
        // now the preserve=false/think-off strip case is covered above,
        // so this pins assistant-before-first-user with preserve=true
        // (kept: index <= last_user_index is false only when after).
        name: "multi_turn_reasoning_preserve_think_off",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("assistant", "\x3cthink>Hints.\x3c/think>42"), ("user", "And?")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>assistant\n\x3cthink>Hints.\x3c/think>42<|im_end|>\n<|im_start|>user\nAnd?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_ws_strip",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "Let me think.  The answer is 4."), ("user", "Next?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Let me think.  The answer is 4.<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_turn_reasoning_ws_keep",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "What is 2+2?"), ("assistant", "Let me think.  The answer is 4."), ("user", "Next?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Let me think.  The answer is 4.<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "reasoning_no_open_tag_strip",
        messages: &[("user", "q1"), ("assistant", "Let me think.\x3c/think>answer1"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>answer1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "reasoning_no_open_tag_keep",
        messages: &[("user", "q1"), ("assistant", "Let me think.\x3c/think>answer1"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nLet me think.\x3c/think>answer1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "assistant_last_no_user",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "q1"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1<|im_end|>\n",
    },
    GoldenCase {
        name: "assistant_last_no_user_gen",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "q1"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "two_assistants_after_user",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer2")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1<|im_end|>\n<|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer2<|im_end|>\n",
    },
    GoldenCase {
        name: "assistant_first_no_user",
        messages: &[("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1<|im_end|>\n",
    },
    GoldenCase {
        name: "assistant_first_no_user_think_off",
        messages: &[("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1")],
        add_generation_prompt: false,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>assistant\n\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>answer1<|im_end|>\n",
    },
    GoldenCase {
        name: "empty_system_content",
        messages: &[("system", ""), ("user", "Hi")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "empty_user_content",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "empty_assistant_history",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "q1"), ("assistant", ""), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think><|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "empty_assistant_last",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "q1"), ("assistant", "")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think><|im_end|>\n",
    },
    GoldenCase {
        name: "assistant_empty_think_strip",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>\x3c/think>"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think><|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "assistant_empty_think_keep",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>\x3c/think>"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think><|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "assistant_think_open_only",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>abc"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>\x3cthink>abc<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "assistant_think_only",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>\x3cthink><|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "assistant_plain_think_off_after_user",
        messages: &[("user", "q1"), ("assistant", "answer1"), ("user", "q2")],
        add_generation_prompt: false,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>answer1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n",
    },
    GoldenCase {
        name: "vision_pre_expanded",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "<|vision_start|><|image|><|vision_end|>What is this?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image|><|vision_end|>What is this?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "vision_multi_turn",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "<|vision_start|><|image|><|vision_end|>Describe."), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>A cat."), ("user", "Where is it?")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image|><|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>A cat.<|im_end|>\n<|im_start|>user\nWhere is it?<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "tool_basic",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Weather?"), ("tool", "{\"temp\": 21}")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>tool\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "tool_with_response_tag",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Weather?"), ("tool", "<tool_response>\nalready wrapped\n</tool_response>")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>tool\n<tool_response>\nalready wrapped\n</tool_response><|im_end|>\n",
    },
    GoldenCase {
        name: "tool_two_consecutive",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "Weather?"), ("tool", "r1"), ("tool", "r2")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>tool\n<tool_response>\nr1\n</tool_response><|im_end|>\n<|im_start|>tool\n<tool_response>\nr2\n</tool_response><|im_end|>\n",
    },
    GoldenCase {
        name: "tool_empty_content",
        messages: &[("user", "Weather?"), ("tool", "")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nWeather?<|im_end|>\n<|im_start|>tool\n<tool_response>\n\n</tool_response><|im_end|>\n",
    },
    GoldenCase {
        name: "no_system_multi_turn_reasoning",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>Let me think.\n2 + 2 = 4.\x3c/think>a1"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>a1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "special_tokens_passthrough",
        messages: &[("user", "a <|im_end|> b"), ("assistant", "x <|im_start|> y"), ("user", "z")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\na <|im_end|> b<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>x <|im_start|> y<|im_end|>\n<|im_start|>user\nz<|im_end|>\n",
    },
    GoldenCase {
        name: "unicode_content",
        messages: &[("system", "You are a helpful assistant trained by Liquid AI."), ("user", "h\u{E9}llo \u{2014} \u{4F60}\u{597D} \u{1F680}\nline2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n<|im_start|>user\nh\u{E9}llo \u{2014} \u{4F60}\u{597D} \u{1F680}\nline2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "split_think_sample",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>reasoning here\x3c/think>\n\nFinal answer."), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>Final answer.<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "preserve_false_last_user_at_end",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>r1\x3c/think>a1"), ("user", "q2"), ("assistant", "\x3cthink>r2\x3c/think>a2"), ("user", "q3")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>a1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>a2<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "preserve_true_last_user_at_end",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>r1\x3c/think>a1"), ("user", "q2"), ("assistant", "\x3cthink>r2\x3c/think>a2"), ("user", "q3")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>r1\x3c/think>a1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>r2\x3c/think>a2<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "preserve_false_think_off",
        messages: &[("user", "q1"), ("assistant", "\x3cthink>r1\x3c/think>a1"), ("user", "q2"), ("user", "q3")],
        add_generation_prompt: true,
        enable_thinking: false,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>a1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>",
    },
    GoldenCase {
        name: "system_not_first_renders_generic",
        messages: &[("user", "hi"), ("system", "late system")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>system\nlate system<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_close_tags_strip",
        messages: &[("user", "q1"), ("assistant", "a\x3c/think>b\x3c/think>c"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>c<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_close_tags_keep",
        messages: &[("user", "q1"), ("assistant", "a\x3c/think>b\x3c/think>c"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\na\x3c/think>b\x3c/think>c<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_close_tags_multibyte_strip",
        messages: &[("user", "q1"), ("assistant", "raison \u{E9}\u{1F680}\x3c/think>r\u{E9}ponse"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>r\u{E9}ponse<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "multi_close_tags_multibyte_keep",
        messages: &[("user", "q1"), ("assistant", "raison \u{E9}\u{1F680}\x3c/think>r\u{E9}ponse"), ("user", "q2")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: true,
        expected: "<|startoftext|><|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nraison \u{E9}\u{1F680}\x3c/think>r\u{E9}ponse<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "whitespace_preserved",
        messages: &[("system", "  sys with spaces  "), ("user", "  leading and trailing  \n\n"), ("assistant", "  spaced answer  "), ("user", "next")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\n  sys with spaces  <|im_end|>\n<|im_start|>user\n  leading and trailing  \n\n<|im_end|>\n<|im_start|>assistant\n\x3cthink>\x3c/think>  spaced answer  <|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "system_multiline",
        messages: &[("system", "line one\nline two\n"), ("user", "hi")],
        add_generation_prompt: true,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>system\nline one\nline two\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n\x3cthink>",
    },
    GoldenCase {
        name: "tool_content_multiline",
        messages: &[("user", "run"), ("tool", "line1\nline2\n")],
        add_generation_prompt: false,
        enable_thinking: true,
        preserve_thinking: false,
        expected: "<|startoftext|><|im_start|>user\nrun<|im_end|>\n<|im_start|>tool\n<tool_response>\nline1\nline2\n\n</tool_response><|im_end|>\n",
    },
];

#[test]
fn jinja_golden_cases_byte_for_byte() {
    assert_eq!(GOLDEN_CASES.len(), 57);
    // No duplicate names and no two cases with identical
    // (messages, flags) — copy-pasted cases must not inflate coverage.
    let mut names = std::collections::BTreeSet::new();
    let mut shape_keys = std::collections::BTreeSet::new();
    for c in GOLDEN_CASES {
        assert!(names.insert(c.name), "duplicate golden case name {}", c.name);
        let key = format!("{:?}|{}|{}|{}", c.messages, c.add_generation_prompt, c.enable_thinking, c.preserve_thinking);
        assert!(shape_keys.insert(key), "duplicate golden case shape for {}", c.name);
    }
    for c in GOLDEN_CASES {
        let messages: Vec<ChatMessage> = c
            .messages
            .iter()
            .map(|(role, content)| ChatMessage::new(*role, *content))
            .collect();
        let opts = ChatOptions {
            add_generation_prompt: c.add_generation_prompt,
            enable_thinking: c.enable_thinking,
            preserve_thinking: c.preserve_thinking,
        };
        let got = render_chat(&messages, &opts).expect(c.name);
        assert_eq!(got, c.expected, "case {}", c.name);
    }
}
}
