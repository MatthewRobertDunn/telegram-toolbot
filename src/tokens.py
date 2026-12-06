"""Token accounting for conversations.

Two metrics live here and must not be mixed up:

- `estimate_message_tokens` / `estimate_conversation_tokens` measure the
  *raw messages*: everything that would ride along to the endpoint -
  text at char-class aware rates, inline images at a flat
  IMAGE_TOKEN_ESTIMATE, tool-call framing and arguments, and
  ``reasoning_content`` (kept on assistant turns and sent back on every
  later request by thinking-mode models; run_llm.py re-attaches it).
  This is what /compact reports before and after a compaction.
- `token_count` measures *rendered transcript* text
  (transcript.message_to_text) at a flat TOKENS_PER_CHAR, dropping
  system prompts and thinking blocks and adding role prefixes. The
  compaction keep-budget and its thresholds (compaction.MIN_COMPACT_TOKENS,
  the trivial-summary fraction) are enforced against this metric,
  consistently on both sides of every comparison. The raw estimate and
  the transcript size are close but not equal, so the two are never
  compared against each other.

The raw estimator's per-class rates (letters at TOKENS_PER_CHAR, denser
rates for digits, whitespace and punctuation) were calibrated against
the o200k_base tokenizer on a large tool-output-heavy conversation:
within about 10% of the real count, where a flat 0.25/char ran ~75%
low. Pure-letter text - the shape test helpers build - still lands on
the flat rate exactly, so token budgets tuned against TOKENS_PER_CHAR
keep their meaning. What is still not counted: the request-level
`tools` schema and per-message role/JSON framing beyond the flat
MESSAGE_OVERHEAD_TOKENS.
"""

from collections import Counter
from collections.abc import Iterable

from messages import is_thinking, iter_parts, tool_calls_of

# Rough token estimate: about a quarter token per character.
TOKENS_PER_CHAR = 0.25
# What an inline image is assumed to cost before it is dropped.
IMAGE_TOKEN_ESTIMATE = 1_500

# Raw-estimate class rates (tokens per character), calibrated against
# o200k_base. Letters keep the flat rate; digits and whitespace tokenize
# denser; punctuation and symbols are near one token each.
DIGITS_PER_TOKEN = 2.2
WHITESPACE_PER_TOKEN = 4.0
PUNCT_TOKENS_PER_CHAR = 1.0
CJK_TOKENS_PER_CHAR = 1.0
OTHER_TOKENS_PER_CHAR = 0.5

# Flat framing overhead the char classes cannot see: role markers and
# request structure around every message, and the id/type/function
# wrapper around every tool call (call ids and names are counted as
# text on top of the flat call overhead).
MESSAGE_OVERHEAD_TOKENS = 4
TOOL_CALL_OVERHEAD_TOKENS = 4


def token_count(text: str) -> int:
    return int(len(text) * TOKENS_PER_CHAR)


def _text_tokens(text: str) -> int:
    """Rough token estimate of raw text, char-class aware.

    Counts each distinct character once and scales by frequency, so a
    multi-megabyte payload costs a Counter pass, not a per-character
    Python loop."""
    if not text:
        return 0
    letters = digits = whitespace = punctuation = cjk = other = 0
    for char, count in Counter(text).items():
        if char.isalpha():
            if ord(char) > 0x2E7F:  # CJK ranges and beyond
                cjk += count
            else:
                letters += count
        elif char.isdigit():
            digits += count
        elif char.isspace():
            whitespace += count
        elif ord(char) < 128:
            punctuation += count
        else:
            other += count
    return int(letters * TOKENS_PER_CHAR
               + digits / DIGITS_PER_TOKEN
               + whitespace / WHITESPACE_PER_TOKEN
               + punctuation * PUNCT_TOKENS_PER_CHAR
               + cjk * CJK_TOKENS_PER_CHAR
               + other * OTHER_TOKENS_PER_CHAR)


def estimate_message_tokens(message: dict) -> int:
    """Rough token estimate of one raw message as the endpoint would see
    it: content, inline images, tool calls (id, name and arguments), and
    any ``reasoning_content`` kept for the next request."""
    total = MESSAGE_OVERHEAD_TOKENS
    content = message.get('content')
    if isinstance(content, str):
        total += _text_tokens(content)
    elif isinstance(content, list):
        for part in iter_parts(message):
            if part.get('type') == 'text':
                total += _text_tokens(part.get('text') or '')
            elif part.get('type') == 'image_url':
                total += IMAGE_TOKEN_ESTIMATE
    reasoning = message.get('reasoning_content')
    if isinstance(reasoning, str):
        total += _text_tokens(reasoning)
    for call in tool_calls_of(message):
        call = call or {}
        function = call.get('function') or {}
        total += TOOL_CALL_OVERHEAD_TOKENS
        total += _text_tokens(call.get('id') or '')
        total += _text_tokens(function.get('name') or '')
        total += _text_tokens(function.get('arguments') or '')
    return total


def estimate_conversation_tokens(conversation: Iterable[dict]) -> int:
    """Estimated tokens of a whole conversation, images included."""
    return sum(estimate_message_tokens(message) for message in conversation
               if not is_thinking(message))
