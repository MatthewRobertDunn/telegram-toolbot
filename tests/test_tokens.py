import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import compaction
from tokens import (DIGITS_PER_TOKEN, IMAGE_TOKEN_ESTIMATE,
                    MESSAGE_OVERHEAD_TOKENS, TOKENS_PER_CHAR,
                    WHITESPACE_PER_TOKEN, estimate_message_tokens,
                    estimate_conversation_tokens, token_count, _text_tokens)


def _text(tokens: int) -> str:
    """A string that token_count() estimates at exactly `tokens` tokens."""
    return 'x' * int(tokens / TOKENS_PER_CHAR)


class TestTokenCount(unittest.TestCase):

    def test_quarter_token_per_character(self):
        self.assertEqual(token_count(''), 0)
        self.assertEqual(token_count('x' * 400), 100)

    def test_text_tokens_letter_run_keeps_flat_rate(self):
        # Pure-letter text still lands on the flat TOKENS_PER_CHAR rate,
        # so budgets tuned against token_count() keep their meaning.
        self.assertEqual(_text_tokens(''), 0)
        self.assertEqual(_text_tokens('x' * 400), 100)

    def test_text_tokens_punctuation_is_dense(self):
        # JSON-ish punctuation costs near one token per character,
        # against 0.25 for letters.
        self.assertEqual(_text_tokens('{}"' * 100), 300)
        self.assertEqual(_text_tokens(' ' * 100), int(100 / WHITESPACE_PER_TOKEN))
        self.assertEqual(_text_tokens('7' * 100), int(100 / DIGITS_PER_TOKEN))

    def test_estimates_text_and_images(self):
        conversation = [
            {'role': 'system', 'content': 'x' * 400},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'x' * 400},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
            ]},
        ]
        self.assertEqual(
            compaction.estimate_conversation_tokens(conversation),
            (MESSAGE_OVERHEAD_TOKENS + 100)
            + (MESSAGE_OVERHEAD_TOKENS + 100 + IMAGE_TOKEN_ESTIMATE))

    def test_estimates_tool_calls(self):
        message = {
            'role': 'assistant', 'content': '',
            'tool_calls': [{
                'id': 'call_1', 'type': 'function',
                'function': {'name': 'toolname', 'arguments': 'x' * 400},
            }],
        }
        # message overhead + call framing + id text ('call_1' -> 2)
        # + name (8 letters -> 2) + arguments (100).
        self.assertEqual(estimate_message_tokens(message), 112)

    def test_counts_reasoning_content(self):
        # reasoning_content rides back to the endpoint on every later
        # request (see run_llm), so the estimate must see it.
        message = {'role': 'assistant', 'content': 'ok',
                   'reasoning_content': 'x' * 400}
        # 'ok' floors to 0; the point is reasoning_content's 100.
        self.assertEqual(estimate_message_tokens(message),
                         MESSAGE_OVERHEAD_TOKENS + 100)

    def test_empty_message_still_costs_framing(self):
        self.assertEqual(estimate_message_tokens({'role': 'user'}),
                         MESSAGE_OVERHEAD_TOKENS)

    def test_thinking_messages_are_skipped(self):
        from messages import ConversationMessageType, set_message_type
        thinking = {'role': 'assistant', 'content': 'x' * 400}
        set_message_type(thinking, ConversationMessageType.THINKING)
        self.assertEqual(estimate_conversation_tokens([thinking]), 0)

    def test_conversation_estimate_sums_messages(self):
        conversation = [
            {'role': 'system', 'content': 'x' * 400},
            {'role': 'user', 'content': 'hello'},
        ]
        self.assertEqual(
            estimate_conversation_tokens(conversation),
            MESSAGE_OVERHEAD_TOKENS + 100
            + MESSAGE_OVERHEAD_TOKENS + _text_tokens('hello'))


if __name__ == '__main__':
    unittest.main()
