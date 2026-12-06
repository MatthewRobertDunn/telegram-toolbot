"""Integration: the provider-anchored token estimate against a real model.

One tiny real completion through run_llm's full streaming path. The
proxy's reported prompt_tokens must land on the conversation as the
token-estimate anchor (recorded before the reply is appended), and
token_estimate must add only the reply's local estimate on top. The
anchor and the plain local estimate are also compared in a deliberately
loose band: they measure the same request by different means, and a
gross divergence means the estimator or the recording is broken. Tight
equality is not expected - this proxy counts meaningful per-request
overhead (a bare five-token message reports ~160 prompt tokens), which
is exactly the drift anchoring exists to absorb.

Needs OPENAI_API_KEY in integration_tests/.env (the base URL and model
default to the same LAN proxy production uses).
"""

import unittest
import unittest.mock

import bootstrap  # noqa: F401 — env, path setup, DB reset
from bootstrap import next_uid

from mock_context import mock_ctx

import config
from conversation import estimate_conversation_tokens, estimate_message_tokens
from handlers import run_llm as run_llm_mod


@unittest.skipUnless(config.OPENAI_KEY, "OPENAI_API_KEY not configured")
class TestUsageAnchor(unittest.IsolatedAsyncioTestCase):

    async def test_real_completion_anchors_the_token_estimate(self):
        ctx = mock_ctx(
            user_id=next_uid(),
            conversation=[{'role': 'user',
                           'content': 'Reply with the single word: pong.'}])

        with unittest.mock.patch.object(run_llm_mod, '_retry_budget',
                                        lambda: 10.0):
            reply = await run_llm_mod.run_llm(ctx)

        self.assertNotIn(reply, (run_llm_mod.NO_RESPONSE_MESSAGE,
                                 run_llm_mod.NO_CONTENT_MESSAGE))
        self.assertTrue(reply.strip())

        conversation = ctx.conversation
        usage = conversation.usage_tokens
        self.assertIsNotNone(usage)
        assert usage is not None  # narrows for pyright
        self.assertGreater(usage, 0)
        # The anchor covers the request-time prefix: the user message
        # only. run_llm leaves plain replies to its caller - append the
        # reply the way the generation queue does, and the anchored
        # estimate must add exactly the reply's local estimate on top.
        self.assertEqual(conversation.usage_messages, 1)
        conversation.add_assistant(reply)
        self.assertEqual(
            conversation.token_estimate,
            usage + estimate_message_tokens(conversation.messages[-1]))

        # Loose-band sanity: both numbers describe the same request.
        plain = estimate_conversation_tokens(conversation.messages)
        self.assertGreater(usage, plain * 0.25)
        self.assertLess(usage, plain * 4)


if __name__ == '__main__':
    unittest.main()
