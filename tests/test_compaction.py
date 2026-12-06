import asyncio
import unittest
import unittest.mock

import compaction
from agent_context import SubagentContext
from conversation import Conversation
from handlers.presenter import NullPresenter
from messages import tool_call_ids
from messaging import Messaging
from mock_context import mock_ctx
from tokens import TOKENS_PER_CHAR, token_count
from transcript import message_to_text
from user_settings import UserSettings, UserSettingsSerialized

# compact_context builds a TelegramPresenter for the summary run, which reads
# ctx.settings; every context here is an interactive main-loop context. The
# summary run resolves its model through ctx.settings.compact_model.
from types import SimpleNamespace
SETTINGS = SimpleNamespace(
    show_tool_output=False, model='m', temperature=1.0, top_p=0.95,
    thinking_keep=False, compact_model='compact-m')

# auto_compact_if_needed reads ctx.settings.compact_auto_tokens (the
# threshold) and ctx.compact_model (the summary run's model), so
# these settings carry both. The threshold sits just under
# _big_conversation()'s ~32k raw estimate so the hook fires on it.
AUTO_SETTINGS = SimpleNamespace(
    show_tool_output=False, model='m', temperature=1.0, top_p=0.95,
    thinking_keep=False, compact_auto_tokens=25_000,
    compact_model='compact-m')


def _text(tokens: int) -> str:
    """A string that token_count() estimates at exactly `tokens` tokens."""
    return 'x' * int(tokens / TOKENS_PER_CHAR)


def _big_conversation() -> Conversation:
    """Two exchanges totalling just over 30k estimated tokens."""
    return Conversation([
        {'role': 'system', 'content': 'system prompt'},
        {'role': 'user', 'content': _text(8_000) + ' first question'},
        {'role': 'assistant', 'content': _text(8_000) + ' first answer'},
        {'role': 'user', 'content': _text(8_000) + ' second question'},
        {'role': 'assistant', 'content': _text(8_000) + ' second answer'},
    ])


def _user(marker: str, tokens: int) -> dict:
    return {'role': 'user', 'content': _text(tokens) + f' {marker}'}


def _assistant(marker: str, tokens: int,
               tool_call_id: str | None = None) -> dict:
    if tool_call_id is None:
        return {'role': 'assistant', 'content': _text(tokens) + f' {marker}'}
    return {'role': 'assistant', 'content': '',
            'tool_calls': [{'id': tool_call_id, 'type': 'function',
                            'function': {'name': f'tool_{marker}',
                                         'arguments': _text(tokens)}}]}


def _tool(marker: str, tokens: int, tool_call_id: str) -> dict:
    return {'role': 'tool', 'tool_call_id': tool_call_id,
            'content': f'{marker} output ' + _text(tokens)}


class _Case:
    """One table row: a conversation, a keep budget, and which message
    markers must land on which side of the boundary (or a refusal)."""

    def __init__(self, name: str, pairs: list, keep: int, *,
                 older: list[str] | None = None,
                 recent: list[str] | None = None,
                 refuse: bool = False):
        self.name = name
        self.pairs = pairs  # (message, marker) - the marker is unique text
        self.keep = keep
        self.older = older or []
        self.recent = recent or []
        self.refuse = refuse

    @property
    def conversation(self) -> Conversation:
        return Conversation([message for message, _ in self.pairs])


CASES = [
    # Starts on a user message, no system head: the boundary respects the
    # budget instead of snapping backwards over it.
    _Case('user-first',
          [(_user('m1', 8_000), 'm1'), (_assistant('m2', 8_000), 'm2'),
           (_user('m3', 8_000), 'm3'), (_assistant('m4', 8_000), 'm4')],
          17_000,
          older=['m1', 'm2'], recent=['m3', 'm4']),
    # A tool result renders truncated (TOOL_OUTPUT_MAX_CHARS), so it is
    # small in transcript terms - the raw budget fit starts the kept part
    # right after the call, ON the result; the boundary moves past the
    # whole batch so call and result stay together.
    _Case('tool-call batch',
          [(_user('m1', 9_500), 'm1'),
           (_assistant('m2', 9_500, 'c1'), 'm2'),
           (_tool('m3', 9_000, 'c1'), 'm3'),
           (_user('m4', 9_500), 'm4'), (_assistant('m5', 9_500), 'm5')],
          20_000,
          older=['m1', 'm2', 'm3'], recent=['m4', 'm5']),
    # The batch sits at the very end: pushing past it keeps nothing, and
    # the whole exchange is summarized instead.
    _Case('boundary pushed past the batch',
          [(_user('m1', 16_000), 'm1'),
           (_assistant('m2', 16_000, 'c1'), 'm2'),
           (_tool('m3', 16_000, 'c1'), 'm3')],
          8_000,
          older=['m1', 'm2', 'm3'], recent=[]),
    # One exchange cannot be split at all: it is summarized whole.
    _Case('single exchange',
          [(_user('m1', 16_000), 'm1'), (_assistant('m2', 16_000), 'm2')],
          1_000,
          older=['m1', 'm2'], recent=[]),
    # No user messages anywhere: the budget rule alone decides, and each
    # tool round stays whole on its side.
    _Case('all-assistant',
          [(_assistant('m1', 15_000, 'c1'), 'm1'),
           (_tool('m2', 15_000, 'c1'), 'm2'),
           (_assistant('m3', 15_000, 'c2'), 'm3'),
           (_tool('m4', 15_000, 'c2'), 'm4')],
          17_000,
          older=['m1', 'm2'], recent=['m3', 'm4']),
    # A keep budget close to the whole transcript would leave a sliver to
    # summarize: refused rather than paid for.
    _Case('trivial summarized part refused',
          [(_user('m1', 2_000), 'm1'), (_assistant('m2', 2_000), 'm2'),
           (_user('m3', 14_000), 'm3'), (_assistant('m4', 14_000), 'm4')],
          31_000,
          refuse=True),
]


class TestBoundaryRule(unittest.TestCase):
    """The boundary choice, over every shape of conversation: the kept
    part never exceeds the keep budget, no tool call is ever separated
    from its results, and a trivial summary is refused."""

    def test_table(self):
        for case in CASES:
            with self.subTest(case.name):
                split = compaction.split_for_compaction(
                    case.conversation, keep_tokens=case.keep)
                if case.refuse:
                    self.assertIsNone(split)
                    continue
                assert split is not None
                older_ids: set = set()
                newer_ids: set = set()
                kept = 0
                for message, marker in case.pairs:
                    in_older = marker in split.older_text
                    in_recent = marker in split.recent_text
                    self.assertNotEqual(
                        in_older, in_recent,
                        f'{marker} must be on exactly one side')
                    if in_older:
                        older_ids |= tool_call_ids(message)
                    else:
                        newer_ids |= tool_call_ids(message)
                        kept += token_count(message_to_text(message))
                self.assertFalse(older_ids & newer_ids,
                                 'a tool call/result pair was split')
                self.assertLessEqual(kept, case.keep,
                                     'kept part exceeds the keep budget')
                transcript = sum(token_count(message_to_text(message))
                                 for message in case.conversation)
                self.assertGreaterEqual(
                    transcript - kept,
                    compaction.MIN_SUMMARY_FRACTION * transcript,
                    'summarized part is a trivial fraction')
                for marker in case.older:
                    self.assertIn(marker, split.older_text)
                for marker in case.recent:
                    self.assertIn(marker, split.recent_text)

    def test_something_is_always_summarized(self):
        # The boundary always leaves at least one entry to summarize: an
        # empty summary request would still cost a model call.
        split = compaction.split_for_compaction(_big_conversation(),
                                                keep_tokens=15_000)
        assert split is not None
        self.assertTrue(split.older_text)
        self.assertLessEqual(token_count(split.recent_text), 15_000)


class TestSplitForCompaction(unittest.TestCase):

    def test_small_conversation_is_not_split(self):
        conversation = Conversation([
            {'role': 'system', 'content': 'prompt'},
            {'role': 'user', 'content': 'hi'},
            {'role': 'assistant', 'content': 'hello'},
        ])
        self.assertIsNone(compaction.split_for_compaction(conversation))

    def test_context_that_fits_in_keep_tokens_is_not_split(self):
        self.assertIsNone(compaction.split_for_compaction(
            _big_conversation(), keep_tokens=40_000))

    def test_nothing_to_transcribe_is_not_split(self):
        self.assertIsNone(compaction.split_for_compaction(
            Conversation([{'role': 'system', 'content': 'x' * 100_000}])))


class TestCompactContext(unittest.IsolatedAsyncioTestCase):

    async def test_compacts_and_rebuilds_conversation(self):
        ctx = mock_ctx(conversation=_big_conversation(), settings=SETTINGS)
        calls = []

        async def fake_run_llm(ctx, **kwargs):
            calls.append((ctx, kwargs))
            return 'THE SUMMARY'

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            result = await compaction.compact_context(ctx, keep_tokens=17_000)

        self.assertEqual(result.summary, 'THE SUMMARY')
        self.assertGreater(result.tokens_before,
                           compaction.MIN_COMPACT_TOKENS)
        self.assertLess(result.tokens_after, result.tokens_before)
        self.assertEqual(result.tokens_after,
                         compaction.estimate_conversation_tokens(
                             ctx.conversation))

        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][1].get('tools'))
        request = calls[0][0].conversation
        self.assertEqual(request[0]['role'], 'system')
        self.assertIn('first question', request[1]['content'])
        self.assertIn(compaction.SUMMARY_PROMPT, request[1]['content'])

        self.assertEqual(ctx.conversation[0]['role'], 'system')
        checkpoint = ctx.conversation[1]['content']
        self.assertIn('<conversation-checkpoint>', checkpoint)
        self.assertIn('THE SUMMARY', checkpoint)
        self.assertIn('second question', checkpoint)
        self.assertNotIn('first question', checkpoint)
        # The rebuilt history is replayable at the endpoint.
        self.assertEqual(ctx.conversation.validate_openai_contract(), [])

    async def test_compacts_without_recent_context(self):
        conversation = [
            {'role': 'user', 'content': _text(16_000) + ' question'},
            {'role': 'assistant', 'content': _text(16_000) + ' answer'},
        ]
        ctx = mock_ctx(conversation=conversation, settings=SETTINGS)

        async def fake_run_llm(ctx, **kwargs):
            return 'THE SUMMARY'

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            await compaction.compact_context(ctx)

        checkpoint = ctx.conversation[1]['content']
        self.assertNotIn('<recent-context>', checkpoint)
        self.assertIn('THE SUMMARY', checkpoint)

    async def test_small_context_is_left_untouched(self):
        conversation = [
            {'role': 'system', 'content': 'prompt'},
            {'role': 'user', 'content': 'hi'},
        ]
        ctx = mock_ctx(conversation=conversation, settings=SETTINGS)

        async def fail_run_llm(ctx, **kwargs):
            self.fail('run_llm must not be called for a small context')

        with unittest.mock.patch.object(compaction, 'run_llm', fail_run_llm):
            with self.assertRaisesRegex(compaction.CompactionError,
                                        'Context too small to compact'):
                await compaction.compact_context(ctx)

        self.assertEqual(ctx.conversation, conversation)

    async def test_custom_keep_budget_refusal_names_the_budget(self):
        # /compact 40000 on a ~40k transcript: it clears the size floor,
        # but keeping 40k of it would summarize only the first exchange -
        # a fraction too small to be worth a summary call. The refusal
        # must say that, not "context too small", which would be false.
        conversation = [
            {'role': 'system', 'content': 'system prompt'},
            {'role': 'user', 'content': _text(8_000) + ' q1'},
            {'role': 'assistant', 'content': _text(8_000) + ' a1'},
            {'role': 'user', 'content': _text(8_000) + ' q2'},
            {'role': 'assistant', 'content': _text(8_000) + ' a2'},
            {'role': 'user', 'content': _text(8_000) + ' q3'},
        ]
        ctx = mock_ctx(conversation=conversation, settings=SETTINGS)

        async def fail_run_llm(ctx, **kwargs):
            self.fail('run_llm must not be called for a refused compaction')

        with unittest.mock.patch.object(compaction, 'run_llm', fail_run_llm):
            with self.assertRaises(compaction.CompactionError) as raised:
                await compaction.compact_context(ctx, keep_tokens=40_000)

        self.assertEqual(
            str(raised.exception),
            'Nothing to compact: keeping 40,000 tokens would '
            'summarize too little of the context')
        self.assertEqual(ctx.conversation, conversation)

    async def test_empty_summary_fails_and_keeps_conversation(self):
        conversation = _big_conversation()
        ctx = mock_ctx(conversation=conversation, settings=SETTINGS)

        async def fake_run_llm(ctx, **kwargs):
            return ''

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            with self.assertRaises(compaction.CompactionError):
                await compaction.compact_context(ctx)

        self.assertEqual(ctx.conversation, conversation)

    async def test_on_start_runs_inline_before_the_summary_call(self):
        ctx = mock_ctx(conversation=_big_conversation(), settings=SETTINGS)
        events = []
        seen = {}

        async def on_start():
            events.append('start')

        async def fake_run_llm(ctx, **kwargs):
            events.append('llm')
            seen['caller'] = asyncio.current_task()
            return 'THE SUMMARY'

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            result = await compaction.compact_context(ctx, on_start=on_start)

        self.assertEqual(events, ['start', 'llm'])
        # No internal task is spawned: the caller awaits the work itself,
        # and whoever calls in (a queued unit) tracks it in
        # ctx.generation_task.
        self.assertIs(seen['caller'], asyncio.current_task())
        self.assertEqual(result.summary, 'THE SUMMARY')


def _sub_ctx(conversation: Conversation, settings) -> SubagentContext:
    """A silent subagent context over `conversation`.

    mock_ctx builds the interactive parent the silent context's settings
    are cloned from, exactly as new_subagent_context does in production.
    """
    parent = mock_ctx(settings=settings)
    return parent.new_subagent_context(Conversation(conversation))


class TestAutoCompactIfNeeded(unittest.IsolatedAsyncioTestCase):
    """auto_compact_if_needed: the threshold gate behind run_llm's
    before_completion hook - True only when a compaction actually ran."""

    async def test_below_threshold_runs_nothing(self):
        # A small conversation under a small threshold, and a big one
        # under the 600k default: neither may reach run_llm or the
        # reporting wrapper.
        async def fail_run_llm(ctx, **kwargs):
            self.fail('run_llm must not run below the threshold')

        async def fail_run_compaction(ctx, **kwargs):
            self.fail('run_compaction must not run below the threshold')

        small = [{'role': 'system', 'content': 'prompt'},
                 {'role': 'user', 'content': 'hi'}]
        for settings, conversation in (
                (AUTO_SETTINGS, small),
                (UserSettings(UserSettingsSerialized()), _big_conversation())):
            with self.subTest(threshold=settings.compact_auto_tokens):
                ctx = mock_ctx(conversation=conversation, settings=settings)
                with unittest.mock.patch.object(compaction, 'run_llm',
                                                fail_run_llm), \
                        unittest.mock.patch.object(compaction,
                                                   'run_compaction',
                                                   fail_run_compaction):
                    self.assertFalse(
                        await compaction.auto_compact_if_needed(ctx))
                self.assertEqual(ctx.conversation, conversation)

    async def test_agent_context_dispatches_to_run_compaction(self):
        ctx = mock_ctx(conversation=_big_conversation(),
                       settings=AUTO_SETTINGS)
        run = unittest.mock.AsyncMock(return_value=compaction.CompactionResult(
            summary='s', tokens_before=9, tokens_after=1))
        with unittest.mock.patch.object(compaction, 'run_compaction', run):
            self.assertTrue(await compaction.auto_compact_if_needed(ctx))
        run.assert_awaited_once_with(ctx)

    async def test_agent_context_refusal_is_false(self):
        ctx = mock_ctx(conversation=_big_conversation(),
                       settings=AUTO_SETTINGS)
        run = unittest.mock.AsyncMock(return_value=None)
        with unittest.mock.patch.object(compaction, 'run_compaction', run):
            self.assertFalse(await compaction.auto_compact_if_needed(ctx))
        run.assert_awaited_once_with(ctx)

    async def test_agent_context_announces_like_a_manual_compact(self):
        # The one unit pin that an automatic compaction produces exactly
        # a manual /compact's chat output (end-to-end reporting is
        # otherwise covered by the integration tests).
        ctx = mock_ctx(conversation=_big_conversation(),
                       settings=AUTO_SETTINGS)
        tokens_before = compaction.estimate_conversation_tokens(
            ctx.conversation)

        async def fake_run_llm(run_ctx, **kwargs):
            return 'THE SUMMARY'

        send = unittest.mock.AsyncMock(return_value=True)
        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm), \
                unittest.mock.patch.object(Messaging, 'send_message', send):
            self.assertTrue(await compaction.auto_compact_if_needed(ctx))

        tokens_after = compaction.estimate_conversation_tokens(
            ctx.conversation)
        self.assertEqual(
            [call.args[0] for call in send.await_args_list],
            ['Starting Compaction...', 'THE SUMMARY',
             f'Compaction complete: {tokens_before:,} tokens '
             f'-> {tokens_after:,} tokens'])
        self.assertLess(tokens_after, tokens_before)
        self.assertIn('THE SUMMARY', ctx.conversation[1]['content'])

    async def test_subagent_compaction_is_silent_and_on_the_compact_model(
            self):
        ctx = _sub_ctx(_big_conversation(), AUTO_SETTINGS)
        seen: dict = {}

        async def fake_run_llm(run_ctx, **kwargs):
            seen['run_ctx'] = run_ctx
            seen['presenter'] = kwargs.get('presenter')
            seen['before_completion'] = kwargs.get('before_completion')
            return 'THE SUMMARY'

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            self.assertTrue(await compaction.auto_compact_if_needed(ctx))

        # Asserted from the nested call's own arguments: silent presenter,
        # no re-entrant hook, a messaging-less run context on the
        # compaction model override.
        self.assertIsInstance(seen['presenter'], NullPresenter)
        self.assertIsNone(seen['before_completion'])
        run_ctx = seen['run_ctx']
        self.assertIsInstance(run_ctx, SubagentContext)
        self.assertFalse(hasattr(run_ctx, 'messaging'))
        self.assertEqual(run_ctx.model, ctx.settings.compact_model)
        self.assertIn('THE SUMMARY', ctx.conversation[1]['content'])

    async def test_subagent_compacts_on_its_own_model(self):
        # A subagent's settings copy carries the parent's model, but the
        # subagent runs on its own override: without an explicit
        # /compact_model the compaction must use the subagent's model,
        # not the parent's model frozen into the settings copy.
        settings = SimpleNamespace(**vars(AUTO_SETTINGS))
        settings.compact_model = None
        parent = mock_ctx(settings=settings)
        ctx = parent.new_subagent_context(
            Conversation(_big_conversation()), model='auto:smart')
        seen: dict = {}

        async def fake_run_llm(run_ctx, **kwargs):
            seen['model'] = run_ctx.model
            return 'THE SUMMARY'

        with unittest.mock.patch.object(compaction, 'run_llm', fake_run_llm):
            self.assertTrue(await compaction.auto_compact_if_needed(ctx))

        self.assertEqual(seen['model'], 'auto:smart')
        self.assertNotEqual(seen['model'], settings.model)

    async def test_subagent_refusal_is_false_and_keeps_the_history(self):
        # Threshold 1 fires on any conversation; the tiny history is then
        # refused by the size floor, which surfaces as a plain False -
        # never an exception, and the conversation is untouched.
        settings = SimpleNamespace(**vars(AUTO_SETTINGS))
        settings.compact_auto_tokens = 1
        conversation = Conversation([
            {'role': 'system', 'content': 'prompt'},
            {'role': 'user', 'content': 'hi'}])
        ctx = _sub_ctx(conversation, settings)

        async def fail_run_llm(ctx, **kwargs):
            self.fail('a refused compaction must not reach run_llm')

        with unittest.mock.patch.object(compaction, 'run_llm', fail_run_llm):
            self.assertFalse(await compaction.auto_compact_if_needed(ctx))
        self.assertEqual(ctx.conversation, conversation)


if __name__ == '__main__':
    unittest.main()
