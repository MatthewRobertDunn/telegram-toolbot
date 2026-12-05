"""Unit tests for background subagents (no network)."""

import asyncio
import json
import os
import sys
import unittest
import unittest.mock
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from handlers import run_llm as run_llm_mod
from handlers.presenter import NullPresenter, TelegramPresenter
from agent_inbox import (SubagentInbox, SubagentMessage, SubagentStatus,
                          address, bump_conversation_epoch, clear_main_inbox,
                          get_main_inbox)
from agent_context import (SubagentContext,
                                 AgentContext)
from conversation import Conversation, ConversationMessageType
from messaging import Messaging
from mock_context import mock_ctx
from persistence import conversation_store
from tokens import TOKENS_PER_CHAR
from tool_registry import PARENT, SUBAGENT, ToolSurface, all_tools, surface_for
from tool_registration import register_tools
from tools import subagent as subagent_mod
from tools.subagent import (
    MAX_RECORDS,
    MAX_SUBAGENTS,
    SubagentRecord,
    cancel_all_subagents,
    format_duration,
    get_main_inbox,
    restore_subagents,
    subagent_list,
    subagent_send_to_parent,
    subagent_start,
    subagent_steer,
    subagent_stop,
)

SETTINGS = SimpleNamespace(
    show_tool_output=False, model='m', temperature=1.0, top_p=0.95,
    subagent_model='sub-m', thinking_keep=False)


def _text(tokens: int) -> str:
    """A string that token_count() estimates at exactly `tokens` tokens."""
    return 'x' * int(tokens / TOKENS_PER_CHAR)


def _big_conversation() -> list:
    """Two exchanges totalling just over 30k estimated tokens."""
    return [
        {'role': 'system', 'content': 'system prompt'},
        {'role': 'user', 'content': _text(8_000) + ' first question'},
        {'role': 'assistant', 'content': _text(8_000) + ' first answer'},
        {'role': 'user', 'content': _text(8_000) + ' second question'},
        {'role': 'assistant', 'content': _text(8_000) + ' second answer'},
    ]


def _ctx(user_id: int = 997, thread_id: int | None = None):
    # A bot stub just for the typing indicator every queued item sends;
    # anything that really posts has to be stubbed by the test that cares
    # about it. A private user id keeps subagent rows out of other test
    # modules' way (the suite shares one isolated database). The inbox is
    # the real durable queue: each operation opens and closes its own
    # connection, so nothing is held between tests.
    ctx = mock_ctx(user_id=user_id, message_thread_id=thread_id,
                   settings=SETTINGS, conversation=[],
                   bot=SimpleNamespace(
                       send_chat_action=unittest.mock.AsyncMock()))
    return ctx


def _record(ctx, sid: str = 'sub1', *, description: str = 'Job',
            **kwargs) -> SubagentRecord:
    """A record with an inbox wired to the context's user/thread."""
    return SubagentRecord(
        id=sid, description=description, parent=ctx,
        inbox=SubagentInbox(
            address(ctx.user_id, ctx.message_thread_id, sid)),
        **kwargs)



def _fake_store(**overrides) -> tuple[Any, SimpleNamespace]:
    """A stand-in conversation_store plus its patch.

    Patching the module *on subagent_mod* alone keeps sqlite out of unit
    tests without touching the real store other modules use.
    """
    fake = SimpleNamespace(
        save_conversation=unittest.mock.AsyncMock(),
        load_conversation=unittest.mock.AsyncMock(return_value=None),
        load_subagent_rows=unittest.mock.AsyncMock(return_value=[]),
        update_subagent_status=unittest.mock.AsyncMock(),
        delete_thread_subagents=unittest.mock.AsyncMock(return_value=0),
    )
    for name, value in overrides.items():
        setattr(fake, name, value)
    return unittest.mock.patch.object(subagent_mod, 'conversation_store',
                                      fake), fake


def _chunk(content=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
        content=content, reasoning_content=None,
        tool_calls=None), finish_reason=None)])


def _fake_client(captured, chunks):
    async def fake_create(**kwargs):
        captured.update(kwargs)

        async def stream():
            for c in chunks:
                yield c
        return stream()
    return SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=fake_create)))


class TestInboxDrain(unittest.IsolatedAsyncioTestCase):

    async def test_inbox_messages_land_in_conversation(self):
        ctx = _ctx()
        inbox = SubagentInbox(address(997, None, '0'))
        await inbox.send(SubagentMessage(
            id='abc', state=SubagentStatus.IDLE, description='T',
            result='done stuff'))
        captured = {}
        with unittest.mock.patch.object(
                run_llm_mod, 'client',
                _fake_client(captured, [_chunk('reply')])):
            result = await run_llm_mod.run_llm(ctx, inbox=inbox)
        self.assertEqual(result, 'reply')
        users = [m for m in ctx.conversation.messages if m['role'] == 'user']
        self.assertEqual(len(users), 1)
        self.assertIn('done stuff', users[0]['content'])
        self.assertIn('done stuff', captured['messages'][-1]['content'])

    async def test_no_inbox_means_no_user_turn(self):
        ctx = _ctx()
        with unittest.mock.patch.object(
                run_llm_mod, 'client',
                _fake_client({}, [_chunk('reply')])):
            result = await run_llm_mod.run_llm(ctx)
        self.assertEqual(result, 'reply')
        self.assertEqual(
            [m for m in ctx.conversation.messages if m['role'] == 'user'], [])

    async def test_no_tools_by_default(self):
        ctx = _ctx()
        captured = {}
        with unittest.mock.patch.object(
                run_llm_mod, 'client',
                _fake_client(captured, [_chunk('reply')])):
            await run_llm_mod.run_llm(ctx)
        self.assertNotIn('tools', captured)


class TestToolSets(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Register the real tool surface once; surface_for reads the
        # registry.
        register_tools()

    def test_parent_tools_exclude_send_to_parent(self):
        names = {t['function']['name'] for t in surface_for(PARENT).definitions}
        self.assertIn('subagent_start', names)
        self.assertIn('subagent_list', names)
        self.assertIn('subagent_stop', names)
        self.assertIn('subagent_steer', names)
        # Subagent-only: the parent loop never offers it, so a parent
        # hallucinating the name gets 'Unknown tool' instead of a
        # self-addressed note.
        self.assertNotIn('subagent_send_to_parent', names)

    def test_subagent_tools_have_no_subagent_controls(self):
        names = {t['function']['name'] for t in surface_for(SUBAGENT).definitions}
        self.assertIn('subagent_send_to_parent', names)
        for name in ('bash', 'read', 'write', 'web_search', 'python',
                     'journal_add', 'memory_set'):
            self.assertIn(name, names)
        # Chat-writing tools are never offered: they would have no way to
        # act (a subagent context has no messaging handle).
        for name in ('subagent_start', 'subagent_list', 'subagent_stop',
                     'subagent_steer', 'send_file'):
            self.assertNotIn(name, names)
        # The tools that would post keep their name but swap
        # implementation, so the subagent still has them.
        self.assertIn('read_image', names)
        self.assertIn('generate_image', names)
        self.assertNotIn('read_image_subagent', names)
        self.assertNotIn('generate_image_subagent', names)

    def test_surface_pairs_definitions_with_implementations(self):
        # definitions and functions come from one registry view, so a
        # name the model is offered is always executable and vice versa.
        for role in (PARENT, SUBAGENT):
            surface = surface_for(role)
            names = {t['function']['name'] for t in surface.definitions}
            self.assertEqual(set(surface.functions), names)

class TestSubagentContextWiring(unittest.IsolatedAsyncioTestCase):
    # Subagents run on their own silent context; their mail and wakeups go
    # through the parent's interactive one.

    async def test_run_llm_gets_an_isolated_silent_context(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation)
        captured: dict = {}

        async def fake_run_llm(ctx, **kwargs):
            captured['ctx'] = ctx
            captured['kwargs'] = kwargs
            return 'done'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        fake_run_llm), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='sub-m')

        sub_ctx = captured['ctx']
        self.assertIsInstance(sub_ctx, SubagentContext)
        self.assertNotIsInstance(sub_ctx, AgentContext)
        self.assertFalse(hasattr(sub_ctx, 'messaging'))
        self.assertIs(sub_ctx.conversation, conversation)
        self.assertIsNot(sub_ctx.user_data, parent.user_data)
        self.assertEqual(sub_ctx.model, 'sub-m')
        # The context carries the run's identity, so the durability hook
        # can persist the row without reaching back to the parent.
        self.assertEqual(sub_ctx.id, 'sub1')
        self.assertEqual(sub_ctx.description, 'Job')
        self.assertEqual(sub_ctx.message_thread_id, parent.message_thread_id)
        self.assertEqual(record.status, SubagentStatus.IDLE)
        # The run is over: sqlite keeps the history, the record drops it.
        self.assertIsNone(record.conversation)
        store.save_conversation.assert_awaited_once()
        self.assertEqual(store.save_conversation.call_args.kwargs['status'],
                         'idle')

    async def test_completion_persists_and_notifies_idle(self):
        parent = _ctx()
        record = _record(parent, conversation=Conversation())
        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        unittest.mock.AsyncMock(
                                            return_value='done')), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()) as notify, \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='m')

        self.assertIs(record.status, SubagentStatus.IDLE)
        store.save_conversation.assert_awaited_once()
        self.assertEqual(store.save_conversation.call_args.kwargs['status'],
                         'idle')
        receipt = notify.call_args.args[1]
        self.assertIs(receipt.state, SubagentStatus.IDLE)
        self.assertEqual(receipt.result, 'done')

    async def test_cancelled_run_marks_idle_without_payload_save(self):
        parent = _ctx()
        record = _record(parent, conversation=Conversation())

        async def hanging(*args, **kwargs):
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()) as notify, \
            store_patch:
            task = asyncio.create_task(
                subagent_mod._run_subagent(parent, record, model='m'))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertIs(record.status, SubagentStatus.IDLE)
        self.assertIsNone(record.conversation)
        # Only the status changes: a cancelled payload may be inconsistent.
        store.update_subagent_status.assert_awaited_once()
        self.assertEqual(
            store.update_subagent_status.call_args.args[3], 'idle')
        store.save_conversation.assert_not_awaited()
        self.assertIs(notify.call_args.args[1].state, SubagentStatus.IDLE)

    async def test_send_to_parent_uses_the_parent_context(self):
        parent = _ctx()
        record = SubagentRecord(id='sub1', description='Job',
                                conversation=Conversation(), parent=parent)
        conversation = record.conversation
        assert conversation is not None
        sub_ctx = parent.new_subagent_context(conversation)
        token = subagent_mod._current_subagent.set(record)
        try:
            with unittest.mock.patch.object(
                    subagent_mod, '_notify_parent',
                    unittest.mock.AsyncMock()) as notify:
                result = await subagent_send_to_parent(sub_ctx, 'half done')
        finally:
            subagent_mod._current_subagent.reset(token)
        self.assertIn('sent', result.lower())
        parent_arg, message = notify.call_args.args
        # Not the silent context: running the parent loop against it would
        # write into the subagent's history and post nothing.
        self.assertIs(parent_arg, parent)
        self.assertEqual(message.id, 'sub1')
        self.assertEqual(message.description, 'Job')
        self.assertEqual(message.result, 'half done')


class TestRunSubagentOnChange(unittest.IsolatedAsyncioTestCase):
    # _run_subagent hands run_llm an on_change hook that persists the
    # RUNNING row mid-run, so every completed round survives a crash and
    # the record resumes from the last persisted payload.

    async def test_mid_run_change_persists_the_running_row(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation)
        # record.model stays None: the hook must fall back to the run's model.
        captured: dict = {}

        async def fake_run_llm(ctx, **kwargs):
            captured['on_change'] = kwargs['on_change']
            conversation.add_tool('round output', 'c1')
            await kwargs['on_change'](ctx)
            return 'done'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        fake_run_llm), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='sub-m')

        self.assertIsNotNone(captured['on_change'])
        # Two writes: the RUNNING one from the hook, then the final IDLE.
        self.assertEqual(store.save_conversation.await_count, 2)
        mid = store.save_conversation.await_args_list[0]
        self.assertEqual(mid.args[:2], (parent.user_id,
                                        parent.message_thread_id))
        self.assertIs(mid.args[2], conversation)
        self.assertEqual(mid.args[3], 'sub1')
        self.assertEqual(mid.kwargs['status'], 'running')
        self.assertEqual(mid.kwargs['description'], 'Job')
        self.assertEqual(mid.kwargs['model'], 'sub-m')
        final = store.save_conversation.await_args_list[1]
        self.assertEqual(final.kwargs['status'], 'idle')

    async def test_mid_run_change_keeps_the_record_model(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation, model='own-m')

        async def fake_run_llm(ctx, **kwargs):
            await kwargs['on_change'](ctx)
            return 'done'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        fake_run_llm), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='other-m')

        # The record's own model wins, so a resume keeps using it.
        self.assertEqual(
            store.save_conversation.await_args_list[0].kwargs['model'],
            'own-m')

    async def test_completion_saves_idle_and_drops_the_history(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation)

        async def fake_run_llm(ctx, **kwargs):
            await kwargs['on_change'](ctx)
            return 'done'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        fake_run_llm), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='m')

        self.assertIs(record.status, SubagentStatus.IDLE)
        # sqlite keeps the history; the record drops it.
        self.assertIsNone(record.conversation)
        self.assertEqual(store.save_conversation.await_args_list[-1].kwargs[
            'status'], 'idle')

    async def test_cancelled_run_uses_a_status_only_update(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation)
        started = asyncio.Event()

        async def hanging(ctx, **kwargs):
            # A round completes, then the task hangs until stopped: the
            # mid-run save is the only payload write of the run.
            await kwargs['on_change'](ctx)
            started.set()
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            task = asyncio.create_task(
                subagent_mod._run_subagent(parent, record, model='m'))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertIs(record.status, SubagentStatus.IDLE)
        self.assertIsNone(record.conversation)
        # Only the status changes on cancellation: the mid-run payload save
        # must not be followed by an IDLE payload write.
        store.update_subagent_status.assert_awaited_once()
        self.assertEqual(
            store.update_subagent_status.call_args.args[3], 'idle')
        self.assertEqual(
            [call.kwargs['status']
             for call in store.save_conversation.await_args_list],
            ['running'])

    async def test_failure_persists_failed_status(self):
        parent = _ctx()
        conversation = Conversation()
        record = _record(parent, conversation=conversation)

        async def boom(ctx, **kwargs):
            await kwargs['on_change'](ctx)
            raise RuntimeError('kaboom')

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', boom), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_mod._run_subagent(parent, record, model='m')

        self.assertIs(record.status, SubagentStatus.FAILED)
        self.assertIsNone(record.conversation)
        store.update_subagent_status.assert_awaited_once()
        self.assertEqual(
            store.update_subagent_status.call_args.args[3], 'failed')


class TestRunSubagentAutoCompact(unittest.IsolatedAsyncioTestCase):
    # The before_completion hook _run_subagent hands run_llm: above the
    # threshold the run compacts its own context silently and persists the
    # checkpoint through the RUNNING-row path before asking the model.

    async def test_run_compacts_silently_and_persists_the_checkpoint(self):
        parent = _ctx()
        parent.settings = SimpleNamespace(  # type: ignore[assignment]
            show_tool_output=False, model='m', temperature=1.0, top_p=0.95,
            subagent_model='sub-m', thinking_keep=False,
            compact_auto_tokens=25_000, compact_model='compact-m')
        conversation = Conversation(_big_conversation())
        record = _record(parent, conversation=conversation)
        calls: list = []
        contents = ['THE SUMMARY', 'final report']

        async def fake_create(**kwargs):
            calls.append(kwargs)
            content = contents.pop(0)

            async def stream():
                yield _chunk(content)
            return stream()

        store_patch, store = _fake_store()
        send = unittest.mock.AsyncMock(return_value=[])
        with unittest.mock.patch.object(
                run_llm_mod, 'client',
                SimpleNamespace(chat=SimpleNamespace(
                    completions=SimpleNamespace(create=fake_create)))), \
                unittest.mock.patch.object(Messaging, 'send_message', send), \
                unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                           unittest.mock.AsyncMock()) as notify, \
                store_patch:
            await subagent_mod._run_subagent(parent, record, model='sub-m')

        # The run completed on its compacted context: the completion
        # request (the second one - the first is the summary run) was
        # built from the checkpoint.
        self.assertIs(record.status, SubagentStatus.IDLE)
        self.assertEqual(len(calls), 2)
        request = calls[1]['messages']
        self.assertEqual([m['role'] for m in request], ['system', 'user'])
        self.assertIn('<conversation-checkpoint>', request[1]['content'])
        self.assertIn('THE SUMMARY', request[1]['content'])
        self.assertNotIn('first question', request[1]['content'])
        # The RUNNING-row save - the hook's persistence, before the
        # request - already carried the compacted conversation.
        running = store.save_conversation.await_args_list[0]
        self.assertEqual(running.kwargs['status'], 'running')
        self.assertIn('<conversation-checkpoint>',
                      running.args[2].messages[1]['content'])
        # Silence: nothing was posted anywhere - the run context has no
        # messaging to post with, and the parent heard only the single
        # end-of-run inbox receipt.
        send.assert_not_awaited()
        notify.assert_awaited_once()
        self.assertIs(notify.call_args.args[1].state, SubagentStatus.IDLE)


class TestManager(unittest.IsolatedAsyncioTestCase):

    async def test_start_list_send_stop(self):
        ctx = _ctx()

        async def hanging(*args, **kwargs):
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            unittest.mock.patch.object(Messaging, 'send_message',
                                       unittest.mock.AsyncMock(
                                           return_value=[])), \
            store_patch:
            started = await subagent_start(ctx, 'Task', 'Do it')
            sid = next(iter(ctx.subagents))
            self.assertIn(sid, started)
            # The initial row lands before the task exists.
            self.assertEqual(store.save_conversation.call_args.kwargs['status'],
                             'running')

            listed = await subagent_list(ctx)
            self.assertIn(sid, listed)
            self.assertIn('Task', listed)

            record = ctx.subagents[sid]
            self.assertIs(get_main_inbox(ctx),
                          ctx.main_inbox)

            # Let the task start (it is the task's own cleanup, not the
            # stop, that finishes the record).
            await asyncio.sleep(0)

            result = await subagent_steer(ctx, sid, 'go left')
            self.assertIn('queued', result)
            assert record.inbox is not None
            queued = await record.inbox.dequeue()
            assert queued is not None
            self.assertEqual(queued.result, 'go left')

            self.assertIn('Error', await subagent_steer(ctx, 'nope', 'x'))

            stopped = await subagent_stop(ctx, sid)
            self.assertIn('Stopped', stopped)
            # subagent_stop only cancels: the task's own cancellation
            # handler is what finishes the record as IDLE (resumable).
            self.assertIs(record.status, SubagentStatus.RUNNING)
            assert record.task is not None
            with self.assertRaises(asyncio.CancelledError):
                await record.task
            self.assertIs(record.status, SubagentStatus.IDLE)
            self.assertIn('already idle',
                          await subagent_stop(ctx, sid))
            self.assertIn('Error', await subagent_stop(ctx, 'nope'))

    async def test_start_rejects_empty_description(self):
        ctx = _ctx()
        for bad in ('', '   '):
            result = await subagent_start(ctx, bad, 'Do it')
            self.assertIn('Error', result)
        self.assertEqual(ctx.subagents, {})

    async def test_send_to_parent_queues_for_main(self):
        parent = _ctx()
        record = SubagentRecord(id='abc', description='T',
                                conversation=Conversation([]), parent=parent)
        token = subagent_mod._current_subagent.set(record)
        try:
            with unittest.mock.patch.object(
                    subagent_mod, '_notify_parent',
                    unittest.mock.AsyncMock()) as notify:
                result = await subagent_send_to_parent(parent,
                                                       'halfway there')
        finally:
            subagent_mod._current_subagent.reset(token)
        self.assertIn('sent', result.lower())
        notify.assert_awaited_once()
        self.assertIn('halfway there', notify.call_args.args[1].result)
        self.assertEqual(notify.call_args.args[1].id, 'abc')

    async def test_send_to_parent_without_record_is_an_error(self):
        ctx = _ctx()
        result = await subagent_send_to_parent(ctx, 'hello?')
        self.assertIn('Error', result)

    async def test_cancel_all(self):
        ctx = _ctx()

        async def hanging(*args, **kwargs):
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_start(ctx, 'A', 'x')
            await subagent_start(ctx, 'B', 'y')
            self.assertEqual(len(ctx.subagents), 2)
            records = list(ctx.subagents.values())
            task = cancel_all_subagents(ctx)
            self.assertEqual(ctx.subagents, {})
            if task is not None:
                await task
            for record in records:
                self.assertTrue(record.notified)
                if record.task is not None:
                    try:
                        await record.task
                    except asyncio.CancelledError:
                        pass
        # The persisted rows are deleted so a later restore cannot revive
        # the work /start discarded.
        store.delete_thread_subagents.assert_awaited_once_with(ctx.user_id,
                                                              None)


class TestSubagentStartModel(unittest.IsolatedAsyncioTestCase):
    # subagent_start's optional model overrides the per-user subagent model
    # setting; anything blank is no override, so the setting decides.

    async def _started_model(self, ctx, **kwargs) -> str:
        captured: dict = {}

        async def fake_run_llm(ctx, **kw):
            captured['model'] = ctx.model
            return 'done'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm',
                                        fake_run_llm), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_start(ctx, 'Task', 'Do it', **kwargs)
            record = next(iter(ctx.subagents.values()))
            assert record.task is not None
            await record.task
        # The same model is persisted for a later resume.
        self.assertEqual(store.save_conversation.call_args.kwargs['model'],
                         captured['model'])
        return captured['model']

    async def test_explicit_model_overrides_the_setting(self):
        ctx = _ctx()
        self.assertEqual(await self._started_model(ctx, model='fast-m'),
                         'fast-m')

    async def test_omitted_model_uses_the_setting(self):
        ctx = _ctx()
        self.assertEqual(await self._started_model(ctx), 'sub-m')

    async def test_blank_model_is_no_override(self):
        # A model can send "" for an optional string; that is not a model
        # id, so the setting stays in charge instead of failing the run.
        ctx = _ctx()
        self.assertEqual(await self._started_model(ctx, model='   '), 'sub-m')

    def test_model_is_declared_optional(self):
        register_tools()
        tool = next(t for t in all_tools() if t.name == 'subagent_start')
        self.assertEqual(tool.properties['model']['type'], 'string')
        self.assertNotIn('model', tool.required)


def _fake_bot():
    bot = unittest.mock.AsyncMock()
    bot.send_message.side_effect = lambda *a, **k: SimpleNamespace(
        message_id=7)
    return bot


class TestParentWakeup(unittest.IsolatedAsyncioTestCase):
    # Always-enqueue wakeup protocol: every delivery schedules one wakeup
    # job. The first job drains the whole inbox, the rest no-op on the
    # empty inbox.

    @staticmethod
    def _draining_run_llm():
        async def fake_run_llm(ctx, **kwargs):
            inbox = kwargs.get('inbox')
            if inbox is not None:
                while True:
                    message = await inbox.dequeue()
                    if message is None:
                        break
                    ctx.conversation.add_user(message.format())
                    await inbox.acknowledge(message)
            return 'ack'
        return fake_run_llm

    async def _patch_generation(self, run_llm_mock=None):
        from handlers import generation_queue as gq
        # The worker persists after every job; keep tests off sqlite.
        saver = unittest.mock.patch(
            'persistence.conversation_store.save_conversation',
            unittest.mock.AsyncMock())
        run = unittest.mock.patch.object(
            gq, 'run_llm', run_llm_mock or self._draining_run_llm())
        send = unittest.mock.patch.object(
            Messaging, 'send_message',
            unittest.mock.AsyncMock(return_value=[1]))
        return saver, run, send

    async def test_idle_mail_wakes_the_parent_and_drains_it(self):
        from handlers import generation_queue as gq
        ctx = _ctx()
        await get_main_inbox(ctx).send(SubagentMessage(
            id='abc', state=SubagentStatus.IDLE, description='T',
            result='done stuff'))
        saver, run, send = await self._patch_generation()
        with saver, run, send:
            await subagent_mod._wakeup_parent(ctx, epoch=0)
        self.assertTrue(await get_main_inbox(ctx).empty())
        users = [m for m in ctx.conversation.messages if m['role'] == 'user']
        self.assertIn('done stuff', users[0]['content'])

    async def test_busy_mail_queues_behind_the_current_job(self):
        from handlers import generation_queue as gq
        ctx = _ctx()
        release = asyncio.Event()

        async def blocker():
            await release.wait()

        async def main():
            saver, run, send = await self._patch_generation()
            with saver, run, send:
                # The parent is busy: its job is in the worker already.
                busy = asyncio.ensure_future(gq.submit_task(ctx, blocker))
                await asyncio.sleep(0)
                await get_main_inbox(ctx).send(SubagentMessage(
                    id='abc', state=SubagentStatus.IDLE, description='T',
                    result='late report'))
                wakeup = subagent_mod.ensure_parent_wakeup(ctx)
                await asyncio.sleep(0)  # the wakeup submits its own item
                release.set()
                await busy
                await wakeup
            # The queued wakeup ran after the busy job and drained the
            # mail that arrived mid-job.
            self.assertTrue(await get_main_inbox(ctx).empty())
            users = [m for m in ctx.conversation.messages
                     if m['role'] == 'user']
            self.assertIn('late report', users[0]['content'])

        await asyncio.wait_for(main(), 5)

    async def test_five_notifications_drain_without_loss(self):
        ctx = _ctx()
        inbox = get_main_inbox(ctx)
        for i in range(5):
            await inbox.send(SubagentMessage(
                id=f's{i}', state=SubagentStatus.IDLE, description='T',
                result=f'report {i}'))
        saver, run, send = await self._patch_generation()
        with saver, run, send:
            wakeups = [subagent_mod.ensure_parent_wakeup(ctx)
                       for _ in range(5)]
            await asyncio.gather(*wakeups)
        # Every delivery landed exactly once; the redundant wakeups
        # no-oped instead of generating again.
        self.assertTrue(await inbox.empty())
        users = [m for m in ctx.conversation.messages if m['role'] == 'user']
        self.assertEqual(len(users), 5)

    async def test_empty_or_drained_inbox_never_generates(self):
        # Two ways the inbox can be empty when a wakeup job runs: nothing
        # ever arrived, or an earlier wakeup already drained the mail. A
        # drained one still submits its job, but that job must return
        # before any generation instead of replying again.
        from handlers import generation_queue as gq
        for scenario in ('drained', 'never-populated'):
            with self.subTest(scenario=scenario):
                ctx = _ctx()
                submitted: list = []
                run_llm_mock = unittest.mock.AsyncMock(return_value='ack')

                async def fake_submit(ctx, job, _submitted=submitted):
                    _submitted.append(job)

                inbox = get_main_inbox(ctx)
                if scenario == 'drained':
                    await inbox.send(SubagentMessage(
                        id='abc', state=SubagentStatus.IDLE,
                        description='T', result='report'))
                with unittest.mock.patch.object(gq, 'submit_task',
                                                fake_submit), \
                        unittest.mock.patch.object(gq, 'run_llm',
                                                   run_llm_mock):
                    await subagent_mod._wakeup_parent(ctx, epoch=0)
                    if scenario == 'drained':
                        self.assertEqual(len(submitted), 1)
                        # Drain the inbox before the queued job's turn.
                        queued = await inbox.dequeue()
                        assert queued is not None
                        await inbox.acknowledge(queued)
                        await submitted[0]()
                        self.assertEqual(len(submitted), 1)
                    else:
                        self.assertEqual(submitted, [])
                run_llm_mock.assert_not_awaited()

    async def test_stale_epoch_skips_entirely(self):
        from handlers import generation_queue as gq
        ctx = _ctx()
        await get_main_inbox(ctx).send(SubagentMessage(
            id='abc', state=SubagentStatus.IDLE, description='T',
            result='old report'))
        submitted: list = []

        async def fake_submit(ctx, job):
            submitted.append(job)

        run_llm_mock = unittest.mock.AsyncMock(return_value='ack')
        with unittest.mock.patch.object(gq, 'submit_task', fake_submit), \
                unittest.mock.patch.object(gq, 'run_llm', run_llm_mock):
            # /start bumped the epoch after this wakeup was scheduled.
            bump_conversation_epoch(ctx)
            await subagent_mod._wakeup_parent(ctx, epoch=0)
        self.assertEqual(submitted, [])
        run_llm_mock.assert_not_awaited()

    async def test_cancel_all_clears_the_inbox(self):
        ctx = _ctx()
        inbox = get_main_inbox(ctx)
        await inbox.send(SubagentMessage(
            id='abc', state=SubagentStatus.IDLE, description='T',
            result='report'))
        purge = cancel_all_subagents(ctx)
        if purge is not None:
            await purge
        # Stale mail is dropped, so any wakeup already queued no-ops on
        # the empty inbox instead of replying into a reset conversation.
        # clear_main_inbox drops the queue rather than draining it, so
        # the installed inbox is a fresh (empty) one - either way the
        # report mail is gone; assert both facts so a no-op clear cannot
        # hide behind get_main_inbox's auto-creation.
        self.assertIsNot(get_main_inbox(ctx), inbox)
        self.assertTrue(await get_main_inbox(ctx).empty())

    async def test_late_steer_to_failed_subagent_is_dropped(self):
        ctx = _ctx()
        record = SubagentRecord(
            id='abc', description='Job', parent=ctx,
            inbox=SubagentInbox(address(ctx.user_id, None, 'abc')))
        record.finish(SubagentStatus.FAILED)
        ctx.subagents['abc'] = record
        with unittest.mock.patch.object(
                subagent_mod, 'ensure_parent_wakeup') as wake:
            result = await subagent_steer(ctx, 'abc', 'too late')
        self.assertIn('Error', result)
        assert record.inbox is not None
        self.assertTrue(await record.inbox.empty())
        wake.assert_not_called()
        self.assertTrue(await get_main_inbox(ctx).empty())


class TestInboxCutoff(unittest.IsolatedAsyncioTestCase):

    async def test_mail_during_final_round_waits_for_next_turn(self):
        # Cutoff is request time: mail arriving mid-flight stays queued
        # for the next turn instead of extending this one.
        ctx = _ctx()
        inbox = get_main_inbox(ctx)
        calls = []

        async def fake_create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                await inbox.send(SubagentMessage(
                    id='xyz', state=SubagentStatus.IDLE, description='T',
                    result='done stuff'))

            async def stream():
                yield _chunk('reply %d' % len(calls))
            return stream()

        fake_client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create)))
        with unittest.mock.patch.object(
                run_llm_mod, 'client', fake_client):
            result = await run_llm_mod.run_llm(ctx, inbox=inbox)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result, 'reply 1')
        # Still queued: the next turn's top-of-loop drain picks it up.
        pending = await inbox.dequeue()
        assert pending is not None
        self.assertEqual(pending.result, 'done stuff')
        # The row is consumed here so it does not leak into the next
        # test's drain over the same main-inbox address.
        await inbox.acknowledge(pending)


class TestSubagentLimits(unittest.IsolatedAsyncioTestCase):

    async def test_max_subagents_cap(self):
        ctx = _ctx()

        async def hanging(*args, **kwargs):
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            for _ in range(MAX_SUBAGENTS):
                await subagent_start(ctx, 'T', 'x')
            denied = await subagent_start(ctx, 'T', 'one too many')
            self.assertIn('too many', denied)
            self.assertEqual(
                len(ctx.subagents), MAX_SUBAGENTS)
            records = list(ctx.subagents.values())
            purge = cancel_all_subagents(ctx)
            if purge is not None:
                await purge
            for record in records:
                if record.task is not None:
                    try:
                        await record.task
                    except asyncio.CancelledError:
                        pass

    async def test_finished_records_pruned(self):
        ctx = _ctx()
        subs = subagent_mod.get_subagents(ctx)
        for i in range(MAX_RECORDS):
            subs[f'old{i}'] = SubagentRecord(
                id=f'old{i}', description='old',
                status=SubagentStatus.IDLE, parent=ctx)

        async def hanging(*args, **kwargs):
            await asyncio.sleep(60)
            return 'never'

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', hanging), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()), \
            store_patch:
            await subagent_start(ctx, 'New', 'x')
            purge = cancel_all_subagents(ctx)
            if purge is not None:
                await purge
            for record in subs.values():
                if record.task is not None:
                    try:
                        await record.task
                    except asyncio.CancelledError:
                        pass
        self.assertEqual(len(subs), MAX_RECORDS)
        self.assertNotIn('old0', subs)

    async def test_failed_subagent_notifies(self):
        ctx = _ctx()

        async def boom(*args, **kwargs):
            raise RuntimeError('kaboom')

        store_patch, store = _fake_store()
        with unittest.mock.patch.object(subagent_mod, 'run_llm', boom), \
            unittest.mock.patch.object(subagent_mod, '_notify_parent',
                                       unittest.mock.AsyncMock()) as notify, \
            unittest.mock.patch.object(Messaging, 'send_message',
                                       unittest.mock.AsyncMock(
                                           return_value=[])) as send, \
            store_patch:
            await subagent_start(ctx, 'Label', 'Task')
            record = next(iter(ctx.subagents.values()))
            assert record.task is not None
            await record.task
        self.assertEqual(record.status, 'failed')
        self.assertTrue(record.notified)
        # The failure is persisted, and the in-memory history dropped.
        store.update_subagent_status.assert_awaited_once()
        self.assertEqual(
            store.update_subagent_status.call_args.args[3], 'failed')
        self.assertIsNone(record.conversation)
        # Single path: nothing goes straight to Telegram; the inbox
        # receipt (carrying the detail) is the only user-visible signal.
        send.assert_not_awaited()
        notify.assert_awaited_once()
        self.assertIn('kaboom', notify.call_args.args[1].result)


class TestSubagentListDurations(unittest.IsolatedAsyncioTestCase):

    def test_format_duration(self):
        self.assertEqual(format_duration(0), '0s')
        self.assertEqual(format_duration(45), '45s')
        self.assertEqual(format_duration(83), '1m23s')
        self.assertEqual(format_duration(2 * 3600 + 4 * 60), '2h04m')

    async def test_running_shows_elapsed(self):
        import time
        from conversation import Conversation
        ctx = _ctx()
        rec = SubagentRecord(
            id='abc123', description='Research',
            conversation=Conversation(), parent=ctx,
            started_at=time.monotonic() - 83)
        ctx.subagents = {'abc123': rec}
        text = await subagent_list(ctx)
        self.assertIn('abc123', text)
        self.assertIn('running 1m23s', text)

    async def test_idle_shows_no_duration(self):
        import time
        ctx = _ctx()
        rec = SubagentRecord(
            id='abc123', description='Research', parent=ctx,
            started_at=time.monotonic() - 125)
        rec.finish(SubagentStatus.IDLE)
        # Pin the end so the assertion is deterministic.
        rec.ended_at = rec.started_at + 125
        ctx.subagents = {'abc123': rec}
        text = await subagent_list(ctx)
        self.assertIn('[idle]', text)
        self.assertNotIn('2m05s', text)
        self.assertNotIn('running', text)

    async def test_failed_shows_no_duration(self):
        import time
        ctx = _ctx()
        rec = SubagentRecord(
            id='dead01', description='Research', parent=ctx,
            started_at=time.monotonic() - 125)
        rec.finish(SubagentStatus.FAILED)
        rec.ended_at = rec.started_at + 125
        ctx.subagents = {'dead01': rec}
        text = await subagent_list(ctx)
        self.assertIn('[failed]', text)
        self.assertNotIn('2m05s', text)


class TestAnnounceTools(unittest.IsolatedAsyncioTestCase):

    async def _run_tool_turn(self, announce):
        from conversation import Conversation

        async def fake_tool(ctx):
            return 'tool output'

        setattr(fake_tool, '_needs_ctx', True)
        tool_defs = [{'type': 'function',
                      'function': {'name': 't', 'parameters': {}}}]
        chunk_tool = SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=None, reasoning_content=None,
                tool_calls=[SimpleNamespace(
                    index=0, id='c1',
                    function=SimpleNamespace(
                        name='t', arguments='{}'))]))])
        streams = [[chunk_tool], [_chunk('done')]]
        calls = []

        async def fake_create(**kwargs):
            stream = streams.pop(0)

            async def gen():
                for c in stream:
                    yield c
            return gen()

        fake_client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create)))
        ctx = _ctx()
        ctx.bot = _fake_bot()
        ctx.settings = SimpleNamespace(  # type: ignore[assignment]
            show_tool_output=True, model='m', temperature=1.0, top_p=0.95)
        send = unittest.mock.AsyncMock(return_value=[9])
        run_ctx = ctx.detached_context(Conversation())
        with unittest.mock.patch.object(
                run_llm_mod, 'client', fake_client), \
            unittest.mock.patch.object(Messaging, 'send_json', send):
            result = await run_llm_mod.run_llm(
                run_ctx,
                tools=ToolSurface(definitions=tool_defs,
                                  functions={'t': fake_tool}),
                presenter=(NullPresenter() if not announce
                           else TelegramPresenter(run_ctx)))
        return result, send

    async def test_subagent_turns_stay_silent(self):
        result, send = await self._run_tool_turn(announce=False)
        self.assertEqual(result, 'done')
        send.assert_not_awaited()

    async def test_parent_turns_announce(self):
        result, send = await self._run_tool_turn(announce=True)
        self.assertEqual(result, 'done')
        send.assert_awaited_once()


class TestInboxReceipt(unittest.IsolatedAsyncioTestCase):

    async def _drain(self, message, announce, show_tool_output=True):
        from conversation import Conversation
        ctx = _ctx()
        ctx.bot = _fake_bot()
        ctx.settings = SimpleNamespace(  # type: ignore[assignment]
            show_tool_output=show_tool_output, model='m',
            temperature=1.0, top_p=0.95)
        conversation = Conversation()
        ctx.conversation = conversation
        inbox = SubagentInbox(address(997, None, '0'))
        await inbox.send(message)
        send = unittest.mock.AsyncMock(return_value=[9])
        ctx.messaging.send_collapsible = send
        await run_llm_mod._drain_inbox(
            ctx, inbox,
            presenter=TelegramPresenter(ctx) if announce else None)
        return conversation, send

    @staticmethod
    def _report(result='report'):
        return SubagentMessage(id='abc', state=SubagentStatus.IDLE,
                               description='Job', result=result)

    async def test_receipt_posted_and_linked(self):
        conversation, send = await self._drain(
            self._report(), True)

        send.assert_awaited_once()
        summary, body = send.call_args.args[0], send.call_args.args[1]
        # Collapsible receipt: summary names sender + state, body is full.
        self.assertIn('Subagent **abc** *Job* — idle', summary)
        self.assertEqual(body, 'report')
        # Its Telegram id is linked to the injected turn, so /undo
        # deletes the post along with the turn.
        user_turn = conversation.messages[-1]
        self.assertEqual(user_turn.get('role'), 'user')
        self.assertEqual(
            user_turn.message_type, ConversationMessageType.AGENT_MESSAGE)
        stored = (user_turn.get('custom') or {}).get('telegram_message_ids')
        self.assertEqual(stored, [9])

    async def test_receipt_carries_full_result(self):
        conversation, send = await self._drain(
            self._report('x' * 2000), True)

        send.assert_awaited_once()
        body = send.call_args.args[1]
        # No truncation: the details block collapses the full report.
        self.assertIn('x' * 2000, body)
        # The conversation turn keeps the full report for the model.
        self.assertIn('x' * 2000, conversation.messages[-1]['content'])

    async def test_receipt_empty_body_falls_back_to_state(self):
        conversation, send = await self._drain(
            SubagentMessage(id='abc', state=SubagentStatus.FAILED,
                            description='Job'), True)

        summary, body = send.call_args.args[0], send.call_args.args[1]
        self.assertIn('failed', summary)
        self.assertEqual(body, '(failed)')

    async def test_receipt_parent_note_summary(self):
        conversation, send = await self._drain(
            SubagentMessage(id='parent', state=SubagentStatus.RUNNING,
                            result='note'), True)

        summary, body = send.call_args.args[0], send.call_args.args[1]
        self.assertEqual(summary, 'Parent note')
        self.assertEqual(body, 'note')

    async def test_receipt_running_omits_state_suffix(self):
        conversation, send = await self._drain(
            SubagentMessage(id='abc', state=SubagentStatus.RUNNING,
                            description='Job', result='halfway'), True)

        summary = send.call_args.args[0]
        self.assertIn('Subagent **abc** *Job*', summary)
        self.assertNotIn('— running', summary)

    async def test_silent_when_receipt_disabled(self):
        # Two independent gates suppress the receipt (and leave the turn
        # unlinked): the subagent path never announces, or tool output is
        # turned off for the chat. Either way the mail is still drained.
        for announce, show_tool_output in ((False, True), (True, False)):
            with self.subTest(announce=announce,
                              show_tool_output=show_tool_output):
                conversation, send = await self._drain(
                    self._report('x'), announce,
                    show_tool_output=show_tool_output)
        
                send.assert_not_awaited()
                stored = (conversation.messages[-1].get('custom') or {}).get(
                    'telegram_message_ids')
                self.assertIsNone(stored)


class TestAgentMessageUndo(unittest.IsolatedAsyncioTestCase):

    async def test_undo_skips_agent_turns(self):
        from handlers import conversation_handlers
        bot = _fake_bot()
        ctx = mock_ctx(
            bot=bot,
            conversation=[
                {'role': 'user', 'content': 'human question'},
                {'role': 'assistant', 'content': 'human answer'},
            ])
        from agent_inbox import SubagentMessage
        ctx.conversation.add_user(
            SubagentMessage(id='abc', state=SubagentStatus.IDLE,
                            description='Job', result='report').format(),
            message_type=ConversationMessageType.AGENT_MESSAGE)
        ctx.conversation.add_assistant('noted')
        ctx.messaging.send_message = unittest.mock.AsyncMock(return_value=[1])
        await conversation_handlers.undo_turn(ctx)
        roles = [(m.get('role'), m.get('content'))
                 for m in ctx.conversation.messages]
        self.assertEqual(roles, [])


class TestSteerResume(unittest.IsolatedAsyncioTestCase):
    # Steering an idle record resumes it; the conversation is reloaded
    # from sqlite when the record no longer holds it.

    async def test_steer_idle_reloads_and_resumes(self):
        ctx = _ctx(user_id=971)
        record = SubagentRecord(id='abc', description='Job', parent=ctx,
                                model='m1', status=SubagentStatus.IDLE,
                                inbox=SubagentInbox(
                                    address(ctx.user_id, None, 'abc')))
        record.started_at = 0.0
        record.ended_at = 5.0
        record.notified = True
        ctx.subagents = {'abc': record}
        reloaded = Conversation([{'role': 'user', 'content': 'go'}])
        ran: dict = {}

        async def fake_run(parent, rec, model):
            ran['model'] = model
            ran['conversation'] = rec.conversation

        store_patch, store = _fake_store(
            load_conversation=unittest.mock.AsyncMock(return_value=reloaded))
        with store_patch, unittest.mock.patch.object(
                subagent_mod, '_run_subagent', fake_run):
            result = await subagent_steer(ctx, 'abc', 'continue please')
            self.assertIn('queued', result)
            self.assertIs(record.status, SubagentStatus.RUNNING)
            self.assertIs(record.conversation, reloaded)
            self.assertGreater(record.started_at, 0.0)
            self.assertIsNone(record.ended_at)
            self.assertFalse(record.notified)
            assert record.task is not None
            await record.task
        store.load_conversation.assert_awaited_once_with(ctx.user_id, None,
                                                         'abc')
        self.assertEqual(ran['model'], 'm1')
        self.assertIs(ran['conversation'], reloaded)
        assert record.inbox is not None
        queued = await record.inbox.dequeue()
        assert queued is not None
        self.assertIs(queued.state, SubagentStatus.STEER)
        self.assertEqual(queued.result, 'continue please')

    async def test_steer_idle_keeps_an_in_memory_conversation(self):
        ctx = _ctx(user_id=972)
        conversation = Conversation([{'role': 'user', 'content': 'go'}])
        record = SubagentRecord(id='abc', description='Job', parent=ctx,
                                conversation=conversation,
                                status=SubagentStatus.IDLE,
                                inbox=SubagentInbox(
                                    address(ctx.user_id, None, 'abc')))
        ctx.subagents = {'abc': record}
        store_patch, store = _fake_store()

        async def fake_run(parent, rec, model):
            return None

        with store_patch, unittest.mock.patch.object(
                subagent_mod, '_run_subagent', fake_run):
            await subagent_steer(ctx, 'abc', 'more')
            store.load_conversation.assert_not_awaited()
            assert record.task is not None
            await record.task
        self.assertIs(record.conversation, conversation)

    async def test_steer_idle_without_saved_conversation_errors(self):
        ctx = _ctx(user_id=973)
        record = SubagentRecord(id='abc', description='Job', parent=ctx,
                                status=SubagentStatus.IDLE,
                                inbox=SubagentInbox(
                                    address(ctx.user_id, None, 'abc')))
        ctx.subagents = {'abc': record}
        store_patch, store = _fake_store()
        with store_patch, unittest.mock.patch.object(
                subagent_mod, '_run_subagent',
                unittest.mock.AsyncMock()) as run:
            result = await subagent_steer(ctx, 'abc', 'hello?')
            run.assert_not_called()
        self.assertIn('Error', result)
        self.assertIs(record.status, SubagentStatus.IDLE)
        self.assertIsNone(record.task)
        assert record.inbox is not None
        self.assertTrue(await record.inbox.empty())


class TestInboxOverQueue(unittest.IsolatedAsyncioTestCase):
    # The inbox is a thin wrapper over MessageQueue: one row per message,
    # payload is the whole serialised message, and a row survives until
    # acknowledged.

    async def test_send_and_dequeue_round_trip(self):
        addr = address(995, 7, 'abc')
        inbox = SubagentInbox(addr)
        message = SubagentMessage(id='abc', state=SubagentStatus.IDLE,
                                  description='T', result='done')
        await inbox.send(message)
        assert message.queue_id is not None
        self.assertGreater(message.queue_id, 0)

        # A second wrapper over the same address sees the queued row.
        other = SubagentInbox(addr)
        self.assertFalse(await other.empty())
        recovered = await other.dequeue()
        assert recovered is not None
        self.assertEqual(recovered.id, 'abc')
        self.assertIs(recovered.state, SubagentStatus.IDLE)
        self.assertEqual(recovered.description, 'T')
        self.assertEqual(recovered.result, 'done')
        self.assertEqual(recovered.queue_id, message.queue_id)

        # Acknowledging deletes the row, so nothing is replayed twice.
        await other.acknowledge(recovered)
        third = SubagentInbox(addr)
        self.assertTrue(await third.empty())
        self.assertIsNone(await third.dequeue())

    async def test_json_round_trip_preserves_fields(self):
        message = SubagentMessage(id='abc', state=SubagentStatus.FAILED,
                                  description='Job', result='boom')
        raw = message.to_json()
        self.assertNotIn('queue_id', json.loads(raw))
        recovered = SubagentMessage.from_json(raw, queue_id=42)
        self.assertEqual(recovered.id, 'abc')
        self.assertIs(recovered.state, SubagentStatus.FAILED)
        self.assertEqual(recovered.description, 'Job')
        self.assertEqual(recovered.result, 'boom')
        self.assertEqual(recovered.queue_id, 42)

    async def test_dequeue_is_none_when_peek_returns_none(self):
        # The durable queue is empty for a never-used address: dequeue
        # peeks (does not consume) and finds nothing.
        inbox = SubagentInbox(address(995, 7, self._testMethodName))
        self.assertIsNone(await inbox.dequeue())
        self.assertTrue(await inbox.empty())

    async def test_acknowledge_is_a_noop_without_a_queue_id(self):
        # A message that never came through the queue has no row to delete.
        inbox = SubagentInbox(address(995, 7, self._testMethodName))
        await inbox.acknowledge(
            SubagentMessage(id='abc', state=SubagentStatus.IDLE))

    def test_address_format(self):
        self.assertEqual(address(1, 2, 'abc'), '1.2.abc')
        self.assertEqual(address(1, None, '0'), '1.None.0')


class TestRestoreSubagents(unittest.IsolatedAsyncioTestCase):
    # restore_subagents rebuilds a thread's records from sqlite and
    # resumes the runs that were still going.

    async def asyncSetUp(self):
        self.user_id = 980

    async def asyncTearDown(self):
        await conversation_store.delete_thread_subagents(self.user_id, None)

    async def test_rebuilds_records_and_resumes_running(self):
        await conversation_store.save_conversation(
            self.user_id, None,
            Conversation([{'role': 'user', 'content': 'go'}]), 'run1',
            status='running', description='Run one', model='m1')
        await conversation_store.save_conversation(
            self.user_id, None, Conversation(), 'idle1', status='idle',
            description='Idle one', model='m2')
        ctx = _ctx(user_id=self.user_id)
        started: dict = {}

        async def fake_run(parent, record, model):
            started['record'] = record
            started['model'] = model

        with unittest.mock.patch.object(subagent_mod, '_run_subagent',
                                        fake_run):
            await restore_subagents(ctx)

        subs = ctx.subagents
        self.assertEqual(set(subs), {'run1', 'idle1'})
        running = subs['run1']
        idle = subs['idle1']
        self.assertIs(running.status, SubagentStatus.RUNNING)
        self.assertEqual(running.description, 'Run one')
        self.assertEqual(running.model, 'm1')
        self.assertIsNotNone(running.conversation)
        running_conversation = running.conversation
        assert running_conversation is not None
        self.assertEqual(running_conversation.messages[-1]['content'], 'go')
        self.assertTrue(running.inbox is not None)
        self.assertIs(idle.status, SubagentStatus.IDLE)
        self.assertIsNone(idle.conversation)
        self.assertEqual(idle.model, 'm2')
        assert running.task is not None
        await running.task
        self.assertIs(started['record'], running)
        self.assertEqual(started['model'], 'm1')

    async def test_recovers_queued_mail(self):
        await conversation_store.save_conversation(
            self.user_id, None, Conversation(), 'idle1', status='idle',
            description='Idle one')
        ctx = _ctx(user_id=self.user_id)
        await SubagentInbox(address(self.user_id, None, 'idle1')).send(
            SubagentMessage(id='idle1', state=SubagentStatus.IDLE,
                            description='Idle one', result='queued note'))
        await SubagentInbox(address(self.user_id, None, '0')).send(
            SubagentMessage(id='parent', state=SubagentStatus.IDLE,
                            result='main note'))
        await restore_subagents(ctx)

        record = ctx.subagents['idle1']
        assert record.inbox is not None
        note = await record.inbox.dequeue()
        assert note is not None
        self.assertEqual(note.id, 'idle1')
        self.assertIs(note.state, SubagentStatus.IDLE)
        self.assertEqual(note.description, 'Idle one')
        self.assertEqual(note.result, 'queued note')
        assert note.queue_id is not None
        self.assertGreater(note.queue_id, 0)
        main = await get_main_inbox(ctx).dequeue()
        assert main is not None
        self.assertEqual(main.result, 'main note')

    async def test_restore_runs_once(self):
        ctx = _ctx(user_id=self.user_id)
        store_patch, store = _fake_store()
        with store_patch:
            await restore_subagents(ctx)
            await restore_subagents(ctx)
        self.assertTrue(ctx.subagents_restored)
        store.load_subagent_rows.assert_awaited_once()

    async def test_failed_restore_resets_the_guard(self):
        ctx = _ctx(user_id=self.user_id)
        store_patch, store = _fake_store(load_subagent_rows=(
            unittest.mock.AsyncMock(side_effect=RuntimeError('db down'))))
        with store_patch:
            with self.assertRaises(RuntimeError):
                await restore_subagents(ctx)
        self.assertFalse(ctx.subagents_restored)


class TestCancelAllPersistence(unittest.IsolatedAsyncioTestCase):

    async def test_clears_memory_and_deletes_stored_state(self):
        ctx = _ctx(user_id=990)
        record = SubagentRecord(id='abc', description='Job', parent=ctx)
        task = asyncio.create_task(asyncio.sleep(60))
        record.task = task
        ctx.subagents = {'abc': record}
        inbox = get_main_inbox(ctx)
        await inbox.send(SubagentMessage(
            id='abc', state=SubagentStatus.IDLE, description='T',
            result='report'))
        store_patch, store = _fake_store()
        with store_patch:
            purge = cancel_all_subagents(ctx)
            self.assertTrue(record.notified)
            self.assertEqual(ctx.subagents, {})
            if purge is not None:
                await purge
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNot(get_main_inbox(ctx), inbox)
        # The purge deleted this thread's queued mail, so a fresh inbox
        # sees nothing from the reset conversation.
        self.assertTrue(await get_main_inbox(ctx).empty())
        store.delete_thread_subagents.assert_awaited_once_with(
            ctx.user_id, None)


if __name__ == '__main__':
    unittest.main()
