"""Unit tests for the user-facing /subagent_list command (no network)."""

import asyncio
import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from conversation import Conversation
from handlers import subagent_handlers as handlers_mod
from mock_context import mock_ctx
from tools.subagent import SubagentRecord, SubagentStatus


def _ctx():
    ctx = mock_ctx(conversation=Conversation())
    # The command middleware runs init_conversation, which restores the
    # thread's records from sqlite on first touch. These tests install
    # their records directly, so mark the thread as already restored.
    ctx.thread_data.subagents_restored = True
    return ctx


class TestSubagentListCommand(unittest.IsolatedAsyncioTestCase):

    async def _run(self, ctx):
        ctx.messaging.send_message = unittest.mock.AsyncMock(return_value=[1])
        await handlers_mod.subagent_list_command(ctx)
        return ctx.messaging.send_message

    async def test_empty(self):
        send = await self._run(_ctx())
        send.assert_awaited_once()
        self.assertIn('No subagents', send.call_args.args[0])

    async def test_lists_running_subagent(self):
        ctx = _ctx()
        ctx.thread_data.subagents = {
            'abc123': SubagentRecord(
                id='abc123', description='Research task',
                conversation=Conversation(),
                status=SubagentStatus.RUNNING, parent=ctx),
        }
        send = await self._run(ctx)
        send.assert_awaited_once()
        text = send.call_args.args[0]
        self.assertIn('abc123', text)
        self.assertIn('Research task', text)
        self.assertIn('running', text)

    async def test_lists_idle_subagent_without_duration(self):
        ctx = _ctx()
        ctx.thread_data.subagents = {
            'abc123': SubagentRecord(
                id='abc123', description='Research task',
                status=SubagentStatus.IDLE, parent=ctx),
        }
        send = await self._run(ctx)
        text = send.call_args.args[0]
        self.assertIn('[idle]', text)
        self.assertNotIn('running', text)


if __name__ == '__main__':
    unittest.main()
