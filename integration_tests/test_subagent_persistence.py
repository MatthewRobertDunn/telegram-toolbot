"""Integration coverage for the durable, resumable subagent flow.

Unlike the subagent unit tests these exercise the real run loop against
a real (cheap) model and the real sqlite stores over the isolated
per-run database: a subagent run persisting its conversation row, a
steer resuming an idle record from that row, and restore_subagents
rebuilding a running row mid-flight.

Every test is bounded by a timeout so a hung model call cannot wedge
the suite, and the class is skipped when no API key is configured.
"""

import asyncio
import contextlib
import json
import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bootstrap  # noqa: F401 — env, isolated DB guard, next_uid
from bootstrap import next_uid
from mocks import create_mock_context

from agent_inbox import (SubagentInbox, SubagentMessage, SubagentStatus,
                         address, get_main_inbox)
from conversation import Conversation
from persistence import conversation_store
from persistence.message_queue import create_message_queue
from tool_registration import register_tools
from tools import subagent as subagent_mod
from tools.subagent import restore_subagents, subagent_start, subagent_steer
from user_settings import UserSettings

# One or two cheap round-trips per test; the env's LLM_MODEL wins.
CHEAP_MODEL = os.environ.get("LLM_MODEL", "auto:smart")

# A hung model call must not wedge the suite.
SUBAGENT_TIMEOUT = 90.0

TRIVIAL_PROMPT = "Reply with the word: done. Do not use tools."


def requires_api_key(test_cls):
    return unittest.skipUnless(
        os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY not configured")(
        test_cls)


def _context(user_id: int):
    ctx = create_mock_context(user_id=user_id)
    ctx.settings = UserSettings.default()
    ctx.settings.model = CHEAP_MODEL
    ctx.settings.subagent_model = CHEAP_MODEL
    return ctx


async def _row(user_id: int, sid: str):
    """The persisted conversations row for one subagent, or None."""
    rows = await conversation_store.load_subagent_rows(user_id, None, 32)
    for row in rows:
        if row["subagent_id"] == sid:
            return row
    return None


@requires_api_key
class TestSubagentPersistence(unittest.IsolatedAsyncioTestCase):
    # Each test uses its own user id so the shared test database never
    # collides between modules (see test_settings_commands).

    async def asyncSetUp(self):
        register_tools()
        self.uid = next_uid()
        self.ctx = _context(self.uid)
        # The wakeup job would run a full parent generation for every
        # notification; these tests inspect the delivered mail itself, so
        # the wakeup stays a no-op instead of paying for a second model
        # call per test.
        wakeup = unittest.mock.MagicMock(return_value=None)
        self._wakeup_patch = unittest.mock.patch.object(
            subagent_mod, "ensure_parent_wakeup", wakeup)
        self._wakeup_patch.start()

    async def asyncTearDown(self):
        self._wakeup_patch.stop()
        # Anything still running is cancelled, then this user's persisted
        # subagent rows are dropped so later runs start clean. Queued mail
        # needs no cleanup here: each test uses its own user id, so rows
        # cannot leak between tests, and every inbox operation opens and
        # closes its own connection.
        for record in list(self.ctx.thread_data.subagents.values()):
            if record.task is not None and not record.task.done():
                record.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await record.task
        await conversation_store.delete_thread_subagents(self.uid, None)

    async def _start(self, prompt: str = TRIVIAL_PROMPT) -> str:
        """Start one trivial subagent and return its id."""
        await subagent_start(self.ctx, "Echo check", prompt)
        sid = next(iter(self.ctx.thread_data.subagents))
        record = self.ctx.thread_data.subagents[sid]
        assert record.task is not None
        await record.task
        return sid

    async def test_subagent_run_persists_per_turn(self):
        await asyncio.wait_for(self._test_run_persists(), SUBAGENT_TIMEOUT)

    async def _test_run_persists(self):
        result = await subagent_start(self.ctx, "Echo check", TRIVIAL_PROMPT)
        sid = next(iter(self.ctx.thread_data.subagents))
        self.assertIn(sid, result)
        record = self.ctx.thread_data.subagents[sid]

        # The initial row lands before the task even exists.
        row = await _row(self.uid, sid)
        assert row is not None
        self.assertEqual(row["status"], "running")

        assert record.task is not None
        await record.task

        # The finished run left an idle row in sqlite...
        row = await _row(self.uid, sid)
        assert row is not None
        self.assertEqual(row["status"], "idle")
        # ...the parent was notified through the main inbox...
        mail = await get_main_inbox(self.ctx).dequeue()
        assert mail is not None
        self.assertEqual(mail.id, sid)
        self.assertIs(mail.state, SubagentStatus.IDLE)
        # ...and the record dropped its in-memory history: sqlite is now
        # the source of truth.
        self.assertIs(record.status, SubagentStatus.IDLE)
        self.assertIsNone(record.conversation)

    async def test_steer_resumes_idle_subagent(self):
        await asyncio.wait_for(self._test_steer_resumes(), SUBAGENT_TIMEOUT)

    async def _test_steer_resumes(self):
        sid = await self._start()
        record = self.ctx.thread_data.subagents[sid]
        self.assertIs(record.status, SubagentStatus.IDLE)

        prompt = "Reply with the word: resumed. Do not use tools."
        reply = await subagent_steer(self.ctx, sid, prompt)
        self.assertIn("queued", reply)
        # subagent_steer marks the record RUNNING before creating the task.
        self.assertIs(record.status, SubagentStatus.RUNNING)
        assert record.task is not None
        await record.task
        self.assertIs(record.status, SubagentStatus.IDLE)

        # The steer text was persisted with the resumed conversation.
        row = await _row(self.uid, sid)
        assert row is not None
        self.assertEqual(row["status"], "idle")
        payload = json.loads(row["payload"])
        contents = [str(message.get("content"))
                    for message in payload["messages"]]
        self.assertTrue(
            any("Reply with the word: resumed" in content
                for content in contents),
            "steer text missing from the persisted payload")

    async def test_restore_rebuilds_running_row(self):
        await asyncio.wait_for(self._test_restore(), SUBAGENT_TIMEOUT)

    async def _test_restore(self):
        sid = "restored1"
        await conversation_store.save_conversation(
            self.uid, None, sid,
            Conversation([{"role": "user",
                           "content": "half-finished work"}]),
            status="running", description="Restored run", model=CHEAP_MODEL)
        # One undelivered piece of mail for the restored subagent. The
        # queue payload is the serialised SubagentMessage; the queue never
        # parses it, so the inbox rebuilds the message on read.
        async with create_message_queue() as q:
            await q.send(
                "parent", address(self.uid, None, sid),
                SubagentMessage(id="parent", state=SubagentStatus.STEER,
                                result="Recovered note").to_json())

        await restore_subagents(self.ctx)

        record = self.ctx.thread_data.subagents.get(sid)
        assert record is not None
        self.assertIs(record.status, SubagentStatus.RUNNING)
        assert record.conversation is not None
        self.assertEqual(record.conversation.messages[-1]["content"],
                         "half-finished work")
        # The queued mail was already in sqlite, so the restored
        # inbox reads it without a load step.
        assert record.inbox is not None
        mail = await record.inbox.dequeue()
        assert mail is not None
        self.assertEqual(mail.id, "parent")
        self.assertIs(mail.state, SubagentStatus.STEER)
        self.assertEqual(mail.result, "Recovered note")

        # Let the resumed task reach its first await (it has not
        # reached the model), then stop it: the cancellation cleanup
        # inside _run_subagent owns the IDLE transition, so it has to
        # have started before it is cancelled.
        assert record.task is not None
        await asyncio.sleep(0)
        record.task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await record.task
        self.assertIs(record.status, SubagentStatus.IDLE)
        row = await _row(self.uid, sid)
        assert row is not None
        self.assertEqual(row["status"], "idle")
        self.assertIn("half-finished work", row["payload"])


if __name__ == "__main__":
    unittest.main()
