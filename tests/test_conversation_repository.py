"""Unit tests for ConversationRepository: one durable row's identity.

Uses the suite's isolated per-run database (see tests/_bootstrap.py); each
test uses its own user id so rows cannot leak between cases.
"""

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from conversation import Conversation
from persistence import conversation_store
from persistence.conversation_repository import ConversationRepository


class TestConversationRepository(unittest.IsolatedAsyncioTestCase):

    async def test_new_conversation_checkpoints_to_the_row(self):
        repo = ConversationRepository(501, None)
        with unittest.mock.patch.object(
                conversation_store, 'save_conversation',
                wraps=conversation_store.save_conversation) as save:
            conversation = repo.new_conversation(
                [{'role': 'user', 'content': 'hi'}])
            await conversation.checkpoint()

        save.assert_awaited_once()
        args, kwargs = save.call_args
        self.assertEqual(args[:2], (501, None))
        self.assertIs(args[2], conversation)
        self.assertIsNone(args[3])  # main row: no subagent id
        self.assertIsNone(kwargs['status'])

        loaded = await conversation_store.load_conversation(501, None)
        assert loaded is not None
        self.assertEqual(loaded.messages[-1]['content'], 'hi')

    async def test_load_returns_a_conversation_that_checkpoints(self):
        stored = Conversation([{'role': 'user', 'content': 'saved'}])
        await conversation_store.save_conversation(502, None, stored)

        loaded = await ConversationRepository(502, None).load()
        assert loaded is not None
        self.assertEqual(loaded.id, stored.id)

        with unittest.mock.patch.object(
                conversation_store, 'save_conversation',
                wraps=conversation_store.save_conversation) as save:
            await loaded.checkpoint()
        save.assert_awaited_once()
        self.assertIs(save.call_args.args[2], loaded)

    async def test_load_missing_row_returns_none(self):
        self.assertIsNone(await ConversationRepository(503, None).load())

    async def test_subagent_row_fields_are_written(self):
        repo = ConversationRepository(
            504, 7, subagent_id='sub1', status='running',
            description='Research', model='fast-m')
        conversation = repo.new_conversation()
        with unittest.mock.patch.object(
                conversation_store, 'save_conversation',
                wraps=conversation_store.save_conversation) as save:
            await conversation.checkpoint()

        kwargs = save.call_args.kwargs
        self.assertEqual(kwargs['status'], 'running')
        self.assertEqual(kwargs['description'], 'Research')
        self.assertEqual(kwargs['model'], 'fast-m')
        args = save.call_args.args
        self.assertEqual((args[0], args[1], args[3]), (504, 7, 'sub1'))

        loaded = await conversation_store.load_conversation(504, 7, 'sub1')
        assert loaded is not None
        self.assertEqual(loaded.id, conversation.id)

    async def test_attaching_the_same_hook_twice_is_deduped(self):
        # The listener dedupe is a safety net against a conversation being
        # bound twice by the same repository. In practice each conversation
        # is created or loaded through exactly one repository, so this only
        # guards against a future attach-in-a-loop bug.
        repo = ConversationRepository(505, None, subagent_id='s',
                                     status='running')
        conversation = repo.new_conversation()
        before = len(conversation._checkpoint_listeners)
        conversation.add_checkpoint_listener(repo._save)
        self.assertEqual(len(conversation._checkpoint_listeners), before)

    def test_frozen_equality_is_structural(self):
        a = ConversationRepository(505, None, subagent_id='s', status='running')
        b = ConversationRepository(505, None, subagent_id='s', status='running')
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
