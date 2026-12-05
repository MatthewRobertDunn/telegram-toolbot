"""Isolation guarantees of the two context levels.

A subagent runs against ``SubagentContext``: no bot, no chat, no
``messaging`` handle, and its own copy of the mutable state. These tests
pin that down, since a regression here means a subagent can reach the
user's chat or the parent's coordination state.
"""

import copy
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent_inbox import SubagentInbox
from agent_context import (SubagentContext,
                                 AgentContext,
                                 AgentData)
from context_factory import create_agent_context
from conversation import Conversation
from mock_context import mock_ctx
from user_settings import UserSettings

SETTINGS = SimpleNamespace(
    show_tool_output=True, model='m', temperature=1.0, top_p=0.95,
    subagent_model='sub-m')


def _parent() -> AgentContext:
    ctx = mock_ctx(settings=copy.deepcopy(SETTINGS),
                   conversation=[{'role': 'system', 'content': 'sys'}])
    ctx.main_inbox = SubagentInbox('1.None.0')
    ctx.conversation_epoch = 3
    return ctx


def _child(ctx: AgentContext) -> SubagentContext:
    return ctx.new_subagent_context(Conversation())


async def _ptb_pair(store: dict, thread_id) -> AgentContext:
    """Build a context through the real factory, as PTB would per update."""
    message = SimpleNamespace(text='hi', caption=None,
                              message_thread_id=thread_id)
    chat = SimpleNamespace(id=7, type='private')
    user = SimpleNamespace(id=1, first_name='T', last_name='U')
    update = SimpleNamespace(effective_chat=chat, effective_user=user,
                             message=message, effective_message=message)
    context = SimpleNamespace(user_data=store, bot=None, bot_data={})
    return await create_agent_context(update, context)  # type: ignore[arg-type]


class TestContextHierarchy(unittest.TestCase):

    def test_interactive_context_is_a_chat_context(self):
        # Tools annotate the base type, so the parent's context has to be
        # accepted by anything a subagent can use.
        self.assertTrue(issubclass(AgentContext, SubagentContext))

    def test_parent_has_messaging_and_child_does_not(self):
        parent = _parent()
        self.assertTrue(hasattr(parent, 'messaging'))
        self.assertFalse(hasattr(_child(parent), 'messaging'))


class TestSubagentContextIsolation(unittest.TestCase):

    def test_no_way_to_reach_telegram(self):
        child = _child(_parent())
        self.assertFalse(hasattr(child, 'bot'))
        self.assertFalse(hasattr(child, 'chat'))
        self.assertFalse(hasattr(child, 'chat_id'))
        self.assertFalse(hasattr(child, 'message'))
        self.assertFalse(hasattr(child, 'update'))
        self.assertFalse(hasattr(child, 'context'))

    def test_subagent_state_is_independent(self):
        parent = _parent()
        own = Conversation()
        child = parent.new_subagent_context(own)
        self.assertIsNot(child.user_data, parent.user_data)
        # The conversation is the subagent's own object: a message added
        # to it does not appear in the parent's history.
        self.assertIs(child.conversation, own)
        own.add_user('subagent thought')
        self.assertNotIn('subagent thought',
                         [m.get('content')
                          for m in parent.conversation.messages])
        child2 = _child(parent)
        self.assertIsNot(child2.conversation, own)

    def test_settings_are_a_snapshot(self):
        parent = _parent()
        child = _child(parent)
        self.assertIsNot(child.settings, parent.settings)
        self.assertEqual(child.settings.model, parent.settings.model)
        child.settings.model = 'changed'
        self.assertEqual(parent.settings.model, 'm')

    def test_model_is_per_subagent_and_independent_of_the_parent(self):
        parent = _parent()
        # No explicit model: the subagent model setting is the default.
        self.assertEqual(_child(parent).model, 'sub-m')
        child = parent.new_subagent_context(Conversation(), model='own-m')
        self.assertEqual(child.model, 'own-m')
        child.model = 'other-m'
        self.assertEqual(child.model, 'other-m')
        # The parent still runs on its own model, not the subagent's.
        self.assertEqual(parent.model, 'm')

    def test_identity_is_carried_by_the_context(self):
        parent = _parent()
        sub = parent.new_subagent_context(
            Conversation(), id='abc', description='Job')
        self.assertEqual(sub.id, 'abc')
        self.assertEqual(sub.description, 'Job')
        # The subagent acts in its parent's thread even though it cannot
        # post to it.
        self.assertIsNone(sub.message_thread_id)
        self.assertEqual(sub.user_id, parent.user_id)
        # The main agent is not a subagent: no id, no description.
        self.assertIsNone(parent.id)
        self.assertIsNone(parent.description)

    def test_subagent_inherits_a_topic_thread_id(self):
        # A subagent cannot post, but it still needs its parent's thread
        # to key sqlite rows and its inbox.
        parent = mock_ctx(settings=copy.deepcopy(SETTINGS),
                          conversation=[{'role': 'system', 'content': 'sys'}],
                          message_thread_id=2)
        sub = parent.new_subagent_context(Conversation(), id='abc')
        self.assertEqual(parent.message_thread_id, 2)
        self.assertEqual(sub.message_thread_id, 2)
        self.assertEqual(sub.id, 'abc')

    def test_description_defaults_to_none(self):
        self.assertIsNone(_child(_parent()).description)

    def test_interactive_model_tracks_settings(self):
        parent = _parent()
        parent.settings.model = 'retuned'
        self.assertEqual(parent.model, 'retuned')

    def test_silent_surface_is_minimal(self):
        # The silent context is the tool-facing contract: identity plus the
        # agent's own state. Growing it is a deliberate decision (and a
        # review of whether the new member is truly chat-agnostic), never
        # an accident.
        public = {name for name in dir(_child(_parent()))
                  if not name.startswith('_')}
        self.assertEqual(
            public, {'user_id', 'id', 'description', 'message_thread_id',
                     'user_data', 'model', 'conversation', 'settings'})


class TestThreadKeyedStorage(unittest.IsolatedAsyncioTestCase):

    async def test_restore_and_queue_start_empty(self):
        # Per-thread durable state starts unset: restore is a one-shot
        # on first init, and the queue is created on first use.
        thread = AgentData(conversation=Conversation(),
                              settings=UserSettings.default())
        self.assertFalse(thread.subagents_restored)

    async def test_same_thread_returns_shared_state(self):
        store: dict = {}
        first = await _ptb_pair(store, None)
        second = await _ptb_pair(store, None)
        first.conversation = Conversation()
        self.assertIs(first.conversation, second.conversation)
        self.assertIs(first.user_data, second.user_data)

    async def test_different_threads_are_isolated_but_share_the_user(self):
        store: dict = {}
        plain = await _ptb_pair(store, None)
        topic = await _ptb_pair(store, 2)
        self.assertIsNone(plain.message_thread_id)
        self.assertEqual(topic.message_thread_id, 2)
        self.assertIsNot(plain.conversation, topic.conversation)
        self.assertIs(plain.user_data, topic.user_data)


if __name__ == '__main__':
    unittest.main()
