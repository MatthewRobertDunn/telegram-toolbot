"""Shared AgentContext factory for unit tests.

Every part of the context is a plain dict or a SimpleNamespace stub, so
tests can poke at it freely without Telegram objects.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent_context import (AgentContext, AgentData, UserData)
from conversation import Conversation
from user_settings import UserSettings


def mock_ctx(*, user_id: int = 1, bot=None,
             conversation: list | Conversation | None = None,
             settings=None,
             message_thread_id: int | None = None) -> AgentContext:
    """Build a AgentContext over stubs.

    bot: the fake bot tests want to capture sends with.
    conversation: preset conversation history.
    settings: the LLM settings namespace (model/temperature/top_p/
        show_tool_output) for tests that reach for ctx.settings.
    message_thread_id: the forum topic the update arrived in (None when
        unthreaded).
    """
    context = SimpleNamespace(
        bot=bot, bot_data={}, user_data={})
    message = SimpleNamespace(
        text='', caption=None,
        chat=SimpleNamespace(id=user_id, type='private'),
        from_user=SimpleNamespace(id=user_id, first_name='T', last_name='U'))
    agent_data = AgentData(
        conversation=Conversation(),
        settings=UserSettings.default(),
    )
    ctx = AgentContext(
        update=None,  # type: ignore[arg-type]
        context=context,  # type: ignore[arg-type]
        bot=bot,  # type: ignore[arg-type]
        chat=message.chat,
        user=message.from_user,
        message=message,  # type: ignore[arg-type]
        user_data=UserData(),
        agent_data=agent_data,
        message_thread_id=message_thread_id,
        command_text='',
        command_name='')
    if conversation is not None:
        if isinstance(conversation, Conversation):
            ctx.conversation = conversation
        else:
            ctx.conversation = Conversation(list(conversation))
    if settings is not None:
        ctx.settings = settings
    return ctx
