"""Telegram-facing context construction.

Everything that wires PTB's per-update objects and its ``context.user_data``
dict to the context model in :mod:`agent_context` lives here: the storage
keys, the loaders, the command-text parsers, the factory that builds an
``AgentContext``, and the handler adapter.

The context model itself has no knowledge of PTB's dictionary layout.
"""

import copy
import logging

from telegram import Update
from telegram.ext import ContextTypes

from agent_context import (AgentContext, AgentData, UserData,
                           _system_prompt_for)
from conversation import Conversation
from persistence.conversation_store import load_conversation
from persistence.settings_store import load_settings, save_settings
from user_settings import UserSettings

logger = logging.getLogger(__name__)


# The single key holding the UserData instance inside PTB's per-user dict.
_USER_DATA_KEY = '__user_data__'

# The key holding the per-thread state map inside PTB's per-user dict:
# thread id (message_thread_id, None when unthreaded) -> AgentData.
_AGENT_DATA_KEY = '__threads__'


def _ensure_user_data(user_data_dict: dict) -> tuple[UserData, dict]:
    """Fetch (or lazily create) this user's state inside PTB's per-user
    dict: the ``UserData`` itself plus the agent-data-keyed map of
    ``AgentData``. PTB hands us a plain dict, so missing entries are
    normal on a user's first update.
    """
    user_data = user_data_dict.get(_USER_DATA_KEY)
    if not isinstance(user_data, UserData):
        user_data = UserData()
        user_data_dict[_USER_DATA_KEY] = user_data
    agent_data_map = user_data_dict.get(_AGENT_DATA_KEY)
    if not isinstance(agent_data_map, dict):
        agent_data_map = {}
        user_data_dict[_AGENT_DATA_KEY] = agent_data_map
    return user_data, agent_data_map


def _parse_command_text(text: str) -> str:
    """Everything after the command token (the arguments), stripped."""
    _, _, args = text.partition(' ')
    return args.strip()


def _parse_command_name(text: str) -> str:
    """The bare, lowercased command name of a message text ('' when it is
    not one).

    Lowercased because that is how PTB dispatches: registered names are
    lowercased and the incoming token is matched lowercased, so ``/MODEL``
    runs the ``model`` handler and would otherwise miss the table. The
    ``@mention`` is stripped too: ``/start@MyBot arg`` yields ``start`` -
    the mention addresses the bot, not the command, so carrying it would
    render usage lines like ``/start@MyBot <text>``.
    """
    if not text.startswith("/"):
        return ""
    token = text[1:].split(maxsplit=1)[0]
    return token.partition('@')[0].lower()


async def create_agent_context(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> AgentContext:
    chat = update.effective_chat
    assert chat is not None
    user = update.effective_user
    assert user is not None
    message = update.message
    assert message is not None
    user_data_dict = context.user_data
    assert user_data_dict is not None
    user_data, agent_data_map = _ensure_user_data(user_data_dict)
    effective = update.effective_message
    thread_id = getattr(effective, 'message_thread_id', None)
    text = message.text or message.caption or ''

    # Reuse the thread's existing AgentData if one was already created,
    # so contexts for the same thread share state; otherwise load
    # everything up front so AgentContext always receives a fully
    # populated AgentData.
    agent_data = agent_data_map.get(thread_id)
    fresh = not isinstance(agent_data, AgentData)
    if fresh:
        if user_data.settings is None:
            user_data.settings = (
                await load_settings(user.id, None)
                or UserSettings.default()
            )
        if thread_id is None:
            agent_settings = user_data.settings
        else:
            agent_settings = await load_settings(user.id, thread_id)
            if agent_settings is None:
                assert user_data.settings is not None
                agent_settings = copy.deepcopy(user_data.settings)
                await save_settings(user.id, thread_id, agent_settings)
        conversation = await load_conversation(user.id, thread_id) or Conversation()
        agent_data = AgentData(
            conversation=conversation,
            settings=agent_settings,
        )

    # Refresh the system head every update: settings (e.g. /systemprompt)
    # may have changed since the conversation was created.
    agent_data.conversation.set_system_head(_system_prompt_for(agent_data.settings))

    ctx = AgentContext(
        update=update,
        context=context,
        bot=context.bot,
        chat=chat,
        user=user,
        message=message,
        user_data=user_data,
        agent_data=agent_data,
        message_thread_id=thread_id,
        command_text=_parse_command_text(text),
        command_name=_parse_command_name(text),
    )
    # Rebuild this thread's subagent records on the update that built the
    # thread's AgentData (imported locally to avoid a cycle). The map
    # entry is published only once the records are in, so the thread's
    # state loads all-or-none: a failure anywhere discards this load, and
    # the next update retries it from a clean slate.
    if fresh:
        from tools.subagent import restore_subagents
        await restore_subagents(ctx)
    agent_data_map[thread_id] = agent_data
    return ctx


def callback_adapter(func):
    import functools

    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        ctx = await create_agent_context(update, context)
        return await func(ctx)

    return wrapper
