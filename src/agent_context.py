"""The chat an agent acts for.

Two levels of access live here:

``SubagentContext``
    The subagent's own view of a chat: who it acts for, its conversation and
    its settings. Deliberately small - it holds no bot, no chat object and
    no ``messaging`` handle, so nothing reached through it can write to
    the user-visible chat.

``AgentContext``
    The interactive context built for each Telegram update. It is an
    ``SubagentContext`` plus the Telegram objects, the ``messaging`` handle
    that can actually post, and the parent's generation bookkeeping.

 ``UserData``
    Per-user state: settings and sandbox read marks. A single instance
    lives in PTB's ``context.user_data`` dict
    (see ``create_agent_context``).

 ``AgentData``
    Per-agent-run state: the conversation plus all generation and
    subagent coordination (queue, tasks, inbox, epoch, wakeup, records).
    Stored in PTB's ``context.user_data`` dict keyed by
    ``message_thread_id`` (``None`` for unthreaded chats), so each agent
    run gets its own isolated state while sharing the user's ``UserData``.
    One deliberate exception to that isolation: an unthreaded chat's
    ``settings`` aliases the user's template object, so a change made
    without a thread also updates the template every new thread clones.

Subagents are given a ``SubagentContext`` built by
``AgentContext.new_subagent_context``; see that method for the state
isolation rules.
"""

import asyncio
import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from telegram import Update, Bot, Chat, User, Message
from telegram.ext import ContextTypes

from conversation import Conversation
from messaging import Messaging
from skills_store import get_active_skills
from persistence.conversation_store import load_conversation
from persistence.settings_store import load_settings, save_settings
from user_settings import UserSettings

if TYPE_CHECKING:
    from agent_inbox import SubagentInbox
    from tools.subagent import SubagentRecord

logger = logging.getLogger(__name__)


@dataclass
class AgentData:
    """Per-agent-run state: the conversation, its settings and its coordination.

    Everything here belongs to one agent run, not to the user: the
    conversation, its own settings copy (cloned from the user's template
    on first touch), the serialized generation machinery (queue, worker
    and tracked task), the main inbox, the epoch guarding against stale
    wakeups, and the subagent records that report back to this run
    (restored from sqlite on first init).
    """

    conversation: Conversation
    settings: "UserSettings"
    generation_task: asyncio.Task | None = None
    generation_worker: asyncio.Task | None = None
    generation_queue: asyncio.Queue | None = None
    main_inbox: "SubagentInbox | None" = None
    conversation_epoch: int = 0
    subagents: dict[str, "SubagentRecord"] = field(default_factory=dict)
    # One-shot guard: the agent run's subagent records are restored from
    # sqlite once, on the first create_agent_context.
    subagents_restored: bool = False


@dataclass
class UserData:
    """Per-user state, shared by every agent run of that user.

    Only genuinely user-scoped things live here: the settings template
    that new runs clone on first touch (only changes made in the
    unthreaded/'all' category update it), and the sandbox read marks (the sandbox
    itself is per-user, so a file read in any run counts everywhere).
    """

    settings: "UserSettings | None" = None
    sandbox_read_files: set[str] = field(default_factory=set)


# The single key holding the UserData instance inside PTB's per-user dict.
_USER_DATA_KEY = '__user_data__'

# The key holding the per-thread state map inside PTB's per-user dict:
# thread id (message_thread_id, None when unthreaded) -> AgentData.
_AGENT_DATA_KEY = '__threads__'


class SubagentContext:
    """The subagent's own view of a chat, with no way to write to it.

    Deliberately minimal: who the agent acts for plus the state of its own
    work (its conversation and settings). Everything geared towards
    talking to the user - the Telegram objects, the messaging handle, the
    slash-command text, the parent's generation bookkeeping - lives on the
    interactive subclass.

    Every tool receives this type, so a tool cannot post to the chat, send
    files or typing indicators: the capability is simply absent.
    """

    def __init__(self, *, user_id: int, user_data: UserData,
                 conversation: "Conversation | None",
                 settings: "UserSettings | None") -> None:
        self.user_id = user_id
        # Per-agent state. For a subagent this is its own UserData (sandbox
        # read marks) plus its own conversation and settings snapshot, never
        # the parent's.
        self.user_data = user_data
        self._conversation = conversation
        self._settings = settings

    @property
    def conversation(self) -> "Conversation":
        assert self._conversation is not None
        return self._conversation

    @conversation.setter
    def conversation(self, value: "Conversation") -> None:
        self._conversation = value

    @property
    def settings(self) -> "UserSettings":
        # Per-run copy once the run has been initialised; the user's
        # template otherwise (keeps stub-built contexts working).
        if self._settings is not None:
            return self._settings
        assert self.user_data.settings is not None
        return self.user_data.settings

    @settings.setter
    def settings(self, value: "UserSettings") -> None:
        self._settings = value


def _system_prompt_for(settings: "UserSettings") -> str:
        base = settings.system_prompt
        parts = [base]
        profile = settings.user_profile
        if profile:
            parts.append(
                "The following is user-provided background information. Use it only when relevant.\n"
                "<user_profile>\n"
                f"{profile.strip()}\n"
                "</user_profile>"
            )
        skills = get_active_skills()
        if skills:
            blocks = [
                f"## {skill.name}\n"
                f"- Path: {skill.sandbox_path}\n"
                f"{skill.description}".rstrip()
                for skill in skills
            ]
            parts.append("# Available skills\n\n" + "\n\n".join(blocks))
        return "\n\n".join(parts)


class AgentContext(SubagentContext):
    """The interactive per-update context: the chat plus a Messaging handle.

    Built for each Telegram update (see ``create_agent_context``).
    Subagents never receive one; they receive the silent context returned
    by ``new_subagent_context``.
    """

    def __init__(self, update: Update,
                 context: ContextTypes.DEFAULT_TYPE,
                 bot: Bot,
                 chat: Chat,
                 user: User,
                 message: Message,
                 user_data: UserData,
                 agent_data: AgentData,
                 message_thread_id: int | None,
                 command_text: str,
                 command_name: str) -> None:
        super().__init__(
            user_id=user.id,
            user_data=user_data,
            conversation=agent_data.conversation,
            settings=agent_data.settings,
        )
        self._agent_data = agent_data
        self.update = update
        self.context = context
        self.bot = bot
        self.chat = chat
        self.user = user
        self.message = message
        self.message_thread_id = message_thread_id
        self.command_text = command_text
        self.command_name = command_name
        self.messaging = Messaging(self)

    @property
    def conversation(self) -> "Conversation":
        return self._agent_data.conversation

    @conversation.setter
    def conversation(self, value: "Conversation") -> None:
        self._agent_data.conversation = value

    @property
    def settings(self) -> "UserSettings":
        return self._agent_data.settings

    @settings.setter
    def settings(self, value: "UserSettings") -> None:
        self._agent_data.settings = value

    @property
    def message_text(self) -> str:
        text = self.message.text or self.message.caption
        if text is None:
            raise ValueError("Message has no text or caption")
        return text

    @property
    def chat_id(self) -> int:
        return self.chat.id

    @property
    def generation_task(self) -> asyncio.Task | None:
        return self._agent_data.generation_task

    @generation_task.setter
    def generation_task(self, value: asyncio.Task | None) -> None:
        self._agent_data.generation_task = value

    @property
    def generation_worker(self) -> "asyncio.Task | None":
        return self._agent_data.generation_worker

    @generation_worker.setter
    def generation_worker(self, value: "asyncio.Task | None") -> None:
        self._agent_data.generation_worker = value

    @property
    def generation_queue(self) -> asyncio.Queue:
        if self._agent_data.generation_queue is None:
            self._agent_data.generation_queue = asyncio.Queue()
        return self._agent_data.generation_queue

    @generation_queue.setter
    def generation_queue(self, value: asyncio.Queue | None) -> None:
        self._agent_data.generation_queue = value

    @property
    def main_inbox(self) -> "SubagentInbox | None":
        return self._agent_data.main_inbox

    @main_inbox.setter
    def main_inbox(self, value: "SubagentInbox | None") -> None:
        self._agent_data.main_inbox = value

    @property
    def conversation_epoch(self) -> int:
        return self._agent_data.conversation_epoch

    @conversation_epoch.setter
    def conversation_epoch(self, value: int) -> None:
        self._agent_data.conversation_epoch = value

    @property
    def subagents(self) -> dict[str, "SubagentRecord"]:
        return self._agent_data.subagents

    @subagents.setter
    def subagents(self, value: dict[str, "SubagentRecord"]) -> None:
        self._agent_data.subagents = value

    @property
    def subagents_restored(self) -> bool:
        return self._agent_data.subagents_restored

    @subagents_restored.setter
    def subagents_restored(self, value: bool) -> None:
        self._agent_data.subagents_restored = value

    @property
    def settings_loaded(self) -> bool:
        return self.user_data.settings is not None

    @property
    def model(self) -> str:
        return self.settings.model

    @model.setter
    def model(self, value: str) -> None:
        self.settings.model = value

    @property
    def system_prompt(self) -> str:
        return _system_prompt_for(self.settings)

    def new_subagent_context(self,
                             conversation: Conversation) -> SubagentContext:
        """Build the isolated context a subagent runs against.

        The clone deliberately shares no mutable state with the parent:
        it gets its own conversation and a deepcopy of the parent's
        effective settings. The parent's coordination state - inbox,
        conversation epoch, generation queue, subagents - and its sandbox
        read marks are not reachable from here, which is what makes an
        accidental mutation impossible rather than merely discouraged.
        """
        effective = self._agent_data.settings
        if effective is None:
            effective = self.user_data.settings
        return SubagentContext(
            user_id=self.user_id,
            user_data=UserData(),
            conversation=conversation,
            settings=(copy.deepcopy(effective)
                      if effective is not None else None),
        )

    def detached_context(self,
                         conversation: "Conversation") -> "AgentContext":
        """A clone for a nested run that must not touch this thread's state.

        Unlike ``new_subagent_context`` (which isolates a subagent from its
        parent), this shares the user: same ``user_data`` (sandbox read marks,
        settings template), same chat, same messaging handle, so a nested run
        streams to the user and its tools act for the same user. What it does
        *not* share is the thread's coordination state - the generation
        queue, inbox, epoch and subagent records all live on a fresh
        ``AgentData`` - so a nested run cannot deadlock or corrupt them.

        The clone's own conversation is the one it was given (a fresh session
        id becomes this run's ``x-opencode-session``), and its settings are a
        copy of this agent run's effective settings.
        """
        agent_data = AgentData(
            conversation=conversation,
            settings=copy.deepcopy(self._agent_data.settings),
        )
        return AgentContext(
            update=self.update,
            context=self.context,
            bot=self.bot,
            chat=self.chat,
            user=self.user,
            message=self.message,
            user_data=self.user_data,
            agent_data=agent_data,
            message_thread_id=self.message_thread_id,
            command_text=self.command_text,
            command_name=self.command_name,
        )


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
    if not isinstance(agent_data, AgentData):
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
        agent_data_map[thread_id] = agent_data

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
    # Rebuild this thread's subagent records from sqlite (once per thread;
    # the function guards itself). Imported locally to avoid a cycle.
    from tools.subagent import restore_subagents
    await restore_subagents(ctx)
    return ctx


def callback_adapter(func):
    import functools

    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        ctx = await create_agent_context(update, context)
        return await func(ctx)

    return wrapper
