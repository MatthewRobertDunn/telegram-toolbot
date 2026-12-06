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
    lives in PTB's ``context.user_data`` dict (see
    :mod:`context_factory`).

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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from telegram import Update, Bot, Chat, User, Message
from telegram.ext import ContextTypes

from conversation import Conversation
from messaging import Messaging
from skills_store import get_active_skills
from user_settings import UserSettings

if TYPE_CHECKING:
    from agent_inbox import SubagentInbox
    from tools.subagent import SubagentRecord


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


class SubagentContext:
    """The subagent's own view of a chat, with no way to write to it.

    Deliberately minimal: who the agent acts for, which agent it is, plus
    the state of its own work (its conversation and settings). Everything
    geared towards talking to the user - the Telegram objects, the
    messaging handle, the slash-command text, the parent's generation
    bookkeeping - lives on the interactive subclass.

    Every tool receives this type, so a tool cannot post to the chat, send
    files or typing indicators: the capability is simply absent.
    """

    def __init__(self, *, user_id: int, user_data: UserData,
                 conversation: "Conversation | None",
                 settings: "UserSettings | None",
                 model: str | None = None,
                 message_thread_id: int | None = None,
                 id: str | None = None,
                 description: str | None = None) -> None:
        self.user_id = user_id
        self.message_thread_id = message_thread_id
        self.id = id
        self.description = description
        # Per-agent state. For a subagent this is its own UserData (sandbox
        # read marks) plus its own conversation and settings snapshot, never
        # the parent's.
        self.user_data = user_data
        self._conversation = conversation
        self._settings = settings
        # The model this agent runs on. Subagents set it per run; the
        # interactive subclass derives it from its live settings instead.
        self._model = model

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

    @property
    def model(self) -> str:
        # The subagent's own model override, else the subagent model
        # setting (which itself falls back to the user's current model).
        return (self._model if self._model is not None
                else self.settings.subagent_model)

    @model.setter
    def model(self, value: str) -> None:
        self._model = value

    @property
    def compact_model(self) -> str:
        """The model the summarizing call (compaction) runs on: an
        explicit /compact_model setting, else this context's own
        effective model.

        The fallback must live here, not on the settings property: for a
        subagent, settings.model is the parent's model frozen into the
        settings copy at fork time, while the subagent's own model lives
        in the model slot. AgentContext inherits this unchanged - its
        `model` already resolves to the user's current model, so the
        fallback lands where settings.compact_model's used to.
        """
        return self.settings.compact_model or self.model

    def detached_context(self,
                         conversation: "Conversation",
                         model: str | None = None) -> "SubagentContext":
        """A silent clone for a nested run against this context.

        Unlike ``new_subagent_context`` (which isolates a subagent from its
        parent with a fresh ``UserData``), this shares the state one more
        run of the same agent should share: the same ``user_data`` (sandbox
        read marks) and the same ``message_thread_id``, acting on the given
        conversation with a deepcopy of this context's settings. ``model``,
        when given, goes into the clone's own model slot; omitted, it
        resolves through the usual property fallback. ``id`` and
        ``description`` stay unset - a nested run is not the subagent
        itself.

        The defining property: there is no messaging here to share, so a
        nested run on this context is silent by construction - it cannot
        reach the chat any more than this context can.
        """
        return SubagentContext(
            user_id=self.user_id,
            user_data=self.user_data,
            conversation=conversation,
            settings=copy.deepcopy(self.settings),
            model=model,
            message_thread_id=self.message_thread_id,
        )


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

    Built for each Telegram update (see :mod:`context_factory`).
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
            message_thread_id=message_thread_id,
        )
        self._agent_data = agent_data
        self.update = update
        self.context = context
        self.bot = bot
        self.chat = chat
        self.user = user
        self.message = message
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
        # Unthreaded ('all' category) runs share the template object, so a
        # command that swaps the settings object (e.g. /settings_reset) must
        # re-point the template too, or later runs read a stale object.
        if self.message_thread_id is None:
            self.user_data.settings = value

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
                             conversation: Conversation,
                             model: str | None = None,
                             id: str | None = None,
                             description: str | None = None
                             ) -> SubagentContext:
        """Build the isolated context a subagent runs against.

        The clone deliberately shares no mutable state with the parent:
        it gets its own conversation and a deepcopy of the parent's
        effective settings. The parent's coordination state - inbox,
        conversation epoch, generation queue, subagents - and its sandbox
        read marks are not reachable from here, which is what makes an
        accidental mutation impossible rather than merely discouraged.

        ``model`` is the model the subagent runs on; omitted, it resolves
        to the context's ``subagent_model`` setting. ``id`` and
        ``description`` identify the subagent record it belongs to, and
        ``message_thread_id`` is inherited from the parent: a subagent
        still acts in its parent's thread even though it cannot post.
        """
        return SubagentContext(
            user_id=self.user_id,
            user_data=UserData(),
            conversation=conversation,
            settings=copy.deepcopy(self.settings),
            model=model,
            message_thread_id=self.message_thread_id,
            id=id,
            description=description,
        )

    def detached_context(self,
                         conversation: "Conversation",
                         model: str | None = None) -> "AgentContext":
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
        copy of this agent run's effective settings. ``model``, when given,
        overrides the copy only: it is set on the cloned settings, never on
        this run's (or, for an unthreaded run, the user's shared template's).
        See :meth:`SubagentContext.detached_context` for the silent variant
        for contexts that have nothing to post with.
        """
        agent_data = AgentData(
            conversation=conversation,
            settings=copy.deepcopy(self.settings),
        )
        if model is not None:
            # On the copy only: the settings setter would re-point the
            # user's shared template when this run is unthreaded.
            agent_data.settings.model = model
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
