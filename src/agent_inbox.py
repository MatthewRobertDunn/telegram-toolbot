"""Per-thread agent inbox state.

The main assistant owns one inbox plus the conversation epoch on
``ctx.thread_data``. Both ``handlers.generation_queue`` (the worker that
drains the parent loop) and ``tools.subagent`` (background producers)
share this state, so it lives here instead of in either of them.

Wakeup protocol (always-enqueue): every notification puts its mail on the
inbox and schedules a wakeup job no matter what the parent is doing.
There is deliberately no "parent loop is active" flag to consult or
release. Redundant wakeups are acceptable: N notifications may queue N
jobs, the first drains the whole inbox and the rest find it empty and
no-op (no send, no persistence). Losing mail requires dropping a wakeup
job *and* never draining the inbox again; a /stop that drops queued items
can always be followed by the next user turn, which drains whatever is
still queued.

Cross-agent traffic is strongly typed: every inbox carries
``SubagentMessage`` (never raw strings) via ``SubagentInbox``, whose
``send``/``put_nowait``/``get_nowait`` take and return the message shape.
Display text is built from the fields at drain time (see
``SubagentMessage.format``) instead of being threaded through as
pre-rendered strings.

An inbox is *durable* when constructed with a ``MessageQueue``: ``send``
then also writes the message to sqlite (recording its row id on
``queue_id``), and ``recover`` reloads whatever is still queued for that
address. A consumer deletes the row with ``acknowledge`` once the
message is safely in its conversation. Without a queue the inbox is
memory-only and ``send`` stamps a negative local id, so the shapes and
the draining code stay identical.
"""

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chat_update_context import ChatUpdateContext
    from persistence.message_queue import MessageQueue

#: Sender id used for parent-originated inbox mail (steers into a
#: subagent's inbox, parent notes back into its own).
PARENT_ID = "parent"


class SubagentStatus(StrEnum):
    """The one status vocabulary for subagent records and inbox mail.

    Both ``SubagentRecord.status`` and ``SubagentMessage.state`` use it,
    so a record can be funneled into a receipt without a state rename.
    Being a ``StrEnum`` the members format and compare as their lowercase
    values, matching stored text and model-facing rendering.
    """

    RUNNING = "running"
    #: The run ended, but the record can be resumed by steering it.
    IDLE = "idle"
    FAILED = "failed"
    # Parent-originated steering mail: not a subagent state at all.
    STEER = "steer"


#: Inbox states that end a run. A receipt names these in the summary;
#: anything else (interim progress) gets no suffix - the sender is still
#: alive. IDLE ends the run but stays resumable by steering, so it counts
#: as an end state for receipts without being terminal for the record.
RUN_END_STATES = frozenset({SubagentStatus.IDLE, SubagentStatus.FAILED})


@dataclass
class SubagentMessage:
    """One structured inbox delivery.

    id: sender - subagent id, or "parent" for parent-originated mail.
    state: a SubagentStatus - running (still alive) | idle | failed |
        steer.
    description: subagent description ("" when unknown/inapplicable).
    result: report body, error detail, progress text, or steer text.
    queue_id: the durable queue row this message came from, or a negative
        local id for a memory-only send (None until sent/recovered).
    """

    id: str
    state: SubagentStatus
    description: str = ""
    result: str = ""
    queue_id: int | None = None

    def format(self) -> str:
        """Full conversation text for the model."""
        label = f"[{self.id}"
        if self.description:
            label += f" ({self.description})"
        label += f" {self.state}]"
        if self.result:
            label += f":\n{self.result}"
        return label


class SubagentInbox:
    """An inbox strongly typed to ``SubagentMessage``.

    The live queue is always in memory, so a drain never touches the
    database. With a ``MessageQueue`` attached, ``send`` also persists
    the message and ``recover`` rebuilds pending mail at startup;
    ``acknowledge`` deletes the stored row once a consumer has committed
    the message. ``send``/``put_nowait`` reject anything but a
    ``SubagentMessage`` so unstructured strings can never sneak in.
    """

    def __init__(self, queue: "MessageQueue | None" = None,
                 address: str = '') -> None:
        self._memory: asyncio.Queue[SubagentMessage] = asyncio.Queue()
        self._queue = queue
        #: Durable address for this inbox (see ``address``); unused when
        #: the inbox is memory-only.
        self.address = address
        # Memory-only sends still get ids, but they must never collide
        # with real (positive) sqlite row ids used by ``acknowledge``.
        self._next_local_id = -1

    @property
    def durable(self) -> bool:
        """Whether sends are also persisted to sqlite."""
        return self._queue is not None

    async def send(self, message: SubagentMessage) -> None:
        """Deliver a message, persisting it first when durable.

        The in-memory put happens after the durable write, so a message
        that failed to persist never looks delivered.
        """
        if not isinstance(message, SubagentMessage):
            raise TypeError(
                "SubagentInbox only accepts SubagentMessage, got "
                f"{type(message).__name__}")
        queue = self._queue
        if queue is not None:
            message.queue_id = await queue.send(
                message.id, self.address, str(message.state), message.result)
        else:
            message.queue_id = self._next_local_id
            self._next_local_id -= 1
        self._memory.put_nowait(message)

    def put_nowait(self, message: SubagentMessage) -> None:
        """Enqueue in memory only (no persistence)."""
        if not isinstance(message, SubagentMessage):
            raise TypeError(
                "SubagentInbox only accepts SubagentMessage, got "
                f"{type(message).__name__}")
        self._memory.put_nowait(message)

    def get_nowait(self) -> SubagentMessage:
        """The oldest queued message; raises ``asyncio.QueueEmpty``."""
        return self._memory.get_nowait()

    def dequeue(self) -> SubagentMessage | None:
        """The oldest queued message, or None when the inbox is empty.

        A message that never went through ``send``/``recover`` (a bare
        ``put_nowait``) is stamped with a negative local id here, so a
        drained message always carries an id for the conversation to
        dedupe on - each such message getting its own, so two of them
        can never be mistaken for one redelivery.
        """
        try:
            message = self._memory.get_nowait()
        except asyncio.QueueEmpty:
            return None
        if message.queue_id is None:
            message.queue_id = self._next_local_id
            self._next_local_id -= 1
        return message

    async def get(self) -> SubagentMessage:
        """The oldest queued message, waiting for one when empty.

        Backwards-compatible with the old ``asyncio.Queue`` subclass;
        the drain paths use ``get_nowait``/``dequeue`` instead.
        """
        return await self._memory.get()

    def empty(self) -> bool:
        return self._memory.empty()

    async def acknowledge(self, message: SubagentMessage) -> None:
        """Delete the durable row behind a delivered message, if any."""
        queue = self._queue
        queue_id = message.queue_id
        if queue is None or queue_id is None or queue_id <= 0:
            return
        await queue.acknowledge(queue_id)

    async def recover(self) -> None:
        """Reload still-queued durable mail into memory (oldest first).

        Row ids are kept on each message so a later ``acknowledge`` can
        delete exactly the rows this process delivered.
        """
        queue = self._queue
        if queue is None:
            return
        for row in await queue.drain(self.address):
            try:
                state = SubagentStatus(str(row['state']))
            except ValueError:
                state = SubagentStatus.IDLE
            self.put_nowait(SubagentMessage(
                id=str(row['from_addr']), state=state, description='',
                result=str(row['message']), queue_id=int(str(row['id']))))


def address(user_id: int, thread_id: int | None, subagent_id: str) -> str:
    """The durable queue address of one agent in one thread.

    ``thread_id`` may be None (unthreaded chat); the literal "None"
    segment is fine because the queue treats addresses as opaque strings.
    """
    return f"{user_id}.{thread_id}.{subagent_id}"


def get_thread_queue(ctx: "ChatUpdateContext") -> "MessageQueue":
    """The thread's durable queue, cached on ``thread_data``.

    Imported late: this module stays a leaf for the many callers that
    only need the message/status vocabulary.
    """
    queue = ctx.thread_data.message_queue
    if queue is None:
        from persistence.message_queue import MessageQueue
        queue = MessageQueue()
        ctx.thread_data.message_queue = queue
    return queue


def get_main_inbox(ctx: "ChatUpdateContext") -> SubagentInbox:
    """The thread's main-assistant inbox (agent "0"), created on demand."""
    inbox = ctx.thread_data.main_inbox
    if inbox is None:
        inbox = SubagentInbox(
            get_thread_queue(ctx),
            address(ctx.user_id, ctx.message_thread_id, "0"))
        ctx.thread_data.main_inbox = inbox
    return inbox


def clear_main_inbox(ctx: "ChatUpdateContext") -> None:
    """Drop the main inbox (e.g. on /start: stale reports must not leak
    into the fresh conversation)."""
    ctx.thread_data.main_inbox = None


def conversation_epoch(ctx: "ChatUpdateContext") -> int:
    return ctx.thread_data.conversation_epoch


def bump_conversation_epoch(ctx: "ChatUpdateContext") -> int:
    ctx.thread_data.conversation_epoch += 1
    return ctx.thread_data.conversation_epoch
