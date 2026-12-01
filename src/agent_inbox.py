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
``send``/``dequeue`` take and return the message shape. Display text is
built from the fields at drain time (see ``SubagentMessage.format``)
instead of being threaded through as pre-rendered strings.

An inbox is a thin wrapper over a ``MessageQueue``: ``send`` serialises
the whole message into the queue payload (recording its row id on
``queue_id``), ``dequeue`` reads the oldest queued row back, and
``acknowledge`` deletes that row once the message is safely in the
consumer's conversation. sqlite is therefore the only queue: an idle
inbox holds no memory and recovered mail is available without a load
step.
"""

import json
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
    queue_id: the queue row this message came from (None until sent or
        dequeued).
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

    def to_json(self) -> str:
        """Serialise the message for a ``MessageQueue`` payload.

        ``queue_id`` is deliberately omitted: it identifies a queue row,
        not the message itself, and is stamped from that row on read.
        """
        return json.dumps({
            'id': self.id,
            'state': str(self.state),
            'description': self.description,
            'result': self.result,
        })

    @classmethod
    def from_json(cls, raw: str, queue_id: int | None = None
                  ) -> "SubagentMessage":
        """Rebuild a message from a queue payload."""
        data = json.loads(raw)
        return cls(
            id=str(data['id']),
            state=SubagentStatus(data['state']),
            description=str(data.get('description') or ''),
            result=str(data.get('result') or ''),
            queue_id=queue_id,
        )


class SubagentInbox:
    """An inbox strongly typed to ``SubagentMessage``.

    A thin wrapper over a ``MessageQueue``: sqlite is the only queue, so
    a drain reads (and an acknowledge deletes) a row rather than popping
    from memory. That means a crash between delivering a message and
    acknowledging it redelivers the mail, never loses it; consumers
    dedupe on ``queue_id``.
    """

    def __init__(self, queue: "MessageQueue", address: str) -> None:
        self._queue = queue
        self.address = address

    async def send(self, message: SubagentMessage) -> None:
        """Deliver a message, stamping it with its queue row id."""
        message.queue_id = await self._queue.send(
            message.id, self.address, message.to_json())

    async def dequeue(self) -> SubagentMessage | None:
        """The oldest queued message, or None when the inbox is empty.

        Peek only: the row stays queued until ``acknowledge`` deletes it.
        """
        row = await self._queue.peek(self.address)
        if row is None:
            return None
        return SubagentMessage.from_json(
            str(row['payload']), queue_id=int(str(row['id'])))

    async def acknowledge(self, message: SubagentMessage) -> None:
        """Delete the queue row behind a delivered message, if any."""
        if message.queue_id is not None:
            await self._queue.acknowledge(message.queue_id)

    async def empty(self) -> bool:
        """Whether the inbox has no queued mail."""
        return await self._queue.peek(self.address) is None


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
