"""Background subagents with durable, resumable message queues.

The main assistant is agent ``0`` (the root): it owns ``ctx.conversation``
and its lifecycle belongs to the generation queue. Every spawned subagent
gets its own fresh ``Conversation``, its own silent ``AgentContext`` (a
copy of the mutable state, with no way to reach the chat), an inbox, and
an ``asyncio.Task`` running ``run_llm`` to completion in the background.

A subagent's state outlives its task:

* ``running`` - a task is working on it.
* ``idle``    - the run ended; the conversation is in sqlite and the
  record can be resumed by steering it.
* ``failed``  - the run raised; the record is kept for inspection only.

Each conversation checkpoints itself to its row in
``persistence.conversation_store`` (attached by the
``ConversationRepository`` that created or loaded it), and inbox mail goes
through a ``SubagentInbox``, a thin wrapper over the thread's sqlite
``MessageQueue``. On thread init ``restore_subagents`` rebuilds the
records and resumes ``running`` rows; queued mail needs no load step, so
a restart loses no work.

All cross-agent delivery is queue-mediated and drained only at the top of
an agent loop iteration, so an injected message can never split an
assistant tool_calls message from its tool results.
"""

import asyncio
import contextvars
import logging
import time
import uuid
from dataclasses import dataclass, field

from agent_inbox import (PARENT_ID, SubagentInbox, SubagentMessage,
                         SubagentStatus, address, clear_main_inbox,
                         conversation_epoch, get_main_inbox)
from chat_update_context import AgentContext, ChatUpdateContext
from conversation import Conversation
from handlers.run_llm import run_llm
from persistence import conversation_store
from persistence.conversation_repository import ConversationRepository
from tool_registry import BOTH, PARENT, SUBAGENT, agent_tool, surface_for

logger = logging.getLogger(__name__)

SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent working on behalf of a larger assistant, completing a "
    "single task in isolation.\n"
    "Work through the task independently, using the available tools as needed.\n"
    "You cannot talk to the user directly: your only audience is the parent "
    "assistant. Anything the user should see (files, images, results) has to "
    "be described or pointed at in your report.\n"
    "When you are done, end with a clear, self-contained final report: the "
    "parent assistant only reads your last message, so it must contain "
    "everything worth keeping - results, findings, and any facts the task "
    "asked for."
)

MAX_SUBAGENTS = 8
MAX_RECORDS = 32

# The record of the subagent currently running its tool loop; its mail and
# wakeups always go through the interactive parent in ``record.parent``.
_current_subagent: contextvars.ContextVar["SubagentRecord | None"] = (
    contextvars.ContextVar('current_subagent', default=None))


@dataclass
class SubagentRecord:
    id: str
    description: str
    parent: ChatUpdateContext
    # None while no task holds the conversation: sqlite is the source of
    # truth for an idle/failed/restored record.
    conversation: Conversation | None = None
    # The model this subagent runs with (also persisted with the row), so
    # a resumed run uses the same model as the original one.
    model: str | None = None
    inbox: SubagentInbox | None = None
    task: asyncio.Task | None = None
    status: SubagentStatus = SubagentStatus.RUNNING
    result: str | None = None
    notified: bool = False
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None

    def finish(self, status: SubagentStatus) -> None:
        self.status = status
        if self.ended_at is None:
            self.ended_at = time.monotonic()

    def mark_notified(self) -> bool:
        """Claim this record's single parent notification.

        Several paths can race to report one record; the first caller wins and
        notifies, later callers lose and stay silent. Returns whether the caller
        won.
        """
        if self.notified:
            return False
        self.notified = True
        return True

    @property
    def elapsed(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def get_subagents(ctx: ChatUpdateContext) -> dict[str, SubagentRecord]:
    return ctx.thread_data.subagents


def cancel_all_subagents(
        ctx: ChatUpdateContext) -> "asyncio.Task[None] | None":
    """Cancel every tracked subagent (e.g. on /start reset).

    Stop notifications are suppressed (no parent is left to notify) and
    stale inbox mail is dropped, so already-queued wakeups no-op on the
    empty inbox. The persisted rows and queued mail are then deleted
    best-effort, so a later thread init cannot resurrect the work this
    reset was meant to discard.

    Synchronous by design: /start calls it without an await. The cleanup
    itself is async, so it is scheduled and returned (callers ignore the
    return value; tests await it to observe the deletes).
    """
    for record in list(ctx.thread_data.subagents.values()):
        record.mark_notified()
        if record.task is not None and not record.task.done():
            record.task.cancel()
    ctx.thread_data.subagents = {}
    clear_main_inbox(ctx)
    return _schedule_thread_purge(ctx)


async def _purge_thread_state(ctx: ChatUpdateContext) -> None:
    """Best-effort deletion of this thread's persisted subagent state."""
    try:
        await conversation_store.delete_thread_subagents(
            ctx.user_id, ctx.message_thread_id)
    except Exception:
        logger.warning('Could not delete persisted subagents for user %d',
                       ctx.user_id, exc_info=True)
    try:
        from persistence.message_queue import create_message_queue
        async with create_message_queue() as queue:
            await queue.delete_for_thread(ctx.message_thread_id)
    except Exception:
        logger.warning('Could not delete queued agent mail for user %d',
                       ctx.user_id, exc_info=True)


def _schedule_thread_purge(
        ctx: ChatUpdateContext) -> "asyncio.Task[None] | None":
    try:
        return asyncio.get_running_loop().create_task(_purge_thread_state(ctx))
    except RuntimeError:
        logger.warning('No running loop to purge subagent state for user %d',
                       ctx.user_id)
        return None


def _running_count(ctx: ChatUpdateContext) -> int:
    return sum(1 for r in get_subagents(ctx).values()
               if r.status is SubagentStatus.RUNNING)


def ensure_parent_wakeup(ctx: ChatUpdateContext) -> asyncio.Task:
    """Queue a wakeup job for a delivery, whatever the parent is doing.

    Deliberately unconditional: an "is a parent loop running?" flag leaks True
    on exit paths that never drain and then silences all later notifications.
    Redundant wakeups are cheap: the first drains the inbox, the rest find it
    empty and return.
    """
    return asyncio.create_task(
        _wakeup_parent(ctx, conversation_epoch(ctx)))


async def _notify_parent(ctx: ChatUpdateContext,
                         message: SubagentMessage) -> None:
    """Deliver a message to the main agent and schedule its wakeup.

    The delivery (including the durable write) completes before the
    wakeup is scheduled, so the wakeup cannot miss its own mail.
    """
    await get_main_inbox(ctx).send(message)
    ensure_parent_wakeup(ctx)


async def _wakeup_parent(ctx: ChatUpdateContext, epoch: int) -> None:
    # Imported late: generation_queue needs this module's tool getters at
    # its own import time, so a top-level import here would be circular.
    from handlers.generation_queue import generate_response, submit_task

    async def mail_pending() -> bool:
        return (conversation_epoch(ctx) == epoch
                and not await get_main_inbox(ctx).empty())

    # Cheap no-op first: with nothing to deliver no job is enqueued. Re-checked
    # inside the job, because the mail can be drained in between.
    if not await mail_pending():
        return

    async def wakeup_job() -> None:
        if not await mail_pending():
            return
        await generate_response(ctx, content=None)

    try:
        await submit_task(ctx, wakeup_job)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.error('parent wakeup failed', exc_info=True)


async def _persist_status(parent: ChatUpdateContext, record: SubagentRecord,
                          status: SubagentStatus) -> None:
    """Update only a record's persisted status."""
    await conversation_store.update_subagent_status(
        parent.user_id, parent.message_thread_id, record.id, str(status))


def _repository(parent: ChatUpdateContext, record: SubagentRecord,
                model: str | None) -> ConversationRepository:
    """The repository for the record's row: subagent id plus the fields the
    row carries. Every site building it must agree on the fields (notably
    model), so the conversation is always loaded with the same identity."""
    effective_model = record.model if record.model is not None else model
    return ConversationRepository(
        parent.user_id, parent.message_thread_id,
        subagent_id=record.id, status=str(SubagentStatus.RUNNING),
        description=record.description, model=effective_model)


async def _run_subagent(parent: ChatUpdateContext, record: SubagentRecord,
                        model: str | None) -> None:
    conversation = record.conversation
    assert conversation is not None

    # The conversation checkpoints itself to the record's row (attached by
    # the ConversationRepository that loaded/created it): run_llm fires a
    # checkpoint after every drained inbox message and tool round, so a
    # crash mid-run loses no completed rounds.
    token = _current_subagent.set(record)
    inbox = record.inbox
    assert inbox is not None
    try:
        # Yield once before doing any work, so a stop that lands right
        # after subagent_start is delivered inside this try block (and so
        # the cancellation cleanup below runs even for a near-instant
        # stop).
        await asyncio.sleep(0)
        result = await run_llm(
            parent.new_subagent_context(conversation),
            model=model,
            conversation=conversation,
            tools=surface_for(SUBAGENT),
            inbox=inbox,
            stream_drafts=False,
            announce_tools=False,
        )
    except asyncio.CancelledError:
        record.finish(SubagentStatus.IDLE)
        record.conversation = None
        # No payload write: a cancelled run may have left a half-written
        # assistant/tool pair behind, and the last good payload is still
        # in sqlite. Only the status changes, so steering can resume it.
        await _persist_status(parent, record, SubagentStatus.IDLE)
        # A task cancelled before its first run never runs this cleanup, so
        # subagent_stop owns the stop notice; this is only a mid-run fallback.
        if record.mark_notified():
            try:
                await _notify_parent(
                    parent,
                    SubagentMessage(id=record.id, state=SubagentStatus.IDLE,
                                    description=record.description,
                                    result=record.result or ''))
            except Exception:
                logger.warning('subagent stop notification failed',
                               exc_info=True)
        raise
    except Exception as e:
        record.finish(SubagentStatus.FAILED)
        record.result = f"Subagent error: {e}"
        record.conversation = None
        await _persist_status(parent, record, SubagentStatus.FAILED)
        # Log the failure whoever owns the user-visible notice: the
        # notification claim only gates the inbox receipt, never the
        # operator log.
        logger.warning('subagent %s failed: %s', record.id, e,
                       exc_info=True)
        if record.mark_notified():
            try:
                await _notify_parent(
                    parent,
                    SubagentMessage(id=record.id, state=SubagentStatus.FAILED,
                                    description=record.description,
                                    result=str(e)))
            except Exception:
                logger.warning('subagent failure notification failed',
                               exc_info=True)
        return
    finally:
        _current_subagent.reset(token)

    record.finish(SubagentStatus.IDLE)
    record.result = result
    # The payload was checkpointed through the run (the final reply is only
    # in record.result, never in history), so only the status changes here.
    await _persist_status(parent, record, SubagentStatus.IDLE)
    # The run is over: drop the in-memory history. sqlite is the source
    # of truth, so a steer reloads exactly what was persisted.
    record.conversation = None
    if record.mark_notified():
        try:
            await _notify_parent(
                parent,
                SubagentMessage(id=record.id, state=SubagentStatus.IDLE,
                                description=record.description,
                                result=result))
        except Exception:
            logger.warning('subagent parent notification failed',
                           exc_info=True)


@agent_tool(
    description=(
        "Start a background subagent and return its id immediately (no wait). "
        "Subagent has fresh context, no history: include all context in "
        "prompt. Shares your tools (except subagent controls and chat-posting "
        "tools) and sandbox; files persist. It can message you via "
        "subagent_send_to_parent. You get its final report on completion; "
        "no polling or tool call loops needed."),
    parameters={
        "description": {
            "type": "string",
            "description": ("Short 3-5 word task label, shown to user"),
        },
        "prompt": {
            "type": "string",
            "description": ("Subagent task. Include context, constraints, and "
                            "required final report contents."),
        },
        "model": {
            "type": "string",
            "description": ("Optional model id for this subagent, overriding "
                            "the subagent model setting. Omit to use the "
                            "default."),
        },
    })
async def subagent_start(ctx: ChatUpdateContext, description: str,
                         prompt: str, model: str | None = None) -> str:
    description = description.strip()
    if not description:
        return "Error: description must be non-empty."
    if _running_count(ctx) >= MAX_SUBAGENTS:
        return (f"Error: too many running subagents "
                f"(max {MAX_SUBAGENTS}). Stop one first.")
    sid = uuid.uuid4().hex[:6]
    subs = get_subagents(ctx)
    while sid in subs:
        sid = uuid.uuid4().hex[:6]
    # A per-call model wins over the subagent model setting; a blank one is
    # no override at all (a model can pass ""), so it falls back too.
    effective_model = (model or "").strip() or ctx.settings.subagent_model
    # Prune oldest ended (idle/failed) records so long sessions don't
    # accumulate full subagent histories (dicts preserve insertion order).
    ended = [sid for sid, old in subs.items()
             if old.status is not SubagentStatus.RUNNING]
    while len(subs) >= MAX_RECORDS and ended:
        del subs[ended.pop(0)]
    repo = ConversationRepository(
        ctx.user_id, ctx.message_thread_id, subagent_id=sid,
        status=str(SubagentStatus.RUNNING), description=description,
        model=effective_model)
    conversation = repo.new_conversation([
        {"role": "system",
         "content": f"{SUBAGENT_SYSTEM_PROMPT}\n\nTask: {description}"},
        {"role": "user", "content": prompt},
    ])
    record = SubagentRecord(
        id=sid,
        description=description,
        parent=ctx,
        conversation=conversation,
        model=effective_model,
        inbox=SubagentInbox(address(ctx.user_id, ctx.message_thread_id, sid)),
    )
    # Persist the initial row before the task exists: a crash during the
    # first round then leaves a resumable (running) record, not a ghost the
    # parent has already been told about.
    await conversation.checkpoint()
    subs[sid] = record
    record.task = asyncio.create_task(
        _run_subagent(ctx, record, model=effective_model))
    return (f"Started subagent {sid} (`{description}`). It runs in the "
            f"background; you will be notified when it finishes. "
            f"Use subagent_steer to message it.")


@agent_tool(
    description=("List subagents with ids, statuses, and runtimes."))
async def subagent_list(ctx: ChatUpdateContext) -> str:
    subs = get_subagents(ctx)
    if not subs:
        return "No subagents."
    lines = []
    for sid, rec in subs.items():
        if rec.status is SubagentStatus.RUNNING:
            state = f"{rec.status}, running {format_duration(rec.elapsed)}"
        else:
            state = str(rec.status)
        lines.append(f"- {sid}: `{rec.description}` [{state}]")
    return ("Notice: Do not repeatedly call subagent_list; you will be notified when subagents finish. "
            "Subagents:\n" + "\n".join(lines))


@agent_tool(
    description="Stop a running subagent by id.",
    parameters={
        "id": {
            "type": "string",
            "description": "Subagent id from subagent_start",
        },
    })
async def subagent_stop(ctx: ChatUpdateContext, id: str) -> str:
    subs = get_subagents(ctx)
    record = subs.get(id)
    if record is None:
        return f"Error: unknown subagent {id}."
    if record.status is not SubagentStatus.RUNNING:
        return f"Subagent {id} already {record.status}."
    # Own the stop notice: a task cancelled before its first run never runs its
    # cleanup. No inbox notice, since the tool result already tells the parent
    # loop; mark_notified keeps the fallback from doubling up. The task's own
    # cancellation handler sets IDLE, so the record stays resumable.
    record.mark_notified()
    if record.task is not None and not record.task.done():
        record.task.cancel()
    try:
        await ctx.messaging.send_message(
            f"Subagent `{record.description}` ({id}) stopped.")
    except Exception:
        logger.warning('subagent stop notification failed', exc_info=True)
    return f"Stopped subagent {id} (`{record.description}`)."


@agent_tool(
    description=(
        "Message a running subagent mid-run, or resume an idle one "
        "Use to redirect, answer questions, "
        "or continue a finished subagent's work."),
    parameters={
        "id": {
            "type": "string",
            "description": "Subagent id from subagent_start",
        },
        "message": {
            "type": "string",
            "description": "Message for subagent",
        },
    })
async def subagent_steer(ctx: ChatUpdateContext, id: str,
                         message: str) -> str:
    subs = get_subagents(ctx)
    record = subs.get(id)
    if record is None:
        return f"Error: unknown subagent {id}."
    if record.status is SubagentStatus.FAILED:
        return f"Error: subagent {id} is failed, cannot message it."
    resuming = record.status is SubagentStatus.IDLE
    if resuming:
        conversation = record.conversation
        if conversation is None:
            conversation = await _repository(ctx, record, record.model).load()
        if conversation is None:
            return f"Error: subagent {id} has no saved conversation."
        record.conversation = conversation
        record.status = SubagentStatus.RUNNING
        record.started_at = time.monotonic()
        record.ended_at = None
        record.notified = False
    elif record.status is not SubagentStatus.RUNNING:
        return f"Error: subagent {id} is {record.status}, cannot message it."
    # Send before starting the task: the resumed run drains its inbox at the
    # top of the first iteration, so this message is the first thing it sees.
    inbox = record.inbox
    assert inbox is not None
    await inbox.send(SubagentMessage(id=PARENT_ID,
                                     state=SubagentStatus.STEER,
                                     result=message))
    if resuming:
        record.task = asyncio.create_task(
            _run_subagent(ctx, record, model=record.model))
    return f"Message queued for subagent {id}."


@agent_tool(
    scope=SUBAGENT,
    description=(
        "Send progress update to parent assistant (you keep running). "
        "Use for progress worth surfacing before final report."),
    parameters={
        "message": {
            "type": "string",
            "description": "Progress update for parent",
        },
    })
async def subagent_send_to_parent(ctx: AgentContext,
                                  message: str) -> str:
    """Send a progress update back to the parent assistant.

    Subagents use it for progress worth surfacing before the final
    report; the state is RUNNING - the most up-to-date fact at send
    time - so the parent can tell interim mail apart from end-of-run
    reports (idle/failed). Subagent-only: the record comes from the
    running subagent context, never from the caller.

    The parent context comes from the record, never from the sender's
    silent context: that copy owns no inbox and no generation queue, and
    running the parent loop on it would write to the wrong conversation.
    """
    record = _current_subagent.get()
    if record is None:
        return "Error: no parent assistant is available for this context."
    parent = record.parent
    description = record.description
    sender_id = record.id
    await _notify_parent(
        parent, SubagentMessage(id=sender_id, state=SubagentStatus.RUNNING,
                                description=description, result=message))
    return "Status sent to parent."


async def restore_subagents(ctx: ChatUpdateContext) -> None:
    """Rebuild this thread's subagent records from sqlite, once.

    Called from ``middleware.init_conversation`` after the main
    conversation is loaded. Idle/failed records come back without their
    payload; running rows reload their conversation and are resumed, so a
    process restart continues the work instead of losing it. Queued mail
    needs no load step: the inbox reads sqlite directly, so whatever was
    still queued is available to the next drain.
    """
    if ctx.thread_data.subagents_restored:
        return
    ctx.thread_data.subagents_restored = True
    try:
        rows = await conversation_store.load_subagent_rows(
            ctx.user_id, ctx.message_thread_id, MAX_RECORDS)
        subs: dict[str, SubagentRecord] = {}
        for row in rows:
            sid = str(row['subagent_id'])
            try:
                status = SubagentStatus(str(row['status']))
            except ValueError:
                status = SubagentStatus.IDLE
            model = row['model']
            model = str(model) if model is not None else None
            description = str(row['description'] or '')
            conversation = None
            if status is SubagentStatus.RUNNING:
                # Load through the record's repository so the resumed run's
                # conversation checkpoints back to the same row.
                conversation = await ConversationRepository(
                    ctx.user_id, ctx.message_thread_id, subagent_id=sid,
                    status=str(status), description=description,
                    model=model).load()
                if conversation is None:
                    # An unreadable payload cannot be resumed; keep the
                    # record visible as idle rather than crashing the init.
                    status = SubagentStatus.IDLE
            subs[sid] = SubagentRecord(
                id=sid,
                description=description,
                parent=ctx,
                conversation=conversation,
                model=model,
                status=status,
                inbox=SubagentInbox(
                    address(ctx.user_id, ctx.message_thread_id, sid)),
            )
        ctx.thread_data.subagents = subs
        for record in subs.values():
            if record.status is not SubagentStatus.RUNNING:
                continue
            record.started_at = time.monotonic()
            record.task = asyncio.create_task(
                _run_subagent(ctx, record, model=record.model))
    except Exception:
        # Let the next init retry instead of leaving the thread half
        # restored for the rest of the process's life.
        ctx.thread_data.subagents_restored = False
        raise
