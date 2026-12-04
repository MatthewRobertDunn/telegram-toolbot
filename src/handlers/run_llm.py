import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import config
from agent_inbox import SubagentInbox, SubagentMessage
from async_utils import atomic, atomic_call
from tool_registry import ToolSurface
from chat_update_context import AgentContext
from conversation import Conversation, ConversationMessage
from user_settings import UserSettings
from .draft_streamer import DraftSink
from .consume_stream import ConsumeStreamResult, consume_stream
from .presenter import NullPresenter, RunPresenter
from tool_result import ToolCallResult
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

client = AsyncOpenAI(api_key=config.OPENAI_KEY,
                     base_url=config.OPENAI_BASE_URL)

# Returned in place of a reply when the model could not be reached or said
# nothing usable. Callers that need to detect failure (e.g. compaction)
# compare against these instead of the literal strings.
NO_RESPONSE_MESSAGE = "Problem getting response from model."
NO_CONTENT_MESSAGE = "Model response had no content."

# Backoff grows 1.2x per attempt; one sleep is capped
# (config.api_retry_max_delay) so a single backoff cannot swallow hours of
# the retry budget.
RETRY_BACKOFF_GROWTH = 1.2

# Completion retry budget. Do not turn this into a short fail-fast policy:
# requests normally go to an LLM router that reroutes a failing request to
# another model, so nearly every failure is transient and the budget is
# intentionally huge (config.api_retry_time). Every context kind gets the
# same budget; no per-context or per-call override.


def _loop_time() -> float:
    """Monotonic clock for the retry budget. Module-level so tests can
    fake it without patching asyncio globally."""
    return asyncio.get_running_loop().time()


# Module alias of asyncio.sleep, for the same reason.
_sleep = asyncio.sleep


def _retry_max_delay() -> float:
    """Upper bound, in seconds, on one retry sleep."""
    return float(config.api_retry_max_delay)


def _retry_budget() -> float:
    """Wall-clock retry budget in seconds, shared by every context kind."""
    return float(config.api_retry_time)


def _non_retryable(error: Exception) -> bool:
    """Whether waiting cannot fix this error: only 401/403, which fail for
    every model the router could reroute to. Everything else (timeouts,
    connection errors, 429, 5xx, router-remapped 400s, even TypeError or
    ValueError from the SDK or stream handling) is presumed transient."""
    status = getattr(error, 'status_code', None)
    return isinstance(status, int) and status in (401, 403)


async def execute_tool_call(ctx: AgentContext, tool_call,
                            tool_map: dict) -> str | ToolCallResult:
    name = tool_call.function.name
    func = tool_map.get(name)
    if func is None:
        return f"Unknown tool: {name}"
    try:
        # Model-provided: malformed JSON is a model mistake, not a crash.
        # It is answered as a tool result so the loop can tell the model
        # (which can retry with fixed arguments) instead of killing the
        # whole queued job with an unhandled exception.
        arguments = json.loads(tool_call.function.arguments)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        return (f"Error: arguments for '{name}' are not valid JSON "
                f"({e}); call the tool again with a JSON object.")
    try:
        if getattr(func, '_needs_ctx', False):
            result = await func(ctx, **arguments)
        else:
            result = await func(**arguments)
        if isinstance(result, ToolCallResult):
            return result
        return str(result)
    except Exception as e:
        return f"Tool '{name}' execution error: {e}"


async def _drain_inbox(conversation: Conversation,
                       inbox: SubagentInbox | None,
                       presenter: RunPresenter | None = None,
                       on_change: Callable[[Conversation], Awaitable[None]]
                       | None = None) -> None:
    """Move queued agent messages into the conversation as user turns.

    Called at the top of every agent loop iteration - the only injection
    point, so an injected message can never split an assistant tool_calls
    message from its tool results. When a presenter is given, each message
    is also posted as a collapsible receipt linked to the injected turn.

    Ordering invariant: ``on_change`` persists the conversation *before*
    ``acknowledge`` deletes the queue row, so a crash redelivers the message
    rather than losing it; ``contains_inbox_message`` makes that redelivery
    a no-op instead of a duplicate turn. If the hook raises, the row survives.
    The receipt post and the id attachment run as one cancellation unit, and
    both run before the persist, so a saved row always carries the ids of the
    posts it describes.
    """
    if inbox is None:
        return
    while True:
        message = await inbox.dequeue()
        if message is None:
            break
        queue_id = message.queue_id
        # dequeue() stamps the id from the queue row, so it is never None.
        assert queue_id is not None
        if not conversation.contains_inbox_message(queue_id):
            user_message = conversation.add_inbox_message(
                queue_id, message.format())
            if presenter is not None:
                # Bind both to locals: pyright narrows ``message`` past the
                # None check, but does not carry that narrowing into a
                # closure that outlives the next loop iteration.
                mail = message
                sink = user_message
                await atomic_call(
                    lambda: presenter.inbox_message(mail),
                    lambda ids: sink.add_telegram_message_id(ids)
                    if ids else None,
                )
            if on_change is not None:
                await on_change(conversation)
        await inbox.acknowledge(message)


@dataclass(frozen=True)
class RunConfig:
    """Everything one run_llm call can vary.

    run_llm's keyword arguments map onto this one-for-one; the phases take
    the config object instead. ``conversation`` is always
    ``ctx.conversation`` - the caller owns which conversation a run sees by
    building a detached context - so the phases never see a None.
    """

    # No default: the resolved history is not optional, and every
    # constructor passes it by keyword.
    conversation: Conversation
    model: str | None = None
    tools: ToolSurface | None = None
    inbox: SubagentInbox | None = None
    on_change: Callable[[Conversation], Awaitable[None]] | None = None

    @property
    def offer_tools(self) -> bool:
        return self.tools is not None


def _request_kwargs(cfg: RunConfig, settings: UserSettings) -> dict:
    """The chat.completions.create kwargs for one round, assembled from
    cfg and the history."""
    create_kwargs: dict = dict(
        model=cfg.model if cfg.model is not None else settings.model,
        messages=cfg.conversation.to_openai(),
        n=1,
        temperature=settings.temperature,
        top_p=settings.top_p,
        stream=True,
        extra_headers={
            "x-opencode-session": cfg.conversation.id,
        },
    )
    tools = cfg.tools
    if tools is not None:
        create_kwargs["tools"] = tools.definitions
        create_kwargs["tool_choice"] = "auto"
    return create_kwargs


async def _one_completion(cfg: RunConfig,
                          settings: UserSettings,
                          presenter: RunPresenter,
                          strip_thinking: bool,
                          budget: float) -> ConsumeStreamResult | None:
    """One completion request under the module retry policy.

    Retries within the wall-clock ``budget``; a budget of zero or less
    means a single attempt. Returns the consumed stream, or None when the
    budget is spent or a non-retryable error came back (the caller turns
    that into NO_RESPONSE_MESSAGE). Cancellation propagates immediately,
    so /stop and subagent_stop interrupt the retry sleep. Fail-fast is
    401/403 only.
    """
    # A non-positive budget means "no retries", never "unbounded": the
    # first attempt always runs, and the first failure gives up.
    budget = max(0.0, float(budget))
    give_up_at = _loop_time() + budget
    time_to_wait = 1.0
    attempt = 0
    while True:
        if attempt and _loop_time() >= give_up_at:
            break
        attempt += 1
        # Outside the retry try: assembly is deterministic, so a failure
        # here is a bug (or broken history), not a transient condition.
        create_kwargs = _request_kwargs(cfg, settings)
        try:
            presenter.new_round()
            response: Any = await client.chat.completions.create(
                **create_kwargs)
            message = await consume_stream(
                response, presenter, strip_thinking=strip_thinking)
            if (not message.content and not message.reasoning_content
                    and (not message.tool_calls or not cfg.offer_tools)):
                raise RuntimeError('empty response from model')
            return message
        except Exception as e:
            if _non_retryable(e):
                logger.warning(
                    'completion failed with a non-retryable error '
                    '(%s, status %s): %s; not retrying',
                    type(e).__name__, getattr(e, 'status_code', '-'), e)
                return None
            logger.warning(
                'completion attempt %d failed (%s: %s); %.0fs of '
                'retry budget left', attempt, type(e).__name__, e,
                max(0.0, give_up_at - _loop_time()))
            if _loop_time() >= give_up_at:
                break
            await _sleep(time_to_wait)
            time_to_wait = min(time_to_wait * RETRY_BACKOFF_GROWTH,
                               _retry_max_delay())
    logger.warning('completion retry budget of %.0fs spent after %d '
                   'attempt(s); giving up', budget, attempt)
    return None


async def _dispatch_tool_calls(ctx: AgentContext,
                               conversation: Conversation,
                               message: ConsumeStreamResult,
                               tool_map: dict,
                               presenter: RunPresenter,
                               ) -> None:
    """Record one tool-call turn in history and execute every call.

    Asks the presenter to announce each call (which returns the Telegram ids
    to link to the assistant message), executes it, appends its result, and
    attaches tool-supplied images as a follow-up user message, leaving
    history ready for the next completion round.
    """
    assistant_message = conversation.add_assistant(message.content or '')
    if message.reasoning_content:
        # DeepSeek/Kimi thinking mode require the reasoning_content of a
        # tool-call turn to be passed back on every later request; dropping
        # it makes the API reject the turn and poisons the whole session.
        assistant_message['reasoning_content'] = message.reasoning_content
    assistant_message['tool_calls'] = [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
        }
        for tc in message.tool_calls or []
    ]

    images = []
    for tc in message.tool_calls or []:
        name = tc.function.name
        args = tc.function.arguments
        logger.info("tool call: %s(%s)", name, args)
        # The announcement and the id attachment run as one cancellation
        # unit, so a cancelled post still lands on the assistant message.
        await atomic_call(
            lambda: presenter.tool_call(name, args),
            lambda ids: assistant_message.add_telegram_message_id(ids)
            if ids else None,
        )
        result = await execute_tool_call(ctx, tc, tool_map)
        if isinstance(result, ToolCallResult):
            logger.info("tool result (%s): image attached", name)
            conversation.add_tool(result.text, tc.id)
            if result.image is not None:
                images.append(result.image)
            continue
        logger.info("tool result (%s): %s...", name, result[:200])
        conversation.add_tool(result, tc.id)

    for image in images:
        conversation.add_image(image.data, image.mime,
                               "(a tool attached this image)")


async def run_llm(ctx: AgentContext,
                  model: str | None = None,
                  tools: ToolSurface | None = None,
                  inbox: SubagentInbox | None = None,
                  on_change: Callable[[Conversation], Awaitable[None]]
                  | None = None,
                  presenter: RunPresenter | None = None) -> str:
    """Run a model conversation to completion, executing tool calls as needed.

    ``ctx`` is the context this run acts in: its conversation is
    ``ctx.conversation`` (nested calls that must not touch the caller's
    history build a detached context - see
    ``ChatUpdateContext.detached_context`` - whose fresh id becomes this
    request's x-opencode-session), and its settings drive the request.
    ``presenter`` is how the run reaches the user; ``NullPresenter`` is
    silent, so a subagent's context needs no special casing.

    tools is a ToolSurface (see tool_registry.surface_for); None means no
    tools. A hallucinated name outside the surface gets 'Unknown tool'.
    inbox, when given, is drained at the top of every iteration - the only
    injection point.

    ``on_change`` is an optional persistence hook called with the
    conversation whenever it has grown something worth keeping: after each
    drained inbox message (before that message's queue row is
    acknowledged, so a failed save redelivers instead of losing mail) and
    after each tool-call round (so the calls and their results survive a
    crash before the next completion request).
    """
    if presenter is None:
        presenter = NullPresenter()
    cfg = RunConfig(model=model, conversation=ctx.conversation,
                    tools=tools, inbox=inbox, on_change=on_change)
    settings = ctx.settings
    effective_model = cfg.model if cfg.model is not None else settings.model

    tool_map = cfg.tools.functions if cfg.tools else {}
    await presenter.start()

    while True:
        await _drain_inbox(cfg.conversation, cfg.inbox, presenter,
                           cfg.on_change)
        message = await _one_completion(
            cfg, settings, presenter,
            strip_thinking=effective_model in config.THINK_SPLIT_MODELS,
            budget=_retry_budget())
        if message is None:
            presenter.new_round()
            return NO_RESPONSE_MESSAGE

        # The presenter decides whether thinking is user-facing (it is for
        # the main loop, not for compaction's summary or impersonation
        # clone); only attach a history block when something was actually
        # posted, so silent runs leave no trailing thinking behind.
        ids = await presenter.thinking(message.reasoning_content)
        if ids:
            cfg.conversation.add_thinking(telegram_message_ids=ids)
        if not message.tool_calls or not cfg.offer_tools:
            if message.tool_calls:
                logger.warning('model returned tool calls while tools are '
                               'disabled; ignoring them')
            if message.content:
                return message.content
            if message.reasoning_content:
                return message.reasoning_content
            return NO_CONTENT_MESSAGE
        await _dispatch_tool_calls(ctx, cfg.conversation, message, tool_map,
                                   presenter)
        # Persist the tool round (calls plus results) before asking the
        # model for the next completion: a crash in between must not lose
        # an assistant tool_calls turn whose results already ran.
        if cfg.on_change is not None:
            await cfg.on_change(cfg.conversation)
