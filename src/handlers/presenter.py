"""Presentation for one ``run_llm`` call.

``run_llm`` is a pure agent loop: it owns the conversation, the model, the
tools and the inbox, and it emits what happens through a ``RunPresenter``.
Nothing in ``run_llm`` knows how to talk to the user - whether that is
Telegram, a test fake, or nothing at all. The caller picks the presenter.

Two presenters ship here:

* ``NullPresenter`` - silent. Subagents use it: they have no chat.
* ``TelegramPresenter`` - streams drafts, announces tool calls, posts
  receipts and kept thinking to a Telegram chat. It decides each of those
  itself (respecting ``show_tool_output`` and a ``thinking`` flag), so
  ``run_llm`` never consults settings or knows whether it is the main loop.

The methods that post something return the Telegram message ids the post
produced; ``run_llm`` attaches them to the conversation message before any
``on_change`` persistence, so a saved history row always carries the ids of
the posts it describes. Durability (``on_change``) is deliberately *not*
part of the presenter: a failed save must abort and leave the inbox row
unacked, while a failed post degrades silently, and those are opposite
error policies.
"""

from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

from agent_inbox import (PARENT_ID, RUN_END_STATES, SubagentMessage)
from chat_update_context import ChatUpdateContext
from .draft_streamer import DraftSink, DraftStreamer, NullDraftSink


def _receipt_summary(message: SubagentMessage) -> str:
    """Telegram receipt summary for one drained inbox message.

    Parent-originated notes (role-confusion fallback) get a "Parent note"
    summary. For subagents, interim progress ("running") needs no suffix:
    the summary alone says the sender is still alive.
    """
    if message.id == PARENT_ID:
        return "Parent note"
    # Non-parent mail always carries a description: subagent_start
    # rejects empty ones, so every record-backed message has one.
    summary = f"Subagent **{message.id}** *{message.description}*"
    if message.state in RUN_END_STATES:
        summary += f" \u2014 {message.state}"
    return summary


@runtime_checkable
class RunPresenter(Protocol):
    """What ``run_llm`` needs to show a run to the user.

    The streaming methods (``start``/``new_round``/``update``/``flush``) are
    the same ``DraftSink`` contract the stream consumer already uses, so a
    presenter can be passed straight to ``consume_stream``.
    """

    async def start(self) -> None: ...
    def new_round(self) -> None: ...
    async def update(self, delta: str) -> None: ...
    async def flush(self, force: bool = False) -> None: ...

    async def thinking(self, reasoning: str | None) -> list[int]: ...
    async def tool_call(self, name: str, args: str) -> list[int]: ...
    async def inbox_message(self, message: SubagentMessage) -> list[int]: ...



class NullPresenter:
    """A silent presenter: no drafts, no announcements, no receipts.

    Subagents run against an ``AgentContext`` that has no chat at all, so
    they get this; ``run_llm`` drives it identically to a real sink.
    """

    async def start(self) -> None:
        pass

    def new_round(self) -> None:
        pass

    async def update(self, delta: str) -> None:
        pass

    async def flush(self, force: bool = False) -> None:
        pass

    async def thinking(self, reasoning: str | None) -> list[int]:
        return []

    async def tool_call(self, name: str, args: str) -> list[int]:
        return []

    async def inbox_message(self, message: SubagentMessage) -> list[int]:
        return []


class TelegramPresenter:
    """Present a run to a Telegram chat: drafts, announcements, thinking.

    ``thinking`` gates kept-thinking posts: only the main loop's thinking is
    user-facing, so a nested run (compaction's summary, the impersonation
    clone) passes ``thinking=False`` rather than the presenter inferring it
    from context identity.
    """

    def __init__(self, ctx: ChatUpdateContext, *, thinking: bool = True):
        self._ctx = ctx
        self._thinking = thinking
        # DraftStreamer self-disables when drafts aren't available (no _post
        # on the bot, non-private chat, or STREAM_DRAFTS off), so it is always
        # safe to construct and every call is a no-op when disabled.
        self._streamer: DraftSink = DraftStreamer(ctx)
        self._show_tool_output = ctx.settings.show_tool_output

    async def start(self) -> None:
        await self._streamer.start()

    def new_round(self) -> None:
        self._streamer.new_round()

    async def update(self, delta: str) -> None:
        await self._streamer.update(delta)

    async def flush(self, force: bool = False) -> None:
        await self._streamer.flush(force=force)

    async def thinking(self, reasoning: str | None) -> list[int]:
        if not reasoning or not self._thinking:
            return []
        return await self._ctx.messaging.send_collapsible("Thinking",
                                                           reasoning)

    async def tool_call(self, name: str, args: str) -> list[int]:
        if not self._show_tool_output:
            return []
        return await self._ctx.messaging.send_json(f"Tool call: `{name}`",
                                                   args)

    async def inbox_message(self, message: SubagentMessage) -> list[int]:
        if not self._show_tool_output:
            return []
        summary = _receipt_summary(message)
        body = message.result or f"({message.state})"
        return await self._ctx.messaging.send_collapsible(summary, body)