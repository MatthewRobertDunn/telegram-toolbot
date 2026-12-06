from dataclasses import dataclass

from .draft_streamer import DraftSink


@dataclass
class FunctionCall:
    name: str
    arguments: str


@dataclass
class ToolCall:
    id: str
    function: FunctionCall


@dataclass
class ConsumeStreamResult:
    """A model reply assembled from one streamed completion.

    All fields are always present; None when empty. `prompt_tokens`
    carries the provider-reported input size from the stream's usage
    chunk (None when the provider sent no usage).
    """
    content: str | None
    tool_calls: list[ToolCall] | None
    reasoning_content: str | None
    prompt_tokens: int | None = None


async def consume_stream(stream, streamer: DraftSink) -> ConsumeStreamResult:
    """Read a chat completion stream, forwarding content to live drafts."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    # Accumulated tool calls keyed by their id. The id is the identity
    # of a call (opens a new call whenever a new id appears); `index` is
    # only a stream-slot hint telling id-less argument fragments which
    # call they extend.
    calls: dict[str, dict] = {}
    order: list[str] = []
    # Which open call each streamed index currently points at.
    active: dict[int, dict] = {}
    # The most recently opened call, for fragments with neither id nor
    # index (linear streams).
    current: dict | None = None
    anon = 0
    # The provider-reported input size, from the stream's usage chunk.
    # OpenAI-style streams put it on a trailing chunk with empty choices,
    # so it must be read before the choices check skips that chunk.
    prompt_tokens: int | None = None

    async for chunk in stream:
        usage = getattr(chunk, 'usage', None)
        if usage is not None:
            reported = getattr(usage, 'prompt_tokens', None)
            if reported is not None:
                prompt_tokens = int(reported)
        choices = getattr(chunk, 'choices', None)
        if not choices:
            continue
        delta = choices[0].delta
        if delta is None:
            continue
        text = getattr(delta, 'content', None)
        if text:
            content_parts.append(text)
            await streamer.update(text)
        reasoning = getattr(delta, 'reasoning_content', None)
        if reasoning:
            reasoning_parts.append(reasoning)
            # Reasoning goes into the draft too, so every model looks the
            # same while generating; only the final message hides it.
            await streamer.update(reasoning)
        for part in getattr(delta, 'tool_calls', None) or []:
            idx = getattr(part, 'index', None)
            pid = getattr(part, 'id', None)
            if pid:
                # A (new) id opens or continues that call. This also
                # absorbs backends that stream a follow-up call reusing
                # the same index (observed: step-5-preview on NVIDIA
                # NIM): identity follows the id, never the index.
                entry = calls.get(pid)
                if entry is None:
                    entry = calls[pid] = {
                        'id': pid, 'name': '', 'arguments': ''}
                    order.append(pid)
            else:
                # Id-less fragment: extend the call this slot is
                # currently streaming (keyed by index), or the last
                # opened call if the stream has no indexes.
                entry = active.get(idx) if isinstance(idx, int) else None
                if entry is None:
                    entry = current
                if entry is None:
                    anon += 1
                    entry = {'id': '', 'name': '', 'arguments': ''}
                    calls[f'anon#{anon}'] = entry
                    order.append(f'anon#{anon}')
            if isinstance(idx, int):
                active[idx] = entry
            current = entry
            fn = getattr(part, 'function', None)
            if fn is not None:
                if getattr(fn, 'name', None):
                    entry['name'] += fn.name
                entry['arguments'] += getattr(fn, 'arguments', None) or ''

    await streamer.flush(force=True)

    tool_calls = []
    for key in order:
        entry = calls[key]
        if entry['id'] or entry['name']:
            tool_calls.append(ToolCall(
                id=entry['id'],
                function=FunctionCall(name=entry['name'],
                                      arguments=entry['arguments'])))
    return ConsumeStreamResult(
        content=''.join(content_parts).strip() or None,
        tool_calls=tool_calls or None,
        reasoning_content=''.join(reasoning_parts) or None,
        prompt_tokens=prompt_tokens,
    )
