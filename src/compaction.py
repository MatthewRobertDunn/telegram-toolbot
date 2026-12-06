"""Conversation context compaction.

Summarizes the older part of a conversation into a compact checkpoint and
keeps only the newest messages verbatim, so long conversations stay well
inside the model's context window. The summary is produced by a nested
run_llm call with tools disabled and streamed to the user like any reply.

The split is decided on the *rendered transcript* (transcript.py): the
newest `keep_tokens` worth of transcript is kept verbatim (15000 by
default), the rest is summarized, and no tool call is ever separated from
its results across the boundary. The transcript includes assistant
reasoning in full (see transcript.py): it is the one place reasoning can
be preserved, and deciding what of it matters is the summarizer's job.
Every size check here is transcript
tokens (token_count over message_to_text lines); the raw message estimates
(tokens.estimate_conversation_tokens) are for the before/after report -
and the auto-compact threshold check uses the raw estimate too,
deliberately: a cheap whole-history count, no transcript rendering. Images
are dropped everywhere and replaced by placeholder text.

Because the transcript is rendered from exactly the messages the anchored
estimate counted, a compaction that fires under `compact_auto_tokens`
sends the summarizer a request bounded by that threshold - the threshold
is the fit guarantee, so it must stay under the compact model's context
window.

The split and checkpoint logic is deliberately independent of command
handling so compaction can also run automatically once the context grows
past a threshold (see split_for_compaction for the size checks).
``run_compaction`` is the reporting wrapper every trigger shares - the
/compact command runs it as a queued unit of work, and the automatic
compaction (``auto_compact_if_needed``) calls it directly - while argument
parsing and queueing stay in the command handler
(handlers.conversation_handlers).
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agent_context import AgentContext, SubagentContext
from conversation import Conversation
from handlers.presenter import NullPresenter, TelegramPresenter
from handlers.run_llm import (NO_CONTENT_MESSAGE, NO_RESPONSE_MESSAGE,
                              run_llm)
from messages import is_thinking, tool_call_ids
from tokens import token_count, estimate_conversation_tokens
from transcript import message_to_text

logger = logging.getLogger(__name__)

# Tokens of recent conversation kept verbatim beside the summary.
DEFAULT_KEEP_TOKENS = 15_000
# Contexts whose transcript is smaller than this are left alone: a
# summary costs a model call, and below about twice the keep budget the
# compaction cannot even halve the context. Deliberately distinct from
# DEFAULT_KEEP_TOKENS so the size check and the keep-budget check stay
# independent.
MIN_COMPACT_TOKENS = 2 * DEFAULT_KEEP_TOKENS
# The summarized part must be at least this fraction of the transcript,
# else compaction is refused: summarizing a sliver of the context cannot
# pay for the model call it needs, and the "compaction" would report a
# token increase. This is what guards custom /compact keeps larger than
# half the context.
MIN_SUMMARY_FRACTION = 0.25


class CompactionError(Exception):
    """Base error for failed or refused compactions."""


@dataclass
class CompactionSplit:
    """A conversation divided into the part to summarize and the part to keep.

    Both parts are flattened transcripts: the summary request and the
    compacted checkpoint are pure text, with images replaced by placeholders.
    """
    older_text: str
    recent_text: str
    tokens_before: int


@dataclass
class CompactionResult:
    summary: str
    tokens_before: int
    tokens_after: int


COMPACTION_SYSTEM_PROMPT = (
    "You are a conversation summarizer. You are shown a transcript of a "
    "conversation between a user and an assistant, and produce a structured "
    "summary that lets the assistant continue the conversation as if it still "
    "had the full history. Do not answer the user and do not call tools.")

SUMMARY_TEMPLATE = """You MUST use this format for your response (you may omit sections that aren't applicable). Do not include the <template> tags in your response.
<template>
## Objective
- [one or two brief sentences describing what the user is trying to accomplish]
## Requirements
- [constraints, preferences, requirements, and scope boundaries stated by the user, or "(none)"]
## Decisions
- [decisions already made and why, or "(none)"]
## Work State
Break the objective into smaller goals and report which are completed, which are being worked on, and which are blocked.
### Completed
- [goals that have been completed; otherwise "(none)"]
### Active
- [goals currently being worked on; otherwise "(none)"]
### Blocked
- [anything blocking progress, and why; otherwise "(none)"]
## Next Move
1. [ordered list of next actions, or "(none)"]
## Relevant Resources
List files, URLs, stored values, and other resources another assistant would need to continue this work. Include at most 15, most important first. If none, write "(none)".
- `[resource]`: [brief reason it matters]
## Important Context
- [facts the next assistant cannot continue without and cannot easily find again; or "(none)"]
</template>"""

SUMMARY_RULES = """Rules:
- Keep each section concise. Use terse, single-line bullets, not prose paragraphs or nested lists.
- Prefer short references over detailed restatement. It is fine to leave out information that can be recovered from the resources listed above.
- Preserve exact file paths, symbols, commands, error strings, URLs, and identifiers.
- Carry forward only user questions or requests that remain unanswered or require further action. Do not repeat ones that newer history has answered or resolved. Preserve exact wording when carrying one forward.
- [Assistant reasoning] lines are the assistant's own thinking while working. Mine them for context the final answers omit - abandoned approaches, open questions, partial findings - and fold what still matters into Work State or Decisions. Do not narrate the thinking itself.
- Do not mention the summary process or that the conversation was compacted."""

SUMMARY_PROMPT = "\n\n".join([
    "You MUST summarize the conversation transcript above into a structured "
    "summary that will be given to another assistant to resume the work.",
    "Summarize only what the user and the assistant said and did. Leave out "
    "instructions and setup the assistant was given rather than told by the "
    "user, such as system prompt text and environment details.",
    "If the conversation transcript contains a compaction summary, build the "
    "new summary on top of it, carrying forward only what is still relevant.",
    SUMMARY_TEMPLATE,
    SUMMARY_RULES,
    "Do not continue the task or call tools.",
    "Return only the structured summary in the requested format. Do not "
    "include a preamble, explanation, or other commentary.",
])


@dataclass(frozen=True)
class _Entry:
    """One transcript line of a conversation, with its size."""
    message: dict
    text: str
    tokens: int


def choose_boundary(entries: list[_Entry], *, keep_tokens: int,
                    transcript_tokens: int) -> int | None:
    """Where the verbatim part starts: an index into `entries`, or None
    when compaction is refused.

    Rules, in order:
    - The kept suffix never exceeds the keep budget: the boundary is the
      oldest position whose suffix still fits.
    - A tool call and its results are never separated across the
      boundary: one that would split a pair moves forward past the whole
      batch.
    - The boundary is at least 1 - there is always something to
      summarize - and the summarized part is at least
      MIN_SUMMARY_FRACTION of the transcript, else None: compacting a
      trivial remainder is a model call that saves nothing.
    """
    suffix = 0
    boundary = len(entries)
    for position in range(len(entries) - 1, -1, -1):
        if suffix + entries[position].tokens > keep_tokens:
            break
        suffix += entries[position].tokens
        boundary = position
    # Push the boundary past any tool-call batch it would split: every
    # entry absorbed into the older side may answer (or be answered by)
    # the next one. A kept part also never starts on a tool result - a
    # well-formed result is caught by its id, and a malformed one without
    # an id still always belongs to an older call.
    older_ids: set = set()
    for position in range(boundary):
        older_ids |= tool_call_ids(entries[position].message)
    while boundary < len(entries) and (
            entries[boundary].message.get('role') == 'tool'
            or older_ids & tool_call_ids(entries[boundary].message)):
        older_ids |= tool_call_ids(entries[boundary].message)
        boundary += 1
    summarized = transcript_tokens - sum(
        entry.tokens for entry in entries[boundary:])
    if summarized < MIN_SUMMARY_FRACTION * transcript_tokens:
        return None
    return boundary


def split_for_compaction(
        conversation: Conversation | list,
        keep_tokens: int = DEFAULT_KEEP_TOKENS) -> CompactionSplit | None:
    """Split a conversation into the part to summarize and the part to keep.

    The newest messages worth about `keep_tokens` of transcript are kept
    verbatim; the rest is summarized. Returns None when there is nothing
    worth compacting: the transcript is small (MIN_COMPACT_TOKENS), all
    of it fits in `keep_tokens`, or the summarized part would be trivial
    (choose_boundary refuses).
    """
    split = _split(conversation, keep_tokens)
    return None if isinstance(split, str) else split


def _split(conversation: Conversation | list,
           keep_tokens: int) -> "CompactionSplit | str":
    """split_for_compaction, with the user-facing refusal message in
    place of None: a transcript below the floor is genuinely too small,
    while a custom keep budget can be refused because keeping that much
    would leave too little to summarize."""
    # Render from the wire-format view: thinking shells and local
    # metadata never reach the transcript (see transcript.py).
    if isinstance(conversation, Conversation):
        messages = conversation.to_openai()
    else:
        messages = [message for message in conversation
                    if not is_thinking(message)]
    entries = []
    for message in messages:
        text = message_to_text(message)
        if text:
            entries.append(_Entry(message, text, token_count(text)))
    if not entries:
        return 'Context too small to compact'
    transcript_tokens = sum(entry.tokens for entry in entries)
    if transcript_tokens < MIN_COMPACT_TOKENS or \
            transcript_tokens <= keep_tokens:
        return 'Context too small to compact'

    boundary = choose_boundary(entries, keep_tokens=keep_tokens,
                               transcript_tokens=transcript_tokens)
    if boundary is None:
        return (f'Nothing to compact: keeping {keep_tokens:,} tokens '
                'would summarize too little of the context')

    return CompactionSplit(
        older_text='\n\n'.join(entry.text for entry in entries[:boundary]),
        recent_text='\n\n'.join(entry.text for entry in entries[boundary:]),
        tokens_before=estimate_conversation_tokens(conversation))


async def compact_context(
        ctx: SubagentContext,
        keep_tokens: int = DEFAULT_KEEP_TOKENS,
        on_start: Callable[[], Awaitable[None]] | None = None
) -> CompactionResult:
    """Compact ctx.conversation in place and report the token savings.

    The summary is requested with tools disabled and arrives through run_llm,
    so it is streamed to the user like any other reply. The conversation is
    then replaced by a single checkpoint message holding the summary plus the
    newest `keep_tokens` of messages verbatim.

    Runs inline - whoever awaits it owns the task. The /compact handler
    enqueues it onto the per-thread work queue like any other unit of
    work, so it never overlaps a running generation and cannot be busy.

    Raises CompactionError when there is nothing to compact - the context
    is too small, or the keep budget would summarize too little - or the
    summary fails. `on_start`, when given, is awaited just before the
    summarizing call begins.
    """
    split = _split(ctx.conversation, keep_tokens)
    if isinstance(split, str):
        raise CompactionError(split)

    return await _run_compaction(ctx, split, on_start)


async def _run_compaction(
        ctx: SubagentContext,
        split: CompactionSplit,
        on_start: Callable[[], Awaitable[None]] | None) -> CompactionResult:
    """The summarizing call and the checkpoint rebuild."""
    if on_start is not None:
        await on_start()

    # The summary is a nested run on its own scratch conversation, so it
    # gets a detached context on the compaction model (ctx.compact_model
    # resolves per context kind; detached_context deep-copies, so the
    # override never leaks into the user's settings).
    scratch = Conversation([
        {'role': 'system', 'content': COMPACTION_SYSTEM_PROMPT},
        {'role': 'user',
         'content': f'Conversation transcript:\n\n{split.older_text}'
                    f'\n\n{SUMMARY_PROMPT}'},
    ])
    run_ctx = ctx.detached_context(scratch, model=ctx.compact_model)
    # The presenter follows the *clone's* kind - it is what the presenter
    # drives, and what pyright can narrow (the call above is statically a
    # SubagentContext even when ctx is an AgentContext). Interactive
    # compaction streams the summary like a reply - the same chat output
    # as a manual /compact; a subagent compaction is silent: its run
    # context has no messaging at all, so NullPresenter is both what it
    # wants and all it could drive.
    if isinstance(run_ctx, AgentContext):
        presenter = TelegramPresenter(run_ctx, thinking=False)
    else:
        presenter = NullPresenter()
    # Recursion guard: no before_completion here - passing the
    # auto-compaction hook would let a compaction trigger itself, and the
    # scratch conversation is a single summary request anyway.
    summary = await run_llm(run_ctx, presenter=presenter)
    summary = (summary or '').strip()
    if not summary or summary in (NO_RESPONSE_MESSAGE, NO_CONTENT_MESSAGE):
        raise CompactionError('Compaction failed: no summary was produced.')

    checkpoint = (
        '<conversation-checkpoint>\n'
        'The earlier conversation was compacted into this checkpoint. '
        'Treat it as the conversation so far and continue from it.\n'
        '<summary>\n'
        f'{summary}\n'
        '</summary>\n')
    if split.recent_text:
        checkpoint += (
            '<recent-context>\n'
            f'{split.recent_text}\n'
            '</recent-context>\n')
    checkpoint += '</conversation-checkpoint>'
    head = (ctx.conversation[0]
            if ctx.conversation.head_is_system
            else {'role': 'system', 'content': ''})
    # Mutate in place: the compacted conversation is the same conversation,
    # so its session id survives compaction.
    ctx.conversation.set_messages(
        [head, {'role': 'user', 'content': checkpoint}])

    return CompactionResult(
        summary=summary,
        tokens_before=split.tokens_before,
        tokens_after=estimate_conversation_tokens(ctx.conversation))


async def run_compaction(
        ctx: AgentContext,
        keep_tokens: int = DEFAULT_KEEP_TOKENS) -> CompactionResult | None:
    """Compact ctx.conversation and post the outcome to the chat.

    The reporting wrapper shared by every compaction trigger: the /compact
    command runs it as a queued unit of work, and the automatic
    token-threshold compaction calls it directly. On success the summary is
    posted as a rich message followed by the token savings, and the result
    is returned; a refusal (CompactionError) is posted as-is, the
    conversation is left alone, and None is returned. The announcing
    "Starting Compaction..." message is awaited just before the
    summarizing call begins (compact_context's on_start hook).
    """
    async def on_start() -> None:
        await ctx.messaging.send_message('Starting Compaction...')

    try:
        result = await compact_context(ctx, keep_tokens=keep_tokens,
                                       on_start=on_start)
    except CompactionError as e:
        await ctx.messaging.send_message(str(e))
        return None
    await ctx.messaging.send_message(result.summary, parse_mode='LLM')
    await ctx.messaging.send_message(
        f'Compaction complete: {result.tokens_before:,} tokens '
        f'-> {result.tokens_after:,} tokens')
    return result


async def auto_compact_if_needed(ctx: SubagentContext) -> bool:
    """The pre-request check run_llm's before_completion hook calls.

    Compacts ctx.conversation once its token count outgrows the user's
    threshold. The count is the conversation's provider-anchored estimate
    (token_estimate): real reported usage for the measured prefix plus
    local estimates for the messages appended since, so the check sees
    what the endpoint actually counted, not just what the char-rate
    guess thinks.
    """
    if ctx.conversation.token_estimate <= ctx.settings.compact_auto_tokens:
        return False
    if isinstance(ctx, AgentContext):
        return await run_compaction(ctx) is not None
    # The subagent path is silent in the chat (its run context has no
    # messaging), so these log lines are its report - same shape as the
    # interactive one's announcements.
    logger.info('Automatic compaction started for subagent %s, '
                'compacting with %s: %s tokens',
                ctx.id, ctx.compact_model,
                f'{ctx.conversation.token_estimate:,}')
    try:
        result = await compact_context(ctx)
    except CompactionError as e:
        logger.warning('Automatic compaction was refused for subagent %s: %s',
                       ctx.id, e)
        return False
    logger.info('Automatic compaction complete for subagent %s '
                '(compacting with %s): %s tokens -> %s tokens',
                ctx.id, ctx.compact_model,
                f'{result.tokens_before:,}', f'{result.tokens_after:,}')
    return True
