# Plan: Detach `run_llm` from its caller's conversation and presentation

> Status: **implemented on branch `refactor/run-llm-detach`** — see the
> branch for the actual diff. This record is the design that was carried out.

## Goal

`run_llm` is the agent loop, but it currently leaks two caller concerns:

1. **Which conversation to run on.** It takes either `ctx.conversation` or an
   explicit `conversation=` argument — two sources of truth for the same
   thing, and the `conversation=` path is already redundant in the one place
   that uses it (subagents clone the context *and* pass the conversation).
2. **How to present the run to the user.** It posts Telegram drafts, tool-call
   announcements, thinking blocks and inbox receipts itself, deciding *who it
   is running for* from `isinstance(ctx, ChatUpdateContext)` plus a
   `conversation is ctx.conversation` identity check.

This plan removes both leaks. After it, `run_llm` is a pure loop over a
context it owns and a presenter it is handed; the caller decides what
conversation and what presentation to give it.

## Part 1 — Context cloning (this branch)

### The seam

Add `ChatUpdateContext.detached_context(conversation, *, thinking=None)`.
The clone carries the conversation, so `run_llm` reads `ctx.conversation`
only and the `conversation=` keyword disappears.

Deliberate sharing semantics — subagents use the *isolation* model
(`new_subagent_context` gives a fresh `UserData` and deep-copied settings);
detached interactive runs use the *sharing* model:

| Thing | Shared or fresh | Why |
|---|---|---|
| `user_data` | **shared** | sandbox read marks, settings template |
| `user_id`, `message_thread_id` | **shared** | tool identity (sandbox, memory, journal) |
| effective settings | **copied** into new `ThreadData` | threaded chats own their own settings; `AgentContext.settings` resolves `thread_data.settings` first, so a clone that left it `None` would silently read the user template instead of the thread's |
| `thread_data` | **fresh** | no generation queue, epoch, or subagent records to deadlock or corrupt |
| `messaging` / `bot` / `chat` | **carried** | compaction and impersonation stream to the user |
| `conversation` | **the given one** | fresh session id, detached history |

### Call sites

| Caller | Before | After |
|---|---|---|
| `generate_response` (main loop) | `run_llm(ctx, ...)` | unchanged — the main loop never clones |
| `compaction._run_compaction` | `run_llm(ctx, conversation=Conversation([system, user]))` | `run_llm(ctx.detached_context(Conversation([system, user])), ...)`; only the returned summary is used |
| `impersonate_turn` | `run_llm(ctx, conversation=clone)` | `clone_ctx = ctx.detached_context(ctx.conversation.clone_for_impersonation(...)); run_llm(clone_ctx, ...)` |
| `subagent._run_subagent` | `run_llm(parent.new_subagent_context(conversation), conversation=conversation, ...)` | drop the redundant `conversation=` |

### Invariants preserved

- `x-opencode-session` still comes from the conversation actually in play —
  now trivially `ctx.conversation.id`, since there is no override.
- `on_change` persists the conversation `run_llm` operated on. For subagents
  the clone holds the same `Conversation` object as the record, so persistence
  and `record.conversation = None` still line up.
- Detached runs cannot mutate the caller's history. This is the point, and it
  is why compaction applies its checkpoint via `ctx.conversation.set_messages`
  itself rather than expecting the nested call to write back.
- The presenter (Part 2) is built from the clone, so nested runs still stream
  to the user while the main loop's thinking stays gated by the caller.

### Test impact

`TestRunLlmSessionHeader` passes `conversation=Conversation([...])` and
asserts the header id equals `conversation.id`. It becomes: build a clone
context holding that conversation, assert `clone_ctx.conversation.id`.
`mock_ctx` gains a `detached_context` helper (or the test builds the clone
inline). Every other test that patches `run_llm` uses `**kwargs`, so dropping
the keyword is safe.

## Part 2 — Presenter (follow-up, not this branch)

`run_llm` emits semantic events through a `RunPresenter` protocol
(`start`, `new_round`, `delta`, `thinking`, `tool_call`, `inbox_message`),
each returning the Telegram message ids the caller should attach. `NullPresenter`
replaces `stream_drafts=False, announce_tools=False`; `TelegramPresenter`
owns `DraftStreamer`, `_receipt_summary`, `_announce_tool_call` and
`_maybe_post_thinking`. Durability (`on_change`) stays a separate injected
hook because its failure policy is the opposite of presentation's: a failed
save must abort and leave the inbox row unacked, while a failed post degrades
silently. `_Capabilities` and the `conversation is ctx.conversation` identity
check disappear; the caller expresses "this is the main loop" by handing over
a `TelegramPresenter(thinking=True)`.

## Sequencing

Part 1 lands first because it is smaller, removes the redundant argument, and
makes Part 2's presenter construction natural (the presenter is built from
the clone). Part 2 is a mechanical extraction with no behavior change.