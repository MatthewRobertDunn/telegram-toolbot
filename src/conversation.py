"""The assistant/LLM conversation history object.

The class owns the message-list behaviors: append helpers, system-prompt
head management, tool-call pairing, the trims commands need, and the
endpoint contract check. Concerns that are not the list itself live in
sibling modules: message-dict accessors (messages), token accounting
(tokens), transcript rendering (transcript). This module re-exports the
names from those modules because callers import them from here.
"""

import base64
import copy
import enum
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field

from messages import (CUSTOM, ConversationMessageType, add_telegram_ids,
                      custom_of, is_thinking, message_type_of,
                      set_message_type, telegram_ids_of, tool_call_ids)
from tokens import (TOKENS_PER_CHAR, IMAGE_TOKEN_ESTIMATE, token_count,
                    estimate_conversation_tokens, estimate_message_tokens)
from transcript import IMAGE_PLACEHOLDER

MAX_IMAGES = 8

# Re-export: callers import these names from conversation.
is_thinking_message = is_thinking


class RegenerationAction(enum.Enum):
    """What /regenerate should do after trimming the history."""
    NOTHING = 'nothing'
    ANSWER = 'answer'
    IMPERSONATE = 'impersonate'


class ConversationMessage(dict):
    """A conversation message: the OpenAI-style dict the endpoint sees,
    plus a helper for the local-only Telegram linkage. Plain dicts stay
    valid wherever a message is only read; `ConversationMessage` is what
    the add_ helpers hand back so callers can attach ids as replies are
    sent."""

    def add_telegram_message_id(self,
                                message_ids: int | list[int] | None) -> None:
        add_telegram_ids(self, message_ids)

    @property
    def telegram_message_ids(self) -> list:
        return telegram_ids_of(self)

    @property
    def message_type(self) -> ConversationMessageType | None:
        return message_type_of(self)

    @message_type.setter
    def message_type(self, value: ConversationMessageType | None) -> None:
        set_message_type(self, value)


@dataclass(eq=False, init=False)
class Conversation:
    """A model conversation: the message list plus a stable identity.

    Session tracking is implicit: creating a Conversation is what starts a
    new session (fresh uuid), and mutating `messages` - appending turns,
    rewriting the system head, compacting in place - keeps the same id.
    Compares equal to a plain list of the same messages so the old
    list-based call sites and tests keep working against `.messages` and
    against the object itself.

    The constructor takes raw OpenAI-style dicts freely: they are wrapped
    into ConversationMessage on the way in, so every stored message has
    the type/metadata affordances.
    """

    messages: list[ConversationMessage] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __init__(self,
                 messages: Iterable[dict | ConversationMessage] | None = None,
                 id: str | None = None,
                 max_images: int = MAX_IMAGES,
                 usage_tokens: int | None = None,
                 usage_messages: int = 0) -> None:
        if max_images < 1:
            # A cap of 0 cannot work: _prune_images runs before the
            # append, so the image being added would always survive and
            # the cap would silently end at 1.
            raise ValueError('max_images must be at least 1')
        self.messages = [message if isinstance(message, ConversationMessage)
                         else ConversationMessage(message)
                         for message in (messages or [])]
        self.id = id or uuid.uuid4().hex
        self.max_images = max_images
        self.usage_tokens = usage_tokens
        self.usage_messages = usage_messages

    def set_messages(self,
                     messages: Iterable[dict | ConversationMessage]) -> None:
        """In-place rebuild keeping the id: plain dicts are wrapped like
        the constructor does."""
        self.messages = [message if isinstance(message, ConversationMessage)
                         else ConversationMessage(message)
                         for message in messages]
        self._invalidate_usage()

    def add(self, role: str, content, **fields) -> ConversationMessage:
        """Append a message and return it; extra kwargs become message keys."""
        message = ConversationMessage({'role': role, 'content': content, **fields})
        self.messages.append(message)
        return message

    def add_user(self, content,
                 telegram_message_ids: int | list[int] | None = None,
                 message_type: ConversationMessageType | None = None
                 ) -> ConversationMessage:
        message = self.add('user', content)
        message.add_telegram_message_id(telegram_message_ids)
        message.message_type = message_type
        return message

    def add_inbox_message(self, message_id: int,
                          content: str) -> ConversationMessage:
        """Append an agent-inbox message as a user turn.

        Tagged AGENT_MESSAGE (model-visible user turn, skipped by /undo)
        and carrying the inbox queue id in local metadata, so a redelivered
        message can be recognised via contains_inbox_message()."""
        message = self.add_user(
            content, message_type=ConversationMessageType.AGENT_MESSAGE)
        message.setdefault(CUSTOM, {})['inbox_message_id'] = message_id
        return message

    def contains_inbox_message(self, message_id: int) -> bool:
        """Whether an inbox message with this queue id is already stored."""
        return any(custom_of(message).get('inbox_message_id') == message_id
                   for message in self.messages)

    def add_assistant(self, content,
                      telegram_message_ids: int | list[int] | None = None
                      ) -> ConversationMessage:
        message = self.add('assistant', content)
        message.add_telegram_message_id(telegram_message_ids)
        return message

    def add_thinking(self,
                     telegram_message_ids: int | list[int] | None = None
                     ) -> None:
        """Append a kept thinking block: an assistant message tagged
        THINKING, carrying the Telegram collapsible ids. Content is always
        empty - reasoning is display-only on Telegram, never stored - and
        never sent to the endpoint (see to_openai()). No uuid is needed -
        like tool calls, identity comes from position, not an id.

        The ids are attached inside this call (unlike add_assistant, which
        returns the message for the caller to attach ids to), so there is
        nothing to hand back. A thinking block carries nothing but its
        Telegram ids - the reasoning text itself is never stored - so there
        is nothing to record without them: this no-ops on empty/None ids
        rather than leaving an empty shell behind.
        """
        if not telegram_message_ids:
            return
        message = self.add('assistant', '')
        message.add_telegram_message_id(telegram_message_ids)
        message.message_type = ConversationMessageType.THINKING

    def add_tool(self, content, tool_call_id: str) -> dict:
        """A tool result message answering the tool call with that id."""
        return self.add('tool', content, tool_call_id=tool_call_id)

    def add_image(self, data: bytes, mime: str, caption: str = '') -> dict:
        """Append a user message carrying an inline base64 image.

        Keeps only the `max_images` most recent images: each addition
        first replaces the oldest ones with an '[image omitted]'
        placeholder merged into the message's text, so any text around
        the image - its caption, or a user's own words - survives.
        """
        self._prune_images(self.max_images - 1)
        b64 = base64.b64encode(data).decode()
        content = []
        if caption:
            content.append({'type': 'text', 'text': caption})
        content.append({'type': 'image_url',
                        'image_url': {'url': f'data:{mime};base64,{b64}'}})
        return self.add_user(content)

    def _prune_images(self, keep: int) -> None:
        """Replace the oldest image parts with placeholder text until
        only `keep` images remain.

        The placeholder merges into the message's preceding text part,
        so a pruned message stays a single text utterance.
        """
        image_parts = [
            (message, index)
            for message in self.messages
            if isinstance(message.get('content'), list)
            for index, part in enumerate(message['content'])
            if isinstance(part, dict) and part.get('type') == 'image_url'
        ]
        for message, index in reversed(
                image_parts[:max(len(image_parts) - keep, 0)]):
            previous = message['content'][index - 1] if index else None
            if isinstance(previous, dict) and previous.get('type') == 'text':
                text = previous.get('text') or ''
                previous['text'] = f'{text}\n{IMAGE_PLACEHOLDER}'
                del message['content'][index]
            else:
                message['content'][index] = {'type': 'text',
                                             'text': IMAGE_PLACEHOLDER}
        if image_parts[:max(len(image_parts) - keep, 0)]:
            self._invalidate_usage()

    def remove_tool_calls(self, message: dict) -> list:
        """Remove every message referencing the tool calls `message`
        references - its own tool_calls, or the results answering its
        tool_call_id - and return the removed messages, so the caller
        can clean up anything attached to them (e.g. Telegram messages)
        and preview what went.

        Removal cascades: an assistant message removed for one id drags
        the results of its other parallel calls along, since a call left
        without its results (or vice versa) can't be replayed."""
        ids = tool_call_ids(message)
        removed = []
        while True:
            batch = [message for message in self.messages
                     if tool_call_ids(message) & ids
                     and not any(message is old for old in removed)]
            if not batch:
                break
            removed.extend(batch)
            for message in batch:
                ids |= tool_call_ids(message)
        if removed:
            self.messages[:] = [message for message in self.messages
                                if not any(message is old for old in removed)]
            self._invalidate_usage()
        return removed

    def to_openai(self) -> list:
        """The message list as the endpoint should see it: `custom` local
        metadata (e.g. Telegram ids) removed, thinking blocks skipped
        (display-only, never model input), everything else passed through."""
        return [{key: value for key, value in message.items()
                 if key != CUSTOM}
                for message in self.messages
                if not is_thinking(message)]

    def validate_openai_contract(self) -> list[str]:
        """Contract problems that would make to_openai() output
        un-replayable at the endpoint: more than one system message, a
        system message that is not the head, a tool call left without
        its results, or a tool result answering no open call.

        Checking is explicit, never automatic: tests and callers (e.g.
        after a trim or a compaction) invoke this when they want the
        guarantee - it does not run on the request path. Returns the
        problems; an empty list means the history is well-formed."""
        problems: list[str] = []
        system_positions = [position
                            for position, message in enumerate(self.messages)
                            if message.get('role') == 'system']
        if len(system_positions) > 1:
            problems.append('more than one system message')
        elif system_positions and system_positions != [0]:
            problems.append('system message that is not the head')
        open_ids: set = set()
        for position, message in enumerate(self.messages):
            role = message.get('role')
            if role == 'assistant':
                open_ids |= tool_call_ids(message)
            elif role == 'tool':
                call_id = message.get('tool_call_id')
                if call_id in open_ids:
                    open_ids.discard(call_id)
                else:
                    problems.append(
                        f'message {position}: tool result answers no open '
                        f'call ({call_id!r})')
        if open_ids:
            problems.append(f'unanswered tool calls: {sorted(open_ids)}')
        return problems

    def set_system_head(self, prompt: str) -> ConversationMessage:
        """Put this system prompt at position 0, creating the head if needed.

        Call in place every turn, so the conversation keeps its identity
        while its system prompt stays in sync with the current settings.
        """
        if not self.messages or self.messages[0].get('role') != 'system':
            self.messages.insert(
                0, ConversationMessage({'role': 'system', 'content': prompt}))
        else:
            self.messages[0] = ConversationMessage(
                {'role': 'system', 'content': prompt})
        return self.messages[0]

    @property
    def head_is_system(self) -> bool:
        return bool(self.messages) and \
            self.messages[0].get('role') == 'system'

    def record_usage(self, prompt_tokens: int | None,
                     message_count: int) -> None:
        """Anchor the token estimate on the provider's reported prompt
        size for the request that covered the first `message_count`
        messages (the count at request time, before this reply was
        appended).

        `prompt_tokens` None anchors on the local estimate of those
        messages instead, so the same field always carries the best
        available measurement and token_estimate keeps one code path.
        The provider count typically includes the request's tool
        definitions; that over-count survives deliberately (compaction
        thresholds err high). Callers must pass the count that was
        actually sent - appending the reply before recording would
        hide it from every later delta.
        """
        message_count = max(0, min(int(message_count), len(self.messages)))
        if prompt_tokens is None:
            self.usage_tokens = estimate_conversation_tokens(
                self.messages[:message_count])
        else:
            self.usage_tokens = int(prompt_tokens)
        self.usage_messages = message_count

    def _invalidate_usage(self) -> None:
        """Drop the usage anchor: the measured prefix no longer matches
        the history (messages were rewritten, removed, or replaced)."""
        self.usage_tokens = None
        self.usage_messages = 0

    @property
    def token_estimate(self) -> int:
        """Whole-conversation token count, images included, thinking
        blocks excluded to match to_openai().

        Anchored on provider-reported usage when available: the measured
        prompt size plus the local estimate of only the messages appended
        since (the anchor is dropped by every history rewrite, so a stale
        measurement can never understate). Without an anchor this is the
        plain estimate."""
        if (self.usage_tokens is not None
                and self.usage_messages <= len(self.messages)):
            return self.usage_tokens + estimate_conversation_tokens(
                self.messages[self.usage_messages:])
        return estimate_conversation_tokens(self.messages)

    def pop_trailing_tool_results(self) -> list:
        """Drop abandoned trailing tool results (an unfinished assistant
        turn left them behind) and return them newest-first, so the
        caller can clean up anything attached to them."""
        removed = []
        while self.messages and self.messages[-1].get('role') == 'tool':
            removed.append(self.messages.pop())
        if removed:
            self._invalidate_usage()
        return removed

    def pop_trailing_thinking(self) -> list:
        """Drop trailing thinking blocks with no answer (a stopped run
        left them behind) and return them newest-first, so the caller can
        delete their Telegram posts."""
        removed = []
        while self.messages and is_thinking(self.messages[-1]):
            removed.append(self.messages.pop())
        if removed:
            self._invalidate_usage()
        return removed

    def undo_last_exchange(self) -> list:
        """Remove the last exchange back to and including the last human
        user prompt, plus any tool-call cascade, and return the removed
        messages for Telegram cleanup and preview (pop order with cascade
        extras interleaved - order is not significant, delete them all).

        Agent-injected user turns are skipped when finding the human
        exchange. Thinking blocks are plain assistant turns here, so
        they are removed with the tail like anything else - no special
        case needed. Returns [] when there is nothing to undo."""
        if not self.messages or self.messages[-1].get('role') == 'system':
            return []
        last_user_index = -1
        for i, message in enumerate(self.messages):
            if message.get('role') != 'user':
                continue
            if message_type_of(message) is \
                    ConversationMessageType.AGENT_MESSAGE:
                continue
            last_user_index = i
        if last_user_index == -1:
            last = self.messages.pop()
            return [last, *self.remove_tool_calls(last)]
        removed = []
        while len(self.messages) > last_user_index:
            last = self.messages.pop()
            removed.append(last)
            for extra in self.remove_tool_calls(last):
                if not any(extra is already for already in removed):
                    removed.append(extra)
        return removed

    def prepare_regeneration(self) -> tuple[list, RegenerationAction]:
        """Trim the history to the state a fresh reply should start from.

        Drops abandoned trailing tool results and orphan thinking (a
        stopped run's thinking with no answer), then either pops the
        last assistant turn with its thinking (ANSWER), pops an
        impersonation turn to redo (IMPERSONATE), or leaves a bare user
        prompt to answer (ANSWER). Returns (removed for Telegram cleanup,
        action); removed order is not significant."""
        removed: list = []
        removed.extend(self.pop_trailing_tool_results())
        removed.extend(self.pop_trailing_thinking())
        if not self.messages or self.messages[-1].get('role') == 'system':
            return removed, RegenerationAction.NOTHING
        last = self.messages[-1]
        if last.get('role') == 'assistant':
            popped = self.messages.pop()
            removed.append(popped)
            removed.extend(self.remove_tool_calls(popped))
            removed.extend(self.pop_trailing_thinking())
            return removed, RegenerationAction.ANSWER
        if (last.get('role') == 'user'
                and message_type_of(last)
                is ConversationMessageType.IMPERSONATION):
            removed.append(self.messages.pop())
            return removed, RegenerationAction.IMPERSONATE
        return removed, RegenerationAction.ANSWER

    def clone_for_impersonation(self, prompt: str) -> "Conversation":
        """A detached copy of this conversation plus the impersonation
        prompt as its last user turn. The clone gets a fresh session id;
        thinking blocks ride along (harmless - to_openai() skips them)
        and the real history is never touched."""
        clone = Conversation(
            [copy.deepcopy(message) for message in self.messages])
        clone.add_user(prompt)
        return clone

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)

    def __getitem__(self, index):
        return self.messages[index]

    def __eq__(self, other):
        if isinstance(other, Conversation):
            return self.messages == other.messages
        if isinstance(other, list):
            return self.messages == other
        return NotImplemented

    def __repr__(self) -> str:
        return (f'Conversation(id={self.id!r}, '
                f'messages={self.messages!r})')
