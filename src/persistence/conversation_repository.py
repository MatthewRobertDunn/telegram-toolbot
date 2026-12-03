"""The repository for one durable conversation row.

A ConversationRepository is the only place that creates or loads a
conversation which owns a persistent row: new_conversation() / load()
return a Conversation whose checkpoint() persists it. It depends on the
domain Conversation and the row-level conversation_store, and on nothing
else - in particular no AgentContext/ChatUpdateContext, so the persistence
tier never references the context tier.

Scratch histories (impersonation clones, compaction summary requests) are
built with the bare Conversation constructor and stay unbound, so their
checkpoint() calls are no-ops.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from conversation import Conversation, ConversationMessage

from . import conversation_store


@dataclass(frozen=True)
class ConversationRepository:
    """Constructs/loads the conversation for one row identity and persists
    it on every checkpoint.

    frozen=True makes equality structural, which matters for the listener
    dedupe on Conversation: two repositories with the same fields produce
    equal bound methods, so a conversation is never saved twice per
    checkpoint because two construction sites used equivalent repositories.
    All sites building a repository for one identity must therefore pass
    the same field values (notably model).
    """

    user_id: int
    thread_id: int | None
    subagent_id: str | None = None
    status: str | None = None
    description: str | None = None
    model: str | None = None

    def new_conversation(
            self,
            messages: Iterable[dict | ConversationMessage] | None = None,
    ) -> Conversation:
        """A fresh conversation, already checkpointing to this row."""
        conversation = Conversation(messages)
        conversation.add_checkpoint_listener(self._save)
        return conversation

    async def load(self) -> Conversation | None:
        """Load this row and make it checkpoint itself; None when the row
        is absent or corrupt."""
        conversation = await conversation_store.load_conversation(
            self.user_id, self.thread_id, self.subagent_id)
        if conversation is None:
            return None
        conversation.add_checkpoint_listener(self._save)
        return conversation

    async def _save(self, conversation: Conversation) -> None:
        await conversation_store.save_conversation(
            self.user_id, self.thread_id, conversation, self.subagent_id,
            status=self.status, description=self.description,
            model=self.model)
