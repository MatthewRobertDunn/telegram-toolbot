"""SQLite-backed conversation store: the ``conversations`` table.

The main conversation and every subagent conversation live in this one
table, keyed by ``(user_id, thread_id, subagent_id)``. A NULL
``subagent_id`` marks the main conversation for a thread; subagent rows
carry a status (``running``, ``idle`` or ``failed``) and an optional
description and model. A NULL ``thread_id`` means unthreaded.

The settings table used to hold the main conversation payload too. The
one-time migration that moved it here lives in
``migrate_settings_conversations``; settings themselves never moved -
they are still keyed by ``SETTINGS_KEY`` in the settings table.
"""

from __future__ import annotations

import copy
import json
import logging

from .sqlite_store import AsyncSQLiteStore
from conversation import IMAGE_PLACEHOLDER, MAX_IMAGES, Conversation

logger = logging.getLogger(__name__)


# The settings-table key that used to hold the main conversation payload;
# ``migrate_settings_conversations`` copies those rows into this table.
CONVERSATION_KEY = 'conversation'


CONVERSATION_SCHEMA = '''
    CREATE TABLE IF NOT EXISTS conversations (
        user_id INTEGER NOT NULL,
        thread_id INTEGER DEFAULT NULL,
        subagent_id TEXT DEFAULT NULL,
        status TEXT DEFAULT NULL,
        description TEXT DEFAULT NULL,
        model TEXT DEFAULT NULL,
        payload TEXT NOT NULL,
        last_updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id, thread_id, subagent_id)
    )
'''


class ConversationStore(AsyncSQLiteStore):
    """The conversations table: one row per (user, thread, subagent)."""

    def __init__(self, db_path: str | None = None):
        super().__init__(db_path, 'conversations', CONVERSATION_SCHEMA)

    async def save(self, user_id: int, thread_id: int | None,
                   subagent_id: str | None, payload: str, *,
                   status: str | None = None,
                   description: str | None = None,
                   model: str | None = None) -> None:
        """Upsert a conversation row, refreshing ``last_updated``.

        UPDATE-then-INSERT (not INSERT OR REPLACE): the key carries a
        NULL ``subagent_id`` for the main row, and SQLite never treats
        two NULLs as conflicting, so REPLACE would duplicate the
        unthreaded main row instead of replacing it.
        """
        db = await self._ready()
        cursor = await db.execute(
            'UPDATE conversations SET payload = ?, status = ?, '
            'description = ?, model = ?, '
            'last_updated = CURRENT_TIMESTAMP '
            'WHERE user_id = ? AND thread_id IS ? AND subagent_id IS ?',
            (payload, status, description, model,
             user_id, thread_id, subagent_id))
        if cursor.rowcount == 0:
            await db.execute(
                'INSERT INTO conversations '
                '(user_id, thread_id, subagent_id, status, description, '
                'model, payload) VALUES (?, ?, ?, ?, ?, ?, ?)',
                (user_id, thread_id, subagent_id, status, description,
                 model, payload))
        await db.commit()

    async def load(self, user_id: int, thread_id: int | None,
                   subagent_id: str | None) -> str | None:
        """The raw payload for a row, or None when absent."""
        db = await self._ready()
        cursor = await db.execute(
            'SELECT payload FROM conversations '
            'WHERE user_id = ? AND thread_id IS ? AND subagent_id IS ?',
            (user_id, thread_id, subagent_id))
        row = await cursor.fetchone()
        return row[0] if row else None

    async def load_subagent_rows(self, user_id: int, thread_id: int | None,
                                 limit: int) -> list[dict]:
        """Subagent rows for a thread, newest-first, capped at ``limit``."""
        db = await self._ready()
        cursor = await db.execute(
            'SELECT user_id, thread_id, subagent_id, status, description, '
            'model, payload, last_updated FROM conversations '
            'WHERE user_id = ? AND thread_id IS ? '
            'AND subagent_id IS NOT NULL '
            'ORDER BY last_updated DESC LIMIT ?',
            (user_id, thread_id, limit))
        columns = ('user_id', 'thread_id', 'subagent_id', 'status',
                   'description', 'model', 'payload', 'last_updated')
        return [dict(zip(columns, row)) for row in await cursor.fetchall()]

    async def update_status(self, user_id: int, thread_id: int | None,
                            subagent_id: str | None, status: str) -> None:
        db = await self._ready()
        await db.execute(
            'UPDATE conversations SET status = ?, '
            'last_updated = CURRENT_TIMESTAMP '
            'WHERE user_id = ? AND thread_id IS ? AND subagent_id IS ?',
            (status, user_id, thread_id, subagent_id))
        await db.commit()

    async def delete_thread_subagents(self, user_id: int,
                                      thread_id: int | None) -> int:
        """Delete every subagent row of one thread (main row untouched).

        Used by /start: the user asked for a fresh conversation, so the
        persisted subagent records must not be restored by the next
        thread init. Returns the number of rows deleted.
        """
        db = await self._ready()
        cursor = await db.execute(
            'DELETE FROM conversations '
            'WHERE user_id = ? AND thread_id IS ? '
            'AND subagent_id IS NOT NULL',
            (user_id, thread_id))
        await db.commit()
        return cursor.rowcount

    async def purge_stale_subagents(self, max_age_days: int) -> int:
        """Delete subagent rows untouched for the cutoff, whatever their
        status. A live subagent saves on every change, so a row this old
        is dead. Returns the number of rows deleted.
        """
        db = await self._ready()
        cursor = await db.execute(
            'DELETE FROM conversations '
            'WHERE subagent_id IS NOT NULL '
            "AND last_updated < datetime('now', ?)",
            (f'-{max_age_days} days',))
        await db.commit()
        return cursor.rowcount


def create_conversation_store(db_path: str | None = None) -> ConversationStore:
    """A conversation store over the shared database.

    The database path is resolved when the store connects, not at import
    time, so patching ``config.sql_db_path`` redirects stores created
    here. When no path is given the store shares the settings store's
    database (which is itself resolved at connect time), so test code
    that patches ``settings_store.create_settings_store`` redirects
    conversation persistence too.
    """
    if db_path is None:
        from . import settings_store
        db_path = settings_store.create_settings_store().db_path
    return ConversationStore(db_path)


def _prune_inline_images(messages: list) -> list:
    """Messages with all but the newest ``MAX_IMAGES`` inline image
    parts replaced by placeholder text.

    Applied before a conversation is stored and again on load: the row
    is rewritten whole on every queued turn, so inline images would
    otherwise be re-serialized forever, and a payload written with more
    images than the cap (an older version, or an oversized stored blob)
    must not resurrect them. Returns a deep copy; the caller's
    conversation is untouched.
    """
    pruned = copy.deepcopy(list(messages))
    image_parts = [
        part
        for message in pruned
        if isinstance(message, dict)
        and isinstance(message.get('content'), list)
        for part in message['content']
        if isinstance(part, dict) and part.get('type') == 'image_url'
    ]
    for part in image_parts[:-MAX_IMAGES]:
        part.clear()
        part['type'] = 'text'
        part['text'] = IMAGE_PLACEHOLDER
    return pruned


def _serialize(conversation: Conversation) -> str:
    return json.dumps({'id': conversation.id,
                       'messages': _prune_inline_images(
                           list(conversation.messages))})


def _deserialize(raw: str) -> Conversation | None:
    try:
        data = json.loads(raw)
    except (ValueError, AttributeError, TypeError) as e:
        logger.warning('Could not parse conversation payload: %s', e)
        return None
    try:
        return Conversation(
            messages=_prune_inline_images(data.get('messages') or []),
            id=data.get('id'))
    except (ValueError, AttributeError, TypeError) as e:
        logger.warning('Could not rebuild conversation: %s', e)
        return None


async def save_conversation(user_id: int, thread_id: int | None,
                            subagent_id: str | None,
                            conversation: Conversation, *,
                            status: str | None = None,
                            description: str | None = None,
                            model: str | None = None) -> None:
    """Persist a conversation row (upsert), pruning inline images."""
    async with create_conversation_store() as store:
        await store.save(user_id, thread_id, subagent_id,
                         _serialize(conversation),
                         status=status, description=description,
                         model=model)


async def load_conversation(user_id: int, thread_id: int | None,
                            subagent_id: str | None) -> Conversation | None:
    """Load a conversation row, pruning on the way out; None when
    absent or corrupt."""
    async with create_conversation_store() as store:
        raw = await store.load(user_id, thread_id, subagent_id)
    if raw is None:
        return None
    return _deserialize(raw)


async def load_subagent_rows(user_id: int, thread_id: int | None,
                             limit: int) -> list[dict]:
    """Subagent conversation rows for a thread, newest-first."""
    async with create_conversation_store() as store:
        return await store.load_subagent_rows(user_id, thread_id, limit)


async def delete_thread_subagents(user_id: int,
                                  thread_id: int | None) -> int:
    """Delete this thread's subagent rows (the main row is kept)."""
    async with create_conversation_store() as store:
        return await store.delete_thread_subagents(user_id, thread_id)


async def update_subagent_status(user_id: int, thread_id: int | None,
                                 subagent_id: str | None,
                                 status: str) -> None:
    async with create_conversation_store() as store:
        await store.update_status(user_id, thread_id, subagent_id, status)


async def purge_stale_subagents(max_age_days: int = 7) -> int:
    """Purge subagent conversations untouched for the cutoff, whatever
    their status. A live subagent saves on every change, so a row this
    old is dead. Returns the number of rows deleted.
    """
    async with create_conversation_store() as store:
        deleted = await store.purge_stale_subagents(max_age_days)
    if deleted:
        logger.info('Startup cleanup: purged %d stale subagent '
                    'conversation(s) older than %d day(s)',
                    deleted, max_age_days)
    return deleted


async def migrate_settings_conversations() -> int:
    """One-time: copy legacy settings 'conversation' rows into the
    conversations table where no row exists yet.

    Returns the number of rows inserted. Idempotent: rows already
    present are skipped.
    """
    async with create_conversation_store() as store:
        db = await store._ready()
        cursor = await db.execute(
            'INSERT INTO conversations '
            '(user_id, thread_id, subagent_id, status, description, '
            'model, payload) '
            'SELECT user_id, thread_id, NULL, NULL, NULL, NULL, value '
            'FROM settings '
            'WHERE key = ? '
            'AND NOT EXISTS ('
            '  SELECT 1 FROM conversations '
            '  WHERE conversations.user_id = settings.user_id '
            '  AND conversations.thread_id IS settings.thread_id '
            '  AND conversations.subagent_id IS NULL)',
            (CONVERSATION_KEY,))
        await db.commit()
        return cursor.rowcount