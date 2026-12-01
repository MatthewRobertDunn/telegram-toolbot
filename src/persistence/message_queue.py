"""Durable, SQLite-backed message queue.

A generic FIFO queue for opaque payloads addressed to a recipient: a
producer ``send``s a row, a consumer ``peek``s the oldest one, processes
it and ``acknowledge``s it. Rows live in their own ``message_queue`` table
in the shared database, so queued work survives a process restart. The
queue never parses the payload - callers own its encoding.

Both addresses are opaque strings too - the queue never parses them. A
thread-scoped recipient simply encodes its thread in ``to_addr``; that is
why there is no ``thread_id`` column.

``MessageQueue`` is an ``AsyncSQLiteStore``: the schema is created once at
startup (``chatbot.post_init``) and lazily on first use, and the database
path is resolved when the connection opens (see ``AsyncSQLiteStore.db_path``),
not at import time, so pointing the queue at a scratch database is just a
matter of patching ``config.sql_db_path``. Callers open one per operation
with ``async with create_message_queue() as queue:`` so no connection -
and therefore no aiosqlite worker thread - outlives the operation.
"""

from __future__ import annotations

import aiosqlite

from .sqlite_store import AsyncSQLiteStore

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS message_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_addr TEXT NOT NULL,
    to_addr TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_message_queue_to_addr
    ON message_queue(to_addr, id);
"""

# Column order is the order peek/drain rows come back in and therefore
# the key order of the returned dicts.
_COLUMNS = 'id, from_addr, to_addr, payload, created_date'


class MessageQueue(AsyncSQLiteStore):
    """The ``message_queue`` table: send, peek, drain, acknowledge, purge."""

    # Rows come back as dicts.
    row_factory = aiosqlite.Row

    def __init__(self, db_path: str | None = None) -> None:
        # ``None`` defers to config.sql_db_path when the connection opens.
        super().__init__(db_path, 'message_queue', SCHEMA_SQL)

    async def send(self, from_addr: str, to_addr: str, payload: str) -> int:
        """Append one payload and return its row id."""
        db = await self._ready()
        cursor = await db.execute(
            'INSERT INTO message_queue (from_addr, to_addr, payload) '
            'VALUES (?, ?, ?)',
            (from_addr, to_addr, payload))
        await db.commit()
        message_id = cursor.lastrowid
        assert message_id is not None
        return message_id

    async def peek(self, to_addr: str) -> dict[str, object] | None:
        """The oldest row for ``to_addr``, or None when there is none.

        Keys are ``id, from_addr, to_addr, payload, created_date``. Does
        not remove the row.
        """
        db = await self._ready()
        cursor = await db.execute(
            f'SELECT {_COLUMNS} FROM message_queue '
            'WHERE to_addr = ? ORDER BY id ASC LIMIT 1',
            (to_addr,))
        row = await cursor.fetchone()
        return dict(row) if row is not None else None

    async def drain(self, to_addr: str) -> list[dict[str, object]]:
        """Every row for ``to_addr``, oldest first.

        Read-only: the rows stay queued until ``acknowledge`` deletes
        them individually.
        """
        db = await self._ready()
        cursor = await db.execute(
            f'SELECT {_COLUMNS} FROM message_queue '
            'WHERE to_addr = ? ORDER BY id ASC',
            (to_addr,))
        return [dict(row) for row in await cursor.fetchall()]

    async def acknowledge(self, message_id: int) -> None:
        """Delete one message by id (a no-op when it is already gone)."""
        db = await self._ready()
        await db.execute(
            'DELETE FROM message_queue WHERE id = ?', (message_id,))
        await db.commit()

    async def delete_for_thread(self, thread_id: int | None) -> int:
        """Delete every queued message addressed to one thread.

        Subagent-inbox addresses are ``{user}.{thread}.{agent}`` (see
        ``agent_inbox.address``), so the thread segment is matched with a
        ``%.{thread_id}.%`` pattern. The dots on both sides keep thread 5
        from also matching thread 15. Returns the number of rows deleted.
        """
        db = await self._ready()
        cursor = await db.execute(
            "DELETE FROM message_queue WHERE to_addr LIKE ?",
            (f'%.{thread_id}.%',))
        await db.commit()
        return cursor.rowcount

    async def purge_older_than(self, days: int) -> int:
        """Delete rows created more than ``days`` days ago; return how
        many were deleted.

        ``created_date`` is CURRENT_TIMESTAMP (UTC 'YYYY-MM-DD HH:MM:SS'),
        which sorts correctly as a plain string against SQLite's
        ``datetime('now', '-N days')``, also UTC.
        """
        db = await self._ready()
        cursor = await db.execute(
            "DELETE FROM message_queue "
            "WHERE created_date < datetime('now', ?)",
            (f'-{days} days',))
        await db.commit()
        return cursor.rowcount


def create_message_queue(db_path: str | None = None) -> MessageQueue:
    # The db path is resolved when the store connects (config.sql_db_path),
    # so patching the config redirects queues created here.
    return MessageQueue(db_path)
