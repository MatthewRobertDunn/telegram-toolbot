"""Durable, SQLite-backed message queue.

A generic FIFO queue for messages addressed to a recipient: a producer
``send``s a row, a consumer ``peek``s the oldest one, processes it and
``acknowledge``s it. Rows live in their own ``message_queue`` table in the
shared database, so queued work survives a process restart.

Both addresses are opaque strings - the queue never parses them. A
thread-scoped recipient (for example ``telegram:123:thread:7``) simply
encodes its thread in ``to_addr``; that is why there is no ``thread_id``
column.

A ``MessageQueue`` is cheap and holds nothing between calls: every
operation opens its own connection and closes it, so a queue cached for
the life of the process - ``SubagentInbox`` caches one per thread - can
never leave an ``aiosqlite`` worker thread running. Those threads are
non-daemon, so a queue that kept one open would keep the interpreter
alive after the last test finished (or after bot shutdown). The schema is
applied at most once per process (see ``sqlite_store._SCHEMA_READY``),
and the database path is resolved when the connection opens (see
``db_path``), not at import time, so pointing the queue at a scratch
database is just a matter of patching ``config.sql_db_path``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aiosqlite

import config

# The queue deliberately does not inherit ``AsyncSQLiteStore``: that base
# class owns one connection per instance, and a connection held by a
# cached queue is exactly the worker-thread leak this module avoids.
# Reusing its schema memo and lock keeps the DDL to once per process and
# keeps it serialised against the other stores opening the same file.
from .sqlite_store import (_SCHEMA_READY, _is_memory_path, _schema_lock)

# How long a write waits for a competing writer's lock before SQLite
# reports the database as busy (milliseconds).
DEFAULT_BUSY_TIMEOUT_MS = 5_000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS message_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_addr TEXT NOT NULL,
    to_addr TEXT NOT NULL,
    state TEXT NOT NULL,
    message TEXT NOT NULL,
    created_date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_message_queue_to_addr
    ON message_queue(to_addr, id);
"""

# The table name, as it appears in the schema memo (see sqlite_store).
_TABLE = 'message_queue'

# Column order is the order peek/drain rows come back in and therefore
# the key order of the returned dicts.
_COLUMNS = 'id, from_addr, to_addr, state, message, created_date'


class MessageQueue:
    """One table, one connection per operation: send, peek, drain,
    acknowledge, purge."""

    def __init__(self, db_path: str | None = None) -> None:
        # ``None`` defers to config.sql_db_path when the connection opens.
        self._explicit_path = db_path

    @property
    def db_path(self) -> str:
        """The database file this queue opens.

        Resolved per call rather than at import, so a patched
        ``config.sql_db_path`` redirects queues created without an
        explicit path.
        """
        return self._explicit_path or config.sql_db_path

    async def _connect(self) -> aiosqlite.Connection:
        """A fresh connection for one operation."""
        db = await aiosqlite.connect(self.db_path)
        # Busy timeout is a constant, not caller input, so interpolating
        # it cannot inject SQL (PRAGMA values cannot be bound as
        # parameters).
        await db.execute(f'PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS}')
        db.row_factory = aiosqlite.Row
        return db

    async def _ensure_schema(self, db: aiosqlite.Connection) -> None:
        """Apply the DDL through ``db`` unless this process already has.

        Shares ``sqlite_store``'s per-(path, table) memo, so the script
        runs once per process rather than once per operation. In-memory
        databases are exempt: every connection to one is a different,
        empty database.
        """
        db_path = self.db_path
        memory = _is_memory_path(db_path)
        if not memory and (db_path, _TABLE) in _SCHEMA_READY:
            return
        async with _schema_lock():
            if not memory and (db_path, _TABLE) in _SCHEMA_READY:
                return
            await db.executescript(SCHEMA_SQL)
            await db.commit()
            if not memory:
                _SCHEMA_READY.add((db_path, _TABLE))

    @asynccontextmanager
    async def _cursor(self) -> AsyncIterator[aiosqlite.Connection]:
        """An open, schema-ready connection scoped to one operation.

        The connection - and with it the aiosqlite worker thread - is
        closed in ``finally``, so nothing outlives the operation even
        when the caller never closes the queue.
        """
        db = await self._connect()
        try:
            await self._ensure_schema(db)
            yield db
        finally:
            await db.close()

    async def __aenter__(self) -> MessageQueue:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        """No-op, kept for API compatibility.

        Every operation already closes its own connection (so there is
        never a worker thread left to stop), but callers such as
        ``SubagentInbox`` and ``restore_subagents`` close a cached queue
        when they are done with it. Idempotent, and the queue stays
        usable afterwards.
        """
        return None

    async def send(self, from_addr: str, to_addr: str, state: str,
                   message: str) -> int:
        """Append one message and return its id."""
        async with self._cursor() as db:
            cursor = await db.execute(
                'INSERT INTO message_queue '
                '(from_addr, to_addr, state, message) '
                'VALUES (?, ?, ?, ?)',
                (from_addr, to_addr, state, message))
            await db.commit()
            message_id = cursor.lastrowid
            assert message_id is not None
            return message_id

    async def peek(self, to_addr: str) -> dict[str, object] | None:
        """The oldest message for ``to_addr``, or None when there is
        none. Does not remove it."""
        async with self._cursor() as db:
            cursor = await db.execute(
                f'SELECT {_COLUMNS} FROM message_queue '
                'WHERE to_addr = ? ORDER BY id ASC LIMIT 1',
                (to_addr,))
            row = await cursor.fetchone()
            return dict(row) if row is not None else None

    async def drain(self, to_addr: str) -> list[dict[str, object]]:
        """Every message for ``to_addr``, oldest first.

        Read-only: the rows stay queued until ``acknowledge`` deletes
        them individually.
        """
        async with self._cursor() as db:
            cursor = await db.execute(
                f'SELECT {_COLUMNS} FROM message_queue '
                'WHERE to_addr = ? ORDER BY id ASC',
                (to_addr,))
            return [dict(row) for row in await cursor.fetchall()]

    async def acknowledge(self, message_id: int) -> None:
        """Delete one message by id (a no-op when it is already gone)."""
        async with self._cursor() as db:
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
        async with self._cursor() as db:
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
        async with self._cursor() as db:
            cursor = await db.execute(
                "DELETE FROM message_queue "
                "WHERE created_date < datetime('now', ?)",
                (f'-{days} days',))
            await db.commit()
            return cursor.rowcount
