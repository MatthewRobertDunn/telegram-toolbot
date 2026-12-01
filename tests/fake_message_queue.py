"""In-memory, payload-shaped MessageQueue stand-in for unit tests.

``SubagentInbox`` is a thin wrapper over ``MessageQueue``, so unit tests
that need an inbox can hand it this fake instead of opening sqlite
connections. It mirrors the real queue's contract: opaque payloads,
oldest-first ordering, and rows that survive a ``peek`` until
``acknowledge``.
"""

import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from persistence.message_queue import MessageQueue


class FakeMessageQueue(MessageQueue):
    """The subset of ``MessageQueue`` the inbox and subagent code use.

    Subclasses the real queue so it is accepted anywhere a queue is
    expected; every method that would touch sqlite is overridden, and
    ``__init__`` is deliberately not called.
    """

    def __init__(self) -> None:
        self._next = 0
        self.rows: list[dict[str, Any]] = []

    async def send(self, from_addr: str, to_addr: str, payload: str) -> int:
        self._next += 1
        self.rows.append({
            'id': self._next,
            'from_addr': from_addr,
            'to_addr': to_addr,
            'payload': payload,
            'created_date': '',
        })
        return self._next

    async def peek(self, to_addr: str) -> dict[str, Any] | None:
        for row in self.rows:
            if row['to_addr'] == to_addr:
                return dict(row)
        return None

    async def drain(self, to_addr: str) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows
                if row['to_addr'] == to_addr]

    async def acknowledge(self, message_id: int) -> None:
        self.rows = [row for row in self.rows if row['id'] != message_id]

    async def delete_for_thread(self, thread_id: int | None) -> int:
        before = len(self.rows)
        marker = f'.{thread_id}.'
        self.rows = [row for row in self.rows
                     if marker not in str(row['to_addr'])]
        return before - len(self.rows)

    async def purge_older_than(self, days: int) -> int:
        return 0

    async def close(self) -> None:
        """No connection to release; matches MessageQueue.close."""
