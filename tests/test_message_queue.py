"""Unit tests for the durable SQLite-backed message queue.

The queue is exercised against a real temporary database file rather than
``:memory:``: aiosqlite gives every connection its own private in-memory
database, so a file is the only way to cover reopening/durability.
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from persistence.message_queue import MessageQueue


def _set_created_date(path: str, message_id: int, created_date: str) -> None:
    """Backdate one queued row (the queue has no update method)."""
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            'UPDATE message_queue SET created_date = ? WHERE id = ?',
            (created_date, message_id))
        conn.commit()
    finally:
        conn.close()


class MessageQueueTest(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self) -> None:
        fd, self.path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        self.addCleanup(os.unlink, self.path)
        self.queue = MessageQueue(self.path)

    async def asyncTearDown(self) -> None:
        await self.queue.close()

    async def _send(self, to_addr: str, message: str,
                    from_addr: str = 'sender',
                    state: str = 'ready') -> int:
        return await self.queue.send(from_addr, to_addr, state, message)

    async def test_peek_returns_oldest_message(self) -> None:
        first = await self._send('bob', 'first')
        second = await self._send('bob', 'second')
        self.assertLess(first, second)

        row = await self.queue.peek('bob')
        assert row is not None
        self.assertEqual(row['id'], first)
        self.assertEqual(row['from_addr'], 'sender')
        self.assertEqual(row['to_addr'], 'bob')
        self.assertEqual(row['state'], 'ready')
        self.assertEqual(row['message'], 'first')
        self.assertIsInstance(row['created_date'], str)

    async def test_recipients_are_isolated_by_to_addr(self) -> None:
        bob_first = await self._send('bob', 'for bob')
        await self._send('bob', 'bob again')
        carol = await self._send('carol', 'for carol')

        carol_row = await self.queue.peek('carol')
        assert carol_row is not None
        self.assertEqual(carol_row['id'], carol)
        self.assertEqual(carol_row['to_addr'], 'carol')

        bob_row = await self.queue.peek('bob')
        assert bob_row is not None
        self.assertEqual(bob_row['id'], bob_first)
        self.assertEqual(bob_row['message'], 'for bob')

        self.assertEqual(
            [row['message'] for row in await self.queue.drain('bob')],
            ['for bob', 'bob again'])
        self.assertEqual(
            [row['message'] for row in await self.queue.drain('carol')],
            ['for carol'])

    async def test_drain_returns_everything_in_id_order_without_deleting(
            self) -> None:
        ids = [await self._send('bob', 'one'),
               await self._send('bob', 'two'),
               await self._send('bob', 'three')]

        rows = await self.queue.drain('bob')
        self.assertEqual([row['id'] for row in rows], ids)
        self.assertEqual([row['message'] for row in rows],
                         ['one', 'two', 'three'])

        # Nothing was consumed: peek still sees the oldest row and a
        # second drain returns the same set.
        peeked = await self.queue.peek('bob')
        assert peeked is not None
        self.assertEqual(peeked['id'], ids[0])
        self.assertEqual(len(await self.queue.drain('bob')), 3)

    async def test_acknowledge_deletes_only_the_given_id(self) -> None:
        first = await self._send('bob', 'one')
        second = await self._send('bob', 'two')

        await self.queue.acknowledge(first)
        remaining = await self.queue.drain('bob')
        self.assertEqual([row['id'] for row in remaining], [second])
        self.assertEqual([row['message'] for row in remaining], ['two'])

        # Acknowledging an unknown or already-acknowledged id is a no-op.
        await self.queue.acknowledge(first)
        await self.queue.acknowledge(999999)
        peeked = await self.queue.peek('bob')
        assert peeked is not None
        self.assertEqual(peeked['id'], second)

    async def test_purge_older_than_deletes_only_old_rows(self) -> None:
        old = await self._send('bob', 'old')
        recent = await self._send('bob', 'recent')
        _set_created_date(self.path, old, '2020-01-01 00:00:00')

        deleted = await self.queue.purge_older_than(30)
        self.assertEqual(deleted, 1)
        self.assertEqual([row['id'] for row in await self.queue.drain('bob')],
                         [recent])

    async def test_reopen_keeps_queued_rows(self) -> None:
        first = await self._send('bob', 'one')
        second = await self._send('bob', 'two')

        await self.queue.close()
        reopened = MessageQueue(self.path)
        self.queue = reopened

        rows = await reopened.drain('bob')
        self.assertEqual([row['id'] for row in rows], [first, second])
        peeked = await reopened.peek('bob')
        assert peeked is not None
        self.assertEqual(peeked['message'], 'one')

    async def test_default_path_is_config_sql_db_path(self) -> None:
        queue = MessageQueue()
        self.addAsyncCleanup(queue.close)
        # The path is resolved when the connection opens, not in __init__.
        with mock.patch('config.sql_db_path', self.path):
            await queue.send('sender', 'bob', 'ready', 'via config')

        peeked = await queue.peek('bob')
        assert peeked is not None
        self.assertEqual(peeked['message'], 'via config')


if __name__ == '__main__':
    unittest.main()
