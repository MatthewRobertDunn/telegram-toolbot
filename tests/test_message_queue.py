"""Unit tests for the durable SQLite-backed message queue.

The queue is exercised against a real temporary database file rather than
``:memory:``: every connection is private, and a file is the only way to
cover reopening/durability.

``MessageQueue`` is an ``AsyncSQLiteStore``: a queue opened with ``async
with`` holds its connection only inside the context, so no connection (and
no aiosqlite worker thread) survives the operation. A queue that needs to
outlive a single call opens one explicitly and closes it when done.
"""

import os
import sqlite3
import sys
import tempfile
import threading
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

    def assert_connection_closed(self, queue: MessageQueue) -> None:
        """No connection (hence no worker thread) is held outside a context."""
        self.assertIsNone(getattr(queue, '_conn', None))

    async def _send(self, to_addr: str, payload: str,
                    from_addr: str = 'sender') -> int:
        async with MessageQueue(self.path) as queue:
            return await queue.send(from_addr, to_addr, payload)

    async def test_peek_returns_oldest_message(self) -> None:
        first = await self._send('bob', 'first')
        second = await self._send('bob', 'second')
        self.assertLess(first, second)

        async with MessageQueue(self.path) as queue:
            row = await queue.peek('bob')
            assert row is not None
            self.assertEqual(row['id'], first)
            self.assertEqual(row['from_addr'], 'sender')
            self.assertEqual(row['to_addr'], 'bob')
            self.assertEqual(row['payload'], 'first')
            self.assertIsInstance(row['created_date'], str)
        self.assert_connection_closed(queue)

    async def test_recipients_are_isolated_by_to_addr(self) -> None:
        bob_first = await self._send('bob', 'for bob')
        await self._send('bob', 'bob again')
        carol = await self._send('carol', 'for carol')

        async with MessageQueue(self.path) as queue:
            carol_row = await queue.peek('carol')
            assert carol_row is not None
            self.assertEqual(carol_row['id'], carol)
            self.assertEqual(carol_row['to_addr'], 'carol')

            bob_row = await queue.peek('bob')
            assert bob_row is not None
            self.assertEqual(bob_row['id'], bob_first)
            self.assertEqual(bob_row['payload'], 'for bob')

            self.assertEqual(
                [row['payload'] for row in await queue.drain('bob')],
                ['for bob', 'bob again'])
            self.assertEqual(
                [row['payload'] for row in await queue.drain('carol')],
                ['for carol'])
        self.assert_connection_closed(queue)

    async def test_drain_returns_everything_in_id_order_without_deleting(
            self) -> None:
        ids = [await self._send('bob', 'one'),
               await self._send('bob', 'two'),
               await self._send('bob', 'three')]

        async with MessageQueue(self.path) as queue:
            rows = await queue.drain('bob')
            self.assertEqual([row['id'] for row in rows], ids)
            self.assertEqual([row['payload'] for row in rows],
                             ['one', 'two', 'three'])

            # Nothing was consumed: peek still sees the oldest row and a
            # second drain returns the same set.
            peeked = await queue.peek('bob')
            assert peeked is not None
            self.assertEqual(peeked['id'], ids[0])
            self.assertEqual(len(await queue.drain('bob')), 3)
        self.assert_connection_closed(queue)

    async def test_acknowledge_deletes_only_the_given_id(self) -> None:
        first = await self._send('bob', 'one')
        second = await self._send('bob', 'two')

        async with MessageQueue(self.path) as queue:
            await queue.acknowledge(first)
            remaining = await queue.drain('bob')
            self.assertEqual([row['id'] for row in remaining], [second])
            self.assertEqual([row['payload'] for row in remaining], ['two'])

            # Acknowledging an unknown or already-acknowledged id is a no-op.
            await queue.acknowledge(first)
            await queue.acknowledge(999999)
            peeked = await queue.peek('bob')
            assert peeked is not None
            self.assertEqual(peeked['id'], second)
        self.assert_connection_closed(queue)

    async def test_purge_older_than_deletes_only_old_rows(self) -> None:
        old = await self._send('bob', 'old')
        recent = await self._send('bob', 'recent')
        _set_created_date(self.path, old, '2020-01-01 00:00:00')

        async with MessageQueue(self.path) as queue:
            deleted = await queue.purge_older_than(30)
            self.assertEqual(deleted, 1)
            self.assertEqual([row['id'] for row in await queue.drain('bob')],
                             [recent])
        self.assert_connection_closed(queue)

    async def test_every_operation_leaves_no_connection_open(self) -> None:
        # Each operation is its own ``async with``: the connection (and the
        # aiosqlite worker thread it spawns) is released when the context
        # exits, so nothing survives to hang the interpreter.
        threads_before = threading.active_count()

        async with MessageQueue(self.path) as queue:
            await queue.send('sender', 'bob', 'one')
        self.assert_connection_closed(queue)

        async with MessageQueue(self.path) as queue:
            await queue.peek('bob')
        self.assert_connection_closed(queue)

        async with MessageQueue(self.path) as queue:
            rows = await queue.drain('bob')
        self.assert_connection_closed(queue)

        first_id = rows[0]['id']
        assert isinstance(first_id, int)

        async with MessageQueue(self.path) as queue:
            await queue.acknowledge(first_id)
        self.assert_connection_closed(queue)

        async with MessageQueue(self.path) as queue:
            await queue.delete_for_thread(1)
        self.assert_connection_closed(queue)

        async with MessageQueue(self.path) as queue:
            await queue.purge_older_than(30)
        self.assert_connection_closed(queue)

        self.assertEqual(threading.active_count(), threads_before)

    async def test_close_is_idempotent_and_queue_still_works(self) -> None:
        await self._send('bob', 'one')
        # A queue opened outside a context owns its connection: closing it
        # twice is a no-op, and the next operation reconnects lazily and
        # still sees the queued row.
        queue = MessageQueue(self.path)
        await queue.close()
        await queue.close()
        self.assert_connection_closed(queue)

        async with queue:
            peeked = await queue.peek('bob')
            assert peeked is not None
            self.assertEqual(peeked['payload'], 'one')
        self.assert_connection_closed(queue)

        async with queue:
            await queue.send('sender', 'bob', 'two')
            self.assertEqual(
                [row['payload'] for row in await queue.drain('bob')],
                ['one', 'two'])
        self.assert_connection_closed(queue)

    async def test_reopen_keeps_queued_rows(self) -> None:
        first = await self._send('bob', 'one')
        second = await self._send('bob', 'two')

        # A fresh queue over the same file sees the rows the last one left.
        async with MessageQueue(self.path) as reopened:
            rows = await reopened.drain('bob')
            self.assertEqual([row['id'] for row in rows], [first, second])
            peeked = await reopened.peek('bob')
            assert peeked is not None
            self.assertEqual(peeked['payload'], 'one')
        self.assert_connection_closed(reopened)

    async def test_default_path_is_config_sql_db_path(self) -> None:
        # The path is resolved when the connection opens, not in __init__,
        # so the patch must cover the connect step too.
        queue = MessageQueue()
        self.addAsyncCleanup(queue.close)
        with mock.patch('config.sql_db_path', self.path):
            async with queue:
                await queue.send('sender', 'bob', 'via config')
            self.assert_connection_closed(queue)
            async with queue:
                peeked = await queue.peek('bob')

        assert peeked is not None
        self.assertEqual(peeked['payload'], 'via config')


if __name__ == '__main__':
    unittest.main()