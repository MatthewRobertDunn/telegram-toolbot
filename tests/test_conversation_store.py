import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import persistence.conversation_store as conversation_store
import persistence.settings_store as settings_store
from conversation import Conversation
from persistence.conversation_store import (ConversationStore,
                                            create_conversation_store,
                                            load_conversation,
                                            load_subagent_rows,
                                            migrate_settings_conversations,
                                            purge_stale_subagents,
                                            save_conversation,
                                            update_subagent_status)
from persistence.settings_store import (CONVERSATION_KEY, SETTINGS_KEY,
                                         SettingsStore)


class ConversationStoreTest(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        # Both tables live in the same per-test database. Patching the
        # settings factory redirects create_conversation_store too (it
        # resolves its path from the settings store), so every operation
        # here targets this file instead of the shared test database.
        self._store_patcher = mock.patch.object(
            settings_store, 'create_settings_store',
            lambda: SettingsStore(self.path))
        self._store_patcher.start()
        self.addCleanup(self._store_patcher.stop)

        settings = SettingsStore(self.path)
        await settings.create_schema()
        await settings.close()
        conversations = ConversationStore(self.path)
        await conversations.create_schema()
        await conversations.close()

    async def asyncTearDown(self):
        os.unlink(self.path)

    async def test_main_conversation_round_trip(self):
        conversation = Conversation([{'role': 'user', 'content': 'hello'}])
        conversation.add_assistant('hi', telegram_message_ids=[42])

        await save_conversation(5, None, None, conversation)

        loaded = await load_conversation(5, None, None)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.id, conversation.id)
        self.assertEqual(loaded, conversation.messages)
        self.assertEqual(
            loaded.messages[-1]['custom']['telegram_message_ids'], [42])

    async def test_load_missing_or_corrupt_returns_none(self):
        for label, user_id, thread_id, subagent_id in [
                ('missing row', 999, None, None),
                ('missing subagent', 5, None, 'ghost'),
                ('missing thread', 5, 2, None)]:
            with self.subTest(case=label):
                self.assertIsNone(
                    await load_conversation(user_id, thread_id, subagent_id))

        async with create_conversation_store() as store:
            db = await store._ready()
            await db.execute(
                'INSERT INTO conversations '
                '(user_id, thread_id, subagent_id, payload) '
                'VALUES (?, ?, ?, ?)',
                (5, None, 'sub-corrupt', 'not json{{{'))
            await db.commit()
        with self.subTest(case='corrupt payload'):
            self.assertIsNone(await load_conversation(5, None, 'sub-corrupt'))

    async def test_subagent_conversation_round_trip(self):
        conversation = Conversation([{'role': 'user', 'content': 'do thing'}])
        await save_conversation(5, 2, 'sub-1', conversation,
                                status='running', description='do the thing',
                                model='openai/gpt-5')

        loaded = await load_conversation(5, 2, 'sub-1')
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded, conversation.messages)

        rows = await load_subagent_rows(5, 2, 10)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['user_id'], 5)
        self.assertEqual(row['thread_id'], 2)
        self.assertEqual(row['subagent_id'], 'sub-1')
        self.assertEqual(row['status'], 'running')
        self.assertEqual(row['description'], 'do the thing')
        self.assertEqual(row['model'], 'openai/gpt-5')
        payload = json.loads(row['payload'])
        self.assertEqual(payload['id'], conversation.id)
        self.assertEqual(
            payload['messages'][-1]['content'], 'do thing')
        self.assertIsNotNone(row['last_updated'])

    async def test_load_subagent_rows_ordering_and_limit(self):
        # Three subagent rows for the same (user, unthreaded), with
        # distinct last_updated values, plus a main row that must be
        # excluded from the subagent listing.
        for sub_id, ts in [('a', '2026-01-01 00:00:00'),
                           ('b', '2026-02-01 00:00:00'),
                           ('c', '2026-03-01 00:00:00')]:
            await save_conversation(5, None, sub_id,
                                    Conversation([{'role': 'user',
                                                   'content': sub_id}]))
            async with create_conversation_store() as store:
                db = await store._ready()
                await db.execute(
                    'UPDATE conversations SET last_updated = ? '
                    'WHERE user_id = ? AND thread_id IS ? '
                    'AND subagent_id = ?',
                    (ts, 5, None, sub_id))
                await db.commit()

        rows = await load_subagent_rows(5, None, 10)
        self.assertEqual([r['subagent_id'] for r in rows], ['c', 'b', 'a'])

        rows = await load_subagent_rows(5, None, 2)
        self.assertEqual([r['subagent_id'] for r in rows], ['c', 'b'])

        # The main row (subagent_id NULL) is never listed as a subagent.
        await save_conversation(5, None, None,
                                Conversation([{'role': 'user',
                                               'content': 'main'}]))
        rows = await load_subagent_rows(5, None, 10)
        self.assertEqual([r['subagent_id'] for r in rows], ['c', 'b', 'a'])

    async def test_update_subagent_status(self):
        await save_conversation(5, 2, 'sub-1',
                                Conversation([{'role': 'user',
                                               'content': 'work'}]),
                                status='running')
        await update_subagent_status(5, 2, 'sub-1', 'idle')

        rows = await load_subagent_rows(5, 2, 10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['status'], 'idle')

    async def test_purge_stale_subagents(self):
        # Running: never purged, however old.
        await save_conversation(5, None, 'running-1',
                                Conversation([{'role': 'user',
                                               'content': 'a'}]),
                                status='running')
        # Idle but fresh: not purged.
        await save_conversation(5, None, 'idle-fresh',
                                Conversation([{'role': 'user',
                                               'content': 'b'}]),
                                status='idle')
        # Idle and old: purged.
        await save_conversation(5, None, 'idle-old',
                                Conversation([{'role': 'user',
                                               'content': 'c'}]),
                                status='idle')
        # Failed and old: purged.
        await save_conversation(5, None, 'failed-old',
                                Conversation([{'role': 'user',
                                               'content': 'd'}]),
                                status='failed')

        async with create_conversation_store() as store:
            db = await store._ready()
            await db.execute(
                "UPDATE conversations SET last_updated = "
                "datetime('now', '-30 days') "
                "WHERE subagent_id IN ('idle-old', 'failed-old')")
            await db.commit()

        deleted = await purge_stale_subagents(7)
        self.assertEqual(deleted, 2)

        remaining = await load_subagent_rows(5, None, 10)
        ids = [r['subagent_id'] for r in remaining]
        self.assertIn('running-1', ids)
        self.assertIn('idle-fresh', ids)
        self.assertNotIn('idle-old', ids)
        self.assertNotIn('failed-old', ids)

    async def test_migrate_settings_conversations_copies_once(self):
        settings = SettingsStore(self.path)
        try:
            # A real settings row (SETTINGS_KEY) must be left alone.
            await settings.set(5, SETTINGS_KEY,
                               '{"system_prompt": "sys"}', None)
            # A legacy unthreaded conversation row.
            legacy = Conversation([{'role': 'user', 'content': 'legacy'}])
            await settings.set(5, CONVERSATION_KEY,
                               json.dumps({'id': legacy.id,
                                           'messages': list(
                                               legacy.messages)}),
                               None)
            # A legacy threaded conversation row.
            await settings.set(5, CONVERSATION_KEY,
                               json.dumps({'id': 'thread-id',
                                           'messages': [
                                               {'role': 'user',
                                                'content': 't'}]}),
                               2)
        finally:
            await settings.close()

        # First run copies both legacy rows; real settings are untouched.
        self.assertEqual(await migrate_settings_conversations(), 2)
        # Idempotent: a second run inserts nothing.
        self.assertEqual(await migrate_settings_conversations(), 0)

        loaded = await load_conversation(5, None, None)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.id, legacy.id)
        self.assertEqual(loaded.messages[-1]['content'], 'legacy')

        loaded_thread = await load_conversation(5, 2, None)
        self.assertIsNotNone(loaded_thread)
        assert loaded_thread is not None
        self.assertEqual(loaded_thread.id, 'thread-id')

        async with settings_store.create_settings_store() as store:
            raw = await store.get(5, SETTINGS_KEY, None)
        self.assertEqual(raw, '{"system_prompt": "sys"}')

    async def test_save_does_not_write_to_settings_table(self):
        conversation = Conversation([{'role': 'user', 'content': 'hi'}])
        await save_conversation(5, None, None, conversation)

        # The conversations table has the row.
        loaded = await load_conversation(5, None, None)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded, conversation.messages)

        # The settings table has no conversation payload for this user.
        async with settings_store.create_settings_store() as store:
            raw = await store.get(5, CONVERSATION_KEY, None)
        self.assertIsNone(raw)


if __name__ == '__main__':
    unittest.main()