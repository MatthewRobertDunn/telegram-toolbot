"""The command table: invariants and agreement with PTB registration.

``commands.COMMANDS`` is the single source of truth for the Telegram menu,
the ``CommandHandler`` registrations and the usage lines handlers render.
These tests keep those three from drifting apart: a command that lands in
one place but not the others fails here.
"""

import asyncio
import os
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import handlers.command_handlers as command_handlers
import handlers.conversation_handlers as conversation_handlers
import handlers.memory_handlers as memory_handlers
import user_settings
from agent_context import (AgentContext, AgentData, UserData)
from context_factory import _parse_command_text, _parse_command_name
from command_registry import CommandRegistry
from command_spec import usage_line
from commands import COMMANDS, bot_commands, lookup_command, register_commands
from config import LLM_MODEL
from conversation import Conversation
from handlers.middleware import handler
from mock_context import mock_ctx
from user_settings import UserSettings


class _Bot:
    def __init__(self):
        self.sent: list = []

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append(text)
        return SimpleNamespace(message_id=1)

    async def _post(self, method, data):
        return {'message_id': 1}


def _isolated_stores():
    """Stub the persistence layer so context creation and the handlers'
    saves never touch the real database."""
    stack = ExitStack()
    stack.enter_context(mock.patch.object(
        command_handlers, 'save_conversation', mock.AsyncMock()))
    stack.enter_context(mock.patch(
        'context_factory.load_settings',
        mock.AsyncMock(return_value=None)))
    stack.enter_context(mock.patch(
        'context_factory.load_conversation',
        mock.AsyncMock(return_value=None)))
    stack.enter_context(mock.patch(
        'context_factory.save_settings', mock.AsyncMock()))
    return stack


class _RecordingApplication:
    """Just enough of PTB's Application to record registrations."""

    def __init__(self):
        self.handlers: list = []

    def add_handler(self, ptb_handler):
        self.handlers.append(ptb_handler)


class CommandTableTest(unittest.TestCase):

    def test_names_and_aliases_are_unique(self):
        seen: set[str] = set()
        for command in COMMANDS:
            keys = [command.name, *command.aliases]
            for key in keys:
                self.assertNotIn(key, seen,
                                 f'/{key} is declared twice in COMMANDS')
                seen.add(key)
            self.assertEqual(keys, [k.lower() for k in keys],
                             f'/{command.name} is not lowercase')

    def test_every_command_has_non_empty_help(self):
        for command in COMMANDS:
            self.assertTrue(command.help.strip(),
                            f'/{command.name} has empty menu help')

    def test_continue_is_an_alias_of_retry_not_a_command(self):
        retry = lookup_command('retry')
        self.assertIsNotNone(retry)
        self.assertIn('continue', retry.aliases)  # type: ignore[union-attr]
        self.assertNotIn('continue', {c.name for c in COMMANDS},
                         '/continue must not be a command of its own')
        self.assertIs(lookup_command('continue'), retry,
                      '/continue must resolve to the /retry command')

    def test_lookup_is_case_insensitive(self):
        self.assertIs(lookup_command('MODEL'), lookup_command('model'))
        self.assertIs(lookup_command('Start'), lookup_command('start'))

    def test_usage_matches_the_handler_module_constants(self):
        # Every table row's usage must be the very constant its handler
        # renders, so a syntax change lands in both or neither.
        expected = {
            'compact': (conversation_handlers, 'COMPACT_USAGE'),
            'compact_auto_tokens': (command_handlers,
                                    'COMPACT_AUTO_TOKENS_USAGE'),
            'compact_model': (command_handlers, 'COMPACT_MODEL_USAGE'),
            'systemprompt': (command_handlers, 'SYSTEMPROMPT_USAGE'),
            'model': (command_handlers, 'MODEL_USAGE'),
            'subagent_model': (command_handlers, 'SUBAGENT_MODEL_USAGE'),
            'top_p': (command_handlers, 'TOP_P_USAGE'),
            'temperature': (command_handlers, 'TEMPERATURE_USAGE'),
            'timezone': (command_handlers, 'TIMEZONE_USAGE'),
            'user_profile': (command_handlers, 'USER_PROFILE_USAGE'),
            'memory': (memory_handlers, 'MEMORY_USAGE'),
            'memory_delete': (memory_handlers, 'MEMORY_DELETE_USAGE'),
        }
        for name, (module, attr) in expected.items():
            command = lookup_command(name)
            self.assertIsNotNone(command)
            self.assertEqual(command.usage, getattr(module, attr),  # type: ignore[union-attr]
                             f'/{name} usage drifted from {module.__name__}.{attr}')
            self.assertIn(command.usage, usage_line(name, command.usage))  # type: ignore[union-attr]

    def test_menu_lists_primary_names_only(self):
        menu = [c.command for c in bot_commands()]
        self.assertEqual(menu, [c.name for c in COMMANDS])
        self.assertNotIn('continue', menu)

    def test_menu_is_alphabetical_shortest_first(self):
        names = [command.name for command in COMMANDS]
        self.assertEqual(
            names, sorted(names, key=lambda name: (name, len(name))),
            'the command menu is not alphabetical')


class RegistrationAgreementTest(unittest.TestCase):

    def test_every_name_and_alias_is_registered(self):
        app = _RecordingApplication()
        register_commands(app)  # type: ignore[arg-type]
        registered = self._callbacks(app)
        expected = ({c.name for c in COMMANDS}
                    | {a for c in COMMANDS for a in c.aliases})
        self.assertEqual(set(registered), expected)

    def test_registered_callbacks_come_from_the_table(self):
        app = _RecordingApplication()
        register_commands(app)  # type: ignore[arg-type]
        for key, callback in self._callbacks(app).items():
            command = lookup_command(key)
            self.assertIsNotNone(command)
            self.assertIs(
                callback, command.callback,  # type: ignore[union-attr]
                f'/{key} is registered with a foreign callback')

    @staticmethod
    def _callbacks(app: _RecordingApplication) -> dict[str, object]:
        """name/alias -> the table callback wrapped into each handler."""
        found: dict[str, object] = {}
        for ptb_handler in app.handlers:
            for key in ptb_handler.commands:
                assert key not in found, f'/{key} registered twice'
                found[key] = getattr(ptb_handler.callback, '__wrapped__',
                                     ptb_handler.callback)
        return found


class CommandDeclarationTest(unittest.IsolatedAsyncioTestCase):
    """``@command`` records the row and applies the handler middleware.

    Commands are no longer stacked with ``@handler`` by hand, so losing
    that wrap would silently drop authorisation and the error boundary.
    """

    def test_declaration_records_the_row_and_metadata(self):
        registry = CommandRegistry()

        @registry.command('ping', 'Ping the bot', usage='<n>',
                          aliases=('p',))
        async def ping(ctx):
            return 'pong'

        row = registry.declared()[0]
        self.assertEqual(row.name, 'ping')
        self.assertEqual(row.help, 'Ping the bot')
        self.assertEqual(row.usage, '<n>')
        self.assertEqual(row.aliases, ('p',))
        self.assertIs(row.callback, ping)
        self.assertTrue(callable(getattr(ping, '__wrapped__', None)))

    async def test_declaration_applies_the_handler_middleware(self):
        registry = CommandRegistry()
        ran = []

        @registry.command('ping', 'Ping the bot')
        async def ping(ctx):
            ran.append(ctx)

        # An unauthorised user is stopped by the middleware before the
        # command body runs...
        blocked_bot = _Bot()
        blocked = mock_ctx(user_id=5, bot=blocked_bot)
        blocked.context.bot_data['allowed_ids'] = [999]
        with _isolated_stores():
            await ping(blocked)
        self.assertEqual(ran, [])
        self.assertIn('not authorized', blocked_bot.sent[0])

        # ...and an authorised one reaches the body.
        allowed = mock_ctx(user_id=5, bot=_Bot())
        allowed.context.bot_data['allowed_ids'] = [5]
        with _isolated_stores():
            await ping(allowed)
        self.assertEqual(ran, [allowed])


class CommandParsingTest(unittest.TestCase):

    @staticmethod
    def _ctx(text: str, bot=None):
        from agent_context import AgentContext, AgentData, UserData
        message = SimpleNamespace(text=text, caption=None,
                                  message_thread_id=None)
        chat = SimpleNamespace(id=7, type='private')
        user = SimpleNamespace(id=1, first_name='T', last_name='U')
        update = SimpleNamespace(effective_chat=chat, effective_user=user,
                                 message=message, effective_message=message)
        context = SimpleNamespace(user_data={}, bot=bot, bot_data={})
        return AgentContext(
            update=update,  # type: ignore[arg-type]
            context=context,  # type: ignore[arg-type]
            bot=bot,  # type: ignore[arg-type]
            chat=chat,  # type: ignore[arg-type]
            user=user,  # type: ignore[arg-type]
            message=message,  # type: ignore[arg-type]
            user_data=UserData(),
            agent_data=AgentData(conversation=Conversation(), settings=UserSettings.default()),
            message_thread_id=None,
            command_text=_parse_command_text(text),
            command_name=_parse_command_name(text),
        )

    def test_mixed_case_invocations_parse_to_their_rows(self):
        # PTB matches command tokens lowercased, so these all dispatch:
        # parsing must land on the table rows, not miss them.
        cases = (('/model@MyBot sonnet-4', 'model', 'sonnet-4'),
                 ('/MODEL', 'model', ''),
                 ('/Start@MyBot', 'start', ''),
                 ('/Timezone', 'timezone', ''))
        for text, name, command_text in cases:
            with self.subTest(text=text):
                ctx = self._ctx(text)
                self.assertEqual(ctx.command_name, name, text)
                self.assertEqual(ctx.command_text, command_text, text)
                command = lookup_command(ctx.command_name)
                self.assertIsNotNone(command, text)
                self.assertEqual(command.name, name)  # type: ignore[union-attr]

    def test_non_command_text_has_no_command(self):
        for text in ('just chatting', 'hello /stop'):
            ctx = self._ctx(text)
            self.assertEqual(ctx.command_name, '', text)
            self.assertIsNone(lookup_command(ctx.command_name))


class HandlerUsageRenderTest(unittest.IsolatedAsyncioTestCase):
    """Usage lines, end to end: mixed-case invocation -> parse -> the
    handler's own constant, rendered exactly as the table declares it."""

    async def test_mixed_case_invocation_without_args_renders_usage(self):
        # (invocation, handler, exactly-sent, required substrings)
        cases = (
            ('/MEMORY_DELETE', memory_handlers.memory_delete_command,
             ['Usage: `/memory_delete <key>`'], ()),
            ('/Memory', memory_handlers.memory_command,
             ['Usage: `/memory <key> [value]`'], ()),
            ('/Timezone@MyBot', command_handlers.timezone_command, None,
             ('Current timezone is `UTC`',
              'Usage: `/timezone <IANA timezone, e.g. Australia/Sydney>`')),
        )
        for invocation, command, exact, substrings in cases:
            with self.subTest(invocation=invocation):
                bot = _Bot()
                ctx = CommandParsingTest._ctx(invocation, bot=bot)
                with _isolated_stores():
                    await command(ctx)
                if exact is not None:
                    self.assertEqual(bot.sent, exact)
                else:
                    self.assertEqual(len(bot.sent), 1)
                for substring in substrings:
                    self.assertIn(substring, bot.sent[0])
                self.assertNotIn('@MyBot', bot.sent[0])


class CompactSettingsCommandTest(unittest.IsolatedAsyncioTestCase):
    """The /compact_auto_tokens and /compact_model commands: show, set,
    reject and reset, mirroring the subagent model and /compact shapes."""

    @staticmethod
    def _ctx(text: str, bot=None):
        return CommandParsingTest._ctx(text, bot=bot)

    async def test_no_arg_shows_current_threshold_and_usage(self):
        bot = _Bot()
        ctx = self._ctx('/compact_auto_tokens', bot=bot)
        with _isolated_stores():
            await command_handlers.compact_auto_tokens_command(ctx)
        self.assertEqual(len(bot.sent), 1)
        self.assertIn('Current auto-compact threshold is `600,000` tokens',
                      bot.sent[0])
        self.assertIn('Usage: `/compact_auto_tokens [token threshold]`',
                      bot.sent[0])

    async def test_valid_arg_sets_the_threshold(self):
        bot = _Bot()
        ctx = self._ctx('/compact_auto_tokens 250000', bot=bot)
        with _isolated_stores():
            await command_handlers.compact_auto_tokens_command(ctx)
        self.assertEqual(ctx.settings.compact_auto_tokens, 250_000)
        self.assertEqual(bot.sent,
                         ['Auto-compact threshold set to `250,000` tokens.'])

    async def test_bad_arg_shows_usage_and_changes_nothing(self):
        for text in ('/compact_auto_tokens abc', '/compact_auto_tokens 0',
                     '/compact_auto_tokens -5'):
            with self.subTest(text=text):
                bot = _Bot()
                ctx = self._ctx(text, bot=bot)
                with _isolated_stores():
                    await command_handlers.compact_auto_tokens_command(ctx)
                self.assertEqual(
                    bot.sent,
                    ['Usage: `/compact_auto_tokens [token threshold]`'])
                self.assertEqual(
                    ctx.settings.compact_auto_tokens,
                    user_settings.DEFAULT_AUTO_COMPACT_TOKENS)

    async def test_reset_restores_the_default_threshold(self):
        bot = _Bot()
        ctx = self._ctx('/compact_auto_tokens_reset', bot=bot)
        ctx.settings.compact_auto_tokens = 100_000
        with _isolated_stores():
            await command_handlers.compact_auto_tokens_reset_command(ctx)
        self.assertEqual(ctx.settings.compact_auto_tokens,
                         user_settings.DEFAULT_AUTO_COMPACT_TOKENS)
        self.assertEqual(
            bot.sent,
            ['Auto-compact threshold reset to default `600,000` tokens.'])

    async def test_compact_model_no_arg_shows_current_and_usage(self):
        bot = _Bot()
        ctx = self._ctx('/compact_model', bot=bot)
        with _isolated_stores():
            await command_handlers.compact_model_command(ctx)
        self.assertEqual(len(bot.sent), 1)
        self.assertIn(f'Current compaction model is `{LLM_MODEL}`',
                      bot.sent[0])
        self.assertIn('Usage: `/compact_model <model_id>`', bot.sent[0])

    async def test_compact_model_arg_sets_the_model(self):
        bot = _Bot()
        ctx = self._ctx('/compact_model compact-model', bot=bot)
        with _isolated_stores():
            await command_handlers.compact_model_command(ctx)
        self.assertEqual(ctx.settings.compact_model, 'compact-model')
        self.assertEqual(bot.sent, ['Compaction model set to `compact-model`.'])

    async def test_compact_model_reset_falls_back_to_the_user_model(self):
        bot = _Bot()
        ctx = self._ctx('/compact_model_reset', bot=bot)
        ctx.settings.compact_model = 'compact-model'
        with _isolated_stores():
            await command_handlers.compact_model_reset_command(ctx)
        # The setting is cleared (raw None); the effective model falls
        # back through ctx.compact_model.
        self.assertIsNone(ctx.settings.compact_model)
        self.assertEqual(ctx.compact_model, ctx.model)
        self.assertEqual(
            bot.sent,
            [f'Compaction model reset to default `{ctx.model}`.'])


class CompactSettingsTest(unittest.TestCase):
    """The compact_auto_tokens and compact_model settings themselves."""

    def test_defaults_resolve_to_the_module_constant_and_raw_model(self):
        settings = UserSettings.default()
        self.assertEqual(settings.compact_auto_tokens,
                         user_settings.DEFAULT_AUTO_COMPACT_TOKENS)
        self.assertEqual(settings.compact_auto_tokens, 600_000)
        # The compact model setting is raw: None when unset, with the
        # per-context fallback resolved by ctx.compact_model.
        self.assertIsNone(settings.compact_model)

    def test_compact_auto_tokens_setter_validates(self):
        settings = UserSettings.default()
        for bad in (0, -1, '600000', 1.5):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(ValueError):
                    settings.compact_auto_tokens = bad  # type: ignore
        settings.compact_auto_tokens = 250_000
        self.assertEqual(settings.compact_auto_tokens, 250_000)
        # None is the reset, not an invalid value.
        settings.compact_auto_tokens = None
        self.assertEqual(settings.compact_auto_tokens, 600_000)

    def test_compact_model_setter_validates(self):
        settings = UserSettings.default()
        settings.model = 'main-model'
        # None until set; the fallback to a concrete model is the
        # context's call (ctx.compact_model).
        self.assertIsNone(settings.compact_model)
        with self.assertRaises(ValueError):
            settings.compact_model = '   '
        settings.compact_model = 'compact-model'
        self.assertEqual(settings.compact_model, 'compact-model')
        settings.compact_model = None
        self.assertIsNone(settings.compact_model)

    def test_compact_settings_survive_a_json_round_trip(self):
        settings = UserSettings.default()
        settings.compact_auto_tokens = 250_000
        settings.compact_model = 'compact-model'

        restored = UserSettings.from_json(settings.to_json())
        self.assertEqual(restored.compact_auto_tokens, 250_000)
        self.assertEqual(restored.compact_model, 'compact-model')
        # The stored form keeps the raw values, not the resolved defaults.
        self.assertIn('"compact_auto_tokens": 250000', settings.to_json())
        self.assertIn('"compact_model": "compact-model"', settings.to_json())


class HandlerErrorBoundaryTest(unittest.IsolatedAsyncioTestCase):

    async def test_crash_is_logged_and_answered_not_raised(self):
        bot = _Bot()
        ctx = mock_ctx(user_id=5, bot=bot)

        @handler
        async def boom(inner_ctx):
            raise RuntimeError('kaboom')

        with _isolated_stores():
            await boom(ctx)
        self.assertEqual(len(bot.sent), 1)
        self.assertIn('went wrong', bot.sent[0])

    async def test_cancelled_error_is_not_swallowed(self):
        ctx = mock_ctx(user_id=5, bot=_Bot())

        @handler
        async def cancelled(inner_ctx):
            raise asyncio.CancelledError()

        with _isolated_stores():
            with self.assertRaises(asyncio.CancelledError):
                await cancelled(ctx)


class StartRestartTest(unittest.IsolatedAsyncioTestCase):

    async def test_persists_before_announcing(self):
        bot = _Bot()
        ctx = mock_ctx(user_id=5, bot=bot)
        order: list[str] = []

        async def send(text, **kwargs):
            order.append('send')
            return SimpleNamespace(message_id=1)

        save_mock = mock.AsyncMock(
            side_effect=lambda *a, **k: order.append('save'))
        with mock.patch.object(command_handlers, 'save_conversation',
                               save_mock), \
                mock.patch.object(ctx.messaging, 'send_message', send), \
                mock.patch('tools.subagent.cancel_all_subagents',
                           side_effect=RuntimeError('kaboom')), \
                mock.patch.object(command_handlers, 'logger') as log:
            await command_handlers.start_restart_command(ctx)
        # The save lands before the status message: the announcement must
        # never outlive its own persistence.
        self.assertEqual(order, ['save', 'send'])
        save_mock.assert_awaited_once()
        # The subagent teardown failed, and that was logged, not swallowed.
        log.error.assert_called_once()
        self.assertIs(True, log.error.call_args.kwargs.get('exc_info'))

    async def test_cancel_failure_still_bumps_the_epoch(self):
        # The two teardown steps are separate best-effort blocks: a cancel
        # failure must not skip the epoch bump, or old-epoch wakeups stay
        # eligible to inject into the fresh conversation.
        ctx = mock_ctx(user_id=5, bot=_Bot())
        with _isolated_stores(), \
                mock.patch('tools.subagent.cancel_all_subagents',
                           side_effect=RuntimeError('kaboom')), \
                mock.patch.object(command_handlers, 'logger') as log:
            await command_handlers.start_restart_command(ctx)
        self.assertEqual(ctx.conversation_epoch, 1)
        log.error.assert_called_once()
        self.assertIn('cancel subagents', log.error.call_args.args[0])

    async def test_bump_failure_is_logged_on_its_own(self):
        ctx = mock_ctx(user_id=5, bot=_Bot())
        with _isolated_stores(), \
                mock.patch('agent_inbox.bump_conversation_epoch',
                           side_effect=RuntimeError('kaboom')), \
                mock.patch.object(command_handlers, 'logger') as log:
            await command_handlers.start_restart_command(ctx)
        log.error.assert_called_once()
        self.assertIn('conversation epoch', log.error.call_args.args[0])
        self.assertEqual(ctx.conversation_epoch, 0)


class StopQueuedWorkTest(unittest.IsolatedAsyncioTestCase):

    async def test_drain_releases_queued_items_so_the_submitter_wakes(self):
        bot = _Bot()
        ctx = mock_ctx(user_id=5, bot=bot)
        from handlers.generation_queue import WorkItem, generation_queue

        ran: list = []

        def thunk():
            ran.append('built')

            async def job():
                ran.append('ran')

            return job()

        queue = generation_queue(ctx)
        item = WorkItem(ctx=ctx, job=thunk)
        queue.put_nowait(item)
        # Stand in for the submitter parked on done: a drain that forgot
        # to release the item would hang here.
        submitter = asyncio.ensure_future(item.done.wait())

        with _isolated_stores():
            await command_handlers.stop_command(ctx)
        self.assertTrue(queue.empty())
        self.assertEqual(ran, [], 'a dropped item must never run')
        await asyncio.wait_for(submitter, 5)
        self.assertTrue(item.done.is_set())
        self.assertIn('Dropped 1 queued request', bot.sent[-1])


if __name__ == '__main__':
    unittest.main()
