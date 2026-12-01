import logging
import sys

import config
import http_client
from telegram.ext import Application, ApplicationBuilder, MessageHandler, filters
from chat_update_context import callback_adapter
from commands import bot_commands, register_commands
from persistence.memory_store import create_memory_store
from persistence.settings_store import create_settings_store
from persistence.journal_store import create_journal_store
from persistence.message_queue import create_message_queue
from persistence.cleanup import (purge_stale_subagent_conversations,
                                 purge_stale_thread_rows)
from persistence.conversation_store import (create_conversation_store,
                                            migrate_settings_conversations)
from file_ops import read_file
from handlers.message_handlers import text_message_handler
from handlers.upload_handler import upload_handler
from tool_registration import register_tools
from sandbox import manager, start_reaper, stop_reaper
from skills_store import load_skills
import user_settings

logger = logging.getLogger(__name__)


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stdout,
    )
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)


async def post_init(application: Application):
    register_tools()
    load_skills()
    async with create_memory_store() as memory:
        await memory.create_schema()
    async with create_settings_store() as settings_store:
        await settings_store.create_schema()
    async with create_journal_store() as journal_store:
        await journal_store.create_schema()
    async with create_conversation_store() as conversation_store:
        await conversation_store.create_schema()
    async with create_message_queue() as message_queue:
        await message_queue.create_schema()
    # One-time: move the pre-existing main conversations out of the
    # settings table and into the conversations table. Runs before the
    # purge so rows the purge would otherwise strand are visible.
    try:
        migrated = await migrate_settings_conversations()
        if migrated:
            logger.info('Migrated %d legacy conversation row(s) from the '
                        'settings table', migrated)
    except Exception as e:
        # A failed migration must not refuse to start; the legacy rows
        # stay in the settings table and are purged with it eventually.
        logger.warning("Conversation migration failed: %s", e)
    # Housekeeping before anything touches the database: a purge racing
    # a live save would delete rows the save re-creates anyway, so
    # starting one-off is the safe ordering.
    try:
        await purge_stale_thread_rows()
    except Exception as e:
        # Stale rows are not worth refusing to start the bot over.
        logger.warning("Startup cleanup failed: %s", e)
    try:
        await purge_stale_subagent_conversations()
    except Exception as e:
        # Stale subagent rows are not worth refusing to start the bot over.
        logger.warning("Startup subagent cleanup failed: %s", e)
    try:
        await manager.recover_leftover_sandboxes()
    except Exception as e:
        logger.warning("Could not recover leftover sandbox containers: %s", e)
    await start_reaper()
    # The command menu is generated from the same table the handlers are
    # registered from (see commands.py), so the two cannot disagree.
    await application.bot.set_my_commands(bot_commands())


def _validate_config():
    if not config.API_TOKEN:
        raise ValueError("TELEGRAM_API_TOKEN environment variable is not set")
    if not config.OPENAI_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is not set")


async def post_stop(application: Application):
    stop_reaper()
    # The shared aiohttp session outlives any single request, so it needs
    # closing here: otherwise shutdown leaves its connector (and the
    # transport underneath) open for the lifetime of the process.
    #
    # PTB awaits post_stop unguarded, before its own shutdown(); an
    # exception escaping here would skip Bot/Updater shutdown and the
    # persistence flush, so a failed close must not escape.
    try:
        await http_client.aclose()
    except Exception:
        logger.warning('Could not close the HTTP session', exc_info=True)


def main():
    configure_logging()
    _validate_config()
    logger.info("Starting bot...")
    user_settings.DEFAULT_SYSTEM_PROMPT = read_file("./system_prompt") or 'You are a helpful assistant in a Telegram chat bot platform.'

    application = (
        ApplicationBuilder()
        .token(config.API_TOKEN)
        .post_init(post_init)
        .post_stop(post_stop)
        .concurrent_updates(True)
        .build()
    )
    application.bot_data.update({
        'allowed_ids': config.ALLOWED_IDS,
    })

    # Every handler declares its command with @command; commands.py imports
    # those modules so the declarations run and the menu is built from them.
    register_commands(application)
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), callback_adapter(text_message_handler)))
    application.add_handler(MessageHandler(filters.ATTACHMENT, callback_adapter(upload_handler)))

    application.run_polling()


if __name__ == '__main__':
    main()
