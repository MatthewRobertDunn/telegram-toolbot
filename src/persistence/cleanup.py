"""Startup database housekeeping.

``clean_up`` runs once at service startup (from ``chatbot.post_init``,
after the schemas are created) and deletes the stale rows nothing has
touched for a week: thread-scoped settings rows and stale subagent
conversations.
"""

import logging

from .settings_store import create_settings_store
from .conversation_store import purge_stale_subagents

logger = logging.getLogger(__name__)

# Rows in a (user, thread) group whose newest ``last_updated`` is older
# than this are deleted wholesale on the next startup.
STALE_THREAD_AGE_DAYS = 7
# Subagent conversations untouched for this long are pruned at startup too.
STALE_SUBAGENT_AGE_DAYS = 7


async def purge_stale_thread_rows(
        max_age_days: int = STALE_THREAD_AGE_DAYS) -> int:
    """Purge thread-scoped rows untouched for ``max_age_days``.

    See ``SettingsStore.purge_stale_threads`` for what counts as stale;
    unthreaded rows (the settings template and the global conversation)
    are never touched. Returns the number of rows deleted.
    """
    async with create_settings_store() as store:
        deleted = await store.purge_stale_threads(max_age_days)
    if deleted:
        logger.info('Startup cleanup: purged %d stale thread row(s) '
                    'older than %d day(s)', deleted, max_age_days)
    return deleted


async def purge_stale_subagent_conversations(
        max_age_days: int = STALE_SUBAGENT_AGE_DAYS) -> int:
    """Purge stale subagent conversations untouched for the cutoff.

    See ``ConversationStore.purge_stale_subagents`` for what counts as
    stale. Returns the number of rows deleted.
    """
    deleted = await purge_stale_subagents(max_age_days)
    if deleted:
        logger.info('Startup cleanup: purged %d stale subagent '
                    'conversation(s) older than %d day(s)',
                    deleted, max_age_days)
    return deleted


async def clean_up() -> None:
    """One startup housekeeping pass; each purge logs its own count."""
    await purge_stale_thread_rows()
    await purge_stale_subagent_conversations()
