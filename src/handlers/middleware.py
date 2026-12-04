import asyncio
import functools
import logging

from agent_context import AgentContext
from persistence.settings_store import save_settings

logger = logging.getLogger(__name__)


def handler(func):
    """Authorize, then run the command behind an error boundary.

    The allowlist check stays outside the boundary, which wraps only the
    command: a crash in a handler is logged and answered with a terse
    message instead of vanishing into PTB's update loop, where the user
    would simply see nothing happen.
    """

    @functools.wraps(func)
    async def wrapper(ctx: AgentContext):
        user_id = ctx.user_id
        allowed = ctx.context.bot_data.get('allowed_ids', [])
        if allowed and user_id not in allowed:
            await ctx.messaging.send_message(
                f'You are not authorized to use this chatbot. Your user ID is {user_id}.')
            return
        try:
            return await func(ctx)
        except asyncio.CancelledError:
            # /stop and shutdown cancel real work: that is a control
            # signal, not a failure, so it reaches the caller untouched.
            raise
        except Exception:
            label = ctx.command_name or 'update'
            logger.error('Command /%s failed for user %d', label, user_id,
                         exc_info=True)
            try:
                await ctx.messaging.send_message(
                    f'Something went wrong running /{label}. '
                    'The error has been logged.')
            except Exception:
                # The user still deserves the log even if delivery of the
                # failure notice itself blew up.
                logger.error('Could not report the failure to user %d',
                             user_id, exc_info=True)
            return None
    return wrapper


def settings(func):
    """Persist the user's settings after the command changed them.

    Unthreaded ('all' category) runs write the shared template row;
    threaded chats persist only their own row. The shared-template
    invariant itself is maintained by the ``AgentContext.settings``
    setter.
    """

    @functools.wraps(func)
    async def wrapper(ctx: AgentContext):
        result = await func(ctx)
        if ctx.message_thread_id is None:
            await save_settings(ctx.user_id, None, ctx.settings)
        else:
            await save_settings(
                ctx.user_id, ctx.message_thread_id, ctx.settings)
        return result
    return wrapper
