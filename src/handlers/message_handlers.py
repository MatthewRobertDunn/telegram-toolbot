from chat_update_context import ChatUpdateContext
from handlers.middleware import handler
from handlers.generation_queue import submit_generation


def stop_generation(ctx: ChatUpdateContext) -> bool:
    task = ctx.generation_task
    if task is None or task.done():
        ctx.generation_task = None
        return False
    task.cancel()
    ctx.generation_task = None
    return True


@handler
async def text_message_handler(ctx: ChatUpdateContext):
    text = ctx.message.text or ctx.message.caption
    if not text:
        return

    # The bot is private-chat only: group and supergroup messages are
    # ignored. Forum topics (message_thread_id) in a private chat still
    # work, since those are a first-class feature, not group chatter.
    await submit_generation(ctx, text,
                            telegram_message_id=ctx.message.message_id)
