import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from chat_update_context import SubagentContext
from tool_registry import BOTH, agent_tool

logger = logging.getLogger(__name__)


@agent_tool(
    scope=BOTH,
    description=("Get current date and time in the user's timezone (set via "
                 "/timezone, default UTC). Returns ISO 8601 timestamp with "
                 "UTC offset, weekday and timezone name."))
async def get_current_datetime(ctx: SubagentContext) -> str:
    try:
        tz_name = ctx.settings.timezone
    except Exception:
        tz_name = "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except (ValueError, ZoneInfoNotFoundError):
        logger.warning("Unknown timezone '%s', falling back to UTC", tz_name)
        tz_name = "UTC"
        tz = timezone.utc
    now = datetime.now(tz)
    return f"{now.isoformat()} ({now.strftime('%A')}, {tz_name})"
