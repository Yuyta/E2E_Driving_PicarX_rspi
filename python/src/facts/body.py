"""Pi から取る、今の車体の状態"""

from typing import Iterable, List, NamedTuple, Optional, Tuple

import httpx

from src.models import RobotStatus, SafetyEvent

RECENT_STOP_LIMIT = 3
# 期限切れは通常の走行でも起きるので、安全停止としては危険による停止だけを数える
REPORTED_STOP_REASONS = {
    "obstacle",
    "cliff",
    "distance_unknown",
    "floor_unknown",
    "battery_empty",
    "low_voltage",
    "overheated",
}


class BodyFacts(NamedTuple):
    """status が None なら、車体と通信できない"""

    status: Optional[RobotStatus]
    events: Tuple[SafetyEvent, ...] = ()


async def read_status(client) -> Optional[RobotStatus]:
    """今の状態。取得できなければ None（会話は止めない）"""
    try:
        return await client.get_status()
    except (httpx.HTTPError, ValueError):
        return None


async def read_body(client) -> BodyFacts:
    """今の状態と安全イベント。イベントだけ取れない時は、イベントを空にする"""
    status = await read_status(client)
    if status is None:
        return BodyFacts(None)
    try:
        events = tuple((await client.get_events()).events)
    except (httpx.HTTPError, ValueError):
        events = ()
    return BodyFacts(status, events)


def recent_stop_reasons(events: Iterable[SafetyEvent]) -> List[str]:
    """危険で自動停止した理由を、新しいものから RECENT_STOP_LIMIT 件まで（古い順に並べて）返す"""
    stops = [
        event.reason
        for event in events
        if event.kind == "reflex_stop" and event.reason in REPORTED_STOP_REASONS
    ]
    return stops[-RECENT_STOP_LIMIT:]
