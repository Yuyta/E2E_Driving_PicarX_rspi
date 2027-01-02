"""会話・手動操作の画面に出す言葉（人が読んで、次に何をすればよいか分かる形にする）"""

import html
from typing import Optional

import httpx

from src.i18n import tr
from src.models import REASON_TEXT, RobotStatus

ROBOT = "PiCar-X"
YOU = tr("あなた")
CHECKING = tr("車を確認しています…")
DISCONNECTED = tr("車とつながっていません")
EMERGENCY = tr("緊急停止中（解除が必要）")
READY = tr("走れます（安全の見張りが有効）")
OBSTACLE = tr("注意: 障害物が近い")
UNREACHABLE = tr("車とつながりません。車の電源と Wi-Fi を確かめてください")


def chat_html(speaker: str, text: str) -> str:
    """会話の1行。文字は書かれたとおりに出し（HTML として読まない）、改行を残す"""
    return f"<b>{html.escape(speaker)}:</b> {html.escape(text).replace(chr(10), '<br>')}"


def note_html(text: str) -> str:
    """会話の途中に出す、薄い字のお知らせ"""
    return f"<i>{html.escape(tr(text))}</i>"


def error_html(text: str) -> str:
    return f"<b>[{tr('エラー')}]</b> {html.escape(tr(text))}"


def explain(error: Exception) -> str:
    """車との通信の失敗を、理由と次の行動が分かる言葉にする"""
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json()
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        reason = REASON_TEXT.get(body.get("reason"))
        return (
            (reason and tr(reason))
            or body.get("message")
            or tr(f"車が受け付けませんでした（{error}）")
        )
    if isinstance(error, httpx.TransportError):
        return UNREACHABLE
    return tr(str(error)) or type(error).__name__


def safety_state(status: Optional[RobotStatus]) -> tuple[str, str]:
    """上の帯に出す（言葉, 色）。車の状態が分からない時は、安全とは言わない"""
    if status is None:
        return DISCONNECTED, "warn"
    if status.emergency_stop:
        return EMERGENCY, "bad"
    reason = status.blocked.forward
    if reason is None:
        return READY, "good"
    if reason.value == "obstacle":
        return OBSTACLE, "warn"
    return tr(f"前進できません: {REASON_TEXT.get(reason.value, reason.value)}"), "warn"


def distance_text(status: Optional[RobotStatus]) -> str:
    if status is None or status.sensors.distance.cm is None:
        return tr("不明")
    distance = status.sensors.distance
    return tr("遠い") if distance.far else f"{distance.cm:.0f} cm"


def floor_text(status: Optional[RobotStatus]) -> str:
    if status is None or status.sensors.floor.values is None:
        return tr("不明")
    cliff = status.sensors.floor.cliff
    if cliff is None:
        return tr("未校正")
    return tr("段差あり") if any(cliff) else tr("平ら")


def battery_text(status: Optional[RobotStatus]) -> str:
    battery = status.sensors.battery if status else None
    if battery is None or battery.voltage is None:
        return tr("不明")
    percent = tr(f"{battery.percent}%・") if battery.percent is not None else ""
    return f"{percent}{battery.voltage:.1f} V"
