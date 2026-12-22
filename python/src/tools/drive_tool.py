"""会話の AI が車を動かすツール。

AI が選べるのは向きと量だけにする（ROADMAP の設計原則3）。速さ、時間、角度は、ここで決めた値しか
使わない。前は速さ100で5秒まで選べた。細い脚や布は超音波に映らず、床では段差の検知も切っているので、
Pi が止められないことがある（2026-12-23）。

曲がりながら走る時は、走り終わったらここで舵を戻す。AI に舵の操作を任せると、Gemini は戻すのを
忘れ、次の「前に進んで」で曲がった（2026-12-23、2問中2問）。
"""

import asyncio
from typing import Literal

from langchain_core.tools import tool

from src.models import DRIVE_SPEED, DriveDirection
from src.picarx_client.client import PicarxClient
from src.tools.errors import describe_error

Amount = Literal["少し", "普通"]
Side = Literal["左", "右", "まっすぐ"]
Turn = Literal["そのまま", "左", "右"]
DRIVE_MS = {"少し": 500, "普通": 1000}
STEER_DEG = {"左": -30, "右": 30, "まっすぐ": 0}

_client = PicarxClient()


async def _drive(direction: DriveDirection, label: str, amount: Amount, turn: Turn) -> str:
    try:
        if turn == "そのまま":
            ok = await _client.move(direction, DRIVE_SPEED, ttl_ms=DRIVE_MS[amount])
            return f"{label}成功 ({amount})" if ok else f"{label}失敗"
        if not await _client.steer(angle=STEER_DEG[turn]):
            return f"{label}失敗"
        try:
            ok = await _client.move(direction, DRIVE_SPEED, ttl_ms=DRIVE_MS[amount])
            if ok:
                await asyncio.sleep(DRIVE_MS[amount] / 1000)
        finally:
            # 走れなかった時も、舵を切ったままにしない
            await _client.steer(angle=0)
        return f"{label}成功 ({amount}、{turn}へ曲がりながら。舵は戻した)" if ok else f"{label}失敗"
    except Exception as e:
        return f"{label}エラー: {describe_error(e)}"


@tool
async def drive_forward(amount: Amount = "普通", turn: Turn = "そのまま") -> str:
    """PiCar-Xを前進させます。amountは走る量で、「少し」「ちょっと」と頼まれたら"少し"、それ以外は"普通"です。
    「曲がりながら進んで」のように両方を頼まれた時だけ、turnに"左"か"右"を入れます（舵は自動で戻ります）。
    「右に曲がって」だけなら、これは使わず steer_wheels を使います。"""
    return await _drive(DriveDirection.FORWARD, "前進", amount, turn)


@tool
async def drive_backward(amount: Amount = "普通", turn: Turn = "そのまま") -> str:
    """PiCar-Xを後退させます。amountは走る量で、「少し」「ちょっと」と頼まれたら"少し"、それ以外は"普通"です。
    「曲がりながら下がって」のように両方を頼まれた時だけ、turnに"左"か"右"を入れます（舵は自動で戻ります）。
    「右に曲がって」だけなら、これは使わず steer_wheels を使います。"""
    return await _drive(DriveDirection.BACKWARD, "後退", amount, turn)


@tool
async def steer_wheels(side: Side) -> str:
    """走らずに前輪の向きだけを変えます。sideは"左"、"右"、"まっすぐ"のどれかです。"まっすぐ"で直進に戻ります。"""
    try:
        ok = await _client.steer(angle=STEER_DEG[side])
        return f"ステアリング設定完了: {side}" if ok else "ステアリング設定失敗"
    except Exception as e:
        return f"ステアリングエラー: {describe_error(e)}"


@tool
async def stop_moving() -> str:
    """PiCar-Xの走行を停止します。"""
    try:
        ok = await _client.stop()
        return "停止完了" if ok else "停止失敗"
    except Exception as e:
        return f"停止エラー: {describe_error(e)}"
