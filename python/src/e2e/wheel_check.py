"""左右の後輪が、それぞれ床を押せているかを確かめる（ROADMAP の M6）。

曲がる時の動力の配分（TURN_INNER_SLOWDOWN、TURN_OUTER_BOOST）を最大にして走行サーバーを起動し直し、
左だけ、右だけの順に短く前進させ、カメラの画像が動くかを見る。終わったら普段の設定で起動し直す。

2026-12-29 の車は、右だけなら動き、左だけでは出力100% でもまったく動かなかった。左が押せない車は、
舵をどちらへ切っても左へ曲がる。舵や MOTOR_BALANCE を直す前に、これを確かめる。

    uv run python -m src.e2e.wheel_check --i-understand-the-car-will-move
"""

import argparse
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Dict, List, Optional

import httpx
import numpy as np

from src.e2e.deploy.pi import resolve_host, resolve_pi_bin
from src.e2e.deploy.pi_server import ssh_command, start_script, stop_script
from src.e2e.m3_check import run_scenario, save_result
from src.models import REASON_TEXT, DriveDirection
from src.picarx_client.client import PicarxClient

SPEED = 60
STEER_DEG = 35  # 前輪の舵の上限。この舵で、外側は100%、内側はほぼ0になる
SECONDS = 1.5
ROUNDS = 2
CAMERA_START_S = 8.0  # カメラの最初の画像を待つ時間の上限
# 舵を切った時の揺れと、比べる前のコマがそろうまでの時間は数えない
SETTLE_S = 0.9
MIN_FRAMES = 6  # これより少ないコマでは判断しない（PC が忙しい時など）
# 画像の動きの、上側4分の1の値。動いた後にすぐ止まることがあるので、真ん中の値では見落とす。
# 実機（2026-12-29、30）では、押せる輪（7回）が 7.9px/s 以上、押せない輪（11回）が 1.5px/s 以下
MOVED_PX_S = 5.0
ONE_WHEEL = ("TURN_INNER_SLOWDOWN=250", "TURN_OUTER_BOOST=250")
SIDES = {"左": 1, "右": -1}  # 右へ切ると左が外側になり、左の後輪だけが回る


def image_motion(records: List[Dict]) -> float:
    flows = [r["motion"]["edge_flow_px_s"] for r in records if r["t"] > SETTLE_S]
    if len(flows) < MIN_FRAMES:
        raise RuntimeError(
            "画像が足りず、測れませんでした。PC の重い処理が終わってからやり直してください"
        )
    return round(float(np.percentile(flows, 75)), 1)


def judge(motion: Dict[str, List[float]]) -> List[str]:
    """輪ごとの画像の動きから、押せているかを答える"""
    pushes = {side: statistics.median(values) >= MOVED_PX_S for side, values in motion.items()}
    lines = [
        f"{side}の後輪だけ: {'車が動きました' if pushes[side] else '車が動きませんでした'}"
        f"（画像の動き {'、'.join(f'{v:.1f}' for v in values)} px/s）"
        for side, values in motion.items()
    ]
    weak = [side for side, ok in pushes.items() if not ok]
    if len(weak) == 2:
        lines.append(
            "どちらも床を押せていません。車が何かに当たっていないか、電池を確かめてください"
        )
    elif weak:
        side = weak[0]
        lines.append(
            f"{side}の後輪が床を押せていません。車は舵に関係なく{side}へ曲がります。"
            f"{side}の後輪が浮いていないか、タイヤが滑っていないか、軸で空回りしていないか、"
            "モーターの線が抜けかけていないかを見てください"
        )
    else:
        lines.append("左右とも床を押せています")
    return lines


def refusal(status) -> Optional[str]:
    """始めてはいけない理由。なければ None"""
    if status.emergency_stop or status.mode != "idle":
        return "車が使われているか、緊急停止しています"
    if not status.cliff.guard_enabled:
        return "段差の検知が切れています。普通に起動し直してから行ってください"
    if status.blocked.forward:
        return f"前に進めません（{status.blocked.forward}）"
    return None


def restart(host: str, pi_bin: str, settings=()) -> None:
    for script in (stop_script(pi_bin), start_script(pi_bin, False, settings)):
        done = subprocess.run(ssh_command(host, script), capture_output=True)
        if done.returncode != 0:
            raise RuntimeError(done.stderr.decode("utf-8", "replace").strip()[-400:])


@contextmanager
def camera_running(client):
    """カメラを先に動かしておく。起動し直した直後は最初の画像まで約1秒かかり、1回目が測れない"""
    stream = client.open_camera_stream().start()
    try:
        if stream.wait_for_frame(timeout=CAMERA_START_S) is None:
            raise RuntimeError(f"カメラの画像が届きません: {stream.last_error or '理由は不明'}")
        yield
    finally:
        stream.stop()


def measure(client, side: str) -> float:
    steer = SIDES[side]
    result = run_scenario(client, "forward", SPEED, steer * STEER_DEG, SECONDS)
    save_result(result, "wheel", f"{side}の後輪だけ")
    refused = result["summary"]["refused"]
    if refused:
        reason = REASON_TEXT.get(getattr(refused, "value", refused), refused)
        raise RuntimeError(
            f"途中で前に進めなくなりました（{reason}）。前を 1m ほど空けてやり直してください"
        )
    # 同じ輪で、少し短く下がって戻る
    client.steer_sync(steer * STEER_DEG)
    time.sleep(0.3)
    end = time.monotonic() + SECONDS * 0.8
    while time.monotonic() < end:
        client.move_sync(DriveDirection.BACKWARD, SPEED, ttl_ms=300)
        time.sleep(0.15)
    client.stop_sync()
    time.sleep(0.4)
    return image_motion(result["records"])


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Check that each rear wheel can push the car")
    parser.add_argument("--host", help="ssh destination (default: PICARX_SSH_HOST)")
    parser.add_argument("--pi_bin", help="picar-x-rust on the Pi")
    parser.add_argument("--i-understand-the-car-will-move", action="store_true")
    args = parser.parse_args(argv)
    if not args.i_understand_the_car_will_move:
        parser.error("車が前後に動きます。--i-understand-the-car-will-move が必要です")
    host, pi_bin = resolve_host(args.host), resolve_pi_bin(args.pi_bin)
    client = PicarxClient.for_command(timeout=3.0)
    try:
        reason = refusal(client.get_status_sync())
        if reason:
            print(f"中止: {reason}")
            return 1
        print("1輪ずつ回す設定で、走行サーバーを起動し直します")
        motion: Dict[str, List[float]] = {side: [] for side in SIDES}
        try:
            restart(host, pi_bin, ONE_WHEEL)
            if client.get_status_sync().calibration.turn_inner_slowdown != 250:
                raise RuntimeError("Pi の走行サーバーが古く、1輪ずつ回せません")
            client.calibrate_floor_sync()
            with camera_running(client):
                for _ in range(ROUNDS):
                    for side in SIDES:
                        motion[side].append(measure(client, side))
        finally:
            restart(host, pi_bin)
            print("\n普段の設定に戻しました")
    except (httpx.HTTPError, RuntimeError, AttributeError) as exc:
        print(f"中止: {exc}")
        return 1
    for line in judge(motion):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
