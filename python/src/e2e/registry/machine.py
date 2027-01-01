"""機体の構成表から、使える機能と必要な安全の設定を組み立てる（ROADMAP の M10）

機能が使えるかを部品の有無で決め、使えない時は足りない部品を理由にする。部品を足す前に、
構成表を書き換えて「何ができるようになるか」を確かめられる。

- 安全の設定は、部品が足りない時に**厳しい側**へ倒す。前の距離を測れなければ前進させず、
  床を見られなければ落ちる所での走行を許さない
- これは設計と確認のための表で、走行中の安全は Pi の走行サーバーが自分の値で守る。表の値が
  走行サーバーと同じことは `tests/test_e2e_machine.py` が Rust のソースと比べて確かめる

使い方:
    uv run python -m src.e2e.registry.machine
    uv run python -m src.e2e.registry.machine --file 別の構成.toml --json
"""

import argparse
import json
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.e2e.registry.machines import check_id

MACHINE_FILE = Path(__file__).resolve().parents[3] / "configs" / "machine.toml"
DRIVE_KINDS = ("ackermann", "differential")
FACINGS = {
    "distance": ("front", "rear"),
    "floor": ("down",),
    "gyro": ("inside",),
    "battery": ("inside",),
    "wheels": ("inside",),  # 車輪の回転
}


class MachineError(ValueError):
    """構成表が正しくない"""


@dataclass(frozen=True)
class Sensor:
    kind: str
    facing: str
    model: str = ""
    stop_cm: Optional[float] = None


@dataclass(frozen=True)
class Machine:
    id: str
    name: str
    adapter: str  # 動かす窓口（src/robot）。空なら、まだ動かせない
    drive_kind: str
    min_moving_speed: int
    cruise_speed: int
    max_speed: int
    max_steer_deg: int
    camera_facing: Optional[str]
    pan_deg: int
    sensors: Tuple[Sensor, ...]
    speaker: bool
    microphone: bool
    # 測る時に使う寸法。分からなければ None で、それが要る測り方を使わない
    track_cm: Optional[float] = None  # 左右の車輪の間隔
    hfov_deg: Optional[float] = None  # カメラの水平画角

    def sensor(self, kind: str, facing: Optional[str] = None) -> Optional[Sensor]:
        return next(
            (s for s in self.sensors if s.kind == kind and facing in (None, s.facing)), None
        )


def _number(table: Dict[str, Any], key: str, low: float, high: float) -> Any:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MachineError(f"{key} に数を書いてください")
    if not low <= value <= high:
        raise MachineError(f"{key} は {low}〜{high} にしてください: {value}")
    return value


def parse(data: Dict[str, Any]) -> Machine:
    drive = data.get("drive") or {}
    if drive.get("kind") not in DRIVE_KINDS:
        raise MachineError(f"drive.kind は {' / '.join(DRIVE_KINDS)} のどれかです")
    max_speed = _number(drive, "max_speed", 1, 100)
    cruise = _number(drive, "cruise_speed", 1, max_speed)
    slowest = _number(drive, "min_moving_speed", 0, cruise)
    sensors = []
    for raw in data.get("sensors") or []:
        kind, facing = raw.get("kind"), raw.get("facing")
        if facing not in FACINGS.get(kind, ()):
            raise MachineError(f"センサーの種類と向きが正しくありません: {kind} / {facing}")
        stop_cm = None
        if kind == "distance":
            stop_cm = float(_number(raw, "stop_cm", 1, 300))
        sensors.append(Sensor(kind, facing, str(raw.get("model") or ""), stop_cm))
    try:
        machine_id = check_id(data.get("id") or "")
    except ValueError as exc:
        raise MachineError(str(exc)) from exc
    camera = data.get("camera") or {}
    audio = data.get("audio") or {}
    return Machine(
        id=machine_id,
        name=str(data.get("name") or "名前なし"),
        adapter=str(data.get("adapter") or ""),
        drive_kind=drive["kind"],
        min_moving_speed=slowest,
        cruise_speed=cruise,
        max_speed=max_speed,
        max_steer_deg=_number(drive, "max_steer_deg", 0, 90),
        camera_facing=camera.get("facing"),
        pan_deg=_number(camera, "pan_deg", 0, 180) if camera else 0,
        sensors=tuple(sensors),
        speaker=audio.get("speaker") is True,
        microphone=audio.get("microphone") is True,
        track_cm=_number(drive, "track_cm", 1, 200) if "track_cm" in drive else None,
        hfov_deg=_number(camera, "hfov_deg", 10, 170) if "hfov_deg" in camera else None,
    )


def load(path: Path = MACHINE_FILE) -> Machine:
    try:
        return parse(tomllib.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MachineError(f"構成表を読めません: {exc}") from exc


@dataclass(frozen=True)
class Capability:
    name: str
    title: str
    missing: Tuple[str, ...] = ()  # 足りない部品。空なら使える

    @property
    def available(self) -> bool:
        return not self.missing


def capabilities(machine: Machine) -> List[Capability]:
    front = ("前向きの距離センサー", machine.sensor("distance", "front"))
    rear = ("後ろ向きの距離センサー", machine.sensor("distance", "rear"))
    gyro = ("ジャイロ", machine.sensor("gyro"))
    battery = ("電池の電圧の計測", machine.sensor("battery"))
    camera = ("前向きのカメラ", machine.camera_facing == "front")
    pan = ("左右に振れるカメラ", machine.camera_facing and machine.pan_deg > 0)
    spin = ("左右の車輪の差で回る足回り", machine.drive_kind == "differential")
    table = (
        ("forward", "前進", (front,)),
        ("reverse_on_path", "通った跡に沿った短い後退", ()),
        ("reverse", "後ろを確かめながらの後退", (rear,)),
        ("spin", "その場での回転", (spin,)),
        ("self_drive", "カメラでの自律走行", (front, camera)),
        ("look", "前を見て答える", (camera,)),
        ("look_around", "止まったまま左右を見回す", (pan,)),
        ("heading", "向きの計測と、まっすぐ走る補正", (gyro,)),
        ("battery_guard", "電池が減った時の停止と知らせ", (battery,)),
        ("speak", "車から話す", (("スピーカー", machine.speaker),)),
        ("listen", "車で声を聞く", (("車載マイク", machine.microphone),)),
    )
    return [
        Capability(name, title, tuple(part for part, present in parts if not present))
        for name, title, parts in table
    ]


@dataclass(frozen=True)
class SafetyPlan:
    """この機体で必要な安全の設定"""

    forward_allowed: bool
    stop_cm: Optional[float]
    cliff_guard: bool  # 段差で止まれる
    high_places_allowed: bool  # 机の上など、落ちる所で走ってよい
    reverse: str  # guarded: 測りながら / path_only: 通った跡だけ
    max_speed: int
    max_steer_deg: int
    needs_person: Tuple[str, ...]  # 人が代わりに守ること


def safety_plan(machine: Machine) -> SafetyPlan:
    front = machine.sensor("distance", "front")
    floor = machine.sensor("floor") is not None
    person = []
    if front is None:
        person.append("前の障害物を測れないので、前進させない")
    if not floor:
        person.append("段差を見られないので、机の上や階段の近くで走らせない")
    if machine.sensor("distance", "rear") is None:
        person.append("後ろを測れないので、後退する先に人や物がないか見る")
    if machine.sensor("battery") is None:
        person.append("電池の残りを測れないので、使う前に確かめる")
    return SafetyPlan(
        forward_allowed=front is not None,
        stop_cm=front.stop_cm if front else None,
        cliff_guard=floor,
        high_places_allowed=floor,
        reverse="guarded" if machine.sensor("distance", "rear") else "path_only",
        max_speed=machine.max_speed if front else 0,
        max_steer_deg=machine.max_steer_deg,
        needs_person=tuple(person),
    )


def format_machine(machine: Machine) -> str:
    plan = safety_plan(machine)
    lines = [f"{machine.name}", "", "使える機能:"]
    skills = capabilities(machine)
    lines += [f"  {c.title}" for c in skills if c.available]
    lines += ["", "使えない機能:"]
    lines += [f"  {c.title}（足りない物: {'、'.join(c.missing)}）" for c in skills if c.missing]
    lines += ["", "安全の設定:"]
    if plan.forward_allowed:
        lines.append(f"  前の {plan.stop_cm:g}cm で止まる。速度は {plan.max_speed}% まで")
    lines.append(f"  段差で止まる: {'はい' if plan.cliff_guard else 'いいえ'}")
    lines.append(
        "  後退: " + ("後ろを測りながら" if plan.reverse == "guarded" else "通った跡に沿って短く")
    )
    lines += ["", "人が守ること:"]
    lines += [f"  {text}" for text in plan.needs_person] or ["  なし"]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="What this machine can do, from its parts (M10)")
    parser.add_argument("--file", default=str(MACHINE_FILE), help="Machine table (TOML)")
    parser.add_argument("--id", help="Registered or simulated machine, instead of --file")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        if args.id:
            from src.e2e.registry.connect import load_machine  # connect がここを読むので、後で読む

            machine = load_machine(args.id)
        else:
            machine = load(Path(args.file))
    except (MachineError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.json:
        result = {
            "machine": asdict(machine),
            "capabilities": [
                {**asdict(c), "available": c.available} for c in capabilities(machine)
            ],
            "safety": asdict(safety_plan(machine)),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_machine(machine))
    return 0


if __name__ == "__main__":
    sys.exit(main())
