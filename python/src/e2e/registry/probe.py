"""つながった機体を調べて、構成表の下書きを作る（ROADMAP の M10）

自動で調べられる物は人に聞かない。分からない所だけを最後に示し、`--set` で答えてもらう。
どの値も、何で決まったかを一緒に残す。

- 自動: 機体から読んだ（カメラ、音の部品、I2C のジャイロ、走行サーバーが読めている値）
- キット: 市販のキット（`configs/kits/`）と分かったので、その決まった値を入れた
- 安全側: 分からないので、遅く短い値を入れた。校正で測ったら置き換える
- 人: `--set` で答えてもらった

調べる間、車は動かさず、機体に何も書かない。足回りの種類は、動かさないと分からないので、
キットでもなければ人に聞く。

使い方:
    uv run python -m src.e2e.registry.probe                 # 調べて見せるだけ
    uv run python -m src.e2e.registry.probe --save          # 登録する（部品が増えていれば版も足す）
    uv run python -m src.e2e.registry.probe --save --id rover --set drive.kind=differential
"""

import argparse
import json
import subprocess
import sys
import tomllib
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from src.e2e.deploy.pi import resolve_host
from src.e2e.registry import body, machines
from src.e2e.registry.machine import FACINGS, MachineError, load, parse

KITS = machines.CONFIGS / "kits"
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ForwardX11=no"]
TIMEOUT_S = 60
AUTO, KIT, SAFE, PERSON = "自動", "キット", "安全側", "人"
# 走行サーバー（rust/src/gyro/mpu6050.rs）が読める型番。0x68 は時計の部品（DS3231）も使うので、
# 番地だけでは決めない
GYROS = {0x68: "MPU-6050", 0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255"}
GYRO_ADDRESS = 0x68
# 分からない機体の初めの値。弱く短く動かして測り、校正で置き換える
SAFE_DRIVE = {"min_moving_speed": 0, "cruise_speed": 20, "max_speed": 30, "max_steer_deg": 0}
SAFE_STOP_CM = 50.0
TITLES = {
    "distance": "距離センサー",
    "floor": "床のセンサー",
    "gyro": "ジャイロ",
    "battery": "電池の電圧の計測",
    "wheels": "車輪の回転の計測",
}

# 機体の上で動かす。読むだけで、どこにも書かない。製造番号はハッシュにしてから返す
REMOTE = r"""
import glob, hashlib, json, os, re, subprocess
def run(*cmd):
    for name in (cmd[0], "/usr/sbin/" + cmd[0]):
        try:
            done = subprocess.run([name, *cmd[1:]], capture_output=True, text=True, timeout=15)
            return done.stdout
        except (OSError, subprocess.SubprocessError):
            pass
    return None
def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace").strip("\0\n ")
    except OSError:
        return ""
serial = read("/proc/device-tree/serial-number") or read("/etc/machine-id")
number = hashlib.sha256(("machine:" + serial).encode()).hexdigest()[:16] if serial else ""
found = {"computer": read("/proc/device-tree/model"), "hardware": number}
scan = run("i2cdetect", "-y", "1")
found["i2c"] = None if scan is None else sorted(
    int(row.split(":")[0], 16) + i
    for row in scan.splitlines()[1:] if ":" in row
    for i in range(16)
    if re.fullmatch(r"[0-9a-f]{2}|UU", row.split(":", 1)[1][1 + 3 * i:3 + 3 * i]))
found["who"] = None
if 0x68 in (found["i2c"] or []):
    try:
        from smbus2 import SMBus
        with SMBus(1) as bus:
            found["who"] = bus.read_byte_data(0x68, 0x75)
    except Exception:
        pass
cameras = run("rpicam-hello", "--list-cameras") or run("libcamera-hello", "--list-cameras") or ""
found["cameras"] = re.findall(r"^\d+ : (\S+)", cameras, re.M)
def sound(text):
    names = re.findall(r"^card \d+: .*?\[(.*?)\]", text or "", re.M)
    return [name for name in names if "hdmi" not in name]
found["capture"], found["playback"] = sound(run("arecord", "-l")), sound(run("aplay", "-l"))
found["files"] = [p for p in FILES if os.path.exists(p)]
print("PROBE" + json.dumps(found))
"""


class ProbeError(RuntimeError):
    """機体を調べられない"""


def load_kits(folder: Path = KITS) -> List[Dict[str, Any]]:
    return [tomllib.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.toml"))]


def look(host: str, kits: List[Dict[str, Any]], run=subprocess.run) -> Dict[str, Any]:
    """機体に付いている物を読む（ssh）"""
    files = [k["match"]["file"] for k in kits if "file" in k["match"]]
    script = f"FILES = {files!r}\n{REMOTE}"
    try:
        result = run(
            ["ssh", *SSH_OPTIONS, host, "python3 -"],
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProbeError(f"機体を調べられません: {type(exc).__name__}") from exc
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("PROBE"):
            return json.loads(line.removeprefix("PROBE"))
    raise ProbeError("機体を調べられません。電源と ssh の接続を確かめてください")


def working_sensors() -> Optional[Dict[str, bool]]:
    """走行サーバーが値を読めているか。動いていなければ None"""
    from src.picarx_client.client import PicarxClient

    try:
        status = PicarxClient(timeout=3.0).get_status_sync()
    except (httpx.HTTPError, ValueError):
        return None
    sensors = status.sensors
    return {
        "distance": sensors.distance.cm is not None or sensors.distance.far,
        "floor": sensors.floor.values is not None,
        "battery": sensors.battery.voltage is not None,
    }


def parts_note(status: Any, machine_id: Optional[str] = None) -> Optional[str]:
    """動いている機体の様子（`/api/status`）が、登録した部品と違えば、その説明

    つなぐたびに見るので、ssh では調べない。距離、床、電池は、読めなければ機体が走行を断って
    理由を出すので、ここでは見ない
    """
    present = getattr(getattr(status, "gyro", None), "present", None)
    if present is None:
        return None
    try:
        machine = load(machines.machine_file(machine_id or machines.current()))
    except ValueError as exc:  # MachineError も含む
        return f"機体の構成表を読めません: {exc}"
    registered = machine.sensor("gyro") is not None
    if present == registered:
        return None
    if present:
        return "ジャイロが増えています。「つないだ機体を調べる」に --save を付けて登録してください"
    return "登録してあるジャイロが見つかりません。配線を確かめ、走行サーバーを起動し直してください"


def match_kit(seen: Dict[str, Any], kits: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for kit in kits:
        rule = kit["match"]
        parts = set(rule.get("i2c", [])) <= set(seen.get("i2c") or [])
        if parts and rule.get("file") in [None, *seen.get("files", [])]:
            return kit
    return None


@dataclass
class Draft:
    table: Dict[str, Any]
    sources: Dict[str, str] = field(default_factory=dict)
    questions: List[str] = field(default_factory=list)  # 答えがないと登録できない
    notes: List[str] = field(default_factory=list)  # 登録はできるが、確かめてほしい


def make_draft(
    seen: Dict[str, Any],
    working: Optional[Dict[str, bool]],
    kit: Optional[Dict[str, Any]],
    answers: Optional[Dict[str, Any]] = None,
) -> Draft:
    answers = dict(answers or {})
    draft = Draft({"sensors": []})
    table, sources = draft.table, draft.sources

    def put(key: str, value: Any, source: str) -> None:
        if key in answers:
            value, source = answers.pop(key), PERSON
        *parents, last = key.split(".")
        target = table
        for name in parents:
            target = target.setdefault(name, {})
        target[last] = value
        sources[key] = source

    if kit:
        put("id", kit["id"], KIT)
        put("name", kit["name"], KIT)
        put("adapter", kit["adapter"], KIT)
    else:
        put("id", "", SAFE)
        put("name", table["id"] or "名前なし", SAFE)
        put("adapter", "", SAFE)
        draft.notes.append(
            "この機体を動かす窓口（src/robot）がまだないので、登録しても動かせません"
        )
        if not table["id"]:
            draft.questions.append("機体の名前（英小文字、数字、-）: --id <名前>")

    for key, safe in SAFE_DRIVE.items():
        put(f"drive.{key}", kit["drive"][key] if kit else safe, KIT if kit else SAFE)
    put("drive.kind", kit["drive"]["kind"] if kit else None, KIT if kit else SAFE)
    if table["drive"]["kind"] is None:
        draft.questions.append(
            "足回り（前輪で舵を切るなら ackermann、左右の車輪の差で曲がるなら differential）: "
            "--set drive.kind=<種類>"
        )

    if seen.get("cameras"):
        camera = (kit or {}).get("camera")
        put("camera.facing", camera["facing"] if camera else "front", KIT if camera else SAFE)
        put("camera.pan_deg", camera["pan_deg"] if camera else 0, KIT if camera else SAFE)
        if camera and "hfov_deg" in camera:
            put("camera.hfov_deg", camera["hfov_deg"], KIT)
        sources["camera"] = AUTO
        if not camera:
            draft.notes.append("カメラは前向きとみなしました。違えば --set camera.facing=rear")
    elif (kit or {}).get("camera"):
        draft.notes.append("カメラが見つかりません。キットには付いているはずです")

    _add_sensors(draft, seen, working, kit)

    speaker = bool(seen.get("playback"))
    put("audio.speaker", speaker, AUTO)
    put("audio.microphone", bool(seen.get("capture")), AUTO)
    if speaker:
        draft.notes.append("スピーカーは、音を出す回路までを確かめました。鳴るかは分かりません")
    if answers:
        raise ProbeError(f"--set の名前が正しくありません: {', '.join(sorted(answers))}")
    return draft


def _add_sensors(draft: Draft, seen, working, kit) -> None:
    def add(sensor: Dict[str, Any], source: str) -> None:
        draft.table["sensors"].append(sensor)
        draft.sources[f"sensors.{sensor['kind']}"] = source

    expected = {s["kind"]: s for s in (kit or {}).get("sensors", [])}
    for kind in ("distance", "floor", "battery"):
        title = TITLES[kind]
        if working is None:
            if kind in expected:
                add(deepcopy(expected[kind]), KIT)
                draft.notes.append(
                    f"{title}は、走行サーバーが止まっているので、動くかを確かめていません"
                )
        elif working[kind]:
            sensor = deepcopy(expected.get(kind)) or {"kind": kind, "facing": FACINGS[kind][0]}
            if kind == "distance":
                sensor.setdefault("stop_cm", SAFE_STOP_CM)
            add(sensor, AUTO)
        elif kind in expected:
            draft.notes.append(f"{title}の値が読めません。配線を確かめてください")

    if GYRO_ADDRESS in (seen.get("i2c") or []):
        model = GYROS.get(seen.get("who"))
        if model:
            add({"kind": "gyro", "facing": "inside", "model": f"{model}（I2C の 0x68）"}, AUTO)
        else:
            draft.notes.append("I2C の 0x68 に部品がありますが、ジャイロか分かりません")
    if seen.get("i2c") is None:
        draft.notes.append("I2C を調べられません（i2cdetect がないか、使えない）")


def differences(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    """登録してある構成表との違い（増えた部品、見つからない部品、違う値）。型番の書き方は比べない"""

    def parts(table):
        found = {(s["kind"], s["facing"]) for s in table.get("sensors", [])}
        found |= {("camera", table["camera"]["facing"])} if table.get("camera") else set()
        return found | {(k, "") for k, on in table.get("audio", {}).items() if on}

    def values(table):
        found = {f"drive.{k}": v for k, v in table["drive"].items()}
        found |= {f"camera.{k}": v for k, v in (table.get("camera") or {}).items()}
        return found | {
            f"{s['kind']}.stop_cm": s["stop_cm"] for s in table["sensors"] if "stop_cm" in s
        }

    def name(part):
        return " ".join(filter(None, part))

    a, b, x, y = parts(old), parts(new), values(old), values(new)
    changed = [f"{k}: 登録 {x[k]}、今 {y[k]}" for k in sorted(x.keys() & y.keys()) if x[k] != y[k]]
    return sorted(map(name, b - a)), sorted(map(name, a - b)), changed


def _toml(draft: Draft) -> str:
    table, sources = draft.table, draft.sources
    lines = ["# 機体の構成表。src.e2e.registry.probe が作った（右は、何で決まった値か）", ""]
    lines += [
        f"{k} = {json.dumps(table[k], ensure_ascii=False)}" for k in ("id", "name", "adapter")
    ]
    for section in ("drive", "camera", "audio"):
        if section in table:
            lines += ["", f"[{section}]"]
            for key, value in table[section].items():
                source = sources[f"{section}.{key}"]
                lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}  # {source}")
    for sensor in table["sensors"]:
        lines += ["", f"[[sensors]]  # {sources['sensors.' + sensor['kind']]}"]
        lines += [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in sensor.items()]
    return "\n".join(lines) + "\n"


def equipment(table: Dict[str, Any]) -> List[str]:
    names = ["カメラ"] if table.get("camera") else []
    names += [s.get("model") or TITLES[s["kind"]] for s in table["sensors"]]
    titles = {"speaker": "スピーカー", "microphone": "マイク"}
    return names + [titles[k] for k, on in table.get("audio", {}).items() if on]


def free_id(wanted: str) -> str:
    """同じキットの2台目なら、後ろに番号を付ける"""
    taken = {entry["machine"] for entry in machines.load_known()}
    number, name = 2, wanted
    while name in taken:
        name, number = f"{wanted}-{number}", number + 1
    return name


def register(draft: Draft, seen: Dict[str, Any], host: str) -> List[str]:
    """登録し、したことを返す。今ある構成表は、部品が増えた分を末尾に足すだけで、書き換えない"""
    if draft.questions:
        raise ProbeError("まだ分からない所があります:\n  " + "\n  ".join(draft.questions))
    if not seen.get("hardware"):
        raise ProbeError("機体を見分ける番号を読めないので、登録できません")
    try:
        parse(draft.table)
    except MachineError as exc:
        raise ProbeError(str(exc)) from exc
    machine_id = draft.table["id"]
    file, body_file = machines.machine_file(machine_id), machines.body_file(machine_id)
    done = []
    if not file.is_file():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(_toml(draft), encoding="utf-8")
        body.add_version(body_file, "b1", "登録した時", equipment=equipment(draft.table))
        done += [f"新しい機体 {machine_id} を登録しました", "車体の版 b1 を作りました"]
    else:
        old = tomllib.loads(file.read_text(encoding="utf-8"))
        added, missing, changed = differences(old, draft.table)
        if missing:
            # 外したのか、壊れたか抜けたのかは、機体からは分からない
            raise ProbeError(
                f"登録してある部品が見つかりません: {', '.join(missing)}。配線を確かめてください。"
                f"外したのなら、{file.name} から消してください"
            )
        if changed:
            raise ProbeError(f"登録してある値と違います: {'、'.join(changed)}")
        new = [s for s in draft.table["sensors"] if f"{s['kind']} {s['facing']}" in added]
        if len(new) != len(added):
            raise ProbeError(f"{', '.join(added)} が増えました。{file.name} に書いてください")
        if new:
            done += _add_parts(file, body_file, new)
    machines.remember(machine_id, seen["hardware"], host)
    done.append(f"この接続先を {machine_id} として覚えました")
    return done


def _add_parts(file: Path, body_file: Path, sensors: List[Dict[str, Any]]) -> List[str]:
    versions = body.load_versions(body_file)
    last = versions[-1] if versions else {"equipment": [], "calibration": {}}
    names = [s.get("model") or TITLES[s["kind"]] for s in sensors]
    used = {v["id"] for v in versions}
    number = len(versions) + 1
    while f"b{number}" in used:
        number += 1
    text = file.read_text(encoding="utf-8").rstrip("\n")
    for sensor in sensors:
        text += "\n\n[[sensors]]\n" + "\n".join(
            f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in sensor.items()
        )
    parse(tomllib.loads(text))
    version = body.add_version(
        body_file,
        f"b{number}",
        f"{'、'.join(names)}を追加",
        equipment=[*last["equipment"], *names],
        calibration=last["calibration"],
        notes="つないだ時に自動で見つけた。校正の値は前の版の写しで、測り直していない",
    )
    file.write_text(text + "\n", encoding="utf-8")
    return [f"構成表に {'、'.join(names)} を足しました", f"車体の版 {version['id']} を作りました"]


def describe(draft: Draft, seen: Dict[str, Any], kit: Optional[Dict[str, Any]]) -> str:
    table = draft.table
    lines = [f"{table['name']}（{table['id'] or '名前がまだない'}）"]
    lines.append(f"コンピューター: {seen.get('computer') or '分からない'}")
    lines += [f"キット: {kit['name'] if kit else '知らない機体'}", "", "見つけた構成:"]
    for key, source in draft.sources.items():
        if key == "camera":
            value = ", ".join(seen["cameras"])
        elif key.startswith("sensors."):
            kind = key.split(".")[1]
            sensor = next(s for s in table["sensors"] if s["kind"] == kind)
            value = " ".join(filter(None, (TITLES[kind], sensor.get("model"))))
        else:
            section, _, name = key.partition(".")
            value = table[section][name] if name else table[section]
        lines.append(f"  [{source}] {key}: {value}")
    for title, items in (("確かめてほしいこと", draft.notes), ("答えが要ること", draft.questions)):
        if items:
            lines += ["", f"{title}:", *(f"  {item}" for item in items)]
    return "\n".join(lines)


def _answer(text: str) -> Tuple[str, Any]:
    key, sign, raw = text.partition("=")
    if not sign:
        raise ProbeError(f"--set は 名前=値 で指定してください: {text}")
    try:
        return key.strip(), json.loads(raw)
    except ValueError:
        return key.strip(), raw.strip()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find out what the connected machine has")
    parser.add_argument("--host", help="ssh destination (default: PICARX_SSH_HOST)")
    parser.add_argument("--save", action="store_true", help="Register the machine")
    parser.add_argument("--id", help="Name of the machine, or the registered one it is")
    parser.add_argument("--set", action="append", default=[], help="Answer, name=value")
    args = parser.parse_args(argv)
    host = resolve_host(args.host)
    try:
        answers = dict(_answer(text) for text in args.set)
        kits = load_kits()
        seen = look(host, kits)
        kit = match_kit(seen, kits)
        machine_id = args.id or machines.of_hardware(seen.get("hardware") or "-")
        if machine_id is None and kit:
            machine_id = free_id(kit["id"])
        if machine_id:
            answers["id"] = machines.check_id(machine_id)
        # 値を読む走行サーバーは、設定の接続先の機体だけ。--host で別の機体を見ている時は聞かない
        same_host = args.host is None or args.host == _configured_host()
        draft = make_draft(seen, working_sensors() if same_host else None, kit, answers)
        if not args.id:
            draft.sources["id"] = AUTO
        print(describe(draft, seen, kit))
        known = machine_id and machines.machine_file(machine_id).is_file()
        if known:
            load(machines.machine_file(machine_id))
            old = tomllib.loads(machines.machine_file(machine_id).read_text(encoding="utf-8"))
            groups = zip(("増えた", "見つからない", "違う"), differences(old, draft.table))
            found = [f"{title}: {', '.join(items)}" for title, items in groups if items]
            print("\n登録との違い: " + ("、".join(found) or "なし"))
        if args.save:
            print("\n" + "\n".join(register(draft, seen, host)))
        elif not draft.questions:
            print("\n登録するには --save を付けてください")
    except (ProbeError, MachineError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def _configured_host() -> Optional[str]:
    try:
        return resolve_host(None)
    except SystemExit:
        return None


if __name__ == "__main__":
    sys.exit(main())
