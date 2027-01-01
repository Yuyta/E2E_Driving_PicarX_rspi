"""Control Center の「機体」画面: 機体の一覧、できること、校正の結果、合う道具

機体は、登録した実機（`configs/machine.toml` と `configs/machines/<id>/`）と、模擬の機体（sim-…）。
どの道具が使えるかは、道具の側の印（`src/workflows.py` の runs_on と needs）と構成表から決める。

車体が動く道具は、画面で選んだ機体と、今つないでいる機体が違う時に起動させない。別の機体を選んだ
つもりで、目の前の車を走らせないため。
"""

from dataclasses import asdict, replace
from typing import Any, Dict, List, Optional, Sequence

from src.e2e.calibration import causes
from src.e2e.calibration.procedures import plan
from src.e2e.calibration.run import placement
from src.e2e.registry import machines
from src.e2e.registry.connect import SIM, load_machine
from src.e2e.registry.machine import Machine, MachineError, capabilities, safety_plan
from src.robot import sim
from src.workflows import Workflow

PARTS = {
    "distance": "距離センサー",
    "floor": "床のセンサー",
    "gyro": "ジャイロ",
    "battery": "電池の電圧の計測",
    "wheels": "車輪の回転の計測",
    "camera": "カメラ",
}
FACING = {"front": "前", "rear": "後ろ", "down": "下"}
DRIVE = {
    "ackermann": "後輪で押し、前輪の舵で曲がる",
    "differential": "左右の車輪の差で曲がる",
}
CONFIRM_FLAG = "--i-understand-the-car-will-move"


def _ids() -> List[str]:
    folder = machines.CONFIGS / "machines"
    others = [p.parent.name for p in sorted(folder.glob("*/machine.toml"))]
    others = [name for name in others if machines.MACHINE_ID.match(name)]
    return [machines.FIRST_MACHINE, *others, *(f"{SIM}{name}" for name in sim.BODIES)]


def find(machine_id: str) -> Machine:
    if machine_id not in _ids():
        raise KeyError(machine_id)
    return load_machine(machine_id)


def listing() -> Dict[str, Any]:
    """切り替えの欄に出す一覧。読めない構成表は、理由を付けて残す"""
    connected = machines.current()
    rows = []
    for machine_id in _ids():
        row = {
            "id": machine_id,
            "name": machine_id,
            "simulated": machine_id.startswith(SIM),
            "connected": machine_id == connected,
            "error": None,
        }
        try:
            row["name"] = load_machine(machine_id).name
        except MachineError as exc:
            row["error"] = str(exc)
        rows.append(row)
    return {"connected": connected, "machines": rows}


def detail(machine_id: str) -> Dict[str, Any]:
    machine = find(machine_id)
    report = causes.latest_report(machine.id)
    knowledge = causes.load()
    symptom = causes.symptom_of(report)
    return {
        "id": machine.id,
        "name": machine.name,
        "simulated": machine.adapter == "sim",
        "connected": machine.id == machines.current(),
        "drive": DRIVE[machine.drive_kind],
        "parts": _parts(machine),
        "capabilities": [
            {"title": c.title, "missing": list(c.missing)} for c in capabilities(machine)
        ],
        "needs_person": list(safety_plan(machine).needs_person),
        "procedures": [
            {"title": p.title, "passes": p.passes, "missing": missing}
            for p, missing in plan(machine)
        ],
        "placement": placement(machine),
        "calibration": _calibration(report),
        "symptom": symptom,
        "causes": diagnose(machine_id, symptom) if symptom else [],
        # その機体で、合う原因が1つもない症状は選ばせない
        "symptoms": [
            {"id": key, "title": title}
            for key, title in knowledge.symptoms.items()
            if causes.candidates(machine, key, knowledge)
        ],
    }


def _parts(machine: Machine) -> List[str]:
    parts = []
    for sensor in machine.sensors:
        where = f"（{FACING[sensor.facing]}）" if sensor.facing in FACING else ""
        parts.append(PARTS[sensor.kind] + where)
    if machine.camera_facing:
        parts.append("カメラ（左右に振れる）" if machine.pan_deg else "カメラ")
    return parts


def _calibration(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """最後の自律校正。走行の細かい記録は、画面に要る物だけにする"""
    if report is None:
        return None
    outcomes = [
        {key: o.get(key) for key in ("procedure", "status", "why", "ask", "numbers")}
        for o in report["outcomes"]
    ]
    runs = [
        {
            "label": r.get("label"),
            "turn": r.get("turn"),
            "bend": (r.get("heading") or {}).get("value"),
            "error": (r.get("heading") or {}).get("error"),
            "travel": (r.get("travel") or {}).get("value"),
            "ended": r.get("ended"),
        }
        for r in report.get("runs") or []
    ]
    return {"at": report.get("at"), "outcomes": outcomes, "runs": runs}


def diagnose(machine_id: str, symptom: str) -> List[Dict[str, Any]]:
    return [
        {
            "id": item.cause.id,
            "title": item.cause.title,
            "look": item.cause.look,
            "fix": item.cause.fix,
            "rank": item.rank,
            "basis": item.basis,
            "evidence": [asdict(e) for e in item.evidence],
        }
        for item in causes.candidates(find(machine_id), symptom)
    ]


def record_cause(machine_id: str, body: Dict[str, Any]) -> List[Dict[str, Any]]:
    """人が確かめた結果を残し、並べ直した原因を返す"""
    symptom = str(body.get("symptom"))
    result = str(body.get("result"))
    note = str(body.get("note") or "")
    causes.record(find(machine_id), symptom, str(body.get("cause")), result, note)
    return diagnose(machine_id, symptom)


# ---------------------------------------------------------------- 合う道具


def why_not(workflow: Workflow, machine: Machine, connected: str) -> Optional[str]:
    """その機体でこの道具を使えない理由。使えれば None"""
    if workflow.runs_on == "pc":
        return None
    simulated = machine.adapter == "sim"
    lacks = [
        PARTS[kind]
        for kind in workflow.needs
        if not (machine.camera_facing if kind == "camera" else machine.sensor(kind))
    ]
    if lacks:
        return f"足りない部品: {'、'.join(lacks)}"
    if workflow.runs_on == "table":
        return None
    if workflow.runs_on == "records":
        return "模擬の機体の走行は記録に残らない" if simulated else None
    if workflow.runs_on == "port" and simulated:
        return None
    if simulated:
        return "実機の走行サーバーが要る"
    if machine.id != connected:
        return f"今つないでいる機体は {connected}。「設定」で接続先を変えると使える"
    if workflow.runs_on == "server" and machine.adapter != "picarx":
        return "PiCar-X の走行サーバーが要る"
    return None


def arguments_for(workflow: Workflow, arguments: str, machine: Machine, connected: str) -> str:
    """既定の引数を、選んだ機体の物にする（PiCar-X をつないでいる時は、元のまま）"""
    if workflow.runs_on in ("port", "table") and machine.id != connected:
        args = arguments.split()
        if machine.adapter == "sim":
            args = [arg for arg in args if arg != CONFIRM_FLAG]
        return " ".join([*args, "--id", machine.id])
    if workflow.runs_on == "records" and machine.id != machines.FIRST_MACHINE:
        if workflow.module == "src.e2e.registry.body":
            return f"--file configs/machines/{machine.id}/body.toml {arguments}"
        return " ".join(
            f"data/machines/{machine.id}/{arg[5:]}" if arg.startswith("data/") else arg
            for arg in arguments.split(" ")
        )
    return arguments


def for_machine(workflow: Workflow, machine: Machine, connected: str) -> Dict[str, Any]:
    """道具の一覧に足す値: 使えない理由、選んだ機体での引数と例、車体が動くか"""

    def adapt(arguments: str) -> str:
        return arguments_for(workflow, arguments, machine, connected)

    return {
        "why_not": why_not(workflow, machine, connected),
        "arguments": adapt(workflow.arguments),
        # 別の機体を名指しした例は、選んだ機体の例ではない
        "examples": [[label, adapt(a)] for label, a in workflow.examples if "--id" not in a],
        "moves_car": workflow.moves_car and machine.adapter != "sim",
    }


def prepared(workflow: Workflow, machine_id: Optional[str], args: Sequence[str]) -> Workflow:
    """起動する前の確かめ。選んだ機体で使えなければ断る

    模擬の機体なら「車体が動く」の確認は要らない。ただし、引数が本当にその模擬の機体だけを
    指している時に限る（引数は画面で書き換えられるので、実車を確認なしに走らせない）。
    """
    if not machine_id:
        return workflow
    machine, connected = find(machine_id), machines.current()
    reason = why_not(workflow, machine, connected)
    if reason:
        raise PermissionError(f"{machine.name} では使えません: {reason}")
    if workflow.runs_on not in ("port", "table") or machine.id == connected:
        return workflow
    # argparse は --i のような省略も受け付けるので、--i で始まる物は1つだけにする
    named = [arg for arg in args if arg.startswith("--i")]
    if named != ["--id"] or args[args.index("--id") + 1 : args.index("--id") + 2] != [machine.id]:
        raise PermissionError(f"選んだ機体と引数が違います。`--id {machine.id}` にしてください")
    return replace(workflow, moves_car=False) if machine.adapter == "sim" else workflow
