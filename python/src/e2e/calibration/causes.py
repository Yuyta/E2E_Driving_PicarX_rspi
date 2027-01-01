"""症状から、考えられる原因を選ぶ（ROADMAP の M10 の5番）

知識は `configs/causes.toml`（症状、原因、どの機体で確かめたか）。機体の足回りとセンサーに
合う原因だけを、確からしい順に並べる。1台の経験をほかの機体の事実として見せないよう、根拠の機体を必ず付ける。

並べる順:
1. この機体で確かめた  2. この機体で疑わしい  3. 別の機体で確かめた  4. 一般の知識（別の機体で
   疑わしい、違った、を含む）  5. この機体では違った
同じ順なら、確かめる手間が小さい順（表に書いた順）。

人が直して分かったことは `record` で機体のデータのフォルダに残り（git に入らない）、次から順に効く。

使い方:
    uv run python -m src.e2e.calibration.causes                          # 前の校正の結果から選ぶ
    uv run python -m src.e2e.calibration.causes --symptom one_side --id sim-two-wheel
"""

import argparse
import json
import sys
import tomllib
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.e2e.registry import machines
from src.e2e.registry.connect import load_machine
from src.e2e.registry.machine import DRIVE_KINDS, FACINGS, Machine, MachineError

CAUSES_FILE = machines.PYTHON_DIR / "configs" / "causes.toml"
FOUND_FILE = "causes_found.jsonl"
CONFIRMED, SUSPECTED, RULED_OUT = "confirmed", "suspected", "ruled_out"
RESULTS = (CONFIRMED, SUSPECTED, RULED_OUT)
MAX_NOTE = 300


@dataclass(frozen=True)
class Evidence:
    cause: str
    symptoms: Tuple[str, ...]
    machine: str
    date: str
    result: str
    note: str = ""


@dataclass(frozen=True)
class Cause:
    id: str
    title: str
    symptoms: Tuple[str, ...]
    look: str  # 確かめ方
    fix: str
    drive: Tuple[str, ...] = ()  # 空なら、どの足回りでも
    sensors: Tuple[str, ...] = ()

    def fits(self, machine: Machine) -> bool:
        if self.drive and machine.drive_kind not in self.drive:
            return False
        return all(
            machine.camera_facing is not None if kind == "camera" else machine.sensor(kind)
            for kind in self.sensors
        )


@dataclass(frozen=True)
class Knowledge:
    symptoms: Dict[str, str]  # id -> 説明
    causes: Tuple[Cause, ...]
    evidence: Tuple[Evidence, ...]


@dataclass(frozen=True)
class Candidate:
    cause: Cause
    rank: int
    basis: str  # なぜこの順か
    evidence: Tuple[Evidence, ...]


def load(path: Optional[Path] = None) -> Knowledge:
    data = tomllib.loads(Path(path or CAUSES_FILE).read_text(encoding="utf-8"))
    symptoms = {row["id"]: row["title"] for row in data["symptom"]}
    causes = []
    for row in data["cause"]:
        row = {k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}
        causes.append(Cause(**row))
    evidence = tuple(
        Evidence(**{**row, "symptoms": tuple(row["symptoms"]), "date": str(row["date"])})
        for row in data["evidence"]
    )
    known = {cause.id: cause for cause in causes}
    if len(known) != len(causes):
        raise ValueError("原因の id が重なっています")
    for cause in causes:
        _all_in(cause.symptoms, symptoms, cause.id)
        _all_in(cause.drive, DRIVE_KINDS, cause.id)
        _all_in(cause.sensors, (*FACINGS, "camera"), cause.id)
    for item in evidence:
        _all_in((item.cause,), known, "evidence")
        _all_in(item.symptoms, known[item.cause].symptoms, item.cause)
        _all_in((item.result,), RESULTS, item.cause)
    return Knowledge(symptoms, tuple(causes), evidence)


def _all_in(values, allowed, where: str) -> None:
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise ValueError(f"causes.toml の {where} に、知らない名前があります: {unknown}")


# ---------------------------------------------------------------- 分かったことを残す


def _found_path(machine_id: str) -> Path:
    return machines.data_dir(machine_id) / FOUND_FILE


def found(machine_id: str) -> List[Evidence]:
    """この機体で、人が確かめて残した結果"""
    path = _found_path(machine_id)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            rows.append(Evidence(**{**row, "symptoms": tuple(row["symptoms"])}))
        except (ValueError, TypeError, KeyError):
            continue  # 書きかけの行で、ほかの結果まで読めなくならないようにする
    return rows


def record(machine: Machine, symptom: str, cause_id: str, result: str, note: str = "") -> Evidence:
    """確かめた結果を残す。同じ原因と症状では、新しい結果が前の結果に勝つ"""
    knowledge = load()
    cause = next((c for c in knowledge.causes if c.id == cause_id), None)
    if cause is None or symptom not in cause.symptoms or result not in RESULTS:
        raise ValueError("症状、原因、結果の組み合わせが正しくありません")
    if machine.adapter == "sim":
        raise ValueError("模擬の機体の結果は、実機の根拠にならないので残しません")
    item = Evidence(
        cause_id, (symptom,), machine.id, date.today().isoformat(), result, note.strip()[:MAX_NOTE]
    )
    path = _found_path(machine.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    return item


# ---------------------------------------------------------------- 選ぶ


def candidates(
    machine: Machine, symptom: str, knowledge: Optional[Knowledge] = None
) -> List[Candidate]:
    """その症状の原因を、確からしい順に返す。機体に合わない原因は出さない"""
    knowledge = knowledge or load()
    if symptom not in knowledge.symptoms:
        raise ValueError(f"知らない症状です: {symptom}")
    every = [*knowledge.evidence, *found(machine.id)]
    result = []
    for cause in knowledge.causes:
        if symptom not in cause.symptoms or not cause.fits(machine):
            continue
        about = [e for e in every if e.cause == cause.id and symptom in e.symptoms]
        here = [e for e in about if e.machine == machine.id]
        others = [e for e in about if e.machine != machine.id and e.result == CONFIRMED]
        # 直した後は状態が変わるので、この機体では最後に確かめた結果を使う
        latest = here[-1].result if here else None
        if latest == CONFIRMED:
            rank, basis = 1, "この機体で確かめた"
        elif latest == SUSPECTED:
            rank, basis = 2, "この機体で疑わしい"
        elif latest == RULED_OUT:
            rank, basis = 5, "この機体では前に違った"
        elif others:
            rank, basis = 3, "別の機体で確かめた"
        else:
            rank, basis = 4, "一般の知識"
        result.append(Candidate(cause, rank, basis, tuple(reversed(about))))
    return sorted(result, key=lambda candidate: candidate.rank)


# ---------------------------------------------------------------- 校正の結果から


def latest_report(machine_id: str) -> Optional[Dict[str, Any]]:
    """一番新しい自律校正の記録"""
    folder = machines.data_dir(machine_id) / "calibrations"
    for path in sorted(folder.glob("*.json"), reverse=True) if folder.is_dir() else ():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(report, dict) and report.get("outcomes"):
            return report
    return None


def symptom_of(report: Optional[Dict[str, Any]]) -> Optional[str]:
    """校正の記録から分かった症状。合格していれば None"""
    for outcome in (report or {}).get("outcomes") or []:
        if outcome.get("symptom"):
            return outcome["symptom"]
        # 症状を残す前（2027-01-02 まで）の記録。外れた回があれば、曲がり方がばらついている
        if "symptom" not in outcome and (outcome.get("numbers") or {}).get("outside"):
            return "uneven"
    return None


def describe(machine: Machine, symptom: str, most: Optional[int] = None) -> str:
    knowledge = load()
    lines = [f"症状: {knowledge.symptoms[symptom]}", "考えられる原因（上から確かめる）:"]
    for number, item in enumerate(candidates(machine, symptom, knowledge)[:most], 1):
        lines.append(f"{number}. {item.cause.title}【{item.basis}】")
        lines.append(f"   確かめ方: {item.cause.look}")
        lines.append(f"   直し方: {item.cause.fix}")
        lines += [f"   {e.machine} {e.date}: {e.note}" for e in item.evidence if e.note]
    if len(lines) == 2:
        lines.append("  この機体に合う原因が、まだ書かれていません")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Likely causes of a symptom (M10)")
    parser.add_argument("--id", help="Machine (default: the one in the settings)")
    parser.add_argument("--symptom", help="Symptom (default: from the last calibration)")
    args = parser.parse_args(argv)
    try:
        machine = load_machine(args.id or machines.current())
        symptom = args.symptom or symptom_of(latest_report(machine.id))
        if symptom is None:
            print("前の校正の記録に、症状はありません。--symptom で選べます:")
            print("\n".join(f"  {key}: {title}" for key, title in load().symptoms.items()))
            return 0
        if symptom not in load().symptoms:
            raise ValueError(f"知らない症状です: {symptom}")
        print(describe(machine, symptom))
    except (MachineError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
