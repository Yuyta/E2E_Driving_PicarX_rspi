"""使用中の走行モデルの学習状況。MLOps の全体像から取り出すので、Control Center と同じ値になる

渡すのはモデルの版、日付、試験と走行の数字だけ。ファイルの場所や、人が書いた文は含めない。
"""

from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

# 門番の試験の種類の並び（src/e2e/evaluation/gate.py の EXPECTATIONS と同じ）
SIDES = ("left", "right", "straight")


class SideResult(NamedTuple):
    side: str  # left、right または straight
    passed: int
    cases: int
    weak: bool  # 門番の試験の基準より低い
    before: Optional[float] = None  # 比べた元のモデルの合格率（同じ場面で試した時だけ）

    @property
    def rate(self) -> float:
        return self.passed / self.cases


class Learning(NamedTuple):
    version: str  # 配置の記録で、Pi で使用中のモデル
    deployed_at: Optional[datetime]
    sides: Tuple[SideResult, ...] = ()  # 門番の試験の結果。試していなければ空
    compared_with: Optional[str] = None  # 門番の試験で比べた元のモデル
    runs: int = 0  # 自分で走った記録の回数
    driven_min: float = 0.0  # 自分で走った時間の合計
    human: int = 0  # その間に人が介入した回数

    @property
    def weak(self) -> List[SideResult]:
        """基準より低い種類を、合格率の低い順に返す"""
        return sorted((s for s in self.sides if s.weak), key=lambda s: s.rate)


def _sides(gate: Optional[Dict[str, Any]]) -> Tuple[SideResult, ...]:
    # 試した後に model.onnx が変わっていれば、その結果は今のモデルのものではない
    if not gate or not gate.get("current"):
        return ()
    results = []
    for side in SIDES:
        kind = (gate.get("by_kind") or {}).get(side) or {}
        if not kind.get("cases"):
            continue
        need = (gate.get("min_rate") or {}).get(side)
        before = ((gate.get("baseline_by_kind") or {}).get(side) or {}).get("rate")
        weak = need is not None and kind["passed"] / kind["cases"] < need
        results.append(SideResult(side, kind["passed"], kind["cases"], weak, before))
    return tuple(results)


def learning_facts(catalog: Dict[str, Any]) -> Optional[Learning]:
    """使用中のモデルの学習状況。配置の記録がなければ None"""
    deployed = (catalog.get("summary") or {}).get("deployed") or {}
    version = deployed.get("version")
    if not version:
        return None
    at = deployed.get("at")
    learning = Learning(version, datetime.fromisoformat(at) if at else None)
    model = next((m for m in catalog["models"] if m["version"] == version), None)
    if model is None:  # 配った後に PC から消したモデル
        return learning
    gate, field = model.get("gate"), model["field"]
    return learning._replace(
        sides=_sides(gate),
        compared_with=gate.get("baseline_version") if gate else None,
        runs=field["runs"],
        driven_min=field["autonomous_min"],
        human=field["human"],
    )
