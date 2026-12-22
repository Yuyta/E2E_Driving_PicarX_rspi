"""走行の記録の読み方と、学習で使うラベルの規則

学習（training/dataset.py）、データビューア、ゲート試験、データの報告が同じ規則を使う。
torch を読まない: 読み込みに数秒とメモリがかかり、学習しない画面や検査には要らない。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    from ..intent import INTENT_ANY, INTENT_LEFT, INTENT_RIGHT
except ImportError:
    from src.e2e.intent import INTENT_ANY, INTENT_LEFT, INTENT_RIGHT

# 舵角の区分。registry/dataset.py と cleaner.py の分布と同じ境界
STRAIGHT_LIMIT = 0.15
MAX_STEERING_DEG = 35.0


def resolve_session_dirs(
    data_dir: Union[str, Path, Sequence[Union[str, Path]]],
) -> List[Path]:
    """
    指定されたパスから labels.jsonl を含む有効なセッションディレクトリ一覧を解決する。

    Args:
        data_dir: 単一セッションフォルダ、親フォルダ (例: data/raw)、またはパスのリスト/タプル

    Returns:
        labels.jsonl を含む Path のリスト
    """
    targets: List[Path] = []

    if isinstance(data_dir, (list, tuple)):
        for item in data_dir:
            targets.extend(resolve_session_dirs(item))
        return sorted(list(dict.fromkeys(targets)))

    p = Path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    # 直下に labels.jsonl がある場合は単一セッション
    if (p / "labels.jsonl").exists():
        return [p]

    # 直下にない場合、サブディレクトリから labels.jsonl を探索
    if p.is_dir():
        found = [d for d in sorted(p.iterdir()) if d.is_dir() and (d / "labels.jsonl").exists()]
        if found:
            return found
        # 再帰的に探索 (data/processed/clean_v1 など深い階層にも対応)
        recursive_found = sorted(list(dict.fromkeys(lp.parent for lp in p.rglob("labels.jsonl"))))
        if recursive_found:
            return recursive_found

    raise FileNotFoundError(f"No valid session directory with labels.jsonl found in: {p}")


def is_stopped(record: Dict[str, Any]) -> bool:
    """記録から、前進の指令がなく止まっていたと分かるフレームか。分からなければ False

    新しい記録はそのフレームで有効な指令（`command.speed`）、収集の記録は `throttle`、
    介入の記録は `speed` を持つ。どれもない古い記録は、止まっていたとは判断しない。
    """
    command = record.get("command")
    if isinstance(command, dict) and "speed" in command:
        return float(command["speed"]) <= 0.0
    if "throttle" in record:
        return float(record["throttle"]) <= 0.0
    if "speed" in record:
        return float(record["speed"]) <= 0.0
    return False


# 前方が塞がっているかのラベルの境界（cm）。間の距離は超音波のばらつきで揺れるので、どちらとも
# 決めずに学習から外す。auto_collector は 50cm より近いと曲がり始める（ROADMAP の M3「前方が
# 塞がっているかの補助出力」）
BLOCKED_NEAR_CM = 40.0
BLOCKED_CLEAR_CM = 60.0


def blocked_label(
    record: Dict[str, Any],
    near_cm: float = BLOCKED_NEAR_CM,
    clear_cm: float = BLOCKED_CLEAR_CM,
) -> Optional[bool]:
    """超音波の距離から、前方が塞がっているか。決められなければ None

    近ければ True、遠いか反射が戻らない（`distance_far`）なら False。距離のない古い記録、
    距離が境界の間、反射がなく遠いとも分からない時は None。細い家具の脚や音を吸う物は
    超音波で見えないので、False のラベルにも誤りが混じる。
    """
    if near_cm > clear_cm:
        raise ValueError(f"near_cm ({near_cm}) must not exceed clear_cm ({clear_cm})")
    distance = record.get("distance_cm")
    if distance is None:
        return False if record.get("distance_far") else None
    distance = float(distance)
    if distance < near_cm:
        return True
    if distance >= clear_cm:
        return False
    return None


# 引っかかったフレームの前後で、「空いている」のラベルを信じないフレーム数（15fps で約1秒）
BLOCKED_STUCK_CONTEXT = 15


def is_stuck(record: Dict[str, Any]) -> bool:
    """前へ進む指令なのに、画像も距離も変わらなかった（`motion_check` の no_motion）"""
    flags = (record.get("motion_check") or {}).get("flags") or []
    if "no_motion" not in flags:
        return False
    command = record.get("command") or {}
    speed = command.get("speed")
    if speed is None:
        return float(record.get("throttle", 0.0)) > 0.0
    return float(speed) > 0.0


def blocked_labels(
    records: Sequence[Dict[str, Any]],
    near_cm: float = BLOCKED_NEAR_CM,
    clear_cm: float = BLOCKED_CLEAR_CM,
    stuck: bool = True,
    stuck_context: int = BLOCKED_STUCK_CONTEXT,
) -> List[Optional[bool]]:
    """1セッションの記録（時刻順）の、前方が塞がっているかのラベル

    超音波の距離から決める（`blocked_label`）。`stuck` なら、前へ進めずに引っかかったフレームは
    距離によらず塞がっているとし、その前後 `stuck_context` フレームの「空いている」は不明にする。
    布のように音を吸う物や細い脚に当たると、反射が戻らず「遠い」と読めてしまう。実データでは、
    反射なしのまま約1秒動けず、その後に下がった場面の画像が、カーテンや布に押し付けられていた
    （2026-11-14 に確認、引っかかったフレームの7割は超音波で「空いている」だった）。
    """
    labels = [blocked_label(record, near_cm, clear_cm) for record in records]
    if not stuck:
        return labels
    stuck_at = [i for i, record in enumerate(records) if is_stuck(record)]
    for i in stuck_at:
        for k in range(max(0, i - stuck_context), min(len(records), i + stuck_context + 1)):
            if labels[k] is False:
                labels[k] = None
    for i in stuck_at:
        labels[i] = True
    return labels


# 自動収集（auto_collector）で、障害物を避ける曲がりと開けた場所での曲がりの状態
TURN_STATES = ("avoid", "open_turn")


def turn_intents(records: Sequence[Dict[str, Any]]) -> List[str]:
    """曲がりの区間に、実際に曲がった向きを意図として付け直す（1セッションの記録を時刻順に渡す）

    自動収集は前が近いと「右を先に試し、曲がれなければ下がって左へ」曲がり、前が空くまで
    曲がり続ける。どちらへ、いつまで曲がるかは直前の経過で決まり、1枚の画像からは分からない
    （2026-11-14 の交差検証で、常に0°と答えるより悪かった原因）。そこで、どちらへ曲がるかは
    上の層が意図で与え、いつ曲がり始めるかは前方が塞がっているかの出力で決めることにし、
    曲がりの区間（`policy_state` が `TURN_STATES`）と、その後に舵が中央へ戻るまでの `cruise` の
    フレームに、曲がった向きを付ける。記録にもともと左右の意図があるフレームは変えない。
    """
    intents = [record.get("intent") or INTENT_ANY for record in records]
    i = 0
    while i < len(records):
        if records[i].get("policy_state") not in TURN_STATES:
            i += 1
            continue
        end = i
        while end < len(records) and records[end].get("policy_state") in TURN_STATES:
            end += 1
        # 曲がり終えた後も、舵は一定の速さで中央へ戻るので、しばらく曲がったまま走る
        while (
            end < len(records)
            and records[end].get("policy_state") == "cruise"
            and abs(float(records[end].get("steering", 0.0))) > STRAIGHT_LIMIT
        ):
            end += 1
        total = sum(
            float(r.get("steering", 0.0))
            for r in records[i:end]
            if abs(float(r.get("steering", 0.0))) > STRAIGHT_LIMIT
        )
        if total:
            side = INTENT_LEFT if total < 0 else INTENT_RIGHT
            for k in range(i, end):
                if intents[k] == INTENT_ANY:
                    intents[k] = side
        i = end
    return intents
