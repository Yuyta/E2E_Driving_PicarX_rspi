"""意図: 会話や LLM が車に頼めることの全部（ROADMAP の M5）

速度、時間、舵角は持たない。どう走るかは走行モデルと Pi が決め、LLM は「何をしたいか」だけを言う。
LLM の書いた値がそのまま車を動かすことがないよう、受け取れる形をここで狭めておく。
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

GO_TO = "go_to"  # 場所へ行く
EXPLORE = "explore"  # 見回る
RETURN = "return"  # 出発した場所へ戻る
LOOK = "look"  # 止まったまま周りを見る
STOP = "stop"  # 止まる
KINDS = (GO_TO, EXPLORE, RETURN, LOOK, STOP)
DRIVING = (GO_TO, EXPLORE, RETURN)


class IntentError(ValueError):
    """意図の形が正しくない（会話にそのまま出せる文）"""


@dataclass(frozen=True)
class Intent:
    kind: str
    place: Optional[str] = None  # go_to の行き先の名前

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise IntentError(f"できることは {', '.join(KINDS)} です: {self.kind!r}")
        if self.kind == GO_TO and not (self.place or "").strip():
            raise IntentError("行き先の場所を教えてください")
        if self.kind != GO_TO and self.place is not None:
            raise IntentError(f"{self.kind} に場所は指定できません")


def parse_intent(data: Dict[str, Any]) -> Intent:
    """LLM の JSON から意図を作る。知らない項目（speed、duration など）があれば断る"""
    if not isinstance(data, dict):
        raise IntentError("意図は JSON のオブジェクトで渡してください")
    extra = set(data) - {"kind", "place"}
    if extra:
        raise IntentError(f"意図に指定できない項目です: {', '.join(sorted(map(str, extra)))}")
    place = data.get("place")
    if place is not None and not isinstance(place, str):
        raise IntentError("場所は名前で指定してください")
    return Intent(str(data.get("kind")), place)
