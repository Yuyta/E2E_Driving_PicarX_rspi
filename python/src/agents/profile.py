"""PiCar-X の自己紹介の資料（agents/knowledge/picarx_profile.md）を節ごとに読む"""

from pathlib import Path
from typing import Dict

PROFILE_FILE = Path(__file__).resolve().parent / "knowledge" / "picarx_profile.md"
NAME_SECTION = "名前と正体"
ABILITY_SECTION = "会話でできること"
SCREEN_SECTION = "会話・手動操作の画面のどこに何があるか"


def profile_sections() -> Dict[str, str]:
    """節の見出し → 本文。資料がなければ空"""
    try:
        document = PROFILE_FILE.read_text(encoding="utf-8")
    except OSError:
        return {}
    sections = {}
    for block in document.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        sections[title.strip()] = body.strip()
    return sections


# 会話の AI が NeuraCPU の時だけ正しい項目。Gemini は、資料も Web も調べない
NEURACPU_ONLY = ("調べる", "案内する")
GEMINI_TALK = (
    "会話は PC のアプリが受け持ち、考えるのはクラウドの AI（Google の Gemini）です。"
    "Raspberry Pi 5 は、車の上で走る、見る、話す動作を受け持ちます。"
)


def gemini_facts() -> str:
    """この車の自己紹介のうち、Gemini で話す時にも正しい事実。

    渡していなかった時は、「体に何のセンサーが付いてるの？」のような、資料に答えのある質問も
    統合チャットへ案内した（2026-12-23、10問中5問）
    """
    sections = profile_sections()
    identity = sections.get(NAME_SECTION, "").replace("\n", "")
    sentences = [s for s in identity.split("。") if s and "NeuraCPU" not in s]
    items = sections.get(ABILITY_SECTION, "").replace("\n  ", "").splitlines()
    abilities = [i for i in items if not i.startswith(tuple(f"- {n}:" for n in NEURACPU_ONLY))]
    if not sentences or not abilities:
        return ""
    return "\n".join(["。".join(sentences) + "。" + GEMINI_TALK, *abilities])
