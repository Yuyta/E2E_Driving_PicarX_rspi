"""PiCar-X の自己紹介の資料（neuracpu/knowledge/picarx_profile.md）を節ごとに読む"""

from pathlib import Path
from typing import Dict

PROFILE_FILE = Path(__file__).resolve().parents[1] / "neuracpu" / "knowledge" / "picarx_profile.md"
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
