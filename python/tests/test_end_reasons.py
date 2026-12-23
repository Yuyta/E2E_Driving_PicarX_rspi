"""走行が終わった理由の日本語（src/e2e/end_reasons.py）"""

import re
from pathlib import Path

import pytest

from src.e2e.end_reasons import end_reason_text

RUNNER = Path(__file__).resolve().parents[2] / "rust" / "src" / "autopilot" / "runner.rs"


@pytest.mark.parametrize(
    "reason, text",
    [
        ("autopilot stop command", "停止の操作で終わりました"),
        (
            "cliff 2 times within 60s; needs help",
            "60秒の間に段差を2回見つけ、助けを待って止まりました",
        ),
        ("知らない理由", "知らない理由"),
        ("", None),
        (None, None),
    ],
)
def test_reasons_are_shown_in_japanese(reason, text):
    assert end_reason_text(reason) == text


def test_every_call_for_help_in_the_pi_program_is_known():
    """Pi のプログラムに助けを求める文が増えたら、ここで気づく"""
    code = RUNNER.read_text(encoding="utf-8").split("mod tests")[0]
    code = re.sub(r"\\\n\s*", "", code)  # 行をまたぐ文字列をつなぐ
    reasons = re.findall(r'"([^"\n]*needs help)"', code)
    assert len(reasons) >= 5
    for reason in reasons:
        filled = reason.replace("{floor:?}", "[1, 2, 3]").replace("{kind}", "cliff")
        filled = re.sub(r"\{[^}]*\}", "3", filled)
        assert end_reason_text(filled) != filled, filled
