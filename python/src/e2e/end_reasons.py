"""自律走行が終わった理由（Pi の記録の英語の文）を、画面と会話で使う日本語にする

Pi のプログラムの文は、過去の記録にも残っているので変えず、読む側で直す。
知らない文は、そのまま見せる。
"""

import re
from typing import Optional

HELP = "助けを待って止まりました"
_REASONS = (
    (r"autopilot stop command", "停止の操作で終わりました"),
    (r"emergency stop", "緊急停止で終わりました"),
    (r"server shutdown", "Pi のサーバーを終えました"),
    (r"cliff (\d+) times within (\d+)s; needs help", r"\2秒の間に段差を\1回見つけ、" + HELP),
    (r"stuck (\d+) times within (\d+)s; needs help", r"\2秒の間に\1回動けなくなり、" + HELP),
    (r"cliff still detected after backing out .*", "後ろへ下がっても段差が消えず、" + HELP),
    (r"cliff detected with no recorded path .*", "段差から戻る道の記録がなく、" + HELP),
    (r"more than (\d+) escapes within (\d+)s .*", r"\2秒の間に\1回より多く避け直し、" + HELP),
)


def end_reason_text(reason: Optional[str]) -> Optional[str]:
    """終わった理由の日本語。記録がなければ None"""
    for pattern, text in _REASONS:
        match = re.fullmatch(pattern, reason or "")
        if match:
            return match.expand(text)
    return reason or None
