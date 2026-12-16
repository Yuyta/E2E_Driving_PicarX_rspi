"""今日の日付、曜日、今の時刻の質問に、PC の時計で答える。

LLM は今日の日付を知らないので、学習した頃の日付を答える（2026-12-16 の評価で
「今日は 2024 年 5 月 27 日です」と答えた）。
"""

import re
from datetime import datetime, timedelta
from typing import Optional

WEEKDAYS = "月火水木金土日"
_DAYS = {"一昨日": -2, "おととい": -2, "昨日": -1, "きのう": -1, "今日": 0, "きょう": 0}
_DAYS |= {"本日": 0, "明日": 1, "あした": 1, "明後日": 2, "あさって": 2}
_DAY = "|".join(sorted(_DAYS, key=len, reverse=True))
_END = r"(?:です|だ)?(?:っけ|か|かな|の)?(?:を?教えて(?:ください|くれる)?)?[。?？!！]*"
_TIME = re.compile(
    rf"(?:ねえ、?)?(?:今|いま|現在)は?、?(?:の時刻|の時間|何時(?:何分)?)(?:は|って)?{_END}"
)
_DATE = re.compile(
    rf"(?:ねえ、?)?(?:(?P<day>{_DAY})(?:は|って|の)?、?)?"
    rf"(?:何月何日|何日|日付|何曜日|曜日|何曜)(?:は|って)?{_END}"
)


def clock_answer(text: str, now: Optional[datetime] = None) -> Optional[str]:
    """日付・曜日・時刻だけを聞く発言なら、その返事。予定や記憶の話なら None"""
    text = re.sub(r"\s", "", text)
    now = now or datetime.now()
    if _TIME.fullmatch(text):
        return f"今は{now.hour}時{now.minute}分です。"
    match = _DATE.fullmatch(text)
    if not match or (not match["day"] and "何曜" not in text and "何日" not in text):
        return None
    word = match["day"] or "今日"
    day = now + timedelta(days=_DAYS[word])
    return f"{word}は{day.year}年{day.month}月{day.day}日、{WEEKDAYS[day.weekday()]}曜日です。"
