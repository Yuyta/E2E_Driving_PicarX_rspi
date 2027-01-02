"""英語で聞かれた記録の数字の質問を、日本語と同じ表への問い合わせ（query.py）にする。

表、欄、計算は日本語と1組だけ持つ。ここでは、LLM に見せる表と欄の名前を英語にし、LLM が選んだ
英語の問い合わせを日本語の名前に直して、日本語と同じ検査（parse_query）と計算（run_query）に渡す。
質問と欄が合っているかだけは、英語の語で確かめる（fits_question）。
"""

import json
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set

from src.facts.docs import english_tokens
from src.i18n import catalog
from src.operator_chat.query import (
    AGGREGATE,
    AGGREGATES,
    COLUMN_LABELS,
    COLUMNS,
    FILTERS,
    RECORD,
    TABLE,
    TABLES,
    Query,
    parse_query,
)
from src.operator_chat.records import ACTION_TEXT, SIDE_TEXT, STAGE_TEXT

AGGREGATE_NAMES = dict(
    zip(("value", "sum", "largest", "smallest", "average", "number of rows"), AGGREGATES)
)
VALUE, SUM, MAX, MIN, MEAN, ROWS = AGGREGATE_NAMES


def _name(japanese: str) -> str:
    return catalog("chat")[japanese]


@lru_cache(maxsize=1)
def table_names() -> Dict[str, str]:
    """英語の名前 → query.py の表"""
    return {_name(table.label): key for key, table in TABLES.items()}


@lru_cache(maxsize=1)
def column_names() -> Dict[str, str]:
    return {_name(label): label for label in COLUMN_LABELS}


@lru_cache(maxsize=1)
def _fixed_values() -> Dict[str, str]:
    """欄に入る決まった値（「avoid left」）。短い言い方（「left」）でも引ける"""
    values = [*STAGE_TEXT.values(), *SIDE_TEXT.values(), *ACTION_TEXT.values()]
    names = {_name(v).rstrip(":").lower(): v for v in [*values, "成功", "失敗", "はい", "いいえ"]}
    names |= {name.split(" (")[0]: value for name, value in names.items()}
    names |= {side: SIDE_TEXT[side] for side in SIDE_TEXT}
    names |= {"success": "成功", "successful": "成功", "failure": "失敗"}
    return names


# 欄の名前にない聞き方。質問にこの語（english_tokens の形）があれば、その欄のことを聞いている
_ALSO = {
    "作った日時": "when made built trained date",
    "学習のサンプル数": "train samples data",
    "検証のサンプル数": "validat samples",
    "検証の舵角の誤差": "error degrees",
    "バッチの大きさ": "batch",
    "Pi で走った回数": "runs drives drove driven times",
    "Pi で自律で走った分": "minutes autonomously long driven drove",
    "人の介入の回数": "intervene intervened takeover human person step",
    "安全停止の回数": "stopped stops",
    "合格率": "rate percent percentage",
    "合格した数": "pass passed",
    "試した数": "tested tests cases times",
    "基準の合格率": "required requirement minimum least need threshold",
    "自律で走った秒": "seconds long longest shortest lasted last autonomously duration drove",
    "長さの秒": "seconds long longest shortest lasted last duration length",
    "フレーム数": "images pictures biggest smallest",
    "左の割合": "left",
    "直進の割合": "straight",
    "右の割合": "right",
    "分割数": "folds splits",
    "舵角の誤差": "error best worst",
    "今の条件の誤差": "error now",
    "候補の条件の誤差": "error",
    "日時": "when date start started",
    "試した日時": "when date tested",
    "使い始めた日": "when date start started",
    "走行の回数": "runs drives driven times",
}
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MONTH = rf"({'|'.join(_MONTHS)})[a-z]*\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_MONTH_DAY = re.compile(rf"\b{_MONTH} {_DAY}\b(?:,? (\d{{4}}))?", re.I)
_DAY_MONTH = re.compile(rf"\b{_DAY} (?:of )?{_MONTH}(?:,? (\d{{4}}))?(?![a-z])", re.I)
_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})(?: ?([ap])\.?m\b\.?|\b)", re.I)

# 記録の値を聞く言い方。やり方、理由、意味を聞く質問には、問い合わせを作らせない（1回3〜4秒）
_ASKS_VALUE = re.compile(
    r"\bhow (?:many|much|long|often|big|far)\b|\b(?:total|average|mean|number|count|sum|share|"
    r"ratio|percent(?:age)?|rate|longest|shortest|largest|smallest|biggest|most|fewest|least|best|worst|"
    r"highest|lowest|minimum|maximum|what|which|when)\b",
    re.I,
)
_ASKS_MORE = re.compile(
    r"\bhow (?:do|does|did|can|should|to)\b|\bwhy\b|\bshould\b|\bwhat (?:does|do|happens|if)\b|"
    r"\b(?:need|needs|have|has) to\b|\bdo(?:es)? .*\bneed\b|\b(?:mean|stand)s?\b(?= ?\??$)|"
    r"\bper second\b|\b(?:page|screen|button|window|file|folder|command|port|threshold|"
    r"sensors?|cameras?)\b",
    re.I,
)
_ROW_NAME = re.compile(
    r"(?<![a-z0-9])(?:v\d{3}|b\d+)\b|\d{8}|[a-z0-9]+_[a-z0-9_]+|\b\d{4}-\d{2}-\d{2}\b", re.I
)


def in_24_hours(text: str) -> str:
    """「4:23 pm」を「16:23」に。LLM は「17:23」と写し間違えるので、質問も直してから渡す"""

    def clock(found: re.Match) -> str:
        hour, half = int(found[1]), (found[3] or "").lower()
        hour = hour % 12 + (12 if half == "p" else 0) if half else hour
        return f"{hour}:{found[2]}"

    return _CLOCK.sub(clock, text)


def _japanese_when(text: str) -> str:
    """「Nov 15, 5:29 pm」を「11月15日 17:29」に。「2026-11-15」はこのままで query.py が読む"""

    def day(month: str, date: str, year: Optional[str]) -> str:
        number = _MONTHS.index(month[:3].lower()) + 1
        return f"{f'{year}年' if year else ''}{number}月{date}日"

    text = _MONTH_DAY.sub(lambda m: day(m[1], m[2], m[3]), text)
    text = _DAY_MONTH.sub(lambda m: day(m[2], m[1], m[3]), text)
    return in_24_hours(text)


@lru_cache(maxsize=1)
def _record_words() -> Set[str]:
    return {t for name in (*table_names(), *column_names()) for t in english_tokens(name)} - {"pi"}


def may_ask_records(question: str) -> bool:
    """記録の表の値を聞く質問かもしれないか"""
    if _ASKS_MORE.search(question) or not _ASKS_VALUE.search(question):
        return False
    return bool(_ROW_NAME.search(question) or _record_words() & set(english_tokens(question)))


def query_schema() -> Dict[str, Any]:
    """LLM に選ばせる問い合わせの形。鍵の名前と順は日本語（query.py）と同じ"""
    column = {"type": "string", "enum": sorted(column_names())}
    return {
        "type": "object",
        "properties": {
            RECORD: {"type": "boolean"},
            TABLE: {"type": "string", "enum": list(table_names())},
            COLUMNS: {"type": "array", "items": column},
            FILTERS: {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"column": column, "value": {"type": "string"}},
                    "required": ["column", "value"],
                },
            },
            AGGREGATE: {"type": "string", "enum": list(AGGREGATE_NAMES)},
        },
        "required": [RECORD, TABLE, COLUMNS, FILTERS, AGGREGATE],
    }


def _example(question: str, table: str, columns, filters, aggregate: str, record=True) -> str:
    data = {
        RECORD: record,
        TABLE: _name(TABLES[table].label),
        COLUMNS: [_name(c) for c in columns],
        FILTERS: [{"column": _name(c), "value": v} for c, v in filters],
        AGGREGATE: aggregate,
    }
    return f"Example: “{question}” → {json.dumps(data)}\n"


@lru_cache(maxsize=1)
def query_prompt() -> str:
    tables = "\n".join(
        f"- {_name(table.label)}: {', '.join(_name(c.label) for c in table.columns)}"
        for table in TABLES.values()
    )
    return (
        "Turn a question about the development records of PiCar-X into a query on the record "
        "tables. Write only JSON.\n"
        "Tables and columns:\n"
        f"{tables}\n"
        "Rules:\n"
        f"- {RECORD}: true if a value or a count in the tables answers the question. false for "
        "how-to, reasons, meanings, screens, what to do next, and anything not in the tables\n"
        f"- {TABLE}: the table to use. Use only the columns of that table\n"
        f"- {COLUMNS}: the columns that hold the answer (3 at most). Empty only to count rows\n"
        f"- {FILTERS}: which rows. Put the version (v006, b2), name, date (November 15), time "
        "(17:29), movement (avoid left) or result (failed) written in the question in the column "
        "that holds it. Empty if the question names none\n"
        f"- {AGGREGATE}: {VALUE} (of one row), {SUM}, {MAX}, {MIN}, {MEAN}, {ROWS} (how many rows "
        "there are)\n"
        "- For “how many”, if a column already holds that number (human interventions, tested "
        f"cases), choose that column. Use {ROWS} only to count the rows themselves, such as runs "
        "or deployments\n"
        + _example(
            "How many drives used body b1?", "車体の版", ["走行の回数"], [("版", "b1")], VALUE
        )
        + _example(
            "How often did v006 run on the Pi?",
            "モデル",
            ["Pi で走った回数"],
            [("版", "v006")],
            VALUE,
        )
        + _example("How many deployments succeeded?", "デプロイ", [], [("結果", "succeeded")], ROWS)
        + _example(
            "How many safety stops were there in total on December 3?",
            "走行記録",
            ["安全停止の回数"],
            [("日時", "December 3")],
            SUM,
        )
        + _example("Which session is the shortest?", "セッション", ["長さの秒"], [], MIN)
        + _example("How do I approve a model?", "モデル", [], [], VALUE, record=False)
    )


def _flat(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _about(question: str, column: str) -> bool:
    """欄のことを聞いている質問か"""
    wanted = set(english_tokens(f"{_name(column)} {_ALSO.get(column, '')}"))
    return bool(wanted & (set(english_tokens(question)) | set(_flat(question).split())))


def _written(value: str, question: str) -> bool:
    """絞り込みの値が質問に書いてあるか。「avoid left」は「avoiding left」でもよい"""
    if f" {_flat(value)} " in f" {_flat(question)} ":
        return True
    when = _japanese_when(value)
    if when != value:  # 「November 15」と「Nov 15」。「1月5日」は「11月5日」ではない
        return bool(re.search(rf"(?<!\d){re.escape(when)}", _japanese_when(question)))
    words = english_tokens(value)
    return bool(words) and set(words) <= set(english_tokens(question))


# 表の行そのものの数を、別の表の「〜の数」の欄で答えようとした時（「How many runs on Nov 15?」）
_COUNTS_ROWS = {
    "走行記録": {"走行の回数", "Pi で走った回数"},
    "セッション": {"セッション数", "学習に使ったセッション数"},
}
_VERSION = re.compile(r"[vb]\d+", re.I)
_WHEN_COLUMNS = {c.label for t in TABLES.values() for c in t.columns if c.kind == "when"}
_LARGEST = re.compile(r"\b(?:largest|highest|longest|biggest|most|maximum)\b", re.I)
_SMALLEST = re.compile(r"\b(?:smallest|lowest|shortest|fewest|minimum|(?<!at )least)\b", re.I)


def _extreme(question: str, column: str, aggregate: str) -> str:
    """最大か最小か。質問の言葉で決まる時は、LLM の選択より優先する（誤差の worst は最大）"""
    largest, smallest = _LARGEST.search(question), _SMALLEST.search(question)
    best, worst = (re.search(rf"\b{w}\b", question, re.I) for w in ("best", "worst"))
    if column.endswith("誤差"):
        largest, smallest = largest or worst, smallest or best
    if aggregate not in (AGGREGATE_NAMES[MAX], AGGREGATE_NAMES[MIN]) or (
        bool(largest) == bool(smallest)
    ):
        return aggregate
    return AGGREGATE_NAMES[MAX if largest else MIN]


def read_query(text: str, question: str) -> Optional[Query]:
    """LLM の英語の問い合わせを、日本語の名前の問い合わせにする。質問と合わない時は None"""
    try:
        data = json.loads(text)
        tables, names = table_names(), column_names()
        columns = [names[c] for c in data.get(COLUMNS) or []]
        filters: List[Dict[str, str]] = []
        copied = False
        for item in data.get(FILTERS) or []:
            value = str(item.get("value") or "").strip()
            if not value:
                continue
            if value.lower() == "avoid straight":  # 動きの名前は「avoid left」「straight」
                value = "straight"
            is_when = _japanese_when(value) != value
            if is_when and names[item["column"]] not in _WHEN_COLUMNS:
                copied = True  # 日付を版などの欄にも入れたもの
                continue
            if not _written(value, question):
                # 質問が言っていない版は、指示の例の v006 を写したもの。条件にしない
                if _VERSION.fullmatch(value):
                    copied = True
                    continue
                return None
            value = _fixed_values().get(value.lower(), _japanese_when(value))
            filters.append({"column": names[item["column"]], "value": value})
        if copied and not filters:  # 条件が写した版だけなら、どの行か分からない
            return None
        table, aggregate = tables[data[TABLE]], AGGREGATE_NAMES[data[AGGREGATE]]
        if columns and set(columns) <= _COUNTS_ROWS.get(table, set()):
            columns, aggregate = [], AGGREGATE_NAMES[ROWS]
        if len(columns) == 1:
            aggregate = _extreme(question, columns[0], aggregate)
        data = {
            RECORD: data.get(RECORD),
            TABLE: table,
            COLUMNS: columns,
            FILTERS: filters,
            AGGREGATE: aggregate,
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    query = parse_query(json.dumps(data, ensure_ascii=False))
    if query is None or not all(_about(question, c) for c in query.columns):
        return None
    return query
