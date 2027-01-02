"""記録の数字の質問を、LLM が選んだ問い合わせでコードが答える。

docs/ja/CHAT_DESIGN.md の 3.3。

LLM には記録の行を読ませて数を書かせない。決めた形（JSON）で「どの表の、どの行を、どの欄で、
どう集めるか」だけを選ばせ、値と計算（数える、足す、一番を選ぶ）はここで記録から出す。
NeuraCPU で、別の行や欄の値を書く、数え間違える、が外れの多くだった（2026-12-20、20問中11問）。

- 表と欄は、LLM に渡してよい欄（src/facts/shared_view.py）だけから作る
- 当てはまる行がない、値を聞いたのに行が2つ以上ある、のように迷う時は答えない（None）。
  その時は、これまでどおり根拠を読ませて LLM が答える
"""

import calendar
import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

from src.facts.docs import tokens
from src.operator_chat.language import in_english, listed, say, word
from src.operator_chat.records import ACTION_TEXT, SIDE_TEXT, STAGE_TEXT, rate_text, when_text

View = Dict[str, Any]

VALUE, SUM, MAX, MIN, MEAN, ROWS = (
    "欄の値",
    "欄の合計",
    "欄の最大",
    "欄の最小",
    "欄の平均",
    "行の数",
)
AGGREGATES = (VALUE, SUM, MAX, MIN, MEAN, ROWS)
MAX_VALUE_COLUMNS = 3


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    unit: str = ""
    kind: str = "number"  # number / text / when（日時）/ rate（割合。0〜1 で持つ）


@dataclass(frozen=True)
class Table:
    label: str  # 答えの文に使う名前
    href: str  # 根拠のリンク（Control Center の画面）
    columns: Sequence[Column]
    rows: Callable[[View], List[Dict[str, Any]]]
    name_key: str  # 一番を選んだ時に、どの行かを伝える欄


def _models(view: View) -> List[Dict[str, Any]]:
    rows = []
    for m in view["models"]:
        field, params = m.get("field") or {}, m.get("params") or {}
        rows.append(
            {
                "version": m["version"],
                "created_at": m["created_at"],
                "stage": STAGE_TEXT.get(m["stage"], m["stage"]),
                "deployed": "はい" if m["deployed"] else "いいえ",
                "train_samples": m["train_samples"],
                "val_samples": m["val_samples"],
                "total_samples": m["total_samples"],
                "sessions": m.get("sessions"),
                "epochs": params.get("epochs"),
                "batch_size": params.get("batch_size"),
                "lr": params.get("lr"),
                "validation_deg": m.get("validation_deg"),
                "field_runs": field.get("runs"),
                "autonomous_min": field.get("autonomous_min"),
                "human": field.get("human"),
                "safety": field.get("safety"),
                "human_per_10min": field.get("human_per_10min"),
            }
        )
    return rows


def _gate(view: View) -> List[Dict[str, Any]]:
    rows = []
    for m in view["models"]:
        gate = m.get("gate") or {}
        if not gate.get("current"):
            continue
        for side, kind in (gate.get("by_kind") or {}).items():
            rows.append(
                {
                    "version": m["version"],
                    "side": SIDE_TEXT.get(side, side),
                    "rate": kind.get("rate"),
                    "passed": kind.get("passed"),
                    "cases": kind.get("cases"),
                    "min_rate": (gate.get("min_rate") or {}).get(side),
                    "tested_at": gate.get("tested_at"),
                }
            )
    return rows


def _runs(view: View) -> List[Dict[str, Any]]:
    return [
        {
            "started_at": r["started_at"],
            "where": "Pi" if r["where"] == "pi" else "PC",
            "model": r["model_version"],
            "body": r["body_version"],
            "autonomous_s": round(r["autonomous_s"] or 0),
            "human": r["human"],
            "safety": r["safety"],
        }
        for r in view["runs"]
    ]


def _sessions(view: View) -> List[Dict[str, Any]]:
    rows = []
    for s in view["sessions"]:
        share = s.get("distribution") or {}
        rows.append(
            {
                "session_id": s["session_id"],
                "frames": s["frames"],
                "duration_sec": s["duration_sec"],
                "left": share.get("left_ratio"),
                "straight": share.get("straight_ratio"),
                "right": share.get("right_ratio"),
                "body": s["body_version"],
                "used_by": "、".join(s["used_by"]) or "なし",
            }
        )
    return rows


def _cv(view: View) -> List[Dict[str, Any]]:
    return [
        {
            "name": c["name"],
            "modified_at": c["modified_at"],
            "folds": c["folds"],
            "steering_mae_deg": c["steering_mae_deg"],
            "current_deg": c["current_deg"],
            "candidate_deg": c["candidate_deg"],
        }
        for c in view["cv"]
    ]


def _deployments(view: View) -> List[Dict[str, Any]]:
    return [
        {
            "at": d["at"],
            "version": d["version"] or "",
            "action": ACTION_TEXT.get(d["action"], d["action"]),
            "result": "成功" if d["ok"] else "失敗",
            "gate_skipped": "はい" if d["gate_skipped"] else "いいえ",
        }
        for d in view["deployments"]
    ]


def _bodies(view: View) -> List[Dict[str, Any]]:
    return [
        {
            "id": b["id"],
            "title": b["title"],
            "since": b["since"],
            "sessions": b["sessions"],
            "frames": b["frames"],
            "runs": b["runs"],
            "current": "はい" if b["current"] else "いいえ",
        }
        for b in view["bodies"]
    ]


TIMES = "回"
ENGLISH_UNITS = {"分": "min", "秒": "s", "°": "°"}
TABLES: Dict[str, Table] = {
    "モデル": Table(
        "モデル",
        "#/models",
        (
            Column("version", "版", kind="text"),
            Column("created_at", "作った日時", kind="when"),
            Column("stage", "採否", kind="text"),
            Column("deployed", "Pi で使用中", kind="text"),
            Column("train_samples", "学習のサンプル数", "サンプル"),
            Column("val_samples", "検証のサンプル数", "サンプル"),
            Column("total_samples", "全体のサンプル数", "サンプル"),
            Column("sessions", "学習に使ったセッション数", "セッション"),
            Column("epochs", "エポック", "エポック"),
            Column("batch_size", "バッチの大きさ"),
            Column("lr", "学習率"),
            Column("validation_deg", "検証の舵角の誤差", "°"),
            Column("field_runs", "Pi で走った回数", TIMES),
            Column("autonomous_min", "Pi で自律で走った分", "分"),
            Column("human", "人の介入の回数", TIMES),
            Column("safety", "安全停止の回数", TIMES),
            Column("human_per_10min", "10分あたりの人の介入", TIMES),
        ),
        _models,
        "version",
    ),
    "ゲート試験": Table(
        "ゲート試験",
        "#/models",
        (
            Column("version", "版", kind="text"),
            Column("side", "動き", kind="text"),
            Column("rate", "合格率", kind="rate"),
            Column("passed", "合格した数", "回"),
            Column("cases", "試した数", "回"),
            Column("min_rate", "基準の合格率", kind="rate"),
            Column("tested_at", "試した日時", kind="when"),
        ),
        _gate,
        "side",
    ),
    "走行記録": Table(
        "走行記録",
        "#/runs",
        (
            Column("started_at", "日時", kind="when"),
            Column("where", "場所", kind="text"),
            Column("model", "版", kind="text"),
            Column("body", "車体", kind="text"),
            Column("autonomous_s", "自律で走った秒", "秒"),
            Column("human", "人の介入の回数", TIMES),
            Column("safety", "安全停止の回数", TIMES),
        ),
        _runs,
        "started_at",
    ),
    "セッション": Table(
        "走行データのセッション",
        "#/data",
        (
            Column("session_id", "名前", kind="text"),
            Column("frames", "フレーム数", "フレーム"),
            Column("duration_sec", "長さの秒", "秒"),
            Column("left", "左の割合", kind="rate"),
            Column("straight", "直進の割合", kind="rate"),
            Column("right", "右の割合", kind="rate"),
            Column("body", "車体", kind="text"),
            Column("used_by", "学習に使ったモデル", kind="text"),
        ),
        _sessions,
        "session_id",
    ),
    "交差検証": Table(
        "交差検証",
        "#/compare",
        (
            Column("name", "名前", kind="text"),
            Column("modified_at", "日時", kind="when"),
            Column("folds", "分割数"),
            Column("steering_mae_deg", "舵角の誤差", "°"),
            Column("current_deg", "今の条件の誤差", "°"),
            Column("candidate_deg", "候補の条件の誤差", "°"),
        ),
        _cv,
        "name",
    ),
    "デプロイ": Table(
        "デプロイ",
        "#/deploy",
        (
            Column("at", "日時", kind="when"),
            Column("version", "版", kind="text"),
            Column("action", "動作", kind="text"),
            Column("result", "結果", kind="text"),
            Column("gate_skipped", "ゲート試験を飛ばした", kind="text"),
        ),
        _deployments,
        "at",
    ),
    "車体の版": Table(
        "車体の版",
        "#/body",
        (
            Column("id", "版", kind="text"),
            Column("title", "説明", kind="text"),
            Column("since", "使い始めた日", kind="when"),
            Column("sessions", "セッション数", "セッション"),
            Column("frames", "フレーム数", "フレーム"),
            Column("runs", "走行の回数", TIMES),
            Column("current", "今の車体", kind="text"),
        ),
        _bodies,
        "id",
    ),
}
COLUMN_LABELS = sorted({c.label for t in TABLES.values() for c in t.columns})


# JSON の鍵。NeuraCPU は鍵を名前の順に書いた（2026-12-20）ので、決める順（記録の質問か、表、
# 答える欄、行、集め方）に名前を付ける。集め方を先に書かせると、欄を見ずに「行の数」を選んでいた
RECORD, TABLE, COLUMNS, FILTERS, AGGREGATE = (
    "step1_record",
    "step2_table",
    "step3_columns",
    "step4_filters",
    "step5_aggregate",
)


def query_schema() -> Dict[str, Any]:
    """LLM に選ばせる問い合わせの形（Ollama の format に渡す JSON Schema）"""
    column = {"type": "string", "enum": COLUMN_LABELS}
    return {
        "type": "object",
        "properties": {
            RECORD: {"type": "boolean"},
            TABLE: {"type": "string", "enum": list(TABLES)},
            COLUMNS: {"type": "array", "items": column},
            FILTERS: {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"column": column, "value": {"type": "string"}},
                    "required": ["column", "value"],
                },
            },
            AGGREGATE: {"type": "string", "enum": list(AGGREGATES)},
        },
        "required": [RECORD, TABLE, COLUMNS, FILTERS, AGGREGATE],
    }


def _example(question: str, table: str, columns, filters, aggregate: str, record=True) -> str:
    data = {
        RECORD: record,
        TABLE: table,
        COLUMNS: list(columns),
        FILTERS: [{"column": c, "value": v} for c, v in filters],
        AGGREGATE: aggregate,
    }
    return f"例: 「{question}」→ {json.dumps(data, ensure_ascii=False)}\n"


def query_prompt() -> str:
    tables = "\n".join(
        f"- {name}: {'、'.join(c.label for c in table.columns)}" for name, table in TABLES.items()
    )
    return (
        "PiCar-X の開発の記録について聞かれた質問を、記録の表への問い合わせにする。"
        "JSON だけを書く。\n"
        "表と欄:\n"
        f"{tables}\n"
        "決まり:\n"
        f"- {RECORD}: 記録の表の値や数で答えられる質問なら true。やり方、理由、意味、画面、"
        "これからどうするか、記録の表にないことを聞く質問なら false\n"
        f"- {TABLE}: 使う表。欄は、その表の欄だけを使う\n"
        f"- {COLUMNS}: 答えになる値の欄（3つまで）。行の数を答える時だけ空\n"
        f"- {FILTERS}: 行の絞り込み。質問に出た版（v006、b2）、名前、日付（11月15日）、"
        "時刻（17:29）、動き（左へ避ける）、結果（失敗）などを、その値が入っている欄で絞る。"
        "絞らない時は空\n"
        f"- {AGGREGATE}: 欄の値（1つの行の値）、欄の合計、欄の最大、欄の最小、欄の平均、"
        "行の数（行がいくつあるか）\n"
        "- 「何回」「何件」と聞かれても、その数が入った欄（〜の回数、〜した数、〜数）があれば、"
        "その欄を選ぶ。行の数は、走行やデプロイなどの行そのものがいくつあるかを聞かれた時だけ\n"
        + _example("b1 の車体で走った回数は？", "車体の版", ["走行の回数"], [("版", "b1")], VALUE)
        + _example(
            "v006 が Pi で走った回数は？", "モデル", ["Pi で走った回数"], [("版", "v006")], VALUE
        )
        + _example("成功したデプロイは何回？", "デプロイ", [], [("結果", "成功")], ROWS)
        + _example("モデルを有効にするには？", "モデル", [], [], VALUE, record=False)
    )


class Query(NamedTuple):
    table: str
    filters: List[tuple]  # (欄の名前, 値)
    aggregate: str
    columns: List[str]


# 欄の名前と質問が同じことを指しているかを見る語: 漢字1字、カタカナ2字、英数字の並び。
# 「何」「数」「回」はどの数の質問にも出るので見ない
_WORD = re.compile(r"[一-龥々]|[ァ-ヴー]{2}|[A-Za-z0-9_]+")
_ANY_NUMBER = {"何", "数", "回", "値"}


def _words(text: str) -> set:
    words = set()
    for part in _WORD.findall(text):
        if re.fullmatch(r"[ァ-ヴー]+", part):
            continue
        words.add(part.lower())
    for run in re.findall(r"[ァ-ヴー]+", text):
        words |= {run[i : i + 2] for i in range(len(run) - 1)}
    return words - _ANY_NUMBER


# 版（v006、b2）、日付、セッションの名前。記録の行を名指ししている
_ROW_NAME = re.compile(r"(?<![A-Za-z0-9])[vb]\d+|\d+月\d+日|\d{8}", re.I)


@lru_cache(maxsize=1)
def _record_words() -> tuple:
    """表と欄の名前の語と、決まった値（「右へ避ける」「失敗」）。表の作りから取り、手で足さない"""
    names = [*TABLES, *(t.label for t in TABLES.values()), *COLUMN_LABELS]
    words = {word for name in names for word in _terms(name)}
    fixed = [*STAGE_TEXT.values(), *SIDE_TEXT.values(), *ACTION_TEXT.values(), "成功", "失敗"]
    return words, tuple(value.split("（")[0] for value in fixed)


def _terms(text: str) -> set:
    """2文字以上の語。ひらがなを含む切れ端（「する」「のデ」）は、どの質問にも当たるので外す"""
    return {t for t in tokens(text) if len(t) > 1 and not re.search(r"[ぁ-ん]", t)}


def may_ask_records(question: str) -> bool:
    """記録の表の質問かもしれないか。違えば、LLM に問い合わせを作らせない（1回3〜4秒）"""
    words, values = _record_words()
    if _ROW_NAME.search(question) or any(value in question for value in values):
        return True
    return bool(_terms(question) & words)


def fits_question(query: "Query", question: str) -> bool:
    """問い合わせが質問から作られているか。答える欄はどれも質問と語を分け合い、絞り込みの値は
    質問に書いてある。「確認した方がいいことはある？」に、モデルのエポックとバッチを選んでいた"""
    asked = _words(question)
    if any(not (_words(label) & asked) for label in query.columns):
        return False
    plain = _plain(question)
    return all(_plain(value) in plain for _, value in query.filters)


def parse_query(text: str) -> Optional[Query]:
    """LLM の JSON を読む。記録の質問でない時、形が合わない時は None"""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get(RECORD) is not True:
        return None
    name = data.get(TABLE)
    aggregate = data.get(AGGREGATE)
    if name not in TABLES or aggregate not in AGGREGATES:
        return None
    known = set(COLUMN_LABELS)
    filters = []
    for item in data.get(FILTERS) or []:
        # 表にない欄の絞り込みは、値の入った欄を run_query が探す
        if not isinstance(item, dict) or item.get("column") not in known:
            return None
        value = str(item.get("value") or "").strip()
        if value:
            filters.append((item["column"], value))
    columns = [c for c in data.get(COLUMNS) or [] if isinstance(c, str)]
    if any(c not in known for c in columns):
        return None
    columns = list(dict.fromkeys(columns))
    if len(columns) > MAX_VALUE_COLUMNS:
        return None
    name, columns = _table_for(name, columns, aggregate)
    if name is None:
        return None
    table = TABLES[name]
    # 数の欄を選んだのに「行の数」なのは、欄の数を聞かれている（「安全停止は何回？」）。
    # 数の欄1つなら、当てはまる行の合計（1つの行なら、その行の値）。
    # 文字の欄（結果、動き）を選んだ時は、行の数のまま（「失敗したデプロイは何回？」）
    if aggregate == ROWS and columns:
        kinds = {c.label: c.kind for c in table.columns}
        if len(columns) == 1 and kinds[columns[0]] == "number":
            aggregate = SUM
        elif all(kinds[c] in ("number", "rate") for c in columns):
            aggregate = VALUE
        else:
            columns = []
    if aggregate == VALUE and not columns:
        return None
    if aggregate not in (VALUE, ROWS) and len(columns) != 1:
        return None
    return Query(name, filters, aggregate, columns)


def _table_for(name: str, columns: List[str], aggregate: str):
    """答える欄がない表を選んだ時の表。NeuraCPU は欄が合っていても、表を取り違えた
    （「auto_8sessions の舵角の誤差」をセッションの表で引いた。2026-12-20）。
    - 行の数は、選んだ表の行を数える。表にない欄は使わないので外す
    - それ以外は、答える欄をみな持つ表が1つだけなら、その表。ないか2つ以上なら迷うので None
    """
    labels = {c.label for c in TABLES[name].columns}
    if all(c in labels for c in columns):
        return name, columns
    if aggregate == ROWS:
        return name, [c for c in columns if c in labels]
    holders = [
        other for other, table in TABLES.items() if set(columns) <= {c.label for c in table.columns}
    ]
    return (holders[0], columns) if len(holders) == 1 else (None, columns)


# ------------------------------------------------------------------ 計算


def _plain(text: str) -> str:
    return re.sub(r"[\s　、。「」]", "", str(text)).lower()


_DAY = re.compile(r"(?:(\d{4})[年/-])?(\d{1,2})[月/-](\d{1,2})日?")
_CLOCK = re.compile(r"(\d{1,2})(?:[:：]|時)(\d{1,2})分?")


def _matches_when(value: str, cell: Any) -> bool:
    """「11月15日」「2026-11-15」「11月15日 17:29」「17時29分」と、記録の日時を比べる"""
    try:
        at = datetime.fromisoformat(str(cell))
    except ValueError:
        return False
    day, clock = _DAY.search(value), _CLOCK.search(value)
    if not day and not clock:
        return False
    if day:
        year, month, date = day.groups()
        if (year and int(year) != at.year) or int(month) != at.month or int(date) != at.day:
            return False
    if clock and (int(clock.group(1)) != at.hour or int(clock.group(2)) != at.minute):
        return False
    return True


def _matches(column: Column, value: str, cell: Any) -> bool:
    if cell is None:
        return False
    if column.kind == "when":
        return _matches_when(value, cell)
    if column.kind in ("number", "rate"):
        number = re.search(r"-?\d+(?:\.\d+)?", value)
        if not number:
            return False
        wanted = float(number.group())
        if column.kind == "rate" and ("%" in value or wanted > 1):
            wanted /= 100
        return abs(float(cell) - wanted) < 1e-9
    want, have = _plain(value), _plain(cell)
    if not want or not have:
        return False
    # 「左」は「左へ避ける」に、「セッション 20261112_235654」は「20261112_235654」に当たる。
    # 「はい」のような短い値は、長い語の中の文字に当てない
    return want == have or want in have or (len(have) >= 4 and have in want)


def _shown(column: Column, value: Any) -> str:
    if value is None:
        return say("不明")
    if column.kind == "rate":
        return rate_text(value)
    if column.kind == "when":
        return when_text(str(value))
    if isinstance(value, float):
        value = round(value, 3)
        value = int(value) if value == int(value) else value
    unit = column.unit
    if in_english():  # 何の数かは欄の名前で分かるので、時間の単位だけを書く
        value, unit = word(value), ENGLISH_UNITS.get(unit, "")
    if not unit:
        return str(value)
    return f"{value}{unit}" if unit in ("°", "%") else f"{value} {unit}"


def _where_text(value: str) -> str:
    """絞り込みの値を、答えの言葉で書く。英語では「11月15日」を「Nov 15」にする"""
    if not in_english():
        return value

    def day(found: re.Match) -> str:
        year, month, date = found.groups()
        return f"{calendar.month_abbr[int(month)]} {date}" + (f", {year}" if year else "")

    return re.sub(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日", day, word(value))


class QueryAnswer(NamedTuple):
    text: str
    title: str
    href: str


def _rows_where(table: Table, column: Column, value: str, rows):
    same = [r for r in rows if column.kind == "text" and _plain(value) == _plain(r.get(column.key))]
    # 「auto_8sessions」は、「auto_8sessions_turn」ではなく同じ名前の行
    return same or [r for r in rows if _matches(column, value, r.get(column.key))]


def _filter_column(table: Table, column: Optional[Column], value: str, rows) -> Optional[Column]:
    """値を別の欄に入れた絞り込み（「学習のサンプル数 = v006」）は、その値がそのまま入った欄が
    1つだけなら、その欄で絞る。迷う時は、選んだ欄のまま。

    表にない欄の絞り込み（セッションの表を「日時 = 20261113_001948」で）は、値がそのまま入った
    欄、なければ値が当たる文字か日時の欄が1つだけの時に、その欄。迷う時は None"""
    if column is not None and _rows_where(table, column, value, rows):
        return column
    exact = [
        c
        for c in table.columns
        if c.kind == "text" and any(_plain(value) == _plain(r.get(c.key)) for r in rows)
    ]
    if len(exact) == 1 or column is not None:
        return exact[0] if len(exact) == 1 else column
    # 数の欄は見ない（「v006」の 6 がエポックに当たる）
    near = [
        c
        for c in table.columns
        if c.kind in ("text", "when") and any(_matches(c, value, r.get(c.key)) for r in rows)
    ]
    return near[0] if len(near) == 1 else None


def run_query(query: Query, view: View) -> Optional[QueryAnswer]:
    """問い合わせの答え。迷う時（当てはまる行がない、値の行が2つ以上）は None"""
    table = TABLES[query.table]
    by_label = {c.label: c for c in table.columns}
    rows = table.rows(view)
    where = []
    for label, value in query.filters:
        column = _filter_column(table, by_label.get(label), value, rows)
        if column is None:
            return None
        rows = _rows_where(table, column, value, rows)
        where.append(f"{say(column.label)} {_where_text(value)}")
    if not rows:
        return None
    subject = say("{0}（{1}）", table.label, listed(where)) if where else say(table.label)
    source = QueryAnswer("", say("記録: {0}", table.label), table.href)
    if query.aggregate == ROWS:
        return source._replace(text=say("{0}は {1} 件です。", subject, len(rows)))
    columns = [by_label[label] for label in query.columns]
    aggregate = query.aggregate
    if aggregate == VALUE and not query.filters and len(rows) == 1:
        # 1つの行の値なのに、質問はどの行かを言っていない。表に行が1つしかないから答えが
        # 出るだけで、記録を聞いた質問とは限らない（「モデルを採用したかどうかはどこに
        # 書いてある」に採否を、「「データを検証」は何を確かめ直す？」にサンプル数を答えた）
        return None
    if len(rows) == 1 and aggregate != VALUE:
        aggregate = VALUE  # 1つの行の合計や一番は、その行の値
    if aggregate == VALUE:
        if len(rows) != 1:
            # 「11月16日の走行で安全停止は何回？」は、その日の走行の合計。絞らずに全部の行の
            # 値を聞いた時は、どの行かが抜けているかもしれないので答えない（「安全停止が一番
            # 多かった走行は何回止まった？」に、全部の走行の合計を答えた。2026-12-20）
            one = len(columns) == 1 and columns[0].kind == "number"
            if one and columns[0].unit == TIMES and query.filters:
                aggregate = SUM
            else:
                return None
        else:
            parts = [say("{0}は {1}", c.label, _shown(c, rows[0].get(c.key))) for c in columns]
            return source._replace(text=say("{0}の{1}です。", subject, listed(parts)))
    column = columns[0]
    values = [(r.get(column.key), r) for r in rows if isinstance(r.get(column.key), (int, float))]
    if column.kind not in ("number", "rate") or not values:
        return None
    if aggregate == SUM:
        total = sum(v for v, _ in values)
        return source._replace(
            text=say(
                "{0}の{1}は、合計 {2}です（{3} 件）。",
                subject,
                column.label,
                _shown(column, total),
                len(values),
            )
        )
    if aggregate == MEAN:
        mean = sum(v for v, _ in values) / len(values)
        return source._replace(
            text=say(
                "{0}の{1}は、平均 {2}です（{3} 件）。",
                subject,
                column.label,
                _shown(column, mean),
                len(values),
            )
        )
    pick = max if aggregate == MAX else min
    value, row = pick(values, key=lambda item: item[0])
    name = next(c for c in table.columns if c.key == table.name_key)
    which = _shown(name, row.get(name.key))
    extreme = "一番大きい" if aggregate == MAX else "一番小さい"
    return source._replace(
        text=say(
            "{0}で{1}が{2}のは {3} で、{4}です。",
            subject,
            column.label,
            extreme,
            which,
            _shown(column, value),
        )
    )
