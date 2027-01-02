"""記録の値を1つ聞く質問に、LLM を通さず、記録の値で答える。

小さな LLM は、13回を10回と数えたり、介入の回数を別の行と取り違えたりした（2026-12-16 の評価）。
値だけで答えになる質問はここで答え、理由、やり方、比べる話、日付を絞った話は LLM に任せる。
当てはまる話題が1つに決まらない時も任せる。
"""

import re
from typing import Any, Callable, Collection, Dict, List, NamedTuple, Optional

from src.operator_chat.language import listed, say, shown
from src.operator_chat.records import (
    LEVEL_TEXT,
    SIDE_TEXT,
    STAGE_TEXT,
    attention_text,
    gate_text,
    rate_text,
    when_text,
)


class ExactAnswer(NamedTuple):
    topic: str
    text: str
    title: str  # 根拠の名前
    href: str  # 根拠の画面


# 値を絞る語に見えるが、値だけで答えられる言い方
_PLAIN = re.compile(
    r"した(?:方|ほう)がいい|どんな(?:感じ|状況|状態|具合)|"
    # ゲート試験に落ちた理由は、記録に書いてある
    r"(?<=落ちた)(?:理由|原因)|(?<=不合格の)(?:理由|原因)|(?<=落ちたのは)(?:なぜ|なんで|どうして)|"
    r"(?:なぜ|なんで|どうして)(?=.{0,16}試験に(?:落ちた|不合格))"
)
# 値だけでは答えにならない話
_NEEDS_THOUGHT = re.compile(
    r"なぜ|なんで|どうして|理由|原因|どうやって|どうすれば|どうする|どんな|するには|すには|やすには|"
    r"らすには|るには|方法|手順|やり方|使い方|見方|とは|って何|意味|条件|基準|しきい値|設定|仕組み|"
    r"画面|どこ|ファイル|フォルダ|コマンド|ボタン|ツール|べき|ていい|方がいい[?？]|でいい|比べ|比較|"
    r"違い|より|先週|先月|昨日|今日|今週|今月|月|センチ|時の|前の|次の|一番長|一番多|一番少|予定|"
    r"会話|言えば|[うくぐすつぬぶむる]には"
)
_COUNT = (
    r"いくつ|何(?:件|個|回|本|枚|セッション|フレーム)|数(?:は|を|って)|回数|どれくらい|どのくらい"
)
_ANY = r"どれ|何|なに|どの|いくつ|教えて|は[?？]?$|って[?？]?$|の[?？]$|ある[?？]|[?？]$"


def _overview(topic: str, text: str) -> ExactAnswer:
    return ExactAnswer(topic, text, say("記録: 概要"), "#/overview")


def _about(model: Dict[str, Any], topic: str, text: str) -> ExactAnswer:
    version = model["version"]
    return ExactAnswer(topic, text, say("記録: モデル {0}", version), f"#/models/{version}")


# ---------------------------------------------------------------------------- 全体の値


def _sessions(view: Dict[str, Any]) -> str:
    s = view["summary"]
    return say(
        "走行データは {0} セッションです（{1} フレーム、合わせて {2} 分）。",
        s["sessions"],
        s["frames"],
        round(s["hours"] * 60, 1),
    )


def _unused(view: Dict[str, Any]) -> str:
    return say("学習に使っていないセッションは {0} 個です。", view["summary"]["unused_sessions"])


def _runs(view: Dict[str, Any]) -> str:
    return say("走行記録は {0} 回分あります。", view["summary"]["runs"])


def _models(view: Dict[str, Any]) -> str:
    s = view["summary"]
    return say("モデルは {0} 個です（うち有効なモデル {1} 個）。", s["models"], s["usable_models"])


def _latest(view: Dict[str, Any]) -> str:
    latest = view["summary"]["latest"]
    return say("最新のモデルは {0} です。", latest) if latest else say("モデルはまだありません。")


def _usable(view: Dict[str, Any]) -> str:
    s = view["summary"]
    if not s["usable_models"]:
        return say("有効なモデルはありません（0 個）。")
    return say(
        "有効なモデルは {0} 個で、最新は {1} です。", s["usable_models"], s["latest_approved"]
    )


def _deployed(view: Dict[str, Any]) -> str:
    deployed = view["summary"]["deployed"]
    if not deployed["version"]:
        return say("Pi へモデルを配った記録はありません。")
    return say(
        "Pi で使用中のモデルは {0} です（{1} にデプロイ）。",
        deployed["version"],
        when_text(deployed["at"]),
    )


def _body(view: Dict[str, Any]) -> str:
    current = view["summary"]["body_current"]
    return say("今の車体の版は {0} です。", current) if current else say("車体の版は未登録です。")


def _attention(view: Dict[str, Any]) -> str:
    items = view["attention"]
    if not items:
        return say("今、確認した方がいいことはありません。")
    lines = "\n".join(
        f"- {say(LEVEL_TEXT.get(i['level'], ''))}: {attention_text(i)}" for i in items
    )
    return say("確認した方がいいことは {0} 件です。\n{1}", len(items), lines)


# ---------------------------------------------------------------------------- モデルの値


def _gate(model: Dict[str, Any], text: str) -> Optional[str]:
    gate, version = model["gate"], model["version"]
    sides = [
        side
        for side, word in (
            ("left", "左"),
            ("right", "右"),
            ("straight", "まっすぐ|直進"),
        )
        if re.search(word, text)
    ]
    if gate and gate["current"] and len(sides) == 1 and sides[0] in gate["by_kind"]:
        kind = gate["by_kind"][sides[0]]
        need = (gate["min_rate"] or {}).get(sides[0])
        standard = say("、基準は {0} 以上", rate_text(need)) if need is not None else ""
        return say(
            "{0} のゲート試験で、「{1}」の合格率は {2} です（{3}/{4}{5}）。",
            version,
            SIDE_TEXT[sides[0]],
            rate_text(kind["rate"]),
            kind["passed"],
            kind["cases"],
            standard,
        )
    return say("{0} のゲート試験: {1}", version, gate_text(gate))


def _error(model: Dict[str, Any], text: str) -> Optional[str]:
    if model["validation_deg"] is None:
        return None
    return say(
        "{0} の、検証データでの舵角の誤差は平均 {1}° です。",
        model["version"],
        model["validation_deg"],
    )


def _human(model: Dict[str, Any], text: str) -> Optional[str]:
    field = model["field"]
    if field["human"] is None or not field["runs"]:
        return None
    per = say("、10分あたり {0} 回", field["human_per_10min"]) if field["human_per_10min"] else ""
    return say(
        "{0} の走行では、人の介入は合わせて {1} 回です（走行 {2} 回、自律 {3} 分{4}）。",
        model["version"],
        field["human"],
        field["runs"],
        field["autonomous_min"],
        per,
    )


def _safety(model: Dict[str, Any], text: str) -> Optional[str]:
    field = model["field"]
    if field["safety"] is None or not field["runs"]:
        return None
    return say(
        "{0} の走行では、安全停止は合わせて {1} 回です（走行 {2} 回、自律 {3} 分）。",
        model["version"],
        field["safety"],
        field["runs"],
        field["autonomous_min"],
    )


def _weak(model: Dict[str, Any], text: str) -> Optional[str]:
    gate = model["gate"]
    if not gate or not gate["current"]:
        return None
    rates = {
        side: kind["rate"] for side, kind in gate["by_kind"].items() if kind["rate"] is not None
    }
    if not rates:
        return None
    side = min(rates, key=rates.get) if "苦手" in text else max(rates, key=rates.get)
    word = say("苦手") if "苦手" in text else say("得意")
    each = listed(f"{say(SIDE_TEXT.get(s, s))} {rate_text(r)}" for s, r in rates.items())
    return say(
        "{0} がいちばん{1}なのは「{2}」動きです（ゲート試験の合格率: {3}）。",
        model["version"],
        word,
        SIDE_TEXT.get(side, side),
        each,
    )


def _trained(model: Dict[str, Any], text: str) -> str:
    return say(
        "{0} は {1} セッション、{2} サンプルで学習しました。",
        model["version"],
        model["sessions"],
        model["total_samples"],
    )


def _learning(model: Dict[str, Any], text: str) -> str:
    """学習状況のまとめ。学習、試験、走行の順に、記録にある値だけを並べる"""
    gate, field = model["gate"], model["field"]
    lines = [say("採否: {0}", STAGE_TEXT.get(model["stage"], model["stage"]))]
    if model["validation_deg"] is not None:
        lines.append(say("検証データでの舵角の誤差: 平均 {0}°", model["validation_deg"]))
    if gate and gate["current"]:
        rates = []
        for side, kind in gate["by_kind"].items():
            need = (gate["min_rate"] or {}).get(side)
            short = kind["rate"] is not None and need is not None and kind["rate"] < need
            rates.append(
                f"{say(SIDE_TEXT.get(side, side))} {rate_text(kind['rate'])}"
                + (say("（基準 {0} に届かない）", rate_text(need)) if short else "")
            )
        verdict = say("合格") if gate["passed"] else say("不合格")
        lines.append(say("ゲート試験: {0}。合格率は {1}", verdict, listed(rates)))
    else:
        lines.append(say("ゲート試験: {0}", gate_text(gate)))
    if field["runs"]:
        lines.append(
            say(
                "Pi での走行: {0} 回、自律 {1} 分、人の介入 {2} 回",
                field["runs"],
                field["autonomous_min"],
                field["human"],
            )
        )
    else:
        lines.append(say("Pi での走行: まだ記録がない"))
    made = when_text(model["created_at"], clock=False)
    return "\n".join(
        [say("{0}（{1}）。", _trained(model, text)[:-1], made), *(f"- {x}" for x in lines)]
    )


def _training_now(view: Dict[str, Any]) -> str:
    """学習のジョブが動いていれば、そのこと。「学習状況は？」は、今の進み具合のこともある"""
    for job in view["jobs"]:
        if job["status"] == "running" and "学習" in job["title"]:
            since = when_text(job["started_at"])
            return say("\n- 今、「{0}」のジョブが実行中（{1} から）", shown(job["title"]), since)
    return ""


# ---------------------------------------------------------------------------- 話題を決める

_OVERVIEW: List[tuple[str, str, Callable[[Dict[str, Any]], str]]] = [
    ("sessions", rf"セッション.*(?:{_COUNT})", _sessions),
    ("frames", rf"フレーム.*(?:{_COUNT})|(?:画像|データ).*何(?:枚|フレーム)", _sessions),
    ("unused", rf"(?:使っていない|使ってない|未使用の).*セッション.*(?:{_COUNT}|{_ANY})", _unused),
    ("runs", rf"走行(?:の)?記録.*(?:{_COUNT})|(?:何回|走った回数).*走|走った回数", _runs),
    ("models", r"モデル(?:は|って|の数).*(?:何個|いくつ)(?!.*有効)", _models),
    ("latest", rf"(?:最新|一番新しい|いちばん新しい)の?モデル.*(?:{_ANY})", _latest),
    ("usable", rf"有効な(?:モデル|版).*(?:{_ANY})|有効になっ.*モデル.*(?:{_ANY})", _usable),
    (
        "deployed",
        r"(?:Pi|ラズパイ).*(?:入って|使って|使用中|動いて).*(?:モデル|版)|"
        r"(?:最後|直近|前回)に?.*(?:デプロイ|配った|配布).*いつ|いつ.*(?:デプロイした|配った)",
        _deployed,
    ),
    ("body", r"(?:今|現在|いま)の車体の版|車体の版(?:は|って)", _body),
    (
        "attention",
        r"(?:確認|注意)した(?:方|ほう)がいい(?:こと|もの)|確認すること(?:は|を)",
        _attention,
    ),
]
_MODEL: List[tuple[str, str, Callable[[Dict[str, Any], str], Optional[str]]]] = [
    (
        "gate",
        r"(?:左|右|まっすぐ|直進).*合格率|ゲート.*(?:結果|内訳|合格率|合格した|受かった)|"
        r"試験(?:に落ちた|に?の?不合格)",
        _gate,
    ),
    ("error", rf"誤差.*(?:{_COUNT}|何度|{_ANY})", _error),
    ("human", rf"介入.*(?:{_COUNT})", _human),
    ("safety", rf"安全停止.*(?:{_COUNT})", _safety),
    ("weak", r"(?:苦手|得意).*(?:動き|どっち|どちら|どれ|左右|何|なの)", _weak),
    ("trained", r"v\d{3}.*何(?:セッション|サンプル).*学習", _trained),
    (
        "learning",
        r"学習の?(?:状況|状態|調子|具合|進み|進捗|成果|結果)|学習(?:は|って)どう|"
        r"モデルの(?:状況|状態|調子|成績)",
        _learning,
    ),
]
# 広い話題より、細かい話題を先に見る（「学習に使っていないセッションは何個？」は unused）
_NARROWER = {
    "unused": {"sessions"},
    "trained": {"sessions"},
    "usable": {"models"},
    "frames": {"sessions"},
}


def versions(text: str) -> List[str]:
    """文に出てくるモデルの版（重なりは除く）"""
    return list(dict.fromkeys(re.findall(r"(?<![A-Za-z0-9])v\d{3}(?!\d)", text)))


_NAMED_ROW = re.compile(r"[A-Za-z0-9]+_[A-Za-z0-9_]+")


def exact_answer(
    text: str, view: Dict[str, Any], talking_about: Collection[str] = ()
) -> Optional[ExactAnswer]:
    """値だけで答えになる質問なら、その答え。迷う時は None。

    `talking_about` は直前までの話に出たモデルの版。「誤差は？」のように版を言わない質問で使う
    """
    text = re.sub(r"\s", "", text)
    # 「ゲート試験で、右へ避ける…」の「より」「月」などの語は、値を絞る話なので任せる
    if len(text) > 45 or _NEEDS_THOUGHT.search(_PLAIN.sub("", text)):
        return None
    summary = view["summary"]
    named = re.findall(r"v\d{3}", text)
    if re.search(r"(?<![a-z])b\d", text) or len(named) > 1:
        return None
    # セッションや交差検証の名前（20261113_001948、auto_8sessions）を名指しした質問は、
    # ここの値では答えられない。全体のフレーム数や v006 の誤差を答えていた（2026-12-20）
    if _NAMED_ROW.search(text):
        return None
    found = [(t, make) for t, pattern, make in _OVERVIEW if re.search(pattern, text)]
    model_topics = [(t, make) for t, pattern, make in _MODEL if re.search(pattern, text)]
    topics = {t for t, _ in found} | {t for t, _ in model_topics}
    topics -= {wide for topic in topics for wide in _NARROWER.get(topic, ())}
    if model_topics:
        topics -= {"latest", "deployed"}  # 「最新モデルの…」は、どのモデルかを言っただけ
    if len(topics) != 1:
        return None
    topic = topics.pop()
    for name, make in found:
        if name == topic and not named:
            answer = _overview(topic, make(view))
            return answer._replace(href="#/runs") if topic == "runs" else answer
    in_use = summary["deployed"]["version"] if re.search(r"今の|使用中|使って", text) else None
    version = named[0] if named else in_use
    if version is None and talking_about and not re.search(r"最新|新しい", text):
        if len(talking_about) > 1:
            return None  # どの版の話か、会話の流れから LLM に読み取らせる
        (version,) = talking_about
    version = version or summary["latest"]
    model = next((m for m in view["models"] if m["version"] == version), None)
    for name, make in model_topics:
        if name == topic and model:
            value = make(model, text)
            if topic == "learning":
                value += _training_now(view)
            return _about(model, topic, value) if value else None
    return None
