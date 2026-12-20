"""記録の値を1つ聞く質問に、LLM を通さず、記録の値で答える。

小さな LLM は、13回を10回と数えたり、介入の回数を別の行と取り違えたりした（2026-12-16 の評価）。
値だけで答えになる質問はここで答え、理由、やり方、比べる話、日付を絞った話は LLM に任せる。
当てはまる話題が1つに決まらない時も任せる。
"""

import re
from typing import Any, Callable, Collection, Dict, List, NamedTuple, Optional

from src.operator_chat.records import (
    LEVEL_TEXT,
    SIDE_TEXT,
    STAGE_TEXT,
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
    return ExactAnswer(topic, text, "記録: 概要", "#/overview")


def _about(model: Dict[str, Any], topic: str, text: str) -> ExactAnswer:
    version = model["version"]
    return ExactAnswer(topic, text, f"記録: モデル {version}", f"#/models/{version}")


# ---------------------------------------------------------------------------- 全体の値


def _sessions(view: Dict[str, Any]) -> str:
    s = view["summary"]
    return (
        f"走行データは {s['sessions']} セッションです"
        f"（{s['frames']} フレーム、合わせて {round(s['hours'] * 60, 1)} 分）。"
    )


def _unused(view: Dict[str, Any]) -> str:
    return f"学習に使っていないセッションは {view['summary']['unused_sessions']} 個です。"


def _runs(view: Dict[str, Any]) -> str:
    return f"走行記録は {view['summary']['runs']} 回分あります。"


def _models(view: Dict[str, Any]) -> str:
    s = view["summary"]
    return f"モデルは {s['models']} 個です（うち有効なモデル {s['usable_models']} 個）。"


def _latest(view: Dict[str, Any]) -> str:
    latest = view["summary"]["latest"]
    return f"最新のモデルは {latest} です。" if latest else "モデルはまだありません。"


def _usable(view: Dict[str, Any]) -> str:
    s = view["summary"]
    if not s["usable_models"]:
        return "有効なモデルはありません（0 個）。"
    return f"有効なモデルは {s['usable_models']} 個で、最新は {s['latest_approved']} です。"


def _deployed(view: Dict[str, Any]) -> str:
    deployed = view["summary"]["deployed"]
    if not deployed["version"]:
        return "Pi へモデルを配った記録はありません。"
    return (
        f"Pi で使用中のモデルは {deployed['version']} です"
        f"（{when_text(deployed['at'])} にデプロイ）。"
    )


def _body(view: Dict[str, Any]) -> str:
    current = view["summary"]["body_current"]
    return f"今の車体の版は {current} です。" if current else "車体の版は未登録です。"


def _attention(view: Dict[str, Any]) -> str:
    items = view["attention"]
    if not items:
        return "今、確認した方がいいことはありません。"
    lines = "\n".join(f"- {LEVEL_TEXT.get(i['level'], '')}: {i['text']}" for i in items)
    return f"確認した方がいいことは {len(items)} 件です。\n{lines}"


# ---------------------------------------------------------------------------- モデルの値


def _gate(model: Dict[str, Any], text: str) -> Optional[str]:
    gate, version = model["gate"], model["version"]
    sides = [
        side
        for side, word in (("left", "左"), ("right", "右"), ("straight", "まっすぐ|直進"))
        if re.search(word, text)
    ]
    if gate and gate["current"] and len(sides) == 1 and sides[0] in gate["by_kind"]:
        kind = gate["by_kind"][sides[0]]
        need = (gate["min_rate"] or {}).get(sides[0])
        standard = f"、基準は {rate_text(need)} 以上" if need is not None else ""
        return (
            f"{version} のゲート試験で、「{SIDE_TEXT[sides[0]]}」の合格率は"
            f" {rate_text(kind['rate'])} です（{kind['passed']}/{kind['cases']}{standard}）。"
        )
    return f"{version} のゲート試験: {gate_text(gate)}"


def _error(model: Dict[str, Any], text: str) -> Optional[str]:
    if model["validation_deg"] is None:
        return None
    return (
        f"{model['version']} の、検証データでの舵角の誤差は平均 {model['validation_deg']}° です。"
    )


def _human(model: Dict[str, Any], text: str) -> Optional[str]:
    field = model["field"]
    if field["human"] is None or not field["runs"]:
        return None
    per = f"、10分あたり {field['human_per_10min']} 回" if field["human_per_10min"] else ""
    return (
        f"{model['version']} の走行では、人の介入は合わせて {field['human']} 回です"
        f"（走行 {field['runs']} 回、自律 {field['autonomous_min']} 分{per}）。"
    )


def _safety(model: Dict[str, Any], text: str) -> Optional[str]:
    field = model["field"]
    if field["safety"] is None or not field["runs"]:
        return None
    return (
        f"{model['version']} の走行では、安全停止は合わせて {field['safety']} 回です"
        f"（走行 {field['runs']} 回、自律 {field['autonomous_min']} 分）。"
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
    word = "苦手" if "苦手" in text else "得意"
    each = "、".join(f"{SIDE_TEXT.get(s, s)} {rate_text(r)}" for s, r in rates.items())
    return (
        f"{model['version']} がいちばん{word}なのは「{SIDE_TEXT.get(side, side)}」動きです"
        f"（ゲート試験の合格率: {each}）。"
    )


def _trained(model: Dict[str, Any], text: str) -> str:
    return (
        f"{model['version']} は {model['sessions']} セッション、"
        f"{model['total_samples']} サンプルで学習しました。"
    )


def _learning(model: Dict[str, Any], text: str) -> str:
    """学習状況のまとめ。学習、試験、走行の順に、記録にある値だけを並べる"""
    gate, field = model["gate"], model["field"]
    lines = [f"採否: {STAGE_TEXT.get(model['stage'], model['stage'])}"]
    if model["validation_deg"] is not None:
        lines.append(f"検証データでの舵角の誤差: 平均 {model['validation_deg']}°")
    if gate and gate["current"]:
        rates = []
        for side, kind in gate["by_kind"].items():
            need = (gate["min_rate"] or {}).get(side)
            short = kind["rate"] is not None and need is not None and kind["rate"] < need
            rates.append(
                f"{SIDE_TEXT.get(side, side)} {rate_text(kind['rate'])}"
                + (f"（基準 {rate_text(need)} に届かない）" if short else "")
            )
        verdict = "合格" if gate["passed"] else "不合格"
        lines.append(f"ゲート試験: {verdict}。合格率は {'、'.join(rates)}")
    else:
        lines.append(f"ゲート試験: {gate_text(gate)}")
    if field["runs"]:
        lines.append(
            f"Pi での走行: {field['runs']} 回、自律 {field['autonomous_min']} 分、"
            f"人の介入 {field['human']} 回"
        )
    else:
        lines.append("Pi での走行: まだ記録がない")
    made = when_text(model["created_at"], clock=False)
    return "\n".join([f"{_trained(model, text)[:-1]}（{made}）。", *(f"- {x}" for x in lines)])


def _training_now(view: Dict[str, Any]) -> str:
    """学習のジョブが動いていれば、そのこと。「学習状況は？」は、今の進み具合のこともある"""
    for job in view["jobs"]:
        if job["status"] == "running" and "学習" in job["title"]:
            since = when_text(job["started_at"])
            return f"\n- 今、「{job['title']}」のジョブが実行中（{since} から）"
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
