"""統合チャットの LLM に渡す「記録」の文章。許可した欄（src/facts/shared_view.py）だけから作る"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from src.facts.docs import Passage
from src.operator_chat.language import in_english, listed, say, shown

STAGE_TEXT = {
    "candidate": "候補（まだ判断していない）",
    "approved": "有効（走行に使ってよい）",
    "rejected": "却下（使わない）",
    "archived": "廃止（前は使っていた）",
}
SIDE_TEXT = {"left": "左へ避ける", "right": "右へ避ける", "straight": "まっすぐ"}
ACTION_TEXT = {
    "push": "デプロイして使用中に",
    "install": "デプロイのみ",
    "rollback": "1つ前の版へ戻した",
}
JOB_TEXT = {
    "running": "実行中",
    "succeeded": "成功",
    "failed": "失敗",
    "stopped": "停止",
    "unknown": "不明",
}
LEVEL_TEXT = {"error": "要対応", "warn": "注意", "info": "情報"}


def when_text(text: Optional[str], clock: bool = True) -> str:
    if not text:
        return say("不明")
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        return str(text)
    if in_english():
        return at.strftime("%Y-%m-%d %H:%M" if clock else "%Y-%m-%d")
    day = f"{at.year}年{at.month}月{at.day}日"
    return f"{day} {at.hour}:{at.minute:02d}" if clock else day


def rate_text(value: Optional[float]) -> str:
    return say("不明") if value is None else f"{round(value * 100)}%"


def gate_text(gate: Optional[Dict[str, Any]]) -> str:
    if not gate:
        return say("まだ試していない")
    if not gate["current"]:
        return say("試した後にモデルが変わったので、試し直しが要る")
    kinds = []
    for side, kind in gate["by_kind"].items():
        text = f"{say(SIDE_TEXT.get(side, side))} {rate_text(kind['rate'])}"
        text += say("（{0}/{1}", kind["passed"], kind["cases"])
        need = (gate["min_rate"] or {}).get(side)
        text += say("、基準 {0} 以上）", rate_text(need)) if need is not None else say("）")
        before = (gate["baseline_by_kind"] or {}).get(side)
        if before and gate["baseline_version"]:
            text += say("、{0} は {1}", gate["baseline_version"], rate_text(before.get("rate")))
        kinds.append(text)
    verdict = say("合格") if gate["passed"] else say("不合格")
    reasons = say("。理由: {0}", listed(map(shown, gate["reasons"]))) if gate["reasons"] else ""
    return say(
        "{0}（{1}）。{2}{3}",
        verdict,
        when_text(gate["tested_at"], clock=False),
        listed(kinds),
        reasons,
    )


def _model(model: Dict[str, Any]) -> List[str]:
    field, params = model["field"], model["params"]
    lines = [
        say("作った日時: {0}", when_text(model["created_at"])),
        say(
            "採否: {0}。採否の理由: {1}",
            STAGE_TEXT.get(model["stage"], model["stage"]),
            model["note"] or "なし",
        ),
        say("Pi で使用中のモデル: {0}", "はい" if model["deployed"] else "いいえ"),
        say(
            "学習データ: {0} セッション、{1} サンプル（学習 {2}、検証 {3}）",
            model["sessions"],
            model["total_samples"],
            model["train_samples"],
            model["val_samples"],
        ),
        say(
            "学習の設定: エポック {0}、バッチ {1}、学習率 {2}",
            params["epochs"],
            params["batch_size"],
            params["lr"],
        ),
    ]
    if model["validation_deg"] is not None:
        lines.append(say("検証データでの舵角の誤差: 平均 {0}°", model["validation_deg"]))
    lines.append(say("ゲート試験: {0}", gate_text(model["gate"])))
    weak = _weak(model["gate"])
    if weak:
        lines.append(weak)
    driven = say("Pi での走行: {0} 回、自律 {1} 分", field["runs"], field["autonomous_min"])
    if field["runs"]:
        driven += say("、人の介入 {0} 回", field["human"])
        if field["human_per_10min"] is not None:
            driven += say("（10分あたり {0} 回）", field["human_per_10min"])
        driven += say("、安全停止 {0} 回", field["safety"])
    lines.append(driven)
    return lines


def _weak(gate: Optional[Dict[str, Any]]) -> str:
    """得意と苦手。基準より低い種類を苦手とする（src/facts/learning.py と同じ）"""
    if not gate or not gate["current"] or not gate["by_kind"]:
        return ""
    weak = [
        SIDE_TEXT.get(side, side)
        for side, kind in gate["by_kind"].items()
        if kind["rate"] < (gate["min_rate"] or {}).get(side, 0.0)
    ]
    best = max(gate["by_kind"], key=lambda side: gate["by_kind"][side]["rate"])
    return say(
        "苦手な動き（基準に届かない）: {0}。いちばん得意な動き: {1}",
        listed(weak) or "なし",
        SIDE_TEXT.get(best, best),
    )


def _summary(summary: Dict[str, Any]) -> List[str]:
    deployed = summary["deployed"]
    return [
        say("モデルの数: {0}（うち有効なモデル {1}）", summary["models"], summary["usable_models"]),
        say(
            "最新のモデル: {0}。最新の有効なモデル: {1}",
            summary["latest"] or "なし",
            summary["latest_approved"] or "なし",
        ),
        say("Pi で使用中のモデル: {0}", deployed["version"] or "記録なし")
        + (say("（{0} にデプロイ）", when_text(deployed["at"])) if deployed["version"] else ""),
        say(
            "走行データ: {0} セッション、{1} フレーム、合わせて {2} 分",
            summary["sessions"],
            summary["frames"],
            round(summary["hours"] * 60, 1),
        ),
        say(
            "学習に使っていないセッション: {0}。ラベルのない（途中で終わった）セッション: {1}",
            summary["unused_sessions"],
            summary["unlabeled_sessions"],
        ),
        say("走行記録: {0} 回", summary["runs"]),
        say("今の車体の版: {0}", summary["body_current"] or "未登録"),
    ]


def _session(session: Dict[str, Any]) -> str:
    share = session["distribution"] or {}
    used = listed(session["used_by"]) or say("なし")
    return say(
        "{0}: {1} フレーム、{2} 秒、左 {3}・直進 {4}・右 {5}、車体 {6}、学習に使ったモデル {7}",
        session["session_id"],
        session["frames"],
        session["duration_sec"],
        rate_text(share.get("left_ratio")),
        rate_text(share.get("straight_ratio")),
        rate_text(share.get("right_ratio")),
        session["body_version"],
        used,
    )


def _run(run: Dict[str, Any]) -> str:
    place = "Pi" if run["where"] == "pi" else "PC"
    return say(
        "{0}（{1}、{2}、車体 {3}）: 自律 {4} 秒、人の介入 {5} 回、安全停止 {6} 回",
        when_text(run["started_at"]),
        place,
        run["model_version"],
        run["body_version"],
        round(run["autonomous_s"] or 0),
        run["human"],
        run["safety"],
    )


def _body(body: Dict[str, Any]) -> str:
    now = say("（今の車体）") if body["current"] else ""
    return say(
        "{0}{1}: {2}。{3} から。装備 {4}。この版のデータ {5} セッション、走行 {6} 回",
        body["id"],
        now,
        body["title"],
        when_text(body["since"], clock=False),
        listed(body["equipment"]),
        body["sessions"],
        body["runs"],
    )


def _deployment(entry: Dict[str, Any]) -> str:
    action = ACTION_TEXT.get(entry["action"], entry["action"])
    skipped = say("、ゲート試験を飛ばした") if entry["gate_skipped"] else ""
    result = say("成功") if entry["ok"] else say("失敗")
    return say(
        "{0}: {1} {2}（{3}{4}）",
        when_text(entry["at"]),
        entry["version"] or "",
        action,
        result,
        skipped,
    )


def _job(job: Dict[str, Any]) -> str:
    ended = say(" から {0}", when_text(job["ended_at"])) if job["ended_at"] else say(" に開始")
    status = JOB_TEXT.get(job["status"], job["status"])
    return say("{0}: {1}。{2}{3}", shown(job["title"]), status, when_text(job["started_at"]), ended)


def _cv(entry: Dict[str, Any]) -> str:
    day = when_text(entry["modified_at"], clock=False)
    if entry["folds"]:
        return say(
            "{0}: 舵角の誤差 平均 {1}°（{2} 分割、{3}）",
            entry["name"],
            entry["steering_mae_deg"],
            entry["folds"],
            day,
        )
    return say(
        "{0}（2つの条件の比較、{1}）: 今 {2}°、候補 {3}°",
        entry["name"],
        day,
        entry["current_deg"],
        entry["candidate_deg"],
    )


def attention_text(item: Dict[str, Any]) -> str:
    if not in_english():
        return item["text"]
    text, *details = map(shown, item["parts"])
    return f"{text} ({'; '.join(details)})" if details else text


def record_passages(view: Dict[str, Any]) -> List[Passage]:
    """記録を、画面ごとのまとまりにする。概要を先頭に置く"""
    passages = [Passage(say("記録: 概要"), "#/overview", "\n".join(_summary(view["summary"])))]

    def add(title: str, href: str, lines: List[str], empty: str) -> None:
        passages.append(Passage(say("記録: {0}", title), href, "\n".join(lines) or empty))

    attention = [
        f"{say(LEVEL_TEXT.get(a['level'], ''))}: {attention_text(a)}" for a in view["attention"]
    ]
    add(say("確認すること（先にやること）"), "#/overview", attention, say("確認することはない"))
    for model in reversed(view["models"]):
        add(say("モデル {0}", model["version"]), f"#/models/{model['version']}", _model(model), "")
    add(
        say("交差検証（舵角の誤差は小さいほどよい）"),
        "#/compare",
        [_cv(c) for c in reversed(view["cv"])],
        say("交差検証の結果はない"),
    )
    add(
        say("デプロイ（Pi への配置）"),
        "#/deploy",
        [_deployment(d) for d in reversed(view["deployments"])],
        say("記録なし"),
    )
    add(
        say("走行記録（新しい順）"),
        "#/runs",
        [_run(r) for r in reversed(view["runs"])],
        say("記録なし"),
    )
    add(
        say("走行データのセッション（新しい順）"),
        "#/data",
        [_session(s) for s in reversed(view["sessions"])],
        say("なし"),
    )
    add(say("車体の版"), "#/body", [_body(b) for b in reversed(view["bodies"])], say("未登録"))
    add(
        say("ジョブ（新しい順）"),
        "#/jobs",
        [_job(j) for j in view["jobs"]],
        say("ジョブの記録はない"),
    )
    return passages
