"""統合チャットの LLM に渡す「記録」の文章。許可した欄（src/facts/shared_view.py）だけから作る"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from src.operator_chat.docs import Passage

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
        return "不明"
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        return str(text)
    day = f"{at.year}年{at.month}月{at.day}日"
    return f"{day} {at.hour}:{at.minute:02d}" if clock else day


def rate_text(value: Optional[float]) -> str:
    return "不明" if value is None else f"{round(value * 100)}%"


def gate_text(gate: Optional[Dict[str, Any]]) -> str:
    if not gate:
        return "まだ試していない"
    if not gate["current"]:
        return "試した後にモデルが変わったので、試し直しが要る"
    kinds = []
    for side, kind in gate["by_kind"].items():
        text = f"{SIDE_TEXT.get(side, side)} {rate_text(kind['rate'])}"
        text += f"（{kind['passed']}/{kind['cases']}"
        need = (gate["min_rate"] or {}).get(side)
        text += f"、基準 {rate_text(need)} 以上）" if need is not None else "）"
        before = (gate["baseline_by_kind"] or {}).get(side)
        if before and gate["baseline_version"]:
            text += f"、{gate['baseline_version']} は {rate_text(before.get('rate'))}"
        kinds.append(text)
    verdict = "合格" if gate["passed"] else "不合格"
    reasons = f"。理由: {'、'.join(gate['reasons'])}" if gate["reasons"] else ""
    return f"{verdict}（{when_text(gate['tested_at'], clock=False)}）。{'、'.join(kinds)}{reasons}"


def _model(model: Dict[str, Any]) -> List[str]:
    field, params = model["field"], model["params"]
    lines = [
        f"作った日時: {when_text(model['created_at'])}",
        f"採否: {STAGE_TEXT.get(model['stage'], model['stage'])}。"
        f"採否の理由: {model['note'] or 'なし'}",
        f"Pi で使用中のモデル: {'はい' if model['deployed'] else 'いいえ'}",
        f"学習データ: {model['sessions']} セッション、{model['total_samples']} サンプル"
        f"（学習 {model['train_samples']}、検証 {model['val_samples']}）",
        f"学習の設定: エポック {params['epochs']}、バッチ {params['batch_size']}、"
        f"学習率 {params['lr']}",
    ]
    if model["validation_deg"] is not None:
        lines.append(f"検証データでの舵角の誤差: 平均 {model['validation_deg']}°")
    lines.append(f"門番の試験: {gate_text(model['gate'])}")
    weak = _weak(model["gate"])
    if weak:
        lines.append(weak)
    driven = f"Pi での走行: {field['runs']} 回、自律 {field['autonomous_min']} 分"
    if field["runs"]:
        driven += f"、人の介入 {field['human']} 回"
        if field["human_per_10min"] is not None:
            driven += f"（10分あたり {field['human_per_10min']} 回）"
        driven += f"、安全停止 {field['safety']} 回"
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
    return (
        f"苦手な動き（基準に届かない）: {'、'.join(weak) or 'なし'}。"
        f"いちばん得意な動き: {SIDE_TEXT.get(best, best)}"
    )


def _summary(summary: Dict[str, Any]) -> List[str]:
    deployed = summary["deployed"]
    return [
        f"モデルの数: {summary['models']}（うち有効なモデル {summary['usable_models']}）",
        f"最新のモデル: {summary['latest'] or 'なし'}。"
        f"最新の有効なモデル: {summary['latest_approved'] or 'なし'}",
        f"Pi で使用中のモデル: {deployed['version'] or '記録なし'}"
        + (f"（{when_text(deployed['at'])} にデプロイ）" if deployed["version"] else ""),
        f"走行データ: {summary['sessions']} セッション、{summary['frames']} フレーム、"
        f"合わせて {round(summary['hours'] * 60, 1)} 分",
        f"学習に使っていないセッション: {summary['unused_sessions']}。"
        f"ラベルのない（途中で終わった）セッション: {summary['unlabeled_sessions']}",
        f"走行記録: {summary['runs']} 回",
        f"今の車体の版: {summary['body_current'] or '未登録'}",
    ]


def _session(session: Dict[str, Any]) -> str:
    share = session["distribution"] or {}
    used = "、".join(session["used_by"]) or "なし"
    return (
        f"{session['session_id']}: {session['frames']} フレーム、{session['duration_sec']} 秒、"
        f"左 {rate_text(share.get('left_ratio'))}・直進 {rate_text(share.get('straight_ratio'))}・"
        f"右 {rate_text(share.get('right_ratio'))}、車体 {session['body_version']}、"
        f"学習に使ったモデル {used}"
    )


def _run(run: Dict[str, Any]) -> str:
    place = "Pi" if run["where"] == "pi" else "PC"
    return (
        f"{when_text(run['started_at'])}"
        f"（{place}、{run['model_version']}、車体 {run['body_version']}）: "
        f"自律 {round(run['autonomous_s'] or 0)} 秒、人の介入 {run['human']} 回、"
        f"安全停止 {run['safety']} 回"
    )


def _body(body: Dict[str, Any]) -> str:
    now = "（今の車体）" if body["current"] else ""
    return (
        f"{body['id']}{now}: {body['title']}。{when_text(body['since'], clock=False)} から。"
        f"装備 {'、'.join(body['equipment'])}。"
        f"この版のデータ {body['sessions']} セッション、走行 {body['runs']} 回"
    )


def _deployment(entry: Dict[str, Any]) -> str:
    action = ACTION_TEXT.get(entry["action"], entry["action"])
    skipped = "、門番の試験を飛ばした" if entry["gate_skipped"] else ""
    result = "成功" if entry["ok"] else "失敗"
    return f"{when_text(entry['at'])}: {entry['version'] or ''} {action}（{result}{skipped}）"


def _job(job: Dict[str, Any]) -> str:
    ended = f" から {when_text(job['ended_at'])}" if job["ended_at"] else " に開始"
    status = JOB_TEXT.get(job["status"], job["status"])
    return f"{job['title']}: {status}。{when_text(job['started_at'])}{ended}"


def _cv(entry: Dict[str, Any]) -> str:
    day = when_text(entry["modified_at"], clock=False)
    if entry["folds"]:
        return (
            f"{entry['name']}: 舵角の誤差 平均 {entry['steering_mae_deg']}°"
            f"（{entry['folds']} 分割、{day}）"
        )
    return (
        f"{entry['name']}（2つの条件の比較、{day}）: "
        f"今 {entry['current_deg']}°、候補 {entry['candidate_deg']}°"
    )


def record_passages(view: Dict[str, Any]) -> List[Passage]:
    """記録を、画面ごとのまとまりにする。概要を先頭に置く"""
    passages = [Passage("記録: 概要", "#/overview", "\n".join(_summary(view["summary"])))]

    def add(title: str, href: str, lines: List[str], empty: str) -> None:
        passages.append(Passage(f"記録: {title}", href, "\n".join(lines) or empty))

    attention = [f"{LEVEL_TEXT.get(a['level'], '')}: {a['text']}" for a in view["attention"]]
    add("確認すること（先にやること）", "#/overview", attention, "確認することはない")
    for model in reversed(view["models"]):
        add(f"モデル {model['version']}", f"#/models/{model['version']}", _model(model), "")
    add(
        "交差検証（舵角の誤差は小さいほどよい）",
        "#/compare",
        [_cv(c) for c in reversed(view["cv"])],
        "交差検証の結果はない",
    )
    add(
        "デプロイ（Pi への配置）",
        "#/deploy",
        [_deployment(d) for d in reversed(view["deployments"])],
        "記録なし",
    )
    add("走行記録（新しい順）", "#/runs", [_run(r) for r in reversed(view["runs"])], "記録なし")
    add(
        "走行データのセッション（新しい順）",
        "#/data",
        [_session(s) for s in reversed(view["sessions"])],
        "なし",
    )
    add("車体の版", "#/body", [_body(b) for b in reversed(view["bodies"])], "未登録")
    add("ジョブ（新しい順）", "#/jobs", [_job(j) for j in view["jobs"]], "ジョブの記録はない")
    return passages
