"""統合チャットから Gemini へ送ってよい欄だけを、MLOps の全体像から写す（ROADMAP の D-10）。

ここに書いた欄だけが LLM に渡る（許可リスト）。全体像に新しい欄が増えても、ここへ足すまで
送られない。欄を足す前に、利用者に確認する（docs/ja/CHAT_DESIGN.md の表）。

送らないもの: ファイルの場所、ハッシュ、コマンド、ログ、環境、フレームのメモ、車体の版のメモ、
デプロイの時に手で書いた理由（採否の理由だけは送る）。
"""

from typing import Any, Dict, Iterable

MODEL_LIMIT = 5
SESSION_LIMIT = 20
RUN_LIMIT = 15
CV_LIMIT = 10
DEPLOYMENT_LIMIT = 10
JOB_LIMIT = 10

GATE_FIELDS = ("passed", "current", "tested_at", "reasons", "cases", "by_kind", "min_rate")
GATE_BASELINE = ("baseline_version", "baseline_by_kind")
FIELD_FIELDS = ("runs", "autonomous_min", "human", "safety", "human_per_10min", "body_mismatch")
MODEL_FIELDS = (
    "version",
    "created_at",
    "stage",
    "note",  # 採否の理由
    "usable",
    "deployed",
    "train_samples",
    "val_samples",
    "total_samples",
    "body_versions",
    "cv",
)
PARAM_FIELDS = ("epochs", "batch_size", "lr")
SESSION_FIELDS = (
    "session_id",
    "frames",
    "duration_sec",
    "distribution",
    "body_version",
    "used_by",
)
RUN_FIELDS = (
    "run_id",
    "model_version",
    "where",
    "started_at",
    "autonomous_s",
    "human",
    "safety",
    "body_version",
)
BODY_FIELDS = ("id", "since", "title", "equipment", "sessions", "frames", "models", "runs")
JOB_FIELDS = ("title", "status", "started_at", "ended_at")
SUMMARY_FIELDS = (
    "models",
    "usable_models",
    "sessions",
    "frames",
    "hours",
    "runs",
    "latest",
    "latest_approved",
    "body_current",
)


def _pick(source: Dict[str, Any], fields: Iterable[str]) -> Dict[str, Any]:
    return {name: source.get(name) for name in fields}


def _model(model: Dict[str, Any]) -> Dict[str, Any]:
    gate = model.get("gate")
    return {
        **_pick(model, MODEL_FIELDS),
        "sessions": len(model["train_sessions"]) + len(model["val_sessions"]),
        "params": _pick(model.get("params") or {}, PARAM_FIELDS),
        "validation_deg": (model.get("validation") or {}).get("steering_mae_deg"),
        "gate": _pick(gate, (*GATE_FIELDS, *GATE_BASELINE)) if gate else None,
        "field": _pick(model["field"], FIELD_FIELDS),
    }


def _cv(entry: Dict[str, Any]) -> Dict[str, Any]:
    error = (entry.get("overall") or {}).get("steering_mae_deg")
    compared = error if isinstance(error, dict) else {}
    return {
        "name": entry["name"],
        "modified_at": entry.get("modified_at"),
        "folds": len(entry.get("folds") or []),
        "steering_mae_deg": None if compared else error,
        # 2つの条件を比べた結果（compare_cv）
        "current_deg": compared.get("current"),
        "candidate_deg": compared.get("candidate"),
    }


def _deployment(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **_pick(entry, ("at", "action", "version", "ok")),
        # 手で書いた理由は写さず、ゲート試験を飛ばしたことだけを伝える
        "gate_skipped": str(entry.get("detail") or "").startswith("gate skipped"),
    }


def _alert_text(alert: Dict[str, Any]) -> str:
    details = "。".join(alert.get("details") or ())
    return f"{alert['text']}（{details}）" if details else alert["text"]


def shared_view(catalog: Dict[str, Any], jobs: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """LLM に渡してよい値。新しいものを優先し、件数を絞る（全部の件数は summary にある）"""
    summary = catalog["summary"]
    in_use = summary["deployed"]["version"]
    models = catalog["models"][-MODEL_LIMIT:]
    models = [m for m in catalog["models"] if m in models or m["version"] == in_use]
    return {
        "summary": {
            **_pick(summary, SUMMARY_FIELDS),
            "deployed": _pick(summary["deployed"], ("version", "at")),
            "unused_sessions": len(summary["unused_sessions"]),
            "unlabeled_sessions": len(summary["incomplete_sessions"]),
        },
        "models": [_model(m) for m in models],
        "sessions": [_pick(s, SESSION_FIELDS) for s in catalog["sessions"][-SESSION_LIMIT:]],
        "runs": [_pick(r, RUN_FIELDS) for r in catalog["runs"][-RUN_LIMIT:]],
        "cv": [_cv(c) for c in catalog["cv"][-CV_LIMIT:]],
        "deployments": [_deployment(d) for d in catalog["deployments"][-DEPLOYMENT_LIMIT:]],
        "bodies": [
            {
                **_pick(b, (f for f in BODY_FIELDS if f != "sessions")),
                "sessions": len(b["sessions"]),
                "current": b["current"],
            }
            for b in catalog["bodies"]
        ],
        "jobs": [_pick(j, JOB_FIELDS) for j in jobs][:JOB_LIMIT],
        "attention": [
            {
                "level": a["level"],
                "text": _alert_text(a),
                # 1文ずつ英語にする時に使う（text はこれをつないだもの）
                "parts": [a["text"], *(a.get("details") or ())],
            }
            for a in catalog.get("alerts") or ()
            if not a["local_only"]
        ],
    }
