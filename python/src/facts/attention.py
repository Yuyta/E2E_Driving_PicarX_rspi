"""概要の「確認すること」。Control Center の画面と統合チャットが同じ一覧を使う

1つのモデルの注意は1件にまとめ、文には今すること、details にその理由を入れる。以前は注意ごとに
1件だったので、6件のうち5件が同じモデルの話になり、何をすればよいかが分かりにくかった。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

# 並べる順。直さないと困る物を先に出す
ORDER = {"error": 0, "warn": 1, "info": 2}
# 名前を並べる数。残りは件数だけにする
NAMES_SHOWN = 3
# 走行やモデルが増えていなくても、会話の記憶は増えるので、この日数でバックアップを勧める
BACKUP_DAYS = 30


def _about_model(model: Dict[str, Any], deployed: Optional[str]) -> Optional[Dict[str, Any]]:
    """このモデルについて確認すること。使わないと決めたモデルは、Pi で使用中でなければ出さない"""
    version, field = model["version"], model["field"]
    in_use, undecided = version == deployed, model["stage"] == "candidate"
    if model["stage"] in ("rejected", "archived") and not in_use:
        return None
    found = [(c["level"], c["message"]) for c in model["checks"] if c["level"] != "ok"]
    if field["fingerprint_mismatch"]:
        count = field["fingerprint_mismatch"]
        found.append(("error", f"学習データのハッシュが合わない走行が {count} 件"))
    if field["body_mismatch"]:
        found.append(("warn", f"学習時と違う車体での走行が {field['body_mismatch']} 件"))
    found.sort(key=lambda item: ORDER[item[0]])

    page = f"#/models/{version}"
    name = f"Pi で使用中の {version}" if in_use else version
    level = found[0][0] if found else "info"
    if undecided:
        text, action = f"{name} を採用するか、まだ決めていません", "採否を決める"
        level = "warn" if in_use and level == "info" else level
    elif in_use and not model["usable"]:
        text, action = f"{name} は「有効」ではありません", "採否を見る"
        level = "warn" if level == "info" else level
    elif found:
        text, action = f"{name} に確認することがあります", "理由を見る"
    else:
        return None
    details = [message for _, message in found]
    return {"level": level, "text": text, "details": details, "href": page, "action": action}


def _about_backup(catalog: Dict[str, Any], now: datetime) -> Optional[Dict[str, Any]]:
    """バックアップの後に増えた物。画面を開くたびに全部のファイルを比べると遅いので、記録の日時で見る"""
    made = {
        "走行データ": [s.get("manifest_created_at") for s in catalog.get("sessions", ())],
        "走行": [r.get("started_at") for r in catalog.get("runs", ())],
        "モデル": [m.get("created_at") for m in catalog["models"]],
    }
    if not any(made.values()):
        return None
    ask = {"level": "warn", "href": "#/tools?find=バックアップ", "action": "バックアップを取る"}
    record = catalog.get("backup")
    if not record:
        why = "走行データ、モデル、会話の記憶は、PC のディスクが壊れると元に戻せません"
        return {**ask, "text": "バックアップを取った記録がありません", "details": [why]}
    at = record["at"][:19]
    newer = {name: sum(1 for t in times if t and t[:19] > at) for name, times in made.items()}
    days = (now - datetime.fromisoformat(at)).days
    last = f"最後のバックアップは {at[:10].replace('-', '/')}（{days} 日前）"
    if any(newer.values()):
        grown = "、".join(f"{name} {count} 件" for name, count in newer.items() if count)
        return {
            **ask,
            "text": "バックアップの後に、データが増えています",
            "details": [f"増えた物: {grown}", last],
        }
    if days >= BACKUP_DAYS:
        return {**ask, "level": "info", "text": "バックアップから日がたちました", "details": [last]}
    return None


def attention(catalog: Dict[str, Any], now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """確認することを、level（error / warn / info）、文、理由（details）、画面へのリンク、
    すること（action）で返す。

    `local_only` が真のものは、文にファイルの場所が入りうるので、PC の外へ送らない。
    """
    alerts: List[Dict[str, Any]] = []

    def add(
        level: str,
        text: str,
        href: str,
        action: str,
        local_only: bool = False,
        details: Sequence[str] = (),
    ) -> None:
        alerts.append(
            {
                "level": level,
                "text": text,
                "details": list(details),
                "href": href,
                "action": action,
                "local_only": local_only,
            }
        )

    summary = catalog["summary"]
    deployed, last_run = summary["deployed"]["version"], summary["last_pi_run"]
    for model in catalog["models"]:
        found = _about_model(model, deployed)
        if found is not None:
            add(**found)

    incomplete = summary["incomplete_sessions"]
    if incomplete:
        names = ", ".join(s["session_id"] for s in incomplete[:NAMES_SHOWN])
        if len(incomplete) > NAMES_SHOWN:
            names += f" ほか {len(incomplete) - NAMES_SHOWN} 件"
        text = f"ラベルがなく、学習に使えないセッションが {len(incomplete)} 件あります"
        add("info", text, "#/data", "データを見る", details=[names])
    if summary["unused_sessions"]:
        count = len(summary["unused_sessions"])
        add(
            "info",
            f"どのモデルの学習にも使っていないセッションが {count} 件",
            "#/data",
            "データを見る",
        )

    not_saved = _about_backup(catalog, now or datetime.now())
    if not_saved is not None:
        add(**not_saved)

    if summary["body_error"]:
        reason = summary["body_error"]
        text = f"configs/body.toml を読めません: {reason}"
        add("error", text, "#/body", "車体を見る", local_only=True)
    elif not catalog["bodies"]:
        add(
            "info", "車体の版が未登録です。車体の画面で登録してください", "#/body", "車体を登録する"
        )

    if deployed and last_run and last_run["model_version"] != deployed:
        version = last_run["model_version"]
        add(
            "warn",
            f"デプロイの記録 {deployed} と Pi の最後の走行の版 {version} が違います",
            "#/deploy",
            "デプロイを見る",
        )
    if deployed and not any(m["version"] == deployed for m in catalog["models"]):
        text = f"Pi で使用中の {deployed} の記録が、この PC にありません"
        add("warn", text, "#/deploy", "デプロイを見る")
    return sorted(alerts, key=lambda a: ORDER[a["level"]])
