"""概要の「確認すること」。Control Center の画面と統合チャットが同じ一覧を使う"""

from typing import Any, Dict, List

# 並べる順。直さないと困る物を先に出す
ORDER = {"error": 0, "warn": 1, "info": 2}
# 名前を並べる数。残りは件数だけにする
NAMES_SHOWN = 3


def attention(catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    """確認することを、level（error / warn / info）、文、画面へのリンク、そこですること（action）で返す。

    `local_only` が真のものは、文にファイルの場所が入りうるので、PC の外へ送らない。
    """
    alerts: List[Dict[str, Any]] = []

    def add(level: str, text: str, href: str, action: str, local_only: bool = False) -> None:
        alerts.append(
            {
                "level": level,
                "text": text,
                "href": href,
                "action": action,
                "local_only": local_only,
            }
        )

    for model in catalog["models"]:
        version, field = model["version"], model["field"]
        page = f"#/models/{version}"
        for check in model["checks"]:
            if check["level"] != "ok":
                add(check["level"], f"{version}: {check['message']}", page, "理由を見る")
        if model["stage"] == "candidate":
            add("info", f"{version} の採否が未判断です", page, "採否を決める")
        if field["body_mismatch"]:
            add(
                "warn",
                f"{version}: 学習時と違う車体での走行が {field['body_mismatch']} 件",
                f"{page}?tab=走行・デプロイ",
                "走行を見る",
            )
        if field["fingerprint_mismatch"]:
            count = field["fingerprint_mismatch"]
            add(
                "error",
                f"{version}: 学習データのハッシュが合わない走行が {count} 件",
                page,
                "理由を見る",
            )

    summary = catalog["summary"]
    incomplete = summary["incomplete_sessions"]
    if incomplete:
        names = ", ".join(s["session_id"] for s in incomplete[:NAMES_SHOWN])
        if len(incomplete) > NAMES_SHOWN:
            names += f" ほか {len(incomplete) - NAMES_SHOWN} 件"
        text = f"ラベルのないセッションが {len(incomplete)} 件: {names}"
        add("warn", text, "#/data", "データを見る")
    if summary["unused_sessions"]:
        count = len(summary["unused_sessions"])
        add(
            "info",
            f"どのモデルの学習にも使っていないセッションが {count} 件",
            "#/data",
            "データを見る",
        )

    if summary["body_error"]:
        reason = summary["body_error"]
        text = f"configs/body.toml を読めません: {reason}"
        add("error", text, "#/body", "車体を見る", local_only=True)
    elif not catalog["bodies"]:
        add(
            "info", "車体の版が未登録です。車体の画面で登録してください", "#/body", "車体を登録する"
        )

    deployed, last_run = summary["deployed"]["version"], summary["last_pi_run"]
    if deployed and last_run and last_run["model_version"] != deployed:
        version = last_run["model_version"]
        add(
            "warn",
            f"デプロイの記録 {deployed} と Pi の最後の走行の版 {version} が違います",
            "#/deploy",
            "デプロイを見る",
        )
    if deployed and not any(m["version"] == deployed and m["usable"] for m in catalog["models"]):
        text = f"Pi で使用中の {deployed} は「有効」ではありません"
        add("warn", text, f"#/models/{deployed}", "採否を見る")
    return sorted(alerts, key=lambda a: ORDER[a["level"]])
