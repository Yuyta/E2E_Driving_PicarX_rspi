"""Pi の余力の計測（ROADMAP の M7）

Pi の自己診断（`/api/health`）と自律走行の周期（`/api/autopilot/status`）を続けて読み、CPU、メモリ、
温度、電源、SD カードの空きと、走行ループの速さをまとめる。このツールは車を動かさない。走行ループを
動かした時の余力を測るには、別の画面で `src.e2e.pi_autopilot` を始めてから実行する。

使い方:
    uv run python -m src.e2e.pi_headroom --seconds 60
    uv run python -m src.e2e.pi_headroom --seconds 180 --output data/headroom/m7.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx

from src.picarx_client.client import AutopilotError, PicarxClient

# ROADMAP の M7 の完了条件: 機能を足しても、走行ループが 10Hz 以上を保つ
MIN_LOOP_HZ = 10.0
# Pi の測定の間隔（rust/src/health の PERIOD）。これより速く読んでも同じ値になる
SAMPLE_PERIOD_S = 5.0
SERIES = {
    "cpu_percent": "CPU 使用率 (%)",
    "cpu_temp_c": "CPU 温度 (℃)",
    "memory_available_mb": "空きメモリ (MB)",
    "disk_free_mb": "SD カードの空き (MB)",
    "supply_volts": "電源 5V 系統 (V)",
    "wifi_dbm": "Wi-Fi (dBm)",
    "loop_hz": "走行ループ (Hz)",
    "inference_ms": "推論 (ms)",
}


def read_once(client) -> Dict:
    """1回分の値。走行ループの値は、自律走行で走っている間だけ入れる"""
    report = client.get_health_sync()
    row = dict(report.sample or {})
    row["warnings"] = report.warnings
    row["fault"] = report.fault.value if report.fault else None
    try:
        autopilot = client.autopilot_status_sync()
    except AutopilotError:
        autopilot = {}
    # 人を待っている間などは周期が別の意味になるので、余力の判断に混ぜない
    if autopilot.get("running") and autopilot.get("phase") == "driving":
        cycle_ms = autopilot.get("cycle_ms")
        row["loop_hz"] = 1000.0 / cycle_ms if cycle_ms else None
        row["inference_ms"] = autopilot.get("inference_ms")
    return row


def collect(
    client,
    seconds: float,
    period: float = SAMPLE_PERIOD_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> List[Dict]:
    end = clock() + seconds
    rows = [read_once(client)]
    while clock() + period <= end:
        sleep(period)
        rows.append(read_once(client))
    return rows


def summarize(rows: List[Dict]) -> Dict:
    values = {}
    for name in SERIES:
        found = [row[name] for row in rows if row.get(name) is not None]
        if found:
            values[name] = {
                "min": round(min(found), 2),
                "median": round(statistics.median(found), 2),
                "max": round(max(found), 2),
                "count": len(found),
            }
    loop = values.get("loop_hz")
    return {
        "samples": len(rows),
        "values": values,
        "warnings": sorted({name for row in rows for name in row.get("warnings", [])}),
        "faults": sorted({row["fault"] for row in rows if row.get("fault")}),
        # 走っていなければ、判定しない
        "loop_ok": None if loop is None else loop["min"] >= MIN_LOOP_HZ,
    }


def summary_lines(summary: Dict) -> List[str]:
    lines = [f"測定 {summary['samples']} 回", f"{'':<22}{'最小':>8}{'中央':>8}{'最大':>8}"]
    for name, label in SERIES.items():
        value = summary["values"].get(name)
        if value is None:
            lines.append(f"{label}: 測れていません")
        else:
            lines.append(f"{label}: {value['min']} / {value['median']} / {value['max']}")
    lines.append("注意: " + ("、".join(summary["warnings"]) or "なし"))
    if summary["faults"]:
        lines.append("走行を止めた理由: " + "、".join(summary["faults"]))
    if summary["loop_ok"] is None:
        lines.append("走行ループ: 自律走行で走っていないので、余力は判定していません")
    else:
        verdict = "保っています" if summary["loop_ok"] else "下回りました"
        lines.append(f"走行ループ: {MIN_LOOP_HZ:.0f}Hz 以上を{verdict}")
    return lines


def main(argv: Optional[List[str]] = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the headroom of the Pi")
    parser.add_argument("--seconds", type=float, default=60.0, help="測る時間（秒）")
    parser.add_argument("--output", type=Path, default=None, help="結果を書く JSON")
    args = parser.parse_args(argv)
    try:
        rows = collect(client or PicarxClient.for_command(), args.seconds)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            print("Pi の走行サーバーが古く、自己診断がありません", file=sys.stderr)
        else:
            print(f"Pi がエラーを返しました: {e.response.status_code}", file=sys.stderr)
        return 1
    except httpx.HTTPError:
        print("Pi につながりません。走行サーバーが動いているか確かめてください", file=sys.stderr)
        return 1
    summary = summarize(rows)
    print("\n".join(summary_lines(summary)))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"保存しました: {args.output}")
    return 0 if summary["loop_ok"] is not False else 1


if __name__ == "__main__":
    sys.exit(main())
