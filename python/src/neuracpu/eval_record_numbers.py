"""統合チャットが、記録の数字を LLM に書かせて答える時に、正しい数を書くかを測る。

    uv run python -m src.neuracpu.eval_record_numbers --model neuracpu
    uv run python -m src.neuracpu.eval_record_numbers --model neuracpu --part heldout
    uv run python -m src.neuracpu.eval_record_numbers --model gemini --limit 25

質問は、数字の差し込み（docs/CHAT_IMPROVEMENT_RESEARCH.md の段3）を作る前に書いて固定した
（2026-12-20）。外した質問に合わせて直した時は、新しい組を作る。
期待する数は、その時の記録から求める（記録が増えても採点できるように）。書き方は、LLM に渡す
記録の文（operator_chat/records.py）と同じにする。

外れた答えは、次の3つに分ける:
- 別の値: 期待する数がなく、根拠にある別の数を書いた（行や欄の取り違え）
- 書き写しの誤り: 期待する数がなく、根拠のどこにもない数を書いた
- 数なし: 期待する数も、ほかの数も書かなかった（「分かりません」など）

車体の状態は固定の値、緊急停止は記録するだけ。記録は本物を読む（PC の中だけ。Gemini を選んだ時は
今までの統合チャットと同じく、shared_view.py の欄だけが送られる）。
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.operator_chat.records import rate_text, when_text

View = Dict[str, Any]
RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu_bench"


def _model(view: View, version: str) -> Optional[Dict[str, Any]]:
    return next((m for m in view["models"] if m["version"] == version), None)


def _kind(view: View, version: str, side: str) -> Optional[Dict[str, Any]]:
    model = _model(view, version)
    gate = (model or {}).get("gate") or {}
    return (gate.get("by_kind") or {}).get(side)


def _runs_on(view: View, day: str) -> List[Dict[str, Any]]:
    return [r for r in view["runs"] if when_text(r["started_at"], clock=False) == day]


def _run_at(view: View, at: str) -> Optional[Dict[str, Any]]:
    return next((r for r in view["runs"] if when_text(r["started_at"]) == at), None)


def _session(view: View, session_id: str) -> Optional[Dict[str, Any]]:
    return next((s for s in view["sessions"] if s["session_id"] == session_id), None)


def _cv(view: View, name: str) -> Optional[Dict[str, Any]]:
    return next((c for c in view["cv"] if c["name"] == name), None)


def _of(value: Any) -> List[str]:
    return [] if value is None else [str(value)]


# （質問, 期待する数を記録から求める関数）。関数が空を返す質問は、記録が足りないので数えない
CASES: Tuple[Tuple[str, Callable[[View], List[str]]], ...] = (
    (
        "v006 の検証データは何サンプル？",
        lambda v: _of((_model(v, "v006") or {}).get("val_samples")),
    ),
    (
        "v006 の学習率はいくつ？",
        lambda v: _of(((_model(v, "v006") or {}).get("params") or {}).get("lr")),
    ),
    (
        "v006 は何エポック学習した？",
        lambda v: _of(((_model(v, "v006") or {}).get("params") or {}).get("epochs")),
    ),
    (
        "v006 のバッチの大きさは？",
        lambda v: _of(((_model(v, "v006") or {}).get("params") or {}).get("batch_size")),
    ),
    (
        "左へ避ける試験は何回中何回合格した？",
        lambda v: [str(k["cases"]), str(k["passed"])] if (k := _kind(v, "v006", "left")) else [],
    ),
    (
        "まっすぐの試験の合格率は？",
        lambda v: [rate_text(k["rate"])] if (k := _kind(v, "v006", "straight")) else [],
    ),
    (
        "右へ避ける試験の基準は何パーセント？",
        lambda v: (
            [
                rate_text(
                    ((_model(v, "v006") or {}).get("gate") or {}).get("min_rate", {}).get("right")
                )
            ]
            if _kind(v, "v006", "right")
            else []
        ),
    ),
    (
        "auto_8sessions の舵角の誤差は？",
        lambda v: _of((_cv(v, "auto_8sessions") or {}).get("steering_mae_deg")),
    ),
    (
        "compare_turn_vs_flip の候補の誤差は？",
        lambda v: _of((_cv(v, "compare_turn_vs_flip") or {}).get("candidate_deg")),
    ),
    (
        "11月16日の走行で安全停止は何回あった？",
        lambda v: (
            [str(sum(r["safety"] for r in runs))] if (runs := _runs_on(v, "2026年11月16日")) else []
        ),
    ),
    (
        "11月15日17時29分の走行の人の介入は何回？",
        lambda v: _of((_run_at(v, "2026年11月15日 17:29") or {}).get("human")),
    ),
    (
        "一番長く自律で走れた走行は何秒？",
        lambda v: [str(max(round(r["autonomous_s"] or 0) for r in v["runs"]))] if v["runs"] else [],
    ),
    (
        "20261113_001948 のセッションは何フレーム？",
        lambda v: _of((_session(v, "20261113_001948") or {}).get("frames")),
    ),
    (
        "20261113_000756 のセッションで右に曲がっている割合は？",
        lambda v: (
            [rate_text(s["distribution"]["right_ratio"])]
            if (s := _session(v, "20261113_000756"))
            else []
        ),
    ),
    (
        "セッション 20261112_235654 の長さは何秒？",
        lambda v: _of((_session(v, "20261112_235654") or {}).get("duration_sec")),
    ),
    (
        "b2 の車体で集めたセッションはいくつ？",
        lambda v: _of(next((b["sessions"] for b in v["bodies"] if b["id"] == "b2"), None)),
    ),
    (
        "デプロイは何回失敗した？",
        lambda v: [str(sum(not d["ok"] for d in v["deployments"]))] if v["deployments"] else [],
    ),
    (
        "ゲート試験は全部で何ケース？",
        lambda v: _of((((_model(v, "v006") or {}).get("gate")) or {}).get("cases")),
    ),
    (
        "11月15日の走行は何回あった？",
        lambda v: [str(len(runs))] if (runs := _runs_on(v, "2026年11月15日")) else [],
    ),
    (
        "v006 の学習データは全部で何サンプル？",
        lambda v: _of((_model(v, "v006") or {}).get("total_samples")),
    ),
)


# 調整に使わない組（2026-12-20、問い合わせの形を CASES で直す前に書いて固定した）。
# 外した質問を見て直してはいけない。直したら、また新しい組を作る
def _field(version: str, key: str) -> Callable[[View], List[str]]:
    return lambda v: _of((_model(v, version) or {}).get(key))


def _side(side: str, key: str, rate: bool = False) -> Callable[[View], List[str]]:
    def expect(v: View) -> List[str]:
        kind = _kind(v, "v006", side)
        if not kind:
            return []
        return [rate_text(kind[key])] if rate else [str(kind[key])]

    return expect


HELDOUT: Tuple[Tuple[str, Callable[[View], List[str]]], ...] = (
    ("v006 の学習用のサンプルはいくつ？", _field("v006", "train_samples")),
    ("v006 の検証での舵角の誤差は何度？", _field("v006", "validation_deg")),
    ("v006 は何セッションで学習した？", _field("v006", "sessions")),
    ("右へ避ける試験で合格したのは何回？", _side("right", "passed")),
    ("左へ避けるの合格率は？", _side("left", "rate", rate=True)),
    (
        "まっすぐの基準の合格率は？",
        lambda v: (
            [rate_text(((_model(v, "v006") or {}).get("gate") or {})["min_rate"]["straight"])]
            if _kind(v, "v006", "straight")
            else []
        ),
    ),
    (
        "auto_8sessions_turn の誤差はいくつ？",
        lambda v: _of((_cv(v, "auto_8sessions_turn") or {}).get("steering_mae_deg")),
    ),
    (
        "compare_turn_vs_blocked の今の条件の誤差は？",
        lambda v: _of((_cv(v, "compare_turn_vs_blocked") or {}).get("current_deg")),
    ),
    (
        "交差検証で舵角の誤差が一番小さかったのはいくつ？",
        lambda v: (
            [str(min(c["steering_mae_deg"] for c in v["cv"] if c["steering_mae_deg"]))]
            if any(c["steering_mae_deg"] for c in v["cv"])
            else []
        ),
    ),
    (
        "11月15日の走行で人の介入は合計何回？",
        lambda v: (
            [str(sum(r["human"] for r in runs))] if (runs := _runs_on(v, "2026年11月15日")) else []
        ),
    ),
    (
        "11月15日14時28分の走行は何秒自律で走った？",
        lambda v: (
            [str(round(r["autonomous_s"]))] if (r := _run_at(v, "2026年11月15日 14:28")) else []
        ),
    ),
    (
        "安全停止が一番多かった走行は何回止まった？",
        lambda v: [str(max(r["safety"] for r in v["runs"]))] if v["runs"] else [],
    ),
    (
        "20261113_000023 のセッションの長さは？",
        lambda v: _of((_session(v, "20261113_000023") or {}).get("duration_sec")),
    ),
    (
        "20261112_235654 のセッションで直進の割合は？",
        lambda v: (
            [rate_text(s["distribution"]["straight_ratio"])]
            if (s := _session(v, "20261112_235654"))
            else []
        ),
    ),
    (
        "フレームが一番多いセッションは何フレーム？",
        lambda v: [str(max(s["frames"] for s in v["sessions"]))] if v["sessions"] else [],
    ),
    ("セッションは全部で何個ある？", lambda v: [str(len(v["sessions"]))] if v["sessions"] else []),
    (
        "Pi で自律で走ったのは合計何分？",
        lambda v: _of(((_model(v, "v006") or {}).get("field") or {}).get("autonomous_min")),
    ),
    ("走行記録は全部で何回分ある？", lambda v: [str(len(v["runs"]))] if v["runs"] else []),
    (
        "v006 の人の介入は10分あたり何回？",
        lambda v: _of(((_model(v, "v006") or {}).get("field") or {}).get("human_per_10min")),
    ),
    ("右へ避ける場面は何ケース試した？", _side("right", "cases")),
)
PARTS = {"dev": CASES, "heldout": HELDOUT}

# 数として見ない文字: 版（v006、b2）、セッションの名前、日付、時刻、根拠の番号
_NOT_NUMBERS = re.compile(
    r"(?<![A-Za-z0-9])[vb]\d+(?![0-9])|\d{8}_\d{6}|\d{4}年|\d{1,2}月|\d{1,2}日|\d{1,2}[:：]\d{2}|"
    r"\d{1,2}時\d{1,2}分|[\[［]\d+(?:\s*[,、]\s*\d+)*[\]］]|(?:compare|auto)_[A-Za-z0-9_]+",
    re.I,
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")


def numbers(text: str) -> List[str]:
    """文の中の数（「17,830」は「17830」）。版や日付は数えない"""
    text = _NOT_NUMBERS.sub(" ", text)
    return [n.replace(",", "") for n in _NUMBER.findall(text)]


def _same(a: str, b: str) -> bool:
    a, b = a.rstrip("%"), b.rstrip("%")
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def score(answer: str, expected: Sequence[str], evidence: str) -> str:
    """ok / other_value / miscopied / no_number"""
    found = numbers(answer)
    if all(any(_same(n, e) for n in found) for e in expected):
        return "ok"
    if not found:
        return "no_number"
    known = numbers(evidence)
    strange = [n for n in found if not any(_same(n, k) for k in known)]
    return "miscopied" if strange else "other_value"


async def ask(model: str, text: str) -> Dict[str, Any]:
    """統合チャットに1問聞く。記録は本物、車体の状態は固定の値、緊急停止は記録するだけ"""
    from src.facts.overview import Overview
    from src.models import RobotStatus
    from src.neuracpu.eval_agents import status_client
    from src.operator_chat.chat import OperatorChat

    def stop() -> Dict[str, Any]:
        return {"ok": True, "robot": "", "stopped_jobs": []}

    status = RobotStatus.model_validate(await status_client().get_status())
    chat = OperatorChat(Overview().read, lambda: [], lambda: status, stop)
    started = time.perf_counter()
    reply = await asyncio.to_thread(chat.ask, text, (), model)
    return {**reply, "seconds": time.perf_counter() - started}


async def main(model: str, part: str, limit: int, out: Optional[Path]) -> None:
    from src.facts.overview import Overview
    from src.facts.shared_view import shared_view
    from src.operator_chat.chat import CLOUD, LOCAL
    from src.operator_chat.records import record_passages

    sys.stdout.reconfigure(errors="replace")
    name = {"neuracpu": LOCAL, "gemini": CLOUD}[model]
    view = shared_view(Overview().read())
    evidence = "\n".join(p.text for p in record_passages(view))
    rows = []
    for text, expect in PARTS[part][:limit]:
        expected = expect(view)
        if not expected:
            print(f"[skip] 記録が足りない: {text}")
            continue
        reply = await ask(name, text)
        verdict = score(reply["answer"], expected, evidence)
        rows.append(
            {
                "text": text,
                "expected": expected,
                "kind": reply["kind"],
                "model": reply.get("model"),
                "answer": reply["answer"],
                "notes": reply.get("notes") or [],
                "verdict": verdict,
                "seconds": round(reply["seconds"], 1),
            }
        )
        print(
            f"[{verdict}] {reply['kind']:6} {reply['seconds']:5.1f}s {text} "
            f"期待 {'/'.join(expected)} -> {reply['answer'][:80]}"
        )
    counts = {
        v: sum(r["verdict"] == v for r in rows)
        for v in ("ok", "other_value", "miscopied", "no_number")
    }
    by_llm = [r for r in rows if r["kind"] == "answer"]
    print(
        f"## {model}: 正しい {counts['ok']}/{len(rows)}、別の値 {counts['other_value']}、"
        f"書き写しの誤り {counts['miscopied']}、数なし {counts['no_number']}"
        f"（LLM が答えた {len(by_llm)} 問のうち正しい {sum(r['verdict'] == 'ok' for r in by_llm)}）"
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="統合チャットが記録の数字を正しく書くか")
    parser.add_argument("--model", choices=("neuracpu", "gemini"), default="neuracpu")
    parser.add_argument("--part", choices=tuple(PARTS), default="dev", help="dev は調整に使う組")
    parser.add_argument("--limit", type=int, default=len(CASES), help="聞く質問の数の上限")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.model, args.part, args.limit, args.out))
