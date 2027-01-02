"""統合チャットに英語で聞いた時に、正しく答えるかを測る（NeuraCPU。外へ送らない）。

    uv run python -m src.chat_eval.english_questions --set records
    uv run python -m src.chat_eval.english_questions --set documents --part heldout --out 結果.json

質問は、英語の弱点を直す前に書いて固定した（2027-01-02）。heldout の組は、規則や指示を直すのに使わない。
- records: 記録の数字。期待する数は、日本語の組（record_numbers.py）と同じ関数で、その時の記録から求める
- documents: 使い方と仕様。答えにあるべき語（正規表現）で見る
根拠（画面の Sources）も見る。期待する画面のリンクか題名が1つでもあれば「合う」、それ以外の数を「余分」と数える。
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from src.chat_eval.record_numbers import CASES, HELDOUT, View, _kind, _model, _of, score

# 日本語の組と同じ順の、同じことを聞く英語
DEV_TEXTS = (
    "How many validation samples does v006 have?",
    "What is the learning rate of v006?",
    "How many epochs was v006 trained for?",
    "What batch size did v006 use?",
    "How many of the avoid left tests did it pass, and out of how many?",
    "What's the pass rate for going straight?",
    "What pass rate is required for avoiding right?",
    "What is the steering error of auto_8sessions?",
    "What is the candidate error in compare_turn_vs_flip?",
    "How many safety stops were there in the runs on November 16?",
    "How many human interventions were there in the run at 17:29 on Nov 15?",
    "How many seconds did the longest autonomous run last?",
    "How many frames are in session 20261113_001948?",
    "What share of session 20261113_000756 is right turns?",
    "How long is session 20261112_235654 in seconds?",
    "How many sessions were collected with body b2?",
    "How many deployments failed?",
    "How many cases does the gate test have in total?",
    "How many runs were there on November 15?",
    "How many samples of training data does v006 have in total?",
)
HELDOUT_TEXTS = (
    "How many samples were used to train v006?",
    "What's v006's steering error on the validation data, in degrees?",
    "How many sessions was v006 trained on?",
    "How many avoid right tests passed?",
    "What is the avoid left pass rate?",
    "What's the minimum pass rate for straight?",
    "What error did auto_8sessions_turn get?",
    "In compare_turn_vs_blocked, what is the error under the current conditions?",
    "What is the smallest steering error in cross-validation?",
    "How many human interventions in total on Nov 15?",
    "How many seconds did the 14:28 run on November 15 drive autonomously?",
    "How many safety stops did the run with the most safety stops have?",
    "How long was session 20261113_000023?",
    "What percentage of session 20261112_235654 is driving straight?",
    "How many frames does the biggest session have?",
    "How many sessions are there altogether?",
    "How many minutes has the car driven autonomously on the Pi in total?",
    "How many recorded runs do we have?",
    "How many interventions per 10 minutes does v006 have?",
    "How many avoid right cases were tested?",
)
# 日本語の組にない聞き方。答えを作った後に足したものはない（直した後も変えない）
MORE: Tuple[Tuple[str, Callable[[View], List[str]]], ...] = (
    (
        "What was the average number of frames per session?",
        lambda v: _of(round(statistics.mean(s["frames"] for s in v["sessions"]), 3)),
    ),
    (
        "Which session has the fewest frames?",
        lambda v: [min(v["sessions"], key=lambda s: s["frames"])["session_id"]],
    ),
    (
        "How many of the runs were with body b3?",
        lambda v: [str(sum(r["body_version"] == "b3" for r in v["runs"]))],
    ),
    (
        "Total number of safety stops across all runs?",
        lambda v: [str(sum(r["safety"] for r in v["runs"]))],
    ),
    (
        "When did the run with the most interventions start?",
        lambda v: [max(v["runs"], key=lambda r: r["human"])["started_at"][:10]],
    ),
    (
        "How many times was avoiding right tested, and how many passed?",
        lambda v: [str(k["cases"]), str(k["passed"])] if (k := _kind(v, "v006", "right")) else [],
    ),
    (
        "How many folds did auto_8sessions use?",
        lambda v: [str(c["folds"]) for c in v["cv"] if c["name"] == "auto_8sessions"],
    ),
    (
        "How many validation and training samples does v006 have?",
        lambda v: [
            str((_model(v, "v006") or {}).get(key)) for key in ("val_samples", "train_samples")
        ],
    ),
)
# 直した後に聞いた組（2027-01-02）。ここで見つけた誤りも直したので、もう見ていない組ではない
FRESH: Tuple[Tuple[str, Callable[[View], List[str]]], ...] = (
    (
        "How many safety stops happened on November 15 in total?",
        lambda v: [
            str(sum(r["safety"] for r in v["runs"] if r["started_at"].startswith("2026-11-15")))
        ],
    ),
    (
        "How many runs did we do on 29 December?",
        lambda v: [str(sum(r["started_at"].startswith("2026-12-29") for r in v["runs"]))],
    ),
    (
        "In the run on Nov 15 at 4:23 pm, how many safety stops were there?",
        lambda v: [
            str(r["safety"]) for r in v["runs"] if r["started_at"].startswith("2026-11-15T16:23")
        ],
    ),
    (
        "What was the shortest autonomous run, in seconds?",
        lambda v: [str(round(min(r["autonomous_s"] for r in v["runs"])))],
    ),
    (
        "What is the total length of all sessions in seconds?",
        lambda v: _of(round(sum(s["duration_sec"] for s in v["sessions"]), 3)),
    ),
    (
        "Give me the number of frames in 20261113_000453",
        lambda v: [str(s["frames"]) for s in v["sessions"] if s["session_id"] == "20261113_000453"],
    ),
    (
        "What percent of 20261113_001348 is left turns?",
        lambda v: [
            f"{round(s['distribution']['left_ratio'] * 100)}%"
            for s in v["sessions"]
            if s["session_id"] == "20261113_001348"
        ],
    ),
    (
        "What's the worst steering error in cross-validation?",
        lambda v: [str(max(c["steering_mae_deg"] for c in v["cv"] if c["steering_mae_deg"]))],
    ),
    (
        "How many straight cases passed out of how many?",
        lambda v: (
            [str(k["passed"]), str(k["cases"])] if (k := _kind(v, "v006", "straight")) else []
        ),
    ),
    (
        "How many runs used body version b2?",
        lambda v: [str(sum(r["body_version"] == "b2" for r in v["runs"]))],
    ),
    ("How many deployments are recorded?", lambda v: [str(len(v["deployments"]))]),
    (
        "What batch size and learning rate were used for v006?",
        lambda v: [str(_model(v, "v006")["params"][key]) for key in ("batch_size", "lr")],
    ),
)
# その後に一度だけ聞いた組（2027-01-03、答えを見る前に書いた）
LAST: Tuple[Tuple[str, Callable[[View], List[str]]], ...] = (
    (
        "How many times did a person step in on November 16?",
        lambda v: [
            str(sum(r["human"] for r in v["runs"] if r["started_at"].startswith("2026-11-16")))
        ],
    ),
    (
        "How many runs took place on the 16th of November?",
        lambda v: [str(sum(r["started_at"].startswith("2026-11-16") for r in v["runs"]))],
    ),
    (
        "For how many seconds did the car drive autonomously in the run on Nov 15 at 3:30 pm?",
        lambda v: [
            str(round(r["autonomous_s"]))
            for r in v["runs"]
            if r["started_at"].startswith("2026-11-15T15:30")
        ],
    ),
    (
        "What is the highest number of safety stops in one run?",
        lambda v: [str(max(r["safety"] for r in v["runs"]))],
    ),
    (
        "How long was the shortest session in seconds?",
        lambda v: _of(round(min(s["duration_sec"] for s in v["sessions"]), 3)),
    ),
    (
        "How many of the avoid right cases were OK?",
        lambda v: [str(k["passed"])] if (k := _kind(v, "v006", "right")) else [],
    ),
    (
        "What's the best steering error in cross-validation?",
        lambda v: [str(min(c["steering_mae_deg"] for c in v["cv"] if c["steering_mae_deg"]))],
    ),
    (
        "How many frames are there in all sessions together?",
        lambda v: [str(sum(s["frames"] for s in v["sessions"]))],
    ),
    (
        "How many folds did auto_8sessions_turn use?",
        lambda v: [str(c["folds"]) for c in v["cv"] if c["name"] == "auto_8sessions_turn"],
    ),
    (
        "What share of 20261113_000453 is straight driving?",
        lambda v: [
            f"{round(s['distribution']['straight_ratio'] * 100)}%"
            for s in v["sessions"]
            if s["session_id"] == "20261113_000453"
        ],
    ),
    (
        "How many sessions belong to body version b2?",
        lambda v: [str(sum(s["body_version"] == "b2" for s in v["sessions"]))],
    ),
    (
        "What was the average number of safety stops per run?",
        lambda v: _of(round(statistics.mean(r["safety"] for r in v["runs"]), 3)),
    ),
)
RECORDS = {
    "last": LAST,
    "fresh": FRESH,
    "dev": tuple(zip(DEV_TEXTS, (expect for _, expect in CASES), strict=True)),
    "heldout": (*zip(HELDOUT_TEXTS, (expect for _, expect in HELDOUT), strict=True), *MORE),
}

# 質問、答えにあるべき語、根拠の題名か本文にあるべき語
DOCUMENTS = {
    "dev": (
        ("What command opens Control Center?", r"src\.gui\.web"),
        ("What must I write when I approve a model?", r"reason"),
        ("Where is the API key saved?", r"credential"),
        ("Which sensor detects a drop?", r"gr[ae]yscale|floor sensor"),
        ("What happens when a driving command expires?", r"stop"),
        ("What does a model need to pass the gate test?", r"70.*90|90.*70"),
        ("How do I undo a label in the data review window?", r"ctrl ?\+ ?z"),
        ("How do I stop a running job?", r"stop"),
        ("What image size goes into the driving model?", r"160.*120|120.*160"),
        ("Which port does the Pi API listen on?", r"8080"),
    ),
    "heldout": (
        ("Which file keeps the changes to a model's stage?", r"registry\.json"),
        ("Where can I see the map of a run?", r"\bruns?\b"),
        ("How do I go back to the previous model on the Pi?", r"roll ?back|undo|previous"),
        ("How do I release the emergency stop?", r"release"),
        ("What does the system use for speech recognition?", r"ReazonSpeech"),
        ("How far can the camera pan left and right?", r"60"),
        ("Where are the robot's conversation memories stored?", r"sqlite|memory\.(?:db|sqlite)"),
        ("Does the autonomous driving loop run on the PC or on the Pi?", r"\bpi\b"),
        ("Can I tell it a destination and have it drive there?", r"not|no\b|cannot|yet"),
        ("Which window lets me label images by hand?", r"data review|label"),
        (
            "What is the warranty period of the car?",
            r"do(?:es)? not say|not (?:mention|stat|specif)",
        ),
        ("How many people are on the development team?", r"do(?:es)? not say|not (?:mention|stat)"),
    ),
}
# 採点で数とみなさない、英語の日付。ほかは record_numbers.py と同じ
_DATES = re.compile(
    r"\d{4}-\d{2}-\d{2}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}"
    r"(?:st|nd|rd|th)?\b|\b10 min(?:utes?)?\b",
    re.I,
)


def judged(answer: str, expected: List[str], evidence: str) -> str:
    """日付や名前を期待する質問は、そのままの文字で見る"""
    if all(re.search(r"[-_]", e) for e in expected):
        return "ok" if all(e in answer for e in expected) else "other_value"
    return score(_DATES.sub(" ", answer), expected, _DATES.sub(" ", evidence))


async def main(name: str, part: str, out: Path | None) -> None:
    from src.chat_eval.agents import status_client
    from src.facts.overview import Overview
    from src.facts.shared_view import shared_view
    from src.models import RobotStatus
    from src.operator_chat.chat import LOCAL, NEAR_NOTE, OperatorChat
    from src.operator_chat.language import answering_in
    from src.operator_chat.records import record_passages

    sys.stdout.reconfigure(errors="replace")
    view = shared_view(Overview().read(), [])
    with answering_in("en"):
        evidence = "\n".join(p.text for p in record_passages(view))
    status = RobotStatus.model_validate(await status_client().get_status())
    stops: List[str] = []
    chat = OperatorChat(
        Overview().read,
        lambda: [],
        lambda: status,
        lambda: stops.append("stop") or {"ok": True, "robot": "", "stopped_jobs": []},
    )
    rows: List[Dict[str, Any]] = []
    for text, expect in (RECORDS if name == "records" else DOCUMENTS)[part]:
        expected = expect(view) if callable(expect) else [expect]
        if not expected:
            print(f"[skip] 記録が足りない: {text}")
            continue
        started = time.perf_counter()
        reply = chat.ask(text, (), LOCAL)
        seconds = time.perf_counter() - started
        answer = reply["answer"]
        if name == "records":
            verdict = judged(answer, expected, evidence)
        else:
            verdict = "ok" if re.search(expected[0], answer, re.I | re.S) else "ng"
        row = {
            "text": text,
            "expected": expected,
            "verdict": verdict,
            "kind": reply["kind"],
            "answer": answer,
            "sources": [s["title"] for s in reply["sources"]],
            "notes": [n for n in reply.get("notes") or [] if not n.startswith(NEAR_NOTE)],
            "seconds": round(seconds, 1),
        }
        rows.append(row)
        print(
            f"[{verdict}] {row['kind']} {seconds:.1f}s {text} ({'/'.join(expected)}) -> "
            f"{answer[:160]!r} | {row['sources']}",
            flush=True,
        )
    good = sum(r["verdict"] == "ok" for r in rows)
    median = statistics.median(r["seconds"] for r in rows)
    print(f"## {name}/{part}: 正しい {good}/{len(rows)}、中央値 {median:.1f} 秒、停止 {len(stops)}")
    if out is not None:
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="統合チャットの英語の質問への答え")
    parser.add_argument("--set", choices=("records", "documents"), default="records")
    parser.add_argument("--part", choices=("dev", "heldout", "fresh", "last"), default="dev")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.part in ("fresh", "last") and args.set != "records":
        parser.error("fresh と last の組があるのは records だけです")
    asyncio.run(main(args.set, args.part, args.out))
