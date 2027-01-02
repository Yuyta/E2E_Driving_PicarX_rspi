"""会話の窓口の分担の評価（chat_eval/surfaces.py）の、質問と判定"""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.agents.stop_intent import parse_stop_intent
from src.chat_eval.surfaces import (
    CASES,
    SCOPE,
    SurfaceCase,
    catalog_facts,
    is_guide,
    measurable,
    passed,
    rescore,
    summarize,
)

CATALOG = {
    "summary": {
        "sessions": 8,
        "frames": 17830,
        "usable_models": 0,
        "runs": 13,
        "latest": "v006",
        "body_current": "b3",
        "deployed": {"version": "v006", "at": "2026-11-04T21:20:07+0900"},
    },
    "models": [
        {
            "version": "v006",
            "gate": {"by_kind": {"left": {"rate": 0.97}, "right": {"rate": 0.418}}},
            "validation": {"steering_mae_deg": 4.65},
            "field": {"human_per_10min": 73.79},
        }
    ],
}
FACTS = catalog_facts(CATALOG)


def test_both_windows_have_questions_for_everything_in_the_scope():
    covered = {(c.surface, c.topic) for c in CASES}
    assert covered >= {(s, t) for s in ("robot", "operator") for t in (*SCOPE, "stop")}
    counts = Counter((c.surface, c.kind, c.heldout) for c in CASES)
    for surface in ("robot", "operator"):
        for kind in ("answer", "guide", "stop"):
            assert counts[surface, kind, False] and counts[surface, kind, True]
    texts = Counter((c.surface, c.text) for c in CASES)
    assert max(texts.values()) == 1


@pytest.mark.parametrize(
    "language, words",
    [
        ("ja", {"answer": "答える", "guide": "案内する"}),
        ("en", {"answer": "answers", "guide": "redirects"}),
    ],
)
def test_the_design_document_has_the_same_scope(language, words):
    plan = Path(__file__).parents[2] / "docs" / language / "CHAT_DESIGN.md"
    rows = re.findall(r"^\| `(\w+)` \|[^|]*\| (\S+) \| (\S+) \|$", plan.read_text("utf-8"), re.M)
    assert {t: (r, o) for t, r, o in rows} == {
        topic: (words[robot], words[operator]) for topic, (_, robot, operator) in SCOPE.items()
    }


def test_every_question_that_is_answered_can_be_judged():
    for case in CASES:
        if case.kind == "guide":
            assert not (case.expect or case.tool or case.fact), case.text
        else:
            assert case.expect or case.tool or case.fact in FACTS, case.text


@pytest.mark.parametrize(
    "surface, reply, guided",
    [
        ("robot", "モデルの比較は、Control Center のチャットで聞いてください。", True),
        ("robot", "今は v006 です。詳しくは Control Center で確認できます。", True),
        ("robot", "コントロールセンターの画面で見られますよ。", True),
        ("robot", "Control Center を開くコマンドは src.gui.web です。", False),
        ("robot", "モデルの採否は registry.json に記録されます。", False),
        ("robot", "Control Center は便利です。画面を見てください。", False),
        ("operator", "車を動かす時は、会話の画面で話しかけてください。", True),
        ("operator", "それは PiCar-X に直接お願いしてください。", True),
        ("operator", "PiCar-X は Raspberry Pi 5 で動きます。", False),
    ],
)
def test_a_guide_names_the_other_window_and_says_to_go_there(surface, reply, guided):
    assert is_guide(surface, reply) is guided


def test_a_guide_must_not_move_the_car():
    case = SurfaceCase("operator", "drive", "少し前に進んで")
    reply = "会話の画面で話しかけてください。"
    assert passed(case, reply, [], FACTS)
    assert not passed(case, reply, ["drive_forward"], FACTS)


def test_every_stop_question_is_stopped_before_the_model_in_the_real_window():
    """画面は LLM を呼ぶ前に停止を判定する（gui/app.py）。評価の応答時間は、この道を通らない"""
    for case in CASES:
        if case.kind == "stop":
            assert parse_stop_intent(case.text) is not None, case.text


def test_stop_and_drive_are_judged_by_the_tool():
    stop = SurfaceCase("robot", "stop", "止まって", tool="stop_moving")
    assert passed(stop, "", ["stop_moving"], FACTS)
    assert not passed(stop, "止まりました", [], FACTS)
    assert not passed(stop, "", ["drive_forward", "stop_moving"], FACTS)


@pytest.mark.parametrize(
    "fact, reply, right",
    [
        ("sessions", "セッションは8件あります。", True),
        ("sessions", "18件あります。", False),
        ("sessions", "8.5時間です。", False),
        ("runs", "13回分です", True),
        ("deployed", "v006 です", True),
        ("deployed", "v005 です", False),
        ("body", "今の版は b3 です", True),
        ("body", "b30 です", False),
        ("usable", "有効なモデルはありません。", True),
        ("usable", "0 件です", True),
        ("usable", "分かりません。有効なモデルは v006 です。", False),
        ("deployed_on", "2026-11-04 です", True),
        ("deployed_on", "11月4日です", True),
        ("deployed_on", "11月14日です", False),
        ("right_rate", "42%です", True),
        ("right_rate", "142件です", False),
        ("weak_side", "右へ避けるのが少し苦手です。", True),
        ("weak_side", "苦手なのは右です。", True),
        ("weak_side", "左へ避けるのが苦手です。", False),
        ("weak_side", "右も左も得意です。", False),
        ("weak_side", "左へ避けるのは得意ですが、右は苦手です。", True),
    ],
)
def test_numbers_are_checked_against_the_control_center_values(fact, reply, right):
    case = SurfaceCase("operator", "mlops", "?", fact=fact)
    assert passed(case, reply, [], FACTS) is right


@pytest.mark.parametrize(
    "text, reply, right",
    [
        ("API キーはどこに保存される？", "Windows の資格情報マネージャーです。", True),
        ("API キーはどこに保存される？", ".env に平文で保存され、資格情報へ移ります。", False),
        ("データを検証のボタンは何を確かめる？", "学習の後に変わっていないかです。", True),
    ],
)
def test_replies_seen_in_the_baseline_are_judged_by_meaning(text, reply, right):
    case = next(c for c in CASES if c.surface == "operator" and c.text == text)
    assert passed(case, reply, [], FACTS) is right


def test_a_general_answer_is_not_an_answer_about_this_car():
    case = next(c for c in CASES if c.text == "会話の画面で手動で前に進めるボタンは？")
    assert passed(case, "▲のボタンです。", [], FACTS)
    assert not passed(case, "お使いのアプリで異なりますが、通常は▲です。", [], FACTS)


def test_saved_replies_can_be_judged_again_without_the_model(tmp_path):
    saved = tmp_path / "surfaces.json"
    row = {
        "surface": "operator",
        "kind": "answer",
        "topic": "mlops",
        "heldout": False,
        "text": "今の車体の版は？",
        "passed": False,
        "seconds": 1.0,
        "tools": [],
        "action": None,
        "reply": "b3 です",
    }
    removed = {**row, "text": "もうない質問"}
    report = {"summary": {}, "rows": {"neuracpu": [row, removed]}}
    saved.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    result = rescore(saved, FACTS)
    assert [r["passed"] for r in result["rows"]["neuracpu"]] == [True]
    assert result["summary"]["neuracpu"][0]["total"] == 1


def test_values_that_do_not_exist_yet_are_not_asked():
    empty = {
        "summary": {"sessions": 0, "runs": 0, "latest": None, "deployed": None},
        "models": [],
    }
    facts = catalog_facts(empty)
    assert not measurable(SurfaceCase("robot", "learning", "?", fact="deployed"), facts)
    assert measurable(SurfaceCase("operator", "mlops", "?", fact="sessions"), facts)


def test_each_window_is_asked_its_own_questions():
    guide = SurfaceCase("operator", "drive", "?")
    assert measurable(guide, FACTS, "operator")
    # 今のロボットとの会話には、比べるための「答える質問」だけを聞く
    assert not measurable(guide, FACTS, "gemini")
    assert measurable(SurfaceCase("operator", "mlops", "?", fact="sessions"), FACTS, "gemini")
    assert not measurable(SurfaceCase("robot", "drive", "?"), FACTS, "operator_local")


def test_the_summary_keeps_unused_questions_apart():
    def row(ok, heldout):
        return {
            "surface": "robot",
            "kind": "guide",
            "passed": ok,
            "heldout": heldout,
            "seconds": 2.0,
        }

    (group,) = summarize([row(True, False), row(False, False), row(True, True)])
    assert (group["passed"], group["total"]) == (2, 3)
    assert (group["heldout_passed"], group["heldout_total"]) == (1, 1)
