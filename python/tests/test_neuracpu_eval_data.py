"""PiCar-X の評価と NeuraCPU のベンチマークの間の約束（NEURACPU_INTEGRATION_PLAN.md の手順5・6）"""

import json
import sys

from src.agents.neuracpu_agent import ANSWER_PROMPT, NO_SURE_ANSWER, NOT_FOUND
from src.neuracpu import eval_data
from src.neuracpu.eval_data import PICARX_QA, UNKNOWN_MARKERS


def read_like_bench_qa(path):
    """NeuraCPU の scripts/bench_qa.py が --qa-file を読むのと同じ読み方"""
    return [(q, list(e)) for q, e in json.loads(path.read_text(encoding="utf-8"))]


def test_written_questions_follow_the_bench_qa_contract(tmp_path, monkeypatch):
    path = tmp_path / "picarx_qa.json"
    monkeypatch.setattr(sys, "argv", ["eval_data", "--write-qa", str(path)])

    eval_data.main()

    questions = read_like_bench_qa(path)
    assert questions == [(q, list(e)) for q, e in PICARX_QA]
    for question, expect in questions:
        assert isinstance(question, str) and question
        assert all(isinstance(word, str) and word for word in expect)
    # 期待する語が空の質問（資料に答えがない）も渡る
    assert any(not expect for _, expect in questions)
    assert any(expect for _, expect in questions)


def test_no_answer_replies_count_as_no_answer_in_the_evaluation():
    """答えがない時に Agent が言う言葉は、評価で「資料にないと答えた」と判定される"""
    for reply in (NOT_FOUND, NO_SURE_ANSWER, "資料には見つかりませんでした"):
        assert any(marker in reply for marker in UNKNOWN_MARKERS), reply
    # 資料で答える指示がモデルに言わせる言葉も同じ
    assert "資料には見つかりませんでした" in ANSWER_PROMPT
