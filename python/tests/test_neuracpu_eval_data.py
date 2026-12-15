"""PiCar-X の評価と NeuraCPU のベンチマークの間の約束（NEURACPU_INTEGRATION_PLAN.md の手順5・6）"""

import json
import sys

from src.agents.neuracpu_agent import ANSWER_PROMPT, NO_SURE_ANSWER, NOT_FOUND
from src.neuracpu import errors as search_errors
from src.neuracpu import eval_data
from src.neuracpu.client import SearchResult, Source
from src.neuracpu.eval_data import (
    PICARX_QA,
    QA_SETS,
    SPOKEN_QA,
    SPOKEN_QA_HELDOUT,
    UNKNOWN_MARKERS,
)
from src.neuracpu.eval_evidence import measure, report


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


def test_spoken_questions_can_be_written_for_bench_qa(tmp_path, monkeypatch):
    path = tmp_path / "spoken_qa.json"
    monkeypatch.setattr(sys, "argv", ["eval_data", "--write-qa", str(path), "--qa-set", "spoken"])
    eval_data.main()
    assert read_like_bench_qa(path) == [(q, list(e)) for q, e in SPOKEN_QA]


def test_question_sets_are_well_formed_and_do_not_overlap():
    for name, qa in QA_SETS.items():
        assert any(expect for _, expect in qa), name  # 答えのある質問がある
        for question, expect in qa:
            assert question and all(isinstance(word, str) and word for word in expect)
    # held-out は調整用の組と重ならない
    for tuned, held in (("written", "written-heldout"), ("spoken", "spoken-heldout")):
        assert not {q for q, _ in QA_SETS[tuned]} & {q for q, _ in QA_SETS[held]}
    # 声の形は、答えのない質問も持つ（基準を下げた時に「見つかった」が増えないかを見る）
    for qa in (SPOKEN_QA, SPOKEN_QA_HELDOUT):
        assert any(not expect for _, expect in qa)
    # 声の形は記号や？を使わない（話して書き起こされた形）
    for question, _ in SPOKEN_QA + SPOKEN_QA_HELDOUT:
        assert not set(question) & set("▲▼◀▶？?"), question


class FakeSearch:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    async def search(self, kind, query, max_chars=700):
        self.calls.append((kind, query, max_chars))
        found = self.answers.get(query)
        if found is None:
            return SearchResult(False, kind, error="x", error_kind=search_errors.TIMEOUT)
        return SearchResult(True, kind, "local", [Source("manual.html", t) for t in found])


async def test_evidence_measure_counts_kept_answers_and_empty_no_answers():
    qa = [
        ("上を押すと何秒進む", ["0.4"]),
        ("コマンド教えて", ["src.gui.web"]),
        ("値段はいくら", []),
        ("型番は何", []),
        ("遅い質問", ["x"]),
    ]
    search = FakeSearch(
        {
            "上を押すと何秒進む": ["▲▼ で 0.4 秒だけ前後に"],
            "コマンド教えて": ["押して話すボタン"],
            "値段はいくら": [],
            "型番は何": ["モーター"],
        }
    )

    result = await measure("spoken", qa, search.search, 250)

    assert (result.kept, result.answerable) == (1, 2)
    assert (result.empty, result.unanswerable) == (1, 2)
    assert result.errors == 1
    assert len(result.misses) == 2 and "src.gui.web" in result.misses[0]
    assert all(max_chars == 250 for _, _, max_chars in search.calls)
    assert "1/2 | 1/2" in report([result], 250)


def test_no_answer_replies_count_as_no_answer_in_the_evaluation():
    """答えがない時に Agent が言う言葉は、評価で「資料にないと答えた」と判定される"""
    for reply in (NOT_FOUND, NO_SURE_ANSWER, "資料には見つかりませんでした"):
        assert any(marker in reply for marker in UNKNOWN_MARKERS), reply
    # 資料で答える指示がモデルに言わせる言葉も同じ
    assert "資料には見つかりませんでした" in ANSWER_PROMPT
