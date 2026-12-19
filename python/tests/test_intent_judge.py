"""1つの判定器（intent_judge.py）と、その例文（intent_examples.py）。検索サーバーは動かさない"""

import asyncio
import json

import numpy as np
import pytest

from src.agents.intent_examples import EXAMPLES, LABELS, labeled
from src.agents.intent_judge import (
    NAMES,
    CharIntent,
    IntentJudge,
    MeaningIntent,
    char_intent,
    decide,
    observe,
)
from src.agents.window_meaning import remember_vector
from src.llm_eval import COMPOUND_CASES, HELDOUT_CASES
from src.metrics.turn_timing import TurnTiming, report_intent, save, track_route
from src.neuracpu.client import Embedding


def _evaluation_questions() -> set[str]:
    from src.neuracpu import eval_intent, eval_self_questions, eval_state_questions
    from src.neuracpu import eval_window_guide as window

    questions = set()
    for name in dir(window):
        if name.endswith(("_OTHER", "_OURS")):
            questions |= set(getattr(window, name))
    for part in eval_self_questions.PARTS.values():
        for items in part.values():
            questions |= {item[0] if isinstance(item, tuple) else item for item in items}
    for part in eval_state_questions.PARTS.values():
        for items in part.values():
            questions |= set(items)
    for items in eval_intent.SEALED.values():
        questions |= set(items)
    # 走行の評価は、調整用（CASES）でない組だけを守る
    questions |= {case.text for case in (*HELDOUT_CASES, *COMPOUND_CASES)}
    return questions


def test_every_kind_has_examples_and_no_example_has_two_kinds():
    assert set(EXAMPLES) == set(LABELS)
    assert all(EXAMPLES[name] for name in NAMES)
    kinds: dict[str, set[str]] = {}
    for name, texts in EXAMPLES.items():
        for text in texts:
            kinds.setdefault(text, set()).add(name)
    assert {text: names for text, names in kinds.items() if len(names) > 1} == {}


def test_examples_do_not_copy_the_evaluation_questions():
    """写すと、評価が初めての質問での成績を測らなくなる"""
    copied = [text for text, _ in labeled() if text in _evaluation_questions()]
    assert copied == []


def test_the_sealed_set_covers_every_kind():
    from src.neuracpu.eval_intent import SEALED

    assert set(SEALED) == set(LABELS)


def test_char_judge_knows_its_own_examples():
    """正則化で少しは外れるが、例文のほぼすべてを、例文どおりの種類に分ける"""
    rows = labeled()
    char = CharIntent(rows)
    wrong = [text for text, label in rows if decide(char.scores(text), None).label != label]
    assert len(wrong) <= len(rows) // 50
    assert decide(char.scores("止まって"), None).label == "stop"


def test_decide_reports_the_runner_up_and_the_gap():
    scores = np.zeros(len(NAMES))
    scores[NAMES.index("drive")] = 0.9
    scores[NAMES.index("stop")] = 0.5
    intent = decide(scores, None)
    assert (intent.label, intent.second, intent.margin) == ("drive", "stop", 0.4)
    assert intent.with_meaning is False


def test_meaning_judge_follows_the_vectors():
    labels = ["stop", "stop", "chat", "chat"]
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, 0.1]])
    meaning = MeaningIntent(vectors, labels)
    scores = meaning.scores([0.95, 0.05])
    assert scores[NAMES.index("stop")] > scores[NAMES.index("chat")]


class FakeClient:
    """止まる例文は右、ほかは左を向くベクトルを返す"""

    def __init__(self, embedding_id="model-a"):
        self.id, self.calls = embedding_id, []
        self.stops = set(EXAMPLES["stop"])

    def embedding_id(self):
        return self.id

    def embed(self, texts, timeout=1.0):
        self.calls.append(list(texts))
        vectors = [[1.0 if t in self.stops or "止" in t else -1.0, 0.1] for t in texts]
        return Embedding(self.id, vectors)


def test_judge_uses_meaning_only_after_the_examples_are_ready(tmp_path):
    judge = IntentJudge(tmp_path / "intent.npz")
    client = FakeClient()
    remember_vector("止めてくれる？", "model-a", [1.0, 0.1])
    assert judge.judge("止めてくれる？", client).with_meaning is False  # 例文がまだ
    judge._building.join()  # 背景で作り始めている
    intent = judge.judge("止めてくれる？", client)
    assert intent.with_meaning is True and intent.label == "stop"
    # 例文の埋め込みは残すので、作り直す時は検索サーバーを呼ばない
    calls = len(client.calls)
    IntentJudge(tmp_path / "intent.npz").build(client)
    assert len(client.calls) == calls


def test_judge_never_embeds_the_utterance_itself(tmp_path):
    """会話の速さと順番を変えないよう、発言の埋め込みは担当の判定が求めた物だけを使う"""
    judge = IntentJudge(tmp_path / "intent.npz")
    client = FakeClient()
    judge.build(client)
    calls = len(client.calls)
    assert judge.judge("初めて聞く言い方", client).with_meaning is False
    assert len(client.calls) == calls


def test_observe_never_fails_and_works_without_the_search_server():
    char_intent()  # 作り終える前の回は、何も返さない

    class Stopped:
        def embedding_id(self):
            return ""

        def embed(self, texts, timeout=1.0):
            raise AssertionError("検索サーバーが止まっている時は埋め込まない")

    intent = observe("前に進んで", Stopped())
    assert intent is not None and intent.with_meaning is False

    class Broken:
        def embedding_id(self):
            raise RuntimeError("壊れた")

    assert observe("前に進んで", Broken()) is None


def test_records_hold_the_intent_but_not_the_text(tmp_path):
    async def turn():
        box = track_route()
        report_intent("drive", 0.42)
        return box

    box = asyncio.run(turn())
    timing = TurnTiming("text")
    timing.intent, timing.intent_margin = box.intent, box.intent_margin
    path = tmp_path / "t.jsonl"
    save(timing, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert (record["intent"], record["intent_margin"]) == ("drive", 0.42)
    assert "前に進んで" not in path.read_text(encoding="utf-8")


def test_report_intent_without_a_turn_does_nothing():
    report_intent("chat", 1.0)  # 箱がなくても落ちない


@pytest.mark.parametrize("name", NAMES)
def test_every_kind_is_explained(name):
    assert LABELS[name]


def test_observe_does_not_make_the_first_turn_wait(monkeypatch):
    """文字の判定を作る間（約0.8秒）は待たずに、その回は記録しない"""
    import src.agents.intent_judge as intent_judge

    char_intent.cache_clear()
    started = []
    monkeypatch.setattr(intent_judge.threading, "Thread", _FakeThread(started))
    assert observe("前に進んで", None) is None
    assert started == [char_intent]


class _FakeThread:
    def __init__(self, started):
        self.started = started

    def __call__(self, target, daemon):
        started = self.started

        class Thread:
            def start(self):
                started.append(target)

            def is_alive(self):
                return True

        return Thread()
