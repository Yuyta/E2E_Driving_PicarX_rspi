"""意味の近さによる担当の見分け（window_meaning.py）。埋め込みは偽物で、検索サーバーは動かさない"""

import threading

import numpy as np
import pytest

from src.agents import window_guide, window_meaning
from src.agents.window_examples import OTHER_WINDOW, THIS_WINDOW
from src.agents.window_meaning import MeaningJudge, WindowMeaning
from src.neuracpu.client import Embedding

OTHERS = set(OTHER_WINDOW)


class FakeClient:
    """統合チャットの例文は右、ほかは左を向くベクトルを返す"""

    def __init__(self, embedding_id="model-a", toward=1.0):
        self.id, self.toward, self.calls = embedding_id, toward, []

    def embedding_id(self):
        return self.id

    def embed(self, texts, timeout=1.0):
        self.calls.append(list(texts))
        known = OTHERS | set(THIS_WINDOW)
        vectors = [
            [1.0 if t in OTHERS else -1.0 if t in known else self.toward, 0.1] for t in texts
        ]
        return Embedding(self.id, vectors)


@pytest.fixture
def meaning(tmp_path, monkeypatch):
    made = WindowMeaning(tmp_path / "examples.npz")
    monkeypatch.setattr(window_guide, "shared_meaning", made)
    return made


def test_judge_separates_the_two_sides():
    vectors = np.array([[1.0, 0.2], [0.9, 0.1], [-1.0, 0.1], [-0.8, 0.2]])
    judge = MeaningJudge(vectors, np.array([1.0, 1.0, -1.0, -1.0]))
    assert judge.score([1.0, 0.1]) > 0 > judge.score([-1.0, 0.1])


async def test_meaning_guides_what_the_letters_cannot(meaning):
    """文字の並びだけでは見分けられない言い方も、意味が近ければ案内する。

    前の「新しく作った頭脳を車へ載せる手順を知りたい」は、普段の言葉の例文を足して
    文字だけで案内できるようになった（2026-12-19）
    """
    text = "撮った写真のピンぼけを取り除く作業はどこでやる？"
    assert window_guide.guide(text) is None
    client = FakeClient()
    meaning.build(client)
    await window_guide.prepare_meaning(text, client)
    assert meaning.score(text) > 0
    assert window_guide.guide(text) == window_guide.GUIDE


async def test_driving_is_decided_without_asking_the_server(meaning):
    client = FakeClient()
    meaning.build(client)
    client.calls.clear()
    for text in ("少し前に進んで", "止まって", "電池はあとどれくらい？", "前に何がある？"):
        await window_guide.prepare_meaning(text, client)
        assert window_guide.guide(text) is None
    assert client.calls == []


async def test_without_the_server_nothing_changes(meaning):
    class Old:
        """古い NeuraCPU や、準備中の検索サーバー"""

        def embedding_id(self):
            return ""

    await window_guide.prepare_meaning("新しく作った頭脳を載せたい", Old())
    await window_guide.prepare_meaning("新しく作った頭脳を載せたい", object())
    assert meaning.score("新しく作った頭脳を載せたい") is None


def test_examples_are_embedded_once_and_again_when_the_model_changes(meaning, tmp_path):
    first = FakeClient()
    meaning.build(first)
    assert len(first.calls) == 1
    again = FakeClient()
    WindowMeaning(tmp_path / "examples.npz").build(again)
    assert again.calls == []
    changed = FakeClient("model-b")
    WindowMeaning(tmp_path / "examples.npz").build(changed)
    assert len(changed.calls) == 1


async def test_the_question_is_not_written_to_the_disk(meaning, tmp_path):
    client = FakeClient()
    meaning.build(client)
    before = (tmp_path / "examples.npz").read_bytes()
    await window_guide.prepare_meaning("秘密の質問の仕組みは？", client)
    assert (tmp_path / "examples.npz").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["examples.npz"]


def test_a_failed_build_leaves_the_letters_in_charge(meaning):
    class Broken(FakeClient):
        def embed(self, texts, timeout=1.0):
            return None

    meaning.build(Broken())
    assert window_guide.guide("モデルを二つ並べて見たい") == window_guide.GUIDE


async def test_a_late_embedding_is_used_by_the_next_check_not_made_again(meaning, monkeypatch):
    """1秒に間に合わなくても計算を捨てず、同じ発言を2度計算させない"""
    monkeypatch.setattr(window_meaning, "EMBED_TIMEOUT_SEC", 0.05)
    release = threading.Event()

    class Slow(FakeClient):
        def embed(self, texts, timeout=1.0):
            if len(texts) == 1:
                assert release.wait(5)
            return super().embed(texts, timeout)

    client = Slow()
    meaning.build(client)
    client.calls.clear()
    text = "遅れて届く発言の例"
    await meaning.prepare(text, client)
    assert meaning.score(text) is None  # 間に合わない時は、文字の並びだけで決める
    await meaning.prepare(text, client)  # 計算の途中に、もう一度聞いても
    release.set()
    monkeypatch.setattr(window_meaning, "EMBED_TIMEOUT_SEC", 5)
    await meaning.prepare(text, client)
    assert meaning.score(text) > 0
    assert client.calls == [[text]]  # 計算は1回だけ
