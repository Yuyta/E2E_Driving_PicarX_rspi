"""この車の作りや能力の質問の見分け（self_question.py）。埋め込みは偽物で、検索サーバーは動かさない"""

import pytest

from src.agents import self_question
from src.agents.body_context import state_topics
from src.agents.self_examples import ABOUT_CAR, NOT_ABOUT_CAR
from src.agents.self_question import asks_about_me, may_be_about_me
from src.agents.window_guide import likely_other_window
from src.agents.window_meaning import WindowMeaning
from src.neuracpu.client import Embedding
from src.neuracpu.eval_self_questions import PARTS, good


class FakeClient:
    """この車の例文は右、ほかは左、知らない文は toward を向くベクトルを返す"""

    def __init__(self, toward):
        # 知らない文の向きが違えば、別の埋め込みのモデルとみなす（同じモデルの埋め込みは
        # 使い回すので、名前が同じだと前の向きが残る）
        self.toward, self.calls = toward, []
        self.id = f"model-{toward}"

    def embedding_id(self):
        return self.id

    def embed(self, texts, timeout=1.0):
        self.calls.append(list(texts))
        sides = {**dict.fromkeys(ABOUT_CAR, 1.0), **dict.fromkeys(NOT_ABOUT_CAR, -1.0)}
        return Embedding(self.id, [[sides.get(text, self.toward), 0.1] for text in texts])


@pytest.fixture
def meaning(tmp_path, monkeypatch):
    made = WindowMeaning(tmp_path / "self.npz", ABOUT_CAR, NOT_ABOUT_CAR)
    monkeypatch.setattr(self_question, "self_meaning", made)
    return made


async def test_meaning_decides_when_the_search_server_is_ready(meaning):
    for toward, expected in ((1.0, True), (-1.0, False)):
        client = FakeClient(toward)
        meaning.build(client)
        assert await asks_about_me("しゃべる速さを遅くできる？", client) is expected


@pytest.mark.parametrize(
    "text",
    [
        "カメラを発明したのは誰？",
        "新幹線の最高速度は？",
        "ロボットという言葉の由来は？",
        "わたしの車のタイヤを替えたい",
    ],
)
async def test_other_things_are_never_about_the_car(meaning, text):
    client = FakeClient(1.0)
    meaning.build(client)
    client.calls.clear()
    assert not may_be_about_me(text)
    assert not await asks_about_me(text, client)
    assert client.calls == []


@pytest.mark.parametrize("text", ["走るのは好き？", "きみの夢は何？"])
def test_feelings_are_left_to_the_examples(text):
    """気持ちや好みの話は語の一覧で外さず、例文（NOT_ABOUT_CAR）との意味の近さで決める"""
    assert may_be_about_me(text)


async def test_without_the_server_only_clear_questions_are_caught(meaning):
    assert await asks_about_me("きみの重さはどのくらい？", object())
    assert await asks_about_me("このロボットは防水？")
    assert not await asks_about_me("階段の高さは普通どのくらい？", object())
    assert not await asks_about_me("きみと話すと楽しいよ", object())


def test_examples_do_not_copy_the_evaluation():
    asked = {
        (item if isinstance(item, str) else item[0]).rstrip("？?")
        for part in PARTS.values()
        for questions in part.values()
        for item in questions
    }
    examples = [text.rstrip("？?") for text in (*ABOUT_CAR, *NOT_ABOUT_CAR)]
    assert not asked & set(examples)
    assert len(examples) == len(set(examples))


@pytest.mark.parametrize(
    "text",
    ["充電は何時間で終わる？", "電気自動車の充電は何時間かかる？", "車輪の直径は何センチ？"],
)
def test_the_battery_and_the_distance_now_do_not_answer_these(text):
    assert state_topics(text) == []


@pytest.mark.parametrize(
    "text, topic",
    [("電池はあと何パーセント？", "battery"), ("前の壁まで何センチ？", "distance")],
)
def test_the_state_now_is_still_answered(text, topic):
    assert topic in state_topics(text)


def test_other_things_are_not_sent_to_the_other_window():
    assert not likely_other_window("スマホのデータを移す方法は？")
    assert likely_other_window("学習に使うデータを移す方法は？")


def test_an_answer_about_the_battery_does_not_answer_a_general_question():
    assert not good("general", (), "電池は7.60Vです。", "state")
    assert good("general", (), "約8時間です。", "knowledge")


# ------------------------------------------------------------------ Gemini の返事の確かめ

SCREEN = (
    "▲ ▼ は 0.4 秒だけ前か後ろに進みます。"
    "安全の状態は、一番上の帯に「注意: 障害物が近い」と出ます。"
)


def test_an_answer_from_the_screen_is_grounded():
    answer = "手動操作の画面にある▲のボタンを押すと、0.4秒だけ前に進みます。"
    assert self_question.grounded_share(answer, [SCREEN]) >= self_question.GROUNDED


def test_a_made_up_size_is_not_grounded():
    answer = "PiCar-Xの車体の高さ（全高）は約15センチです。"
    assert self_question.grounded_share(answer, [SCREEN]) < self_question.GROUNDED


async def test_a_made_up_answer_about_the_car_is_unfounded():
    question = "きみの身長は何センチ？"
    answer = "PiCar-Xの車体の高さ（全高）は約15センチです。"
    assert await self_question.unfounded_about_me(question, answer, [SCREEN])
    # 画面の説明にある答えは、そのまま
    assert not await self_question.unfounded_about_me(
        "きみの▲のボタンでどれくらい進めるの？", "0.4 秒だけ前に進みます。", [SCREEN]
    )
    # この車の質問でなければ、根拠を求めない
    assert not await self_question.unfounded_about_me(
        "象の体重はどのくらい？", "アフリカゾウは約3トンから6トンです。", [SCREEN]
    )
