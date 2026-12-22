"""この車の作りや能力の質問の見分け（self_question.py）。埋め込みは偽物で、検索サーバーは動かさない"""

import pytest

from src.agents import self_question
from src.agents.body_context import state_topics
from src.agents.self_examples import ABOUT_CAR, NOT_ABOUT_CAR
from src.agents.self_question import asks_about_me, may_be_about_me
from src.agents.window_guide import likely_other_window
from src.agents.window_meaning import WindowMeaning
from src.chat_eval.self_questions import PARTS, good
from src.neuracpu.client import Embedding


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


class FakeChecker:
    """PC の中の AI の代わり。決めた答えを返すか、失敗するか、待たせる"""

    def __init__(self, content="", error=None, wait=0.0):
        self.content, self.error, self.wait, self.calls = content, error, wait, []

    async def ainvoke(self, messages):
        import asyncio

        from langchain_core.messages import AIMessage

        self.calls.append(messages[-1].content)
        await asyncio.sleep(self.wait)
        if self.error:
            raise self.error
        return AIMessage(content=self.content)


@pytest.fixture
def checker(monkeypatch):
    def use(fake):
        monkeypatch.setenv(self_question.CHECK_ENV, "1")
        monkeypatch.setattr(self_question, "_checker", lambda: fake)
        return fake

    return use


async def test_the_model_decides_whether_the_answer_is_supported(checker):
    """文字の重なりでは通る作り話（根拠の語と数を使った「▲で 0.4 秒下がります」）も、AI が止める"""
    question = "きみは▲のボタンでどれくらい進められる？"
    answer = "▲のボタンを押すと、0.4 秒だけ後ろに下がります。"
    assert self_question.grounded_share(answer, [SCREEN]) >= self_question.GROUNDED
    fake = checker(FakeChecker('{"supported": false}'))
    assert await self_question.unfounded_about_me(question, answer, [SCREEN])
    assert "根拠:" in fake.calls[0] and answer in fake.calls[0] and "0.4 秒" in fake.calls[0]
    checker(FakeChecker('{"supported": true}'))
    assert not await self_question.unfounded_about_me(question, "0.4 秒だけ進みます。", [SCREEN])


@pytest.mark.parametrize(
    "fake",
    [
        FakeChecker(error=ConnectionError("Ollama が動いていない")),
        FakeChecker("JSON ではない"),
        FakeChecker('{"supported": "たぶん"}'),
    ],
)
async def test_the_overlap_decides_when_the_model_cannot(checker, fake):
    checker(fake)
    question = "きみの身長は何センチ？"
    assert await self_question.supported(question, "全高は約15センチです。", [SCREEN]) is None
    assert await self_question.unfounded_about_me(question, "全高は約15センチです。", [SCREEN])


async def test_a_slow_model_does_not_hold_the_reply(checker, monkeypatch):
    monkeypatch.setattr(self_question, "CHECK_SECONDS", 0.05)
    checker(FakeChecker('{"supported": true}', wait=1.0))
    assert await self_question.supported("きみの身長は？", "15センチです。", [SCREEN]) is None


async def test_the_model_is_asked_only_about_the_car(checker):
    fake = checker(FakeChecker('{"supported": false}'))
    answer = "アフリカゾウは約3トンから6トンです。"
    assert not await self_question.unfounded_about_me("象の体重はどのくらい？", answer, [SCREEN])
    assert fake.calls == []


async def test_the_evidence_is_read_ahead_only_for_questions_about_the_car(checker):
    """Gemini を待つ間に読ませる文は、確かめの文の先頭と同じ（読み直させない）"""
    fake = checker(FakeChecker('{"supported": true}'))
    question = "きみの身長は何センチ？"
    await self_question.read_ahead(question, [SCREEN])
    await self_question.supported(question, "全高は約15センチです。", [SCREEN])
    ahead, check = fake.calls
    assert check.startswith(ahead) and "約15センチ" not in ahead
    await self_question.read_ahead("象の体重はどのくらい？", [SCREEN])
    assert len(fake.calls) == 2


async def test_a_failed_read_ahead_changes_nothing(checker, monkeypatch):
    checker(FakeChecker(error=ConnectionError("Ollama が動いていない")))
    await self_question.read_ahead("きみの身長は何センチ？", [SCREEN])
    fake = checker(FakeChecker('{"supported": true}'))
    monkeypatch.setenv(self_question.CHECK_ENV, "0")
    await self_question.read_ahead("きみの身長は何センチ？", [SCREEN])
    assert fake.calls == []


async def test_the_reply_does_not_wait_for_the_model_to_load(checker, monkeypatch):
    """読み込みが間に合わない時は、待たずに文字の重なりで確かめる。読み込んだ後は、待って使う"""
    import asyncio

    monkeypatch.setattr(self_question, "_checker_used", float("-inf"))
    fake = checker(FakeChecker('{"supported": true}', wait=0.2))
    question = "きみの身長は何センチ？"
    ahead = asyncio.create_task(self_question.read_ahead(question, [SCREEN]))
    await asyncio.sleep(0.05)
    assert await self_question.supported(question, "15センチです。", [SCREEN]) is None
    assert len(fake.calls) == 1  # 確かめは頼まず、先読みだけが続いている
    await ahead
    again = asyncio.create_task(self_question.read_ahead(question, [SCREEN]))
    await asyncio.sleep(0.05)
    assert await self_question.supported(question, "15センチです。", [SCREEN]) is True
    await again


SOURCES = (
    "カメラと超音波の距離センサーが付いています。▲ を押すと 0.4 秒だけ進みます。",
    "前方 120cm",
)


@pytest.mark.parametrize(
    "answer, words",
    [
        ("超音波の距離センサーで測っています。", []),
        ("０．４秒だけ前に進みます。", []),
        ("SunFounder です。", ["SunFounder"]),
        ("はい、アームで持ち上げられます。", ["アーム"]),
        # 「120」の中の「2」とは一致とみなさない
        ("2秒間、前に進みます。", ["2"]),
    ],
)
def test_names_and_numbers_that_are_not_in_the_documents(answer, words):
    assert self_question.new_words("きみは何ができるの？", answer, SOURCES) == words


async def test_a_new_name_is_made_up_even_if_the_pc_ai_says_otherwise(monkeypatch):
    async def yes(*_):
        return True

    monkeypatch.setattr(self_question, "supported", yes)
    monkeypatch.setattr("src.agents.intent_judge.about_me_for_turn", yes)
    question = "きみを作った会社はどこ？"
    assert await self_question.unfounded_about_me(question, "SunFounder です。", SOURCES)
    assert not await self_question.unfounded_about_me(
        "何で測るの？", "超音波の距離センサーです。", SOURCES
    )
