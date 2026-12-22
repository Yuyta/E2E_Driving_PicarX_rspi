"""会話で場所の名前を教える・聞く（src/agents/place_talk.py）"""

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents import chosen_examples
from src.agents.graph import create_agent_graph, router_prompt, without_local_only
from src.agents.local_agent import LocalAgent
from src.agents.place_talk import CONFIRM_SEC, LOCAL_ONLY, UNREADABLE, PlaceTalk, when_text
from src.chat_eval.data import ROUTE_CASES
from src.config import ModelPreset
from src.e2e.places.graph import PlaceStore
from src.llm_eval import CASES, COMPOUND_CASES, HELDOUT_CASES
from src.memory.store import MemoryStore
from tests.test_local_agent import make_status_client, make_tools
from tests.test_research_agent import make_agent, make_llm, say


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def store(tmp_path):
    return PlaceStore(tmp_path / "home.json")


@pytest.fixture
def talk(store):
    return PlaceTalk(store, clock=Clock())


def names(store):
    return [p.name for p in store.load().places.values()]


def here(store):
    graph = store.load()
    return graph.places[graph.last_place].name if graph.last_place else None


# ------------------------------------------------------------------------- 教える


@pytest.mark.parametrize(
    "text, name",
    [
        ("ここはキッチンだよ", "キッチン"),
        ("ここはキッチンだよ。", "キッチン"),
        ("ここはキッチン", "キッチン"),
        ("ここがリビングです", "リビング"),
        ("ここは、玄関だよ！", "玄関"),
        ("この部屋は寝室だよ", "寝室"),
        ("今いるのは廊下だよ", "廊下"),
        ("今いる場所は和室です", "和室"),
        ("ここの名前は書斎だよ", "書斎"),
        ("ここはうちの台所なんだ", "台所"),
        ("ここはお風呂だよ", "お風呂"),
        ("ここはたろうの部屋だよ", "たろうの部屋"),
        ("ここは子供部屋だね", "子供部屋"),
        ("ここはキッチンだよ、覚えておいて", "キッチン"),
        ("ここはキッチンだよ。覚えてね", "キッチン"),
        ("ここをキッチンとして覚えて", "キッチン"),
        ("ここを書斎って呼んで", "書斎"),
        ("ここの名前を秘密基地にして", "秘密基地"),
        ("ここは秘密基地という場所だよ", "秘密基地"),
        ("ここは「ひだまり」と覚えて", "ひだまり"),
        ("ここはリビングじゃなくてダイニングだよ", "ダイニング"),
        ("ここはさくらの部屋だよ", "さくらの部屋"),
        ("ここはねこの部屋だよ", "ねこの部屋"),
        ("ここ、洗面所ね", "洗面所"),
        ("ここはね、洗面所なんだよね", "洗面所"),
        ("いまいる部屋ってね、書斎なんだよね", "書斎"),
        ("ここはひみつきちっていうんだ", "ひみつきち"),
        ("ここはリビングじゃないよ、ダイニングだよ", "ダイニング"),
    ],
)
def test_teaching_the_current_place(talk, store, text, name):
    reply = talk.handle(text)
    assert reply is not None and reply.kind == "place:teach"
    assert name in reply.text
    assert names(store) == [name] and here(store) == name


@pytest.mark.parametrize(
    "text",
    [
        "ここは寒いね",
        "ここは静かだね",
        "ここは広い部屋だね",
        "ここはきれいな部屋だね",
        "ここは誰の部屋？",
        "ここは何？",
        "ここは大丈夫？",
        "ここは大丈夫だよ",
        "ここは危険だよ",
        "ここは段差だよ",
        "ここは行き止まりだよ",
        "ここは天国だね",
        "ここは好きな場所だよ",
        "ここは家だよ",
        "ここで止まって",
        "ここから前に進んで",
        "ここはキッチン？",
        "ここはさっきの部屋だよ",
        "ここはいつもの部屋だよ",
        "ここはあの部屋だよ",
        "ここ、邪魔ね",
        "ここ、右ね",
        "ここは寒いんだよね",
        "お母さんはキッチンにいるよ",
        "昨日キッチンに来たよ",
        "友達が家に来たよ",
    ],
)
def test_other_words_about_here_are_not_place_names(talk, store, text):
    reply = talk.handle(text)
    assert reply is None
    assert names(store) == []


def test_unknown_words_are_confirmed_before_saving(talk, store):
    assert talk.handle("ここは研究基地だよ").kind == "place:ask"
    assert names(store) == []
    assert talk.handle("うん").kind == "place:teach"
    assert names(store) == ["研究基地"] and here(store) == "研究基地"


def test_arriving_somewhere_is_confirmed(talk, store):
    # 来たのは話している人だけかもしれない
    assert talk.handle("今ね、リビングに来たよ").kind == "place:ask"
    assert names(store) == []
    talk.handle("はい")
    assert here(store) == "リビング"


@pytest.mark.parametrize("between", ["いいえ", "違うよ", "前に進んで"])
def test_a_confirmation_is_only_for_the_very_next_words(talk, store, between):
    talk.handle("ここは研究基地だよ")
    talk.handle(between)
    assert talk.handle("はい") is None
    assert names(store) == []


def test_an_old_confirmation_expires(talk, store):
    talk.handle("ここは研究基地だよ")
    talk._clock.now = CONFIRM_SEC + 1
    assert talk.handle("はい") is None
    assert names(store) == []


def test_yes_without_a_question_is_ordinary_talk(talk):
    assert talk.handle("はい") is None
    assert talk.handle("いいえ") is None


def test_teaching_a_known_place_only_moves_the_current_place(talk, store):
    talk.handle("ここはキッチンだよ")
    talk.handle("ここはリビングだよ")
    assert talk.handle("ここはキッチンだよ").kind == "place:here"
    assert names(store) == ["キッチン", "リビング"] and here(store) == "キッチン"


def test_denying_the_current_place_forgets_where_it_is(talk, store):
    talk.handle("ここはキッチンだよ")
    assert talk.handle("ここはキッチンじゃないよ").kind == "place:not_here"
    assert here(store) is None and names(store) == ["キッチン"]


# --------------------------------------------------------------------------- 聞く


@pytest.mark.parametrize(
    "text", ["ここはどこ？", "ここはどこ", "今どこにいるの？", "ここどこ？", "ここはどこか分かる？"]
)
def test_where_tells_the_last_taught_place_without_claiming_it(talk, text):
    assert "見分けられません" in talk.handle(text).text
    talk.handle("ここはキッチンだよ")
    reply = talk.handle(text)
    assert reply.kind == "place:where"
    assert "今日の" in reply.text and "キッチン" in reply.text
    assert "違うかもしれません" in reply.text


def test_when_text_is_easy_to_hear():
    now = datetime(2026, 12, 15, 9, 0)
    assert when_text("2026-12-15T08:05:00", now) == "今日の8時5分"
    assert when_text("2026-12-14T23:00:00", now) == "昨日の23時0分"
    assert when_text("2026-12-01T10:00:00", now) == "12月1日"
    assert when_text(None, now) == when_text("壊れた日時", now) == ""


@pytest.mark.parametrize(
    "text",
    [
        "知ってる場所は？",
        "覚えている場所を教えて",
        "どの部屋を知ってる？",
        "場所はどこを覚えてる？",
    ],
)
def test_list_separates_places_not_to_enter(talk, text):
    assert "まだ場所を教わっていません" in talk.handle(text).text
    talk.handle("ここはキッチンだよ")
    talk.handle("浴室には入らないで")
    assert talk.handle(text).text == "覚えている場所は、キッチンです。入らない場所は、浴室です。"


def test_asking_about_one_place(talk):
    assert talk.handle("キッチンを知ってる？").kind == "place:unknown"
    talk.handle("ここはキッチンだよ")
    assert talk.handle("キッチンを知ってる？").kind == "place:known"
    assert talk.handle("富士山を知ってる？") is None


# ------------------------------------------------------- 入らない場所・呼び方・忘れる


@pytest.mark.parametrize(
    "text",
    ["浴室には入らないで", "浴室に入らないでね", "浴室は立入禁止だよ", "浴室には入っちゃだめだよ"],
)
def test_no_go_place_is_saved_and_says_it_is_not_enforced_yet(talk, store, text):
    reply = talk.handle(text)
    assert store.load().get("浴室").no_go
    assert here(store) is None  # 今いる場所ではない
    assert "止めてください" in reply.text
    assert talk.handle("浴室に入ってもいいよ").kind == "place:go"
    assert not store.load().get("浴室").no_go


@pytest.mark.parametrize(
    "text", ["前には行かないで", "そっちに行かないで", "これ以上行かないで", "猫に近づかないで"]
)
def test_stay_away_from_other_things_is_not_a_place(talk, store, text):
    assert talk.handle(text) is None
    assert names(store) == []


def test_no_go_here_asks_for_a_name(talk, store):
    assert "名前で教えて" in talk.handle("ここには入らないで").text
    assert names(store) == []


def test_rename_and_alias_need_a_known_place(talk, store):
    assert talk.handle("キッチンの名前を台所にして") is None
    talk.handle("ここはキッチンだよ")
    assert talk.handle("キッチンは台所とも言うよ").kind == "place:alias"
    assert store.load().find("台所").name == "キッチン"
    assert talk.handle("キッチンの名前を調理場にして") is not None
    assert store.load().find("調理場") is not None
    assert talk.handle("あなたの名前をポチにして") is None


def test_name_already_used_is_explained(talk, store):
    talk.handle("ここはキッチンだよ")
    talk.handle("ここはリビングだよ")
    before = store.load().to_dict()
    reply = talk.handle("リビングの名前をキッチンにして")
    assert reply.kind == "place:error" and "キッチン" in reply.text
    assert store.load().to_dict() == before


def test_forgetting_is_confirmed(talk, store):
    talk.handle("ここはキッチンだよ")
    assert talk.handle("キッチンを忘れて").kind == "place:ask"
    assert names(store) == ["キッチン"]
    assert talk.handle("はい").kind == "place:forget"
    assert names(store) == [] and here(store) is None
    assert talk.handle("好きな色は忘れて") is None


@pytest.mark.parametrize("text", ["キッチンに行って", "キッチンまで行ける？", "寝室へ向かって"])
def test_going_to_a_place_is_refused_instead_of_driving(talk, text):
    assert "まだできません" in talk.handle(text).text


@pytest.mark.parametrize(
    "text", ["見回りして", "家の中をパトロールしてきて", "見回りに行ってくれる？"]
)
def test_patrol_is_refused_but_looking_around_is_left_alone(talk, text):
    assert "まだできません" in talk.handle(text).text
    assert talk.handle("周りを見回して") is None


# --------------------------------------------------------------------- 壊さない・奪わない


def test_broken_file_is_reported_and_left_alone(talk, store):
    store.path.write_text("{壊れた", encoding="utf-8")
    for text in ("ここはキッチンだよ", "ここはどこ？", "キッチンを知ってる？"):
        reply = talk.handle(text)
        assert reply.text == UNREADABLE and reply.detail
    assert store.path.read_text(encoding="utf-8") == "{壊れた"
    # 場所の記録が壊れていても、走行や記憶の発言は止めない
    for text in ("前に行って", "好きな色は忘れて", "前には行かないで"):
        assert talk.handle(text) is None


def test_edit_saves_only_changes_that_succeeded(store):
    with store.edit() as graph:
        graph.find("キッチン")
    assert not store.path.exists()
    with pytest.raises(RuntimeError):
        with store.edit() as graph:
            graph.add_place("キッチン")
            raise RuntimeError
    assert not store.path.exists()


EVALUATED = [text for text, _ in ROUTE_CASES] + [
    case.text for case in [*CASES, *HELDOUT_CASES, *COMPOUND_CASES]
]


@pytest.mark.parametrize("text", EVALUATED)
def test_utterances_of_the_other_evaluations_are_not_taken(talk, text):
    talk.handle("ここはキッチンだよ")
    assert talk.handle(text) is None


# ---------------------------------------------------------------------------- Agent


def local_agent(store, *replies, memory=None):
    return LocalAgent(
        llm=make_llm(*replies),
        status_client=make_status_client(),
        memory=memory or MemoryStore(":memory:"),
        tools=make_tools(),
        places=PlaceTalk(store),
    )


async def test_local_agent_learns_without_the_llm(store):
    agent = local_agent(store)
    reply = await say(agent, "ここはキッチンだよ")
    assert "覚えました" in reply.content and reply.additional_kwargs[LOCAL_ONLY]
    agent._llm.ainvoke.assert_not_awaited()
    assert here(store) == "キッチン"


async def test_research_agent_learns_without_the_llm_or_search(store):
    agent = make_agent()
    agent._places = PlaceTalk(store)
    await say(agent, "ここはキッチンだよ")
    assert agent.last_action == "place:teach" and here(store) == "キッチン"
    reply = await say(agent, "ここはどこ？")
    assert agent.last_action == "place:where" and "キッチン" in reply.content
    agent._llm.ainvoke.assert_not_awaited()
    assert agent._search.calls == []


async def test_robot_naming_still_works_next_to_place_talk(store):
    memory = MemoryStore(":memory:")
    agent = make_agent(memory=memory)
    agent._places = PlaceTalk(store)
    await say(agent, "あなたの名前はポチだよ")
    assert agent.last_action == "remember:name" and names(store) == []


async def test_place_read_by_the_llm_is_confirmed_not_saved_as_a_fact(store):
    memory = MemoryStore(":memory:")
    action = {"action": "remember", "key": "今の場所", "value": "台所"}
    agent = local_agent(store, action, memory=memory)
    reply = await say(agent, "今いるところね、うちの台所なのよね実は")
    assert "覚えますか" in reply.content and reply.additional_kwargs[LOCAL_ONLY]
    assert memory.facts() == {} and names(store) == []
    await say(agent, "はい")
    assert here(store) == "台所" and memory.facts() == {}


async def test_current_place_never_becomes_a_fact_but_other_places_do(store):
    memory = MemoryStore(":memory:")
    agent = local_agent(
        store,
        {"action": "remember", "key": "現在の場所", "value": "寒い"},
        {"action": "remember", "key": "鍵の場所", "value": "引き出し"},
        memory=memory,
    )
    reply = await say(agent, "現在の場所は寒い")
    assert "ここはキッチンだよ" in reply.content and memory.facts() == {}
    await say(agent, "鍵の場所は引き出しだよ。覚えておいて")
    assert memory.facts() == {"鍵の場所": "引き出し"}


def gemini(store, *responses):
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(side_effect=[AIMessage(content=r) for r in responses])
    with patch("src.llm_factory.LLMFactory.create", return_value=llm):
        app = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH,
            status_client=make_status_client(),
            memory=MemoryStore(":memory:"),
            places=PlaceTalk(store),
        )
    return app, llm


async def test_place_names_are_never_sent_to_gemini(store, monkeypatch):
    monkeypatch.setenv(chosen_examples.ENV, "0")  # 指示の文を、試験の順番で変えない
    app, llm = gemini(store, "こんにちは。")
    messages = []
    for text in ("やあ、元気？", "ここは書斎だよ", "納戸には入らないで", "知ってる場所は？"):
        if text == "やあ、元気？":
            messages += [HumanMessage(content=text), AIMessage(content="元気です。")]
            continue
        state = {"messages": messages + [HumanMessage(content=text)]}
        messages = (await app.ainvoke(state))["messages"]
    llm.ainvoke.assert_not_awaited()
    assert names(store) == ["書斎", "納戸"]

    await app.ainvoke({"messages": messages + [HumanMessage(content="調子はどう")]})
    instructions, *talk = llm.ainvoke.await_args.args[0]
    # 固定の指示は、利用者の場所を知らない文と同じ。残りの会話には、場所の話が一切ない
    assert instructions.content == router_prompt("調子はどう")
    sent = " ".join(str(m.content) for m in talk)
    assert "元気です" in sent and "調子はどう" in sent
    for private in ("書斎", "納戸", "場所"):
        assert private not in sent
    assert "書斎" not in instructions.content and "納戸" not in instructions.content


def test_only_the_place_turns_are_removed():
    first, second = HumanMessage(content="こんにちは"), AIMessage(content="どうも")
    place = AIMessage(content="覚えました", additional_kwargs={LOCAL_ONLY: True})
    last = HumanMessage(content="前に進んで")
    history = [first, second, HumanMessage(content="ここは玄関"), place, last]
    assert without_local_only(history) == [first, second, last]


def test_place_graph_file_is_not_shared_with_the_users_home(tmp_path):
    from src.agents.place_talk import shared_place_talk

    shared_place_talk().handle("ここはキッチンだよ")
    saved = json.loads((tmp_path / "places.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in saved["places"]] == ["キッチン"]
