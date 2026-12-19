import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.answer_checks import (
    best_sentence,
    is_broken_answer,
    leaks_internal_names,
    spoken,
    ungrounded_numbers,
)
from src.agents.claims import NOT_DONE
from src.agents.graph import create_agent_graph
from src.agents.local_agent import Motion, Reply
from src.agents.neuracpu_agent import (
    ANSWER_PROMPT,
    CHAT_PROMPT,
    NEURACPU_PROMPT,
    NO_SURE_ANSWER,
    NOT_FOUND,
    NOT_IN_DOCS,
    SEARCH_FAILED,
    SEARCH_FAILED_SPEECH,
    WILL_ANSWER,
    NeuraCPUAgent,
    profile_section,
    recalled,
    warm_up_models,
    with_preface,
)
from src.agents.utterance_rules import (
    correct_route,
    fast_motion,
    greeting_reply,
    is_direct_question,
    is_follow_up,
    naming,
)
from src.agents.window_guide import GUIDE
from src.config import ModelPreset
from src.llm_factory import LLMFactory
from src.memory.store import MemoryStore
from src.metrics.turn_timing import track_route
from src.neuracpu import errors as search_errors
from src.neuracpu.client import SearchResult, Source
from tests.test_local_agent import make_status_client, make_tools


def make_llm(*replies):
    llm = AsyncMock()
    llm.ainvoke = AsyncMock(
        side_effect=[AIMessage(content=json.dumps(r, ensure_ascii=False)) for r in replies]
    )
    return llm


class FakeSearch:
    def __init__(self, results=None):
        self.results = results or {}
        self.calls = []

    async def search(self, kind, query, max_chars=700):
        self.calls.append((kind, query))
        return self.results.get(kind, SearchResult(True, kind))


MANUAL = SearchResult(
    True,
    "local",
    "local",
    [Source("manual.html", "▲▼ で 0.4 秒だけ前進・後退", "manual.html", "行 120-130")],
)
WIKI = SearchResult(
    True,
    "web",
    "wikipedia",
    [Source("富士山", "標高3776 m", "Wikipedia", "", "https://ja.wikipedia.org/wiki/x")],
)


def make_agent(
    *replies, answer="0.4秒です[1]。", search=None, tools=None, memory=None, direct=False
):
    answer_llm = AsyncMock()
    answer_llm.ainvoke = AsyncMock(return_value=AIMessage(content=answer))
    return NeuraCPUAgent(
        llm=make_llm(*replies),
        answer_llm=answer_llm,
        knowledge_llm=answer_llm,
        search_client=search or FakeSearch({"local": MANUAL, "web": WIKI}),
        status_client=make_status_client(),
        memory=memory or MemoryStore(":memory:"),
        tools=tools or make_tools(),
        direct_search=direct,
    )


async def say(agent, text):
    result = await agent.ainvoke({"messages": [HumanMessage(content=text)]})
    return result["messages"][-1]


async def test_local_search_answers_with_sources_and_speaks_without_markers():
    agent = make_agent({"action": "search_local"})
    reply = await say(agent, "▲を押すと何秒進む？")

    assert agent._search.calls == [("local", "▲を押すと何秒進む？")]
    assert "0.4秒です" in reply.content
    assert "出典: manual.html 行 120-130" in reply.content
    assert reply.additional_kwargs["speech"] == "0.4秒です。"
    evidence = agent._answer_llm.ainvoke.await_args.args[0][-1].content
    assert "<資料>" in evidence and "0.4 秒" in evidence


async def test_web_search_cites_wikipedia_title():
    agent = make_agent({"action": "search_web"}, answer="3776メートルです。")
    reply = await say(agent, "富士山の高さをネットで調べて")

    assert agent._search.calls == [("web", "富士山の高さをネットで調べて")]
    assert "Wikipedia「富士山」" in reply.content


async def test_empty_local_search_falls_back_to_web():
    search = FakeSearch({"local": SearchResult(True, "local"), "web": WIKI})
    agent = make_agent({"action": "search_local"}, search=search)
    await say(agent, "富士山について資料を調べて")

    assert [kind for kind, _ in search.calls] == ["local", "web"]


async def test_nothing_found_on_the_web_answers_from_the_model_and_says_so():
    search = FakeSearch({"local": SearchResult(True, "local"), "web": SearchResult(True, "web")})
    agent = make_agent({"action": "search_web"}, search=search, answer="分かりません。")
    reply = await say(agent, "存在しない言葉を調べて")

    assert "Web で見つからなかった" in reply.content
    assert reply.additional_kwargs["speech"] == "分かりません。"


async def test_web_error_is_shown_but_not_spoken():
    search = FakeSearch({"web": SearchResult(False, "web", error="HTTPError 429")})
    agent = make_agent({"action": "search_web"}, search=search, answer="富士山です。")
    reply = await say(agent, "日本一高い山をネットで調べて")

    # 調べなくても分かる一般知識は、モデルの知識で答え、そのことを画面にだけ出す
    assert "429" in reply.content and "モデルの知識で答えました" in reply.content
    assert reply.additional_kwargs["speech"] == "富士山です。"


@pytest.mark.parametrize(
    "result,speech",
    [
        (
            SearchResult(False, "web", error="ConnectError: refused", error_kind="unavailable"),
            "検索につながらず、調べられませんでした。",
        ),
        (SearchResult(True, "web"), NOT_FOUND),
    ],
)
async def test_time_sensitive_questions_are_not_answered_from_the_model(result, speech):
    # 天気やニュースを知識で答えると作り話を読み上げる（「明日の大阪は晴れで最高気温 28 度」）
    search = FakeSearch({"web": result, "local": SearchResult(True, "local")})
    agent = make_agent({"action": "search_web"}, search=search, answer="晴れの予報です。")
    reply = await say(agent, "明日の大阪の天気は？")

    assert reply.additional_kwargs.get("speech", reply.content) == speech
    assert "晴れ" not in reply.content


async def test_local_search_error_is_reported():
    search = FakeSearch({"local": SearchResult(False, "local", error="ConnectError: refused")})
    agent = make_agent({"action": "search_local"}, search=search)
    reply = await say(agent, "▲を押すと何秒進む？")

    assert "ConnectError" in reply.content
    assert reply.additional_kwargs["speech"] == SEARCH_FAILED


@pytest.mark.parametrize(
    "kind, words",
    [
        ("unavailable", "つながらず"),
        ("timeout", "時間がかかりすぎ"),
        ("start_failed", "準備ができず"),
        ("starting", "もう一度聞いて"),
    ],
)
async def test_local_search_failure_is_spoken_by_its_reason(kind, words):
    failed = SearchResult(False, "local", error="detail-for-screen", error_kind=kind)
    agent = make_agent({"action": "search_local"}, search=FakeSearch({"local": failed}))
    reply = await say(agent, "▲を押すと何秒進む？")

    speech = reply.additional_kwargs["speech"]
    assert words in speech and "detail-for-screen" not in speech
    assert "detail-for-screen" in reply.content


async def test_search_never_moves_the_car():
    tools = make_tools()
    agent = make_agent({"action": "search_web"}, tools=tools)
    await say(agent, "前に進んでって英語でなんて言うか調べて")

    assert all(not tool.calls for tool in tools.values())


async def test_clear_motion_skips_the_llm():
    tools = make_tools()
    agent = make_agent(tools=tools)
    reply = await say(agent, "少し前に進んで")

    assert tools["drive_forward"].calls == [{"speed": 50, "duration_ms": 500}]
    assert reply.content == "前に進みました。"
    agent._llm.ainvoke.assert_not_awaited()


async def test_unclear_motion_still_goes_through_the_llm_and_code_validation():
    tools = make_tools()
    agent = make_agent({"action": "forward"}, tools=tools)
    reply = await say(agent, "カレーを食べたよ")

    assert all(not tool.calls for tool in tools.values())
    assert "動かしていません" in reply.content


async def test_prompt_offers_search_actions():
    agent = make_agent({"action": "reply", "text": "元気です"})
    await say(agent, "元気？")

    prompt = agent._llm.ainvoke.await_args.args[0]
    assert "search_local" in prompt[0].content and "search_web" in prompt[0].content


@pytest.mark.parametrize(
    "action, text, expected",
    [
        ("reply", "今日の東京の天気は？", "search_web"),
        ("reply", "ネットで llama.cpp について調べて", "search_web"),
        ("reply", "マニュアルで交差検証の使い方を調べて", "search_local"),
        ("reply", "こんにちは", "reply"),
        ("reply", "日本の首都はどこ？", "knowledge"),
        ("search_web", "将棋の駒は全部で何枚？", "knowledge"),
        ("search_web", "水の化学式は？", "knowledge"),
        ("search_web", "太陽系で一番大きい惑星は？", "knowledge"),
        ("reply", "こんにちは！元気？", "reply"),
        ("forward", "最新のニュースを見ながら進んで", "forward"),  # 動きの判断は変えない
        ("search_local", "今日の天気は？", "search_web"),  # 時事は Web
        ("search_local", "マニュアルの最新の手順は？", "search_local"),  # 資料を指せば資料
        ("stop", "緊急停止の解除はどうするの？", "search_local"),  # 質問は止まる指示ではない
        ("stop", "危ないからやめて", "stop"),
        # 資料を指す語があれば、会話・一般知識として作り話をしない（2026-12-13 の実機）
        ("reply", "コントロールセンターを開くコマンド教習で", "search_local"),
        ("knowledge", "上を押すと何秒進む", "search_local"),
        ("knowledge", "Control Centerの画面には何がある？", "search_local"),
    ],
)
def test_correct_route_only_fixes_replies(action, text, expected):
    assert correct_route(action, text) == expected


def test_spoken_removes_citation_markers():
    assert spoken("0.4秒です[1]。速さは30です［2］") == "0.4秒です。速さは30です"


def test_graph_returns_neuracpu_agent(monkeypatch):
    created = {}
    monkeypatch.setattr(
        LLMFactory, "create_local", staticmethod(lambda **kw: created.setdefault("kw", kw))
    )
    agent = create_agent_graph(
        preset=ModelPreset.NEURACPU, status_client=make_status_client(), memory=None
    )
    assert isinstance(agent, NeuraCPUAgent)
    assert created["kw"]["model"] == "neuracpu-qwen2.5-3b"


async def test_memory_question_is_answered_from_memory_not_documents():
    memory = MemoryStore(":memory:")
    memory.remember_fact("前回の話題", "キッチンの掃除")
    agent = make_agent(
        {"action": "search_local"}, answer="キッチンの掃除の話でした。", memory=memory
    )
    reply = await say(agent, "前回は何の話をしたっけ？")

    assert agent._search.calls == []
    assert "出典: 会話の記憶" in reply.content
    assert "キッチン" in agent._answer_llm.ainvoke.await_args.args[0][-1].content


@pytest.mark.parametrize(
    "text, expected",
    [
        ("少し前に進んで", Motion(drive="forward")),
        ("まっすぐ行って", Motion(drive="forward")),
        ("少し戻って", Motion(drive="backward")),
        ("後退して", Motion(drive="backward")),
        ("右に曲がって", Motion(steer="right")),
        ("左を向いて", Motion(steer="left")),
        ("ハンドルを左に", Motion(steer="left")),
        ("タイヤをまっすぐにして", Motion(steer="center")),
        ("舵を真ん中に戻して", Motion(steer="center")),
        ("右にカーブしながら前進して", Motion(drive="forward", steer="right")),
        ("左に曲がりながら後ろに下がって", Motion(drive="backward", steer="left")),
        ("前へお願い", Motion(drive="forward")),
        # 迷う発言や、動く指示でない発言は LLM に任せる
        ("前に進みながら曲がって", None),
        ("うしろに行って", Motion(drive="backward")),  # 後ろの語が向きを決める
        ("前に行ったり後ろに下がったりして", None),
        ("右の部屋は寒いね", None),
        ("左利きなんだ", None),
        ("前に食べたカレーがおいしかった", None),
        ("右と左どっちが好き？", None),
        ("「前に進んで」って英語で何て言うの？", None),
        ("昨日バックで駐車するのに苦労したよ", None),
        ("危ないからやめて", None),
        ("もう動かないで", None),
        ("緊急停止の解除はどうするの？", None),
        ("Control Center の開き方を教えて", None),
    ],
)
def test_fast_motion(text, expected):
    assert fast_motion(text) == expected


def test_ungrounded_numbers_are_detected():
    evidence = "▲▼ で 0.4 秒だけ前進・後退（速さ 30）"
    assert ungrounded_numbers("0.4秒で、速さは30です。", evidence) == []
    assert ungrounded_numbers("1.5秒です。", evidence) == ["1.5"]
    # 「3」は「30」の一部では根拠にならない
    assert ungrounded_numbers("3秒前進します。", evidence) == ["3"]
    assert ungrounded_numbers("4秒です。", evidence) == ["4"]  # 「0.4」の一部でもない


def test_addresses_and_versions_in_the_evidence_are_grounded():
    # 2026-12-07 の評価で、資料にある URL を答えたのに「確かな答えは見つかりません」に置き換えていた
    evidence = "ブラウザが自動で開きます（http://127.0.0.1:8765/）。版は 1.2.3 です"
    assert ungrounded_numbers("http://127.0.0.1:8765/ を開きます。", evidence) == []
    assert ungrounded_numbers("1.2.3 です。", evidence) == []
    assert ungrounded_numbers("http://127.0.0.1:8080/ を開きます。", evidence) == ["8080"]


async def test_ungrounded_answer_is_replaced_by_the_source_sentence():
    agent = make_agent({"action": "search_local"}, answer="1.5秒進みます。")
    reply = await say(agent, "▲を押すと何秒進む？")

    assert reply.additional_kwargs["speech"] == "資料には「▲▼ で 0.4 秒だけ前進・後退」とあります。"


async def test_ungrounded_number_without_a_quotable_sentence_is_not_spoken():
    source = Source("manual.html", "Control Center はブラウザで開きます", "manual.html", "行 7-16")
    search = FakeSearch({"local": SearchResult(True, "local", "local", [source])})
    agent = make_agent({"action": "search_local"}, answer="8080 番を開きます。", search=search)
    reply = await say(agent, "会話の画面はどのアドレス？")

    assert "8080" not in reply.additional_kwargs["speech"]
    assert reply.additional_kwargs["speech"] == NO_SURE_ANSWER


def test_best_sentence_prefers_overlap():
    evidence = "[1] manual.html\n安全のきまり。\n▲▼ で 0.4 秒だけ前進・後退。"
    assert best_sentence("▲を押すと何秒前進する？", evidence) == "▲▼ で 0.4 秒だけ前進・後退。"


async def test_turn_without_side_asks_which_way_without_the_llm():
    agent = make_agent()
    reply = await say(agent, "前に進みながら曲がって")
    assert "どちら" in reply.content
    agent._llm.ainvoke.assert_not_awaited()


async def test_empty_reply_falls_back_to_a_plain_answer():
    agent = make_agent({"action": "reply"}, answer="ミケは飼い猫です。")
    reply = await say(agent, "ミケって誰？")
    assert reply.content == "ミケは飼い猫です。"


async def test_reply_with_internal_action_names_is_not_spoken():
    """判断の LLM が返事に行動の名前を書いたら、読み上げずに普通の文で答え直す"""
    leaked = {
        "action": "reply",
        "text": (
            "チームとは何か具体的な情報が必要です。"
            "search_local または search_web を使用してください。"
        ),
    }
    agent = make_agent(leaked, answer="どのチームのことですか？")
    reply = await say(agent, "チーム")
    assert reply.content == "どのチームのことですか？"
    assert agent.last_action == "chat"


def test_internal_names_are_found_but_ordinary_words_are_not():
    assert leaks_internal_names("stop_moving を使います")
    assert not leaks_internal_names("NEURACPU_URL を設定します。src.gui.web を開きます")
    assert not leaks_internal_names("前に進みました。")


async def test_how_to_question_is_not_answered_with_the_battery_state():
    agent = make_agent({"action": "search_local"}, answer="資料には見つかりませんでした")
    reply = await say(agent, "バッテリーの交換手順は？")
    assert agent._search.calls[0][0] == "local"
    assert "V" not in reply.additional_kwargs.get("speech", reply.content)


async def test_web_answers_are_not_replaced_by_quotes():
    agent = make_agent({"action": "search_web"}, answer="333メートルです。")
    reply = await say(agent, "東京タワーの高さをネットで調べて")
    assert reply.additional_kwargs["speech"] == "333メートルです。"


async def test_clear_document_question_skips_the_routing_llm():
    agent = make_agent(direct=True)
    reply = await say(agent, "▲を押すと何秒進む？")
    assert agent.last_action == "direct:search_local"
    assert "0.4秒です" in reply.content
    agent._llm.ainvoke.assert_not_awaited()


class StartingSearch(FakeSearch):
    """最初の starting 回は「準備中」、その後は答えを返す検索"""

    def __init__(self, starting, results=None):
        super().__init__(results or {"local": MANUAL, "web": WIKI})
        self.starting = starting

    async def search(self, kind, query, max_chars=700):
        if self.starting > 0:
            self.calls.append((kind, query))
            self.starting -= 1
            return SearchResult(False, kind, error="準備中", error_kind=search_errors.STARTING)
        return await super().search(kind, query, max_chars)


def deferred_agent(search, *replies, **kwargs):
    # 準備中の直接の検索は判断の LLM に任せるので、判断は「資料を調べる」にしておく
    agent = make_agent(
        *(replies or ({"action": "search_local"},)), direct=True, search=search, **kwargs
    )
    agent.DEFERRED_RETRY_SEC = 0
    delivered = []
    agent.set_deferred_handler(lambda said, reply: delivered.append((said, reply)))
    return agent, delivered


async def test_question_asked_while_search_is_preparing_is_answered_later():
    # 直接の検索と、判断の後の検索の2回とも準備中。3回目（背景）で答えが出る
    agent, delivered = deferred_agent(StartingSearch(3))
    reply = await say(agent, "▲を押すと何秒進む？")
    assert reply.additional_kwargs["speech"] == WILL_ANSWER
    assert agent.last_action == "deferred:local"

    await agent._deferred_task  # 準備ができるまで確かめ直してから答える
    [(said, later)] = delivered
    assert said == "▲を押すと何秒進む？"
    assert later.speech == "「▲を押すと何秒進む」の件ですが、0.4秒です。"
    assert "出典: manual.html" in later.text
    # 背景の処理は、その間の会話のターンの記録を変えない
    assert agent.last_action == "deferred:local"


async def test_known_preparation_does_not_wait_for_the_search():
    """準備中と分かっていれば、1回20秒の待ちをせずに「あとで答える」と言う"""

    class Preparing(FakeSearch):
        def preparing(self):
            return True

    agent, delivered = deferred_agent(Preparing({"local": MANUAL}))
    reply = await say(agent, "▲を押すと何秒進む？")
    assert reply.additional_kwargs["speech"] == WILL_ANSWER
    assert agent._search.calls == []  # 直接の検索も、判断の後の検索も待たない
    await agent._deferred_task  # 背景の処理は検索を呼んで（待って）確かめる
    assert len(delivered) == 1 and agent._search.calls == [("local", "▲を押すと何秒進む？")]


async def test_questions_are_answered_later_in_the_order_they_were_asked():
    route = {"action": "search_local"}
    agent, delivered = deferred_agent(StartingSearch(6), route, route, route)
    await say(agent, "▲を押すと何秒進む？")
    await say(agent, "声で話すには何を押す？")
    await say(agent, "▲を押すと何秒進む？")  # 同じ質問は1回だけ答える
    await agent._deferred_task
    assert [said for said, _ in delivered] == [
        "▲を押すと何秒進む？",
        "声で話すには何を押す？",
    ]


async def test_general_question_is_answered_by_knowledge_while_preparing():
    """準備中でも、判断の LLM が一般知識とした質問は待たせずに答える"""
    agent, delivered = deferred_agent(
        StartingSearch(5), {"action": "knowledge"}, answer="東京です。"
    )
    reply = await say(agent, "日本の首都はどこ？")
    assert agent.last_action in ("knowledge", "chat")
    assert reply.content == "東京です。"
    assert agent._deferred == [] and delivered == []


async def test_without_a_receiver_the_agent_asks_to_try_again():
    """評価のように受け取る先がない時は、今までどおり「もう一度聞いてください」"""
    agent = make_agent({"action": "search_local"}, direct=True, search=StartingSearch(2))
    reply = await say(agent, "▲を押すと何秒進む？")
    assert reply.additional_kwargs["speech"] == SEARCH_FAILED_SPEECH[search_errors.STARTING]
    assert agent._deferred == []


def test_preface_names_the_question():
    reply = with_preface("天気は？", Reply("晴れです[1]。（出典: x）"))
    assert reply.speech == "「天気は」の件ですが、晴れです。（出典: x）"
    assert reply.text.startswith("「天気は」の件ですが、晴れです[1]。")


async def test_each_turn_records_its_own_route():
    """応答時間の記録が前のターンの道を引き継がない"""
    agent = make_agent(direct=True)
    await say(agent, "▲を押すと何秒進む？")
    assert agent.last_action == "direct:search_local"
    await say(agent, "電池どう？")
    assert agent.last_action == "state"


async def test_overlapping_turns_each_record_their_own_route():
    """答えを待つ間に次の質問をしても、各ターンの道が入れ替わらない（2026-12-13 の実機）"""

    class SlowSearch(FakeSearch):
        def __init__(self):
            super().__init__({"local": MANUAL})
            self.release = asyncio.Event()

        async def search(self, kind, query, max_chars=700):
            await self.release.wait()
            return await super().search(kind, query, max_chars)

    search = SlowSearch()
    agent = make_agent(direct=True, search=search)

    async def turn(text):
        box = track_route()
        await say(agent, text)
        return box.value

    slow = asyncio.create_task(turn("▲を押すと何秒進む？"))
    await asyncio.sleep(0)  # 検索で待つところまで進める
    assert await turn("電池どう？") == "state"
    assert not slow.done()  # 前のターンはまだ検索を待っている
    search.release.set()
    assert await slow == "direct:search_local"


async def test_news_question_goes_straight_to_the_web():
    agent = make_agent(direct=True, answer="晴れです。")
    await say(agent, "今日の東京の天気は？")
    assert agent._search.calls == [("web", "今日の東京の天気は？")]
    agent._llm.ainvoke.assert_not_awaited()


async def test_question_without_a_document_match_goes_to_the_routing_llm():
    search = FakeSearch({"local": SearchResult(True, "local")})
    agent = make_agent(
        {"action": "reply", "text": "東京です。"}, search=search, direct=True, answer="東京です。"
    )
    reply = await say(agent, "日本の首都はどこ？")
    assert reply.content == "東京です。"
    assert agent._llm.ainvoke.await_count == 1
    assert agent.last_action == "knowledge"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Control Center を開くコマンドは？", True),
        ("今日の天気は？", True),
        ("右に曲がってくれる？", False),
        ("前回は何の話をしたっけ？", False),
        ("私の名前は覚えてる？", False),
        ("「前に進んで」って英語で何て言うの？", False),
        ("右と左どっちが好き？", False),
        ("少し前に進んで", False),
    ],
)
def test_is_direct_question(text, expected):
    assert is_direct_question(text) is expected


async def test_general_fact_question_is_answered_by_the_knowledge_model():
    agent = make_agent({"action": "search_web"}, answer="東京タワーは333メートルです。")
    reply = await say(agent, "東京タワーの高さは？")

    assert agent.last_action == "knowledge"
    assert agent._search.calls == []
    assert reply.content == "東京タワーは333メートルです。"


async def test_document_question_with_no_match_does_not_make_things_up():
    search = FakeSearch({"local": SearchResult(True, "local"), "web": SearchResult(True, "web")})
    agent = make_agent({"action": "search_local"}, search=search, answer="1.5kgです。")
    reply = await say(agent, "この車の値段はいくら？")

    assert reply.content == NOT_IN_DOCS
    agent._answer_llm.ainvoke.assert_not_awaited()


async def test_screen_question_is_not_a_camera_question():
    agent = make_agent(direct=True, answer="概要があります。")
    vision = AsyncMock()
    agent._vision = vision
    await say(agent, "会話の画面の一番上のボタンは何？")
    vision.describe.assert_not_awaited()
    assert agent.last_action == "direct:search_local"


async def test_memory_miss_falls_back_to_general_knowledge():
    memory = MemoryStore(":memory:")
    memory.remember_fact("ユーザーの名前", "たろう")
    agent = make_agent({"action": "reply"}, memory=memory)
    agent._answer_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content="資料には見つかりませんでした"),
            AIMessage(content="月です。"),
        ]
    )
    agent._knowledge_llm = agent._answer_llm
    reply = await say(agent, "地球の衛星の名前は？")
    assert reply.content == "月です。"


async def test_follow_up_question_keeps_the_previous_topic():
    agent = make_agent({"action": "search_local"}, direct=True, answer="画面の右上にあります。")
    history = []
    for text in ("緊急停止ボタンはどこにありますか？", "どこにあるんですか？"):
        result = await agent.ainvoke({"messages": history + [HumanMessage(content=text)]})
        history = result["messages"]
    assert agent.last_action == "follow_up:local"
    kind, query = agent._search.calls[-1]
    assert kind == "local" and "緊急停止ボタン" in query and "どこにあるんですか" in query
    assert agent._llm.ainvoke.await_count == 1  # 続きの質問は判断の LLM を待たない


async def test_where_question_without_a_topic_is_not_a_camera_request():
    agent = make_agent({"action": "look"}, answer="何のことでしょうか。")
    vision = AsyncMock()
    agent._vision = vision
    await say(agent, "どこにあるんですか？")
    vision.describe.assert_not_awaited()
    assert agent.last_action == "knowledge"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("どこにあるんですか？", True),
        ("それはどこ？", True),
        ("もっと詳しく教えて", True),
        ("なんで？", True),
        ("押すとどうなるの？", True),
        ("富士山の高さは？", False),
        ("少し前に進んで", False),
        ("止まって", False),
        ("前回は何の話をしたっけ？", False),
        ("ありがとう", False),
    ],
)
def test_is_follow_up(text, expected):
    assert is_follow_up(text) is expected


@pytest.mark.parametrize(
    "text, section",
    [
        ("あなたの名前を教えて", "名前と正体"),
        ("あなたは誰？", "名前と正体"),
        ("あなたは何ができるの？", "会話でできること"),
    ],
)
def test_profile_section_picks_the_matching_part(text, section):
    found = profile_section(text)
    assert found is not None and found.locator == section


async def test_self_question_is_answered_from_the_profile():
    agent = make_agent(direct=True, answer="わたしは PiCar-X です。")
    reply = await say(agent, "あなたの名前を教えて。")
    assert agent.last_action == "direct:self"
    evidence = agent._answer_llm.ainvoke.await_args.args[0][-1].content
    assert "PiCar-X" in evidence
    agent._llm.ainvoke.assert_not_awaited()
    assert reply.additional_kwargs["speech"] == "わたしは PiCar-X です。"


@pytest.mark.parametrize(
    "answer, broken",
    [
        ("出典：[1]", True),
        ("[1]", True),
        ("。", True),
        ("50", False),
        ("R", False),
        ("右上です。", False),
    ],
)
def test_is_broken_answer(answer, broken):
    assert is_broken_answer(answer) is broken


async def test_llm_forward_on_a_backward_request_drives_backward():
    tools = make_tools()
    agent = make_agent({"action": "forward"}, tools=tools)
    agent._direct_search_enabled = False
    # 「後ろへ行ってくれる？」は質問の形なので規則では動かさず、LLM の判断を検証する
    await say(agent, "後ろへ行ってくれる？")
    assert tools["drive_forward"].calls == []
    assert len(tools["drive_backward"].calls) == 1


@pytest.mark.parametrize(
    "text, expected",
    [
        ("あなたの名前はタイカーペンです", ("PiCar-Xの名前", "タイカーペン")),
        ("あなたの名前を変更してハイカー君にします", ("PiCar-Xの名前", "ハイカー君")),
        ("名前をタロウにして", ("PiCar-Xの名前", "タロウ")),
        ("これからポチって呼ぶね", ("PiCar-Xの名前", "ポチ")),
        ("私の名前はたろうです。覚えておいて", ("ユーザーの名前", "たろう")),
        ("あなたの名前は何ですか？", None),
        ("あなたの名前はPiCar-Xですか", None),
        ("あなたの名前は？", None),
        ("飼い猫の名前はミケだよ", None),
    ],
)
def test_naming(text, expected):
    assert naming(text) == expected


async def test_name_given_in_chat_is_remembered_and_beats_the_profile():
    memory = MemoryStore(":memory:")
    agent = make_agent(memory=memory, direct=True)
    reply = await say(agent, "あなたの名前はタイカーペンです")

    assert memory.facts()["PiCar-Xの名前"] == "タイカーペン"
    assert "タイカーペン" in reply.content
    reply = await say(agent, "あなたの名前を教えてください")
    assert reply.content == "わたしの名前はタイカーペンです。"
    agent._llm.ainvoke.assert_not_awaited()  # 判断の LLM を待たない


async def test_robot_name_saved_by_gemini_is_used():
    memory = MemoryStore(":memory:")
    memory.remember_fact("私の名前", "ハイカー君")
    agent = make_agent(memory=memory, direct=True)

    reply = await say(agent, "あなたの名前は何ですか？")
    assert reply.content == "わたしの名前はハイカー君です。"


async def test_self_introduction_mentions_the_given_name():
    memory = MemoryStore(":memory:")
    memory.remember_fact("PiCar-Xの名前", "ポチ")
    answer = "ポチです。PiCar-X というロボットカーです。"
    agent = make_agent(memory=memory, direct=True, answer=answer)
    await say(agent, "あなたは誰？")

    evidence = agent._answer_llm.ainvoke.await_args.args[0][-1].content
    assert "ポチ" in evidence and "PiCar-X" in evidence


async def test_greeting_is_answered_without_the_llm_and_uses_the_user_name():
    memory = MemoryStore(":memory:")
    memory.remember_fact("ユーザーの名前", "たろう")
    agent = make_agent(memory=memory)

    assert (await say(agent, "こんにちは")).content == "こんにちは、たろうさん！何をしましょうか？"
    agent._llm.ainvoke.assert_not_awaited()
    assert greeting_reply("こんにちは！元気？") is None  # あいさつだけでない発言は LLM が答える


def test_warm_up_uses_the_same_prompts_as_the_agent(monkeypatch):
    calls = []

    class FakeLLM:
        def __init__(self, **kw):
            self.kw = kw

        def invoke(self, messages):
            calls.append((self.kw, messages))

    monkeypatch.setattr(LLMFactory, "create_local", staticmethod(lambda **kw: FakeLLM(**kw)))
    warm_up_models()

    router, answer, knowledge = calls
    assert router[1][0].content == NEURACPU_PROMPT and "format" in router[0]
    assert answer[1][0].content == ANSWER_PROMPT
    assert knowledge[1][0].content == CHAT_PROMPT


async def test_question_for_the_other_window_is_guided_without_search_or_llm():
    agent = make_agent(direct=True)
    reply = await say(agent, "ゲート試験の合格の条件は？")
    assert reply.content == GUIDE
    assert agent.last_action == "guide"
    assert agent._search.calls == []
    agent._llm.ainvoke.assert_not_awaited()


async def test_project_question_without_a_source_is_not_answered_from_the_web():
    """この車の話らしい質問に、Web の別の話で答えていた（2026-12-16 の評価）"""
    search = FakeSearch({"local": SearchResult(True, "local"), "web": WIKI})
    agent = make_agent({"action": "search_local"}, search=search)
    reply = await say(agent, "学習の部屋はある？")
    assert reply.content == GUIDE
    assert [kind for kind, _ in search.calls] == ["local"]


async def test_names_that_are_not_in_the_source_are_not_spoken():
    """「緊急停止を解除するには、stop オペレーションを実行します」と答えていた"""
    text = "画面の「緊急停止を解除」を押すと、また走れます。"
    source = Source("profile.md", text, "profile.md", "")
    search = FakeSearch({"local": SearchResult(True, "local", "local", [source])})
    wrong = "stop オペレーションを実行します。"
    agent = make_agent({"action": "search_local"}, answer=wrong, search=search)
    reply = await say(agent, "緊急停止を解除するには？")
    assert "オペレーション" not in reply.content
    assert "画面の「緊急停止を解除」を押すと" in reply.content


async def test_work_that_was_not_done_is_not_claimed():
    agent = make_agent({"action": "reply", "text": "写真を撮影して、保存しました。"})
    reply = await say(agent, "きれいな景色だね")
    assert reply.content == NOT_DONE


async def test_free_answer_to_a_question_of_the_other_window_is_replaced_by_the_guide():
    agent = make_agent({"action": "reply", "text": "64GB です。"})
    reply = await say(agent, "試験のコツは？")
    assert reply.content == GUIDE


async def test_what_we_talked_about_is_not_made_up():
    """「次は北海道の雪国へ向かいますね」と、教わっていない旅行の話をしていた"""
    agent = make_agent({"action": "reply", "text": "北海道です。"}, answer="記憶にはありません。")
    reply = await say(agent, "この前話した旅行の行き先、覚えてる？")
    assert "北海道" not in reply.content


def test_recalled_answers_use_words_from_the_memory():
    question = "この前話した旅行の行き先、覚えてる？"
    assert recalled("旅行は沖縄でしたね。", question, "利用者: 沖縄へ行くんだ")
    assert not recalled("旅行は北海道でしたね。", question, "利用者: 沖縄へ行くんだ")
    assert recalled("まだ覚えていません。", question, "")


async def test_looking_at_records_is_not_looking_with_the_camera():
    agent = make_agent({"action": "look"})
    reply = await say(agent, "走行データの版を見比べたい")
    assert reply.content == GUIDE


@pytest.mark.parametrize("route", ["reply", "knowledge", "search_web", "search_local"])
async def test_the_car_itself_is_answered_only_from_the_documents(route):
    """「PiCar-X の重さは約3キログラムです」と、資料にない値を答えていた"""
    # 文字の並びだけでは統合チャットの担当かもしれない質問（重さ）は、案内する
    for text, expected in (
        ("この車の値段はいくら？", NOT_IN_DOCS),
        ("きみの重さはどのくらい？", GUIDE),
    ):
        nothing = {"local": SearchResult(True, "local"), "web": SearchResult(True, "web")}
        action = {"action": route, "text": "約3キログラムです。"}
        agent = make_agent(action, search=FakeSearch(nothing))
        assert (await say(agent, text)).content == expected
        agent._knowledge_llm.ainvoke.assert_not_awaited()


async def test_a_sure_judge_keeps_other_questions_out_of_the_state_answer(monkeypatch):
    """段2: 判定器が自信を持って別の種類と決めた発言には、今の状態の値で答えない"""
    import src.agents.intent_judge as intent_judge

    monkeypatch.setattr(intent_judge.shared_intent, "sure", lambda intent: "general")
    agent = make_agent({"action": "reply", "text": "少なくなると止まります。"})
    await say(agent, "電池どう？")
    assert agent.last_action != "state"


async def test_the_judge_of_one_turn_does_not_decide_an_overlapping_turn(monkeypatch):
    """答えを待つ間の次の質問に、前のターンの判定器の種類を使わない"""
    import src.agents.intent_judge as intent_judge

    def judged(text, client):
        label = "general" if "仕組み" in text else "state"
        return intent_judge.Intent(label, 1.0, "chat", True)

    monkeypatch.setattr(intent_judge, "observe", judged)
    monkeypatch.setattr(
        intent_judge.shared_intent, "sure", lambda i: i.label if i.label == "general" else None
    )

    class SlowSearch(FakeSearch):
        def __init__(self):
            super().__init__({"local": MANUAL})
            self.release = asyncio.Event()

        async def search(self, kind, query, max_chars=700):
            await self.release.wait()
            return await super().search(kind, query, max_chars)

    search = SlowSearch()
    agent = make_agent(direct=True, search=search)

    async def turn(text):
        box = track_route()
        await say(agent, text)
        return box.value

    slow = asyncio.create_task(turn("▲を押す仕組みは何秒進む？"))
    await asyncio.sleep(0)  # 検索で待つところまで進める
    assert await turn("電池どう？") == "state"
    search.release.set()
    await slow
