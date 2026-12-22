"""学習状況の質問に、記録の値だけで答える（LLM を呼ばず、Gemini へ送らない）"""

import copy
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents import chosen_examples
from src.agents.graph import create_agent_graph, router_prompt
from src.agents.learning_talk import (
    IMPROVED,
    MODEL,
    NO_RECORD,
    NOT_TESTED,
    STRONG,
    SUMMARY,
    UNREADABLE,
    WEAK,
    LearningTalk,
    learning_topic,
)
from src.agents.local_agent import LocalAgent
from src.agents.place_talk import LOCAL_ONLY
from src.chat_eval.agents import CASES as AGENT_CASES
from src.chat_eval.agents import COMPOUND_CASES, HELDOUT_CASES
from src.chat_eval.data import ROUTE_CASES
from src.chat_eval.surfaces import CASES as SURFACE_CASES
from src.config import ModelPreset
from src.facts.learning import learning_facts
from src.memory.store import MemoryStore
from tests.test_local_agent import make_llm, make_status_client, make_tools
from tests.test_research_agent import make_agent

ASKED = {
    MODEL: [
        "今どのモデルで走ってるの？",
        "今使ってる走行モデルは何？",
        "走る時のモデルの版は？",
        "モデルはどれを使ってるの？",
        "使用中のモデルを教えて",
        "いま積んでるモデルはどれ？",
        "走行モデルのバージョンは？",
        "君は今どのバージョンのモデルで動いてるの",
    ],
    WEAK: [
        "苦手な動きはある？",
        "右と左、どっちによけるのが苦手？",
        "走るのが苦手な場面は？",
        "何が苦手？",
        "どっちに曲がるのが下手？",
        "避けるのが苦手なのはどっち",
        "うまくできない動きを教えて",
        "あなたの苦手なことは？",
        "苦手なことある？",
    ],
    STRONG: ["得意な動きは？", "何が得意なの？"],
    IMPROVED: [
        "最近走行は上達した？",
        "前より上手に走れるようになった？",
        "運転うまくなった？",
        "上達してる？",
        "この前より走るの上手になったかな",
    ],
    SUMMARY: [
        "学習状況を教えて",
        "学習はどんな感じ？",
        "学習の調子はどう？",
        "今どれくらい走れるようになったの？",
    ],
}
OTHER = [
    "AI のモデルはどこで選ぶの？",
    "会話に使っているモデルは何？",
    "今どのモデルで話してるの？",
    "Gemini のどのモデルを使ってるの？",
    "最新のスマホのモデルを教えて",
    "トヨタで一番売れているモデルは？",
    "モデルを使って絵を描く方法は？",
    "モデルって何？",
    "私の苦手な食べ物は？",
    "苦手な食べ物はある？",
    "苦手な人との付き合い方を教えて",
    "苦手なことを克服するには？",
    "英語が苦手なんだけどどうすればいい？",
    "母は運転が苦手なんだけど、どう教えたらいい？",
    "子どもが算数を苦手なのはなぜ？",
    "私の苦手な動きを覚えておいて",
    "右によけるのが苦手なんだね",
    "私のピアノは上達したかな？",
    "ピアノが前より上手になった？",
    "料理うまくなった？",
    "上手に写真を撮る方法は？",
    "うまく走れる靴を教えて",
    "学習って何？",
    "機械学習を教えて",
    "左に避けて進んで",
    "調子はどう？",
    "前に進める？",
]


@pytest.mark.parametrize("topic, text", [(t, text) for t in ASKED for text in ASKED[t]])
def test_questions_about_its_own_learning(topic, text):
    assert learning_topic(text) == topic


@pytest.mark.parametrize("text", OTHER)
def test_other_talk_is_not_taken(text):
    assert learning_topic(text) is None


def test_other_evaluations_are_not_taken():
    texts = [text for text, _ in ROUTE_CASES]
    texts += [c.text for c in [*AGENT_CASES, *HELDOUT_CASES, *COMPOUND_CASES]]
    texts += [c.text for c in SURFACE_CASES if c.surface == "robot" and c.topic != "learning"]
    assert [text for text in texts if learning_topic(text)] == []


# ---------------------------------------------------------------------------- 答え


def kind(passed, cases):
    return {"passed": passed, "cases": cases, "rate": round(passed / cases, 4)}


def make_catalog(**gate):
    return {
        "summary": {"deployed": {"version": "v007", "at": "2026-11-24T21:20:07+0900"}},
        "models": [
            {
                "version": "v007",
                "path": "C:/Users/someone/models/v007",
                "stage_note": "人が書いた理由",
                "gate": {
                    "current": True,
                    "by_kind": {
                        "left": kind(38, 39),
                        "right": kind(28, 67),
                        "straight": kind(38, 38),
                    },
                    "min_rate": {"left": 0.7, "right": 0.7, "straight": 0.9},
                    "baseline_version": None,
                    "baseline_by_kind": {},
                    **gate,
                },
                "field": {"runs": 13, "autonomous_min": 4.07, "human": 30},
            }
        ],
    }


def ask(text, catalog):
    return LearningTalk(read=lambda: catalog).handle(text)


def test_answers_use_the_recorded_values():
    catalog = make_catalog()
    assert "v007" in ask("今どのモデルで走ってるの？", catalog)
    assert "11月24日" in ask("今どのモデルで走ってるの？", catalog)
    weak = ask("苦手な動きはある？", catalog)
    assert weak.startswith("右へよけるのが苦手") and "42%" in weak and "97%" in weak
    assert "まっすぐ進む" in ask("得意な動きは？", catalog)
    summary = ask("学習状況を教えて", catalog)
    assert all(part in summary for part in ("v007", "右へよける", "13回", "約4分", "30回"))


def test_progress_is_not_claimed_without_a_comparison():
    reply = ask("最近走行は上達した？", make_catalog())
    assert "まだ分かりません" in reply and "上達しました" not in reply


@pytest.mark.parametrize(
    "right, left, verdict",
    [
        (0.2, 0.97, "上達しました。"),
        (0.42, 0.97, "ほとんど変わっていません"),
        (0.8, 0.97, "下手になりました"),
        (0.8, 0.5, "上達した動きと、下手になった動き"),
    ],
)
def test_progress_compares_with_the_previous_model(right, left, verdict):
    before = {"left": {"rate": left}, "right": {"rate": right}, "straight": {"rate": 1.0}}
    catalog = make_catalog(baseline_version="v006", baseline_by_kind=before)
    reply = ask("上達した？", catalog)
    assert verdict in reply and "v006" in reply and f"右は{right:.0%}から42%" in reply


def test_result_of_a_changed_model_is_not_used():
    assert ask("苦手な動きはある？", make_catalog(current=False)) == NOT_TESTED


def test_nothing_weak():
    by_kind = {"left": kind(9, 10), "right": kind(8, 10), "straight": kind(10, 10)}
    reply = ask("苦手な動きはある？", make_catalog(by_kind=by_kind))
    assert "基準に届かない動きはありません" in reply and "苦手です" not in reply


def test_missing_records_are_not_guessed():
    empty = {"summary": {"deployed": {"version": None, "at": None}}, "models": []}
    assert ask("今どのモデルで走ってるの？", empty) == NO_RECORD
    gone = {**make_catalog(), "models": []}  # 配った後に PC から消したモデル
    assert "v007" in ask("今どのモデルで走ってるの？", gone)
    assert ask("苦手な動きはある？", gone) == NOT_TESTED

    def broken():
        raise OSError("C:/Users/someone/models")

    assert LearningTalk(read=broken).handle("苦手な動きはある？") == UNREADABLE


def test_facts_hold_no_paths_or_written_notes():
    text = str(learning_facts(make_catalog()))
    assert "someone" not in text and "人が書いた" not in text


# ---------------------------------------------------------------------------- Agent


@pytest.fixture
def learning():
    catalog = make_catalog()
    return LearningTalk(read=lambda: copy.deepcopy(catalog))


async def say(agent, text):
    return (await agent.ainvoke({"messages": [HumanMessage(content=text)]}))["messages"][-1]


async def test_local_agent_answers_without_the_llm(learning):
    agent = LocalAgent(
        llm=make_llm(),
        status_client=make_status_client(),
        memory=MemoryStore(":memory:"),
        tools=make_tools(),
        learning=learning,
    )
    reply = await say(agent, "今どのモデルで走ってるの？")
    assert "v007" in reply.content and reply.additional_kwargs[LOCAL_ONLY]
    agent._llm.ainvoke.assert_not_awaited()


async def test_research_agent_answers_without_the_llm_or_search(learning):
    agent = make_agent()
    agent._learning = learning
    reply = await say(agent, "右と左、どっちによけるのが苦手？")
    assert "右へよけるのが苦手" in reply.content and agent.last_action == "learning"
    agent._llm.ainvoke.assert_not_awaited()
    assert agent._search.calls == []


async def test_learning_status_is_never_sent_to_gemini(learning, monkeypatch):
    monkeypatch.setenv(chosen_examples.ENV, "0")  # 指示の文を、試験の順番で変えない
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="どうも"))
    with patch("src.llm_factory.LLMFactory.create", return_value=llm):
        app = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH,
            status_client=make_status_client(),
            memory=MemoryStore(":memory:"),
            learning=learning,
        )
    asked = await app.ainvoke({"messages": [HumanMessage(content="学習状況を教えて")]})
    assert "v007" in asked["messages"][-1].content
    llm.ainvoke.assert_not_awaited()

    history = asked["messages"] + [HumanMessage(content="こんにちは")]
    await app.ainvoke({"messages": history})
    instructions, *talk = llm.ainvoke.await_args.args[0]
    # 固定の指示は、今の学習状況を知らない文と同じ。残りの会話には、学習状況の話が一切ない
    assert (
        instructions.content == router_prompt("こんにちは") and "v007" not in instructions.content
    )
    sent = " ".join(str(m.content) for m in talk)
    assert "こんにちは" in sent and "v007" not in sent and "学習状況" not in sent
