import asyncio
import re
import sqlite3
from typing import List, Literal, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.agents.body_context import STATUS_TIMEOUT_SEC, BodyReader
from src.agents.chosen_examples import examples_block
from src.agents.claims import false_claim
from src.agents.intent_judge import decide_turn_on_pc
from src.agents.learning_talk import LearningTalk
from src.agents.local_agent import Reply, message_text, reply_message, reply_without_llm
from src.agents.motion_request import asked_to_move
from src.agents.place_talk import LOCAL_ONLY, PlaceTalk, shared_place_talk
from src.agents.profile import SCREEN_SECTION, gemini_facts, profile_sections
from src.agents.self_question import NOT_IN_DOCS, read_ahead, unfounded_about_me
from src.agents.state import AgentState
from src.agents.window_guide import GUIDE, maybe_other_window, prepare_on_pc
from src.config import ModelPreset, settings
from src.llm_factory import LLMFactory
from src.memory.store import get_memory_store
from src.metrics.turn_timing import report_intent, report_route
from src.picarx_client.client import PicarxClient
from src.token_optimizer import TokenOptimizer
from src.tools import ALL_TOOLS

optimizer = TokenOptimizer()
ABOUT_ME = "自己紹介"
CONTEXT_HEADER = "参考情報。発言への回答に必要な時だけ使う。そのまま読み上げない。"
ROUTER_PROMPT = (
    "あなたはPiCar-Xのメインコントローラです。ユーザーの指示を達成するために適切なツールを呼び出すか、"
    "簡潔に回答してください。\n行動や記憶の指示には、説明せず必ずツールを呼び出してください。\n"
    "あなたの返事はそのまま読み上げられます。今見えている物を聞かれたら look を使います。"
    "look は細い物を見落とすので、走行してよいかの根拠にしないでください。\n"
    "あなたの名前は、参考情報に利用者が付けた名前があればその名前、なければ PiCar-X です。"
)


def router_prompt(text: str = "") -> str:
    """Gemini への指示。会話・手動操作の画面の説明を付ける。

    説明がないと「緊急停止のボタンはどこ？」に「ボタンはありません」と答えた（2026-12-16）。
    自己紹介の資料の他の節は、Gemini でも正しい事実だけを渡す（profile.gemini_facts）。
    `text` は今の発言。近い例文を選べた時は、案内や一般の知識の決まりの文の代わりに、その例と
    対応の仕方を入れる（段4、chosen_examples.py）
    """
    screen = profile_sections().get(SCREEN_SECTION)
    if not screen:
        return ROUTER_PROMPT
    documents = f"# {ABOUT_ME}\n{gemini_facts()}\n\n# {SCREEN_SECTION}\n{screen}"
    examples = examples_block(text) if text else None
    if examples is not None:
        return (
            f"{ROUTER_PROMPT}\n\n"
            "下の画面の説明は、利用者が見ている会話・手動操作の画面のものです。"
            "この画面の使い方を聞かれた時だけ使い、短く答えてください。"
            f"「{ABOUT_ME}」は、あなた自身のことを聞かれた時に使います。"
            "開発の予定を聞かれたら、返事は「それは分かりません」だけにします。\n"
            f"{examples}\n"
            f"{documents}"
        )
    return (
        f"{ROUTER_PROMPT}\n\n"
        "下は、利用者が見ている会話・手動操作の画面の説明です。この画面の使い方を聞かれた時だけ使い、"
        "短く答えてください。\n"
        f"「{ABOUT_ME}」は、あなた自身のことを聞かれた時に使います。\n"
        "下の2つの説明にない画面やツールの使い方、走行のモデルとデータの管理や記録、この車の仕様を"
        f"聞かれたり頼まれたりしたら、返事は「{GUIDE}」だけにします。"
        "この車と開発に関係のない一般の知識（乗り物、生き物、道具や機械の仕組み、身の回りの"
        "数字の目安など）は案内せず、自分の知識で短く答えます。"
        "開発の予定を聞かれたら、返事は「それは分かりません」だけにします。\n"
        "「AI のモデルを選ぶ欄」は会話に使う AI のもので、走行のモデルとは別です。\n"
        f"{documents}"
    )


def last_said(messages: List[BaseMessage]) -> str:
    """利用者の最新の発言（ツールの結果を読みに戻った時も、同じ例を選ぶ）"""
    return next((message_text(m) for m in reversed(messages) if isinstance(m, HumanMessage)), "")


def with_context(messages: List[BaseMessage], context: str) -> List[BaseMessage]:
    """毎ターン変わる情報を、最新の発言の直前に別のメッセージとして置く。

    発言に混ぜるより、実際の会話の比較でツール呼び出しが正確だった（qwen3.5:4b で 6/7 から 7/7）。
    Gemini では、途中の SystemMessage もシステム指示にまとめて送られる。
    """
    result = list(messages)
    for index in range(len(result) - 1, -1, -1):
        if isinstance(result[index], HumanMessage):
            result.insert(index, SystemMessage(content=f"{CONTEXT_HEADER}\n{context}"))
            break
    return result


def memory_context(memory, messages: List[BaseMessage]) -> str:
    """直近の発言に関連する記憶を返す。記憶が使えなくても会話は止めない。"""
    query = next(
        (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
        "",
    )
    try:
        return memory.build_context(query)
    except sqlite3.Error:
        return ""


async def prepare_guide(messages: List[BaseMessage]) -> None:
    """担当外の案内に、文の意味の近さを使えるようにする（PC の中の検索サーバー）。

    文字の並びだけでは「GPS の仕組みは？」「象の体重は？」を案内していた（2026-12-18）。
    検索サーバーがまだ準備中なら待たず、文字の並びだけで決める
    """
    latest = messages[-1] if messages else None
    if isinstance(latest, HumanMessage):
        text = message_text(latest)
        await prepare_on_pc(text)
        # 1つの判定器。自信がある時だけ、案内とこの車の質問の判断に使う（段2）
        intent = decide_turn_on_pc(text)
        if intent is not None:
            report_intent(intent.label, intent.margin)


async def answer_on_pc(
    places: PlaceTalk, learning: LearningTalk, messages: List[BaseMessage]
) -> Optional[AIMessage]:
    """場所と自分の学習状況の話（Gemini へ送らない話題）、担当外の案内、日付は LLM を呼ばない。

    ツールの結果を読むために戻ってきた時は見ない。
    """
    latest = messages[-1] if messages else None
    if not isinstance(latest, HumanMessage):
        return None
    text = message_text(latest)
    fixed = await reply_without_llm(places, learning, text)
    if fixed is None:
        return None
    report_route(fixed[0])
    return reply_message(fixed[1])


def checked(response: AIMessage, messages: List[BaseMessage]) -> AIMessage:
    """ツールを一度も使わずに「覚えました」などと言い切った返事を、正しい返事に替える"""
    if response.tool_calls or not messages or not isinstance(messages[-1], HumanMessage):
        return response
    instead = false_claim(message_text(response))
    if instead is None:
        return response
    report_route("false_claim")
    return reply_message(Reply(instead))


# 1回の発言で走れる回数。AI がツールを呼び続けても、合わせて数秒しか走らない
MAX_DRIVES = 3
DRIVE_TOOLS = ("drive_forward", "drive_backward")
TOO_MANY_DRIVES = f"1回の頼みで走れるのは{MAX_DRIVES}回までなので、これ以上は走りません。"
MOTION_TOOLS = (*DRIVE_TOOLS, "steer_wheels")
NOT_ASKED = "今の発言は車を動かす頼みではないので、動かしていません。"


async def guard_motion(request, execute):
    """利用者が頼んでいない動きと、決めた回数を超える走行は、ツールを動かさずに断る"""
    call = request.tool_call
    if call["name"] in MOTION_TOOLS and not asked_to_move(request.state["messages"]):
        return ToolMessage(NOT_ASKED, name=call["name"], tool_call_id=call["id"])
    if call["name"] in DRIVE_TOOLS:
        drives = []
        for message in reversed(request.state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage):
                ids = [c["id"] for c in message.tool_calls if c["name"] in DRIVE_TOOLS]
                drives = ids + drives
        if call["id"] not in drives[:MAX_DRIVES]:
            return ToolMessage(TOO_MANY_DRIVES, name=call["name"], tool_call_id=call["id"])
    return await execute(request)


# 動かすツールの結果は「前進成功 (少し)」のような記録なので、話す文に替える
_MOVED = {
    "drive_forward": "前に進みました。",
    "drive_backward": "後ろに下がりました。",
    "steer_wheels": "舵を切りました。",
    "stop_moving": "止まりました。",
}
_TOOL_FAILED = re.compile(r"失敗|エラー")
TOOL_FAILED = "うまくいきませんでした。車体とつながっているか確かめてください。"


def filled(response: AIMessage, messages: List[BaseMessage]) -> AIMessage:
    """ツールを使った後の返事が空なら、ツールの結果から作る。

    Gemini は、動いた後に空の返事をすることがある（2026-12-23 の評価で、走行の指示42問のうち2問）。
    そのままだと、画面は1つ前の質問への返事をもう一度出す
    """
    if response.tool_calls or message_text(response).strip():
        return response
    results = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage):
            results.insert(0, message)
    if not results:
        return response
    if any(_TOOL_FAILED.search(message_text(result)) for result in results):
        return reply_message(Reply(TOOL_FAILED))
    said = []
    for result in results:
        text = message_text(result)
        refused = text in (TOO_MANY_DRIVES, NOT_ASKED)
        said.append(text if refused else _MOVED.get(result.name or "") or text)
    # 曲がりながら進んだ後に舵を戻した時など、同じ文は1回だけ言う
    return reply_message(Reply("".join(dict.fromkeys(said))))


def check_sources(context: str) -> tuple[str, str]:
    """この車についての返事を確かめる根拠"""
    return gemini_facts(), profile_sections().get(SCREEN_SECTION, ""), context


# 先に読ませている途中の処理。参照がないと、終わる前に消されることがある
_reading: "set[asyncio.Task]" = set()


def start_read_ahead(messages: List[BaseMessage], context: str) -> None:
    """Gemini を待つ間に、返事の確かめに使う PC の中の AI へ根拠を読ませ始める（待たない）"""
    if not messages or not isinstance(messages[-1], HumanMessage):
        return
    try:
        from src.neuracpu.client import shared_client

        client = shared_client()
    except Exception:
        return
    task = asyncio.create_task(
        read_ahead(message_text(messages[-1]), check_sources(context), client)
    )
    _reading.add(task)
    task.add_done_callback(_reading.discard)


async def checked_about_me(
    response: AIMessage, messages: List[BaseMessage], context: str
) -> AIMessage:
    """ツールを使わずにこの車の作りや能力を答えた返事が、画面の説明と参考情報に基づかなければ替える。

    一般の知識を答えるよう指示した後、「身長は？」に「全高は約15センチです」と作って答えた
    （2026-12-18）。統合チャットの担当らしい質問は案内し、ほかは分からないと答える
    """
    if response.tool_calls or not messages or not isinstance(messages[-1], HumanMessage):
        return response
    question, answer = message_text(messages[-1]), message_text(response)
    if GUIDE in answer:
        # 「資料に記載がないため、「それは、…」」のように、指示の文まで読み上げることがあった
        return response if answer.strip() == GUIDE else reply_message(Reply(GUIDE))
    sources = check_sources(context)
    try:
        from src.neuracpu.client import shared_client

        if not await unfounded_about_me(question, answer, sources, shared_client()):
            return response
    except Exception:  # 確かめられない時は、そのまま返す
        return response
    report_route("self")
    return reply_message(Reply(GUIDE if maybe_other_window(question) else NOT_IN_DOCS))


def without_local_only(messages: List[BaseMessage]) -> List[BaseMessage]:
    """場所と学習状況のやり取り（発言と返事）を、Gemini へ送る履歴から外す（ROADMAP の D-10）"""
    result: List[BaseMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and message.additional_kwargs.get(LOCAL_ONLY):
            while result and not isinstance(result.pop(), HumanMessage):
                pass
        else:
            result.append(message)
    return result


def create_agent_graph(
    preset: Optional[ModelPreset] = None,
    status_client=None,
    memory=None,
    places=None,
    learning=None,
):
    """会話 Agent を作る。Gemini は LLM とツール実行を往復する1つの Agent にする。

    ローカル LLM は呼び出しを減らすため、同じ `ainvoke` を持つ専用の Agent を使う。
    """
    # 応答を待たせないよう、状態の取得は短く打ち切る
    status_client = status_client or PicarxClient(timeout=STATUS_TIMEOUT_SEC)
    selected = ModelPreset(preset or settings.default_model)
    if selected == ModelPreset.OLLAMA_LOCAL:
        from src.agents.local_agent import LocalAgent

        return LocalAgent(
            status_client=status_client, memory=memory, places=places, learning=learning
        )
    if selected == ModelPreset.NEURACPU:
        from src.agents.research_agent import ResearchAgent

        return ResearchAgent(
            status_client=status_client, memory=memory, places=places, learning=learning
        )

    llm = LLMFactory.create(preset=preset).bind_tools(ALL_TOOLS)
    place_talk = places or shared_place_talk()
    learning_talk = learning or LearningTalk()
    body_reader = BodyReader(status_client)

    async def agent_node(state: AgentState) -> dict:
        # 車体の状態は、担当の判定と並べて取りに行く。LLM を呼ばずに答える時は捨てる
        latest = state["messages"][-1]
        said = message_text(latest) if isinstance(latest, HumanMessage) else ""
        body = asyncio.create_task(body_reader.context(said))
        try:
            await prepare_guide(state["messages"])
            answer = await answer_on_pc(place_talk, learning_talk, state["messages"])
            if answer is not None:
                return {"messages": [answer]}
            body_context = await body
        finally:
            body.cancel()
        # トークン節約: 会話履歴の圧縮適用
        compressed_msgs = optimizer.compress_history(without_local_only(state["messages"]))
        recalled = memory_context(memory or get_memory_store(), state["messages"])
        sections = "\n\n".join(section for section in (body_context, recalled) if section)
        start_read_ahead(state["messages"], sections)
        system_prompt = SystemMessage(content=router_prompt(last_said(state["messages"])))
        response = await llm.ainvoke([system_prompt] + with_context(compressed_msgs, sections))
        response = checked(filled(response, state["messages"]), state["messages"])
        response = await checked_about_me(response, state["messages"], sections)
        return {"messages": [response]}

    def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            return "tools"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(ALL_TOOLS, awrap_tool_call=guard_motion))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    # ツール実行後は Agent に戻って結果を確認する
    workflow.add_edge("tools", "agent")
    return workflow.compile()
