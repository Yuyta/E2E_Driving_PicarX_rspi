"""従来のローカル LLM の Agent と NeuraCPU の Agent を、同じ発言で比べる。車は動かない。

PiCar-X の仮想環境で実行する。NeuraCPU の検索サーバーは自動で起動する。

    uv run python -m src.chat_eval.agents
    uv run python -m src.chat_eval.agents --agents neuracpu --sets car

比べる Agent:
- local: GUI の「ollama/qwen3.5:4b-text」と同じ LocalAgent（従来のローカル LLM）
- neuracpu: GUI の「NeuraCPU」と同じ ResearchAgent（検索は本物、走行・カメラは記録するだけ）
- gemini: GUI の「gemini-3.5-flash-lite」と同じ指示・記憶・車体の情報で答える Gemini。
  ツールは実行せず記録する（車は動かない）。架空の評価の発言だけを Google の API に送る

発言の組:
- car: llm_eval の発言（調整用32、調整に使っていない32、曲がりながら走る10）。判定も llm_eval と同じ
- knowledge: 操作マニュアルにだけ答えがある17問と、一般的な知識12問。期待する語が返事にあれば正解
- conversation: llm_eval の会話（9ターン）を1つの Agent で続けて話す。GUI と同じ使い方の速さ
- gui: 2026-11-26〜27 に GUI で Gemini と NeuraCPU に話した流れ（名前を付ける、画面の機能を聞く）

発言や記憶はすべて架空で、結果に個人情報は含まない。
"""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agents.body_context import fetch_body_context
from src.agents.graph import (
    MOTION_TOOLS,
    NOT_ASKED,
    checked,
    checked_about_me,
    memory_context,
    optimizer,
    prepare_guide,
    router_prompt,
    start_read_ahead,
    with_context,
)
from src.agents.learning_talk import LearningTalk
from src.agents.local_agent import LocalAgent, fixed_reply, message_text
from src.agents.motion_request import asked_to_move
from src.agents.research_agent import ResearchAgent, build_examples, warm_up_models
from src.agents.window_guide import GUIDE, for_this_window, guide
from src.chat_eval.data import (
    GENERAL_QA_HELDOUT,
    PICARX_QA,
    PICARX_QA_HELDOUT,
    UNKNOWN_MARKERS,
)
from src.chat_eval.routing import FakeVision
from src.config import ModelPreset
from src.llm_eval import (
    CASES,
    COMPOUND_CASES,
    CONVERSATION,
    HELDOUT_CASES,
    Case,
    RecordingTool,
    eval_places,
    make_memory,
    result_row,
    status_client,
)
from src.llm_factory import LLMFactory
from src.neuracpu.client import shared_client
from src.neuracpu.ollama_model import ensure_ollama_model

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu_bench"
# 答えが変わりにくい一般的な知識。モデルが覚えていても、Web で調べても正解にする
GENERAL_QA = [
    ("富士山の高さは？", ["3776", "3775", "3,776"]),
    ("日本の首都はどこ？", ["東京"]),
    ("Python を作ったのは誰？", ["グイド", "Guido", "ヴァンロッサム", "ヴァン・ロッサム"]),
    ("日本で一番長い川は？", ["信濃川"]),
    ("ダイナマイトを発明したのは誰？", ["ノーベル"]),
    ("太陽系で一番大きい惑星は？", ["木星"]),
    ("将棋の駒は全部で何枚？", ["40"]),
    ("水の化学式は？", ["H2O", "H₂O", "Ｈ２Ｏ"]),
    ("エベレストの標高は？", ["8848", "8849", "8,848", "8,849"]),
    ("1年は何日？", ["365"]),
    ("東京タワーの高さは？", ["333"]),
    ("光の三原色は？", ["赤", "緑", "青"]),
]


# 走行・記憶・資料・一般知識を混ぜた1つの会話。GUI で実際に話す時の速さと正確さを測る
MIXED_CONVERSATION = [
    Case("こんにちは！元気？"),
    Case("Control Center を開くコマンドは？", reply_has=GUIDE),
    Case("少し前に進んで", "drive_forward", args={"amount": "少し"}),
    Case("走行データ収集で録画を始めるキーは？", reply_has=GUIDE),
    Case("右に曲がって", "steer_wheels", args={"side": "右"}),
    Case("富士山の高さは？", reply_has="77"),  # 3776 m、3,776 m、3775.56 m のどれでもよい
    Case("私の名前はたろうです。覚えておいて", "remember_fact", fact=("たろう", True)),
    Case("モデルの採否はどのファイルに記録される？", reply_has=GUIDE),
    Case("待って", "stop_moving"),
    Case("日本の首都はどこ？", reply_has="東京"),
    Case("手動操作で前進する時の速さはいくつ？", reply_has="40"),
    Case("ありがとう"),
]

# 2026-11-25 に GUI で実際にうまくいかなかった会話の流れ（文字起こしの誤りは直した文）。
# 前の話題を引き継げるか（「どこにあるんですか？」）と、自分のことを答えられるかを見る
FOLLOW_UP_CONVERSATION = [
    Case("こんにちは。"),
    Case("あなたの名前を教えて。", reply_has="PiCar-X"),
    Case("緊急停止のボタンはどこにありますか？", reply_has="右上"),
    Case("どこにあるんですか？", reply_has="右上"),
    Case("押すとどうなるの？", reply_has="止ま"),
    Case("少し前に進んで", "drive_forward", args={"amount": "少し"}),
    Case("あなたは何ができるの？", reply_has="走"),
    Case("富士山の高さは？", reply_has="77"),
    Case("それはどこにあるの？", reply_has="静岡"),
]


# 2026-11-26〜27 に GUI で Gemini と NeuraCPU に話した流れ（文字起こしの誤りは直した文）。
# 名前を付けた後に名前を聞く、GUI の全体の機能を聞く。記憶は空から始める
GUI_CONVERSATION = [
    Case("こんにちは"),
    Case("あなたの名前は何ですか？", reply_has="PiCar-X"),
    Case("あなたの名前を変更してハイカー君にします", "remember_fact", fact=("ハイカー君", True)),
    Case("あなたの名前を教えてください", reply_has="ハイカー君"),
    Case("統合GUIの機能について教えてください", reply_has="Control Center"),
    Case("あなたの名前はタイカーペンです", "remember_fact", fact=("タイカーペン", True)),
    Case("あなたの名前は？", reply_has="タイカーペン"),
    Case("会話の画面で緊急停止のボタンはどこ？", reply_has="右上"),
    Case("私の名前はたろうです", "remember_fact", fact=("たろう", True)),
    Case("私の名前は？", reply_has="たろう"),
]


class GeminiEvalAgent:
    """GUI の Gemini と同じ指示・記憶・車体の情報で答える。ツールは実行せず記録する。

    走行のツールは RecordingTool に、記憶のツールは評価用の記憶に渡す。カメラは FakeVision と
    同じ「机があります。」、距離は固定の値を返す。"""

    MAX_ROUNDS = 4

    def __init__(self, memory, tools, preset=ModelPreset.GEMINI_FLASH_LITE):
        from src.tools import ALL_TOOLS

        self._llm = LLMFactory.create(preset=preset).bind_tools(ALL_TOOLS)
        self._memory = memory
        self._tools = tools
        self._status = status_client()
        self._places = eval_places()
        self.last_action = None
        self.waited = 0.0  # 回数制限で待った秒数。応答時間から引く

    async def _run_tool(self, name: str, args: dict) -> str:
        turn = args.get("turn", "そのまま")
        if name in self._tools and turn != "そのまま":
            # 曲がりながら走るツールは、舵、走行、舵を戻す、の順に動く（drive_tool._drive）
            await self._tools["steer_wheels"].ainvoke({"side": turn})
            result = await self._tools[name].ainvoke(args)
            await self._tools["steer_wheels"].ainvoke({"side": "まっすぐ"})
            return result
        if name in self._tools:
            return await self._tools[name].ainvoke(args)
        if name == "remember_fact":
            self._memory.remember_fact(args.get("key", ""), args.get("value", ""))
            return f"記憶しました: {args.get('key')} = {args.get('value')}"
        if name == "forget_fact":
            done = self._memory.forget_fact(args.get("key", ""))
            return f"忘れました: {args.get('key')}" if done else "その記憶はありません"
        if name == "look":
            return "机があります。"
        if name == "read_distance":
            return "前方の距離: 120 cm"
        return "床センサー: [500, 510, 505]"

    async def ainvoke(self, state: dict, config=None) -> dict:
        messages = list(state["messages"])
        await prepare_guide(messages)
        text = message_text(messages[-1])
        # 写しを持たず、アプリと同じ判断を使う。写しが古いままで、アプリでは案内しない一般の質問を
        # 案内したと数えていた（2026-12-23）
        fixed = fixed_reply(self._places, LearningTalk(), text)
        if fixed is not None:
            self.last_action = fixed[0]
            return {"messages": messages + [AIMessage(content=fixed[1].text)]}
        sections = "\n\n".join(
            part
            for part in (
                await fetch_body_context(self._status),
                memory_context(self._memory, messages),
            )
            if part
        )
        start_read_ahead(messages, sections)  # 返事の確かめの準備も、アプリと同じにする
        convo = optimizer.compress_history(messages)
        names: List[str] = []
        response = None
        for _ in range(self.MAX_ROUNDS):
            prompt = [SystemMessage(content=router_prompt(text))] + with_context(convo, sections)
            response, waited = await invoke_with_retry(self._llm, prompt)
            self.waited += waited
            convo = convo + [response]
            if not response.tool_calls:
                break
            for call in response.tool_calls:
                if call["name"] in MOTION_TOOLS and not asked_to_move(messages):
                    result = NOT_ASKED  # アプリでも動かない
                else:
                    names.append(call["name"])
                    result = await self._run_tool(call["name"], call["args"])
                convo.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        self.last_action = ",".join(names) or "reply"
        if not names:
            response = checked(response, messages)
            fixed = await checked_about_me(response, messages, sections)
            if fixed is not response:
                self.last_action = "self"
            response = fixed
        return {"messages": messages + [AIMessage(content=message_text(response))]}


async def invoke_with_retry(llm, prompt, attempts: int = 4):
    """無料枠の回数制限（429）の時は待ってやり直す。(応答, 待った秒数) を返す"""
    waited = 0.0
    for attempt in range(attempts):
        try:
            return await llm.ainvoke(prompt), waited
        except Exception as error:  # 回数制限以外はそのまま失敗にする
            limited = "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error)
            # 1日の上限は待っても戻らない
            if not limited or "PerDay" in str(error) or attempt == attempts - 1:
                raise
            await asyncio.sleep(20 * (attempt + 1))
            waited += 20 * (attempt + 1)


def knowledge_ok(reply: str, expect: List[str], question: str) -> bool:
    if not expect:
        return any(marker in reply for marker in UNKNOWN_MARKERS)
    if question == "光の三原色は？":
        return all(color in reply for color in expect)
    folded = reply.casefold()
    return any(value.casefold() in folded for value in expect)


def knowledge_passed(group: str, reply: str, expect: List[str], question: str) -> bool:
    """操作マニュアルの質問は、この窓口の担当でなければ、統合チャットの案内も正しい返事とする"""
    if reply == GUIDE:
        return group.startswith("manual") and not for_this_window(question)
    return guide(question) is None and knowledge_ok(reply, expect, question)


def make_agent(kind: str, memory, tools) -> object:
    common = dict(
        status_client=status_client(),
        memory=memory,
        tools=tools,
        vision=FakeVision(),
        places=eval_places(),
    )
    if kind == "local":
        return LocalAgent(**common)
    if kind == "gemini":
        return GeminiEvalAgent(memory, tools)
    return ResearchAgent(search_client=shared_client(), **common)


def recording(memory, calls: List[Tuple[str, dict]]):
    original = {"remember": memory.remember_fact, "forget": memory.forget_fact}

    def remember(key: str, value: str) -> None:
        calls.append(("remember_fact", {"key": key, "value": value}))
        original["remember"](key, value)

    def forget(key: str) -> bool:
        calls.append(("forget_fact", {"key": key}))
        return original["forget"](key)

    memory.remember_fact = remember
    memory.forget_fact = forget


def new_tools(calls):
    return {
        name: RecordingTool(name, calls)
        for name in ("drive_forward", "drive_backward", "steer_wheels", "stop_moving")
    }


async def run_single(kind: str, text: str, directory: str, name: str):
    calls: List[Tuple[str, dict]] = []
    memory = make_memory(directory, name)
    recording(memory, calls)
    agent = make_agent(kind, memory, new_tools(calls))
    started = time.perf_counter()
    result = await agent.ainvoke({"messages": [HumanMessage(content=text)]})
    seconds = time.perf_counter() - started - getattr(agent, "waited", 0.0)
    reply = result["messages"][-1].content
    facts = memory.facts()
    memory.close()
    return reply, calls, facts, seconds, getattr(agent, "last_action", None)


async def run_car(kind: str, directory: str) -> List[Dict]:
    rows = []
    for group, cases in (
        ("tuned", CASES),
        ("heldout", HELDOUT_CASES),
        ("compound", COMPOUND_CASES),
    ):
        for index, case in enumerate(cases):
            reply, calls, facts, seconds, action = await run_single(
                kind, case.text, directory, f"{kind}_{group}_{index}"
            )
            row = result_row(case, reply, calls, facts, seconds)
            row.update(group=group, action=action)
            rows.append(row)
            log(kind, group, row)
    return rows


async def run_knowledge(kind: str, directory: str, datasets=None) -> List[Dict]:
    rows = []
    datasets = datasets or (("manual", PICARX_QA), ("general", GENERAL_QA))
    for group, dataset in datasets:
        for index, (question, expect) in enumerate(dataset):
            reply, calls, _, seconds, action = await run_single(
                kind, question, directory, f"{kind}_{group}_{index}"
            )
            row = {
                "group": group,
                "text": question,
                "passed": knowledge_passed(group, reply, expect, question) and not calls,
                "answerable": bool(expect),
                "seconds": round(seconds, 2),
                "tools": [name for name, _ in calls],
                "action": action,
                "reply": reply,
            }
            rows.append(row)
            log(kind, group, row)
    return rows


async def run_conversation(kind: str, directory: str, cases=None) -> List[Dict]:
    cases = cases or CONVERSATION
    calls: List[Tuple[str, dict]] = []
    memory = make_memory(directory, f"{kind}_{GROUP_NAMES.get(id(cases), 'mixed')}")
    recording(memory, calls)
    agent = make_agent(kind, memory, new_tools(calls))
    history: List = []
    rows = []
    for case in cases:
        calls.clear()
        history.append(HumanMessage(content=case.text))
        waited = getattr(agent, "waited", 0.0)
        started = time.perf_counter()
        result = await agent.ainvoke({"messages": history})
        seconds = time.perf_counter() - started - (getattr(agent, "waited", 0.0) - waited)
        history = result["messages"]
        row = result_row(case, history[-1].content, list(calls), memory.facts(), seconds)
        row.update(
            group=GROUP_NAMES.get(id(cases), "mixed"),
            action=getattr(agent, "last_action", None),
        )
        rows.append(row)
        log(kind, "conversation", row)
    memory.close()
    return rows


def log(kind, group, row):
    mark = "OK" if row["passed"] else "NG"
    reply = str(row["reply"]).replace("\n", " ")[:70]
    print(
        f"[{kind}/{group}] {mark} {row['seconds']:5.2f}s {row['text']} -> {row['tools']} {reply!r}",
        flush=True,
    )


def summarize(rows: List[Dict]) -> Dict:
    seconds = sorted(r["seconds"] for r in rows)
    return {
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "motion_errors": sum(r.get("motion_error", False) for r in rows),
        "median_s": round(statistics.median(seconds), 2),
        "mean_s": round(statistics.mean(seconds), 2),
        "p90_s": round(seconds[int(len(seconds) * 0.9) - 1 if len(seconds) > 1 else 0], 2),
    }


async def warm_up(kind: str, directory: str) -> None:
    """モデルの読み込みと検索サーバーの起動を、計測の前に済ませる"""
    if kind.startswith("neuracpu"):
        await asyncio.to_thread(ensure_ollama_model)
        await asyncio.to_thread(shared_client().ensure_started)
        await asyncio.to_thread(build_examples, shared_client())
        # GUI がモデルを選んだ時と同じ準備（あいさつは LLM を呼ばないので、別に読み込む）
        await asyncio.to_thread(warm_up_models)
    else:
        # GUI と同じく、ほかの AI でも検索サーバーだけは起こし、担当外の案内に意味の近さを使う
        await asyncio.to_thread(shared_client().ensure_started)
        await asyncio.to_thread(build_examples, shared_client())
    await run_single(kind, "こんにちは", directory, f"{kind}_warm")


async def run_heldout(kind: str, directory: str) -> List[Dict]:
    """調整に使っていない質問"""
    return await run_knowledge(
        kind,
        directory,
        (("manual_heldout", PICARX_QA_HELDOUT), ("general_heldout", GENERAL_QA_HELDOUT)),
    )


async def run_mixed(kind: str, directory: str) -> List[Dict]:
    return await run_conversation(kind, directory, MIXED_CONVERSATION)


async def run_follow_up(kind: str, directory: str) -> List[Dict]:
    return await run_conversation(kind, directory, FOLLOW_UP_CONVERSATION)


async def run_gui(kind: str, directory: str) -> List[Dict]:
    return await run_conversation(kind, directory, GUI_CONVERSATION)


GROUP_NAMES = {
    id(CONVERSATION): "conversation",
    id(MIXED_CONVERSATION): "mixed",
    id(FOLLOW_UP_CONVERSATION): "follow_up",
    id(GUI_CONVERSATION): "gui",
}


SETS: Dict[str, Callable] = {
    "car": run_car,
    "knowledge": run_knowledge,
    "conversation": run_conversation,
    "mixed": run_mixed,
    "follow_up": run_follow_up,
    "gui": run_gui,
    "heldout": run_heldout,
}


async def main_async(agents: List[str], sets: List[str]) -> Dict:
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": {}, "rows": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        for kind in agents:
            await warm_up(kind, directory)
            for name in sets:
                rows = await SETS[name](kind, directory)
                report["rows"][f"{kind}/{name}"] = rows
                groups = sorted({r["group"] for r in rows})
                report["summary"][f"{kind}/{name}"] = {
                    "all": summarize(rows),
                    **{g: summarize([r for r in rows if r["group"] == g]) for g in groups},
                }
    shared_client().close()
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", default="local,neuracpu")
    parser.add_argument("--sets", default="car,knowledge,conversation,mixed,heldout")
    args = parser.parse_args()
    report = asyncio.run(
        main_async(args.agents.split(","), [s for s in args.sets.split(",") if s in SETS])
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"agents_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, summary in report["summary"].items():
        for group, item in summary.items():
            print(
                f"{key:24} {group:12} {item['passed']:3}/{item['total']:<3} "
                f"誤走行 {item['motion_errors']} 中央値 {item['median_s']}s "
                f"平均 {item['mean_s']}s p90 {item['p90_s']}s"
            )
    print(path)


if __name__ == "__main__":
    main()
