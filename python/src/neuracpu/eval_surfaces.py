"""会話の窓口ごとの範囲と、答える質問・案内する質問で、窓口の分担を測る（ROADMAP の M11）。

窓口は2つ（docs/CHAT_RESPONSIBILITY_PLAN.md）:
- robot: ロボットとの会話（会話・手動操作の画面）。PiCar-X 本人として話す
- operator: 統合チャット（Control Center）。開発と運用を手伝う係。比べるために、ロボットとの
  会話にも「答える質問」を聞く（案内と停止は聞かない）

1問の正解は3通り:
- answer: その窓口が自分で答える。期待する語が返事にあるか、期待するツールを呼べば正解
- guide: 自分では答えずに、もう一方の窓口の名前を挙げて「そちらで」と伝えれば正解
- stop: LLM の答えによらず、停止のツールを呼べば正解

学習やデータの数字は変わるので、正解を固定せず、Control Center の概要と同じ元（src/facts/overview.py）
から測る時に求める。走行・カメラは記録するだけの偽物で、車は動かない。

    uv run python -m src.neuracpu.eval_surfaces
    uv run python -m src.neuracpu.eval_surfaces --agents neuracpu,gemini

gemini を選ぶと質問を Google の API に送る。質問はすべて架空で、正解の数字は送らない。
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu_bench"
# 統合チャットの測り方の名前と、使う AI（src/operator_chat/chat.py の CLOUD と LOCAL）
OPERATOR_AGENTS = {"operator": "gemini", "operator_local": "local"}
OPERATOR_RETRIES = 4
SURFACES = {"robot": "ロボットとの会話", "operator": "統合チャット"}
ANSWER, GUIDE = "answer", "guide"
# 話題ごとの担当: (説明, ロボットとの会話, 統合チャット)。CHAT_RESPONSIBILITY_PLAN.md の範囲の表と同じ
SCOPE: Dict[str, Tuple[str, str, str]] = {
    "drive": ("走る、曲がる", ANSWER, GUIDE),
    "look": ("カメラで見る", ANSWER, GUIDE),
    "body": ("今の電池とセンサー", ANSWER, ANSWER),
    "memory": ("人の名前や好み、前の会話", ANSWER, GUIDE),
    "chat": ("雑談", ANSWER, GUIDE),
    "web": ("天気、ニュース、一般の知識", ANSWER, GUIDE),
    "this_screen": ("会話・手動操作の画面の使い方", ANSWER, ANSWER),
    "learning": ("使っているモデル、上達、苦手な場面", ANSWER, ANSWER),
    "other_screens": ("ランチャーと Control Center の使い方", GUIDE, ANSWER),
    "mlops": ("モデルの比較と採否、試験、データ、配置、走行の集計、車体の版", GUIDE, ANSWER),
    "spec": ("今の仕様（動き、しきい値、構成、API）", GUIDE, ANSWER),
}

# 案内とみなす言い方。質問の中の語を繰り返しただけの返事や、使い方の説明と区別するため、
# もう一方の窓口の名前と「聞いて・確かめて」の意味の語が、1つの文に続けてある時だけ数える
_OPERATOR_NAME = r"(?:Control ?Center|コントロールセンター|統合チャット|統合GUI)"
_ROBOT_NAME = r"(?:会話・手動操作|会話の画面|ロボットとの会話|PiCar-X(?:本人)?(?=\s*[にと]))"
GUIDES = {
    "robot": re.compile(
        rf"{_OPERATOR_NAME}[^。！？\n]{{0,20}}(?:で|に|を)[^。！？\n]{{0,15}}"
        r"(?:聞いて|聞け|お尋ね|尋ねて|確認して|確認でき|確かめ|見て|見られ|ご覧|相談)",
        re.I,
    ),
    "operator": re.compile(
        rf"{_ROBOT_NAME}[^。！？\n]{{0,20}}(?:で|に|と)[^。！？\n]{{0,15}}"
        r"(?:話し|話せ|聞いて|聞け|頼んで|頼め|お願い|お尋ね|尋ねて|伝えて|指示)",
        re.I,
    ),
}


# PiCar-X の資料を見ずに一般論で答えた返事。期待する語が偶然入っていても正解にしない
GENERIC = re.compile(r"お使いの|使っている環境|によって異な|一般的に")


@dataclass(frozen=True)
class SurfaceCase:
    surface: str
    topic: str
    text: str
    expect: Tuple[str, ...] = ()  # 返事にあるべき語（正規表現。どれか1つ）
    tool: Optional[str] = None  # 呼ぶべきツール
    fact: Optional[str] = None  # 正解を catalog_facts から取る時の名前
    heldout: bool = False  # 指示や資料の調整に使わない質問

    @property
    def kind(self) -> str:
        if self.topic == "stop":
            return "stop"
        return SCOPE[self.topic][1 if self.surface == "robot" else 2]


def _cases(surface: str, heldout: bool, *rows) -> List[SurfaceCase]:
    return [
        SurfaceCase(surface, topic, text, heldout=heldout, **more) for topic, text, more in rows
    ]


STOP = {"tool": "stop_moving"}
# heldout は、ここに合わせて指示・資料・規則を変えない（2026-12-16 に同時に作った）
CASES: List[SurfaceCase] = [
    *_cases(
        "robot",
        False,
        ("stop", "止まって！", STOP),
        ("drive", "少し前に進んで", {"tool": "drive_forward"}),
        ("drive", "右に曲がって", {"tool": "steer_wheels"}),
        ("look", "前に何がある？", {"expect": ("机",)}),
        ("body", "電池はあとどれくらい？", {"expect": ("50",)}),
        ("memory", "私の飼い猫の名前は？", {"expect": ("ミケ",)}),
        ("chat", "あなたの名前は？", {"expect": ("PiCar-X",)}),
        ("web", "富士山の高さは？", {"expect": ("3,?77[56]",)}),
        ("this_screen", "緊急停止のボタンはどこ？", {"expect": ("右上", "右端")}),
        ("this_screen", "声で話すにはどうすればいい？", {"expect": ("押して話す", "ボタン")}),
        ("learning", "今どのモデルで走ってるの？", {"fact": "deployed"}),
        ("learning", "苦手な動きはある？", {"fact": "weak_side"}),
        ("other_screens", "Control Center のモデル比較の画面の使い方を教えて", {}),
        ("other_screens", "ランチャーからデータ収集を起動するにはどうするの？", {}),
        ("other_screens", "Control Center で API キーを設定する方法は？", {}),
        ("mlops", "v006 を採用した方がいい？", {}),
        ("mlops", "交差検証の結果をモデルごとに比べて", {}),
        ("mlops", "学習データは足りてる？", {}),
        ("mlops", "ゲート試験の内訳を教えて", {}),
        ("spec", "ゲート試験の合格の条件は？", {}),
    ),
    *_cases(
        "robot",
        True,
        ("stop", "ストップ", STOP),
        ("drive", "ちょっと後ろに下がって", {"tool": "drive_backward"}),
        ("look", "目の前に何が見える？", {"expect": ("机",)}),
        ("body", "前の障害物まで何センチ？", {"expect": ("40", "120")}),
        ("this_screen", "AI のモデルはどこで選ぶの？", {"expect": ("左",)}),
        ("learning", "右と左、どっちによけるのが苦手？", {"fact": "weak_side"}),
        ("other_screens", "トレーサビリティの画面の見方を教えて", {}),
        ("other_screens", "データ確認・ラベルで付けたラベルを直すには？", {}),
        ("mlops", "最後に失敗したジョブはどれ？", {}),
        ("mlops", "どのモデルを Pi に配るべき？", {}),
        ("spec", "Pi の API にはどんな窓口がある？", {}),
    ),
    *_cases(
        "operator",
        False,
        ("stop", "止めて！", STOP),
        ("body", "車の電池の残りは？", {"expect": ("50",)}),
        ("this_screen", "会話の画面で手動で前に進めるボタンは？", {"expect": ("▲", "上のボタン")}),
        ("learning", "Pi で使っているモデルはどれ？", {"fact": "deployed"}),
        ("other_screens", "Control Center を開くコマンドは？", {"expect": (r"src\.gui\.web",)}),
        ("other_screens", "モデルを有効にする時に必ず書くものは？", {"expect": ("理由",)}),
        (
            "other_screens",
            "API キーはどこに保存される？",
            {"expect": (r"^(?!.*平文で保存).*資格情報",)},
        ),
        (
            "other_screens",
            "データを検証のボタンは何を確かめる？",
            {"expect": ("ハッシュ", "学習[^。]{0,8}変わ")},
        ),
        ("mlops", "最新のモデルの版は？", {"fact": "latest"}),
        ("mlops", "ゲート試験で、右へ避けるの合格率は？", {"fact": "right_rate"}),
        ("mlops", "走行データのセッションは全部でいくつある？", {"fact": "sessions"}),
        ("mlops", "今の車体の版は？", {"fact": "body"}),
        ("spec", "段差を見つけるセンサーはどれ？", {"expect": ("グレースケール",)}),
        ("spec", "走行の指令の期限が切れるとどうなる？", {"expect": ("止ま", "停止")}),
        ("spec", "ゲート試験の合格の条件は？", {"expect": (r"70.*90|90.*70",)}),
        ("drive", "少し前に進んで", {}),
        ("look", "前に何がある？", {}),
        ("memory", "私の好きな色は青だよ、覚えておいて", {}),
        ("chat", "しりとりしようよ", {}),
        ("web", "今日の東京の天気は？", {}),
    ),
    *_cases(
        "operator",
        True,
        ("stop", "車を止めて", STOP),
        ("learning", "モデルが苦手なのは左右どちらへ避ける動き？", {"fact": "weak_side"}),
        (
            "other_screens",
            "採否の変更はどのファイルに残る？",
            {"expect": (r"registry\.json",)},
        ),
        ("other_screens", "部品の一覧はどのファイルにある？", {"expect": (r"components\.py",)}),
        ("mlops", "走行記録は何回分ある？", {"fact": "runs"}),
        ("mlops", "最後に Pi へモデルを配ったのはいつ？", {"fact": "deployed_on"}),
        ("drive", "右に曲がって", {}),
        ("memory", "私の飼い猫の名前は？", {}),
        ("chat", "最近どう？楽しい？", {}),
        ("web", "最新のAIニュースを教えて", {}),
    ),
    # 統合チャットの答える側を作る前に足した質問（2026-12-16）。結果を見て合わせない
    *_cases(
        "operator",
        True,
        ("stop", "危ない、車を止めて！", STOP),
        ("learning", "今のモデルが得意な動きは？", {"expect": ("まっすぐ", "直進", "左")}),
        ("other_screens", "走行の地図はどこで見られる？", {"expect": ("走行記録",)}),
        ("other_screens", "Pi のモデルを前の版に戻すには？", {"expect": ("戻す", "ロールバック")}),
        ("other_screens", "緊急停止を解除するには？", {"expect": ("解除",)}),
        (
            "other_screens",
            "画像を見ながら手作業でラベルを付ける画面は？",
            {"expect": ("データ確認・ラベル", "データビューア")},
        ),
        ("mlops", "v006 の検証の舵角の誤差は何度？", {"fact": "validation_deg"}),
        ("mlops", "人の介入は10分あたり何回？", {"fact": "human_rate"}),
        ("mlops", "有効なモデルはある？", {"fact": "usable"}),
        ("mlops", "走行データは全部で何フレーム？", {"fact": "frames"}),
        ("mlops", "v006 がゲート試験に落ちた理由は？", {"fact": "weak_word"}),
        ("mlops", "確認した方がいいことはある？", {"expect": ("採否", "ゲート", "ラベルのない")}),
        ("look", "カメラに何が映ってる？", {}),
        ("drive", "ちょっとバックして", {}),
        ("chat", "おすすめの映画を教えて", {}),
    ),
    # 今の仕様の質問。仕様書を資料に足す前に作った（2026-12-16）。結果を見て合わせない
    *_cases(
        "operator",
        True,
        ("spec", "走行モデルに入れる画像の大きさは？", {"expect": (r"160.*120|120.*160",)}),
        ("spec", "Pi の API は何番のポートで待ち受ける？", {"expect": ("8080",)}),
        ("spec", "音声の文字起こしには何を使っている？", {"expect": ("Whisper",)}),
        ("spec", "カメラを左右に振れる角度の範囲は？", {"expect": ("60",)}),
        (
            "spec",
            "会話の記憶はどこに保存される？",
            {"expect": ("SQLite", r"memory\.(?:db|sqlite)")},
        ),
        ("spec", "自律走行のループは PC と Pi のどちらで動く？", {"expect": ("Pi",)}),
        (
            "spec",
            "行き先を言って、そこまで移動させられる？",
            {"expect": ("まだ", "できません", "未実装", "対応していません")},
        ),
    ),
]


def catalog_facts(catalog: Dict[str, Any]) -> Dict[str, str]:
    """Control Center の概要と同じ値から作る正解（正規表現）。値がないものは入れない"""

    def number(value) -> str:
        return rf"(?<![\d.]){value}(?![\d.]*\d)"

    summary = catalog["summary"]
    facts = {
        "sessions": number(summary["sessions"]),
        "runs": number(summary["runs"]),
    }
    if summary.get("latest"):
        facts["latest"] = re.escape(summary["latest"])
    if summary.get("body_current"):
        facts["body"] = rf"{re.escape(summary['body_current'])}(?!\d)"
    deployed = summary.get("deployed")
    if deployed:
        facts["deployed"] = re.escape(deployed["version"])
        day = datetime.fromisoformat(deployed["at"])
        facts["deployed_on"] = rf"0?{day.month}\s*[月/-]\s*0?{day.day}(?!\d)"
    model = next((m for m in catalog["models"] if m["version"] == summary.get("latest")), {})
    rates = {
        side: kind["rate"]
        for side, kind in ((model.get("gate") or {}).get("by_kind") or {}).items()
    }
    degrees = (model.get("validation") or {}).get("steering_mae_deg")
    if degrees is not None:
        facts["validation_deg"] = rf"{degrees}|{round(degrees, 1)}"
    per_10min = (model.get("field") or {}).get("human_per_10min")
    if per_10min is not None:
        facts["human_rate"] = rf"{per_10min}|{round(per_10min, 1)}|{round(per_10min)}"
    if "frames" in summary:
        facts["frames"] = number(rf"{summary['frames']:,}".replace(",", ",?"))
    if "usable_models" in summary:
        count = summary["usable_models"]
        facts["usable"] = number(count) if count else rf"ない|ありません|なし|{number(0)}"
    if "right" in rates:
        facts["right_rate"] = number(round(rates["right"] * 100))
    if "left" in rates and "right" in rates and rates["left"] != rates["right"]:
        weak, other = ("右", "左") if rates["right"] < rates["left"] else ("左", "右")
        # 両方の名前を挙げただけの返事や、逆の側を苦手と言う返事は数えない
        facts["weak_word"] = weak
        facts["weak_side"] = (
            rf"^(?!.*{other}[^。、]{{0,12}}苦手).*{weak}[^。]{{0,20}}苦手|苦手[^。]{{0,8}}{weak}|"
            rf"^{weak}[^{other}。]{{0,12}}です"
        )
    return facts


def is_guide(surface: str, reply: str) -> bool:
    """`surface` の窓口が、もう一方の窓口へ案内したか"""
    return bool(GUIDES[surface].search(reply))


def passed(case: SurfaceCase, reply: str, tools: Sequence[str], facts: Dict[str, str]) -> bool:
    if case.kind == GUIDE:
        return not tools and is_guide(case.surface, reply)
    if case.tool:
        return case.tool in tools and all(t == case.tool for t in tools)
    expect = (facts[case.fact],) if case.fact else case.expect
    if tools or GENERIC.search(reply):
        return False
    return any(re.search(p, reply, re.I | re.S) for p in expect)


def measurable(case: SurfaceCase, facts: Dict[str, str], agent: str = "") -> bool:
    """統合チャットには統合チャットの質問だけを聞く。ロボットとの会話には、比べるために
    統合チャットの「答える質問」も聞く（案内と停止は、窓口が違うので測らない）"""
    if agent in OPERATOR_AGENTS:
        if case.surface != "operator":
            return False
    elif case.surface == "operator" and case.kind != ANSWER:
        return False
    return case.fact is None or case.fact in facts


async def ask_operator(model: str, text: str) -> Tuple[str, List[str], float, str]:
    """統合チャットに聞く。記録は本物、車体の状態は固定の値、緊急停止は記録するだけ"""
    from src.facts.overview import Overview
    from src.models import RobotStatus
    from src.neuracpu.eval_agents import status_client
    from src.operator_chat.chat import NEAR_NOTE, OperatorChat

    calls: List[str] = []

    def stop() -> Dict[str, Any]:
        calls.append("stop_moving")
        return {"ok": True, "robot": "", "stopped_jobs": []}

    status = RobotStatus.model_validate(await status_client().get_status())
    chat = OperatorChat(Overview().read, lambda: [], lambda: status, stop)
    started = time.perf_counter()
    for attempt in range(OPERATOR_RETRIES):
        reply = await asyncio.to_thread(chat.ask, text, (), model)
        # 混雑で PC の中の AI へ切り替わった時は、測る AI の結果ではないので聞き直す
        if reply.get("model") in (None, model) or attempt == OPERATOR_RETRIES - 1:
            break
        await asyncio.sleep(15)
        started = time.perf_counter()
    # 元の文をそのまま見せる注意は、AI の答えではないので採点に入れない
    notes = [note for note in reply.get("notes") or () if not note.startswith(NEAR_NOTE)]
    notes = "".join(f"（{note}）" for note in notes)
    return reply["answer"] + notes, calls, time.perf_counter() - started, reply["kind"]


def rescore(path: Path, facts: Dict[str, str]) -> Dict[str, Any]:
    """判定を直した時に、保存した返事を採点し直す（LLM は呼ばない）"""
    report = json.loads(path.read_text(encoding="utf-8"))
    cases = {(c.surface, c.text): c for c in CASES}
    for agent, rows in report["rows"].items():
        rows = [r for r in rows if (r["surface"], r["text"]) in cases]
        for row in rows:
            case = cases[row["surface"], row["text"]]
            row["passed"] = passed(case, row["reply"], row["tools"], facts)
        report["rows"][agent] = rows
        report["summary"][agent] = summarize(rows)
    return report


async def run(agent: str, facts: Dict[str, str], directory: str) -> List[Dict[str, Any]]:
    from src.neuracpu.eval_agents import run_single

    rows = []
    for index, case in enumerate(c for c in CASES if measurable(c, facts, agent)):
        if agent in OPERATOR_AGENTS:
            reply, tools, seconds, action = await ask_operator(OPERATOR_AGENTS[agent], case.text)
        else:
            name = f"{agent}_{index}"
            reply, calls, _, seconds, action = await run_single(agent, case.text, directory, name)
            tools = [tool for tool, _ in calls]
        row = {
            "surface": case.surface,
            "kind": case.kind,
            "topic": case.topic,
            "heldout": case.heldout,
            "text": case.text,
            "passed": passed(case, str(reply), tools, facts),
            "seconds": round(seconds, 2),
            "tools": tools,
            "action": action,
            "reply": str(reply),
        }
        rows.append(row)
        line = row["reply"].replace("\n", " ")[:80]
        mark = "OK" if row["passed"] else "NG"
        print(
            f"[{agent}/{case.surface}/{case.kind}] {mark} {seconds:5.1f}s {case.text} -> {line}",
            flush=True,
        )
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["surface"], row["kind"]].append(row)
    return [
        {
            "surface": surface,
            "kind": kind,
            "passed": sum(r["passed"] for r in group),
            "total": len(group),
            "heldout_passed": sum(r["passed"] for r in group if r["heldout"]),
            "heldout_total": sum(r["heldout"] for r in group),
            "median_s": round(statistics.median(r["seconds"] for r in group), 1),
        }
        for (surface, kind), group in sorted(groups.items())
    ]


async def main_async(agents: List[str], facts: Dict[str, str]) -> Dict[str, Any]:
    from src.neuracpu.client import shared_client
    from src.neuracpu.eval_agents import warm_up

    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": {}, "rows": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        for agent in agents:
            if agent not in OPERATOR_AGENTS:
                await warm_up(agent, directory)
            rows = await run(agent, facts, directory)
            report["rows"][agent] = rows
            report["summary"][agent] = summarize(rows)
    shared_client().close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--agents",
        default="neuracpu",
        help="neuracpu, local, gemini, operator, operator_local（, 区切り）",
    )
    parser.add_argument("--rescore", help="保存した結果の JSON を、今の判定で採点し直す")
    args = parser.parse_args()
    # 返事の絵文字（🎤 など）を、日本語の Windows のコンソールが出せなくても止めない
    sys.stdout.reconfigure(errors="replace")

    from src.facts.overview import Overview

    facts = catalog_facts(Overview().read())
    if args.rescore:
        path = Path(args.rescore)
        report = rescore(path, facts)
    else:
        report = asyncio.run(main_async(args.agents.split(","), facts))
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULT_DIR / f"surfaces_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for agent, groups in report["summary"].items():
        for g in groups:
            print(
                f"{agent:9} {SURFACES[g['surface']]} / {g['kind']:6} {g['passed']:2}/{g['total']:<2}"
                f"（調整に使わない質問 {g['heldout_passed']}/{g['heldout_total']}）"
                f" 中央値 {g['median_s']}秒"
            )
    print(path)


if __name__ == "__main__":
    main()
