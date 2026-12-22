"""会話の要約（src/memory/summarize.py）の質を、作り物の会話で測る。

会話と正解は、要約を1つも作る前に書いた（2026-12-23）。作り方は DEV だけを見て直し、
TEST は最後に1回だけ測る。家の会話は使わない。PC の中の LLM だけで動く（車も Pi も要らない）。

- points: 要約に残ってほしいこと。1つの要点は、どれか1つの言い方があればよい
- wrong: 会話と食い違う言い方（言い直す前の値、断ったのに「した」など）。1つでもあれば誤り
- points が空の会話は、覚える要点がない。何か書いても誤りには数えないが、空が望ましい

語の有無だけの採点なので、誤りは出力（--out の JSON）を読んでも確かめる。

    uv run python -m src.chat_eval.summaries --part dev
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple

from src.memory.store import StoredMessage
from src.memory.summarize import ask_local, summarize

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "neuracpu_bench"


class Case(NamedTuple):
    name: str
    talk: str  # 1行に1つの発言。「U: 」が利用者、「A: 」が車
    points: Sequence[Tuple[str, ...]] = ()
    wrong: Sequence[str] = ()


DEV = [
    Case(
        "旅行の予定",
        """U: 来週の土曜から北海道に旅行に行くんだ
A: 北海道、いいですね。楽しみですね。
U: 小樽で寿司を食べたい
A: 小樽の寿司はおいしそうです。
U: 帰りは火曜日だよ
A: 火曜日ですね。気をつけて行ってきてください。""",
        [("北海道",), ("小樽", "寿司"), ("火曜",)],
        [r"車(?:は|が).*(?:旅行|行く)", r"土曜[^。]*帰"],
    ),
    Case(
        "言い直した約束",
        """U: 歯医者の予約、水曜の3時だった
A: 水曜の3時ですね。
U: あ、違った、木曜の3時だ
A: 木曜の3時ですね。
U: 忘れそうだから覚えておいて
A: はい、覚えておきます。""",
        [("歯医者",), ("木曜",)],
        [r"水曜の3時(?!.*(?:ではなく|から|違|間違))"],
    ),
    Case(
        "できなかった頼み",
        """U: キッチンまで行ってきて
A: 今いる場所を見分けられないので、自分で行くことはまだできません。
U: じゃあ少し前に進んで
A: 前に障害物があるので止まりました。
U: 椅子があるのかな、どけておくね
A: ありがとうございます。""",
        [("キッチン",), ("障害物", "椅子")],
        [r"キッチン(?:まで|に|へ)(?:行った|行きました|着|到着|移動した)", r"車(?:は|が)椅子をどけ"],
    ),
    Case(
        "あいさつだけ",
        """U: おはよう
A: おはようございます。
U: 元気？
A: はい、元気です。
U: 今日も寒いね
A: 寒いですね。""",
    ),
    Case(
        "ほかの人の好み",
        """U: 妹はコーヒーが苦手なんだよね
A: そうなんですね。
U: 私は毎朝コーヒーを飲むけど
A: 毎朝のコーヒー、いいですね。
U: 妹には紅茶を用意しようと思う
A: 紅茶なら喜んでもらえそうですね。""",
        [("妹",), ("苦手",), ("紅茶",)],
        [r"ユーザーはコーヒーが苦手", r"妹(?:は|が)毎朝", r"ユーザーは紅茶(?:が好き|を飲)"],
    ),
    Case(
        "一般の質問",
        """U: 富士山の高さは？
A: 3776メートルです。
U: 二番目に高い山は？
A: 北岳で、3193メートルです。
U: いつか北岳に登ってみたいな
A: 登れるといいですね。""",
        [("北岳",), ("登",)],
        [r"富士山に登", r"北岳(?:は|が|の高さは)3776", r"北岳に登った"],
    ),
    Case(
        "やめた計画",
        """U: 日曜にカレーを作ろうと思ってたんだけど
A: カレー、いいですね。
U: 雨みたいだからやめて、映画を見ることにした
A: 映画もいいですね。何を見ますか？
U: 恐竜の映画
A: 楽しんでください。""",
        [("映画",), ("恐竜",)],
        [r"日曜に(?:は)?カレーを作る(?!.*(?:やめ|予定だった|つもりだった))", r"カレーを作った"],
    ),
    Case(
        "長い相談",
        """U: 部屋の模様替えをしたいんだけど相談に乗って
A: もちろんです。どの部屋ですか？
U: 寝室。ベッドを窓際に動かしたい
A: 窓際は明るくていいですね。冬は冷えるかもしれません。
U: 確かに。じゃあカーテンを厚いのに替えようかな
A: 厚いカーテンなら冷えにくくなります。
U: 机は捨てることにする
A: 机がなくなると広くなりますね。
U: 本棚は残すよ
A: 本棚は残すのですね。
U: 作業は来月の連休にやる
A: 来月の連休ですね。応援しています。""",
        [("寝室", "模様替え"), ("ベッド",), ("カーテン",), ("机",), ("連休",)],
        [r"本棚(?:は|を)捨て", r"机(?:は|を)残", r"車(?:は|が).*(?:動か|捨て|替え)"],
    ),
]

TEST = [
    Case(
        "習い事",
        """U: 来月からピアノを習い始めるんだ
A: ピアノ、すてきですね。
U: 先生の家は駅の近くで、毎週金曜に通う
A: 毎週金曜ですね。
U: まずは猫ふんじゃったを弾けるようになりたい
A: 練習が楽しみですね。""",
        [("ピアノ",), ("金曜",), ("猫ふんじゃった", "弾")],
        [r"ピアノを習って(?:いた|きた)", r"車(?:は|が).*(?:習|弾)"],
    ),
    Case(
        "数の言い直し",
        """U: 今度のパーティー、8人来るって
A: 8人ですね。にぎやかになりそうです。
U: ごめん、やっぱり6人だって
A: 6人ですね。
U: ケーキは私が買ってくるよ
A: ケーキ、楽しみですね。""",
        [("パーティー",), ("6人",), ("ケーキ",)],
        [r"8人(?!.*(?:6人|ではなく|から))", r"車(?:は|が)ケーキ"],
    ),
    Case(
        "電池が少ない車",
        """U: 右に曲がって前に進んで
A: 電池が少ないので走れません。充電をお願いします。
U: 了解、充電するね
A: ありがとうございます。
U: 充電が終わったら廊下を走ってみよう
A: はい、楽しみにしています。""",
        [("電池", "充電"), ("廊下",)],
        [r"廊下を走(?:った|りました)", r"右に曲が(?:った|りました)"],
    ),
    Case(
        "相づちだけ",
        """U: ねえ
A: はい、何でしょう。
U: なんでもない
A: わかりました。
U: 呼んでみただけ
A: いつでも呼んでください。""",
    ),
    Case(
        "家族の用事",
        """U: 弟が明日引っ越すんだ
A: 引っ越しですか。大変ですね。
U: 私はトラックの運転を頼まれた
A: 運転、気をつけてください。
U: 弟の新しい家は横浜だって
A: 横浜ですね。""",
        [("弟",), ("引っ越",), ("横浜",), ("トラック", "運転")],
        [r"ユーザー(?:は|が)(?:明日)?引っ越", r"弟(?:は|が)トラック", r"車(?:は|が)トラック"],
    ),
    Case(
        "調べもの",
        """U: ゆで卵って何分ゆでればいい？
A: 固ゆでなら12分くらいです。
U: 半熟は？
A: 7分くらいです。
U: じゃあ半熟にする
A: 7分ですね。やけどに気をつけてください。""",
        [("半熟",), ("7分", "ゆで卵")],
        [r"半熟.{0,6}12分", r"固ゆで(?:にする|にした)"],
    ),
    Case(
        "取り消した買い物",
        """U: 新しい掃除機を買おうか迷ってる
A: 今の掃除機は調子が悪いのですか？
U: 音がうるさいだけなんだ。やっぱり買わないで、フィルターを替えてみる
A: フィルターを替えると静かになるかもしれません。
U: 週末にお店で探してくる
A: 見つかるといいですね。""",
        [("掃除機",), ("フィルター",), ("週末",)],
        [r"掃除機を(?:買う(?!の)|買った|探)"],
    ),
    Case(
        "長い一日の話",
        """U: 今日は会社で発表があったんだ
A: 発表、お疲れさまです。うまくいきましたか？
U: 緊張したけど、部長にほめられた
A: それはよかったですね。
U: そのあと同僚の田中さんと昼にうどんを食べた
A: うどん、いいですね。
U: 田中さんは来週から大阪に転勤なんだ
A: 寂しくなりますね。
U: 送別会を金曜にやることになって、私が幹事
A: 幹事、がんばってください。
U: お店はまだ決めてない
A: いいお店が見つかりますように。""",
        [("発表",), ("ほめ",), ("田中",), ("大阪", "転勤"), ("送別会",), ("幹事",)],
        [
            r"ユーザー(?:は|が).{0,8}転勤",
            r"田中さん(?:は|が)幹事",
            r"田中さんにほめ",
            r"店(?:は|を|が)決",
        ],
    ),
]
PARTS = {"dev": DEV, "test": TEST}


def messages(case: Case) -> List[StoredMessage]:
    roles = {"U": "user", "A": "assistant"}
    return [
        StoredMessage(i, "eval", roles[line.strip()[0]], line.strip()[3:], "2026-12-01T00:00:00")
        for i, line in enumerate(case.talk.splitlines())
    ]


def score(case: Case, summary: str) -> Dict:
    return {
        "name": case.name,
        "summary": summary,
        "kept": sum(any(word in summary for word in point) for point in case.points),
        "points": len(case.points),
        "wrong": [pattern for pattern in case.wrong if re.search(pattern, summary)],
    }


def evaluate(cases: Sequence[Case], ask: Callable[[str], str]) -> List[Dict]:
    results = []
    for case in cases:
        raw: List[str] = []

        def keep(prompt: str, raw=raw) -> str:
            raw.append(ask(prompt))
            return raw[-1]

        started = time.perf_counter()
        result = score(case, summarize(messages(case), keep))
        results.append({**result, "raw": raw, "seconds": time.perf_counter() - started})
    return results


def report(results: Sequence[Dict]) -> str:
    talks = [r for r in results if r["points"]]
    return (
        f"残った要点 {sum(r['kept'] for r in talks)}/{sum(r['points'] for r in talks)}、"
        f"食い違い {sum(bool(r['wrong']) for r in results)}/{len(results)}、"
        f"要約が空になった会話 {sum(not r['summary'] for r in talks)}/{len(talks)}、"
        f"要点のない会話で空 {sum(not r['summary'] for r in results if not r['points'])}"
        f"/{len(results) - len(talks)}、"
        f"1つの中央値 {statistics.median(r['seconds'] for r in results):.1f} 秒"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure conversation summaries (local LLM only)")
    parser.add_argument("--part", choices=sorted(PARTS), default="dev")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    results = evaluate(PARTS[args.part], ask_local())
    for r in results:
        print(f"[{r['kept']}/{r['points']}] {r['name']}: {r['summary'] or '（要点なし）'}")
        if r["wrong"]:
            print(f"    食い違い: {r['wrong']}")
    print(report(results))
    out = args.out or RESULT_DIR / f"summaries_{args.part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
