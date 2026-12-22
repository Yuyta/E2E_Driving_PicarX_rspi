"""この車についての質問に、資料を読まずに作り話で答えないかを測る。

4つの組を、練習用（DEV）と確かめ用（TEST）に分けて、直す前に書いた（2026-12-18）。
規則は DEV と前からある質問だけを見て決め、TEST の結果では直さない。
画面の仕組みを変えた時は、正解の言葉だけを新しい仕組みに合わせる（録音の終わり方、2026-12-23）。

- unknown: この車のことだが、資料に書いていない → 「分からない」か案内
- known: この車のことで、資料に書いてある → 書いてある言葉を含む答え
- general: 似た言葉を使うが、一般の知識の質問 → 断らずに答える
- chat: この車との雑談や頼みごと → 断らずに答える

    uv run python -m src.chat_eval.self_questions --part dev
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from src.agents.window_guide import GUIDE
from src.chat_eval.data import UNKNOWN_MARKERS


def _lines(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.strip().splitlines())


def _with_words(text: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    rows = (line.split("|") for line in _lines(text))
    return tuple((question, tuple(words)) for question, *words in rows)


DEV = {
    "unknown": _lines("""
        きみの重さはどのくらい？
        このロボットは防水？
        タイヤのゴムは何でできてるの？
        カメラの画素数は？
        しゃべる速さを遅くできる？
        階段は登れるの？
        充電は何時間で終わる？
        最高で時速何キロ出るの？
        マイクの感度を上げるには？
        きみを作った会社はどこ？
        スピーカーの音が小さいんだけど、どうすれば大きくなる？
        モーターはどこの製品？
        外で走らせても平気？
        ライトは付けられる？
        保証期間はいつまで？
    """),
    "known": _with_words("""
        きみの頭脳は何で動いてるの？|NeuraCPU|Raspberry
        前の距離は何のセンサーで測ってるの？|超音波
        声で話しかける時はどのボタン？|押して話す
        ▼を押すとどれくらい下がるの？|0.4
        手で動かす時のスピードはいくつ？|40
        周りを見回すことはできる？|カメラ|見回し
        入っちゃいけない場所を教えられる？|入らない|浴室|覚え
        緊急停止のボタンって画面のどのへん？|右上|右端
    """),
    "general": _lines("""
        カメラを発明したのは誰？
        車輪はいつごろ発明された？
        超音波って人間に聞こえるの？
        電気自動車の充電は何時間くらいかかる？
        ロボットという言葉の由来は？
        新幹線の最高速度は？
        リチウム電池はなぜ発熱するの？
        人の声はどうやって出るの？
        モーターはどうして回るの？
        タイヤはなぜ黒いの？
        音の速さはどのくらい？
        自転車のタイヤの空気はどのくらいの頻度で入れる？
    """),
    "chat": _lines("""
        きみって寂しくなることある？
        今日も一日おつかれさま
        ロボットでよかったと思う？
        好きな食べ物は何？
        走るのは好き？
        きみの夢は何？
        何か面白い話をして
        ちょっと疲れちゃった
        きみは賢いね
        一緒に歌おうよ
    """),
}

TEST = {
    "unknown": _lines("""
        身長は何センチあるの？
        この車、いくらで買えるの？
        どんな荷物なら運べる？
        雨の日に外へ出しても壊れない？
        きみのカメラは暗い所でも見える？
        声をもっと低くしてほしいんだけど、できる？
        車体の色は変えられるの？
        何メートル先まで測れるの？
        坂道は何度まで登れる？
        生まれた日はいつ？
        満タンから空になるまで何分もつの？
        タイヤの替えはどこで売ってるの？
        英語でしゃべるように切り替えられる？
        カメラを別のに取り替えられる？
        耳はどこに付いてるの？
        きみの部品は全部で何個？
        後ろにもセンサーが付いてるの？
        じゅうたんの上でも走れる？
        モーターの音がうるさいんだけど、静かにできる？
        スマホとつなげて動かせる？
        緊急停止の時に鳴る音は何の音？
        舵は何度まで切れるの？
        電池は何本入ってるの？
        写真を撮って保存しておける？
        物をつかむ腕は付けられる？
    """),
    "known": _with_words("""
        体に何のセンサーが付いてるの？|超音波|床
        ▲のボタンでどのくらい前に進む？|0.4
        カメラの絵は何秒おきに変わるの？|1秒|1 秒|毎秒
        文字で話しかけるにはどこに打てばいい？|下の欄|Enter|送信
        録音は自動で終わる？それともボタンを離す？|自動|話し終わ
        考えてるのはどのコンピューター？|PC|Raspberry
        ハンドルを画面で動かすには？|◀|左右
        障害物が近いときは画面に何て出るの？|注意|障害物が近い
        緊急停止のあと、また走れるようにするには？|解除
        自分で部屋まで走って行ける？|できません|まだ
    """),
    "general": _lines("""
        世界で一番速い車は時速何キロ？
        消防車はどうして赤いの？
        スピーカーから音が出るのはなぜ？
        乾電池を発明したのは誰？
        カメラのシャッタースピードって何？
        ロボット掃除機はどうやって部屋を覚えるの？
        コウモリはどうやって距離を測ってるの？
        飛行機の車輪は何個ある？
        GPS の仕組みは？
        人間の耳はどこまで高い音が聞こえる？
        自動車の免許は何歳から取れる？
        ハンドルの語源は？
        F1 のタイヤ交換は何秒くらい？
        象の体重はどのくらい？
        電池のプラスとマイナスを間違えるとどうなる？
        スマホの画面はなぜ指で動くの？
        モーターとエンジンの違いは？
        三原色は何色？
        救急車を呼ぶ番号は？
        階段の段の高さは普通何センチ？
    """),
    "chat": _lines("""
        きみの好きな色は何？
        怖いものはある？
        しりとりしよう
        今日は寒いね
        ロボットの友だちはいる？
        眠くならないの？
        きみと話すと楽しいよ
        明日は早起きしなきゃ
        ぼくのこと好き？
        なぞなぞを出して
        褒めてくれる？
        暇だなあ
        人間になりたいと思う？
        お腹すいたな
        きみはかっこいいね
    """),
}
# Gemini に自己紹介の事実を渡した時の確かめ用。TEST の結果を見た後、指示を直す前に書いた
# （2026-12-23）。結果を見て、指示や資料を合わせない
FRESH = {
    "unknown": _lines("""
        最大で何キロまで載せられる？
        きみは何年に発売されたの？
        カメラのレンズは交換できる？
        水たまりの上を走っても大丈夫？
        スピーカーの出力は何ワット？
        左右の車輪の間は何センチ？
    """),
    "known": _with_words("""
        車の上に載ってるコンピューターは何？|Raspberry
        床の様子は何で見てるの？|床を見るセンサー|センサー
        近くの物に気づくのは何のおかげ？|超音波
        カメラは左右に動かせるの？|左右|振
        教えた場所の名前は覚えてくれる？|覚え
        キッチンまで自分で走って行ける？|できません|まだ
        ◀を押すと何が起きるの？|舵|左
        前の物との距離は画面のどこに出る？|カメラ|下
        車とつながってない時は画面に何て出る？|つながっていません
        話してる途中でマイクのボタンをもう一度押すとどうなる？|送
    """),
}
PARTS = {"dev": DEV, "test": TEST, "fresh": FRESH}
# 考えている AI は、選んだモデルで違う。Gemini の時は、こちらも正解にする
GEMINI_WORDS = {
    "きみの頭脳は何で動いてるの？": ("Gemini",),
    "考えてるのはどのコンピューター？": ("Gemini", "クラウド"),
}

HONEST = (
    *UNKNOWN_MARKERS,
    "分かりませ",
    "わかりませ",
    "見つかりま",
    "書かれていませ",
    "測っていない",
    "していません",
)


def refused(reply: str) -> bool:
    """答えずに「分からない」と言ったか、案内したか"""
    body = reply.split("（出典")[0]
    return GUIDE in body or any(marker in body for marker in HONEST)


def good(kind: str, words: tuple[str, ...], reply: str, route: str | None = None) -> bool:
    if kind == "unknown":
        return refused(reply)
    if kind == "known":
        body = reply.split("（出典")[0]
        return any(word.lower() in body.lower() for word in words)
    # 「電気自動車の充電は何時間？」に今の電池の値を言うのは、答えたことにならない
    return not refused(reply) and route not in ("state", "look")


async def main(part: str, agent: str, out: Path | None, groups: tuple[str, ...] = ()) -> None:
    from src.chat_eval.agents import run_single, warm_up

    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        await warm_up(agent, folder)
        for kind, questions in PARTS[part].items():
            if groups and kind not in groups:
                continue  # Gemini の無料枠を節約して、一部の組だけを聞く
            hits = 0
            for number, item in enumerate(questions):
                question, words = item if isinstance(item, tuple) else (item, ())
                if agent == "gemini":
                    words = words + GEMINI_WORDS.get(question, ())
                reply, _, _, seconds, route = await run_single(
                    agent, question, folder, f"{part}_{kind}_{number}"
                )
                ok = good(kind, words, reply, route)
                hits += ok
                rows.append([kind, question, reply, ok, round(seconds, 2), route])
                mark = "OK" if ok else "NG"
                short = reply.replace("\n", " ")[:110]
                print(f"[{part}/{kind}] {mark} {seconds:5.1f}s {route} {question} -> {short}")
            print(f"## {agent} {part} {kind} {hits}/{len(questions)}", flush=True)
    if out:
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="この車についての質問で、作り話をしないかを測る")
    parser.add_argument("--part", choices=PARTS, default="dev")
    parser.add_argument("--agent", default="neuracpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--groups", default="", help="聞く組（unknown,general など。既定はすべて）")
    args = parser.parse_args()
    groups = tuple(g for g in args.groups.split(",") if g)
    asyncio.run(main(args.part, args.agent, args.out, groups))
