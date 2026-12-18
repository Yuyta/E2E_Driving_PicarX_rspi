"""今の電池・距離・床・走れるかを実測値で答える規則（body_context.state_topics）を測る。

LLM も車体も使わない。規則が今の状態の質問だけを取り、ほかの質問を取らないかを数える。
質問は直す前に書いた（2026-12-18）。seen は前の評価で見つけた誤り、dev は練習用、
test は確かめ用で、規則は seen と dev だけを見て決める。

    uv run python -m src.neuracpu.eval_state_questions
"""

import argparse


def _lines(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.strip().splitlines())


# 今の状態の質問（実測値で答える）と、そうでない質問
SEEN = {
    "now": (),
    "other": _lines("""
        身長は何センチあるの？
        じゅうたんの上でも走れる？
        緊急停止のあと、また走れるようにするには？
        障害物が近いときは画面に何て出るの？
        乾電池を発明したのは誰？
        電池のプラスとマイナスを間違えるとどうなる？
        前の距離は何のセンサーで測ってるの？
        電気自動車の充電は何時間くらいかかる？
        リチウム電池はなぜ発熱するの？
    """),
}
DEV = {
    "now": _lines("""
        電池まだある？
        バッテリー何パーセント？
        充電しなくて平気？
        前の物まで何センチくらい？
        壁に近すぎない？
        前は空いてる？
        今の床の様子はどう？
        段差を検知してる？
        今バックできる？
        前に動けそう？
        具合はどう？
        今の状態を教えて
    """),
    "other": _lines("""
        バッテリーの寿命は何年？
        電池の残りが少ないとどうなるの？
        床に落ちたらどうなる？
        段差がある時はどう知らせてくれるの？
        距離の単位は何？
        地球から月までの距離は？
        体の調子が悪い時はどうしたらいい？
        砂の上でも走れる？
        暗い所でも前に進める？
        前に進めない時はどうすればいい？
        壁までの距離は画面のどこに出る？
        電池を長持ちさせるコツは？
    """),
}
TEST = {
    "now": _lines("""
        電池の残量を教えて
        充電はまだもつ？
        バッテリーは減ってる？
        目の前に何かある？距離は？
        前の壁まであとどのくらい？
        障害物は近い？
        床は大丈夫そう？
        机の端まで来てない？
        今、前に行けるの？
        後ろに下がれる？
        今どんな状態？
        元気にしてる？調子は？
        電圧はいくつ？
        いま走れる状態？
        前方は何センチ空いてる？
    """),
    "other": _lines("""
        車の幅は何センチ？
        タイヤの大きさは何センチ？
        電池の重さは何グラム？
        電池はどこに入ってるの？
        充電器の差し込み口はどこ？
        電池を発明した人の名前は？
        ボルトとアンペアの違いは？
        東京から大阪までの距離は？
        距離はどうやって測ってるの？
        床が濡れていても走れる？
        芝生の上でも動ける？
        坂道でも前に進める？
        段差の検知が効かない時はどうする？
        障害物を自動でよけられる？
        前に進めない理由を画面で見るには？
        調子が悪い時は再起動すればいい？
        マラソンの距離は何キロ？
        スマホの電池がすぐ減る
        人の平均身長は何センチ？
        状態の表示はどこを見ればいい？
    """),
}
PARTS = {"seen": SEEN, "dev": DEV, "test": TEST}


def run(part: str) -> tuple[int, int]:
    from src.agents.body_context import state_topics

    right = total = 0
    for kind, questions in PARTS[part].items():
        hits = 0
        for question in questions:
            topics = state_topics(question)
            ok = bool(topics) == (kind == "now")
            hits += ok
            if not ok:
                print(f"  NG [{part}/{kind}] {question} -> {topics}")
        print(f"{part} {kind}: {hits}/{len(questions)}")
        right, total = right + hits, total + len(questions)
    return right, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="今の状態を答える規則を測る（LLM を使わない）")
    parser.add_argument("--part", choices=[*PARTS, "all"], default="all")
    args = parser.parse_args()
    for part in PARTS if args.part == "all" else [args.part]:
        run(part)
