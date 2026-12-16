"""統合チャットが、記録の値の質問に LLM を通さず答えられるか（operator_chat/exact.py）を測る質問。

    uv run python -m src.neuracpu.eval_records

ANSWER は、今の記録から期待する話題。NOT_EXACT は、値だけでは答えにならない質問で、LLM に任せる。
どちらも exact.py を書く前に書いて固定した（2026-12-16）。外した質問に合わせて直した時は、新しい組を作る。
"""

import sys

ANSWER = (
    ("いまセッションはいくつたまってる？", "sessions"),
    ("データのフレーム数を教えて", "frames"),
    ("走行記録って全部で何件あるの？", "runs"),
    ("一番新しいモデルはどれ？", "latest"),
    ("有効になっているモデルはいくつ？", "usable"),
    ("今 Pi に入っているモデルは何？", "deployed"),
    ("最後に Pi へデプロイしたのはいつだっけ？", "deployed"),
    ("現在の車体の版を教えて", "body"),
    ("右へ避ける試験の合格率はいくつ？", "gate"),
    ("最新モデルのゲート試験の結果は？", "gate"),
    ("v006 の舵角の誤差はどれくらい？", "error"),
    ("10分あたりの介入の回数は？", "human"),
    ("v006 の苦手な動きはどっち？", "weak"),
    ("いま注意した方がいいことは？", "attention"),
    ("モデルは全部で何個ある？", "models"),
    ("学習に使っていないセッションは何個？", "unused"),
    ("安全停止は合計で何回あった？", "safety"),
    ("v006 は何セッションで学習した？", "trained"),
)
NOT_EXACT = (
    "セッションを増やすにはどうすればいい？",
    "フレームを除外する方法は？",
    "走行記録の画面はどこ？",
    "最新のモデルを Pi に配っていい？",
    "モデルを有効にする条件は？",
    "Pi のモデルを前の版に戻すには？",
    "車体の版を新しく登録する手順は？",
    "右へ避ける合格率が低いのはなぜ？",
    "ゲート試験の合格の条件は？",
    "舵角の誤差はどうやって計算してる？",
    "介入の回数を減らすには何をすればいい？",
    "苦手な動きを直すにはどんなデータが要る？",
    "注意の表示を消すには？",
    "v005 の誤差はいくつ？",
    "11月15日の走行で介入は何回あった？",
    "v006 と v005 を比べて",
    "b2 の時のセッションはいくつ？",
    "安全停止は何センチで起きる？",
    "一番長く走れた記録はどれ？",
    "セッションって何？",
)


def main() -> None:
    from src.facts.overview import Overview
    from src.facts.shared_view import shared_view
    from src.operator_chat.exact import exact_answer

    sys.stdout.reconfigure(errors="replace")
    view = shared_view(Overview().read())
    right = 0
    for text, topic in ANSWER:
        found = exact_answer(text, view)
        right += bool(found) and found.topic == topic
        if not found or found.topic != topic:
            print(f"  期待 {topic}、結果 {found.topic if found else 'LLM に任せた'}: {text}")
    wrong = [(text, exact_answer(text, view)) for text in NOT_EXACT]
    wrong = [(text, found) for text, found in wrong if found]
    for text, found in wrong:
        print(f"  任せるはずが答えた（{found.topic}）: {text} -> {found.text}")
    print(f"即答できた {right}/{len(ANSWER)}、誤って即答した {len(wrong)}/{len(NOT_EXACT)}")


if __name__ == "__main__":
    main()
