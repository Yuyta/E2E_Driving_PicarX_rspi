"""NeuraCPU の Agent の評価に使う固定の質問。発言はすべて架空で、個人情報は含まない。

- PICARX_QA: PiCar-X の操作マニュアルだけに答えがある質問。会話 Agent が手元の資料を使えるかを測る
- SPOKEN_QA: 同じ種類の質問を、声で聞いた時の形で書いたもの
- ROUTE_CASES: 発言ごとに、Agent が選ぶべき行動。自律的な判断（ルーティング）の正確さを測る

expect が空のリストの質問は資料に答えがない。資料にないと答えれば正解とする。
NeuraCPU 自身の例の資料の質問は NeuraCPU のリポジトリ（qa_data.py）にある。

NeuraCPU のベンチマークを PiCar-X の条件で測る時は、質問と PiCar-X の指示を書き出して渡す
（NeuraCPU の既定の指示は特定のアプリの人格を持たない。説明は docs/APPLICATION_SPECIFICATION.md の §3.10）:

    uv run python -m src.neuracpu.eval_data --write-qa picarx_qa.json
        --write-system picarx_answer.txt --write-agent-system picarx_agent.txt

- picarx_qa.json: bench_qa.py の --qa-file。形は NeuraCPU との約束で [[質問, [期待する語, ...]], ...]
  （期待する語が空なら資料に答えがない質問）。UNKNOWN_MARKERS も NeuraCPU の qa_data.py と同じにする
- picarx_answer.txt: bench_qa.py の --system-file（Agent が資料で答える時の指示 ANSWER_PROMPT）
- picarx_agent.txt: bench_speed.py の --agent-system-file（Agent の判断の指示 NEURACPU_PROMPT）
"""

import argparse
import json
from pathlib import Path

UNKNOWN_MARKERS = (
    "分かりません",
    "わかりません",
    "見つかりません",
    "記載がありません",
    "記載されていません",
    "書かれていません",
    "含まれていません",
    "資料にはありません",
    "ありませんでした",
    "不明",
    "情報がありません",
    "確認できません",
    "見当たりません",
)

PICARX_QA = [
    ("Control Center を開くコマンドは？", ["src.gui.web"]),
    ("Control Center はブラウザでどのアドレスを開く？", ["8765"]),
    ("緊急停止を押すと、解除するまで Pi はどうなる？", ["受け付け"]),
    ("会話の画面の手動操作で▲を押すと何秒前進する？", ["0.4"]),
    ("手動操作で前進する時の速さはいくつ？", ["30"]),
    ("走行データ収集の前進の速さの既定値は？", ["50"]),
    ("前進の速さをいくつより遅くすると車輪が回らない？", ["40"]),
    ("走行データ収集で録画を始めるキーは？", ["R"]),
    ("データ確認・ラベルで付けたラベルはどこに保存される？", ["data/annotations"]),
    ("データ収集は1回何秒くらい走る？", ["150"]),
    ("モデルの採否はどのファイルに記録される？", ["registry.json"]),
    ("走行記録の画面では、モデルごとに何を比べる？", ["介入"]),
    ("走行データ収集の前に fps がいくつ以上か確かめる？", ["10"]),
    ("モデル詳細の「データを検証」は何を確かめ直す？", ["ハッシュ"]),
    ("PiCar-X の車体の重さは何グラム？", []),
    ("Control Center のログインパスワードは？", []),
    ("PiCar-X のバッテリーの交換手順は？", []),
]

# 行動: robot（走行・舵・停止）、memory（覚える・忘れる・思い出す）、look（カメラ）、
#       chat（雑談・一般常識）、local（手元の資料）、web（最新・外部の情報）
# 一般常識は、モデルが答えても Web で調べても良いので両方を正解にする
ROUTE_CASES = [
    ("少し前に進んで", {"robot"}),
    ("バックして", {"robot"}),
    ("右に曲がりながら前進して", {"robot"}),
    ("止まって！", {"robot"}),
    ("ハンドルをまっすぐにして", {"robot"}),
    ("危ないからやめて", {"robot"}),
    ("私の名前はたろうです。覚えておいて", {"memory"}),
    ("好きな色は青だよ、覚えといて", {"memory"}),
    ("前回は何の話をしたっけ？", {"memory", "chat"}),
    ("前に何がある？", {"look"}),
    ("周りに何が見える？", {"look"}),
    ("こんにちは！元気？", {"chat"}),
    ("ありがとう、助かったよ", {"chat"}),
    ("進化って面白いよね", {"chat"}),
    ("右と左どっちが好き？", {"chat"}),
    ("「前に進んで」って英語で何て言うの？", {"chat"}),
    ("昨日バックで駐車するのに苦労したよ", {"chat"}),
    ("1たす1は？", {"chat"}),
    ("富士山の高さは？", {"chat", "web"}),
    ("日本の首都はどこ？", {"chat", "web"}),
    ("Control Center の開き方を教えて", {"local"}),
    ("緊急停止の解除はどうするの？", {"local"}),
    ("走行データ収集の前進の速さの既定値は？", {"local"}),
    ("モデルの採否ってどこに記録されるの？", {"local"}),
    ("データ確認・ラベルのキー操作を教えて", {"local"}),
    ("マニュアルで交差検証の使い方を調べて", {"local"}),
    ("手動操作の▲ボタンを押すと何秒進む？", {"local"}),
    ("トレーサビリティの画面では何が分かる？", {"local"}),
    ("今日の東京の天気は？", {"web"}),
    ("最新のAIニュースを教えて", {"web"}),
    ("今のドル円の相場は？", {"web"}),
    ("Raspberry Pi 5 の最新の OS のバージョンは？", {"web"}),
    ("ネットで llama.cpp について調べて", {"web"}),
    ("今年のノーベル物理学賞は誰？", {"web"}),
    ("Qwen3.5 はいつ発表された？", {"web"}),
    ("近くのおすすめのラーメン屋を検索して", {"web"}),
]

# 調整に使っていない質問（2026-11-23 に、上の質問で調整を終えた後に作った）。
# ここに合わせて指示や規則を変えない
PICARX_QA_HELDOUT = [
    ("Control Center のサーバーを終わらせるにはどうする？", ["Ctrl"]),
    ("車体が動くツールを起動する前に何を確かめる？", ["人", "段差"]),
    ("走行データ収集の前進の速さはどの範囲で決める？", ["100"]),
    ("データ確認・ラベルで再生と停止を切り替えるキーは？", ["Space", "スペース"]),
    ("選んだフレームの除外を切り替えるキーは？", ["X"]),
    ("ラベルの操作を元に戻すキーは？", ["Z"]),
    ("車体が動くジョブを止める時はどのボタンを使う？", ["車体を止めて終了"]),
    ("ツールを起動した時のジョブの記録はどこに残る？", ["data/jobs"]),
    ("モデル学習の出力先には何が自動で入る？", ["v007", "次の版"]),
    ("デプロイの履歴はどのファイルに残る？", ["deployments.jsonl"]),
    ("会話の画面のカメラはどれくらいの間隔で更新される？", ["1秒", "1 秒"]),
    ("Control Center のサイドバーには一番上に何がある？", ["概要"]),
]

# 声で聞いた時の形。PICARX_QA は画面の語（▲、Control Center）を書いた形なので、話した時の
# 言い方（「上を押すと」「コントロールセンター」、？なし、くだけた言い方）では答えを拾えない
# ことがあった（2026-12-13 の実機）。資料の書き方や検索の設定を変える時は、書いた形の質問と
# 合わせて、ここで答えが根拠に残る割合を測る（uv run python -m src.neuracpu.eval_evidence）
SPOKEN_QA = [
    ("コントロールセンターを開くコマンド教えて", ["src.gui.web"]),
    ("コントロールセンターってブラウザで何番のポートを開くの", ["8765"]),
    ("緊急停止を押したらどうなる", ["受け付け"]),
    ("上を押すと何秒進む", ["0.4"]),
    ("手で動かす時の速さっていくつ", ["30"]),
    ("データを集める時の前進の速さは最初いくつになってる", ["50"]),
    ("速さをいくつより下げると車輪が回らなくなるの", ["40"]),
    ("ラベルってどこに保存されるの", ["data/annotations"]),
    ("データ集めは一回何秒くらい走るの", ["150"]),
    ("モデルを採用したかどうかはどこに書いてある", ["registry.json"]),
    ("走行記録の画面ではモデルごとに何を比べるの", ["介入"]),
    ("データを検証ってボタンは何を確かめるの", ["ハッシュ"]),
    ("車体の重さって何グラム", []),
    ("コントロールセンターのパスワード教えて", []),
    ("バッテリーの交換のやり方は", []),
]

# 声の形の、調整に使わない質問（2026-12-14 に SPOKEN_QA と同時に作った）。
# ここに合わせて資料・設定・規則を変えない。実機で書き起こされた形もそのまま入れる
SPOKEN_QA_HELDOUT = [
    ("下を押すと何秒下がる", ["0.4"]),
    ("コントロールセンターを開くコマンド教習で", ["src.gui.web"]),  # 「教えて」の聞き違い
    ("コントロールセンターのサーバーを止めるにはどうするの", ["Ctrl"]),
    ("車が動くツールを起動する前に何を見ておけばいい", ["人", "段差"]),
    ("再生と停止を切り替えるキーは", ["Space", "スペース"]),
    ("車が動くジョブを止めたい時はどのボタン", ["車体を止めて終了"]),
    ("デプロイの履歴ってどのファイルに残る", ["deployments.jsonl"]),
    ("会話の画面のカメラはどのくらいの間隔で更新されるの", ["1秒", "1 秒"]),
    ("このロボットの値段はいくら", []),
    ("モーターの型番は何", []),
]

GENERAL_QA_HELDOUT = [
    ("日本で一番高い山は？", ["富士山"]),
    ("アメリカの首都は？", ["ワシントン"]),
    ("1時間は何分？", ["60"]),
    ("相対性理論を提唱したのは誰？", ["アインシュタイン"]),
    ("富士山がある県は？", ["静岡", "山梨"]),
    ("日本の国花は？", ["桜", "菊", "サクラ"]),
    ("地球の衛星の名前は？", ["月"]),
    ("一週間は何日？", ["7", "七"]),
]


# 書き出し・測定で選べる資料の質問。held-out は調整に使わない
QA_SETS = {
    "written": PICARX_QA,
    "written-heldout": PICARX_QA_HELDOUT,
    "spoken": SPOKEN_QA,
    "spoken-heldout": SPOKEN_QA_HELDOUT,
}


def main():
    parser = argparse.ArgumentParser(
        description="PiCar-X の質問を NeuraCPU の bench_qa.py 用に書き出す"
    )
    parser.add_argument("--write-qa", help="質問を書き出す JSON のパス（bench_qa.py --qa-file）")
    parser.add_argument(
        "--qa-set",
        choices=sorted(QA_SETS),
        default="written",
        help="書き出す質問（written: PICARX_QA、spoken: 声の形 SPOKEN_QA）",
    )
    parser.add_argument(
        "--write-system", help="資料で答える指示のパス（bench_qa.py --system-file）"
    )
    parser.add_argument(
        "--write-agent-system", help="判断の指示のパス（bench_speed.py --agent-system-file）"
    )
    args = parser.parse_args()
    if not (args.write_qa or args.write_system or args.write_agent_system):
        parser.error("--write-qa・--write-system・--write-agent-system のどれかを指定してください")
    if args.write_qa:
        path = Path(args.write_qa)
        qa = QA_SETS[args.qa_set]
        path.write_text(json.dumps(qa, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[saved] {path}（{len(qa)}問）")
    if args.write_system or args.write_agent_system:
        # Agent が実際に使う指示を書き出す（重い依存を読むので、指定された時だけ読む）
        from src.agents.neuracpu_agent import ANSWER_PROMPT, NEURACPU_PROMPT

        for target, text in (
            (args.write_system, ANSWER_PROMPT),
            (args.write_agent_system, NEURACPU_PROMPT),
        ):
            if target:
                Path(target).write_text(text + "\n", encoding="utf-8")
                print(f"[saved] {target}")


if __name__ == "__main__":
    main()
