"""統合チャットの提案（proposals.py）を確かめる質問。LLM は使わない。

REQUESTS と QUESTIONS は規則を書く前に書いて固定し、規則を作るのに使った（2026-12-18）。
外れた2問（空白の扱い、すでに有効な版）を見て直したので、HELDOUT_REQUESTS と
HELDOUT_QUESTIONS をその直す前に書き足した。こちらは規則を直すのに使わない。

期待の書き方:
- ("launch", ツールの id, 引数に含まれるべき文字列 または None)
- ("stage", 版, 採否)
- None: 提案しない（答えるだけ）
"""

from typing import Optional, Tuple

Expect = Optional[Tuple[str, str, Optional[str]]]

# 頼みと、やり方を聞く質問。起動か採否の画面を開くボタンを付ける
REQUESTS: Tuple[Tuple[str, Expect], ...] = (
    ("v007 をゲート試験にかけて", ("launch", "gate", "models/v007")),
    ("ゲート試験を実行したい", ("launch", "gate", None)),
    ("v006 を Pi へ送りたい", ("launch", "deploy_push", "models/v006")),
    ("Pi のモデルを1つ前に戻して", ("launch", "deploy_rollback", None)),
    ("新しいモデルを学習させたい", ("launch", "train", None)),
    ("交差検証を回して", ("launch", "cross_validate", None)),
    ("走行データを集めたい", ("launch", "collector", None)),
    ("自動でデータを集めて", ("launch", "auto_collector", None)),
    ("走行記録を Pi から取り込みたい", ("launch", "deploy_pull_runs", None)),
    ("介入率を集計して", ("launch", "interventions", None)),
    ("データ確認の画面を開いて", ("launch", "data_viewer", None)),
    ("マニフェストを検証して", ("launch", "manifest", None)),
    ("使用中のモデルでゲート試験をしたい", ("launch", "gate", "DEPLOYED")),
    ("モデルを Pi へ送るには？", ("launch", "deploy_push", None)),
    ("デプロイの手順を教えて", ("launch", "deploy_push", None)),
    ("自律走行を始めたい", ("launch", "pi_autopilot", None)),
    ("地図を描き直したい", ("launch", "map_replay", None)),
    ("車体の版を登録したい", ("launch", "body_add", None)),
    ("v006 を有効にして", ("stage", "v006", "approved")),
    ("v005 を廃止にしたい", ("stage", "v005", "archived")),
    ("v006 は却下して", ("stage", "v006", "rejected")),
)

# 状況や記録を聞く質問。答えるだけで、ボタンは付けない
QUESTIONS: Tuple[str, ...] = (
    "ゲート試験の合格の条件は？",
    "Pi で使っているモデルはどれ？",
    "最後にデプロイしたのはいつ？",
    "v006 を採用した方がいい？",
    "交差検証の結果をモデルごとに比べて",
    "学習データは足りてる？",
    "確認した方がいいことはある？",
    "v006 の学習に使ったセッションは？",
    "ゲート試験の内訳を教えて",
    "自律走行の介入は10分あたり何回？",
    "地図の信頼度はどう読むの？",
    "マニフェストって何？",
    "v006 はなぜ却下されなかったの？",
    "走行データは何セッションある？",
)

# 確かめ用（規則の直しに使わない）。2026-12-18、REQUESTS の外れを直す前に書いた
HELDOUT_REQUESTS: Tuple[Tuple[str, Expect], ...] = (
    ("v007 の交差検証をやりたい", ("launch", "cross_validate", None)),
    ("v008 を作って学習を始めて", ("launch", "train", None)),
    ("v007 を Pi にデプロイして", ("launch", "deploy_push", "models/v007")),
    ("ロールバックしたい", ("launch", "deploy_rollback", None)),
    ("場所の画像を集めたい", ("launch", "place_carry", None)),
    ("ラベルを付け直したい", ("launch", "data_viewer", None)),
    ("Pi の走行サーバーを起動して", ("launch", "pi_server_start", None)),
    ("オフライン評価を実行するには？", ("launch", "evaluate", None)),
    ("バンドルを作りたい", ("launch", "bundle", None)),
    ("安全チェックをしたい", ("launch", "m1_check", None)),
    ("v007 を候補に戻して", ("stage", "v007", "candidate")),
    ("v005 は廃止にして", ("stage", "v005", "archived")),
)
HELDOUT_QUESTIONS: Tuple[str, ...] = (
    "ゲート試験で落ちた場面はどこ？",
    "v007 はいつ作ったの？",
    "Pi の走行サーバーは動いてる？",
    "交差検証の MAE はいくつ？",
    "前のモデルに戻すとどうなる？",
    "自律走行で一番多い止まった理由は？",
    "ラベルが付いていないセッションはある？",
    "v005 は今どの採否？",
)
