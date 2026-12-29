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
    ("新しい走行サーバーを Pi に入れたい", ("launch", "pi_server_install", None)),
    ("Pi の走行サーバーを新しい版に更新して", ("launch", "pi_server_install", None)),
    ("走行サーバーを前の版に戻して", ("launch", "pi_server_rollback", None)),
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


# 言い換えの組（2026-12-18 に v1 をマージした後、規則を読み直す前に書いた）。
# ツールの画面の名前を使わずに頼む。PARAPHRASE_REQUESTS で規則を直し、
# PARAPHRASE_HELDOUT は直すのに使わない（同じ時に書いた）
PARAPHRASE_REQUESTS: Tuple[Tuple[str, Expect], ...] = (
    ("v006 を Pi に入れて", ("launch", "deploy_push", "models/v006")),
    ("v005 を車に載せたい", ("launch", "deploy_push", "models/v005")),
    ("車の頭脳を v005 に載せ替えて", ("launch", "deploy_push", "models/v005")),
    ("新しいモデルを作って", ("launch", "train", None)),
    ("もう一度学習させたい", ("launch", "train", None)),
    ("v006 の合否を確かめて", ("launch", "gate", "models/v006")),
    ("v006 を試験して", ("launch", "gate", "models/v006")),
    ("車の走りを録りたい", ("launch", "collector", None)),
    ("走行データを集めたい", ("launch", "collector", None)),
    ("集めた画像を見たい", ("launch", "data_viewer", None)),
    ("Pi のモデルを元に戻して", ("launch", "deploy_rollback", None)),
    ("さっきのモデルに戻して", ("launch", "deploy_rollback", None)),
    ("Pi にどのモデルが入ってるか一覧で見たい", ("launch", "deploy_list", None)),
    ("Pi で走った記録を PC に持ってきて", ("launch", "deploy_pull_runs", None)),
    ("車にひとりで走らせて", ("launch", "pi_autopilot", None)),
    ("v006 はボツにして", ("stage", "v006", "rejected")),
    ("v005 を使うことにする", ("stage", "v005", "approved")),
    ("v005 はもう使わないのでしまって", ("stage", "v005", "archived")),
    ("Pi のサーバーを立ち上げて", ("launch", "pi_server_start", None)),
    ("車のサーバーを落として", ("launch", "pi_server_stop", None)),
)

PARAPHRASE_HELDOUT: Tuple[Tuple[str, Expect], ...] = (
    ("v005 を Pi へ送り込んで", ("launch", "deploy_push", "models/v005")),
    ("モデルを鍛え直して", ("launch", "train", None)),
    ("v006 が合格するか見て", ("launch", "gate", "models/v006")),
    ("走らせてデータを録って", ("launch", "collector", None)),
    ("前に使っていたモデルへ戻したい", ("launch", "deploy_rollback", None)),
    ("v006 は採らない", ("stage", "v006", "rejected")),
    ("走行サーバーを止めたい", ("launch", "pi_server_stop", None)),
    ("v006 で自律走行させたい", ("launch", "pi_autopilot", None)),
    ("集めたデータにラベルを付けたい", ("launch", "data_viewer", None)),
    ("車の動きを測りたい", ("launch", "m3_check", None)),
)

# 言い換えの組と同じ言葉を使うが、頼みではない質問。ボタンを付けない
PARAPHRASE_QUESTIONS: Tuple[str, ...] = (
    "Pi に入っているモデルは？",
    "v006 は試験に受かった？",
    "集めた画像は何枚ある？",
    "車のサーバーは動いてる？",
    "v005 はボツにしたっけ？",
    "前のモデルに戻したことはある？",
    "学習にどれくらい時間がかかる？",
    "自律走行は何回した？",
)
