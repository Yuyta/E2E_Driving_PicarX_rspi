# PiCar-X の文書

[English](../en/README.md)

| 文書 | 内容 |
|---|---|
| [ROADMAP.md](ROADMAP.md) | 計画、順番、完了条件、決定事項、未修正の課題 |
| [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md) | アプリ、会話 Agent、Pi の API、設定、ビルドと起動 |
| [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) | 走行と MLOps の仕様、コマンド、実機の確認手順、装備の取り付け |
| [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md) | 走りの校正と出力の合わせ方。ほかの車でも使える手順と、PiCar-X の値 |
| [CHAT_DESIGN.md](CHAT_DESIGN.md) | 会話の2つの窓口と、答えを正しく保つ仕組みの設計 |
| [agentic_ai_architecture_policy.md](agentic_ai_architecture_policy.md) | 目標の構成と判断の理由 |

## 文書を直す時の決まり

`docs/ja` と `docs/en` は、いつも同じ内容にする。

1. 片方を直したら、**同じコミットで** もう片方も直す。文書を足す、消す、名前を変える時も同じ
2. 直訳にせず、それぞれの言語で自然に読める文にする。ファイル名、節の順と番号、表の行、コード、値、リンクはそろえる
3. 画面の名前は、それぞれの言語の画面に出るとおりに書く。ロボットの言葉は日本語なので、英語の文書では「」かコードの形で原文を書き、英語の意味を添える
4. 古くなった内容は書き足さずに直す。経過は git の履歴に任せる

`python/tests/test_docs_languages.py` が、文書、節、表、コード、値、リンクの食い違いを調べる。CI は、片方の言語だけを変えた pull request を止める。文の意味が同じかは調べられないので、直した人が確かめる。

Control Center の操作マニュアルも両方の言語がある（`python/src/gui/web/static` の `manual.html` と `manual.en.html`）。これも一緒に直す。構成の違いは `python/tests/test_i18n.py` が調べる。

統合チャットは、今の仕様を `docs/ja` の仕様書から答える。
