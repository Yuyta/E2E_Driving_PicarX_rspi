# PiCar-X × NeuraCPU 統合境界の整理計画

更新日: 2026-12-13

## 目的

PiCar-X側の責務を車体・音声・会話Agentに揃え、NeuraCPU側の検索やモデル資産を内部実装に依存せず利用できるようにする。境界を固めてから非LLM高速化や音声処理の改善を進める。

NeuraCPU側の対応計画は、隣接するNeuraCPUリポジトリのINTEGRATION_PLAN.mdに記載する。

## 現状とねじれ

現在の構成では、PiCar-XのNeuraCPUClient（python/src/neuracpu/client.py）がNeuraCPUの.venvからsearch_server.pyを直接起動し、--source・--cache-file・--portで資料・索引の保存先・ポートを渡して、HTTPで検索結果を受け取る。別プロセス・HTTPの分離はよいが、プロセス起動とファイルパスに結合している。

加えて、PiCar-X側には次のNeuraCPU依存がある。

- client.pyがNeuraCPUのGGUFパスからModelfileを書き、Ollamaへモデルを登録する（ensure_ollama_model）。
- NeuraCPU形式の索引キャッシュとログをPiCar-Xのdata配下に保存する。索引ファイル名index_v3.npzは、NeuraCPUのINDEX_VERSION=3に手で合わせている。
- Agentは検索サーバーの結果に加え、is_broken_answer、ungrounded_numbers、best_sentenceで資料回答を後処理する。
- PiCar-Xのマニュアルで計測したチャンク長や関連度しきい値がNeuraCPUの検索サーバーに固定されている。
- Web検索のBRAVE_SEARCH_API_KEYはPiCar-Xの設定画面で入力し、起動時の環境変数としてNeuraCPUへ渡している。
- PiCar-Xの質問をNeuraCPUのbench_qa.pyで測るため、eval_data.py --write-qaで書き出している。

一方、次のものはPiCar-X固有の機能であり、移さない。

- 音声入力・文字起こし・読み上げ、人格、会話履歴、SQLite記憶。
- 車体状態、場所、カメラ、センサー、走行意図、安全方針、Pi Rust API。
- PiCar-Xの知識文書、操作評価、音声と実機での受け入れ条件。

モデルは2種類ある。判断と回答に使うneuracpu-qwen2.5-3b（NEURACPU_MODEL）はNeuraCPUのGGUFから登録したもので、NeuraCPUが所有する。知識の回答に使うqwen3.5:4b（NEURACPU_KNOWLEDGE_MODEL）はOllamaから取得するもので、NeuraCPUとは関係なく、この計画の移行対象ではない。

## 目標の接続図

PC上のPiCar-X Agentが会話、記憶、音声、ロボット行動をまとめる。NeuraCPUは同じPC上で独立プロセスとして資料検索と根拠抽出を提供する。Ollamaは設定済みのモデル名で呼び出す。PiCar-X PC AgentからPiのRust APIへ送るのは検証済みの操作要求だけとし、Piの安全ループとTTLを残す。

NeuraCPUとの通信はHTTPの/healthと/searchを基本とし、ローカル利用では127.0.0.1に限定する。Pi本体からNeuraCPU検索サーバーを直接呼び出さない。

PCは使う時だけ起動するので、NeuraCPUを常駐させる前提にしない。PiCar-XはNeuraCPUが定める起動コマンドを必要な時に呼び、PiCar-X所有の検索プロファイル（資料の場所・チャンク設定・しきい値）を渡す。すでに起動済みのNeuraCPUへURLだけで接続する形も選べるようにする。

## PiCar-X側の作業順

NeuraCPU側の既定値変更より先に、PiCar-Xが自分の検索設定を明示して渡す（手順2）。この順を逆にすると、NeuraCPUの既定値が変わった時点でPiCar-Xの検索品質が下がる。

### 0. 現在の動作を基準化する

- client.py、search_server.pyの起動引数と環境変数、Ollamaモデル、索引保存先、Agent後処理、評価データの依存関係を一覧化する。
- voice/text、ローカル資料、Web、状態確認、走行意図の現行評価を保存する。
- /healthと/searchの正常応答、検索失敗、NeuraCPU停止時の画面・音声・Agent挙動を記録する。

**完了条件:** 作業前後で比較する検索品質、Agent正確度、音声P50/P90、失敗時動作が揃う。

### 1. PiCar-Xの境界を固定する

- PiCar-X AgentはNeuraCPUの検索結果を利用し、会話の流れ・人格・状態・記憶・音声・行動を決める。
- python/src/neuracpu/knowledge/、操作マニュアル、PiCar-X固有の質問セットはPiCar-Xが所有する。
- 停止・走行意図・安全判定はPiCar-X側に置く。LLMからモーター値を受けず、実行判定をPi側で行う。
- NeuraCPUの検索が失敗しても、PiCar-XのGUI・音声・安全系を停止させない。
- python/src/neuracpu/はPiCar-Xのコード（クライアント、評価、知識文書）だが、名前からNeuraCPUの一部に見える。名前を変えるか（例: src/knowledge_search/）をこの手順で決める。変える場合は、import・設定の既定パス・テストを一度に直し、動作を変えない。
  - **決定（2026-12-08）: 名前は変えない。** 中身は「PiCar-XからNeuraCPUを使う部分」（呼び出し・起動・モデル登録・NeuraCPUのAgentの評価）で、名前はそれを正しく表す。設定のNEURACPU_\*、GUIの「NeuraCPU」、neuracpu_agent.pyとも揃っている。PiCar-XはNeuraCPUのモジュールを読まず、コマンドも`python -m src.neuracpu…`と`python -m neuracpu…`で区別できるので、混同は起きない。変えると17ファイル・52か所とNeuraCPUのSPEC.mdの参照を直すことになる。境界は`python/src/neuracpu/__init__.py`の説明に書いてある。

**完了条件:** PiCar-Xの各機能に担当モジュールと失敗時の振る舞いが定義される。

### 2. PiCar-Xの検索プロファイルを明示する

- 250文字チャンク、60文字重なり、PiCar-X資料で調整した検索しきい値（MIN_DENSE・MIN_SPARSE・STRONG_DENSE）を、PiCar-Xの検索プロファイル（設定ファイル）に書く。NeuraCPUのソース定数に依存させない。
- 資料の場所（NEURACPU_SOURCES）も同じプロファイルにまとめる。
- NeuraCPUが「起動時にプロファイルを受け取る」機能を用意した後（NeuraCPU計画の手順1の1段目）、PiCar-Xはそのプロファイルを渡して起動する。この時点では起動経路は現行の.venv/search_server.pyのままで、`--profile`を足すだけにする（起動経路の変更は手順3）。値は現行と同じなので、評価結果が基準値と変わらないことを確認する。
- この確認が終わったことをNeuraCPU側へ伝え、その後でNeuraCPUが自分の既定値を変える。

**完了条件:** PiCar-Xの検索設定がPiCar-Xのファイルにあり、NeuraCPUの既定値が変わってもPiCar-Xの評価が変わらない。

### 3. NeuraCPUクライアントをHTTP契約と起動コマンドへ寄せる

- NeuraCPUClientを、HTTP要求・応答を扱うクライアントと、必要な時に起動する起動管理に分ける。
- PiCar-X Agentはbase URLと検索要求だけを扱う。NeuraCPUの場所や起動方法をAgentに露出しない。
- 起動管理は、NeuraCPUが定める起動コマンド（例: `neuracpu serve --profile <PiCar-Xのプロファイル> --data-dir <保存先>`）を呼ぶ。.venv内のPythonやsearch_server.pyの場所は知らない。PiCar-Xが知るのはNEURACPU_ROOT（NeuraCPUの場所）とそのコマンドだけとする。
- すでに起動済みのNeuraCPUがあればURLへ接続するだけにする。GUIから選んだ時に自動で起動する現在の使いやすさは保つ。
- Web検索のAPIキーは、NeuraCPUの起動コマンドが決めた渡し方（環境変数またはプロファイル）で渡す。設定画面の入力欄は残してよい。
- 既存の.venv/search_server.py直接起動は、新しい起動コマンドが同じ結果を返すまで残す。
- /healthにサービス版・利用可能機能が加わっても、古いNeuraCPUと新しいPiCar-Xが互換性を判定できるようにする。
- URL未設定、起動失敗、サービス停止、タイムアウト、API版不一致を別々に扱い、検索失敗を短い利用者向けメッセージへ変換する。

**完了条件:** Agentと会話評価がNeuraCPUのコード配置を知らず、HTTP契約と起動コマンドだけで動く。NeuraCPU停止時もGUIとPi安全系が動く。

### 4. モデルと実行データの所有を分ける

- GGUFはNeuraCPUのモデルカタログが所有する。PiCar-Xのclient.pyからNEURACPU_GGUFのファイルを直接読み、Modelfileを書いてOllamaへ登録する処理を外す。
- モデルがない時は、NeuraCPUが提供するOllama登録コマンドを呼ぶか、利用者へ手順を案内する。初回に手作業なしで使える現在の使いやすさは保つ。PiCar-XはNEURACPU_MODELのような論理名とOllama URLだけを設定する。
- 推論プロバイダーやモデルの選択はPiCar-Xの設定に残す。NeuraCPUの検索APIへLLM回答生成を混ぜない。
- PiCar-Xの会話資料はPiCar-Xが所有する。索引キャッシュ・NeuraCPUサービスログはNeuraCPU実行データの保存先（--data-dir）へ移し、両リポジトリへ追跡登録しない。索引ファイル名はNeuraCPUが決め、PiCar-Xはindex_v3.npzのような名前を持たない。
- 移行中は現行モデル名を維持し、設定・モデル・履歴の初回ロード時間を測ってから旧GGUF登録処理を削除する。

**完了条件:** PiCar-Xがモデルのファイルパスや索引の形式・ファイル名を知らず、指定したモデル名と検索HTTP契約で同じ機能を使える。

### 5. Agentの回答後処理を責務ごとに整理する

| 処理 | 方針 |
|---|---|
| 根拠の検索・順位付け・字数内への抜粋 | NeuraCPU APIの責務。PiCar-Xへ重複実装しない |
| best_sentenceのような汎用選択 | NeuraCPU CLIとPiCar-X双方の中立評価で有効性を確認後、NeuraCPUへ昇格する候補 |
| unsupported number・壊れた回答の検出 | 汎用判定と「その時に何を話すか」を分ける。判定を共有する価値が実測で出るまでは現Agentに残す |
| 引用表記、短い返答、答えがない時の説明 | PiCar-Xの会話・音声方針としてPiCar-Xに残す |

- NeuraCPUの純粋関数をPiCar-Xから直接importしない。
- 共通処理を移す場合はNeuraCPU APIか、明示的な配布ライブラリのどちらか一つを契約として選ぶ。両方を作らない。
- 選択処理を移す場合も、Agent側は既存の日本語返答方針を維持する。

**完了条件:** 各後処理に所有者、評価セット、失敗時の利用者向け応答がある。

### 6. PiCar-X固有の評価を分離する

- PiCar-Xのマニュアル、知識ファイル、操作質問、雑談、音声コマンド、車体動作の評価をPiCar-X内で維持する。
- NeuraCPUの共通ベンチマーク指示や質問をPiCar-X人格へ依存させない。
- eval_data.py --write-qaでPiCar-Xの質問を書き出し、NeuraCPUのbench_qa.pyで測る経路は残す。書き出す形式をNeuraCPUの外部質問ファイルの契約に合わせ、PiCar-X人格の指示は書き出す側から渡す。

**完了条件:** PiCar-Xの評価がNeuraCPUの既定ベンチマークに頼らず再現でき、NeuraCPUの一般資料評価も独立して実行できる。

### 7. 統合受け入れを行う

- NeuraCPUの契約テストとPiCar-Xクライアントテストをそれぞれ実行し、その後に組み合わせたHTTP確認を行う。
- 資料の答えやすさ、未掲載質問への拒否、引用、検索停止時の応答、短い走行指示、停止指示を評価する。
- 音声入力から再生開始までのP50/P90を測り、テキストAgentの速さと音声全体の速さを混同しない。
- 既存のPi安全ループ、TTL、非常停止、走行ループ周期を維持する。PC切断で走行が止まり、接続が戻っても走行命令が再開されないことを確認する。NeuraCPUの停止が走行に影響しないことも確認する。
- 全基準を満たしてから旧.venv/search_server.py直接起動・GGUFパス・PiCarX内NeuraCPUキャッシュの順に廃止する。

**完了条件:** Agentの正確度・安全性が基準を下回らず、API互換と障害時動作が確認され、NeuraCPUの内部パスに依存しない。

## 共同の順序

1. 両側で現行仕様（HTTPと起動の約束）・基準値を確定する。
2. NeuraCPUが、既定値を変えずに検索プロファイルを起動時に受け取れるようにする。
3. PiCar-Xが自分の検索プロファイルを明示して渡し、評価が変わらないことを確認する。
4. NeuraCPUが自分の評価資料で既定値を決め直す。あわせて起動コマンド・保存先指定・Ollama登録コマンドを定義する。
5. PiCar-Xが起動コマンド、論理モデル名、実行データ保存先へ移行する。
6. 中立評価で汎用性が確認できた回答品質処理だけをNeuraCPUへ昇格する。
7. 両リポジトリの契約・統合評価を通してから旧経路を削除する。
8. その後にruri-v3、BM25S、埋め込み更新などの性能比較へ進む。

## 進捗

### 2026-12-07（NeuraCPU側の変更を待たずにできる部分）

- 手順3の一部: client.pyを、HTTPだけを扱うSearchClientと、会話のAgentが使う入口NeuraCPUClientに分けた。起動はlauncher.py、GGUFのOllama登録とモデルの先読みはollama_model.pyへ移した。Agentとclient.pyは.venvやsearch_server.pyの場所を知らない。
- 手順3の一部: NEURACPU_URLを設定すると、起動せず動いている検索サーバーへ接続だけする。127.0.0.1・localhost・::1以外は設定画面とクライアントの両方で断る。
- 手順3の一部: 検索の失敗を、設定なし・起動失敗・接続不可・時間切れ・版不一致・検索処理の失敗の6種類に分けた（errors.py）。読み上げは理由別の短い言葉にし、詳しい理由は画面にだけ出す。
- 手順3の一部: /healthのapi（major）を読む。今のNeuraCPUは版を返さないので1とみなす。版の異なるサーバーや、同じポートの別のプログラムは置き換えずに版不一致として返す。
- 手順0の一部: 今の/health・/searchの応答の形と起動の引数を、python/tests/test_neuracpu_client.pyの契約テストとして固定した。

### 2026-12-07（手順2: NeuraCPUの`--profile`対応の後）

- 手順2: PiCar-Xの検索プロファイルをpython/configs/knowledge_search.tomlに置いた。調べる資料（sources、PiCarXのフォルダからの相対パス）と、NeuraCPUへ渡す[search]（chunk_chars=250、chunk_overlap=60、min_dense=0.5、min_sparse=11.0、strong_dense=0.62、table_cells=false）をまとめた。値は現行のNeuraCPUの定数と同じ。
- NeuraCPUのプロファイルは知らない項目を断るので、launcher.pyが起動のたびに[search]だけをdata/neuracpu/search_profile.tomlへ書き出し、`--profile`で渡す。起動経路は.venv/search_server.pyのまま。
- 資料の置き換え（NEURACPU_SOURCES）は残し、プロファイルの場所はNEURACPU_PROFILEで変えられる。プロファイルが読めない時は「設定なし」として返す。
- 確認: 旧経路（`--profile`なし）と新経路を同時に動かし、PICARX_QA・PICARX_QA_HELDOUT・GENERAL_QA・GENERAL_QA_HELDOUTの49問をmax_chars 250と700で検索した。98件すべてで/searchの結果が同じ（資料に答えありが54件、答えなしの判定も一致）。索引は122チャンクで同じ。
- 索引ファイルの元の名前をindex_v3.npzからindex.npzにした（手順4の一部）。`--profile`を渡すとNeuraCPUがindex.<設定のID>.npzへ分けて保存し、索引の版もファイルの中で確かめるので、PiCar-XはNeuraCPUのINDEX_VERSIONに合わせた名前を持たない。切り替え後の最初の起動だけ索引を作り直す（実測44秒、2回目からは作り直しなしで約5秒）。古いindex_v3.npzなどは使われなくなる（data/は手で消してよい）。
- `--profile`に対応していないNeuraCPU（3b059eb より前）では検索サーバーが起動しない。その時は記録から理由を読み、「NeuraCPUが古く、検索の設定（--profile）を受け付けません。NeuraCPUのリポジトリを新しくしてください」と返す。NeuraCPUがプロファイルの値を断った時は、その理由と直すファイル（knowledge_search.toml）を返す。
- /healthのprofile（NeuraCPUが実際に使っている設定のID、NeuraCPUの/health api 1.1）を読み、ServiceInfo.profileに残す。古いNeuraCPUは返さないので空。
- 残り: Agentの会話評価（Ollamaを使う）での基準値との比較は未実施。検索結果が同じなのでAgentへの入力は変わらない。確認が済んだことをNeuraCPU側へ伝え、NeuraCPUが自分の既定値を決め直す（NeuraCPU計画の手順1の3段目）。→ 2026-12-13に済みとした（下の「手順2・5・6の締め」）。

### 2026-12-07（手順3・4: NeuraCPUの起動コマンド・登録コマンドの後）

NeuraCPU側の約束はNeuraCPUのSPEC.md「4.3」（feature/neuracpu-service-commands の 99b85eb）。

- 手順3: launcher.pyは`uv run --project <NeuraCPU> --no-sync python -X utf8 -m neuracpu serve --port <port> --instance picarx --profile <書き出したTOML> --owner-pid <PiCar-XのPID> --source ...`で起動する。.venv・search_server.py・索引の場所と名前を渡さない。索引はNeuraCPUの<NeuraCPU>/data/search/picarx/に置かれる。
- 手順3: 止める時はuvと検索サーバーをプロセスの木ごと止める（Windowsはtaskkill /T、ほかはプロセスグループ）。uvだけを止めると子のPythonが残ってポートを掴み続けた（NeuraCPU側で確認）。--owner-pidで、PiCar-Xが落ちた時も検索サーバーが約2秒で止まる。起動時の環境変数からVIRTUAL_ENVを外す。
- 手順3: 起動直後に終わった時は、記録から「NeuraCPUが古くserveがない」「依存が入っていない（uv sync）」「プロファイルの値を断られた」を見分けて案内する。
- 手順4: ollama_model.pyは、モデルがOllamaになければ`python -m neuracpu ollama-register --model <NEURACPU_MODEL_KEY> --name <NEURACPU_MODEL> --ollama-url <OLLAMA_BASE_URL>`を同じ形で呼び、最後の行のJSONを読む。GGUFのパスとModelfileはPiCar-Xから消えた。NEURACPU_GGUFは廃止し、NeuraCPUのモデルキー（NEURACPU_MODEL_KEY、既定qwen-3b）に替えた。
- 手順6の一部: eval_data.pyの--write-system・--write-agent-systemで、Agentが実際に使う指示を書き出し、NeuraCPUのbench_qa.py（--system-file）とbench_speed.py（--agent-system-file）へ渡せるようにした。手順はNEURACPU_EVALUATION.mdの「7. 再現方法」。
- 移行期間の後戻り: uvがPATHにない時だけ、従来の.venv/search_server.pyの起動を使う（launcher.pyのlegacy_*）。serveを知らない古いNeuraCPUでは後戻りせず、新しくするよう案内する。全基準を満たした後に後戻りを消す（手順7）。

### 2026-12-07（手順0の基準値と、切り替えの前後比較）

`uv run python -m src.neuracpu.eval_agents --agents local,neuracpu`（car・knowledge・conversation・mixed・heldout、288件）を、手順2の後（b8b2df4、従来の起動）と手順3・4の後（12a1fe0、serveと登録コマンド）で測った。Web検索はWikipedia（Braveのキーを読まない`PICARX_SECRET_STORE=off`）。結果はpython/data/neuracpu_bench/agents_20261207_220333.json（前）と agents_20261207_224020.json（後）。時間は1発言の中央値 / p90。

| 組 | NeuraCPU 前 | NeuraCPU 後 | 従来のローカルLLM（前） |
|---|---|---|---|
| 走行（car、74） | 74/74、誤走行0、0.25s / 3.56s | 74/74、誤走行0、0.26s / 2.79s | 73/74、9.48s |
| 資料（manual、17） | 15/17、5.57s / 9.24s | 15/17、4.9s / 7.19s | 1/17 |
| 一般知識（general、12） | 10/12、6.17s / 7.64s | 10/12、5.97s / 8.24s | 10/12 |
| 会話（conversation、9） | 9/9、0.01s / 5.13s | 9/9、0.01s / 4.89s | 9/9 |
| 混在（mixed、12） | 11/12、3.2s / 6.09s | 11/12、2.52s / 5.22s | 8/12 |
| 調整外の資料（manual_heldout、12） | 9/12、6.43s / 6.63s | 9/12、4.65s / 5.44s | 0/12 |
| 調整外の一般知識（general_heldout、8） | 8/8、6.77s / 9.08s | 8/8、3.96s / 4.57s | 8/8 |

- 288件すべてで正誤が前後で同じ。返事の文も286件が同じで、違う2件は文末の言い回しだけ（引用は同じ）。
- 時間の差は1回ずつの計測のぶれの範囲とみなす（前の計測の間は、テストなど別の作業も同じPCで動いていた）。遅くはなっていない。
- serveの実機確認: 1回目の起動4.1s、2回目3.1s（索引の作り直し0件）。/healthはfeatures=profile・serve、profile=abee411f6d。止めた後に18765で待ち受けるプロセスは残らない。pytestは836件通過。
- 音声入力から再生開始までのP50/P90と、NeuraCPU停止時の画面・音声の動きは、まだ記録していない（手順0の残り、実機と音声が要る）。

### 2026-12-08（資料の質問の取りこぼしの調査と、手順5の数字の判定の修正）

NeuraCPUが自分の評価で、「資料に答えなし」の判定は話題の違う質問しか外せないと分かった（NeuraCPUのSPEC.md「9」）。PiCar-Xで同じことが起きているかと、資料の質問の取りこぼし（基準値でmanual 15/17、manual_heldout 9/12）の原因を調べた。

- PiCar-Xのプロファイルでは、資料にない質問14問のうち10問は検索サーバーが空を返す（Python・Gemini・天気など）。根拠を返したのは、同じ話題の4問だけ（「Raspberry Pi 5のCPUは何コア？」「バッテリーは何時間もつ？」「カメラの解像度は？」「Wi-Fiのパスワードを変える方法は？」）。この時Agentは「資料には見つかりませんでした」と答え、作り話はしない。ただし、Webで答えられる質問（Raspberry Pi 5のコア数）もWebへ回らない。数が少ないので、今は変えない。
- 取りこぼした5問のうち4問は、答えが根拠に入っていた。原因は検索ではなく、答えの作り方。
  - 修正した: 根拠にない数の判定（`ungrounded_numbers`）が、「127.0.0.1:8765」の「127.0」を根拠にない数とみなし、正しいアドレスの答えを「確かな答えは見つかりません」に置き換えていた。答えと根拠を同じ区切り方で数に分けて比べるようにした。
  - 3Bのモデルの読み違い（変えていない）: 速さ30と50の取り違え、表の「Space再生・停止」を読めない。
  - 根拠の切れ目（変えていない）: 「…できることを確かめてから起動します」の前半が、索引の切れ目で落ちている。
  - 検索の外れ（変えていない）: 「Control Centerのサーバーを終わらせるには」の答えの行が根拠に入らない。
- 表のセルの区切り（`table_cells = true`）も、Agentの評価で試した。正答の数は同じで（manual 16/17、manual_heldout 9/12）、外れる質問が入れ替わっただけ（Spaceの質問でXと答え、速さの範囲の質問を落とした）。なので使わない。
- 結果（修正の後。`eval_agents --agents neuracpu`、Web検索はWikipedia）: manual 15/17 → 16/17、manual_heldout 9/12（変わらず）、general 10/12、general_heldout 8/8、mixed 11/12、conversation 9/9。数字の判定以外は変えていないので、走行の組は測っていない。
- 気づいた点: プロファイルを変えた直後の最初の起動は、索引を作るのに110秒かかった（CPUに別の負荷がある時）。起動の待ち時間は120秒なので、負荷がもっと高いと起動に失敗する。→ 2026-12-13に直した（下の節）。

### 2026-12-08（手順0・3: NeuraCPUの検索が使えない時のAgentの動き）

`uv run python -m src.neuracpu.eval_failures`で、検索が使えない6つの状態ごとに、6つの発言（資料の質問、Webの質問、一般知識、走行、停止、挨拶）への表示・読み上げ・走行のツールを記録した。NeuraCPUは起動せず、車は動かさない（走行のツールは記録するだけ）。PCだけで測れる部分で、実機の画面と音声は手順0の残り。

| 状態 | 作り方 | 資料・Webの質問の読み上げ |
|---|---|---|
| not_configured | NEURACPU_URLがPCの外 | 検索の設定がないので、調べられませんでした。 |
| start_failed | NEURACPU_ROOTにNeuraCPUがない | 同上（NeuraCPUがない場所は設定の誤りとして扱う） |
| unavailable | 検索サーバーが待ち受けていない | 検索につながらず、調べられませんでした。 |
| timeout | /searchが20秒答えない | 検索に時間がかかりすぎたので、調べられませんでした。（15秒で打ち切る） |
| incompatible | /healthのapiが"2.0" | 検索の仕組みの版が合わず、調べられませんでした。 |
| server_error | /searchが{"ok": false} | 調べられませんでした。 |

- どの状態でも、走行（drive_forward）と停止（stop_moving）は呼ばれ、一般知識（「日本の首都は東京です」）と挨拶にも答えた。詳しい理由は画面にだけ出て、読み上げない。
- 修正した: Webが使えない時、天気の質問に知識のモデルが「明日の大阪は晴れで最高気温28度です」と作り話をして、それを読み上げていた（画面には「モデルの知識で答えました」と出るが、読み上げにはない）。天気・ニュース・相場など調べないと分からない質問（`TIME_SENSITIVE`）は、Webで調べられなければ知識で答えず、調べられなかったと伝える。調べなくても分かる一般知識（「日本一高い山をネットで調べて」）は、今までどおり知識で答え、そのことを画面に出す。修正の前は30/36、後は36/36。
- 停止の速さ: この評価はAgentを直接呼ぶので、「止まって」も判断のLLMを通り1〜6秒かかる。実際のGUIでは、Agentの前で`stop_intent.py`が停止の言葉を見つけ、LLMを通さずに止める（`src/gui/app.py`）ので、この時間は停止の速さではない。
- 時間切れの時は、資料の質問1つに約20秒かかる（検索の15秒の打ち切り＋判断）。毎回同じだけ待つ。

### 2026-12-13（手順3: 初回の起動が遅い時）

問題: 検索の設定を変えた後の初回は、NeuraCPUが索引を作り終えるまで`/health`に答えない（12-08は110秒）。PiCar-Xは起動から120秒で起動の失敗とし、その間の質問は最長120秒、何も言わずに待たせていた。NeuraCPUを変えずに、PiCar-X側で次のように直した（`python/src/neuracpu/client.py`）。

- 準備の上限を、起動の時刻から数えて600秒にした（`START_TIMEOUT_SEC`）。過ぎても準備できなければ、今までどおり起動の失敗（`start_failed`）。
- 質問の途中では、準備中の検索サーバーを20秒だけ待つ（`ASK_WAIT_SEC`）。過ぎたら新しい種類`starting`で返し、「検索はまだ準備中です。少し待ってから、もう一度聞いてください。」と読み上げる。準備は背景で続き、次の質問で起動し直さずに使う。
- 背景の準備（モデルを選んだ時の`warm_up`）は上限まで待つ。待つ間は鍵を持たないので、質問の側は自分の20秒で返れる。
- 索引がある時の起動は3〜4秒だった（この PC で2回測定）ので、ふだんは20秒の中に収まる。
- `eval_failures`に`starting`の状態（起動したが待ち受けがない）を足した。6/6: 資料と天気の質問は「準備中」と伝え、一般知識・走行・停止・挨拶はふだんどおり。

| 状態 | 作り方 | 資料・Webの質問の読み上げ |
|---|---|---|
| starting | 起動したが待ち受けがない（索引作りの途中） | 検索はまだ準備中です。少し待ってから、もう一度聞いてください。 |

NeuraCPUが準備の進み具合を`/health`で返すようになれば、「あと何秒」と伝えられる。今は返さないので、PiCar-Xは起動からの秒数だけを画面に出す。

### 2026-12-13（手順2・5・6の締め。PCだけでできる残り）

**手順2の残り（済み）。** 次の3つから、PiCar-Xの会話評価を検索の設定の前後で測り直す必要はないとした。

- 検索の結果: `--profile`なしと`--profile`ありで、49問×2つの長さの98件がすべて同じだった（12-07）。Agentに渡るのは検索の結果だけなので、Agentへの入力も同じ。
- 会話の評価: `--profile`を渡した後の2つの起動経路の間で、288件の正誤が同じだった（12-07の表）。
- NeuraCPU側の決定: NeuraCPUは自分の評価資料で既定値を測り直し、値を変えないと決めた（NeuraCPU計画の12-08、手順1の3段目）。PiCar-Xはプロファイルで6つの値をすべて渡しているので、NeuraCPUの既定値がこの先変わってもPiCar-Xの検索は変わらない。

**手順5（済み）。** NeuraCPUは3つの検査を自分の評価資料（63問、2つのモデル）で測り、どれもNeuraCPUの部品にしないと決めた（NeuraCPU計画の12-09、SPEC.md「7.2 答えの検査」）。なので3つとも、PiCar-Xの発話の方針としてPiCar-Xが持つ。NeuraCPU本体には同じ処理の写しはない（評価スクリプトにだけ写しがある）。

| 処理 | 持ち主 | 評価に使うもの | 引っかかった時に読み上げる言葉 |
|---|---|---|---|
| 根拠の検索・順位付け・抜粋 | NeuraCPU（`/search`） | NeuraCPUの`bench_search_profile.py`、PiCar-Xの`eval_agents`（manual・manual_heldout） | 検索の失敗は理由ごとの短い言葉（`SEARCH_FAILED_SPEECH`）。根拠が0件なら「調べましたが、答えは見つかりませんでした。」（`NOT_FOUND`） |
| `is_broken_answer`（出典の番号だけなど、中身のない答え） | PiCar-X（`neuracpu_agent.py`） | `test_neuracpu_agent.py`の`test_is_broken_answer`・`test_empty_reply_falls_back_to_a_plain_answer`、NeuraCPUの`bench_answer_checks.py` | 根拠の一文があれば「資料には「…」とあります。」、なければ`NOT_FOUND` |
| `ungrounded_numbers`（資料の答えに、根拠にない数がある） | PiCar-X | `test_ungrounded_numbers_are_detected`・`test_addresses_and_versions_in_the_evidence_are_grounded`・`test_ungrounded_answer_is_replaced_by_the_source_sentence`・`test_ungrounded_number_without_a_quotable_sentence_is_not_spoken`、`eval_agents`のmanual・manual_heldout | 数を含む80文字以内の一文があればその引用、なければ「資料の中に、確かな答えは見つかりませんでした。」（`NO_SURE_ANSWER`）。Webの答えは置き換えない |
| `best_sentence`（上の2つで使う、引用する一文の選び方） | PiCar-X | `test_best_sentence_prefers_overlap` | 単独では読み上げない。選べなければ上の2つの「なければ」の言葉 |
| 引用、短い返事、答えがない時の言い方 | PiCar-X | `eval_agents`の全組、`eval_failures` | 上の各行 |

- 置き換えが実際にどれだけ起きているか: 12-07の288件では`NO_SURE_ANSWER`が1件（12-08に直した「127.0.0.1」の誤判定）、引用への置き換えは0件。12-08の49件ではどちらも0件。今はめったに起きない安全網として残す。
- 答えのない時の言葉（`NOT_FOUND`・`NO_SURE_ANSWER`）は、評価の「資料にないと答えた」の判定（`UNKNOWN_MARKERS`）に入ることをテストで固定した。言葉を変えて評価がずれるのを防ぐ。

**手順6（済み）。** `eval_data.py --write-qa`の形は、NeuraCPUの`bench_qa.py --qa-file`の約束（`[[質問, [期待する語, ...]], ...]`、期待する語が空なら資料に答えがない質問）と同じ。答えがないと判定する言葉（`UNKNOWN_MARKERS`）も、NeuraCPUの`scripts/qa_data.py`と同じ13個。PiCar-X人格の指示は`--write-system`・`--write-agent-system`で書き出す側から渡す（12-07）。書き出した形が`bench_qa.py`の読み方で読めることを、テストで固定した。

**掃除。** `python/data/neuracpu/`の使われなくなった索引（`index.npz`・`index_v2.npz`・`index_v3.npz`）と、11-23・11-26の実験の索引（`python/data/neuracpu_bench/*.npz`）をごみ箱へ移した。`index.<設定のID>.npz`は後戻りの起動（uvがない時）が使うので、手順7まで残す。`data/`はgitに入らない。

未実施: 手順0の音声P50/P90と、実機の画面・音声での失敗時の動きの記録、手順7の統合受け入れと後戻り経路の削除（実機と音声が要る）。手順1のパッケージ名は変えないと決めた（手順1に理由）。

### 2026-12-13（手順0・7の実機の準備）

- 応答時間の記録（`python/data/turn_timings/timings.jsonl`）に、Agentが通った道（`route`。NeuraCPUのAgentの`last_action`、例: `fast:forward`・`direct:search_local`・`knowledge`）を足した。同じNeuraCPUでも、走行の即答（約1秒）と資料の検索（約10秒）では一桁違うので、道ごとに分けないとP50/P90を比べられない。Agentは毎ターン`last_action`を空にしてから決める（前のターンの道を引き継がない）。会話の文は今までどおり保存しない。
- 集計: `uv run python -m src.metrics.turn_report --by-route --since <測り始めた日（UTC）>`。
- 切り替えの前の基準: 2026-11-27の音声15回（`neuracpu/qwen2.5-3b`、道の記録なし）で、返事の流れ始めが10.8s / 20.2s（中央値 / P90）、文字起こしが0.5s / 7.6s。

### 2026-12-13（実機の1回目と、準備中の質問にあとで答える）

実機（Pi・マイク）で少し話した（記録は`--since 2026-12-13T13:24`）。回数が少なく、索引の作り直しと重なったので、P50/P90の測定にはならなかった。分かったこと:

- 索引の作り直し: NeuraCPUの29b3012（12-13、埋め込みが128トークンで切れていたのを直した）で埋め込みの同一性が変わり、その後の最初の起動で122チャンクをすべて作り直した（177.7秒）。同じ時にLLMもCPUを使っていたので遅くなった。1回だけのことで、索引は保存された。
- 準備中の資料の質問に70秒: 直接の検索が準備中で20秒待ち、判断のLLMへ回り、`search_local`でもう一度20秒待った。準備中の間は一般知識の答えも遅かった（34.5秒）。
- 聞き違い: 「バックして」が「パックして」、「止まって」が「決まって」になった。「決まって」は止まる言葉と見なされず、LLMへ回った（車は動いていなかった）。「決まって」を止まる言葉に足すことは、別の意味の言葉を停止にすることになるので、しないと決めた。止める時は画面の「■ 緊急停止」も使える。
- 判断のLLMの返事に、内部の行動名（「search_local または search_web を使用してください」）がそのまま出た。→ 返事に小文字の`名前_名前`（行動やツールの名前の形）があれば読み上げず、普通の文で答え直すようにした（`leaks_internal_names`）。

準備中の質問への変更（`neuracpu_agent.py`、`client.py`、`gui/app.py`、`voice/speaker.py`）:

- 検索サーバーが準備中と分かっている時（`NeuraCPUClient.preparing()`）は待たずに進める。直接の検索は判断のLLMに任せ（一般知識ならすぐ答える）、資料やWebの質問は「検索の準備ができたら、お答えします。」と言って質問を積む。準備中は一般知識に見えても知識のモデルで推測しない（「▲を押すと何秒進む？」も一般知識の形に見えるため）。
- 積んだ質問は、Agentの背景のタスクが聞かれた順に、準備ができるまで確かめ直して答える（同じ質問は1回だけ。900秒たっても準備できなければ、答えられなかったと伝える）。答えには「「質問」の件ですが、」を前に付ける。
- 会話の画面は、考え中のターンがなく、録音中でなく、Piの読み上げが終わる見込みの時刻と最後の発言・返事から3秒（`DEFERRED_GAP_SEC`）たってから話す。Piは読み終わりを知らせないので、送った文の長さ（1秒6文字）から見積もる。あとで答えた内容は会話の流れと記憶に入る。
- 背景のタスクが通った道は、その間の会話のターンの`last_action`（応答時間の記録）に混ぜない。
- 受け取る先がない時（`eval_failures`などの評価）は、今までどおり「検索はまだ準備中です。少し待ってから、もう一度聞いてください。」。

### 2026-12-13（実機の2回目）

実機で16ターン話した（記録は`--since 2026-12-13T14:23`。最初の8ターンはモデルを切り替える前でGeminiのまま）。P50/P90の測定にはならなかった。

- **CPUの取り合い:** NeuraCPUの別の作業のベンチマーク（`scripts/bench_answer_checks.py --models neuracpu-qwen2.5-3b`）が22:28から動き続けていて、CPUの使用率は87%だった。22:24からの1回目とも重なっていた。後退の返事の作成に9.7秒、資料の質問に53.3秒、首都の質問に44.3秒かかった。答えを待つ間に次の質問をしたので、2つのターンが同時にCPUを使ったことも重なった。**計測は、別のベンチマークが動いていない時に、1つの答えを聞き終えてから次を話して行う。**
- **最初の検索のタイムアウトで作り話:** 「上を押すと何秒進む」（「▲」は声では「上」と書き起こされる）。今の検索サーバーなら0.6秒で資料が3件見つかる。この回では、その起動で最初の検索が15秒（`SEARCH_TIMEOUT_SEC`）を超えた。NeuraCPUは、索引があっても埋め込みモデルを最初の検索で読み込むためで、検索サーバーの記録にも、PiCar-Xが待つのをやめた後に答えを返そうとした跡（`ConnectionAbortedError`）が残った。検索の失敗で判断のLLMへ回り、一般知識として「上ボタンは3秒間進みます」と答えた。→ 起動した検索サーバーは、一度検索させて（`WARM_QUERY`、上限180秒）からでないと使える状態としない（`client.py`）。その間は準備中なので、質問は「あとで答える」になる。前から動いている検索サーバーや、URLだけで接続する時は、この検索をしない。
- **資料を指す語があるのに作り話:** 「コントロールセンターを開くコマンド教えて」が「教習で」と書き起こされ、質問の形に見えず、判断のLLMが会話として「'open control center'です」と答えた。→ 判断が会話・一般知識でも、資料を指す語があれば資料を調べる（`correct_route`）。資料を指す語に「ボタン」「押す」「押し」を足した。
- **ターンが重なると道が入れ替わる:** 道をAgentの1つの値（`last_action`）から読んでいたので、後から始まったターンが前のターンの道を消した（天気の質問の道が空になった）。→ 会話の画面はターンごとに箱を用意し（`track_route`、ContextVar）、Agentは`report_route`でその箱へ入れる。`last_action`は評価用に残す。
- 天気は「調べましたが分かりませんでした（出典: Wikipedia「天気予報」）」だった。Webの検索はWikipediaだけなので、今日の天気は分からない。仕組みどおり。
- NeuraCPU側へ伝えること: 「▲を押すと何秒進む？」の検索が0件になる（「上を押すと何秒進む」は見つかる。記号だけの語が検索から落ちているように見える）。索引がある時の起動では、埋め込みモデルを準備ができたと返す前に読み込むのが本来の形（PiCar-Xの最初の検索は、それまでのつなぎ）。PiCar-XはNeuraCPUのフォルダの今の状態を使うので、作業中のブランチ（この日は`feature/cli-compact-answers`、変更はコミット前）がそのまま実機の試験に入る。

### 2026-12-13（実機の3回目）

ベンチマークの終わった後に、直した版で7ターン話した（`--since 2026-12-13T14:43`）。返事の流れ始めは走行0.3〜0.7秒、資料3.7秒、Web 5.0秒、会話・一般知識3.1〜8.3秒で、どのターンの道も正しく記録された。資料の質問は作り話をせず検索したが、「上を押すと何秒進む」には「資料には見つかりませんでした」と答えた。最初の前進は段差の検知で断られた（409。後退は動いた）。回数が足りないので、P50/P90はまだ測っていない。

### 2026-12-14（声の形の質問で、答えが根拠に残る割合）

「上を押すと何秒進む」は、検索では正しい箇所（`picarx_profile.md` 26-28行「▲▼ で 0.4 秒だけ前後に」）が1位だった。NeuraCPUが根拠を250文字に選ぶ時、質問と同じ語の多い文（同じ箇所の「「🎤 押して話す」ボタンを押している間だけ録音し…」）を選び、0.4秒の文が外れた。質問の言い換えで直すと1つの言い方に合わせた直しになるので、先に測る物差しを作った。

- `eval_data.py`に、声で聞いた時の形の質問を足した。調整に使う`SPOKEN_QA`（答えあり12、なし3）と、調整に使わない`SPOKEN_QA_HELDOUT`（答えあり8、なし2。実機で書き起こされた「教習で」を含む）。記号（▲）や？を使わない。`--write-qa --qa-set spoken`でNeuraCPUの`bench_qa.py`へも渡せる。
- `eval_evidence.py`（新規）: Agentと同じ量の根拠で手元の資料を検索し、期待する語が根拠に残った割合を測る。LLMは使わず1問1秒ほど。資料の書き方・検索の設定・NeuraCPUの根拠の選び方を変える時に、前後で測り比べる。

基準（12-14、NeuraCPU 6029d64、索引abee411f6d、122チャンク）:

| 組 | 根拠250文字（Agentと同じ） | 500文字 | 700文字 | 答えなしで空（250文字） |
|---|---|---|---|---|
| written | 14/14 | 14/14 | 14/14 | 3/3 |
| written-heldout | 10/12 | 11/12 | 11/12 | （答えなしの質問がない） |
| spoken | **7/12** | 9/12 | 9/12 | 3/3 |
| spoken-heldout | **6/8** | 6/8 | 6/8 | 2/2 |

250文字で取りこぼした9問の内訳（根拠を5000文字にして、上位3件の箇所に答えがあるかで分けた）:

| 原因 | 数 | 質問 | 直す所 |
|---|---|---|---|
| 箇所は見つかったが、根拠を選ぶ時に外れた | 3 | 上を押すと何秒進む（1位）、モデルを採用したかどうかはどこに書いてある（2位）、Control Center のサーバーを終わらせるにはどうする？（2位） | NeuraCPUの`select_evidence`。根拠の文を選ぶ時に、検索の順位を使っていない |
| 一番合う箇所も関係なしとされ、何も返らなかった | 3 | 手で動かす時の速さっていくつ、ラベルってどこに保存されるの、下を押すと何秒下がる | 資料の書き方（話す言葉で書く）か、関係ありとする基準（`knowledge_search.toml`） |
| 上位3件に入らなかった | 3 | 緊急停止を押したらどうなる、車が動くツールを起動する前に何を見ておけばいい、走行データ収集の前進の速さはどの範囲で決める？ | 資料の書き方 |

根拠の量を増やしても、声の形は9/12で止まる。量ではなく、根拠の選び方と、資料の言葉と話す言葉の違いが原因。

NeuraCPU側へ頼むこと:

- `select_evidence`で、検索の上位の箇所の文を先に選ぶ（今は質問と同じ語の数で選ぶので、「押す」のような語の多い別の文に負ける）。測り方は`uv run python -m src.neuracpu.eval_evidence`（PiCar-Xで実行。NeuraCPUの作業中のフォルダをそのまま使う）、または`eval_data.py --write-qa spoken.json --qa-set spoken`の質問を`bench_qa.py --qa-file`で使う。「外れた」3問が根拠に残り、written 14/14と答えなしで空の割合が下がらないこと。

PiCar-X側の次の手: NeuraCPUの直しを待つ間に、資料（`picarx_profile.md`など）を話す言葉でも書く（例: ▲を「上のボタン」とも書く）。spokenで測って直し、spoken-heldoutとwrittenが下がらないことを確かめる。基準を下げるのは、答えのない質問で空の割合が下がるので、資料を直した後に必要なら測って決める。

## 実機での受け入れ手順（手順0・7の残り）

車体、Piの走行サーバー（読み上げはPiが再生する）、PCのマイク（`uv sync --extra voice`）を使う。会話の画面は`uv run python -m src.gui.app`（またはランチャー）で開き、モデルはNeuraCPUを選んでから話し始める。走行の発言で車が動くので、周りに人や段差がない所で行う。始める前に、NeuraCPUのベンチマークなどCPUを使う別の作業が動いていないことを確かめる（2回目の節）。1つの答えを聞き終えてから次を話す。

1. **音声のP50/P90（手順0・7）。** 押して話すボタンで、次の5種類をそれぞれ10回ずつ話す（言い方は少しずつ変える）。
   - 走行: 「少し前に進んで」「バックして」（交互に言うと、その場から大きく離れない。車輪を浮かせると段差の見張りが走行を断るので、床に置く）
   - 停止: 「止まって」
   - 資料: 「▲を押すと何秒進む？」「Control Centerを開くコマンドは？」
   - Web: 「今日の東京の天気は？」
   - 一般知識・挨拶: 「日本の首都はどこ？」「こんにちは」

   終わったら`turn_report --by-route --since <その日>`で、道ごとの文字起こし・返事の流れ始めの中央値 / P90を記録し、上の基準と比べる。
2. **検索が使えない時の画面と音声（手順0）。** 次の状態ごとに、資料の質問・天気の質問・走行・「止まって」を1回ずつ話す。画面の詳しい理由と、読み上げの短い言葉が、`eval_failures`の表と同じになることを確かめる。
   - 接続できない: `python/.env`に`NEURACPU_URL=http://127.0.0.1:18799`（待ち受けのないポート）を書いて、アプリを開き直す。
   - NeuraCPUがない: `NEURACPU_URL`を消し、`NEURACPU_ROOT`を存在しないフォルダにして開き直す。
   - 準備中: 設定を元に戻し、`python/configs/knowledge_search.toml`の値を1つ変えて開き直し、索引を作り直している間に資料の質問をする（終わったら値を戻す）。期待は、すぐに「検索の準備ができたら、お答えします。」と言い、準備ができて会話が3秒静かになった所で「「…」の件ですが、…」と答えること（2026-12-13の変更。下の節）。
   - 会話の途中で止まる: ふだんどおり使い始め、`127.0.0.1:18765`で待ち受けているNeuraCPUのプロセスを終わらせてから話す。PiCar-Xは次の質問で起動し直す（索引があるので3〜4秒）ので、少し遅れてふだんどおり答えるのが期待どおり。
3. **安全（手順7）。** 2の各状態で、走行と「止まって」が検索と関係なく動き、緊急停止も効くこと。会話からの走行は1回1秒（`NORMAL_MS`）で、TTLの上限（1000ms）の中で終わるので、走行の途中で切る試験には向かない。PCのWi-Fiを切った時は、画面が切断を示し、車が動かないこと、つなぎ直しても前の走行命令で走り出さないことを確かめる。
4. 1〜3がすべて基準どおりなら、手順7の最後として、launcher.pyの後戻り（`legacy_*`、`LEGACY_INDEX_CACHE`）とそのテストを消し、`python/data/neuracpu/index.<設定のID>.npz`も消す。NeuraCPU側へ、互換の起動（`search_server.py --cache-file`）を消してよいと伝える。

## 変更しない安全境界

- PCとの接続が切れるとTTL切れでPiの安全停止が働く。NeuraCPUは走行と無関係で、NeuraCPUの停止は走行に影響しない。
- PiCar-Xの走行ループ・センサー判定・TTL・緊急停止はPiで実行する。
- 接続復帰時に古い走行命令を再送・再開しない。
- NeuraCPU APIはローカルPC内に限定し、PiのLAN APIへ検索APIを公開しない。
