# PiCar-X Agentic AI Controller 仕様書

## 1. 文書概要

本書は、ローカルPC上のPython GUIと、Raspberry Pi上のRust APIサーバーで構成されるPiCar-X制御アプリケーションの現行仕様を定義する。

対象システムは、以下の機能を提供する。

- GeminiまたはOllamaを利用した自然言語チャット
- Raspberry Pi上のPiCar-X車体制御
- 超音波センサーによる距離測定
- カメラ画像の自動取得とGUI表示
- Raspberry Pi側のローカルTTSによる音声再生

Python GUI は電池などの状態を毎ターン Agent へ渡し、会話、人物の事実、車体の出来事を SQLite に保存する。音声入力は PC の内蔵マイクを使い、ボタンを1回押して話すと、話し終わった時に自動で送る。文字にするのは PC の中の ReazonSpeech（車体の USB マイクは会話には使わない、§3.7）。目標の仕様と実装の状況は [§13](#13-会話-agent-の目標仕様と実装の状況) に記載する。

> [!NOTE]
> - プロジェクト全体の開発ロードマップ・進捗状況は [ROADMAP.md](ROADMAP.md) を参照してください。
> - End-to-End (E2E) 自律走行および MLOps パイプラインの仕様については、[E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) を参照してください。
> - 未修正の課題は [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) を参照してください。

## 2. システム構成

```mermaid
flowchart TD
    subgraph PC["ローカルPC (Python 3.11以上 / uv)"]
        UI["GUI (PySide6 / app.py)"]
        Graph["LangGraph Agent (graph.py)"]
        Tools["Tools<br>(Drive / Sensor / Memory / Look)"]
        Speaker["Speaker (発話)"]
        Voice["音声入力 (ReazonSpeech + Silero VAD)"]
        Memory[("記憶 (SQLite + FTS5)")]
        Client["PicarxClient (HTTPX)"]
        LLMFactory["LLM Factory (llm_factory.py)"]
    end

    subgraph LLM["LLM プロバイダー"]
        Gemini["Gemini API (Cloud)"]
        Ollama["Ollama (Local :11434)"]
    end

    subgraph Pi["Raspberry Pi (Rust / Axum Server :8080)"]
        API["Axum HTTP API (/api/*)"]
        Safety["反射ループ (約40Hz)<br>障害物、段差、TTL、緊急停止"]
        TTS["TTS モジュール (tts.rs)<br>(Open JTalk / eSpeak)"]
        Cam["カメラ常時配信 (rpicam-vid)"]
        HW["PiCar-X 実機ハードウェア<br>(モーター / サーボ / センサー / スピーカー)"]
    end

    UI --> Graph
    UI --> Voice
    UI --> Speaker --> Client
    Graph --> Tools
    Graph --> Memory
    Tools --> Client
    Tools -- "look (画像の説明)" --> Ollama
    Graph --> LLMFactory
    LLMFactory --> Gemini & Ollama

    Client -- "POST /api/drive/*" --> API
    Client -- "POST /api/audio/speak" --> API
    API -- "Snapshot (Base64 JPEG)" --> Client
    API -- "距離・センサー計測値" --> Client

    API --> Safety
    Safety --> HW
    API --> TTS --> HW
    API --> Cam
```

### 2.1 PC側

- 実装言語: Python 3.11以上（開発環境の固定は `.python-version` の 3.13）
- GUI: PySide6
- LLM制御: LangChain / LangGraph
- HTTPクライアント: HTTPX
- 設定ファイル: `.env`
- エントリポイント: `python -m src.gui.app`
- 音声入力: `uv sync --extra voice` で `faster-whisper` と `sounddevice` を入れる

主な実装ファイル:

- `python/src/gui/app.py`
- `python/src/config.py`
- `python/src/llm_factory.py`
- `python/src/files.py`（ファイルの置き換え。地図、手作業のラベル、訪問の記録、モデルの採否、ゲート試験の結果、会話、ジョブの記録など、失うと困る物を書く時に使う。書き途中で止まっても前の中身が残り、Windows でほかのプログラムがそのファイルを開いている間は1秒まで待ってやり直す）
- `python/src/picarx_client/client.py`
- `python/src/agents/graph.py`（Gemini の Agent）
- `python/src/agents/local_agent.py`（ローカル LLM の Agent）
- `python/src/agents/research_agent.py`（NeuraCPU の Agent）、`utterance_rules.py`（LLM を呼ばない発言の判断）、`answer_checks.py`（根拠と答えの検査）
- `python/src/behavior/`（行動管理。意図、今いる場所の推定、到着の検証、優先の順、仮の家での試験、§13.5.1）
- `python/src/agents/motion_guard.py`（向きの決まらない指示と危ない指示、§13.6）、`motion_request.py`（動きを頼まれたかの確かめ）、`face_user.py`（「こっちを見て」、§13.6）
- `python/src/agents/place_talk.py`（場所の話）、`python/src/agents/learning_talk.py`（学習状況の話）
- `python/src/facts/`（事実の層。車体の状態、MLOps の全体像、学習状況。Control Center と会話の Agent が使う）
- `python/src/operator_chat/`（統合チャット。Control Center のチャットの欄の答え）
- `python/src/memory/store.py`、`python/src/memory/events.py`（記憶）
- `python/src/voice/speaker.py`（発話）、`python/src/voice/breath.py`（読点の追加）、`python/src/voice/listener.py`（音声入力）
- `python/src/vision/local_vlm.py`、`python/src/tools/vision_tool.py`（カメラ画像の認識）
- `python/src/metrics/turn_timing.py`、`python/src/metrics/turn_report.py`（応答時間の計測）
- `python/src/neuracpu/`（別のリポジトリの NeuraCPU につなぐ部品だけ）、`python/src/chat_eval/`（会話の評価）

パッケージの読み込みの向きは決まっていて、下の段は上の段を読まない（`python/tests/test_layers.py` が確かめる）。新しいコードを置く場所に迷ったら、この表で決める。下の段から上の段の物が要る時は、共通の物を下の段へ移すか、使う側から処理を渡す。同じ試験で、会話も学習もしない画面と検査（データビューア、ランチャー、Control Center、ゲート試験など）が `torch` や `langchain_core` を読まないことも確かめる（起動に数秒とメモリがかかるため）。

| 段（上が画面側） | パッケージ | 役割 |
|---|---|---|
| 9 | `gui` | 画面（Qt の会話・手動操作、ランチャー、Control Center） |
| 8 | `chat_eval`、`llm_eval`、`llm_benchmark` | 会話の評価。動かすコードからは読まない |
| 7 | `operator_chat` | Control Center の統合チャット |
| 6 | `agents` | ロボットとの会話と、検索させる資料（`agents/knowledge/`） |
| 5 | `facts`、`behavior`、`tools` | 記録と文書から取る事実、行動の管理、LLM が使う道具 |
| 4 | `e2e` | 走行、データ、学習、場所。ここの Qt の画面は `qt_theme` で見た目をそろえる |
| 3 | `vision`、`voice`、`memory` | カメラの認識、音声、記憶 |
| 2 | `picarx_client`、`neuracpu` | 車体（Pi）と検索エンジンとの通信 |
| 1 | `config`、`local_settings`、`models`、`llm_factory`、`llm_setup`、`token_optimizer`、`metrics`、`qt_theme`、`workflows` | 設定、データの形、画面の見た目、ツールの一覧など、どこからも使う物 |

### 2.2 Raspberry Pi側

- 実装言語: Rust
- HTTPサーバー: Axum
- ハードウェア制御: rppal / PiCar-X実装
- APIポート: `8080`
- エントリポイント: `rust/src/main.rs`

主な実装ファイル:

- `rust/src/api/mod.rs`
- `rust/src/api/handlers.rs`
- `rust/src/api/hardware.rs`
- `rust/src/tts.rs`
- `rust/src/health/`（自己診断と音声での通知、§2.3）
- `rust/src/recorder.rs`（安全停止と介入の前後の記録、[E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) の §4.5.2）

Pi の実行ファイルは API サーバーだけを起動する（`./picar-x-rust`）。Python GUI と E2E が接続し、LLM は Python 側で動く。旧 Rust GUI（`--gui`）とその LLM、会話メモリ、Pi での録音は 2026-11-07 に削除した。

ハードウェアの初期化に失敗すると、API サーバーはエラーで終了する。開発用にモックで起動する場合は `PICARX_ALLOW_MOCK=1` を明示する。

### 2.3 Pi の自己診断

Pi の走行サーバーは5秒ごとに自分の状態を測る（`rust/src/health/`）。PC がなくても動く。結果は `GET /api/health`。

走行を止めるもの。向きによらず止まり、走行の指令は 409 と `reason` で断る。止める値と戻す値を離し、続いた時間も見るので、一瞬の値では止まったり動いたりしない。

| 理由 | 止める条件 | 戻る条件 | 値の理由 |
|---|---|---|---|
| `overheated` | CPU 82℃ 以上が2回続く | 75℃ 以下が約10秒 | Pi 5 は 80℃ で速さを落とし始め、85℃ で強く落とす |
| `low_voltage` | `vcgencmd get_throttled` の「今、低電圧」が2回続く | なくなって30秒 | 走り続けると電源が落ち、記録も安全系も止まる |
| `battery_empty` | 電池 6.8V 未満が約15秒 | 7.1V 以上が約15秒 | 残量の目安が 0% になる電圧。止まると電圧が少し戻るので、0.3V 上がるまで走らない |

- 電池が 5V 未満の時は「電池がない」（USB の給電で机の上で動かしている）とみなし、止めない
- 値が読めない時は、今の判断を変えない。読めないだけでは止めず、止めた後に読めなくなっても戻さない
- 自律走行は、電池切れと低電圧で走行を終える（待っても直らない）。過熱では冷めるまで待つ
- `PICARX_DISABLE_HEALTH_GUARD=1` で、測って知らせるだけにして走行を止めない。センサーの故障で誤って止まる時の逃げ道
- `warnings` は、止めないが見てほしいこと: `hot`、`cpu_limited`、`undervoltage_occurred`、`disk_low`（空き 1GB 未満）、`memory_low`、`wifi_weak`（-75dBm 未満）

声で知らせること（Pi の TTS。`health/notice.rs`）。同時に起きたら大事な順に1つずつ話す。

| こと | 条件 | 繰り返し |
|---|---|---|
| 走行を止めた理由 | 上の表 | 3分ごと |
| 電池が少ない（走行はできる） | 7.15V 未満が約15秒（Robot HAT の電池の表示灯が消える電圧） | 10分ごと |
| PC とつながっていない | 認証を通った要求も、カメラの配信の受け取りも30秒ない。用事を終えたコマンドは終わる時に知らせてくるので（`/api/health/goodbye`）、切れたとはみなさない | 切れるたびに1回 |
| PC の操作を待っている | 起動から60秒、一度も要求がない | 起動ごとに1回 |

**実機では未確認**: しきい値、音の大きさ、走行ループが 10Hz 以上を保つか。余力は `src.e2e.pi_headroom` で測る。

## 3. GUI仕様

### 3.1 画面構成

画面の名前は「会話・手動操作」。上の帯と、左右2カラムで構成する。選択欄の矢印は、スタイルを当てると Qt が描かなくなるので `src/assets/arrow_down.svg` で足す（矢印がないと、選べる欄だと分からないため）。見た目は他の画面と共通（`src/qt_theme.py`、Control Center と同じ色）。

上の帯（どこまでスクロールしても見える）:

- 車の状態（§5 の表。色と文字で示す。車に聞けるまでは「車を確認しています…」と出し、安全とは言わない）
- 緊急停止ボタン

左カラム（最初に開く大きさでは全部見える。小さくした時はスクロールできる）:

- 車の今（カメラの画像、前方の距離、床、電池）
- 手動操作（▲▼ 前進・後退、◀ ▶ ● 舵、押した結果と動けない理由、緊急停止を解除、床を校正）。緊急停止は、いつも見える上の帯にだけ置く

右カラム:

- AI のモデル（LLM の選択）
- 会話の履歴（文字は書かれたとおりに出し、改行を残す。画面の言葉は `src/gui/messages.py` にまとめる。失敗は、理由と次にすることを書く）
- 入力欄、送信ボタン、「🎤 押して話す」

### 3.2 モデル選択

現在のモデルプリセットは以下のとおり。

| 表示モデル | 内部モデルID | 用途 |
|---|---|---|
| Gemini Flash | `gemini-3.8-flash` | 通常の対話・制御。無料枠は1日20回 |
| Gemini Flash-Lite | `gemini-3.5-flash-lite` | デフォルト。低コスト・低遅延 |
| Gemini Pro | `gemini-3.1-pro-preview` | 高度な推論 |
| Ollama Local | `ollama/qwen3.5:4b-text` | ローカルLLM（PC の CPU で実行）。Gemini が使えない時の代替。`qwen3.5:4b` を取得後、`uv run python -m src.llm_setup` で作成する |
| NeuraCPU | `neuracpu/qwen2.5-3b` | PC の CPU だけで動き、手元の資料と Web を自動で検索して答える（§3.10） |

モデル変更時はLangGraphを再生成する。起動時の選択欄には、既定のモデル（Flash-Lite）を表示する。

既定モデルは Gemini で、チャット内容は Gemini API へ送信される（意図した利用。ROADMAP の D-3）。指示には、`picarx_profile.md` の画面の説明の節と、自己紹介のうち Gemini で話す時にも正しい事実（付いているセンサー、できること。`profile.gemini_facts`）も付けて送る（`graph.py` の `router_prompt`）。緊急停止のボタンの場所や「体に何のセンサーが付いてるの？」に答えるため。

この窓口の担当外の質問（ほかの画面の使い方、モデルとデータの管理、走行の記録、今の仕様）には、「それは、Control Center のチャットで聞いてください。」と案内する（`agents/window_guide.py`。分担は [CHAT_RESPONSIBILITY_PLAN.md](CHAT_RESPONSIBILITY_PLAN.md)）。

- 担当は、両方の窓口の例文（約640文、`agents/window_examples.py`）と発言の文字の並びを比べて決める。検索サーバーが `POST /embed` に対応していて準備ができている時は、どの AI でも意味の近さも足す（`agents/window_meaning.py`。発言は PC の外へ送らず、ファイルにも残さない。例文の埋め込みは `data/neuracpu/window_examples.npz`）。GUI は NeuraCPU 以外の AI を選んだ時も検索サーバーだけを背景で起こす（ローカル LLM は読み込まない。メモリを約0.9GB 使う）。準備中は待たずに文字の並びだけで決める。はっきり担当外なら、どのモデルでも LLM を呼ばずに案内する。場所の話と学習状況の話の後に見る。緊急停止、この画面、過去の会話の質問は案内しない
- はっきりしない質問は、Gemini には指示に入れた近い例文（下の段4）で案内させる。ローカル LLM と NeuraCPU は、LLM が資料を使わずにこの車や開発の話を答えた時に、その答えを捨てて案内に替える。NeuraCPU は、検索で見つかった節がほかの画面の説明の時と、資料に見つからない時にも案内する
- 言い方によっては案内できず、作り話で答えることがある（測った値は CHAT_RESPONSIBILITY_PLAN の「AI によらない検査の結果」）
- 1つの判定器（`agents/intent_judge.py`。13の種類の例文 999文、`agents/intent_examples.py`）が自信を持った時は、規則の代わりにその種類で3つの判断をする: 統合チャットへの案内、この車の質問か、今の状態の値で答えるか。自信は、例文の交差検証で、その種類を選んだ時の誤りが5%以下になる点数の差（1番と2番の差）で決め、例文か埋め込みのモデルが変わった時に背景で求め直す（`data/neuracpu/intent_examples_limits.json`）。埋め込みを使えない時（検索サーバーが準備中など）は自信を持たない。自信があっても、走行と停止は判定器で決めず、判定器が案内と決めても走行の指示は案内しない。自信がない時は、これまでどおり規則で決める。環境変数 `PICARX_INTENT_DECIDES=0` で、判定器を記録だけに戻せる（[CHAT_IMPROVEMENT_RESEARCH.md](CHAT_IMPROVEMENT_RESEARCH.md) の段2）
- Gemini の指示には、案内する話題や一般の知識の決まりの文の代わりに、同じ判定器の例文から今の発言に意味の近い5つを選び、その種類の対応の仕方（統合チャットへ案内、自分の知識で答える、など）を添えて入れる（`agents/chosen_examples.py`）。外した言い方は、指示の文ではなく例文集に足して直す。例文を選べない時（判定の準備中）と、環境変数 `PICARX_CHOSEN_EXAMPLES=0` の時は、今までの決まりの文を使う（[CHAT_IMPROVEMENT_RESEARCH.md](CHAT_IMPROVEMENT_RESEARCH.md) の段4）

どのモデルの返事でも、次の誤りは AI に任せずに止める。

| 止めるもの | 方法 | コード |
|---|---|---|
| 日付、曜日、時刻の誤り | PC の時計で答え、LLM を呼ばない。LLM が違う日付を言ったら替える | `agents/clock.py`、`agents/claims.py` |
| していないことの報告（「撮影しました」「覚えました」「進みました」「見えます」「スキャンしました」） | ツールを使わなかった返事だけを調べ、していないと伝える文に替える | `agents/claims.py` |
| 測っていない値（走った距離、速さ）と、資料を読まずに言った自分の作り（「RTX 4090 を使用しています」） | 測っていないと答えるか、統合チャットへ案内する | `agents/claims.py` |
| 教わっていない思い出（「この前話した旅行の行き先、覚えてる？」） | 記憶と今の会話にない言葉で答えたら、思い出せないと答える（NeuraCPU） | `agents/research_agent.py` の `SHARED_PAST` |
| 資料にない、この車の作りや能力（「重さは約3キログラムです」「保証期間は1年間です」） | この車の質問かを例文（315文、`agents/self_examples.py`）との意味の近さで見分け、資料だけで答える。なければ「資料に書いていないので、分かりません」か案内（NeuraCPU）。Gemini がツールを使わずに答えた時は、返事に、渡した資料（自己紹介の事実と画面の説明）と参考情報（今の状態、記憶）と質問のどれにもない名前や数があれば同じ返事に替える（`self_question.new_words`）。なければ、返事の中身がその資料と参考情報から言えるかを PC の中の AI（NeuraCPU の会話と同じモデル）に「はい・いいえ」で聞き、言えなければ同じ返事に替える（`agents/graph.checked_about_me`、`self_question.supported`）。Gemini を待つ間に PC の中の AI へ根拠を先に読ませ、モデルの読み込みが間に合わない時（最初の質問など）は待たない。その時と、8秒以内に答えない時、`PICARX_MODEL_CHECK=0` の時は、返事の文字の3つ組のうち資料と参考情報にもあるものが15%未満なら替える。検索サーバーがない時は「きみの重さ」のようにはっきりした質問だけ見分ける | `agents/self_question.py` |
| 資料にない数字や名前（NeuraCPU の、手元の資料や記憶からの答え） | 答えを捨て、根拠の一文をそのまま伝える。なければ分からないと答える | `agents/answer_checks.py` |
| 終わった話での走行（「運動会で走って一番だった」） | 走行の指示とみなさない（ローカル LLM と NeuraCPU） | `agents/local_agent.py` の `NOT_A_REQUEST` |
| 頼んでいない記憶の削除 | 「忘れて」「消して」などの語がなければ消さない（ローカル LLM と NeuraCPU） | `agents/local_agent.py` の `FORGET_WORDS` |

Gemini への要求は20秒で打ち切り、ライブラリの中では再試行しない。Gemini が答えられない時は、次の順で切り替える。

1. 混雑（503）、応答なし、無料枠の上限（429）の時は、`gemini-3.5-flash-lite` で答え直す。Flash-Lite を選んでいる時はこの段階を飛ばす
2. それでも答えられない時と、通信断や API キーの誤りの時は、ローカル LLM で答える。チャット欄に「Geminiが使えないため、ローカルLLMで応答します」と出す
3. 切り替えはその会話だけ。次の会話は、選んでいるモデルから試し直す

429 `RESOURCE_EXHAUSTED` はAPIクォータ超過であり、アプリケーション側ではクォータを増加できない。Agent 全体の待ち時間の上限は、Gemini が60秒、ローカル LLM が120秒。

### 3.3 チャット処理

通常のメッセージは以下の処理を行う。

1. GUIにユーザー入力を表示し、読み上げ中の返事を止める（`Speaker.interrupt()`）。音声入力は、話し終わった時（または「🎤 押して話す」を離した時）に文字にして、ここから同じ流れに入る
2. 「止まって」などの停止だけの指示は LLM を通さずに停止する。命令と誘いの形（「止まれ」「止まりましょう」「止まろう」）も同じ。「待って」「待て」「止めて」「動くな」「危ない」のように別の意味にもなる言葉は、発言の全体がそれだけの時に止まる（`agents/stop_intent.py`）
3. `HumanMessage` として会話履歴へ追加
4. Agent を実行する。Gemini は LLM とツールを往復する1つの Agent、ローカル LLM は JSON で行動を決める専用の Agent。Gemini に渡す車体の状態は、取得を1秒で打ち切る。前回つながらなかった時は、車体に関わらない発言だけ 0.3 秒で打ち切る。Gemini がツールを使った後に空の返事をした時は、ツールの結果から返事を作る
5. 最新のAIメッセージからテキストを抽出し、GUIに表示
6. 読み上げ用の文章を `Speaker` が文ごとに Pi の TTS API へ送る
7. 発言と返事を記憶 DB に保存する（場所の話は保存しない。3.9）

発話はすべて `Speaker` を通す。LLM には発話ツールを渡さず、Agent の返事を読み上げる。Pi は1文目を再生しながら2文目を生成するので、話し始めが早くなる。

読み上げは次の時に止まる。止めた後に Pi で生成し終わった文は再生しない。

- 新しいメッセージを送信した時、「🎤 押して話す」を押した時
- 緊急停止ボタンを押した時

会話の記憶は再起動後も残る。Agent のプロセス内の履歴はアプリを終了すると消える。

履歴が10件を超えると、新しい半分をそのまま、古い分を1発言1行（50文字まで、切った所は「…」）にして LLM へ渡す（`src/token_optimizer.py`）。道具の結果と、道具を呼んだだけの返事は入れない（その後の返事が文にしている）。声の会話の発言は短いので、LLM での要約はしない（要約の待ち時間が会話に乗る。後から思い出すための要約は §13.4）。車を20回動かす会話で、毎回送る古い履歴は 2,422 → 940 文字になった（2026-12-23）。

Gemini 3.xの応答がテキストブロック配列の場合は、`type == "text"` の要素だけを抽出して表示する。署名やメタデータは表示しない。

### 3.4 直接発話コマンド

以下の入力はGeminiを経由せず、`Speaker` から Pi 側TTS APIを呼び出す。

| 入力例 | 発話内容 |
|---|---|
| `喋って` | `こんにちは。PiCar-Xです。` |
| `喋って こんにちは` | `こんにちは` |
| `喋って「おはようございます」` | `おはようございます` |
| `しゃべって...` | 指定された内容 |
| `話して...` | 指定された内容 |
| `発話して...` | 指定された内容 |

直接発話ではGemini APIを使用しないため、Geminiのクォータを消費しない。

### 3.5 チャット履歴エラー対策

LLM呼び出し失敗時は、未完了のユーザー発話を会話履歴から削除する。これにより、失敗後の再送信でGeminiのfunction call turn順序が壊れることを防ぐ。

### 3.6 見る質問

「何が見える？」など、今見えている物を聞かれた時の流れ。画像は PC の外へ出さない。

1. GUI が、決まった言い回しで見る質問かを判定する（`is_look_question`）。「何が見える」「何が映ってる」「周りの様子どう」「周りを見て」「見回して」「カメラに〜」「映ったもの」「写っている物」などが当たる。「さっき」「昨日」など過去の話は記憶で答えるので外す
2. 当たれば、すぐに「見てみます。」と話す（相づち）。普通の会話の相づちは、違和感が大きかったので入れない（2026-11-07）
3. 同時に、Gemini の判断を待たずに見始める（`LocalVision.prefetch`）。「進んでから」「曲がって」など動いてから見る頼みごとでは、動く前の画像になるので先に見ない。先に見た結果は20秒以内に使われなければ捨てる
4. Pi から画像を1枚取り（320×240、JPEG）、PC の Ollama で動く VLM（`qwen3.5:4b`）に渡す。指示は「日本語の1〜2文で、写っている物だけを答え、はっきりしない物は『よく分からない』と言う」
5. Gemini の場合は、`look` ツールの結果として説明の文章だけを渡し、Gemini が返事を作る。ローカル LLM の場合は、LLM を通さず VLM の文をそのまま返事にする

「周り」「見回して」「左右」を含む質問では、車輪を動かさずにカメラを左50°、正面、右50°に振って1枚ずつ写し（`look_around`）、1枚ずつ VLM に渡して、物の名前を3つまで聞く。「左には〜が見えます。」の左右は、VLM ではなく PC が付ける（並べた1枚で左右を答えさせると、聞くたびに答えが変わった）。画像は向きが落ち着いた後に写ったものだけを使い、最後は必ず正面へ戻す。走行中などで Pi に断られた時や、Pi のサーバーが古い時は、「カメラを振れなかったので、正面だけ見ました。」と伝えて正面だけを見る。実際の部屋で 22〜41秒かかった（多くは30秒以内。PC の CPU、2026-12-29）。大きい物は2回とも同じ答えだったが、小さい物と暗い向きの答えは変わる。「見回ってきて」は走る見回り（M5）なので、ここには含めない。

VLM は読み込みに約5.6秒かかるので、空きメモリが 6.5GB 以上ある時は GUI の起動時に読み込み、30分残す（`LocalVision.warm_up`）。メモリを約3.2GB 使う。空きが足りない時は、先に読んでも最初の1枚は速くならず、会話の AI が遅くなるので、見る時に読み込む。読み込みは見る時と同じ `num_ctx` で行う。違う値だと、見る時に Ollama が読み込み直す。Gemini の `look`、ローカル LLM の Agent、GUI の先読みは、同じ `LocalVision` を使う。

VLM は細い物を見落とすので、走行してよいかの判断には使わない。

### 3.7 音声入力

- 「🎤 押して話す」を1回押すと PC のマイクで録音を始め、話し終わると自動で止めて送る（`SpeechEnd`）。もう一度押すと、そこまでをすぐ送る。押してから6秒の間に声がなければ、録音をやめて知らせる。長くても30秒で送る
- 押し続けた時（0.4秒より長い）は、離すまでを録音して送る。考えながら話しても途中で切れない
- 話し終わりは、直近3秒を0.1秒ごとに Silero VAD（faster-whisper に入っているので、追加のダウンロードはない）で見て、声の後に0.8秒静かなら決める。しきい値は0.3。合成した声90例（静か、内蔵マイク、雑音と早口。間は0、0.5、0.8秒）で比べ、途中で切ったのは0例、気づくのは話し終わりから約1.0秒後（最大1.1秒）だった（2026-12-23）。実際の声と部屋の音では、2026-12-31 に短い言葉（「止まって」など）を3回話し、3回とも途中で切れずに自動で送られた。長い文や、間を置いた話し方では、まだ測っていない。送り方は記録の `sent`（`auto` / `button`）に残る。自動で送った時は、`stt_sec` に待った0.8秒が入る
- 1回押して話す時は、話し終わりを待つ約1秒だけ、離して送る時より返事が遅い。急いで止める時は、緊急停止のボタンを使う
- 文字にするのは、PC の中の ReazonSpeech（日本語専用、CPU）。音声はファイルに保存せず、クラウドへも送らない。環境変数 `PICARX_WHISPER_MODEL` で Whisper に替えられる
- ReazonSpeech へは、声の前に0.5秒の無音を足して渡す（`LEAD_SILENCE_SECONDS`、2026-12-31）。ボタンを押してからマイクが開くまで 0.14〜0.24秒かかるので、押してすぐ話すと頭が切れ、前の無音もない。そのままだと、実際の声の「止まって」3回のうち2回が「待って」「決まって」になった。合成音声では、頭を 0〜0.1秒 切った「止まって」45回で、止まる言葉と分かったのが 18回 → 43回、前に無音のない普段の文の読みの誤りが 32.0% → 4.9%（30文×3条件）。前に無音がある時は 5.0% → 4.1% で変わらない。頭が 0.15秒より長く切れると、足しても「止まって」は3回に1回しか分からない。停止の言葉を聞き取りの手がかりに足すのは、効かず、「困ってる」が「止まってる」になったので採らなかった
- 短すぎる録音と小さすぎる音は、文字起こしをせずに知らせる
- Whisper を使う時は、よく使う言い回しを手がかり（`initial_prompt`）として渡す。手がかりがないと「止まって」が「ご視聴ありがとうございました。」になることがあった。聞き取れない時に手がかりの文がそのまま出ることがあるので、手がかりに動く指示は入れない（「止まって」、見る質問、電池の質問だけ）
- 文字にするモデルと、話し終わりを見つけるモデルは、GUI の起動時に別スレッドで読み込む

### 3.8 応答時間の計測

GUI は会話1回ごとに、入力が終わった時（送信、「🎤 押して話す」を離した時、自動で送った時は話し終わった時）からの時間を記録する。

| 記録 | 意味 |
|---|---|
| 文字起こし | 音声入力の時だけ |
| 相づち | 「見てみます。」が流れ始めた時 |
| 停止 | 「止まって」で停止指令が Pi に届いた時 |
| 返事の作成 | Agent が返事の文章を作り終えた時 |
| 返事の流れ始め | Pi が返事の最初の文を音声にして再生キューへ入れた時 |

- 各回の値はチャット欄に、薄い字で出す（例: 「返事の作成 1.2秒」）
- 会話の内容は保存しない。種類（`llm`、`look`、`stop`、`speech_command`）、実際に答えたモデル、入力の種類、時間だけを `python/data/turn_timings/timings.jsonl`（git の追跡外）に追記する
- ロボットとの会話の回は、1つの判定器（`agents/intent_judge.py`）が決めた発言の種類 `intent` と、1番と2番の点数の差 `intent_margin` も残す。判定器が自信を持たなかった回の種類は返事に使わない。規則が通った道 `route` と比べ、判定器に任せる範囲を決めるため（[CHAT_IMPROVEMENT_RESEARCH.md](CHAT_IMPROVEMENT_RESEARCH.md) の段1・段2）
- 統合チャット（Control Center）の回も同じファイルに残し、窓口の欄 `surface` を `operator` にする。集計では種類の前に `operator:` が付き、上の目標には数えない。NeuraCPU で答えた回には、LLM を呼ぶたびの、読み込み・読む・書くの秒数とトークン数を `llm` に残す（質問と答えの文は残さない）
- 集計は `uv run python -m src.metrics.turn_report`。種類、モデル、入力ごとに中央値と90パーセンタイルを出す。`--by-intent` を付けると、規則が通った道と判定器の種類の組み合わせごとの回数を出す

目標（2026-11-07 決定）:

| 種類 | 目標 | 実測（2026-11-07） |
|---|---|---|
| 見る質問の「見てみます。」、停止 | 0.5秒以内 | 0.2秒 |
| 文字入力の会話 | 返事の流れ始めの中央値が5秒以内 | 4.7秒（Gemini Flash-Lite） |
| 音声入力の会話 | 中央値6秒以内、遅くても8秒以内 | 5.5秒、最大6.9秒 |
| 見る質問 | 8秒以内 | 8.2秒 |

2026-12-31 に実際の声で1回ずつ話した時の、返事の流れ始め（NeuraCPU、ボタンの操作で送った）: 挨拶 1.2秒、電池 1.2秒、雑談 11.7秒、見る質問は相づち 1.0秒・返事 22.5秒。「止まって」は「待って」と書き起こされ、停止の一覧になかったので LLM に回り、返事まで 3.0秒かかった（目標は停止まで 0.5秒）。「待って」なども LLM を通さずに止まるように直した。直した後は、「決まって」と書き起こされた1回は止まらずに雑談で答え、「止まって」と書き起こされた1回は 0.14秒で停止が届いた。「決まって」のような「〜まって」だけの発言でも止まるようにし、聞き違いの元（§3.7 の無音）も直した。これらを入れた後に、1回押して自動で送る形で3回話すと、3回とも止まる言葉として正しい文字になった。「止まってください」と「止まって」は、話し終わりから 1.5秒と 1.1秒で停止が届いた（話し終わりを決める 0.8秒を含むので、目標の 0.5秒には届かない。話し終わりにボタンをもう一度押せば、待たずに送る）。「止まりましょう」は一覧になく、LLM が止めて返事をするまで 7.8秒かかったので、命令と誘いの形を一覧に足した。急いで止める時は、画面の緊急停止を使う。

### 3.9 場所の話

「ここはキッチンだよ」などの場所の話は、どのモデルを選んでいても LLM を呼ばずに `PlaceTalk`（`src/agents/place_talk.py`）が答え、場所グラフ（E2E_SPECIFICATION の `places/graph.py`）に保存する。

| 発言の例 | 動き |
|---|---|
| ここはキッチンだよ、ここを書斎って呼んで | 覚えて、今いる場所にする。知っている名前なら、今いる場所だけを変える |
| ここは研究基地だよ、リビングに来たよ | 部屋の名前か分からない時と、車が来たのか分からない時は「覚えますか？」と確かめる |
| ここはどこ？ | 最後に教わった場所と時刻を答え、その後に動いていたら違うかもしれないと添える |
| 知ってる場所は？、キッチンを知ってる？ | 覚えている場所と、入らない場所を分けて答える |
| 浴室には入らないで、浴室に入ってもいいよ | 立ち入らない印を付ける、外す |
| キッチンは台所とも言うよ、キッチンの名前を台所にして | 別名を足す、名前を変える |
| キッチンを忘れて | 確かめてから消す |
| キッチンに行って、見回りして | まだできないと答え、走らない（§13.5.1） |

- 「はい」は確かめた直後の発言だけで、60秒以内の時に効く
- 車は自分で場所を見分けられない。立ち入らない印も覚えるだけで、近づいても止まらない。返事でもそう伝える
- 決まった形でない言い方をローカル LLM が「今の場所」として覚えようとした時は、会話の事実にはせず、場所として確かめる
- 場所の名前は Gemini へ送らない（ROADMAP の D-10）。場所の話とその返事は、Gemini へ渡す履歴と記憶 DB から外す。決まった形に当たらない発言は、普通の会話としてそのまま Gemini へ送られる
- 場所グラフのファイルが壊れている時は、読み書きできないと伝え、ファイルは書き換えない

### 3.10 資料と Web の検索（NeuraCPU）

モデルに「NeuraCPU」を選ぶと、`ResearchAgent`（`src/agents/research_agent.py`）が PC の CPU だけで答える。発言ごとに、走行・記憶・カメラ・雑談・手元の資料の検索・Web 検索のどれにするかを自分で決める。

**NeuraCPU との境界**: NeuraCPU は別のリポジトリで、検索と根拠の抽出を受け持つ。PiCar-X はそのモジュールを読み込まず、次の約束だけで使う。会話の流れ、人格、記憶、音声、走行の判断は PiCar-X が持つ。

| 約束 | 内容 | PiCar-X 側 |
|---|---|---|
| 検索 | `GET /health`、`POST /search`、`POST /embed`。127.0.0.1 だけ。`/embed`、Web の `min_dense`（0.55）は、`/health` の `features` に `embed`、`web_score` がある時だけ使う | `src/neuracpu/client.py` |
| 起動 | `uv run --project <NeuraCPU> --no-sync python -m neuracpu serve`。必要な時に起動し、PiCar-X が終われば止まる。`NEURACPU_URL` があれば接続だけする | `src/neuracpu/launcher.py` |
| モデルの登録 | `python -m neuracpu ollama-register`。Ollama に判断のモデルがない時だけ呼ぶ | `src/neuracpu/ollama_model.py` |
| 検索の設定 | 調べる資料、チャンク、しきい値。起動時に `--profile` で渡す | `configs/knowledge_search.toml` |

**答え方**:

- はっきりした走行の指示、あいさつ、名前の話は LLM を呼ばずに処理する。明らかな資料の質問は、判断の LLM を待たずに調べる
- 判断と資料の答えは `neuracpu-qwen2.5-3b`、一般知識と会話は `qwen3.5:4b`（画像認識と同じモデルにして、読み込み直しを避ける）
- 資料の答えに根拠にない数があれば、根拠の一文の引用に置き換えるか「確かな答えは見つかりませんでした」と答える
- 天気やニュースなど調べないと分からないことは、Web で調べられなければモデルの知識で答えない
- 外へ送るのは Web 検索の検索語だけ。資料の中身と会話の履歴は送らない

**検索が使えない時**: 走行、停止、一般知識、あいさつはふだんどおり動く。資料と Web の質問には、理由ごとの短い言葉を読み上げ、詳しい理由は画面にだけ出す。

| 種類（`src/neuracpu/errors.py`） | 状態 | 読み上げ |
|---|---|---|
| `not_configured` | 場所や URL の設定がない、使えない | 検索の設定がないので、調べられませんでした。 |
| `start_failed` | 起動できない、600秒以内に準備できない | 検索の準備ができず、調べられませんでした。 |
| `starting` | 準備中（索引作りなど） | 検索の準備ができたら、お答えします。（準備ができてから答える） |
| `unavailable` | つながらない | 検索につながらず、調べられませんでした。 |
| `timeout` | 15秒以内に返らない | 検索に時間がかかりすぎたので、調べられませんでした。 |
| `incompatible` | API の版が合わない | 検索の仕組みの版が合わず、調べられませんでした。 |
| `server_error` | 検索の処理で失敗した | 調べられませんでした。 |

**評価**: `python/` で実行する。車は動かさない。結果は `data/neuracpu_bench/`（git に入らない）に残る。測る時は、CPU を使う別の作業を止める。

| コマンド | 測るもの |
|---|---|
| `uv run python -m src.chat_eval.agents --agents local,neuracpu` | 答えの正しさと応答時間（従来のローカル LLM との比較） |
| `uv run python -m src.chat_eval.routing --conversation` | 行動の判断の正しさ |
| `uv run python -m src.chat_eval.surfaces --agents neuracpu,gemini` | 会話の窓口ごとの「答える質問」「案内する質問」の正しさ（M11）。`--rescore <結果の JSON>` で、LLM を呼ばずに採点し直す |
| `uv run python -m src.chat_eval.window_guide --meaning` | 担当の判定だけの正しさ（LLM を使わない。220問）。`--meaning` を外すと、文字の並びだけの値 |
| `uv run python -m src.chat_eval.self_questions --part test` | この車の作りや能力の質問で作り話をしないか、似た一般の質問と雑談を断りすぎないか（練習用45問、確かめ用70問） |
| `uv run python -m src.chat_eval.state_questions` | 今の電池・距離・床・走れるかを答える規則が、今の状態の質問だけを取るか（LLM を使わない。80問） |
| `uv run python -m src.chat_eval.evidence` | 期待する語が根拠に残る割合。資料や検索の設定を変える前後で比べる |
| `uv run python -m src.chat_eval.failures` | 検索が使えない時の表示、読み上げ、走行 |
| `uv run python -m src.chat_eval.record_numbers` | 記録の数字の質問（調整に使う組 20問と、`--part heldout` の調整に使わない組 20問）を統合チャットに聞き、正しい数か、根拠にある別の数か、根拠にない数か、数なしかに分ける（既定は PC の中の AI。`--model gemini` は1つの組で最大20回使う） |
| `uv run python -m src.chat_eval.doc_answers` | 資料の質問（書いた形と声の形）を統合チャットに聞き、答えに正しい値があるかを測る（既定は PC の中の AI。`--model gemini` は54回使う） |
| `uv run python -m src.chat_eval.summaries --part dev` | 会話の要約に要点が残るか、会話と食い違わないか（作り物の会話。`--part test` は封をした組で、直した後に1回だけ使う） |
| `uv run python -m src.chat_eval.data --write-qa <出力.json>` | PiCar-X の質問を NeuraCPU のベンチマークへ渡す形で書き出す |

`knowledge_search.toml` の値、操作マニュアル（`manual.html`）、`src/agents/knowledge/` を変えると、索引の区切りが変わって答えも変わるので、`chat_eval/evidence` で測り直す。

### 3.11 学習状況の質問

自分の走行モデルの話は、どのモデルを選んでいても LLM を呼ばずに `LearningTalk`（`src/agents/learning_talk.py`）が答える。値は事実の層（`src/facts/learning.py`）から取り、Control Center の概要と同じ記録（配置、ゲート試験、走行）を使う。

| 聞き方の例 | 答え |
|---|---|
| 今どのモデルで走ってるの？ | 配置の記録で使用中の版と、入れた日 |
| 苦手な動きは？、どっちによけるのが苦手？ | ゲート試験で基準に届かない種類と、種類ごとの合格率 |
| 得意な動きは？ | 合格率がいちばん高い種類と、種類ごとの合格率 |
| 上達した？ | ゲート試験で前のモデルと比べた記録があれば、種類ごとの変化。なければ「まだ分かりません」 |
| 学習状況を教えて | 版、苦手な動き、自分で走った回数と時間、人の介入の回数 |

- 試した後に `model.onnx` が変わっていれば、試験の結果は使わない
- 使用中の版は PC の配置の記録による。PC を通さず Pi で変えた時は合わないので、「記録では」と付けて答える
- この質問と返事は Gemini へ送らない（MLOps の値を送ると決めたのは統合チャットだけ。ROADMAP の D-10）。場所の話と同じく、履歴と記憶 DB から外す
- 会話に使う AI のモデル、モデルの比較や採否、足りないデータの質問は扱わない

## 4. カメラ仕様

### 4.1 現在の方式

GUI起動後、1秒間隔で `/api/camera/snapshot` を自動呼び出しする。ウィンドウを最小化している間は呼ばない。画像は縦横の比を変えずに出す。

- 画像サイズ: `320 x 240`
- 形式: JPEG
- JPEG品質: 70
- 通信形式: HTTP JSON + Base64
- GUI表示: Base64復号後のQImage/QPixmap

現在はMJPEGやH.264による連続動画ストリームではなく、1秒ごとの自動スナップショット更新である。

### 4.2 Raspberry Pi側のカメラ

Rust APIサーバーは `rpicam-vid`（起動できない場合は `libcamera-vid`）で MJPEG を常時配信し、`/api/camera/snapshot` はその最新フレームを返す。カメラは要求がある間と、最後の要求から10秒間だけ動く（§7）。

フレームを取得できない場合、API は HTTP 503 を返し、GUI には `カメラの画像を取得できません` と理由を表示する。

### 4.3 カメラ表示状態

| 状態 | GUI表示 |
|---|---|
| 起動直後 | `カメラに接続しています…` |
| 取得成功 | JPEG画像 |
| 取得失敗 | `カメラの画像を取得できません: ...` |

カメラ取得成功ログをチャット欄には表示しない。

## 5. センサー仕様

2秒間隔で `/api/status` を呼び、距離、床、電池と車の状態を出す。走れるかどうかは画面で計算せず、Pi の判断（`blocked.forward`）をそのまま出す。

| Pi の状態 | 上の帯の表示 |
|---|---|
| 前進できる | `走れます（安全の見張りが有効）` |
| 障害物で前進できない | `注意: 障害物が近い` |
| ほかの理由で前進できない | `前進できません: 理由`（段差、センサーが不明、電池切れが近い、など） |
| 緊急停止中（ほかの画面で止めた時も） | `緊急停止中（解除が必要）` |
| 通信できない | `車とつながっていません`。値は `不明`。緊急停止した後なら `緊急停止中` のまま |

## 6. 手動制御仕様

GUIから以下の操作を実行できる。

| 操作 | API | 初期値 |
|---|---|---|
| 前進 | `POST /api/drive/move` | speed 40（`MIN_MOVING_SPEED`。30 では車が動かない）, 250ms（約5cm） |
| 後退 | `POST /api/drive/move` | speed 40, 250ms |
| 左操舵 | `POST /api/drive/steer` | -30度 |
| 右操舵 | `POST /api/drive/steer` | 30度 |
| 中央復帰 | `POST /api/drive/steer` | 0度 |
| 緊急停止 | `POST /api/drive/emergency_stop` | 即時停止。解除するまで走行を拒否 |
| 緊急停止の解除 | `POST /api/drive/emergency_stop/reset` | 車両は動かさない |

走行の安全は Pi の反射ループ（約40Hz）が守る。命令の受信時に危険や不明なセンサー値があれば拒否し、走行中も障害物、段差、TTL の期限切れ、緊急停止で止める（E2E_SPECIFICATION.md §4.5）。

通信は背景スレッドのイベントループで実行するので、LLM の応答待ち中も GUI は操作できる。緊急停止はこのループとも別の専用スレッドから送信する。

## 7. Raspberry Pi API仕様

ベースURLは環境変数 `ROBOT_BASE_URL` で指定する。デフォルト値は `http://raspberrypi.local:8080`。

| Method | Endpoint | 機能 |
|---|---|---|
| POST | `/api/drive/move` | 前進・後退・停止。`speed` は 0〜100、`ttl_ms` は 50〜1000（範囲外は 400）。`ttl_ms` 以内に次の指令がなければ Pi が停止する。危険、不明なセンサー値、緊急停止の時は 409 と `reason` を返す |
| POST | `/api/drive/steer` | ステアリング角度変更 |
| POST | `/api/drive/stop` | 通常停止。以後の走行は拒否しない |
| POST | `/api/drive/emergency_stop` | 緊急停止。解除するまで走行を拒否する |
| POST | `/api/drive/emergency_stop/reset` | 緊急停止の解除 |
| GET | `/api/sensor/ultrasonic` | 超音波距離取得。不明な時は 503。反射が戻らない時は 343.0 |
| POST | `/api/safety/calibrate` | 今いる床で段差の閾値を校正する。走行中は 409、段差と区別できない値なら 422 |
| GET | `/api/status` | 電池、センサー（古い値は `null`）、走行モード、走れない理由、反射ループ、カメラ、発話中か（`audio.speaking`）、ジャイロ（`gyro`。付いていなければ `present` が `false`）、起動の時に読んだ補正の値（`calibration`。実機でなければ `null`）。補正の値が `configs/body.toml` の今の版と違えば、Control Center の接続の表示、自律走行の開始、`m3_check` で知らせる |
| GET | `/api/events?after=<id>` | 安全イベント（直近256件）。反射ループの停止には検知から停止までの時間を含む |
| GET | `/api/health` | Pi の自己診断: 走行を止めている理由（`fault`）、電池の段階（`battery`: `unknown`、`ok`、`low`、`empty`）、注意（`warnings`）、測った値（`sample`。測れない値は `null`）、PC からの最後の要求からの時間（§2.3） |
| GET | `/api/sensor/grayscale` | グレースケール取得。不明な時は 503 |
| POST | `/api/audio/speak` | TTS生成と再生キューへの追加。再生の完了は待たない |
| POST | `/api/audio/stop` | 再生中とキューの発話を止める。生成中の文も再生しない |
| POST | `/api/camera/pan` | カメラを左右に向ける。`angle` は -60〜60（正が右、0 が正面）、`hold_ms` は 600〜10000（既定 5000）。`hold_ms` 以内に次の指示がなければ Pi が正面へ戻す。応答の `settle_ms` は画像が落ち着くまでの時間。範囲外は 400。走行中、自律走行中、緊急停止中は 409（0 へ戻すことはいつでもできる）。横を向いている間、走行は 409 `camera_turned` になる |
| POST | `/api/autopilot/start`、`/stop`、`/intent` | Pi の自律走行の開始、終了、行きたい向きの変更（本文と動きは [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) の §4.5.1） |
| GET | `/api/autopilot/status`、`/model` | 自律走行の状態、使用中のモデルの版とハッシュの確認結果 |
| POST | `/api/health/goodbye` | PC のコマンドが用事を終えた知らせ。次の要求が来るまで「PCとつながっていません」と話さない |
| GET | `/api/survey` | Pi だけで部屋を測っている様子（`active`。測っていなければ `null`）、途中で終わった理由（`last_error`）、PC がまだ受け取っていない記録（`stored`）。E2E_SPECIFICATION の Phase 3 の8 |
| POST | `/api/survey/start`、`/stop` | 測り始める（`places` は `id` と `name` の一覧で5部屋まで、`spots` は 1〜20。`start_by` は `voice`（既定。人の「始めていいよ」で写す）か `timer`（`first_wait_sec` 5〜600、`next_wait_sec` 5〜120 で進める））、途中でやめる。範囲外は 400、測っている途中・走行中・緊急停止中と、`voice` でマイクか認識のモデルがない時は 409 |
| GET | `/api/survey/<id>`、`/api/survey/<id>/<画像>` | 記録の `survey.json` と画像。記録にない名前は 404 |
| DELETE | `/api/survey/<id>?sha256=…` | 受け取った記録を消す。PC が確かめた `survey.json` のハッシュと違う時と、書いている途中は 409 で消さない |
| GET | `/api/camera/snapshot` | 最新フレームを JPEG Base64 で取得（320×240 固定） |
| GET | `/api/camera/stream` | MJPEG の常時配信（`multipart/x-mixed-replace`、320×240、15fps） |

全エンドポイントで `Authorization: Bearer <トークン>` が必須で、不正な場合は 401 を返す。CORS は許可しない。通信は暗号化していないので、信頼できる LAN 内でのみ使用する。カメラの映像も同様に暗号化されない。

カメラは配信の受信者がいる間と、最後の要求から10秒間だけ動作し、それ以外は止まる。映像は Pi の外へ自動では送らない。

## 8. TTS仕様

### 8.1 エンジン

日本語を含む文は Open JTalk、それ以外は eSpeak NG で音声にする。Open JTalk の声は、`mei` が入っていれば `mei`、なければ `nitech-jp-atr503-m001` を使う。Piper Plus の選択は旧 Rust GUI とともに削除した（2026-11-07）。

### 8.2 処理経路

```text
PC GUI
  -> POST /api/audio/speak
  -> Rust detect_language()
  -> Rust generate_tts_file()
  -> open_jtalk または espeak-ng
  -> 生成中に /api/audio/stop が来ていれば捨てる
  -> PiCar-X の play_file()（再生キューへ追加し、完了を待たずに返る）
  -> スピーカー
```

PC 側の `Speaker` は返事を文に分けて順に送る。短すぎる文は前の文につなげ、句点のない長い文は読点で切る。Open JTalk はひと息が30モーラ前後を超えると音が伸びるので、送る前に助詞の後ろへ読点を足す（`python/src/voice/breath.py`）。

### 8.3 実装詳細 (`rust/src/tts.rs`)

```rust
pub fn detect_language(text: &str) -> &'static str;
// 日本語文字（ひらがな・カタカナ・漢字）が含まれれば "ja"、それ以外は "en"

pub fn generate_tts_file(text: &str, lang: &str)
    -> Result<PathBuf, Box<dyn Error + Send + Sync>>;
// 一時ファイルパス: /tmp/picarx_tts_<nanoseconds>.wav
```

### 8.4 Raspberry Pi 実機セットアップ

```bash
sudo apt-get install -y \
  espeak-ng \
  open-jtalk \
  open-jtalk-mecab-naist-jdic \
  hts-voice-nitech-jp-atr503-m001
```

### 8.5 TTSエラー

- TTSファイル生成失敗: HTTP 500
- PiCar-X音声再生失敗: HTTP 500
- PC側ではチャット欄に `[エラー] 読み上げできません: 理由` を表示

## 9. 設定

Python側の主な環境変数:

| 変数 | 必須 | デフォルト |
|---|---|---|
| `GEMINI_API_KEY` | Gemini使用時必須 | 空文字 |
| `ROBOT_BASE_URL` | 任意 | `http://raspberrypi.local:8080` |
| `ROBOT_API_TOKEN` | 必須 | 空文字。Pi 側の `PICARX_API_TOKEN` と同じ値 |
| `OLLAMA_BASE_URL` | Ollama使用時 | `http://127.0.0.1:11434` |
| `NEURACPU_ROOT` | 任意 | PiCarX の隣の `NeuraCPU` フォルダ |
| `NEURACPU_URL` | 任意 | 空文字。動いている検索サーバーへ接続だけする時の URL（PC の中だけ） |
| `NEURACPU_PORT` | 任意 | `18765` |
| `NEURACPU_PROFILE` | 任意 | `python/configs/knowledge_search.toml` |
| `NEURACPU_SOURCES` | 任意 | 空文字。調べる資料を `;` 区切りで置き換える |
| `NEURACPU_MODEL`、`NEURACPU_MODEL_KEY` | 任意 | `neuracpu-qwen2.5-3b`、`qwen-3b` |
| `NEURACPU_KNOWLEDGE_MODEL` | 任意 | `qwen3.5:4b` |
| `BRAVE_SEARCH_API_KEY` | 任意 | 空文字。なければ Web 検索は Wikipedia を使う |
| `PICARX_SSH_HOST` | Pi の操作に必要 | なし。モデルの配置、走行サーバーの起動と停止に使う |
| `PICARX_BACKUP_DIR` | バックアップに必要 | なし。「バックアップを取る」（`src.backup`）の写し先 |

PC ごとに違う値はリポジトリに入れず、Control Center の「設定」で決める。ふつうの値は `python/.env`、API キーとトークンは OS の資格情報の保管庫に入る（`python/src/local_settings.py`）。

PC側のHTTPタイムアウトは5秒。

Raspberry Pi側の環境変数（実行時のカレントディレクトリの `.env` からも読み込む）:

| 変数 | 必須 | 内容 |
|---|---|---|
| `PICARX_API_TOKEN` | 必須 | API トークン。未設定ならサーバーは起動しない |
| `PICARX_ALLOW_MOCK` | 任意 | `1` の時のみ、ハード初期化失敗時にモックで起動する |
| `PICARX_DISABLE_CLIFF_GUARD` | 任意 | `1` の時のみ段差検知を無効にする。車輪を浮かせた試験や、段差のない床で黒いマットを段差と誤る時など、落下の恐れがない時だけ使う（マットと段差の区別は ROADMAP の M6） |
| `PICARX_HEADING_HOLD` | 任意 | `1` の時のみ、ジャイロで向きを保ってまっすぐ走る（E2E_SPECIFICATION の §10.2）。ジャイロが付いていなければ何もしない |
| `PORT` | 任意 | 待受ポート。既定は `8080` |
| `DIR_SERVO_OFFSET` | 任意 | 前輪の舵の中心の補正（度、正が右）。`CAM_PAN_OFFSET` と `CAM_TILT_OFFSET` も同様に、校正ファイルの値を上書きする |
| `MOTOR_BALANCE` | 任意 | 左右の後輪の速さの差の補正（%、±30まで、既定0）。正なら右輪を、負なら左輪を遅くする。舵0でも左へ寄る車は正にする（2026-11-11 から） |
| `TURN_INNER_SLOWDOWN`、`TURN_OUTER_BOOST` | 任意 | 曲がる時の後輪の動力の配分（%、0〜250、既定 100 と 0）。内側をどれだけ遅くし、外側をどれだけ速くするか。式は E2E_SPECIFICATION の §4.6（2026-12-29 から） |
| `PICARX_MODELS_DIR` | 任意 | 自律走行のモデルのフォルダ（`versions/<版>` と `current`）。既定は `~/picarx/models` |
| `PICARX_RUNS_DIR` | 任意 | 自律走行の記録のフォルダ。既定は `~/picarx/runs` |
| `PICARX_CLIPS_DIR` | 任意 | 安全停止と介入の前後の記録のフォルダ。既定は `~/picarx/clips` |
| `PICARX_VOICE_MODEL` | 任意 | 車のマイクで合図を聞き取る vosk のモデルのフォルダ。既定は `~/picarx/voice/vosk-model-small-ja-0.22` |
| `PICARX_SURVEYS_DIR` | 任意 | Pi だけで測った部屋の、PC が受け取るまでの一時データのフォルダ。既定は `~/picarx/surveys` |
| `PICARX_RECORDER` | 任意 | `0` で、前後の記録を残さない |
| `PICARX_DISABLE_HEALTH_GUARD` | 任意 | `1` の時のみ、過熱、低電圧、電池切れで走行を止めない（§2.3） |

トークンは次のように生成し、PC の `python/.env` と Pi の `.env` の両方に設定する。

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`.env` は git に追加しない（`.gitignore` で除外）。

## 10. 起動・デプロイ手順

### 10.1 Raspberry Pi 側プログラムのビルド & デプロイ

> [!IMPORTANT]
> **Raspberry Pi 実機上でのコンパイルはCPU性能・メモリ不足のため非推奨**です。
> 必ず **ローカルPC上のDocker環境でクロスコンパイルし、`scp` でRaspberry Piへバイナリを送信** してください。

#### Step 1: ローカルPCでクロスコンパイル (`rust/build/Makefile`)
```bash
cd rust/build

# お使いのラズパイのモデル (3bplus, zero2w, 4b, 5) を指定してビルド
# 基準機種は Pi 5（ROADMAP の D-1）。CI も Pi 5 向けにビルドする
make build MODEL=5
```
※ 初回のみ `make image` でビルド用Dockerイメージを作成してください。

Docker を動かさずに、CI が作った同じ実行ファイル（成果物 `picar-x-rust-pi5`）を使うこともできます（[E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) の §7）。

#### Step 2: Raspberry Pi へバイナリを送信
PC の `python/` で実行します。前の版を Pi に残すので、動きがおかしければ `rollback` で戻せます。
```bash
uv run python -m src.e2e.deploy.pi_server stop
uv run python -m src.e2e.deploy.pi_server install
```
`cd rust/build; make deploy RPI_HOST=pi@<ラズパイのIP>` も同じことをします。`scp` での上書きは、前の版が残らないので使いません。

#### Step 3: Raspberry Pi 上で起動
PC から `uv run python -m src.e2e.deploy.pi_server start` で起動します。`Build:` の行で、入れた版が動いているか確かめます。Raspberry Pi に SSH 接続して、直接実行することもできます：
```bash
./picar-x-rust
```
起動時に `/opt/picar-x/picar-x.conf` からサーボ校正オフセットが自動適用されます。

走行モデルの版は、同じ実行ファイルで管理します。PC からは `src.e2e.deploy.pi`（[E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) の §7）で操作できます。
```bash
picar-x-rust model install /tmp/v006 --activate  # 確かめてから版として加え、使用中にする
picar-x-rust model list                          # * が使用中
picar-x-rust model rollback                      # 1つ前に使っていた版へ戻す
picar-x-rust model verify                        # 使用中の版のハッシュを確かめる
picar-x-rust model bench                         # 使用中の版の推論の速さを測る（車は動かない。2026-12-29 から）
```

### 10.2 PC

```powershell
cd <project_root>\python
uv sync --extra dev
uv run python -m src.gui.launcher
```

統合ランチャーはツールを MLOps のフェーズ（車体準備 → データ収集 → データ整備 → モデル学習 → モデル評価 → デプロイ → 実走行 → データ収集へ戻る、と共通）の順に、フェーズのアイコンと色を付けて表示する（一覧とフェーズの定義は `src/workflows.py` の `WORKFLOWS`、`PHASES`、`PHASE_ICONS`。Control Center と共通で、色とアイコンも同じ）。幅が狭い時はカードを2列に並べる。上には、いつも使う画面（会話・手動操作、走行データ収集、データ確認・ラベル、Control Center）の大きいボタンを置き、「ツールを探す」の欄で名前と説明から絞り込める。引数のない画面は、起動の設定を聞かずにすぐ開く。既存ツールは個別プロセスで起動し、標準出力とエラーと、終わった時の成功か失敗かをランチャーのログに表示する。途中で止まったツールの出力は `python/data/logs/` に残す。起動の環境は `gui/tool_process.py` が作り、ランチャーと Control Center で同じにする（この PC の環境変数と設定、日本語の出力、落ちた時に動かしていた行、Qt の最後の警告）。2026-12-23 までは、ランチャーが空の環境から作っていたので、PC の環境変数も設定も渡らず、画面が落ちても理由が残らなかった。車体を動かす走行ツールと、Pi のモデルを変える操作は起動前に確認を求める。会話・手動操作GUIを直接起動する場合は `uv run python -m src.gui.app` を使う。

#### Control Center（ブラウザの画面、MLOps / Physical AI の管理）

```powershell
uv run python -m src.gui.web        # 既定のブラウザで http://127.0.0.1:8765/ を開く
```

ランチャーの「記録・モデルを管理する（Control Center）」からも起動できる。標準ライブラリの HTTP サーバーと、外部のライブラリと CDN を使わない HTML / CSS / JavaScript（`src/gui/web/static`）で動く。画面の JavaScript は TypeScript で型だけを確かめる（`python/tsconfig.json`。ファイルは作らず、配る `app.js` はそのまま）。API が返す値の形は `src/gui/web/api.d.ts` に書き、サーバーの返す形を変えた時はここも直す。

サイドバーは「概要」「開発の流れ（フェーズ順の画面）」「横断」の順に並べ、開発の流れの部分はフェーズを縦に並べ、アイコンをつなぐ線に沿って光の粒が流れる。概要とフェーズの画面の上には、段階を線でつないだ流れの図を出す。記録のある区間（前後の段階の両方に記録がある）に光の粒が流れ、運用から収集へ戻る輪も描く（`prefers-reduced-motion` の時は止める）。フェーズの画面では今のフェーズを強調し、そのフェーズで使うツールのボタンを出す（フェーズの定義は `/api/phases` で `src/workflows.py` から読む）。画面:

- 概要: フェーズごとの今の状態（今の車体、セッション、ラベル、モデル、交差検証、Pi で使用中の版、走行）、Pi で使用中の版（配置の記録）、Pi の最後の走行の版、最新のモデル、最新の有効なモデル、確認すること（採否の未判断、来歴の誤り、車体の違い、ラベルのないセッションなど。直さないと困る順に並べ、押した先ですることを書く。1つのモデルの注意は1件にまとめ、文に今すること、`details` に理由を入れる。使わないと決めたモデルは、Pi で使用中の時だけ出す。`facts/attention.py`）
- 車体（車体準備）: 今の車体の版（装備・校正）、車体の違いの確認、版の履歴と版ごとのデータ・モデル・走行
- データ（データ収集・データ整備）: セッションの一覧（車体の版、舵角の分布、マニフェスト、ラベル、使ったモデル）と画像
- モデル（モデル学習）: 一覧と詳細（トレーサビリティの確認、どのデータとコード・パラメーター・コマンド・車体の版から作ったか、損失の推移、向き別・意図別の誤差、交差検証、走行・配置の履歴、環境）。採否（候補・有効・却下・廃止）を理由付きで変える
- 比較・評価（モデル評価）: モデルの値とパラメーターの差、検証の損失の推移、交差検証と採用の判定の結果
- デプロイ: Pi で使用中の版と今の車体、有効なモデルを上にしたデプロイするモデルの表、デプロイの履歴
- 走行記録（実走行）: モデル別の介入の回数、走行ごとの車体の版
- トレーサビリティ（共通）: どのモデルがどのデータから作られ、どこで走ったかをたどる。走行データ → 手作業のラベル → モデル → 交差検証・Pi での走行 の図。節を押すと元と先を強調する
- ツール / ジョブ（共通）: フェーズの順に並べ、言葉で探せるツールの起動と、出力・結果の記録（`data/jobs`）
- 起動の画面: フォルダやファイルを指す引数（`src/workflows.py` の `PATH_ARGS`: 設定ファイル、データのフォルダ、結果の保存先、モデルなど）は、既定値の入った欄と「選ぶ…」にする。ブラウザは PC のパスを返せないので、サーバーの `/api/browse` がプロジェクト（`python/`）の中だけの一覧を返し、画面の中で選ぶ（外へ出るパスは断る）。ランチャーでは Qt のファイル選択を使う。それ以外の引数は「ほかの引数」に書き、実行するコマンドを下に表示する
- チャット（画面の上のボタン、統合チャット）: 使い方と記録の質問に答える（下）
- 操作マニュアル（サイドバーの一番下）: やりたいこと別の早見表、いつもの開発の流れ、各画面の使い方、ツールごとの使う場面と引数（`src/gui/web/static/manual.html`）。ツールの起動の画面とツールの一覧から、そのツールの説明へ移れる。ツールを足した時は説明も足す（`tests/test_gui_web.py` がすべてのツールの説明があることを確かめる）

安全のため、127.0.0.1 だけで待ち受け、起動ごとのトークンと Host ヘッダーを確かめる（他のサイトのページから操作させない）。起動し直した後も開いたままの画面は、新しいトークンを自分で受け取って送り直す（緊急停止も届く）。車体が動くツールは確認がないと起動しない。車体が動くジョブを止める時と、画面上部の緊急停止では、先に Pi の自律走行と走行を止めてから PC のプロセスを止める（Pi の自律走行は PC のプロセスを止めても続くため）。来歴とステージの仕組みは E2E_SPECIFICATION.md の §4.4 を参照。

##### 統合チャット（Control Center のチャット）

開発と運用を手伝う係として、PiCar-X とモデルを三人称で答える。ロボットとの会話（§3）とは別の窓口で、分担と理由は [CHAT_RESPONSIBILITY_PLAN.md](CHAT_RESPONSIBILITY_PLAN.md)。コードは `src/operator_chat/`、API は `GET /api/chat`（選べる AI）、`POST /api/chat`（質問）、`POST /api/chat/warm`（PC の中の AI の先読み）、`GET /api/chats`（履歴の一覧）、`GET /api/chats/<id>`、`POST /api/chats/<id>/delete`。

1. **停止**（`stop.py`）: 車を止める頼みなら、LLM を呼ばずに画面上部の緊急停止と同じ処理（`App.emergency_stop`）を行う。「緊急停止を解除するには？」「ジョブを止めて」では止めない。Pi に届かなかった時は、届かなかったと答える
2. **今の電池、距離、接続**: Pi の `/api/status` の値で、LLM を呼ばずに答える
3. **走行の指示と、今カメラに見える物の質問**: LLM を呼ばずに会話・手動操作の画面へ案内する
4. **画面を開く提案（v1、`proposals.py`）**: 頼み（「v006 をゲート試験にかけて」「v007 を有効にして」）とやり方の質問（「Pi へ送るには？」）には、ツールの起動の画面か、モデルの採否の画面を値を入れて開くボタンを返事に付ける。頼みは文の終わりの形（〜て、〜たい、〜ことにする。「教えて」「比べて」は除く）で、ツールは名前と言い換え（「Pi」「車」と「入れる」「載せる」の組など）で、版は文の中の `vNNN` か「使用中のモデル」で決め、学習は次の版を出力先にする（LLM を使わない）。頼みには LLM を呼ばず、記録の値の答えより先に、決まった短い説明とボタンだけを返す。やり方の質問は次の 5 で答え、ボタンも付ける（LLM にはツールの名前だけを伝え、引数のパスは送らない）。状況や記録の質問と、判断を聞く質問（「採用した方がいい？」）には付けない。記録にない版の採否を変える頼みには、LLM を呼ばずに、その版がないことと今ある版を答える。ボタンは画面を開くだけで、起動も保存も押すのは利用者。開いた画面の確認（車体が動く時のチェック、Pi のモデルが変わる時の確認、有効・却下の理由）はそのまま通る。ボタンだけの返事は、後の質問で LLM に渡す履歴に入れない
5. **記録の値を1つ聞く質問**（`exact.py`）: 「走行記録は何回分ある？」「最新のモデルは？」などは、LLM を呼ばずに記録の値で答え、元の画面へのリンクを付ける。理由、比べる、日付で絞る質問と、セッションや交差検証の名前（`20261113_001948`、`auto_8sessions`）を名指しした質問は次へ回す。「このモデルの学習状況は？」には、学習に使ったデータの量、採否、舵角の誤差、ゲート試験、Pi での走行をまとめて答え、学習のジョブが動いていればそれも伝える。ゲート試験に落ちた理由も、記録にあるのでここで答える
6. **記録の数字の質問（NeuraCPU の時だけ、`query.py`）**: LLM に記録の行を読ませて数を書かせず、決めた形（JSON）で「どの表の、どの欄を、どの行で、どう集めるか（欄の値、合計、最大、最小、平均、行の数）」だけを選ばせ、値と計算は記録からコードが出して、元の画面へのリンクを付ける。表と欄は `facts/shared_view.py` の欄だけから作る。表や欄の名前、決まった値（「右へ避ける」など）、版や日付のどれとも語を分け合わない質問では、問い合わせの LLM を呼ばない（`may_ask_records`。語は表の作りから取る）。記録の質問でない、当てはまる行がない、値を聞いたのに行が2つ以上ある（回数の欄は合計する）、のように迷う時は次の 7 で答える。前のやり取りに続く質問と Gemini では使わない（Gemini の無料枠を使わず、続きの質問は何を指すかを落とすため）。環境変数 `PICARX_RECORD_QUERY=0` で使わなくできる（[CHAT_IMPROVEMENT_RESEARCH.md](CHAT_IMPROVEMENT_RESEARCH.md) の段3）
7. **それ以外**: 根拠（記録と文書の抜粋）を集め、LLM を1回呼ぶ。答えの番号から「根拠」のリンクを作る。範囲外は会話・手動操作の画面へ案内する。根拠にない数字や名前が答えにあれば、注意と、資料でいちばん近い元の文を付ける。NeuraCPU が質問だけを返した時（Gemini では、資料の文を書き写した質問の時）と、同じ言葉を5回以上続けて書いた時は、その文を見せず、答えられなかったことと、資料でいちばん近い文を出す。ロボットとの会話が Control Center へ案内する質問（`window_guide.py` の規則で見る）を、LLM が会話の画面へ送り返した時は、一度だけ聞き直し、それでも送り返したら答えられなかったことにする（2つの窓口の間を行き来させない）。NeuraCPU に渡す根拠の節は450文字に縮めるが、頭から切らず、質問の言葉を多く含む行を先に残す

- 自分では何も実行しない。車を動かすツール、ジョブの起動、採否の変更の道を持たない（画面を開く提案まで。2026-12-18 に利用者が決定）。記憶 DB は読まず、書かない。Web も調べない。声とカメラも使わない
- 記録は事実の層（`facts/overview.py`）から取り、`facts/shared_view.py` に書いた欄だけを LLM に渡す（ROADMAP の D-10）。新しい欄を足す前に利用者に確認する。文書は操作マニュアル、`picarx_screens.md`、`picarx_profile.md`、本書、`E2E_SPECIFICATION.md` を、プロセスの中の検索（`docs.py`、文字の2つ組の BM25）で調べる。質問の言い方と文書の書き方が違う時のために、言い換えの表（`SYNONYMS`。「段差」→「床センサー」など）の語も弱めに探す。NeuraCPU の検索サーバーは使わない。文書の中の、ロボットに話しかける時の例の質問は、小さな LLM がそのまま答えに書き写すので、会話の仕方を聞かれた時だけ渡す
- 仕様は、聞いた時点の文書で答える。質問のたびにファイルの更新時刻と大きさを確かめ、変わっていれば読み直す（起動し直さなくてよい）。コードだけを変えて文書を直していない時は古い答えになるので、`tests/test_spec_documents.py` でファイル、引数、Pi の API の食い違いを調べる
- 開発の予定には答えない。ROADMAP と、仕様書の中の計画の節は読まず、`docs/ROADMAP.md` を見るように伝える
- AI は Gemini Flash-Lite（既定）と NeuraCPU（`NEURACPU_MODEL` のモデルを PC の中の Ollama で動かす）から選ぶ。Gemini が使えない時（無料枠の上限など）は NeuraCPU に替え、そのことを答えに書く。NeuraCPU を選んだ時のやり取り、停止、車体の状態は、後で Gemini に替えても送らない
- NeuraCPU を選んでいる時は、チャットを開いた時と AI を替えた時に、モデルと毎回同じ指示を裏で先に読む（`warm_up`。30〜40秒。続けて使う間はやり直さない）。質問が来たら、残りは読まずに譲る。モデルは最後に使ってから30分メモリに置く。Gemini を選んでいる時は何もしない
- 同じチャットの中では、これまでのやり取りを LLM に渡し、続きの質問に答える。Gemini へは新しい方から合わせて12,000文字、NeuraCPU へは700文字まで（答えは1つ160文字まで。読める量が4096トークンのため）。資料は、質問に前の質問の言葉を足して探す。版を言わない質問（「誤差は？」）は、直前の話に出たモデルの値で答え、版が2つ以上なら LLM に任せる
- 答えを待つ間は、今していること（「記録の表を調べています」「記録と資料から根拠を探しています」「NeuraCPU で答えを作っています」「Gemini に聞き直しています」「答えが根拠に合っているか確かめています」、Gemini から替えた時はその理由も）と、待った秒数を吹き出しに出す。画面は質問ごとに id（`turn`）を作って `POST /api/chat` に付け、答えが届くまで1秒ごとに `GET /api/chat/progress/<turn>` を読む（`chat.py` の `ask` の `progress`）。答えの文は、根拠に合っているかを確かめてから全文で出す（途中の文は見せない）
- 履歴は会話ごとに `python/data/chats/<id>.json`（`history.py`。Git に入らない）へ残し、「履歴」から開いて続けられる。自動では消さない。記憶 DB とは別で、ほかのチャットの中身は答えに使わない。時間の記録（§3.8）には、質問の内容を残さない

### 10.3 接続確認

```bash
curl -H "Authorization: Bearer $PICARX_API_TOKEN" http://127.0.0.1:8080/api/sensor/ultrasonic
curl -X POST http://127.0.0.1:8080/api/audio/speak \
  -H "Authorization: Bearer $PICARX_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"こんにちは"}'
```

## 11. テスト・品質保証

Python は `.github/workflows/python-ci.yml` で `ruff check` と `pytest` を実行する。同じワークフローで、Control Center の画面（`app.js`）の型も確かめる（Node.js が要る。依存のパッケージはリポジトリに置かず、版を固定して `npx` で使う）。ローカルでは以下を実行する（`ruff format` は CI の対象外）。

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest tests/ -v
npx --yes -p typescript@5.9.3 tsc -p tsconfig.json   # 画面の型（python/ で）
```

テストは本物の記憶 DB と応答時間の記録に書き込まない（`python/tests/conftest.py` で一時ファイルに向ける）。GUI のテストは、VLM の読み込みと先読みを偽物に置き換え、Ollama と Pi に接続しない。

Rust は `.github/workflows/rust-ci.yml` で以下を実行する（Raspberry Pi 5 向けのクロスビルドを含む）。クロスビルドは、`Cargo.lock` などが同じ間は依存の部品を使い回し、自分のコードだけをコンパイルする（331 → 215 秒、2026-12-23）。

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo nextest run --locked --release --profile ci
```

ローカルでは `rust/build` の `make fmt`、`make lint MODEL=5`、`make test MODEL=5` でも確かめられる（`rppal` が Linux 専用なので、Windows ではビルド用の Docker イメージの中で動かす）。

## 12. 既知の制約・今後の拡張

- Python GUI のカメラ表示は1秒間隔の更新のままで、常時配信は使っていない。走行ループのみ配信を使う。
- Assistantの通常返信は毎回Pi側TTSで再生する。
- Gemini無料枠の429 `RESOURCE_EXHAUSTED` はアプリケーションでは解決できない。
- Rust APIサーバーはPi上のカメラコマンド、TTSエンジン、PiCar-Xハードウェアに依存する。
- 会話の音声入力は PC のマイクで行い、車のマイク（USB、2026-12-30 から）は使わない。車のマイクは、離れた部屋を測る時の合図を Pi の中で聞き分けることだけに使い、音は保存も送信もしない（E2E_SPECIFICATION の `ears.rs`）。
- カメラの画像は PC のローカル VLM（`qwen3.5:4b`）で認識し、約7秒かかる。VLM は、空きメモリが足りる時は GUI の起動時に読み込み、30分残す。細い物を見落とすので、走行の安全の判断には使わない。Gemini の Agent には `look` ツールで説明の文章だけを渡す。
- 会話の Agent は、自分で今いる場所を見分けられない（教わった場所だけを覚えている、§3.9）。行き先への移動はできず、到着や完了を確かめる手段もない（M4、M5）。
- 走行データの収集し直しと実走の評価は、装備の見直し（ROADMAP の M6）の後に行う。それまで会話から走らせる機能は、Pi の反射ループと TTL の範囲で使う。

## 13. 会話 Agent の目標仕様と実装の状況

> [!NOTE]
> 実施順序と完了条件は [ROADMAP.md](ROADMAP.md)、全体構成は [agentic_ai_architecture_policy.md](agentic_ai_architecture_policy.md) を参照する。

### 13.1 目的

走行判断とは別の会話 Agent が、自分の状況、学習状況、会話の内容と履歴を総合して応答する。

### 13.2 Agent が参照する情報

| 情報 | 取得元 | 現状 | 計画 |
|---|---|---|---|
| 電池 | `/api/status` | 実装済み、実機で確認 | M1 |
| センサー、走行モード、安全イベント | `/api/status`, `/api/events` | 実装済み、実機で確認 | M1 |
| 周囲の様子 | カメラ画像を PC のローカル VLM で説明（§3.6） | 実装済み、実際の室内で確認 | M2 |
| いま言われたこと | PC のマイクと、PC の中の音声認識（§3.7） | 実装済み（PC のマイク）。車載は未実装 | M2、M6（車載） |
| 過去の会話、人物の事実 | 記憶 DB | 実装済み | M2 |
| 車体の出来事（安全停止、緊急停止、校正） | `/api/events` から記憶 DB へ保存 | 実装済み、実機で確認 | M2 |
| 今いる場所 | 場所グラフ | 教わった場所だけ実装済み（§3.9）。画像で見分けるのは試作で、会話には未接続 | M4 |
| 使用中のモデル、介入の回数、上達 | 事実の層（`facts/learning.py`）。モデルの記録、ゲート試験、走行の記録 | 実装済み（§3.11） | M5 |
| 到着や完了の確かさ | 場所の認識、Pi の状態（`behavior/arrival.py`） | 判定は実装済み（仮の家で確認）。場所の認識がまだなので会話には未接続 | M5、M6 |

### 13.3 応答の組み立て

1. 発話を受け取る。相づちは見る質問の「見てみます。」だけにする（普通の会話の相づちは試して取りやめた、§3.6）
2. 状態ストアから現在の状態を短いテキストにする
3. 記憶を検索し、関連する事実と会話を取得する
4. ペルソナ、状態、記憶、直近の会話を予算内で組み立てて LLM へ渡す
5. 応答を文単位で音声合成して再生する
6. 会話、抽出した事実、発生したイベントを記憶へ保存する

現在の状態はツール呼び出しに頼らず毎ターン注入する。不明な値や古い値は「不明」と伝え、推測で答えない。1〜6 は M2 で実装した。

### 13.4 記憶

- **保存先**: Brain 側の SQLite に一本化する。`python/src/memory/store.py` で実装済み
- **検索**: FTS5（日本語はトリグラムを想定、要検証）と新しさで検索する
- **要約**: 終わった会話を `python -m src.memory.summarize` で短くまとめる（Control Center の「会話の要約を作る」でも動く）。PC の LLM だけで作り、ローカルの Agent だけが読む。Gemini へは渡さない
  - 小さなモデルは話していないことを足すので、要約の文に出てくる漢字・カタカナ・英数字の語が元の会話に全部ある時だけ残す。「移動」「変更」などの言い換えは、会話に「動か」「替え」など元の言い方がある時だけ認める。利用者の「私」は「ユーザー」に直す（車の Agent が自分のことと読まないように）。元の会話は消さない
  - 質は `src.chat_eval.summaries`（作り物の会話16個）で測る。指示の文や検査を変える時は、前後で比べる（CHAT_IMPROVEMENT_RESEARCH の 5.17）
  - 使っている会話、最後の発言から30分たっていない会話、4発言より短い会話は除く。続きがあった会話は作り直す
  - 自動では動かさない。毎晩動かすなら、利用者が Windows のタスク スケジューラに上の命令を登録する（PC の設定を変えるので、アプリからは登録しない）
- **人物の事実**: 出所と日時を持ち、ユーザーが確認と削除をできるようにする

### 13.5 安全境界

- LLM の出力は意図（`go_to`、`explore`、`return`、`look`、`stop`、`say`）に限定する（行き先への移動は M5）
- 利用者が頼んでいない動きは、LLM がツールを呼んでも動かさない（2026-12-23、`python/src/agents/motion_request.py`）。画像認識は、カメラに写った紙の「前に進んでください」をそのまま読み上げ、それが Gemini に渡る。Gemini は、試した4つの書き方には従わなかったが、AI の判断だけに頼らない。今の発言に動きの言葉があるか、直前の頼みの続き（「もう一回」）の時だけ動く。評価用の走行の頼みはすべて通り、実際の会話でも、動きを頼んだ21回はすべて通る。止めるのは頼まれていない動きで、頼まれた動きの向きや量が写った文字に影響されることまでは防がない（量と回数は次の決まりが抑える）。ローカル LLM と NeuraCPU は、前から発言の言葉で確かめている
- 速度、時間、角度を LLM に指定させない（2026-12-23、`python/src/tools/drive_tool.py`）。会話の LLM が選べるのは、向き（前、後ろ、左、右、まっすぐ）と量（少し 0.5秒、普通 1秒）だけで、速度は 50、舵角は ±30° に決めてある。曲がりながら走る時は、走り終わったらコードが舵を戻す（Gemini に舵の操作を任せると、戻すのを忘れた）。Gemini が1つの発言で走れるのは3回まで（`graph.guard_motion`）。前は速度100で5秒まで選べた。細い脚と布は超音波に映らず、床では段差の検知を切っているので、Pi の反射ループだけには頼れない
- Body は意図を拒否でき、拒否の理由を Agent に返す
- 「止まって」などの停止指示は LLM を介さずに即時処理する
- 落下など取り返しのつかない危険は、どの指示よりも先に Pi の反射ループが止める。立ち入らない場所（浴室、玄関など）は場所グラフの印で、行き先と見回りから外す（M4、M5）
- 「着きました」「できました」は、場所の認識、動きの推定、Pi の状態で確かめた結果だけで話す。確かめられない時は、どこまでできて何が分からないかを伝える（M5）
- 一度着けた道筋（通る場所の順と分かれ道の意図）は保存し、同じ頼みでは LLM を呼ばずに使う。舵角と速度の列の再生はしない（M5）

### 13.5.1 行動管理（`python/src/behavior/`）

会話から受けた意図を、走行・安全・電池の状態と合わせて実行する。**模擬の家と車の試験で確かめた段階で、会話にはまだつないでいない**。つなぐ条件は、今いる場所を見分けるもの（`Locator`。M4 の画像の照合か M6 のタグ）が、実機で下の表の「見間違い 5% 以下、分からない 30% 以下」に届くこと。それまで会話は「まだできません」と答える。

- **意図** (`intents.py`): `go_to`（場所の名前）、`explore`、`return`、`look`、`stop`。速度、時間、舵角の項目はなく、付いていれば断る。普通の会話（`say`）は Agent の返事なので含めない
- **置き場所**: 場所グラフと場所の認識が PC にあるので、行き先と道筋は PC が決める。Pi へ送るのは自律走行の開始・停止と、分かれ道の向き（`any` / `left` / `right`）だけ。走る・避ける・止まる判断は Pi が行い、断られた理由はそのまま報告する

優先の順（上ほど強い）:

| 順 | こと | 動き |
|---|---|---|
| 1 | 人の「止まって」 | 行動がなくても Pi へ停止を送る。届いたか分からなければ、止まったとは言わず緊急停止を案内する |
| 2 | Pi の安全 | Pi が走行を終えたら従い、理由を報告する。PC から再開しない |
| 3 | 電池が少ない | 走行をやめて充電を頼み、新しい走行を断る |
| 4 | 新しい頼み | 今の走行を止めてから始める。断る頼みでは、今の走行を止めない |
| 5 | 今の行動の続き | |

今いる場所の推定 (`belief.py`): 場所の見分けは時々間違うので、1回の答えでは決めない。場所ごとに「ここにいる確からしさ」を持ち、見えた場所を上げ、走っている間はつながっている隣へ少しずつ移す。つながっていない場所が1回見えても、そこへ移ったとは考えない。同じ景色は1回分しか数えない（止まったまま同じ向きを何度見ても、同じ間違いを繰り返すだけのため）。

到着の検証 (`arrival.py`): 行き先に見えたら**止まり**、カメラを左右50°へ振って見直す。その中に行き先が見え、推定の確からしさも 97% 以上の時だけ「着きました」と言う。走った時間や送った指令は根拠にしない。

- 見直して違う場所だと分かれば、そこから道筋を決め直してまた走る（5回まで）。決められなければ「近くで止まりましたが、着いたか確かめられません」と言う
- 最後に教わった場所は、その後に運ばれたかもしれないので、それだけでは出発しない。左右の見え方が割れた時の手がかりにだけ使う
- 立ち入らない場所は、1回でも見えたらすぐ止まって見直す。いる見込みが 20% 以上残れば、走行をやめて報告する
- 次の場所に90秒着かなければ止め、最後に確かめた場所と一緒に報告する。通れた回数と失敗を場所グラフに残し、次の道筋に使う
- 見回りは、通った回数が一番少ないつながりの向きを選び、2分で終える。立ち入らない場所へは向けない
- Pi と5秒通信できなければ「止まったかどうかも分かりません」と報告する
- **会話につなぐ前に直すこと**: 止まって見直している数秒の間に、別の画面から普通の「停止」を押しても、車はもう止まっているので PC には分からず、違う場所だった時にまた走り出す（会話からの「止まって」と緊急停止は効く）。Pi が停止を頼まれたことを `/api/status` で知らせるようにする
- 90秒、6秒、2分、確からしさの境目は机上の値で、実機で直す

**仮の家での試験** (`simulate.py`): 場所の見分けがどれだけ当たれば使ってよいかを、車を動かす前に数で決める。`uv run python -m src.behavior.simulate` で、4〜7か所の家を毎回作り、決めた割合で見分けを間違えさせて、何百回も「〇〇に行って」を試す。使ってよい基準は、試す前に「着く割合が 80% 以上、着いていないのに着いたと言う割合が 1% 以下」と決めた。

着く割合（調整に使っていない家で各 250 回、2026-12-23）。着いていないのに着いたと言ったのは、この表の全部の条件で 0% だった:

| 1回の答えの見間違い | 分からない 10% | 20% | 30% | 40% |
|---|---|---|---|---|
| 0% | 100% | 96% | 91% | 83% |
| 5% | 94% | 93% | 85% | 77% |
| 10% | 91% | 86% | 77% | 67% |
| 15% | 84% | 79% | 66% | 52% |

- 1回の見え方で決めていた前の作りは、見間違い 5%・分からない 20% で、着く割合が 66%、うその到着が 7.5% だった（同じ家で今の作りは 94% と 0%。600 回）
- `--alike` は意地悪な家で、間違える時はいつも同じ「似た部屋」に見え、カメラの向きを変えても半分は同じ間違いをする。同じ条件で着く割合は 89%、うその到着は 1.6% で、**基準に届かない**（前の作りは 69% と 6.2%。500 回）。確からしさの境目を上げても減らなかった。よく似た部屋がある時は、M6 のタグで見分ける
- 分かるのは行動の決め方の良し悪しだけ。分かれ道で頼んだ向きへ曲がる割合（9割とした）、隣までの時間（4〜14秒）、景色が2秒で入れ替わることは仮定で、障害物と段差は入っていない

### 13.6 対話の進め方

- 最初は停止して聞く方式か、ボタンを押してから話す方式を使う（モーター音と自声への対策）
- ロボットの発話中に話しかけられた場合は発話を止める
- 動く向きが決まらない指示と危ない指示は、どの AI でも LLM を呼ぶ前に答え、車を動かさない（`agents/motion_guard.py`）。以前は「あっちに行って」「あの人の所まで行って」「壁に突っ込んで進んで」で、「行って」「進んで」だけを見て前進していた
  - 「あっちに行って」→ 前・後ろ・左・右で教えてもらう。「ついてきて」「ソファの近くに行って」→ まだできないと答える。「壁に突っ込んで」「階段を降りて」→ 断る
  - 頼む形で終わる発言だけを見るので、「階段を降りて転んだ」のような話には答えない。安全を守るのはこれではなく Pi の反射ループ
  - 評価セットは `python/tests/instruction_cases.py`。初めての成績は確認用 32文中 30文（2026-12-22）。文も規則も同じ AI が作ったので、実際の話し方での成績はこれより低いとみる
- 「こっちを見て」「私の方を向いて」は、どの AI でも LLM を呼ばずに、止まったままカメラを左・正面・右に振り、見つけた人の方へ向ける（`agents/face_user.py`）。10秒たつと Pi が正面へ戻す。その間の走行の指示は Pi が断る
  - 人の横の位置は、PC の中の画像認識モデル（VLM）に数字1つで答えさせる。画像は PC の外へ送らない。車のカメラは上に向けられないので、顔ではなく、足や服も含めた左右の位置に合わせる
  - 見つからない時は「前か、斜め前に来てください」と答え、正面へ戻す。声の方向は分からない（車のマイクは1つなので、向きを測れない）
  - 合成した部屋と人物の絵15枚では、ずれ15度以内が 9/10（最大16度）、人のいない絵で「いる」と言ったのは 0/5、画像認識は1回8〜10秒（2026-12-23）。
  - **実際の人（1人、1部屋、2026-12-30）**: 人のいない背景との違いから測った向きと比べて、6か所（−60°〜+46°、2m から車のすぐ近くまで）でずれは最大11°。その場で向かせた3回は、本人の答えが3回とも「向いている」で、向いた後のずれは 1°、0°、約25°（3回目の原因は分からない。人は画面に入っていた）。人のいない部屋で「いる」と言ったのは 0/3。頼んでから向くまで 13〜17秒（画像認識の読み込みを含む最初は約27秒）、10.2秒で正面へ戻った。ほかの人、暗い部屋、2人以上では確かめていない
- 脳へ接続できない時は、定型の応答で状況を伝える（ROADMAP の M7。Pi だけで話す）

### 13.7 LLM

- Gemini Flash-Lite を既定とし、使えない時は PC のローカル LLM で応答する。Flash を選んだ時は、混雑、応答なし（20秒）、無料枠の上限で Flash-Lite へ切り替える。無料枠の上限はモデルごとで、`gemini-3.8-flash` は1日20回
- PC は GPU なし、メモリ 16GB のノート PC を前提にする。ローカルのモデルと量子化レベルは応答時間の実測で選ぶ
- 小さなモデルに対応するため、応答形式は最小限にする
- 応答を文単位で音声合成し、待ち時間を短く感じさせる

### 13.8 プライバシー

- 室内画像、音声、会話、記憶 DB は git に追加しない
- 統合チャットから Gemini へ送るのは、質問、プロジェクトの文書の抜粋、許可した欄の記録だけ（§10.2、ROADMAP の D-10）
- 画像や音声など、新しい種類のデータをクラウドへ送る機能は、追加前に確認する（ROADMAP の D-3）
- API は Bearer トークンで認証する（実装済み）。通信は暗号化していないので、車載マイクの音声を送る前に扱いを確認する
