# PiCar-X End-to-End (E2E) 自律走行 & MLOps システム仕様書

本書は、SunFounder PiCar-X において実装された、**「軽量CNNによる画像入力からの直接舵角予測 (End-to-End)」** および **「データ収集・品質管理・モデル管理 (MLOps)」** の現行アーキテクチャと各サブシステムの仕様を定義する。計画は [ROADMAP.md](ROADMAP.md) で管理する。

> [!NOTE]
> - 全体の開発ロードマップ・進捗状況については [ROADMAP.md](ROADMAP.md) を参照してください。
> - 操作の手順は、Control Center の「操作マニュアル」（`python/src/gui/web/static/manual.html`）を参照してください。コマンドは [§7](#7-実行コマンド集-uv前提) にあります。
> - 未修正の課題は [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) を参照してください。

---

## 1. 基本方針 & スコープ

### 1.1 基本思想
- **家庭内フリースペース自律走行**: コース・白線・標識のない家庭内（部屋・廊下・家具の間）を縦横無尽に走行し、障害物や行き止まりを自律回避して開けた空間へナビゲートする。
- **GPU不要 (CPU前提)**: PC・Raspberry PiともにCPUのみで動作する軽量設計。
- **現行アーキテクチャ**: 安全系と自律走行のループは Pi で動く（ROADMAP の M1、D-7）。PC は収集、学習、評価、データの管理と、走行の開始、見守り、引き継ぎを担当する。
  - PC側: データ収集 GUI、データビューア、学習と ONNX 出力、交差検証、モデルの配置、Pi の自律走行の操作（`pi_autopilot.py`）。
  - Raspberry Pi側: Rust/Axum の HTTP サーバー。カメラの常時配信、センサー、反射ループ、自律走行（`tract` で推論、§4.5.1）、走行の記録。
  - 両者の間は HTTP/JSON とカメラの MJPEG 配信。
- **走行データの収集は M6 の後**: 今の装備では、舵0でも左へ曲がる、細い脚と布が超音波に映らない、黒いマットと段差を区別できない。新しい走行データは、装備を見直して直進を確かめてから集める（ROADMAP の D-8、2026-11-17）。

### 1.2 対象外 (スコープ外)
- ❌ **フレーム単位の制御への大規模モデル（Vision Transformer / LLM）の使用**: GPUを要し推論遅延が大きいため採用しない。LLMは行き先などの上位の意図のみを扱う（ROADMAP の M5）。
- ❌ **重厚な3Dシミュレーター（Unreal Engine / CARLA）**: 独立GPUリソースを消費するため採用しない。
- ❌ **大規模時系列ディープラーニング（LSTM/動画モデル）**: 計算コストとメモリ消費を抑えるため除外。

### 1.3 注力分野
- ⭕ **MLOps & 実験管理**: データセット・モデルのバージョン管理と定量評価の自動化。
- ⭕ **継続学習（Human-in-the-loop）**: 失敗ケースの切り出しとデータリバランスによる実走性能向上。
- ⭕ **車載安全系（Safety Layer）**: AI推論に依存しない多重センサーFail-Safeの構築。
- ⭕ **エッジ推論（Rust）**: Raspberry Pi 単体で完結する ONNX 推論（`tract`、2026-11-14 実装、§4.5.1）。
- ⭕ **ツール前提**: Python環境操作は常に `uv`（`uv run` / `uv pip`）を使用する。

---

## 2. 全体構成図

```mermaid
flowchart TD
    subgraph PC["ローカルPC (Python 3.11以上 / uv)"]
        GC["データ収集 GUI<br>(gui_collector.py)"]
        RawData[("生データ<br>data/raw/")]
        DC["データクリーナー<br>(cleaner.py)"]
        CleanData[("クリーンデータ<br>data/processed/")]
        TR["モデル学習 & ONNXエクスポート<br>(train.py)"]
        Models[("モデルレジストリ<br>models/vXXX/")]
        EV["モデル評価<br>(evaluate.py)"]
        CP["MLOps 比較 CLI<br>(compare.py)"]
        AP["自律走行の操作と見守り<br>(pi_autopilot.py)"]
    end

    subgraph Pi["Raspberry Pi (Rust / Axum Server :8080)"]
        API["HTTP API サーバー<br>(/api/*)"]
        AD["自律走行のループ<br>(autopilot/)"]
        Calib[("校正ファイル<br>/opt/picar-x/picar-x.conf")]
        Cam["カメラ常時配信 (rpicam-vid)"]
        US["超音波センサー"]
        HW["サーボ & モーター PWM<br>(自動オフセット補正適用)"]
    end

    GC -- "キーボード / プロコン操縦" --> API
    API -- "Snapshot (Base64 JPEG)" --> GC
    GC --> RawData
    RawData --> DC
    Models -. "残差推論" .-> DC
    DC --> CleanData
    CleanData --> TR
    RawData -. "全結合学習" .-> TR
    TR --> Models
    Models --> EV
    Models --> CP
    RawData & CleanData --> CP
    Models -- "ゲート試験の後に送る" --> AD
    AP -- "開始・停止・行きたい向き" --> API
    API --> AD
    Cam -- "画像" --> AD
    AD -- "舵と速度" --> HW
    Calib -. "自動読込" .-> HW
```

---

## 3. 開発ロードマップについて

計画と進捗は [ROADMAP.md](ROADMAP.md) に集約しています（マイルストーン M0〜M10）。本書の「Step」「Phase」は、コードやコメントで使われている機能 ID です。

---

## 4. 各サブシステム詳細仕様

### 4.1 データ収集サブシステム (`gui_collector.py`)
PC上でカメラ映像をリアルタイム確認しながら手動操縦し、高品質な教師データを記録する。

- **モジュールパス**: `python/src/e2e/gui_collector.py`
- **主要機能**:
  - PySide6 による GUI 操作画面
  - `PicarxClient` (HTTPX 同期通信) を用いたリアルタイム遠隔操作
  - 録画トグル（`R` キー / UIボタン）による必要な走行シーンのみの抽出保存
  - 画像と操舵ラベルの完全同期書き込み
  - 画面（2026-11-19 から、`src/qt_theme.py` の共通の見た目）: 上の帯に記録先、録画の状態（● 録画中）、届いている画像の fps（10 未満は警告の色）、緊急停止。左にカメラと録画のボタン・保存したフレーム数、右に走行の状態（舵角、速さ、前方の距離、意図、動きの確認、プロコン）、前進の速さ（−・＋ のボタンはキーボードの操作を奪わない）、操作の説明。右の列は画面が低い時にスクロールする
- **操作キーアサイン**:
  - `W`: 押している間だけ前進（設定速度）。0.1秒ごとに指令を送り直し、離すと止まる。キーの自動の連打には頼らない（走りながら `A` や `D` を押すと OS が止めるため）
  - `S`: 停止 (車速0)
  - `A` / `D`: 押している間、舵を毎秒60°で左 / 右へ切る（最大 ±35°）。離すと同じ速さで中央へ戻る
  - `X`: ステアリングを即座に中立 (0°)
  - `Q` / `E`: 押している間、意図を左 / 右にする（両方ならおまかせ）
  - `R`: 録画開始 / 一時停止トグル
  - 食い違いが続いて止まった時、`S` で止めた時、Pi が指令を拒否した時は、走行の操作（キーとプロコン）をすべて離すまで走り出さない。ウィンドウから操作が別の場所へ移った時は、すべてのキーを離したとみなして止まる（2026-11-09 から）
- **プロコン（Nintendo Switch Pro Controller）** (`gamepad.py`、2026-11-11 から): SDL（pygame-ce、`e2e` の追加の依存）の GameController として 20ms ごとに読む。面のボタンは位置で読み（`SDL_GAMECONTROLLER_USE_BUTTON_LABELS=0`）、位置からプロコンの刻印を決める。キーボードと同時に使え、前進が後退より優先
  - `A` / `ZR`: 押している間、前進（設定速度）。`B` / `ZL`: 押している間、後退（`DRIVE_SPEED`。後退で車輪が回る最低の速度は未計測のため）。両方なら止まる
  - 左スティックの左右: 倒した量に応じた舵角（中央の15%は無視）。十字キーの左右: 舵をいっぱいまで切る。どちらもキーボードと同じ毎秒60°で目標へ近づける
  - `X`: 停止（`S` と同じ）。`HOME`: 緊急停止（画面の「■ 緊急停止」と同じ）。`＋`: 録画トグル。`－`: 舵を中央へ。`Y` は `B` の隣で押し間違えやすいので使わない
  - `L` / `R`: 押している間、意図（行きたい向き）を左 / 右にする。押していなければ、または両方ならおまかせ。車の動きは変えない（2026-11-12 から）
  - PC に Bluetooth か USB-C でつなぐ。Bluetooth の一覧に出ていても切れていることがあるので、反応しなければ USB-C でつなぐか、削除してペアリングし直す
  - プロコンが抜けたら、押していた操作を離したとみなして止まる。接続と割り当ての確認は `uv run python -m src.e2e.gamepad`
- **保存データ形式**: `python/data/raw/<session_timestamp>/`（git 管理外）
  - `images/frame_xxxxxx.jpg`: 解像度 160×120 の JPEG 画像
  - `labels.jsonl`: 各フレームの JSONL レコード
    ```json
    {
      "index": 1,
      "timestamp": 1729000000.123,
      "frame": "frame_000001.jpg",
      "steering": -0.2857,
      "throttle": 0.5,
      "intent": "any",
      "stream_seq": 1234,
      "distance_cm": 42.3,
      "distance_far": false,
      "floor": [921, 939, 924],
      "battery_v": 7.88,
      "command": {"speed": 40, "steering_deg": -10.0, "since_s": 1.2, "camera_moving": false},
      "motion": {"yaw_rate_dps": -6.1, "expansion_rate": 0.08, "edge_flow_px_s": 14.2,
                 "image_moving": true, "approach_cm_s": 9.8, "...": "..."},
      "motion_check": {"flags": []}
    }
    ```
    - `steering` は最大舵角 ±35° を基準に `-1.0` (最大左折) 〜 `+1.0` (最大右折) に正規化。
    - `throttle` は前進の指令が有効な間だけ `0.5`、後退の指令が有効な間は `-0.5`（2026-11-11 から）、それ以外は `0.0`。`W` は期限 600ms の指令なので、指令が途絶えて止まった後は `0.0` になる（2026-11-08 から。それ以前の記録は止まった後も `0.5`）。
    - `intent` は行きたい向き（`any` / `left` / `right`）。分かれ道でどちらへ行きたいかを、プロコンの `L` / `R`（キーボードは `Q` / `E`）を押している間だけ記録する。上の層（M5 の見回りと行き先）が走行モデルへ渡す値と同じ。走り方は「基本はまっすぐ、塞がれたら空いている側へ曲がる」で、意図があればその向きを選ぶ。記録のない古いフレームは `any` とみなす（2026-11-12 から）。
    - `distance_cm` は超音波の距離。何も捉えていない時は `null`。反射が戻らず遠いと Pi が判断した時は `distance_far` が `true`。
    - `floor` は床センサーの値（左、中央、右）、`battery_v` は電池電圧。どちらも Pi の `/api/status` から、フレームごとに1回読む。読めなかった時は `null`（2026-11-09 から）。
    - `stream_seq` はカメラの常時配信の通し番号。収集はこの配信（約15fps）を使う。番号が飛んでいれば、その間のフレームを取りこぼしている。
    - `command` はそのフレームの時点で有効な指令（期限を含む）、`motion` はカメラの画像の動きと超音波から推定した実際の動き、`motion_check` は指令との食い違い（§4.7）。食い違いのあるフレームは学習から外す。前進の指令がなかったフレーム（`command.speed` か `throttle` が 0 以下。止まっている時と後退中）も学習から外す。止まっている間や後退中の舵角は、その景色で前へ進みながらどう曲がるかの手本にならないため（2026-11-10 から。外した数は `metadata.json` の `skipped_stopped`）。
- **食い違いが続いた時**: 同じ食い違いが1秒続くと、走行を止めて画面に表示し、記憶に「走行を止めた」出来事として残す。
- **収集周期**: `CameraWorker` はカメラの常時配信を受け、フレームごとに Pi の状態を1回読む。実機で 15.0fps、取りこぼしなし（2026-11-09、2026-11-11 の収集でも 15.0fps）。旧方式（静止画と超音波を毎回取得）は中央値で約1秒だった。

---

### 4.2 データセット管理 & 自動クリーニング (`dataset.py`, `cleaner.py`)

#### 4.2.1 複数セッション統合データセット (`training/dataset.py`)
- **モジュールパス**: `python/src/e2e/training/dataset.py`
- **クラス**: `DrivingDataset(Dataset)`
- **ラベルの規則**: `dataset/labels.py`（セッションの探し方、止まっているか、塞がっているか、意図の付け直し、舵角の区分）。学習、データビューア、ゲート試験、データの報告が同じ関数を使う。`torch` を読まないので、学習しない画面が軽い（データビューアの読み込みは 3.8〜4.0 秒・737MB → 0.25 秒・25MB、2026-12-23）
- **仕様**:
  - 引数 `data_dir` に「単一セッション」「複数セッションのリスト」「親ディレクトリ (`data/raw`, `data/processed`)」のいずれを指定しても、配下の `labels.jsonl` を自動探索して1つのデータセットに結合。
  - 各画像のパスをセッションごとに正しく解決。クリーナーの出力のように `source_dir` を持つレコードは、参照先の元のセッションから画像を読む。
  - 各サンプルの `session_id` は元のセッション（分割と集計に使う）。画像を複製していた旧形式の出力は `cleaned_meta.original_session` を使う。
  - 前処理パイプライン:
    1. リサイズ: 120×160 ピクセル (H×W)
    2. Tensor 変換: `[0.0, 1.0]`
    3. 正規化: ImageNet 基準 (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

#### 4.2.2 残差外れ値フィルタ（データクリーナー） (`dataset/cleaner.py`)
- **モジュールパス**: `python/src/e2e/dataset/cleaner.py`
- **クラス / エントリポイント**: `DatasetCleaner`, `clean_dataset()`
- **検出アルゴリズム (Data-Centric AI)**:
  1. 指定された学習済みモデル（`.onnx` または `.pth`）で全フレームのステアリング角 $\hat{y}$ を推論。
  2. 手動入力ラベル $y$ との絶対残差誤差 $e = |\hat{y} - y|$ を算出。
  3. 閾値判定:
     - 絶対誤差閾値 (`--threshold`, デフォルト `0.4` ≒ 約14°以上の乖離) を超えるフレーム
     - またはワーストパーセンタイル (`--top_k_percent`) に該当するフレーム
     これらを「操作遅れ」「衝突後の混乱」「手ブレノイズ」として除外。
- **出力アーティファクト**: `python/data/processed/<output_dir>/`
  - 画像は複製しない（元のデータを唯一の正とする）
  - `labels.jsonl`: クリーニング済みの正常ラベル。各レコードの `source_dir` は元のセッションへの相対パス（相対にできなければ絶対パス）
  - `bad_cases.jsonl`: 除外されたフレーム一覧と除外理由（デバッグ・分析用）
  - `cleaning_report.json`: 除外率、前後MAEの定量的改善レポート
  - `metadata.json`: レジストリ互換の統計メタデータ
- **注意**: モデルと一致しないフレームを除外するため、「前後MAE」は改善して見えやすい。走行性能の改善の根拠には使わない。

#### 4.2.3 手作業のラベル (`dataset/annotations.py`)
- 走行データ（`labels.jsonl`）は書き換えず、人が付けたラベルを `python/data/annotations/<セッションID>.json` に置く（2026-11-16 から）。フレームはファイル名で指す
- フレームごとの値: `tags`（自由なタグ。絞り込みと集計用）、`exclude`（学習と評価に使わない）、`intent`（学習の意図の上書き）、`blocked`（前方が塞がっているかの上書き。`null` は不明にする）、`note`
- 学習（`configs/train.toml` の `annotations = true`）: `exclude` のフレームは舵角にも塞がっているかの学習にも使わない。`intent` と `blocked` は、自動のラベル（意図の付け直し、超音波、引っかかり）より優先する。セッションごとの注釈の中身のハッシュと使った数を、`metadata.json` と交差検証の結果の `annotations` に残す
- 保存は一時ファイルに書いてから置き換える。注釈のファイルを消せば元のデータに戻る

---

### 4.3 モデルアーキテクチャ & 学習 (`training/model.py`, `train.py`)

#### 4.3.1 モデル仕様 (`SmallDrivingCNN`)
CPU推論を想定した4層の軽量CNN（Pi での推論時間は中央値 8.1ms）。

- **入力**: `[Batch, 3, 120, 160]` (RGB画像、ONNX の入力名 `input`) と `[Batch, 3]` (行きたい向き。`any`, `left`, `right` の順の 0 / 1、ONNX の入力名 `intent`、2026-11-12 から)
- **出力**: `[Batch, 1]` (予測ステアリング角, `-1.0` 〜 `+1.0`、ONNX の出力名 `steering`) と `[Batch, 1]` (前方が塞がっている確率 `0.0` 〜 `1.0`、ONNX の出力名 `blocked`、2026-11-14 から)。`blocked` は `metadata.json` の `blocked_output.trained` が true の時だけ意味を持つ
- **前方が塞がっているか**: 共通の 128 次元の特徴から、もう1つの頭（Linear(128 -> 32) + ReLU + Linear(32 -> 1)）でロジットを出す。ONNX ではシグモイドを通した確率を出す。意図には関係しない
- **意図の扱い**: 意図ごとに出力の頭（ヘッド）を分ける分岐型（条件付きの模倣学習）。画像の特徴と1つ目の全結合層は共通で、意図に合う頭の値だけを出す。意図を特徴につなげるだけの形より意図に従わせやすい。意図を省くと `any`。記録に意図のない古いフレームも `any` として学習する
- **ネットワーク構造**:
  ```text
  Input (3, 120, 160)
    │
    ├── Conv2d(3 -> 16, 5x5, stride=2) + BatchNorm2d + ReLU   -> (16, 58, 78)
    ├── Conv2d(16 -> 32, 5x5, stride=2) + BatchNorm2d + ReLU  -> (32, 27, 37)
    ├── Conv2d(32 -> 64, 5x5, stride=2) + BatchNorm2d + ReLU  -> (64, 12, 17)
    ├── Conv2d(64 -> 64, 3x3, stride=1) + BatchNorm2d + ReLU  -> (64, 10, 15)
    │
    ├── AdaptiveAvgPool2d((4, 4)) -> (64, 4, 4) = 1024次元
    ├── Flatten
    ├── Linear(1024 -> 128) + ReLU + Dropout(0.3)               (意図で共通)
    │
    ├── 頭 any  : Linear(128 -> 32) + ReLU + Linear(32 -> 1) + Tanh
    ├── 頭 left : 同上
    ├── 頭 right: 同上
    ├── 出力 = 3つの頭の値と意図の 0 / 1 の積の和（意図の頭の値）
    │
    └── 頭 blocked: Linear(128 -> 32) + ReLU + Linear(32 -> 1)（ロジット）
  ```

**見送った置き換え（2026-12-23、PC の中だけで測定）**: 大量の画像で学習済みの特徴（DINOv2-small、重みは固定）に小さな層を付ける案。8フレームおきの2,098枚を、セッションを1つずつ外して測った。条件が今のモデルの測り方と同じではないので、おおまかな比べである。

| | 今の CNN | DINOv2-small の特徴 |
|---|---|---|
| 塞がれた場面を見つける割合（言った中の正解は約74%） | 62% | 68% |
| 詰まった場面を見つける割合（52枚） | 33% | 12% |
| 舵の誤差 左へ避ける / 右へ避ける（MAE、-1〜1） | 0.280 / 0.323 | 0.326 / 0.311 |

はっきり良くならず、超音波に映らない細い脚で詰まる問題の解決にもならないので、替えない。M6 の距離センサーの代わりにはならない。画像1枚から距離を推定する方法（単眼深度）も、室内で使う研究はあるが、椅子の脚のような細い物での根拠は見つからなかった（[arXiv 2603.28890](https://arxiv.org/html/2603.28890v1)）。

#### 4.3.2 学習仕様 (`training/train.py`)
- **損失関数**: 舵角は Mean Squared Error (MSE Loss)。`blocked_loss_weight` が 0 より大きい時は、前方が塞がっているかの二値交差エントロピーに重みを掛けて足す。舵角の損失は舵角に使えるフレームだけ、塞がっているかの損失はラベルのあるフレームだけで計算する。重みが 0 なら、学習はこの頭がない時とまったく同じになる（乱数の使い方も含めて確認済み）
- **前方が塞がっているかのラベル**: 超音波の距離から自動で付ける。40cm 未満で「塞がっている」、60cm 以上か反射が戻らない（`distance_far`）時は「空いている」、その間と距離のない記録は使わない（`blocked_near_cm`、`blocked_clear_cm`）。止まった、下がった、曲がれなかった（`exclude`）、食い違いの印があるフレームは舵角には使わないが、塞がっているかの学習には使う。細い家具の脚や音を吸う物は超音波で見えないので、「空いている」のラベルにも誤りが混じる。そこで、前へ進む指令なのに動けなかった（`no_motion`）フレームは、超音波によらず「塞がっている」とし、その前後15フレーム（約1秒）の「空いている」は使わない（`blocked_stuck`、既定は true）。交差検証は、しきい値ごとの再現率と適合率、超音波のラベルだけでの指標、引っかかったフレームを画像から当てた割合（`blocked_detail`）も出す
- **曲がりの意図の付け直し** (`turn_intent`、既定の設定は true): 自動収集の曲がりの区間（`policy_state` の `avoid` と `open_turn`）と、その後に舵が中央へ戻るまでの `cruise` のフレームに、曲がった向きを意図として付ける（`dataset.turn_intents`）。どちらへ、いつまで曲がるかは直前の経過で決まり1枚の画像からは分からないため、向きは上の層（自律走行の `avoidance.py`）が意図で与える。記録のままの意図は `intent_recorded` に残る
- **最適化**: Adam (`lr=1e-3`)
- **設定**: `python/configs/train.toml`（エポック数、バッチサイズ、学習率、シード、検証セッション、`blocked_loss_weight`、`blocked_near_cm`、`blocked_clear_cm`、`blocked_stuck`、`turn_intent`、`flip_augment`）。コマンドラインの引数で上書きできる
- **再現性**: シードを固定し、CPU で決定的なアルゴリズムだけを使う。同じデータと設定なら同じ指標になる
- **データ分割**: セッション単位。検証セッションの指定がなければ名前順で最後のセッション。セッションが1つしかない、または検証が空なら学習しない
- **交差検証** (`training/cross_validate.py`): セッションを1つずつ抜いて学習し（エポック数は固定、最後の重み）、抜いたセッションで評価する。モデルの比較はこの値で行う。画像を見ない基準（`baselines`: 常に0°、学習に使ったセッションの意図ごとの平均）も出す。意図が曲がる向きを表すので、モデルは意図ごとの平均より良い必要がある。塞がっているかを学習した時は、再現率、適合率、常に「空いている」と答えた場合の正解率も出す
- **データ拡張**: 左右反転（`flip_augment`、既定は false）。学習用のフレームに、画像を左右反転し、舵角の符号を反転し、意図の左右を入れ替えた複製を加える。評価は元のフレームだけで行う
- **エクスポート**:
  - 最良検証ロスの重み: `best_model.pth`
  - ONNX 形式: `model.onnx` (Opset 17, 入出力動的バッチ対応)
  - メタデータ: `metadata.json`。エポック数、バッチサイズ、最良Val Loss、使用セッション一覧に加え、設定、分割、前処理（入力の大きさ、正規化の値）、検証セッションでの指標、PC での推論時間、データのハッシュ（学習サンプルの中身から計算）と各セッションのマニフェストのハッシュ、git のコミットと未コミットの変更の有無、環境（Python、PyTorch などの版、`uv.lock` のハッシュ）、学習の経過
  - ONNX 出力後にスタックトレース情報を除去する（ローカルのパスが残るのを防ぐため）

---

### 4.4 オフライン評価 & MLOps レジストリ (`evaluation/`, `registry/`)

- **オフライン評価 (`evaluate.py`)**:
  - 平均絶対誤差 (MAE) を正規化スケールおよび実角度（±◯度）で算出。左（-0.15 未満）、直進、右（0.15 超）の別の MAE、隣り合うフレームの予測の差の平均（ふらつき）、PC での推論時間も出す（`evaluation/metrics.py`）。
  - 評価結果を `eval_metrics.json` に自動出力。
  - 指定したディレクトリの全フレームで評価する。学習に使ったデータを指定すると、その分も評価に含まれる。走行性能の指標としては使わない。
- **データセットレジストリ (`registry/dataset.py`)**:
  - セッションごとのフレーム数、走行時間、FPS、直進/左折/右折比率、平均操舵角を自動分析。
- **モデルレジストリ (`registry/models.py`)**:
  - 保存済みモデルのバージョン、エポック数、検証損失、MAE、ONNX/PTH成果物の有無を走査。
- **MLOps 比較 CLI (`registry/compare.py`)**:
  - `uv run python -m src.e2e.registry.compare` でターミナル上に Rawデータセット、Processedデータセット、モデル性能を表形式で一覧表示。モデルの表には、データのハッシュと git のコミットの先頭も出す。
- **来歴（トレーサビリティ） (`registry/lineage.py`)**:
  - 記録だけから、セッション → 手作業のラベル → モデル → 交差検証 → Pi での走行 をつなぐ。セッションとモデルは `metadata.json` の `split`、ラベルは `data.annotations.hashes`、交差検証は学習データのハッシュ（`data_fingerprint`）が同じもの、走行は `run.json` の `model_version` でつなぐ。読むだけで、データのフォルダには書かない（`registry/dataset.py` と違い `metadata.json` を書き直さない）。
  - モデルごとに確かめる: ONNX の有無、前処理の値、コードのコミットと未コミットの変更、学習データが学習時のままか（記録したマニフェストのハッシュと今のマニフェストの比較）、学習後のラベルの変更、走行の記録と学習データのハッシュの食い違い。全ファイルのハッシュで確かめ直す `verify_model_data` もある（Control Center の「データを検証」）。
  - 最新 = 作成の時刻（`metadata.json` の `created_at`。ない古いモデルはファイルの時刻）が最も新しい版。有効 = ステージが `approved` で、確認に誤り（error）がない版。
  - Control Center から学習したモデルは、作ったジョブ（コマンド、時刻、結果、`data/jobs/<id>.json`）ともつなぐ。
  - 車体の版もつなぐ（下の「車体の版」）。違う版のデータを混ぜて学習したモデル、学習データの版と今の版が違うモデル、記録した後に版の中身が書き換えられたものに注意（warn）を付ける。版が1つも登録されていなければ何も言わない。
  - `uv run python -m src.e2e.registry.lineage --summary` で要約を JSON で出す。
- **車体の版 (`registry/body.py`、`configs/body.toml`)**（2026-11-21）:
  - 走行データは集めた車体（装備と校正）で意味が変わるので、車体の版を `configs/body.toml` に人が書いて残す。各版は `id`、`since`（使い始めた日時）、`title`、`equipment`、`calibration`（Pi の `~/.env` などの実機の値の写し）、`notes`。ある時刻の版は、その時刻より前で最後の版。既存の版は書き換えず、変えたら新しい版を足す（`uv run python -m src.e2e.registry.body add --id b4 --title … --set motor_balance=0`、一覧は `show`）。
  - 収集（`gui_collector`、`auto_collector`）の開始時に、その時の版をセッションの `body.json` に書く（版の id、中身のハッシュ、装備と校正の写し）。`body.json` のない古いセッションと、走行（`run.json` の `started_at`）は日時から版を決める。版のファイルが読めなくても収集と学習は止めない。
  - 学習は `metadata.json` の `body` に、セッションごとの版と各版の中身のハッシュを残す。
  - 今の版は b3（2026-11-17、`MOTOR_BALANCE` を 0 に戻した）。M6 で装備や校正を変えたら、走行データを集め直す前に新しい版を登録する。
- **ステージと配置の記録 (`registry/stages.py`)**:
  - 採否は `models/registry.json` に置き、モデルと一緒に git で残す。`candidate`（候補、既定）、`approved`（有効）、`rejected`（却下）、`archived`（廃止）。変えるたびに前後のステージ、時刻、理由を履歴に足す。
  - `src.e2e.deploy.pi` の `push`（使用中にする）、`push --no_activate`（`install`）、`rollback` の結果を `data/deployments.jsonl` に追記する。接続先のホスト名は残さない。push で積み、rollback で1つ戻して、記録からわかる Pi の使用中の版を出す。記録の外で Pi を操作すると合わないので、Pi の最後の走行の版とも並べて見せる。
- **ゲート試験（回帰テスト） (`evaluation/gate.py`)**（2026-11-23）:
  - データビューアのタグで場面を選ぶ。`gate:left`、`gate:right`（ぶつかった、詰まった、避け損ねた場面。避けるべき向き）、`gate:straight`（普通にまっすぐ走れた場面）。英語の別名 `gate:left` / `gate:right` / `gate:straight` も使える。1つのフレームに矛盾するタグがあれば試験を始めない。学習から除外したフレームにも付けられる（試験は学習と別に使う）。
  - Pi へ送る `model.onnx` を、学習と同じ前処理（`metadata.json` の値）で1フレームずつ動かす。モデルへ渡す意図はタグで決める（左右へ避ける場面はその向き、まっすぐは `any`。記録の意図は人がパッドで押していた向きで場面の正解とは限らないので使わない）。走行モデルは向きを意図で受け取り、`any` ではまっすぐ進むので、「渡された向きへはっきり切るか」と「何も渡されない時に勝手に曲がらないか」を確かめる。左右は意図の向きへ 5.25°（`STRAIGHT_LIMIT`）以上切れば、まっすぐは舵角の大きさが 5.25°以下なら合格。
  - 合格の条件（提案値）: 避ける場面とまっすぐの場面がそれぞれ5フレーム以上、合格率が左右 70%・まっすぐ 90% 以上、比べる元より種類ごとに 5 ポイントを超えて下がらない。加えて、画像を見て舵を決めている（次の項目）。比べる元は、配置の記録で Pi が使用中の版、なければ有効（`approved`）の最新の版（`--baseline` で指定、`none` で比べない）。前は合格し今回は不合格になったフレームを一覧にする。
  - **画像を見ているか**（2026-12-23）: 選んだ場面の合否だけでは、画像を見ないモデルを見分けられない。意図ごとに決まった舵角（自動収集の平均は左 -18.8°、おまかせ 0°、右 14.1°）を返すだけで、144フレームすべてに合格した。そこで、学習に使っていない走行の記録（`metadata.json` の `val_sessions`）で、左と右の意図それぞれの舵角の誤差を、画像を見ない答えのうち誤差が最も小さいもの（その記録の舵角の中央値）と比べ、小さくなければ不合格にする。v006 は左 8.7°（見ない答え 12.5°）、右 9.6°（同 12.7°）で、画像を使っている。記録が手元にない時、左右どちらかの意図のフレームが30に満たない時も不合格にする（確かめられないモデルは送らない。人が理由を付ければ送れる）。
  - 結果は `models/<版>/gate.json`（フレームの名前と数値のみ。画像は含まない）。`model.onnx` のハッシュを残し、試した後にモデルが変わった結果は来歴で注意（warn）にする。Control Center のモデル詳細に合否と種類ごとの合格率を出す。
  - `deploy.pi push` は送る前に試験をし、不合格か試験ができない時は理由を表示して送らず、配置の記録に `gate failed: …` を残す。人が `--skip_gate "<理由>"` を付けた時だけ試験なしで送り、理由を記録に残す。
  - 記録した画像の再生なので、モデルの判断で次の画像が変わる閉じたループは試せない。走行全体の再生は M7 の記録装置で画像が残るようになってから。
- **マニフェスト (`dataset/manifest.py`)**:
  - 走行データはセッション単位で追記のみとする。各セッションに `manifest.json`（ファイルごとの SHA256 と大きさ、全体のハッシュ）を作り、`--verify` で変更、欠落、追加を検出する。`metadata.json` は集計から作り直せるので対象外。既存のマニフェストは書き換えない。
- **バックアップ (`python/src/backup.py`)**:
  - `python/data`、`python/models`、`data` の新しいファイルと変わったファイルを、`PICARX_BACKUP_DIR`（Control Center の「設定」の「バックアップ先」）へ写す。Control Center とランチャーの「バックアップを取る」から動かす。写し先のファイルは消さない。記憶 DB は SQLite の仕組みで写すので、会話の画面を開いたままでよく、1つ前の写しも残す（`.prev`）。`--verify` で中身を比べ、`--restore_to <空のフォルダ>` で戻す
  - 家の中の画像と会話を含むので、クラウドと同期するフォルダは断る。リポジトリと同じドライブの時は注意を出す
  - 最後に取った日時を `python/data/backup.json` に残し、その後に走行データ・走行・モデルが増えるか、30日たつと、概要の「確認すること」に出す。2026-12-23 に、前のスクリプト（`scripts/backup.ps1`）から置き換えた。前は手で動かすだけで、取り忘れても気づけなかった

---

### 4.5 自律走行と安全機能の実行場所

走行のループも、止める判断も、Pi で動く（自律走行は §4.5.1）。

PC で推論して Pi へ指令を送る `autonomous_driver.py` は、2026-12-23 に外した。2026-11-14 に走行のループを Pi へ移してからの実走13回はすべて Pi で走り、同じ処理が Pi にあるため（必要になれば Git の履歴から戻せる）。その時の記録は `data/disengagements/`（介入の前の画像、2026-10-26〜11-04）と `data/cycle_profiles/` に残っている。舵の値はモデルの出力で、人の修正ではないので、学習には使わない。

- **旧方式の実測周期（2026-11-03 のログ解析）**: フレーム間隔の中央値 **1.14秒**、p10 1.04秒、p90 2.59秒（2,930間隔）。主な原因は撮影ごとの `rpicam-still` 起動と推定する。常時配信に変えると、PC での推論でも **15.0Hz**（p50、p95 88.1ms、2026-11-04 実機。ROADMAP の M1）になった。

#### 安全機能の実行場所

| 機能 | 実行場所 | タイミング | 備考 |
|---|---|---|---|
| 走行の可否判定 | Pi (Rust) | `move` を受信した時 | 緊急停止、反射ループの停止、下記の危険や不明な値があれば 409 |
| 超音波停止（15cm） | Pi (Rust) | 反射ループ（目標 40Hz）、前進時 | 値が 300ms より古ければ不明として止める。反射が戻らない時は「遠い」として前進を許可し、速度を60までに抑える。音を吸う物にはぶつかる恐れがある。 |
| 段差検知 | Pi (Rust) | 反射ループ、前進時 | 床の値から校正。センサーごとに床の35%（上限300）未満で段差。後退は妨げない |
| 床センサーの異常 | Pi (Rust) | 反射ループ、前後とも | 値が 200ms より古ければ止める |
| カメラの向き | Pi (Rust) | 走行の開始時、反射ループ | 車体の向いている方を見ないまま走らないように、カメラが正面を向いて 0.6 秒たつまで前進・後退を拒否する（`camera_turned`）。走行中、自律走行中、緊急停止中はカメラを振れない。PC からの指示が途絶えたら、期限切れで正面へ戻す。自律走行は、始める前に正面へ戻す |
| TTL による停止 | Pi (Rust) | 反射ループ | `ttl_ms` は 50〜1000。PC が切断されても止まる |
| 通常停止 `/api/drive/stop` | Pi (Rust) | 受信時 | モーターを止める。以後の走行は拒否しない（走行ループの一時停止に使用） |
| 緊急停止 `/api/drive/emergency_stop` | Pi (Rust) | 受信時 | 解除 API が呼ばれるまで前進・後退を拒否する |
| 終了時の停止 | Pi (Rust) | SIGINT、SIGTERM | モーターを止めて終了する。SIGKILL や電源断では実行されない |
| API トークンの検証 | Pi (Rust) | 全要求 | PC の `ROBOT_API_TOKEN` と Pi の `PICARX_API_TOKEN` を一致させる |
| 速度を落とす（舵を切る時、障害物の近く） | Pi (Rust) | 自律走行のループごと | `speed.rs`。手動の指令には掛からない |
| 直前軌跡の後退 | Pi (Rust) | 自律走行で、段差か行き止まりの時 | `trajectory.rs`。記録のない範囲へは後退しない |
| 引っかかりの検出 | Pi (Rust) | 自律走行のループごと | `stuck.rs` |
| 指令と実際の動きの食い違い | PC (Python) | データ収集の間 | §4.7。約0.3秒前のフレームと比べる。1秒続くと止める |

---

### 4.5.1 Pi 上の自律走行 (`rust/src/autopilot/`)

走行のループごと Pi で動かす（2026-11-14 に決定）。走行サーバーの中の別のスレッドで行う。PC がなくても走れ、Wi-Fi の遅れの影響も受けない。

- **1周の流れ**: カメラの新しいフレームを待つ → 人の指令が来ていれば何もしない → 前へ進めるかを安全の判定で確かめる（障害物なら避ける向きを切り替え、約1秒止められたままなら後退。段差なら後退して段差の反対側へ向きを変える。センサーの値が不明なら待つ。緊急停止なら終える） → 前処理 → 引っかかりの確認 → 推論と避ける判断 → 速度を決めて指令（TTL 400ms）
- **前処理** (`preprocess.rs`): 320x240 の JPEG を復号し、2x2 の平均で 160x120 へ縮め、マニフェストの値で正規化する。PC の OpenCV と同じ計算（ちょうど半分の INTER_LINEAR）
- **推論** (`model.rs`): `tract-onnx` 0.21。読み込む前にマニフェストの各ファイルの SHA256、入力の大きさ、意図の順番、出力の名前を確かめ、合わなければ読み込まない。学習していない `blocked` の出力は使わない
- **避ける判断** (`avoidance.rs`): PC の `avoidance.py` と同じ規則と値
- **速度** (`speed.rs`): 舵を切るほど、障害物に近いほど、最低の速さ（40）へ落とす。反射が戻らない時は距離なしとして扱う
- **後退** (`trajectory.rs`): 記録した前進の軌跡の範囲だけ、同じ舵角で戻る。周期が速くて1段が 50ms より短い時はまとめる
- **引っかかり** (`stuck.rs`): 40x30 の明るさで 0.5 秒前の画像と比べ、差の平均が 2.5 未満の状態が 0.3 秒続いたら、引っかかったとして記録し、避ける向きを切り替えて後退する。30 秒に3回なら走行を終える
- **人の引き継ぎ**: 走行中に `/api/drive/move` か `/api/drive/steer` が来たら、自律の指令を止める（`human_takeover` を記録）。推論の途中や後退の途中に引き継がれたら、自律の指令は出さない。人の指令が 1.5 秒途絶えたら、曲がりの途中の判断を捨てて自律に戻る。PC の `pi_autopilot --gamepad` は、人がパッドの `＋` を押すか8秒何も触らないまで人の操作を送り続ける。`/api/drive/stop` と緊急停止では走行を終える（`manual_intervention`）
- **避ける間の舵**: 避けている間は、意図の向きへ少なくとも20°切る（`AVOID_MIN_STEER_DEG`。モデルがそれより強く切っていればモデルのまま）。速度も実際に切る舵角で決める
- **抜け出せない時**: 段差では軌跡に沿って1回だけ下がり、下がっても段差のまま、下がる軌跡がない、60秒に2回目の段差、のどれか。引っかかりが30秒に3回。後退して抜ける動作が30秒に4回を超える。これらで走行を終える。`wait_for_help`（`pi_autopilot --gamepad` の時）なら、終えずに止まって人を待つ（状態 `needs_help`、180秒で終える）。PC は音、パッドの振動、表示で「介入してください」と知らせる。人が抜け出させて手を離すと、数えと軌跡をやり直して自律に戻る
- **開始時の床の校正**: 一番明るいセンサーの 40% より暗いセンサーがあれば校正を断る（コードやマットの上で校正すると閾値が低くなりすぎるため）。PC は断られた理由を表示する。黒いマットは段差と区別できないので、段差のない床で走らせる時は走行サーバーを `PICARX_DISABLE_CLIFF_GUARD=1` で起動する（PC が表示で知らせる）
- **走行の記録** (`runlog.rs`): `~/picarx/runs/<run_id>/` に書く（`PICARX_RUNS_DIR`）。`run.json`（`model_version` と `data_fingerprint` はマニフェストから、終えた理由 `end_reason`（英語の文。画面と会話では `python/src/e2e/end_reasons.py` が日本語にする）、走行サーバーのビルドのコミット `code.server`）、`interventions.jsonl`（段差は床センサーの値と閾値、障害物は距離も残す）、`cycles.jsonl`（1周ごとの距離、モデルの舵角 `model_deg`、実際の舵角、速度、意図、避ける状態、画像の変化、推論時間）。書くたびにディスクへ確定させる（電源を切っても残る）。PC へは `deploy.pi pull-runs` で持ってくる
- **モデルの版** (`store.rs`、`picar-x-rust model ...`): `~/picarx/models/versions/<版>/` に置き、`current` のシンボリックリンクを張り替えて一度に切り替える。使用中と前の2つの版を残す。走行サーバーは `current` を読むだけ（`PICARX_MODELS_DIR`）
- **窓口**: `POST /api/autopilot/start`（`speed`、`min_speed`、`intent`）、`POST /api/autopilot/stop`（`intervention`）、`POST /api/autopilot/intent`、`GET /api/autopilot/status`、`GET /api/autopilot/model`
- **PC 側**: `src/e2e/pi_autopilot.py`（始める、見守る、止める、パッドでの引き継ぎと修正操作の記録）、`src/e2e/deploy/`（バンドルの作成、送信、戻し、走行の記録の取り込み）
- **制限**: 地図（占有格子）と画面の表示は Pi では作らない。引っかかりの確認は画像の変化だけで、PC の動きの確認（特徴点の流れ、曲がり方の食い違い）は移していない

### 4.5.2 走行の記録装置 (`rust/src/recorder.rs`)

直前の画像とセンサー値をメモリに持ち、何かが起きた時の前後だけを SD カードへ残す。全部を残さないのは、SD カードの容量と書き込みの寿命、室内の写真を必要以上に残さないため。

- **きっかけ**: 反射ループの安全停止（期限切れは除く）、緊急停止、自律走行の介入（人の引き継ぎ、障害物、段差、引っかかり）。直前の20秒に一度も走っていなければ残さない
- **長さ**: きっかけの前20秒と後5秒。続けて起きたら1つにまとめ、60秒まで
- **形**: `~/picarx/clips/<日時>/`（`PICARX_CLIPS_DIR`）に `clip.json`（形式の版 `format`、きっかけの一覧 `triggers`。`run_id` で走行の記録とつながる）、`frames.jsonl`（1行ごとに、始まりからの秒 `t`、距離、床、電池、向き、速度、舵角、画像の名前 `image`）、`frames/NNNNNN.jpg`（カメラの JPEG をそのまま）
- **上限**: 200個、合計 500MB。超えたら古いものから消す。SD カードの空きが 1GB 未満なら書かない。別の名前で書いてから付け替えるので、電源が切れても半端な記録は残らない
- **カメラ**: 記録装置はカメラを動かさない。ほかの要求で動いている間の画像だけを使う。画像がない間も、0.2秒ごとにセンサー値を残す
- **取り込み**: `deploy.pi pull-clips` で PC の `data/clips` へ持ってくる（git の対象外）
- **実機では未確認**: 記録中の走行ループの速さ（`src.e2e.pi_headroom`）

### 4.5.3 systemd のサービス (`scripts/pi/picarx.service`)

走行サーバーを、書けるフォルダを `runs` と `clips` だけに絞って動かす。モデルのフォルダは読み取りだけになるので、走行サーバーに問題があってもモデルを書き換えられない。版の切り替えは、ssh で入った人の `picar-x-rust model ...` だけが行う。異常終了したら3秒後に起動し直す（起動しても車は動かない）。

設置は Pi で1回だけ、利用者が行う: 2つのファイルを Pi へ送り、`sudo sh install-service.sh`。設置しても、自動では起動しない。設置した後は `deploy.pi_server start` / `stop` がこのサービスを使い、段差の検知を切るかは起動のたびに `~/picarx/server.env` へ書き直す（床用の設定を次へ持ち越さない）。設置していなければ今までどおり動く。**実機では未確認**。

### 4.6 ハードウェア校正自動補正レイヤー (`rust/src/picarx/core.rs`)

PiCar-X実機のサーボモーターギア個体差（数度の傾き）と、左右の後輪の速さの差を吸収する機構。値は今は手で測って設定する。走りながら記録から推定して直す仕組みは ROADMAP の M4「走りながらの自動校正」で計画している。

- **校正設定ファイルの自動読み込み**:
  - 起動時に `/opt/picar-x/picar-x.conf`、`/etc/picar-x/picar-x.conf`、`~/.config/picar-x/picar-x.conf` を自動探索。
  - `picarx_cam_pan_servo`, `picarx_cam_tilt_servo`, `picarx_dir_servo` をパース。
- **環境変数オーバーライド**:
  - `CAM_PAN_OFFSET`, `CAM_TILT_OFFSET`, `DIR_SERVO_OFFSET` での上書きに対応。
- **駆動時の自動オフセット加算**:
  ```rust
  set_cam_pan_angle(pan_offset - angle);  // サーボは正の値で左へ回るので、正が右になるよう逆にする
  set_cam_tilt_angle(angle + tilt_offset);
  set_dir_servo_angle(angle + dir_offset);
  ```
  これにより、Rustサーバー起動直後からカメラが正確に真正面を向き、直進操舵のズレが排除される。
- **後輪の速さ** (`try_drive`):
  - 舵を切っている時は内側の車輪を遅くする（`wheel_speeds`。舵角 θ の時、内側は速度 ×(100−|θ|)/100）。
  - その後に `MOTOR_BALANCE`（%、±30まで、既定0）で左右の差を補正する（`balance_wheels`、2026-11-11 から）。正なら右輪を、負なら左輪をその分だけ遅くする。正は右へ寄せる向きで `DIR_SERVO_OFFSET` と同じ。前進と後退の両方に効く。
  - 起動時に `✓ Servo offsets applied: Dir=…` と `✓ Motor balance applied: …%` を表示する。
- **今の実機の値**（Pi の `~/.env` にだけあり、リポジトリには含まれない）: `DIR_SERVO_OFFSET=6`。`MOTOR_BALANCE` は 2026-11-11 に 10 にして直進3秒で −0.8° だったが、2026-11-16 には同じ値で3秒 −23.8°（毎秒約 −14°）まで左へ寄った。0 に戻すと決めたが、2026-12-29 に見ると 20 になっていた（12-16 の起動の時も 20。理由は分からない。この間に走行データは集めていない）。20 でも曲がる速さの中央値は毎秒 −14.1°（`forward --seconds 3`、測れた約1.6秒で −20.2°、1回）で、10 の時（中央値 −13.8°）と変わらない。同じ日に 0 へ戻して同じ条件で測ると、中央値 −16.0°、−18.9° で、やはり変わらない（その前の1回は、PC との通信が途切れて途中で止まったので使わない）。左寄りは後輪の速さの差の補正では直らないので、M6 の前輪の点検とジャイロで直す。前輪は舵0で左を向かず、手で回した回り方も左右同じ。調整は M6（前輪の点検、ジャイロ）まで行わず、0 に戻すと決めた（利用者の判断）。

### 4.6.1 機体の構成表 (`configs/machine.toml`、`registry/machine.py`)

今の機体に付いている部品と動きの範囲を書き、そこから使える機能と安全の設定を組み立てる。部品が足りない機能には、足りない物を理由として付ける。

- **安全は厳しい側へ倒す**: 前の距離を測れなければ前進させない。床を見られなければ、落ちる所で走らせない。後ろを測れなければ、後退は通った跡だけにする。機械で守れないことは「人が守ること」として出す
- **走行中の安全には使わない**: Pi の走行サーバーは自分の値で守る。表と走行サーバーの値（止まる距離、カメラの振れ幅、速度の上限）が同じことは、`python/tests/test_e2e_machine.py` が Rust のソースと比べて確かめる。値がずれたら CI が失敗する
- **`body.toml` との違い**: `body.toml` は装備と校正の履歴で、走行データの来歴に使う。`machine.toml` は今の機体だけを書く

---

### 4.7 指令と実際の動きの食い違いの検出 (`motion/`)

PiCar-X には車輪の回転数を測るセンサーがないので、カメラの画像の動きと超音波の距離から実際の動きを推定し、指令と比べる（ROADMAP の M3）。

- **画像の動き (`motion/estimator.py`)**: 160×120 のグレースケールで特徴点を追跡し（Lucas-Kanade、行きと帰りで戻らない点を除く）、平行移動 + 拡大 + 回転のモデルを RANSAC で当てはめる。人など一部だけの動きは外れ値になる。
  - 約0.3秒前のフレームと比べ、毎秒の値に直す（周期によらず同じしきい値を使うため）
  - 向きの変化（度/秒）: 景色の横のずれ × 水平画角 / 160。右回りが正。水平画角は 53.5°（OV5647 の値。未校正）
  - 拡大の速さ: 前進で正。単眼なので距離（cm）は分からない
  - 超音波の距離の変化: 150cm 以内で、変化が毎秒 100cm 以下の時だけ使う
  - 特徴点が12個未満、または追跡できない時は「不明」
  - PC で1フレーム約1.3ms
- **食い違いの判定 (`motion/checker.py`)**: 指令が変わってから0.5秒は判定しない。カメラを動かしている間も判定しない。
  - `no_motion`: 速度40（`MIN_MOVING_SPEED`。車が確実に進む最低の速度）以上の指令なのに、画像が動かず、超音波の距離も変わらない（超音波が使えなければ画像だけで判断）。画像が不明で超音波も使えなければ不明
  - `turn_mismatch`: 舵角15°以上で逆向きに毎秒8°より速く曲がった。舵角3°以下で毎秒15°より速く曲がった。後退では向きを反転して比べる。速度と軸距を校正した後は、自転車モデルで想定した量と比べ、0.5〜2倍の外なら食い違い
  - `uncommanded_motion`: 停止中に、特徴点の60%以上がそろって動いた（景色全体が動いた）。超音波の距離が変わらなければカメラだけが動いたとみなして不明にする
  - 同じ食い違いが1秒続くと「続いている」とする
  - しきい値はすべて提案値で、床に印を付けたコースとわざと空転させる試験で校正する
- **監視 (`motion/monitor.py`)**: 送った指令を期限（TTL）を含めて追い（`CommandState`）、続いた食い違いを一度だけ知らせる。収集 GUI、自動収集、`m3_check` で共通に使う。記憶には種類 `motion_mismatch` の出来事として残す。
- **設定 (`configs/motion.toml`)**: しきい値、水平画角、速度と軸距。収集 GUI と自律走行が起動時に読む。実機の計測（`src.e2e.m3_check`）で校正する。
- **実機の計測 (`m3_check.py`)**: 場面（静止、人が横切る、押される、直進、旋回、車輪を浮かせる）ごとに推定値と判定を記録し、`calibrate` で設定の値を提案する。手順は ROADMAP の M3。
- **記録の解析 (`motion/analyze.py`)**: 記録したセッションを後から解析し、`data/derived/motion/<session_id>.jsonl` に書く（セッションは追記のみなので書き換えない）。旧形式の記録は指令の期限が分からないので、`no_motion` が多く出る。

---

## 5. 機能の詳細

計画と進み具合は [ROADMAP.md](ROADMAP.md) を正とする。ここでは実装内容と制限を記載する。

### Phase 1: 軽量 MLOps & モデルレジストリ
- **Dataset Registry (`registry/dataset.py`)**: 各走行ログの統計情報（総フレーム数、走行時間、FPS、直進/左折/右折比率、平均舵角）を算出。
- **Model Registry (`registry/models.py`)**: `models/vXXX` の学習設定、エポック数、検証損失、MAE を一覧化。
- **Model Comparator CLI (`registry/compare.py`)**: `uv run python -m src.e2e.registry.compare` で表形式に表示。
- **制限**: 実走の指標（介入回数など）は扱わない。

---

### Phase 2: データ収集と再学習
1. **介入の記録**: 走行の記録は Pi が書く（`rust/src/autopilot/runlog.rs`、§4.5.1）。人の修正操作は、`pi_autopilot --gamepad` での引き継ぎの間の画像と操作を PC が `data/interventions/` に残す（`intervention.py`、2026-11-14）。
2. **Dataset Merging**: 複数セッションの統合学習に対応。
3. **Retraining Pipeline**: 学習、クリーニング、再学習の流れは実装済み。それまでの走行データ、`clean_v1`/`clean_v2`、モデル `v001`〜`v005` は、走り方の決まりを変えたため 2026-11-12 にバックアップも含めて削除した。
   - 今の走行データは、新しい決まりで 2026-11-13 に集めた8セッション。今の数は Control Center の「データ」で確かめる。

---

### Phase 3: 安全機能と空間マッピング
停止に関わる機能と、走行中の速度・後退・引っかかりの判断は Pi で動く（[§4.5](#45-自律走行と安全機能の実行場所)）。Phase 3.2（速度）、3.3（通信の見張り）、3.4（軌跡の後退）、3.6（引っかかり）の PC 側の部品は、2026-12-23 に外した。

1. **Phase 3.1: 段差検知（Pi へ移管）**: 底面グレースケールのいずれかが校正値未満なら段差と判定して止める。閾値は走行の開始時に今いる床で校正する。実機の段差試験は合格（§9.1）。黒いマットは段差と区別できない。
2. **Phase 3.5: 占有格子 (`mapping/occupancy_grid.py`)**: 推測航法と前方超音波から 2D 地図を作り、時間で減衰させる。地図は `.npz` に保存できる。速度の係数とホイールベースは `configs/motion.toml` の実測を使う。車を走らせずに確かめるには、`uv run python -m src.e2e.mapping.replay --run data/runs/<走行ID>` で Pi の走行の記録と人の修正操作から地図を描き直し、`--map <file>.npz` で保存した地図を開く。描き直した地図は `mapping/picture.py` が「環境マップ」と「信頼度マップ」の2枚に描く。信頼度は、超音波を左右 10° ずつの扇形とみなし、違う場所か違う向きから測った回数を 2.5cm のマスごとに数えて、高（3回以上一致）、低（2回以下）、矛盾（食い違いの少ない方が2回以上かつ全体の4分の1以上）に分ける。推測航法のずれは含まない。
   - **制限**: エンコーダーと IMU がなく、スリップによるズレが蓄積する。続きから使う時は、前回の終わりの位置と向きに車を置く。
3. **場所グラフ (`places/graph.py`)**: 家の中の場所（名前、別名、立ち入らない印、階）と、つながりを持つ。つながりは向きごとに、出る時に走行モデルへ渡す意図と、通れた回数・失敗の回数を持つ。道筋は通る場所が一番少ないものを選び、立ち入らない場所は通らない。保存先は `data/places/graph.json`（Git に入らない）。会話（APPLICATION_SPECIFICATION の 3.9）か `python -m src.e2e.places.graph` で足す。つながりを足せるのはコマンドだけ。
   - **床の普段の値 (`places/floor.py`)**: 場所ごとに、校正した床の値（左、中央、右）を新しい順に10個まで覚える。次に校正した値が、覚えたどれとも1.6倍より離れていれば「普段の床と違う」と知らせる。同じ白い床でも日によって約1.25倍違い、敷物やコードとの違いは2倍を超えるため、その間に置いた
     - **Pi の判断は変えない**: 閾値の計算（床の35%、上限300）、校正を断る下限（60）、段差で止まる判断は Pi だけが持つ。覚えた値を閾値として Pi へ送らない。場所を間違えた時に段差を見逃すため
     - 違う床の値は、人が `--accept` を付けた時だけ覚える。自動で混ぜると基準が少しずつずれる
     - 自律走行では `pi_autopilot --place リビング` の時に比べ、知らせるだけで止めない。1.6倍は机上の値で、**実機の敷物では未確認**
8. **場所の認識の試作 (`places/images.py`, `places/carry_gui.py`, `places/recognize.py`)**: 見回した画像が、教えた場所のどこかを当てる。まだ会話や走行では使わない。
   - **画像**: 1回の収集を「訪問」として `data/places/images/<日時>/` に残す（Git に入らず、PC の外へ送らない）。`look` は床に置いて左・正面・右の3枚を1問とし、`carry` は手で運びながら1秒に1枚のぶれの少ない画像を残し、5秒分を1問とする。手で集める時は画面（`places/carry_gui.py`）を使う。1か所で15秒かけて1周し、始まり・半分・終わりを車の声と PC の音で知らせる。回った角度を画像の動きから推定し、270°未満、540°超、画像の途切れは保存せずにやり直す（2回やり直しても角度が合わなければ印を付けて残す）。模様の少ない部屋は、外すと正答率が高く出るので残す。角度の推定は合成した映像で確かめ、実機ではまだ確かめていない。場所は ID で残す。場所を消しても画像は残る（`list` に「消した場所」と出る。要らなければフォルダを消す）
   - **人の写り込み (`places/people.py`)**: 同じ人の足や服が別の部屋にも写ると、場所を間違える手がかりになるので、人の範囲の特徴点と色を使わない。PC のローカル VLM（`qwen3.5:4b`）に、写っているかと位置を1枚ずつ聞き、結果を `visit.json` の `people` に残す（1枚5〜20秒、1枚につき1回。画像は PC の外へ送らず、元の画像も変えない）。足や脚が見つかったら、その上端までも人とみなす。画像の半分を超えて隠れていれば、その画像は使わない。`recognize` が先に自動で調べ、Ollama を使えない時は調べていない枚数を知らせて続ける。`people --sheet` で、見つけた範囲に枠を描いた一覧を訪問のフォルダに作り、目で確かめられる
   - **立つ位置の違い (`places/embed.py`)**: 2026-12-16 に1部屋4か所の60枚で調べると、人を除いた後は、`match` で別の位置の画像と合ったものは0枚だった（人を除く前の6枚のうち5枚は、両方に人が写っていた）。家具ごとに分けた位置合わせと、斜めの見え方を作る照合（ASIFT）も、偶然と区別できなかった。そこで「何が写っているか」を表す DINOv2-small を候補に足した。**位置の違いに強いことは、まだ確かめられていない**: 60枚では回った角度の推定に抜けが多く、走行の記録（160×120、1〜4秒前進した前後の組）では `match` と差がなかった。2部屋以上の画像で、6つの方法を同じ測り方で比べて決める。次からは写した向きの推定も `visit.json` の `turned` に残す。モデル（`data/models/dinov2-small/model.onnx`、88.5MB、Git に入らない）は PC の CPU だけで動き、1枚約0.1秒。なければ、この3つを飛ばして入手先を表示する
   - **方法**: `color`（色の分布。比べるための基準）、`vlad`（SIFT の特徴点を1本のベクトルにまとめる）、`match`（vlad で絞り、特徴点の位置関係まで合う数で比べる）、`dino`（DINOv2-small の区画ごとの特徴の平均）、`dino_vlad`（同じ特徴を vlad のようにまとめる）、`mix`（`dino_vlad`、`vlad`、`color` の平均）。`dino` を使う3つは手本の平均を引き、床や壁のようにどの部屋にも写るものの影響を減らす。1位と2位の差がしきい値より小さければ「分からない」と答える
   - **測り方**: 訪問を丸ごと外し、残りだけを手本にして当てる（同じ時に写した画像が手本に入ると高く出る）。正答率は部屋ごとに求めて平均する。「分からない」は正答に数えず、間違いとは分ける。正解の部屋を手本から外した時に別の部屋だと答える割合も測る。しきい値は、採点する訪問を除いた結果から、間違いが 5% 以下になるように決める。行き先への移動には、間違いが 5% 以下なら「分からない」が 30% あっても足りる（仮の家での試験。APPLICATION_SPECIFICATION の §13.5.1）
   - **制限**: 実際の部屋の正答率はまだ測っていない。走行の記録画像（160×120）では、SIFT の既定の設定だと特徴点がほとんど出なかったので、コントラストを補正し、検出のしきい値を下げた（4フレーム後の画像と合う割合が 35% → 67%、別の日の画像とは合わない）。白い壁だけが写る向きでは当てられない

---

### 計画中の機能
- 走行データの収集し直し、「前方が塞がっているか」の見直し、実走での介入回数の比較は、M6 の装備の見直しの後に行う

MLflow、DVC、モデルの署名は採用しない（[ROADMAP.md §7](ROADMAP.md)）。

---

### 4.8 データビューア (`data_viewer.py`)

走行データの確認、手作業のラベル付け、分布と統計の画面（PySide6、2026-11-16 から）。`uv run python -m src.e2e.data_viewer`（既定で `data/raw` と `data/interventions`）。

- **フレームの表** (`dataset/frame_table.py`): 学習と同じ規則で「学習に使うか」と学習で使う意図と塞がっているかのラベルを計算し、手作業のラベルを重ねる。列の見出しで並べ替え、右クリックで表示する列を選ぶ（列ごとの表示は INI 形式の設定に残る）。条件（`=`、`≠`、数値は `>10`、`10..20`、`(なし)`）を重ねて絞り込む
- **注意の印**（`warnings_of`）: 人が確かめる手がかりで、自動では学習から外さない。動きの食い違い、引っかかり、意図と逆の舵、前が空いているのに曲がる（意図が `any`、前方が空き、17°以上）、近いのに直進（20cm 未満）、舵の急変（1フレームで約42°以上）。注意のある行は黄色、手作業で除外した行は赤い取り消し線、学習に使わない行は灰色
- **範囲の選択**: 表の下の帯に今のセッションの全フレームの状態と舵角を描き、ドラッグで範囲を選ぶ。表の Shift+クリック、`I` と `O` でも選べる。絞り込みで隠れた行は選ばない
- **ラベル**: 選んだフレームにまとめて、タグ、除外（`X`）、意図、塞がり、メモを付ける。変えるたびに保存し、`Ctrl+Z` で戻す。`Space` で再生
- **統計**: 絞り込んだフレームの、列ごとの数と割合（横棒）、数値の度数分布、2つの列の組み合わせ（積み上げの横棒）。表の行をダブルクリックすると、その値で絞り込んでフレームへ戻る

---

## 6. ディレクトリ構成

```text
PiCarX/
├── README.md                      # 始め方と文書の一覧
├── docs/                          # 文書。本仕様書もここ
├── python/
│   ├── pyproject.toml             # uv / Python 依存関係定義 (e2e, dev)
│   ├── configs/                   # train.toml（学習）、motion.toml（動きの判定）
│   ├── data/                      # 走行データ（git 管理外）
│   │   ├── raw/<session_id>/      # images/, labels.jsonl, manifest.json
│   │   ├── interventions/<run_id>/ # 引き継ぎ中の画像と人の操作（images/, labels.jsonl）
│   │   ├── annotations/<id>.json  # 手作業のラベル（データビューア）
│   │   ├── runs/<run_id>/         # run.json, interventions.jsonl, cycles.jsonl
│   │   ├── cv/                    # 交差検証の結果
│   │   ├── processed/clean_vX/    # labels.jsonl（raw を参照）, bad_cases.jsonl, cleaning_report.json
│   ├── models/vXXX/               # best_model.pth, model.onnx, metadata.json, eval_metrics.json
│   ├── src/e2e/
│   │   ├── pi_autopilot.py        # Pi の自律走行の開始、見守り、引き継ぎ
│   │   ├── data_viewer.py         # データビューア
│   │   ├── avoidance.py           # 障害物を避ける判断（Pi と同じ規則）
│   │   ├── deploy/                # モデルのバンドル、Pi への送信と戻し、走行の記録の取り込み
│   │   ├── gui_collector.py       # データ収集 GUI
│   │   ├── gamepad.py             # プロコンの読み取り（収集 GUI 用）
│   │   ├── dataset/               # cleaner.py, manifest.py,
│   │   │                          # annotations.py, labels.py, frame_table.py, session_report.py
│   │   ├── evaluation/            # evaluate.py, metrics.py, compare_cv.py, interventions.py, gate.py
│   │   ├── mapping/               # occupancy_grid.py, picture.py, replay.py
│   │   ├── places/                # graph.py（場所グラフ）, images.py, laps.py, carry_gui.py, people.py, embed.py, recognize.py。保存先は data/places/
│   │   ├── motion/                # estimator.py, checker.py, monitor.py, analyze.py
│   │   ├── registry/              # compare.py, dataset.py, models.py, lineage.py, stages.py, body.py
│   │   ├── m1_check.py            # M1 の完了条件を実機で計測
│   │   └── training/              # dataset.py, model.py, train.py, cross_validate.py, provenance.py
│   └── tests/                     # ユニットテスト
└── rust/src/
    ├── api/                       # HTTP API
    ├── safety/                    # 反射ループ（障害物、段差、TTL、緊急停止）
    ├── autopilot/                 # Pi 上の自律走行（前処理、推論、避ける判断、記録、モデルの版）
    ├── rpi_camera/                # カメラの常時配信
    ├── sensor_monitor/            # センサーのポーリング
    └── picarx/core.rs             # ハードウェア制御（校正値の自動読込）
```

---

## 7. 実行コマンド集 (uv前提)

| 目的 | コマンド (PowerShell) |
|---|---|
| **データ収集GUI起動** | `uv run python -m src.e2e.gui_collector` |
| **統合GUI起動** | `uv run python -m src.gui.launcher`（会話・手動操作、E2E ツール、配置の起動。Control Center もここから開ける） |
| **データビューア（確認、ラベル、統計）** | `uv run python -m src.e2e.data_viewer`（別のフォルダは `--data_dir`） |
| **決まったルールで走って自動で収集** | `uv run python -m src.e2e.auto_collector --seconds 150 --i-understand-the-car-will-move`（車が動く。床のケーブルと布団などの柔らかい物を片付けてから。ルールは `auto_collector.py` の冒頭） |
| **プロコンの接続と割り当ての確認** | `uv run python -m src.e2e.gamepad`（押したボタンの刻印と操作を表示） |
| **収集したセッションの確認** | `uv run python -m src.e2e.dataset.session_report --data_dir data/raw`（fps、走行中の割合、左右と舵角の偏り、食い違いの印、取りこぼし） |
| **マニフェストの作成と確認** | `uv run python -m src.e2e.dataset.manifest --data_dir data/raw`（確認は `--verify`） |
| **生データ全結合学習** | `uv run python -m src.e2e.training.train --config configs/train.toml --data_dir data/raw --output_dir models/v006` |
| **交差検証（1セッションを抜いて評価）** | `uv run python -m src.e2e.training.cross_validate --config configs/train.toml --data_dir data/raw --output data/cv/<名前>.json` |
| **交差検証の比較（採用の判定）** | `uv run python -m src.e2e.evaluation.compare_cv --current data/cv/<使用中>.json --candidate data/cv/<候補>.json --output data/cv/compare_<名前>.json`（同じセッションを抜いた結果どうしだけ比べる。全体の MAE が悪化するか、意図ごとの平均の基準に負けると `keep_current`） |
| **バックアップ** | `uv run python -m src.backup`（数だけ見る時は `--check`、確かめる時は `--verify`） |
| **データクリーニング (外れ値除外)** | `uv run python -m src.e2e.dataset.cleaner --data_dir data/raw --model models/<version>/model.onnx --threshold 0.4 --output_dir data/processed/clean_v2` |
| **クリーンデータでの再学習** | `uv run python -m src.e2e.training.train --data_dir data/processed/clean_v2 --output_dir models/<version> --epochs 25` |
| **モデルオフライン評価** | `uv run python -m src.e2e.evaluation.evaluate --data_dir data/raw --model_path models/<version>/best_model.pth` |
| **ゲート試験** | `uv run python -m src.e2e.evaluation.gate --model_dir models/<version>`（比べる元は `--baseline models/<版>`、場面の一覧は `--list`。不合格なら終了コード 1、試験を始められなければ 2） |
| **MLOps レジストリ確認** | `uv run python -m src.e2e.registry.compare` |
| **Control Center（来歴・採否・比較・配置・ジョブ・構成の画面）** | `uv run python -m src.gui.web`（ブラウザで開く。来歴の要約だけなら `uv run python -m src.e2e.registry.lineage --summary`。「構成」は役割ごとの部品、安全との関わり、Pi の安全機能の今の状態、Pi の走行サーバー・使用中のモデル・車体・PC のコードの版を並べる。部品の一覧は `python/src/gui/components.py`） |
| **Pi へモデルを送る** | `uv run python -m src.e2e.deploy.pi --host pi@<ホスト> push --model_dir models/<version>`（送る前にゲート試験をし、不合格なら送らない。試験なしで送るのは `--skip_gate "<理由>"`。戻すのは `rollback`、Pi の版の一覧は `list`、走行の記録を持ってくるのは `pull-runs`、止まった前後の画像とセンサー値は `pull-clips`。`--host` の代わりに `PICARX_SSH_HOST` でもよい） |
| **Pi の走行サーバーの起動と停止** | `uv run python -m src.e2e.deploy.pi_server start`（床で走らせる時は `start --no_cliff_guard`、止めるのは `stop`、確かめるのは `status`。ssh で入り、Pi の上で後ろで動かす。出力は Pi の `~/picarx/server.log`。パスワードを聞かないので、鍵で入れるようにしておく。接続先は `--host`、`PICARX_SSH_HOST`（環境変数か `python/.env`）） |
| **Pi の走行サーバーの入れ替えと戻し** | `uv run python -m src.e2e.deploy.pi_server install`（先に `stop`。送った中身と、その Pi で動くことを確かめてから入れ替える。別のファイルは `--binary`）。前の版は Pi の `~/picar-x-rust.old/` に5つまで残り、`rollback` で戻す（版を選ぶなら `--to <版>`、一覧は `versions`） |
| **Pi 上の自律走行** | `uv run python -m src.e2e.pi_autopilot --speed 50`（`--intent left` / `right`、パッドで引き継いで修正操作を記録するなら `--gamepad`。Ctrl+C で止める） |
| **場所ごとの床の確認** | `uv run python -m src.e2e.places.floor check リビング`（車は動かない。違う床を覚えるなら `--accept`、一覧は `list`、忘れるなら `forget リビング`） |
| **Pi の余力の計測** | `uv run python -m src.e2e.pi_headroom --seconds 60`（車は動かさない。走行ループの余力は、別の画面で自律走行を始めてから測る。10Hz を下回ると終了コード 1） |
| **モデル別の介入率** | `uv run python -m src.e2e.evaluation.interventions --runs_dir data/runs` |
| **苦手な状況を探す** | `uv run python -m src.e2e.evaluation.weakness --runs_dir data/runs`（介入の2秒前の状況ごとに、走った時間あたりの回数を全体と比べる。3回以上で、偶然に起きる確率が1%未満の時だけ「集中している」とする。`--model v006` で版を絞る） |
| **この機体でできること** | `uv run python -m src.e2e.registry.machine`（構成表の写しを書き換えて `--file` で渡すと、部品を足した時の変化を試せる） |
| **動きの実機計測** | `uv run python -m src.e2e.m3_check run --scenario still`（走る場面は `--i-understand-the-car-will-move`） |
| **記録の動きの解析** | `uv run python -m src.e2e.motion.analyze --data_dir data/raw/<session_id>` |
| **場所の画像を集める** | `uv run python -m src.e2e.places.carry_gui`（手で持って合図に合わせて1周ずつ。ランチャーの「場所の画像集め」と同じ）。画面なしでは `uv run python -m src.e2e.places.images look キッチン`（床に置いて見回す）、`carry キッチン`（手で持って30秒運ぶ）、`list`（一覧）。教えない場所は名前の代わりに `--unknown`。車輪は動かさない |
| **場所の画像の人の写り込みを調べる** | `uv run python -m src.e2e.places.people --sheet`（`recognize` が自動で調べるので、目で確かめる一覧が欲しい時だけ） |
| **場所の認識の正答率** | `uv run python -m src.e2e.places.recognize`（1つの方法だけなら `--method match`、数字を残すなら `--json <ファイル>`） |
| **Rustクロスコンパイル** | `cd rust/build; make build MODEL=5` (ローカルPC Docker上。基準機種は Pi 5) |
| **CI が作った Pi 用の実行ファイルを使う** | `gh run list -w rust-ci.yml -b main -s success -L 1` で番号を見て、リポジトリの一番上で `gh run download <番号> -n picar-x-rust-pi5 -D rust/target/aarch64-unknown-linux-gnu/release`（Docker のビルドの代わり。main の最新と同じ中身） |
| **Rustラズパイ送信** | `uv run python -m src.e2e.deploy.pi_server install`（`cd rust/build; make deploy RPI_HOST=<接続先>` も同じことをする） |
| **静的解析（ローカル）** | `uv run ruff check --config pyproject.toml src tests` |
| **テスト実行（ローカル）** | `uv run pytest tests` |

---

## 8. 開発プロセス & 品質ルール

- **Python実行ルール**: 常に `uv` を前提とする（`uv run python -m ...`、`uv pip install ...`）。
- **Rustビルド & デプロイルール**: 実機でのコンパイルは行わず、常にローカルPC上でDockerクロスコンパイル（`rust/build/Makefile`）を行い、`src.e2e.deploy.pi_server install`（`make deploy`）でRaspberry Piへ送る。前の版を残さない `scp` での上書きはしない。
- **コード品質**:
  - リンター/フォーマッタ: `uv run ruff check --config pyproject.toml src tests`
  - ユニットテスト: `uv run pytest tests`
  - 新機能追加時もテスト全件合格を維持する。Python は `.github/workflows/python-ci.yml` で `ruff check` と `pytest` を実行する。
  - 依存関係の脆弱性: `.github/workflows/security-audit.yml` が push、pull request、毎週月曜に、`uv.lock` を書き出して `pip-audit`、`Cargo.lock` を `cargo-audit` で調べる。更新の提案は `.github/dependabot.yml`（uv、cargo、GitHub Actions）。脆弱性の通知（Dependabot alerts）はリポジトリの設定で有効にする。
- **機密情報と個人データ**: `.env`、走行データ（室内画像を含む）、音声、記憶 DB は git に追加しない（`.gitignore` で除外）。

---

## 9. 実機の確認手順と結果

ROADMAP の完了条件を実機で確かめる手順。PC の `python/` で実行する。走る手順は `--i-understand-the-car-will-move` が必要。

### 9.1 M1: 安全系（2026-11-04〜09）

| 順 | 確認 | 手順 | 合格基準 | 結果 |
|---|---|---|---|---|
| 1 | 状態と反射ループ | `m1_check status` | 20Hz 以上、電池とセンサーが実測値 | 39.9Hz、最大間隔 28.1ms |
| 2 | カメラ | `m1_check camera` | 10fps 以上 | 15.0fps（中央値 66.7ms） |
| 3 | 切断時の停止 | 広い床で `m1_check ttl` | `ttl_expired`、TTL + 100ms 以内 | 336ms（TTL 300ms） |
| 4 | Wi-Fi 切断 | `m1_check wifi --simulate --ssh_host <Pi> --ssh_key <鍵>`（Pi 側で TCP 8080 の受信を8秒破棄する疑似切断） | 期限から 100ms 以内に止まる | 期限から 11.4ms |
| 5 | 障害物 | 壁へ向けて走り `m1_check events` | `obstacle`、100ms 以下 | 最大 16.9ms。速度50は 14.3cm で検知、惰性約1.7cm |
| 6 | 段差 | **落下防止措置つき** で段差へ | `cliff` で止まり車輪が手前に残る | 20.0ms、惰性約2.3cm。斜めの進入では前輪が縁に近い |
| 7 | 床の種類 | よく使う床を走らせる | 段差でない所で止まらない | 明るい床は合格。黒いマットは段差と判定する（2026-11-16） |
| 8 | 周期の内訳 | PC で推論していた時の計測（2026-11-04。今は `pi_headroom`） | 10Hz 以上 | 15.0Hz（p95 88.1ms） |

疑似切断は `scripts/pi/picarx-netcut.sh`（`nft` で受信を1〜30秒破棄し、時間切れ、中断、SSH の切断で元に戻す）を `scripts/pi/install-netcut.sh` で Pi に置いて使う。PC からはパスフレーズなしの専用の鍵で SSH する（`PICARX_SSH_HOST`、`PICARX_SSH_KEY`）。

**車輪が回る最低の速度**（`speed_check`、2026-11-09、電池 8.1V、前進）: Pi は速度をそのまま PWM のデューティ比（%）にし、モーターは約50%未満では回らない。

| 速度 | 止まった状態から | 走行中に落とす |
|---|---|---|
| 30 | 動かない | 動かない |
| 35 | 約3.7cm/s で這う | 約2.7cm/s |
| 40 | 約10cm/s | 約7cm/s |
| 50 | 動く（動き出しに約1秒） | - |

`MIN_MOVING_SPEED = 40`（減速の下限、動きの判定）と `DRIVE_SPEED = 50`（既定）を `python/src/models.py` に置く。後退で動く最低の速度は未計測。

### 9.2 M3: 指令と実際の動きの食い違い（2026-11-09、速度50）

準備: 模様のある床、前方に 1.5m 以上の空き、手順6のために正面に壁。記録は `data/m3_checks/` に残る（画像は含まない）。

| 順 | 確認 | 手順 | 合格基準 | 結果 |
|---|---|---|---|---|
| 1 | 静止 | `m3_check run --scenario still` | 印なし | 合格（p99 0.18px/s） |
| 2 | 人が横切る | `--scenario walk` | 印なし | 合格（隠れたフレームは不明） |
| 3 | 押される | `--scenario push`（2秒ほど押す） | `uncommanded_motion` | 合格（3.3秒で続いた） |
| 4 | 直進 | `--scenario forward --seconds 3` | 印なし | 補正後に合格（下記） |
| 5 | 旋回 | `--scenario left` / `right --seconds 2` | 左は負、右は正 | 左 −15.6°/s、右 +17.5°/s |
| 6 | 壁へ直進 | 壁の約1.2m 手前から `forward --note wall` | 接近速度が記録される | 毎秒 11.3cm |
| 7 | 車輪を浮かせる | 後輪だけを台からはみ出させて `--scenario lifted`（車体ごと持ち上げると段差で拒否される） | `no_motion` で止まる | 1.61秒 |
| 8 | 校正 | `m3_check calibrate --still ... --moving ... --push ... --turn ... --straight ... --wall ...` | 提案値を `configs/motion.toml` へ | `moving_px_s` 5.1、`uncommanded_px_s` 6.7、`speed_cm_s_per_unit` 0.227 |

直進の記録（手順4）: 2026-11-09 は舵0で毎秒約20°左へ曲がり、`DIR_SERVO_OFFSET=6` で3秒 −0.4°。2026-11-11 は左右の後輪の差として `MOTOR_BALANCE=10` を足し3秒 −0.8°。2026-11-16 は同じ設定で3秒 −23.8°（§4.6）。

---

### 9.3 新しい走行サーバーを入れた日の確認（2026-12-29〜、途中）

2026年12月に作った物（自己診断、記録装置、カメラを振る動作、「こっちを見て」、床の値）を、車の電源を入れて上から順に確かめる。PC の `python/` で実行する（`uv run python -m` は省く）。途中でやめても、次はその続きから行える。

準備: 電池を充電する。手順1〜3、5、7 は車輪が回らない。手順4、6、8 は車が動くので、広くて落ちる所のない床で、すぐ緊急停止できるようにして行う。

| 順 | 確認 | 手順 | 合格基準 | 結果 |
|---|---|---|---|---|
| 1 | 入れ替え | `src.e2e.deploy.pi_server stop` → `install` → `start` | `Build:` のかっこの中が、入れた版のコミット。`versions` に前の版が残っている | 合格（12-29、`946ff21`。前の版も残っている） |
| 1b | 戻せるか | `stop` → `rollback` → `start`、確かめたらもう一度 `stop` → `rollback` → `start` | 1回目で前の版、2回目で新しい版の `Build:` が出る | 合格（12-29、`56f56c7` → `946ff21` → `56f56c7`）。同じ日に、`rodio` 0.23 で作った版が車で起動せず（音の出力を開けない）、この手順で実際に戻した。その後、`rodio` を 0.22 に戻した `a56b2d2` を入れ、起動、カメラ、読み上げ（エラーなし。聞こえ方は未確認）、モデルの読み込みを確かめた |
| 2 | 基本の動き | `src.e2e.m1_check status`、`src.e2e.m1_check camera` | 前と同じ（20Hz 以上、10fps 以上） | 合格（12-29、反射 39.9Hz、カメラ 14.6fps） |
| 2b | 自己診断 | `src.e2e.pi_headroom --seconds 60` | 止まった理由が出ない。温度、電源、空きがどれも測れている | 合格（12-29、止まっている時。CPU 2.9%、最高 33.7℃、電源 5.19V 以上、空きメモリ 7.5GB、SD カード 47GB、Wi-Fi −47.5dBm、注意なし） |
| 2c | PC がない時の声 | PC の画面を全部閉じて60秒待つ | 「PC とつながっていません」と1回だけ話す。聞こえる大きさ | |
| 3 | systemd | §4.5.3 の設置（利用者）→ `src.e2e.deploy.pi_server start` | 手順2 がもう一度通り、読み上げの音が出る | |
| 4 | 走行中の余力 | `src.e2e.pi_autopilot --speed 50` で走らせながら、別の画面で `src.e2e.pi_headroom --seconds 60` | 走行ループが 10Hz 以上 | 合格（12-29、`56f56c7`、v006。走行ループ 14.9〜16.0Hz、推論 8.1〜9.3ms、CPU 最大 10.5%、最高 45.8℃、電源 5.17V 以上、注意なし）。2回とも、約16秒で自分から止まった（避け直しが30秒に4回より多い、動けないが3回） |
| 4b | 止まった前後の記録 | 走行中に壁の前で止まらせ、`src.e2e.deploy.pi pull-clips` | `data/clips` に、止まる前20秒と後5秒の画像とセンサー値がある | 合格（12-29。画像 236枚、センサー値 318個、約32秒。続けて止まったので1つにまとまった） |
| 5 | 見回し | 会話の画面で「周りの様子どう？」 | 左・正面・右の順に振る。どこにも当たらず、最後は正面へ戻る。答えの左右が合っている | 合格（12-29、`56f56c7`）。最初の版（`946ff21`）は左右が逆だった: 右へ20°の指示で、画像では左へ約20°（18.7〜22.4°）。舵を右へ切った走行では画像も右回りなので、サーボの向きと分かり、Pi のコードを直した（`pan_servo_angle`）。直した後は右へ 18.7〜23.5°。写す前に待つ 0.6 秒は足りている（1.2 秒後とのずれ 0.0°）。小さい物と暗い向きの答えは、聞くたびに変わる |
| 5b | 部屋の画像 | ランチャーの「場所の画像集め」（1部屋6か所が目安。残りは ROADMAP の M4） | `src.e2e.places.images list` に出る | |
| 5c | 床の値 | 部屋ごとに `src.e2e.places.floor check <場所>`、次に敷物の上でもう一度 | 同じ床は「普段の床」、敷物は「違う」と出る | |
| 6 | ▲▼ | 会話・手動操作の画面で ▲ と ▼ を1回ずつ | 動いて、自分で止まる。進んだ長さ（cm）を記録する | 合格（12-29、ボタンと同じ速さ40・0.4秒を API から送った）。画像で 0.6〜3.0% の拡大・縮小と、14〜31px の横ずれ（動かさない時は 0.0）。毎回自分で止まり、15cm 以内に物がある時の前進は断られた。長さは、超音波の値が跳ねて測れなかった |
| 7 | 「こっちを見て」 | 手順5が合格してから、車の左、正面、右に立って1回ずつ言う | 人の方を向き、10秒で正面へ戻る | |
| 8 | 舵の戻り | 「右に曲がりながら少し進んで」と言う | 走り終わると前輪がまっすぐに戻る | 指令は合格（12-29、会話が使う道具を直接動かした。前進の右、後退の左右で、終わりの舵は 0）。前輪を目で見る確認が残り |

**曲がり方（2026-12-29、`m3_check run --scenario forward --steer <角度> --seconds 3`、速さ50、`MOTOR_BALANCE=0`）**: 右へ切っても右へ曲がらなかった。

| 舵 | 曲がる速さの中央値（°/s、右が正） | 11月の記録 |
|---|---|---|
| −30 | −3.1 | −15.6、−16.1 |
| −20 | −4.0 | |
| 0 | −5.3、−13.8（別の場所で −16.0） | −13.8 など |
| +10 | −2.6、−7.0 | |
| +20 | −5.2、−4.6 | |
| +30 | −0.1、−2.5、−2.9 | +17.5、+11.1 |
| +35 | 0.0 | |

どの回にも「前進しているのに画像が動かない」（`no_motion`）が付き、左への曲がりも弱い。敷物やコードに引っかかっていたのか、前輪が滑っているのか（§10 の前の重り）、舵の中心がずれたのかは、この計測では分けられない。自律走行は避ける時に 20° 切るので、右へは避けられず、2回とも右へ避けている間に物へ近づいて止まった。**前輪と床を目で確かめるまで、自律走行はしない。**

前輪を直した後は、舵 0、30、−30 で1回ずつ同じ計測をして、`m3_check steering`（車は動かない）で比べる。右と左の両方で、1° あたり 0.25°/s 以上曲がり、画像の動かない回が半分以下なら、舵の中心の直し方を提案する。それまでは提案しない。11月9日の記録は 1° あたり 右 0.67、左 0.44 だった。

どこかで不合格なら、`stop` → `rollback` → `start` で前の版に戻せる。`src.e2e.deploy.pi_server log` の出力と、`src.e2e.deploy.pi pull-runs` で取った記録があれば、後から原因を調べられる。

---

## 10. 装備の見直し（M6）の購入と取り付け

M6（[ROADMAP.md](ROADMAP.md)）で買う物の選び方と付け方。2026-11-17 に決めた。**購入は Amazon.co.jp だけ、予算は 7,000 円まで**で、買う品は利用者が決める。商品ページは自動では読めず、価格は推定、在庫は未確認。

### 10.1 買う物

| 優先 | 品物 | 選ぶ基準 | 目安 |
|---|---|---|---|
| 必須 | IMU: GY-521（MPU-6050）1個。候補 [B0GV48N3SG](https://www.amazon.co.jp/dp/B0GV48N3SG) | **ピンがはんだ付け済み**（はんだ付けはしない） | 未確認 |
| 必須 | ジャンパー線 | **メス-メス**、2.54mm、20cm 前後（10cm では届かないおそれ）。IMU に4本使う | 約 500円 |
| 必須 | スペーサー 2本。候補 [B0DBHN5RY3](https://www.amazon.co.jp/dp/B0DBHN5RY3) | M2.5 **オス-メス**、ナイロン、胴 20mm、オス側のねじ 6mm | 下の3つと合わせて約 1,500〜2,000円 |
| 必須 | タミヤ ユニバーサルアームセット（70143） | 3mm の穴が 5mm おきの樹脂の棒（10×170mm） | |
| 必須 | M2.5 ねじ 2本 | 6〜8mm。スペーサーに付属すれば不要 | |
| 必須 | M2 ねじとナット 各2個 | 8〜10mm | |
| 必須 | 前の重り: 大径の平ワッシャー 4〜8枚と、ねじ・ナット | M3 用、外径 20〜25mm、厚さ 1.5〜2mm、ステンレス（1枚 約7〜8g）。ねじは 20〜25mm。先に硬貨で効果を試してから買う | 約 500〜1,000円 |
| 重りで足りなければ | シリコーンの O リング 4本以上 | 内径 58〜62mm、太さ 3〜4mm。外して使い回せる | 約 500〜1,000円 |
| それでも足りなければ | 自己融着シリコンテープ | 幅 19〜25mm、厚さ 0.5mm 前後。ブチルゴム製は溝に残るので使わない | 1,000〜2,300円 |
| 再検討 | 下向きの VL53L1X | 黒いマットと段差の区別に効く。予算に入るなら買う | 約 1,600円 |
| 後回し | 後ろの超音波（HC-SR04P） | §10.4 | 約 1,500〜2,500円 |

IMU の代わりを探す時の基準: チップ名が明記された6軸（LSM6DSO、LSM6DSOX、LSM6DS3TR-C、LSM6DSV16X、ISM330DHCX、BMI270、ICM-42688、ICM-42670）、I2C、3.3V で動く、アドレスが 0x14 と 0x29 でない、ピンがはんだ付け済み、取り付け穴がある。SparkFun の LSM6DSO と BMI270 は予算外だった。BNO085（クロックストレッチが Pi の I2C と合わない）、BMI160（生産終了）、ICM-20948（新規設計に非推奨）、WitMotion（UART が主）は買わない。

注文の前に、発送元と届く日、最近の低い評価、何個入りの値段か、写真と型番が合っているかを確かめる。

### 10.2 IMU の取り付けと配線

両面テープと結束バンドは使わず、ねじで止める。車体に穴はあけない。

1. Robot HAT の**後ろの左右の角の穴**（間隔 約49mm）に、スペーサーを立てる。HAT と Pi の間に柱があることは確認済みなので、上のねじを外してオス側をねじ込む。前の2か所は電源スイッチの上をまたぐので使わない
2. アームを1本、約60mm（穴12個分）に切り、両端の穴を M2.5 のねじでスペーサーの上に止める（穴の間隔 50mm との 1mm の差は、ナイロンのたわみで吸収する）
3. GY-521 を、アームの中央の穴に M2 のねじ2本とナットで止める
4. ジャンパー線4本をアームの下に通し、HAT の 2.54mm の I2C 端子につなぐ。**VCC は 3V3**。GND、SDA、SCL も、基板と HAT の印字を1本ずつ見て合わせる。柱が線の高さ（ピン 約8mm と線の先 約14mm）に足りなければ継ぎ足す
5. 届いたらすぐに Pi で `i2cdetect -y 1` を実行し、0x68 が出るか確かめる（AD0 が 3.3V なら 0x69）。予備がないので、出なければ返品期限のうちに交換する

受け口（`rust/src/gyro/`、2026-12-23。**部品がまだないので、仮のセンサーと仮の車でだけ確かめた**）:

- 走行サーバーが起動時に I2C の 0x68 を調べ、見つかれば 100Hz で読む。なければ「ジャイロは使いません」と出して、今までどおり動く。設定は要らない
- 互換品は WHO_AM_I が正規品（0x68）と違うことがある（MPU-6500 なら 0x70 など）。知らない番号でも、警告だけ出して使う
- 基板の表と裏は重力で見分けるので、どちら向きに付けてもよい。約35°より傾いていれば使わない
- 車が 2.5 秒止まるたびに、止まっている時の値（ずれ）を測り直して引く。手で動かしている間の値は使わない。内蔵のローパスフィルター（約42Hz）で、モーターの振動を減らす
- `PICARX_HEADING_HOLD=1` の時、舵0の前進の間だけ、走り始めの向きを保つよう舵を足す（±15°まで）。いつも寄る分は覚えて、次の走り出しから足す。曲がる指令、後退、自律走行の間は足さない（自律走行は、走行モデルがカメラを見て舵を決める。足し方は実測の後で決める）
- 0.1秒より長く読めなければ、足した舵を0へ戻す
- 今の値は `/api/status` の `gyro` に出る（`turn_rate_dps` は向きの変わる速さ、`trim_deg` は足している舵。どちらも右が正）。頼まれた舵 `steer_angle` には混ぜない

仮の車（舵0で毎秒14°左へ寄る、舵の遅れ 0.05〜0.15 秒、舵1°で毎秒 1.5〜4° 曲がる）では、3秒後のずれは最大 2.8° だった。1回目は寄る癖を覚えるまで途中で最大 7.7° ふくらみ、2回目からは最大 0.7°。舵の効きと遅れは実車で測っていない。

付けた後の確かめ方:

1. 止まったまま3秒待ち、`m3_check run --scenario still` の間に車を手で右へ回す。`gyro` が正の値になればよい
2. `m3_check run --scenario forward` を、`PICARX_HEADING_HOLD` なしと `1` で3回ずつ走らせ、向きの変化を比べる（目標は3秒で ±3°以内）
3. 左右に細かく揺れるなら、`heading.rs` の `GAIN` を下げる

### 10.3 前輪の荷重

前輪に異常はなかった（2026-11-17 点検）。舵0の左寄りの原因は、タイヤと床の摩擦と、前輪にかかる荷重の不足とみる。次の順に試し、そのたびに `m3_check run --scenario forward` と左右の旋回で測る。左右のモーターの差が残る分は IMU で直す。

1. **重り**: 前輪の間の上側の横長の穴（舵と連動しない）に、アームの切れ端を M2.5 のねじ2本で止め、ワッシャーを重ねる。約30g から始め、多くても 50〜80g まで。試す間は硬貨（500円玉4枚で28g）を貼るだけでもよい。付けたら、舵とカメラを端まで動かして当たらないか確かめる。車体の裏（床と床センサーに近い）、カメラ付近（重心が高くなる）、ステアリングのリンク（サーボの負担）には付けない
2. **O リング**: 前輪2本に同じ数だけ、溝の上に1〜2本はめる
3. **自己融着シリコンテープ**: 前輪2本に同じように巻く。後輪には巻かない

### 10.4 後ろの超音波（後回し）

HC-SR04P（約45×20mm）は、後ろの銀色の板（約34×23mm、中央に電源線の穴）にも、左右のモーターのキャップの間（約39mm）にも入らない。寸法は写真からの見積もり（誤差 ±20%程度）なので、再開する時は先に定規で測る（キャップの間が 45mm 以上あれば入る）。付け方が決まった時か、実走で後退が問題になった時に買う。それまでは、自律の後退で後ろへ来た物にぶつかりうる（下がるのは記録した軌跡の約1.2秒分だけ）。IMU の加速度で衝撃を検知して止める処理で補う。

- 「3.3V」か「3〜5.5V」の表記があり、端子が VCC、Trig、Echo、GND の4本の品を選ぶ。候補は [B0DQTJZJ75](https://www.amazon.co.jp/dp/B0DQTJZJ75)、[B09M3F1BN6](https://www.amazon.co.jp/dp/B09M3F1BN6)（RCWL-1601）。3.3V の表記がない HC-SR04 は Echo が 5V で、Pi の端子を傷めるおそれがある
- **電源は必ず 3V3 から取る。** Trig を D0（GPIO17）、Echo を D1（GPIO4）につなぐ。`rust/src/picarx/ultrasonic/core.rs` はピン番号を変えれば使える

### 10.5 Robot HAT V4 の端子

| 端子 | 今の使い道 | 空き |
|---|---|---|
| デジタル D0〜D3 | D2、D3 が前の超音波（GPIO27、22） | D0（GPIO17）、D1（GPIO4） |
| I2C | Robot HAT 自身が 0x14 | 2ポート（2.54mm の4ピンと SH1.0 の4ピン。同じバス） |
| ADC A0〜A3 | A0〜A2 が床センサー | A3 |
| PWM P0〜P11 | P0〜P2 がサーボ | P3〜P11 |

### 10.6 実物で確かめること

- 3V3 と GND に、前の超音波とは別の空きがあるか（なければ分岐が要る）
- I2C 端子のピンの並びと、IMU までジャンパー線が届くか
- 前輪の間の上側の横長の穴に、M2.5 のねじが通るか

参照: [PiCar-X v2.0](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/)、[Robot HAT V4 のハードウェア](https://docs.sunfounder.com/projects/robot-hat-v4/en/latest/robot_hat_v4/hardware_introduction.html)、[公式の組み立て図](https://raw.githubusercontent.com/sunfounder/sf-pdf/master/assembly_file/z0104v33-a0001013-picar-x.pdf)
