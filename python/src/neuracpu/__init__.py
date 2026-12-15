"""NeuraCPU（CPU だけで動く検索付きの会話）を PiCar-X の会話 Agent から使うための部品。

NeuraCPU 本体は別のリポジトリ（既定は PiCarX の隣の NeuraCPU フォルダ。NEURACPU_ROOT で変えられる）。
PiCar-X は NeuraCPU のモジュールを読まず、次の約束だけで使う:
- HTTP の GET /health と POST /search（127.0.0.1 のみ）
- 起動: NeuraCPU の起動コマンド `uv run --project <NeuraCPU> --no-sync python -m neuracpu serve`
  （--port、--instance、--profile、--owner-pid、--source）。NEURACPU_URL を設定した時は起動せず、
  動いている検索サーバーへ接続だけする
- 会話のモデルは、NeuraCPU の登録コマンド（python -m neuracpu ollama-register）で Ollama へ登録して使う。
  PiCar-X はモデルキー（NEURACPU_MODEL_KEY）と Ollama での名前だけを持つ

ここにあるもの（PiCar-X の仮想環境で動く）:
- client.py: 検索の HTTP の呼び出しと、会話の Agent が使う入口（NeuraCPUClient）
- launcher.py: 検索サーバーを必要な時に起動する（起動の約束はここだけが知る）
- service_command.py: NeuraCPU のコマンドの呼び方と、プロセスの木ごとの止め方
- search_profile.py: PiCar-X の検索プロファイル（configs/knowledge_search.toml）を読む
- errors.py: 検索が使えなかった理由の種類
- ollama_model.py: 会話のモデルの登録（NeuraCPU の登録コマンドを呼ぶ）と先読み
- eval_agents.py / eval_routing.py / eval_failures.py: Agent の答え、行動の判断、検索が使えない時の評価
- eval_evidence.py: 期待する語が根拠に残る割合の評価
- eval_data.py: 評価の質問と、NeuraCPU のベンチマークへの書き出し
- knowledge/: PiCar-X について答えるための資料（検索サーバーに渡す）

境界と評価の説明は、docs/APPLICATION_SPECIFICATION.md の §3.10 を参照。
NeuraCPU 単体の評価（bench_speed.py、bench_qa.py）は NeuraCPU のリポジトリにある。
"""
