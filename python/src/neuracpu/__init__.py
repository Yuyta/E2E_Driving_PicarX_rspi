"""NeuraCPU（CPU だけで動く検索付きの会話）を PiCar-X の会話 Agent から使うための部品。

NeuraCPU 本体は別のリポジトリ（既定は PiCarX の隣の NeuraCPU フォルダ。NEURACPU_ROOT で変えられる）。
PiCar-X は NeuraCPU のモジュールを読まず、次の約束だけで使う:
- HTTP の GET /health と POST /search（127.0.0.1 のみ）
- 起動: NeuraCPU の .venv の Python で search_server.py を起動する（--port、--cache-file、--source）。
  NEURACPU_URL を設定した時は起動せず、動いている検索サーバーへ接続だけする
- 会話のモデルは NeuraCPU の models/ の GGUF を Ollama へ登録して使う（NEURACPU_GGUF。移行期間）

ここにあるもの（PiCar-X の仮想環境で動く）:
- client.py: 検索の HTTP の呼び出しと、会話の Agent が使う入口（NeuraCPUClient）
- launcher.py: 検索サーバーを必要な時に起動する（起動の約束はここだけが知る）
- errors.py: 検索が使えなかった理由の種類
- ollama_model.py: GGUF の Ollama への登録とモデルの先読み（NeuraCPU へ移す予定）
- eval_routing.py / eval_agents.py: PiCar-X の Agent の評価
- eval_data.py: 評価の質問
- knowledge/: PiCar-X について答えるための資料（検索サーバーに渡す）

NeuraCPU との境界の整理は、リポジトリ直下の NEURACPU_INTEGRATION_PLAN.md を参照。
NeuraCPU 単体の評価（bench_speed.py、bench_qa.py）は NeuraCPU のリポジトリにある。
"""
