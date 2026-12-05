"""NeuraCPU（CPU だけで動く検索付きの会話）を PiCar-X の会話 Agent から使うための部品。

NeuraCPU 本体は別のリポジトリ（既定は PiCarX の隣の NeuraCPU フォルダ。NEURACPU_ROOT で変えられる）。
PiCar-X は NeuraCPU のモジュールを読まず、次の約束だけで使う:
- NeuraCPU の .venv の Python で search_server.py を起動する（--port、--cache-file、--source）
- HTTP の GET /health と POST /search（127.0.0.1 のみ）
- 会話のモデルは NeuraCPU の models/ の GGUF を Ollama へ登録して使う（NEURACPU_GGUF）

ここにあるもの（PiCar-X の仮想環境で動く）:
- client.py: 検索サーバーの起動と呼び出し、GGUF の Ollama への登録
- eval_routing.py / eval_agents.py: PiCar-X の Agent の評価
- eval_data.py: 評価の質問
- knowledge/: PiCar-X について答えるための資料（検索サーバーに渡す）

NeuraCPU 単体の評価（bench_speed.py、bench_qa.py）は NeuraCPU のリポジトリにある。
"""
