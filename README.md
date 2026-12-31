# PiCar-X

Raspberry Pi 5 の PiCar-X（Rust）と PC（Python）で、人と話しながら家の中を走るロボットを作るプロジェクト。文書は `docs/` にまとめる。

## 始め方

PC 側は `uv` で動かす。

```powershell
cd python
uv sync --extra dev --extra e2e --extra voice
uv run python -m src.gui.web        # Control Center（接続先や API キーは「設定」で決める）
uv run python -m src.gui.launcher   # ランチャー（Qt）
uv run pytest tests
```

各画面とツールの使い方は、Control Center の「操作マニュアル」（`python/src/gui/web/static/manual.html`）にある。Pi 側のビルドと起動は [APPLICATION_SPECIFICATION.md](docs/APPLICATION_SPECIFICATION.md) の §10。

## 文書の一覧

| 文書 | 内容 |
|---|---|
| [ROADMAP.md](docs/ROADMAP.md) | 計画、順番、完了条件、決定事項 |
| [APPLICATION_SPECIFICATION.md](docs/APPLICATION_SPECIFICATION.md) | アプリ、会話 Agent、Pi の API、設定、ビルドと起動 |
| [E2E_SPECIFICATION.md](docs/E2E_SPECIFICATION.md) | 走行と MLOps の仕様、コマンド、実機の確認手順、装備（M6）の購入と取り付け |
| [CALIBRATION_GUIDE.md](docs/CALIBRATION_GUIDE.md) | 走りの校正と出力の合わせ方。ほかの車でも使える手順と、PiCar-X の値 |
| [agentic_ai_architecture_policy.md](docs/agentic_ai_architecture_policy.md) | 目標の構成と判断の理由 |
| [CHAT_RESPONSIBILITY_PLAN.md](docs/CHAT_RESPONSIBILITY_PLAN.md) | 会話の窓口の分担（M11）の設計 |
| [REVIEW_FINDINGS.md](docs/REVIEW_FINDINGS.md) | 未修正の課題 |

`python/src/agents/knowledge/` の md は文書ではなく、会話 Agent が検索するデータなので、`docs/` には移さない。
