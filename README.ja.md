# PiCar-X

[English](README.md)

Raspberry Pi 5 の PiCar-X（Rust）と PC（Python）で、人と話しながら家の中を走るロボットを作るプロジェクト。文書は [docs/ja](docs/ja/README.md)（日本語）と [docs/en](docs/en/README.md)（英語）にあり、いつも同じ内容にする。

## 始め方

PC 側は `uv` で動かす。

```powershell
cd python
uv sync --extra dev --extra e2e --extra voice
uv run python -m src.gui.web        # Control Center（接続先や API キーは「設定」で決める）
uv run python -m src.gui.launcher   # ランチャー（Qt）
uv run pytest tests
```

各画面とツールの使い方は、Control Center の「操作マニュアル」（`python/src/gui/web/static/manual.html`）にある。画面の言葉は、Control Center のサイドバーの一番下の「Switch to English」か、ランチャーの右上の「English」で英語に替えられる。ロボットとの会話、Control Center のチャットの答え、コマンドの出力は日本語だけ。Pi 側のビルドと起動は [APPLICATION_SPECIFICATION.md](docs/ja/APPLICATION_SPECIFICATION.md) の §10。

計画と今の状態は [ROADMAP.md](docs/ja/ROADMAP.md)、文書の一覧と直す時の決まりは [docs/ja/README.md](docs/ja/README.md) にある。

`python/src/agents/knowledge/` の md は文書ではなく、会話 Agent が検索するデータなので、`docs/` には移さない。
