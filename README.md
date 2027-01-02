# PiCar-X

[日本語](README.ja.md)

A project to build a robot that drives around the home while talking with people, using a PiCar-X on a Raspberry Pi 5 (Rust) and a PC (Python). The documents are in [docs/en](docs/en/README.md) (English) and [docs/ja](docs/ja/README.md) (Japanese), always with the same content.

The screens can be switched between Japanese and English: press “English” at the top right of the Control Center or the launcher. The chat in the Control Center answers in the language of the question. The robot's conversation and the output of the command-line tools are in Japanese only.

## Getting started

The PC side runs with `uv`.

```powershell
cd python
uv sync --extra dev --extra e2e --extra voice
uv run python -m src.gui.web        # Control Center (set the car's address and API keys in Settings)
uv run python -m src.gui.launcher   # launcher (Qt)
uv run pytest tests
```

How to use each screen and tool is in the manual inside the Control Center (`python/src/gui/web/static/manual.en.html`). Building and starting the Pi side is in §10 of [APPLICATION_SPECIFICATION.md](docs/en/APPLICATION_SPECIFICATION.md).

Plans and the current state are in [ROADMAP.md](docs/en/ROADMAP.md). The list of documents and the rules for changing them are in [docs/en/README.md](docs/en/README.md).

The Markdown files in `python/src/agents/knowledge/` are not documents but data the conversation agent searches, so they stay out of `docs/`.
