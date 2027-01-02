"""仕様書と操作マニュアルが、今のコードと合っているか。

統合チャットはこの文書から「今の仕様」を答えるので、消えたファイルや引数を書いたままにしない。
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PYTHON = ROOT / "python"
LANGUAGES = [ROOT / "docs" / "ja", ROOT / "docs" / "en"]
APPLICATIONS = [folder / "APPLICATION_SPECIFICATION.md" for folder in LANGUAGES]
DOCUMENTS = [
    *APPLICATIONS,
    *(folder / "E2E_SPECIFICATION.md" for folder in LANGUAGES),
    *(folder / "CALIBRATION_GUIDE.md" for folder in LANGUAGES),
    PYTHON / "src" / "gui" / "web" / "static" / "manual.html",
]
PLACES = "python rust src tests scripts configs e2e agents places mapping safety registry dataset"
PLACES += " training evaluation motion deploy"
# cargo などの、このプロジェクトの外の引数。--gui は「削除した」という説明
OTHER_FLAGS = {"--check", "--all", "--all-targets", "--extra", "--release", "--target", "--locked"}
OTHER_FLAGS |= {"--gui", "--yes"}  # --yes は npx（画面の型の確認）


def _name(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


def _sources(*patterns: str):
    skipped = {"target", "__pycache__", ".venv", "node_modules"}
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            if not skipped & set(path.parts):
                yield path


@pytest.fixture(scope="module")
def code() -> str:
    patterns = ("python/src/**/*.py", "python/configs/*.toml", "rust/src/**/*.rs", "scripts/**/*.*")
    return "\n".join(p.read_text("utf-8", errors="ignore") for p in _sources(*patterns))


@pytest.mark.parametrize("document", DOCUMENTS, ids=_name)
def test_files_and_modules_in_the_documents_exist(document):
    text = document.read_text("utf-8")
    files = {
        p.relative_to(ROOT).as_posix()
        for p in _sources("python/**/*.*", "rust/**/*.*", "scripts/**/*.*")
    }
    pattern = rf"(?<![\w/.])((?:{'|'.join(PLACES.split())})/[\w./-]+\.(?:py|rs|toml|sh))\b"
    missing = [
        name
        for name in set(re.findall(pattern, text))
        if not any(f == name or f.endswith("/" + name) for f in files)
    ]
    for module in set(re.findall(r"(?:-m |`)(src(?:\.\w+)+)", text)):
        base = PYTHON / Path(*module.split("."))
        if not base.with_suffix(".py").exists() and not base.is_dir():
            missing.append(module)
    assert missing == []


@pytest.mark.parametrize("document", DOCUMENTS, ids=_name)
def test_arguments_in_the_documents_exist(document, code):
    # HTML の style の中の --ph は、引数ではなく CSS の変数
    text = re.sub(r'style="[^"]*"', "", document.read_text("utf-8"))
    flags = set(re.findall(r"(?<![\w-])--[a-z][\w-]+", text))
    # --no-x は、argparse が --x から作る
    known = {f for f in flags if f'"{f}"' in code or f'"{f.replace("--no-", "--")}"' in code}
    assert flags - known - OTHER_FLAGS == set()


@pytest.mark.parametrize("document", APPLICATIONS, ids=_name)
def test_every_robot_api_is_in_the_specification(document):
    routes = re.findall(r'"(/api/[\w/]+)"', (ROOT / "rust/src/api/mod.rs").read_text("utf-8"))
    text = document.read_text("utf-8")
    assert routes
    for route in routes:
        # `/api/autopilot/start`、`/stop` のように、続きだけを書くこともある
        assert route in text or f"`/{route.rsplit('/', 1)[1]}`" in text, route


# 会話の画面でできることは、画面の説明、車の自己紹介、操作マニュアルの3か所に書いてある。
# 音声入力を変えた時に、マニュアルだけが前の説明のまま残った（2026-12-23）
@pytest.mark.parametrize(
    "words", ["話し終わった時に自動で送ります", "離した時に送ることもできます"]
)
def test_the_ways_to_talk_are_told_the_same_everywhere(words):
    for name in (
        "gui/app.py",
        "agents/knowledge/picarx_profile.md",
        "gui/web/static/manual.html",
    ):
        assert words in (PYTHON / "src" / name).read_text(encoding="utf-8"), name
