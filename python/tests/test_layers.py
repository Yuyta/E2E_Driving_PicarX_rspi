"""パッケージの間の読み込みの向きを確かめる（ROADMAP の M12）

下の段は、上の段を読まない。上の段を読みたくなったら、共通に使う物を下の段へ移すか、
使う側から処理を渡す。
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# 下から上の順。同じ段の中では互いに読まない（評価の2つを除く）
LAYERS = (
    # 設定、データの形、ファイルの置き換え、画面の見た目と言葉、ツールの一覧、LLM の作り方、
    # 応答時間の記録
    "config local_settings models files backup llm_factory llm_setup token_optimizer metrics "
    "qt_theme workflows i18n",
    # 外との通信: 車体（Pi）と、別のリポジトリの検索エンジン
    "picarx_client neuracpu",
    # 機体の窓口。手順は、機体の名前や通信の仕方をここより上で知らない
    "robot",
    # 感覚と記憶
    "vision voice memory",
    # 走行、学習、場所
    "e2e",
    # 記録と文書から取る事実、行動、LLM が使う道具
    "facts behavior tools",
    # ロボットとの会話
    "agents",
    # Control Center の統合チャット
    "operator_chat",
    # 会話の評価
    "chat_eval llm_eval llm_benchmark",
    # 画面
    "gui",
)
RANK = {name: rank for rank, names in enumerate(LAYERS) for name in names.split()}
SAME_LAYER_OK = {("llm_factory", "config"), ("chat_eval", "llm_eval")} | {
    (name, "config") for name in LAYERS[0].split()
}
SAME_LAYER_OK |= {("config", "local_settings"), ("llm_setup", "llm_factory")}
SAME_LAYER_OK |= {("backup", "local_settings"), ("backup", "files"), ("i18n", "files")}


def package(path: Path) -> str:
    return path.relative_to(SRC).parts[0].removesuffix(".py")


def imported(path: Path):
    """そのファイルが読む src の下のパッケージ（関数の中の読み込みも数える）"""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level:
            base = path.relative_to(SRC.parent).parts[: -node.level]
            prefix = ".".join((*base, *filter(None, [node.module])))
            modules = [f"{prefix}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for module in modules:
            parts = module.split(".")
            if parts[0] == "src" and len(parts) > 1:
                yield parts[1], node.lineno


def test_every_package_has_a_layer():
    found = {package(path) for path in SRC.rglob("*.py")} - {"__init__"}
    assert found == set(RANK), "新しいパッケージは LAYERS のどの段か決めてください"


def test_lower_layers_do_not_import_upper_layers():
    wrong = []
    for path in sorted(SRC.rglob("*.py")):
        own = package(path)
        if own == "__init__":
            continue
        for other, line in imported(path):
            if other == own or (own, other) in SAME_LAYER_OK:
                continue
            if RANK.get(other, -1) >= RANK[own]:
                wrong.append(f"{path.relative_to(SRC)}:{line} {own} -> {other}")
    assert not wrong, "\n".join(wrong)


def test_neuracpu_package_only_connects():
    """NeuraCPU につなぐ部品だけを置く。評価と会話の資料は PiCar-X の会話の側に置く"""
    names = {path.name for path in (SRC / "neuracpu").iterdir() if path.name != "__pycache__"}
    assert names == {
        "__init__.py",
        "client.py",
        "errors.py",
        "launcher.py",
        "ollama_model.py",
        "search_profile.py",
        "service_command.py",
    }


HEAVY = ("torch", "langchain_core", "transformers")


@pytest.mark.parametrize(
    "module",
    [
        "src.e2e.data_viewer",
        "src.e2e.dataset.session_report",
        "src.e2e.evaluation.gate",
        "src.e2e.places.carry_gui",
        "src.gui.launcher",
        "src.gui.web.server",
    ],
)
def test_screens_and_checks_start_without_heavy_libraries(module):
    """読むと数秒とメモリがかかる。学習や会話をしない画面では、使う時まで読まない"""
    code = (
        f"import json, sys, {module}; print(json.dumps([m for m in {HEAVY} if m in sys.modules]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=SRC.parent, capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout.splitlines()[-1]) == []
