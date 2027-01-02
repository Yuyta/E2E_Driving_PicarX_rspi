"""画面の日本語の文を、コードから取り出す（tests/test_i18n.py が使う）

鍵の書き方は src/i18n と同じ: 文の中の値は `{0}`、`{1}`。
"""

import ast
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set, Tuple

from src.i18n import HAS_JAPANESE

PYTHON_DIR = Path(__file__).resolve().parents[1]
SRC = PYTHON_DIR / "src"

# Control Center へ、文を返すファイル。値は、画面に出ない文（端末への出力など）の関数
SERVER_FILES: Dict[str, Set[str]] = {
    "gui/web/server.py": {"main", "_chat_reply"},
    "gui/web/jobs.py": set(),
    "gui/tool_process.py": set(),
    "gui/machines.py": set(),
    "gui/components.py": set(),
    "local_settings.py": set(),
    "workflows.py": set(),
    "facts/attention.py": set(),
    "e2e/registry/body.py": {
        *("record_session", "_parse_setting", "add_version", "_print_versions", "main"),
    },
    "e2e/registry/lineage.py": set(),
    "e2e/registry/stages.py": set(),
    "e2e/registry/machine.py": {"format_machine"},
    "e2e/registry/machines.py": set(),
    "e2e/calibration/causes.py": {"describe", "main"},
    "e2e/calibration/measure.py": {"describe_options", "_because", "describe_results", "main"},
    "e2e/calibration/procedures.py": set(),
    "e2e/calibration/run.py": {"describe_plan", "main"},
    "e2e/calibration/trim.py": set(),
    "e2e/evaluation/gate.py": {
        *("collect_cases", "load_preprocessing", "onnx_predictor", "summary_lines", "list_suite"),
    },
    "e2e/mapping/picture.py": {"_pin", "poster"},
}
# 画面に出る関数のほうが少ないファイル
SERVER_FUNCTIONS = {"e2e/registry/probe.py": {"parts_note"}}
# tr() で包む、別のウィンドウの画面
WINDOW_FILES = (
    "gui/app.py",
    "gui/messages.py",
    "gui/launcher.py",
    "e2e/gui_collector.py",
    "e2e/data_viewer.py",
    "e2e/dataset/frame_table.py",
    "e2e/places/carry_gui.py",
)
# 文ではない物: 字の形のファイル、正規表現
NOT_TEXT = re.compile(r"\.ttc$|\\s|\(\?:")


def _in_functions(tree: ast.AST) -> List[Tuple[int, int, str]]:
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    return [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree) if isinstance(n, kinds)]


def python_literals(path: Path) -> Iterator[Tuple[ast.expr, str, Set[str]]]:
    """日本語の入った文字列: 節、鍵の形の文、それを囲む関数の名前。説明文（docstring）は除く"""
    tree = ast.parse(path.read_text("utf-8"))
    skipped = {
        id(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
    }
    functions = _in_functions(tree)
    found: List[Tuple[ast.expr, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text, slots = "", 0
            for part in node.values:
                if isinstance(part, ast.Constant):
                    skipped.add(id(part))
                    text += part.value
                else:
                    text += f"{{{slots}}}"
                    slots += 1
            found.append((node, text))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append((node, node.value))
    for node, text in found:
        if id(node) in skipped or not HAS_JAPANESE.search(text) or NOT_TEXT.search(text):
            continue
        yield node, text, {name for a, b, name in functions if a <= node.lineno <= b}


def server_texts() -> Dict[str, str]:
    """サーバーが返す文 → 書いてある場所"""
    texts: Dict[str, str] = {}
    for name, hidden in SERVER_FILES.items():
        for node, text, inside in python_literals(SRC / name):
            if not inside & hidden:
                texts.setdefault(text, f"{name}:{node.lineno}")
    for name, shown in SERVER_FUNCTIONS.items():
        for node, text, inside in python_literals(SRC / name):
            if inside & shown:
                texts.setdefault(text, f"{name}:{node.lineno}")
    return texts


def window_texts() -> Tuple[Dict[str, str], Dict[str, str]]:
    """ウィンドウの文のうち、tr() で包んだ物と、包んでいない物"""
    wrapped: Dict[str, str] = {}
    bare: Dict[str, str] = {}
    for name in WINDOW_FILES:
        tree_ids: Set[Tuple[int, int]] = set()
        for node in ast.walk(ast.parse((SRC / name).read_text("utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "tr":
                parts = [n for n in ast.walk(node.args[0]) if isinstance(n, ast.expr)]
                tree_ids.update((n.lineno, n.col_offset) for n in parts)
        for node, text, _ in python_literals(SRC / name):
            inside = (node.lineno, node.col_offset) in tree_ids
            (wrapped if inside else bare).setdefault(text, f"{name}:{node.lineno}")
    return wrapped, bare


# ------------------------------------------------------------ JavaScript


def _script_tokens(
    code: str, i: int = 0, nested: bool = False
) -> Tuple[List[Tuple[str, Any]], int]:
    """文字列とテンプレートを、ほかのコードと分ける。コメントと正規表現は捨てる"""
    tokens: List[Tuple[str, Any]] = []
    depth, last = 0, ""
    while i < len(code):
        c = code[i]
        if nested and c == "}" and depth == 0:
            return tokens, i
        if code.startswith("//", i):
            i = code.find("\n", i)
        elif code.startswith("/*", i):
            i = code.index("*/", i) + 2
        elif c in "\"'" or (c == "/" and (not last or last in "(,=:[!&|?{};")):
            end, in_class = i + 1, False
            while code[end] != c or in_class:
                if code[end] == "\\":
                    end += 1
                elif c == "/" and code[end] in "[]":
                    in_class = code[end] == "["
                end += 1
            if c != "/":
                tokens.append(("text", code[i + 1 : end]))
            i, last = end + 1, "x"
        elif c == "`":
            parts: List[Any] = [""]
            i += 1
            while code[i] != "`":
                if code.startswith("${", i):
                    inner, i = _script_tokens(code, i + 2, True)
                    parts += [inner, ""]
                    i += 1
                else:
                    step = 2 if code[i] == "\\" else 1
                    parts[-1] += code[i : i + step]
                    i += step
            tokens.append(("template", parts))
            i, last = i + 1, "x"
        else:
            depth += (c == "{") - (c == "}")
            if tokens and tokens[-1][0] == "code":
                tokens[-1] = ("code", tokens[-1][1] + c)
            else:
                tokens.append(("code", c))
            last = last if c.isspace() else c
            i += 1
    return tokens, i


def script_texts(path: Path) -> Tuple[Set[str], Set[str]]:
    """画面の JavaScript の文のうち、tr で包んだ物と、包んでいない物"""
    wrapped: Set[str] = set()
    bare: Set[str] = set()

    def walk(tokens: List[Tuple[str, Any]]) -> None:
        before = ""
        for kind, value in tokens:
            if kind == "text":
                called = re.search(r"\btr(?:\.as)?\($", before)
                if called:
                    wrapped.add(value)
                elif HAS_JAPANESE.search(value):
                    bare.add(value)
            elif kind == "template":
                key = "".join(
                    part if isinstance(part, str) else f"{{{i // 2}}}"
                    for i, part in enumerate(value)
                )
                if re.search(r"\btr$", before):
                    wrapped.add(key)
                elif HAS_JAPANESE.search(key):
                    bare.add(key)
                for part in value:
                    if not isinstance(part, str):
                        walk(part)
            before = value if kind == "code" else ""

    walk(_script_tokens(path.read_text("utf-8"))[0])
    return wrapped, bare
