"""別のプロセスで動かすツールの、環境変数と終わり方の説明（ランチャーと Control Center が使う）"""

import os
from pathlib import Path
from typing import Dict, Optional

# Windows が異常終了の時に返す番号
_CRASHES = {
    0xC0000005: "使えないメモリに触れました",
    0xC00000FD: "処理の入れ子が深くなりすぎました",
    0xC0000374: "メモリの管理が壊れました",
    0xC0000409: "続けられない誤りを見つけて、自分で終わりました",
    0xC000013A: "外から閉じられました",
}


def tool_environment(python_dir: Path) -> Dict[str, str]:
    """この PC の環境変数と設定に、ツールの出力を読むための設定を足す"""
    return {
        **os.environ,
        "PYTHONPATH": str(python_dir),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        # 落ちた時に、どの行を動かしていたかを出力に残す
        "PYTHONFAULTHANDLER": "1",
        # Qt は、コンソールがないと最後の警告を出力に書かない。画面が落ちても、記録が空だった
        "QT_FORCE_STDERR_LOGGING": "1",
    }


def crash_text(code: Optional[int]) -> Optional[str]:
    """異常終了の番号の意味。ツールが自分で決めた終了コードなら None"""
    if code is None:
        return None
    number = code & 0xFFFFFFFF  # Qt は負の数で返す
    if number < 0xC0000000:
        return None
    reason = _CRASHES.get(number, "Windows がプログラムを止めました")
    return f"異常終了: {reason}（0x{number:08X}）"
