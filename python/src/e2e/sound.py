"""PC の音の合図。鳴り終わるまで待つので、画面や周期の処理からは別のスレッドで呼ぶ"""

from typing import Iterable, Tuple


def beep(pattern: Iterable[Tuple[int, int]]) -> None:
    """(周波数 Hz, 長さ ms) の並びを鳴らす。Windows 以外は端末のベル"""
    try:
        import winsound

        for freq, ms in pattern:
            winsound.Beep(freq, ms)
    except (ImportError, RuntimeError):
        print("\a", end="", flush=True)
