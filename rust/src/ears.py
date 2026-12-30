"""車のマイクで合図の言葉を聞き取る。`ears.rs` が `python3 -c` で動かす。

引数は vosk のモデルのフォルダと、聞き分ける言葉の JSON。標準出力に1行ずつ書く。
  ready           用意ができた。標準入力に1行来たら聞き始める
  heard <言葉>    1回の発話で聞こえた言葉（一覧にない言葉は [unk]）
  error <理由>    続けられない
標準入力が閉じたら終わる。サーバーが落ちた時も、マイクを開いたままにしない。
音は認識に渡すだけで、保存も送信もしない。
"""

import json
import os
import re
import subprocess
import sys
import threading

RATE = 16000
CHUNK_BYTES = 3200  # 0.1秒


def microphone():
    listing = subprocess.run(
        ["arecord", "-l"], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}
    ).stdout
    found = re.search(r"^card \d+: (\S+) .*, device (\d+):", listing, re.MULTILINE)
    if found is None:
        raise RuntimeError("マイクが見つかりません")
    return f"plughw:CARD={found[1]},DEV={found[2]}"


def leave_when_closed():
    for _ in sys.stdin:
        pass
    os._exit(0)


def main(model_dir, grammar):
    if not os.path.isdir(model_dir):
        raise RuntimeError("音声認識のモデルがありません")
    import vosk

    vosk.SetLogLevel(-1)
    mic = microphone()
    recognizer = vosk.KaldiRecognizer(vosk.Model(model_dir), RATE, grammar)
    print("ready", flush=True)
    if not sys.stdin.readline():
        return
    threading.Thread(target=leave_when_closed, daemon=True).start()
    command = ["arecord", "-q", "-D", mic, "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as recording:
        while data := recording.stdout.read(CHUNK_BYTES):
            if recognizer.AcceptWaveform(data):
                text = json.loads(recognizer.Result())["text"]
                if text:
                    print(f"heard {text}", flush=True)
    raise RuntimeError("マイクの音が届きません")


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception as error:
        print(f"error {error}", flush=True)
        sys.exit(1)
