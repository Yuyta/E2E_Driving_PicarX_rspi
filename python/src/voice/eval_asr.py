"""音声認識（Whisper）の設定を、合成した日本語の発話で比べる。マイクも Pi も使わない。

    uv run python -m src.voice.eval_asr
    uv run python -m src.voice.eval_asr --configs small-b1,turbo-b1

発話は OpenJTalk で合成し、ノート PC の内蔵マイクを想定して、音量を下げ、帯域を狭め、
雑音を混ぜる。合成音声は人の声よりはっきりしているので、正確さの絶対値ではなく、設定どうしの
比較に使う。発話はすべて架空の文で、録音した声は使わない（個人情報を含まない）。
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict

import numpy as np

from src.voice.listener import (
    INITIAL_PROMPT,
    REAZONSPEECH,
    SAMPLE_RATE,
    _load_whisper,
    add_question_mark,
    normalize,
)

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "asr_bench"

# 会話・操作・マニュアル・一般の質問。最後の列は、意味を取り違えていないかを見る語
UTTERANCES = [
    ("あなたの名前を教えて", ["名前"]),
    ("あなたは誰ですか", ["誰"]),
    ("緊急停止ボタンはどこにありますか", ["緊急停止"]),
    ("それはどこにあるんですか", ["どこ"]),
    ("少し前に進んで", ["前"]),
    ("右に曲がって", ["右"]),
    ("止まって", ["止ま"]),
    ("バックして", ["バック"]),
    ("ハンドルをまっすぐにして", ["ハンドル"]),
    ("前に何がある", ["何"]),
    ("電池はどれくらい残ってる", ["電池"]),
    ("私の名前はたろうです覚えておいて", ["たろう", "覚え"]),
    ("前回は何の話をしたっけ", ["前回"]),
    ("コントロールセンターの開き方を教えて", ["コントロールセンター"]),
    ("走行データ収集で録画を始めるキーは", ["録画"]),
    ("モデルの採否はどのファイルに記録される", ["採否"]),
    ("今日の東京の天気は", ["天気"]),
    ("富士山の高さは", ["富士山"]),
    ("ありがとう助かったよ", ["ありがとう"]),
    ("こんにちは元気", ["こんにちは"]),
]
# 手がかりの文の調整に使っていない発話。手がかりの文に入れた語に寄りすぎていないかを見る
HELDOUT_UTTERANCES = [
    ("左に曲がりながら進んで", ["左"]),
    ("カメラで前を見て", ["カメラ"]),
    ("君の好きな食べ物は何", ["好き"]),
    ("床のセンサーの値はいくつ", ["センサー"]),
    ("今日はいい天気だね", ["天気"]),
    ("緊急停止を解除するにはどうするの", ["解除"]),
    ("マニュアルで交差検証の使い方を調べて", ["交差検証"]),
    ("ありがとうまたね", ["ありがとう"]),
    ("あなたは何ができるの", ["何"]),
    ("さっきの話の続きを教えて", ["続き"]),
]
# (名前, モデル, ビーム幅, 手がかりの文を使うか)
CONFIGS = {
    "small-b1": ("small", 1, True),  # 今の設定
    "small-b5": ("small", 5, True),
    "base-b1": ("base", 1, True),
    "turbo-b1": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", 1, True),
    "turbo-b5": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", 5, True),
    # 既定。日本語専用の ReazonSpeech（sherpa-onnx、話題の語を優先する設定）
    "reazonspeech": ("reazonspeech", 4, False),
}
CONDITIONS = {
    # 名前: (音量, 雑音の大きさ（信号との比 dB）, 速さ)
    "clean": (0.3, None, 1.0),
    "laptop": (0.05, 20.0, 1.0),  # 内蔵マイクで少し離れて話した想定
    "noisy_fast": (0.05, 10.0, 1.2),  # 雑音が多く、早口
}
PUNCTUATION = str.maketrans("", "", "、。，．,.!！?？ 　「」")


def synthesize(text: str, volume: float, snr_db, speed: float, seed: int) -> np.ndarray:
    import pyopenjtalk

    wave, rate = pyopenjtalk.tts(text, speed=speed)
    wave = wave.astype(np.float64) / 32768.0
    # 48kHz → 16kHz。内蔵マイクの狭い帯域に近づけるため、先に移動平均で高い音を弱める
    wave = np.convolve(wave, np.ones(6) / 6, mode="same")
    audio = wave[:: rate // SAMPLE_RATE]
    audio = np.concatenate([np.zeros(SAMPLE_RATE // 4), audio, np.zeros(SAMPLE_RATE // 4)])
    audio = audio / (np.max(np.abs(audio)) or 1.0) * volume
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=len(audio))
        noise = np.convolve(noise, np.ones(4) / 4, mode="same")  # 部屋の雑音に近い低めの音
        power = np.mean(audio**2) / (10 ** (snr_db / 10))
        audio = audio + noise / np.sqrt(np.mean(noise**2)) * np.sqrt(power)
    return audio.astype(np.float32)


def reading(text: str) -> str:
    import pyopenjtalk

    return pyopenjtalk.g2p(text, kana=True).translate(PUNCTUATION)


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.translate(PUNCTUATION), hypothesis.translate(PUNCTUATION)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / max(1, len(ref))


def evaluate(name: str, threads: int, prompt: str, utterances=UTTERANCES) -> Dict:
    from faster_whisper import WhisperModel

    model_name, beam, use_prompt = CONFIGS[name]
    started = time.perf_counter()
    try:
        if model_name == REAZONSPEECH:
            model = _load_whisper(REAZONSPEECH)  # GUI と同じ読み込み
        else:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                local_files_only=True,
            )
    except Exception as error:
        return {"config": name, "error": str(error)}
    load = time.perf_counter() - started
    rows = []
    for condition, (volume, snr, speed) in CONDITIONS.items():
        for index, (text, keys) in enumerate(utterances):
            audio = synthesize(text, volume, snr, speed, seed=index)
            started = time.perf_counter()
            segments, _ = model.transcribe(
                normalize(audio),
                language="ja",
                beam_size=beam,
                vad_filter=True,
                initial_prompt=prompt if use_prompt else None,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            hypothesis = add_question_mark("".join(s.text for s in segments).strip())
            seconds = time.perf_counter() - started
            rows.append(
                {
                    "condition": condition,
                    "text": text,
                    "heard": hypothesis,
                    "cer": round(cer(text, hypothesis), 3),
                    # 読み（カタカナ）での誤り。「右」と「みぎ」のような書き方の違いは数えない
                    "kana_cer": round(cer(reading(text), reading(hypothesis)), 3),
                    "keys_ok": all(reading(k) in reading(hypothesis) for k in keys),
                    "seconds": round(seconds, 2),
                    "audio_sec": round(len(audio) / SAMPLE_RATE, 2),
                }
            )
    summary = {
        "config": name,
        "threads": threads,
        "load_s": round(load, 1),
        "cer": round(statistics.mean(r["cer"] for r in rows), 3),
        "kana_cer": round(statistics.mean(r["kana_cer"] for r in rows), 3),
        "keys_ok": f"{sum(r['keys_ok'] for r in rows)}/{len(rows)}",
        "median_s": round(statistics.median(r["seconds"] for r in rows), 2),
        "by_condition": {
            c: round(statistics.mean(r["cer"] for r in rows if r["condition"] == c), 3)
            for c in CONDITIONS
        },
    }
    return {**summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prompt", default=INITIAL_PROMPT, help="Whisper に渡す手がかりの文")
    parser.add_argument("--heldout", action="store_true", help="調整に使っていない発話で測る")
    args = parser.parse_args()
    report = []
    for name in args.configs.split(","):
        utterances = HELDOUT_UTTERANCES if args.heldout else UTTERANCES
        result = evaluate(name, args.threads, args.prompt, utterances)
        report.append(result)
        print({k: v for k, v in result.items() if k != "rows"}, flush=True)
        for row in result.get("rows", []):
            if row["cer"] > 0:
                print(
                    f"   [{row['condition']}] {row['text']} -> {row['heard']} (CER {row['cer']})",
                    flush=True,
                )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"asr_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
