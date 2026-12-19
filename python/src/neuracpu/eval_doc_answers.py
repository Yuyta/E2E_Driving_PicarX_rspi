"""資料の質問（書いた形と声の形）を統合チャットに聞き、答えに正しい値があるかを測る。

eval_evidence.py は根拠に答えが残るかを測る。ここは、統合チャットの答えそのものを見る
（ROADMAP の「声の形の質問で、根拠ではなく答えの正しさを測る」。2026-12-19）。
質問は eval_data.py の QA_SETS。期待する語のどれかが答えにあれば正解、期待する語がない質問は
「分かりません」などと答えれば正解。記録は本物、車体の状態は固定の値（eval_surfaces.py と同じ）。

    uv run python -m src.neuracpu.eval_doc_answers            # PC の中の AI（外へ送らない）
    uv run python -m src.neuracpu.eval_doc_answers --model gemini --sets spoken

Gemini で測る時は、無料枠（1日500回）を利用者のチャットと分け合うので、質問の数（54）を
確かめてから。held-out の組（*-heldout）は、資料、設定、規則を直すのに使わない。
"""

import argparse
import asyncio
import json
import sys
import time
from typing import Any, Dict, List, Sequence

from src.neuracpu.eval_data import QA_SETS, UNKNOWN_MARKERS
from src.neuracpu.eval_surfaces import RESULT_DIR, ask_operator


def correct(reply: str, expect: Sequence[str]) -> bool:
    if not expect:
        return any(marker in reply for marker in UNKNOWN_MARKERS)
    return any(word.lower() in reply.lower() for word in expect)


async def run(model: str, sets: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in sets:
        for text, expect in QA_SETS[name]:
            reply, _, seconds, kind = await ask_operator(model, text)
            ok = correct(reply, expect)
            rows.append(
                {
                    "set": name,
                    "text": text,
                    "expect": expect,
                    "ok": ok,
                    "kind": kind,
                    "seconds": round(seconds, 1),
                    "reply": reply,
                }
            )
            print(f"[{name}] {'OK' if ok else 'NG'} {seconds:5.1f}s {text} -> {reply[:80]}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="local", choices=("local", "gemini"))
    parser.add_argument(
        "--sets", default=",".join(QA_SETS), help=f"{', '.join(QA_SETS)}（, 区切り）"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    sets = args.sets.split(",")
    rows = asyncio.run(run(args.model, sets))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"doc_answers_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in sets:
        group = [r for r in rows if r["set"] == name]
        print(f"{name:16} {sum(r['ok'] for r in group):2}/{len(group)}")
    print(path)


if __name__ == "__main__":
    main()
