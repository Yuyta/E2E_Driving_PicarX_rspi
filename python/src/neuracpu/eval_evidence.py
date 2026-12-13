"""資料の質問で、答えが検索の根拠に残る割合を測る（LLM は使わない。1問1秒ほど）。

Agent と同じ量（EVIDENCE_CHARS）で手元の資料を検索し、期待する語が根拠に入っているかを数える。
答えのない質問（期待する語が空）は、検索が何も返さなかった割合を参考に出す（Agent は根拠が
あっても「見つかりません」と答えられるので、返ったこと自体は誤りではない）。

資料の書き方・検索の設定（configs/knowledge_search.toml）・NeuraCPU の根拠の選び方を変える時に、
変える前と後で測り比べる。held-out の組は調整に使わない（ここに合わせて変えない）:

    uv run python -m src.neuracpu.eval_evidence
    uv run python -m src.neuracpu.eval_evidence --chars 500 --output result.json

検索サーバーが動いていなければ NEURACPU_ROOT の NeuraCPU を起動する（会話の画面と同じ）。
"""

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

from src.neuracpu.eval_data import QA_SETS

QA = Sequence[Tuple[str, Sequence[str]]]


@dataclass
class SetResult:
    name: str
    answerable: int = 0
    kept: int = 0  # 答えのある質問で、期待する語が根拠に入った数
    unanswerable: int = 0
    empty: int = 0  # 答えのない質問で、検索が何も返さなかった数
    errors: int = 0
    misses: List[str] = field(default_factory=list)


async def measure(name: str, qa: QA, search, chars: int) -> SetResult:
    """search は NeuraCPUClient.search と同じ形（kind, query, max_chars）"""
    result = SetResult(name)
    for question, expect in qa:
        found = await search("local", question, chars)
        if not found.ok:
            result.errors += 1
            result.misses.append(f"{question}（検索の失敗: {found.error_kind}）")
            continue
        evidence = " ".join(source.text for source in found.sources)
        if expect:
            result.answerable += 1
            if any(word in evidence for word in expect):
                result.kept += 1
            else:
                result.misses.append(
                    f"{question}（{len(found.sources)}件、{'/'.join(expect)} なし）"
                )
        else:
            result.unanswerable += 1
            result.empty += not found.sources
    return result


def report(results: Sequence[SetResult], chars: int) -> str:
    lines = [
        f"根拠 {chars} 文字。答えが根拠に残った数 / 答えのある質問、"
        "検索が何も返さなかった数 / 答えのない質問（参考）",
        "組 | 答えが残った | 答えなしで空",
    ]
    for r in results:
        lines.append(f"{r.name} | {r.kept}/{r.answerable} | {r.empty}/{r.unanswerable}")
    for r in results:
        lines.extend(f"  取りこぼし[{r.name}] {miss}" for miss in r.misses)
    return "\n".join(lines)


async def run(names: Sequence[str], chars: int) -> List[SetResult]:
    from src.neuracpu.client import client_from_settings

    client = client_from_settings()
    try:
        info = await asyncio.to_thread(client.ensure_started)
        print(f"[neuracpu] {client.base_url} chunks={info.chunks} profile={info.profile or '-'}")
        return [await measure(name, QA_SETS[name], client.search, chars) for name in names]
    finally:
        client.close()


def main():
    from src.agents.neuracpu_agent import EVIDENCE_CHARS

    parser = argparse.ArgumentParser(description="資料の質問で、答えが検索の根拠に残る割合を測る")
    parser.add_argument(
        "--sets", nargs="+", choices=sorted(QA_SETS), default=list(QA_SETS), help="測る質問の組"
    )
    parser.add_argument(
        "--chars", type=int, default=EVIDENCE_CHARS, help="根拠の文字数（既定は Agent と同じ）"
    )
    parser.add_argument("--output", help="結果を JSON で保存するパス")
    args = parser.parse_args()

    results = asyncio.run(run(args.sets, args.chars))
    print(report(results, args.chars))
    if args.output:
        data = {"chars": args.chars, "sets": [asdict(r) for r in results]}
        Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
        print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
