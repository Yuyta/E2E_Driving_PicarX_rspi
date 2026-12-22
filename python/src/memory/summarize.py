"""終わった会話を短く要約して残す（ROADMAP の M5「夜間の記憶の要約」）

過去の会話は1文ずつ探すので、「先週何を話した？」のように話の全体を聞かれると答えにくい。
使っていない時間に、会話ごとの要約を PC の中の LLM で作っておく。

- **PC の外へ送らない**。要約は PC の LLM（Ollama）だけで作り、ローカルの Agent だけが読む
- **裏付けのない文は捨てる**。小さなモデルは話していないことを足すので、要約の文に出てくる
  固有の語（漢字、カタカナ、英数字）が元の会話にあるかを確かめる（`supported`）
- 元の会話は消さない。要約は探すための手がかりで、細かい答えは元の会話から取る
- 今の会話と、最後の発言から30分たっていない会話は要約しない。続きが来ると話が途中になる

使い方（車も Pi も要らない。1つの会話に数秒。最初だけモデルの読み込みを待つ）:
    uv run python -m src.memory.summarize              # まだの会話を新しい順に10個まで
    uv run python -m src.memory.summarize --limit 50
    uv run python -m src.memory.summarize --list       # 作った要約を見る
"""

import argparse
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional

from src.memory.store import MemoryStore, StoredMessage

DEFAULT_LIMIT = 10
QUIET = timedelta(minutes=30)
MIN_MESSAGES = 4
# 1回に読ませる長さ。長い会話は分けて要約し、つなぐ（文脈の長さと待ち時間を抑える）
CHUNK_CHARS = 1500
MAX_SENTENCES = 3
MAX_SENTENCE_CHARS = 80
MAX_SUMMARY_TOKENS = 160

PROMPT = f"""次の会話の要点を、日本語の{MAX_SENTENCES}文以内で書いてください。
- 会話に出てきた言葉だけを使い、書いていないことは足さない
- 挨拶や相づちは書かない。要点がなければ「なし」とだけ書く

会話:
"""
ROLES = {"user": "ユーザー", "assistant": "車"}
WORDS = re.compile(r"[一-龥々]{2,}|[ァ-ヶー]{2,}|[A-Za-z0-9.]{2,}|\d+")
# 会話のことを言う語。元の会話になくてよい
ABOUT_TALK = {"ユーザー", "会話", "質問", "回答", "説明", "確認", "返事", "内容", "要点", "依頼"}
ABOUT_TALK |= {"予定", "計画", "希望", "相談"}
# 要約でよくある言い換え。元の会話にその言い方がある時だけ認める（していない移動などを通さない）
PARAPHRASES = {
    "移動": ("動か", "動い", "動く"),
    "交換": ("替え", "換え"),
    "変更": ("替え", "変え", "やめ", "違"),
    "中止": ("やめ",),
    "現在": ("今",),
}
# 「3 時」のように、数字の前後に入る空白
DIGIT_SPACE = re.compile(r"(?<=\d) +(?=[^\x00-\x7f])|(?<=[^\x00-\x7f]) +(?=\d)")
# 要約は後で車の Agent が読むので、利用者の「私」を残すと車のことに読める
FIRST_PERSON = re.compile(r"(?:私|僕|俺)(?=[はがのをにもと、])")
NOTHING = re.compile(r"(?:要点は)?(?:なし|ありません|特になし)[。]?")


def supported(sentence: str, source: str) -> bool:
    """文に出てくる語が、全部元の会話にあるか。語がない文は、何も言っていないので捨てる"""
    words = [w for w in WORDS.findall(sentence) if w not in ABOUT_TALK]
    return bool(words) and all(
        word in source or any(stem in source for stem in PARAPHRASES.get(word, ()))
        for word in words
    )


def clean(answer: str, source: str) -> List[str]:
    answer = DIGIT_SPACE.sub("", answer)
    car_said = "".join(line for line in source.splitlines() if line.startswith(ROLES["assistant"]))
    if not FIRST_PERSON.search(car_said):
        answer = FIRST_PERSON.sub(ROLES["user"], answer)
    sentences = [s.strip(" \t-・") for s in re.split(r"(?<=。)|\n", answer)]
    return [
        s
        for s in sentences
        if s
        and len(s) <= MAX_SENTENCE_CHARS
        and not NOTHING.fullmatch(s)
        and not FIRST_PERSON.search(s)  # 車も「私」と言った会話では、だれのことか決められない
        and supported(s, source)
    ][:MAX_SENTENCES]


def chunks(messages: List[StoredMessage]) -> List[str]:
    result, current = [], ""
    for message in messages:
        line = f"{ROLES.get(message.role, message.role)}: {message.content[:CHUNK_CHARS]}\n"
        if current and len(current) + len(line) > CHUNK_CHARS:
            result.append(current)
            current = ""
        current += line
    return [*result, current] if current else result


def summarize(messages: List[StoredMessage], ask: Callable[[str], str]) -> str:
    """裏付けのある文だけをつないで返す。なければ空文字"""
    sentences: List[str] = []
    for text in chunks(messages):
        for sentence in clean(ask(PROMPT + text), text):
            if sentence not in sentences:
                sentences.append(sentence)
    return "".join(s if s.endswith("。") else s + "。" for s in sentences)


def run(
    store: MemoryStore,
    ask: Callable[[str], str],
    limit: int = DEFAULT_LIMIT,
    now: Optional[datetime] = None,
    out: Callable[[str], None] = print,
) -> int:
    """まだの会話を要約し、作った数を返す。途中で失敗しても、済んだ分は残る"""
    before = (now or datetime.now(timezone.utc)) - QUIET
    made = 0
    for session_id in store.sessions_to_summarize(before, MIN_MESSAGES, limit):
        messages = store.session_messages(session_id)
        summary = summarize(messages, ask)
        # 要点がない会話も空で残し、次に同じ会話を読み直さない
        store.save_summary(session_id, summary, messages[-1].id)
        made += bool(summary)
        out(f"{messages[0].created_at[:10]} {summary or '（要点なし）'}")
    return made


def ask_local() -> Callable[[str], str]:
    from src.llm_factory import LLMFactory

    llm = LLMFactory.create_local(temperature=0.0, num_predict=MAX_SUMMARY_TOKENS)
    return lambda prompt: str(llm.invoke(prompt).content)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize finished conversations on this PC")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Conversations per run")
    parser.add_argument("--list", action="store_true", help="Show the summaries made so far")
    args = parser.parse_args(argv)
    store = MemoryStore()
    try:
        if args.list:
            for summary in store.summaries():
                print(f"{summary.day} {summary.text}")
            return 0
        made = run(store, ask_local(), args.limit)
    except Exception as exc:  # Ollama が動いていない時など。済んだ分は保存してある
        print(f"要約を続けられません: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(f"要約した会話: {made}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
