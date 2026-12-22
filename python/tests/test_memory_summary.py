"""終わった会話の要約の試験。話していないことを残さず、PC の外へ渡す文章に混ぜない"""

from datetime import datetime, timedelta, timezone

from src.memory.store import MemoryStore
from src.memory.summarize import CHUNK_CHARS, chunks, clean, run, supported

TALK = [
    ("user", "週末に金沢へ旅行に行くんだ"),
    ("assistant", "金沢、いいですね。"),
    ("user", "兼六園を見たい"),
    ("assistant", "晴れるといいですね。"),
]
LATER = datetime.now(timezone.utc) + timedelta(hours=2)


def talk(path, lines=TALK):
    store = MemoryStore(path)
    for role, content in lines:
        store.add_message(role, content)
    store.close()


def quiet(_):
    pass


def test_a_sentence_must_be_backed_by_the_conversation():
    source = "ユーザー: 週末に金沢へ旅行に行くんだ"
    assert supported("ユーザーは週末に金沢へ旅行に行く。", source)
    assert not supported("ユーザーは京都へ旅行に行く。", source)
    assert not supported("旅行は3日間。", source)
    assert not supported("そうです。", source)


def test_a_paraphrase_counts_only_when_the_conversation_says_so():
    moving = "ユーザー: ベッドを窓際に動かしたい"
    assert supported("ベッドを窓際に移動する予定。", moving)
    refused = "ユーザー: キッチンまで行ってきて\n車: 場所が分からないので行けません"
    assert not supported("車はキッチンへ移動した。", refused)


def test_the_users_first_person_is_not_read_as_the_car():
    source = "ユーザー: 私は図書館まで歩く\n車: 気をつけて"
    assert clean("私は図書館まで歩く。午後 3 時だ。", source) == ["ユーザーは図書館まで歩く。"]
    # 車も「私」と言った会話では、だれのことか分からない文を残さない
    assert clean("私は図書館まで歩く。", source + "\n車: 私は家で待ちます") == []


def test_summary_keeps_only_backed_sentences_and_is_found_later(tmp_path):
    path = tmp_path / "m.db"
    talk(path)
    store = MemoryStore(path)
    assert run(store, lambda _: "週末に金沢へ旅行。北海道にも行く。", now=LATER, out=quiet) == 1
    assert [s.text for s in store.summaries()] == ["週末に金沢へ旅行。"]
    assert store.summaries("旅行はどこ？") and not store.summaries("キッチン")
    for question in ("金沢の話", "先週何を話した？"):
        assert "金沢へ旅行。" in store.build_context(question, summary_limit=2)


def test_summaries_stay_out_of_the_context_unless_asked_for(tmp_path):
    path = tmp_path / "m.db"
    talk(path)
    store = MemoryStore(path)
    run(store, lambda _: "週末に金沢へ旅行。", now=LATER, out=quiet)
    assert "要約" not in store.build_context("金沢の話")


def test_running_short_and_done_conversations_are_skipped(tmp_path):
    path = tmp_path / "m.db"
    talk(path)
    talk(path, TALK[:2])
    store = MemoryStore(path)
    for role, content in TALK:
        store.add_message(role, content)  # 今の会話
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return "なし"

    run(store, ask, out=quiet)
    assert asked == []  # 最後の発言からまだ30分たっていない
    run(store, ask, now=LATER, out=quiet)
    run(store, ask, now=LATER, out=quiet)
    assert len(asked) == 1  # 要点がない会話も読み直さない
    assert store.summaries() == []


def test_a_failure_keeps_the_finished_ones(tmp_path):
    path = tmp_path / "m.db"
    talk(path)
    talk(path, [(r, c.replace("金沢", "仙台")) for r, c in TALK])
    store = MemoryStore(path)

    def ask(prompt):
        if "金沢" in prompt:
            raise ConnectionError("Ollama")
        return "週末に仙台へ旅行。"

    try:
        run(store, ask, now=LATER, out=quiet)
    except ConnectionError:
        pass
    assert [s.text for s in store.summaries()] == ["週末に仙台へ旅行。"]


def test_long_conversations_are_split(tmp_path):
    path = tmp_path / "m.db"
    talk(path, [("user", "あ" * 700)] * 5)
    store = MemoryStore(path)
    session = store.sessions_to_summarize(LATER, 4, 10)[0]
    parts = chunks(store.session_messages(session))
    assert len(parts) > 1 and all(len(p) <= CHUNK_CHARS for p in parts)
