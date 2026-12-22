from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.token_optimizer import TokenOptimizer


def test_compress_history_short():
    optimizer = TokenOptimizer()
    messages = [
        HumanMessage(content="こんにちは"),
        AIMessage(content="こんにちは！何か用ですか？"),
    ]
    # max_history_turns (10) 未満ならそのまま
    compressed = optimizer.compress_history(messages)
    assert len(compressed) == 2


def test_compress_history_long():
    optimizer = TokenOptimizer()
    messages = []
    for i in range(15):
        messages.append(HumanMessage(content=f"質問 {i}"))
        messages.append(AIMessage(content=f"回答 {i}"))

    # 30件あるので圧縮されて先頭に要約SystemMessageが入り、直近のみ残る
    compressed = optimizer.compress_history(messages)
    assert len(compressed) < len(messages)
    assert "【過去の対話要約】" in compressed[0].content


def test_compress_history_keeps_tool_calls_with_their_results():
    optimizer = TokenOptimizer()
    call = AIMessage(content="", tool_calls=[{"name": "stop_moving", "args": {}, "id": "x"}])
    messages = [HumanMessage(content="質問"), AIMessage(content="回答")] * 3 + [
        HumanMessage(content="止まって"),
        call,
        ToolMessage(content="停止完了", tool_call_id="x"),
        AIMessage(content="停止しました"),
        HumanMessage(content="次"),
        AIMessage(content="はい"),
        HumanMessage(content="最新"),
    ]
    compressed = optimizer.compress_history(messages)
    assert "【過去の対話要約】" in compressed[0].content
    assert isinstance(compressed[1], HumanMessage)
    assert not any(isinstance(message, ToolMessage) for message in compressed)


def test_old_turns_are_words_not_data():
    turn = [
        HumanMessage(content="前の距離を測って"),
        AIMessage(content="", tool_calls=[{"name": "measure", "args": {}, "id": "x"}]),
        ToolMessage(content="{'distance_cm': 45.2}", tool_call_id="x"),
        AIMessage(
            content=[{"type": "text", "text": "45センチです。", "extras": {"signature": "Ep"}}]
        ),
    ]
    lines = TokenOptimizer().compress_history(turn * 5)[0].content.splitlines()
    assert lines[1:3] == ["- User: 前の距離を測って", "- Bot: 45センチです。"]
    assert set(lines[1:]) == set(lines[1:3])


def test_a_cut_sentence_is_marked():
    long = "あ" * 80
    messages = [HumanMessage(content=long), AIMessage(content="はい")] * 6
    assert f"- User: {'あ' * 50}…" in TokenOptimizer().compress_history(messages)[0].content
