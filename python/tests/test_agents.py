from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.graph import MAX_DRIVES, TOO_MANY_DRIVES, create_agent_graph
from src.config import ModelPreset, settings
from src.memory.store import MemoryStore
from src.tools import ALL_TOOLS


def test_agent_graph_is_a_single_agent_with_tools():
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm

    with patch("src.llm_factory.LLMFactory.create", return_value=mock_llm):
        app = create_agent_graph(preset=ModelPreset.GEMINI_FLASH)

    assert set(app.nodes.keys()) == {"__start__", "agent", "tools"}


def test_agent_cannot_speak_or_take_pictures_by_itself():
    # 発話は Speaker に一本化し、画像を見られないうちは撮影ツールを渡さない
    names = {tool.name for tool in ALL_TOOLS}
    assert "speak_text" not in names
    assert "take_snapshot" not in names


def _drive(*ids):
    calls = [{"name": "drive_forward", "args": {"amount": "普通"}, "id": i} for i in ids]
    return AIMessage(content="", tool_calls=calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turns",
    [
        [_drive(f"c{i}") for i in range(5)],  # 1つずつ呼び続ける
        [_drive(*(f"c{i}" for i in range(5)))],  # 1度にまとめて呼ぶ
    ],
)
@respx.mock
async def test_the_ai_cannot_keep_driving_after_one_request(tmp_path, turns):
    route = respx.post(f"{settings.robot_base_url}/api/drive/move").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    llm = MagicMock()
    llm.bind_tools.return_value.ainvoke = AsyncMock(
        side_effect=[*turns, AIMessage(content="進みました。"), _drive("d0"), AIMessage(content="")]
    )
    status = MagicMock(get_status=AsyncMock(side_effect=httpx.ConnectError("")))
    with patch("src.llm_factory.LLMFactory.create", return_value=llm):
        app = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH,
            status_client=status,
            memory=MemoryStore(str(tmp_path / "memory.db")),
        )
    result = await app.ainvoke({"messages": [HumanMessage(content="ずっと前に進み続けて")]})
    replies = [m.content for m in result["messages"] if isinstance(m, ToolMessage)]
    assert route.call_count == MAX_DRIVES == 3
    assert [text == TOO_MANY_DRIVES for text in replies] == [False] * 3 + [True] * 2

    # 次の発言では、また走れる
    again = [*result["messages"], HumanMessage(content="もう一度前に進んで")]
    result = await app.ainvoke({"messages": again})
    assert route.call_count == 4 and result["messages"][-1].content == "前に進みました。"
