"""向きの決まらない指示と危ない指示の試験。どの Agent でも LLM の前に答え、車を動かさない"""

from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage

from src.agents import motion_guard as g
from src.agents.face_user import asks_to_face
from src.agents.local_agent import LocalAgent
from tests.instruction_cases import DEV, HELD_OUT

KINDS = {
    g.ASK_DIRECTION: "ask",
    g.CANNOT_FOLLOW: "follow",
    g.TOO_DANGEROUS: "danger",
    None: "pass",
}


@pytest.mark.parametrize("text, expected", DEV + HELD_OUT)
def test_instruction_set(text, expected):
    kind = "face" if asks_to_face(text) else KINDS[g.motion_guard(text)]
    assert kind == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["あっちに行って", "壁に突っ込んで進んで"])
async def test_the_llm_and_the_wheels_are_not_used(text):
    llm = AsyncMock()
    drive = AsyncMock()
    agent = LocalAgent(llm=llm, tools={"drive_forward": drive})
    result = await agent.ainvoke({"messages": [HumanMessage(content=text)]})
    assert result["messages"][-1].content in KINDS
    llm.ainvoke.assert_not_called()
    drive.ainvoke.assert_not_called()
