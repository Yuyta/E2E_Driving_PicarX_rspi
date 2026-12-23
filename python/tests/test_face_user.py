"""「こっちを見て」（src/agents/face_user.py）。カメラと画像認識は偽物に置き換える"""

import base64
import io
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from langchain_core.messages import HumanMessage
from PIL import Image

from src.agents import face_user as f
from src.agents.graph import create_agent_graph
from src.agents.local_agent import LocalAgent
from src.config import ModelPreset, settings
from src.memory.store import MemoryStore
from src.models import MAX_PAN_DEG, MAX_PAN_HOLD_MS
from src.picarx_client.client import CameraPanError
from src.vision.local_vlm import VLM_FAILED, LocalVision
from src.vision.look_around import AROUND_ANGLES, angle_at


class Camera:
    """向けた角度を覚える偽物のカメラ"""

    def __init__(self, refuse_after=None):
        self.turned = []
        self.refuse_after = refuse_after

    async def pan_camera(self, angle, hold_ms=5000):
        if self.refuse_after is not None and len(self.turned) >= self.refuse_after:
            raise CameraPanError("走行中はカメラを振れません")
        self.turned.append((angle, hold_ms))
        return 0.0

    async def get_camera_snapshot(self):
        picture = io.BytesIO()
        Image.new("RGB", (64, 48), (200, 200, 200)).save(picture, "JPEG")
        encoded = base64.b64encode(picture.getvalue()).decode()

        class Snapshot:
            image_base64 = encoded
            age_ms = 0

        return Snapshot()


@pytest.mark.parametrize(
    "text",
    [
        "こっちを見て",
        "こっち見て！",
        "ねえ、こっち向いて",
        "私の方を見てくれる？",
        "こちらを向いてください",
        "カメラをこっちに向けて",
        "PiCar、こっち見て",
    ],
)
def test_requests_to_look_at_me(text):
    assert f.asks_to_face(text)


@pytest.mark.parametrize(
    "text",
    [
        "こっちに来て",
        "こっちの本を見て",
        "前を見て",
        "こっちを見て何が見える？",
        "友だちがこっちを見てた",
        "左を向いて",
        "カメラを右に向けて",
        "カメラを私の部屋に向けて",
        "猫が、こっちを見て",
    ],
)
def test_other_requests_are_left_alone(text):
    assert not f.asks_to_face(text)


def test_places_in_the_wide_picture_are_turned_into_directions():
    centers = [angle_at((index + 0.5) / 3) for index in range(3)]
    assert centers == list(AROUND_ANGLES)
    assert angle_at(0.5 + 0.1) > 0 > angle_at(0.5 - 0.1)
    # 隣り合う画像の境目は、どちらから数えてもほぼ同じ向き
    assert abs(angle_at(1 / 3 - 0.001) - angle_at(1 / 3 + 0.001)) <= 5
    assert angle_at(0.0) == -MAX_PAN_DEG and angle_at(1.0) == MAX_PAN_DEG


def found(place):
    return AsyncMock(return_value=place)


async def test_the_camera_turns_to_the_person():
    camera = Camera()
    assert await f.face_user(LocalVision(client=camera), find=found(0.84)) == f.FACED
    assert [angle for angle, _ in camera.turned[:4]] == [*AROUND_ANGLES, 0]
    assert camera.turned[4:] == [(angle_at(0.84), MAX_PAN_HOLD_MS)]


async def test_nobody_and_failures_are_told_and_the_camera_stays_in_front():
    camera = Camera()
    assert await f.face_user(LocalVision(client=camera), find=found(None)) == f.NOBODY
    assert camera.turned[-1][0] == 0
    offline = AsyncMock(side_effect=httpx.ConnectError("Ollama が動いていない"))
    assert await f.face_user(LocalVision(client=Camera()), find=offline) == VLM_FAILED
    # 走行中は、画像認識を呼ばずに断る
    never = AsyncMock()
    assert await f.face_user(LocalVision(client=Camera(0)), find=never) == f.CANNOT_TURN
    never.assert_not_called()
    # 見回した後に走り出していたら、向けない
    late = LocalVision(client=Camera(4))
    assert await f.face_user(late, find=found(0.5)) == f.CANNOT_TURN


@pytest.mark.parametrize(
    "content, place",
    [
        ('{"person": true, "x": 250}', 0.25),
        ('{"person": true, "x": 1200}', 1.0),
        ('{"person": true, "x": -1}', None),
        ('{"person": false, "x": 500}', None),
    ],
)
@respx.mock
async def test_the_answer_of_the_picture_model(content, place):
    url = f"{settings.ollama_base_url}/api/chat"
    chat = respx.post(url).respond(json={"message": {"content": content}})
    assert await f.find_person("aW1hZ2U=") == place
    sent = json.loads(chat.calls.last.request.read())
    assert sent["messages"][0]["images"] == ["aW1hZ2U="]


@respx.mock
async def test_a_broken_answer_is_an_error():
    chat = respx.post(f"{settings.ollama_base_url}/api/chat")
    for content in ("人がいます", '{"person": true}'):
        chat.respond(json={"message": {"content": content}})
        with pytest.raises(ValueError):
            await f.find_person("aW1hZ2U=")


async def test_every_conversation_looks_without_asking_the_llm():
    llm = AsyncMock()
    llm.bind_tools = lambda tools: llm
    asked = {"messages": [HumanMessage(content="こっちを見て")]}
    with (
        patch("src.agents.local_agent.face_user", AsyncMock(return_value=f.FACED)) as face,
        patch("src.llm_factory.LLMFactory.create", return_value=llm),
    ):
        local = LocalAgent(llm=llm, tools={}, memory=MemoryStore(":memory:"))
        gemini = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH, status_client=AsyncMock(), memory=local._memory
        )
        for agent in (local, gemini):
            assert (await agent.ainvoke(asked))["messages"][-1].content == f.FACED
    assert face.await_count == 2
    llm.ainvoke.assert_not_called()
