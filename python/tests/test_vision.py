import asyncio
import base64
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

from src.agents.local_agent import LocalAgent
from src.llm_factory import OLLAMA_NUM_CTX
from src.memory.store import MemoryStore
from src.picarx_client.client import CameraPanError
from src.tools import ALL_TOOLS
from src.vision.local_vlm import (
    CAMERA_FAILED,
    FRONT_ONLY,
    VLM_FAILED,
    LocalVision,
    Look,
    is_look_question,
)
from src.vision.pc_memory import free_memory_gb
from tests.test_local_agent import make_llm, make_status_client, make_tools


class Camera:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    async def get_camera_snapshot(self):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(image_base64="QUJD")


def vlm(reply="青い箱が見えます。", error=None):
    llm = AsyncMock()
    if isinstance(reply, list):  # 1回ごとに違う答え
        error = [AIMessage(content=text) for text in reply]
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=str(reply)), side_effect=error)
    return llm


@pytest.mark.parametrize(
    "text",
    [
        "何が見える？",
        "前に何がある？",
        "周りの様子どう？",
        "カメラに何か映ってる？",
        "ドアは見えますか",
        "前に映ったものを教えて",
        "カメラに写っている物は何？",
        "今映ってるもの教えて",
        "周りを見て",
        "ちょっと見回して",
        "まわりはどうなってる？",
    ],
)
def test_questions_about_what_is_visible_are_detected(text):
    assert is_look_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "さっき何が見えた？",
        "電池どう？",
        "前に進んで",
        "昨日キッチンに何があった？",
        "家の中を見回ってきて",
    ],
)
def test_other_questions_are_not_look_questions(text):
    assert not is_look_question(text)


@pytest.mark.asyncio
async def test_one_snapshot_is_sent_to_the_local_model_with_the_question():
    llm = vlm()
    result = await LocalVision(client=Camera(), llm=llm).describe("何が見える？")

    assert result.ok and result.text == "青い箱が見えます。"
    content = llm.ainvoke.await_args.args[0][0].content
    assert "質問: 何が見える？" in content[0]["text"]
    assert content[1]["image_url"] == "data:image/jpeg;base64,QUJD"


@pytest.mark.asyncio
async def test_camera_failure_is_reported_without_calling_the_model():
    llm = vlm()
    camera = Camera(error=httpx.ConnectError("unreachable"))
    result = await LocalVision(client=camera, llm=llm).describe("何が見える？")
    assert (result.ok, result.text) == (False, CAMERA_FAILED)
    llm.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [vlm(error=httpx.ConnectError("ollama down")), vlm(reply="  ")])
async def test_model_failure_or_empty_answer_is_reported(llm):
    result = await LocalVision(client=Camera(), llm=llm).describe("何が見える？")
    assert (result.ok, result.text) == (False, VLM_FAILED)


class PanningCamera(Camera):
    """向きごとに違う色の画像を返す。`steps` に動かした順を残す"""

    def __init__(self, pan_error=None):
        super().__init__()
        self.pan_error = pan_error
        self.angle = 0
        self.steps = []

    async def pan_camera(self, angle, hold_ms=5000):
        if self.pan_error:
            raise self.pan_error
        self.angle = angle
        self.steps.append(angle)
        return 0.0

    async def get_camera_snapshot(self):
        self.steps.append("photo")
        return SimpleNamespace(image_base64=jpeg(self.angle), age_ms=0)


def jpeg(angle, size=(32, 24)):
    color = {-50: (250, 0, 0), 0: (0, 250, 0), 50: (0, 0, 250)}[angle]
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, "JPEG")
    return base64.b64encode(data.getvalue()).decode()


@pytest.mark.asyncio
async def test_looking_around_asks_about_each_direction_and_names_the_side_itself():
    camera = PanningCamera()
    llm = vlm(["赤い箱、椅子", "よく分からない", "青い箱、青い箱、棚、床、壁。暗いです。"])
    result = await LocalVision(client=camera, llm=llm).describe("周りの様子どう？")

    assert result.ok
    assert result.text == (
        "左には赤い箱、椅子が見えます。正面はよく分かりません。右には青い箱、棚、床が見えます。"
    )
    assert camera.steps == [-50, "photo", 0, "photo", 50, "photo", 0]
    contents = [call.args[0][0].content for call in llm.ainvoke.await_args_list]
    images = [content[1]["image_url"].split(",")[1] for content in contents]
    assert images == [jpeg(-50), jpeg(0), jpeg(50)]
    assert all("ロボット" not in content[0]["text"] for content in contents)


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [["棚", "  ", "箱"], [httpx.ConnectError("down")] * 3])
async def test_looking_around_fails_as_a_whole_when_the_model_does_not_answer(replies):
    llm = vlm()
    llm.ainvoke.side_effect = [
        reply if isinstance(reply, Exception) else AIMessage(content=reply) for reply in replies
    ]
    result = await LocalVision(client=PanningCamera(), llm=llm).describe("周りの様子どう？")
    assert (result.ok, result.text) == (False, VLM_FAILED)


@pytest.mark.asyncio
async def test_the_joined_picture_puts_left_front_and_right_in_order():
    """「こっちを見て」が、人のいる向きを探すのに使う"""
    joined = await LocalVision(client=PanningCamera(), llm=vlm()).image_around()
    wide = Image.open(io.BytesIO(base64.b64decode(joined))).convert("RGB")
    colors = [wide.getpixel((int(wide.width * x), wide.height // 2)) for x in (0.15, 0.5, 0.85)]
    assert [color.index(max(color)) for color in colors] == [0, 1, 2]  # 赤・緑・青


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [CameraPanError("走行中はカメラを振れません"), httpx.ConnectTimeout("timeout")]
)
async def test_front_is_described_when_the_camera_cannot_turn(error):
    camera, llm = PanningCamera(pan_error=error), vlm()
    result = await LocalVision(client=camera, llm=llm).describe("周りの様子どう？")
    assert result.ok and result.text == FRONT_ONLY + "青い箱が見えます。"
    assert camera.steps == ["photo"]
    assert "前方カメラ" in llm.ainvoke.await_args.args[0][0].content[0]["text"]


@pytest.mark.asyncio
async def test_front_questions_do_not_turn_the_camera():
    camera = PanningCamera()
    await LocalVision(client=camera, llm=vlm()).describe("前に何がある？")
    assert camera.steps == ["photo"]


def test_gemini_agent_can_look():
    assert "look" in {tool.name for tool in ALL_TOOLS}


@pytest.mark.asyncio
async def test_look_tool_returns_only_text_to_gemini():
    from src.tools import vision_tool

    with patch.object(vision_tool, "_vision") as vision:
        vision.describe = AsyncMock(return_value=Look("ドアが見えます。", True, 9.0))
        result = await vision_tool.look.ainvoke({"question": "何が見える？"})
    assert result == "カメラで見た結果: ドアが見えます。"


def local_agent(vision, *replies):
    return LocalAgent(
        llm=make_llm(*replies),
        status_client=make_status_client(),
        memory=MemoryStore(":memory:"),
        tools=make_tools(),
        vision=vision,
    )


@pytest.mark.asyncio
async def test_local_agent_answers_look_questions_without_the_text_llm():
    vision = AsyncMock()
    vision.describe = AsyncMock(return_value=Look("青い箱が見えます。", True))
    agent = local_agent(vision)
    result = await agent.ainvoke({"messages": [HumanMessage(content="周りの様子どう？")]})

    assert result["messages"][-1].content == "青い箱が見えます。"
    agent._llm.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_agent_can_choose_look_itself():
    vision = AsyncMock()
    vision.describe = AsyncMock(return_value=Look("椅子があります。", True))
    agent = local_agent(vision, {"action": "look"})
    result = await agent.ainvoke({"messages": [HumanMessage(content="ちょっと前を確認して")]})
    assert result["messages"][-1].content == "椅子があります。"


@pytest.mark.asyncio
async def test_local_agent_keeps_error_details_out_of_speech():
    vision = AsyncMock()
    vision.describe = AsyncMock(return_value=Look(CAMERA_FAILED, False, detail="timeout"))
    agent = local_agent(vision)
    message = (await agent.ainvoke({"messages": [HumanMessage(content="何が見える？")]}))[
        "messages"
    ][-1]
    assert "timeout" in message.content
    assert message.additional_kwargs["speech"] == CAMERA_FAILED


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
async def test_prefetched_look_is_used_by_the_next_describe():
    camera, llm = Camera(), vlm()
    vision = LocalVision(client=camera, llm=llm)
    assert vision.prefetch("何が見える？")
    result = await vision.describe("前方に見える物")
    assert (result.ok, result.text) == (True, "青い箱が見えます。")
    # 先に見た1回だけで、もう一度は見ない
    assert (camera.calls, llm.ainvoke.await_count) == (1, 1)
    # 使った結果は捨てる。次は見直す
    await vision.describe("何が見える？")
    assert camera.calls == 2


@pytest.mark.asyncio
async def test_old_prefetched_look_is_not_used():
    clock = Clock()
    camera = Camera()
    vision = LocalVision(client=camera, llm=vlm(), clock=clock)
    vision.prefetch("何が見える？")
    await asyncio.sleep(0.01)
    clock.now += 30
    await vision.describe("何が見える？")
    assert camera.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["前に進んでから何が見えるか教えて", "右に曲がって何が見える？"])
async def test_requests_to_move_first_are_not_prefetched(text):
    camera = Camera()
    vision = LocalVision(client=camera, llm=vlm())
    assert not vision.prefetch(text)
    await vision.describe(text)
    assert camera.calls == 1


@pytest.mark.asyncio
async def test_warm_up_loads_the_vlm_and_keeps_it():
    http = AsyncMock()
    http.post = AsyncMock(return_value=httpx.Response(200, request=httpx.Request("POST", "x")))
    assert await LocalVision(http=http, free_memory=lambda: 12.0).warm_up()
    body = http.post.await_args.kwargs["json"]
    assert (body["model"], body["keep_alive"]) == ("qwen3.5:4b", "30m")
    # 見る時と同じ文脈の長さで読み込まないと、見る時に読み込み直しになる
    assert body["options"]["num_ctx"] == OLLAMA_NUM_CTX


@pytest.mark.asyncio
@pytest.mark.parametrize("free, loads", [(3.0, False), (7.0, True), (None, True)])
async def test_warm_up_leaves_the_memory_alone_when_it_is_short(free, loads):
    """空きが少ない時は読まない（見る時に読む）。空きが分からない時は、今までどおり読む"""
    http = AsyncMock()
    http.post = AsyncMock(return_value=httpx.Response(200, request=httpx.Request("POST", "x")))
    assert await LocalVision(http=http, free_memory=lambda: free).warm_up() is loads
    assert http.post.await_count == int(loads)


def test_free_memory_is_read_from_this_computer():
    free = free_memory_gb()
    assert free is None or 0 < free < 4096


@pytest.mark.asyncio
async def test_warm_up_failure_does_not_raise():
    http = AsyncMock()
    http.post = AsyncMock(side_effect=httpx.ConnectError("ollama down"))
    assert not await LocalVision(http=http, free_memory=lambda: 12.0).warm_up()
