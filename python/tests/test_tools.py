import json

import httpx
import pytest
import respx

from src.config import settings
from src.models import DRIVE_SPEED
from src.tools.drive_tool import drive_backward, drive_forward, steer_wheels, stop_moving
from src.tools.sensor_tool import read_distance


@pytest.mark.asyncio
@respx.mock
async def test_tools_execution():
    respx.post(f"{settings.robot_base_url}/api/drive/move").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    respx.post(f"{settings.robot_base_url}/api/drive/stop").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    respx.get(f"{settings.robot_base_url}/api/sensor/ultrasonic").mock(
        return_value=httpx.Response(200, json={"distance_cm": 25.0})
    )

    # 1. Drive tool
    res_drive = await drive_forward.ainvoke({"amount": "少し"})
    assert "前進成功" in res_drive

    # 2. Stop tool
    res_stop = await stop_moving.ainvoke({})
    assert "停止完了" in res_stop

    # 3. Sensor tool
    res_sensor = await read_distance.ainvoke({})
    assert "25.0cm" in res_sensor


@pytest.mark.asyncio
@respx.mock
async def test_unreachable_pi_is_reported_with_a_reason():
    # PC の Wi-Fi が切れた時の ConnectTimeout は本文が空なので、種類の名前で理由を伝える
    respx.post(f"{settings.robot_base_url}/api/drive/move").mock(
        side_effect=httpx.ConnectTimeout("")
    )
    respx.get(f"{settings.robot_base_url}/api/sensor/ultrasonic").mock(
        side_effect=httpx.ConnectTimeout("")
    )

    assert await drive_forward.ainvoke({"amount": "少し"}) == "前進エラー: ConnectTimeout"
    assert await read_distance.ainvoke({}) == "距離測定エラー: ConnectTimeout"


def test_the_ai_can_choose_only_the_direction_and_the_amount():
    """速さ、時間、角度の数字は、AI へ渡す引数にない（ROADMAP の設計原則3）"""
    drive = {"amount": ["少し", "普通"], "turn": ["そのまま", "左", "右"]}
    for tool, choices in (
        (drive_forward, drive),
        (drive_backward, drive),
        (steer_wheels, {"side": ["左", "右", "まっすぐ"]}),
    ):
        fields = tool.args_schema.model_json_schema()["properties"]
        assert {name: field["enum"] for name, field in fields.items()} == choices
    assert "properties" not in stop_moving.args_schema.model_json_schema() or not stop_moving.args


@pytest.mark.asyncio
@respx.mock
async def test_the_speed_and_the_time_are_decided_by_the_code():
    route = respx.post(f"{settings.robot_base_url}/api/drive/move").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    # 前の引数を渡しても、使われない
    for args, ttl_ms in (
        ({}, 1000),
        ({"amount": "少し"}, 500),
        ({"speed": 100, "duration_ms": 5000}, 1000),
    ):
        assert "成功" in await drive_forward.ainvoke(args)
        sent = json.loads(route.calls.last.request.read())
        assert (sent["speed"], sent["ttl_ms"]) == (DRIVE_SPEED, ttl_ms)
    assert route.call_count == 3
    with pytest.raises(ValueError):
        await drive_forward.ainvoke({"amount": "たくさん"})
    assert route.call_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, said", [(200, "舵は戻した"), (409, "前進エラー")])
@respx.mock
async def test_the_wheels_go_back_after_driving_in_a_curve(monkeypatch, answer, said):
    """走り終わった時も、Pi が走行を断った時も、舵を切ったままにしない"""
    waited = []

    async def no_wait(seconds):
        waited.append(seconds)

    monkeypatch.setattr("src.tools.drive_tool.asyncio.sleep", no_wait)
    order = []

    def reply(name, status):
        def respond(request):
            order.append((name, json.loads(request.read()).get("angle")))
            return httpx.Response(status, json={"status": "ok"})

        return respond

    base = settings.robot_base_url
    respx.post(f"{base}/api/drive/steer").mock(side_effect=reply("steer", 200))
    respx.post(f"{base}/api/drive/move").mock(side_effect=reply("move", answer))
    result = await drive_forward.ainvoke({"amount": "少し", "turn": "右"})
    assert said in result
    assert order == [("steer", 30), ("move", None), ("steer", 0)]
    assert waited == ([0.5] if answer == 200 else [])
