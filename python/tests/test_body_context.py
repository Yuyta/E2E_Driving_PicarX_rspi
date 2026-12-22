import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents import chosen_examples, profile
from src.agents.body_context import (
    UNAVAILABLE_CONTEXT,
    BodyReader,
    about_body,
    fetch_body_context,
    format_body_context,
)
from src.agents.graph import ROUTER_PROMPT, create_agent_graph, router_prompt
from src.config import ModelPreset
from src.memory.store import MemoryStore
from src.models import EventsResponse, RobotStatus, SafetyEvent
from tests.test_m1_body import status_payload


def make_status(**kwargs) -> RobotStatus:
    return RobotStatus.model_validate(status_payload(**kwargs))


def stop_event(event_id: int, reason: str) -> SafetyEvent:
    return SafetyEvent(id=event_id, at_unix_ms=0, kind="reflex_stop", reason=reason)


def test_context_contains_measured_values():
    text = format_body_context(make_status())
    assert "7.60V" in text
    assert "50%" in text
    assert "40.0cm" in text
    assert "停止中" in text


def test_unknown_values_are_stated_instead_of_guessed():
    payload = status_payload(forward="distance_unknown", cm=None)
    payload["sensors"]["battery"] = {"voltage": None, "percent": None, "age_ms": None}
    payload["sensors"]["floor"] = {"values": None, "age_ms": None, "cliff": None}
    text = format_body_context(RobotStatus.model_validate(payload))

    assert "- 電池: 不明" in text
    assert "- 前方の距離: 不明" in text
    assert "- 床: 不明" in text
    assert "不可（距離が不明）" in text


def test_far_reading_warns_that_something_may_still_be_there():
    payload = status_payload(cm=343.0)
    payload["sensors"]["distance"]["far"] = True
    text = format_body_context(RobotStatus.model_validate(payload))
    assert "343" not in text
    assert "反射なし" in text


def test_cliff_is_reported():
    text = format_body_context(make_status(forward="cliff", cliff=[True, False, False]))
    assert "段差を検知している" in text
    assert "不可（段差を検知）" in text


def test_only_recent_hazard_stops_are_reported():
    events = [
        stop_event(1, "obstacle"),
        stop_event(2, "ttl_expired"),
        stop_event(3, "cliff"),
        SafetyEvent(id=4, at_unix_ms=0, kind="cliff_calibrated"),
    ]
    text = format_body_context(make_status(), events)
    assert "最近の安全停止: 障害物が近い、段差を検知" in text
    assert "指令の期限切れ" not in text


@pytest.mark.asyncio
async def test_unreachable_robot_does_not_stop_the_conversation():
    client = MagicMock()
    client.get_status = AsyncMock(side_effect=httpx.ConnectTimeout("timed out"))
    assert await fetch_body_context(client) == UNAVAILABLE_CONTEXT


class SwitchedRobot:
    """電源を入れたり切ったりできる Pi の代わり。`delay` 秒で返事をする"""

    def __init__(self, on: bool, delay: float = 0.0):
        self.on, self.delay = on, delay

    async def get_status(self):
        await asyncio.sleep(self.delay if self.on else 0.6)
        if not self.on:
            raise httpx.ConnectTimeout("timed out")
        return make_status()

    async def get_events(self):
        return EventsResponse(events=[], latest_event_id=0)


async def timed(reader, text):
    started = time.perf_counter()
    context = await reader.context(text)
    return context, time.perf_counter() - started


@pytest.mark.asyncio
async def test_small_talk_waits_less_while_the_robot_is_away():
    """電源が切れている間、雑談では短くしか待たない。車体に関わる発言では、今までどおり待つ"""
    robot = SwitchedRobot(on=False)
    reader = BodyReader(robot)
    _, first = await timed(reader, "カレーの作り方は？")
    context, second = await timed(reader, "カレーの作り方は？")
    _, about = await timed(reader, "電池はどう？")
    _, after_tool = await timed(reader, "")
    assert first >= 0.5 and second < 0.5
    assert context == UNAVAILABLE_CONTEXT
    assert about >= 0.5 and after_tool >= 0.5


@pytest.mark.asyncio
async def test_a_robot_that_comes_back_is_seen_at_once():
    robot = SwitchedRobot(on=False)
    reader = BodyReader(robot)
    await reader.context("こんにちは")
    robot.on = True
    assert "7.60V" in await reader.context("こんにちは")
    # 一度つながれば、返事が遅い時も今までどおり待つ
    robot.delay = 0.5
    assert "7.60V" in await reader.context("こんにちは")


@pytest.mark.asyncio
async def test_a_slow_robot_is_still_read_when_its_state_matters():
    robot = SwitchedRobot(on=False)
    reader = BodyReader(robot)
    await reader.context("こんにちは")
    robot.on, robot.delay = True, 0.5
    assert "7.60V" in await reader.context("前に進んで")


@pytest.mark.parametrize(
    "text", ["電池どう？", "前に進んで", "止まって", "壁まで何センチ？", "元気？", "こっち来て"]
)
def test_words_about_the_body_are_noticed(text):
    assert about_body(text)


@pytest.mark.asyncio
async def test_event_failure_still_reports_status():
    client = MagicMock()
    client.get_status = AsyncMock(return_value=make_status())
    client.get_events = AsyncMock(side_effect=httpx.ConnectTimeout("timed out"))
    text = await fetch_body_context(client)
    assert "7.60V" in text
    assert "最近の安全停止: なし" in text


@pytest.mark.asyncio
async def test_every_router_turn_sends_the_current_state_to_the_llm(monkeypatch):
    # 近い例文を選ぶ判定器の準備は、ほかのテストの後だと済んでいる。どちらでも同じ指示にする
    monkeypatch.setenv(chosen_examples.ENV, "0")
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="電池は7.60Vです"))
    client = MagicMock()
    client.get_status = AsyncMock(return_value=make_status())
    client.get_events = AsyncMock(
        return_value=EventsResponse(events=[stop_event(1, "obstacle")], latest_event_id=1)
    )

    with patch("src.llm_factory.LLMFactory.create", return_value=llm):
        app = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH, status_client=client, memory=MemoryStore(":memory:")
        )
    await app.ainvoke(
        {
            "messages": [HumanMessage(content="電池どう？")],
        }
    )

    sent = llm.ainvoke.await_args.args[0]
    context = sent[-2].content
    assert "7.60V" in context
    assert "最近の安全停止: 障害物が近い" in context
    assert "推測しないこと" in context
    # 発言と固定の指示には混ぜない
    assert sent[-1].content == "電池どう？"
    assert sent[0].content == router_prompt()


@pytest.mark.asyncio
async def test_answers_made_on_the_pc_do_not_wait_for_the_robot():
    """車体の状態は並べて取りに行くが、LLM を呼ばない返事はそれを待たない"""
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock()
    client = MagicMock()

    async def slow():
        await asyncio.sleep(30)

    client.get_status = slow
    with patch("src.llm_factory.LLMFactory.create", return_value=llm):
        app = create_agent_graph(
            preset=ModelPreset.GEMINI_FLASH, status_client=client, memory=MemoryStore(":memory:")
        )
    question = {"messages": [HumanMessage(content="今日は何日？")]}
    result = await asyncio.wait_for(app.ainvoke(question), 10)
    assert "日" in result["messages"][-1].content
    llm.ainvoke.assert_not_awaited()


def test_gemini_is_told_where_things_are_on_the_screen():
    """説明がないと「緊急停止のボタンはありません」と答えた（2026-12-16）"""
    prompt = router_prompt()
    assert prompt.startswith(ROUTER_PROMPT)
    assert "緊急停止のボタン" in prompt and "右上" in prompt
    # NeuraCPU だけに当てはまる節は渡さない
    assert "NeuraCPU" not in prompt and "Web で調べます" not in prompt


def test_gemini_still_works_without_the_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(profile, "PROFILE_FILE", tmp_path / "none.md")
    assert router_prompt() == ROUTER_PROMPT
