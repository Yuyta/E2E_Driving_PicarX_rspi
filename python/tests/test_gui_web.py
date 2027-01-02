import http.client
import json
import sys
import threading
import time

import pytest

from src.gui.web import server
from src.gui.web.jobs import JobManager, produced_path
from src.i18n import HAS_JAPANESE
from src.llm_eval import FIXED_STATUS
from src.models import RobotStatus
from src.workflows import WORKFLOWS, WORKFLOWS_BY_ID, Workflow


class FakeJobs:
    def __init__(self):
        self.started = []

    def start(self, workflow, args):
        self.started.append((workflow.key, args))

        class Job:
            def public(self_inner):
                return {"id": "job1", "workflow": workflow.key, "args": args}

        return Job()

    def list(self):
        return []

    def running_car_jobs(self):
        return []

    def get(self, job_id):
        return None


class FakeRobot:
    def __init__(self):
        self.calls = []

    def get_status_sync(self):
        raise ConnectionError("offline")

    def emergency_stop_sync(self):
        self.calls.append("estop")
        return True


@pytest.fixture
def running(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "v001").mkdir()
    (tmp_path / "models" / "v001" / "metadata.json").write_text("{}", encoding="utf-8")
    frame = tmp_path / "data" / "raw" / "s1" / "images" / "frame_000003.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"\xff\xd8jpeg")
    robot = FakeRobot()
    app = server.App(base=tmp_path, token="secret", jobs=FakeJobs(), robot=lambda: robot)
    httpd = server.make_server(app, 0)
    port = httpd.server_address[1]
    # 既定の間隔（0.5秒）では、試験ごとに片付けで0.5秒待つ
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield app, port, robot
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, body=None, token="secret", host=None, content_type=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if token:
        headers["X-PicarX-Token"] = token
    payload = None
    if body is not None:
        payload = json.dumps(body).encode()
        headers["Content-Type"] = content_type or "application/json"
    conn.request(method, path, body=payload, headers=headers)
    res = conn.getresponse()
    data = res.read()
    conn.close()
    return res.status, data


def test_index_has_token_and_api_requires_it(running):
    _, port, _ = running
    status, body = request(port, "GET", "/", token=None)
    assert status == 200 and b'content="secret"' in body
    assert request(port, "GET", "/api/catalog", token=None)[0] == 401
    assert request(port, "GET", "/api/catalog", token="wrong")[0] == 401
    assert request(port, "GET", "/api/catalog")[0] == 200


def test_rejects_other_hosts(running):
    _, port, _ = running
    assert request(port, "GET", "/api/catalog", host=f"evil.example:{port}")[0] == 403
    assert request(port, "GET", "/", host="evil.example")[0] == 403


def test_post_must_be_json(running):
    _, port, _ = running
    status, _ = request(
        port, "POST", "/api/jobs", {"workflow": "registry_compare"}, content_type="text/plain"
    )
    assert status == 415


def test_car_moving_tools_need_confirmation(running):
    app, port, _ = running
    status, _ = request(port, "POST", "/api/jobs", {"workflow": "auto_collector"})
    assert status == 409 and app.jobs.started == []
    status, _ = request(port, "POST", "/api/jobs", {"workflow": "deploy_push"})
    assert status == 409 and app.jobs.started == []
    status, _ = request(
        port,
        "POST",
        "/api/jobs",
        {"workflow": "auto_collector", "confirm_moves_car": True, "args": "--seconds 5"},
    )
    assert status == 201
    assert app.jobs.started == [("auto_collector", ["--seconds", "5"])]


def test_unknown_workflow_is_rejected(running):
    _, port, _ = running
    assert request(port, "POST", "/api/jobs", {"workflow": "rm -rf"})[0] == 400


def test_static_files_cannot_escape(running):
    _, port, _ = running
    assert request(port, "GET", "/../server.py", token=None)[0] == 404
    assert request(port, "GET", "/%2e%2e/server.py", token=None)[0] == 404


def test_frames_are_served_only_from_sessions(running):
    _, port, _ = running
    status, body = request(port, "GET", "/api/sessions/s1/frames/3.jpg")
    assert status == 200 and body.startswith(b"\xff\xd8")
    assert request(port, "GET", "/api/sessions/s1/frames/4.jpg")[0] == 404
    assert request(port, "GET", "/api/sessions/..%2F..%2Fmodels/frames/3.jpg")[0] == 404


def test_stage_can_be_changed(running):
    app, port, _ = running
    status, body = request(
        port, "POST", "/api/models/v001/stage", {"stage": "approved", "note": "ok"}
    )
    assert status == 200 and json.loads(body)["stage"] == "approved"
    assert request(port, "POST", "/api/models/v001/stage", {"stage": "bogus"})[0] == 400
    assert request(port, "POST", "/api/models/..%2Fx/stage", {"stage": "approved"})[0] == 400


def test_robot_offline_and_emergency_stop(running):
    _, port, robot = running
    status, body = request(port, "GET", "/api/robot/status")
    assert status == 200 and json.loads(body)["online"] is False
    status, body = request(port, "POST", "/api/robot/emergency_stop", {})
    assert status == 200 and json.loads(body)["ok"] is True
    assert robot.calls == ["estop"]


def test_robot_status_says_when_the_trim_differs_from_the_record(running, monkeypatch):
    app, port, robot = running
    status = RobotStatus.model_validate(
        {**FIXED_STATUS, "calibration": {"dir_servo_offset": 6, "motor_balance": 20}}
    )
    monkeypatch.setattr(robot, "get_status_sync", lambda: status, raising=False)
    monkeypatch.setattr(
        "src.gui.web.server.calibration_note", lambda trim: f"車は {trim.motor_balance}"
    )
    monkeypatch.setattr("src.gui.web.server.parts_note", lambda status: "部品が違う")
    body = json.loads(request(port, "GET", "/api/robot/status")[1])
    assert body["online"] is True and body["calibration_note"] == "車は 20\n部品が違う"


def test_workflow_ids_are_unique_and_known():
    assert len(WORKFLOWS_BY_ID) == len(WORKFLOWS)
    for workflow in WORKFLOWS:
        if "move" in workflow.description or workflow.module in (
            "src.e2e.pi_autopilot",
            "src.e2e.auto_collector",
            "src.e2e.speed_check",
        ):
            assert workflow.moves_car


def test_produced_path():
    train = WORKFLOWS_BY_ID["train"]
    assert (
        produced_path(train, ["--data_dir", "data/raw", "--output_dir", "models/v009"])
        == "models/v009"
    )
    assert produced_path(train, ["--output_dir=models/v010"]) == "models/v010"
    assert produced_path(WORKFLOWS_BY_ID["m1_check"], ["status"]) is None


# ---------------------------------------------------------------- JobManager (real processes)


def wait_until(predicate, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_job_runs_and_is_saved(tmp_path):
    (tmp_path / "hello_mod.py").write_text("print('こんにちは')\nprint('done')\n", encoding="utf-8")
    jobs = JobManager(tmp_path, tmp_path / "jobs", python=sys.executable)
    job = jobs.start(Workflow("hello", "", "hello_mod", "g", id="hello"), [])
    assert wait_until(lambda: jobs.get(job.id).status != "running")
    assert jobs.get(job.id).status == "succeeded"
    assert jobs.lines(job.id)["lines"] == ["こんにちは", "done"]
    saved_path = tmp_path / "jobs" / f"{job.id}.json"
    # 終わった状態は、状態を変えた少し後にファイルへ書かれる
    assert wait_until(
        lambda: json.loads(saved_path.read_text(encoding="utf-8"))["exit_code"] is not None
    )
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["exit_code"] == 0 and saved["command"] == "uv run python -m hello_mod"
    # 開き直しても履歴とログが読める
    again = JobManager(tmp_path, tmp_path / "jobs", python=sys.executable)
    assert again.lines(job.id)["lines"] == ["こんにちは", "done"]


def test_stopping_a_car_job_stops_the_car_first(tmp_path):
    (tmp_path / "sleeper.py").write_text(
        "import time\nprint('start', flush=True)\ntime.sleep(60)\n", encoding="utf-8"
    )
    order = []
    jobs = JobManager(
        tmp_path, tmp_path / "jobs", stop_car=lambda: order.append("car") or "car stopped"
    )
    job = jobs.start(Workflow("drive", "", "sleeper", "g", moves_car=True, id="drive"), [])
    assert wait_until(lambda: jobs.lines(job.id)["lines"] == ["start"])
    stopped = jobs.stop(job.id)
    order.append("process")
    assert order == ["car", "process"]
    assert stopped.status == "stopped" and stopped.stop_note == "car stopped"
    assert wait_until(lambda: jobs.get(job.id).exit_code is not None)
    assert jobs.get(job.id).status == "stopped"


def test_every_tool_has_a_manual_section(running):
    """ツールの「使い方」のリンク先が、マニュアルに必ずある"""
    _, port, _ = running
    status, body = request(port, "GET", "/manual.html", token=None)
    assert status == 200
    html = body.decode("utf-8")
    windows = {"app": "gui-app", "collector": "gui-collector", "data_viewer": "gui-viewer"}
    windows["place_carry"] = "gui-places"
    missing = [
        w.key for w in WORKFLOWS if f'id="{windows.get(w.key, "tool-" + w.key)}"' not in html
    ]
    assert missing == []


def test_phases_and_workflows_share_the_phase_ids(running):
    _, port, _ = running
    status, body = request(port, "GET", "/api/phases")
    assert status == 200
    phases = {p["id"]: p for p in json.loads(body)}
    assert phases["train"]["number"] == 3 and phases["train"]["page"] == "models"
    status, body = request(port, "GET", "/api/workflows")
    assert all(w["phase"] in phases for w in json.loads(body))


# ---------------------------------------------------------------- folder and file arguments


def test_browse_lists_only_inside_the_project(tmp_path):
    (tmp_path / "data" / "raw" / "s1").mkdir(parents=True)
    (tmp_path / "data" / "cv.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / ".hidden").mkdir()
    (tmp_path / "data" / "__pycache__").mkdir()
    app = server.App(base=tmp_path, token="t", jobs=object(), robot=lambda: None)
    listing = app.browse("data")
    assert listing["path"] == "data" and listing["dirs"] == ["raw"]
    assert [f["name"] for f in listing["files"]] == ["cv.json"]
    # まだない出力先は、あるところまで上がって開く
    assert app.browse("data/cv/new_cv.json")["path"] == "data"
    assert app.browse("")["path"] == ""
    with pytest.raises(PermissionError):
        app.browse("..")
    with pytest.raises(PermissionError):
        app.browse("data/../../outside")


def test_browse_and_path_args_over_http(running):
    _, port, _ = running
    status, body = request(port, "GET", "/api/path_args")
    assert status == 200 and json.loads(body)["--data_dir"]["kind"] == "dir"
    status, _ = request(port, "GET", "/api/browse?path=..")
    assert status == 409
    status, _ = request(port, "GET", "/api/browse?path=.", token=None)
    assert status == 401


def test_path_arguments_split_and_join_back():
    from src.workflows import PATH_ARGS, join_path_args, split_path_args

    tokens = ["push", "--model_dir", "models/v006", "--output=dist/models", "--verify"]
    rest, fields = split_path_args(tokens)
    assert rest == ["push", "--verify"]
    assert fields == [("--model_dir", "models/v006"), ("--output", "dist/models")]
    assert join_path_args(rest, fields) == [
        "push",
        "--verify",
        "--model_dir",
        "models/v006",
        "--output",
        "dist/models",
    ]
    # 既定の引数にあるフォルダやファイルの引数は、すべて欄になる
    for workflow in WORKFLOWS:
        _, found = split_path_args(workflow.arguments.split())
        flags = [
            t
            for t in workflow.arguments.split()
            if t.startswith("--") and "/" in workflow.arguments
        ]
        assert all(f in PATH_ARGS for f, _ in found)
        assert not any(t in PATH_ARGS for t in flags) or found


def test_components_page_lists_parts_and_versions(running):
    """構成の画面: 部品の一覧と、部品ごとの版。トークンなしでは読めない"""
    _, port, _ = running
    assert request(port, "GET", "/api/components", token=None)[0] == 401
    status, body = request(port, "GET", "/api/components")
    assert status == 200
    data = json.loads(body)
    ids = {c["id"] for c in data["components"]}
    assert {"reflex", "autopilot", "agent", "mlops"} <= ids
    assert set(data["versions"]) == {"pi_server", "model", "pc_code", "body"}
    # 走行の記録がまだない時は Pi の版は分からない
    assert data["versions"]["pi_server"]["value"] is None
    status, body = request(port, "GET", "/", token=None)
    assert b'data-route="components"' in body


def test_components_versions_come_from_the_records():
    from src.gui import components

    summary = {
        "last_pi_run": {
            "model_version": "v005",
            "server_build": "picar-x-rust 0.1.0 (6c139ea)",
            "started_at": "2026-11-16T21:58:58+0900",
        },
        "deployed": {"version": "v006", "at": "2026-11-24T21:20:07+0900"},
        "body_current": "b3",
    }
    v = components.versions(summary, {"commit": "0123456789abcdef", "dirty": True})
    assert v["pi_server"]["value"] == "picar-x-rust 0.1.0 (6c139ea)"
    assert v["model"] == {
        "value": "v006",
        "at": "2026-11-24T21:20:07+0900",
        "note": "デプロイの記録から",
    }
    assert v["pc_code"]["value"] == "0123456" and v["pc_code"]["dirty"]
    assert v["body"]["value"] == "b3"
    # デプロイの記録がなければ、最後の走行のモデル
    summary["deployed"] = {"version": None}
    assert components.versions(summary, {})["model"]["value"] == "v005"
    assert components.versions({}, {})["model"]["note"] == "記録なし"


def test_only_the_pi_holds_the_safety_core():
    """安全の要は Pi の部品だけ。PC の部品は安全から切り離す"""
    from src.gui.components import COMPONENTS, Component

    assert all(c.place == "pi" for c in COMPONENTS if c.safety == "core")
    assert all(c.safety == "isolated" for c in COMPONENTS if c.place == "pc")
    assert len({c.id for c in COMPONENTS}) == len(COMPONENTS)
    with pytest.raises(ValueError):
        Component("x", "x", "cloud", "", "core", "", "", "", "pi_server")


# ----------------------------------------------------------------------------- settings


def test_settings_api_saves_values_and_never_returns_secrets(running):
    app, port, _ = running
    status, body = request(
        port,
        "POST",
        "/api/settings",
        {"values": {"PICARX_SSH_HOST": "pi@picar.lan", "ROBOT_API_TOKEN": "tok-secret"}},
    )
    assert status == 200, body
    assert b"tok-secret" not in body
    status, body = request(port, "GET", "/api/settings")
    assert status == 200 and b"tok-secret" not in body
    items = {i["key"]: i for i in json.loads(body)["items"]}
    assert items["PICARX_SSH_HOST"]["value"] == "pi@picar.lan"
    # 保管庫が使えない（テストでは切っている）ので、.env に入り、平文の印が付く
    assert items["ROBOT_API_TOKEN"]["set"] and items["ROBOT_API_TOKEN"]["source"] == "dotenv"


def test_settings_api_refuses_bad_values_and_needs_the_token(running):
    _, port, _ = running
    bad = {"values": {"PICARX_SSH_HOST": "-oProxyCommand=calc"}}
    assert request(port, "POST", "/api/settings", bad)[0] == 400
    assert request(port, "GET", "/api/settings", token=None)[0] == 401
    ok = {"values": {"PICARX_SSH_HOST": "rpi"}}
    assert request(port, "POST", "/api/settings", ok, host=f"evil.example:{port}")[0] == 403


def write_run(base, run_id="20261201_000000", steer=20):
    run = base / "data" / "runs" / run_id
    run.mkdir(parents=True)
    rows = [
        {"t": i * 0.1, "phase": "driving", "speed": 50, "steer_deg": steer, "distance_cm": 90.0}
        for i in range(20)
    ]
    (run / "cycles.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({"settings": {"ttl_ms": 400}}), encoding="utf-8")
    return run


def test_run_map_is_drawn_from_the_records(running):
    app, port, _ = running
    write_run(app.base)
    status, body = request(port, "GET", "/api/runs/20261201_000000/map?drift=14")
    assert status == 200
    data = json.loads(body)
    assert [p["mode"] for p in data["panels"]] == ["shape", "quality"]
    assert all(p["image"].startswith("data:image/png;base64,") for p in data["panels"])
    assert "走行可能" in [i["text"] for i in data["panels"][0]["legend"]]
    assert data["seen_m2"] > 0 and data["note"] is None
    assert [level["text"] for level in data["levels"]] == ["高", "低", "矛盾"]
    assert data["panels"][0]["legend"][0]["image"].startswith("data:image/png;base64,")
    assert data["summary"]["path_m"] > 0 and data["summary"]["right_turn_s"] > 0
    assert data["drift_dps"] == 14 and data["corrections"] is True
    assert data["calibration"]["wheelbase_cm"] > 0
    # 同じ条件は覚えておいた結果を返し、記録が変わったら描き直す
    assert app.run_map("20261201_000000", 14.0) is app.run_map("20261201_000000", 14.0)


@pytest.mark.parametrize(
    "path, status",
    [
        ("/api/runs/nothing/map", 404),
        ("/api/runs/..%2Fsecret/map", 400),
        ("/api/runs/20261201_000000/map?drift=1000", 400),
        ("/api/runs/20261201_000000/map?drift=nan", 400),
        ("/api/maps/..%2Fx", 400),
        ("/api/maps/none", 404),
    ],
)
def test_map_requests_are_checked(running, path, status):
    app, port, _ = running
    write_run(app.base)
    assert request(port, "GET", path)[0] == status


def test_map_needs_the_token(running):
    app, port, _ = running
    write_run(app.base)
    assert request(port, "GET", "/api/runs/20261201_000000/map", token=None)[0] == 401
    assert request(port, "GET", "/api/maps", token=None)[0] == 401


def test_saved_maps_are_listed_and_opened(running):
    from src.e2e.mapping.occupancy_grid import OccupancyGridMap

    app, port, _ = running
    status, body = request(port, "GET", "/api/maps")
    assert status == 200 and json.loads(body) == []
    grid = OccupancyGridMap(grid_width=50, grid_height=50)
    grid.update_odometry(50, 0, 400)
    grid.save(app.base / "data" / "maps" / "home.npz")
    (app.base / "data" / "maps" / "notes.txt").write_text("x", encoding="utf-8")
    status, body = request(port, "GET", "/api/maps")
    assert [m["name"] for m in json.loads(body)] == ["home"]
    status, body = request(port, "GET", "/api/maps/home")
    data = json.loads(body)
    assert status == 200 and data["size_m"] == 2.5 and data["path_points"] >= 1
    # 測った回数のない地図は、環境マップだけを出し、信頼度が出せないことを伝える
    assert [p["mode"] for p in data["panels"]] == ["shape"]
    assert data["panels"][0]["image"].startswith("data:image/png;base64,")
    assert data["levels"] == [] and "信頼度は表示できません" in data["note"]


# ---------------------------------------------------------------- 統合チャット


class FakeChat:
    def __init__(self, error=None, stage=None, release=None):
        self.asked, self.error = [], error
        self.stage, self.release = stage, release  # 答えの途中で止まって、経過を見せる

    def ask(self, text, history, model, progress=lambda stage: None, screen="ja"):
        self.screen = screen
        self.asked.append((text, history, model))
        if self.stage:
            progress(self.stage)
            assert self.release.wait(10)
        if self.error:
            raise self.error
        return {"kind": "answer", "answer": "v001 です", "sources": [], "model": model}


def test_chat_passes_the_question_and_records_only_the_time(running):
    from src.metrics.turn_timing import timings_path

    app, port, _ = running
    app._chat = FakeChat()
    body = {"text": " 最新は？ ", "model": "gemini", "chat": "chat-aaaa"}
    status, data = request(port, "POST", "/api/chat", body)
    assert status == 200 and json.loads(data)["answer"] == "v001 です"
    assert app._chat.asked == [("最新は？", [], "gemini")]
    saved = timings_path().read_text(encoding="utf-8")
    assert json.loads(saved)["surface"] == "operator"
    assert "最新" not in saved


def test_chat_continues_from_the_saved_history(running):
    app, port, _ = running
    app._chat = FakeChat()
    for text, chat in (
        ("最新は？", "chat-aaaa"),
        ("別の話", "chat-bbbb"),
        ("それは？", "chat-aaaa"),
    ):
        body = {"text": text, "model": "gemini", "chat": chat}
        assert request(port, "POST", "/api/chat", body)[0] == 200
    assert [m["text"] for m in app._chat.asked[-1][1]] == ["最新は？", "v001 です"]

    listed = json.loads(request(port, "GET", "/api/chats")[1])
    assert [(c["id"], c["title"]) for c in listed] == [
        ("chat-aaaa", "最新は？"),
        ("chat-bbbb", "別の話"),
    ]
    turns = json.loads(request(port, "GET", "/api/chats/chat-aaaa")[1])["turns"]
    assert [t["question"] for t in turns] == ["最新は？", "それは？"]
    assert request(port, "POST", "/api/chats/chat-aaaa/delete", {})[0] == 200
    assert request(port, "GET", "/api/chats/chat-aaaa")[0] == 404
    assert request(port, "GET", "/api/chats", token=None)[0] == 401


def test_chat_stops_the_car_without_loading_the_model(running):
    app, port, robot = running
    status, data = request(port, "POST", "/api/chat", {"text": "車を止めて", "model": "gemini"})
    assert status == 200 and json.loads(data)["stop"]["ok"]
    assert robot.calls == ["estop"] and app._chat is None
    assert json.loads(data)["saved"] is False  # 履歴に残せなくても止める


def test_chat_says_why_it_could_not_answer(running):
    app, port, _ = running
    app._chat = FakeChat(RuntimeError("Ollama が動いていません"))
    status, data = request(
        port, "POST", "/api/chat", {"text": "最新は？", "model": "local", "chat": "chat-aaaa"}
    )
    reply = json.loads(data)
    assert status == 200 and (reply["kind"], reply["local_only"]) == ("error", True)
    assert "Ollama" in reply["answer"]


@pytest.mark.parametrize(
    "body",
    [
        {"text": "", "model": "gemini"},
        {"text": "あ" * 501, "model": "gemini"},
        {"text": "最新は？", "model": "other"},
        {"text": "最新は？", "model": "gemini", "chat": "../x"},
        {"text": "最新は？", "model": "gemini", "chat": "chat-aaaa", "turn": "../x"},
        {"text": "最新は？", "model": "gemini", "chat": "chat-aaaa", "turn": 7},
        {"text": "最新は？", "model": "gemini"},
    ],
)
def test_chat_rejects_bad_input(running, body):
    app, port, _ = running
    app._chat = FakeChat()
    assert request(port, "POST", "/api/chat", body)[0] == 400
    assert request(port, "POST", "/api/chat", {"text": "x"}, token=None)[0] == 401
    assert not app._chat.asked


def test_chat_shows_what_it_is_doing_while_the_answer_is_written(running):
    app, port, _ = running
    release = threading.Event()
    app._chat = FakeChat(stage="NeuraCPU で答えを作っています", release=release)
    body = {"text": "最新は？", "model": "local", "chat": "chat-aaaa", "turn": "turn-1"}
    asked = threading.Thread(target=request, args=(port, "POST", "/api/chat", body))
    asked.start()
    try:
        for _ in range(100):
            status, data = request(port, "GET", "/api/chat/progress/turn-1")
            if json.loads(data)["stage"]:
                break
            time.sleep(0.05)
        progress = json.loads(data)
        assert status == 200 and progress["stage"] == "NeuraCPU で答えを作っています"
        assert progress["since"] >= 0
        # 他の質問の経過は混ざらない。トークンがなければ読めない
        assert json.loads(request(port, "GET", "/api/chat/progress/turn-2")[1]) == {"stage": None}
        assert request(port, "GET", "/api/chat/progress/turn-1", token=None)[0] == 401
    finally:
        release.set()
        asked.join(10)
    # 答えた後は経過を残さない
    assert json.loads(request(port, "GET", "/api/chat/progress/turn-1")[1]) == {"stage": None}


def test_chat_progress_keeps_only_a_few_questions(tmp_path):
    app = server.App(base=tmp_path, token="secret", jobs=object())
    for i in range(server.CHAT_PROGRESS_LIMIT + 5):
        app._report(f"turn-{i}", "考えています")
    assert len(app._progress) == server.CHAT_PROGRESS_LIMIT
    assert app.chat_progress("turn-0") == {"stage": None}
    assert app.chat_progress(f"turn-{server.CHAT_PROGRESS_LIMIT + 4}")["stage"] == "考えています"


def test_only_the_model_on_this_computer_is_warmed_up(running):
    app, port, _ = running
    warmed = threading.Event()
    app._chat = FakeChat()
    app._chat.warm_up = lambda language: warmed.set()
    status, data = request(port, "POST", "/api/chat/warm", {"model": "gemini"})
    assert status == 200 and json.loads(data) == {"warming": False} and not warmed.is_set()
    status, data = request(port, "POST", "/api/chat/warm", {"model": "local"})
    assert status == 200 and json.loads(data) == {"warming": True} and warmed.wait(10)
    assert request(port, "POST", "/api/chat/warm", {"model": "local"}, token=None)[0] == 401


def test_chat_model_choices_match_the_agent():
    from src.operator_chat.chat import CLOUD, LOCAL

    assert [choice["id"] for choice in server.CHAT_MODELS] == [CLOUD, LOCAL]


def test_the_language_can_be_switched(running):
    _, port, _ = running
    status, page = request(port, "GET", "/")
    assert b'<html lang="ja"' in page
    assert request(port, "GET", "/texts.js")[1] == b"const TEXTS = {};"
    japanese = request(port, "GET", "/api/machines/nothing/causes")
    assert request(port, "POST", "/api/language", {"language": "fr"})[0] == 400
    assert request(port, "POST", "/api/language", {"language": "en"})[0] == 200
    _, page = request(port, "GET", "/")
    assert b'<html lang="en"' in page
    assert "操作マニュアル" in request(port, "GET", "/texts.js")[1].decode("utf-8")
    english = request(port, "GET", "/api/machines/nothing/causes")
    assert english[0] == japanese[0]
    assert not HAS_JAPANESE.search(english[1].decode("utf-8"))
    assert HAS_JAPANESE.search(japanese[1].decode("utf-8"))
