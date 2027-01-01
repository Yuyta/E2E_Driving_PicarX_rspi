"""Control Center の機体の切り替え（ROADMAP の M10 の5番）"""

import pytest
from test_gui_web import request, running  # noqa: F401 - running は fixture

from src.e2e.registry import machines as registry
from src.gui import machines
from src.workflows import WORKFLOWS, WORKFLOWS_BY_ID


@pytest.fixture(autouse=True)
def own_data(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "DATA", tmp_path / "records")
    monkeypatch.setattr(registry, "current", lambda: "picar-x")


def tools(machine_id, connected="picar-x"):
    machine = machines.find(machine_id)
    return {w.key for w in WORKFLOWS if machines.why_not(w, machine, connected) is None}


def test_every_tool_says_where_it_runs():
    assert {w.runs_on for w in WORKFLOWS} == {"server", "port", "table", "records", "pc"}
    assert {kind for w in WORKFLOWS for kind in w.needs} <= set(machines.PARTS)


def test_the_connected_car_keeps_all_its_tools_and_arguments():
    car = machines.find("picar-x")
    assert tools("picar-x") == {w.key for w in WORKFLOWS}
    for w in WORKFLOWS:
        found = machines.for_machine(w, car, "picar-x")
        assert found["arguments"] == w.arguments and found["moves_car"] == w.moves_car


def test_a_simulated_machine_gets_only_what_fits():
    fits = {"connect", "measure", "calibrate", "causes", "machine", "memory_summarize", "backup"}
    assert tools("sim-two-wheel") == fits
    calibrate = machines.for_machine(
        WORKFLOWS_BY_ID["calibrate"], machines.find("sim-two-wheel"), "picar-x"
    )
    assert calibrate["arguments"] == "--id sim-two-wheel" and not calibrate["moves_car"]


def test_a_real_machine_that_is_not_connected_cannot_be_driven(monkeypatch, tmp_path):
    folder = tmp_path / "configs" / "machines" / "rover"
    folder.mkdir(parents=True)
    table = (registry.CONFIGS / "machine.toml").read_text(encoding="utf-8")
    (folder / "machine.toml").write_text(
        table.replace('id = "picar-x"', 'id = "rover"'), encoding="utf-8"
    )
    monkeypatch.setattr(registry, "CONFIGS", tmp_path / "configs")
    rover = machines.find("rover")
    for w in WORKFLOWS:
        if w.moves_car:
            assert "接続先" in machines.why_not(w, rover, "picar-x"), w.key
    train = machines.for_machine(WORKFLOWS_BY_ID["train"], rover, "picar-x")
    assert train["why_not"] is None and "--data_dir data/machines/rover/raw" in train["arguments"]
    assert "--output_dir models/" in train["arguments"]
    body = machines.for_machine(WORKFLOWS_BY_ID["body_show"], rover, "picar-x")
    assert body["arguments"] == "--file configs/machines/rover/body.toml show"


def start(port, **body):
    return request(port, "POST", "/api/jobs", {"workflow": "calibrate", **body})[0]


def test_only_a_simulation_runs_without_the_safety_check(running):  # noqa: F811
    app, port, _ = running
    sim = "sim-two-wheel"
    assert start(port, machine=sim, args=f"--id {sim}") == 201
    assert len(app.jobs.started) == 1
    for args in (
        "",  # 付けなければ、今つないでいる車になる
        "--i-understand-the-car-will-move",
        "--id picar-x --i-understand-the-car-will-move",
        f"--id {sim} --id picar-x --i-understand-the-car-will-move",
        f"--id {sim} --id=picar-x",
        f"--id {sim} --i picar-x",
        f"--i {sim}",
        "--id",
    ):
        assert start(port, machine=sim, args=args) == 409, args
        assert start(port, machine=sim, args=args, confirm_moves_car=True) == 409, args
    assert start(port, machine="picar-x", args="--i-understand-the-car-will-move") == 409
    assert len(app.jobs.started) == 1


def test_a_tool_that_does_not_fit_is_refused_by_the_server(running):  # noqa: F811
    app, port, _ = running
    body = {"workflow": "pi_autopilot", "machine": "sim-two-wheel", "confirm_moves_car": True}
    assert request(port, "POST", "/api/jobs", body)[0] == 409
    assert request(port, "POST", "/api/jobs", {**body, "machine": "nobody"})[0] == 404
    assert app.jobs.started == []


def test_pages_get_machines_tools_and_causes(running):  # noqa: F811
    import json

    _, port, _ = running

    def get(path):
        status, data = request(port, "GET", path)
        assert status == 200, path
        return json.loads(data)

    listed = get("/api/machines")
    assert listed["connected"] == "picar-x" and "sim-dragging" in [
        m["id"] for m in listed["machines"]
    ]
    detail = get("/api/machines/picar-x")
    assert detail["connected"] and detail["calibration"] is None and detail["placement"]
    assert "leaning" in [s["id"] for s in detail["symptoms"]]
    assert get("/api/machines/sim-no-heading")["procedures"]
    tools = {w["id"]: w for w in get("/api/workflows?machine=sim-two-wheel")}
    assert tools["pi_autopilot"]["why_not"] and tools["calibrate"]["why_not"] is None
    assert all(w["why_not"] is None for w in get("/api/workflows"))
    found = {"symptom": "uneven", "cause": "slippery_floor", "result": "confirmed"}
    status, data = request(port, "POST", "/api/machines/picar-x/causes", found)
    assert status == 200 and json.loads(data)[0]["id"] == "slippery_floor"
    assert get("/api/machines/picar-x/causes?symptom=uneven")[0]["id"] == "slippery_floor"
    assert request(port, "POST", "/api/machines/sim-two-wheel/causes", found)[0] == 400
    assert request(port, "GET", "/api/machines/../x")[0] == 404
    assert request(port, "GET", "/api/machines/picar-x/causes?symptom=x")[0] == 400
