"""介入が集中する状況を見つける試験。偶然の偏りや、短い記録を「苦手」と言わないこと"""

import json

import pytest

from src.e2e.evaluation import weakness as w


def write_run(root, name, cycles, events, version="v1"):
    run = root / name
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"model_version": version}), encoding="utf-8")
    for file, rows in (("cycles.jsonl", cycles), ("interventions.jsonl", events)):
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (run / file).write_text(text + '{"t": 1', encoding="utf-8")  # 途中で切れた行
    return run


def cycle(t, distance=200.0, steer=0, intent="any", **extra):
    return {
        "t": t,
        "phase": "driving",
        "distance_cm": distance,
        "steer_deg": steer,
        "intent": intent,
        "slow": False,
        **extra,
    }


def left_and_straight(seconds=600):
    """10秒ごとに、直進と左への曲がりを入れ替える"""
    times = [i * 0.2 for i in range(seconds * 5)]
    return [cycle(t, steer=-20 if int(t / 10) % 2 else 0) for t in times]


def find(result, view, value):
    return next(b for b in result["situations"] if (b["view"], b["value"]) == (view, value))


def test_concentrated_interventions_are_found_two_seconds_before(tmp_path):
    # 左へ曲がっている間（15秒の所）を過ぎてから止まる。起きた瞬間は直進している
    events = [{"trigger": "obstacle_stop", "elapsed_s": 20.5 + 20 * i} for i in range(20)]
    run = write_run(tmp_path, "a", left_and_straight(), events)
    result = w.analyze([run])
    left = find(result, "舵", "左へ曲がっている")
    assert left["weak"] and left["events"] == 20 and left["triggers"] == {"obstacle_stop": 20}
    assert not find(result, "舵", "ほぼ直進")["weak"]
    assert "左へ曲がっている" in w.format_report(result)


def test_even_interventions_are_not_called_a_weakness(tmp_path):
    events = [{"trigger": "human_takeover", "elapsed_s": 5.0 + 30 * i} for i in range(19)]
    result = w.analyze([write_run(tmp_path, "a", left_and_straight(), events)])
    assert not any(b["weak"] for b in result["situations"])
    assert "見つかりません" in w.format_report(result)


def test_two_events_are_too_few(tmp_path):
    events = [{"trigger": "obstacle_stop", "elapsed_s": 17.0}] * 2
    result = w.analyze([write_run(tmp_path, "a", left_and_straight(60), events)])
    assert not any(b["weak"] for b in result["situations"])


def test_ending_the_run_by_hand_is_not_a_failure(tmp_path):
    events = [
        {"trigger": "manual_intervention", "ends_run": True, "elapsed_s": 5.0},
        {"trigger": "manual_intervention", "elapsed_s": 6.0},
    ]
    assert w.analyze([write_run(tmp_path, "a", left_and_straight(10), events)])["events"] == 1


def test_pauses_are_not_counted_as_driving_time(tmp_path):
    cycles = [cycle(0.0), cycle(0.2), cycle(60.0), cycle(60.2)]
    events = [{"trigger": "obstacle_stop", "elapsed_s": 40.0}]
    result = w.analyze([write_run(tmp_path, "a", cycles, events)])
    assert result["seconds"] == pytest.approx(0.9)
    assert result["unmatched"] == 1  # 2秒前の状況が記録にない


def test_model_filter_and_missing_files(tmp_path):
    write_run(tmp_path, "a", left_and_straight(10), [], "v1")
    write_run(tmp_path, "b", left_and_straight(10), [], "v2")
    (tmp_path / "empty").mkdir()
    runs = sorted(tmp_path.iterdir())
    assert w.analyze(runs)["runs"] == 2
    assert w.analyze(runs, "v2")["runs"] == 1
    assert w.main(["--runs_dir", str(tmp_path), "--model", "v9"]) == 1


def test_unsure_share_uses_only_models_with_a_blocked_output(tmp_path):
    cycles = [cycle(i * 0.2, blocked=0.5 if i % 4 == 0 else 0.1) for i in range(40)]
    result = w.analyze([write_run(tmp_path, "a", cycles, [])])
    assert find(result, "舵", "ほぼ直進")["unsure_percent"] == 25.0


def test_chance_matches_the_poisson_distribution():
    assert w.chance(0, 2.0) == 1.0
    assert w.chance(1, 1.0) == pytest.approx(1 - 2.718281828**-1)
    assert w.chance(3, 0.0) == 0.0
