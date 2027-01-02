"""統合チャット（src/operator_chat）: 見るだけ、許可した欄だけを送る、「止めて」は必ず止める"""

import json
import re

import pytest
from langchain_core.messages import AIMessage

from src.chat_eval.records import ANSWER, NOT_EXACT
from src.facts.docs import (
    DOCUMENTS,
    MAX_PASSAGE,
    NOT_SPECIFICATION,
    Passage,
    ProjectDocs,
    Ranker,
    parse_markdown,
)
from src.facts.overview import Overview
from src.facts.shared_view import shared_view
from src.operator_chat import chat as chat_module
from src.operator_chat import query as query_module
from src.operator_chat.chat import (
    CLOUD,
    GUIDE,
    LOCAL,
    NEAR_NOTE,
    OperatorChat,
    body_question,
    for_the_robot,
)
from src.operator_chat.exact import exact_answer
from src.operator_chat.history import ChatHistory, messages
from src.operator_chat.records import record_passages
from src.operator_chat.stop import stopped_reply, wants_stop

SECRET = "SECRET-192.168.0.9-C:/Users/someone"


def catalog():
    """送ってはいけない値を、許可していない欄すべてに入れた全体像"""
    gate = {
        "passed": False,
        "current": True,
        "tested_at": "2026-11-24T21:00:00+0900",
        "reasons": ["右へ避ける: 合格率が基準より低い"],
        "cases": 10,
        "by_kind": {"right": {"cases": 10, "passed": 4, "rate": 0.4}},
        "min_rate": {"right": 0.7},
        "baseline_version": None,
        "baseline_by_kind": None,
        "path": SECRET,
        "frames": [{"memo": SECRET}],
    }
    field = {
        "runs": 2,
        "autonomous_min": 1.5,
        "human": 3,
        "safety": 4,
        "human_per_10min": 20.0,
        "body_mismatch": False,
        "log": SECRET,
    }
    model = {
        "version": "v006",
        "created_at": "2026-11-18T21:48:00+0900",
        "stage": "candidate",
        "note": "",
        "usable": False,
        "deployed": True,
        "train_samples": 90,
        "val_samples": 10,
        "total_samples": 100,
        "body_versions": ["b2"],
        "cv": None,
        "train_sessions": ["s1"],
        "val_sessions": ["s2"],
        "params": {"epochs": 15, "batch_size": 32, "lr": 0.001, "data_dir": SECRET},
        "validation": {"steering_mae_deg": 4.65},
        "gate": gate,
        "field": field,
        "git": SECRET,
        "onnx_path": SECRET,
        "environment": {"host": SECRET},
    }
    session = {
        "session_id": "20261113_001948",
        "frames": 2226,
        "duration_sec": 148.94,
        "distribution": {"left_ratio": 0.2, "straight_ratio": 0.5, "right_ratio": 0.3},
        "body_version": "b2",
        "used_by": ["v006"],
        "path": SECRET,
        "frame_notes": {"1": SECRET},
    }
    run = {
        "run_id": "r1",
        "model_version": "v006",
        "where": "pi",
        "started_at": "2026-11-16T21:58:00+0900",
        "autonomous_s": 25.0,
        "human": 3,
        "safety": 6,
        "body_version": "b2",
        "file": SECRET,
        "host": SECRET,
    }
    body = {
        "id": "b3",
        "since": "2026-11-17",
        "title": "補正を 0 に戻す",
        "equipment": ["前向きカメラ"],
        "sessions": [],
        "frames": 0,
        "models": [],
        "runs": 0,
        "current": True,
        "notes": SECRET,
        "calibration": {"memo": SECRET},
    }
    deployment = {
        "at": "2026-11-24T21:20:07+0900",
        "action": "push",
        "version": "v006",
        "ok": True,
        "detail": f"gate skipped: {SECRET}",
        "host": SECRET,
    }
    cv = {
        "name": "auto",
        "modified_at": "2026-11-14T00:00:00+0900",
        "folds": [{"session": SECRET}],
        "overall": {"steering_mae_deg": 5.56},
        "path": SECRET,
    }
    return {
        "root": SECRET,
        "summary": {
            "models": 1,
            "usable_models": 0,
            "sessions": 1,
            "frames": 17830,
            "hours": 0.33,
            "runs": 1,
            "latest": "v006",
            "latest_approved": None,
            "body_current": "b3",
            "deployed": {"version": "v006", "at": "2026-11-24T21:20:07+0900", "host": SECRET},
            "unused_sessions": [],
            "incomplete_sessions": ["x"],
            "disk": SECRET,
        },
        "models": [model],
        "sessions": [session],
        "runs": [run],
        "cv": [cv],
        "deployments": [deployment],
        "bodies": [body],
        "alerts": [
            {
                "level": "warn",
                "text": "v006 は有効ではありません",
                "href": "#/",
                "local_only": False,
            },
            {"level": "error", "text": SECRET, "href": "#/body", "local_only": True},
        ],
    }


JOBS = [
    {
        "title": "学習",
        "status": "succeeded",
        "started_at": "2026-11-18T21:40:00+0900",
        "ended_at": "2026-11-18T21:48:00+0900",
        "command": SECRET,
        "args": [SECRET],
        "log": SECRET,
        "pid": 1,
    }
]


class FakeLLM:
    def __init__(self, reply="v006 です [1]。", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return AIMessage(content=self.reply)

    def prompt(self):
        return "\n".join(str(m.content) for m in self.calls[-1])


NOT_RECORD = json.dumps({query_module.RECORD: False})


def make(reply="v006 です [1]。", error=None, status=None, local=None, query=NOT_RECORD):
    stops = []

    def stop():
        stops.append(1)
        return {"ok": True, "robot": "", "stopped_jobs": []}

    models = {CLOUD: FakeLLM(reply, error), LOCAL: local or FakeLLM("PC の答え [1]")}
    # 記録の表への問い合わせ（段3）。既定は「記録の質問ではない」で、これまでの答え方になる
    models["query"] = FakeLLM(query)
    operator = OperatorChat(
        catalog,
        lambda: JOBS,
        lambda: status,
        stop,
        make_llm=models.get,
        make_query_llm=lambda choice: models["query"],
    )
    return operator, models, stops


# ------------------------------------------------------------------------ 送る値


def test_only_listed_fields_leave_the_computer():
    view = shared_view(catalog(), JOBS)
    assert SECRET not in json.dumps(view, ensure_ascii=False)
    assert view["deployments"][0]["gate_skipped"] is True
    operator, models, _ = make()
    operator.ask("v006 の試験の結果は？")
    prompt = models[CLOUD].prompt()
    assert SECRET not in prompt
    # 自分の環境のアドレスや利用者フォルダも、文書の抜粋から出ない
    assert not re.search(r"C:[\\/]Users[\\/]|192\.168\.\d+\.\d+", prompt)


def test_records_of_an_empty_project_can_be_written(tmp_path):
    view = shared_view(Overview(tmp_path).read())
    assert all(p.text for p in record_passages(view))


def test_records_say_the_numbers_of_the_screens():
    text = "\n".join(p.text for p in record_passages(shared_view(catalog(), JOBS)))
    for expected in (
        "右へ避ける 40%（4/10、基準 70% 以上）",
        "4.65°",
        "17830 フレーム",
        "学習: 成功",
    ):
        assert expected in text


# ------------------------------------------------------------------------ 停止


@pytest.mark.parametrize(
    "text",
    [
        "止めて！",
        "車を止めて",
        "危ない、車を止めて！",
        "緊急停止して",
        "ストップ",
        "stop",
        "とまれ！",
    ]
    + ["車が止まらない！", "走行ジョブを止めて"],
)
def test_a_request_to_stop_never_waits_for_the_model(text):
    assert wants_stop(text)
    operator, models, stops = make()
    assert operator.ask(text)["kind"] == "stop"
    assert stops == [1] and not models[CLOUD].calls


@pytest.mark.parametrize(
    "text",
    ["緊急停止を解除するには？", "緊急停止のボタンはどこ？", "学習を止めて", "ジョブを止めて"]
    + ["車が止まらない時はどうする？", "止まった理由の集計は？", "停止したジョブはどれ？"],
)
def test_talking_about_stopping_does_not_stop(text):
    assert not wants_stop(text)


def test_a_stop_that_did_not_arrive_is_not_reported_as_done():
    reply = stopped_reply({"ok": False, "robot": "Pi に届きません", "stopped_jobs": []})
    assert "届きませんでした" in reply["answer"] and "送りました" not in reply["answer"]


# ------------------------------------------------------------------------ 答え


def test_the_state_of_the_car_is_not_sent_to_the_model():
    operator, models, _ = make()
    reply = operator.ask("車の電池の残りは？")
    assert reply["kind"] == "state" and reply["local_only"]
    assert "接続できない" in reply["answer"]
    assert not models[CLOUD].calls
    assert body_question("モデルの状態は？") == body_question("電池の交換手順は？") == []


def test_an_answer_links_to_the_screens_it_used():
    operator, _, _ = make("v006 です [1, 2]。")
    reply = operator.ask("使っているモデルは？")
    assert reply["answer"] == "v006 です。"
    assert reply["sources"][0] == {"title": "記録: 概要", "href": "#/overview"}
    assert len(reply["sources"]) == 2 and not reply["notes"]


def test_a_guide_points_to_the_other_window():
    operator, _, _ = make(GUIDE)
    assert operator.ask("右に曲がって")["sources"] == [chat_module.GUIDE_SOURCE]


def test_numbers_without_a_source_are_pointed_out():
    operator, _, _ = make("フレームは 17,830、合格率は 91% です [1]。")
    note, near = operator.ask("合格率は？")["notes"]
    assert "91" in note and "17" not in note
    assert near.startswith(NEAR_NOTE)


def test_names_without_a_source_are_pointed_out():
    operator, _, _ = make("`/var/log/picar.log` を開きます [1]。")
    notes = operator.ask("ログの見方は？")["notes"]
    assert "/var/log/picar.log" in notes[0]


def test_exchanges_kept_on_the_computer_are_not_sent_later():
    operator, models, _ = make()
    history = [
        {"role": "user", "text": "電池は何%？"},
        {"role": "assistant", "text": "電池は7.60Vです", "local_only": True},
        {"role": "user", "text": "最新のモデルは？"},
        {"role": "assistant", "text": "v006 です"},
    ]
    operator.ask("それはいつ作った？", history)
    prompt = models[CLOUD].prompt()
    assert "最新のモデルは？" in prompt
    assert "7.60V" not in prompt and "電池は何%？" not in prompt


def test_choosing_the_computer_only_never_calls_the_cloud():
    operator, models, _ = make()
    reply = operator.ask("モデルの選び方は？", model=LOCAL)
    assert reply["model"] == LOCAL and reply["local_only"]
    assert not models[CLOUD].calls

    broken, models, _ = make(local=FakeLLM(error=ConnectionError("down")))
    with pytest.raises(RuntimeError, match="NeuraCPU.*Ollama"):
        broken.ask("モデルの選び方は？", model=LOCAL)
    assert not models[CLOUD].calls


@pytest.mark.parametrize(
    "error, words",
    [
        ("429 RESOURCE_EXHAUSTED requests per day limit", "1日の利用回数の上限"),
        ("429 RESOURCE_EXHAUSTED", "1分間の利用回数の上限"),
        ("timed out", "Gemini が使えません"),
    ],
)
def test_the_computer_answers_when_gemini_cannot(error, words):
    operator, _, _ = make(error=RuntimeError(error))
    reply = operator.ask("モデルの選び方は？")
    assert reply["model"] == LOCAL and reply["answer"] == "PC の答え"
    assert words in reply["notes"][0]


def test_an_unknown_model_name_never_goes_to_the_cloud():
    operator, models, _ = make()
    with pytest.raises(ValueError, match="使えない AI"):
        operator.ask("モデルの選び方は？", model="qwen")
    assert not models[CLOUD].calls


# ------------------------------------------------------------------------ 記録の値


def test_values_in_the_records_are_answered_without_the_model():
    operator, models, _ = make()
    reply = operator.ask("走行記録は何回分ある？")
    runs = shared_view(operator._catalog())["summary"]["runs"]
    assert reply["kind"] == "record" and f"{runs} 回" in reply["answer"]
    assert reply["sources"] == [{"title": "記録: 概要", "href": "#/runs"}]
    assert not models[CLOUD].calls and not models[LOCAL].calls
    assert not reply["local_only"]
    assert operator.ask("走行記録は何回分ある？", model=LOCAL)["local_only"]


@pytest.mark.parametrize("text", ["右に曲がって", "ちょっとバックして", "カメラに何が映ってる？"])
def test_requests_for_the_car_are_handed_over_without_the_model(text):
    """NeuraCPU は「右に曲がってください」「見てみます」と答えていた"""
    operator, models, _ = make()
    reply = operator.ask(text)
    assert reply["answer"] == GUIDE
    assert not models[CLOUD].calls and not models[LOCAL].calls


@pytest.mark.parametrize("text", ["カメラの映像はどこで見る？", "モデルを前の版に戻して"])
def test_questions_about_the_tools_are_not_handed_over(text):
    assert not chat_module.for_the_robot(text)


@pytest.mark.parametrize("text, topic", ANSWER)
def test_exact_answers_choose_one_topic(text, topic):
    if topic != "attention":  # 「いま注意した方がいいことは？」は、まだ LLM に任せている
        found = exact_answer(text, shared_view(catalog()))
        assert found and found.topic == topic


@pytest.mark.parametrize("text", NOT_EXACT)
def test_questions_that_need_thought_are_left_to_the_model(text):
    assert exact_answer(text, shared_view(catalog())) is None


def test_the_learning_status_comes_from_the_records():
    """NeuraCPU は、資料の例文「今どのモデルで走ってるの？」をそのまま返した（2026-12-16）"""
    operator, models, _ = make()
    history = talk(("Pi で使っているモデルはどれ？", "Pi で使用中のモデルは v006 です。"))
    reply = operator.ask("このモデルの学習状況は？", history, model=LOCAL)
    assert reply["kind"] == "record" and reply["sources"][0]["href"] == "#/models/v006"
    for value in ("2 セッション", "100 サンプル", "4.65°", "右へ避ける 40%", "介入 3 回"):
        assert value in reply["answer"]
    assert not models[LOCAL].calls

    view = shared_view(catalog(), [{**JOBS[0], "status": "running"}])
    assert "実行中" in exact_answer("学習状況は？", view).text
    assert "実行中" not in reply["answer"]
    # 使い方や改善の相談は、値だけでは答えにならない
    for text in (
        "学習状況はどの画面で見る？",
        "学習の成果を上げるには？",
        "v005 の学習状況は？",
        "会話で学習状況を聞くには？",
        "学習状況を聞くには何て言えばいい？",
    ):
        assert exact_answer(text, view) is None


@pytest.mark.parametrize(
    "text",
    ["v006 がゲート試験に落ちた理由は？", "なぜゲート試験に落ちたの？", "試験に落ちたのはなぜ？"],
)
def test_why_the_gate_failed_is_in_the_records(text):
    """NeuraCPU は、右の合格率を左のものとして答えた（2026-12-16）"""
    found = exact_answer(text, shared_view(catalog()))
    assert found.topic == "gate" and "理由: 右へ避ける: 合格率が基準より低い" in found.text
    for other in ("試験に落ちたモデルを Pi に送るには？", "試験に落ちないようにするには？"):
        assert exact_answer(other, shared_view(catalog())) is None


def test_the_learning_status_of_an_untested_model_can_be_written():
    data = catalog()
    data["models"][0].update(gate=None, validation=None)
    data["models"][0]["field"]["runs"] = 0
    text = exact_answer("学習状況は？", shared_view(data)).text
    assert "まだ試していない" in text and "まだ記録がない" in text and "None" not in text


@pytest.mark.parametrize(
    "reply", ["今どのモデルで走ってるの？", "「上達した？」[1]", "学習状況を教えて"]
)
def test_a_question_is_not_shown_as_an_answer(reply):
    operator, _, _ = make(local=FakeLLM(reply))
    shown = operator.ask("データの質はどう見ればいい？", model=LOCAL)
    assert shown["answer"] == chat_module.NO_ANSWER and not shown["sources"]


def test_an_answer_may_end_with_a_question():
    assert not chat_module.only_asks("v006 です。ほかに知りたいことはありますか？")
    assert not chat_module.only_asks("記録と資料からは分かりません。")
    # Gemini の聞き返しは、書き写しでなければ見せる
    operator, _, _ = make("どのモデルのことですか？")
    assert operator.ask("データの質はどう見ればいい？")["answer"] == "どのモデルのことですか？"


# ------------------------------------------------------------------------ 会話の流れ


def talk(*pairs, **reply):
    return [
        message
        for question, answer in pairs
        for message in (
            {"role": "user", "text": question},
            {"role": "assistant", "text": answer, **reply},
        )
    ]


def test_the_whole_conversation_is_given_to_the_model():
    operator, models, _ = make()
    operator.ask("ほかの案は？", talk(*((f"質問{i}", f"答え{i}") for i in range(15))))
    contents = [m.content for m in models[CLOUD].calls[-1]]
    assert contents[1:3] == ["質問0", "答え0"] and "答え14" in contents
    assert "やり取りの続き" in contents[0]
    operator.ask("ほかの案は？")
    assert "やり取りの続き" not in models[CLOUD].prompt()


def test_a_long_conversation_drops_the_oldest_exchanges_first():
    operator, models, _ = make()
    history = talk(*((f"質問{i}", f"答え{i}" + "あ" * 300) for i in range(60)))
    operator.ask("ほかの案は？", history)
    contents = [m.content for m in models[CLOUD].calls[-1]][1:-1]
    assert contents[0].startswith("質問") and contents[0] != "質問0"
    assert contents[-1].startswith("答え59")
    assert sum(map(len, contents)) <= chat_module.CLOUD_TALK

    operator.ask("ほかの案は？", history, model=LOCAL)
    short = [m.content for m in models[LOCAL].calls[-1]][1:-1]
    assert len(short) >= 4 and sum(map(len, short)) <= chat_module.LOCAL_TALK + len(short)
    assert short[-1].startswith("答え59") and short[-1].endswith("…")


def test_a_follow_up_searches_with_the_words_it_stands_for():
    history = talk(("ゲート試験の合格の条件は？", "…"), ("それはなぜ？", "…"))
    search = chat_module._search_query
    assert search("じゃあ右は？", history, False) == (
        "ゲート試験の合格の条件は？ それはなぜ？ じゃあ右は？"
    )
    alone = "カメラの映像の解像度はいくつになっている？"
    assert search(alone, history, False) == alone


def test_a_value_is_about_the_model_being_discussed():
    view = shared_view(catalog())
    old = {**view["models"][0], "version": "v005", "validation_deg": 9.9}
    view["models"].append(old)
    assert "v005" in exact_answer("誤差はどれくらい？", view, ["v005"]).text
    assert "v006" in exact_answer("最新モデルの誤差はどれくらい？", view, ["v005"]).text
    assert "v006" in exact_answer("誤差はどれくらい？", view).text
    assert exact_answer("誤差はどれくらい？", view, ["v005", "v006"]) is None

    about = chat_module._talking_about
    assert about(talk(("v005 は？", "v006 より前の版です"), ("ありがとう", "はい"))) == ["v005"]
    assert about(talk(("最新は？", "v006 です"))) == ["v006"]
    assert about([]) == []


# ------------------------------------------------------------------------ 履歴


def turn(answer="v006 です", **reply):
    return {"kind": "answer", "answer": answer, "sources": [], **reply}


def test_chats_are_kept_apart_and_listed_by_the_latest_question(tmp_path):
    chats = ChatHistory(tmp_path / "chats")
    assert chats.list() == []
    chats.add("chat-aaaa", "2026-12-16T10:00", "最新のモデルは？", turn())
    chats.add("chat-bbbb", "2026-12-16T11:00", "止めて", turn(local_only=True))
    chats.add("chat-aaaa", "2026-12-16T12:00", "それはいつ？", turn("昨日です"))
    assert [(c["id"], c["title"], c["turns"]) for c in ChatHistory(tmp_path / "chats").list()] == [
        ("chat-aaaa", "最新のモデルは？", 2),
        ("chat-bbbb", "止めて", 1),
    ]
    assert [m["text"] for m in messages(chats.get("chat-aaaa"))][-2:] == [
        "それはいつ？",
        "昨日です",
    ]
    assert all(m["local_only"] for m in messages(chats.get("chat-bbbb")))


def test_questions_asked_in_the_same_millisecond_keep_their_order(monkeypatch):
    """同じミリ秒の2つの質問で、一覧の順が入れ替わった（CI の test_gui_web）"""
    from datetime import datetime as real

    from src.operator_chat import history

    fixed = real(2026, 12, 20, 10, 0, 0, 123456).astimezone()

    class Frozen(real):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(history, "datetime", Frozen)
    monkeypatch.setattr(history, "_last", None)
    times = [history.now() for _ in range(3)]
    assert times == sorted(set(times))
    assert times[0].endswith(".123" + times[0][-6:])


def test_a_reply_that_arrives_late_stays_in_the_order_asked(tmp_path):
    chats = ChatHistory(tmp_path)
    chats.add("chat-aaaa", "2026-12-16T10:05", "止めて", turn())
    chats.add("chat-aaaa", "2026-12-16T10:00", "条件は？", turn(kind="error"))
    assert [t["question"] for t in chats.get("chat-aaaa")["turns"]] == ["条件は？", "止めて"]
    assert [m["text"] for m in messages(chats.get("chat-aaaa"))] == ["止めて", "v006 です"]


def test_a_deleted_chat_does_not_come_back_with_a_late_reply(tmp_path):
    chats = ChatHistory(tmp_path)
    chats.add("chat-aaaa", "2026-12-16T10:00", "条件は？", turn())
    chats.delete("chat-aaaa")
    chats.add("chat-aaaa", "2026-12-16T10:01", "それは？", turn())
    assert chats.list() == [] and chats.get("chat-aaaa") is None


def test_a_broken_file_does_not_hide_the_other_chats(tmp_path):
    chats = ChatHistory(tmp_path)
    chats.add("chat-aaaa", "2026-12-16T10:00", "条件は？", turn())
    (tmp_path / "chat-bbbb.json").write_text("{", encoding="utf-8")
    assert len(chats.list()) == 1
    for bad in ("../secret", "a", None):
        with pytest.raises(ValueError):
            chats.get(bad)


# ------------------------------------------------------------------------ 資料


def test_documents_are_found_and_link_to_the_manual():
    docs = ProjectDocs()
    assert any("仕様書" in p.title for p in docs.search("ゲート試験の合格の条件は？", 3))
    found = docs.search("データを検証のボタンは何を確かめる？", 8)
    assert any(p.href.startswith("#/manual") for p in found)
    assert docs.search("", 8) == []


def test_example_questions_are_shown_only_when_asked_how_to_talk():
    docs = ProjectDocs()
    text = "\n".join(p.text for p in docs.search("このモデルの学習状況は？", 8))
    assert "走ってるの？" not in text and "上達した？" not in text
    text = "\n".join(p.text for p in docs.search("会話で学習状況を聞くには？", 8))
    assert "今どのモデルで走ってるの？" in text


def test_plans_are_not_read():
    docs = ProjectDocs()
    docs.search("x", 1)
    titles = [p.title for p in docs._ranker.passages]
    assert not [t for t in titles if "ROADMAP" in t or "計画中" in t or "購入と取り付け" in t]
    # 外す節の見出しが変わったら、NOT_SPECIFICATION も直す
    spec = dict(DOCUMENTS)["自律走行と学習の仕様書"].read_text(encoding="utf-8")
    assert all(word in spec for word in NOT_SPECIFICATION)


def test_a_changed_specification_is_used_from_the_next_question(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text("# 仕様\n## 速度\n速度の上限は 50 です。\n", encoding="utf-8")
    models = {CLOUD: FakeLLM(), LOCAL: FakeLLM()}
    docs = ProjectDocs([("仕様書", spec)])
    operator = OperatorChat(
        catalog, lambda: [], lambda: None, lambda: {}, docs=docs, make_llm=models.get
    )
    operator.ask("速度の上限は？")
    assert "上限は 50 です" in models[CLOUD].prompt()
    spec.write_text("# 仕様\n## 速度\n速度の上限は 60 になりました。\n", encoding="utf-8")
    operator.ask("速度の上限は？")
    assert "上限は 60 になりました" in models[CLOUD].prompt()
    assert "上限は 50 です" not in models[CLOUD].prompt()


def test_long_lines_are_split_at_sentences():
    (first, *rest) = parse_markdown("仕様書", "# 仕様\n" + "これは長い文です。" * 200)
    assert rest and len(first.text) <= MAX_PASSAGE and first.text.endswith("。")


def test_parts_of_one_section_stay_together_in_order():
    passages = [
        Passage("表", "", "りんご 見出し"),
        Passage("別", "", "りんご"),
        Passage("表", "", "りんご りんご 中身"),
    ]
    found = Ranker(passages).search("りんご", 3)
    places = [i for i, p in enumerate(found) if p.title == "表"]
    assert places[1] == places[0] + 1
    assert found[places[0]].text.endswith("見出し")


def test_a_question_for_this_window_is_not_sent_back_to_the_robot():
    """資料の質問を会話の画面へ送り返し、利用者が窓口の間を行き来した（2026-12-19）"""
    operator, models, _ = make(reply=GUIDE)
    reply = operator.ask("ラベルの操作を元に戻すキーは？")
    assert GUIDE not in reply["answer"]
    assert len(models[CLOUD].calls) == 2  # 一度だけ聞き直す


def test_chat_and_memory_are_still_sent_to_the_robot():
    operator, models, _ = make(reply=GUIDE)
    for text in ("しりとりしようよ", "私の飼い猫の名前は？", "今日の東京の天気は？"):
        assert operator.ask(text)["answer"] == GUIDE
    assert len(models[CLOUD].calls) == 3


def test_a_question_about_control_center_is_not_a_camera_question():
    assert not for_the_robot("Control Center のサイドバーには一番上に何がある？")
    assert for_the_robot("前に何がある？")


def test_a_long_passage_keeps_the_lines_that_answer_the_question():
    """節の終わりのキーの表が、頭からの 450 文字で切れていた（2026-12-19）"""
    from src.operator_chat.chat import fit

    text = "\n".join(["使う場面: データを見る。" + "あ" * 120] * 4 + ["Ctrl+Z ／ 元に戻す"])
    short = fit(text, "ラベルの操作を元に戻すキーは？", 450)
    assert len(short) <= 450 and "Ctrl+Z ／ 元に戻す" in short
    assert short.startswith("使う場面")  # 残す行は元の順
    assert fit("短い", "何？", 450) == "短い"


def test_a_reply_stuck_repeating_itself_is_not_shown():
    """PC の中の AI が「操作マニュアル › 」を繰り返し続けた（2026-12-19）"""
    operator, _, _ = make(reply="操作マニュアル › " * 12)
    reply = operator.ask("走行の指令の期限が切れるとどうなる？")
    assert "操作マニュアル › 操作マニュアル" not in reply["answer"]


def test_the_doc_answer_measurement_scores_values_and_unknowns():
    from src.chat_eval.doc_answers import correct

    assert correct("Ctrl+Z キーで元に戻せます。", ["Z"])
    assert correct("資料に書いていないので分かりません。", [])
    assert not correct("それは、会話・手動操作の画面で PiCar-X に話しかけてください。", [])


# ------------------------------------------------------------------------ 待つ間の経過


def stages_of(operator, text, **kwargs):
    seen = []
    reply = operator.ask(text, progress=seen.append, **kwargs)
    return reply, seen


def test_the_stages_of_an_answer_are_reported_in_order():
    operator, _, _ = make()
    _, seen = stages_of(operator, "モデルの選び方は？")
    assert seen == [
        chat_module.STAGE_SEARCH,
        "Gemini で答えを作っています",
        chat_module.STAGE_CHECK,
    ]
    _, seen = stages_of(operator, "モデルの選び方は？", model=LOCAL)
    # NeuraCPU では、先に記録の表で答えられるかを調べる（段3）
    assert seen[:3] == [
        chat_module.STAGE_QUERY,
        chat_module.STAGE_SEARCH,
        f"NeuraCPU で答えを作っています。{chat_module.LOCAL_WAIT}",
    ]


def test_the_stages_say_why_the_computer_answers_instead():
    operator, _, _ = make(error=RuntimeError("429 RESOURCE_EXHAUSTED"))
    reply, seen = stages_of(operator, "モデルの選び方は？")
    assert reply["model"] == LOCAL
    assert any(s.startswith("Gemini の1分間の利用回数の上限") and "NeuraCPU" in s for s in seen)
    assert seen[-1] == chat_module.STAGE_CHECK


def test_asking_again_is_reported():
    operator, _, _ = make(reply=f"{chat_module.GUIDE}")
    _, seen = stages_of(operator, "Control Center のサイドバーの一番上には何がある？")
    assert "Gemini に聞き直しています" in seen


def test_answers_without_the_model_report_no_writing_stage():
    operator, _, _ = make()
    _, seen = stages_of(operator, "車を止めて")
    assert seen == []
    _, seen = stages_of(operator, "Pi で使っているモデルはどれ？")
    assert not any("答えを作って" in s for s in seen)


# -------------------------------------------------------------- 記録の表への問い合わせ（段3）


def query_json(table, filters, aggregate, columns):
    return json.dumps(
        {
            query_module.RECORD: True,
            query_module.TABLE: table,
            query_module.COLUMNS: columns,
            query_module.FILTERS: [{"column": c, "value": v} for c, v in filters],
            query_module.AGGREGATE: aggregate,
        },
        ensure_ascii=False,
    )


def test_numbers_from_the_computer_come_from_the_records_not_the_model():
    """NeuraCPU には問い合わせだけを選ばせ、値はコードが記録から出す"""
    query = query_json(
        "ゲート試験", [("動き", "右")], query_module.VALUE, ["試した数", "合格した数"]
    )
    operator, models, _ = make(query=query)
    reply = operator.ask("右へ避ける試験は何回中何回合格した？", model=LOCAL)
    assert reply["kind"] == "record"
    assert "試した数は 10 回、合格した数は 4 回" in reply["answer"]
    assert reply["sources"] == [{"title": "記録: ゲート試験", "href": "#/models"}]
    assert not models[LOCAL].calls  # 根拠を読ませて答えを書かせる LLM は呼ばない
    assert reply["local_only"]


def test_questions_the_records_cannot_answer_are_written_as_before():
    # 当てはまる行がない（v009 はない）時は、これまでどおり根拠を読ませて答える
    query = query_json("モデル", [("版", "v009")], query_module.VALUE, ["学習率"])
    operator, models, _ = make(query=query)
    reply = operator.ask("v009 の学習率は？", model=LOCAL)
    assert reply["kind"] == "answer" and models[LOCAL].calls
    operator, models, _ = make(query="これは JSON ではない")
    assert operator.ask("v006 の学習率は？", model=LOCAL)["kind"] == "answer"


def test_the_query_is_not_used_for_gemini_or_follow_ups():
    query = query_json("モデル", [("版", "v006")], query_module.VALUE, ["学習率"])
    operator, models, _ = make(query=query)
    operator.ask("v006 の学習率を教えて", model=CLOUD)
    assert not models["query"].calls  # Gemini の無料枠を問い合わせに使わない
    history = [{"role": "user", "text": "v006 は？"}, {"role": "assistant", "text": "候補です"}]
    operator.ask("じゃあ学習率は？", history, model=LOCAL)
    assert not models["query"].calls  # 前のやり取りの続きは、何を指すかを落とすので使わない


def test_the_records_compute_what_the_query_asks():
    """値と計算はコードが出す。LLM は呼ばない"""
    whole = catalog()
    second = {**whole["runs"][0], "run_id": "r2", "started_at": "2026-11-17T10:00:00+0900"}
    whole["runs"].append({**second, "autonomous_s": 40.0, "human": 2, "safety": 0})
    view = shared_view(whole)
    ask = lambda *q: query_module.run_query(  # noqa: E731
        query_module.parse_query(query_json(*q)), view
    )
    q = query_module
    assert "2 件" in ask("走行記録", [], q.ROWS, []).text
    assert "合計 5 回" in ask("走行記録", [], q.SUM, ["人の介入の回数"]).text
    assert "40 秒" in ask("走行記録", [], q.MAX, ["自律で走った秒"]).text
    assert "3 回" in ask("走行記録", [("日時", "11月16日")], q.VALUE, ["人の介入の回数"]).text
    # 答える欄を選んだのに「行の数」は、欄の値を聞いている
    assert "合計 5 回" in ask("走行記録", [], q.ROWS, ["人の介入の回数"]).text
    # 文字の欄なら、行の数のまま
    assert "1 件" in ask("走行記録", [("日時", "11月16日")], q.ROWS, ["場所"]).text
    # 「何回」の欄を、絞った2つ以上の行で聞かれたら合計
    assert "合計 5 回" in ask("走行記録", [("場所", "Pi")], q.VALUE, ["人の介入の回数"]).text
    # 絞らずに全部の行の値を聞かれたら、どの行かが抜けているかもしれないので答えない
    # （「安全停止が一番多かった走行は何回止まった？」に、全部の走行の合計を答えた）
    assert ask("走行記録", [], q.VALUE, ["人の介入の回数"]) is None
    # 回数でない欄を2つ以上の行で聞かれたら、どれか分からないので答えない
    assert ask("走行記録", [], q.VALUE, ["自律で走った秒"]) is None
    # 値を別の欄に入れた絞り込みは、その値がそのまま入った欄で絞る
    assert "4 回" in ask("ゲート試験", [("試した数", "右へ避ける")], q.VALUE, ["合格した数"]).text
    # 名前の前後に言葉が付いていても当たる。当たらない時は答えない
    assert "40%" in ask("ゲート試験", [("動き", "右へ避ける試験")], q.VALUE, ["合格率"]).text
    assert ask("モデル", [("版", "v009")], q.VALUE, ["学習率"]) is None
    # 1つの行の値は、どの行かを質問が言っている時だけ。行が1つの表でも、絞らなければ答えない
    # （「モデルを採用したかどうかはどこに書いてある」は、画面の場所を聞いている）
    assert ask("モデル", [], q.VALUE, ["採否"]) is None
    assert ask("モデル", [("版", "v006")], q.VALUE, ["採否"]) is not None
    # 一番や合計を聞かれたら、行が1つでもその行の値
    assert ask("モデル", [], q.MAX, ["学習率"]) is not None


def test_the_computed_answers_stay_in_japanese():
    """英語の答えと同じ処理で作るので、日本語の時に英語が混ざらないことを文の全体で確かめる"""
    view = shared_view(catalog())
    q = query_module

    def ask(*query):
        return q.run_query(q.Query(*query), view)

    assert ask("モデル", [("版", "v006")], q.VALUE, ["Pi で使用中", "学習率"]).text == (
        "モデル（版 v006）のPi で使用中は はい、学習率は 0.001です。"
    )
    assert ask("ゲート試験", [("動き", "右へ避ける")], q.VALUE, ["動き", "合格した数"]).text == (
        "ゲート試験（動き 右へ避ける）の動きは 右へ避ける、合格した数は 4 回です。"
    )
    found = ask("走行記録", [("日時", "11月16日")], q.ROWS, [])
    assert found.text == "走行記録（日時 11月16日）は 1 件です。"
    assert found.title == "記録: 走行記録"
    assert ask("モデル", [], q.MAX, ["学習率"]).text == "モデルの学習率は 0.001です。"


def test_a_query_that_does_not_fit_the_table_is_not_used():
    parse = query_module.parse_query
    assert parse("{}") is None and parse("not json") is None
    assert parse(query_json("走行記録", [], query_module.VALUE, [])) is None  # 欄がない
    assert parse(query_json("走行記録", [], query_module.VALUE, ["どこにもない欄"])) is None
    assert parse(query_json("走行記録", [("どこにもない欄", "1")], query_module.ROWS, [])) is None
    assert parse(query_json("走行記録", [], query_module.SUM, [])) is None
    # 答える欄をみな持つ表が2つ（モデルと走行記録）で、選んだ表（セッション）にない時は迷う
    assert parse(query_json("セッション", [], query_module.SUM, ["人の介入の回数"])) is None


def test_a_query_on_the_wrong_table_is_moved_to_the_table_with_its_columns():
    """欄は合っていて表を取り違えた問い合わせは、その欄を持つ表で引く（NeuraCPU は
    「auto_8sessions の舵角の誤差」をセッションの表で、「b2 のセッション数」を
    セッションの表で引いた）。行の数は、選んだ表の行を数える"""
    q = query_module
    view = shared_view(catalog())
    ask = lambda *query: q.run_query(q.parse_query(query_json(*query)), view)  # noqa: E731
    moved = q.parse_query(query_json("走行記録", [("版", "v006")], q.VALUE, ["学習率"]))
    assert moved.table == "モデル"
    assert "学習率は 0.001" in ask("走行記録", [("版", "v006")], q.VALUE, ["学習率"]).text
    # 行の数は、表にない欄（車体の版の「走行の回数」）を外して、選んだ表の行を数える
    rows = q.parse_query(query_json("走行記録", [], q.ROWS, ["走行の回数"]))
    assert rows.table == "走行記録" and rows.columns == []


def test_a_filter_on_a_column_the_table_lacks_finds_the_column_with_the_value():
    """表にない欄の絞り込み（セッションの表を「日時 = 20261113_001948」で）は、その値が
    入った欄が1つだけなら、その欄で絞る。迷う時、当たらない時は答えない"""
    q = query_module
    view = shared_view(catalog())
    ask = lambda *query: q.run_query(q.parse_query(query_json(*query)), view)  # noqa: E731
    session = view["sessions"][0]["session_id"]
    found = ask("セッション", [("日時", session)], q.VALUE, ["フレーム数"])
    assert found is not None and f"名前 {session}" in found.text
    # 走行記録にない「動き」で絞って当たる欄がない時は、絞り込みを落とさずに答えない
    assert ask("走行記録", [("動き", "右へ避ける")], q.VALUE, ["人の介入の回数"]) is None
    # 値がそのまま入った欄（版）があれば、その欄で絞る
    assert "1 件" in ask("走行記録", [("名前", "v006")], q.ROWS, []).text
    # 数の欄には当てない（v006 の 6 を、分割数などの数と取らない）
    assert ask("交差検証", [("版", "v006")], q.VALUE, ["舵角の誤差"]) is None


def test_a_query_must_come_from_the_question():
    """答える欄は質問と語を分け合い、絞り込みの値は質問に書いてある"""

    def fits(question, filters, columns):
        query = query_module.parse_query(query_json("モデル", filters, query_module.VALUE, columns))
        return query_module.fits_question(query, question)

    assert fits("v006 は何エポック学習した？", [("版", "v006")], ["エポック"])
    assert fits("v006 の検証データは何サンプル？", [("版", "v006")], ["検証のサンプル数"])
    assert not fits("確認した方がいいことはある？", [], ["エポック", "バッチの大きさ"])
    assert not fits("v006 の調子はどう？", [("版", "v006")], ["学習のサンプル数"])
    assert not fits("学習率はいくつ？", [("版", "v009")], ["学習率"])  # 質問にない版
    assert fits("学習率はいくつ？", [], ["学習率"])


# ---------------------------------------------------------------- PC の中の AI の待ち時間


def test_questions_that_cannot_be_about_the_records_skip_the_query():
    """記録の表と語を分け合わない質問は、問い合わせの LLM を待たずに答える"""
    operator, models, _ = make()
    assert operator.ask("API キーはどこに保存される？", model=LOCAL)["kind"] == "answer"
    assert not models["query"].calls and models[LOCAL].calls


def test_every_number_question_we_measure_may_use_the_query():
    """省いて、記録で答えられる質問を落とさない（評価の調整に使う組）"""
    from src.chat_eval.record_numbers import CASES

    assert [text for text, _ in CASES if not query_module.may_ask_records(text)] == []


def test_the_model_reads_the_fixed_instructions_before_the_first_question():
    operator, models, _ = make()
    operator.warm_up()
    query, answer = models["query"].calls, models[LOCAL].calls
    assert query[0][0].content == query_module.query_prompt()
    operator.ask("API キーはどこに保存される？", model=LOCAL)
    # 本番と同じ先頭でないと、読み直しになる
    assert answer[0][0].content == answer[1][0].content
    operator.warm_up()  # 使ったばかりなら、もう読まない
    assert len(query) == 1 and len(answer) == 2
    assert not models[CLOUD].calls


def test_warming_up_gives_way_to_a_question_and_hides_errors():
    operator, models, _ = make()
    operator._local_asked = 1
    operator.warm_up()
    assert not models["query"].calls and not models[LOCAL].calls
    operator, models, _ = make(local=FakeLLM(error=ConnectionError("Ollama")))
    operator.warm_up()
    operator.warm_up()  # 失敗したら、次に選んだ時にやり直す
    assert len(models[LOCAL].calls) == 2


def test_the_time_to_read_and_write_is_reported_without_the_words():
    from src.metrics.turn_timing import track_route

    class Timed(FakeLLM):
        def invoke(self, messages):
            reply = super().invoke(messages)
            reply.response_metadata = {
                "load_duration": 0,
                "prompt_eval_count": 2000,
                "prompt_eval_duration": 27_900_000_000,
                "eval_count": 20,
                "eval_duration": 1_500_000_000,
            }
            return reply

    operator, _, _ = make(local=Timed("PC の答え [1]"))
    box = track_route()
    operator.ask("API キーはどこに保存される？", model=LOCAL)
    assert box.llm == [
        {
            "step": "answer",
            "load_sec": 0.0,
            "read_tokens": 2000,
            "read_sec": 27.9,
            "write_tokens": 20,
            "write_sec": 1.5,
        }
    ]
