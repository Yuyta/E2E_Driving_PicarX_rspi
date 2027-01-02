"""統合チャットの英語（src/operator_chat/english.py、language.py、stop.py）"""

import ast
import json

import pytest
import ui_texts
from langchain_core.messages import AIMessage

from src import i18n
from src.chat_eval import english_questions
from src.facts.docs import ENGLISH_DOCUMENTS, ENGLISH_NOT_SPECIFICATION, ProjectDocs
from src.facts.shared_view import shared_view
from src.operator_chat import chat as chat_module
from src.operator_chat import english, query_english, records
from src.operator_chat.chat import CLOUD, LOCAL, OperatorChat
from src.operator_chat.exact import exact_answer
from src.operator_chat.language import answering_in, say
from src.operator_chat.proposals import propose
from src.operator_chat.query import (
    AGGREGATE,
    COLUMN_LABELS,
    COLUMNS,
    FILTERS,
    RECORD,
    TABLE,
    TABLES,
)
from src.operator_chat.stop import stopped_reply, wants_stop
from tests.test_operator_chat import JOBS
from tests.test_operator_chat import catalog as japanese_catalog


def catalog():
    """記録の文を、実際の記録と同じ形（英語の辞書にある形）にした全体像"""
    data = japanese_catalog()
    for model in data["models"]:
        if model.get("gate"):
            model["gate"]["reasons"] = ["右へ避ける: 合格率 40%（4/10）が基準 70% より低い"]
    data["alerts"] = [
        {
            "level": "warn",
            "text": "Pi で使用中の v006 を採用するか、まだ決めていません",
            # 中に「。」のある文も、1文ずつ英語にする
            "details": [
                "学習データの車体（b2）と今の車体（b3）が違う。走らせる前に動きを確かめる",
                "学習時と違う車体での走行が 2 件",
            ],
            "local_only": False,
        }
    ]
    data["bodies"][0].update(title="bias reset", equipment=["front camera"])
    return data


class Replies:
    def __init__(self, *texts):
        self.texts, self.seen = list(texts), []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return AIMessage(content=self.texts.pop(0))


def chat(*replies, status=None, query=None):
    llm = Replies(*replies)
    made = OperatorChat(
        catalog,
        lambda: JOBS,
        lambda: status,
        lambda: {"ok": True, "stopped_jobs": []},
        make_llm=lambda choice: llm,
        make_query_llm=query or (lambda choice: pytest.fail("記録の値を聞く質問ではない")),
    )
    return made, llm


@pytest.mark.parametrize(
    "text",
    [
        *("stop", "Stop!", "STOP NOW", "Please stop", "Stop the car!", "Can you stop the car?"),
        *("stop it", "halt", "emergency stop", "Make the car stop", "The car won't stop!"),
        *("Stop driving", "stop moving", "Stop the car and the training job", "No, stop!"),
        *("It isn't stopping, stop the robot", "Hey robot, stop"),
        *("Abort!", "E-stop!", "Emergency!", "Don't move!", "Make it stop!", "Pull over!"),
        *("Kill the motors", "Cut the power to the motors now", "Turn off the motors!"),
        *("Whoa, stop!", "Can the car stop now?"),
    ],
)
def test_english_requests_to_stop_the_car(text):
    assert wants_stop(text)


@pytest.mark.parametrize(
    "text",
    [
        *("Show me how to stop the training job", "How do I stop the car?", "Stop the job"),
        *("Stop the training", "Why did the car stop?", "When does the car stop?"),
        *("How do I release the emergency stop?", "What does the stop button do?"),
        *("Stop the driving server", "How many safety stops did v006 have?"),
        *("What is the stopping distance?", "Which model is in use?"),
        *("Can the car stop by itself?", "Should the car stop at a cliff?", "Stop the video"),
        *("Has the robot ever failed to stop?", "What is an e-stop?", "Don't move the files"),
        *("How do I turn off the motors?", "Is there an emergency?"),
    ],
)
def test_english_questions_about_stopping_do_not_stop_the_car(text):
    assert not wants_stop(text)


def test_the_answer_uses_the_language_of_the_question():
    assert english.language_of("Which model is in use?", "ja") == "en"
    assert english.language_of("Should I approve v006?", "ja") == "en"
    assert english.language_of("Is it safe?", "ja") == "en"
    assert english.language_of("使用中のモデルは？", "en") == "ja"
    assert english.language_of("v006 の gate test の結果は？", "en") == "ja"
    for text in ("Start training", "Deploy v006", "Turn left"):  # 2語でも英語の頼み
        assert english.language_of(text, "ja") == "en"
    assert english.language_of("gate test", "ja") == "ja"
    for screen in ("ja", "en"):  # 短くて決まらない
        assert english.language_of("v006?", screen) == screen


def test_every_fixed_sentence_of_the_chat_has_english():
    have = i18n.catalog("chat")
    used = {chat_module.NO_ANSWER, chat_module.NEAR_NOTE, chat_module.NOT_CONNECTED}
    used.add(chat_module.GUIDE_SOURCE["title"])
    for table in ("STAGE_TEXT", "SIDE_TEXT", "ACTION_TEXT", "JOB_TEXT", "LEVEL_TEXT"):
        used.update(getattr(records, table).values())
    for path in (ui_texts.SRC / "operator_chat").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "say":
                parts = [n for n in ast.walk(node.args[0]) if isinstance(n, ast.Constant)]
                if isinstance(node.args[0], ast.Constant):
                    used.update(n.value for n in parts)
    assert used - set(have) == set()


def test_records_are_written_in_english():
    view = shared_view(catalog(), JOBS)
    with answering_in("en"):
        text = "\n".join(f"{p.title}\n{p.text}" for p in records.record_passages(view))
    assert "Model in use on the Pi: " in text and "avoid right 40% (4/10" in text
    left = {line for line in text.split("\n") if i18n.HAS_JAPANESE.search(line)}
    assert left == set()
    assert i18n.HAS_JAPANESE.search("\n".join(p.text for p in records.record_passages(view)))


@pytest.mark.parametrize(
    "text, topic, words",
    [
        ("Which model is in use on the Pi?", "deployed", "v006"),
        ("Is there anything I should check?", "attention", "check"),
        ("How many driving sessions are there?", "sessions", "driving session"),
        ("Why did v006 fail the gate test?", "gate", "failed"),
        ("What is the pass rate for avoiding right?", "gate", "40%"),
        ("How many interventions did v006 have?", "human", "3 human interventions"),
        ("What is v006 bad at?", "weak", "weakest"),
        ("Is any model approved?", "usable", "approved"),
        ("How did v006 do in the gate test?", "gate", "failed"),
        ("How is v006 doing?", "learning", "samples"),
        ("What body version are we on?", "body", "body version"),
    ],
)
def test_recorded_values_are_answered_in_english(text, topic, words):
    with answering_in("en"):
        found = exact_answer(english.in_japanese(text), shared_view(catalog()))
    assert found.topic == topic and words in found.text
    assert not i18n.HAS_JAPANESE.search(found.text + found.title)


@pytest.mark.parametrize(
    "text",
    [
        *("What does a model need to pass the gate test?", "Compare v005 and v006"),
        *("Should I approve v006?", "Which model should I use?", "What is the gate test?"),
        *("How is the battery measured?", "How many sessions did we record yesterday?"),
        # 記録の値を聞いたと取り違えていた
        *("What does the gate test check?", "What should I look at in the data review window?"),
        *("Which AI model is running this chat?", "Which Gemini model is used?"),
        *("Which model of Raspberry Pi is used?", "How good is a 5 degree steering error?"),
        *("How many frames per second does the camera record?",),
    ],
)
def test_questions_that_need_thought_are_left_to_the_ai(text):
    assert english.in_japanese(text) is None and english.body_topics(text) == []


@pytest.mark.parametrize(
    "text, opened",
    [
        ("How do I send a model to the Pi?", "deploy_push"),
        ("Run the gate test on v006", "gate"),
        ("Train a new model", "train"),
        ("Roll back to the previous model", "deploy_rollback"),
        ("How do I record driving data?", "collector"),
        ("How do I undo a label in the data review window?", "data_viewer"),
        ("Approve v006", ""),
        ("Set v006 to rejected", ""),
    ],
)
def test_requests_open_the_same_screens_as_in_japanese(text, opened):
    with answering_in("en"):
        (proposal,) = propose(english.in_japanese(text), catalog())
    assert proposal.workflow == opened
    assert not i18n.HAS_JAPANESE.search(proposal.label)


def test_every_named_tool_still_exists():
    assert set(english._TOOLS) <= {workflow.id for workflow in english.WORKFLOWS}


def test_state_questions_and_driving_requests_do_not_call_the_ai():
    made, llm = chat()
    for text in ("How much battery is left?", "Is the car connected?", "How far is the obstacle?"):
        reply = made.ask(text)
        assert reply["kind"] == "state" and "cannot be reached" in reply["answer"]
    reply = made.ask("Drive forward a little")
    assert reply["kind"] == "guide" and reply["answer"] == english.GUIDE
    assert made.ask("Stop the car!")["answer"].startswith("Emergency stop sent")
    assert llm.seen == []


@pytest.mark.parametrize("model", [CLOUD, LOCAL])
def test_the_ai_reads_english_sources_and_answers_in_english(model):
    made, llm = chat("It needs a 70% pass rate [1].")
    reply = made.ask("What does a model need to pass the gate test?", model=model)
    system, question = (message.content for message in llm.seen[0])
    assert system == english.PROMPT
    assert question.startswith("# Sources (today is ") and "# 根拠" not in question
    assert "pass rate" in question
    assert reply["answer"] == "It needs a 70% pass rate."


@pytest.mark.parametrize(
    "text",
    [
        *("Turn on the camera", "Turn off the gate test", "Look into why v006 failed"),
        *("Go over the results of v006", "Come back to the overview", "Steer angle range?"),
        *("Drive motor specs?", "Move on to the next question", "Look at the gate test results"),
    ],
)
def test_phrases_that_only_start_like_driving_are_not_sent_to_the_robot(text):
    assert not english.for_the_robot(text)


@pytest.mark.parametrize("text", ["Turn left", "Look around", "Follow me", "Turn the camera left"])
def test_short_driving_requests_are_sent_to_the_robot(text):
    assert english.for_the_robot(text)


def test_the_emergency_stop_is_not_mixed_up_with_standing_still():
    assert english.body_topics("Is the emergency stop on?") == ["emergency"]
    assert english.body_topics("Is the car moving right now?") == ["mode"]
    assert english.body_topics("How's the car doing?") == ["summary"]


def test_how_far_the_camera_turns_is_not_the_distance_ahead():
    assert english.body_topics("How far can the camera pan left and right?") == []
    assert english.body_topics("How far is the nearest obstacle?") == ["distance"]


def test_a_number_written_as_a_word_is_checked_too():
    made, _ = chat("The warranty period of the car is five years.")
    notes = "\n".join(made.ask("What is the warranty period of the car?", model=LOCAL)["notes"])
    assert "five years" in notes
    assert english.unsupported_amounts("It keeps 3 days.", "kept for three days") == []
    assert english.unsupported_amounts("One of them stops.", "") == []


def test_there_is_does_not_point_to_an_earlier_message():
    with answering_in("en"):
        assert not chat_module._follows("How many recorded sessions are there?")
        assert chat_module._follows("How many frames are in that one?")


def test_sources_match_the_answer():
    """PC の中の AI が別の番号を付けても、答えの元になった根拠を見せる"""
    made, _ = chat("Open the running job and press “Stop” [1].")
    question = "How do I stop a running job?"
    (source,) = made.ask(question, model=LOCAL)["sources"]
    assert source["title"].startswith("Manual › ") and source["href"]
    made, _ = chat(f"{NOT_SAID} [1]")
    assert made.ask("What color is the box it came in?", model=LOCAL)["sources"] == []
    # Gemini の番号は変えない
    made, _ = chat("Open the running job and press “Stop” [1].")
    assert made.ask(question, model=CLOUD)["sources"][0]["title"] == "Records: Overview"


def query_json(table, columns, filters, aggregate, record=True):
    filters = [{"column": c, "value": v} for c, v in filters]
    keys = (RECORD, TABLE, COLUMNS, FILTERS, AGGREGATE)
    return json.dumps(dict(zip(keys, (record, table, columns, filters, aggregate), strict=True)))


@pytest.mark.parametrize(
    "question, picked, words",
    [
        (
            "How many validation samples does v006 have?",
            ("Models", ["validation samples"], [("version", "v006")], "value"),
            "Models (version v006) – validation samples: ",
        ),
        (
            "How many avoiding right cases passed?",
            ("Gate test", ["passed cases"], [("movement", "avoid right")], "value"),
            "Gate test (movement avoid right) – passed cases: 4.",
        ),
    ],
)
def test_recorded_numbers_are_computed_in_english(question, picked, words):
    query = Replies(query_json(*picked))
    made, llm = chat(query=lambda choice: query)
    reply = made.ask(question, model=LOCAL)
    assert reply["kind"] == "record" and words in reply["answer"]
    assert query.seen[0][0].content == query_english.query_prompt()
    assert not i18n.HAS_JAPANESE.search(reply["answer"] + reply["sources"][0]["title"])
    assert llm.seen == []


@pytest.mark.parametrize(
    "question, picked",
    [
        # 質問にない版（外すと、どの行か分からない）、質問にない欄、表にない名前、記録でない質問
        ("How many samples?", ("Models", ["total samples"], [("version", "v006")], "value")),
        ("How many epochs in v006?", ("Models", ["safety stops"], [("version", "v006")], "value")),
        ("How many epochs in v006?", ("Nowhere", ["epochs"], [("version", "v006")], "value")),
        ("How many epochs in v006?", ("Models", ["epochs"], [], "value", False)),
    ],
)
def test_a_query_that_does_not_come_from_the_question_is_not_used(question, picked):
    assert query_english.read_query(query_json(*picked), question) is None


def test_a_version_copied_from_the_instructions_is_not_a_condition():
    """NeuraCPU は、質問にない v006 を条件に足すことがある"""
    when, copied = ("date and time", "November 15"), ("version", "v006")
    runs = query_json("Recorded runs", ["number of runs"], [when, copied], "value")
    query = query_english.read_query(runs, "How many runs were there on Nov 15?")
    assert query == ("走行記録", [("日時", "11月15日")], "行の数", [])
    for day, asked in (("Nov 1", "Nov 15"), ("January 5", "Nov 5")):
        runs = query_json("Recorded runs", [], [("date and time", day)], "number of rows")
        assert query_english.read_query(runs, f"How many runs were there on {asked}?") is None


@pytest.mark.parametrize(
    "asked, picked, answer",
    [
        (  # 誤差は大きいほど悪い
            "What's the worst steering error in cross-validation?",
            ("Cross-validation", ["steering error"], [], "smallest"),
            ("交差検証", [], "欄の最大", ["舵角の誤差"]),
        ),
        (
            "What's the best steering error in cross-validation?",
            ("Cross-validation", ["steering error"], [], "largest"),
            ("交差検証", [], "欄の最小", ["舵角の誤差"]),
        ),
        (
            "How many straight cases passed?",
            ("Gate test", ["passed cases"], [("movement", "avoid straight")], "value"),
            ("ゲート試験", [("動き", "まっすぐ")], "欄の値", ["合格した数"]),
        ),
        (  # 日付を版の欄にも入れたもの
            "How many runs did we do on 29 December?",
            (
                "Recorded runs",
                ["runs on the Pi"],
                [("date and time", "29 December"), ("version", "29 December")],
                "value",
            ),
            ("走行記録", [("日時", "12月29日")], "行の数", []),
        ),
    ],
)
def test_small_slips_of_the_query_are_corrected_from_the_question(asked, picked, answer):
    assert query_english.read_query(query_json(*picked), asked) == answer


def test_times_are_given_to_the_model_in_24_hours():
    asked = "In the run at 4:23 pm, or 12:05 a.m., or 15:30 and 3:10 after"
    assert query_english.in_24_hours(asked) == (
        "In the run at 16:23, or 0:05, or 15:30 and 3:10 after"
    )


def test_a_day_before_the_month_is_not_dropped_by_the_rules():
    assert english.in_japanese("How many runs did we do on 29 December?") is None
    assert english.in_japanese("How many runs were there on the 3rd of Nov?") is None


def test_an_example_in_the_specification_does_not_support_an_amount():
    support = 'Statements not in the documents ("the warranty is one year"). It weighs 2 kg.'
    assert english.unsupported_amounts("The warranty is one year.", support) == ["one year"]
    assert english.unsupported_amounts("It weighs 2 kg.", support) == []


def test_dates_and_times_in_english_become_the_form_the_records_use():
    when = query_english._japanese_when
    assert when("November 15 17:29") == "11月15日 17:29"
    assert when("15th of Nov, 2026 5:29 pm") == "2026年11月15日 17:29"
    assert when("12:05 am") == "0:05" and when("2026-11-15") == "2026-11-15"


def test_how_to_questions_do_not_wait_for_a_query():
    for text in (
        "What does a model need to pass the gate test?",
        "How do I see the pass rate?",
        "Why did the run stop?",
        "Which window shows the sessions?",
    ):
        assert not query_english.may_ask_records(text), text
    for text, _ in english_questions.RECORDS["dev"]:
        assert query_english.may_ask_records(text), text


def test_the_query_examples_do_not_copy_the_measured_questions():
    asked = [q for part in english_questions.RECORDS.values() for q, _ in part]
    assert len(asked) == len(set(asked)) == 72
    assert not [q for q in asked if q in query_english.query_prompt()]


def test_every_table_and_column_has_its_own_english_name():
    assert len(query_english.table_names()) == len(TABLES)
    assert len(query_english.column_names()) == len(COLUMN_LABELS)


def test_doubtful_names_and_numbers_are_noted_in_english():
    made, _ = chat("Run `src.magic.tool` 98765 times.")
    notes = "\n".join(made.ask("What does a model need to pass the gate test?")["notes"])
    assert "src.magic.tool" in notes and "98765" in notes
    assert not i18n.HAS_JAPANESE.search(notes)
    # 普通の英単語は、根拠になくても注意しない
    assert english.ungrounded_names("You could happily press “Save” now.", "Save") == []


def test_a_question_sent_back_to_the_robot_is_asked_again():
    made, llm = chat(english.GUIDE, "Open the model page.")
    assert made.ask("What does a model need to pass the gate test?")["answer"] == (
        "Open the model page."
    )
    assert llm.seen[1][-1].content == english.ANSWER_HERE


NOT_SAID = "The records and documents do not say."


def test_an_answer_of_not_written_is_checked_once_more():
    made, llm = chat(NOT_SAID, "Press “Stop” on the job's page.")
    reply = made.ask("Show me how to stop the training job")
    assert reply["answer"] == "Press “Stop” on the job's page."
    again = llm.seen[1][-1].content
    assert "To stop a job that is running" in again and len(again) < len(llm.seen[0][-1].content)
    number = again.split("[")[1].split("]")[0]
    assert f"[{number}] Manual" in llm.seen[0][1].content  # 根拠の番号は変わらない

    made, llm = chat(NOT_SAID, NOT_SAID)  # 本当にない時は、そのまま伝える
    assert made.ask("What color is the box it came in?")["answer"] == NOT_SAID
    assert len(llm.seen) == 2


def test_the_ai_on_this_computer_is_not_asked_twice():
    made, llm = chat(NOT_SAID)
    made.ask("Show me how to stop the training job", model=LOCAL)
    assert len(llm.seen) == 1


def test_a_command_without_its_middle_arguments_is_not_doubted():
    support = "uv run python -m src.e2e.deploy.pi --host pi@<host> pull-runs"
    command = "`uv run python -m src.e2e.deploy.pi pull-runs`"
    assert english.ungrounded_names(f"Run {command}.", support) == []
    assert english.ungrounded_names("Run `uv run python -m src.magic`.", support)


def test_plans_are_not_read_in_english():
    docs = ProjectDocs(ENGLISH_DOCUMENTS, english=True)
    assert docs.search("gate test", 1)
    titles = [passage.title for passage in docs._ranker.passages]
    assert not [t for t in titles if any(word in t for word in ENGLISH_NOT_SPECIFICATION)]
    spec = dict(ENGLISH_DOCUMENTS)["Autonomous driving and training"].read_text(encoding="utf-8")
    assert all(word in spec for word in ENGLISH_NOT_SPECIFICATION)


@pytest.mark.parametrize(
    "question, words",
    [
        ("How do I undo a label in the data review window?", "Ctrl+Z"),
        ("How do I stop a running job?", "To stop a job that is running"),
        ("What does a model need to pass the gate test?", "pass rate"),
    ],
)
def test_english_documents_are_found(question, words):
    found = ProjectDocs(ENGLISH_DOCUMENTS, english=True).search(question, 5)
    assert any(words in passage.text for passage in found)


def test_japanese_sentences_are_unchanged():
    assert say("走行記録: {0} 回", 3) == "走行記録: 3 回"
    with answering_in("en"):
        assert say("走行記録: {0} 回", 3) == "Recorded runs: 3"
        assert stopped_reply({"ok": True, "stopped_jobs": ["a"]})["answer"].endswith(
            "1 driving job was stopped too."
        )
