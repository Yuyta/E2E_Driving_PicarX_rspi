"""統合チャットの英語（src/operator_chat/english.py、language.py、stop.py）"""

import ast

import pytest
import ui_texts
from langchain_core.messages import AIMessage

from src import i18n
from src.facts.docs import ENGLISH_DOCUMENTS, ENGLISH_NOT_SPECIFICATION, ProjectDocs
from src.facts.shared_view import shared_view
from src.operator_chat import chat as chat_module
from src.operator_chat import english, records
from src.operator_chat.chat import CLOUD, LOCAL, OperatorChat
from src.operator_chat.exact import exact_answer
from src.operator_chat.language import answering_in, say
from src.operator_chat.proposals import propose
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


def chat(*replies, status=None):
    llm = Replies(*replies)
    made = OperatorChat(
        catalog,
        lambda: JOBS,
        lambda: status,
        lambda: {"ok": True, "stopped_jobs": []},
        make_llm=lambda choice: llm,
        make_query_llm=lambda choice: pytest.fail("英語の質問では使わない"),
    )
    return made, llm


@pytest.mark.parametrize(
    "text",
    [
        *("stop", "Stop!", "STOP NOW", "Please stop", "Stop the car!", "Can you stop the car?"),
        *("stop it", "halt", "emergency stop", "Make the car stop", "The car won't stop!"),
        *("Stop driving", "stop moving", "Stop the car and the training job", "No, stop!"),
        *("It isn't stopping, stop the robot", "Hey robot, stop"),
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
