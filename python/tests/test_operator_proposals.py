"""統合チャット v1 の提案（src/operator_chat/proposals.py）: 画面を開くだけで、何も実行しない"""

import pytest

from src.operator_chat import proposal_cases as cases
from src.operator_chat.chat import CLOUD, GUIDE, LOCAL
from src.operator_chat.proposals import missing_version_answer, note_for_llm, propose
from src.workflows import WORKFLOWS
from tests.test_operator_chat import make

CATALOG = {
    "models": [
        {"version": "v005", "stage": "archived"},
        {"version": "v006", "stage": "approved"},
        {"version": "v007", "stage": "candidate"},
    ],
    "summary": {"deployed": {"version": "v006"}},
}


def matches(expect, got) -> bool:
    kind, first, second = expect
    if len(got) != 1 or got[0].kind != kind:
        return False
    if kind == "stage":
        return got[0].version == first and got[0].stage == second
    want = "models/v006" if second == "DEPLOYED" else second
    return got[0].workflow == first and (want is None or want in got[0].args)


@pytest.mark.parametrize(
    "text, expect", cases.REQUESTS + cases.HELDOUT_REQUESTS, ids=lambda x: str(x)[:20]
)
def test_a_request_opens_the_right_screen(text, expect):
    assert matches(expect, propose(text, CATALOG))


@pytest.mark.parametrize("text", cases.QUESTIONS + cases.HELDOUT_QUESTIONS)
def test_a_question_about_the_records_gets_no_button(text):
    assert propose(text, CATALOG) == []


def test_the_tools_in_the_cases_exist():
    ids = {w.id for w in WORKFLOWS}
    every = cases.REQUESTS + cases.HELDOUT_REQUESTS
    for _, expect in every + cases.PARAPHRASE_REQUESTS + cases.PARAPHRASE_HELDOUT:
        if expect[0] == "launch":
            assert expect[1] in ids


def test_training_makes_the_next_version():
    (proposal,) = propose("新しいモデルを学習させたい", CATALOG)
    assert "models/v008" in proposal.args


def test_a_version_that_does_not_exist_is_not_put_in():
    (proposal,) = propose("v099 をゲート試験にかけて", CATALOG)
    assert "v099" not in proposal.args


def test_the_decision_is_left_to_the_user():
    """「採用した方がいい？」は判断を聞いている。ボタンで決めさせない"""
    assert propose("v007 を有効にした方がいい？", CATALOG) == []


def test_the_model_is_told_the_button_but_not_the_paths():
    (proposal,) = propose("v007 をゲート試験にかけて", CATALOG)
    note = note_for_llm([proposal])
    assert "ゲート試験" in note and "models/" not in note


def test_a_request_gets_the_button_without_the_model():
    operator, models, stops = make()
    reply = operator.ask("v006 をゲート試験にかけて")
    (proposal,) = reply["proposals"]
    assert proposal["kind"] == "launch" and proposal["workflow"] == "gate"
    assert proposal["args"] == "--model_dir models/v006"
    assert "ゲート試験" in reply["answer"]
    assert not models["gemini"].calls and stops == []


def test_a_how_to_question_is_answered_with_the_button():
    operator, models, stops = make(reply="ゲート試験の起動の画面で行います [1]。")
    reply = operator.ask("v006 のゲート試験を実行するには？")
    (proposal,) = reply["proposals"]
    assert proposal["workflow"] == "gate"
    # 手順書の抜粋には元から例のパスがあるので、ボタンの説明の部分だけを見る
    prompt = models["gemini"].prompt()
    buttons = prompt.split("# この返事の下に画面が付けるボタン")[1].split("# 質問")[0]
    assert "ゲート試験" in buttons and "models/" not in buttons
    assert stops == []


def test_a_plain_question_has_no_button():
    operator, _, _ = make()
    assert "proposals" not in operator.ask("v006 の試験の結果は？")


def test_a_guide_that_contradicts_the_button_is_replaced():
    """PC の中の AI が「ゲート試験にかけて」を車を動かす頼みと取り違えた（2026-12-18）"""
    operator, _, _ = make(reply=GUIDE)
    reply = operator.ask("ゲート試験を実行するには？")
    assert GUIDE not in reply["answer"] and "ゲート試験" in reply["answer"]
    assert reply["proposals"]


def test_a_button_only_reply_is_not_given_to_the_model_later():
    """決まった文（「理由を書いてから、保存を押して」）を、次の答えに混ぜた（2026-12-18）"""
    from src.operator_chat.history import messages

    operator, _, _ = make()
    first = operator.ask("v006 を有効にして")
    assert first["kind"] == "proposal"
    chat = {"turns": [{"question": "v006 を有効にして", "reply": first}]}
    assert messages(chat) == []


@pytest.mark.parametrize("text, expect", cases.PARAPHRASE_REQUESTS, ids=lambda x: str(x)[:20])
def test_a_paraphrased_request_opens_the_right_screen(text, expect):
    """画面の名前を使わない頼み（2026-12-18。直す前は 2/20）"""
    assert matches(expect, propose(text, CATALOG))


def test_the_paraphrase_heldout_set_stays_at_its_measured_level():
    """直すのに使わなかった組。測った値（9/10。「v006 は採らない」は頼みの形でない）を下回らない"""
    hits = sum(matches(e, propose(t, CATALOG)) for t, e in cases.PARAPHRASE_HELDOUT)
    assert hits >= 9


@pytest.mark.parametrize("text", cases.PARAPHRASE_QUESTIONS)
def test_a_question_with_the_same_words_gets_no_button(text):
    assert propose(text, CATALOG) == []


@pytest.mark.parametrize("text", ["ゲート試験の内訳を教えて", "交差検証の結果をモデルごとに比べて"])
def test_asking_the_chat_to_tell_or_compare_gets_no_button(text):
    assert propose(text, CATALOG) == []


def test_a_request_gets_the_button_before_a_record_value():
    """「v006 を使うことにする」に、使用中の版を答えた（2026-12-18）"""
    operator, _, _ = make()
    reply = operator.ask("v006 を使うことにする")
    assert reply["kind"] == "proposal" and reply["proposals"][0]["stage"] == "approved"


@pytest.mark.parametrize(
    "text", ["v099 を廃止にしたい", "v099 を却下して", "v098 を候補に戻したい"]
)
def test_a_missing_version_is_named_instead_of_asking_the_llm(text):
    operator, models, _ = make()
    reply = operator.ask(text)
    assert "記録にない" in reply["answer"] and "v006" in reply["answer"]
    assert "proposals" not in reply
    assert models[CLOUD].calls == [] and models[LOCAL].calls == []


@pytest.mark.parametrize(
    "text",
    [
        "v006 を廃止にしたい",
        "v099 はなぜ却下された？",
        "v099 をゲート試験にかけて",
        "v099 の結果は？",
    ]
    + list(cases.QUESTIONS),
)
def test_only_a_request_to_change_a_missing_version_is_answered(text):
    assert missing_version_answer(text, CATALOG) is None
