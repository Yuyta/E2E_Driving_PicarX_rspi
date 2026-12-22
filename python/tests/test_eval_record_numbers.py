"""統合チャットの記録の数字の評価（chat_eval/record_numbers.py）の採点。LLM は呼ばない"""

from src.chat_eval.record_numbers import CASES, HELDOUT, numbers, score
from src.operator_chat.query import query_prompt


def test_versions_dates_and_citations_are_not_numbers():
    text = "v006の検証は1,074サンプル[2]。2026年11月15日 17:29、auto_8sessionsの誤差は11.24°"
    assert numbers(text) == ["1074", "11.24"]
    assert numbers("b2 の車体、20261113_001948 は 2226 フレーム") == ["2226"]


def test_answers_are_sorted_by_how_they_went_wrong():
    evidence = "左 97%（38/39、基準 70% 以上）、右 42%（28/67）"
    assert score("基準は70%です", ["70%"], evidence) == "ok"
    assert score("70 パーセントです", ["70%"], evidence) == "ok"
    assert score("基準は42%です", ["70%"], evidence) == "other_value"  # 根拠の別の数
    assert score("基準は75%です", ["70%"], evidence) == "miscopied"  # 根拠にない数
    assert score("記録からは分かりません", ["70%"], evidence) == "no_number"
    assert score("39回中38回です", ["39", "38"], evidence) == "ok"
    assert score("39回です", ["39", "38"], evidence) == "other_value"  # 片方しか書いていない


def test_every_question_is_asked_once():
    texts = [text for text, _ in CASES + HELDOUT]
    assert len(texts) == len(set(texts)) == 40


def test_the_query_examples_do_not_copy_the_questions():
    """問い合わせの指示の例に、測る質問を写さない"""
    prompt = query_prompt()
    assert not [text for text, _ in CASES + HELDOUT if text in prompt]
