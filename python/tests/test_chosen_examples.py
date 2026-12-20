"""段4: 今の発言に近い例文を、決まりの文の代わりに Gemini の指示に入れる（chosen_examples.py）"""

import pytest

from src.agents import chosen_examples, graph, intent_judge
from src.agents.intent_examples import LABELS
from src.agents.window_guide import GUIDE


@pytest.fixture
def ready(monkeypatch):
    """文字の判定ができていて、検索サーバーはない（文字の重なりで選ぶ）"""
    monkeypatch.setattr(intent_judge, "_char_ready", lambda: True)

    def no_server():
        raise ConnectionError("no server")

    monkeypatch.setattr("src.neuracpu.client.shared_client", no_server)
    monkeypatch.setattr(graph, "profile_sections", lambda: {graph.SCREEN_SECTION: "画面の説明"})


def test_every_kind_has_a_way_to_respond():
    assert set(chosen_examples.RESPONSES) == set(LABELS)


def test_near_examples_are_chosen_by_their_words(ready):
    rows = chosen_examples.chosen("明後日の天気は？")
    assert len(rows) == chosen_examples.COUNT
    assert rows[0][1] == "live"
    # 同じ文の例文は、その種類の答えをそのまま教えるので選ばない
    assert all(
        example != "明日の天気は？" for example, _ in chosen_examples.chosen("明日の天気は？")
    )


def test_the_examples_replace_the_added_rules(ready):
    prompt = graph.router_prompt("明後日の天気は？")
    assert "「明日の天気は？」→ 今の情報は調べる手段がない" in prompt
    assert "一般の知識（乗り物" not in prompt  # 決まりの文は入れない
    assert "それは分かりません" in prompt  # 開発の予定の決まりは残す
    # 担当外の例が選ばれた時は、案内の言葉をそのまま教える
    assert f"返事は「{GUIDE}」だけ" in graph.router_prompt("学習したモデルの一覧を見たい")


def test_the_rules_come_back_when_examples_cannot_be_chosen(ready, monkeypatch):
    rules = graph.router_prompt()
    assert "一般の知識（乗り物" in rules
    monkeypatch.setenv(chosen_examples.ENV, "0")
    assert graph.router_prompt("明後日の天気は？") == rules
    monkeypatch.delenv(chosen_examples.ENV)
    monkeypatch.setattr(intent_judge, "_char_ready", lambda: False)  # 判定の準備中
    assert graph.router_prompt("明後日の天気は？") == rules
