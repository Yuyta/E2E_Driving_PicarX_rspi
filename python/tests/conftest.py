import os

# 利用者の資格情報の保管庫（Windows 資格情報マネージャー）を、テストで読み書きしない。
# src.config が読み込まれる前に決める
os.environ["PICARX_SECRET_STORE"] = "off"

import pytest  # noqa: E402

import src.i18n as i18n  # noqa: E402

# 読み込んだ時に言葉が決まる語（表の列名など）も、利用者が選んだ言葉にしない
i18n._language = i18n.JAPANESE

import src.agents.place_talk as place_talk  # noqa: E402
import src.local_settings as local_settings  # noqa: E402
import src.memory.store as memory_store  # noqa: E402
from src.e2e.places.graph import PLACES_ENV  # noqa: E402
from src.e2e.registry.stages import DEPLOYMENTS_ENV  # noqa: E402
from src.memory.store import MEMORY_DB_ENV  # noqa: E402
from src.metrics.turn_timing import TIMINGS_ENV  # noqa: E402


@pytest.fixture(autouse=True)
def keep_test_data_out_of_the_data_directory(tmp_path, monkeypatch):
    """テストの会話と応答時間を、利用者の記憶と記録に混ぜない"""
    monkeypatch.setenv(TIMINGS_ENV, str(tmp_path / "timings.jsonl"))
    monkeypatch.setenv(MEMORY_DB_ENV, str(tmp_path / "memory.db"))
    monkeypatch.setenv(DEPLOYMENTS_ENV, str(tmp_path / "deployments.jsonl"))
    # 利用者が選んだ画面の言葉に、テストの結果を左右させない
    monkeypatch.setattr(i18n, "CHOICE", tmp_path / "ui_language.txt")
    monkeypatch.setattr(i18n, "_language", None)
    # 返事の確かめで、PC の中の AI（Ollama）を呼ばない。呼ぶテストは偽の AI に替えて有効にする
    monkeypatch.setenv("PICARX_MODEL_CHECK", "0")
    # アプリ全体で共有する記憶は最初に開いた DB を使い続けるので、テストごとに開き直す
    monkeypatch.setattr(memory_store, "_default_store", None)
    # 教えた場所も同じ（家の間取りは個人の情報なので、テストから読み書きしない）
    monkeypatch.setenv(PLACES_ENV, str(tmp_path / "places.json"))
    monkeypatch.setattr(place_talk, "_shared", None)
    # 直近の発言の埋め込みも共有なので、前のテストの偽のベクトルを使わないよう空にする
    import src.agents.window_meaning as window_meaning

    window_meaning._recent.clear()
    # 1つの判定器も共有。偽の埋め込みで作った例文としきい値を、データの置き場に書かない
    import src.agents.intent_judge as intent_judge

    monkeypatch.setattr(intent_judge, "shared_intent", intent_judge.IntentJudge(tmp_path / "i.npz"))
    token = intent_judge._turn_sure.set(None)
    yield
    intent_judge._turn_sure.reset(token)


@pytest.fixture(autouse=True)
def keep_tests_off_the_local_settings(tmp_path, monkeypatch):
    """設定の画面のテストが、利用者の python/.env を書き換えないように。

    利用者の接続先などにも頼らない。設定の画面で読み直した `settings` は、テストの後に戻す
    """
    from src.config import settings

    monkeypatch.setattr(local_settings, "DOTENV_PATH", tmp_path / "settings.env")
    monkeypatch.setattr(local_settings, "_STARTUP_ENV", {})
    for key in [*local_settings.SPECS_BY_KEY, local_settings.LOADED_ENV]:
        monkeypatch.delenv(key, raising=False)
    saved = {name: getattr(settings, name) for name in type(settings).model_fields}
    yield
    for name, value in saved.items():
        setattr(settings, name, value)
