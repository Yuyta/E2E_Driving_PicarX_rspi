import os
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from src import local_settings

# python/.env と資格情報の保管庫（API キー）を環境変数へ読み込む。
# 値は Control Center の「設定」で変える
local_settings.load()


class ModelPreset(str, Enum):
    """利用可能なLLMモデルプリセット"""

    GEMINI_FLASH = "gemini-3.8-flash"  # 無料枠は1日20回しかない
    GEMINI_FLASH_LITE = "gemini-3.5-flash-lite"  # デフォルト: 低遅延・低コスト
    GEMINI_PRO = "gemini-3.1-pro-preview"  # 高度な推論・複雑な計画
    OLLAMA_LOCAL = (
        "ollama/qwen3.5:4b-text"  # ローカルLLM (完全オフライン)。PC の CPU で実測して選定
    )
    # CPU だけで動く NeuraCPU。手元の資料と Web の検索を、発言ごとに AI が自分で選ぶ
    NEURACPU = "neuracpu/qwen2.5-3b"


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# NeuraCPU は別のリポジトリ。既定は PiCarX の隣のフォルダ（例: Dev/PiCarX と Dev/NeuraCPU）
NEURACPU_DEFAULT_ROOT = PROJECT_ROOT.parent / "NeuraCPU"
# 会話で調べる資料と検索の設定（チャンク・しきい値）。PiCar-X が持ち、NeuraCPU の起動時に渡す
NEURACPU_DEFAULT_PROFILE = PROJECT_ROOT / "python" / "configs" / "knowledge_search.toml"


def _paths_from_env(name: str, default) -> tuple:
    value = os.getenv(name, "")
    return tuple(Path(p) for p in value.split(";") if p.strip()) if value else tuple(default)


class Settings(BaseModel):
    """アプリケーション設定"""

    # LLM設定
    default_model: ModelPreset = Field(
        # Flash は無料枠が1日20回で、数ターンで尽きる（2026-11-06、利用者の判断）
        default=ModelPreset.GEMINI_FLASH_LITE,
        description="デフォルトのLLMモデル",
    )
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    # localhost だと Windows では IPv6 を先に試し、接続のたびに約2秒待たされた（2026-11-23 実測）
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )

    # NeuraCPU（資料と Web の検索）。検索の処理は NeuraCPU の仮想環境で別のプロセスとして動かす
    neuracpu_root: Path = Field(
        default_factory=lambda: Path(os.getenv("NEURACPU_ROOT", str(NEURACPU_DEFAULT_ROOT)))
    )
    # 判断と回答に使う Ollama のモデル。NeuraCPU の Qwen2.5-3B Q4_K_M を、最初に使う時に
    # NeuraCPU の登録コマンドで Ollama へ登録する（ダウンロードはしない）。
    # qwen3.5:4b-text より読み込み・生成が速く、途中まで巻き戻せるので読み直しが少ない
    neuracpu_model: str = Field(
        default_factory=lambda: os.getenv("NEURACPU_MODEL", "neuracpu-qwen2.5-3b")
    )
    # 一般知識と会話の答えに使うモデル。カメラの画像認識と同じ qwen3.5:4b にする。
    # 文字専用の qwen3.5:4b-text は同じ重みを使うため、Ollama は画像認識と交互に使うたびに
    # 読み込み直していた（約6秒、2026-11-25 のログで確認）。1つにするとメモリも約2.7GB減る
    neuracpu_knowledge_model: str = Field(
        default_factory=lambda: os.getenv("NEURACPU_KNOWLEDGE_MODEL", "qwen3.5:4b")
    )
    # 判断と回答のモデル（NEURACPU_MODEL）の元になる、NeuraCPU のモデル一覧のキー。
    # モデルがなければ NeuraCPU の登録コマンド（python -m neuracpu ollama-register）で
    # このキーの GGUF を登録する。GGUF のパスは持たない
    neuracpu_model_key: str = Field(
        default_factory=lambda: os.getenv("NEURACPU_MODEL_KEY", "qwen-3b")
    )
    neuracpu_port: int = Field(default_factory=lambda: int(os.getenv("NEURACPU_PORT", "18765")))
    # すでに動いている NeuraCPU の検索サーバーの URL（例: http://127.0.0.1:18765）。
    # 空なら NEURACPU_ROOT の NeuraCPU を必要な時に起動する。この PC の中（127.0.0.1）だけを使える
    neuracpu_url: str = Field(default_factory=lambda: os.getenv("NEURACPU_URL", ""))
    neuracpu_profile: Path = Field(
        default_factory=lambda: Path(os.getenv("NEURACPU_PROFILE", str(NEURACPU_DEFAULT_PROFILE)))
    )
    # 調べる資料を置き換える時だけ使う（; 区切り）。空ならプロファイルの sources
    neuracpu_sources: tuple = Field(default_factory=lambda: _paths_from_env("NEURACPU_SOURCES", ()))

    # Raspberry Pi (Rust APIサーバー) 接続設定
    robot_base_url: str = Field(
        default_factory=lambda: os.getenv("ROBOT_BASE_URL", "http://raspberrypi.local:8080")
    )
    robot_api_token: str = Field(default_factory=lambda: os.getenv("ROBOT_API_TOKEN", ""))
    request_timeout_sec: float = Field(default=5.0)

    # トークン節約設定
    enable_sensor_diff_filter: bool = Field(
        default=True, description="センサー値の変化が小さい場合にプロンプトから除外してトークン節約"
    )
    sensor_diff_threshold_cm: float = Field(default=2.0, description="距離センサーの変化閾値(cm)")
    max_history_turns: int = Field(default=10, description="要約を実行する最大会話ターン数")


settings = Settings()


def reload_settings() -> Settings:
    """設定の画面で値を変えた後に、環境変数から読み直す（`settings` を使う所はそのまま）"""
    fresh = Settings()
    for name in Settings.model_fields:
        setattr(settings, name, getattr(fresh, name))
    return settings
