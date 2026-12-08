"""PiCar-X の検索プロファイル（configs/knowledge_search.toml）を読む。

プロファイルには、会話で調べる資料（sources）と、NeuraCPU の検索サーバーへ渡す設定（[search]）を
書く。チャンクの長さや「資料に答えがあるか」のしきい値は PiCar-X の資料で決めた値なので、
NeuraCPU のソースの定数ではなく、ここから明示して渡す（NEURACPU_INTEGRATION_PLAN.md の手順2）。

[search] の項目の意味と検査は NeuraCPU が受け持つ。ここでは形（値が文字・数・真偽か）だけを見て、
NeuraCPU の --profile に渡す TOML を書き出す。未対応の項目は NeuraCPU が起動時に断る。
"""

import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from src.config import NEURACPU_DEFAULT_PROFILE as DEFAULT_PROFILE
from src.config import PROJECT_ROOT

Scalar = Union[str, int, float, bool]


class ProfileError(ValueError):
    """検索プロファイルが読めない・形が正しくない"""


@dataclass(frozen=True)
class SearchProfile:
    path: Path
    sources: Tuple[Path, ...] = ()
    # NeuraCPU の検索サーバーへ渡す設定（書いた順のまま）
    search: Dict[str, Scalar] = field(default_factory=dict)


def load_profile(path: Path = DEFAULT_PROFILE, base: Optional[Path] = None) -> SearchProfile:
    """プロファイルを読む。資料の相対パスは base（既定は PiCarX のフォルダ）から解決する"""
    path = Path(path)
    base = PROJECT_ROOT if base is None else Path(base)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except OSError as error:
        raise ProfileError(f"検索プロファイルを開けません: {path}（{error}）") from error
    except tomllib.TOMLDecodeError as error:
        raise ProfileError(
            f"検索プロファイルの書き方が正しくありません: {path}（{error}）"
        ) from error

    unknown = set(data) - {"sources", "search"}
    if unknown:
        raise ProfileError(
            f"検索プロファイルの知らない項目: {', '.join(sorted(unknown))}（{path}）"
        )

    sources = data.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(s, str) and s.strip() for s in sources):
        raise ProfileError(f"sources は資料のパスの並びで書いてください（{path}）")

    search = data.get("search", {})
    if not isinstance(search, dict):
        raise ProfileError(f"[search] は表で書いてください（{path}）")
    for key, value in search.items():
        if not isinstance(value, (str, int, float, bool)):
            raise ProfileError(
                f"[search] の {key} は文字・数・true/false で書いてください（{path}）"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ProfileError(f"[search] の {key} は有限の数で書いてください（{path}）")

    return SearchProfile(
        path=path,
        sources=tuple(_resolve(base, s) for s in sources),
        search=dict(search),
    )


def _resolve(base: Path, value: str) -> Path:
    source = Path(value.strip())
    return source if source.is_absolute() else base / source


def _toml_value(value: Scalar) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)  # 11.0 のように小数点を残す（TOML で浮動小数のまま読まれる）
    if isinstance(value, int):
        return str(value)
    return json.dumps(value, ensure_ascii=False)  # JSON の文字列は TOML の基本文字列として読める


def server_profile_text(profile: SearchProfile) -> str:
    """NeuraCPU の --profile に渡す TOML（[search] の中身だけ）"""
    lines = [
        "# PiCar-X が起動の時に書き出す。元は " + str(profile.path).replace("\\", "/"),
        "# ここを直さず、元のファイルの [search] を直す",
    ]
    lines += [f"{key} = {_toml_value(value)}" for key, value in profile.search.items()]
    return "\n".join(lines) + "\n"


def write_server_profile(profile: SearchProfile, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(server_profile_text(profile), encoding="utf-8")
    return path
