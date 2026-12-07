"""NeuraCPU の検索サーバーを HTTP で呼ぶ。

NeuraCPU との約束は HTTP の形だけ（GET /health と POST /search、127.0.0.1 のみ）。
NeuraCPU のモジュールは読まない。検索サーバーの起動は launcher.py が受け持つ。

- SearchClient: HTTP の要求と応答だけを扱う。起動もファイルの場所も知らない
- NeuraCPUClient: 会話の Agent が使う入口。必要なら起動してから検索し、失敗を理由別に返す
- shared_client(): 設定から NeuraCPUClient を1つ作る。NEURACPU_URL があれば起動せず接続だけする
"""

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import httpx

from src.config import settings
from src.local_settings import is_loopback_url
from src.neuracpu.errors import (
    INCOMPATIBLE,
    NOT_CONFIGURED,
    SERVER_ERROR,
    START_FAILED,
    TIMEOUT,
    UNAVAILABLE,
    SearchServiceError,
)
from src.neuracpu.launcher import LocalLauncher

# 読める /health の API の版（major）。古い NeuraCPU は版を返さないので 1 とみなす
API_MAJOR = 1
# 初回は埋め込みモデルの読み込みと資料の索引作りがあるので長めに待つ
START_TIMEOUT_SEC = 120.0
SEARCH_TIMEOUT_SEC = 15.0
HEALTH_TIMEOUT_SEC = 1.0
START_POLL_SEC = 0.5


@dataclass
class Source:
    title: str
    text: str
    source: str = ""
    locator: str = ""
    url: str = ""


@dataclass
class SearchResult:
    ok: bool
    kind: str
    provider: str = ""
    sources: List[Source] = field(default_factory=list)
    error: str = ""
    # 失敗の理由の種類（errors.py）。利用者へ何と話すかは Agent が決める
    error_kind: str = ""


@dataclass
class ServiceInfo:
    """/health で分かる検索サーバーの様子"""

    api: int = API_MAJOR
    chunks: int = 0
    sources: Tuple[str, ...] = ()
    web: str = ""
    features: Tuple[str, ...] = ()
    # NeuraCPU が実際に使っている検索設定の ID（api 1.1 から。古い NeuraCPU は返さないので空）
    profile: str = ""


def api_major(value) -> int:
    """「1」「1.2」「"2.0"」から major を取り出す。読めなければ ValueError"""
    return int(str(value).strip().split(".")[0])


def parse_health(status: int, data) -> ServiceInfo:
    """/health の応答を読む。NeuraCPU でない・版が合わない時は INCOMPATIBLE"""
    if status != 200 or not isinstance(data, dict):
        raise SearchServiceError(
            INCOMPATIBLE, f"NeuraCPU の検索サーバーではないようです（/health が {status}）"
        )
    if data.get("ok") is not True:
        raise SearchServiceError(UNAVAILABLE, "NeuraCPU の検索サーバーがまだ準備中です")
    try:
        api = api_major(data.get("api", API_MAJOR))
    except ValueError as error:
        raise SearchServiceError(
            INCOMPATIBLE, f"NeuraCPU の API の版が読めません: {data.get('api')!r}"
        ) from error
    if api != API_MAJOR:
        raise SearchServiceError(
            INCOMPATIBLE,
            f"NeuraCPU の API の版 {api} には対応していません（対応は {API_MAJOR}）",
        )
    features = data.get("features", ())
    return ServiceInfo(
        api=api,
        chunks=int(data.get("chunks", 0) or 0),
        sources=tuple(str(s) for s in data.get("sources", ()) or ()),
        web=str(data.get("web", "")),
        features=tuple(str(f) for f in features) if isinstance(features, (list, tuple)) else (),
        profile=str(data.get("profile", "") or ""),
    )


def parse_search(kind: str, status: int, data) -> SearchResult:
    """/search の応答を SearchResult にする"""
    if status == 404 or not isinstance(data, dict):
        return SearchResult(
            False,
            kind,
            error=f"NeuraCPU の検索の形が合いません（/search が {status}）",
            error_kind=INCOMPATIBLE,
        )
    if not data.get("ok"):
        error = str(data.get("error", "不明なエラー"))
        return SearchResult(False, kind, error=error, error_kind=SERVER_ERROR)
    sources = [
        Source(
            title=str(item.get("title", "")),
            text=str(item.get("text", "")),
            source=str(item.get("source", "")),
            locator=str(item.get("locator", "")),
            url=str(item.get("url", "")),
        )
        for item in data.get("results", [])
        if isinstance(item, dict)
    ]
    return SearchResult(True, kind, provider=str(data.get("provider", "")), sources=sources)


def _json(response: httpx.Response):
    try:
        return response.json()
    except ValueError:
        return None


class SearchClient:
    """NeuraCPU の検索サーバーへの HTTP の呼び出しだけを行う"""

    def __init__(self, base_url: str, search_timeout: float = SEARCH_TIMEOUT_SEC):
        self.base_url = base_url.rstrip("/")
        self.search_timeout = search_timeout

    def health(self, timeout: float = HEALTH_TIMEOUT_SEC) -> ServiceInfo:
        try:
            response = httpx.get(f"{self.base_url}/health", timeout=timeout)
        except httpx.TimeoutException as error:
            raise SearchServiceError(UNAVAILABLE, f"/health が返りません: {error}") from error
        except httpx.HTTPError as error:
            raise SearchServiceError(
                UNAVAILABLE, f"NeuraCPU につながりません: {type(error).__name__}: {error}"
            ) from error
        return parse_health(response.status_code, _json(response))

    async def search(self, kind: str, query: str, max_chars: int = 700) -> SearchResult:
        try:
            async with httpx.AsyncClient(timeout=self.search_timeout) as client:
                response = await client.post(
                    f"{self.base_url}/search",
                    json={"kind": kind, "query": query, "max_chars": max_chars},
                )
        except httpx.TimeoutException as error:
            return SearchResult(
                False, kind, error=f"{type(error).__name__}: {error}", error_kind=TIMEOUT
            )
        except httpx.HTTPError as error:
            return SearchResult(
                False, kind, error=f"{type(error).__name__}: {error}", error_kind=UNAVAILABLE
            )
        return parse_search(kind, response.status_code, _json(response))


class NeuraCPUClient:
    """会話の Agent が使う入口。必要なら検索サーバーを起動してから検索する。

    launcher が None なら起動せず、動いている検索サーバーへ接続するだけにする。
    config_error があれば（設定が使えない）、検索のたびにその理由で失敗を返す。
    """

    def __init__(
        self,
        base_url: str,
        launcher: Optional[LocalLauncher] = None,
        config_error: str = "",
        start_timeout: float = START_TIMEOUT_SEC,
        poll_interval: float = START_POLL_SEC,
    ):
        self.http = SearchClient(base_url)
        self.launcher = launcher
        self.config_error = config_error
        self.start_timeout = start_timeout
        self.poll_interval = poll_interval
        self.info: Optional[ServiceInfo] = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return self.http.base_url

    def ensure_started(self) -> ServiceInfo:
        """使える状態にする（同期。背景スレッドで呼ぶ）。使えなければ SearchServiceError"""
        if self.config_error:
            raise SearchServiceError(NOT_CONFIGURED, self.config_error)
        with self._lock:
            try:
                self.info = self.http.health()
                return self.info
            except SearchServiceError as error:
                if error.kind != UNAVAILABLE or self.launcher is None:
                    raise
            if not self.launcher.running():
                self.launcher.start()
            return self._wait_until_ready()

    def _wait_until_ready(self) -> ServiceInfo:
        log = self.launcher.log_file
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if self.launcher.exited():
                reason = self.launcher.exit_reason()
                detail = f"{reason}。記録: {log}" if reason else f"記録: {log}"
                raise SearchServiceError(
                    START_FAILED, f"NeuraCPU の検索サーバーが終了しました（{detail}）"
                )
            try:
                self.info = self.http.health()
                return self.info
            except SearchServiceError as error:
                if error.kind != UNAVAILABLE:
                    raise
            threading.Event().wait(self.poll_interval)
        raise SearchServiceError(
            START_FAILED, f"NeuraCPU の検索サーバーが時間内に準備できません（記録: {log}）"
        )

    def warm_up(self) -> None:
        """会話の前に背景で準備しておく。失敗しても最初の検索の時にやり直す"""
        from src.neuracpu.ollama_model import ensure_ollama_model, preload_models

        def run():
            try:
                ensure_ollama_model()
                preload_models()
                self.ensure_started()
            except Exception:
                pass

        threading.Thread(target=run, daemon=True).start()

    async def search(self, kind: str, query: str, max_chars: int = 700) -> SearchResult:
        try:
            await asyncio.to_thread(self.ensure_started)
        except SearchServiceError as error:
            return SearchResult(False, kind, error=str(error), error_kind=error.kind)
        except OSError as error:
            return SearchResult(
                False, kind, error=f"{type(error).__name__}: {error}", error_kind=START_FAILED
            )
        return await self.http.search(kind, query, max_chars)

    def close(self) -> None:
        if self.launcher is not None:
            self.launcher.close()


def loopback_url_error(url: str) -> str:
    """NEURACPU_URL がこの PC の中（127.0.0.1 など）を指していなければ理由を返す"""
    if is_loopback_url(url):
        return ""
    return (
        f"NEURACPU_URL はこの PC の中（http://127.0.0.1:ポート）だけにしてください: {url}"
        "（手元の資料の内容を外へ送らないため）"
    )


def client_from_settings(config=settings) -> NeuraCPUClient:
    """NEURACPU_URL があれば接続だけ、なければ NEURACPU_ROOT の NeuraCPU を必要な時に起動する"""
    url = config.neuracpu_url.strip()
    if url:
        return NeuraCPUClient(url, launcher=None, config_error=loopback_url_error(url))
    launcher = LocalLauncher(
        config.neuracpu_root,
        config.neuracpu_port,
        profile=config.neuracpu_profile,
        sources=config.neuracpu_sources,
    )
    return NeuraCPUClient(f"http://127.0.0.1:{config.neuracpu_port}", launcher=launcher)


_shared: Optional[NeuraCPUClient] = None


def shared_client() -> NeuraCPUClient:
    global _shared
    if _shared is None:
        _shared = client_from_settings()
    return _shared
