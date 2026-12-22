"""NeuraCPU の検索サーバーを HTTP で呼ぶ。

NeuraCPU との約束は HTTP の形だけ（GET /health、POST /search、POST /embed、127.0.0.1 のみ）。
新しい機能は /health の features に名前がある時だけ使い、古い NeuraCPU とも動く。
NeuraCPU のモジュールは読まない。検索サーバーの起動は launcher.py が受け持つ。

- SearchClient: HTTP の要求と応答だけを扱う。起動もファイルの場所も知らない
- NeuraCPUClient: 会話の Agent が使う入口。必要なら起動してから検索し、失敗を理由別に返す
- shared_client(): 設定から NeuraCPUClient を1つ作る。NEURACPU_URL があれば起動せず接続だけする
"""

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import httpx

from src.config import settings
from src.local_settings import is_loopback_url
from src.neuracpu.errors import (
    INCOMPATIBLE,
    NOT_CONFIGURED,
    SERVER_ERROR,
    START_FAILED,
    STARTING,
    TIMEOUT,
    UNAVAILABLE,
    SearchServiceError,
)
from src.neuracpu.launcher import LocalLauncher

# 読める /health の API の版（major）。古い NeuraCPU は版を返さないので 1 とみなす
API_MAJOR = 1
# 起動してから準備ができるまでの上限。これを過ぎても準備できなければ起動の失敗とする。
# 検索の設定を変えた後の初回は索引を作り直すので長い（2026-12-08 にこの PC で110秒。
# 負荷が高いとさらに延びる）。NeuraCPU は索引ができるまで /health に答えない
START_TIMEOUT_SEC = 600.0
# 質問の途中で、準備中の検索サーバーを待つ長さ。過ぎたら「準備中」と答えて待たせない
# （準備は背景で続く）。索引がある時の起動は3〜4秒（2026-12-13 にこの PC で測定）
ASK_WAIT_SEC = 20.0
SEARCH_TIMEOUT_SEC = 15.0
HEALTH_TIMEOUT_SEC = 1.0
START_POLL_SEC = 0.5
# 索引があっても、NeuraCPU は埋め込みモデルを最初の検索で読み込む。CPU が混んでいると
# 最初の検索が SEARCH_TIMEOUT_SEC を超え、質問が検索なしで答えられた（2026-12-13 の実機）。
# 起動した検索サーバーには、使う前に一度この語で検索させる。待つ上限は長めにする
# 関係のない Web の記事を外す近さの下限。0.55 は NeuraCPU の SPEC.md「4.3」の Wikipedia での目安。
# PiCar-X の質問でも、正しい記事は 0.56 以上、関係のない記事（「新しい車を買おうか迷ってる」に
# 映画『カーズ』）は 0.29〜0.50 だった（2026-12-17）
WEB_MIN_DENSE = 0.55
# 1回の /embed で送る文の数（NeuraCPU の上限は 64）と、発言1つを待つ上限。過ぎたら使わずに進む
EMBED_BATCH = 32
EMBED_TIMEOUT_SEC = 1.0
WARM_QUERY = "PiCar-X"
WARM_SEARCH_TIMEOUT_SEC = 180.0


@dataclass
class Source:
    title: str
    text: str
    source: str = ""
    locator: str = ""
    url: str = ""
    # 質問との意味の近さ。測っていない時は None（古い NeuraCPU、Brave など）
    dense: Optional[float] = None
    # 見つかった文の上の見出しと、その HTML の id（NeuraCPU の api 1.2 から。なければ空）
    heading: str = ""
    heading_id: str = ""


@dataclass
class Embedding:
    embedding_id: str
    vectors: List[List[float]]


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
    # 埋め込みを作るモデルの ID（api 1.2 から）。変われば、残した埋め込みは作り直す
    embedding_id: str = ""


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
        embedding_id=str(data.get("embedding_id", "") or ""),
    )


def _number(value) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) else None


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
            dense=_number(item.get("dense")),
            heading=str(item.get("heading", "") or ""),
            heading_id=str(item.get("heading_id", "") or ""),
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

    def warm(self, timeout: float = WARM_SEARCH_TIMEOUT_SEC) -> None:
        """結果を使わない検索で、検索に使うモデルを読み込ませる（同期。失敗は呼び出し元へ）"""
        httpx.post(
            f"{self.base_url}/search",
            json={"kind": "local", "query": WARM_QUERY, "max_chars": 50},
            timeout=timeout,
        )

    def embed(self, texts: Sequence[str], timeout: float = EMBED_TIMEOUT_SEC) -> Embedding:
        """文の埋め込み（同期）。失敗は httpx.HTTPError か ValueError で呼び出し元へ"""
        vectors: List[List[float]] = []
        embedding_id = ""
        for start in range(0, len(texts), EMBED_BATCH):
            batch = list(texts[start : start + EMBED_BATCH])
            response = httpx.post(f"{self.base_url}/embed", json={"texts": batch}, timeout=timeout)
            data = _json(response)
            if not isinstance(data, dict) or not data.get("ok"):
                raise ValueError(f"/embed が失敗しました（{response.status_code}）")
            if len(data["vectors"]) != len(batch) or data["embedding_id"] != (
                embedding_id or data["embedding_id"]
            ):
                raise ValueError("/embed の返事の形が合いません")
            embedding_id = data["embedding_id"]
            vectors.extend(data["vectors"])
        return Embedding(embedding_id, vectors)

    async def search(
        self, kind: str, query: str, max_chars: int = 700, min_dense: Optional[float] = None
    ) -> SearchResult:
        body = {"kind": kind, "query": query, "max_chars": max_chars}
        if min_dense is not None:
            body["min_dense"] = min_dense
        try:
            async with httpx.AsyncClient(timeout=self.search_timeout) as client:
                response = await client.post(f"{self.base_url}/search", json=body)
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
        ask_wait: float = ASK_WAIT_SEC,
    ):
        self.http = SearchClient(base_url)
        self.launcher = launcher
        self.config_error = config_error
        self.start_timeout = start_timeout
        self.poll_interval = poll_interval
        self.ask_wait = ask_wait
        self.info: Optional[ServiceInfo] = None
        self._lock = threading.Lock()
        # 今の検索サーバーを起動した時刻（time.monotonic）。準備の上限はここから数える
        self._started_at: Optional[float] = None
        # 起動した検索サーバーが /health に答え、最初の検索（_warm）も終えたか
        self._ready = False
        # 起動した検索サーバーへの最初の検索。1回だけ背景で行い、終われば（失敗しても）set
        self._warm_lock = threading.Lock()
        self._warm_thread: Optional[threading.Thread] = None
        self._warmed = threading.Event()

    @property
    def base_url(self) -> str:
        return self.http.base_url

    def ensure_started(self, wait: Optional[float] = None) -> ServiceInfo:
        """使える状態にする（同期。背景スレッドで呼ぶ）。使えなければ SearchServiceError。

        wait を渡すと、準備中の検索サーバーをその秒数だけ待ち、まだなら STARTING で返す。
        渡さなければ準備の上限（start_timeout）まで待つ（会話の前の準備や計測で使う）。
        """
        if self.config_error:
            raise SearchServiceError(NOT_CONFIGURED, self.config_error)
        # 起動は1回だけにする。待つ間は鍵を持たない（背景の準備が待っている間も、
        # 質問の側は自分の wait で返れるように）
        with self._lock:
            try:
                info = self.http.health()
            except SearchServiceError as error:
                if error.kind != UNAVAILABLE or self.launcher is None:
                    raise
                info = None
            if info is not None and not self._needs_warm():
                self.info = info
                self._ready = True
                return self.info
            if info is None and not self.launcher.running():
                self.launcher.start()
                self._started_at = time.monotonic()
                self._ready = False
                self._warm_thread = None
                self._warmed.clear()
            elif self._started_at is None:
                self._started_at = time.monotonic()
            started_at = self._started_at
        return self._wait_until_ready(started_at, wait)

    def _needs_warm(self) -> bool:
        """自分で起動した検索サーバーの最初の検索が、まだ終わっていないか"""
        return self._started_at is not None and not self._warmed.is_set()

    def _warm_once(self) -> None:
        with self._warm_lock:
            if self._warm_thread is not None:
                return
            self._warm_thread = threading.Thread(target=self._warm, daemon=True)
            self._warm_thread.start()

    def _warm(self) -> None:
        try:
            self.http.warm()
        except Exception:
            pass  # 間に合わなくても、最初の質問の検索で読み込む（今までどおり）
        finally:
            self._warmed.set()

    def _wait_until_ready(self, started_at: float, wait: Optional[float]) -> ServiceInfo:
        log = self.launcher.log_file
        deadline = started_at + self.start_timeout
        give_up = deadline if wait is None else min(deadline, time.monotonic() + wait)
        while True:
            if self.launcher.exited():
                reason = self.launcher.exit_reason()
                detail = f"{reason}。記録: {log}" if reason else f"記録: {log}"
                raise SearchServiceError(
                    START_FAILED, f"NeuraCPU の検索サーバーが終了しました（{detail}）"
                )
            try:
                self.info = self.http.health()
                # 最初の検索が終わるまでは準備中のまま（この質問の待ち時間だけ待つ）
                self._warm_once()
                if self._warmed.wait(max(0.0, give_up - time.monotonic())):
                    self._ready = True
                    return self.info
            except SearchServiceError as error:
                if error.kind != UNAVAILABLE:
                    raise
            now = time.monotonic()
            if now >= deadline:
                raise SearchServiceError(
                    START_FAILED,
                    f"NeuraCPU の検索サーバーが {self.start_timeout:.0f} 秒以内に準備できません"
                    f"（記録: {log}）",
                )
            if now >= give_up:
                raise SearchServiceError(
                    STARTING,
                    f"NeuraCPU の検索サーバーはまだ準備中です（起動から {now - started_at:.0f} 秒。"
                    f"資料の索引を作っている時は数分かかります。記録: {log}）",
                )
            threading.Event().wait(self.poll_interval)

    def preparing(self) -> bool:
        """自分で起動した検索サーバーが、まだ使える状態でない（索引を作っている途中や、
        最初の検索でモデルを読み込んでいる途中）か。

        待たずに返す。準備ができたかどうかは ensure_started（背景の準備や検索）が確かめる
        """
        return (
            self.launcher is not None
            and self._started_at is not None
            and not self._ready
            and self.launcher.running()
        )

    def warm_up(
        self,
        then: Optional[Callable[["NeuraCPUClient"], None]] = None,
        preload: Optional[Callable[[], None]] = None,
    ) -> None:
        """会話の前に背景で準備しておく。失敗しても最初の検索の時にやり直す。

        then は、検索サーバーが使えるようになった後に、同じ背景の処理で1回呼ぶ。
        preload は、会話のモデルを読み込んでおく処理（使う側が渡す）。渡さなければ検索サーバー
        だけを起こす（Gemini で意味の近さだけを使う時。ローカル LLM をメモリに読み込まない）
        """
        from src.neuracpu.ollama_model import ensure_ollama_model

        def run():
            try:
                if preload is not None:
                    ensure_ollama_model()
                    preload()
                self.ensure_started()
                if then is not None:
                    then(self)
            except Exception:
                pass

        threading.Thread(target=run, daemon=True).start()

    async def search(self, kind: str, query: str, max_chars: int = 700) -> SearchResult:
        try:
            await asyncio.to_thread(self.ensure_started, self.ask_wait)
        except SearchServiceError as error:
            return SearchResult(False, kind, error=str(error), error_kind=error.kind)
        except OSError as error:
            return SearchResult(
                False, kind, error=f"{type(error).__name__}: {error}", error_kind=START_FAILED
            )
        min_dense = WEB_MIN_DENSE if kind == "web" and self._has("web_score") else None
        return await self.http.search(kind, query, max_chars, min_dense)

    def _has(self, feature: str) -> bool:
        return self.info is not None and feature in self.info.features

    def embedding_id(self) -> str:
        """今すぐ埋め込みを使えるなら、そのモデルの ID。使えなければ空（起動はしない）"""
        return self.info.embedding_id if self._ready and self._has("embed") else ""

    def embed(
        self, texts: Sequence[str], timeout: float = EMBED_TIMEOUT_SEC
    ) -> Optional[Embedding]:
        """文の埋め込み（同期）。使えない時と間に合わない時は None"""
        if not self.embedding_id():
            return None
        try:
            return self.http.embed(texts, timeout)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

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
