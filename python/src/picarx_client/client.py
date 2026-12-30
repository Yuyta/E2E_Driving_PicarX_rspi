import atexit
import threading
from typing import Iterator, List, Optional

import httpx

from src.config import settings
from src.models import (
    DEFAULT_PAN_HOLD_MS,
    DRIVE_SPEED,
    CameraSnapshotResponse,
    DriveDirection,
    EventsResponse,
    GrayscaleResponse,
    HealthReport,
    MoveCommand,
    PanCommand,
    RobotStatus,
    SpeakCommand,
    SteerCommand,
    UltrasonicResponse,
)
from src.picarx_client.camera_stream import LatestFrameStream

# カメラの起動を待てるよう、配信の読み取りは制御の通信より長く待つ
STREAM_READ_TIMEOUT_SEC = 5.0
# Pi の自律走行の開始は、モデルの確認と読み込みを待つ
AUTOPILOT_START_TIMEOUT_SEC = 30.0
CALIBRATE_TIMEOUT_SEC = 10.0
GOODBYE_TIMEOUT_SEC = 1.0


class AutopilotError(RuntimeError):
    """Pi が自律走行の要求を受け付けなかった（理由は Pi の説明）"""


class CameraPanError(RuntimeError):
    """Pi がカメラを振る要求を受け付けなかった（理由は Pi の説明）"""


class SurveyError(RuntimeError):
    """Pi だけで部屋を測る機能の要求を、Pi が受け付けなかった（理由は Pi の説明）"""


class PicarxClient:
    """Raspberry Pi (Rust APIサーバー) と通信する非同期クライアント"""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        api_token: Optional[str] = None,
    ):
        self.base_url = base_url or settings.robot_base_url
        self.timeout = timeout or settings.request_timeout_sec
        token = settings.robot_api_token if api_token is None else api_token
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        # 走行ループで毎回接続し直すと遅くなるので、同期呼び出しでは接続を再利用する
        self._sync_client: Optional[httpx.Client] = None
        self._sync_client_lock = threading.Lock()

    @classmethod
    def for_command(cls, timeout: Optional[float] = None) -> "PicarxClient":
        """用事が済めば終わるコマンド用。終わる時に Pi へ知らせる。

        知らせないと、Pi は通信が切れたと思い「PCとつながっていません」と話す。
        """
        client = cls(timeout=timeout)
        atexit.register(client.goodbye_sync)
        return client

    def goodbye_sync(self) -> None:
        """用事が済んだと Pi に知らせる。届かなくても困らない"""
        try:
            httpx.post(
                f"{self.base_url}/api/health/goodbye",
                headers=self._headers,
                timeout=GOODBYE_TIMEOUT_SEC,
            )
        except httpx.HTTPError:
            pass

    def _sync(self) -> httpx.Client:
        with self._sync_client_lock:
            if self._sync_client is None:
                self._sync_client = httpx.Client(timeout=self.timeout, headers=self._headers)
            return self._sync_client

    async def move(
        self, direction: DriveDirection, speed: int = DRIVE_SPEED, ttl_ms: int = 500
    ) -> bool:
        """走行指示を送信する。`ttl_ms` 以内に次の指示がなければ Pi が停止する。"""
        cmd = MoveCommand(direction=direction, speed=speed, ttl_ms=ttl_ms)
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/drive/move", json=cmd.model_dump())
            resp.raise_for_status()
            return resp.status_code == 200

    async def steer(self, angle: int) -> bool:
        """ステアリング角度を変更"""
        cmd = SteerCommand(angle=angle)
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/drive/steer", json=cmd.model_dump())
            resp.raise_for_status()
            return resp.status_code == 200

    async def stop(self) -> bool:
        """通常停止を指示する。以後の走行は拒否されない。"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/drive/stop")
            resp.raise_for_status()
            return resp.status_code == 200

    async def reset_emergency_stop(self) -> bool:
        """緊急停止を解除する"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/drive/emergency_stop/reset")
            resp.raise_for_status()
            return resp.status_code == 200

    async def calibrate_floor(self) -> bool:
        """今いる床を基準に段差の閾値を校正する。失敗時は例外を送出する。"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/safety/calibrate")
            resp.raise_for_status()
            return True

    async def get_status(self) -> RobotStatus:
        """電池、センサー、走行モードなど Pi の状態を取得"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.get(f"{self.base_url}/api/status")
            resp.raise_for_status()
            return RobotStatus.model_validate(resp.json())

    async def get_events(self, after: int = 0) -> EventsResponse:
        """`after` より新しい安全イベントを取得"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.get(f"{self.base_url}/api/events", params={"after": after})
            resp.raise_for_status()
            return EventsResponse.model_validate(resp.json())

    async def get_ultrasonic(self) -> float:
        """超音波センサーによる前方障害物距離(cm)を取得。不明な時は例外を送出する。"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.get(f"{self.base_url}/api/sensor/ultrasonic")
            resp.raise_for_status()
            data = UltrasonicResponse.model_validate(resp.json())
            return data.distance_cm

    async def get_grayscale(self) -> List[int]:
        """グレースケールセンサー値を取得。不明な時は例外を送出する。"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.get(f"{self.base_url}/api/sensor/grayscale")
            resp.raise_for_status()
            data = GrayscaleResponse.model_validate(resp.json())
            return [data.left, data.middle, data.right]

    async def speak(self, text: str) -> bool:
        """
        Raspberry Pi 側でテキストを音声合成(TTS)して再生させる。
        ネットワーク上には重い音声データではなく、テキストのみを送信。
        """
        cmd = SpeakCommand(text=text)
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/audio/speak", json=cmd.model_dump())
            resp.raise_for_status()
            return resp.status_code == 200

    async def pan_camera(self, angle: int, hold_ms: int = DEFAULT_PAN_HOLD_MS) -> float:
        """カメラを左右に向ける（正が右）。車輪は動かさない。画像が落ち着くまでの秒数を返す。

        `hold_ms` 以内に次の指示がなければ Pi が正面へ戻す。横を向いている間、Pi は走行を拒否する。
        """
        cmd = PanCommand(angle=angle, hold_ms=hold_ms)
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.post(f"{self.base_url}/api/camera/pan", json=cmd.model_dump())
        if resp.status_code == 404:
            raise CameraPanError("Pi のサーバーが古く、カメラを振れません")
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code != 200:
            raise CameraPanError(body.get("message") or f"HTTP {resp.status_code}")
        return body["settle_ms"] / 1000.0

    async def get_camera_snapshot(self) -> CameraSnapshotResponse:
        """カメラの最新フレームを取得。解像度と画質は Pi 側で固定している。"""
        async with httpx.AsyncClient(timeout=self.timeout, headers=self._headers) as client:
            resp = await client.get(f"{self.base_url}/api/camera/snapshot")
            resp.raise_for_status()
            return CameraSnapshotResponse.model_validate(resp.json())

    # --- 同期呼び出し用ラッパー (QThread / CLI / 同期コンテキストで再利用) ---

    def move_sync(
        self, direction: DriveDirection, speed: int = DRIVE_SPEED, ttl_ms: int = 500
    ) -> bool:
        """走行指示を送信する。Pi に拒否された時は `False` を返す。"""
        cmd = MoveCommand(direction=direction, speed=speed, ttl_ms=ttl_ms)
        resp = self._sync().post(f"{self.base_url}/api/drive/move", json=cmd.model_dump())
        return resp.status_code == 200

    def steer_sync(self, angle: int) -> bool:
        cmd = SteerCommand(angle=angle)
        resp = self._sync().post(f"{self.base_url}/api/drive/steer", json=cmd.model_dump())
        return resp.status_code == 200

    def stop_sync(self) -> bool:
        resp = self._sync().post(f"{self.base_url}/api/drive/stop")
        return resp.status_code == 200

    def stop_speech_sync(self) -> bool:
        """発話を止める。共有の接続に左右されないよう、毎回新しい接続で送る。"""
        with httpx.Client(timeout=self.timeout, headers=self._headers) as client:
            resp = client.post(f"{self.base_url}/api/audio/stop")
            resp.raise_for_status()
            return True

    def emergency_stop_sync(self) -> bool:
        """緊急停止を指示する。解除されるまで走行は拒否される。失敗時は例外を送出する。

        共有の接続に左右されないよう、毎回新しい接続で送る。
        """
        with httpx.Client(timeout=self.timeout, headers=self._headers) as client:
            resp = client.post(f"{self.base_url}/api/drive/emergency_stop")
            resp.raise_for_status()
            return True

    def reset_emergency_stop_sync(self) -> bool:
        """緊急停止を解除する。失敗時は例外を送出する。"""
        resp = self._sync().post(f"{self.base_url}/api/drive/emergency_stop/reset")
        resp.raise_for_status()
        return True

    def calibrate_floor_sync(self) -> bool:
        """今いる床を基準に段差の閾値を校正する。失敗時は例外を送出する。"""
        # Pi は床センサーを最長2秒読むので、ふだんの短い待ち時間では足りない
        resp = self._sync().post(
            f"{self.base_url}/api/safety/calibrate", timeout=CALIBRATE_TIMEOUT_SEC
        )
        resp.raise_for_status()
        return True

    # --- Pi 上の自律走行（走行のループごと Pi で動かす、ROADMAP の M3） ---

    def _autopilot_json(self, resp: httpx.Response) -> dict:
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code != 200:
            raise AutopilotError(body.get("message") or f"HTTP {resp.status_code}")
        return body

    def autopilot_start_sync(
        self,
        speed: int = DRIVE_SPEED,
        min_speed: Optional[int] = None,
        intent: str = "any",
        wait_for_help: bool = False,
    ) -> dict:
        """Pi の使用中のモデルで自律走行を始める。run_id とモデルの版を返す

        wait_for_help なら、自分で抜け出せない時に走行を終えずに止まって人の助けを待つ
        """
        body = {"speed": speed, "intent": intent, "wait_for_help": wait_for_help}
        if min_speed is not None:
            body["min_speed"] = min_speed
        resp = self._sync().post(
            f"{self.base_url}/api/autopilot/start", json=body, timeout=AUTOPILOT_START_TIMEOUT_SEC
        )
        return self._autopilot_json(resp)

    def autopilot_stop_sync(self, intervention: bool = True) -> dict:
        """自律走行を止める。intervention なら人の介入として記録する。止めた後の状態を返す"""
        resp = self._sync().post(
            f"{self.base_url}/api/autopilot/stop",
            json={"intervention": intervention},
            timeout=AUTOPILOT_START_TIMEOUT_SEC,
        )
        return self._autopilot_json(resp)

    def autopilot_intent_sync(self, intent: str) -> None:
        resp = self._sync().post(f"{self.base_url}/api/autopilot/intent", json={"intent": intent})
        self._autopilot_json(resp)

    def autopilot_status_sync(self) -> dict:
        return self._autopilot_json(self._sync().get(f"{self.base_url}/api/autopilot/status"))

    def autopilot_model_sync(self) -> dict:
        return self._autopilot_json(self._sync().get(f"{self.base_url}/api/autopilot/model"))

    def get_status_sync(self) -> RobotStatus:
        resp = self._sync().get(f"{self.base_url}/api/status")
        resp.raise_for_status()
        return RobotStatus.model_validate(resp.json())

    def get_health_sync(self) -> HealthReport:
        """Pi の自己診断（温度、電源、電池、Wi-Fi、SD カード、CPU、メモリ）"""
        resp = self._sync().get(f"{self.base_url}/api/health")
        resp.raise_for_status()
        return HealthReport.model_validate(resp.json())

    # --- PC から離れた部屋を Pi だけで測る（src/e2e/places/survey.py） ---

    def _survey_sync(self, method: str, path: str = "", **kwargs) -> httpx.Response:
        resp = self._sync().request(method, f"{self.base_url}/api/survey{path}", **kwargs)
        if resp.status_code == 200:
            return resp
        try:
            message = resp.json().get("message")
        except (ValueError, AttributeError):
            message = None  # 窓口がない古いサーバーは、空の 404 を返す
        if resp.status_code == 404 and message is None:
            raise SurveyError("Pi のサーバーが古く、離れた部屋を測れません。入れ替えてください")
        raise SurveyError(message or f"HTTP {resp.status_code}")

    def survey_status_sync(self) -> dict:
        """測っている様子（`active`）と、PC がまだ受け取っていない記録（`stored`）"""
        return self._survey_sync("GET").json()

    def start_survey_sync(self, plan: dict) -> dict:
        return self._survey_sync("POST", "/start", json=plan).json()

    def stop_survey_sync(self) -> dict:
        """途中でやめる。写した分は Pi に残る"""
        return self._survey_sync("POST", "/stop").json()

    def survey_file_sync(self, survey_id: str, file: Optional[str] = None) -> bytes:
        """記録の `survey.json`（`file` を省いた時）か、画像"""
        path = f"/{survey_id}" + (f"/{file}" if file else "")
        return self._survey_sync("GET", path).content

    def remove_survey_sync(self, survey_id: str, sha256: str) -> None:
        """受け取った記録を Pi から消す。`survey.json` のハッシュが違えば Pi が断る"""
        self._survey_sync("DELETE", f"/{survey_id}", params={"sha256": sha256})

    def get_events_sync(self, after: int = 0) -> EventsResponse:
        resp = self._sync().get(f"{self.base_url}/api/events", params={"after": after})
        resp.raise_for_status()
        return EventsResponse.model_validate(resp.json())

    def get_ultrasonic_sync(self) -> float:
        resp = self._sync().get(f"{self.base_url}/api/sensor/ultrasonic")
        resp.raise_for_status()
        return UltrasonicResponse.model_validate(resp.json()).distance_cm

    def _iter_camera_chunks(self) -> Iterator[bytes]:
        timeout = httpx.Timeout(self.timeout, read=STREAM_READ_TIMEOUT_SEC)
        with httpx.Client(timeout=timeout, headers=self._headers) as client:
            with client.stream("GET", f"{self.base_url}/api/camera/stream") as resp:
                resp.raise_for_status()
                yield from resp.iter_bytes()

    def open_camera_stream(self) -> LatestFrameStream:
        """カメラの常時配信を受信する。`with` で使うか `start()` を呼ぶ。"""
        return LatestFrameStream(self._iter_camera_chunks)
