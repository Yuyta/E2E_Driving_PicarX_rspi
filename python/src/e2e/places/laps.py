"""手で持って1周ずつ写す時の進行と、1周ごとの良し悪しの判定（画面は carry_gui.py）

1か所で15秒かけて1周し、1〜2m 動いて次の1周に進む。時間を数えなくて済むように、始まり、半分、
終わりを `cue` で知らせる。回った角度はカメラの画像の動き（motion/estimator.py）から推定する。

- 回り足りない、速すぎる、画像が途切れた周は保存せず、同じ場所でもう一度写してもらう
- 角度は推定なので、`MAX_RETRIES` 回やり直しても合わなければ、印を付けて残して先へ進む
- 模様の少ない部屋は、持ち方の失敗ではないので残す。外すと正答率が実際より高く出る
"""

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import cv2
import numpy as np

from src.e2e.motion.estimator import MotionTracker
from src.e2e.places.images import CARRY_INTERVAL_SEC, CARRY_SPOT_SEC, VisitWriter, sharpness
from src.e2e.places.recognize import extract

LAP_SEC = 15.0
DEFAULT_LAPS = 4
# 次の場所へ動く時間。車の声が結果を読み終わってから動いても間に合う長さ
MOVE_SEC = 12.0
# 始まりのこの秒数前に「用意」と知らせる。カメラがつながらない時は、ここで待つ
READY_SEC = 3.0
STALE_SEC = 1.0
MAX_RETRIES = 2
# 良しとする回転（推定。画角が未校正なので幅を持たせる）
MIN_TURN_DEG = 270.0
MAX_TURN_DEG = 540.0
# 1周の画像（1秒に1枚）が、この割合より少なければ途切れたとみなす
MIN_PICTURE_SHARE = 0.8
# 照合に使える特徴点の数の目安。少ない画像が半分を超えたら知らせる
RICH_KEYPOINTS = 60
# 手で回すと車で走るより速く動くので、近いフレームどうしで比べる
FLOW_INTERVAL_SEC = 0.15


@dataclass
class LapResult:
    spot: int  # 何か所目か（0 から）
    ok: bool
    title: str  # 画面の短い結果
    detail: str
    voice: str  # 車の声で伝える理由（良い時は空）
    pictures: int
    turned_deg: Optional[float]


class LapMeter:
    """1周分の画像を1秒に1枚選び、回った角度を積み上げる"""

    def __init__(self, started: float):
        self.started = started
        self.jpegs: List[bytes] = []
        self.headings: List[Optional[float]] = []  # `jpegs` を写した時までに回った角度
        self.rich = 0
        self._tracker = MotionTracker(interval_s=FLOW_INTERVAL_SEC)
        self._last = started
        self._turned = self._measured = 0.0
        self._slot = 0
        self._best: Optional[bytes] = None
        self._best_score = -1.0
        self._best_heading: Optional[float] = None

    def add(self, jpeg: bytes, now: float) -> None:
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return
        sample = self._tracker.update(gray, now)
        if sample is not None and sample.image_valid:
            self._turned += sample.yaw_rate_dps * (now - self._last)
            self._measured += now - self._last
        self._last = now
        slot = int((now - self.started) // CARRY_INTERVAL_SEC)
        if slot != self._slot:
            self._keep()
            self._slot = slot
        score = sharpness(jpeg)
        if score > self._best_score:
            self._best, self._best_score = jpeg, score
            self._best_heading = self.heading()

    def _keep(self) -> None:
        if self._best is not None:
            self.jpegs.append(self._best)
            self.headings.append(self._best_heading)
            self.rich += len(extract(self._best).points) >= RICH_KEYPOINTS
        self._best, self._best_score = None, -1.0

    def heading(self) -> Optional[float]:
        """始まりから回った角度（正が右回り）。白い壁などで半分以上測れなければ None"""
        elapsed = self._last - self.started
        if elapsed <= 0 or self._measured < elapsed / 2:
            return None
        # 測れなかった間も、同じ速さで回っていたとみなす
        return self._turned * elapsed / self._measured

    def turned_deg(self) -> Optional[float]:
        """回った角度（向きは問わない）"""
        heading = self.heading()
        return None if heading is None else abs(heading)

    def finish(self, spot: int, last_try: bool = False) -> LapResult:
        self._keep()
        count, turned = len(self.jpegs), self.turned_deg()
        angle = "角度は測れませんでした" if turned is None else f"約{round(turned, -1):.0f}°回転"
        detail = f"{count}枚、{angle}"

        def result(ok: bool, title: str, voice: str = "", note: str = "") -> LapResult:
            return LapResult(spot, ok, title, detail + note, voice, count, turned)

        if count < MIN_PICTURE_SHARE * LAP_SEC / CARRY_INTERVAL_SEC:
            return result(False, "画像が途切れました", "画像が途切れました")
        if turned is not None and not MIN_TURN_DEG <= turned <= MAX_TURN_DEG:
            short = turned < MIN_TURN_DEG
            if last_try:
                return result(True, "確認が必要", note="。やり直しても合わないので残しました")
            title = "回り足りません" if short else "回すのが速すぎます"
            return result(False, title, title)
        if self.rich * 2 < count:
            return result(True, "OK（模様が少なめ）", note="。壁だけの向きが多いようです")
        return result(True, "OK")


class LapSession:
    """MOVE（動く）→ LAP（回す）を繰り返し、`laps` か所を写したら DONE になる"""

    MOVE, LAP, DONE = "move", "lap", "done"

    def __init__(
        self,
        writer: VisitWriter,
        laps: int,
        cue: Callable[[str, str], None],
        clock: Callable[[], float] = time.monotonic,
    ):
        self.writer = writer
        self.laps = laps
        self.state = self.MOVE
        self.results: List[LapResult] = []  # やり直した周も含む
        self.spot = 0  # いま写している場所（0 から）
        self.meter: Optional[LapMeter] = None
        self.waiting_camera = False
        self._cue = cue
        self._clock = clock
        self._until = clock() + MOVE_SEC
        self._last_frame = float("-inf")
        self._ready = self._half = False
        self._retries = 0
        self._next_question = 0
        cue("move", f"{MOVE_SEC:.0f}秒後に始めます。車を床の高さで持ってください。")

    def remaining(self) -> float:
        return 0.0 if self.state == self.DONE else max(0.0, self._until - self._clock())

    def on_frame(self, jpeg: bytes) -> None:
        self._last_frame = now = self._clock()
        if self.state == self.LAP and now < self._until:
            self.meter.add(jpeg, now)

    def tick(self) -> None:
        now = self._clock()
        if self.state == self.MOVE:
            self._tick_move(now)
        elif self.state == self.LAP:
            if not self._half and now >= self._until - LAP_SEC / 2:
                self._half = True
                self._cue("half", "半分。")
            if now >= self._until:
                self._finish_lap(now)

    def _tick_move(self, now: float) -> None:
        if now < self._until - READY_SEC:
            return
        # つながっていない間は始めない。つながったら「用意」からやり直す
        self.waiting_camera = now - self._last_frame > STALE_SEC
        if self.waiting_camera:
            self._until = now + READY_SEC
            self._ready = False
        elif not self._ready:
            self._ready = True
            self._cue("ready", "用意。")
        elif now >= self._until:
            self.state = self.LAP
            self.meter = LapMeter(now)
            self._until = now + LAP_SEC
            self._half = False
            self._cue("start", "回してください。")

    def _finish_lap(self, now: float) -> None:
        result = self.meter.finish(self.spot, last_try=self._retries >= MAX_RETRIES)
        self.results.append(result)
        if result.ok:
            per_question = int(CARRY_SPOT_SEC / CARRY_INTERVAL_SEC)
            for index, (jpeg, heading) in enumerate(zip(self.meter.jpegs, self.meter.headings)):
                turned = None if heading is None else round(heading, 1)
                self.writer.add(jpeg, self._next_question + index // per_question, turned=turned)
            self._next_question += -(-len(self.meter.jpegs) // per_question)
            self.spot += 1
            self._retries = 0
        else:
            self._retries += 1
        self.meter = None
        if self.spot >= self.laps:
            self.state = self.DONE
            self._cue("done", "止めてください。全部できました。")
            return
        self.state = self.MOVE
        self._until = now + MOVE_SEC
        self._ready = False
        if result.ok:
            text = f"止めてください。{self.spot}か所目、できました。1、2メートル動いてください。"
            self._cue("good", text)
        else:
            self._cue("redo", f"止めてください。{result.voice}。同じ場所でもう一度お願いします。")
