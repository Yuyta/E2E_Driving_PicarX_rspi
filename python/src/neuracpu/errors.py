"""NeuraCPU の検索が使えなかった理由の種類。

利用者へ何と話すかは使う側（research_agent.py）が決める。ここは理由を分けるだけ。
"""

# NeuraCPU の場所や接続先の設定がない・使えない
NOT_CONFIGURED = "not_configured"
# 検索サーバーを起動できなかった、または起動中に終わった・時間内に準備できなかった
START_FAILED = "start_failed"
# 検索サーバーは動いているが、まだ準備中（初回の索引作りなど）。少し待てば使える
STARTING = "starting"
# 接続できない（止まっている、つながらない）
UNAVAILABLE = "unavailable"
# 検索が時間内に返らなかった
TIMEOUT = "timeout"
# 相手が NeuraCPU の検索サーバーでない、または API の版が合わない
INCOMPATIBLE = "incompatible"
# 検索サーバーは動いているが、検索の処理で失敗した
SERVER_ERROR = "server_error"

KINDS = (
    NOT_CONFIGURED,
    START_FAILED,
    STARTING,
    UNAVAILABLE,
    TIMEOUT,
    INCOMPATIBLE,
    SERVER_ERROR,
)


class SearchServiceError(Exception):
    """検索サーバーを使えない理由（kind は上の種類のどれか）"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
