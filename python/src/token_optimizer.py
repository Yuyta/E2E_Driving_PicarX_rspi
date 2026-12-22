from typing import List

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.config import settings

SNIPPET_CHARS = 50


def snippet(message: BaseMessage) -> str:
    """発言の文だけを短くしたもの。Gemini の返事は、文と署名の入ったリストのことがある"""
    text = " ".join(message.text.split())
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"


class TokenOptimizer:
    """API呼び出し時のトークン消費を最小化するための最適化モジュール"""

    def compress_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """
        メッセージ履歴が長くなった場合に過去の履歴を圧縮し、トークン消費を抑える。
        直近のメッセージを残し、古い発言は1行ずつ短くして並べる。
        """
        if len(messages) <= settings.max_history_turns:
            return messages

        # 直近 N ターンを残し、それ以前を要約に置換
        keep_count = settings.max_history_turns // 2
        split = len(messages) - keep_count
        # ツール呼び出しと結果を切り離さないよう、発言の位置で分ける
        while split < len(messages) and not isinstance(messages[split], HumanMessage):
            split += 1
        if split == len(messages):
            split = len(messages) - keep_count
            while split > 0 and not isinstance(messages[split], HumanMessage):
                split -= 1
        older_messages = messages[:split]
        recent_messages = messages[split:]

        summary_points = []
        for msg in older_messages:
            prefix = (
                "User"
                if isinstance(msg, HumanMessage)
                else "Bot"
                if isinstance(msg, AIMessage)
                else "System"
            )
            # 道具の結果は、その後の返事が文にしている。道具を呼んだだけの返事には文がない
            text = "" if isinstance(msg, ToolMessage) else snippet(msg)
            if text:
                summary_points.append(f"- {prefix}: {text}")

        summary_content = "【過去の対話要約】\n" + "\n".join(summary_points)
        compressed = [SystemMessage(content=summary_content)] + recent_messages
        return compressed
