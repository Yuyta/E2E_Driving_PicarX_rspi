from typing import List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from src.config import settings


class TokenOptimizer:
    """API呼び出し時のトークン消費を最小化するための最適化モジュール"""

    def compress_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """
        メッセージ履歴が長くなった場合に過去の履歴を圧縮し、トークン消費を抑える。
        直近のメッセージを残し、古いメッセージを要約スニペットにまとめる。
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
            # 50文字に短縮して要約ポイント化
            text = str(msg.content)[:50]
            summary_points.append(f"- {prefix}: {text}")

        summary_content = "【過去の対話要約】\n" + "\n".join(summary_points)
        compressed = [SystemMessage(content=summary_content)] + recent_messages
        return compressed
