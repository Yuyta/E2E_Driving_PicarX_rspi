"""統合チャット（Control Center）。開発と運用を手伝う係で、ロボットとの会話とは別の窓口（M11）。

設計は docs/CHAT_RESPONSIBILITY_PLAN.md。

- stop: 「止めて」の判定。Control Center の起動を遅くしないよう、会話の AI を読み込まない
- docs: プロジェクトの文書の検索
- records: 許可した欄の記録を、LLM に渡す文章にする
- chat: 根拠を集めて LLM に答えさせる
- history: 過去のチャットの保存（data/chats）
"""
