"""事実の層（ROADMAP の M11）。Control Center の画面と会話の窓口が、同じ所から値を取る。

読むだけで、値を返す。言い回し（一人称か三人称か、声か表か）は、呼ぶ側の窓口が決める。

- body: Pi から取る今の車体の状態と、最近の安全停止
- overview: 記録ファイルから作る MLOps の全体像（Control Center の概要の元）
- attention: 全体像から作る「確認すること」の一覧
- shared_view: 統合チャットから LLM へ渡してよい欄だけの写し（ROADMAP の D-10）
- learning: 全体像から取り出す、使用中の走行モデルの学習状況
"""
