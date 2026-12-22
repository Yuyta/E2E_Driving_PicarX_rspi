"""PiCar-X の会話を測る評価。使う AI（Gemini、Ollama、NeuraCPU）によらず、会話 Agent と
統合チャットの返事を調べる。評価は `python -m src.chat_eval.<名前>` で実行する。

- agents.py: 会話 Agent の答え（車の質問、知識、雑談）
- routing.py / failures.py: 行動の判断、検索が使えない時
- surfaces.py / window_guide.py: 窓口ごとの担当と案内
- intent.py: 意図の判定器
- state_questions.py / self_questions.py: 今の状態の質問、この車についての質問
- records.py / record_numbers.py: 記録の質問、答えの中の数字
- data.py / evidence.py / doc_answers.py: 資料の質問、根拠に残る割合、資料の答え

会話を動かすコードはここを読まない（向きは tests/test_layers.py が確かめる）。
結果は `python/data/neuracpu_bench/` に置く（前の結果と比べられるように、場所は変えていない）。
検索と回答のエンジンそのものの評価は、NeuraCPU のリポジトリにある。
"""
