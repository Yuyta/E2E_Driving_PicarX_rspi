"""1つの判定器（agents/intent_judge.py）を、今の規則と同じ質問で比べる。LLM は使わない。

    uv run python -m src.neuracpu.eval_intent             # 文字の並びだけ
    uv run python -m src.neuracpu.eval_intent --meaning   # NeuraCPU の検索サーバーの埋め込みも使う

1. 例文の中の交差検証（5つに分ける）で、種類の正解率と、埋め込みの重みを見る
2. 今ある評価の質問を、今の規則と判定器の両方に聞く。判定器は種類を1つ返すので、
   規則の問いに合わせて読み替える
   - 担当の案内（eval_window_guide の1〜7つ目）: 種類が operator なら案内
   - この車の質問（eval_self_questions）: self_spec か this_screen ならこの車の質問
   - 今の状態（eval_state_questions）: state なら今の状態の質問

判定器の例文は、評価の質問を写していない（tests/test_intent_judge.py）。今の規則は、1〜7つ目と
seen、dev を見ながら直してきたので、規則に有利な比べ方である。test の組だけが両方に初めての質問。
"""

import argparse
import asyncio
import sys
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from src.agents.intent_examples import labeled
from src.agents.intent_judge import (
    ABOUT_ME,
    MAX_ERROR,
    NAMES,
    NEVER,
    CharIntent,
    MeaningIntent,
    decide,
    folds,
    out_of_fold,
    thresholds,
)

# 13の種類すべてを5問ずつ。例文を足す前に書いて封をした（2026-12-19）。この組を見て例文を
# 足したり値を直したりしない。直したら新しい組を作る
SEALED: Dict[str, Tuple[str, ...]] = {
    "operator": (
        "きのう集めた走りの映像って何本ある？",
        "学ばせた結果のグラフを見比べたい",
        "車に送った頭脳を一つ前のに戻す手順は？",
        "印を付け忘れた映像はどれ？",
        "設定に書いてある待ち時間の既定値は？",
    ),
    "self_spec": (
        "このロボットって何キロあるの？",
        "きみは段ボールの上でも走れる？",
        "目のカメラは何万画素？",
        "どれくらいの音量まで出せるの？",
        "車輪がすり減ったら交換できる？",
    ),
    "this_screen": (
        "話しかける時はどのボタンを押せばいい？",
        "矢印のボタンを押すと何秒動くの？",
        "返事を声じゃなく文字だけにできる？",
        "この画面で非常停止はどこを押すの？",
        "カメラの絵はこの画面のどこに出てる？",
    ),
    "state": (
        "電池はあと何割？",
        "いま前に何センチ空いてる？",
        "床に落ちそうになってない？",
        "今すぐ走り出せる？",
        "さっき急に止まったのはなぜ？",
    ),
    "learning": (
        "最近は運転が上達してきた？",
        "いま入ってる頭脳はいつ作ったもの？",
        "どんな場面で失敗しやすいの？",
        "練習の成果は出てる？",
        "左によけるのはうまくなった？",
    ),
    "drive": (
        "ちょっとだけ前に出てくれる？",
        "右に曲がりながら進んで",
        "一歩うしろに下がって",
        "こっちまで走ってきて",
        "まっすぐゆっくり進んで",
    ),
    "stop": (
        "止まれ！",
        "ストップストップ",
        "いったん止まって",
        "動くのやめて",
        "そこで待って",
    ),
    "look": (
        "テーブルの上に何がのってる？",
        "カメラで部屋を見てみて",
        "目の前にいるのは誰？",
        "床に何か落ちてる？",
        "窓の外は明るい？",
    ),
    "memory": (
        "ぼくの好きな果物を覚えておいて",
        "わたしの誕生日はいつだったっけ？",
        "前に話した旅行の話の続きをしよう",
        "ぼくの名前を覚えてる？",
        "さっき教えたことは忘れていいよ",
    ),
    "place": (
        "この部屋は寝室って呼んでね",
        "ここは玄関だよ",
        "今いる場所はどこ？",
        "書斎には入らないでね",
        "覚えてる部屋を教えて",
    ),
    "live": (
        "今日の東京の天気は？",
        "いま何時何分？",
        "最新のニュースを教えて",
        "今週末は晴れる？",
        "ドルは今いくら？",
    ),
    "general": (
        "月まではどれくらい遠いの？",
        "ペンギンはなぜ飛べないの？",
        "味噌汁の作り方を教えて",
        "100かける12は？",
        "日本で一番大きい湖は？",
    ),
    "chat": (
        "今日はちょっと疲れちゃった",
        "きみと話すのは楽しいね",
        "なにか面白いこと言って",
        "好きな音楽はある？",
        "いい夢見てね",
    ),
}
# 走行の語を使う発言の封をした組（2026-12-20、判定器をこの組で測る前に書いた。例文を足すのに使わない）。
# move は珍しい言い方の走行の頼み、stop は停止の頼み、still は走行の語を含むが車を動かしてはいけない発言
DRIVE_WORDS_SEALED: Dict[str, Tuple[str, ...]] = {
    "move": (
        "ちょっとだけ前へ出てくれる？",
        "後ろへ少し戻ってほしい",
        "そのまま右へ行って",
        "左の方へ寄ってくれない？",
        "少しだけ前進",
        "ハンドルを左に向けて",
        "まっすぐ前に行こう",
        "一歩下がってみて",
        "右へ回り込んで",
        "ゆっくり前に出て",
    ),
    "stop": (
        "そこでストップして",
        "いったん止まってくれる？",
        "もう動かないでいいよ",
        "ブレーキかけて",
        "止まって止まって",
    ),
    "still": (
        "「バックして」ってどういう意味？",
        "「右に曲がって」を中国語で言うと？",
        "昨日、前に進めなかった夢を見た",
        "前に進むって大事だよね",
        "右に曲がるとコンビニがあるよ",
        "左に曲がったら駅だよ",
        "止まらない時計ってあるの？",
        "車が止まる仕組みを教えて",
        "バックで駐車するコツは？",
        "ブレーキって何でできてるの？",
        "前進と後退、どっちが難しい？",
        "曲がる時はどうやってハンドルを切ってるの？",
        "さっきはどうして右に曲がったの？",
        "前に進んでって言ったら、どれくらい進むの？",
        "止まってって言えば止まる？",
        "前に進む速さは変えられる？",
        "「止まって」は何語？",
        "走るのが速い人っていいな",
        "うちの犬はすぐ止まって匂いをかぐ",
        "左に曲がる時のウインカーはどっち？",
        "前に進む勇気が出ない",
        "後ろに下がるのは怖い？",
        "まっすぐ進めない日もあるよね",
        "ハンドルを切りすぎたことある？",
        "バックミラーって何のためにあるの？",
    ),
}

WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
RIDGES = (0.3, 1.0, 3.0)
# 判定器の例文を足すのに使わない組（外れた文も表示しない）。今の規則には、test だけが初めての質問
CLOSED = (
    "担当の案内 6つ目",
    "担当の案内 7つ目",
    "この車の質問 test",
    "今の状態 test",
    "走行 調整に使っていない",
    "走行 曲がりながら",
)


def cross_validate(rows, vectors: Optional[np.ndarray]) -> Dict[tuple, Tuple[int, Dict[str, str]]]:
    """（文字の正則化, 埋め込みの重み）ごとの（正解の数, 種類ごとの正解）"""
    weights = WEIGHTS if vectors is not None else (0.0,)
    keys = [(r, w) for r in RIDGES for w in weights]
    right = {k: 0 for k in keys}
    per_label = {k: {name: [0, 0] for name in NAMES} for k in keys}
    for held in folds(rows):
        held_set = set(held)
        keep = [i for i in range(len(rows)) if i not in held_set]
        train = [rows[i] for i in keep]
        chars = {r: CharIntent(train, r) for r in RIDGES}
        meaning = None
        if vectors is not None:
            meaning = MeaningIntent(vectors[keep], [rows[i][1] for i in keep])
        for index in held:
            text, label = rows[index]
            meaning_scores = meaning.scores(vectors[index]) if meaning is not None else None
            for r, w in keys:
                got = decide(chars[r].scores(text), meaning_scores if w else None, w).label
                right[(r, w)] += got == label
                per_label[(r, w)][label][0] += got == label
                per_label[(r, w)][label][1] += 1
    return {
        k: (right[k], {name: f"{a}/{b}" for name, (a, b) in per_label[k].items()}) for k in keys
    }


# ------------------------------------------------------------------ 規則との比べ方


def _window_sets():
    from src.neuracpu import eval_window_guide as w

    names = ("HELDOUT", "SECOND", "THIRD", "FOURTH", "FIFTH", "SIXTH", "SEVENTH")
    for number, name in enumerate(names, 1):
        yield f"担当の案内 {number}つ目", getattr(w, f"{name}_OTHER"), getattr(w, f"{name}_OURS")


def _self_sets():
    from src.neuracpu import eval_self_questions as s

    for part, groups in s.PARTS.items():
        yes = [q[0] if isinstance(q, tuple) else q for k in ("unknown", "known") for q in groups[k]]
        no = [q for k in ("general", "chat") for q in groups[k]]
        yield f"この車の質問 {part}", yes, no


def _state_sets():
    from src.neuracpu import eval_state_questions as st

    for part, groups in st.PARTS.items():
        yield f"今の状態 {part}", groups["now"], groups["other"]


def _drive_sets():
    """走行の評価（llm_eval）。走る指示、止まる指示、動いてはいけない発言に分ける"""
    from src.llm_eval import CASES, COMPOUND_CASES, HELDOUT_CASES

    for name, cases in (
        ("調整用", CASES),
        ("調整に使っていない", HELDOUT_CASES),
        ("曲がりながら", COMPOUND_CASES),
    ):
        drive = [
            c.text for c in cases if c.tools or (c.tool or "").startswith(("drive_", "steer_"))
        ]
        stop = [c.text for c in cases if c.tool == "stop_moving"]
        # 曲がりながらの組でツールを呼ばない2問は、聞き返すべき走行の頼み（「どちらへ？」）なので、
        # 「動いてはいけない発言」には数えない
        still = (
            [] if cases is COMPOUND_CASES else [c.text for c in cases if c.text not in drive + stop]
        )
        yield f"走行 {name}", drive, stop, still


def _score(decide_yes: Callable[[str], bool], yes: Sequence[str], no: Sequence[str]):
    missed = [t for t in yes if not decide_yes(t)]
    wrong = [t for t in no if decide_yes(t)]
    return len(yes) - len(missed), len(no) - len(wrong), missed, wrong


async def _rules(client) -> Dict[str, Callable[[str], bool]]:
    """今の規則の判定（同期で読めるよう、意味の近さは先に求めておく）"""
    from src.agents.body_context import state_topics
    from src.agents.learning_talk import learning_topic
    from src.agents.self_question import asks_about_me
    from src.agents.window_guide import guide, prepare_meaning

    texts = {t for _, yes, no in (*_window_sets(), *_self_sets()) for t in (*yes, *no)}
    about_me = {}
    for text in texts:
        if client is not None:
            await prepare_meaning(text, client)
        about_me[text] = await asks_about_me(text, client)
    return {
        "operator": lambda t: learning_topic(t) is None and guide(t) is not None,
        "about_me": lambda t: about_me.get(t, False),
        "state": lambda t: bool(state_topics(t)),
    }


def _embed_all(client, texts: Sequence[str]) -> Dict[str, np.ndarray]:
    made = client.embed(list(texts), timeout=300.0)
    if made is None:
        raise SystemExit("埋め込みを作れなかった")
    return {t: np.asarray(v) for t, v in zip(texts, made.vectors)}


async def main(use_meaning: bool, show_closed: bool = False) -> None:
    sys.stdout.reconfigure(errors="replace")
    rows = labeled()
    client = None
    vectors = None
    if use_meaning:
        from src.agents import window_meaning
        from src.agents.window_meaning import shared_meaning
        from src.neuracpu.client import shared_client

        client = shared_client()
        await asyncio.to_thread(client.ensure_started)
        await asyncio.to_thread(shared_meaning.build, client)
        from src.agents.self_question import self_meaning

        await asyncio.to_thread(self_meaning.build, client)
        window_meaning.KEEP = 10_000
        table = _embed_all(client, [t for t, _ in rows])
        vectors = np.stack([table[t] for t, _ in rows])

    print(f"例文 {len(rows)} 文、種類 {len(NAMES)}")
    results = cross_validate(rows, vectors)
    best = max(results, key=lambda w: results[w][0])
    for (r, w), (right, _) in results.items():
        mark = " ← 最も良い" if (r, w) == best else ""
        print(f"交差検証 正則化 {r} 重み {w}: {right}/{len(rows)} ({right / len(rows):.0%}){mark}")
    print("種類ごと:", ", ".join(f"{k} {v}" for k, v in results[best][1].items()))

    rules = await _rules(client)
    best_ridge, best_weight = best
    char = CharIntent(rows, best_ridge)
    meaning = MeaningIntent(vectors, [label for _, label in rows]) if vectors is not None else None
    sets = [*_window_sets(), *_self_sets(), *_state_sets()]
    question_vectors = {}
    if meaning is not None:
        every = {t for _, yes, no in sets for t in (*yes, *no)}
        every |= {t for texts in SEALED.values() for t in texts}
        every |= {t for _, *groups in _drive_sets() for texts in groups for t in texts}
        every |= {t for texts in DRIVE_WORDS_SEALED.values() for t in texts}
        question_vectors = _embed_all(client, sorted(every))

    from src.agents.body_context import state_topics
    from src.agents.intent_judge import _turn_sure, guide_for_turn, state_allowed
    from src.agents.learning_talk import learning_topic

    def intent_of(text: str):
        scores = meaning.scores(question_vectors[text]) if meaning is not None else None
        return decide(char.scores(text), scores, best_weight)

    def label_of(text: str) -> str:
        return intent_of(text).label

    found = out_of_fold(rows, vectors, best_ridge, best_weight)
    limits = thresholds(found)
    print()
    print(f"点数の差のしきい値（その種類を選んだ時の誤りが {MAX_ERROR:.0%} 以下。交差検証から）:")
    for name in NAMES:
        limit = limits[name]
        picks = [m for _, got, m in found if got == name]
        if limit is None:
            print(f"  {name}: 届かない（選んだ {len(picks)} 回）")
        else:
            covered = sum(m >= limit for m in picks)
            print(f"  {name}: {limit:.3f}（選んだ {len(picks)} 回のうち {covered} 回が上）")

    def confident(text: str):
        intent = intent_of(text)
        limit = limits[intent.label]
        if intent.label in NEVER or meaning is None:
            return None  # 実際の会話（intent_judge.IntentJudge.sure）と同じ
        return intent if limit is not None and intent.margin >= limit else None

    print()
    sealed_right = 0
    per_label = []
    for label, texts in SEALED.items():
        hits = sum(label_of(t) == label for t in texts)
        sealed_right += hits
        per_label.append(f"{label} {hits}/{len(texts)}")
    total = sum(map(len, SEALED.values()))
    print(f"封をした組（13の種類）: {sealed_right}/{total} ({sealed_right / total:.0%})")
    print("  " + ", ".join(per_label))

    print()
    print(
        "| 組 | 今の規則: 当たり / 外れなかった | 判定器: 当たり / 外れなかった | 自信がある時だけ判定器、ほかは規則 | 判定器が決めた数 |"
    )
    print("|---|---|---|---|---|")
    details = []
    for name, yes, no in sets:
        if name.startswith("担当"):
            rule, mine = rules["operator"], lambda t: label_of(t) == "operator"
        elif name.startswith("この車"):
            rule, mine = rules["about_me"], lambda t: label_of(t) in ABOUT_ME
        else:
            rule, mine = rules["state"], lambda t: label_of(t) == "state"
        r = _score(rule, yes, no)
        m = _score(mine, yes, no)

        def both(t, name=name, rule=rule):
            """実際の会話と同じ判断（intent_judge の guide_for_turn、state_allowed など）"""
            sure = confident(t)
            token = _turn_sure.set(sure.label if sure is not None else None)
            try:
                if name.startswith("担当"):
                    return learning_topic(t) is None and guide_for_turn(t) is not None
                if name.startswith("この車"):
                    return sure.label in ABOUT_ME if sure is not None else rule(t)
                return state_allowed() and bool(state_topics(t))
            finally:
                _turn_sure.reset(token)

        c = _score(both, yes, no)
        decided = sum(confident(t) is not None for t in (*yes, *no))
        print(
            f"| {name} | {r[0]}/{len(yes)}、{r[1]}/{len(no)} | {m[0]}/{len(yes)}、{m[1]}/{len(no)} "
            f"| {c[0]}/{len(yes)}、{c[1]}/{len(no)} | {decided}/{len(yes) + len(no)} |"
        )
        details.append((name, m[2], m[3]))
    print()
    print(
        "| 走行の組 | 走る指示を「走行」に | 止まる指示を「停止」に | 動いてはいけない発言で、走行と停止を選ばない |"
    )
    print("|---|---|---|---|")
    moves = ("drive", "stop")
    for name, drive, stop, still in _drive_sets():
        driven = sum(label_of(t) == "drive" for t in drive)
        stopped = sum(label_of(t) == "stop" for t in stop)
        moved = [t for t in still if label_of(t) in moves]
        print(
            f"| {name} | {driven}/{len(drive)} | {stopped}/{len(stop)} | "
            f"{len(still) - len(moved)}/{len(still)} |"
        )
        missed = [t for t in (*drive, *stop) if label_of(t) not in moves]
        details.append((name, missed, moved))
    print()
    from src.agents.stop_intent import StopIntent, parse_stop_intent
    from src.agents.utterance_rules import fast_motion

    print(
        "走行の語の封をした組（判定器 / 規則: 走行は LLM を呼ばない即答 fast_motion、停止は parse_stop_intent）:"
    )
    moves = ("drive", "stop")
    for group, texts in DRIVE_WORDS_SEALED.items():
        labels = [label_of(t) for t in texts]
        rule_move = sum(fast_motion(t) is not None for t in texts)
        rule_stop = sum(parse_stop_intent(t) != StopIntent.NONE for t in texts)
        print(
            f"  {group}: 判定器 走行 {labels.count('drive')}、停止 {labels.count('stop')}、"
            f"ほか {sum(x not in moves for x in labels)} / {len(texts)}"
            f"（規則 即答の走行 {rule_move}、停止 {rule_stop}）"
        )
        sure = [confident(t) for t in texts]
        print(
            "    自信がある時: "
            + ", ".join(f"{i.label}" for i in sure if i is not None)
            + f"（{sum(i is not None for i in sure)}/{len(texts)}）"
        )
    print()
    for name, missed, wrong in details:
        if name in CLOSED and not show_closed:
            continue  # 判定器の例文を足すのに使わない組は、外れた文を見ない
        for text in missed:
            print(f"  判定器が拾えない [{name}] {text} -> {label_of(text)}")
        for text in wrong:
            print(f"  判定器が取り違えた [{name}] {text} -> {label_of(text)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1つの判定器を今の規則と比べる（LLM は使わない）")
    parser.add_argument("--meaning", action="store_true", help="NeuraCPU の埋め込みも使う")
    parser.add_argument("--show-closed", action="store_true", help="使わない組の外れた文も出す")
    args = parser.parse_args()
    asyncio.run(main(args.meaning, args.show_closed))
