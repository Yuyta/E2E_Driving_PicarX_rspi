"""統合チャット v1 の提案。ツールの起動の画面と、モデルの採否の画面を、値を入れて開くボタン。

押して実行するのは利用者（2026-12-18 に利用者が決定）。ここは何も実行せず、画面を開くための
値を返すだけ。開いた画面では、今までと同じ確認（車体が動く時のチェック、Pi のモデルが変わる時の
確認、有効・却下の理由）を必ず通る。

LLM を使わず、規則で決める（どの AI を選んでも同じ提案になり、引数のパスを外へ送らない）:
- 頼み（「〜したい」「〜して」）か、やり方の質問（「〜するには？」「手順」）の時だけ提案する。
  状況や記録の質問（「合格の条件は？」「いつデプロイした？」）には付けない
- ツールは、名前と言い換え（_ALIASES）で決める。版（v006）や「使用中のモデル」は引数に入れる
- 採否は、版と採否の言葉（有効、却下、廃止、候補）がそろった頼みの時だけ。今と同じ採否でも開く
  （画面に今の採否が出る）
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from src.operator_chat.language import listed, say, shown
from src.workflows import WORKFLOWS, Workflow

# 頼み、やり方の質問。「比べて」「教えて」だけは、チャットが答える頼みなので入れない
_REQUEST = re.compile(
    r"(?:し|やり|始め|実行し|動かし|かけ|走らせ|送り|集め|作り|取り込み|描き直し|登録し|戻し|開き|"
    r"起動し|回し|検証し|集計し|測り|学習させ|有効にし|却下し|廃止にし|候補にし|デプロイし)"
    r"(?:たい|て(?:ください|ほしい|くれる|もらえる|よ)?(?:[。！!？?]|$))|"
    r"(?:かけて|回して|戻して|集めて|開いて|集計して|検証して|取り込んで|始めて|登録して|"
    r"送って|描き直して|して)(?:[。！!？?]|$)|"
    r"(?:する|やる|始める|実行する|起動する|送る|かける|戻す|集める|開く|作る)には|"
    r"(?:手順|やり方|方法|どうやって(?:実行|起動|始め|やる|送))|お願い|"
    # 動詞を並べずに、文の終わりの形で頼みを見分ける（言い換えの組で、動詞の一覧から漏れた。
    # 2026-12-18）。「〜って？」（「ゲート試験って？」）は「？」で終わるので入らない。
    # 「比べて」「教えて」は、チャットが答える頼み
    r"(?<!比べ)(?<!教え)(?:て|んで)(?:ください|ほしい|くれる|くれない|もらえる|よ)?[。！!]?$|"
    r"(?:て|んで)(?:くれる|くれない|もらえる)[？?]$|"
    r"たい(?:です|んだけど|んですが)?[。！!]?$|ことにする[。！!]?$"
)
# やり方の質問。手順や条件の説明が要るので、LLM にも答えさせる
_HOW = re.compile(r"には[?？]?$|には(?:どう|何)|手順|やり方|方法|どうやって|どうすれば")
# 判断を聞く質問（「採用した方がいい？」）。決めるのは利用者なので、ボタンは付けない
_ADVICE = re.compile(r"た方が|べき|していい[？?]|かな[？?]?$|なぜ|どうして")

# ツールの名前のほかの言い方。長く一致したものを選ぶ。
# 決まった言い回しを並べるより、「何を（Pi、車、モデル、記録）」と「どうする（入れる、戻す、
# 持ってくる）」の組で書く（名前を使わない言い換えで 3/20 だった。2026-12-18）
_CAR = r"(?:Pi|パイ|車)"
_ALIASES: Dict[str, str] = {
    "m1_check": r"安全機能を(?:確認|確かめ)",
    "m3_check": r"動きを?(?:計測|測)|校正",
    "speed_check": r"回り始める速度",
    "body_add": r"車体の版を(?:登録|追加)|新しい車体の版",
    "collector": (
        r"走行データを(?:集め|記録)|(?<!自動で)(?<!自動で走行)データを(?:集め|録|取)|"
        r"走りを?(?:録|記録)"
    ),
    "auto_collector": r"自動で(?:走行)?データを集め|自動収集",
    "place_carry": r"場所の画像を?集め",
    "data_viewer": (
        r"データ確認|ラベルを(?:付け|直)|(?:集めた|走行の?)?(?:画像|フレーム|データ)を(?:見|眺め)"
    ),
    "manifest": r"マニフェスト",
    "train": (
        r"モデルを?学習|学習(?:させ|を回|し直|を始め)|新しいモデルを作|"
        r"モデルを?(?:鍛え|作り直|育て)"
    ),
    "cross_validate": r"交差検証(?!の比較|の結果)",
    "compare_cv": r"交差検証の比較",
    "gate": (
        r"ゲート試験|合否を?(?:確か|見|調べ)|合格するか|"
        r"(?<!交差)(?<!オフライン)試験(?:し|を(?:し|受け))"
    ),
    "bundle": r"バンドル",
    "deploy_push": (
        rf"{_CAR}\s*(?:へ|に)\s*(?:送|デプロイ|配)|デプロイ|使用中にする|"
        rf"{_CAR}[^。？?]{{0,15}}?(?:入れ|載せ|積|送り?込)"
    ),
    "deploy_rollback": (
        r"(?:1つ|一つ)?前の(?:版|モデル)に戻|(?:Pi の)?モデルを(?:1つ|一つ)?前に戻|ロールバック|"
        r"(?:モデル|版)[^。]{0,6}(?:元|前)に戻|(?:元|前|さっき|以前)[^。]{0,10}(?:モデル|版)[^。]{0,4}戻"
    ),
    "deploy_list": (
        r"Pi の(?:モデル|版)の一覧|Pi に入っている(?:版|モデル)|"
        rf"{_CAR}[^。]{{0,20}}一覧|一覧[^。]{{0,10}}{_CAR}"
    ),
    "pi_autopilot": r"自律走行|(?:ひとり|一人|自分)で走|勝手に走",
    "deploy_pull_runs": (
        r"走行記録を?\s*(?:Pi\s*から)?\s*取り込|"
        r"(?:走った|走行の?)記録[^。]{0,12}(?:持って|取り込|取って|コピー|吸い上)"
    ),
    "interventions": r"介入(?:率|の回数)を?集計",
    "map_replay": r"地図を?描き直",
    "pi_server_start": (
        rf"走行サーバーを起動|(?:{_CAR}|走行)[^。]{{0,6}}サーバーを?"
        r"(?:起動|立ち上げ|上げ|動かし|始め)"
    ),
    "pi_server_stop": (
        rf"走行サーバーを(?:止め|停止)|(?:{_CAR}|走行)[^。]{{0,6}}サーバーを?"
        r"(?:止め|停止|落と|切)"
    ),
    "pi_server_install": (
        r"走行サーバーを?[^。]{0,12}(?:入れ替え|入れかえ|更新|新しく|新しい版)|"
        r"新しい走行サーバーを?[^。]{0,10}(?:入れ|送|配)"
    ),
    "pi_server_rollback": r"走行サーバーを?[^。]{0,16}(?:戻|ロールバック)",
}
# 一般の言葉と重なる名前（「モデル比較」は比べてほしいだけのことが多い）は、名前では選ばない
_NOT_BY_TITLE = {"registry_compare", "app"}

_STAGE_WORDS = (
    ("approved", r"有効に|採用(?!しない|せず)|使うことに"),
    ("rejected", r"却下|不採用|ボツ|採らない|採用しない"),
    ("archived", r"廃止|アーカイブ|もう使わない|しまって|お蔵入り"),
    ("candidate", r"候補に"),
)
_VERSION = re.compile(r"(?<![A-Za-z0-9])(v\d{3})(?!\d)")
_DEPLOYED = re.compile(r"使用中|今の(?:モデル|版)|Pi で使っている")
_MODEL_ARG = re.compile(r"models/[A-Za-z0-9_.-]+")
MAX_PROPOSALS = 2


@dataclass(frozen=True)
class Proposal:
    kind: str  # launch / stage
    label: str  # ボタンの文字
    workflow: str = ""
    args: str = ""
    version: str = ""
    stage: str = ""

    def public(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v}


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _match_length(workflow: Workflow, text: str) -> int:
    """ツールの名前か言い換えが文に一致した長さ。一致しなければ 0"""
    best = 0
    if workflow.id not in _NOT_BY_TITLE and workflow.title in text:
        best = len(workflow.title)
    alias = _ALIASES.get(workflow.id)
    if alias:
        for found in re.finditer(alias, text):
            best = max(best, len(found.group(0)))
    return best


def _next_version(models: Sequence[Dict[str, Any]]) -> str:
    numbers = [int(n) for m in models for n in re.findall(r"\d+", str(m.get("version", "")))[:1]]
    return f"v{(max(numbers) if numbers else 0) + 1:03d}"


def _args(workflow: Workflow, text: str, catalog: Dict[str, Any]) -> str:
    args = workflow.arguments
    if not _MODEL_ARG.search(args):
        return args
    models = catalog.get("models") or []
    if workflow.id == "train":
        return _MODEL_ARG.sub(f"models/{_next_version(models)}", args)
    versions = {m["version"] for m in models}
    named = [v for v in _VERSION.findall(text) if v in versions]
    deployed = (catalog.get("summary") or {}).get("deployed", {}).get("version")
    version = named[0] if named else deployed if _DEPLOYED.search(text) else None
    return _MODEL_ARG.sub(f"models/{version}", args, count=1) if version else args


def _stage(text: str, catalog: Dict[str, Any]) -> Optional[Proposal]:
    versions = {m["version"]: m for m in catalog.get("models") or []}
    named = [v for v in _VERSION.findall(text) if v in versions]
    if len(named) != 1:
        return None
    for stage, words in _STAGE_WORDS:
        if re.search(words, text):
            label = say("{0} の採否の画面を開く", named[0])
            return Proposal("stage", label, version=named[0], stage=stage)
    return None


def propose(text: str, catalog: Dict[str, Any]) -> List[Proposal]:
    """頼みかやり方の質問なら、開く画面の提案（最大2つ）。そうでなければ空"""
    text = _plain(text)
    if not _REQUEST.search(text) or _ADVICE.search(text):
        return []
    stage = _stage(text, catalog)
    if stage is not None:
        return [stage]
    scored = [(_match_length(w, text), w) for w in WORKFLOWS]
    scored = [(length, w) for length, w in scored if length]
    if not scored:
        return []
    best = max(length for length, _ in scored)
    chosen = [w for length, w in scored if length == best][:MAX_PROPOSALS]
    return [
        Proposal(
            "launch",
            say("「{0}」の起動の画面を開く", shown(w.title)),
            w.id,
            _args(w, text, catalog),
        )
        for w in chosen
    ]


def missing_version_answer(text: str, catalog: Dict[str, Any]) -> Optional[str]:
    """記録にない版の採否を変える頼みなら、その版がないことを伝える文。そうでなければ None。

    LLM に任せると、Gemini は「v005 を廃止にしたい」を開発の予定の質問とみて断った（2026-12-23）
    """
    text = _plain(text)
    if not _REQUEST.search(text) or _ADVICE.search(text):
        return None
    if not any(re.search(words, text) for _, words in _STAGE_WORDS):
        return None
    versions = [str(m["version"]) for m in catalog.get("models") or []]
    named = list(dict.fromkeys(_VERSION.findall(text)))
    if not named or any(version in versions for version in named):
        return None
    known = say("モデルの記録はまだありません。")
    if versions:
        known = say("今ある版は {0} です。", listed(versions))
    return say("{0} は記録にないので、採否を変えられません。{1}", listed(named), known)


def asks_how(text: str) -> bool:
    """やり方を聞く質問か（「Pi へ送るには？」）。頼み（「送って」）なら False"""
    return bool(_HOW.search(_plain(text)))


def proposal_answer(proposals: Sequence[Proposal]) -> str:
    """LLM の答えが使えない時の、ボタンの説明の文"""
    first = proposals[0]
    if first.kind == "stage":
        return say(
            "{0} の採否は、下のボタンで開く画面で変えられます。"
            "理由を書いてから、保存を押してください。",
            first.version,
        )
    title = next((w.title for w in WORKFLOWS if w.id == first.workflow), first.workflow)
    return say(
        "「{0}」は Control Center のツールで行います。下のボタンで起動の画面を開けます。"
        "引数を確かめてから、起動を押してください。",
        shown(title),
    )


def note_for_llm(proposals: Sequence[Proposal]) -> str:
    """LLM に伝える、画面が付けるボタン。引数（パス）は送らず、ツールの名前だけにする"""
    if not proposals:
        return ""
    names = listed(p.label for p in proposals)
    return say(
        "# この返事の下に画面が付けるボタン\n{0}\n"
        "ボタンは画面を開くだけで、押して実行するのは利用者です。この節は書き写さず、"
        "質問に答えてください。",
        names,
    )
