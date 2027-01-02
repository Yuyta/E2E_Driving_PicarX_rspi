"""統合チャットが調べる、プロジェクトの文書。語の重なりだけで探す。

答えるのは今の仕様なので、質問のたびにファイルの更新を確かめ、変わっていれば読み直す（Control
Center を起動し直さなくてよい）。開発の予定（ROADMAP）と、仕様書の中の計画の節は読まない。

文書は手元の数本で合わせて十数万文字なので、Control Center の中で探せる。NeuraCPU の検索サーバーは
使わない（会話の窓口と両方を開いた時に、検索サーバーが2つ動くのを避ける）。

利用者が `python/data/knowledge` に置いた資料は、ロボットとの会話の資料なので調べない（D-10）。
"""

import math
import re
import threading
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

PYTHON_DIR = Path(__file__).resolve().parents[2]
MANUAL = PYTHON_DIR / "src" / "gui" / "web" / "static" / "manual.html"
KNOWLEDGE = PYTHON_DIR / "src" / "agents" / "knowledge"
SPECIFICATIONS = PYTHON_DIR.parent / "docs" / "ja"
ENGLISH_SPECIFICATIONS = PYTHON_DIR.parent / "docs" / "en"
DOCUMENTS: Tuple[Tuple[str, Path], ...] = (
    ("操作マニュアル", MANUAL),
    ("画面の説明", KNOWLEDGE / "picarx_screens.md"),
    ("会話の画面の説明", KNOWLEDGE / "picarx_profile.md"),
    ("仕様書", SPECIFICATIONS / "APPLICATION_SPECIFICATION.md"),
    ("自律走行と学習の仕様書", SPECIFICATIONS / "E2E_SPECIFICATION.md"),
)
# 英語の質問には、同じ内容の英語の文書で答える（`画面の説明` は日本語だけなので、読まない）
ENGLISH_DOCUMENTS: Tuple[Tuple[str, Path], ...] = (
    ("Manual", MANUAL.with_name("manual.en.html")),
    ("Specification", ENGLISH_SPECIFICATIONS / "APPLICATION_SPECIFICATION.md"),
    ("Autonomous driving and training", ENGLISH_SPECIFICATIONS / "E2E_SPECIFICATION.md"),
)
# 仕様書の中の、今の仕様ではない節（見出しに含まれる語）。下の見出しもまとめて読まない
NOT_SPECIFICATION = ("開発ロードマップについて", "計画中の機能", "の購入と取り付け")
ENGLISH_NOT_SPECIFICATION = (
    "About the development roadmap",
    "Planned features",
    "Buying and fitting equipment",
)
# ロボットに話しかける時の例文。小さな LLM は、例の質問をそのまま答えに書き写す（2026-12-16）ので、
# 会話の仕方を聞かれた時だけ見せる。「…？」「…教えて」と、表の左の列の質問
EXAMPLES = re.compile(r"(?:「[^「」]*(?:[?？]|教えて)」[、や]?)+|(?m:(?<=^\| )[^|\n]*[?？](?= \|))")
EXAMPLE_MARK = "（質問の例）"
ENGLISH_EXAMPLE_MARK = "(an example question)"
ABOUT_TALKING = re.compile(
    r"会話|話しかけ|話す|声|聞き方|言い方|(?:何|なん)(?:と|て|って)(?:言|聞)"
)
ENGLISH_ABOUT_TALKING = re.compile(
    r"\b(?:talk\w*|speak\w*|spoken|say|voice|conversations?|"
    r"ask (?:it|the (?:car|robot)|picar-?x))\b",
    re.I,
)
MAX_PASSAGE = 700
ENGLISH_MAX_PASSAGE = 1400  # 英語は、同じ内容で文字数が2倍ほどになる
TITLE_WEIGHT = 4
# BM25 の決まった値
K1, B = 1.2, 0.6

WORD = re.compile(r"[A-Za-z0-9_.]+")
JAPANESE = re.compile(r"[ぁ-ヿ㐀-鿿ー]+")
# どの質問にも出る言い回し。探す手がかりにならない
COMMON = re.compile(
    r"教えて|ください|どうすれば|どうやって|どこ|どれ|どの|なに|何|いつ|ですか|ますか|って|"
    r"する|した|には|とは|ある|いる|です|ます"
)


# 質問の言い方と、資料の書き方の対応。質問に左の語があれば、右の語も弱めに探す
SYNONYMS = (
    ("段差|落ち", "床センサー グレースケール 段差検知"),
    ("障害物|ぶつか|壁", "超音波 距離 衝突"),
    ("大きさ|サイズ|何かける何", "解像度 サイズ 入力"),
    ("保存|残る|残す|置いて|しまって", "保存先 記録先 ファイル"),
    ("記憶|会話の履歴|覚え", "記憶 DB SQLite memory"),
    ("配る|配った|送る|入れ替え", "デプロイ 配置"),
    ("戻す|戻し", "ロールバック 1つ前の版"),
    ("採用|不採用|却下", "採否 有効 却下"),
    ("集め|録画|録る", "走行データ収集 セッション"),
    ("手助け|助けた|手を出", "人の介入"),
    ("受か|合格|落ちる", "ゲート試験 合格率 基準"),
    ("切れ|途切れ|つながらな", "期限 TTL 途絶 停止"),
    ("声|話した言葉|聞き取", "音声 文字起こし Whisper"),
    ("自分で走|自動で走|自動運転", "自律走行 autopilot"),
    ("行き先|目的地", "目的地 場所 未実装"),
    ("画像|写真", "フレーム カメラ"),
    ("ラベル", "データ確認・ラベル 注釈"),
)
SYNONYM_WEIGHT = 0.4
ENGLISH_SYNONYMS = (
    ("cliff|drop|edge|stairs|fall", "floor sensor grayscale cliff drop"),
    ("obstacle|wall|hit|crash|collision", "ultrasonic distance obstacle"),
    ("size|resolution|big", "resolution size input"),
    ("save|stored?|kept|keep|where", "saved stored kept folder file"),
    ("send|upload|install|put|copy", "deploy send"),
    ("undo|revert|previous|go back", "undo roll back previous version"),
    ("approve|accept|reject|adopt", "stage approved rejected candidate"),
    ("collect|record", "collect driving data session recording"),
    ("takes? over|human|help", "human intervention"),
    ("pass|fail", "gate test pass rate required"),
    ("disconnect|lost|connection", "ttl connection lost stop"),
    ("voice|speech|microphone", "voice speech recognition microphone"),
    ("by itself|self.?driving|autonomous", "autonomous driving autopilot"),
    ("image|picture|photo", "frame camera image"),
    ("labell?s?|tag|annotat", "review label data annotation"),
)
# どの質問にも出る語。探す手がかりにならない
ENGLISH_COMMON = frozenset(
    "a an the i you we it its is are was were be been do does did done can could should would will "
    "may might must have has had of to in on at for from with by as and or not no if so than then "
    "that this these those there here what which who when where why how much many any some all "
    "my your our me us please tell show explain about into out up get let".split()
)


class Passage(NamedTuple):
    title: str  # 例: 操作マニュアル › Control Center の画面 › モデル
    href: Optional[str]  # Control Center の中のリンク
    text: str


class _ManualParser(HTMLParser):
    """見出し（h2・h3・ツール）ごとに本文を集める。表は1行を「見出し: 中身」の1行にする"""

    BREAKS = {"p", "li", "tr", "h2", "h3", "h4", "pre", "dt", "dd"}

    def __init__(self):
        super().__init__()
        self.sections: List[Dict] = []
        self._h2 = ""
        self._heading: Optional[str] = None
        self._tool = False

    def _open(self, anchor: Optional[str]) -> None:
        self.sections.append({"id": anchor, "h2": self._h2, "title": "", "text": []})

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        tool = tag == "div" and "tool" in (attrs.get("class") or "").split()
        if tag == "section" or tag == "h3" or tool:
            self._open(attrs.get("id"))
            self._tool = tool
        if tag == "h2" or tag == "h3" or (tag == "h4" and self._tool):
            self._heading = tag
        elif self.sections and tag in self.BREAKS:
            self.sections[-1]["text"].append("\n")

    def handle_endtag(self, tag):
        if tag == self._heading:
            if tag == "h2" and self.sections:
                self._h2 = self.sections[-1]["h2"] = self.sections[-1]["title"].strip()
            self._heading = None
            self._tool = False
        elif self.sections and tag in ("td", "th"):
            self.sections[-1]["text"].append(" ／ ")
        elif self.sections and tag in self.BREAKS:
            self.sections[-1]["text"].append("\n")

    def handle_data(self, data):
        if not self.sections:
            return
        section = self.sections[-1]
        if self._heading:
            section["title"] += data
        else:
            section["text"].append(data.replace("\n", " "))


def _lines(text: str) -> List[str]:
    lines = (re.sub(r"[ \t]+", " ", line).strip(" ／") for line in text.split("\n"))
    return [line for line in lines if line]


def _split(
    title: str, href: Optional[str], lines: Sequence[str], english: bool = False
) -> List[Passage]:
    """行の切れ目で MAX_PASSAGE 文字までに分ける。1行が長い時は文の切れ目でも分ける"""
    passages, current = [], []
    limit = ENGLISH_MAX_PASSAGE if english else MAX_PASSAGE
    sentence = r"(?<=[.!?] )" if english else r"(?<=。)"
    pieces = (
        piece
        for line in lines
        for piece in (re.split(sentence, line) if len(line) > limit else [line])
        if piece
    )
    for line in pieces:
        # 行をつなぐ改行も1文字ずつ数える
        if current and sum(len(part) + 1 for part in current) + len(line) > limit:
            passages.append(Passage(title, href, "\n".join(current)))
            current = []
        current.append(line)
    if current:
        passages.append(Passage(title, href, "\n".join(current)))
    return passages


def parse_manual(name: str, text: str, english: bool = False) -> List[Passage]:
    parser = _ManualParser()
    parser.feed(text)
    passages = []
    for section in parser.sections:
        title = re.sub(r"\s+", " ", section["title"]).strip()
        names = [name, *dict.fromkeys(n for n in (section["h2"], title) if n)]
        href = f"#/manual?s={section['id']}" if section["id"] else None
        passages += _split(" › ".join(names), href, _lines("".join(section["text"])), english)
    return passages


def parse_markdown(name: str, text: str, english: bool = False) -> List[Passage]:
    passages: List[Passage] = []
    path: List[str] = []
    lines: List[str] = []
    excluded = ENGLISH_NOT_SPECIFICATION if english else NOT_SPECIFICATION
    for line in [*text.splitlines(), "# "]:
        heading = re.match(r"(#{1,4}) (.*)", line)
        if not heading:
            lines.append(line)
            continue
        title = " › ".join([name, *path[1:]]) if len(path) > 1 else name
        if not any(word in part for part in path for word in excluded):
            passages += _split(title, None, _lines("\n".join(lines)), english)
        lines = []
        level = len(heading.group(1))
        path = [*path[: level - 1], heading.group(2).strip()]
    return passages


def tokens(text: str) -> List[str]:
    """英数字は語のまま、日本語は2文字ずつにする"""
    text = text.lower()
    found = [word.strip(".") for word in WORD.findall(text)]
    for run in JAPANESE.findall(text):
        found += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    return [token for token in found if token]


def english_tokens(text: str) -> List[str]:
    """英語の語。よく出る語を除き、複数形や -ing、-ed を落として同じ語にする"""
    found = []
    for word in (word.strip(".") for word in WORD.findall(text.lower())):
        if not word or word in ENGLISH_COMMON:
            continue
        if word.isalpha() and len(word) > 4:
            word = re.sub(r"ies$", "y", word)  # memories → memory
            word = re.sub(r"(?<=[a-z]{3})(?:ings?|ed|es|s|e)$", "", word)
            word = re.sub(r"([bdgmnprt])\1$", r"\1", word)  # stopping → stop
        elif word.isalpha() and len(word) == 4 and word.endswith("s") and word[-2] not in "su":
            word = word[:-1]
        found.append(word)
    return found


class Ranker:
    """文の一覧を、質問との語の重なり（BM25）で並べる"""

    def __init__(self, passages: Sequence[Passage], english: bool = False):
        self._english = english
        self._tokens = split = english_tokens if english else tokens
        self.passages = list(passages)
        self._counts = [Counter(split(p.text) + split(p.title) * TITLE_WEIGHT) for p in passages]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._mean = sum(self._lengths) / len(self._lengths) if self._lengths else 1.0
        self._documents = Counter(token for counts in self._counts for token in counts)

    def search(self, query: str, limit: int) -> List[Passage]:
        split = self._tokens
        asked = query if self._english else COMMON.sub(" ", query)
        wanted = dict.fromkeys(split(asked), 1.0)
        for pattern, words in ENGLISH_SYNONYMS if self._english else SYNONYMS:
            if re.search(rf"\b(?:{pattern})" if self._english else pattern, query, re.I):
                for token in split(words):
                    wanted.setdefault(token, SYNONYM_WEIGHT)
        scored = []
        for index, counts in enumerate(self._counts):
            score = 0.0
            for token in wanted.keys() & counts.keys():
                seen = self._documents[token]
                weight = math.log(1 + (len(self.passages) - seen + 0.5) / (seen + 0.5))
                norm = K1 * (1 - B + B * self._lengths[index] / self._mean)
                score += wanted[token] * weight * counts[token] * (K1 + 1) / (counts[token] + norm)
            if score > 0:
                scored.append((-score, index))
        found = [index for _, index in sorted(scored)[:limit]]
        # 同じ節の続きは、元の順でまとめる（表の見出しと中身が離れないように）
        titles = list(dict.fromkeys(self.passages[index].title for index in found))
        found.sort(key=lambda index: (titles.index(self.passages[index].title), index))
        return [self.passages[index] for index in found]


class ProjectDocs:
    """文書を読んで探す。ファイルが変わったら読み直す。読めない文書は飛ばす"""

    def __init__(self, documents: Sequence[Tuple[str, Path]] = DOCUMENTS, english: bool = False):
        self._documents = documents
        self._english = english
        self._stamp: Optional[tuple] = None
        self._ranker = Ranker([])  # 例文を伏せた文書
        self._with_examples = Ranker([])
        self._lock = threading.Lock()

    def _current_stamp(self) -> tuple:
        stamps = []
        for _, path in self._documents:
            try:
                stat = path.stat()
                stamps.append((stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def _load(self) -> None:
        with self._lock:
            stamp = self._current_stamp()
            if stamp != self._stamp:
                passages: List[Passage] = []
                for name, path in self._documents:
                    try:
                        text = path.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    parse = parse_manual if path.suffix == ".html" else parse_markdown
                    passages += parse(name, text, self._english)
                self._with_examples = Ranker(passages, self._english)
                mark = ENGLISH_EXAMPLE_MARK if self._english else EXAMPLE_MARK
                self._ranker = Ranker(
                    [p._replace(text=EXAMPLES.sub(mark, p.text)) for p in passages],
                    self._english,
                )
                self._stamp = stamp

    def search(self, query: str, limit: int) -> List[Passage]:
        self._load()
        about_talking = ENGLISH_ABOUT_TALKING if self._english else ABOUT_TALKING
        ranker = self._with_examples if about_talking.search(query) else self._ranker
        return ranker.search(query, limit)
