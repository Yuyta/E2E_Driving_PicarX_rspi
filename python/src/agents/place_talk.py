"""会話で場所の名前を教える・聞く（ROADMAP の M4）。LLM を呼ばずに、決まった形の発言だけを扱う。

「ここはキッチンだよ」で場所グラフ（src/e2e/places/graph.py）に覚え、「ここはどこ？」で最後に
教わった場所を答える。どのモデルの Agent も LLM の前にここを通るので、答え方と保存先が同じになる。

- 部屋だと分かる名前（キッチン、たろうの部屋）はすぐ覚える。
  分からない言葉（「ここは研究基地だよ」）は「覚えますか？」と確かめてから覚える。「ここは寒いね」「ここは広い部屋だね」は場所の名前にしない
- 消す時は必ず確かめる。つながりや通った記録も一緒に消えるため
- 車は場所をまだ見分けられない。「ここはどこ？」には、いつ教わったかを添えて答える。立ち入らない印も
  覚えるだけで、近づいた時に止まるわけではないことを伝える
- 場所の名前は Gemini へ送らない（ROADMAP の D-10）。返事に LOCAL_ONLY の印を付け、Gemini へ渡す
  履歴と、会話の記憶から外す
- 「キッチンに行って」は走らない。行き先への移動（src/behavior）は、今いる場所を
  確かめる手段ができてからつなぐ（「行って」だけを見て前進しないように）
"""

import re
import threading
import time
from datetime import datetime
from typing import Callable, NamedTuple, Optional

from src.e2e.places.graph import Place, PlaceError, PlaceGraph, PlaceStore

# 返事の AIMessage に付ける印。この返事と、その直前の発言は PC の外へ送らない
LOCAL_ONLY = "local_only"
# 確かめる質問に「はい」と答えられる長さ。時間がたった「はい」で覚えたり消したりしない
CONFIRM_SEC = 60.0
MAX_TEXT = 60

# 部屋だと分かる名前の終わり
ROOM = (
    r"(?:キッチン|台所|リビング(?:ルーム)?|ダイニング(?:ルーム|キッチン)?|居間|茶の間|寝室|ベッドルーム|"
    r"玄関|廊下|階段|踊り場|浴室|お?風呂(?:場)?|バスルーム|脱衣所|洗面所|洗面台|お?トイレ|お?手洗い|"
    r"和室|洋室|書斎|仏間|客間|土間|縁側|押し?入れ|クローゼット|納戸|物置|倉庫|車庫|ガレージ|ベランダ|"
    r"バルコニー|テラス|庭|ロフト|屋根裏|地下室|パントリー|オフィス|事務所|会議室|ルーム|部屋|室|"
    r"スペース|コーナー|エリア|置き場|作業場|遊び場|駐車場|工場)"
)
# 名前の前に付いてよいもの。「広い」「静かな」「寝る」のように説明する言葉は含めない
SURE_NAME = re.compile(rf"(?:[^\s、。]{{1,10}}の)?[一-龥々ァ-ヶーA-Za-z0-9]{{0,8}}{ROOM}")
DESCRIBED = re.compile(r"[いなたる](?:部屋|室|場所|所|ところ|スペース|コーナー|エリア)$")
# 聞いている言葉や、その時だけ通じる言い方は名前にしない（「誰の部屋」「さっきの部屋」）
NOT_A_NAME = re.compile(
    r"何|誰|だれ|どこ|どの|どんな|さっき|昨日|前回|今日|^(?:いつも?の|ここ|この|その|あの)"
)
# 確かめれば名前にしてよい言葉の形（「秘密基地」「お母さんの席」「おもちゃ箱」）。文の一部を拾わない
WORDS = re.compile(
    r"[ぁ-んー]{0,5}(?:[一-龥々ァ-ヶーA-Za-z0-9]+(?:さん|ちゃん|くん)?(?:の|[きりちみけしえ]{1,2})?)+"
)
TOO_GENERAL = re.compile(
    r"(?:部屋|室|場所|所|ところ|家|うち|おうち|中|外|前|後ろ|うしろ|左|右|上|下|奥|横|隣|となり|"
    r"ここ|そこ|あそこ|どこ|こっち|そっち|あっち|これ|それ|あれ|こちら|そちら|あちら)"
)
# 場所の名前ではなく、様子や気持ちを言う言葉
NOT_A_PLACE = re.compile(
    r"何|なに|なん|どこ|どの|どんな|どう|誰|だれ|いつ|いくつ|いくら|[?？、。]|"
    r"大丈夫|安全|危険|静か|きれい|綺麗|無理|平気|邪魔|だめ|ダメ|駄目|十分|快適|安心|便利|不便|"
    r"好き|嫌い|きらい|苦手|大変|最高|最悪|普通|同じ|違う|行き止まり|段差|さっき|昨日|前回|"
    r"勝手|絶対|一番|以上|右折|左折|直進|まっすぐ|"
    r"(?:から|ので|けど|たら|なら|ます|です|って|[いたるうくすつぬむか])$"
)

_HERE_NOUN = (
    r"(?:ここ|この場所|この部屋|今の場所|今の部屋|"
    r"(?:今|いま)(?:いる|居る)(?:の|場所|部屋|ところ|所))"
)
# 「ね」「さ」は読点がある時だけ外す（「ここはさくらの部屋」を「くらの部屋」にしない）
_HERE = rf"{_HERE_NOUN}(?:の名前)?(?:(?:は|が|って)(?:[ねさ]?、)?|、)"
_END = r"(?P<end>なんだよ?ね?|なのよ?ね?|んだよ?ね?|だよね?|だね|だぞ|だ|ですよ|ですね|です|ね|よ)"
_CALLED = r"(?:という|っていう|って言う|と言う)(?:名前の)?(?:場所|部屋|ところ|所|名前)?"
_SAVE = r"(?:覚え|おぼえ|記憶し|登録し)(?:て|と)"
_TAIL = r"(?:おいて|いて)?(?:ください|下さい|くれる?|ね|よ|ほしい)*"
_N = r"「?(?P<name>[^「」]{1,24}?)」?"

TEACH = re.compile(
    rf"{_HERE}{_N}(?P<called>{_CALLED}|と(?=覚え|おぼえ))?{_END}?"
    rf"(?P<save>[、。\s]*{_SAVE}{_TAIL})?"
)
TEACH_AS = re.compile(
    rf"{_HERE_NOUN}を、?{_N}(?:という(?:名前|場所|部屋)(?:で|として|だと)?|として|って|と)"
    rf"(?:{_SAVE}|呼んで|名付けて|名づけて|して){_TAIL}"
)
NAME_HERE = re.compile(
    rf"{_HERE_NOUN}の名前を、?{_N}に(?:して|変えて|変更して|決めて|直して){_TAIL}"
)
CORRECT = re.compile(
    rf"{_HERE}[^「」]{{1,24}}?(?:じゃ|では)(?:なくて?、?|ない(?:よ|です|ね)?[、。\s]+){_N}{_END}?"
)
NOT_HERE = re.compile(
    rf"{_HERE}(?P<name>[^「」]{{1,24}}?)(?:じゃ|では)(?:ない|ありません)(?:よ|です|ね|んだ|んだよ)*"
)

# 「リビングに来たよ」。話している人だけが来たのかもしれないので、確かめてから覚える
ARRIVED = re.compile(
    rf"(?:(?:今|いま)(?:[ねは]?、)?)?{_N}(?:に|へ)(?:来た|きた|着いた|ついた|到着した|移動した)"
    r"(?:よ|ね|ところ|んだ|です|の)*"
)

ASK_HERE = re.compile(
    rf"(?:{_HERE_NOUN}(?:の名前)?(?:は|が|って)?、?(?:どこ|何の?部屋|なんの部屋|何て?いう(?:場所|部屋)|"
    r"なんて?いう(?:場所|部屋)|どの部屋|を?教えて|[?？])|(?:(?:あなた|君|きみ)は)?(?:今|いま)、?"
    r"(?:あなた|君|きみ)?は?(?:どこ|どの部屋)(?:に(?:いる|居る|います))?|"
    r"(?:(?:あなた|君|きみ)は)?どこに(?:いる|居る|います)|現在地は?(?:どこ|を?教えて)?)"
    r"(?:の|なの|か|ですか|んですか|だっけ|かな|か(?:分か|わか)(?:る|ります)か?|か教えて|"
    r"か(?:覚えて|知って)い?(?:る|ます)か?)?(?:ください)?"
)
LIST = re.compile(
    r"(?:(?:今|いま)?(?:知って|覚えて)い?る|教えた|覚えた|教わった|登録した)(?:場所|部屋)"
    r"(?:の名前)?(?:は|を|って)?(?:全部|ぜんぶ)?(?:どこ|何|なに|どれ|ある|言って|教えて|の一覧)?"
    r"(?:ください|ですか|なの|の|か)?|"
    r"(?:どの|どんな|何の|なんの)(?:場所|部屋)を(?:知って|覚えて)い?(?:る|ます)(?:の|か|んですか)?|"
    r"(?:場所|部屋)(?:の名前)?(?:は|を)(?:どれ|何|なに|いくつ|どこ)(?:くらい|ぐらい)?(?:を|まで)?"
    r"(?:知って|覚えて)い?(?:る|ます)(?:の|か|んですか)?"
)
ASK_KNOWN = re.compile(
    rf"{_N}(?:という(?:場所|部屋)|の場所|のこと)?(?:は|って|を)(?:知って|覚えて)い?(?:る|ます)(?:の|か|よね)?"
)
_MUST_NOT = r"(?:だめ|ダメ|駄目|いけない|いけません)"
NO_GO = re.compile(
    rf"{_N}(?:(?:に|へ|の中に)?は?(?:絶対に?|もう|勝手に)?(?:入ら|はいら|行か|いか|立ち入ら|近づか)ない"
    r"(?:で|ように(?:して)?)(?:ください|くれ|ほしい|ね|よ)*|"
    r"を(?:入らない|行かない|立ち?入り?禁止の?)(?:場所|部屋)?に(?:して|決めて)(?:ください|おいて|ね|よ)*|"
    rf"(?:に|へ)?は(?:立ち?入り?禁止|(?:入っ|行っ)(?:ちゃ|ては|たら){_MUST_NOT}|入れない(?:場所|部屋))"
    r"(?:だよ|です|だ|よ|ね|なんだ)*)"
)
GO_AGAIN = re.compile(
    rf"{_N}(?:に|へ)?は?(?:もう)?(?:入っ|行っ)ても(?:いい|良い|大丈夫|OK)(?:よ|です|ですよ|んだよ)*"
)
FORGET = re.compile(
    rf"{_N}(?P<place>(?:という|っていう)(?:場所|部屋)|の場所)?(?:のこと)?(?:を|は)"
    r"(?:忘れ|わすれ|消し|削除し)て(?:ください|いい|ほしい|ね|よ)*"
)
RENAME = re.compile(
    rf"{_N}(?:の名前を|という名前を|を)、?「?(?P<new>[^「」]{{1,24}}?)」?(?:という名前)?に"
    rf"(?:名前を)?(?:して|変えて|変更して|直して|改名して){_TAIL}"
)
ALIAS_OF = re.compile(
    r"「?(?P<new>[^「」]{1,24}?)」?(?:は|って(?:いうのは)?)、?"
    r"「?(?P<name>[^「」]{1,24}?)」?の(?:こと|別名|別の名前)(?:だよ|です|だ|ね|よ|なんだ)*"
)
ALSO_CALLED = re.compile(
    rf"{_N}(?:は|のことは|のことを|を)、?「?(?P<new>[^「」]{{1,24}}?)」?(?:と|って)も"
    r"(?:言う|いう|言います|いいます|呼ぶ|呼びます|呼んで)(?:よ|んだ|んだよ|の|ね)*"
)
GO_TO = re.compile(
    rf"(?:(?:今から|いまから|ちょっと|一緒に|じゃあ|では)、?)?{_N}(?:まで|に|へ|の(?:方|ほう)(?:に|へ))"
    r"(?:(?:行|い)(?:って|こう|ける|けます|けますか)|向かって|移動して|走って|戻って|もどって)"
    r"(?:きて|来て|みて)?(?:ください|くれる?|くれますか|もらえる|ほしい|よ|ね)*"
)
# 「見回して」（カメラを振る）とは別の、走って見て回る頼み
PATROL = re.compile(
    r"(?:(?:家|部屋|うち)(?:の中)?(?:を|の))?(?:見回り|パトロール)(?:を|に)?"
    r"(?:(?:行|い)って|して|お願い|できる|できます)"
    r"(?:きて|来て|みて)?(?:ください|くれる?|くれますか|もらえる|ほしい|します|か|よ|ね)*"
)

YES = re.compile(
    r"(?:はい|うん|ええ|そう|そうだよ|そうです|お願い|お願いします|いいよ|いいです|OK|オーケー|"
    r"覚えて|おぼえて|消して|忘れて|うん、?お願い|はい、?お願いします|それで(?:いい|お願い)(?:よ|します)?)"
    r"(?:ください|ね)?"
)
NO = re.compile(
    r"(?:いいえ|いや|ううん|違う|ちがう|違います|覚えなくて(?:いい|大丈夫)|消さないで|忘れないで)"
    r"(?:よ|です|ですよ)?"
)

UNREADABLE = "場所の記録を読み書きできませんでした。"
CANNOT_TELL = "まだ自分では場所を見分けられません。"
HOW_TO_TEACH = "その場所で「ここは{name}だよ」と教えてください。"
CANNOT_ENFORCE = "ただ、" + CANNOT_TELL + "近づいたら止めてください。"
TEACH_ME = "今いる場所の名前なら、「ここはキッチンだよ」のように教えてください。"
WHICH_PLACE = "どの場所か、「浴室には入らないで」のように名前で教えてください。"
DECLINED = "分かりました。そのままにします。"


class PlaceReply(NamedTuple):
    """場所の話への返事。kind は応答時間の記録と評価で読む道の名前、detail は画面にだけ出す理由"""

    text: str
    kind: str
    detail: str = ""


class _Pending(NamedTuple):
    """「はい」を待っている操作"""

    run: Callable[[], PlaceReply]
    since: float


def _clean(text: str) -> str:
    """句読点の違いで当たり外れが変わらないよう、終わりの記号と言いよどみを外す"""
    text = re.sub(r"^(?:えっと|えーと|あの|ねえ|ねぇ|あのね|そうだ)[、。\s]+", "", text.strip())
    return text.rstrip(" 　。．!！?？〜~…")


def clean_name(name: str) -> str:
    """「うちのキッチン」は「キッチン」として覚える"""
    return re.sub(r"^(?:うち|家|いえ|我が家|わが家|この家)の", "", name.strip(" 　、。「」"))


def is_sure_name(name: str) -> bool:
    """部屋だと分かる名前か（確かめずに覚えてよい）"""
    return (
        bool(SURE_NAME.fullmatch(name))
        and not TOO_GENERAL.fullmatch(name)
        and not DESCRIBED.search(name)
        and not NOT_A_NAME.search(name)
    )


def is_possible_name(name: str, explicit: bool = False) -> bool:
    """確かめれば場所の名前にしてよい言葉か。様子を言う言葉（寒い、静か）は違う。

    explicit は「〇〇と覚えて」のように名前だとはっきり言った時。ひらがなだけの名前も認める"""
    return (
        len(name) >= 2
        and bool(WORDS.fullmatch(name) or (explicit and re.fullmatch(r"[ぁ-んー]{2,10}", name)))
        and not TOO_GENERAL.fullmatch(name)
        and not NOT_A_PLACE.search(name)
        and not NOT_A_NAME.search(name)
        and not DESCRIBED.search(name)
    )


def _is_new_name(name: str) -> bool:
    return is_sure_name(name) or is_possible_name(name, explicit=True)


def when_text(iso: Optional[str], now: Optional[datetime] = None) -> str:
    """「今日の21時15分」「12月3日」のように、読み上げて分かる形にする"""
    try:
        at = datetime.fromisoformat(iso or "")
    except ValueError:
        return ""
    now = now or datetime.now()
    days = (now.date() - at.date()).days
    if days == 0:
        return f"今日の{at.hour}時{at.minute}分"
    if days == 1:
        return f"昨日の{at.hour}時{at.minute}分"
    return f"{at.month}月{at.day}日"


class PlaceTalk:
    """場所の話を聞き取って場所グラフに反映する。確かめている途中の操作を1つだけ持つ"""

    def __init__(self, store: Optional[PlaceStore] = None, clock=time.monotonic):
        self._store = store or PlaceStore()
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: Optional[_Pending] = None

    def handle(self, text: str) -> Optional[PlaceReply]:
        """場所の話なら返事を返す。違えば None（これまでどおり Agent が答える）"""
        asks = text.strip().endswith(("?", "？"))
        text = _clean(text)
        with self._lock:
            # 確かめた直後の発言だけを返事とみなす。別の話を挟んだ「はい」では動かさない
            pending, self._pending = self._pending, None
        try:
            if pending is not None and self._clock() - pending.since <= CONFIRM_SEC:
                if YES.fullmatch(text):
                    return pending.run()
                if NO.fullmatch(text):
                    return PlaceReply(DECLINED, "place:declined")
            if not text or len(text) > MAX_TEXT:
                return None
            return self._answer(text) if asks else self._tell(text) or self._answer(text)
        except PlaceError as error:  # 名前の重なりなど。文はそのまま伝えられる
            return PlaceReply(f"{error}。", "place:error")
        except (OSError, ValueError) as error:  # 壊れたファイルは書き換えずに残す
            return PlaceReply(UNREADABLE, "place:error", str(error))

    def propose(self, name: str) -> Optional[PlaceReply]:
        """LLM が「今いる場所」と読み取った名前。決まった形の発言ではないので、確かめてから覚える"""
        name = clean_name(name)
        if not (_is_new_name(name) or self._find(name) is not None):
            return None
        return self._ask(
            f"ここを「{name}」という場所として覚えますか？", lambda: self.teach(name), "place:ask"
        )

    def teach(self, name: str) -> PlaceReply:
        """今いる場所の名前を覚える。知っている名前なら、今いる場所だけを変える"""
        name = clean_name(name)
        with self._store.edit() as graph:
            place = graph.find(name)
            new = place is None
            if place is None:
                place = graph.add_place(name)
            graph.set_last_place(place.id)
        if new:
            return PlaceReply(f"ここは「{place.name}」ですね。覚えました。", "place:teach")
        note = "ここは入らない場所と教わっています。" if place.no_go else ""
        return PlaceReply(f"今は「{place.name}」にいるんですね。{note}", "place:here")

    # ------------------------------------------------------------------ 教える

    def _tell(self, text: str) -> Optional[PlaceReply]:
        return (
            self._tell_here(text)
            or self._tell_no_go(text)
            or self._tell_names(text)
            or self._tell_forget(text)
            or self._tell_go_to(text)
            or self._tell_patrol(text)
        )

    def _tell_here(self, text: str) -> Optional[PlaceReply]:
        for pattern in (CORRECT, TEACH_AS, NAME_HERE):
            match = pattern.fullmatch(text)
            if match:
                return self._teach_or_ask(match.group("name"), explicit=pattern is not CORRECT)
        match = NOT_HERE.fullmatch(text)
        if match:
            return self._not_here(match.group("name"))
        match = ARRIVED.fullmatch(text)
        if match:
            name = clean_name(match.group("name"))
            known = is_sure_name(name) or self._find(name) is not None
            return self.propose(name) if known else None
        match = TEACH.fullmatch(text)
        if not match:
            return None
        explicit = bool(match.group("called") or match.group("save"))
        # 「ここは天国だね」は感想のことが多い。部屋だと分かる名前の時だけ覚える
        agreeing = (match.group("end") or "") in ("だね", "ですね", "ね", "だよね")
        return self._teach_or_ask(match.group("name"), explicit, sure_only=agreeing)

    def _teach_or_ask(
        self, name: str, explicit: bool, sure_only: bool = False
    ) -> Optional[PlaceReply]:
        name = clean_name(name)
        if is_sure_name(name) or self._find(name) is not None:
            return self.teach(name)
        if not is_possible_name(name, explicit) or (sure_only and not explicit):
            return None
        return self.teach(name) if explicit else self.propose(name)

    def _not_here(self, name: str) -> Optional[PlaceReply]:
        """「ここはキッチンじゃないよ」。今いる場所がその名前だった時だけ、分からないことに戻す"""
        with self._store.edit() as graph:
            place = graph.find(clean_name(name))
            if place is None:
                return None
            if graph.last_place == place.id:
                graph.set_last_place(None)
        return PlaceReply(
            f"分かりました。ここは「{place.name}」ではないんですね。どこか教えてください。",
            "place:not_here",
        )

    def _tell_no_go(self, text: str) -> Optional[PlaceReply]:
        match = NO_GO.fullmatch(text)
        if match:
            name = clean_name(match.group("name"))
            if re.fullmatch(_HERE_NOUN, name):
                return PlaceReply(WHICH_PLACE, "place:ask")
            if self._find(name) is not None or is_sure_name(name):
                return self._mark_no_go(name)
            if not is_possible_name(name) or "近づか" in text:
                return None  # 「前には行かないで」「猫に近づかないで」
            return self._ask(
                f"「{name}」を、入らない場所として覚えますか？",
                lambda: self._mark_no_go(name),
                "place:ask",
            )
        match = GO_AGAIN.fullmatch(text)
        if match is None:
            return None
        with self._store.edit() as graph:
            place = graph.find(clean_name(match.group("name")))
            if place is None:
                return None
            graph.update_place(place.id, no_go=False)
        return PlaceReply(f"「{place.name}」は入ってもいい場所ですね。覚えました。", "place:go")

    def _mark_no_go(self, name: str) -> PlaceReply:
        with self._store.edit() as graph:
            place = graph.find(name) or graph.add_place(name)
            graph.update_place(place.id, no_go=True)
        return PlaceReply(
            f"「{place.name}」は入らない場所として覚えました。{CANNOT_ENFORCE}", "place:no_go"
        )

    def _tell_names(self, text: str) -> Optional[PlaceReply]:
        """名前を変える、別の呼び方を足す。知っている場所の時だけ（ロボットの名前の話と分ける）"""
        match = RENAME.fullmatch(text)
        if match:
            new = clean_name(match.group("new"))
            with self._store.edit() as graph:
                place = graph.find(clean_name(match.group("name")))
                if place is None or not _is_new_name(new):
                    return None
                old = place.name
                graph.update_place(place.id, name=new)
            return PlaceReply(f"「{old}」の名前を「{new}」に変えました。", "place:rename")
        for pattern in (ALSO_CALLED, ALIAS_OF):
            match = pattern.fullmatch(text)
            if not match:
                continue
            new = clean_name(match.group("new"))
            with self._store.edit() as graph:
                place = graph.find(clean_name(match.group("name")))
                if place is None or not _is_new_name(new):
                    continue
                graph.add_alias(place.id, new)
            return PlaceReply(f"「{place.name}」は「{new}」とも言うんですね。", "place:alias")
        return None

    def _tell_forget(self, text: str) -> Optional[PlaceReply]:
        match = FORGET.fullmatch(text)
        if not match:
            return None
        name = clean_name(match.group("name"))
        place = self._find(name)
        if place is None:
            if match.group("place"):
                self._store.load()  # 読めない時に「覚えていません」と答えない
                return PlaceReply(f"「{name}」という場所は覚えていません。", "place:unknown")
            return None  # 「好きな色は忘れて」は会話の記憶の話

        def remove() -> PlaceReply:
            with self._store.edit() as graph:
                removed = graph.remove_place(place.id)
            return PlaceReply(f"「{removed.name}」を忘れました。", "place:forget")

        return self._ask(f"「{place.name}」という場所を忘れますか？", remove, "place:ask")

    def _tell_go_to(self, text: str) -> Optional[PlaceReply]:
        match = GO_TO.fullmatch(text)
        if not match:
            return None
        name = clean_name(match.group("name"))
        place = self._find(name)
        if place is None and not is_sure_name(name):
            return None  # 「前に行って」「後ろに行って」は走行の指示
        if place is not None and place.no_go:
            return PlaceReply(
                f"「{place.name}」は入らない場所と教わったので、行きません。", "place:go_to"
            )
        shown = place.name if place is not None else name
        return PlaceReply(f"「{shown}」まで自分で行くことは、まだできません。", "place:go_to")

    @staticmethod
    def _tell_patrol(text: str) -> Optional[PlaceReply]:
        if not PATROL.fullmatch(text):
            return None
        return PlaceReply("自分で走って見回ることは、まだできません。", "place:patrol")

    # ------------------------------------------------------------------ 聞く

    def _answer(self, text: str) -> Optional[PlaceReply]:
        if ASK_HERE.fullmatch(text) or ASK_HERE.fullmatch(text + "？"):
            return self._where()
        if LIST.fullmatch(text):
            return self._list()
        # 「キッチンに行ける？」「キッチンに行ってくれる？」
        reply = self._tell_go_to(text) or self._tell_patrol(text)
        if reply is not None:
            return reply
        match = ASK_KNOWN.fullmatch(text)
        if not match:
            return None
        name = clean_name(match.group("name"))
        # 読めない時に「教わっていません」と答えないよう、ここでは失敗を隠さない
        place = self._store.load().find(name)
        if place is not None:
            note = "入らない場所と教わっています。" if place.no_go else ""
            return PlaceReply(f"はい、「{place.name}」は覚えています。{note}", "place:known")
        if not is_sure_name(name):
            return None
        return PlaceReply(
            f"「{name}」はまだ教わっていません。{HOW_TO_TEACH.format(name=name)}", "place:unknown"
        )

    def _where(self) -> PlaceReply:
        graph = self._store.load()
        place = graph.places.get(graph.last_place or "")
        if place is None:
            return PlaceReply(
                f"{CANNOT_TELL}「ここはキッチンだよ」のように教えてください。", "place:where"
            )
        when = when_text(graph.last_place_at)
        return PlaceReply(
            f"{when + 'に' if when else '最後に'}「{place.name}」と教わりました。"
            "その後に動いていたら、違うかもしれません。",
            "place:where",
        )

    def _list(self) -> PlaceReply:
        graph = self._store.load()
        if not graph.places:
            return PlaceReply(
                "まだ場所を教わっていません。「ここはキッチンだよ」のように教えてください。",
                "place:list",
            )
        names = "、".join(p.name for p in graph.places.values() if not p.no_go)
        no_go = "、".join(p.name for p in graph.places.values() if p.no_go)
        text = f"覚えている場所は、{names}です。" if names else ""
        text += f"入らない場所は、{no_go}です。" if no_go else ""
        return PlaceReply(text, "place:list")

    # ------------------------------------------------------------------ 共通

    def _find(self, name: str) -> Optional[Place]:
        """知っている場所か。記録が壊れていても、「前に行って」などの場所以外の発言は止めない"""
        try:
            graph: PlaceGraph = self._store.load()
        except (OSError, ValueError):
            return None
        return graph.find(name) if name else None

    def _ask(self, question: str, run: Callable[[], PlaceReply], kind: str) -> PlaceReply:
        with self._lock:
            self._pending = _Pending(run, self._clock())
        return PlaceReply(question, kind)


_shared: Optional[PlaceTalk] = None
_shared_lock = threading.Lock()


def shared_place_talk() -> PlaceTalk:
    """アプリで1つだけ使う。途中で別のモデルに切り替わっても、確かめている質問が続く"""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = PlaceTalk()
        return _shared
