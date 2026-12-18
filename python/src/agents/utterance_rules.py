"""発言の言葉だけで決められる判断（LLM を呼ばない）。

走行の指示、調べものの種類、続きの質問、名前とあいさつを、語の並びから見分ける。
NeuraCPUAgent は、迷う発言だけを LLM に任せる。
"""

import re
from typing import List, Optional

from src.agents.local_agent import (
    MEMORY_QUESTION,
    MOTION_WORDS,
    NOT_A_REQUEST,
    STEER_ONLY,
    TURN_WORDS,
    Motion,
    steer_side,
)

HOW_TO = re.compile(r"手順|方法|やり方|仕方|使い方|交換|どうやって|どうすれば")

# LLM が「会話」と判断しても、新しい情報が要る発言は Web で調べる
WEB_CUES = re.compile(
    r"天気|気温|ニュース|相場|株価|為替|ドル円|最新|最近の|今日の|今年の|今週|速報|"
    r"ネットで|ウェブで|Webで|検索して|ググ"
)
# 調べないと分からない（モデルの知識では答えられない）こと。Web で調べられなければ、知識で答えない
TIME_SENSITIVE = re.compile(
    r"天気|気温|ニュース|相場|株価|為替|ドル円|最新|最近の|今日の|今年の|今週|速報"
)
# 今の情報でないと答えにならない話。百科事典では答えられない
LIVE = re.compile(
    rf"{TIME_SENSITIVE.pattern}|傘|(?:明日|あした|今日|週末).{{0,6}}(?:雨|雪|晴れ|暑|寒)|はやって|流行"
)
# 「調べて」は、手元の資料を指す語があれば資料、なければ Web
SEARCH_REQUEST = re.compile(r"調べて|探して")
# 手元の資料（操作マニュアル・画面の説明）を指す語。ボタンを押す話は画面の操作の質問
# （「▲を押すと」は声では「上を押すと」と書き起こされる。2026-12-13 の実機）
LOCAL_CUES = re.compile(
    r"マニュアル|資料|説明書|使い方|画面|ボタン|押す|押し|Control Center|コントロールセンター"
)

# 質問の形。走行の指示とは区別する
QUESTION = re.compile(
    r"[?？]|何|なに|どう|どこ|いつ|なぜ|どれ|どっち|どちら|誰|教えて|とは|方法|やり方|には$|か$"
)
# 頼む形で終わる発言だけを、LLM を通さない走行の候補にする（「右の部屋は寒いね」は動かない）
REQUEST_FORM = re.compile(r"(て|で)(ください|くれ|ね|よ|ほしい)?$|お願い|して$|[にへ]$|[ろれ]$")
FAST_MOTION_MAX_CHARS = 24

# 判断の LLM を飛ばしてはいけない語（走行、停止、記憶、過去の会話）
NOT_DIRECT = re.compile(
    r"止ま|止め|停止|待って|やめ|覚え|忘れ|名前|好き|嫌い|思う|ありがと|すごい|英語|翻訳|意味|「"
)

# 車体や画面など、PiCar-X 自身のこと。資料になければ「見つからない」と答え、想像で答えない
OWN_THINGS = re.compile(
    r"PiCar|ピーカー|車体|この車|あなた|君|きみ|Control Center|コントロールセンター|マニュアル|"
    r"画面|ボタン|モデル|データ|走行|センサー|カメラ|電池|バッテリー"
)
# 自分（PiCar-X）のことを聞く発言
SELF_QUESTION = re.compile(
    r"(あなた|君|きみ|お前|おまえ|PiCar-X|ピーカー)(の名前|は誰|はだれ|って誰|は何者|のこと|は何が"
    r"|は何を|に何が|は何ができ|ができること)|自己紹介|何ができる"
)

# 名前の記憶。利用者が付けた名前は自己紹介の資料（PiCar-X）より優先する。
# Gemini は車の名前を「私の名前」で記憶したことがあるので、古い見出しも読む（新しい記憶を優先）
ROBOT_NAME_KEY = "PiCar-Xの名前"
ROBOT_NAME_KEYS = (ROBOT_NAME_KEY, "あなたの名前", "ロボットの名前", "私の名前")
USER_NAME_KEY = "ユーザーの名前"
_YOU = r"(?:あなた|君|きみ|お前|おまえ|PiCar-X|ピーカー)"
_ME = r"(?:私|わたし|僕|ぼく|俺|おれ)"
_NAME = r"「?(?P<name>[^\s「」、。,.!！?？]{1,16}?)」?"
# 「あなたの名前を変更してハイカー君にします」「名前をタロウにして」「これからポチって呼ぶね」
RENAME_ROBOT = re.compile(
    rf"(?:{_YOU}の)?名前を(?:変更して|変えて)?{_NAME}"
    r"に(?:する|します|しよう|しました|して|変更|変え|決め)"
)
CALL_ROBOT = re.compile(rf"(?:{_YOU}(?:のこと)?を|これから|今日から){_NAME}(?:って|と)呼")
# 「あなたの名前はタイカーペンです」
ROBOT_NAME_IS = re.compile(rf"^{_YOU}の名前は{_NAME}(?:です|だよ|だ|ね|よ|に決まり)")
# 「私の名前はたろうです」
USER_NAME_IS = re.compile(rf"^{_ME}の名前は{_NAME}(?:です|だよ|だ|と言います|といいます)")
NOT_A_NAME = re.compile(r"^(何|なに|なん|誰|だれ|どれ|PiCar-X)$")
# 「あなたの名前は？」「私の名前を知ってる？」
ASKS_NAME = re.compile(r"名前(は|を|って|、)?(何|なに|なん|教え|知|分か|わか|覚え)|名前は?[?？]?$")
ASKS_USER_NAME = re.compile(rf"{_ME}の名前")


def naming(text: str) -> Optional[tuple]:
    """名前を付ける発言なら（記憶の見出し、名前）を返す。質問や、名前でない語は None"""
    text = text.strip().rstrip("。!！")
    if not text or text.endswith(("？", "?", "か")):
        return None
    for pattern, key in (
        (RENAME_ROBOT, ROBOT_NAME_KEY),
        (CALL_ROBOT, ROBOT_NAME_KEY),
        (ROBOT_NAME_IS, ROBOT_NAME_KEY),
        (USER_NAME_IS, USER_NAME_KEY),
    ):
        match = pattern.search(text)
        if match:
            name = match.group("name")
            if not NOT_A_NAME.match(name):
                return key, name
    return None


# あいさつだけの発言。LLM を呼ばずに返す（CPU で判断の LLM を待つと数秒かかる）
GREETING = re.compile(
    r"^(こんにちは|こんにちわ|こんばんは|こんばんわ|おはよう(?:ございます)?|はじめまして|初めまして|"
    r"やあ|ハロー|もしもし|ただいま)[、。!！〜ー\s]*$"
)


def greeting_reply(text: str, user_name: str = "", robot_name: str = "") -> Optional[str]:
    match = GREETING.match(text.strip())
    if not match:
        return None
    word = match.group(1)
    to = f"、{user_name}さん" if user_name else ""
    if word in ("はじめまして", "初めまして"):
        return f"はじめまして、わたしは{robot_name or 'PiCar-X'}です。よろしくお願いします！"
    if word == "ただいま":
        return f"おかえりなさい{to}！"
    if word == "もしもし":
        return "はい、聞こえています！何をしましょうか？"
    if word.startswith("おはよう"):
        return f"おはようございます{to}！今日は何をしましょうか？"
    if word.startswith("こんばん"):
        return f"こんばんは{to}！何をしましょうか？"
    return f"こんにちは{to}！何をしましょうか？"


def is_direct_question(text: str) -> bool:
    """LLM の判断なしに、調べて答えてよい質問か"""
    text = text.strip()
    if not QUESTION.search(text) or NOT_DIRECT.search(text) or MEMORY_QUESTION.search(text):
        return False
    if STEER_ONLY.search(text) and REQUEST_FORM.search(text.rstrip("？?。")):
        return False
    # 「右に曲がってくれる？」のような、質問の形の走行の頼みごと
    asks_motion = any(MOTION_WORDS[w].search(text) for w in MOTION_WORDS)
    return not (asks_motion and re.search(r"(て|で)(くれ|もらえ|ほしい)", text))


def asks_turn_side(text: str) -> bool:
    """「前に進みながら曲がって」のように、曲がる向きがない走行の指示か"""
    text = text.strip()
    return (
        len(text) <= FAST_MOTION_MAX_CHARS
        and not NOT_A_REQUEST.search(text)
        and not QUESTION.search(text)
        and bool(REQUEST_FORM.search(text.rstrip("。！!")))
        and bool(TURN_WORDS.search(text))
        and steer_side(text) is None
        and any(MOTION_WORDS[d].search(text) for d in ("forward", "backward"))
    )


# 前進の語のうち、向きを言っていない一般の動詞。「うしろに行って」の「行って」
GENERIC_FORWARD = re.compile(r"行って|走")


def drive_directions(text: str) -> List[str]:
    """発言が示す前後の向き。「うしろに行って」は後ろの語が向きを決め、「行って」は数えない"""
    drives = [d for d in ("forward", "backward") if MOTION_WORDS[d].search(text)]
    if len(drives) > 1 and not MOTION_WORDS["forward"].search(GENERIC_FORWARD.sub("", text)):
        return ["backward"]
    return drives


def fast_motion(text: str) -> Optional[Motion]:
    """はっきりした走行の指示だけを、LLM を呼ばずに動きにする。迷う発言は None（LLM に任せる）。

    LLM を待たないので走行の指示への反応が速い。語は LocalAgent の検証と同じものを使う。
    """
    text = text.strip()
    if (
        not text
        or len(text) > FAST_MOTION_MAX_CHARS
        or NOT_A_REQUEST.search(text)
        or QUESTION.search(text)
        or not REQUEST_FORM.search(text.rstrip("。！!"))
    ):
        return None
    side = steer_side(text)
    if STEER_ONLY.search(text):
        if side:
            return Motion(steer=side)
        return Motion(steer="center") if MOTION_WORDS["center"].search(text) else None
    drives = drive_directions(text)
    if len(drives) > 1:
        return None
    if drives:
        # 「進みながら曲がって」のように左右がない時は LLM と同じく聞き返す流れに任せる
        if not side and TURN_WORDS.search(text):
            return None
        return Motion(drive=drives[0], steer=side)
    if side:
        return Motion(steer=side)
    return None


LOOK_HINT = re.compile(r"見|カメラ|写|映|様子|周り|目の前")
# 前の話題を指す語（「それ」「そこ」「もっと詳しく」）
FOLLOW_UP_CUES = re.compile(
    r"^(じゃあ|では|なら|で、|で)|それ|そこ|あれ|その|あの|これ|この|詳しく|もっと|具体的|"
    r"ほかに|他に|ほかは|他は|なんで|なぜ|どうして"
)
# 中身のある語（漢字・カタカナ・英数字）。「どこにあるんですか」のように
# 中身がない質問は、前の話題の続き
CONTENT = re.compile(r"[\u3400-\u9fff\u30a0-\u30ffA-Za-z0-9]+")
GENERIC = re.compile(r"^(何|誰|場所|方法|理由|意味|具体的|詳|他|今|本当|一番|何処|何故)$")
FOLLOW_UP_MAX_CHARS = 24


def is_follow_up(text: str) -> bool:
    """前の質問の続きか（「それはどこ？」「どこにあるんですか？」「もっと詳しく」）"""
    text = text.strip()
    if not text or len(text) > FOLLOW_UP_MAX_CHARS or NOT_DIRECT.search(text):
        return False
    if fast_motion(text) is not None or MEMORY_QUESTION.search(text):
        return False
    if SELF_QUESTION.search(text):  # 「あなたは何ができるの？」は新しい質問
        return False
    # 1文字の漢字は「押す」「見る」のような動詞の一部なので、話題の語に数えない
    words = [w for w in CONTENT.findall(text) if len(w) > 1 and not GENERIC.match(w)]
    asks = bool(QUESTION.search(text) or re.search(r"教えて|詳しく|もっと", text))
    return asks and (bool(FOLLOW_UP_CUES.search(text)) or not words)


DRIVE_ACTIONS = ("forward", "backward", "left", "right", "center")
ASKS_HOW = re.compile(
    r"(?:には|ためには|方法は|やり方は|どうすれば|どうしたら|どうやって)[^。]{0,6}[?？]?$|"
    r"(?:方法|やり方|手順)(?:を|は)?(?:教えて|知りたい)"
)


def correct_route(action: str, text: str) -> str:
    """LLM の判断を、発言に明らかな手がかりがある時だけ直す。

    - 会話と判断しても、新しい情報が要る発言（天気、ニュース、調べて）は検索する
    - 資料の検索と判断しても、時事の手がかりがあり資料を指していなければ Web を調べる
    - 「緊急停止の解除はどうするの？」のような質問を止まる指示と取り違えたら、資料を調べる
      （GUI は「停止」を含む発言で LLM の前に車を止めるので、止まらないことはない）
    """
    # 「どこにあるんですか？」を「見る」と取り違えない。見る語のない発言ではカメラを使わない
    if action == "look" and not LOOK_HINT.search(text):
        return "knowledge"
    if action == "stop" and QUESTION.search(text):
        return "search_local"
    # やり方を聞く質問では走らない。「緊急停止のあと、また走れるようにするには？」で前進した
    # （2026-12-18 の評価）
    if action in DRIVE_ACTIONS and ASKS_HOW.search(text):
        return "search_local"
    # 資料を指す語があれば、会話や一般知識として答えず資料を調べる。LLM は手元の資料を
    # 知らないので、作り話になる（「コントロールセンターを開くコマンド教えて」が
    # 「教習で」と書き起こされ、ありもしないコマンドを答えた。2026-12-13 の実機）
    if action in ("reply", "knowledge") and LOCAL_CUES.search(text):
        return "search_local"
    if action == "search_local" and WEB_CUES.search(text) and not LOCAL_CUES.search(text):
        return "search_web"
    if action not in ("reply", "search_web"):
        return action
    if WEB_CUES.search(text):
        return "search_local" if LOCAL_CUES.search(text) else "search_web"
    if SEARCH_REQUEST.search(text):
        return "search_local" if LOCAL_CUES.search(text) else "search_web"
    # 時事でない一般知識の質問は、知識の多いモデルが答える（Web の抜粋より正確で速かった）
    if is_fact_question(text):
        return "knowledge"
    return action


# 事実を尋ねる語。「元気？」のような会話の質問とは分ける
FACT_WORDS = re.compile(
    r"何|誰|どこ|いつ|どれ|いくつ|いくら|どの|どんな|高さ|長さ|重さ|広さ|深さ|大きさ|距離|人口|"
    r"標高|面積|とは|って[?？]|一番|最も|最大|最小|は[?？]$"
)


def is_fact_question(text: str) -> bool:
    return bool(
        QUESTION.search(text)
        and FACT_WORDS.search(text)
        and not NOT_DIRECT.search(text)
        and not MEMORY_QUESTION.search(text)
    )
