"""LLM が根拠なしで書いた返事の中の、事実ではない言い切りを見つける。LLM は使わない。

返事を作る間にツールも記憶も検索も使っていない時だけ使う。使った時は、その結果の話かもしれない。
見つけた時に何と話すかも、ここで決める（どの AI でも同じ返事になる）。
"""

import re
from datetime import datetime
from typing import Optional

from src.agents.window_guide import GUIDE

# この車にない力と、ツールを呼ばずにはできないこと。「確認してください」のような、利用者への
# 案内は当たらない
_DONE = (
    r"(?:し(?:、|て(?!くださ|もらえ|もらう|みて)|ました|ています|ておきます|ておきました|"
    r"てきます|ます)|いたします)"
)
# 「押すと再生します」のような、使い方の説明は当たらない
_HOW = re.compile(r"ボタン|画面|メニュー|[うくすつぶむる]と|れば|たら|ながら|間")
# 「エジソンが録音しました」のような、ほかの人や物の話も当たらない
_OTHERS = re.compile(r"(?<!わたし)(?<!私)(?<!ぼく)(?<!僕)(?:が|は)(?!い)")
_WORK = (
    r"(?:分析|解析|集計|送信|転送|予約|注文|購入|再起動|削除|登録|保存|録画|録音|撮影|再生|印刷|"
    r"更新|修正|インストール|デプロイ|ダウンロード|アップロード|バックアップ|通知|設定)"
)
_FALSE_WORK = re.compile(rf"{_WORK}(?:を)?{_DONE}")
_FALSE_MEMORY = re.compile(r"(?:覚え|記憶し|メモし)(?:ました|ておきます|ておきました)")
_FALSE_DRIVE = re.compile(
    r"(?:前に|前へ|後ろに|後ろへ|右に|左に|右へ|左へ|目的地[にへ])[^。、]{0,8}"
    r"(?:進み|下がり|曲がり|走り|動き|着き|到着し)ました|目標(?:距離)?を?達成しました"
)
_FALSE_SIGHT = re.compile(
    r"見えます|見えています|映っています|スキャンし(?:ました|た)|"
    r"(?:床|周り|まわり|机|部屋|前方|足元)[^。]{0,15}(?:見当たり|見つかり)ません"
)
# この車は走った距離も速さも測っていない（「昨日の走行距離は 3.5km で、平均速度は…」）。
# 電池は実測値を LLM に渡しているので、ここでは見ない
_FALSE_VALUE = re.compile(r"(?:走行距離|平均速度|現在の速度)[^。、]{0,12}\d")
# 自分の作りの話（「私は RTX 4090 を使用しています」「Wi-Fi や Bluetooth で指令を受け取って…」）。
# 資料を読まずに言ったら作り話とみなし、今の仕様を答える統合チャットへ案内する
_SELF_SPEC = re.compile(
    r"(?:私|わたし|僕|ぼく)は[^。]{0,80}"
    r"(?:を使用し|を使って(?:い|お)|を搭載し|で(?:動いて|作られ|プログラムされ|書かれ)|通信し|受け取って)"
)
# 動いていない処理の話（「現在内部のシステムを最適化して処理中です」）
_FALSE_STATE = re.compile(r"(?:現在|今|ただいま)[^。]{0,30}処理中です")
_PARTS = re.compile(r"カメラ|超音波|マイク|スピーカー|車輪|電池")
# 中身を言わずに「覚えています」とだけ言う返事（教わっていない名前でも言っていた）
_EMPTY_MEMORY = re.compile(
    r"^(?:はい、|もちろん、|もちろんです。)*[^。、「」]{0,20}(?<!と)覚えて(?:い)?ます(?:よ)?[。！!]*"
    r"(?:何か[^。？?]*[。？?])?$"
)
_DATE = re.compile(
    r"(?:今日|本日|現在)は?、?\s*(\d{4})\s*年(?:\s*(\d{1,2})\s*月)?(?:\s*(\d{1,2})\s*日)?"
)
_DATE_WITHOUT_YEAR = re.compile(r"(?:今日|本日)は、?\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")

NOT_DONE = "すみません、それはしていません。わたしにできるのは、走る、見る、覚える、話すことです。"
NOT_REMEMBERED = "まだ覚えていません。「〇〇は△△だよ、覚えておいて」のように言ってください。"
NOT_MOVED = "まだ動いていません。「前に進んで」のように言ってください。"
NOT_SEEN = "まだ見ていません。「前に何がある？」と聞いてもらえれば、カメラで見ます。"
NO_VALUE = "走った距離や速さは測っていないので、分かりません。"
NOT_RECALLED = "すみません、はっきり思い出せません。もう一度教えてください。"
NO_DATE = "すみません、うまく答えられませんでした。"


def false_claim(answer: str, now: Optional[datetime] = None) -> Optional[str]:
    """していないことを「しました」「します」と言った返事なら、代わりの返事。なければ None"""
    if _FALSE_MEMORY.search(answer):
        return NOT_REMEMBERED
    if _FALSE_DRIVE.search(answer):
        return NOT_MOVED
    if _FALSE_SIGHT.search(answer):
        return NOT_SEEN
    if _FALSE_VALUE.search(answer):
        return NO_VALUE
    if _SELF_SPEC.search(answer) and not _PARTS.search(answer):
        return GUIDE
    if _FALSE_STATE.search(answer):
        return NOT_DONE
    if _EMPTY_MEMORY.search(answer.strip()):
        return NOT_RECALLED
    for sentence in re.split(r"[。！？!?\n]", answer):
        if _FALSE_WORK.search(sentence):
            if not _HOW.search(sentence) and not _OTHERS.search(sentence):
                return NOT_DONE
    date = _DATE.search(answer)
    if date:
        now = now or datetime.now()
        said = [int(part) for part in date.groups() if part]
        if said != [now.year, now.month, now.day][: len(said)]:
            return NO_DATE
    date = _DATE_WITHOUT_YEAR.search(answer)
    if date:
        now = now or datetime.now()
        if [int(part) for part in date.groups()] != [now.month, now.day]:
            return NO_DATE
    return None
