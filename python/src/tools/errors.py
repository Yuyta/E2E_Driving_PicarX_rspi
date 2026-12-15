def describe_error(error: Exception) -> str:
    """LLM に返す失敗の理由。接続のタイムアウトなど本文が空の例外は、種類の名前を返す。"""
    return str(error) or type(error).__name__
