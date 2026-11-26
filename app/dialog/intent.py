import re
from typing import Literal

NEW_TOPIC = re.compile(r"^(?:новый вопрос|другая тема|сменим тему)\s*[:—-]\s*(.+)$", re.IGNORECASE | re.DOTALL)
FOLLOW_UP = re.compile(
    r"^(?:уточню|в продолжение)\s*[:—-]\s*|^а\s+(?:если|затем|после|дальше|что дальше)\b",
    re.IGNORECASE,
)
QUESTION_START = re.compile(
    r"^(?:а\s+)?(?:как\w*|кто|что|где|куда|когда|сколько|зачем|почему|можно|нужно|"
    r"предусмотрен\w*|подскажите|расскажите|объясните)\b", re.IGNORECASE,
)
REFERENCE = re.compile(
    r"\b(?:е[её]|его|их|этот|эта|это|этого|эту|этой|там|тогда|тот же|той же)\b", re.IGNORECASE,
)

Intent = Literal["new", "followup", "unclear"]


def classify(message: str) -> tuple[Intent, str]:
    match = NEW_TOPIC.match(message)
    if match:
        return "new", match[1].strip()
    if FOLLOW_UP.search(message):
        return "followup", FOLLOW_UP.sub("", message).strip() or message
    if QUESTION_START.search(message) or ("?" in message and len(message.split()) >= 4):
        return ("followup" if REFERENCE.search(message) else "new"), message
    return "unclear", message
