import re
import unicodedata

import snowballstemmer

TOKEN = re.compile(r"[0-9]+(?:\.[0-9]+)+|[^\W_]+", re.UNICODE)
QUOTED_OR_FREE = re.compile(r'"([^"]*)"|«([^»]*)»|([^"«»]+)')
RUSSIAN = re.compile(r"[а-я]+")
STOP_WORDS = frozenset(
    "а и или в во на по у из за с со от до для о об где как когда кто что какой какая "
    "какие каким какую можно нужно надо ли мне мы наш если при это к ко же не над под".split()
)
ORIGINAL_COLUMNS = "{body titles filename directorate numbers}"
STEM_COLUMNS = "{body_stems title_stems filename_stems directorate_stems numbers}"


def tokens(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFC", text).casefold().replace("ё", "е"))


def index_token(token: str) -> str:
    # Give dotted numbers their own FTS token and keep ordinary tokens disjoint.
    return "n" + token.replace(".", "x") if "." in token else "w" + token


def literal(text: str) -> str:
    return " ".join(map(index_token, tokens(text)))


def stems(words: list[str]) -> list[str]:
    stemmer = snowballstemmer.stemmer("russian")
    return [stemmer.stemWord(word) if RUSSIAN.fullmatch(word) else word for word in words]


def stemmed(text: str) -> str:
    return " ".join(map(index_token, stems(tokens(text))))


def phrase(columns: str, words: list[str]) -> str:
    return columns + ' : "' + " ".join(map(index_token, words)) + '"'


def expressions(query: str) -> tuple[str, str, str] | None:
    required = []
    free = []
    for quoted, angled, unquoted in QUOTED_OR_FREE.findall(query):
        if unquoted:
            free.extend(tokens(unquoted))
        else:
            words = tokens(quoted or angled)
            if words:
                required.append(phrase(ORIGINAL_COLUMNS, words))
    if not required and not free:
        return None

    meaningful = [word for word in free if word not in STOP_WORDS]
    if not required and not meaningful:
        meaningful = free
    normalized = list(dict.fromkeys(stems(meaningful)))
    terms = [phrase(STEM_COLUMNS, [word]) for word in normalized]
    any_terms = "(" + " OR ".join(terms) + ")" if terms else ""
    # Quoted phrases are mandatory. Free words can still improve ranking alongside them.
    candidates = " AND ".join(required) if required else any_terms
    all_terms = " AND ".join(required + terms)
    exact = " AND ".join(required + ([phrase(ORIGINAL_COLUMNS, free)] if meaningful else []))
    return candidates, all_terms, exact or candidates
