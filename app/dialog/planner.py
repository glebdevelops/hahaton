import math
from collections import Counter

from app.dialog.models import Clarification, DialogState, Filters, Option
from app.search.models import SearchResult
from app.search.terms import STOP_WORDS, stems, tokens

QUESTION_WORDS = frozenset(stems(
    "каков какова каковы какой какой-нибудь пожалуйста подскажите расскажите узнать интересует".split()
))
GENERIC_OPTION_WORDS = frozenset(stems(
    "дирекция управление отдел этап процесс процедура проект закрытие выбор вариант".split()
))
NEGATION_WORDS = {"не", "кроме", "без"}


def key_words(text: str) -> set[str]:
    return set(stems([word for word in tokens(text) if word not in STOP_WORDS])) - QUESTION_WORDS


class ClarificationPlanner:
    def plan(self, question: str, results: list[SearchResult], state: DialogState) -> Clarification | None:
        terms = key_words(question)
        required = max(min(len(terms), 2), math.ceil(len(terms) / 2))
        relevant = [
            row for row in results
            if terms and len(terms & key_words(" ".join((row.text, row.heading or "", row.document_name)))) >= required
        ]
        known = state.parameters
        directorates = {}
        for row in relevant:
            directorates.setdefault(row.directorate, row)
        if not known.directorate and len(directorates) > 1:
            options = [Option(
                label=name, filters=Filters(directorate=name), source_urls=[row.source_url],
            ) for name, row in directorates.items()]
            return Clarification(
                field="directorate", question="Для какой дирекции нужен ответ?", options=options[:6],
            )

        if known.heading:
            return None
        sections = {}
        for row in relevant:
            if row.sections:
                section = row.sections[-1]
                sections.setdefault((row.document_id, section.title, section.number), row)
        # Nested headings describe the same process unless there are separate sibling branches.
        ancestor_sections = {
            (row.document_id, section.title, section.number)
            for row in relevant for section in row.sections[:-1]
        }
        branches = [(key, row) for key, row in sections.items() if key not in ancestor_sections]
        if len({title for (_, title, _), _ in branches}) < 2:
            return None

        title_counts = Counter(key[1] for key, _ in branches)
        options = [Option(
            label=f"{title} — {row.document_name}" if title_counts[title] > 1 else title,
            filters=Filters(
                directorate=row.directorate, document_id=document_id, section=number, heading=title,
            ), source_urls=[row.source_url],
        ) for (document_id, title, number), row in branches]
        return Clarification(field="process", question="Какой процесс или этап вы имеете в виду?", options=options[:6])


def aliases_for(label: list[str]) -> set[str]:
    aliases = {"".join(word[0] for word in label)}
    aliases.add("".join(word[0] for word in label if stems([word])[0] not in GENERIC_OPTION_WORDS))
    return {alias for alias in aliases if len(alias) >= 2}


def stated_option(clarification: Clarification, question: str) -> Option | None:
    if clarification.field == "process":
        return choose(clarification, question, Filters())
    words = tokens(question)
    if NEGATION_WORDS.intersection(words):
        return None
    phrase = " " + " ".join(words) + " "
    matches = []
    for option in clarification.options:
        label = tokens(option.label)
        if (" " + " ".join(label) + " ") in phrase or aliases_for(label).intersection(words):
            matches.append(option)
    return matches[0] if len(matches) == 1 else None


def choose(clarification: Clarification, reply: str, filters: Filters) -> Option | None:
    words = tokens(reply)
    if not words or NEGATION_WORDS.intersection(words):
        return None
    if len(words) == 1 and len(words[0]) == 1 and words[0] in "123456":
        index = int(words[0]) - 1
        options = clarification.options[index:index + 1]
    else:
        reply_terms = key_words(reply)
        label_terms = [key_words(option.label) for option in clarification.options]
        shared = set.intersection(*label_terms)
        options = []
        explicit = []
        for option, terms in zip(clarification.options, label_terms, strict=True):
            label = tokens(option.label)
            distinctive = terms - shared - GENERIC_OPTION_WORDS
            explicitly_selected = (
                clarification.field == "directorate" and filters.directorate == option.filters.directorate
            ) or (
                clarification.field == "process" and filters.document_id is not None
                and filters.document_id == option.filters.document_id
            )
            if explicitly_selected:
                explicit.append(option)
            if terms.issubset(reply_terms) or distinctive & reply_terms or aliases_for(label).intersection(words):
                options.append(option)
        options = options or explicit
    options = [
        option for option in options
        if (not filters.directorate or not option.filters.directorate or filters.directorate == option.filters.directorate)
        and (not filters.document_id or not option.filters.document_id or filters.document_id == option.filters.document_id)
    ]
    return options[0] if len(options) == 1 else None
