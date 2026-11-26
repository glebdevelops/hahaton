import json
from dataclasses import dataclass

from app.answers.models import AnswerRequest
from app.search.models import SearchResult


@dataclass(frozen=True)
class ContextSource:
    result: SearchResult
    excerpt: str

    def for_prompt(self, label: str) -> dict:
        return {
            "source": label,
            "directorate": self.result.directorate,
            "document_name": self.result.document_name,
            "section_number": self.result.section_number,
            "heading": self.result.heading,
            "text": self.excerpt,
            "truncated": len(self.excerpt) < len(self.result.text),
        }


def within_scope(request: AnswerRequest, result: SearchResult) -> bool:
    return (
        (request.directorate is None or request.directorate == result.directorate)
        and (request.document_id is None or request.document_id == result.document_id)
    )


def build_context(
    request: AnswerRequest, results: list[SearchResult], budget: int, *, latest_question: str | None = None,
):
    data = {
        "question": request.query,
        "scope": {
            "directorate": request.directorate,
            "document_id": str(request.document_id) if request.document_id else None,
        },
        "sources": [],
    }
    if latest_question:
        data["latest_question"] = latest_question
    context = {}
    serialized = json.dumps(data, ensure_ascii=False)
    seen = set()
    for row in results[:request.limit]:
        if row.fragment_id in seen or not within_scope(request, row):
            continue
        label = f"S{len(context) + 1}"
        low, high = 1, min(len(row.text), 2000)
        chosen = None
        # Fit the excerpt after JSON escaping without changing a single source character.
        while low <= high:
            length = (low + high) // 2
            source = ContextSource(row, row.text[:length])
            candidate = json.dumps({
                **data, "sources": [*data["sources"], source.for_prompt(label)],
            }, ensure_ascii=False)
            if len(candidate) <= budget:
                chosen = source, candidate
                low = length + 1
            else:
                high = length - 1
        if chosen is None or not chosen[0].excerpt.strip():
            continue
        source, serialized = chosen
        data["sources"].append(source.for_prompt(label))
        context[label] = source
        seen.add(row.fragment_id)
    return serialized, context
