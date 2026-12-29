"""Evaluate retrieval and answers in one run."""

from plumbeval import TargetResult, evaluate, reports
from plumbeval.metrics import contains, recall_at_k, reciprocal_rank

DOCUMENTS = {
    "bridge": "The harbour bridge opened in 1932.",
    "tunnel": "The harbour tunnel opened in 1992.",
    "ferry": "Ferries leave the harbour every 20 minutes.",
}


def rag_app(question: str) -> TargetResult:
    words = set(question.lower().strip("?").split())
    ranked = sorted(
        DOCUMENTS,
        key=lambda doc: -len(words & set(DOCUMENTS[doc].lower().strip(".").split())),
    )[:2]
    return TargetResult(
        output=DOCUMENTS[ranked[0]],
        context=[DOCUMENTS[doc] for doc in ranked],
        retrieved_ids=ranked,
    )


cases = [
    {"input": "When was the bridge opened?", "expected": "1932", "relevant_ids": ["bridge"]},
    {"input": "When was the tunnel opened?", "expected": "1992", "relevant_ids": ["tunnel"]},
    {"input": "How often do ferries leave?", "expected": "20 minutes", "relevant_ids": ["ferry"]},
]

run = evaluate(cases, [contains, recall_at_k(k=2), reciprocal_rank], target=rag_app)
print(reports.to_text(run))
