"""Let a model judge only the answers that a cheap check cannot settle."""

from plumbeval import Cascade, Layer, OpenAIModel, VerdictCache, evaluate, reports
from plumbeval.judges import correctness
from plumbeval.metrics import normalized_match

judge = correctness(OpenAIModel("gpt-4o-mini"), cache=VerdictCache())
check = Cascade([Layer(normalized_match, accept=1.0)], final=judge, name="correct")

cases = [
    {"input": "Capital of France?", "output": "paris", "expected": "Paris"},
    {"input": "Capital of Japan?", "output": "That would be Tokyo.", "expected": "Tokyo"},
    {"input": "Capital of Australia?", "output": "Sydney", "expected": "Canberra"},
]

run = evaluate(cases, [check])
print(reports.to_text(run))
for result in run.results:
    print(result.case.input, "decided by", result.scores[0].metadata.get("decided_by"))
