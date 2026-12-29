# Examples

| Example | Shows | Needs |
|---|---|---|
| [`support_bot/`](support_bot) | A config-driven run with a target, a custom evaluator and gates | Nothing |
| [`rag.py`](rag.py) | Retrieval and answer quality together | Nothing |
| [`agent.py`](agent.py) | Checking tool calls, and catching an agent that claims work it never did | Nothing |
| [`judge.py`](judge.py) | A cascade with a cached model judge | `OPENAI_API_KEY` |

Run the first with `cd examples/support_bot && plumbeval run evals.yaml`.
