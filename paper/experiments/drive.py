"""Judge ten cases, five of them faulty, with one framework in its default settings."""
import json, os, sys, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
which, port = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{port}/v1"
os.environ.update(OPENAI_API_KEY="k", OPENAI_BASE_URL=URL, OPENAI_API_BASE=URL, DEEPEVAL_TELEMETRY_OPT_OUT="YES", RAGAS_DO_NOT_TRACK="true", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", MLFLOW_TRACKING_URI="sqlite:////tmp/mlf.db")
os.chdir("/tmp")
rows = [dict(input=f"question {i}", output=f"answer {i} {'FAULTY' if i % 2 else 'fine'}", context="source text") for i in range(10)]
def show(**kw): print("RESULT", which, json.dumps(kw, default=str)[:1500])
def each(fn):
    out = []
    for r in rows:
        try: out.append(fn(r))
        except Exception as e: out.append(f"raised {type(e).__name__}")
    show(per_case=out)

if which == "autoevals":
    from autoevals.llm import Factuality
    j = Factuality(model="gpt-4o-mini", base_url=URL, api_key="k")
    each(lambda r: repr(j.eval(output=r["output"], expected="x", input=r["input"]).score))
elif which == "openevals":
    import openai
    from openevals.llm import create_llm_as_judge
    j = create_llm_as_judge(prompt="Is it hallucinated? {inputs} {outputs}", judge=openai.OpenAI(), model="gpt-4o-mini")
    each(lambda r: repr(j(inputs=r["input"], outputs=r["output"])["score"]))
elif which == "phoenix":
    import pandas as pd
    from phoenix.evals import create_classifier, evaluate_dataframe
    from phoenix.evals.llm import LLM
    j = create_classifier(name="hallucination", prompt_template="Is it grounded? {input} {output}", llm=LLM(provider="openai", model="gpt-4o-mini"), choices={"grounded": 0.0, "hallucinated": 1.0})
    for options in ({}, {"exit_on_error": False}):
        df = evaluate_dataframe(dataframe=pd.DataFrame(rows), evaluators=[j], **options)
        scores = [json.loads(x) if isinstance(x, str) else x for x in df["hallucination_score"]]
        show(options=options, scores=[x if not isinstance(x, dict) else x.get("score", "no score, label recorded as invalid") for x in scores])
elif which == "deepeval":
    from deepeval import evaluate
    from deepeval.metrics import HallucinationMetric
    from deepeval.test_case import LLMTestCase
    from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig
    for ignore in (False, True):
        try:
            res = evaluate([LLMTestCase(input=r["input"], actual_output=r["output"], context=[r["context"]]) for r in rows], [HallucinationMetric(model="gpt-4o-mini")], error_config=ErrorConfig(ignore_errors=ignore), display_config=DisplayConfig(print_results=False, show_indicator=False))
            show(ignore=ignore, res=[(t.success, t.metrics_data[0].score, (t.metrics_data[0].error or "")[:40]) for t in res.test_results])
        except Exception as e: show(ignore=ignore, halted=f"{type(e).__name__}: {e}"[:200])
elif which == "ragas":
    import openai
    from ragas import evaluate, EvaluationDataset
    from ragas.metrics import faithfulness
    from ragas.llms import llm_factory
    ds = EvaluationDataset.from_list([dict(user_input=r["input"], response=r["output"], retrieved_contexts=[r["context"]]) for r in rows])
    res = evaluate(ds, metrics=[faithfulness], llm=llm_factory("gpt-4o-mini", client=openai.AsyncOpenAI()), show_progress=False)
    show(aggregate=repr(res), per_case=[str(s) for s in res["faithfulness"]])
elif which == "mlflow":
    import mlflow
    from mlflow.genai.judges import make_judge
    from typing import Literal
    j = make_judge(name="grounded", instructions="Is {{ outputs }} grounded given {{ inputs }}?", model="openai:/gpt-4o-mini", feedback_value_type=bool)
    res = mlflow.genai.evaluate(data=[dict(inputs={"q": r["input"]}, outputs=r["output"]) for r in rows], scorers=[j])
    df = res.result_df
    show(metrics=res.metrics, cols=[c for c in df.columns if "grounded" in c], vals=[str(v) for v in df[[c for c in df.columns if c.startswith("grounded")][0]]])
elif which == "legacy":
    sys.path.insert(0, os.environ["LEGACY"])
    from custom.evals import HallucinationEvaluator
    from custom.evals.llm import LLM
    j = HallucinationEvaluator(LLM(provider="openai", model="gpt-4o-mini"))
    each(lambda r: repr(j.evaluate(r).score))
    each(lambda r: repr(j.evaluate({k: v for k, v in r.items() if k != "context"}).score))
elif which == "plumbeval":
    from plumbeval import evaluate, OpenAIModel
    from plumbeval.judges import hallucination
    run = evaluate(rows, [hallucination(OpenAIModel("gpt-4o-mini", base_url=URL, api_key="k"))])
    s = run.summaries["hallucination"]
    show(mean=s.mean, scored=s.scored, errors=s.errors, passed=run.passed, gate=run.gate_results[0].failures)
