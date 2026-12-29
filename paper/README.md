# Paper

*A Failed Judge Is Not a Zero: Failure-Aware Quality Gates for LLM Applications.* The source is `main.tex`;
upload this folder (without `experiments/`) to Overleaf and compile with pdfLaTeX.

## Repeating the experiments

```bash
pip install -e .. numpy matplotlib jiwer sacrebleu rouge-score rapidfuzz Levenshtein openai
git clone https://github.com/wangcunxiang/QA-Eval                      # the EVOUNA data
git worktree add ../../prototype ab18c1b                               # the old prototype

cd experiments
EVOUNA=../QA-Eval/EVOUNA LEGACY=../../../prototype/src python run_all.py   # about a minute, writes results.json
python ../figures/make_figures.py
```

`run_all.py` is seeded. For Table I, start `python fault_server.py PORT FAULT` with `none`, `http`, `text` or
`label`, then run `python drive.py FRAMEWORK PORT`. Install each framework in its own environment, since their
dependencies conflict. The output behind the published table is in `faults_raw.txt`, with these versions:
autoevals 0.6.2, openevals 0.2.6, deepeval 4.3.7, arize-phoenix-evals 5.1.2, ragas 0.4.4, mlflow 3.19.0.
