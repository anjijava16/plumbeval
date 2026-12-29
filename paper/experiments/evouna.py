"""Load EVOUNA (Wang et al., 2023): model answers with human correctness labels.

git clone https://github.com/wangcunxiang/QA-Eval and set EVOUNA to its EVOUNA folder.
"""

import json
import os
from pathlib import Path

SYSTEMS = {"fid": "FiD", "gpt35": "GPT-3.5", "chatgpt": "ChatGPT", "gpt4": "GPT-4", "newbing": "Bing Chat"}
ROOT = Path(os.environ.get("EVOUNA", "QA-Eval/EVOUNA"))


def load(dataset):
    """{system: {question index: case}}, without improper questions, blanks and unlabelled answers."""
    rows = json.loads((ROOT / f"{dataset}.json").read_text(encoding="utf-8"))
    out = {}
    for key in SYSTEMS:
        out[key] = {
            i: {
                "id": f"{dataset}-{key}-{i}",
                "input": row["question"],
                "output": row[f"answer_{key}"],
                "expected": [a.strip() for a in row["golden_answer"].split("/") if a.strip()],
                "human": row[f"judge_{key}"],
            }
            for i, row in enumerate(rows)
            if not row["improper"] and isinstance(row[f"judge_{key}"], bool) and row[f"answer_{key}"]
            and any(a.strip() for a in row["golden_answer"].split("/"))
        }
    return out
