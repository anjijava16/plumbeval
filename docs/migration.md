# Moving from `custom.evals`

Before 0.1.0 this repository held a proof of concept, imported as `custom.evals` and never published.
This is a rewrite, and the old import path is gone.

| Before | Now |
|---|---|
| `from custom.evals import ...` | `from plumbeval import ...` |
| `LLM(provider="openai", model="m")` | `OpenAIModel("m")` or `"openai/m"` |
| `CorrectnessEvaluator(llm)` | `judges.correctness(model)` |
| `FaithfulnessEvaluator(llm)` | `judges.faithfulness(model)`, now scored per claim |
| `HallucinationEvaluator(llm)` | `judges.hallucination(model)` |
| `AnswerRelevancyEvaluator(llm)` | `judges.answer_relevance(model)` |
| `RelevanceEvaluator(llm)` | `judges.context_relevance(model)` |
| `CoherenceEvaluator(llm)` | `judges.coherence(model)` |
| `exact_match({...})` | `exact_match.evaluate({...})` |
| `score.score` | `score.value` |
| `@create_evaluator(name=..., kind=...)` | `@evaluator(name=...)` |
| `direction="maximize"` / `"minimize"` | `"higher"` / `"lower"` |
| `custom_accuracy`, `case_insensitive_match` | `normalized_match` |
| `sequence_similarity`, `text_extraction_accuracy` | `edit_similarity` |
| `word_overlap` | `jaccard` |
| `token_f1_score`, `bleu_score` | `token_f1`, `bleu` |
| `cosine_similarity_tfidf` | `cosine_similarity` |
| `dice_coefficient` | `token_f1`, which is the same formula over words |
| `field_detection_accuracy` | `field_f1` |
| `contains_match` | `contains`, one direction only |
| `initialize_tracing(...)` | Configure OpenTelemetry in your application |

`sentiment_score`, `length_similarity` and `confidence_threshold` have no replacement. The first matched
substrings, so "not good at all" counted as positive.

## Scores that will change

Do not compare old results with new ones. These were wrong:

- `cosine_similarity_tfidf` returned 0 for every pair of texts, identical ones included.
- `word_error_rate` counted character edits and divided them by the number of words.
- `character_error_rate` and `word_error_rate` reported 1.0 for a perfect result while being marked as
  lower-is-better. They now report the actual error rate.
- `field_detection_accuracy` was too low whenever precision plus recall came to less than 1.
- `contains_match` gave an empty output full marks.
- `bleu_score` gave 0 to correct answers shorter than four words.
- `token_f1_score` ignored repetition, so "yes yes yes yes" matched "yes" perfectly.
- LLM evaluators turned a missing field or an unknown label into a score of 0.0. For
  `HallucinationEvaluator`, 0.0 means "no hallucination".
