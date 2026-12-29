# Metrics

`plumbeval list` prints this list with one line each. All metrics are deterministic and offline.
The text ones accept a list in `expected` and use the best match.

Words are found by lowercasing, dropping punctuation and splitting on spaces. Chinese characters and
Japanese kana count as one word each. Scripts written without spaces, such as Thai, are not segmented,
so word-based metrics are of little use there.

## Text

| Metric | Computes | Watch out for |
|---|---|---|
| `exact_match` | Equal, character for character | |
| `normalized_match` | Equal, ignoring case, punctuation and spacing | "-5" equals "5". Use `numeric_match` for numbers |
| `numeric_match` | Same number, within `rel_tol` or `abs_tol` | The output must be only the number. "%" is ignored, so "42%" equals "42" |
| `contains` | Expected text appears in the output | "not Paris" contains "Paris" |
| `regex_match` | `pattern` is found | Searches anywhere; anchor it if you need to |
| `keyword_coverage` | Share of `keywords` present | Whole words only: "ship" does not match "ships" |
| `word_count` | Length between `min_words` and `max_words` | |
| `token_f1` | F1 over words, counting repeats | Blind to word order and to "not" |
| `jaccard` | Shared distinct words / all distinct words | Same |
| `cosine_similarity` | Cosine of word counts | Not semantic: synonyms score 0 |
| `edit_similarity` | 1 - edit distance / longer length | Suited to short strings |
| `jaro_winkler` | Similarity that favours a shared start | Made for names |
| `bleu` | Sentence BLEU, 0 to 1 | Noisy on single sentences; designed for whole corpora |
| `rouge_n`, `rouge_l` | N-gram or subsequence F1 | No stemming |

`bleu` is tested against sacreBLEU, `rouge_*` against rouge-score, and `edit_similarity` and
`jaro_winkler` against RapidFuzz.

## JSON

- `json_valid`: parses as JSON. A Markdown code fence fails, since it would break your parser too.
- `json_schema(schema=...)`: satisfies a JSON Schema. Needs the `schema` extra.
- `json_fields`: F1 over leaf values compared with `expected`. The wrong, missing and extra paths are
  in `metadata`. List items are compared by position.

## Retrieval

These read `retrieved_ids`, best first, and `relevant_ids`: `precision_at_k`, `recall_at_k`,
`hit_rate_at_k`, `reciprocal_rank` and `ndcg_at_k`, with `k=5` by default. Relevance is yes or no.
Repeated documents count once. An empty `relevant_ids` is an error, not a zero.

## Agents

- `tool_calls_match`: the expected calls, in order, with equal arguments. Relax it with
  `ordered=False`, `check_arguments=False` or `allow_extra=True`.
- `tool_selection_f1`, `trajectory_similarity`: partial credit, without and with order.
- `tools_allowed(allowed=[...])`: nothing outside the list was used.
- `repeated_tool_calls`: identical calls made again. Lower is better.
- `tool_call_count(threshold=10)`: a budget.

## OCR and extraction

- `character_error_rate`, `word_error_rate`: edits / length of the expected text. **0 is perfect** and
  values can exceed 1. Case and punctuation count.
- `field_f1`: compares `fields` with `expected_fields`.
- `bounding_box_iou`: compares `bbox` with `expected_bbox`, given as left, top, width and height.

## Other

- `no_pii`: looks for email addresses, US social security numbers, payment cards and AWS access key
  ids. It finds patterns, not names or addresses, so a pass does not prove there is no personal data.
- `latency(threshold=2000)`: milliseconds taken by the target.
