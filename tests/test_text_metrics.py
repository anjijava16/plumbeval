import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from plumbeval import metrics as m
from plumbeval.metrics._text import edit_distance, lcs_length, tokenize

TEXT = "the refund was approved within five days"
SIMILARITIES = [
    m.edit_similarity,
    m.jaro_winkler,
    m.token_f1,
    m.jaccard,
    m.cosine_similarity,
    m.bleu,
    m.rouge_n,
    m.rouge_l,
]


def value(metric, output, expected):
    score = metric.evaluate({"output": output, "expected": expected})
    assert score.status == "ok", score.reason
    return score.value


@pytest.mark.parametrize("metric", SIMILARITIES, ids=lambda x: x.name)
@pytest.mark.parametrize("text", [TEXT, "Paris", "", "!!!", "東京都", "తెలుగు భాష"])
def test_identical_texts_score_one(metric, text):
    assert value(metric, text, text) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", SIMILARITIES, ids=lambda x: x.name)
def test_empty_output_scores_zero(metric):
    assert value(metric, "", TEXT) == 0.0


@pytest.mark.parametrize("metric", SIMILARITIES, ids=lambda x: x.name)
@given(a=st.text(max_size=40), b=st.text(max_size=40))
def test_scores_stay_between_zero_and_one(metric, a, b):
    assert 0.0 <= value(metric, a, b) <= 1.0


@pytest.mark.parametrize("metric", SIMILARITIES, ids=lambda x: x.name)
def test_best_of_several_references(metric):
    assert value(metric, "Tokyo", ["Osaka", "Tokyo"]) == pytest.approx(1.0)


def slow_edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def slow_lcs(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            table[i + 1][j + 1] = (
                table[i][j] + 1 if x == y else max(table[i][j + 1], table[i + 1][j])
            )
    return table[-1][-1]


@given(st.text("abc", max_size=80), st.text("abc", max_size=80))
def test_bit_parallel_algorithms_match_the_textbook_ones(a, b):
    assert edit_distance(a, b) == slow_edit_distance(a, b)
    assert lcs_length(a, b) == slow_lcs(a, b)


words = st.lists(st.sampled_from(["the", "a", "cat", "sat", "on", "mat", "ran"]), max_size=20)


@given(words, words)
def test_bleu_matches_sacrebleu(a, b):
    sacrebleu = pytest.importorskip("sacrebleu")
    a, b = " ".join(a), " ".join(b)
    if not a or not b:
        return
    metric = sacrebleu.BLEU(tokenize="none", effective_order=True, force=True)
    assert value(m.bleu, a, b) == pytest.approx(metric.sentence_score(a, [b]).score / 100)


@given(words, words)
def test_rouge_matches_rouge_score(a, b):
    module = pytest.importorskip("rouge_score.rouge_scorer")
    a, b = " ".join(a), " ".join(b)
    if not a or not b:
        return
    reference = module.RougeScorer(["rouge1", "rougeL"]).score(b, a)
    assert value(m.rouge_n, a, b) == pytest.approx(reference["rouge1"].fmeasure)
    assert value(m.rouge_l, a, b) == pytest.approx(reference["rougeL"].fmeasure)


@given(st.text("abcde", max_size=15), st.text("abcde", max_size=15))
def test_string_distances_match_rapidfuzz(a, b):
    distance = pytest.importorskip("rapidfuzz.distance")
    assert value(m.jaro_winkler, a, b) == pytest.approx(distance.JaroWinkler.similarity(a, b))
    expected = distance.Levenshtein.normalized_similarity(a, b)
    assert value(m.edit_similarity, a, b) == pytest.approx(expected)


def test_known_values():
    assert value(m.token_f1, "yes yes yes yes", "yes") == pytest.approx(0.4)
    assert value(m.jaccard, "a b c", "b c d") == pytest.approx(0.5)
    assert value(m.cosine_similarity, "a b", "a c") == pytest.approx(0.5)
    assert value(m.jaro_winkler, "MARTHA", "MARHTA") == pytest.approx(0.9611, abs=1e-4)
    assert value(m.rouge_n(n=2), "a b c", "a b d") == pytest.approx(0.5)


def test_matches():
    assert value(m.exact_match, "Paris", "Paris") == 1
    assert value(m.exact_match, "paris", "Paris") == 0
    assert value(m.exact_match, 42, "42") == 1
    assert value(m.normalized_match, " PARIS! ", "paris") == 1
    assert value(m.contains, "It is Paris.", "paris") == 1
    assert value(m.contains(ignore_case=False), "It is Paris.", "paris") == 0
    assert value(m.contains, "", "Paris") == 0
    assert value(m.contains, "Par", "Paris") == 0


def test_contains_rejects_an_empty_expected_value():
    assert m.contains.evaluate({"output": "x", "expected": ""}).status == "error"
    assert m.exact_match.evaluate({"output": "x", "expected": []}).status == "error"


@pytest.mark.parametrize(
    ("output", "expected", "match"),
    [
        ("1,234.50", 1234.5, 1),
        ("$42", "42", 1),
        ("42%", "42", 1),
        ("-5", "5", 0),
        ("1e3", "1000", 1),
        ("12,34", "1234", 0),
        ("about 42", "42", 0),
        ("", "42", 0),
        (".", "42", 0),
        (True, "1", 0),
    ],
)
def test_numeric_match(output, expected, match):
    assert value(m.numeric_match, output, expected) == match


def test_numeric_match_tolerance_and_bad_reference():
    assert value(m.numeric_match(abs_tol=0.1), "3.1", "3.14") == 1
    assert m.numeric_match.evaluate({"output": "1", "expected": "one"}).status == "error"


def test_pattern_metrics():
    case = {"output": "Order AB-123 ships in two days."}
    assert m.regex_match(pattern=r"[A-Z]{2}-\d+").evaluate(case).passed
    assert not m.regex_match(pattern=r"^\d+$").evaluate(case).passed
    score = m.keyword_coverage(keywords=["two days", "ships", "ship"]).evaluate(case)
    assert score.value == pytest.approx(2 / 3)
    assert score.reason == "missing: ship"
    assert m.keyword_coverage(keywords="ships").evaluate(case).status == "error"
    assert m.word_count(max_words=3).evaluate(case).passed is False
    assert m.word_count(max_words=20).evaluate(case).passed is True


def test_tokenizer_keeps_words_of_other_scripts_whole():
    assert tokenize("It's 5pm, OK?") == ["it", "s", "5pm", "ok"]
    assert tokenize("हिन्दी भाषा।") == ["हिन्दी", "भाषा"]
    assert tokenize("東京 is big") == ["東", "京", "is", "big"]


def test_long_texts_are_fast_enough_to_use():
    a, b = "lorem ipsum " * 1000, "lorem dolor " * 1000
    assert 0 < value(m.edit_similarity, a, b) < 1
    assert not math.isnan(value(m.rouge_l, a, b))
