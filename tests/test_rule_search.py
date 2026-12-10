"""The exhaustive rule search scores rules correctly, its shortcut finds the true
best rule, and its expressions have exactly the truth table they claim."""

import random
from itertools import product

import pytest

import dataset
import rule_search as rs
from experiment import evaluate
from features import encode
from rules import CAPS_RULE, MAIN_RULE

needs_corpus = pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")


def random_counts(rng, rows, empty_share=0.2):
    """A made-up table of (ham, spam) per row, some rows empty, some with ties."""
    counts = []
    for _ in range(rows):
        if rng.random() < empty_share:
            counts.append((0, 0))
        else:
            counts.append((rng.randint(0, 30), rng.randint(0, 30)))
    return counts


def holds(expression, inputs, row):
    """Evaluate a printed expression such as 'K ∧ (L ∨ ¬N)' on one truth-table row."""
    values = dict(zip(inputs, rs.row_bits(row, len(inputs))))
    python = expression.replace("∧", " and ").replace("∨", " or ").replace("¬", " not ")
    return bool(eval(python, {"__builtins__": {}}, {s: bool(v) for s, v in values.items()}))


# ── The rules as truth-table columns ─────────────────────────────────────────

def test_main_rule_column_is_spam_on_the_last_seven_rows():
    assert rs.column_of(MAIN_RULE) == (0,) * 9 + (1,) * 7
    assert sum(rs.column_of(CAPS_RULE)) == 2 ** 4 - 1  # K=1 rows, except the one where L, N, C, U are all 0


def test_row_index_matches_the_rule_modules_numbering():
    from rules import row_number

    for values in product((False, True), repeat=4):
        bits = dict(zip(rs.INPUTS, values))
        assert rs.row_index(bits) + 1 == row_number(MAIN_RULE, bits)


def test_score_adds_up_the_rows():
    counts = [(5, 1), (2, 7), (0, 3), (4, 0)]
    o = rs.score((0, 1, 1, 0), counts)
    assert (o.tp, o.fp, o.fn, o.tn) == (10, 2, 1, 9)


def test_there_are_two_to_the_power_rows_rules():
    assert len(rs.all_rules([(1, 1)] * 4)) == 2 ** 4
    assert len({column for column, _ in rs.all_rules([(1, 1)] * 16)}) == 65_536


# ── The shortcut and the limit agree with the full search ───────────────────

@pytest.mark.parametrize("metric", ["f1", "accuracy"])
@pytest.mark.parametrize("rows", [4, 8, 16])
def test_cutoff_shortcut_finds_the_best_of_all_rules(metric, rows):
    rng = random.Random(rows)
    for _ in range(40 if rows < 16 else 3):
        counts = random_counts(rng, rows)
        exhaustive = rs.best_rule(rs.all_rules(counts), metric)[1]
        shortcut = rs.best_by_cutoff(counts, metric)[1]
        assert getattr(shortcut, metric) == pytest.approx(getattr(exhaustive, metric))


def test_least_mistakes_is_what_the_best_rule_makes():
    rng = random.Random(7)
    for _ in range(40):
        counts = random_counts(rng, 8)
        fewest = min(o.fp + o.fn for _, o in rs.all_rules(counts))
        assert rs.least_mistakes(counts) == fewest


def test_a_new_input_never_raises_the_limit():
    """Adding an input splits every row in two, and min(a + c, b + d) >= min(a, b) + min(c, d)."""
    rng = random.Random(11)
    for _ in range(100):
        counts = random_counts(rng, 16)
        merged = [(counts[i][0] + counts[i + 1][0], counts[i][1] + counts[i + 1][1]) for i in range(0, 16, 2)]
        assert rs.least_mistakes(counts) <= rs.least_mistakes(merged)


def test_frontier_rules_are_not_beaten_on_both_precision_and_recall():
    rng = random.Random(3)
    counts = random_counts(rng, 8, empty_share=0)
    rules = rs.all_rules(counts)
    for _, f in rs.frontier(rules):
        assert not any(o.precision >= f.precision and o.recall >= f.recall
                       and (o.precision, o.recall) != (f.precision, f.recall) for _, o in rules)


# ── Expressions ──────────────────────────────────────────────────────────────

def test_main_rule_expression_comes_back_in_its_factored_form():
    assert rs.simplest_expression(rs.column_of(MAIN_RULE)) == "K ∧ (L ∨ N ∨ C)"
    assert rs.simplest_expression(rs.column_of(CAPS_RULE), rs.INPUTS_WITH_U) == "K ∧ (L ∨ N ∨ C ∨ U)"


def test_small_expressions():
    two = ("K", "L")
    assert rs.simplest_expression((0, 0, 0, 0), two) == "0"
    assert rs.simplest_expression((1, 1, 1, 1), two) == "1"
    assert rs.simplest_expression((0, 0, 1, 1), two) == "K"
    assert rs.simplest_expression((1, 1, 0, 0), two) == "¬K"
    assert rs.simplest_expression((0, 1, 1, 0), two) == "(¬K ∧ L) ∨ (K ∧ ¬L)"   # exclusive or
    majority = tuple(int(sum(rs.row_bits(r, 3)) >= 2) for r in range(8))
    assert rs.simplest_expression(majority, ("K", "L", "N")) == "(K ∧ L) ∨ (K ∧ N) ∨ (L ∧ N)"


@pytest.mark.parametrize("inputs", [rs.INPUTS, rs.INPUTS_WITH_U])
def test_every_expression_has_exactly_its_rules_truth_table(inputs):
    rng = random.Random(len(inputs))
    rows = 2 ** len(inputs)
    for _ in range(150):
        column = tuple(rng.randint(0, 1) for _ in range(rows))
        expression = rs.simplest_expression(column, inputs)
        assert [int(holds(expression, inputs, r)) for r in range(rows)] == list(column), expression


# ── On the real corpus ───────────────────────────────────────────────────────

@needs_corpus
def test_search_on_the_corpus_agrees_with_the_experiment():
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    r = rs.run(messages, bits)

    expected, _ = evaluate(messages, bits, MAIN_RULE)
    assert (r["main"].tp, r["main"].fp, r["main"].fn, r["main"].tn) == \
        (expected.tp, expected.fp, expected.fn, expected.tn)
    caps, _ = evaluate(messages, bits, CAPS_RULE)
    assert r["with_U"]["caps"].tp == caps.tp and r["with_U"]["caps"].fp == caps.fp

    assert r["rules_tested"] == 65_536
    assert sum(ham + spam for ham, spam in r["counts"]) == len(messages)
    best = r["best_f1"]
    assert best.fp + best.fn == r["least_mistakes"]   # the best rule reaches the limit
    assert r["best_f1"].f1 > r["main"].f1
    assert r["main_rank_f1"] > 1 and not r["main_on_frontier"]
    assert r["with_U"]["least_mistakes"] <= r["least_mistakes"]   # U splits every row
    for s in r["split_half"]:
        assert s["best"]["f1"] > s["main"]["f1"]
