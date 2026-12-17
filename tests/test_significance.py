"""The χ² and binomial tests give textbook answers, and the corpus results hang together."""

import random
from math import comb

import numpy as np
import pytest

import dataset
import significance as sg
from dataset import Message
from features import encode, words

needs_corpus = pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")


# ── p-values ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("critical, level", [(2.706, 0.10), (3.841, 0.05), (6.635, 0.01), (10.828, 0.001)])
def test_chi_squared_p_matches_the_table_of_critical_values(critical, level):
    assert sg.chi_squared_p(critical) == pytest.approx(level, rel=2e-3)


def test_chi_squared_p_is_one_at_zero_and_falls():
    assert sg.chi_squared_p(0) == 1
    values = [sg.chi_squared_p(x) for x in (0.5, 1, 2, 5, 20)]
    assert values == sorted(values, reverse=True)


def test_binomial_p_by_hand():
    # X ~ B(10, 0.5): P(X ≤ 1) = (1 + 10) / 1024, two tails double it
    assert sg.binomial_p(1, 10) == pytest.approx(22 / 1024)
    assert sg.binomial_p(9, 10) == pytest.approx(22 / 1024)
    assert sg.binomial_p(5, 10) == 1.0
    assert sg.binomial_p(0, 0) == 1.0


def test_binomial_p_adds_up_every_result_at_least_as_extreme():
    for n in range(1, 25):
        for k in range(n + 1):
            far = abs(k - n / 2)
            exact = sum(comb(n, i) for i in range(n + 1) if abs(i - n / 2) >= far) / 2 ** n
            assert sg.binomial_p(k, n) == pytest.approx(exact)


# ── The 2×2 table ────────────────────────────────────────────────────────────

def test_chi_squared_by_hand():
    t = sg.Table(10, 20, 30, 40)
    # totals: rows 30, 70; columns 40, 60; n = 100
    assert t.expected == ((12, 18), (28, 42))
    assert t.chi_squared == pytest.approx(4 / 12 + 4 / 18 + 4 / 28 + 4 / 42)
    assert t.valid


def test_independent_table_gives_zero():
    t = sg.Table(10, 20, 30, 60)   # a·d = b·c: the rows have the same proportions
    assert t.chi_squared == pytest.approx(0)
    assert t.phi == pytest.approx(0)
    assert t.p_value == pytest.approx(1)


def test_expected_counts_keep_the_totals():
    rng = random.Random(1)
    for _ in range(200):
        t = sg.Table(*(rng.randint(1, 500) for _ in range(4)))
        e = t.expected
        assert [sum(row) for row in e] == pytest.approx(t.row_totals)
        assert [e[0][j] + e[1][j] for j in range(2)] == pytest.approx(t.column_totals)


def test_chi_squared_is_n_phi_squared_and_phi_is_the_correlation_coefficient():
    rng = random.Random(2)
    for _ in range(200):
        t = sg.Table(*(rng.randint(1, 300) for _ in range(4)))
        assert t.chi_squared == pytest.approx(t.n * t.phi ** 2)
        x = [1] * (t.a + t.b) + [0] * (t.c + t.d)
        y = [1] * t.a + [0] * t.b + [1] * t.c + [0] * t.d
        assert t.phi == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_small_expected_counts_make_the_test_invalid():
    t = sg.Table(1, 9, 4, 86)   # E for the first cell = 10 × 5 / 100 = 0.5
    assert t.min_expected == pytest.approx(0.5)
    assert not t.valid
    assert sg.verdict(t).startswith("not valid")


def test_empty_row_adds_nothing():
    t = sg.Table(0, 0, 5, 7)
    assert t.chi_squared == 0
    assert t.phi == 0


def test_table_of_counts_each_item_once():
    items = [(1, 1), (1, 0), (1, 0), (0, 1), (0, 0), (0, 0), (0, 0)]
    t = sg.table_of(items, lambda i: i[0], lambda i: i[1])
    assert (t.a, t.b, t.c, t.d) == (1, 2, 1, 3)


# ── Paired comparison ────────────────────────────────────────────────────────

TOY = [Message(i, "spam" if i % 3 == 0 else "ham", f"text {i}") for i in range(1, 31)]


def test_paired_counts_only_messages_where_one_is_right():
    always_ham = lambda m: False
    perfect = lambda m: m.is_spam
    r = sg.paired(TOY, always_ham, perfect)
    spam = sum(m.is_spam for m in TOY)
    assert (r["only_a"], r["only_b"], r["disagreements"]) == (0, spam, spam)
    assert (r["errors_a"], r["errors_b"]) == (spam, 0)
    assert r["binomial_p"] == pytest.approx(2 / 2 ** spam)


def test_paired_difference_in_errors_equals_difference_in_wins():
    rng = random.Random(3)
    guesses = {name: {m.index: rng.random() < 0.5 for m in TOY} for name in "ab"}
    r = sg.paired(TOY, lambda m: guesses["a"][m.index], lambda m: guesses["b"][m.index])
    assert r["errors_a"] - r["errors_b"] == r["only_b"] - r["only_a"]
    assert r["mcnemar"] == pytest.approx((r["only_a"] - r["only_b"]) ** 2 / r["disagreements"])


def test_identical_predictors_never_disagree():
    r = sg.paired(TOY, lambda m: m.index % 2 == 0, lambda m: m.index % 2 == 0)
    assert r["disagreements"] == 0
    assert r["binomial_p"] == 1.0


# ── On the corpus ────────────────────────────────────────────────────────────

@needs_corpus
def test_significance_on_the_corpus():
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    vocab = {m.index: words(m.text) for m in messages}
    r = sg.run(messages, bits, vocab)

    assert r["texts"] == len({m.text for m in messages})
    for row in r["inputs"]:
        t = row["table"]
        assert t.n == r["texts"]
        assert t.a + t.c == r["spam"]
        assert t.valid and t.p_value < sg.LEVEL and t.phi > 0    # every input goes with spam

    for row in r["pairs"]:
        assert row["table"].n == (r["spam"] if row["class"] == "spam" else r["texts"] - r["spam"])

    for c in r["comparisons"]:
        assert c["errors_a"] - c["errors_b"] == c["only_b"] - c["only_a"]
        if (c["a"], c["b"]) == ("main", "best"):
            assert c["binomial_p"] < sg.LEVEL and c["only_b"] > c["only_a"]

    report = sg.build_report(r)
    assert "Worked example: K" in report
    assert "p = < " not in report
