"""Naive Bayes is computed correctly, and on four bits it really is a Boolean rule."""

import random
from itertools import product
from math import exp, log

import pytest

import compare_models as cm
import dataset
import rule_search as rs
from dataset import Message
from features import encode, words

needs_corpus = pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")

TOY = [
    Message(1, "spam", "WIN a FREE prize, txt 87121 now"),
    Message(2, "spam", "Claim your free cash at www.prize.com"),
    Message(3, "spam", "Urgent! You won £500, call 09061701461"),
    Message(4, "ham", "Are we still on for lunch?"),
    Message(5, "ham", "I'll call you later, ok"),
    Message(6, "ham", "Is the free trial still on?"),
    Message(7, "ham", "ok see you soon"),
]


def toy():
    return {m.index: encode(m.text) for m in TOY}, {m.index: words(m.text) for m in TOY}


def random_messages(rng, n):
    """Messages whose bits are set directly, so any truth-table counts can occur."""
    messages, bits = [], {}
    for i in range(1, n + 1):
        messages.append(Message(i, rng.choice(["spam", "ham"]), f"message {i}"))
        bits[i] = {s: rng.random() < 0.4 for s in rs.INPUTS}
    return messages, bits


# ── Naive Bayes on bits ──────────────────────────────────────────────────────

def test_bits_bayes_counts_with_laplace_smoothing():
    bits, _ = toy()
    model = cm.BitsBayes.train(TOY, bits)
    assert model.log_prior[True] == pytest.approx(log(3 / 7))
    # K is 1 in all 3 spam messages and 1 of 4 ham ("free trial"): (3+1)/(3+2) and (1+1)/(4+2)
    assert model.p_one[True]["K"] == pytest.approx(4 / 5)
    assert model.p_one[False]["K"] == pytest.approx(2 / 6)


def test_bits_bayes_decides_by_its_truth_table():
    bits, _ = toy()
    model = cm.BitsBayes.train(TOY, bits)
    column = model.column()
    assert len(column) == 16 and set(column) <= {0, 1}
    for values in product((False, True), repeat=4):
        b = dict(zip(rs.INPUTS, values))
        assert model(b) == bool(column[rs.row_index(b)])


def test_bits_bayes_never_beats_the_limit():
    """Any model on four bits is a Boolean rule, so it makes at least least_mistakes errors."""
    rng = random.Random(5)
    for _ in range(30):
        messages, bits = random_messages(rng, 60)
        counts = rs.row_counts(messages, bits)
        model = cm.BitsBayes.train(messages, bits)
        trained = rs.score(model.column(), counts)
        assert trained.fp + trained.fn >= rs.least_mistakes(counts)


# ── Naive Bayes on words ─────────────────────────────────────────────────────

def test_word_probabilities_sum_to_one_in_each_class():
    _, vocab = toy()
    model = cm.WordsBayes.train(TOY, vocab)
    for c in (True, False):
        assert sum(exp(v) for v in model.log_p[c].values()) == pytest.approx(1)


def test_words_bayes_learns_the_toy_examples():
    _, vocab = toy()
    model = cm.WordsBayes.train(TOY, vocab)
    assert model(words("claim your prize now"))
    assert not model(words("see you later"))
    assert model.weight("prize") > 0 > model.weight("later")


def test_unknown_words_are_ignored():
    _, vocab = toy()
    model = cm.WordsBayes.train(TOY, vocab)
    prior = model.log_prior[True] - model.log_prior[False]
    assert model.margin({"zebra", "quantum"}) == pytest.approx(prior)


def test_reasons_point_the_way_of_the_decision():
    _, vocab = toy()
    model = cm.WordsBayes.train(TOY, vocab)
    spam_words = words("claim your prize now")
    assert model.reasons(spam_words)[0][1] > 0
    ham_words = words("see you later ok")
    assert model.reasons(ham_words)[0][1] < 0


# ── Comparison ───────────────────────────────────────────────────────────────

def test_outcome_of_uses_the_sets():
    o = cm.outcome_of(TOY, lambda m: m.index in {1, 2, 6})
    assert (o.tp, o.fp, o.fn, o.tn) == (2, 1, 1, 3)


def test_markup_messages():
    messages = [Message(1, "ham", "I am  &lt;#&gt;  inches"), Message(2, "ham", "plain")]
    assert [m.index for m in cm.markup_messages(messages)] == [1]


@needs_corpus
def test_comparison_on_the_corpus_agrees_with_the_rule_search():
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    vocab = {m.index: words(m.text) for m in messages}
    results = cm.compare(messages, bits, vocab)
    search = rs.split_half(messages, bits)

    for r, s in zip(results, search):
        assert (r["trained_on"], r["tested_on"]) == (s["chosen_on"], s["tested_on"])
        for name, key in (("main", "main"), ("best", "best")):
            o = r["outcomes"][name]
            assert (o.tp, o.fp, o.fn, o.tn) == (s[key]["tp"], s[key]["fp"], s[key]["fn"], s[key]["tn"])
        assert r["best_rule"] == s["rule"]
        assert r["bits_bayes_train_errors"] >= r["train_limit"]
        assert sum(r["agreement"].values()) == r["test_messages"]
        assert 0 <= r["unseen_caught"] <= r["unseen_spam"]
    assert sum(r["unseen_spam"] for r in results) == 35
