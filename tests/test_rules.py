"""Proof by exhaustion: check the rules against every row of their truth tables."""

from itertools import product

from rules import (
    CAPS_RULE,
    MAIN_RULE,
    is_spam,
    is_spam_unfactored,
    row_number,
    show_working,
    truth_table,
)


def all_rows(symbols):
    for values in product((False, True), repeat=len(symbols)):
        yield dict(zip(symbols, values))


def test_main_rule_has_16_rows():
    assert len(truth_table(MAIN_RULE)) == 16


def test_main_rule_fires_only_when_k_and_some_payload():
    for bits, output in truth_table(MAIN_RULE):
        expected = bits["K"] and (bits["L"] or bits["N"] or bits["C"])
        assert output == expected


def test_main_rule_fires_on_exactly_7_rows():
    # K = 1 (8 rows) minus the one row where L = N = C = 0.
    assert sum(output for _, output in truth_table(MAIN_RULE)) == 7


def test_distributive_law_factored_equals_unfactored():
    # (K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C) = K ∧ (L ∨ N ∨ C)
    for bits in all_rows("KLNC"):
        assert bool(is_spam(bits)) == bool(is_spam_unfactored(bits))


def test_de_morgan_not_spam():
    # ¬(K ∧ (L ∨ N ∨ C)) = ¬K ∨ (¬L ∧ ¬N ∧ ¬C)
    for b in all_rows("KLNC"):
        lhs = not is_spam(b)
        rhs = (not b["K"]) or ((not b["L"]) and (not b["N"]) and (not b["C"]))
        assert lhs == rhs


def test_de_morgan_basic_laws():
    for b in all_rows("AB"):
        assert (not (b["A"] and b["B"])) == ((not b["A"]) or (not b["B"]))
        assert (not (b["A"] or b["B"])) == ((not b["A"]) and (not b["B"]))


def test_caps_rule_only_adds_spam_never_removes_it():
    # Adding a term to the OR can only turn verdicts from 0 to 1, so the
    # set of messages flagged by the main rule is a subset of the variant's.
    for bits in all_rows("KLNCU"):
        if MAIN_RULE(bits):
            assert CAPS_RULE(bits)


def test_caps_rule_has_32_rows():
    assert len(truth_table(CAPS_RULE)) == 32


def test_row_numbers_follow_binary_order():
    assert row_number(MAIN_RULE, dict(K=0, L=0, N=0, C=0)) == 1
    assert row_number(MAIN_RULE, dict(K=1, L=0, N=1, C=1)) == 12
    assert row_number(MAIN_RULE, dict(K=1, L=1, N=1, C=1)) == 16
    for i, (bits, _) in enumerate(truth_table(MAIN_RULE), start=1):
        assert row_number(MAIN_RULE, bits) == i


def test_show_working_matches_rule_on_every_row():
    for rule in (MAIN_RULE, CAPS_RULE):
        for bits, output in truth_table(rule):
            assert show_working(rule, bits)[-1] == str(int(output))


def test_show_working_example():
    bits = dict(K=True, L=False, N=True, C=False)
    assert show_working(MAIN_RULE, bits) == ["1 ∧ (0 ∨ 1 ∨ 0)", "1 ∧ 1", "1"]
