"""The decision layer: each rule is a single Boolean expression (Section 5.2).

Python's `and`, `or` and `not` implement ∧, ∨ and ¬ directly, so each rule
is transcribed from the essay almost word for word.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Mapping

Bits = Mapping[str, bool]


def is_spam(f: Bits) -> bool:
    """Spam = K ∧ (L ∨ N ∨ C) - the bot's rule, in factored form."""
    return f["K"] and (f["L"] or f["N"] or f["C"])


def is_spam_unfactored(f: Bits) -> bool:
    """Spam = (K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C) - the same rule before factoring out K."""
    return (f["K"] and f["L"]) or (f["K"] and f["N"]) or (f["K"] and f["C"])


def is_spam_with_caps(f: Bits) -> bool:
    """Spam = K ∧ (L ∨ N ∨ C ∨ U) - the Section 7 variant with 'shouty capitals'."""
    return f["K"] and (f["L"] or f["N"] or f["C"] or f["U"])


@dataclass(frozen=True)
class Rule:
    name: str
    formula: str
    inputs: tuple[str, ...]   # the variables the rule reads, in truth-table order
    payload: tuple[str, ...]  # the OR-ed terms that must back up K
    decide: Callable[[Bits], bool]

    def __call__(self, bits: Bits) -> bool:
        return bool(self.decide(bits))


MAIN_RULE = Rule(
    name="main",
    formula="Spam = K ∧ (L ∨ N ∨ C)",
    inputs=("K", "L", "N", "C"),
    payload=("L", "N", "C"),
    decide=is_spam,
)

CAPS_RULE = Rule(
    name="caps variant",
    formula="Spam = K ∧ (L ∨ N ∨ C ∨ U)",
    inputs=("K", "L", "N", "C", "U"),
    payload=("L", "N", "C", "U"),
    decide=is_spam_with_caps,
)

RULES = (MAIN_RULE, CAPS_RULE)


def truth_table(rule: Rule) -> list[tuple[dict[str, bool], bool]]:
    """Every combination of the rule's inputs with its output, in binary order.

    Row 1 is all zeros and the last row is all ones, so for the main rule
    the rows run 0000, 0001, ..., 1111 (2^4 = 16 rows).
    """
    rows = []
    for values in product((False, True), repeat=len(rule.inputs)):
        bits = dict(zip(rule.inputs, values))
        rows.append((bits, rule(bits)))
    return rows


def row_number(rule: Rule, bits: Bits) -> int:
    """Which truth-table row (1-based) a combination of bits falls in."""
    index = 0
    for symbol in rule.inputs:
        index = index * 2 + int(bits[symbol])
    return index + 1


def show_working(rule: Rule, bits: Bits) -> list[str]:
    """The rule evaluated step by step, e.g. ['1 ∧ (0 ∨ 1 ∨ 0)', '1 ∧ 1', '1']."""
    k = int(bits["K"])
    payload = [int(bits[s]) for s in rule.payload]
    inner = int(any(payload))
    return [
        f"{k} ∧ ({' ∨ '.join(map(str, payload))})",
        f"{k} ∧ {inner}",
        str(k & inner),
    ]
