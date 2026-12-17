"""Is it chance? Significance tests on the spam bot.

    python significance.py

Three questions, each answered with a hypothesis test from IB Mathematics:
Applications and Interpretation SL (the χ² test for independence and the
binomial distribution):

  1. Does each input go with spam?
     A χ² test for independence on the 2×2 table input (yes/no) × label
     (spam/ham). H0: the input and the label are independent.

  2. Are the inputs independent of each other inside each class?
     The same test on every pair of K, L, N, C, inside the spam messages and
     inside the ham messages. Naive Bayes (compare_models.py) assumes they are.

  3. Is a better rule really better, or did it get lucky?
     On the half of the corpus neither rule was chosen on, count the messages
     where exactly one of the two is right. If both were equally good, each such
     message would favour either one with probability 1/2, so the count for one
     of them is X ~ B(n, 0.5). This is the sign test; McNemar's χ² test is the
     large-sample version of the same idea.

Each distinct text is counted once. Both tests need independent observations,
and a second copy of a text is not new evidence (the corpus has 5,574 messages
but 5,171 distinct texts).

χ² is worked out the way a GDC does it, without Yates' continuity correction:

    E = row total × column total / grand total        χ² = Σ (O − E)² / E

A 2×2 table has (2 − 1)(2 − 1) = 1 degree of freedom. If Z ~ N(0, 1) then
Z² ~ χ²(1), so the p-value is

    P(χ²(1) > x) = P(|Z| > √x) = erfc(√(x / 2)).

The χ² test is only valid if every expected count is at least 5.

Writes results/significance.md and results/significance.json.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import comb, erfc, sqrt

import dataset
from compare_models import WordsBayes
from experiment import RESULTS_DIR, fmt, markdown_table, pct, unique_messages
from explain import SIGNS
from features import encode, words
from rule_search import (INPUTS, INPUTS_WITH_U, best_by_cutoff, column_of, row_counts, row_index,
                         simplest_expression, split_halves)
from rules import MAIN_RULE

LEVEL = 0.05          # significance level
CRITICAL = 3.841      # χ² critical value with 1 degree of freedom at the 5% level
MIN_EXPECTED = 5      # the χ² test is valid only if every expected count is at least this

MEANING = {"K": "a spam word", **SIGNS}


# ── The two tests ────────────────────────────────────────────────────────────

def chi_squared_p(x: float) -> float:
    """P(χ²(1) > x): the p-value of a χ² statistic with 1 degree of freedom."""
    return erfc(sqrt(x / 2))


def binomial_p(k: int, n: int) -> float:
    """Two-tailed p-value of k out of n if X ~ B(n, 0.5).

    The probability of a result at least as far from n/2 as k:
    P(X ≤ min(k, n − k)) + P(X ≥ max(k, n − k)), which is 2·P(X ≤ min(k, n − k)) by symmetry.
    """
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Table:
    """A 2×2 table of observed counts.

                     column yes   column no
        row yes          a            b
        row no           c            d
    """
    a: int
    b: int
    c: int
    d: int

    @property
    def observed(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (self.a, self.b), (self.c, self.d)

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    @property
    def row_totals(self) -> tuple[int, int]:
        return self.a + self.b, self.c + self.d

    @property
    def column_totals(self) -> tuple[int, int]:
        return self.a + self.c, self.b + self.d

    @property
    def expected(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """E = row total × column total / grand total, for each cell."""
        return tuple(tuple(r * c / self.n for c in self.column_totals) for r in self.row_totals)

    @property
    def min_expected(self) -> float:
        return min(min(row) for row in self.expected)

    @property
    def valid(self) -> bool:
        return self.min_expected >= MIN_EXPECTED

    @property
    def terms(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """(O − E)² / E for each cell. A cell with E = 0 (an empty row or column) has O = 0 and adds nothing."""
        return tuple(tuple((o - e) ** 2 / e if e else 0.0 for o, e in zip(o_row, e_row))
                     for o_row, e_row in zip(self.observed, self.expected))

    @property
    def chi_squared(self) -> float:
        return sum(sum(row) for row in self.terms)

    @property
    def p_value(self) -> float:
        return chi_squared_p(self.chi_squared)

    @property
    def phi(self) -> float:
        """φ: the correlation coefficient r of the two yes/no variables (yes = 1, no = 0).

        Positive if "yes" in the rows goes with "yes" in the columns. χ² = n·φ².
        """
        r1, r2 = self.row_totals
        c1, c2 = self.column_totals
        denominator = sqrt(r1 * r2 * c1 * c2)
        return (self.a * self.d - self.b * self.c) / denominator if denominator else 0.0

    def as_dict(self) -> dict:
        return {"observed": self.observed, "expected": self.expected, "chi_squared": self.chi_squared,
                "p_value": self.p_value, "phi": self.phi, "min_expected": self.min_expected, "valid": self.valid}


def table_of(items, row, column) -> Table:
    """Count items by two yes/no questions: row(item) picks the row, column(item) the column."""
    counts = Counter((bool(row(item)), bool(column(item))) for item in items)
    return Table(counts[True, True], counts[True, False], counts[False, True], counts[False, False])


def verdict(t: Table) -> str:
    if not t.valid:
        return "not valid (E < 5)"
    return "reject H0" if t.p_value < LEVEL else "do not reject H0"


# ── 1. Each input against the label ──────────────────────────────────────────

def inputs_against_label(texts, bits, inputs=INPUTS_WITH_U) -> list[dict]:
    """Rows: the input is there or not. Columns: spam or ham."""
    return [{"input": s, "table": table_of(texts, lambda m: bits[m.index][s], lambda m: m.is_spam)}
            for s in inputs]


def spam_share(t: Table) -> tuple[float, float]:
    """P(spam | input) and P(spam | no input), from a table made by inputs_against_label."""
    with_it, without_it = t.row_totals
    return (t.a / with_it if with_it else 0.0), (t.c / without_it if without_it else 0.0)


# ── 2. Pairs of inputs inside each class ─────────────────────────────────────

def pairs_within_class(texts, bits, inputs=INPUTS) -> list[dict]:
    """Rows: the first input is there or not. Columns: the second input is there or not."""
    rows = []
    for spam in (True, False):
        group = [m for m in texts if m.is_spam == spam]
        for x, y in combinations(inputs, 2):
            rows.append({"class": "spam" if spam else "ham", "pair": (x, y),
                         "table": table_of(group, lambda m: bits[m.index][x], lambda m: bits[m.index][y])})
    return rows


# ── 3. Two rules on the same unseen messages ─────────────────────────────────

NAMES = {"main": "Main rule", "best": "Best Boolean rule", "words_bayes": "Naive Bayes on words"}
COMPARISONS = (("main", "best"), ("best", "words_bayes"))


def paired(test, predict_a, predict_b) -> dict:
    """The messages where exactly one of two predictors is right, and both tests on those counts."""
    right_a = {m.index for m in test if predict_a(m) == m.is_spam}
    right_b = {m.index for m in test if predict_b(m) == m.is_spam}
    only_a, only_b = len(right_a - right_b), len(right_b - right_a)
    n = only_a + only_b
    mcnemar = (only_a - only_b) ** 2 / n if n else 0.0
    return {"errors_a": len(test) - len(right_a), "errors_b": len(test) - len(right_b),
            "only_a": only_a, "only_b": only_b, "disagreements": n,
            "binomial_p": binomial_p(only_a, n), "mcnemar": mcnemar, "mcnemar_p": chi_squared_p(mcnemar)}


def rule_comparisons(messages, bits, vocab) -> list[dict]:
    """Choose or train on one half, compare on the distinct texts of the other half."""
    halves = split_halves(messages)
    main = column_of(MAIN_RULE)
    results = []
    for chosen_on, tested_on in (("odd", "even"), ("even", "odd")):
        train, test = halves[chosen_on], unique_messages(halves[tested_on])
        best, _ = best_by_cutoff(row_counts(train, bits), "f1")
        words_bayes = WordsBayes.train(train, vocab)
        predict = {
            "main": lambda m: bool(main[row_index(bits[m.index])]),
            "best": lambda m: bool(best[row_index(bits[m.index])]),
            "words_bayes": lambda m: words_bayes(vocab[m.index]),
        }
        for a, b in COMPARISONS:
            results.append({"chosen_on": chosen_on, "tested_on": tested_on, "test_texts": len(test),
                            "best_rule": simplest_expression(best), "a": a, "b": b,
                            **paired(test, predict[a], predict[b])})
    return results


def comparison_verdict(r: dict) -> str:
    if r["binomial_p"] >= LEVEL:
        return "no significant difference"
    winner = r["b"] if r["only_b"] > r["only_a"] else r["a"]
    return f"{NAMES[winner]} is better"


# ── Report ───────────────────────────────────────────────────────────────────

def p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_is(p: float) -> str:
    """'p < 0.001' or 'p = 0.013', for sentences."""
    return f"p {p_text(p)}" if p < 0.001 else f"p = {p_text(p)}"


def lower_first(text: str) -> str:
    return text[0].lower() + text[1:]


def worked_example(s: str, t: Table) -> str:
    """The χ² test for one input, every step written out as on paper."""
    rows = (f"{s} = 1", f"{s} = 0")
    (o, e, terms) = (t.observed, t.expected, t.terms)
    observed = markdown_table(
        ["Observed (O)", "Spam", "Ham", "Total"],
        [[rows[i], fmt(o[i][0]), fmt(o[i][1]), fmt(t.row_totals[i])] for i in range(2)]
        + [["Total", fmt(t.column_totals[0]), fmt(t.column_totals[1]), fmt(t.n)]])
    expected = markdown_table(
        ["Expected (E)", "Spam", "Ham"],
        [[rows[i], f"{fmt(t.row_totals[i])} × {fmt(t.column_totals[0])} / {fmt(t.n)} = {e[i][0]:,.2f}",
          f"{fmt(t.row_totals[i])} × {fmt(t.column_totals[1])} / {fmt(t.n)} = {e[i][1]:,.2f}"] for i in range(2)])
    contributions = markdown_table(
        ["(O − E)² / E", "Spam", "Ham"],
        [[rows[i], f"{terms[i][0]:,.2f}", f"{terms[i][1]:,.2f}"] for i in range(2)])
    total = " + ".join(f"{x:,.2f}" for row in terms for x in row)
    decision = (f"χ² > 3.841, so reject H0: {s} and the label are not independent."
                if t.chi_squared > CRITICAL else "χ² ≤ 3.841, so do not reject H0.")
    return "\n".join([
        f"H0: {s} and the label are independent. H1: they are not.\n",
        observed, "", expected, "",
        f"Every expected count is at least 5 (the smallest is {t.min_expected:.2f}), so the test is valid.\n",
        contributions, "",
        f"χ² = {total} = **{t.chi_squared:,.2f}**\n",
        f"Degrees of freedom = (2 − 1)(2 − 1) = 1. Critical value at the 5% level: 3.841. "
        f"{p_is(t.p_value)}.\n",
        decision,
    ])


def build_report(r: dict) -> str:
    out = ["# Is it chance? Significance tests\n",
           "Generated by `python significance.py`. Do not edit by hand - re-run the script instead.\n",
           f"Each distinct text is counted once: {fmt(r['texts'])} texts ({fmt(r['spam'])} spam, "
           f"{fmt(r['texts'] - r['spam'])} ham), from {fmt(r['messages'])} messages. The tests need independent "
           "observations, and a second copy of a text is not new evidence. Every test is at the 5% level. χ² is "
           "worked out without Yates' correction, as a GDC does it, and is only valid if every expected count is "
           "at least 5.\n"]

    out.append("## 1. Does each input go with spam?\n")
    out.append("For each input, a χ² test for independence on the table input (yes/no) × label (spam/ham). "
               "H0: the input and the label are independent.\n")
    rows = []
    for row in r["inputs"]:
        t = row["table"]
        yes, no = spam_share(t)
        rows.append([f"{row['input']} ({MEANING[row['input']]})",
                     f"{fmt(t.a)} / {fmt(t.b)}", f"{fmt(t.c)} / {fmt(t.d)}", pct(yes), pct(no),
                     f"{t.min_expected:.1f}", f"{t.chi_squared:,.1f}", p_text(t.p_value), f"{t.phi:+.3f}",
                     verdict(t)])
    out.append(markdown_table(
        ["Input", "With it: spam / ham", "Without it: spam / ham", "Spam share with it", "Spam share without it",
         "Smallest E", "χ²", "p", "φ", "Conclusion"], rows))
    strongest = max(r["inputs"], key=lambda row: row["table"].phi)
    out.append(
        "\nχ² measures how sure we can be that an input is related to spam, not how strongly: it grows with the "
        "number of messages. φ = √(χ² / n) does not. It is the correlation coefficient r of the two yes/no "
        "variables (yes = 1, no = 0), so it runs from −1 to 1, and χ² = n·φ² for any 2×2 table. "
        f"The strongest single input is {strongest['input']} ({MEANING[strongest['input']]}), φ = "
        f"{strongest['table'].phi:.3f}.\n")
    out.append("### Worked example: K\n")
    k = next(row for row in r["inputs"] if row["input"] == "K")
    out.append(worked_example("K", k["table"]))

    out.append("\n## 2. Are the inputs independent inside each class?\n")
    out.append(
        "Naive Bayes (`compare_models.py`) multiplies P(K | spam) · P(L | spam) · P(N | spam) · P(C | spam), "
        "which is P(K, L, N, C | spam) only if the inputs are independent inside spam, and the same for ham. "
        "Here is the χ² test on every pair, inside each class. H0: the two inputs are independent inside "
        "that class.\n")
    rows = []
    for row in r["pairs"]:
        t, (x, y) = row["table"], row["pair"]
        rows.append([row["class"], f"{x}, {y}", fmt(t.a), fmt(t.b), fmt(t.c), fmt(t.d), f"{t.min_expected:.2f}",
                     f"{t.chi_squared:.2f}" if t.valid else "-", p_text(t.p_value) if t.valid else "-",
                     f"{t.phi:+.3f}", verdict(t)])
    out.append(markdown_table(
        ["Class", "Pair", "Both", "First only", "Second only", "Neither", "Smallest E", "χ²", "p", "φ",
         "Conclusion"], rows))
    any_dependent = False
    for cls in ("spam", "ham"):
        group = [row for row in r["pairs"] if row["class"] == cls]
        testable = [row for row in group if row["table"].valid]
        dependent = [row for row in testable if row["table"].p_value < LEVEL]
        any_dependent = any_dependent or bool(dependent)
        if not testable:
            out.append(
                f"\nInside {cls}, no pair can be tested: the inputs are so rare there that every table has an "
                "expected count below 5.")
        else:
            names = ", ".join(f"{row['pair'][0]} and {row['pair'][1]}" for row in dependent)
            out.append(
                f"\nInside {cls}, {len(dependent)} of the {len(testable)} pairs that can be tested are not "
                f"independent at the 5% level" + (f" ({names})." if names else "."))
    if any_dependent:
        out.append(
            "\nSo the \"naive\" assumption does not hold, and the probabilities Naive Bayes multiplies are not "
            "the true joint probabilities. Its decisions can still be good: on four bits they are just one of the "
            "65,536 Boolean rules (`comparison.md`, section 2).")
    out.append("")

    out.append("## 3. Is a better rule really better, or did it get lucky?\n")
    out.append(
        "Each rule or model is chosen or trained on one half of the corpus and compared on the distinct texts "
        "of the other half. Only the texts where exactly one of the two is right tell them apart. "
        "H0: the two are equally good, so each of those n texts favours either one with probability 1/2 and "
        "the number won by one of them is X ~ B(n, 0.5). The binomial p-value is exact; McNemar's χ² = "
        "(b − c)² / (b + c), with 1 degree of freedom, is its large-sample version.\n")
    rows = []
    for c in r["comparisons"]:
        rows.append([f"{c['tested_on']} ({fmt(c['test_texts'])})", f"{NAMES[c['a']]} (A) vs {NAMES[c['b']]} (B)",
                     f"{fmt(c['errors_a'])} / {fmt(c['errors_b'])}", fmt(c["disagreements"]), fmt(c["only_a"]),
                     fmt(c["only_b"]), p_text(c["binomial_p"]), f"{c['mcnemar']:.2f}", p_text(c["mcnemar_p"]),
                     comparison_verdict(c)])
    out.append(markdown_table(
        ["Tested on", "Comparison", "Errors A / B", "n (only one right)", "Only A right (b)", "Only B right (c)",
         "Binomial p", "McNemar χ²", "p", "Conclusion"], rows))
    for a, b in COMPARISONS:
        group = [c for c in r["comparisons"] if (c["a"], c["b"]) == (a, b)]
        significant = [c for c in group if c["binomial_p"] < LEVEL]
        ps = " and ".join(p_is(c["binomial_p"]) for c in group)
        line = f"\n{NAMES[b]} against the {lower_first(NAMES[a])}: "
        if len(significant) == len(group):
            line += f"significant on both halves ({ps}). The difference is far too large to be chance."
        elif not significant:
            if all(c["errors_b"] < c["errors_a"] for c in group):
                errs = " and ".join(f"{fmt(c['errors_b'])} against {fmt(c['errors_a'])}" for c in group)
                line += f"it made fewer errors on both halves ({errs}), but "
            line += (f"a difference this size could be chance ({ps}), so these data do not show that one is "
                     "better. That is not proof that they are equally good: a bigger test set might show a "
                     "difference.")
        else:
            line += f"significant on one half only ({ps}), so the evidence is not conclusive."
        out.append(line)
    out.append("")
    return "\n".join(out)


# ── Running ──────────────────────────────────────────────────────────────────

def run(messages, bits, vocab) -> dict:
    texts = unique_messages(messages)
    return {
        "messages": len(messages),
        "texts": len(texts),
        "spam": sum(m.is_spam for m in texts),
        "inputs": inputs_against_label(texts, bits),
        "pairs": pairs_within_class(texts, bits),
        "comparisons": rule_comparisons(messages, bits, vocab),
    }


def as_json(r: dict) -> dict:
    return {**r,
            "inputs": [{"input": row["input"], **row["table"].as_dict()} for row in r["inputs"]],
            "pairs": [{"class": row["class"], "pair": row["pair"], **row["table"].as_dict()} for row in r["pairs"]]}


def main() -> None:
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    vocab = {m.index: words(m.text) for m in messages}
    r = run(messages, bits, vocab)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "significance.md").write_text(build_report(r), encoding="utf-8")
    (RESULTS_DIR / "significance.json").write_text(json.dumps(as_json(r), indent=2) + "\n", encoding="utf-8")

    print(f"{fmt(r['texts'])} distinct texts ({fmt(r['spam'])} spam)\n")
    print("Each input against the label (χ², 1 degree of freedom):")
    for row in r["inputs"]:
        t = row["table"]
        print(f"  {row['input']}  χ² = {t.chi_squared:8.1f}   p {p_text(t.p_value):>7}   φ = {t.phi:+.3f}   {verdict(t)}")
    print("\nPairs of inputs inside spam:")
    for row in r["pairs"]:
        if row["class"] == "spam":
            t = row["table"]
            print(f"  {row['pair'][0]}, {row['pair'][1]}  χ² = {t.chi_squared:6.2f}   p {p_text(t.p_value):>7}   {verdict(t)}")
    print("\nRules compared on unseen texts (binomial test):")
    for c in r["comparisons"]:
        print(f"  tested on {c['tested_on']:<4}  {NAMES[c['a']]} vs {NAMES[c['b']]}: "
              f"{c['only_a']} vs {c['only_b']}, p {p_text(c['binomial_p'])}  -> {comparison_verdict(c)}")
    print("\nWrote results/significance.md, results/significance.json")


if __name__ == "__main__":
    main()
