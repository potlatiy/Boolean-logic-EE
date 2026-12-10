"""Is K ∧ (L ∨ N ∨ C) the best rule the bot could have? An exhaustive search.

    python rule_search.py

Every message falls into exactly one of the 16 rows of the truth table of K, L,
N and C. A Boolean rule on these four inputs is nothing more than a choice of
output (0 or 1) for each row - its "Spam" column - so there are exactly
2^16 = 65,536 rules, and every one of them can be scored from the row counts:

    TP = spam in the rows set to 1      FP = ham in the rows set to 1
    FN = spam in the rows set to 0      TN = ham in the rows set to 0

The search answers four questions for the essay:
  1. Where does the main rule rank among all 65,536 rules?
  2. Which rule is best, and what is its simplest Boolean expression?
  3. What is the least number of mistakes ANY rule on these inputs must make?
     A row holding both spam and ham forces a mistake whichever output it
     gets, so this limit comes from the encoding, not from the logic.
  4. Does the best rule still win on messages it was not chosen on?
     It is chosen on the odd-numbered lines and tested on the even ones,
     and the other way round (every copy of a repeated text in one half).

With the fifth input U there are 2^32 (about 4.3 billion) rules, too many to
list, so the best one is found with a shortcut: sort the 32 rows by their share
of spam and try every cut-off. The best rule by accuracy or F1 always sets to 1
exactly the rows above some cut-off; tests/test_rule_search.py checks this
against the full search on four inputs.

Writes results/rule_search.md, results/rule_search.json and results/rule_space.png.
"""

from __future__ import annotations

import json
from itertools import combinations, product

import dataset
from experiment import RESULTS_DIR, Outcome, fmt, markdown_table, pct
from features import encode
from rules import CAPS_RULE, MAIN_RULE, Rule, truth_table

INPUTS = MAIN_RULE.inputs          # ("K", "L", "N", "C")
INPUTS_WITH_U = CAPS_RULE.inputs   # ("K", "L", "N", "C", "U")

# A rule is written as its Spam column: one 0 or 1 per truth-table row, row 0
# being all inputs 0 and the last row all inputs 1 (the order of rules.truth_table).
Column = tuple[int, ...]
# For each truth-table row: (ham messages, spam messages) that fall in it.
Counts = list[tuple[int, int]]


# ── Scoring every rule ───────────────────────────────────────────────────────

def row_index(bits, inputs=INPUTS) -> int:
    """0-based truth-table row of a message, reading the inputs as a binary number."""
    index = 0
    for symbol in inputs:
        index = index * 2 + int(bits[symbol])
    return index


def row_counts(messages, bits, inputs=INPUTS) -> Counts:
    counts = [[0, 0] for _ in range(2 ** len(inputs))]
    for m in messages:
        counts[row_index(bits[m.index], inputs)][m.is_spam] += 1
    return [(ham, spam) for ham, spam in counts]


def column_of(rule: Rule) -> Column:
    """A named rule's Spam column, e.g. the main rule's 16 outputs."""
    return tuple(int(output) for _, output in truth_table(rule))


def score(column: Column, counts: Counts, name: str = "", formula: str = "") -> Outcome:
    tp = fp = fn = tn = 0
    for output, (ham, spam) in zip(column, counts):
        if output:
            tp, fp = tp + spam, fp + ham
        else:
            fn, tn = fn + spam, tn + ham
    return Outcome(rule=name, formula=formula, total=tp + fp + fn + tn, tp=tp, fp=fp, fn=fn, tn=tn)


def all_rules(counts: Counts) -> list[tuple[Column, Outcome]]:
    """Every possible rule on these inputs (2^rows of them) with its score."""
    return [(column, score(column, counts)) for column in product((0, 1), repeat=len(counts))]


def ranking_key(metric: str):
    """Sort key for 'best': the metric first, accuracy to break ties."""
    return lambda outcome: (getattr(outcome, metric), outcome.accuracy)


def best_rule(rules: list[tuple[Column, Outcome]], metric: str) -> tuple[Column, Outcome]:
    key = ranking_key(metric)
    return max(rules, key=lambda rule: key(rule[1]))


def rank(outcome: Outcome, rules: list[tuple[Column, Outcome]], metric: str) -> int:
    """1 + the number of rules that score strictly higher on the metric."""
    return 1 + sum(getattr(other, metric) > getattr(outcome, metric) for _, other in rules)


def spam_share(row: tuple[int, int]) -> float:
    ham, spam = row
    return spam / (ham + spam) if ham + spam else -1.0   # empty rows go last


def best_by_cutoff(counts: Counts, metric: str) -> tuple[Column, Outcome]:
    """The best rule among those that say spam for every row above a cut-off share of spam.

    For accuracy and F1 the best of all 2^rows rules has this form, so trying
    the rows + 1 cut-offs finds it without listing every rule.
    """
    order = sorted(range(len(counts)), key=lambda row: spam_share(counts[row]), reverse=True)
    candidates = []
    for cut in range(len(order) + 1):
        chosen = set(order[:cut])
        column = tuple(int(row in chosen) for row in range(len(counts)))
        candidates.append((column, score(column, counts)))
    return best_rule(candidates, metric)


def least_mistakes(counts: Counts) -> int:
    """The fewest errors any rule on these inputs can make.

    Whatever a row outputs, its minority (the ham in a spam row, or the spam
    in a ham row) is misclassified, so no rule can do better than this.
    """
    return sum(min(ham, spam) for ham, spam in counts)


def frontier(rules: list[tuple[Column, Outcome]]) -> list[tuple[Column, Outcome]]:
    """The rules no other rule beats on both precision and recall at once."""
    best, front = -1.0, []
    for column, outcome in sorted(rules, key=lambda r: (-r[1].recall, -r[1].precision)):
        if outcome.tp and outcome.precision > best:
            best = outcome.precision
            front.append((column, outcome))
    return front[::-1]   # lowest recall first


# ── Writing a rule as a Boolean expression ───────────────────────────────────

def row_bits(row: int, n: int) -> tuple[int, ...]:
    return tuple((row >> (n - 1 - i)) & 1 for i in range(n))


def prime_implicants(rows: list[int], n: int) -> set[tuple]:
    """Quine-McCluskey: merge terms that differ in one input until nothing merges.

    A term is a tuple with 1 (the input), 0 (its negation) or None (not used)
    for each input, e.g. (1, None, None, 1) is K ∧ C.
    """
    terms, primes = {row_bits(r, n) for r in rows}, set()
    while terms:
        merged, used = set(), set()
        for a, b in combinations(terms, 2):
            diff = [i for i in range(n) if a[i] != b[i]]
            if len(diff) == 1 and None not in (a[diff[0]], b[diff[0]]):
                i = diff[0]
                merged.add(a[:i] + (None,) + a[i + 1:])
                used |= {a, b}
        primes |= terms - used
        terms = merged
    return primes


def covers(term: tuple, row: tuple[int, ...]) -> bool:
    return all(t is None or t == bit for t, bit in zip(term, row))


def term_order(term: tuple) -> tuple:
    """Sort key for terms (None cannot be compared with 0 and 1)."""
    return tuple(2 if t is None else t for t in term)


def literal_count(terms) -> int:
    return sum(t is not None for term in terms for t in term)


def minimal_cover(primes: set[tuple], rows: list[int], n: int) -> list[tuple]:
    """The fewest prime implicants (then the fewest inputs) that cover every spam row."""
    targets = [row_bits(r, n) for r in rows]
    # Essential primes: the only prime covering some row, so they must be used
    chosen = set()
    for target in targets:
        covering = [p for p in primes if covers(p, target)]
        if len(covering) == 1:
            chosen.add(covering[0])
    left = [t for t in targets if not any(covers(p, t) for p in chosen)]
    options = sorted((p for p in primes - chosen if any(covers(p, t) for t in left)), key=term_order)
    if len(options) > 20:   # too many to try every combination: pick greedily
        extra = []
        while left:
            best = max(options, key=lambda p: sum(covers(p, t) for t in left))
            extra.append(best)
            left = [t for t in left if not covers(best, t)]
        return sorted(chosen, key=term_order) + extra
    for size in range(len(options) + 1):
        fits = [set(combo) for combo in combinations(options, size)
                if all(any(covers(p, t) for p in combo) for t in left)]
        if fits:
            return sorted(chosen | min(fits, key=literal_count), key=term_order)
    raise AssertionError("the primes always cover the rows")


def simplest_expression(column: Column, inputs=INPUTS) -> str:
    """The shortest OR of ANDs with this Spam column, with a shared input factored out.

    For the main rule's column this gives back K ∧ (L ∨ N ∨ C).
    """
    n = len(inputs)
    rows = [r for r, output in enumerate(column) if output]
    if not rows:
        return "0"
    if len(rows) == 2 ** n:
        return "1"
    terms = minimal_cover(prime_implicants(rows, n), rows, n)

    def literals(term):
        return [(i, value) for i, value in enumerate(term) if value is not None]

    def show(lits):
        return " ∧ ".join(inputs[i] if value else "¬" + inputs[i] for i, value in lits)

    terms.sort(key=lambda t: (len(literals(t)), literals(t)))
    common = set(literals(terms[0]))
    for term in terms[1:]:
        common &= set(literals(term))
    if len(terms) > 1 and common:
        common = sorted(common)
        rest = [[lit for lit in literals(t) if lit not in common] for t in terms]
        inner = " ∨ ".join(f"({show(r)})" if len(r) > 1 else show(r) for r in rest)
        return f"{show(common)} ∧ ({inner})"
    if len(terms) == 1:
        return show(literals(terms[0]))
    return " ∨ ".join(f"({show(literals(t))})" if len(literals(t)) > 1 else show(literals(t)) for t in terms)


# ── Testing on unseen messages ───────────────────────────────────────────────

def split_halves(messages) -> dict[str, list]:
    """Two halves of the corpus, "odd" and "even", by the line of each text's first copy.

    Some texts appear several times in the corpus. Every copy of a text goes to
    the same half, so nothing in the test half was seen while choosing.
    """
    first_line = {}
    for m in messages:
        first_line.setdefault(m.text, m.index)
    return {
        "odd": [m for m in messages if first_line[m.text] % 2],
        "even": [m for m in messages if not first_line[m.text] % 2],
    }


def split_half(messages, bits, metric: str = "f1") -> list[dict]:
    """Choose the best rule on half the corpus, then score it on the other half."""
    halves = split_halves(messages)
    main = column_of(MAIN_RULE)
    results = []
    for chosen_on, tested_on in (("odd", "even"), ("even", "odd")):
        column, _ = best_by_cutoff(row_counts(halves[chosen_on], bits), metric)
        test = row_counts(halves[tested_on], bits)
        results.append({
            "chosen_on": chosen_on,
            "tested_on": tested_on,
            "rule": simplest_expression(column),
            "best": score(column, test).as_dict(),
            "main": score(main, test).as_dict(),
        })
    return results


# ── Report, figure and JSON ──────────────────────────────────────────────────

def errors(outcome: Outcome) -> int:
    return outcome.fp + outcome.fn


def outcome_row(name: str, expression: str, o: Outcome) -> list:
    return [name, f"`{expression}`", fmt(o.tp), fmt(o.fp), fmt(o.fn), fmt(o.tn), fmt(errors(o)),
            pct(o.accuracy), pct(o.precision), pct(o.recall), f"{o.f1:.3f}"]


OUTCOME_HEADER = ["Rule", "Expression", "TP", "FP", "FN", "TN", "Errors",
                  "Accuracy", "Precision", "Recall", "F1"]


def build_report(r: dict) -> str:
    counts, main, best_f1, best_acc = r["counts"], r["main"], r["best_f1"], r["best_accuracy"]
    main_column, f1_column, acc_column = r["main_column"], r["best_f1_column"], r["best_accuracy_column"]
    total = main.total
    out = ["# Is the main rule the best Boolean rule? (exhaustive search)\n",
           "Generated by `python rule_search.py`. Do not edit by hand - re-run the script instead.\n"]

    out.append("## 1. The search space\n")
    out.append(
        f"Every message falls into one of the 2⁴ = 16 rows of the truth table of K, L, N, C. A rule is a "
        f"choice of output for each row, so there are 2¹⁶ = **{fmt(r['rules_tested'])} possible rules**, "
        f"and all of them were scored on all {fmt(total)} messages.\n")
    rows = []
    for row, ((ham, spam), m, b) in enumerate(zip(counts, main_column, acc_column)):
        bits = row_bits(row, len(INPUTS))
        rows.append([row + 1, *bits, fmt(ham), fmt(spam), pct(spam_share((ham, spam))), m, b])
    out.append(markdown_table(["Row", *INPUTS, "Ham", "Spam", "Share spam", "Main rule", "Best rule"], rows))
    out.append("\n\"Best rule\" is the rule with the fewest errors (section 3).\n")

    out.append("## 2. Where the main rule ranks\n")
    out.append(
        f"`{MAIN_RULE.formula}` is number **{fmt(r['main_rank_f1'])}** of {fmt(r['rules_tested'])} by F1 and "
        f"number **{fmt(r['main_rank_accuracy'])}** by accuracy. Only {fmt(r['main_rank_f1'] - 1)} rules "
        f"({pct((r['main_rank_f1'] - 1) / r['rules_tested'])} of all rules) have a higher F1.\n")
    if r["main_on_frontier"]:
        out.append("It is on the precision-recall frontier: no rule beats it on precision and recall at once.\n")
    else:
        out.append("It is not on the precision-recall frontier: another rule beats it on precision and recall at once.\n")

    out.append("## 3. The best rules\n")
    table = [outcome_row("Main rule", MAIN_RULE.formula.removeprefix("Spam = "), main),
             outcome_row("Best by F1", r["best_f1_expression"], best_f1)]
    if acc_column != f1_column:
        table.append(outcome_row("Best by accuracy", r["best_accuracy_expression"], best_acc))
    out.append(markdown_table(OUTCOME_HEADER, table))
    out.append(
        f"\nThe best rule makes {fmt(errors(best_f1))} errors against the main rule's {fmt(errors(main))}. "
        "It differs from the main rule on these rows:\n")
    rows = []
    for row, (m, b) in enumerate(zip(main_column, f1_column)):
        if m != b:
            ham, spam = counts[row]
            rows.append([row + 1, "".join(map(str, row_bits(row, len(INPUTS)))), m, b, fmt(ham), fmt(spam)])
    out.append(markdown_table(["Row", "KLNC", "Main rule", "Best rule", "Ham", "Spam"], rows))
    out.append("\nThe expressions are the shortest OR of ANDs with the same truth table "
               "(Quine-McCluskey), with an input shared by every term factored out.\n")

    out.append("## 4. The limit of any rule on these four inputs\n")
    mixed = [(row, ham, spam) for row, (ham, spam) in enumerate(counts) if ham and spam]
    out.append(
        f"{len(mixed)} of the 16 rows hold both spam and ham. Whatever such a row outputs, its minority is "
        f"misclassified, so **every rule on K, L, N, C makes at least {fmt(r['least_mistakes'])} errors** "
        f"(accuracy at most {pct(1 - r['least_mistakes'] / total)}). The rows that force these errors:\n")
    out.append(markdown_table(
        ["Row", "KLNC", "Ham", "Spam", "Forced errors"],
        [[row + 1, "".join(map(str, row_bits(row, len(INPUTS)))), fmt(ham), fmt(spam), fmt(min(ham, spam))]
         for row, ham, spam in mixed]))
    out.append(
        f"\nSo of the main rule's {fmt(errors(main))} errors, {fmt(r['least_mistakes'])} are forced by the "
        f"encoding and {fmt(errors(main) - r['least_mistakes'])} come from the choice of rule. To get below "
        f"{fmt(r['least_mistakes'])} the bot needs more or better inputs (perception), not a different "
        "rule (reasoning).\n")

    w = r["with_U"]
    out.append("## 5. Adding the fifth input U (capitals)\n")
    out.append(
        f"With K, L, N, C, U there are 2⁵ = 32 rows and 2³² = {fmt(2 ** 32)} rules. The best one was found by "
        "sorting the rows by their share of spam and trying every cut-off, which is guaranteed to find the "
        "best rule by F1 or accuracy (checked against the full search on four inputs in "
        "`tests/test_rule_search.py`).\n")
    out.append(markdown_table(OUTCOME_HEADER, [
        outcome_row("+ Capitals rule", CAPS_RULE.formula.removeprefix("Spam = "), w["caps"]),
        outcome_row("Best by F1", w["best_f1_expression"], w["best_f1"])]))
    out.append(f"\nEvery rule on these five inputs makes at least {fmt(w['least_mistakes'])} errors.\n")

    out.append("## 6. Does the best rule hold up on messages it was not chosen on?\n")
    out.append(
        "The best rule above was picked by looking at all the messages, so it could simply fit this corpus. "
        "Here it is chosen (by F1) on one half of the corpus and tested on the other half. The halves are the "
        "odd and even lines, except that every copy of a repeated text goes to the half of its first copy, "
        "so no text is in both:\n")
    rows = []
    for s in r["split_half"]:
        b, m = s["best"], s["main"]
        rows.append([f"{s['chosen_on']} lines → {s['tested_on']} lines", f"`{s['rule']}`",
                     f"{fmt(b['fp'] + b['fn'])} ({b['f1']:.3f})", f"{fmt(m['fp'] + m['fn'])} ({m['f1']:.3f})"])
    out.append(markdown_table(["Chosen on → tested on", "Rule chosen", "Its errors (F1) on the test half",
                               "Main rule's errors (F1) on the test half"], rows))

    out.append("\n## 7. Precision and recall of all rules\n")
    out.append("![All 65,536 rules](rule_space.png)\n")
    out.append(f"{len(r['frontier'])} rules lie on the frontier, where precision cannot rise without recall falling:\n")
    out.append(markdown_table(
        ["Expression", "Precision", "Recall", "F1"],
        [[f"`{expression}`", pct(o.precision), pct(o.recall), f"{o.f1:.3f}"] for expression, o in r["frontier"]]))
    out.append("")
    return "\n".join(out)


def draw_rule_space(path, rules, front, main, best, caps) -> bool:
    """Figure: precision against recall for every one of the 65,536 rules."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed - skipping the figure.")
        return False

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter([o.recall for _, o in rules], [o.precision for _, o in rules],
               s=3, color="#c5d3e0", alpha=0.5, linewidths=0, label=f"all {fmt(len(rules))} rules", rasterized=True)
    ax.plot([o.recall for _, o in front], [o.precision for _, o in front],
            color="#2f6fb0", linewidth=1.5, marker="o", markersize=3, label="frontier")
    ax.scatter([main.recall], [main.precision], s=110, marker="*", color="#e4572e", zorder=5,
               label=f"main rule K ∧ (L ∨ N ∨ C), F1 {main.f1:.3f}")
    ax.scatter([best.recall], [best.precision], s=70, marker="D", color="#17a34a", zorder=5,
               label=f"best rule by F1, F1 {best.f1:.3f}")
    ax.scatter([caps.recall], [caps.precision], s=60, marker="^", color="#8a5cf6", zorder=5,
               label=f"+ Capitals rule (uses U too), F1 {caps.f1:.3f}")
    ax.set_xlabel("Recall (share of spam caught)")
    ax.set_ylabel("Precision (share of flagged messages that are spam)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    legend = ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    dots = legend.legend_handles[0]   # make the tiny grey dot visible in the legend
    dots.set_sizes([25])
    dots.set_alpha(1)
    ax.set_title("Figure 3. Precision and recall of every Boolean rule on K, L, N, C", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def run(messages, bits) -> dict:
    """Do the whole search and return everything the report needs."""
    counts = row_counts(messages, bits)
    rules = all_rules(counts)
    main_column = column_of(MAIN_RULE)
    main = score(main_column, counts, MAIN_RULE.name, MAIN_RULE.formula)
    f1_column, best_f1 = best_rule(rules, "f1")
    acc_column, best_acc = best_rule(rules, "accuracy")
    front = frontier(rules)

    counts_u = row_counts(messages, bits, INPUTS_WITH_U)
    u_column, u_best = best_by_cutoff(counts_u, "f1")
    caps = score(column_of(CAPS_RULE), counts_u, CAPS_RULE.name, CAPS_RULE.formula)

    return {
        "rules": rules,
        "rules_tested": len(rules),
        "counts": counts,
        "main": main,
        "main_column": main_column,
        "main_rank_f1": rank(main, rules, "f1"),
        "main_rank_accuracy": rank(main, rules, "accuracy"),
        "main_on_frontier": main_column in {column for column, _ in front},
        "best_f1": best_f1,
        "best_f1_column": f1_column,
        "best_f1_expression": simplest_expression(f1_column),
        "best_accuracy": best_acc,
        "best_accuracy_column": acc_column,
        "best_accuracy_expression": simplest_expression(acc_column),
        "least_mistakes": least_mistakes(counts),
        "frontier": [(simplest_expression(column), o) for column, o in front],
        "frontier_rules": front,
        "with_U": {
            "caps": caps,
            "best_f1": u_best,
            "best_f1_expression": simplest_expression(u_column, INPUTS_WITH_U),
            "least_mistakes": least_mistakes(counts_u),
        },
        "split_half": split_half(messages, bits),
    }


def as_json(r: dict) -> dict:
    def rule(expression, column, o):
        return {"expression": expression, "column": "".join(map(str, column)), **o.as_dict()}

    return {
        "inputs": list(INPUTS),
        "rules_tested": r["rules_tested"],
        "rows": [{"row": i + 1, **dict(zip(INPUTS, row_bits(i, len(INPUTS)))), "ham": ham, "spam": spam}
                 for i, (ham, spam) in enumerate(r["counts"])],
        "main": {**rule(MAIN_RULE.formula.removeprefix("Spam = "), r["main_column"], r["main"]),
                 "rank_f1": r["main_rank_f1"], "rank_accuracy": r["main_rank_accuracy"],
                 "on_frontier": r["main_on_frontier"]},
        "best_f1": rule(r["best_f1_expression"], r["best_f1_column"], r["best_f1"]),
        "best_accuracy": rule(r["best_accuracy_expression"], r["best_accuracy_column"], r["best_accuracy"]),
        "least_mistakes": r["least_mistakes"],
        "frontier": [{"expression": e, **o.as_dict()} for e, o in r["frontier"]],
        "with_U": {
            "rules": 2 ** 32,
            "caps": r["with_U"]["caps"].as_dict(),
            "best_f1": {"expression": r["with_U"]["best_f1_expression"], **r["with_U"]["best_f1"].as_dict()},
            "least_mistakes": r["with_U"]["least_mistakes"],
        },
        "split_half": r["split_half"],
    }


def main() -> None:
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    r = run(messages, bits)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "rule_search.md").write_text(build_report(r), encoding="utf-8")
    (RESULTS_DIR / "rule_search.json").write_text(
        json.dumps(as_json(r), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    figure = draw_rule_space(RESULTS_DIR / "rule_space.png", r["rules"], r["frontier_rules"],
                             r["main"], r["best_f1"], r["with_U"]["caps"])

    main, best = r["main"], r["best_f1"]
    print(f"Scored all {fmt(r['rules_tested'])} Boolean rules on K, L, N, C against {fmt(main.total)} messages.\n")
    print(f"Main rule  {MAIN_RULE.formula.removeprefix('Spam = ')}")
    print(f"  rank {fmt(r['main_rank_f1'])} by F1, {fmt(r['main_rank_accuracy'])} by accuracy; "
          f"{fmt(errors(main))} errors, F1 {main.f1:.3f}")
    print(f"Best rule  {r['best_f1_expression']}")
    print(f"  {fmt(errors(best))} errors, accuracy {pct(best.accuracy)}, precision {pct(best.precision)}, "
          f"recall {pct(best.recall)}, F1 {best.f1:.3f}")
    print(f"Any rule on K, L, N, C makes at least {fmt(r['least_mistakes'])} errors "
          f"(with U: {fmt(r['with_U']['least_mistakes'])}).")
    for s in r["split_half"]:
        print(f"Chosen on {s['chosen_on']} lines, tested on {s['tested_on']}: best rule F1 {s['best']['f1']:.3f}, "
              f"main rule F1 {s['main']['f1']:.3f}")
    print("\nWrote results/rule_search.md, results/rule_search.json"
          + (", results/rule_space.png" if figure else ""))


if __name__ == "__main__":
    main()
