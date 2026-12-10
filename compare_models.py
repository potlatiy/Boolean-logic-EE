"""How far does Boolean logic go? The rule against a probability-based AI.

    python compare_models.py

Four ways of deciding. Each is chosen or trained on one half of the corpus and
tested on the other half, which it has never seen (the halves of rule_search.py):

  1. Main rule                  K ∧ (L ∨ N ∨ C), written by hand
  2. Best Boolean rule          the best of all 65,536 rules on K, L, N, C
  3. Naive Bayes on K, L, N, C  Bayes' theorem on the same four bits
  4. Naive Bayes on words       Bayes' theorem on every word of the message

Naive Bayes picks the class c (spam or ham) with the larger

    P(c) · P(x1 | c) · P(x2 | c) · ... · P(xn | c)

which is P(c | x1 ... xn) up to a factor that is the same for both classes,
if the inputs are independent given the class (the "naive" assumption). The
probabilities are counted on the training half with Laplace smoothing (add 1
to every count), and logarithms turn the product into a sum.

Model 3 shows something exact: a model that sees only four bits can only
ever be a Boolean function of them, so it is one of the 65,536 rules, and it
cannot make fewer errors than the best rule on the data it was trained on.
Model 4 sees thousands of words, so it is not bound by the 104-error limit.
The comparison shows what that richer perception is worth, and what it costs
in explainability.

Writes results/comparison.md and results/comparison.json.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from math import log

import dataset
from experiment import RESULTS_DIR, Outcome, fmt, markdown_table, pct
from features import encode, words
from rule_search import (INPUTS, Column, best_by_cutoff, column_of, least_mistakes, row_bits, row_counts,
                         row_index, score, simplest_expression, split_halves)
from rules import MAIN_RULE

MIN_COUNT = 5   # a word must be in this many training messages to be listed as a "strongest" word


# ── Naive Bayes ──────────────────────────────────────────────────────────────

@dataclass
class BitsBayes:
    """Naive Bayes on yes/no inputs: P(x_i = 1 | class) for each input."""
    log_prior: dict[bool, float]            # log P(class), keyed by is_spam
    p_one: dict[bool, dict[str, float]]     # P(x_i = 1 | class)
    inputs: tuple[str, ...] = INPUTS

    @classmethod
    def train(cls, messages, bits, inputs=INPUTS) -> "BitsBayes":
        n = {c: sum(m.is_spam == c for m in messages) for c in (True, False)}
        ones = {c: Counter() for c in (True, False)}
        for m in messages:
            ones[m.is_spam].update(s for s in inputs if bits[m.index][s])
        return cls(
            log_prior={c: log(n[c] / len(messages)) for c in (True, False)},
            p_one={c: {s: (ones[c][s] + 1) / (n[c] + 2) for s in inputs} for c in (True, False)},
            inputs=inputs,
        )

    def log_score(self, b, spam: bool) -> float:
        """log P(class) + Σ log P(x_i | class)."""
        p = self.p_one[spam]
        return self.log_prior[spam] + sum(log(p[s] if b[s] else 1 - p[s]) for s in self.inputs)

    def __call__(self, b) -> bool:
        return self.log_score(b, True) > self.log_score(b, False)

    def column(self) -> Column:
        """Its decision for every row of the truth table: the Boolean rule it really is."""
        n = len(self.inputs)
        return tuple(int(self(dict(zip(self.inputs, row_bits(r, n))))) for r in range(2 ** n))


@dataclass
class WordsBayes:
    """Naive Bayes on words: P(w | class) for every word seen in training.

    Each message counts each of its words once (its set of words, as K uses).
    Words never seen in training are ignored.
    """
    log_prior: dict[bool, float]
    log_p: dict[bool, dict[str, float]]     # log P(w | class)
    in_messages: dict[bool, Counter]        # how many training messages of each class contain w

    @classmethod
    def train(cls, messages, vocab) -> "WordsBayes":
        n = {c: sum(m.is_spam == c for m in messages) for c in (True, False)}
        counts = {c: Counter() for c in (True, False)}
        for m in messages:
            counts[m.is_spam].update(vocab[m.index])
        known = set(counts[True]) | set(counts[False])
        log_p = {}
        for c in (True, False):
            total = sum(counts[c].values())
            log_p[c] = {w: log((counts[c][w] + 1) / (total + len(known))) for w in known}
        return cls({c: log(n[c] / len(messages)) for c in (True, False)}, log_p, counts)

    @property
    def vocabulary_size(self) -> int:
        return len(self.log_p[True])

    def weight(self, word: str) -> float:
        """log P(w | spam) - log P(w | ham): how strongly the word points to spam."""
        return self.log_p[True][word] - self.log_p[False][word]

    def margin(self, message_words) -> float:
        """log P(spam | words) - log P(ham | words). Spam if positive."""
        known = [w for w in message_words if w in self.log_p[True]]
        return self.log_prior[True] - self.log_prior[False] + sum(self.weight(w) for w in known)

    def __call__(self, message_words) -> bool:
        return self.margin(message_words) > 0

    def reasons(self, message_words, top: int = 4) -> list[tuple[str, float]]:
        """The words that pushed hardest toward the decision it made."""
        sign = 1 if self(message_words) else -1
        known = [w for w in message_words if w in self.log_p[True]]
        return sorted(((w, self.weight(w)) for w in known), key=lambda x: -sign * x[1])[:top]

    def strongest(self, spam: bool, n: int = 12) -> list[tuple[str, float]]:
        common = [w for w in self.log_p[True] if self.in_messages[True][w] + self.in_messages[False][w] >= MIN_COUNT]
        return sorted(((w, self.weight(w)) for w in common), key=lambda x: -x[1] if spam else x[1])[:n]


# ── Comparing on held-out halves ─────────────────────────────────────────────

def outcome_of(messages, predict) -> Outcome:
    """TP, FP, FN, TN from a predict(message) -> bool function, as set sizes."""
    A = {m.index for m in messages if m.is_spam}
    P = {m.index for m in messages if predict(m)}
    U = {m.index for m in messages}
    return Outcome(rule="", formula="", total=len(U), tp=len(A & P), fp=len(P - A), fn=len(A - P),
                   tn=len(U - (A | P)))


def errors(o) -> int:
    return o.fp + o.fn


def compare(messages, bits, vocab) -> list[dict]:
    halves = split_halves(messages)
    results = []
    for trained_on, tested_on in (("odd", "even"), ("even", "odd")):
        train, test = halves[trained_on], halves[tested_on]
        train_counts = row_counts(train, bits)

        best_column, _ = best_by_cutoff(train_counts, "f1")
        bits_bayes = BitsBayes.train(train, bits)
        words_bayes = WordsBayes.train(train, vocab)

        def by_column(column):
            return lambda m: bool(column[row_index(bits[m.index])])

        predictors = {
            "main": by_column(column_of(MAIN_RULE)),
            "best": by_column(best_column),
            "bits_bayes": lambda m: bits_bayes(bits[m.index]),
            "words_bayes": lambda m: words_bayes(vocab[m.index]),
        }
        outcomes = {name: outcome_of(test, predict) for name, predict in predictors.items()}

        # Best Boolean rule against Naive Bayes on words, message by message
        right = {name: {m.index for m in test if predictors[name](m) == m.is_spam} for name in ("best", "words_bayes")}
        agreement = {
            "both_right": len(right["best"] & right["words_bayes"]),
            "only_boolean_right": len(right["best"] - right["words_bayes"]),
            "only_bayes_right": len(right["words_bayes"] - right["best"]),
            "both_wrong": len(test) - len(right["best"] | right["words_bayes"]),
        }
        unseen = [m for m in test if m.is_spam and row_index(bits[m.index]) == 0]
        row0_ham = [m for m in test if not m.is_spam and row_index(bits[m.index]) == 0]

        bits_column = bits_bayes.column()
        results.append({
            "trained_on": trained_on,
            "tested_on": tested_on,
            "test_messages": len(test),
            "outcomes": outcomes,
            "best_rule": simplest_expression(best_column),
            "bits_bayes_rule": simplest_expression(bits_column),
            "bits_bayes_is_best": bits_column == best_column,
            "bits_bayes_train_errors": errors(score(bits_column, train_counts)),
            "train_limit": least_mistakes(train_counts),
            "agreement": agreement,
            "unseen_spam": len(unseen),
            "unseen_caught": sum(words_bayes(vocab[m.index]) for m in unseen),
            "row0_ham": len(row0_ham),
            "row0_ham_flagged": sum(words_bayes(vocab[m.index]) for m in row0_ham),
            "unseen_examples": [
                {"line": m.index, "text": m.text, "caught": words_bayes(vocab[m.index]),
                 "reasons": words_bayes.reasons(vocab[m.index])} for m in unseen[:4]],
            "vocabulary": words_bayes.vocabulary_size,
            "strongest_spam": words_bayes.strongest(True),
            "strongest_ham": words_bayes.strongest(False),
        })
    return results


# ── Report ───────────────────────────────────────────────────────────────────

NAMES = {
    "main": "Main rule `K ∧ (L ∨ N ∨ C)`",
    "best": "Best Boolean rule on K, L, N, C",
    "bits_bayes": "Naive Bayes on K, L, N, C",
    "words_bayes": "Naive Bayes on words",
}


def cell(text: str, width: int = 110) -> str:
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def markup_messages(messages) -> list:
    """Messages containing &lt; or &gt;, left over from HTML in the corpus (e.g. the &lt;#&gt; placeholder)."""
    return [m for m in messages if "&lt;" in m.text or "&gt;" in m.text]


def build_report(results: list[dict], markup: list) -> str:
    out = ["# Boolean rules against Naive Bayes\n",
           "Generated by `python compare_models.py`. Do not edit by hand - re-run the script instead.\n",
           "Every model is chosen or trained on one half of the corpus and tested on the other half. The halves "
           "are the odd and even lines, with every copy of a repeated text in the same half.\n"]

    out.append("## 1. Results on the half each model has not seen\n")
    rows = []
    for name in NAMES:
        cells = [NAMES[name]]
        for r in results:
            o = r["outcomes"][name]
            cells.append(f"{fmt(errors(o))} errors, P {pct(o.precision)}, R {pct(o.recall)}, F1 {o.f1:.3f}")
        rows.append(cells)
    out.append(markdown_table(
        ["Model"] + [f"Trained on {r['trained_on']}, tested on {r['tested_on']} ({fmt(r['test_messages'])})"
                     for r in results], rows))
    out.append("\nP = precision, R = recall.\n")

    out.append("## 2. Naive Bayes on four bits is a Boolean rule\n")
    out.append(
        "Naive Bayes on K, L, N, C only ever sees one of 16 inputs, so whatever probabilities it learns, its "
        "decisions form a truth table: it is one of the 65,536 Boolean rules. Here is the rule it learned:\n")
    out.append(markdown_table(
        ["Trained on", "Naive Bayes on K, L, N, C decides", "Best Boolean rule", "Same rule?",
         "Its errors on the training half", "Fewest errors possible there"],
        [[r["trained_on"], f"`{r['bits_bayes_rule']}`", f"`{r['best_rule']}`",
          "yes" if r["bits_bayes_is_best"] else "no",
          fmt(r["bits_bayes_train_errors"]), fmt(r["train_limit"])] for r in results]))
    out.append(
        "\nOn the four bits, probability theory adds nothing a truth table cannot express: it is one more way "
        "of choosing the 16 outputs, and no choice makes fewer errors than the limit.\n")

    out.append("## 3. What reading every word buys\n")
    out.append(
        "Naive Bayes on words is not limited to 16 rows. Message by message on the test half, against the "
        "best Boolean rule:\n")
    out.append(markdown_table(
        ["Tested on", "Both right", "Only the Boolean rule right", "Only Naive Bayes right", "Both wrong"],
        [[r["tested_on"], fmt(r["agreement"]["both_right"]), fmt(r["agreement"]["only_boolean_right"]),
          fmt(r["agreement"]["only_bayes_right"]), fmt(r["agreement"]["both_wrong"])] for r in results]))
    caught = sum(r["unseen_caught"] for r in results)
    unseen = sum(r["unseen_spam"] for r in results)
    flagged = sum(r["row0_ham_flagged"] for r in results)
    row0_ham = sum(r["row0_ham"] for r in results)
    out.append(
        f"\nRow 0000 (K = L = N = C = 0) holds {fmt(unseen)} spam and {fmt(row0_ham)} ham messages, so no Boolean "
        f"rule on these inputs can catch that spam without flagging all of that ham. Testing on both halves, "
        f"Naive Bayes on words catches {fmt(caught)} of the {fmt(unseen)} spam and wrongly flags {fmt(flagged)} of "
        f"the {fmt(row0_ham)} ham. Some examples, with the words that weighed most in its decision:\n")
    rows = []
    for r in results:
        for e in r["unseen_examples"]:
            reasons = ", ".join(f"{w} ({v:+.1f})" for w, v in e["reasons"])
            rows.append([e["line"], cell(e["text"]), "spam" if e["caught"] else "not spam", reasons])
    out.append(markdown_table(["Line", "Message", "Naive Bayes says", "Strongest words (log-ratio)"], rows))

    out.append("\n## 4. What it costs: explaining a decision\n")
    r0 = results[0]
    out.append(markdown_table(
        ["Model", "What decides", "To explain one decision"],
        [["Boolean rules", "one expression on 4 bits (a 16-row truth table)",
          "4 yes/no answers and one line of working"],
         ["Naive Bayes on K, L, N, C", "9 probabilities: P(spam), and P(x = 1 \\| class) for 4 inputs × 2 classes; "
          "equivalent to a 16-row truth table",
          "4 yes/no answers, or its truth-table row"],
         ["Naive Bayes on words",
          f"{fmt(r0['vocabulary'])} words × 2 classes = {fmt(2 * r0['vocabulary'])} probabilities "
          f"(trained on the {r0['trained_on']} half)",
          "a sum of one log-ratio per known word in the message"]]))
    out.append(
        f"\nThe words it learned to trust most ({r0['trained_on']} half, words in at least {MIN_COUNT} "
        "training messages; log-ratio = log P(w | spam) − log P(w | ham)):\n")
    spam, ham = r0["strongest_spam"], r0["strongest_ham"]
    out.append(markdown_table(
        ["Points to spam", "Log-ratio", "Points to ham", "Log-ratio"],
        [[f"`{s[0]}`", f"{s[1]:+.2f}", f"`{h[0]}`", f"{h[1]:+.2f}"] for s, h in zip(spam, ham)]))
    if {"gt", "lt"} & {w for w, _ in ham} and markup:
        out.append(
            f"\n`gt` and `lt` are not words people wrote: they come from `&lt;` and `&gt;`, left over from HTML in "
            f"the corpus (`&lt;#&gt;` stands in for a number). {fmt(len(markup))} messages contain them and "
            + (f"{fmt(sum(m.is_spam for m in markup))} of those are spam" if any(m.is_spam for m in markup)
               else "none of them is spam")
            + ", so Naive Bayes learned a quirk of how this "
            "corpus was collected, not something about spam. Its 'reasons' come from whatever correlates with the "
            "label; the Boolean rules' inputs were chosen by a person.")
    out.append("")
    return "\n".join(out)


def as_json(results: list[dict]) -> list[dict]:
    clean = []
    for r in results:
        clean.append({**r, "outcomes": {name: o.as_dict() for name, o in r["outcomes"].items()},
                      "strongest_spam": [[w, round(v, 4)] for w, v in r["strongest_spam"]],
                      "strongest_ham": [[w, round(v, 4)] for w, v in r["strongest_ham"]],
                      "unseen_examples": [{**e, "reasons": [[w, round(v, 4)] for w, v in e["reasons"]]}
                                          for e in r["unseen_examples"]]})
    return clean


def main() -> None:
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    vocab = {m.index: words(m.text) for m in messages}
    results = compare(messages, bits, vocab)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "comparison.md").write_text(build_report(results, markup_messages(messages)), encoding="utf-8")
    (RESULTS_DIR / "comparison.json").write_text(
        json.dumps(as_json(results), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for r in results:
        print(f"Trained on {r['trained_on']}, tested on {r['tested_on']} ({fmt(r['test_messages'])} messages):")
        for name, label in NAMES.items():
            o = r["outcomes"][name]
            print(f"  {label.replace('`', ''):<36} {errors(o):>4} errors   F1 {o.f1:.3f}")
        print(f"  Naive Bayes on K, L, N, C learned the rule {r['bits_bayes_rule']}"
              f" ({'the same as' if r['bits_bayes_is_best'] else 'not'} the best rule)")
        print(f"  Spam no Boolean rule can see: Naive Bayes on words catches {r['unseen_caught']} of {r['unseen_spam']}\n")
    print("Wrote results/comparison.md, results/comparison.json")


if __name__ == "__main__":
    main()
