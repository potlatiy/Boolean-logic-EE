"""Where do the forced errors come from? An audit of the bot's perception.

    python perception_audit.py

rule_search.py showed that no rule on K, L, N, C can make fewer than 104
errors: some truth-table rows hold both spam and ham, so these four inputs
cannot tell those messages apart. The limit lies in what the bot perceives,
not in how it reasons. This script looks at the input most responsible, K,
which is a union of one set per keyword:

    K = S_free ∪ S_win ∪ ... ∪ S_xxx      S_w = the messages containing the word w

It answers four questions:
  1. How good is each keyword on its own?  |S_w ∩ A| / |S_w|, the share of
     the messages containing it that are spam.
  2. Does each keyword help or hurt?  Take it out of the list and count the
     main rule's errors, and the fewest errors any rule could then make.
  3. Which spam does no input see at all?  (Row 0000 of the truth table.)
  4. Can better perception lower the limit?  Choose new keywords on one half
     of the corpus only, then test them on the other half.

The keyword list in features.py stays frozen; this script only measures what
changing it would do.

Writes results/perception.md and results/perception.json.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import dataset
from experiment import RESULTS_DIR, fmt, markdown_table, pct
from features import SPAM_KEYWORDS, encode, words
from rule_search import (best_by_cutoff, column_of, errors, least_mistakes, row_counts, score,
                         simplest_expression, split_halves)
from rules import MAIN_RULE

# A word becomes a candidate keyword if, in the half it is chosen on, it has at
# least MIN_LENGTH letters, appears in at least MIN_SPAM spam messages, and at
# least MIN_SHARE of the messages containing it are spam. The MAX_NEW most
# frequent candidates are added.
MIN_LENGTH = 3
MIN_SPAM = 10
MIN_SHARE = 0.9
MAX_NEW = 15


def vocabulary(messages) -> dict[int, set[str]]:
    """Each message's set of words, computed once (features.words, the same as K uses)."""
    return {m.index: words(m.text) for m in messages}


def with_keywords(messages, bits, vocab, keywords) -> dict[int, dict[str, bool]]:
    """Every message's bits if K used this keyword list instead. L, N, C, U do not change."""
    return {m.index: {**bits[m.index], "K": bool(vocab[m.index] & keywords)} for m in messages}


def measure(messages, bits, vocab, keywords) -> dict:
    """The main rule's outcome and the limit (fewest errors of any rule) with this keyword list."""
    counts = row_counts(messages, with_keywords(messages, bits, vocab, keywords))
    return {"main": score(column_of(MAIN_RULE), counts), "limit": least_mistakes(counts), "counts": counts}


# ── 1. Each keyword on its own ───────────────────────────────────────────────

def keyword_table(messages, vocab, keywords=SPAM_KEYWORDS) -> list[dict]:
    """For each keyword: how many spam and ham messages contain it, and how many
    contain it as their only keyword (so it alone sets K = 1 for them)."""
    rows = []
    for word in sorted(keywords):
        found = [m for m in messages if word in vocab[m.index]]
        alone = [m for m in found if len(vocab[m.index] & keywords) == 1]
        spam = sum(m.is_spam for m in found)
        rows.append({
            "word": word,
            "spam": spam,
            "ham": len(found) - spam,
            "share_spam": spam / len(found) if found else None,
            "alone_spam": sum(m.is_spam for m in alone),
            "alone_ham": sum(not m.is_spam for m in alone),
        })
    return rows


# ── 2. Taking each keyword out ───────────────────────────────────────────────

def leave_one_out(messages, bits, vocab) -> list[dict]:
    base = measure(messages, bits, vocab, SPAM_KEYWORDS)
    rows = []
    for word in sorted(SPAM_KEYWORDS):
        without = measure(messages, bits, vocab, SPAM_KEYWORDS - {word})
        rows.append({
            "word": word,
            "main_errors": errors(without["main"]),
            "main_change": errors(without["main"]) - errors(base["main"]),
            "limit": without["limit"],
            "limit_change": without["limit"] - base["limit"],
        })
    return sorted(rows, key=lambda r: (r["main_change"], r["limit_change"], r["word"]))


# ── 3. Spam that no input sees ───────────────────────────────────────────────

def unseen_spam(messages, bits) -> list:
    """Spam messages for which K, L, N and C are all 0 (truth-table row 0000)."""
    return [m for m in messages if m.is_spam and not any(bits[m.index][s] for s in MAIN_RULE.inputs)]


_BROKEN_NUMBER = re.compile(r"\d[\d \-]*\d")


def broken_numbers(text: str) -> list[str]:
    """Numbers of 5+ digits split by spaces or dashes, e.g. 0800 542 0825, which N does not see
    because it only reads unbroken runs of digits."""
    found = []
    for match in _BROKEN_NUMBER.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 5 and not re.search(r"\d{5,}", match.group(0)):
            found.append(match.group(0))
    return found


# ── 4. Choosing new keywords on one half, testing on the other ───────────────

def candidate_words(messages, vocab, exclude=SPAM_KEYWORDS) -> list[tuple[str, int, int]]:
    """Words that are mostly in spam in these messages, as (word, spam, ham), most frequent first."""
    in_spam, in_ham = Counter(), Counter()
    for m in messages:
        found = [w for w in vocab[m.index] if len(w) >= MIN_LENGTH and w not in exclude]
        (in_spam if m.is_spam else in_ham).update(found)
    chosen = [(w, s, in_ham[w]) for w, s in in_spam.items()
              if s >= MIN_SPAM and s / (s + in_ham[w]) >= MIN_SHARE]
    chosen.sort(key=lambda c: (-c[1], c[2], c[0]))
    return chosen[:MAX_NEW]


def better_perception(messages, bits, vocab) -> list[dict]:
    """Add keywords chosen on one half, then compare the other half before and after."""
    halves = split_halves(messages)
    results = []
    for chosen_on, tested_on in (("odd", "even"), ("even", "odd")):
        train, test = halves[chosen_on], halves[tested_on]
        new = candidate_words(train, vocab)
        keywords = SPAM_KEYWORDS | {w for w, _, _ in new}
        before, after = measure(test, bits, vocab, SPAM_KEYWORDS), measure(test, bits, vocab, keywords)

        # The best rule, also chosen on the training half only, with each keyword list
        best = {}
        for name, kw, result in (("before", SPAM_KEYWORDS, before), ("after", keywords, after)):
            column, _ = best_by_cutoff(row_counts(train, with_keywords(train, bits, vocab, kw)), "f1")
            best[name] = {"rule": simplest_expression(column), **score(column, result["counts"]).as_dict()}

        results.append({
            "chosen_on": chosen_on,
            "tested_on": tested_on,
            "test_messages": len(test),
            "new_keywords": [{"word": w, "spam": s, "ham": h} for w, s, h in new],
            "main_before": before["main"].as_dict(),
            "main_after": after["main"].as_dict(),
            "limit_before": before["limit"],
            "limit_after": after["limit"],
            "best_before": best["before"],
            "best_after": best["after"],
        })
    return results


# ── Report ───────────────────────────────────────────────────────────────────

def cell(text: str) -> str:
    """Message text made safe for a markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def signed(n: int) -> str:
    return f"+{n}" if n > 0 else str(n)


def build_report(r: dict) -> str:
    base = r["base"]
    out = ["# Perception audit: the keyword list behind K\n",
           "Generated by `python perception_audit.py`. Do not edit by hand - re-run the script instead.\n",
           f"With the keyword list as it is, the main rule makes **{fmt(errors(base['main']))} errors** "
           f"and no rule on K, L, N, C can make fewer than **{fmt(base['limit'])}** (see `rule_search.md`).\n"]

    out.append("## 1. Each keyword on its own\n")
    out.append(
        "K is the union of one set per keyword, S_w = the messages containing w. \"Share spam\" is "
        "|S_w ∩ A| / |S_w|. \"Only keyword\" counts the messages where w is the sole keyword, so w alone "
        "sets K = 1 for them.\n")
    used = [row for row in r["keywords"] if row["spam"] + row["ham"]]
    used.sort(key=lambda row: (-row["ham"], -row["spam"], row["word"]))
    out.append(markdown_table(
        ["Keyword", "Spam", "Ham", "Share spam", "Only keyword: spam", "Only keyword: ham"],
        [[f"`{row['word']}`", fmt(row["spam"]), fmt(row["ham"]), pct(row["share_spam"]),
          fmt(row["alone_spam"]), fmt(row["alone_ham"])] for row in used]))
    unused = [row["word"] for row in r["keywords"] if not row["spam"] + row["ham"]]
    if unused:
        out.append(f"\nNever found in any message: {', '.join(f'`{w}`' for w in unused)}.")
    out.append("")

    out.append("## 2. Taking each keyword out of the list\n")
    out.append(
        "Each keyword is removed on its own and everything is measured again. A negative change means "
        "the bot does better without that keyword.\n")
    out.append(markdown_table(
        ["Keyword removed", "Main rule errors", "Change", "Fewest errors of any rule", "Change"],
        [[f"`{row['word']}`", fmt(row["main_errors"]), signed(row["main_change"]),
          fmt(row["limit"]), signed(row["limit_change"])] for row in r["leave_one_out"]]))
    hurt = [row["word"] for row in r["leave_one_out"] if row["main_change"] < 0]
    out.append("\n" + (
        f"Removing any one of {', '.join(f'`{w}`' for w in hurt)} lowers the main rule's errors. "
        if hurt else "No single keyword makes the main rule worse. ") +
        "Note that these keywords were judged on the same messages they are measured on.\n")

    unseen = r["unseen"]
    out.append("## 3. Spam that no input sees\n")
    out.append(
        f"{fmt(len(unseen))} spam messages have K = L = N = C = 0, so they share row 0000 with "
        f"{fmt(r['row0_ham'])} ham messages. No rule on these inputs can catch them without flagging all "
        "of that ham too:\n")
    out.append(markdown_table(["Line", "Message"], [[m.index, cell(m.text)] for m in unseen]))
    broken = [(m, broken_numbers(m.text)) for m in unseen if broken_numbers(m.text)]
    if broken:
        examples = ", ".join(f"`{numbers[0]}` (line {m.index})" for m, numbers in broken[:3])
        out.append(
            f"\n{fmt(len(broken))} of them contain a phone number broken up by spaces or dashes, such as "
            f"{examples}. N only reads unbroken runs of five or more digits, so it does not see these: a gap "
            "in perception that no rule can make up for.")

    out.append("\n## 4. Can better perception lower the limit?\n")
    out.append(
        f"New keywords are chosen on one half of the corpus only: words of at least {MIN_LENGTH} letters "
        f"found in at least {MIN_SPAM} spam messages, at least {pct(MIN_SHARE)} of whose messages are spam "
        f"(the {MAX_NEW} most frequent). They are then tested on the other half, which they have never seen. "
        "The halves are the same as in `rule_search.md`: odd and even lines, with every copy of a repeated "
        "text in one half.\n")
    for s in r["better_perception"]:
        new = ", ".join(f"`{k['word']}` ({k['spam']}/{k['ham']})" for k in s["new_keywords"])
        out.append(f"**Chosen on the {s['chosen_on']} half** (spam/ham counts there): {new}.\n")
    rows = []
    for s in r["better_perception"]:
        mb, ma, bb, ba = s["main_before"], s["main_after"], s["best_before"], s["best_after"]
        rows.append([
            f"{s['chosen_on']} → {s['tested_on']} ({fmt(s['test_messages'])} messages)",
            f"{fmt(mb['fp'] + mb['fn'])} → {fmt(ma['fp'] + ma['fn'])} (F1 {mb['f1']:.3f} → {ma['f1']:.3f})",
            f"{fmt(s['limit_before'])} → {fmt(s['limit_after'])}",
            f"{fmt(bb['fp'] + bb['fn'])} → {fmt(ba['fp'] + ba['fn'])} (F1 {bb['f1']:.3f} → {ba['f1']:.3f})",
        ])
    out.append(markdown_table(
        ["Chosen on → tested on", "Main rule errors", "Fewest errors of any rule", "Best rule errors"], rows))
    out.append(
        "\nAll numbers in this table are on the test half. \"Fewest errors of any rule\" is the limit on the "
        "test half itself. \"Best rule\" is chosen by F1 on the training half, with the old and with the new "
        "keyword list.\n")
    bp = r["better_perception"]
    main_cut = [1 - (s["main_after"]["fp"] + s["main_after"]["fn"]) / (s["main_before"]["fp"] + s["main_before"]["fn"])
                for s in bp]
    limit_cut = [s["limit_before"] - s["limit_after"] for s in bp]
    out.append(
        f"The new keywords cut the main rule's errors by {pct(main_cut[0])} and {pct(main_cut[1])}, because the "
        f"main rule cannot call anything spam without K. But they lower the limit of any rule by only "
        f"{fmt(limit_cut[0])} and {fmt(limit_cut[1])} errors. The limit is the sum of the minorities of the rows "
        "that hold both spam and ham, and more keywords hardly split those rows. Lowering it needs inputs that do, "
        "above all for row 0000 (section 3).\n")
    return "\n".join(out)


def run(messages, bits) -> dict:
    vocab = vocabulary(messages)
    base = measure(messages, bits, vocab, SPAM_KEYWORDS)
    return {
        "base": base,
        "keywords": keyword_table(messages, vocab),
        "leave_one_out": leave_one_out(messages, bits, vocab),
        "unseen": unseen_spam(messages, bits),
        "row0_ham": base["counts"][0][0],
        "better_perception": better_perception(messages, bits, vocab),
    }


def as_json(r: dict) -> dict:
    return {
        "main": r["base"]["main"].as_dict(),
        "limit": r["base"]["limit"],
        "keywords": r["keywords"],
        "leave_one_out": r["leave_one_out"],
        "unseen_spam": [{"line": m.index, "text": m.text} for m in r["unseen"]],
        "better_perception": r["better_perception"],
    }


def main() -> None:
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    r = run(messages, bits)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "perception.md").write_text(build_report(r), encoding="utf-8")
    (RESULTS_DIR / "perception.json").write_text(
        json.dumps(as_json(r), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    worst = sorted((row for row in r["keywords"] if row["ham"]), key=lambda row: -row["ham"])[:3]
    print(f"Keyword list: {len(SPAM_KEYWORDS)} words. Main rule {fmt(errors(r['base']['main']))} errors, "
          f"limit {fmt(r['base']['limit'])}.")
    print("Keywords found most often in ham: "
          + ", ".join(f"{row['word']} ({row['ham']} ham, {row['spam']} spam)" for row in worst))
    print(f"Spam no input sees (row 0000): {len(r['unseen'])}")
    for s in r["better_perception"]:
        print(f"New keywords chosen on {s['chosen_on']}, tested on {s['tested_on']}: "
              f"limit {s['limit_before']} → {s['limit_after']}, "
              f"main rule F1 {s['main_before']['f1']:.3f} → {s['main_after']['f1']:.3f}, "
              f"best rule F1 {s['best_before']['f1']:.3f} → {s['best_after']['f1']:.3f}")
    print("\nWrote results/perception.md, results/perception.json")


if __name__ == "__main__":
    main()
