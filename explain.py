"""Turn the bot's reasoning into Telegram messages (HTML formatting).

Kept separate from bot.py so it can be tested without Telegram.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from features import encode, evidence
from rules import CAPS_RULE, MAIN_RULE, row_number, show_working, truth_table

METRICS_FILE = Path(__file__).resolve().parent / "results" / "metrics.json"

LABELS = {
    "K": "spam keyword",
    "L": "web link",
    "N": "long number",
    "C": "price/currency",
    "U": "shouting",
}

INTRO = (
    "<b>Boolean spam bot</b>\n\n"
    "Send me any message and I will decide whether it is spam using nothing but "
    "Boolean logic. I reduce the message to four yes/no bits:\n\n"
    "<b>K</b> contains a spam keyword (free, win, prize, claim, txt…)\n"
    "<b>L</b> contains a web link\n"
    "<b>N</b> contains a long number (5+ digits)\n"
    "<b>C</b> contains a price or currency (£, $, 150p, per week…)\n\n"
    "and apply one rule:  <b>Spam = K ∧ (L ∨ N ∨ C)</b>\n\n"
    "/rule - the full 16-row truth table\n"
    "/stats - how the rule did on 5,574 real SMS messages\n"
    "/check - reply to a message with /check to analyse it (useful in groups)"
)


def is_spam(text: str) -> bool:
    return MAIN_RULE(encode(text))


def _short(items: list[str], limit: int = 4, width: int = 28) -> str:
    shown = [item if len(item) <= width else item[: width - 1] + "…" for item in items[:limit]]
    extra = f" +{len(items) - limit}" if len(items) > limit else ""
    return escape(", ".join(shown) + extra)


def format_analysis(text: str) -> str:
    """The full step-by-step verdict for one message."""
    found = evidence(text)
    bits = {symbol: bool(items) for symbol, items in found.items()}
    spam = MAIN_RULE(bits)

    lines = ["🚫 <b>SPAM</b>" if spam else "✅ <b>Not spam</b>", "", "<b>1. Encoding</b>"]
    rows = []
    for symbol in MAIN_RULE.inputs + ("U",):
        rows.append(f"{symbol} = {int(bits[symbol])}  {LABELS[symbol]:<15}{_short(found[symbol])}".rstrip())
    lines.append("<pre>" + "\n".join(rows) + "</pre>")

    lines.append("")
    lines.append(f"<b>2. Rule</b>  {MAIN_RULE.formula}")
    lines.append("<pre>" + "\n".join("= " + step for step in show_working(MAIN_RULE, bits)) + "</pre>")
    inputs = " ".join(str(int(bits[s])) for s in MAIN_RULE.inputs)
    lines.append(f"Truth-table row {row_number(MAIN_RULE, bits)} of 16 (K L N C = {inputs}).")

    caps = CAPS_RULE(bits)
    lines.append("")
    lines.append(
        f"<i>Caps variant</i> K ∧ (L ∨ N ∨ C ∨ U) = {int(caps)} → {'spam' if caps else 'not spam'}"
    )
    return "\n".join(lines)


def format_group_warning(text: str) -> str:
    """A short reply for group chats, sent only when the message is spam."""
    found = evidence(text)
    fired = [f"{s} ({_short(found[s], limit=2)})" for s in MAIN_RULE.inputs if found[s]]
    return (
        "🚫 <b>Likely spam</b> by the rule K ∧ (L ∨ N ∨ C)\n"
        + ", ".join(fired)
        + "\nReply /check to this message for the full reasoning."
    )


def format_truth_table() -> str:
    rows = ["row  K L N C │ Spam"]
    for i, (bits, output) in enumerate(truth_table(MAIN_RULE), start=1):
        values = " ".join(str(int(bits[s])) for s in MAIN_RULE.inputs)
        rows.append(f"{i:>3}  {values} │  {int(output)}")
    return (
        f"<b>{MAIN_RULE.formula}</b>\n"
        "<pre>" + "\n".join(rows) + "</pre>\n"
        "The rule fires on 7 of the 16 rows: exactly when K = 1 and at least one of L, N, C is 1.\n\n"
        "Factored form of (K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C) by the distributive law."
    )


def format_stats(metrics_file: Path = METRICS_FILE) -> str:
    if not metrics_file.exists():
        return "No results yet. Run <code>python experiment.py</code> on the computer running the bot."
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    d = data["dataset"]
    lines = [
        f"<b>Experiment on the UCI SMS Spam Collection</b>",
        f"{d['messages']:,} messages labelled by humans: {d['spam']:,} spam, {d['ham']:,} ham.",
    ]
    for result in data["rules"].values():
        lines += [
            "",
            f"<b>{escape(result['formula'])}</b>",
            "<pre>"
            f"TP {result['tp']:>5}   FP {result['fp']:>5}\n"
            f"FN {result['fn']:>5}   TN {result['tn']:>5}\n\n"
            f"Accuracy  {100 * result['accuracy']:5.1f}%\n"
            f"Precision {100 * result['precision']:5.1f}%\n"
            f"Recall    {100 * result['recall']:5.1f}%\n"
            f"F1        {result['f1']:.3f}"
            "</pre>",
        ]
    return "\n".join(lines)
