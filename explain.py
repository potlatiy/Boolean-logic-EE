"""Turn the bot's reasoning into words: plain sentences and Telegram messages.

plain_reason() is the one place the "why" sentence is written; the web app and
the Telegram bot both use it. Kept separate from bot.py so it can be tested
without Telegram.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from demo_messages import EXAMPLES, TRY_THESE
from features import encode, evidence
from rules import CAPS_RULE, MAIN_RULE, Rule, row_number, show_working, truth_table

METRICS_FILE = Path(__file__).resolve().parent / "results" / "metrics.json"

LABELS = {
    "K": "spam keyword",
    "L": "web link",
    "N": "long number",
    "C": "price/currency",
    "U": "shouting",
}

# Plain-English names for the "asks you to click, call or pay" signs
SIGNS = {"L": "a link", "N": "a long number", "C": "a price", "U": "words in CAPITALS"}
SIGN_NAMES = {"L": "link", "N": "long number", "C": "price", "U": "CAPITALS"}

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
    "/try - messages to test me with\n"
    "/check - reply to a message with /check to analyse it (useful in groups)"
)

# The commands shown in Telegram's "/" menu
COMMANDS = [
    ("start", "What this bot does"),
    ("try", "Messages to test the bot with"),
    ("rule", "The full truth table"),
    ("stats", "Results on 5,574 real SMS messages"),
    ("check", "Reply to a message to analyse it"),
]


def is_spam(text: str) -> bool:
    return MAIN_RULE(encode(text))


def list_words(items: list[str], joiner: str = "and") -> str:
    """["a", "b", "c"] -> "a, b and c"."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {joiner} " + items[-1]


def plain_reason(found: dict[str, list[str]], rule: Rule = MAIN_RULE, full: bool = False) -> str:
    """One or two plain sentences that say why the rule decided what it did.

    found is evidence(text). The four cases are the four ways the AND gate can
    go: both sides yes, only the OR side, only K, or neither. full=True adds a
    sentence about the AND gate itself. Returns plain text, not HTML.
    """
    bits = {symbol: bool(items) for symbol, items in found.items()}
    words = list_words([f"“{w}”" for w in found["K"][:3]])
    signs = list_words([SIGNS[s] for s in rule.payload if bits[s]])
    none = list_words([SIGN_NAMES[s] for s in rule.payload], "or")
    payload = any(bits[s] for s in rule.payload)

    if rule(bits):
        return f"It uses spam words ({words}) and contains {signs}." + (
            " Both sides are yes, so the AND gate says spam." if full else "")
    if payload:
        return f"It contains {signs}, but no spam words." + (
            " One side is no, so the AND gate lets it through." if full else "")
    if bits["K"]:
        return f"It uses spam words ({words}), but has no {none}." + (
            " One side is no, so the AND gate lets it through." if full else "")
    return f"No spam words, and no {none}." + (" Both sides are no, so it is let through." if full else "")


def _short(items: list[str], limit: int = 4, width: int = 28) -> str:
    shown = [item if len(item) <= width else item[: width - 1] + "…" for item in items[:limit]]
    extra = f" +{len(items) - limit}" if len(items) > limit else ""
    return escape(", ".join(shown) + extra)


def format_analysis(text: str) -> str:
    """The full step-by-step verdict for one message."""
    found = evidence(text)
    bits = {symbol: bool(items) for symbol, items in found.items()}
    spam = MAIN_RULE(bits)

    lines = [
        "🚫 <b>SPAM</b>" if spam else "✅ <b>Not spam</b>",
        escape(plain_reason(found, MAIN_RULE, full=True)),
        "",
        "<b>1. Encoding</b>",
    ]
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
    if caps != spam:
        lines.append(f"<i>{escape(plain_reason(found, CAPS_RULE))}</i>")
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


def format_try() -> str:
    """The /try list: made-up messages that each show one idea, then real ones."""
    lines = [
        "<b>Things to try</b>",
        "Tap a message to copy it, then send it to me. Each one shows one idea about the rule.",
    ]
    for group in TRY_THESE:
        lines += ["", f"<b>{escape(group['group'])}</b>"]
        for item in group["items"]:
            answer = "spam" if item["spam"]["main"] else "not spam"
            lines.append(f"• <code>{escape(item['text'])}</code>")
            lines.append(f"   <i>{escape(item['shows'])}</i> → {answer}")
    lines += ["", "<b>Real messages from the dataset</b>"]
    for ex in EXAMPLES:
        human = "spam" if ex["label"] == "spam" else "not spam"
        lines.append(f"• <code>{escape(ex['text'])}</code>")
        lines.append(f"   <i>{escape(ex['title'])}</i> (line {ex['line']}, a human said {human})")
    return "\n".join(lines)
