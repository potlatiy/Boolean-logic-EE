"""The Telegram replies say the right thing and are safe to send as HTML."""

import json
import re
from html import escape

import explain
from demo_messages import EXAMPLES, TRY_THESE
from features import evidence
from rules import CAPS_RULE, MAIN_RULE

SPAM = "URGENT! You have WON a £900 prize. To claim call 09061701461 or visit www.win.co.uk"
HAM = "Ok lar... Joking wif u oni..."


def test_spam_analysis_shows_verdict_bits_and_working():
    reply = explain.format_analysis(SPAM)
    assert reply.startswith("🚫 <b>SPAM</b>")
    assert "K = 1" in reply and "L = 1" in reply and "N = 1" in reply and "C = 1" in reply
    assert "= 1 ∧ (1 ∨ 1 ∨ 1)" in reply
    assert "row 16 of 16" in reply


def test_ham_analysis():
    reply = explain.format_analysis(HAM)
    assert reply.startswith("✅ <b>Not spam</b>")
    assert "row 1 of 16" in reply


def test_user_text_is_html_escaped():
    reply = explain.format_analysis("free <b>prize</b> at www.<evil>.com £5")
    assert "<evil>" not in reply
    assert "&lt;" in reply


def test_group_warning_lists_only_fired_bits():
    reply = explain.format_group_warning("Txt WIN to 87121 now")
    assert "K (" in reply and "N (87121)" in reply
    assert "L (" not in reply and "C (" not in reply


def test_truth_table_has_16_rows():
    table = explain.format_truth_table()
    assert table.count("│") == 17  # header + 16 rows


def test_stats_without_results(tmp_path):
    assert "experiment.py" in explain.format_stats(tmp_path / "missing.json")


def test_stats_with_results(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({
        "dataset": {"messages": 10, "spam": 2, "ham": 8},
        "rules": {"main": {"formula": "Spam = K ∧ (L ∨ N ∨ C)", "tp": 1, "fp": 0, "fn": 1, "tn": 8,
                           "accuracy": 0.9, "precision": 1.0, "recall": 0.5, "f1": 0.667}},
    }))
    reply = explain.format_stats(path)
    assert "Accuracy   90.0%" in reply and "Recall     50.0%" in reply


def test_bot_registers_handlers_without_network():
    import bot

    app = bot.build_app("123456:TEST-TOKEN-NOT-REAL")
    commands = {c for h in app.handlers[0] if hasattr(h, "commands") for c in h.commands}
    assert {"start", "help", "rule", "stats", "check", "try"} <= commands
    # every command in Telegram's "/" menu has a handler
    assert {name for name, _ in explain.COMMANDS} <= commands


def test_plain_reason_covers_the_four_ways_the_and_gate_can_go():
    both = explain.plain_reason(evidence("WIN a FREE prize! Txt CLAIM to 87121 now"))
    assert both == "It uses spam words (“claim”, “free” and “prize”) and contains a long number."
    only_or = explain.plain_reason(evidence("Call me on 07700900123 when you get home"))
    assert only_or == "It contains a long number, but no spam words."
    only_k = explain.plain_reason(evidence("Is the free trial still on? I want to win this time"))
    assert only_k == "It uses spam words (“free” and “win”), but has no link, long number or price."
    neither = explain.plain_reason(evidence("Are we still meeting for lunch tomorrow?"))
    assert neither == "No spam words, and no link, long number or price."


def test_plain_reason_full_adds_the_and_gate():
    reason = explain.plain_reason(evidence(SPAM), full=True)
    assert reason.endswith("Both sides are yes, so the AND gate says spam.")
    assert "a link, a long number and a price" in reason


def test_plain_reason_follows_the_rule_it_is_given():
    found = evidence("URGENT! WINNER! You are our lucky winner, reply now")
    assert "but has no link, long number or price" in explain.plain_reason(found, MAIN_RULE)
    assert explain.plain_reason(found, CAPS_RULE).endswith("contains words in CAPITALS.")


def test_analysis_says_why_in_words_under_the_verdict():
    lines = explain.format_analysis(HAM).splitlines()
    assert lines[1] == "No spam words, and no link, long number or price. Both sides are no, so it is let through."


def test_analysis_explains_the_caps_rule_only_when_it_disagrees():
    disagree = explain.format_analysis("URGENT! WINNER! You are our lucky winner, reply now")
    assert "<i>It uses spam words" in disagree and "words in CAPITALS" in disagree
    agree = explain.format_analysis(SPAM)
    assert "words in CAPITALS" not in agree


def test_try_list_has_every_demo_message_and_fits_in_one_telegram_message():
    reply = explain.format_try()
    items = [item for group in TRY_THESE for item in group["items"]]
    for message in [item["text"] for item in items] + [ex["text"] for ex in EXAMPLES]:
        assert f"<code>{escape(message)}</code>" in reply
    assert reply.count("<code>") == len(items) + len(EXAMPLES) == 19
    assert len(reply) < 4096  # Telegram's limit for one message
    # only the tags Telegram's HTML mode allows, and each one closed
    tags = re.findall(r"</?(\w+)>", reply)
    assert set(tags) <= {"b", "i", "code"}
    for tag in set(tags):
        assert reply.count(f"<{tag}>") == reply.count(f"</{tag}>")


def test_try_list_answers_are_the_bots_answers():
    reply = explain.format_try()
    for group in TRY_THESE:
        for item in group["items"]:
            answer = "spam" if explain.is_spam(item["text"]) else "not spam"
            assert f"<i>{escape(item['shows'])}</i> → {answer}\n" in reply + "\n"
