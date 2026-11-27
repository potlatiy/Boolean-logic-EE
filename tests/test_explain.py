"""The Telegram replies say the right thing and are safe to send as HTML."""

import json

import explain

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
    assert {"start", "help", "rule", "stats", "check"} <= commands
