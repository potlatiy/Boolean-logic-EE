"""The short essay version of the bot must think exactly like the full model."""

import asyncio
from itertools import product
from types import SimpleNamespace

import pytest

import dataset
import ee_bot
from features import encode
from rules import is_spam as full_rule


def short_bits(text):
    return (ee_bot.K(text), ee_bot.L(text), ee_bot.N(text), ee_bot.C(text))


def test_same_rule_on_all_16_rows():
    for k, l, n, c in product((False, True), repeat=4):
        assert bool(ee_bot.is_spam(k, l, n, c)) == bool(full_rule(dict(K=k, L=l, N=n, C=c)))


@pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")
def test_same_bits_as_full_model_on_every_message():
    for m in dataset.load():
        bits = encode(m.text)
        assert short_bits(m.text) == (bits["K"], bits["L"], bits["N"], bits["C"]), f"line {m.index}"


def test_reply_shows_bits_and_working():
    replies = []

    async def reply_text(text):
        replies.append(text)

    message = SimpleNamespace(
        text="WINNER!! You have been selected to receive a £900 prize. To claim call 09061701461.",
        reply_text=reply_text,
    )
    asyncio.run(ee_bot.answer(SimpleNamespace(message=message), None))
    assert replies == [
        "K=1  L=0  N=1  C=1\n"
        "Spam = K ∧ (L ∨ N ∨ C) = 1 ∧ (0 ∨ 1 ∨ 1) = 1\n"
        "Verdict: SPAM 🚫"
    ]
