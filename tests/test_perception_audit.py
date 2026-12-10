"""The perception audit measures keywords correctly and never lets the test half
leak into the choice of new keywords."""

import pytest

import dataset
import perception_audit as pa
import rule_search as rs
from dataset import Message
from features import SPAM_KEYWORDS, encode

needs_corpus = pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")

TOY = [
    Message(1, "spam", "WIN a free prize, txt 87121"),
    Message(2, "spam", "Free entry, call 09061701461"),
    Message(3, "ham", "Is the free trial still on?"),
    Message(4, "ham", "Love you xxx"),
    Message(5, "spam", "Hot singles xxx at 09099725823"),
    Message(6, "ham", "See you at 5"),
]


def toy():
    bits = {m.index: encode(m.text) for m in TOY}
    return bits, pa.vocabulary(TOY)


def test_with_the_full_list_k_is_unchanged():
    bits, vocab = toy()
    assert pa.with_keywords(TOY, bits, vocab, SPAM_KEYWORDS) == bits


def test_with_a_shorter_list_only_k_changes():
    bits, vocab = toy()
    changed = pa.with_keywords(TOY, bits, vocab, SPAM_KEYWORDS - {"xxx"})
    assert changed[4]["K"] is False and bits[4]["K"] is True
    for i in bits:
        assert {s: v for s, v in changed[i].items() if s != "K"} == {s: v for s, v in bits[i].items() if s != "K"}


def test_keyword_table_counts_messages_and_lone_keywords():
    _, vocab = toy()
    table = {row["word"]: row for row in pa.keyword_table(TOY, vocab)}
    assert (table["free"]["spam"], table["free"]["ham"]) == (2, 1)
    assert table["free"]["share_spam"] == pytest.approx(2 / 3)
    # message 2 has "free" and "entry"; message 3 has only "free"
    assert (table["free"]["alone_spam"], table["free"]["alone_ham"]) == (0, 1)
    assert (table["xxx"]["alone_spam"], table["xxx"]["alone_ham"]) == (1, 1)
    assert table["jackpot"]["share_spam"] is None


def test_unseen_spam_is_spam_with_every_input_zero():
    messages = TOY + [Message(7, "spam", "You have a message waiting"), Message(8, "ham", "ok")]
    bits = {m.index: encode(m.text) for m in messages}
    assert [m.index for m in pa.unseen_spam(messages, bits)] == [7]


def test_broken_numbers():
    assert pa.broken_numbers("Call FREEPHONE 0800 542 0825 now!") == ["0800 542 0825"]
    assert pa.broken_numbers("Call 0207-083-6089") == ["0207-083-6089"]
    assert pa.broken_numbers("call 09061701461") == []     # N already sees this one
    assert pa.broken_numbers("Arsenal 4, Liverpool 2 after 78 mins") == []


def test_candidate_words_follow_the_thresholds(monkeypatch):
    monkeypatch.setattr(pa, "MIN_SPAM", 2)
    messages = [Message(i, "spam", "nokia ringtone offer") for i in range(1, 4)] + [
        Message(4, "ham", "my nokia broke"),
        Message(5, "spam", "go to the pub"), Message(6, "spam", "the pub"), Message(7, "ham", "pub later?"),
    ]
    words = {w for w, _, _ in pa.candidate_words(messages, pa.vocabulary(messages))}
    assert "nokia" not in words      # 3 spam, 1 ham: 75% spam is below MIN_SHARE
    assert "pub" not in words        # 2 spam, 1 ham
    assert "ringtone" not in words   # already a keyword
    assert "go" not in words         # shorter than MIN_LENGTH
    messages.append(Message(8, "spam", "nokia nokia"))   # now 4 spam, 1 ham = 80%
    monkeypatch.setattr(pa, "MIN_SHARE", 0.8)
    assert "nokia" in {w for w, _, _ in pa.candidate_words(messages, pa.vocabulary(messages))}


def test_halves_never_share_a_text():
    messages = [Message(1, "ham", "hi"), Message(2, "ham", "hi"), Message(3, "spam", "win"), Message(4, "ham", "yo")]
    halves = rs.split_halves(messages)
    assert [m.index for m in halves["odd"]] == [1, 2, 3]   # both copies of "hi" follow the first
    assert [m.index for m in halves["even"]] == [4]
    assert not {m.text for m in halves["odd"]} & {m.text for m in halves["even"]}


def test_new_keywords_are_chosen_without_looking_at_the_test_half(monkeypatch):
    seen = []
    real = pa.candidate_words

    def spy(messages, vocab, exclude=SPAM_KEYWORDS):
        seen.append({m.index for m in messages})
        return real(messages, vocab, exclude)

    monkeypatch.setattr(pa, "candidate_words", spy)
    bits, vocab = toy()
    results = pa.better_perception(TOY, bits, vocab)
    halves = rs.split_halves(TOY)
    assert seen == [{m.index for m in halves["odd"]}, {m.index for m in halves["even"]}]
    assert [r["test_messages"] for r in results] == [len(halves["even"]), len(halves["odd"])]


@needs_corpus
def test_audit_on_the_corpus_agrees_with_the_rule_search():
    messages = dataset.load()
    bits = {m.index: encode(m.text) for m in messages}
    r = pa.run(messages, bits)
    search = rs.run(messages, bits)

    assert pa.errors(r["base"]["main"]) == rs.errors(search["main"]) == 218
    assert r["base"]["limit"] == search["least_mistakes"] == 104
    assert len(r["unseen"]) == search["counts"][0][1]          # the spam in row 0000
    assert r["row0_ham"] == search["counts"][0][0]
    assert len(r["leave_one_out"]) == len(SPAM_KEYWORDS)
    for s in r["better_perception"]:
        assert not {k["word"] for k in s["new_keywords"]} & SPAM_KEYWORDS
