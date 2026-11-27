"""Each feature detector answers its yes/no question correctly on clear examples."""

from features import encode, evidence, words
from rules import MAIN_RULE

SPAM = (
    "WINNER!! As a valued network customer you have been selected to receivea "
    "£900 prize reward! To claim call 09061701461. Claim code KL341."
)
HAM = "Ok lar... Joking wif u oni..."


def test_words_keeps_contractions_whole():
    assert "won't" in words("I won't be late")
    assert "won" not in words("I won't be late")
    assert "won't" in words("I won\x92t be late")  # cp1252 apostrophe in the dataset


def test_keyword_feature():
    assert encode("You have WON a free holiday")["K"]
    assert evidence("You have WON a free holiday")["K"] == ["free", "won"]
    assert not encode("see you at lunch")["K"]
    assert not encode("I won't be late")["K"]


def test_link_feature():
    for text in ("visit www.example.com now", "go to http://x.co/abc", "T&C www.dbuk.net", "see getzed.co.uk"):
        assert encode(text)["L"], text
    assert not encode("ok see you at 5.30")["L"]


def test_long_number_feature():
    assert encode("Text WIN to 87121")["N"]
    assert encode("call 09061701461")["N"]
    assert not encode("meet at 1230 in room 42")["N"]


def test_currency_feature():
    for text in ("£900 prize", "only 150p/msg", "costs 6GBP/mnth", "50p per week", "10p/min", "$5 off"):
        assert encode(text)["C"], text
    assert not encode("see you at 5pm")["C"]
    assert not encode("I'll pay you back")["C"]


def test_shouting_feature():
    assert encode("URGENT! You have WON")["U"]
    assert not encode("I am SO tired")["U"]  # one short capital word is not shouting


def test_example_messages():
    assert MAIN_RULE(encode(SPAM))
    assert not MAIN_RULE(encode(HAM))
