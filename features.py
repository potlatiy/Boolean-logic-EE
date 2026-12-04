"""Encoding: turn a text message into Boolean variables (essay Section 5.1).

Each feature answers exactly one yes/no question about a message, so each
feature is a single bit: 1 (True) or 0 (False). Everything else about the
message - word order, tone, context - is thrown away here. This step fixes
what the bot is able to "perceive".

    K  Does the message contain a word from a curated spam-keyword list?
    L  Does it contain a web link or address?
    N  Does it contain a long run of digits (a shortcode or premium-rate number)?
    C  Does it contain a price or currency token?
    U  Does it "shout" - at least two words written in capital letters?
       (U is only used by the variant rule in Section 7.)

Every detector returns the evidence it found (the matched words or strings).
The feature's bit is simply "is the evidence non-empty?", so every verdict
can be traced back to the exact pieces of text that caused it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

# The curated keyword list for K. It was written from typical SMS-spam
# vocabulary (prizes, calls to action, premium services) and then frozen,
# so the experiment measures this list as it is rather than a list tuned to
# the test data.
SPAM_KEYWORDS = frozenset({
    # prizes and winning
    "free", "win", "wins", "winner", "won", "prize", "prizes", "jackpot",
    "award", "awarded", "reward", "bonus", "cash", "voucher", "vouchers",
    "guaranteed", "congratulations", "congrats", "selected", "lucky",
    # calls to action
    "claim", "txt", "urgent", "offer", "entry", "apply",
    "subscribe", "unsubscribe", "optout",
    # typical premium-rate products
    "ringtone", "ringtones", "tone", "tones", "chat", "dating", "sexy", "xxx",
})

# Apostrophes appear in several encodings in the dataset; unify them so that
# "won't" stays one word and is not mistaken for the keyword "won".
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "\x92": "'", "\x91": "'"})
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")

_LINK = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    r"|\b[a-z0-9-]+\.(?:co\.uk|org\.uk|com|net|org|biz|info|mobi|tv|uk)\b",
    re.IGNORECASE,
)

_LONG_NUMBER = re.compile(r"\d{5,}")

_CURRENCY = re.compile(
    r"[£$€]\s?[\d.,]*"                       # £1.50, $5, €
    r"|(?<![a-z])(?:gbp|usd|eur)\b"          # 6GBP, 10 USD
    r"|\b\d+(?:\.\d+)?p\b"                   # 150p, 1.50p
    r"|\bp/(?:min|msg|txt|text|wk|week)\b"   # p/min
    r"|\bppm\b"                              # pence per minute
    r"|\bper\s+(?:week|wk|min|minute|msg|message|txt|text|day|month)\b"
    r"|\bpence\b|\bpounds?\b",
    re.IGNORECASE,
)

_SHOUTED_WORD = re.compile(r"\b[A-Z]{3,}\b")


def words(text: str) -> set[str]:
    """The set of lower-case words in a message."""
    return set(_WORD.findall(text.lower().translate(_APOSTROPHES)))


def find_keywords(text: str) -> list[str]:
    """K: intersect the message's word set with the keyword set (A ∩ B)."""
    return sorted(words(text) & SPAM_KEYWORDS)


def find_links(text: str) -> list[str]:
    """L: web links and addresses such as http://..., www..., name.co.uk."""
    return [m.group(0) for m in _LINK.finditer(text)]


def find_long_numbers(text: str) -> list[str]:
    """N: runs of five or more digits (shortcodes, premium-rate numbers)."""
    return _LONG_NUMBER.findall(text)


def find_currency(text: str) -> list[str]:
    """C: prices and money - £, $, €, GBP, 150p, p/min, 'per week' ..."""
    return [m.group(0).strip() for m in _CURRENCY.finditer(text)]


def find_shouting(text: str) -> list[str]:
    """U: words of three or more letters written fully in capitals."""
    shouted = _SHOUTED_WORD.findall(text)
    return shouted if len(shouted) >= 2 else []


@dataclass(frozen=True)
class Feature:
    symbol: str
    question: str
    find: Callable[[str], list[str]]


FEATURES: dict[str, Feature] = {
    f.symbol: f
    for f in (
        Feature("K", "contains a spam keyword", find_keywords),
        Feature("L", "contains a web link", find_links),
        Feature("N", "contains a long number", find_long_numbers),
        Feature("C", "contains a price or currency", find_currency),
        Feature("U", "shouts in capitals", find_shouting),
    )
}


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def locate(text: str) -> dict[str, list[tuple[int, int]]]:
    """Where each feature's evidence sits in the text, as (start, end) positions.

    Used by the demo app to highlight the words that set each bit. It finds
    exactly the same matches as the find_* functions above.
    """
    # Lower-case character by character so positions stay aligned with `text`.
    lowered = "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text).translate(_APOSTROPHES)
    spans = {
        "K": [m.span() for m in _WORD.finditer(lowered) if m.group(0) in SPAM_KEYWORDS],
        "L": [m.span() for m in _LINK.finditer(text)],
        "N": [m.span() for m in _LONG_NUMBER.finditer(text)],
        "C": [_trim(text, *m.span()) for m in _CURRENCY.finditer(text)],
        "U": [m.span() for m in _SHOUTED_WORD.finditer(text)],
    }
    if len(spans["U"]) < 2:
        spans["U"] = []
    return spans


def evidence(text: str) -> dict[str, list[str]]:
    """What each detector found in the message, keyed by feature symbol."""
    return {symbol: feature.find(text) for symbol, feature in FEATURES.items()}


def encode(text: str) -> dict[str, bool]:
    """Reduce a message to its Boolean features: {'K': True, 'L': False, ...}."""
    return {symbol: bool(found) for symbol, found in evidence(text).items()}
