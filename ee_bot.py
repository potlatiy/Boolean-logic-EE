"""
Boolean spam bot - the short version printed in the Extended Essay.

The bot's whole decision process is one Boolean expression:

        Spam = K ∧ (L ∨ N ∨ C)

It makes exactly the same decisions as the full project (features.py +
rules.py); tests/test_ee_bot.py checks this on all 5,574 messages.

Run:  put TELEGRAM_BOT_TOKEN=<token from @BotFather> in .env, then
      python ee_bot.py
"""

import os
import re

from telegram import Update
from telegram.ext import Application, ContextTypes, MessageHandler, filters

# ── 1. PERCEPTION: four yes/no questions turn a message into four bits ──────

KEYWORDS = {
    "free", "win", "wins", "winner", "won", "prize", "prizes", "jackpot",
    "award", "awarded", "reward", "bonus", "cash", "voucher", "vouchers",
    "guaranteed", "congratulations", "congrats", "selected", "lucky",
    "claim", "txt", "urgent", "offer", "entry", "apply",
    "subscribe", "unsubscribe", "optout",
    "ringtone", "ringtones", "tone", "tones", "chat", "dating", "sexy", "xxx",
}
APOSTROPHES = str.maketrans("’‘\x92\x91", "''''")


def K(text):
    """Does the message contain a spam keyword?   (words ∩ KEYWORDS ≠ ∅)"""
    words = set(re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().translate(APOSTROPHES)))
    return len(words & KEYWORDS) >= 1


def L(text):
    """Does it contain a web link?"""
    return re.search(r"https?://\S+|www\.\S+"
                     r"|\b[a-z0-9-]+\.(?:co\.uk|org\.uk|com|net|org|biz|info|mobi|tv|uk)\b",
                     text, re.IGNORECASE) is not None


def N(text):
    """Does it contain a long number (5 or more digits in a row)?"""
    return re.search(r"\d{5,}", text) is not None


def C(text):
    """Does it contain a price or currency?"""
    return re.search(r"[£$€]\s?[\d.,]*|(?<![a-z])(?:gbp|usd|eur)\b|\b\d+(?:\.\d+)?p\b"
                     r"|\bp/(?:min|msg|txt|text|wk|week)\b|\bppm\b"
                     r"|\bper\s+(?:week|wk|min|minute|msg|message|txt|text|day|month)\b"
                     r"|\bpence\b|\bpounds?\b",
                     text, re.IGNORECASE) is not None


# ── 2. REASONING: one Boolean expression ────────────────────────────────────

def is_spam(k, l, n, c):
    return k and (l or n or c)          # Spam = K ∧ (L ∨ N ∨ C)


# ── 3. ACTION: reply on Telegram and show the working ───────────────────────

async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    k, l, n, c = int(K(text)), int(L(text)), int(N(text)), int(C(text))
    spam = int(is_spam(k, l, n, c))
    await update.message.reply_text(
        f"K={k}  L={l}  N={n}  C={c}\n"
        f"Spam = K ∧ (L ∨ N ∨ C) = {k} ∧ ({l} ∨ {n} ∨ {c}) = {spam}\n"
        f"Verdict: {'SPAM 🚫' if spam else 'NOT SPAM ✅'}"
    )


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND, answer))
    app.run_polling()
