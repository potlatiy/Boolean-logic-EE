# Messages to try with the bot

The bot answers every message with **Spam** or **Not spam**, using one rule:

> **Spam = K ∧ (L ∨ N ∨ C)**: it is spam if it *sounds like spam* (K, a spam word) **and** *asks you to act* (L a link, N a long number or C a price).

The messages below each show one idea. In the demo app, open **More things to try** under the chat and click one to send it, or type it yourself. They also work in the Telegram bot, which uses the main rule: send it `/try` for the same list, where tapping a message copies it.

"Main" is the answer under the main rule and "+ Caps" the answer with the **+ Capitals** rule, `K ∧ (L ∨ N ∨ C ∨ U)`. `tests/test_app.py` checks that every answer in these tables is what the code really gives.

## Suggested order for a 5-minute demo

1. **Obvious spam** (real message, line 9). Show the whole pathway: the questions light up, current flows through OR and AND, and the bot says spam.
2. **Are we still meeting for lunch tomorrow?** Every answer is no, so no current flows.
3. **Call me on 07700900123 when you get home.** The OR gate lights up but the AND gate blocks it. This is the key idea: both sides must be yes.
4. **I won the free tickets! Ring me on 07812345678.** A false alarm: the rule cannot tell a friend from a spammer.
5. **Missed spam: no spam words** (real message, line 160). A real spam the bot misses for the same reason as step 3. This is the bot's main weakness: 168 of its 213 misses have no spam word.
6. **URGENT! WINNER! You are our lucky winner, reply now**, then switch the rule to **+ Capitals**. One extra OR input turns the answer from not spam to spam.
7. Open the **Test results** tab to show the numbers on all 5,574 real messages.

Turn on **Slow motion** while you explain, and use **Replay** to show a message again.

## Made-up messages

### The basics

| Message | Main | + Caps | What it shows |
|---|---|---|---|
| WIN a FREE prize! Txt CLAIM to 87121 now | Spam | Spam | Spam words and a long number: both sides of the AND are yes |
| Are we still meeting for lunch tomorrow? | Not spam | Not spam | Every answer is no |
| Congratulations! You've won £500. Call 09061234567 to claim | Spam | Spam | A number and a price at once: the OR only needs one |

### Only one side is yes, so the AND says no

| Message | Main | + Caps | What it shows |
|---|---|---|---|
| Call me on 07700900123 when you get home | Not spam | Not spam | A phone number, but no spam words |
| Is the free trial still on? I want to win this time | Not spam | Not spam | Spam words, but nothing to click, call or pay |
| The concert tickets cost £25 each, see you there | Not spam | Not spam | A price on its own is not enough |

### Each OR input on its own

| Message | Main | + Caps | What it shows |
|---|---|---|---|
| Claim your reward at www.bonus-offers.com | Spam | Spam | Spam through the link (L) |
| Txt STOP to 85023 to win | Spam | Spam | Spam through the long number (N) |
| Free entry, only £1.50 per week | Spam | Spam | Spam through the price (C) |

### Where the bot gets it wrong

| Message | Main | + Caps | What it shows |
|---|---|---|---|
| I won the free tickets! Ring me on 07812345678 | Spam | Spam | False alarm: a friend's message that matches the rule |
| Your parcel is waiting. Confirm delivery at parcel-track.net | Not spam | Not spam | Missed: a scam with no spam words |
| Y0u have w0n a fr33 pr1ze, c@ll 09061701461 | Not spam | Not spam | Missed: misspellings get past exact word matching |

### Main rule vs + Capitals (switch the rule)

| Message | Main | + Caps | What it shows |
|---|---|---|---|
| URGENT! WINNER! You are our lucky winner, reply now | Not spam | Spam | + Capitals catches spam that asks for nothing |
| OMG the NEW phone looks AMAZING, got a free upgrade | Not spam | Spam | The cost of + Capitals: a normal message becomes a false alarm |

## Real messages from the dataset

These are the five buttons under the chat. Each is a real line of the UCI SMS Spam Collection with its human label, so the app can say whether the bot was right.

| Button | Line | Human said | Main | + Caps | What it shows |
|---|---|---|---|---|---|
| Obvious spam | 9 | spam | Spam ✓ | Spam ✓ | True positive: spam words, a long number and a price |
| Normal message | 37 | not spam | Not spam ✓ | Not spam ✓ | True negative: nothing found |
| False alarm | 660 | not spam | Spam ✗ | Spam ✗ | False positive: "free" plus a web address (wikipedia.com) |
| Missed spam: no spam words | 160 | spam | Not spam ✗ | Not spam ✗ | False negative: a long number, but no spam word |
| Missed spam: no link or number | 228 | spam | Not spam ✗ | Spam ✓ | False negative under the main rule; + Capitals catches it because of "HORO ARIES" |
