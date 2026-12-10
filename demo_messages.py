"""Messages for demonstrating the bot, shared by the web app and the Telegram bot.

EXAMPLES are real lines from the UCI SMS Spam Collection; TRY_THESE are made-up
messages that each show one idea about the rule. tests/test_app.py checks that
every answer written here is the answer the bot really gives.
"""

# Real messages from the UCI SMS Spam Collection (line numbers in the corpus),
# one for each kind of outcome. tests/test_app.py checks they match the corpus.
EXAMPLES = [
    {"title": "Obvious spam", "line": 9, "label": "spam",
     "text": "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! "
             "To claim call 09061701461. Claim code KL341. Valid 12 hours only."},
    {"title": "Normal message", "line": 37, "label": "ham",
     "text": "Oops, I'll let you know when my roommate's done"},
    {"title": "False alarm", "line": 660, "label": "ham",
     "text": "It doesnt make sense to take it there unless its free. If you need to know more, wikipedia.com"},
    {"title": "Missed spam: no spam words", "line": 160, "label": "spam",
     "text": "Customer service annoncement. You have a New Years delivery waiting for you. "
             "Please call 07046744435 now to arrange delivery"},
    {"title": "Missed spam: no link or number", "line": 228, "label": "spam",
     "text": "Will u meet ur dream partner soon? Is ur career off 2 a flyng start? 2 find out free, "
             "txt HORO followed by ur star sign, e. g. HORO ARIES"},
]

# Made-up messages for a demo, each showing one idea (the "Things to try" panel and
# docs/demo-questions.md). "spam" is what the bot answers under each rule;
# tests/test_app.py checks these are the real answers.
TRY_THESE = [
    {"group": "The basics", "items": [
        {"text": "WIN a FREE prize! Txt CLAIM to 87121 now",
         "shows": "spam words and a long number: both sides of the AND are yes", "spam": {"main": 1, "caps": 1}},
        {"text": "Are we still meeting for lunch tomorrow?",
         "shows": "every answer is no", "spam": {"main": 0, "caps": 0}},
        {"text": "Congratulations! You've won £500. Call 09061234567 to claim",
         "shows": "a number and a price at once: the OR only needs one", "spam": {"main": 1, "caps": 1}},
    ]},
    {"group": "Only one side is yes, so the AND says no", "items": [
        {"text": "Call me on 07700900123 when you get home",
         "shows": "a phone number, but no spam words", "spam": {"main": 0, "caps": 0}},
        {"text": "Is the free trial still on? I want to win this time",
         "shows": "spam words, but nothing to click, call or pay", "spam": {"main": 0, "caps": 0}},
        {"text": "The concert tickets cost £25 each, see you there",
         "shows": "a price on its own is not enough", "spam": {"main": 0, "caps": 0}},
    ]},
    {"group": "Each OR input on its own", "items": [
        {"text": "Claim your reward at www.bonus-offers.com",
         "shows": "spam through the link (L)", "spam": {"main": 1, "caps": 1}},
        {"text": "Txt STOP to 85023 to win",
         "shows": "spam through the long number (N)", "spam": {"main": 1, "caps": 1}},
        {"text": "Free entry, only £1.50 per week",
         "shows": "spam through the price (C)", "spam": {"main": 1, "caps": 1}},
    ]},
    {"group": "Where the bot gets it wrong", "items": [
        {"text": "I won the free tickets! Ring me on 07812345678",
         "shows": "false alarm: a friend's message that matches the rule", "spam": {"main": 1, "caps": 1}},
        {"text": "Your parcel is waiting. Confirm delivery at parcel-track.net",
         "shows": "missed: a scam with no spam words", "spam": {"main": 0, "caps": 0}},
        {"text": "Y0u have w0n a fr33 pr1ze, c@ll 09061701461",
         "shows": "missed: misspellings get past exact word matching", "spam": {"main": 0, "caps": 0}},
    ]},
    {"group": "Main rule vs + Capitals (switch the rule)", "items": [
        {"text": "URGENT! WINNER! You are our lucky winner, reply now",
         "shows": "not spam under the main rule, spam with + Capitals", "spam": {"main": 0, "caps": 1}},
        {"text": "OMG the NEW phone looks AMAZING, got a free upgrade",
         "shows": "the cost of + Capitals: a normal message becomes a false alarm", "spam": {"main": 0, "caps": 1}},
    ]},
]
