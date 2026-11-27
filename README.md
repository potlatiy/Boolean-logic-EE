# Boolean logic as the reasoning layer of an AI: a spam-bot experiment

Code for the IB Extended Essay (Mathematics: Applications and Interpretation SL):

> **To what extent can the mathematics of Boolean logic underpin the decision-making of an artificial-intelligence system?**

The bot classifies a text message as spam or not using nothing but Boolean algebra. It is tested on the 5,574 human-labelled messages of the UCI SMS Spam Collection, and it also runs as a Telegram bot that shows its reasoning for any message you send it.

## How the bot thinks

**1. Encoding.** Each message is reduced to yes/no bits ([features.py](features.py)):

| Var | Question |
|---|---|
| K | Does the message contain a word from a curated spam-keyword list (free, win, prize, claim, txt, …)? |
| L | Does it contain a web link or address (http, www, .com, .co.uk, …)? |
| N | Does it contain a run of 5+ digits (a shortcode or premium-rate number)? |
| C | Does it contain a price or currency token (£, $, 150p, p/min, "per week", …)? |
| U | Does it shout (two or more words of 3+ letters in capitals)? Only used by the variant rule. |

**2. Decision.** One Boolean expression ([rules.py](rules.py)):

```python
def is_spam(f):
    return f["K"] and (f["L"] or f["N"] or f["C"])     # Spam = K ∧ (L ∨ N ∨ C)
```

This is the factored form of `(K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C)`. The variant rule adds U: `K ∧ (L ∨ N ∨ C ∨ U)`.

**3. Evaluation.** The outcomes are computed as sets ([experiment.py](experiment.py)): with U = all messages, A = actual spam and P = predicted spam,

```python
TP = A & P          # A ∩ P
FP = P - A          # P \ A
FN = A - P          # A \ P
TN = U - (A | P)    # U \ (A ∪ P)
```

## Results

`python experiment.py` writes everything to [results/](results/):

- [results/report.md](results/report.md): all the tables. These are the dataset, how often each feature fires, the 16-row truth table with the number of messages in each row, the outcome sets, the metrics, a check on distinct messages only, and example errors.
- [results/venn.png](results/venn.png): Figure 1, the Venn diagram of A and P.
- [results/misclassified.csv](results/misclassified.csv): every false positive and false negative, with its bits.
- [results/metrics.json](results/metrics.json): the raw numbers.

The tests in [tests/](tests/) check every row of the truth tables. They prove by exhaustion that the factored and unfactored rules are equal (distributive law) and that De Morgan's laws hold.

## Setup

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the experiment (downloads the dataset into `data/` on first run and checks its SHA-256):

```bash
python experiment.py
```

Run the tests:

```bash
pytest
```

## Running the Telegram bot

1. In Telegram, open **@BotFather**, send `/newbot`, and follow the steps. It gives you a token.
2. Copy `.env.example` to `.env` and paste the token after `TELEGRAM_BOT_TOKEN=`. `.env` is git-ignored, so never commit the token.
3. Start the bot:

   ```bash
   python bot.py
   ```

4. Open your bot in Telegram and send it any message.

Commands:

| Command | What it does |
|---|---|
| `/start`, `/help` | What the bot does |
| `/rule` | The full 16-row truth table |
| `/stats` | The experiment results (run `experiment.py` first) |
| `/check` | Send as a reply to a message (or `/check some text`) for the full reasoning |

In a private chat the bot explains every message. In a group it only speaks when a message is classified as spam. To let it read group messages, turn off its privacy mode in @BotFather (`/setprivacy` → Disable). `/check` works in groups either way.

## Dataset

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results.* Proceedings of the 2011 ACM Symposium on Document Engineering. Data from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The corpus is not included in this repository. `dataset.py` downloads it.
