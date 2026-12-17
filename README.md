# Boolean logic as the reasoning layer of an AI: a spam-bot experiment

Code for the IB Extended Essay (Mathematics: Applications and Interpretation SL):

> **To what extent can the mathematics of Boolean logic underpin the decision-making of an artificial-intelligence system?**

The bot classifies a text message as spam or not using nothing but Boolean algebra. It is tested on the 5,574 human-labelled messages of the UCI SMS Spam Collection, and it also runs as a Telegram bot that shows its reasoning for any message you send it.

## How the bot thinks

The full explanation of the bot's thinking model (perception → reasoning → action), with the truth table filled with real messages, worked examples and where the model breaks, is in [docs/thinking-model.md](docs/thinking-model.md). Figure 2 ([results/logic_circuit.png](results/logic_circuit.png)) draws it as a logic circuit:

![The bot's thinking model as a logic circuit](results/logic_circuit.png)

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

## Demo app (for presenting)

A local web app with a chat box for the bot and a live picture of how it thinks. No Telegram token or internet is needed once the dataset has been downloaded.

- **Start it:** open the **Boolean Spam Bot** Mac app (see below), double-click `Start demo.command` in Finder, or run `python app.py`. The last two open http://127.0.0.1:8000 in your browser. Close the Terminal window (or press Ctrl+C) to stop them.
- **Chat (left):** type a message or click one of the five real dataset messages (one for each outcome: obvious spam, a normal message, a false alarm and two kinds of missed spam). **More things to try** opens 14 made-up messages, each showing one idea. They are listed with the bot's answers and a suggested demo order in [docs/demo-questions.md](docs/demo-questions.md). The bot answers in a plain sentence, for example "It uses spam words ("claim", "prize") and contains a long number and a price", with the Boolean working underneath. Click any earlier message to replay how it decided.
- **How it decides tab (right):** an animated picture of the thinking, read from left to right. (1) Perceive: the message is asked each yes/no question in turn ("Does it sound like spam?", "Does it ask you to click, call or pay?"), and the words that set each bit light up. (2) Reason: current flows only along wires that carry a 1, through the OR gate and then the AND gate, while the working fills in step by step underneath. (3) Act: the verdict with the reason in plain words, whether a human agreed, and the truth-table row the message landed in. Hover over a question to see the words it found. Turn on **Slow motion** to play it at half speed while you explain it.
- **Rule switch:** flip between the main rule `K ∧ (L ∨ N ∨ C)` and **+ Capitals** `K ∧ (L ∨ N ∨ C ∨ U)` to see an extra OR input change the verdicts.
- **Test results tab:** a summary in plain words, then accuracy, precision, recall, F1, the Venn diagram of A and P, the truth table with the number of real messages in each row, and the two rules side by side. These are computed by the same code as `experiment.py`.

The app ([app.py](app.py) and [app/index.html](app/index.html)) calls `features.py` and `rules.py` directly, so it always makes the same decisions as the experiment. `tests/test_app.py` checks this. The "why" sentence under each verdict comes from `plain_reason()` in [explain.py](explain.py), and the example messages live in [demo_messages.py](demo_messages.py); the Telegram bot uses both, so the app and the bot always explain a message the same way.

### Mac app

**Boolean Spam Bot.app** runs the demo in its own window, with its own Dock icon, instead of a browser tab. It starts `app.py` from this folder on a free port when it opens and stops it when you quit, so it always runs the current code. The View menu has zoom (⌘+ / ⌘− / ⌘0) for a projector and Enter Full Screen (⌃⌘F).

Build it and install it in /Applications (needs the Xcode Command Line Tools for `swiftc`):

```bash
macapp/build.sh --install
```

The app remembers where this folder is, so run the build again if you move the folder. The source is in [macapp/](macapp/): `main.swift` (the window), `make_icon.swift` (draws the icon) and `Info.plist`.

## Short version for the essay

[ee_bot.py](ee_bot.py) is the whole bot in about 80 lines, short enough to print in the essay: the four feature questions, the one-line rule, and a Telegram handler that replies with the working, for example:

```
K=1  L=0  N=1  C=1
Spam = K ∧ (L ∨ N ∨ C) = 1 ∧ (0 ∨ 1 ∨ 1) = 1
Verdict: SPAM 🚫
```

It makes exactly the same decisions as the full project. `tests/test_ee_bot.py` checks this on all 5,574 messages. Run it the same way as the full bot: `python ee_bot.py`.

## Results

`python experiment.py` writes everything to [results/](results/):

- [results/report.md](results/report.md): all the tables. These are the dataset, how often each feature fires, the 16-row truth table with the number of messages in each row, the outcome sets, the metrics, a check on distinct messages only, and example errors.
- [results/venn.png](results/venn.png): Figure 1, the Venn diagram of A and P.
- [results/logic_circuit.png](results/logic_circuit.png): Figure 2, the thinking model as a logic circuit (made by `python draw_circuit.py`).
- [results/misclassified.csv](results/misclassified.csv): every false positive and false negative, with its bits.
- [results/metrics.json](results/metrics.json): the raw numbers.

### Is the main rule the best rule?

Every message lands in one of the 16 rows of the truth table of K, L, N, C, and a Boolean rule is just a choice of 0 or 1 for each row. So there are exactly 2¹⁶ = 65,536 possible rules on these four inputs, and `python rule_search.py` scores every one of them in under a second:

| Rule | Errors | Precision | Recall | F1 |
|---|---|---|---|---|
| Main rule `K ∧ (L ∨ N ∨ C)` | 218 | 99.1% | 71.5% | 0.830 |
| Best rule `N ∨ (K ∧ L) ∨ (K ∧ C) ∨ (L ∧ C)` | 104 | 98.8% | 87.1% | 0.926 |

- The main rule ranks 1,680th of 65,536 by F1. The best rule says spam for a long number on its own, or for any two of the other signs.
- No rule on these four inputs can make fewer than 104 errors, because 7 rows hold both spam and ham. So of the main rule's 218 errors, 104 come from the encoding (perception) and 114 from the choice of rule (reasoning).
- The best rule is not just fitted to this corpus: chosen on the odd-numbered lines it scores F1 0.923 on the even ones (main rule 0.834), and the other way round 0.929 (main rule 0.827).
- With U as well there are 2³² rules. A shortcut (sort the rows by their share of spam and try every cut-off) finds the best one, F1 0.931; the tests check that the shortcut always finds the true best.

The full tables are in [results/rule_search.md](results/rule_search.md), and [results/rule_space.png](results/rule_space.png) (Figure 3) plots the precision and recall of all 65,536 rules. The shortest expression for each rule is found with the Quine-McCluskey method.

### Where the unavoidable errors come from

`python perception_audit.py` looks at the perception layer, mainly K, which is the union of one set of messages per keyword. It writes [results/perception.md](results/perception.md):

- **Each keyword on its own.** `free` is in 174 spam and 59 ham messages. `xxx` is in more ham (24) than spam (12), because people sign off with kisses.
- **Taking each keyword out.** Removing `free` adds 41 errors to the main rule but leaves the limit of 104 unchanged: the main rule needs K, the best rule does not.
- **Spam no input sees.** 35 spam messages have K = L = N = C = 0. Five of them contain a phone number written with spaces, like `0800 542 0825`, which N (an unbroken run of 5+ digits) does not see.
- **Better keywords.** 15 new keywords chosen on one half and tested on the other cut the main rule's errors by about a quarter (F1 0.83 → 0.88), but lower the limit of any rule by only 2 to 3 errors. More keywords help a rule that depends on K; lowering the limit needs new kinds of input.

For both scripts, the held-out halves keep every copy of a repeated text in the same half, so no text is in both.

### Boolean rules against a probability-based AI

`python compare_models.py` puts the Boolean rules against Naive Bayes (Bayes' theorem with Laplace smoothing, written from scratch). Every model is trained on one half and tested on the other. It writes [results/comparison.md](results/comparison.md):

| Model | F1, tested on even | F1, tested on odd |
|---|---|---|
| Main rule `K ∧ (L ∨ N ∨ C)` | 0.834 | 0.827 |
| Best Boolean rule on K, L, N, C | 0.923 | 0.929 |
| Naive Bayes on K, L, N, C | 0.923 | 0.912 |
| Naive Bayes on every word (about 5,400 words) | 0.940 | 0.937 |

- **On four bits, probability adds nothing a truth table cannot express.** Naive Bayes on K, L, N, C can only ever output one of the 65,536 Boolean rules. On one half it learned exactly the best rule; on the other, its independence assumption led it to a worse one.
- **Reading every word buys a little.** Naive Bayes on words beats the best Boolean rule by 4 to 10 errors per half, mostly by catching spam no Boolean rule on these inputs can see (17 of the 35 in row 0000, while wrongly flagging 26 of the 4,610 ham there).
- **It costs explainability.** Its decision is a sum over about 10,800 learned probabilities. Two of the words it trusts most for "not spam", `gt` and `lt`, come from `&lt;#&gt;`, leftover HTML in the corpus that appears only in ham: it learned a quirk of the data, not something about spam.

### Is it chance? Significance tests

`python significance.py` checks the main findings with tests from the Math AI SL syllabus: the χ² test for independence (worked out as a GDC does it, valid only if every expected count is at least 5) and the binomial distribution. It counts each of the 5,171 distinct texts once, because the tests need independent observations. It writes [results/significance.md](results/significance.md):

- **Every input goes with spam.** For each of K, L, N, C and U, χ² on the 2×2 table input × label gives p < 0.001. The report works the test for K out in full: χ² = 2,670.34 with 1 degree of freedom, against a critical value of 3.841. N is the strongest single sign: 501 of the 504 texts with a long number are spam (φ = 0.859).
- **Naive Bayes' assumption fails.** Inside spam, 4 of the 6 pairs of inputs are not independent (p < 0.05). For example, N and C tend to appear together. Inside ham the inputs are so rare that no pair can be tested.
- **The best rule really is better than the main rule.** On the half it was not chosen on, it is right on 52 texts where the main rule is wrong, and wrong on only 3 where the main rule is right. If the rules were equally good, that count would follow B(55, 0.5), and p < 0.001. The other half gives 55 to 0.
- **Naive Bayes on words is not significantly better than the best Boolean rule.** It wins 34 to 20 and 34 to 28 on the texts where exactly one of them is right. The two-tailed binomial p-values are 0.076 and 0.526, so the difference could be chance. That does not prove they are equally good.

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
| `/try` | 14 made-up messages that each show one idea, plus 5 real ones (tap to copy) |
| `/check` | Send as a reply to a message (or `/check some text`) for the full reasoning |

In a private chat the bot explains every message. In a group it only speaks when a message is classified as spam. To let it read group messages, turn off its privacy mode in @BotFather (`/setprivacy` → Disable). `/check` works in groups either way.

## Dataset

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results.* Proceedings of the 2011 ACM Symposium on Document Engineering. Data from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The corpus is not included in this repository. `dataset.py` downloads it.
