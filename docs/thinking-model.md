# The thinking model of the Boolean bot

For this bot, "thinking" is a fixed process in three stages: **perception**, **reasoning** and **action**. A message comes in, it is reduced to four truth values, one Boolean expression is evaluated, and the result is the verdict. Nothing else happens. The bot keeps no memory between messages, does not learn, and cannot weigh evidence. Figure 2 shows the whole model as a logic circuit.

![Figure 2. The bot's thinking model as a logic circuit](../results/logic_circuit.png)

All numbers below come from running the bot on the 5,574 messages of the UCI SMS Spam Collection (`python experiment.py`; full tables in [results/report.md](../results/report.md)). The code is [ee_bot.py](../ee_bot.py).

## 1. Perception: the world as four bits

The bot cannot read. It can only ask four yes/no questions, and each answer is a proposition with a truth value of 1 or 0:

| Var | Proposition | Example of evidence |
|---|---|---|
| K | the message contains a spam keyword | free, win, prize, claim, txt |
| L | the message contains a web link | www.dbuk.net, getzed.co.uk |
| N | the message contains a run of 5+ digits | 87121, 09061701461 |
| C | the message contains a price or currency | £900, 150p, 6GBP, per week |

After perception a message is no longer text. It is a point (K, L, N, C) in the set {0, 1}⁴. That set has only 2⁴ = **16 elements**, so the bot has exactly 16 possible "states of mind", one for each row of the truth table. Any two messages that land in the same row look identical to the bot, however different they are to a human. Word order, tone and context are not lost later: they are never perceived at all.

This compression is extreme. **4,645 of the 5,574 messages (83.3%) land in row 1 (0, 0, 0, 0).** To the bot, a love letter, a shopping list and a joke are the same object: "nothing suspicious".

## 2. Reasoning: two kinds of evidence must agree

The whole reasoning step is one compound proposition:

```python
def is_spam(k, l, n, c):
    return k and (l or n or c)          # Spam = K ∧ (L ∨ N ∨ C)
```

In words, a message is spam when it **sounds like spam** (K) **and** it **wants something from the reader**: a click (L), a call or text to a number (N), or a payment (C). The two connectives play different roles.

- **OR (∨) pools alternatives.** L, N and C are three ways of carrying the same thing, a *payload*. Any one of them is enough.
- **AND (∧) demands agreement.** Vocabulary alone is not enough, and a payload alone is not enough. Both independent kinds of evidence must be present.

The rule was first written as (K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C): "a keyword with a link, or a keyword with a number, or a keyword with a price". The distributive law factors out the common K, exactly as x is factored out of xa + xb + xc:

(K ∧ L) ∨ (K ∧ N) ∨ (K ∧ C) = K ∧ (L ∨ N ∨ C)

Both forms make the same decision on all 16 inputs (proved by exhaustion in `tests/test_rules.py`), but the factored form needs one AND instead of three. That is why Figure 2 needs only two gates.

### The truth table, filled with real messages

Each row below is one state of mind. The last two columns count how many real messages put the bot in that state.

| Row | K | L | N | C | Spam = K ∧ (L ∨ N ∨ C) | Ham messages | Spam messages |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 | 0 | 4,610 | 35 |
| 2 | 0 | 0 | 0 | 1 | 0 | 23 | 8 |
| 3 | 0 | 0 | 1 | 0 | 0 | 3 | 50 |
| 4 | 0 | 0 | 1 | 1 | 0 | 0 | 44 |
| 5 | 0 | 1 | 0 | 0 | 0 | 10 | 8 |
| 6 | 0 | 1 | 0 | 1 | 0 | 0 | 4 |
| 7 | 0 | 1 | 1 | 0 | 0 | 0 | 15 |
| 8 | 0 | 1 | 1 | 1 | 0 | 0 | 4 |
| 9 | 1 | 0 | 0 | 0 | 0 | 176 | 45 |
| 10 | 1 | 0 | 0 | 1 | **1** | 1 | 33 |
| 11 | 1 | 0 | 1 | 0 | **1** | 0 | 135 |
| 12 | 1 | 0 | 1 | 1 | **1** | 0 | 258 |
| 13 | 1 | 1 | 0 | 0 | **1** | 4 | 19 |
| 14 | 1 | 1 | 0 | 1 | **1** | 0 | 10 |
| 15 | 1 | 1 | 1 | 0 | **1** | 0 | 28 |
| 16 | 1 | 1 | 1 | 1 | **1** | 0 | 51 |

The rule fires on 7 of the 16 rows: exactly when K = 1 and at least one of L, N, C is 1. Reading down the columns gives the experiment's outcomes directly. The spam in rows 10–16 is caught (534 messages, TP). The ham in those rows is wrongly flagged (5, FP). The spam in rows 1–9 is missed (213, FN). The ham in rows 1–9 is correctly passed (4,822, TN).

## 3. Action: verdicts that can be traced

The verdict is the value of the expression, and the bot replies with its working. Five real messages from the corpus show every kind of outcome:

| Line | Message (shortened) | K L N C | Working | Verdict | Truth |
|---|---|---|---|---|---|
| 9 | "WINNER!! … selected to receive a £900 prize reward! To claim call 09061701461" | 1 0 1 1 | 1 ∧ (0 ∨ 1 ∨ 1) = 1 ∧ 1 = 1 | spam | spam (TP) |
| 1 | "Go until jurong point, crazy.. Available only in bugis …" | 0 0 0 0 | 0 ∧ (0 ∨ 0 ∨ 0) = 0 ∧ 0 = 0 | not spam | ham (TN) |
| 660 | "It doesnt make sense to take it there unless its free. … wikipedia.com" | 1 1 0 0 | 1 ∧ (1 ∨ 0 ∨ 0) = 1 ∧ 1 = 1 | spam | ham (FP) |
| 160 | "Customer service annoncement. … Please call 07046744435 now" | 0 0 1 0 | 0 ∧ (0 ∨ 1 ∨ 0) = 0 ∧ 1 = 0 | not spam | spam (FN) |
| 228 | "… 2 find out free, txt HORO followed by ur star sign" | 1 0 0 0 | 1 ∧ (0 ∨ 0 ∨ 0) = 1 ∧ 0 = 0 | not spam | spam (FN) |

Two properties follow directly from the model.

- **Deterministic.** The same message always gives the same bits, so it always gets the same verdict.
- **Transparent.** Every verdict can be traced back to the exact words that set each bit and to one row of the truth table. When the bot is wrong, it is clear *why*. Message 660 used "free" innocently next to a link. Message 160 is spam that avoids every keyword. Message 228 has spam vocabulary but asks for a reply with no number, link or price.

## 4. Where the thinking model breaks

The truth-table counts show exactly where the reasoning succeeds and where it fails.

1. **The AND gate is strict, which gives high precision and lower recall.** Only 5 of the 539 messages the bot flags are ham (precision 99.1%), but it misses 213 of the 747 spam messages (recall 71.5%). Requiring two kinds of evidence makes false alarms rare and misses common.
2. **Most misses come from the keyword gate.** 168 of the 213 missed spam messages (79%) have K = 0. In 113 of them the bot *does* see a long number (rows 3, 4, 7, 8), and those four rows contain only 3 ham messages. The evidence was there, but the AND gate blocked it because the vocabulary test failed. Spammers who avoid the obvious words get through.
3. **The rule is only as good as the person who wrote it.** The table shows that N on its own (Spam = N) would have done better on every measure: 97.0% accuracy, 99.5% precision, 78.3% recall. Switching to it now, however, would mean choosing the rule *after* seeing the test results, which overfits the rule to this one dataset. The honest conclusion is narrower. A Boolean model cannot discover which evidence matters. A human must, and a human's choice can be wrong.
4. **Changing the circuit moves errors from one set to the other.** Adding a "shouty capitals" input U to the OR gate (K ∧ (L ∨ N ∨ C ∨ U)) catches 19 more spam messages, but also flags 19 more ham messages (TP 534 → 553, FP 5 → 24). Recall rises to 74.0% and precision falls to 95.8%. Because adding a term to an OR can only turn 0s into 1s, the new rule's set of predictions is a superset of the old one's: P_main ⊆ P_caps.
5. **There is no "probably".** The output is 0 or 1. A message that only *slightly* resembles spam and one that matches every signal get the same verdict, and the bot cannot express doubt or ask for a second opinion.

## 5. Comparison with a statistical spam filter

| | Boolean bot | Statistical filter (e.g. naive Bayes) |
|---|---|---|
| What it perceives | 4 bits chosen by a human | thousands of word features |
| How it decides | a fixed Boolean expression | weighted evidence combined into a probability |
| What it outputs | 0 or 1 | a probability between 0 and 1 |
| Where its knowledge comes from | the rule's author | learned from labelled examples |
| Explaining a verdict | exact: these bits, this row | approximate: these words carried the most weight |
| Checking every case | possible: 16 rows | impossible: too many input combinations |

Even the statistical filter ends with a Boolean step. Its final decision is the proposition "probability ≥ threshold", which is either true or false. Boolean logic does not compete with the continuous model. It sits underneath it, as the last gate every decision passes through.

## 6. Summary

The bot's thinking model is **perceive → reason → act**, and in each stage the mathematics fixes both what it can do and what it cannot.

- **Perception** reduces every message to one of 16 states, so most of the message is invisible.
- **Reasoning** is one compound proposition: OR pools alternative payloads, and AND demands agreement with the vocabulary. The rule can be proved correct by checking all 16 rows.
- **Action** is deterministic and fully explainable, but it is binary. The model cannot express uncertainty, and it cannot improve its own rule.

On real data, this model agrees with human labels on 96.1% of messages. Its errors are not random. They fall in exactly the rows of the truth table that the rule's structure predicts.
