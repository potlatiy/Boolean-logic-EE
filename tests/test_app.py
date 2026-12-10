"""The demo app shows exactly what the model decides, and highlights exactly what it found."""

import json
import threading
import urllib.error
import urllib.request

import pytest

import app
import dataset
from features import encode, evidence, locate
from rules import CAPS_RULE, MAIN_RULE

needs_corpus = pytest.mark.skipif(not dataset.DATA_FILE.exists(), reason="run experiment.py once to download the corpus")


def test_analysis_matches_the_rules():
    for ex in app.EXAMPLES:
        result = app.analyse(ex["text"])
        bits = encode(ex["text"])
        assert result["rules"]["main"]["spam"] == int(MAIN_RULE(bits))
        assert result["rules"]["caps"]["spam"] == int(CAPS_RULE(bits))
        assert result["bits"] == {s: int(v) for s, v in bits.items()}


def test_examples_show_every_outcome():
    outcomes = set()
    for ex in app.EXAMPLES:
        spam = app.analyse(ex["text"])["rules"]["main"]["spam"]
        outcomes.add(("T" if bool(spam) == (ex["label"] == "spam") else "F") + ("P" if spam else "N"))
    assert outcomes == {"TP", "TN", "FP", "FN"}


def test_things_to_try_give_the_listed_answers():
    items = [item for group in app.TRY_THESE for item in group["items"]]
    assert len(items) == 14
    for item in items:
        result = app.analyse(item["text"])
        assert {key: r["spam"] for key, r in result["rules"].items()} == item["spam"], item["text"]


@needs_corpus
def test_examples_are_real_corpus_lines():
    by_line = {m.index: m for m in dataset.load()}
    for ex in app.EXAMPLES:
        assert by_line[ex["line"]].text == ex["text"]
        assert by_line[ex["line"]].label == ex["label"]


def _check_spans(text):
    spans, found = locate(text), evidence(text)
    assert sorted({text[s:e].lower().replace("\x92", "'") for s, e in spans["K"]}) == found["K"]
    assert [text[s:e] for s, e in spans["L"]] == found["L"]
    assert [text[s:e] for s, e in spans["N"]] == found["N"]
    assert [text[s:e] for s, e in spans["C"]] == found["C"]
    assert [text[s:e] for s, e in spans["U"]] == found["U"]


def test_highlights_match_evidence_with_emoji():
    _check_spans("🎉 WINNER!! FREE £100 prize, txt WIN to 87121 or visit www.win.co.uk 🎉")


@needs_corpus
def test_highlights_match_evidence_on_every_message():
    for m in dataset.load():
        _check_spans(m.text)


@pytest.fixture(scope="module")
def server():
    srv = app.make_server(0, app.build_model())
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=10)


def test_server_serves_page_model_and_classifier(server):
    with urllib.request.urlopen(server + "/", timeout=10) as r:
        assert b"Boolean Spam Bot" in r.read()
    with urllib.request.urlopen(server + "/api/model", timeout=10) as r:
        model = json.load(r)
    assert len(model["rules"]["main"]["rows"]) == 16
    assert len(model["rules"]["caps"]["rows"]) == 32
    with _post(server + "/api/classify", {"text": "Txt WIN to 87121"}) as r:
        result = json.load(r)
    assert result["rules"]["main"]["spam"] == 1
    assert result["rules"]["main"]["working"] == ["1 ∧ (0 ∨ 1 ∨ 0)", "1 ∧ 1", "1"]


def test_server_rejects_empty_message(server):
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(server + "/api/classify", {"text": "   "})
    assert err.value.code == 400


@needs_corpus
def test_model_row_counts_add_up_to_the_experiment(server):
    with urllib.request.urlopen(server + "/api/model", timeout=10) as r:
        model = json.load(r)
    main = model["rules"]["main"]
    assert sum(row["spam"] + row["ham"] for row in main["rows"]) == model["dataset"]["messages"]
    tp = sum(row["spam"] for row in main["rows"] if row["out"])
    fp = sum(row["ham"] for row in main["rows"] if row["out"])
    assert (tp, fp) == (main["metrics"]["tp"], main["metrics"]["fp"])


def test_analysis_carries_the_same_reason_as_the_telegram_bot():
    import explain

    text = "URGENT! WINNER! You are our lucky winner, reply now"
    result = app.analyse(text)
    for key, rule in app.RULES.items():
        assert result["rules"][key]["reason"] == explain.plain_reason(evidence(text), rule)
        assert result["rules"][key]["reason_full"] == explain.plain_reason(evidence(text), rule, full=True)
    assert result["rules"]["main"]["reason"] != result["rules"]["caps"]["reason"]
