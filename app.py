"""Local demo app: chat with the Boolean spam bot and watch it think.

    python app.py                       opens http://127.0.0.1:8000 in your browser
    python app.py --port 8080 --no-browser

It uses exactly the same code as the experiment (features.py and rules.py), so
every verdict the app shows is the verdict the experiment measured. No
internet or Telegram token is needed once the dataset has been downloaded.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import dataset
from experiment import evaluate
from features import FEATURES, SPAM_KEYWORDS, encode, evidence, locate
from rules import CAPS_RULE, MAIN_RULE, row_number, show_working, truth_table

PAGE = Path(__file__).resolve().parent / "app" / "index.html"
MAX_TEXT = 2000
MAX_BODY = 20_000
RULES = {"main": MAIN_RULE, "caps": CAPS_RULE}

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


def analyse(text: str) -> dict:
    """Everything the page needs to show how the bot thinks about one message."""
    found = evidence(text)
    bits = {symbol: bool(items) for symbol, items in found.items()}
    result = {
        "text": text,
        "bits": {symbol: int(value) for symbol, value in bits.items()},
        "evidence": found,
        "spans": {symbol: [list(span) for span in spans] for symbol, spans in locate(text).items()},
        "rules": {},
    }
    for key, rule in RULES.items():
        result["rules"][key] = {
            "or": int(any(bits[s] for s in rule.payload)),
            "spam": int(rule(bits)),
            "working": show_working(rule, bits),
            "row": row_number(rule, bits),
        }
    return result


def build_model() -> dict:
    """The rules, their truth tables and (if the corpus is available) the experiment results."""
    model = {
        "features": {s: {"question": f.question} for s, f in FEATURES.items()},
        "keywords": sorted(SPAM_KEYWORDS),
        "examples": EXAMPLES,
        "try": TRY_THESE,
        "dataset": None,
        "rules": {},
    }
    try:
        messages = dataset.load()
    except Exception as exc:  # no internet on first run, etc.
        print(f"Could not load the dataset ({exc}). The app will run without experiment results.")
        messages = None

    bits = {m.index: encode(m.text) for m in messages} if messages else {}
    if messages:
        model["dataset"] = {
            "messages": len(messages),
            "spam": sum(m.is_spam for m in messages),
            "ham": sum(not m.is_spam for m in messages),
        }

    for key, rule in RULES.items():
        rows = [
            {"row": i, "bits": {s: int(b[s]) for s in rule.inputs}, "out": int(out), "spam": 0, "ham": 0}
            for i, (b, out) in enumerate(truth_table(rule), start=1)
        ]
        entry = {
            "name": rule.name,
            "formula": rule.formula,
            "inputs": list(rule.inputs),
            "payload": list(rule.payload),
            "rows": rows,
        }
        if messages:
            for m in messages:
                rows[row_number(rule, bits[m.index]) - 1]["spam" if m.is_spam else "ham"] += 1
            outcome, sets = evaluate(messages, bits, rule)
            entry["metrics"] = outcome.as_dict()
            entry["fn_without_keyword"] = sum(1 for i in sets["FN"] if not bits[i]["K"])
            entry["fn_without_keyword_with_number"] = sum(
                1 for i in sets["FN"] if not bits[i]["K"] and bits[i]["N"])
        model["rules"][key] = entry
    return model


class Handler(BaseHTTPRequestHandler):
    model: dict = {}

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/model":
            self._json(self.model)
        else:
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/api/classify":
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self._json({"error": "Message too long."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            text = str(json.loads(self.rfile.read(length)).get("text", ""))[:MAX_TEXT]
        except (ValueError, AttributeError):
            self._json({"error": "Send JSON like {\"text\": \"...\"}."}, HTTPStatus.BAD_REQUEST)
            return
        if not text.strip():
            self._json({"error": "The message is empty."}, HTTPStatus.BAD_REQUEST)
            return
        self._json(analyse(text))

    def log_message(self, format, *args) -> None:
        pass  # keep the terminal quiet during a presentation


def make_server(port: int, model: dict) -> ThreadingHTTPServer:
    Handler.model = model
    last_error = None
    for candidate in (range(port, port + 10) if port else [0]):
        try:
            return ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
        except OSError as exc:  # port already in use
            last_error = exc
    raise SystemExit(f"Could not find a free port from {port}: {last_error}")


def exit_with_parent() -> None:
    """Stop when the process that started us goes away (used by the Mac app, see macapp/)."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the Boolean spam bot and watch it think.")
    parser.add_argument("--port", type=int, default=8000, help="0 picks any free port")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    parser.add_argument("--watch-parent", action="store_true", help="stop when the program that started this one quits")
    args = parser.parse_args()
    if args.watch_parent:
        exit_with_parent()

    print("Loading the rules and the 5,574 test messages ...")
    server = make_server(args.port, build_model())
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"\nBoolean spam bot demo is running at {url}\nPress Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
