"""Download and load the UCI SMS Spam Collection (Almeida & Gómez Hidalgo, 2011).

The corpus is downloaded from the UCI Machine Learning Repository the first
time it is needed and kept in data/. Its SHA-256 checksum is checked so that
every run of the experiment uses exactly the same 5,574 messages.
"""

from __future__ import annotations

import hashlib
import io
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
FILE_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FILE = DATA_DIR / "SMSSpamCollection"


@dataclass(frozen=True)
class Message:
    index: int     # line number in the corpus, starting at 1
    label: str     # "spam" or "ham", assigned by a human
    text: str

    @property
    def is_spam(self) -> bool:
        return self.label == "spam"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ssl_context() -> ssl.SSLContext:
    # The python.org installer for macOS ships without root certificates;
    # certifi (installed with python-telegram-bot) provides them.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download() -> Path:
    """Fetch the corpus from UCI (only if it is not already in data/)."""
    if DATA_FILE.exists() and _sha256(DATA_FILE.read_bytes()) == FILE_SHA256:
        return DATA_FILE

    print(f"Downloading the SMS Spam Collection from {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL, timeout=60, context=_ssl_context()) as response:
        archive = response.read()
    if _sha256(archive) != ZIP_SHA256:
        raise RuntimeError("The downloaded archive does not match the expected checksum.")

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        content = zf.read("SMSSpamCollection")
    if _sha256(content) != FILE_SHA256:
        raise RuntimeError("SMSSpamCollection does not match the expected checksum.")

    DATA_DIR.mkdir(exist_ok=True)
    DATA_FILE.write_bytes(content)
    return DATA_FILE


def load() -> list[Message]:
    """All messages in corpus order. Each line of the file is 'label<TAB>text'."""
    path = download()
    messages = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        label, text = line.split("\t", 1)
        messages.append(Message(number, label, text))
    return messages
