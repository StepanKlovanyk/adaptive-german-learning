"""Per-word Wiktionary extracts (kaikki.org), fetched on demand into a local untracked cache."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEWIKTIONARY = "dewiktionary"
RUWIKTIONARY = "ruwiktionary"
_BASE = {
    DEWIKTIONARY: "https://kaikki.org/dewiktionary/Deutsch/meaning",
    RUWIKTIONARY: "https://kaikki.org/ruwiktionary/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9/meaning",
}
_PAGE = {DEWIKTIONARY: "https://de.wiktionary.org/wiki/", RUWIKTIONARY: "https://ru.wiktionary.org/wiki/"}
PAUSE_SECONDS = 0.3


def extract_url(edition: str, word: str) -> str:
    quote = urllib.parse.quote
    return f"{_BASE[edition]}/{quote(word[0])}/{quote(word[:2])}/{quote(word)}.jsonl"


def page_url(edition: str, word: str) -> str:
    return _PAGE[edition] + urllib.parse.quote(word)


def fetch(edition: str, word: str, cache: Path) -> list[dict]:
    """Return the extract records of a word; an absent page is cached as an empty file."""
    path = cache / edition / f"{word}.jsonl"
    if not path.exists():
        request = urllib.request.Request(extract_url(edition, word), headers={"User-Agent": "delearn-research/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            text = ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        time.sleep(PAUSE_SECONDS)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
