"""Unicode-aware word tokenization with character offsets."""

from dataclasses import dataclass

import regex

# Letters with combining marks and digits form a word. Apostrophes and actual
# hyphens may occur inside it; dashes such as — remain word separators.
WORD_RE = regex.compile(
    r"(?:\p{L}[\p{L}\p{M}\p{N}]*|\p{N}+)"
    r"(?:['’‐‑-](?:\p{L}[\p{L}\p{M}\p{N}]*|\p{N}+))*"
)


@dataclass(frozen=True, slots=True)
class WordToken:
    text: str
    start: int
    end: int


def tokenize_words(text: str) -> list[WordToken]:
    """Return words and Python-compatible ``[start:end]`` offsets."""
    return [
        WordToken(match.group(0), match.start(), match.end()) for match in WORD_RE.finditer(text)
    ]
