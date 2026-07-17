"""Language-aware sentence segmentation preserving character offsets."""

from dataclasses import dataclass

from sentencesplit import Segmenter

SUPPORTED_LANGUAGES = frozenset({"ru", "en", "it", "de", "es"})


@dataclass(frozen=True, slots=True)
class SentenceToken:
    text: str
    start: int
    end: int


def tokenize_sentences(text: str, language: str | None = None) -> list[SentenceToken]:
    """Split text without changing it and return ``[start:end]`` spans."""
    effective_language = language if language in SUPPORTED_LANGUAGES else "en"
    segmenter = Segmenter(
        language=effective_language,
        clean=False,
    )
    spans = segmenter.segment_spans(text)
    return [SentenceToken(span.sent, span.start, span.end) for span in spans if span.sent.strip()]
