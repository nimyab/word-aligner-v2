"""Word-level alignment independent from the transport layer."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import ceil
from threading import Lock
from typing import Protocol

# A word may contain an internal apostrophe or hyphen, but punctuation around a
# word is deliberately excluded. Python's Unicode-aware ``\w`` makes this work
# for Latin, Cyrillic and other alphabetic scripts without a language-specific
# tokenizer. Underscores are not considered parts of words.
WORD_RE = re.compile(r"[^\W_]+(?:[’'‐‑-][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class WordToken:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    src_word: str
    target_word: str
    src_start: int
    src_end: int
    target_start: int
    target_end: int


class AlignmentBackend(Protocol):
    def get_word_aligns(
        self, source: list[str], target: list[str]
    ) -> Mapping[str, Iterable[tuple[int, int]]]: ...


class WordAligner:
    """Align source words to at most one target word using SimAlign.

    Maximum-weight matching is preferred because it chooses links globally and
    avoids assigning many source words to the same tempting target. ``itermax``
    and then a forward link fill words omitted by that one-to-one matching. If a method yields
    several target candidates, normalized token position is only used as a
    deterministic tie-breaker; unlike character offsets, it is comparable
    between two different strings.
    """

    def __init__(
        self,
        backend: AlignmentBackend | None = None,
        max_words_per_chunk: int = 128,
    ) -> None:
        if max_words_per_chunk < 1:
            raise ValueError("max_words_per_chunk must be positive")

        if backend is None:
            from simalign import SentenceAligner

            backend = SentenceAligner(matching_methods="mif")

        self._backend = backend
        self._max_words_per_chunk = max_words_per_chunk
        # Hugging Face/PyTorch inference through one shared model should not be
        # entered concurrently by multiple request worker threads.
        self._inference_lock = Lock()

    @staticmethod
    def tokenize(text: str) -> list[WordToken]:
        return [
            WordToken(match.group(0), match.start(), match.end())
            for match in WORD_RE.finditer(text)
        ]

    @staticmethod
    def _pick_target(
        source_index: int,
        candidates: Iterable[int],
        source_count: int,
        target_count: int,
    ) -> int | None:
        valid = {index for index in candidates if 0 <= index < target_count}
        if not valid:
            return None

        source_position = (source_index + 0.5) / source_count
        return min(
            valid,
            key=lambda index: (
                abs(source_position - (index + 0.5) / target_count),
                index,
            ),
        )

    def align(self, source_text: str, target_text: str) -> list[AlignmentResult]:
        source_tokens = self.tokenize(source_text)
        target_tokens = self.tokenize(target_text)

        if not source_tokens or not target_tokens:
            raise ValueError("source_text and target_text must contain words")

        desired_chunk_count = max(
            ceil(len(source_tokens) / self._max_words_per_chunk),
            ceil(len(target_tokens) / self._max_words_per_chunk),
        )
        chunk_count = min(desired_chunk_count, len(source_tokens), len(target_tokens))
        by_method: dict[str, dict[int, list[int]]] = {}
        # SimAlign silently truncates transformer inputs. Proportional chunks
        # keep normal translated text under the model limit while preserving
        # global word indexes and bounded similarity matrices.
        with self._inference_lock:
            for chunk_index in range(chunk_count):
                source_start = chunk_index * len(source_tokens) // chunk_count
                source_end = (chunk_index + 1) * len(source_tokens) // chunk_count
                target_start = chunk_index * len(target_tokens) // chunk_count
                target_end = (chunk_index + 1) * len(target_tokens) // chunk_count

                raw_alignments = self._backend.get_word_aligns(
                    [token.text for token in source_tokens[source_start:source_end]],
                    [token.text for token in target_tokens[target_start:target_end]],
                )
                for method, pairs in raw_alignments.items():
                    source_candidates = by_method.setdefault(method, {})
                    for local_source_index, local_target_index in pairs:
                        if (
                            0 <= local_source_index < source_end - source_start
                            and 0 <= local_target_index < target_end - target_start
                        ):
                            source_candidates.setdefault(
                                source_start + local_source_index, []
                            ).append(target_start + local_target_index)

        results: list[AlignmentResult] = []
        for source_index, source_token in enumerate(source_tokens):
            target_index = None
            for method in ("mwmf", "itermax", "fwd"):
                target_index = self._pick_target(
                    source_index,
                    by_method.get(method, {}).get(source_index, ()),
                    len(source_tokens),
                    len(target_tokens),
                )
                if target_index is not None:
                    break

            if target_index is None:
                continue

            target_token = target_tokens[target_index]
            results.append(
                AlignmentResult(
                    src_word=source_token.text,
                    target_word=target_token.text,
                    src_start=source_token.start,
                    src_end=source_token.end,
                    target_start=target_token.start,
                    target_end=target_token.end,
                )
            )

        return results
