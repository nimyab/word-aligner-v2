"""Transport-independent word alignment orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from threading import Lock
from typing import Protocol

from .sentence_tokenization import tokenize_sentences
from .tokenization import WordToken, tokenize_words


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    src_word: str
    target_word: str
    src_start: int
    src_end: int
    target_start: int
    target_end: int


class AlignmentBackend(Protocol):
    def align_words(self, source: list[str], target: list[str]) -> list[tuple[int, int]]: ...

    def align_sentences(
        self, source: list[str], target: list[str]
    ) -> list[tuple[int, int, int, int]]: ...


class WordAligner:
    """Align each source word with one target word and preserve text offsets."""

    def __init__(
        self,
        backend: AlignmentBackend | None = None,
        max_words_per_chunk: int = 128,
    ) -> None:
        if max_words_per_chunk < 1:
            raise ValueError("max_words_per_chunk must be positive")

        if backend is None:
            from .alignment_backend import HuggingFaceAlignmentBackend

            backend = HuggingFaceAlignmentBackend()

        self._backend = backend
        self._max_words_per_chunk = max_words_per_chunk
        self._inference_lock = Lock()

    @staticmethod
    def tokenize(text: str) -> list[WordToken]:
        return tokenize_words(text)

    def _align_token_groups(
        self,
        source_tokens: list[WordToken],
        target_tokens: list[WordToken],
    ) -> list[AlignmentResult]:
        desired_chunks = max(
            ceil(len(source_tokens) / self._max_words_per_chunk),
            ceil(len(target_tokens) / self._max_words_per_chunk),
        )
        chunk_count = min(desired_chunks, len(source_tokens), len(target_tokens))
        global_pairs: list[tuple[int, int]] = []

        for chunk_index in range(chunk_count):
            source_start = chunk_index * len(source_tokens) // chunk_count
            source_end = (chunk_index + 1) * len(source_tokens) // chunk_count
            target_start = chunk_index * len(target_tokens) // chunk_count
            target_end = (chunk_index + 1) * len(target_tokens) // chunk_count

            local_pairs = self._backend.align_words(
                [token.text for token in source_tokens[source_start:source_end]],
                [token.text for token in target_tokens[target_start:target_end]],
            )
            global_pairs.extend(
                (source_start + source_index, target_start + target_index)
                for source_index, target_index in local_pairs
                if 0 <= source_index < source_end - source_start
                and 0 <= target_index < target_end - target_start
            )

        target_by_source = dict(global_pairs)
        if len(target_by_source) != len(source_tokens):
            raise RuntimeError(
                "alignment backend did not return exactly one target per source word"
            )
        results = []
        for source_index, source_token in enumerate(source_tokens):
            target_index = target_by_source.get(source_index)
            if target_index is None:
                raise RuntimeError("source word has no target alignment")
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

    @staticmethod
    def _nearest_target_sentence(
        source_index: int,
        sentence_pairs: list[tuple[int, int, int, int]],
        source_count: int,
        target_count: int,
    ) -> int:
        candidates: list[tuple[int, int]] = []
        for source_start, source_end, target_start, target_end in sentence_pairs:
            if source_index < source_start:
                candidates.append((source_start - source_index, target_start))
            elif source_index >= source_end:
                candidates.append((source_index - source_end + 1, target_end - 1))
        if candidates:
            return min(candidates)[1]
        if source_count == 1:
            return 0
        return round(source_index * (target_count - 1) / (source_count - 1))

    @staticmethod
    def _tokens_with_global_offsets(text: str, start: int, end: int) -> list[WordToken]:
        return [
            WordToken(token.text, token.start + start, token.end + start)
            for token in tokenize_words(text[start:end])
        ]

    def align(
        self,
        source_text: str,
        target_text: str,
        source_language: str | None = None,
        target_language: str | None = None,
    ) -> list[AlignmentResult]:
        source_sentences = tokenize_sentences(source_text, source_language)
        target_sentences = tokenize_sentences(target_text, target_language)
        if not source_sentences or not target_sentences:
            raise ValueError("source_text and target_text must contain words")

        # One shared model is intentionally serialized: concurrent PyTorch CPU
        # calls compete for the same cores and substantially increase latency.
        with self._inference_lock:
            sentence_pairs = self._backend.align_sentences(
                [sentence.text for sentence in source_sentences],
                [sentence.text for sentence in target_sentences],
            )
            results = []
            covered_source_sentences = [False] * len(source_sentences)
            for source_start, source_end, target_start, target_end in sentence_pairs:
                covered_source_sentences[source_start:source_end] = [True] * (
                    source_end - source_start
                )
                source_char_start = source_sentences[source_start].start
                source_char_end = source_sentences[source_end - 1].end
                target_char_start = target_sentences[target_start].start
                target_char_end = target_sentences[target_end - 1].end
                source_tokens = self._tokens_with_global_offsets(
                    source_text, source_char_start, source_char_end
                )
                target_tokens = self._tokens_with_global_offsets(
                    target_text, target_char_start, target_char_end
                )
                if source_tokens and target_tokens:
                    results.extend(self._align_token_groups(source_tokens, target_tokens))

            # Sentence DP may deliberately skip a weak source sentence. The
            # public contract is stricter: every source word must still have
            # exactly one target, so align skipped sentences to the nearest
            # target sentence while allowing target reuse.
            for source_index, is_covered in enumerate(covered_source_sentences):
                if is_covered:
                    continue
                target_index = self._nearest_target_sentence(
                    source_index,
                    sentence_pairs,
                    len(source_sentences),
                    len(target_sentences),
                )
                source_sentence = source_sentences[source_index]
                target_sentence = target_sentences[target_index]
                source_tokens = self._tokens_with_global_offsets(
                    source_text, source_sentence.start, source_sentence.end
                )
                target_tokens = self._tokens_with_global_offsets(
                    target_text, target_sentence.start, target_sentence.end
                )
                results.extend(self._align_token_groups(source_tokens, target_tokens))

        return sorted(results, key=lambda result: result.src_start)
