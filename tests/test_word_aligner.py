from collections.abc import Iterable, Mapping

from word_aligner import WordAligner


class FakeBackend:
    def __init__(self, result: Mapping[str, Iterable[tuple[int, int]]]) -> None:
        self.result = result

    def get_word_aligns(
        self, source: list[str], target: list[str]
    ) -> Mapping[str, Iterable[tuple[int, int]]]:
        return self.result


def test_tokenize_returns_only_words_and_exact_offsets() -> None:
    text = "  Tom's well-known word… Привет, мир! 42_раза pattern—restless"

    tokens = WordAligner.tokenize(text)

    assert [token.text for token in tokens] == [
        "Tom's",
        "well-known",
        "word",
        "Привет",
        "мир",
        "42",
        "раза",
        "pattern",
        "restless",
    ]
    assert [(token.start, token.end) for token in tokens] == [
        (2, 7),
        (8, 18),
        (19, 23),
        (25, 31),
        (33, 36),
        (38, 40),
        (41, 45),
        (46, 53),
        (54, 62),
    ]
    assert all(text[token.start : token.end] == token.text for token in tokens)


def test_itermax_has_priority_and_forward_fills_missing_words() -> None:
    backend = FakeBackend(
        {
            "itermax": {(0, 1), (0, 0), (2, 2)},
            "fwd": {(0, 2), (1, 1), (2, 0)},
        }
    )
    aligner = WordAligner(backend)

    result = aligner.align("one two three", "раз два три")

    assert [(item.src_word, item.target_word) for item in result] == [
        ("one", "раз"),
        ("two", "два"),
        ("three", "три"),
    ]
    assert [(item.src_start, item.src_end) for item in result] == [
        (0, 3),
        (4, 7),
        (8, 13),
    ]


def test_maximum_weight_matching_has_priority() -> None:
    aligner = WordAligner(
        FakeBackend(
            {
                "mwmf": {(0, 0), (1, 1)},
                "itermax": {(0, 1), (1, 1)},
                "fwd": {(0, 1), (1, 1)},
            }
        )
    )

    result = aligner.align("Hello world", "Привет мир")

    assert [(item.src_word, item.target_word) for item in result] == [
        ("Hello", "Привет"),
        ("world", "мир"),
    ]


def test_empty_or_punctuation_only_text_is_rejected() -> None:
    aligner = WordAligner(FakeBackend({}))

    for source, target in (("", "word"), ("...", "слово"), ("word", "— !")):
        try:
            aligner.align(source, target)
        except ValueError as error:
            assert "must contain words" in str(error)
        else:
            raise AssertionError("ValueError was not raised")


def test_long_input_is_chunked_without_losing_global_offsets() -> None:
    class DiagonalBackend:
        def __init__(self) -> None:
            self.call_sizes: list[tuple[int, int]] = []

        def get_word_aligns(
            self, source: list[str], target: list[str]
        ) -> dict[str, set[tuple[int, int]]]:
            self.call_sizes.append((len(source), len(target)))
            return {"itermax": {(index, index) for index in range(len(source))}}

    backend = DiagonalBackend()
    aligner = WordAligner(backend, max_words_per_chunk=2)
    source = "one two three four five six"
    target = "один два три четыре пять шесть"

    result = aligner.align(source, target)

    assert backend.call_sizes == [(2, 2), (2, 2), (2, 2)]
    assert [item.src_word for item in result] == source.split()
    assert [item.target_word for item in result] == target.split()
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)
