from itertools import permutations

import pytest
import torch

from word_alignment.word_aligner import WordAligner

pytestmark = pytest.mark.integration

LANGUAGES = ("ru", "en", "it", "de", "es")

NUMBER_TEXTS = {
    "ru": "один два три",
    "en": "one two three",
    "it": "uno due tre",
    "de": "eins zwei drei",
    "es": "uno dos tres",
}

REORDERED_TEXTS = {
    "ru": [("color", "чёрная"), ("object", "кошка")],
    "en": [("color", "black"), ("object", "cat")],
    "it": [("object", "gatto"), ("color", "nero")],
    "de": [("color", "schwarze"), ("object", "Katze")],
    "es": [("object", "gato"), ("color", "negro")],
}

LANGUAGE_PAIRS = list(permutations(LANGUAGES, 2))


@pytest.fixture(scope="module")
def aligner() -> WordAligner:
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()
    return WordAligner()


@pytest.mark.parametrize(
    ("source_language", "target_language"),
    LANGUAGE_PAIRS,
    ids=[f"numbers-{source}-{target}" for source, target in LANGUAGE_PAIRS],
)
def test_aligns_numbers_for_every_language_pair(
    aligner: WordAligner,
    source_language: str,
    target_language: str,
) -> None:
    source = NUMBER_TEXTS[source_language]
    target = NUMBER_TEXTS[target_language]

    result = aligner.align(source, target)

    assert [(item.src_word, item.target_word) for item in result] == list(
        zip(source.split(), target.split(), strict=True)
    )
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)


@pytest.mark.parametrize(
    ("source_language", "target_language"),
    LANGUAGE_PAIRS,
    ids=[f"reordering-{source}-{target}" for source, target in LANGUAGE_PAIRS],
)
def test_aligns_reordered_adjective_and_noun_for_every_language_pair(
    aligner: WordAligner,
    source_language: str,
    target_language: str,
) -> None:
    source_concepts = REORDERED_TEXTS[source_language]
    target_concepts = REORDERED_TEXTS[target_language]
    source = " ".join(word for _, word in source_concepts)
    target = " ".join(word for _, word in target_concepts)
    target_by_concept = dict(target_concepts)
    expected = {
        (source_word, target_by_concept[concept]) for concept, source_word in source_concepts
    }

    result = aligner.align(source, target)

    assert {(item.src_word, item.target_word) for item in result} == expected
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)


def test_punctuation_is_excluded_and_offsets_slice_original_text(
    aligner: WordAligner,
) -> None:
    source = "One, two... three!"
    target = "Один — два, три."

    result = aligner.align(source, target)

    assert [(item.src_word, item.target_word) for item in result] == [
        ("One", "Один"),
        ("two", "два"),
        ("three", "три"),
    ]
    assert [(item.src_start, item.src_end) for item in result] == [(0, 3), (5, 8), (12, 17)]
    assert [(item.target_start, item.target_end) for item in result] == [
        (0, 4),
        (7, 10),
        (12, 15),
    ]


def test_every_source_word_gets_one_best_target_and_target_can_be_reused(
    aligner: WordAligner,
) -> None:
    source = "one one two"
    target = "один два"

    result = aligner.align(source, target, "en", "ru")

    assert [(item.src_word, item.target_word) for item in result] == [
        ("one", "один"),
        ("one", "один"),
        ("two", "два"),
    ]
    assert len(result) == len(aligner.tokenize(source))


def test_source_words_are_not_dropped_when_sentence_alignment_skips_a_sentence(
    aligner: WordAligner,
) -> None:
    source = "One. One. One. One."
    target = "Один."

    result = aligner.align(source, target, "en", "ru")

    assert [(item.src_word, item.target_word) for item in result] == [
        ("One", "Один"),
        ("One", "Один"),
        ("One", "Один"),
        ("One", "Один"),
    ]
    assert len(result) == len(aligner.tokenize(source))


@pytest.mark.parametrize(
    ("source", "target", "source_language", "target_language"),
    [
        (
            "One two. Three four.",
            "Один. Два. Три четыре.",
            "en",
            "ru",
        ),
        (
            "Один. Два. Три четыре.",
            "One two. Three four.",
            "ru",
            "en",
        ),
    ],
    ids=["one-to-two-sentences", "two-to-one-sentences"],
)
def test_aligns_split_and_merged_sentences(
    aligner: WordAligner,
    source: str,
    target: str,
    source_language: str,
    target_language: str,
) -> None:
    result = aligner.align(source, target, source_language, target_language)

    if source_language == "en":
        expected = [("One", "Один"), ("two", "Два"), ("Three", "Три"), ("four", "четыре")]
    else:
        expected = [("Один", "One"), ("Два", "two"), ("Три", "Three"), ("четыре", "four")]
    assert [(item.src_word, item.target_word) for item in result] == expected
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)


def test_sentence_alignment_keeps_words_inside_corresponding_sentences(
    aligner: WordAligner,
) -> None:
    source = "Black cat. One two three."
    target = "Чёрная кошка. Один два три."

    result = aligner.align(source, target, "en", "ru")

    assert [(item.src_word, item.target_word) for item in result] == [
        ("Black", "Чёрная"),
        ("cat", "кошка"),
        ("One", "Один"),
        ("two", "два"),
        ("three", "три"),
    ]


@pytest.mark.parametrize(
    ("source", "target", "source_language", "target_language", "expected"),
    [
        (
            "One two three. Four five.",
            "Один. Два. Три. Четыре пять.",
            "en",
            "ru",
            [("One", "Один"), ("two", "Два"), ("three", "Три"),
             ("Four", "Четыре"), ("five", "пять")],
        ),
        (
            "Один. Два. Три. Четыре пять.",
            "One two three. Four five.",
            "ru",
            "en",
            [("Один", "One"), ("Два", "two"), ("Три", "three"),
             ("Четыре", "Four"), ("пять", "five")],
        ),
        (
            "One two. Three four.",
            "Один. Два три четыре.",
            "en",
            "ru",
            [("One", "Один"), ("two", "Два"),
             ("Three", "три"), ("four", "четыре")],
        ),
    ],
    ids=["one-to-three-sentences", "three-to-one-sentences", "two-to-two-sentences"],
)
def test_aligns_larger_sentence_groups(
    aligner: WordAligner,
    source: str,
    target: str,
    source_language: str,
    target_language: str,
    expected: list[tuple[str, str]],
) -> None:
    result = aligner.align(source, target, source_language, target_language)

    assert [(item.src_word, item.target_word) for item in result] == expected
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)
