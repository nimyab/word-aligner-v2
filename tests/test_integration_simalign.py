import os

import pytest
import torch

from word_aligner import WordAligner

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_MODEL_TESTS") != "1",
        reason="set RUN_MODEL_TESTS=1 to download and exercise the model",
    ),
]


def test_real_model_aligns_on_cpu_and_preserves_offsets() -> None:
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()

    source = "Hello, world!"
    target = "Привет, мир!"
    aligner = WordAligner()
    result = aligner.align(source, target)

    assert result
    assert {(item.src_word, item.target_word) for item in result} == {
        ("Hello", "Привет"),
        ("world", "мир"),
    }
    assert all(source[item.src_start : item.src_end] == item.src_word for item in result)
    assert all(target[item.target_start : item.target_end] == item.target_word for item in result)
