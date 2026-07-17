from fastapi.testclient import TestClient

from main import app, get_aligner
from word_aligner import WordAligner


class FakeBackend:
    def get_word_aligns(
        self, source: list[str], target: list[str]
    ) -> dict[str, set[tuple[int, int]]]:
        return {"itermax": {(0, 0), (1, 1)}, "fwd": set()}


def fake_aligner() -> WordAligner:
    return WordAligner(FakeBackend())


app.dependency_overrides[get_aligner] = fake_aligner
client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_align() -> None:
    response = client.post(
        "/v1/align",
        json={"source_text": "Hello, world!", "target_text": "Привет, мир!"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "alignments": [
            {
                "src_word": "Hello",
                "target_word": "Привет",
                "src_start": 0,
                "src_end": 5,
                "target_start": 0,
                "target_end": 6,
            },
            {
                "src_word": "world",
                "target_word": "мир",
                "src_start": 7,
                "src_end": 12,
                "target_start": 8,
                "target_end": 11,
            },
        ]
    }


def test_align_rejects_text_without_words() -> None:
    response = client.post("/v1/align", json={"source_text": "...", "target_text": "слово"})

    assert response.status_code == 422
