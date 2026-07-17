"""FastAPI entry point for the word-alignment service."""

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from word_alignment import WordAligner


class AlignRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    source_text: str = Field(min_length=1, max_length=50_000)
    target_text: str = Field(min_length=1, max_length=50_000)
    source_language: Literal["ru", "en", "it", "de", "es"] | None = None
    target_language: Literal["ru", "en", "it", "de", "es"] | None = None


class AlignmentResponseItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    src_word: str
    target_word: str
    src_start: int = Field(ge=0)
    src_end: int = Field(ge=0)
    target_start: int = Field(ge=0)
    target_end: int = Field(ge=0)


class AlignResponse(BaseModel):
    alignments: list[AlignmentResponseItem]


@lru_cache(maxsize=1)
def get_aligner() -> WordAligner:
    """Load the large transformer model once, on the first alignment call."""
    return WordAligner()


AlignerDependency = Annotated[WordAligner, Depends(get_aligner)]

app = FastAPI(
    title="Word Alignment API",
    version="1.0.0",
    description="Word-level source/translation alignment with character offsets.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/align", response_model=AlignResponse, tags=["alignment"])
def align(request: AlignRequest, aligner: AlignerDependency) -> AlignResponse:
    try:
        items = aligner.align(
            request.source_text,
            request.target_text,
            request.source_language,
            request.target_language,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return AlignResponse(alignments=[AlignmentResponseItem.model_validate(item) for item in items])
