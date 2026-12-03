"""Small shared contracts for the corpus, retrieval and answer API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Paper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published: str = ""
    license: str = ""
    source_url: str
    pdf_url: str = ""
    topic: str = ""
    status: str = "discovered"
    error: str | None = None
    sha256: str | None = None


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    paper_id: str
    title: str
    text: str
    section: str = ""
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_url: str
    license: str = ""

    @model_validator(mode="after")
    def check_pages(self) -> "Chunk":
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("Both PDF page bounds must be present or both absent")
        if self.page_start is not None and self.page_end is not None:
            if self.page_end < self.page_start:
                raise ValueError("PDF page bounds must be ordered")
        elif not self.section.strip():
            raise ValueError("Sources without PDF pages require a section or paragraph locator")
        return self


class ExtractionQuality(BaseModel):
    parser: str
    paper_qualification: Literal["complete", "partial"]
    warnings: list[str] = Field(default_factory=list)
    omitted_warnings: int = Field(default=0, ge=0)


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    extraction: ExtractionQuality | None = None
    reading_order: int | None = Field(default=None, ge=0)


class RetrievalResult(BaseModel):
    hits: list[SearchHit]
    trace: dict = Field(default_factory=dict)


class SupportQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, max_length=200)
    quote: str = Field(min_length=12, max_length=3000)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2500)
    citations: list[str] = Field(default_factory=list, max_length=8)
    support: list[SupportQuote] = Field(default_factory=list, max_length=8)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(pattern="^(answered|insufficient_evidence)$")
    claims: list[Claim] = Field(default_factory=list, max_length=12)
    missing_evidence: str = Field(default="", max_length=2500)
    short_answer: str = Field(default="", max_length=1500)


class AnswerResult(BaseModel):
    answer: AnswerDraft
    sources: list[SearchHit]
    query: str
    resolved_query: str
    timings: dict[str, float]
    receipt: dict
