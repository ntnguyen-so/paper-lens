"""Small shared contracts for the corpus, retrieval and answer API."""

from pydantic import BaseModel, ConfigDict, Field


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
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    source_url: str
    license: str = ""


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    hits: list[SearchHit]
    trace: dict = Field(default_factory=dict)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2500)
    citations: list[str] = Field(default_factory=list, max_length=8)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(pattern="^(answered|insufficient_evidence)$")
    claims: list[Claim] = Field(default_factory=list, max_length=12)
    missing_evidence: str = Field(default="", max_length=2500)


class AnswerResult(BaseModel):
    answer: AnswerDraft
    sources: list[SearchHit]
    query: str
    resolved_query: str
    timings: dict[str, float]
    receipt: dict
