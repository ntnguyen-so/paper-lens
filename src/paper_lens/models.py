"""Small shared contracts for the corpus, retrieval and answer API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ContentKind = Literal["text", "table", "figure_caption"]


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


class TableStructure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caption: str | None = None
    header: list[str] = Field(min_length=2)
    rows: int = Field(ge=2)
    columns: int = Field(ge=2)
    data_row_start: int = Field(ge=1)
    data_row_end: int = Field(ge=1)
    selected_columns: list[int] = Field(min_length=2)
    header_repeated: bool
    column_sliced: bool

    @model_validator(mode="after")
    def check_coordinates(self) -> "TableStructure":
        if self.data_row_end < self.data_row_start or self.data_row_end >= self.rows:
            raise ValueError("Table data-row coordinates must fit the source grid")
        if self.selected_columns != sorted(set(self.selected_columns)):
            raise ValueError("Selected table columns must be unique and ordered")
        if self.selected_columns[0] < 1 or self.selected_columns[-1] > self.columns:
            raise ValueError("Selected table columns must fit the source grid")
        return self


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)
    extraction: ExtractionQuality | None = None
    reading_order: int | None = Field(default=None, ge=0)
    content_kinds: list[ContentKind] = Field(default_factory=list)
    visual_content_interpreted: bool = True
    table_structure: TableStructure | None = None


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
