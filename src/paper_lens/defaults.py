"""Typed defaults shared by shipped application and qualification tooling."""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

RetrievalMode = Literal["lexical", "bm25", "dense", "hybrid", "rerank"]
Pipeline = Literal["flat", "adaptive"]


class ContextPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    unscoped_passage_limit: int = Field(default=8, ge=1)
    selected_paper_passage_limit: int = Field(default=16, ge=1)
    maximum_passage_limit: int = Field(default=32, ge=1)
    payload_byte_limit: int = Field(default=32_000, ge=1)
    adaptive_candidate_limit: int = Field(default=50, ge=1)

    def evidence_limit(self, paper_ids: list[str] | None) -> int:
        if not paper_ids:
            return self.unscoped_passage_limit
        return min(
            self.maximum_passage_limit,
            self.selected_paper_passage_limit * len(set(paper_ids)),
        )


class ProductionDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: RetrievalMode = "dense"
    model: str = "gpt-6.1-sol"
    review_model: str = "claude-haiku-5.5"
    pipeline: Pipeline = "adaptive"
    context_policy: ContextPolicy = Field(default_factory=ContextPolicy)
    review_enabled: bool = True
    repair_enabled: bool = True
    max_history_turns: int = Field(default=4, ge=0)
    max_selected_papers: int = Field(default=10, ge=1)
    max_inference_calls: int = Field(default=4, ge=1)
    request_budget_seconds: int = Field(default=110, ge=1)

    def protocol_material_settings(self) -> dict[str, object]:
        return self.model_dump(mode="json")


SHIPPED_DEFAULTS: Final[ProductionDefaults] = ProductionDefaults()
