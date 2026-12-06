"""Machine-readable corpus construction policy shared by parsing and inspection."""

from __future__ import annotations

from typing import Final

CHUNK_TARGET_TOKENS: Final = 350
EMBEDDING_INPUT_LIMIT_TOKENS: Final = 512
CHUNK_OVERLAP_TOKENS: Final = 0


def corpus_build_profile() -> dict[str, object]:
    return {
        "chunking": {
            "strategy": "section_aware",
            "target_tokens": CHUNK_TARGET_TOKENS,
            "overlap_tokens": CHUNK_OVERLAP_TOKENS,
            "embedding_input_limit_tokens": EMBEDDING_INPUT_LIMIT_TOKENS,
            "embedding_fields": ["title", "section", "text"],
            "table_split": "row_preferred",
        },
        "provenance": {
            "locator_fields": ["page", "block", "bbox"],
            "chunk_identity_inputs": [
                "paper_id",
                "pdf_sha256",
                "section",
                "source_locators",
                "text",
            ],
        },
    }
