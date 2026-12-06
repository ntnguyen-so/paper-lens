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
            "table_split": "standalone_caption_header_repeated_row_aligned",
            "figure_handling": "caption_only_visual_content_uninterpreted",
        },
        "provenance": {
            "locator_fields": ["page", "block", "bbox"],
            "table_locator_fields": [
                "caption",
                "rows",
                "columns",
                "table_data_row_start",
                "table_data_row_end",
                "table_selected_columns",
                "table_header_repeated",
                "table_column_sliced",
            ],
            "chunk_identity_inputs": [
                "paper_id",
                "pdf_sha256",
                "section",
                "source_locators",
                "text",
            ],
        },
    }
