from paper_lens.models import Chunk, SearchHit, TableStructure
from paper_lens.table_ops import evaluate_table_predicates


def table_hit(identifier, start, end, rows):
    header = [
        "retriever",
        "k",
        "prompt version",
        "generation model",
        "hallucinated",
    ]
    return SearchHit(
        chunk=Chunk(
            id=identifier,
            paper_id="paper",
            title="RAG study",
            section="Results",
            page_start=7,
            page_end=7,
            source_url="https://example.org/paper",
            text="\n".join(
                [
                    "Table 1: RAG results",
                    " | ".join(header),
                    *[" | ".join(row) for row in rows],
                ]
            ),
        ),
        score=1,
        content_kinds=["table"],
        table_structure=TableStructure(
            caption="Table 1: RAG results",
            header=header,
            rows=5,
            columns=5,
            data_row_start=start,
            data_row_end=end,
            selected_columns=[1, 2, 3, 4, 5],
            header_repeated=start > 1,
            column_sliced=False,
        ),
    )


def test_minimum_table_predicate_uses_complete_grid_and_explicit_row_filter():
    hits = [
        table_hit(
            "first",
            1,
            2,
            [
                ["tfidf", "2", "long", "gpt-3.5", "0.04"],
                ["tfidf", "4", "long + CoT", "gpt-4o", "0.02"],
            ],
        ),
        table_hit(
            "second",
            3,
            4,
            [
                ["faiss", "2", "long", "gpt-3.5", "0.03"],
                ["faiss", "4", "short", "gpt-4o", "0.01"],
            ],
        ),
    ]
    result = evaluate_table_predicates(
        "Which TF-IDF prompt and model has the lowest hallucinated score?",
        hits,
    )
    assert result == [
        {
            "operation": "minimum",
            "paper_id": "paper",
            "page": 7,
            "caption": "Table 1: RAG results",
            "target_column": "hallucinated",
            "filters": {"retriever": ["tfidf"]},
            "rows_considered": 2,
            "result_value": "0.02",
            "result_rows": [
                {
                    "source_data_row": 2,
                    "chunk_id": "first",
                    "cells": {
                        "retriever": "tfidf",
                        "k": "4",
                        "prompt version": "long + CoT",
                        "generation model": "gpt-4o",
                        "hallucinated": "0.02",
                    },
                }
            ],
        }
    ]


def test_table_predicate_refuses_incomplete_table():
    hits = [
        table_hit(
            "first",
            1,
            2,
            [
                ["tfidf", "2", "long", "gpt-3.5", "0.04"],
                ["tfidf", "4", "long + CoT", "gpt-4o", "0.02"],
            ],
        )
    ]
    assert (
        evaluate_table_predicates(
            "Which row has the lowest hallucinated score?",
            hits,
        )
        == []
    )
