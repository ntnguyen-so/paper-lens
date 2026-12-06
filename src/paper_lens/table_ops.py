"""Deterministic predicates over qualified table cells."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .models import SearchHit

_NUMBER = re.compile(r"[-+]?(?:\d+(?:,\d{3})*|\d*\.\d+)(?:[eE][-+]?\d+)?%?")


def _compact(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _number(value: str) -> float | None:
    cleaned = value.strip().rstrip("*†‡§")
    if not _NUMBER.fullmatch(cleaned):
        return None
    percent = cleaned.endswith("%")
    parsed = float(cleaned.rstrip("%").replace(",", ""))
    return parsed / 100 if percent else parsed


def _identity(hit: SearchHit) -> tuple | None:
    table = hit.table_structure
    if table is None:
        return None
    return (
        hit.chunk.paper_id,
        hit.chunk.page_start,
        table.caption,
        tuple(table.header),
        table.rows,
        table.columns,
    )


def _local_rows(hit: SearchHit) -> list[tuple[int, dict[int, str]]]:
    table = hit.table_structure
    if table is None:
        return []
    selected = table.selected_columns
    expected_header = [table.header[column - 1] for column in selected]
    lines = hit.chunk.text.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if [_compact(cell) for cell in line.split(" | ")]
            == [_compact(cell) for cell in expected_header]
        ),
        None,
    )
    if header_index is None:
        return []
    rows = []
    for offset, line in enumerate(lines[header_index + 1 :]):
        cells = line.split(" | ")
        if len(cells) != len(selected):
            return []
        source_row = table.data_row_start + offset
        if source_row > table.data_row_end:
            return []
        rows.append((source_row, dict(zip(selected, cells, strict=True))))
    if not rows or rows[-1][0] != table.data_row_end:
        return []
    return rows


def _explicit_filters(
    question: str,
    rows: dict[int, dict[int, str]],
    target_column: int,
) -> dict[int, set[str]]:
    compact_question = _compact(question)
    filters: dict[int, set[str]] = defaultdict(set)
    for cells in rows.values():
        for column, value in cells.items():
            if column == target_column:
                continue
            normalized = _compact(value)
            if not normalized:
                continue
            if _number(value) is not None:
                if re.search(rf"(?<!\d){re.escape(value.strip())}(?!\d)", question):
                    filters[column].add(normalized)
            elif len(normalized) >= 2 and normalized in compact_question:
                filters[column].add(normalized)
    return dict(filters)


def evaluate_table_predicates(question: str, hits: list[SearchHit]) -> list[dict[str, Any]]:
    operation = (
        "minimum"
        if re.search(r"\b(lowest|minimum|smallest|min)\b", question, re.I)
        else "maximum"
        if re.search(r"\b(highest|maximum|largest|max)\b", question, re.I)
        else None
    )
    if operation is None:
        return []
    grouped: dict[tuple, list[SearchHit]] = defaultdict(list)
    for hit in hits:
        identity = _identity(hit)
        if identity is not None:
            grouped[identity].append(hit)
    computations = []
    compact_question = _compact(question)
    for identity, table_hits in grouped.items():
        table = table_hits[0].table_structure
        if table is None:
            continue
        rows: dict[int, dict[int, str]] = defaultdict(dict)
        sources: dict[tuple[int, int], str] = {}
        for hit in table_hits:
            for row_number, cells in _local_rows(hit):
                rows[row_number].update(cells)
                for column in cells:
                    sources[(row_number, column)] = hit.chunk.id
        if set(rows) != set(range(1, table.rows)):
            continue
        if any(set(cells) != set(range(1, table.columns + 1)) for cells in rows.values()):
            continue
        header_matches = [
            (len(_compact(header)), column)
            for column, header in enumerate(table.header, 1)
            if _compact(header) and _compact(header) in compact_question
        ]
        numeric_columns = [
            column
            for column in range(2, table.columns + 1)
            if any(_number(cells[column]) is not None for cells in rows.values())
        ]
        target_column = (
            max(header_matches)[1]
            if header_matches
            else numeric_columns[0]
            if len(numeric_columns) == 1
            and re.search(r"\b(score|value|number|rate|percent(?:age)?)\b", question, re.I)
            else None
        )
        if target_column is None or target_column not in numeric_columns:
            continue
        filters = _explicit_filters(question, rows, target_column)
        candidates = []
        for row_number, cells in rows.items():
            if any(_compact(cells[column]) not in values for column, values in filters.items()):
                continue
            value = _number(cells[target_column])
            if value is not None:
                candidates.append((value, row_number))
        if not candidates:
            continue
        result_value = (
            min(value for value, _ in candidates)
            if operation == "minimum"
            else max(value for value, _ in candidates)
        )
        winning_rows = [
            row_number for value, row_number in candidates if value == result_value
        ]
        result_rows = []
        for row_number in winning_rows:
            cells = rows[row_number]
            result_rows.append(
                {
                    "source_data_row": row_number,
                    "chunk_id": sources[(row_number, target_column)],
                    "cells": {
                        table.header[column - 1]: cells[column]
                        for column in range(1, table.columns + 1)
                    },
                }
            )
        computations.append(
            {
                "operation": operation,
                "paper_id": identity[0],
                "page": identity[1],
                "caption": table.caption,
                "target_column": table.header[target_column - 1],
                "filters": {
                    table.header[column - 1]: sorted(values)
                    for column, values in filters.items()
                },
                "rows_considered": len(candidates),
                "result_value": rows[winning_rows[0]][target_column],
                "result_rows": result_rows,
            }
        )
    return computations[:4]
