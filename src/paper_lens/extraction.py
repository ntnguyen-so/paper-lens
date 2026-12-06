"""Native PDF text/table extraction with explicit, optional integrated Tesseract OCR."""

from __future__ import annotations

import hashlib
import inspect
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

OCR_REPOSITORY = "tesseract-ocr/tessdata_fast"
OCR_REVISION = "87416418657359cb625c412a48b6e1d6d41c29bd"
OCR_ASSETS: dict[str, dict[str, Any]] = {
    "eng.traineddata": {
        "sha256": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
        "bytes": 4113088,
    },
    "LICENSE": {
        "sha256": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "bytes": 11358,
    },
}
MAX_TABLE_SEGMENTS = 1000
MAX_TABLE_INTERSECTIONS = 25000
TABLE_CAPTION = re.compile(r"^\s*(?:table|tab\.)\s+(?:\d+[A-Za-z]?|[IVX]+)\b", re.I)
FIGURE_CAPTION = re.compile(r"^\s*(?:figure|fig\.)\s+(?:\d+[A-Za-z]?|[IVX]+)\b", re.I)


class ExtractionError(ValueError):
    def __init__(self, message: str, report: dict[str, Any]):
        super().__init__(message)
        self.report = report


def ocr_capability(tessdata: str | Path | None = None) -> dict[str, Any]:
    """Inspect data availability; an actual OCR call still verifies the runtime bindings.

    Explicit/project configuration is pinned and fails closed, never falling back to
    another directory. No environment variables or machine settings are modified.
    """
    import pymupdf

    try:
        configured = tessdata or os.getenv("PAPER_LENS_TESSDATA") or os.getenv("TESSDATA_PREFIX")
        directory = Path(pymupdf.get_tessdata(str(configured) if configured else None)).resolve()
        model = directory / "eng.traineddata"
        if not model.is_file():
            raise ValueError(f"eng.traineddata not found in {directory}")
        observed = {
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "bytes": model.stat().st_size,
        }
        pinned = observed == OCR_ASSETS["eng.traineddata"]
        if configured and not pinned:
            raise ValueError(
                "Configured eng.traineddata checksum mismatch; run tools\\setup-ocr.py"
            )
        return {
            "available": True,
            "engine": "PyMuPDF integrated Tesseract",
            "language": "eng",
            "tessdata": str(directory),
            "model": {
                **observed,
                "pinned": pinned,
                "repository": OCR_REPOSITORY if pinned else None,
                "revision": OCR_REVISION if pinned else None,
            },
            "diagnostic": None,
        }
    except Exception as error:
        return {
            "available": False,
            "engine": "PyMuPDF integrated Tesseract",
            "language": "eng",
            "diagnostic": str(error),
        }


def _overlap(box: Any, table: Any) -> bool:
    import pymupdf

    rect = pymupdf.Rect(box)
    return rect.get_area() > 0 and (rect & pymupdf.Rect(table)).get_area() / rect.get_area() > 0.5


def _flush_text(
    blocks: list[tuple],
    number: int,
    block: dict,
    lines: list[str],
    height: float,
    styles: list[list[tuple]],
    method: str,
) -> None:
    if lines:
        blocks.append(
            (
                number,
                int(block["number"]),
                list(block["bbox"]),
                "\n".join(lines),
                height,
                list(styles),
                {"kind": "text", "method": method},
            )
        )
        lines.clear()
        styles.clear()


def _caption_blocks(native: dict, pattern: re.Pattern[str]) -> list[dict[str, Any]]:
    captions = []
    for block in native["blocks"]:
        if block["type"] != 0:
            continue
        text = "\n".join(
            "".join(span["text"] for span in line["spans"]).strip()
            for line in block["lines"]
        ).strip()
        if text and pattern.match(text):
            captions.append(
                {
                    "block": int(block["number"]),
                    "bbox": list(block["bbox"]),
                    "text": text,
                }
            )
    return captions


def _nearest_caption(captions: list[dict[str, Any]], bbox: Any) -> dict[str, Any] | None:
    import pymupdf

    table = pymupdf.Rect(bbox)
    candidates = []
    for caption in captions:
        rect = pymupdf.Rect(caption["bbox"])
        distance = table.y0 - rect.y1
        horizontal = max(0.0, min(table.x1, rect.x1) - max(table.x0, rect.x0))
        overlap = horizontal / max(1.0, min(table.width, rect.width))
        if -5 <= distance <= 120 and overlap >= 0.2:
            candidates.append((abs(distance), caption["block"], caption))
    selected = min(candidates, default=None, key=lambda item: item[:2])
    return selected[2] if selected is not None else None


def _table_plan(page: Any, native: dict) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    import pymupdf

    text = "\n".join(
        "".join(span["text"] for span in line["spans"])
        for block in native["blocks"]
        if block["type"] == 0
        for line in block["lines"]
    )
    captions = len(re.findall(r"(?im)^\s*(?:table|tab\.)\s+(?:\d+[A-Za-z]?|[IVX]+)\b", text))
    paths, horizontal, vertical, segments, curves = [], 0, 0, 0, 0
    limited = False
    bounds = pymupdf.Rect()
    for path in page.get_drawings():
        items = []
        rect = pymupdf.Rect()
        for item in path["items"]:
            kind = item[0]
            if kind == "l":
                a, b = item[1:3]
                h = abs(a.y - b.y) <= 1 and abs(a.x - b.x) >= 3
                v = abs(a.x - b.x) <= 1 and abs(a.y - b.y) >= 3
                if not (h or v):
                    continue
                horizontal += h
                vertical += v
                box = pymupdf.Rect(a, b).normalize()
            elif kind == "re":
                box = pymupdf.Rect(item[1])
                h, v = box.width >= 3, box.height >= 3
                if h and v and "s" not in path.get("type", ""):
                    continue
                horizontal += 2 * h
                vertical += 2 * v
            else:
                curves += kind == "c"
                continue
            items.append(item)
            rect |= box + (-0.5, -0.5, 0.5, 0.5)
            segments += 4 if kind == "re" else 1
            if segments > MAX_TABLE_SEGMENTS or horizontal * vertical > MAX_TABLE_INTERSECTIONS:
                limited = True
                break
        if items:
            paths.append({**path, "items": items, "rect": rect})
            bounds |= rect
        if limited:
            break
    info: dict[str, Any] = {
        "status": "not_indicated",
        "captions": captions,
        "segments": segments,
        "discarded_curves": curves,
        "layout_inference": False,
    }
    if limited:
        info["status"] = "complexity_limit"
        info["scan_truncated"] = True
        return None, info
    if not captions and not (horizontal >= 3 and vertical >= 3):
        return None, info
    if not paths or (horizontal < 2 and vertical < 2):
        info["status"] = "unqualified_caption"
        return None, info
    info["status"] = "checked"
    options: dict[str, Any] = {
        "paths": paths,
        "clip": (bounds + (-3, -3, 3, 3)) & page.rect,
    }
    if horizontal < 3 or vertical < 3:
        options["strategy"] = "text"
    # PyMuPDF 2.x defaults to running an ML layout model, unlike 1.x.
    if "use_layout" in inspect.signature(pymupdf.table.find_tables).parameters:
        options["use_layout"] = False
    return options, info


def extract_pages(
    path: Path,
    *,
    ocr: str = "auto",
    allow_partial: bool = False,
    tessdata: str | Path | None = None,
) -> tuple[list[list[tuple]], Counter, dict[str, Any]]:
    import pymupdf

    if ocr not in {"auto", "off", "required"}:
        raise ValueError("ocr must be auto, off or required")
    capability = ocr_capability(tessdata) if tessdata is not None else ocr_capability()
    report: dict[str, Any] = {
        "page_count": 0,
        "pages": [],
        "empty_pages": [],
        "ocr": {**capability, "mode": ocr},
        "tables": 0,
        "figure_captions": 0,
        "table_policy": {
            "layout_inference": False,
            "max_segments": MAX_TABLE_SEGMENTS,
            "max_intersections": MAX_TABLE_INTERSECTIONS,
            "eligibility": "caption or rectilinear grid; clipped native paths only",
        },
        "extraction_flags": [],
    }
    pages: list[list[tuple]] = []
    font_weights: Counter = Counter()
    with pymupdf.open(path) as document:
        if document.needs_pass or len(document) == 0:
            raise ExtractionError("PDF is encrypted or empty", report)
        report["page_count"] = len(document)
        for number, page in enumerate(document, 1):
            native = page.get_text(
                "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            )
            table_captions = _caption_blocks(native, TABLE_CAPTION)
            figure_captions = _caption_blocks(native, FIGURE_CAPTION)
            native_chars = sum(
                len(span["text"].strip())
                for block in native["blocks"]
                if block["type"] == 0
                for line in block["lines"]
                for span in line["spans"]
            )
            image_area = (
                sum(
                    (pymupdf.Rect(image["bbox"]) & page.rect).get_area()
                    for image in page.get_image_info()
                )
                if native_chars < 80
                else 0
            )
            needs_ocr = not native_chars or (
                native_chars < 80 and image_area >= page.rect.get_area() * 0.5
            )
            diagnostic = None
            method = "native"
            if needs_ocr:
                if ocr == "off":
                    diagnostic = "OCR disabled; empty or predominantly scanned page"
                elif not capability["available"]:
                    diagnostic = (
                        f"OCR unavailable: {capability['diagnostic']}. Install Tesseract English "
                        "language data with tools\\setup-ocr.py and configure PAPER_LENS_TESSDATA "
                        "(or TESSDATA_PREFIX), then reparse."
                    )
                else:
                    try:
                        options = {}
                        if capability.get("tessdata"):
                            options["tessdata"] = capability["tessdata"]
                        textpage = page.get_textpage_ocr(
                            language="eng", dpi=300, full=True, **options
                        )
                        native = page.get_text("dict", textpage=textpage)
                        method = "ocr"
                    except Exception as error:
                        diagnostic = f"Integrated OCR failed: {error}"
            tables = []
            table_check: dict[str, Any] = {"status": "ocr_text_only"}
            if method == "native":
                try:
                    table_options, table_check = _table_plan(page, native)
                    detected = (
                        page.find_tables(**table_options).tables
                        if table_options is not None
                        else []
                    )
                    table_rejections: Counter = Counter()
                    for table in detected:
                        rows = table.extract()
                        if len(rows) < 2 or max((len(row) for row in rows), default=0) < 2:
                            continue
                        cells = [
                            [" ".join(str(cell or "").split()) for cell in row] for row in rows
                        ]
                        cells = [row for row in cells if any(row)]
                        if len(cells) < 2:
                            continue
                        # Some native table detections include wholly empty spacer columns.
                        width = max(len(row) for row in cells)
                        nonempty_columns = [
                            col
                            for col in range(width)
                            if any(col < len(row) and row[col] for row in cells)
                        ]
                        cells = [
                            [row[col] if col < len(row) else "" for col in nonempty_columns]
                            for row in cells
                        ]
                        if len(nonempty_columns) < 2:
                            continue
                        if sum(bool(cell) for row in cells for cell in row) < 3:
                            continue
                        rendered = "\n".join(" | ".join(row) for row in cells)
                        original = Counter(
                            token
                            for block in native["blocks"]
                            if block["type"] == 0
                            for line in block["lines"]
                            if _overlap(line["bbox"], table.bbox)
                            for token in re.findall(
                                r"\w+|[^\w\s]",
                                "".join(span["text"] for span in line["spans"]),
                            )
                        )
                        structured = Counter(
                            token
                            for row in cells
                            for cell in row
                            for token in re.findall(r"\w+|[^\w\s]", cell)
                        )
                        if any("\ufffd" in cell for row in cells for cell in row):
                            table_check["status"] = "encoding_unqualified"
                            table_rejections["encoding_unqualified"] += 1
                            continue
                        if original != structured:
                            table_check["status"] = "text_coverage_unqualified"
                            table_rejections["text_coverage_unqualified"] += 1
                            continue
                        header = getattr(table, "header", None)
                        header_names = getattr(header, "names", None)
                        mapped_header = (
                            [
                                " ".join(str(header_names[col] or "").split())
                                if col < len(header_names)
                                else ""
                                for col in nonempty_columns
                            ]
                            if isinstance(header_names, list)
                            else []
                        )
                        if (
                            header is None
                            or bool(getattr(header, "external", False))
                            or len(mapped_header) != len(cells[0])
                            or any(not value for value in mapped_header)
                            or mapped_header != cells[0]
                        ):
                            table_check["status"] = "header_unqualified"
                            table_rejections["header_unqualified"] += 1
                            continue
                        if any(not row[0] for row in cells[1:]):
                            table_check["status"] = "structure_unqualified"
                            table_rejections["structure_unqualified"] += 1
                            continue
                        caption = _nearest_caption(table_captions, table.bbox)
                        rendered_table = "\n".join(" | ".join(row) for row in cells)
                        rendered = (
                            f"{caption['text']}\n{rendered_table}" if caption else rendered_table
                        )
                        tables.append(
                            {
                                "bbox": list(table.bbox),
                                "text": rendered,
                                "rows": len(cells),
                                "columns": max(len(row) for row in cells),
                                "header": cells[0],
                                "grid": cells,
                                "caption": caption["text"] if caption else None,
                                "caption_bbox": caption["bbox"] if caption else None,
                                "caption_block": caption["block"] if caption else None,
                            }
                        )
                    table_check["candidates"] = len(detected)
                    table_check["qualified"] = len(tables)
                    table_check["rejected"] = dict(sorted(table_rejections.items()))
                    if (
                        table_check.get("captions")
                        and not tables
                        and table_options is not None
                        and table_check["status"] == "checked"
                    ):
                        table_check["status"] = "unqualified_caption"
                        table_rejections["unqualified_caption"] += 1
                        table_check["rejected"] = dict(sorted(table_rejections.items()))
                    unsafe_statuses = {
                        "complexity_limit",
                        "unqualified_caption",
                        "text_coverage_unqualified",
                        "header_unqualified",
                        "structure_unqualified",
                        "encoding_unqualified",
                    }
                    rejected_statuses = set(table_rejections)
                    if table_check["status"] in unsafe_statuses:
                        rejected_statuses.add(table_check["status"])
                    if rejected_statuses:
                        joined = ", ".join(sorted(rejected_statuses))
                        diagnostic = (
                            f"Native table structure {joined}; all native text "
                            "retained, but table rows/columns require qualification"
                        )
                        report["extraction_flags"].extend(
                            f"page:{number}:table_{status}"
                            for status in sorted(rejected_statuses)
                        )
                except Exception as error:
                    diagnostic = f"Native table extraction failed: {error}"
                    report["extraction_flags"].append(f"page:{number}:table_extraction_failed")
            blocks: list[tuple] = []
            inserted: set[int] = set()
            table_caption_blocks = {
                table["caption_block"] for table in tables if table["caption_block"] is not None
            }
            figure_by_block = {caption["block"]: caption for caption in figure_captions}
            for block in native["blocks"]:
                if block["type"] != 0:
                    continue
                block_number = int(block["number"])
                if block_number in table_caption_blocks:
                    continue
                if block_number in figure_by_block:
                    caption = figure_by_block[block_number]
                    blocks.append(
                        (
                            number,
                            block_number,
                            caption["bbox"],
                            caption["text"],
                            float(page.rect.height),
                            [],
                            {
                                "kind": "figure_caption",
                                "method": method,
                                "visual_content_interpreted": False,
                            },
                        )
                    )
                    continue
                lines: list[str] = []
                styles: list[list[tuple]] = []
                for line in block["lines"]:
                    matches = [
                        i for i, table in enumerate(tables) if _overlap(line["bbox"], table["bbox"])
                    ]
                    if matches:
                        _flush_text(
                            blocks, number, block, lines, float(page.rect.height), styles, method
                        )
                        for i in matches:
                            if i not in inserted:
                                table = tables[i]
                                blocks.append(
                                    (
                                        number,
                                        -(i + 1),
                                        table["bbox"],
                                        table["text"],
                                        float(page.rect.height),
                                        [],
                                        {
                                            "kind": "table",
                                            "rows": table["rows"],
                                            "columns": table["columns"],
                                            "header": table["header"],
                                            "_grid": table["grid"],
                                            "caption": table["caption"],
                                            "caption_bbox": table["caption_bbox"],
                                            "method": method,
                                        },
                                    )
                                )
                                inserted.add(i)
                        continue
                    spans = line["spans"]
                    text = "".join(span["text"] for span in spans).strip()
                    if not text:
                        continue
                    lines.append(text)
                    line_styles = []
                    for span in spans:
                        weight = len(span["text"].strip())
                        size = round(float(span["size"]), 1)
                        font_weights[size] += weight
                        line_styles.append((size, int(span["flags"]), weight))
                    styles.append(line_styles)
                _flush_text(blocks, number, block, lines, float(page.rect.height), styles, method)
            for i, table in enumerate(tables):
                if i not in inserted:
                    blocks.append(
                        (
                            number,
                            -(i + 1),
                            table["bbox"],
                            table["text"],
                            float(page.rect.height),
                            [],
                            {
                                "kind": "table",
                                "rows": table["rows"],
                                "columns": table["columns"],
                                "header": table["header"],
                                "_grid": table["grid"],
                                "caption": table["caption"],
                                "caption_bbox": table["caption_bbox"],
                                "method": method,
                            },
                        )
                    )
            chars = sum(len(block[3]) for block in blocks)
            unresolved = not chars or (needs_ocr and method != "ocr")
            if not chars and diagnostic is None:
                diagnostic = f"{method.capitalize()} extraction produced no usable text"
            if unresolved:
                report["empty_pages"].append(number)
                report["extraction_flags"].append(f"page:{number}:unextracted")
            if method == "ocr":
                report["extraction_flags"].append(f"page:{number}:ocr")
            report["tables"] += len(tables)
            report["figure_captions"] += len(figure_captions)
            report["pages"].append(
                {
                    "page": number,
                    "method": method,
                    "characters": chars,
                    "tables": len(tables),
                    "figure_captions": len(figure_captions),
                    "figure_visual_content_interpreted": False,
                    "table_detection": table_check,
                    "status": "unextracted" if unresolved else "extracted",
                    "diagnostic": diagnostic,
                }
            )
            pages.append(blocks)
    incomplete = bool(report["empty_pages"])
    table_failure = any(":table_" in flag for flag in report["extraction_flags"])
    report["qualification"] = "partial" if incomplete or table_failure else "complete"
    if (incomplete or table_failure) and not allow_partial:
        raise ExtractionError(
            "PDF extraction incomplete; inspect page diagnostics (OCR/tables), configure "
            "Tesseract if needed and reparse, or explicitly qualify with allow_partial=True",
            report,
        )
    if ocr == "required" and not capability["available"]:
        raise ExtractionError("Required OCR unavailable; configure Tesseract English data", report)
    return pages, font_weights, report
