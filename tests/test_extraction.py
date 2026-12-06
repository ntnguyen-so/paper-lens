import hashlib
import importlib.util
import inspect
import json
import shutil
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pymupdf
import pytest

from paper_lens import extraction, ingest
from paper_lens.extraction import ExtractionError
from paper_lens.ingest import extract_chunks, parse, pdf_path, save_paper
from paper_lens.models import Paper
from paper_lens.retrieval import RetrievalIndex, connect, initialize

TEXT = "Controlled retrieval evidence preserves source pages and reports measured limitations. " * 5


@pytest.fixture
def workspace():
    root = Path(__file__).parents[1] / "data" / "index" / f"test-extract-{uuid4().hex}"
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root)


def paper():
    return Paper(
        id="2501.12345",
        title="Study",
        source_url="https://arxiv.org/abs/2501.12345",
        license="https://creativecommons.org/licenses/by/4.0/",
    )


def write_document(path, *, image=False, blank=False):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(60, 100, 530, 700), TEXT, fontsize=11)
        if image:
            pixmap = page.get_pixmap()
            page = document.new_page()
            page.insert_image(page.rect, stream=pixmap.tobytes("png"))
        elif blank:
            document.new_page()
        document.save(path)


def test_native_text_reports_page_count_and_real_page_locators(workspace):
    path = workspace / "native.pdf"
    write_document(path)
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert TEXT.strip() in "\n".join(chunk.text for chunk in chunks).replace("\n", " ")
    assert audit["report"]["page_count"] == 1
    assert audit["report"]["qualification"] == "complete"
    assert audit["report"]["pages"][0]["method"] == "native"
    assert all(chunk.page_start == chunk.page_end == 1 for chunk in chunks)


def test_native_tables_preserve_rows_columns_without_duplicate_cell_text(workspace):
    path = workspace / "tables.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(60, 80, 530, 200), TEXT, fontsize=11)
        xs, ys = [60, 220, 380], [250, 280, 310, 340]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        for row, values in enumerate(
            [
                ["Method", "Accuracy"],
                ["BaselineUnique", "0.61"],
                ["ImprovedUnique", "0.79"],
            ]
        ):
            for col, value in enumerate(values):
                page.insert_text((xs[col] + 8, ys[row] + 20), value, fontsize=10)
        page.insert_text((60, 380), "After-table evidence remains chronological.", fontsize=11)
        document.save(path)
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    text = "\n".join(chunk.text for chunk in chunks)
    assert "Method | Accuracy\nBaselineUnique | 0.61\nImprovedUnique | 0.79" in text
    assert text.count("BaselineUnique") == 1
    assert text.index("Controlled retrieval") < text.index("Method | Accuracy")
    assert text.index("ImprovedUnique") < text.index("After-table")
    assert audit["report"]["tables"] == 1
    locators = [item for locations in audit["chunks"].values() for item in locations]
    assert any(
        item["kind"] == "table" and item["page"] == 1 and item["rows"] == 3 and item["columns"] == 2
        for item in locators
    )


def test_table_caption_is_bound_to_the_structured_table_without_duplication(workspace):
    path = workspace / "captioned-table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((60, 75), "Table 2: Held-out accuracy by method", fontsize=10)
        xs, ys = [60, 220, 380], [100, 130, 160, 190]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        for row, values in enumerate(
            [["Method", "Accuracy"], ["Baseline", "0.61"], ["Improved", "0.79"]]
        ):
            for col, value in enumerate(values):
                page.insert_text((xs[col] + 8, ys[row] + 20), value, fontsize=10)
        page.insert_textbox(pymupdf.Rect(60, 230, 530, 360), TEXT, fontsize=11)
        document.save(path)

    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    text = "\n".join(chunk.text for chunk in chunks)
    assert text.count("Table 2: Held-out accuracy by method") == 1
    assert "Table 2: Held-out accuracy by method\nMethod | Accuracy" in text
    table_locator = next(
        item
        for locations in audit["chunks"].values()
        for item in locations
        if item["kind"] == "table"
    )
    assert table_locator["caption"] == "Table 2: Held-out accuracy by method"


def test_large_tables_split_only_between_rows_when_rows_fit_budget(workspace):
    path = workspace / "long-table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        rows = 45
        xs = [60, 300, 450]
        ys = [100 + 14 * i for i in range(rows + 1)]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        page.insert_text((xs[0] + 4, ys[0] + 10), "Method", fontsize=7)
        page.insert_text((xs[1] + 4, ys[0] + 10), "Score", fontsize=7)
        for row in range(1, rows):
            page.insert_text(
                (xs[0] + 4, ys[row] + 10),
                f"Method row{row - 1} evidence measurement score",
                fontsize=7,
            )
            page.insert_text((xs[1] + 4, ys[row] + 10), str(row - 1), fontsize=7)
        document.save(path)
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()) * 2)
    table_chunks = [
        chunk
        for chunk in chunks
        if any(item["kind"] == "table" for item in audit["chunks"][chunk.id])
    ]
    assert len(table_chunks) > 1
    assert all(chunk.text.startswith("Method | Score\n") for chunk in table_chunks)
    for row in range(rows - 1):
        complete_row = f"Method row{row} evidence measurement score | {row}"
        assert sum(complete_row in chunk.text for chunk in table_chunks) == 1
    locators = [audit["chunks"][chunk.id][0] for chunk in table_chunks]
    assert locators[0]["table_header_repeated"] is False
    assert all(item["table_header_repeated"] is True for item in locators[1:])
    assert audit["report"]["qualification"] == "complete"


def test_wide_table_rows_split_by_columns_with_row_label_and_headers_repeated(workspace):
    path = workspace / "wide-table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        xs = [40 + 65 * index for index in range(9)]
        ys = [100, 130, 160]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        headers = [f"H{index} label" for index in range(8)]
        values = ["row label", *(f"value {index}" for index in range(1, 8))]
        for row, cells in enumerate([headers, values]):
            for col, value in enumerate(cells):
                page.insert_text((xs[col] + 2, ys[row] + 18), value, fontsize=6)
        document.save(path)

    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()) * 20)
    table_chunks = [
        chunk
        for chunk in chunks
        if any(item["kind"] == "table" for item in audit["chunks"][chunk.id])
    ]
    assert len(table_chunks) > 1
    assert all(chunk.text.startswith("H0 label |") for chunk in table_chunks)
    assert all("\nrow label |" in chunk.text for chunk in table_chunks)
    for column in range(1, 8):
        assert sum(f"value {column}" in chunk.text for chunk in table_chunks) == 1
    locators = [audit["chunks"][chunk.id][0] for chunk in table_chunks]
    assert all(item["table_column_sliced"] is True for item in locators)
    selected_columns = [item["table_selected_columns"] for item in locators]
    assert all(columns[0] == 1 for columns in selected_columns)
    assert [
        column for columns in selected_columns for column in columns[1:]
    ] == list(range(2, 9))


def test_figure_captions_are_isolated_and_marked_as_text_only(workspace):
    path = workspace / "figure.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 530, 180), TEXT, fontsize=11)
        page.draw_rect(pymupdf.Rect(100, 220, 480, 420))
        page.insert_text(
            (100, 450),
            "Figure 3: Accuracy increases across the reported training checkpoints.",
            fontsize=10,
        )
        page.insert_text((60, 500), "Following prose remains separate evidence.", fontsize=11)
        document.save(path)

    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    figure_chunks = [
        chunk
        for chunk in chunks
        if any(item["kind"] == "figure_caption" for item in audit["chunks"][chunk.id])
    ]
    assert len(figure_chunks) == 1
    assert figure_chunks[0].text == (
        "Figure 3: Accuracy increases across the reported training checkpoints."
    )
    locator = audit["chunks"][figure_chunks[0].id][0]
    assert locator["visual_content_interpreted"] is False
    assert audit["report"]["figure_captions"] == 1
    assert audit["report"]["pages"][0]["figure_visual_content_interpreted"] is False


@pytest.mark.parametrize("image", [True, False])
def test_missing_ocr_cannot_silently_accept_mixed_text_and_unextracted_pages(
    workspace, monkeypatch, image
):
    monkeypatch.setattr(
        extraction,
        "ocr_capability",
        lambda: {
            "available": False,
            "diagnostic": "Tesseract missing",
        },
    )
    path = workspace / "mixed.pdf"
    write_document(path, image=image, blank=not image)
    with pytest.raises(ExtractionError) as caught:
        extract_chunks(path, paper(), lambda text: len(text.split()))
    report = caught.value.report
    assert report["page_count"] == 2
    assert report["empty_pages"] == [2]
    assert report["qualification"] == "partial"
    assert "TESSDATA_PREFIX" in report["pages"][1]["diagnostic"]
    chunks, audit = extract_chunks(
        path, paper(), lambda text: len(text.split()), allow_partial=True
    )
    assert chunks and audit["report"]["qualification"] == "partial"
    assert all(chunk.page_start == 1 for chunk in chunks)


def test_integrated_ocr_output_is_used_with_explicit_provenance(workspace, monkeypatch):
    monkeypatch.setattr(
        extraction,
        "ocr_capability",
        lambda: {
            "available": True,
            "diagnostic": None,
        },
    )
    path = workspace / "scanned.pdf"
    write_document(path, image=True)
    calls = []

    def fake_ocr(self, **kwargs):
        calls.append(kwargs)
        self.insert_textbox(pymupdf.Rect(60, 100, 530, 700), "Recognized scan evidence. " * 8)
        return self.get_textpage()

    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", fake_ocr)
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert calls == [{"language": "eng", "dpi": 300, "full": True}]
    assert any("Recognized scan evidence" in chunk.text and chunk.page_end == 2 for chunk in chunks)
    assert audit["report"]["pages"][1]["method"] == "ocr"
    assert "page:2:ocr" in audit["report"]["extraction_flags"]
    assert audit["report"]["qualification"] == "complete"


def test_ocr_runtime_errors_are_reported_not_ignored(workspace, monkeypatch):
    monkeypatch.setattr(
        extraction,
        "ocr_capability",
        lambda: {
            "available": True,
            "diagnostic": None,
        },
    )

    def broken_ocr(self, **kwargs):
        raise RuntimeError("English language data cannot load")

    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", broken_ocr)
    path = workspace / "scanned.pdf"
    write_document(path, image=True)
    with pytest.raises(ExtractionError) as caught:
        extract_chunks(path, paper(), lambda text: len(text.split()))
    assert "English language data cannot load" in caught.value.report["pages"][1]["diagnostic"]


def test_table_extraction_errors_fail_with_actionable_page_diagnostics(workspace, monkeypatch):
    path = workspace / "native.pdf"
    write_document(path)
    with pymupdf.open(path) as document:
        page = document[0]
        for y in (400, 440, 480):
            page.draw_line((60, y), (400, y))
        for x in (60, 200, 400):
            page.draw_line((x, 400), (x, 480))
        updated = document.tobytes()
    path.write_bytes(updated)

    def broken_tables(self, **kwargs):
        raise RuntimeError("native table detection failed")

    monkeypatch.setattr(pymupdf.Page, "find_tables", broken_tables)
    with pytest.raises(ExtractionError) as caught:
        extract_chunks(path, paper(), lambda text: len(text.split()))
    assert caught.value.report["qualification"] == "partial"
    assert "native table detection failed" in caught.value.report["pages"][0]["diagnostic"]
    assert caught.value.report["extraction_flags"] == ["page:1:table_extraction_failed"]


def test_plain_pages_skip_table_detection_and_no_layout_model_runs(workspace, monkeypatch):
    path = workspace / "plain.pdf"
    write_document(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Plain pages must not run table/layout analysis")

    monkeypatch.setattr(pymupdf.Page, "find_tables", forbidden)
    monkeypatch.setattr(pymupdf.Page, "get_layout", forbidden, raising=False)
    pages, _, report = extraction.extract_pages(path)
    assert pages[0]
    assert report["pages"][0]["table_detection"]["status"] == "not_indicated"
    assert report["qualification"] == "complete"


def test_native_table_plan_disables_layout_and_discards_curves(workspace):
    path = workspace / "curves.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        for y in (200, 240, 280):
            page.draw_line((60, y), (400, y))
        for x in (60, 200, 400):
            page.draw_line((x, 200), (x, 280))
        page.draw_bezier((50, 50), (100, 60), (150, 100), (180, 90))
        page.insert_text((60, 100), "Table 1: measurements", fontsize=11)
        document.save(path)
    with pymupdf.open(path) as document:
        page = document[0]
        options, info = extraction._table_plan(page, page.get_text("dict"))
    assert options is not None
    if "use_layout" in inspect.signature(pymupdf.table.find_tables).parameters:
        assert options["use_layout"] is False
    assert all(item[0] != "c" for path in options["paths"] for item in path["items"])
    assert info["discarded_curves"] > 0


def test_complex_table_candidates_preserve_native_text_and_report_partial(workspace, monkeypatch):
    path = workspace / "complex.pdf"
    write_document(path)
    monkeypatch.setattr(extraction, "MAX_TABLE_SEGMENTS", 1)
    with pymupdf.open(path) as document:
        page = document[0]
        for y in (400, 440, 480):
            page.draw_line((60, y), (400, y))
        for x in (60, 200, 400):
            page.draw_line((x, 400), (x, 480))
        data = document.tobytes()
    path.write_bytes(data)

    def forbidden(*args, **kwargs):
        raise AssertionError("Complexity-limited candidates must not run table intersections")

    monkeypatch.setattr(pymupdf.Page, "find_tables", forbidden)
    with pytest.raises(ExtractionError) as caught:
        extraction.extract_pages(path)
    assert caught.value.report["qualification"] == "partial"
    pages, _, report = extraction.extract_pages(path, allow_partial=True)
    assert TEXT.strip() in " ".join(block[3] for block in pages[0]).replace("\n", " ")
    assert report["extraction_flags"] == ["page:1:table_complexity_limit"]


def test_incomplete_table_cells_never_replace_or_duplicate_native_text(workspace, monkeypatch):
    path = workspace / "incomplete-table.pdf"
    write_document(path)
    with pymupdf.open(path) as document:
        page = document[0]
        for y in (90, 180, 260):
            page.draw_line((60, y), (530, y))
        for x in (60, 200, 530):
            page.draw_line((x, 90), (x, 260))
        data = document.tobytes()
    path.write_bytes(data)
    table = SimpleNamespace(
        bbox=[60, 90, 530, 260],
        extract=lambda: [["Controlled", "scientific"], ["missing cell", "invented value"]],
    )
    monkeypatch.setattr(
        pymupdf.Page, "find_tables", lambda *args, **kwargs: SimpleNamespace(tables=[table])
    )
    pages, _, report = extraction.extract_pages(path, allow_partial=True)
    source = " ".join(block[3] for block in pages[0]).replace("\n", " ")
    assert TEXT.strip() == source
    assert "invented value" not in source
    assert report["tables"] == 0
    assert report["qualification"] == "partial"
    assert report["extraction_flags"] == ["page:1:table_text_coverage_unqualified"]


def test_unqualified_table_header_never_becomes_structured_evidence(workspace, monkeypatch):
    path = workspace / "unqualified-header.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((250, 120), "Accuracy", fontsize=10)
        page.insert_text((80, 150), "Baseline", fontsize=10)
        page.insert_text((250, 150), "0.61", fontsize=10)
        for x in (60, 220, 380):
            page.draw_line((x, 100), (x, 170))
        for y in (100, 130, 170):
            page.draw_line((60, y), (380, y))
        document.save(path)
    table = SimpleNamespace(
        bbox=[60, 100, 380, 170],
        header=SimpleNamespace(names=["", "Accuracy"], external=False),
        extract=lambda: [["", "Accuracy"], ["Baseline", "0.61"]],
    )
    monkeypatch.setattr(
        pymupdf.Page, "find_tables", lambda *args, **kwargs: SimpleNamespace(tables=[table])
    )

    with pytest.raises(ExtractionError) as caught:
        extraction.extract_pages(path)
    assert caught.value.report["qualification"] == "partial"
    assert caught.value.report["extraction_flags"] == ["page:1:table_header_unqualified"]
    pages, _, report = extraction.extract_pages(path, allow_partial=True)
    assert report["tables"] == 0
    assert "Accuracy" in " ".join(block[3] for block in pages[0])


def test_corrupt_table_character_never_becomes_structured_evidence(workspace, monkeypatch):
    path = workspace / "corrupt-table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((80, 120), "Method", fontsize=10)
        page.insert_text((250, 120), "Accuracy", fontsize=10)
        page.insert_text((80, 150), "Baseline", fontsize=10)
        page.insert_text((250, 150), "0.61", fontsize=10)
        for x in (60, 220, 380):
            page.draw_line((x, 100), (x, 170))
        for y in (100, 130, 170):
            page.draw_line((60, y), (380, y))
        document.save(path)
    table = SimpleNamespace(
        bbox=[60, 100, 380, 170],
        header=SimpleNamespace(names=["Method", "Accuracy"], external=False),
        extract=lambda: [["Method", "Accuracy"], ["Baseline", "0.61\ufffd"]],
    )
    monkeypatch.setattr(
        pymupdf.Page, "find_tables", lambda *args, **kwargs: SimpleNamespace(tables=[table])
    )

    pages, _, report = extraction.extract_pages(path, allow_partial=True)
    assert report["tables"] == 0
    assert report["extraction_flags"] == ["page:1:table_encoding_unqualified"]
    assert "\ufffd" not in " ".join(block[3] for block in pages[0])


def test_oversize_block_splitting_has_bounded_tokenizer_calls_without_losing_words(
    workspace, monkeypatch
):
    text = "evidence " * 3000
    pages = [[(1, 0, [60, 80, 500, 700], text, 842, [], {"kind": "text", "method": "native"})]]
    monkeypatch.setattr(
        ingest,
        "extract_pages",
        lambda *args, **kwargs: (
            pages,
            {},
            {"qualification": "complete", "extraction_flags": []},
        ),
    )
    calls = []

    def count(value):
        calls.append(True)
        return len(value.split())

    chunks, _ = extract_chunks(workspace / "unused.pdf", paper(), count)
    assert "\n".join(chunk.text for chunk in chunks).split() == text.split()
    assert all(len((chunk.title + " " + chunk.text).split()) <= 350 for chunk in chunks)
    assert len(calls) < 200


def test_parser_counter_uses_untruncated_pinned_tokenizer_without_encoder(workspace, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(4)
    tokenizer.save(str(workspace / "tokenizer.json"))
    monkeypatch.setattr(ingest, "_model_directory", lambda *args: workspace)
    counter = ingest.load_parse_token_counter()
    assert counter("word " * 700) == 700


def test_required_ocr_missing_is_an_error_even_when_native_text_exists(workspace, monkeypatch):
    monkeypatch.setattr(
        extraction,
        "ocr_capability",
        lambda: {
            "available": False,
            "diagnostic": "Tesseract missing",
        },
    )
    path = workspace / "native.pdf"
    write_document(path)
    with pytest.raises(ExtractionError, match="Required OCR unavailable"):
        extract_chunks(path, paper(), lambda text: len(text.split()), ocr="required")


def test_parse_persists_failed_page_diagnostics_and_requires_explicit_partial(
    workspace, monkeypatch
):
    monkeypatch.setattr(
        extraction,
        "ocr_capability",
        lambda: {
            "available": False,
            "diagnostic": "Tesseract missing",
        },
    )
    database = workspace / "corpus.postgres"
    initialize(database)
    record = paper()
    path = pdf_path(workspace, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_document(path, image=True)
    record.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    save_paper(database, record)

    def counter(text):
        return len(text.split())

    assert parse(database, workspace, count_tokens=counter) == {"failed": 1}
    index = RetrievalIndex(database)
    try:
        assert index.list_papers()[0].status == "parse_failed"
        assert index.list_chunks() == []
        with connect(database) as db:
            report = json.loads(
                db.execute(
                    "SELECT value FROM corpus_meta WHERE key=?", (f"parse:{record.id}",)
                ).fetchone()[0]
            )
        assert report["page_count"] == 2
        assert report["empty_pages"] == [2]
        assert parse(database, workspace, count_tokens=counter, allow_partial=True) == {
            "partial": 1
        }
        assert index.list_papers()[0].status == "parsed_partial"
        assert index.list_papers()[0].error
        assert parse(database, workspace, count_tokens=counter, allow_partial=True) == {"cached": 1}
    finally:
        index.close()


def test_invalid_ocr_configuration_never_changes_corpus(workspace):
    database = workspace / "corpus.postgres"
    initialize(database)
    save_paper(database, paper())
    with pytest.raises(ValueError, match="ocr must be"):
        parse(database, workspace, ocr="typo", count_tokens=lambda text: len(text.split()))
    with connect(database) as db:
        stored = Paper.model_validate_json(db.execute("SELECT payload FROM papers").fetchone()[0])
    assert stored.status == "discovered"


@pytest.fixture
def ocr_setup():
    spec = importlib.util.spec_from_file_location(
        "setup_ocr", Path(__file__).parents[1] / "tools" / "setup-ocr.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ocr_setup_downloads_verified_assets_and_reuses_without_network(
    workspace, monkeypatch, ocr_setup
):
    assets = {"eng.traineddata": b"fixture weights", "LICENSE": b"Apache license fixture"}
    expected = {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in assets.items()
    }
    monkeypatch.setattr(ocr_setup, "OCR_ASSETS", expected)
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        assert extraction.OCR_REVISION in url
        assert url.startswith("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/")
        return BytesIO(assets[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(ocr_setup, "urlopen", download)
    directory = workspace / "tessdata"
    manifest = ocr_setup.setup(directory)
    assert manifest["artifacts"] == expected
    assert manifest["license"] == "Apache-2.0"
    assert ocr_setup.verify_installation(directory) == manifest
    assert ocr_setup.setup(directory, download=False) == manifest
    assert len(calls) == 2
    assert (directory / "LICENSE").read_bytes() == assets["LICENSE"]
    (directory / "eng.traineddata").write_bytes(b"tampered cache")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ocr_setup.setup(directory)
    assert (directory / "eng.traineddata").read_bytes() == b"tampered cache"


def test_ocr_setup_rejects_bad_download_before_publishing(workspace, monkeypatch, ocr_setup):
    monkeypatch.setattr(ocr_setup, "urlopen", lambda *args, **kwargs: BytesIO(b"corrupt response"))
    directory = workspace / "tessdata"
    with pytest.raises(ValueError, match="checksum mismatch"):
        ocr_setup.setup(directory)
    assert not list(directory.iterdir())
    with pytest.raises(FileNotFoundError, match="Missing pinned OCR artifact"):
        ocr_setup.setup(directory, download=False)


def test_ocr_setup_rejects_missing_checksum_metadata_before_installing(
    workspace, monkeypatch, ocr_setup
):
    monkeypatch.setattr(
        ocr_setup,
        "OCR_ASSETS",
        {"eng.traineddata": {"bytes": 7}, "LICENSE": {"bytes": 8, "sha256": "not-a-hash"}},
    )
    directory = workspace / "tessdata"
    with pytest.raises(ValueError, match="SHA-256"):
        ocr_setup.setup(directory)
    assert not directory.exists()


def test_ocr_setup_verify_requires_complete_manifest(workspace, monkeypatch, ocr_setup):
    data = b"fixture"
    monkeypatch.setattr(
        ocr_setup,
        "OCR_ASSETS",
        {
            "eng.traineddata": {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        },
    )
    directory = workspace / "tessdata"
    directory.mkdir()
    (directory / "eng.traineddata").write_bytes(data)
    with pytest.raises(FileNotFoundError, match="Missing pinned OCR manifest"):
        ocr_setup.setup(directory, download=False)
    assert not (directory / "ocr-model.json").exists()


def test_explicit_ocr_data_never_falls_back_to_other_environment(workspace, monkeypatch):
    directory = workspace / "configured"
    directory.mkdir()
    (directory / "eng.traineddata").write_bytes(b"untrusted model")
    monkeypatch.setenv("PAPER_LENS_TESSDATA", str(directory))
    monkeypatch.setenv("TESSDATA_PREFIX", str(workspace / "other"))
    configured = extraction.ocr_capability()
    assert not configured["available"]
    assert "checksum mismatch" in configured["diagnostic"]
    explicit = extraction.ocr_capability(workspace / "missing")
    assert not explicit["available"]
    assert "missing" in explicit["diagnostic"]


def test_real_pinned_ocr_recovers_image_only_pdf_without_mutating_source(
    workspace, monkeypatch, ocr_setup
):
    directory = Path(__file__).parents[1] / "runtime" / "ocr" / "tessdata"
    if not (directory / "eng.traineddata").exists():
        pytest.skip("Run .venv\\Scripts\\python.exe tools\\setup-ocr.py for real pinned OCR test")
    ocr_setup.setup(directory, download=False)
    assert ocr_setup.smoke_test(directory)["passed"]
    expected = "Controlled scientific OCR validation. Retrieval precision is 92 percent. "
    expected += "All recognized scientific evidence remains attributed to its original page."
    path = workspace / "image-only.pdf"
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_textbox(pymupdf.Rect(60, 80, 530, 700), expected, fontsize=18)
        image = page.get_pixmap(dpi=200).tobytes("png")
        with pymupdf.open() as scanned:
            page = scanned.new_page()
            page.insert_image(page.rect, stream=image)
            assert page.get_text() == ""
            scanned.save(path)
    original = path.read_bytes()
    pages, _, report = extraction.extract_pages(path, tessdata=directory)
    recognized = " ".join(block[3] for block in pages[0]).replace("\n", " ")
    assert "Retrieval precision is 92 percent." in recognized
    assert report["qualification"] == "complete"
    assert report["pages"][0]["method"] == "ocr"
    assert report["ocr"]["model"]["pinned"]
    assert report["ocr"]["model"]["sha256"] == extraction.OCR_ASSETS["eng.traineddata"]["sha256"]
    monkeypatch.setenv("PAPER_LENS_TESSDATA", str(directory))
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert any(
        "Retrieval precision is 92 percent." in " ".join(chunk.text.split()) for chunk in chunks
    )
    assert all(chunk.page_start == chunk.page_end == 1 for chunk in chunks)
    assert audit["report"]["extraction_flags"] == ["page:1:ocr"]
    assert path.read_bytes() == original
