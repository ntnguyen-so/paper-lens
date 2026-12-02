import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4

import httpx
import pymupdf
import pytest

from paper_lens import ingest
from paper_lens.ingest import (
    allowed_license,
    discover,
    download,
    extract_chunks,
    papers_from_oai,
    parse,
    pdf_path,
    save_paper,
    topic_for,
)
from paper_lens.models import Chunk, Paper
from paper_lens.retrieval import RetrievalIndex, connect, initialize


@pytest.fixture
def workspace():
    root = Path(__file__).resolve().parents[1] / "data" / "index" / f"test-{uuid4().hex}"
    root.mkdir(parents=True)
    database = root / "corpus.sqlite"
    initialize(database)
    try:
        yield root, database
    finally:
        shutil.rmtree(root)


def paper(**kwargs):
    fields = {
        "id": "2501.12345",
        "title": "Retrieval experiments",
        "source_url": "https://arxiv.org/abs/2501.12345",
        "pdf_url": "https://arxiv.org/pdf/2501.12345",
        "license": "https://creativecommons.org/licenses/by/4.0/",
    }
    return Paper(**(fields | kwargs))


def pdf_bytes(text=None):
    document = pymupdf.open()
    page = document.new_page()
    if text is not None:
        page.insert_textbox(pymupdf.Rect(60, 90, 530, 700), text, fontsize=11)
    content = document.tobytes()
    document.close()
    return content


TEXT = (
    "1 Introduction\n\n"
    "We study retrieval quality using a carefully controlled benchmark. "
    "The retrieval system ranks evidence passages before generation. "
    "We report recall and precision, with limitations on domain transfer. "
) * 4


class Client:
    def __init__(self, content, content_type="application/pdf"):
        self.content = content
        self.content_type = content_type
        self.calls = 0

    def check_pdf_policy(self):
        pass

    def get(self, url, params=None):
        self.calls += 1
        return httpx.Response(
            200,
            content=self.content,
            headers={
                "content-type": self.content_type,
                "content-disposition": 'inline; filename="2501.12345v2.pdf"',
            },
            request=httpx.Request("GET", url),
        )


@pytest.mark.parametrize(
    "license_url,expected",
    [
        ("https://creativecommons.org/licenses/by/4.0/", True),
        ("http://creativecommons.org/publicdomain/zero/1.0", True),
        ("https://creativecommons.org/licenses/by-nc/4.0/", False),
        ("https://creativecommons.org/licenses/by-sa/4.0/", False),
        ("https://creativecommons.org/licenses/by-nd/4.0/", False),
        ("https://arxiv.org/licenses/nonexclusive-distrib/1.0/", False),
        ("https://creativecommons.org.evil.example/licenses/by/4.0/", False),
        ("", False),
    ],
)
def test_license_allowlist(license_url, expected):
    assert allowed_license(license_url) is expected


def oai_xml(license_url="https://creativecommons.org/licenses/by/4.0/"):
    return f"""<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
    <ListRecords><record><header><datestamp>2025-01-03</datestamp></header>
    <metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
    <id>2501.12345</id><created>2025-01-02</created>
    <authors><author><keyname>Smith</keyname><forenames>Ada</forenames></author></authors>
    <title>Dense retrieval experiments</title><abstract>A careful retrieval evaluation.</abstract>
    <categories>cs.IR cs.LG</categories><license>{license_url}</license>
    </arXiv></metadata></record></ListRecords></OAI-PMH>"""


def test_discovery_uses_original_license_and_resumes_cache(workspace):
    root, database = workspace
    client = Client(oai_xml().encode(), "text/xml")
    assert discover(database, root, limit=1, client=client)["added"] == 1
    assert client.calls == 1
    assert discover(database, root, limit=1, client=client)["added"] == 0
    assert client.calls == 1
    stored = RetrievalIndex(database).list_papers()[0]
    assert stored.authors == ["Ada Smith"]
    assert stored.topic == "retrieval"
    assert papers_from_oai(oai_xml(""))[0] == []
    assert topic_for("Retrieval in circuits", "", "physics.optics") is None
    assert topic_for("Fine-tuning image codecs", "Fine-tuning improves images.", "cs.LG") is None
    with pytest.raises(RuntimeError, match="OAI error"):
        papers_from_oai(
            '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
            '<error code="badArgument">No</error></OAI-PMH>'
        )


def test_download_resume_validation_and_license_rejection(workspace):
    root, database = workspace
    record = paper()
    save_paper(database, record)
    client = Client(pdf_bytes(TEXT))
    assert download(database, root, client=client) == {"downloaded": 1}
    downloaded = RetrievalIndex(database).list_papers()[0]
    assert downloaded.sha256 == hashlib.sha256(pdf_path(root, record).read_bytes()).hexdigest()
    assert downloaded.source_url.endswith("2501.12345v2")
    assert download(database, root, client=client) == {"cached": 1}
    assert client.calls == 1
    pdf_path(root, record).write_bytes(b"corrupt")
    assert download(database, root, client=Client(b"<html>blocked</html>", "text/html")) == {
        "failed": 1
    }
    assert RetrievalIndex(database).list_papers()[0].status == "download_failed"
    save_paper(database, paper(license=""))
    assert download(database, root, client=client) == {"rejected": 1}
    assert client.calls == 1
    assert not list(root.rglob("*.part"))


def test_parse_stable_ids_pages_blocks_and_resume(workspace):
    root, database = workspace
    record = paper()
    save_paper(database, record)
    download(database, root, client=Client(pdf_bytes(TEXT)))
    assert parse(database, root, count_tokens=lambda text: len(text.split())) == {"parsed": 1}
    index = RetrievalIndex(database)
    try:
        hits = index.search("retrieval", mode="lexical")
        assert hits and hits[0].chunk.page_start == 1
        assert hits[0].chunk.text != record.abstract
        with connect(database) as db:
            locators = db.execute("SELECT blocks FROM provenance").fetchall()
        assert locators and '"block"' in locators[0][0]
        assert parse(database, root, count_tokens=lambda text: len(text.split())) == {"cached": 1}
        assert download(database, root, client=Client(b"not used")) == {"cached": 1}
        assert index.list_papers()[0].status == "parsed"
        assert [hit.chunk.id for hit in index.search("retrieval", mode="lexical")] == [
            hit.chunk.id for hit in hits
        ]
    finally:
        index.close()


@pytest.mark.parametrize("content", [b"not a PDF", pdf_bytes()])
def test_broken_empty_pdf_never_uses_abstract(workspace, content):
    root, _ = workspace
    path = root / "broken.pdf"
    path.write_bytes(content)
    with pytest.raises((ValueError, pymupdf.FileDataError)):
        extract_chunks(path, paper(abstract=TEXT), lambda text: len(text.split()))


def test_reference_exclusion_keeps_appendix_and_token_budget(workspace):
    root, _ = workspace
    document = pymupdf.open()
    for section, text in [
        ("1 Introduction", TEXT),
        ("References", "Bibliography entry should not be evidence. " * 8),
        ("A Additional Experiments", "Appendix evidence about retrieval limitations. " * 40),
    ]:
        page = document.new_page()
        page.insert_text((60, 90), section, fontsize=14)
        page.insert_textbox(pymupdf.Rect(60, 120, 530, 750), text, fontsize=11)
    path = root / "appendix.pdf"
    document.save(path)
    document.close()
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert all("Bibliography entry" not in chunk.text for chunk in chunks)
    assert any(chunk.page_start == 3 and "Appendix evidence" in chunk.text for chunk in chunks)
    assert all(len((chunk.title + chunk.section + chunk.text).split()) <= 350 for chunk in chunks)
    assert all(audit["chunks"][chunk.id] for chunk in chunks)


def test_merged_reference_heading_and_pdf_stamp_version(workspace):
    root, database = workspace
    content = pdf_bytes(
        "arXiv:2501.12345v3\n1 Introduction\n"
        + TEXT
        + "\nReferences\nBibliography entry should be excluded.\n"
    )
    client = Client(content)
    original_get = client.get

    def get_without_filename(*args, **kwargs):
        response = original_get(*args, **kwargs)
        del response.headers["content-disposition"]
        return response

    client.get = get_without_filename
    save_paper(database, paper())
    assert download(database, root, client=client) == {"downloaded": 1}
    stored = RetrievalIndex(database).list_papers()[0]
    assert stored.source_url.endswith("2501.12345v3")
    # A bibliography heading can be merged into the same block as its first entry.
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(pymupdf.Rect(60, 90, 530, 400), TEXT, fontsize=11)
    page.insert_textbox(
        pymupdf.Rect(60, 450, 530, 700),
        "References\nBibliography entry should be excluded. " * 3,
        fontsize=11,
    )
    path = root / "merged.pdf"
    document.save(path)
    document.close()
    chunks, _ = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert all("Bibliography entry" not in chunk.text for chunk in chunks)


def test_article_a_prose_is_not_consumed_as_a_heading(workspace):
    root, _ = workspace
    first = "A retrieval system selects the most relevant passages."
    path = root / "prose.pdf"
    path.write_bytes(pdf_bytes(first + "\nThe passages are used as model evidence. " * 8))
    chunks, _ = extract_chunks(path, paper(), lambda text: len(text.split()))
    assert first in "\n".join(chunk.text for chunk in chunks)
    assert all(chunk.section != first for chunk in chunks)


def test_author_initials_cannot_reopen_references(workspace):
    root, _ = workspace
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(pymupdf.Rect(60, 90, 530, 400), TEXT, fontsize=11)
    page.insert_text((60, 440), "References", fontsize=14)
    page.insert_text((60, 470), "A. Example, B. Another.", fontsize=11)
    page.insert_text((60, 490), "A Retrieval System.", fontsize=11)
    page.insert_text((60, 510), "Citation-only bibliography text.", fontsize=11)
    path = root / "authors.pdf"
    document.save(path)
    document.close()
    chunks, _ = extract_chunks(path, paper(), lambda text: len(text.split()))
    text = "\n".join(chunk.text for chunk in chunks)
    assert "A. Example" not in text
    assert "A Retrieval System." not in text
    assert "Citation-only" not in text


def test_topic_admission_cap_retains_and_discloses_legacy_excess(workspace):
    root, database = workspace
    for number in range(3):
        save_paper(database, paper(id=f"seed{number}", topic="adaptation"))
    existing = paper(
        id="seed0",
        topic="adaptation",
        status="parsed",
        sha256="c" * 64,
        source_url="https://arxiv.org/abs/2501.12345v2",
        pdf_url="https://arxiv.org/pdf/2501.12345v2",
    )
    save_paper(database, existing)
    retained_chunk = Chunk(
        id="retained",
        paper_id=existing.id,
        title=existing.title,
        text=TEXT,
        page_start=1,
        page_end=1,
        source_url=existing.source_url,
        license=existing.license,
    )
    with connect(database) as db:
        db.execute("UPDATE papers SET parse_key='retained-parser-key' WHERE id='seed0'")
        db.execute("INSERT INTO corpus_meta VALUES ('paper:seed0','original OAI provenance')")
        db.execute(
            "INSERT INTO chunks VALUES (?,?,?)",
            (retained_chunk.id, existing.id, retained_chunk.model_dump_json()),
        )
        db.execute("INSERT INTO provenance VALUES ('retained','original source blocks')")
    record = oai_xml().split("<record>")[1].split("</record>")[0]
    xml = (
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords><record>'
        + record
        + "</record><record>"
        + record.replace("2501.12345", "2501.12346")
        + "</record></ListRecords></OAI-PMH>"
    )
    result = discover(database, root, limit=5, client=Client(xml.encode(), "text/xml"))
    assert result["papers"] == 5
    with connect(database) as db:
        policy = json.loads(
            db.execute("SELECT value FROM corpus_meta WHERE key='selection_rule'").fetchone()[0]
        )
        retained = db.execute("SELECT payload,parse_key FROM papers WHERE id='seed0'").fetchone()
        provenance = db.execute("SELECT value FROM corpus_meta WHERE key='paper:seed0'").fetchone()[
            0
        ]
        blocks = db.execute("SELECT blocks FROM provenance WHERE chunk_id='retained'").fetchone()[0]
    assert retained[0] == existing.model_dump_json()
    assert retained[1] == "retained-parser-key"
    assert provenance == "original OAI provenance"
    assert RetrievalIndex(database).get_chunk("retained") == retained_chunk
    assert blocks == "original source blocks"
    assert policy["per_topic_admission_cap"] == 2
    assert policy["preexisting_topic_excess"] == {"adaptation": 1}
    assert "never evicted" in policy["cap_scope"]
    assert "maximum_topic_fraction" not in policy


def test_native_column_order_does_not_interleave_table_or_equation_fragments(workspace):
    root, _ = workspace
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((60, 80), "1 Introduction", fontsize=14)
    page.insert_text((60, 110), "Full width caption stays in native stream.", fontsize=9)
    page.insert_textbox(
        pymupdf.Rect(60, 150, 280, 220),
        "LEFT COLUMN PROSE " + TEXT[:100],
        fontsize=11,
    )
    page.insert_text((60, 240), "left equation first term", fontsize=11)
    page.insert_text((60, 260), "+ left equation continuation", fontsize=11)
    page.insert_text((60, 340), "cos(x)", fontsize=11, fontname="hebo")
    page.insert_text((60, 380), "left column concluding prose.", fontsize=11)
    page.insert_text((320, 150), "RIGHT TABLE CAPTION", fontsize=9)
    page.insert_text(
        (320, 180),
        "Layer Key Components Processing Functions",
        fontsize=9,
        fontname="hebo",
    )
    page.insert_text((320, 210), "Department | Vector store", fontsize=9)
    page.insert_text((320, 290), "Right column concluding prose.", fontsize=11)
    path = root / "columns.pdf"
    document.save(path)
    document.close()
    chunks, audit = extract_chunks(path, paper(), lambda text: len(text.split()))
    text = "\n".join(chunk.text for chunk in chunks)
    assert text.index("left equation first") < text.index("left equation continuation")
    assert text.index("left column concluding") < text.index("RIGHT TABLE CAPTION")
    assert text.index("Department | Vector store") < text.index("Right column concluding")
    assert "Full width caption" in text
    assert all(
        chunk.section not in {"cos(x)", "Layer Key Components Processing Functions"}
        for chunk in chunks
    )
    assert audit["report"]["reading_order"].startswith("Native PDF")


def test_multiline_numbered_and_small_caps_headings_without_title_or_stale_abstract(workspace):
    root, _ = workspace
    document = pymupdf.open()
    front = document.new_page()
    front.insert_text((60, 80), "A Retrieval Pipeline", fontsize=20, fontname="hebo")
    front.insert_text((60, 130), "Abstract", fontsize=14)
    front.insert_textbox(
        pymupdf.Rect(60, 160, 530, 700),
        "An abstract summarizes findings. " * 8,
        fontsize=11,
    )
    page = document.new_page()
    page.insert_text((60, 80), "Continuation with uncertain section.", fontsize=11)
    page.insert_text((60, 130), "3", fontsize=14)
    page.insert_text((100, 130), "METHODOLOGY", fontsize=14)
    page.insert_textbox(
        pymupdf.Rect(60, 160, 530, 260),
        "Methodology evidence. " * 8,
        fontsize=11,
    )
    page.insert_text((60, 310), "3.1", fontsize=11)
    x = 100.0
    for text, size in [("I", 11), ("NPUT ", 9), ("L", 11), ("AYER", 9)]:
        page.insert_text((x, 310), text, fontsize=size)
        x += pymupdf.get_text_length(text, fontsize=size)
    page.insert_textbox(
        pymupdf.Rect(60, 340, 530, 500),
        "Input layer evidence. " * 8,
        fontsize=11,
    )
    page.insert_text((60, 550), "III.", fontsize=11)
    page.insert_text((100, 550), "SYSTEM DESIGN", fontsize=11)
    page.insert_text((60, 575), "A.", fontsize=11, fontname="heit")
    page.insert_text((100, 575), "Component Overview", fontsize=11, fontname="heit")
    page.insert_textbox(
        pymupdf.Rect(60, 600, 530, 740),
        "Component evidence. " * 8,
        fontsize=11,
    )
    path = root / "headings.pdf"
    document.save(path)
    document.close()
    chunks, _ = extract_chunks(
        path, paper(title="A Retrieval Pipeline"), lambda text: len(text.split())
    )
    method = next(chunk for chunk in chunks if "Methodology evidence." in chunk.text)
    inputs = next(chunk for chunk in chunks if "Input layer evidence." in chunk.text)
    continuation = next(chunk for chunk in chunks if "Continuation with uncertain" in chunk.text)
    components = next(chunk for chunk in chunks if "Component evidence." in chunk.text)
    assert method.section == "3 METHODOLOGY"
    assert inputs.section == "3.1 INPUT LAYER"
    assert continuation.section == ""
    assert components.section == "A. Component Overview"
    assert all(chunk.section != "A Retrieval Pipeline" for chunk in chunks)


def test_targeted_parse_filters_before_limit_and_preserves_unselected_papers(workspace):
    root, database = workspace
    before = paper(id="2501.00001")
    target = paper(id="2501.99999")
    save_paper(database, before)
    save_paper(database, target)
    assert download(database, root, client=Client(pdf_bytes(TEXT))) == {"downloaded": 2}
    with pytest.raises(ValueError, match="Unknown paper ID"):
        parse(
            database,
            root,
            paper_ids=[target.id, "unknown"],
            count_tokens=lambda text: len(text.split()),
        )
    assert parse(
        database,
        root,
        limit=1,
        paper_ids=[target.id, target.id],
        count_tokens=lambda text: len(text.split()),
        ocr="off",
    ) == {"parsed": 1}
    index = RetrievalIndex(database)
    try:
        statuses = {record.id: record.status for record in index.list_papers()}
        assert statuses == {before.id: "downloaded", target.id: "parsed"}
        assert {chunk.paper_id for chunk in index.list_chunks()} == {target.id}
        with connect(database) as db:
            reports = dict(db.execute("SELECT key,value FROM corpus_meta WHERE key LIKE 'parse:%'"))
        assert list(reports) == [f"parse:{target.id}"]
        report = json.loads(reports[f"parse:{target.id}"])
        assert report["page_count"] == 1
        assert report["qualification"] == "complete"
        assert report["ocr"]["mode"] == "off"
    finally:
        index.close()


def test_ingestion_cli_forwards_ocr_targets_and_incremental_snapshot(
    workspace, monkeypatch, capsys
):
    root, database = workspace
    calls = []

    def fake_parse(*args, **kwargs):
        calls.append(("parse", args, kwargs))
        return {"parsed": 2}

    def fake_build(*args, **kwargs):
        calls.append(("index", args, kwargs))
        return {"status": "built"}

    monkeypatch.setattr(ingest, "parse", fake_parse)
    monkeypatch.setattr(ingest, "build_embeddings", fake_build)
    ingest.main(
        [
            "parse",
            "--database",
            str(database),
            "--data",
            str(root),
            "--limit",
            "2",
            "--force",
            "--ocr",
            "required",
            "--allow-partial",
            "--paper-id",
            "one",
            "--paper-id",
            "two",
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"parsed": 2}
    assert calls[-1] == (
        "parse",
        (database, root),
        {
            "limit": 2,
            "force": True,
            "ocr": "required",
            "allow_partial": True,
            "paper_ids": ["one", "two"],
        },
    )
    previous = root / "archived.sqlite"
    ingest.main(
        [
            "index",
            "--database",
            str(database),
            "--force",
            "--previous-database",
            str(previous),
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"status": "built"}
    assert calls[-1] == ("index", (database,), {"force": True, "previous_database": previous})


@pytest.mark.parametrize("rollback", [False, True])
def test_bulk_chunk_cleanup_is_bounded_atomic_and_keeps_other_papers(workspace, rollback):
    _, database = workspace
    target, survivor = paper(id="target"), paper(id="survivor")
    for record in (target, survivor):
        save_paper(database, record)
    chunks = [
        Chunk(
            id=f"passage-{number}",
            paper_id=target.id if number < 50 else survivor.id,
            title="Study",
            text=f"Evidence passage {number}",
            page_start=1,
            page_end=1,
            source_url=target.source_url,
        )
        for number in range(60)
    ]
    with connect(database) as db:
        db.execute("UPDATE papers SET parse_key='retained'")
        for chunk in chunks:
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (
                    chunk.id,
                    chunk.paper_id,
                    chunk.model_dump_json(),
                ),
            )
            db.execute(
                "INSERT INTO provenance VALUES (?,?)",
                (
                    chunk.id,
                    json.dumps([{"page": 1, "block": chunk.id}]),
                ),
            )
        # FTS rowids deliberately differ from chunks rowids.
        for chunk in reversed(chunks):
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (
                    chunk.id,
                    chunk.title,
                    chunk.section,
                    chunk.text,
                ),
            )
        survivor_fts = [
            tuple(row)
            for row in db.execute(
                "SELECT rowid,id,text FROM chunks_fts WHERE id IN "
                "(SELECT id FROM chunks WHERE paper_id=?) ORDER BY rowid",
                (survivor.id,),
            )
        ]
    traced = []
    try:
        with connect(database) as db:
            db.set_trace_callback(traced.append)
            ingest._clear_chunks(db, target.id)
            db.set_trace_callback(None)
            if rollback:
                raise RuntimeError("Simulated replacement failure")
    except RuntimeError:
        assert rollback
    deletes = [sql for sql in traced if sql.startswith("DELETE FROM chunks_fts WHERE")]
    assert len(deletes) == 1
    with connect(database) as db:
        expected = 60 if rollback else 10
        assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == expected
        assert db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == expected
        assert db.execute("SELECT count(*) FROM provenance").fetchone()[0] == expected
        assert [
            tuple(row)
            for row in db.execute(
                "SELECT rowid,id,text FROM chunks_fts WHERE id IN "
                "(SELECT id FROM chunks WHERE paper_id=?) ORDER BY rowid",
                (survivor.id,),
            )
        ] == survivor_fts
        keys = dict(db.execute("SELECT id,parse_key FROM papers"))
        assert keys == {"target": "retained" if rollback else None, "survivor": "retained"}
        if not rollback:
            empty_trace = []
            db.set_trace_callback(empty_trace.append)
            ingest._clear_chunks(db, target.id)
            db.set_trace_callback(None)
            assert not any(sql.startswith("DELETE FROM chunks_fts") for sql in empty_trace)


def test_forced_reparse_replaces_searchable_text_and_provenance(workspace):
    root, database = workspace
    record = paper()
    save_paper(database, record)
    download(database, root, client=Client(pdf_bytes("ObsoleteMarker\n" + TEXT)))

    def counter(text):
        return len(text.split())

    assert parse(database, root, count_tokens=counter) == {"parsed": 1}
    index = RetrievalIndex(database)
    try:
        assert index.search("ObsoleteMarker", mode="lexical")
        record = index.list_papers()[0]
        content = pdf_bytes("ReplacementMarker\n" + TEXT)
        pdf_path(root, record).write_bytes(content)
        record.sha256 = hashlib.sha256(content).hexdigest()
        save_paper(database, record)
        assert parse(database, root, count_tokens=counter, force=True) == {"parsed": 1}
        assert not index.search("ObsoleteMarker", mode="lexical")
        assert index.search("ReplacementMarker", mode="lexical")
        with connect(database) as db:
            ids = {row[0] for row in db.execute("SELECT id FROM chunks")}
            assert {row[0] for row in db.execute("SELECT id FROM chunks_fts")} == ids
            assert {row[0] for row in db.execute("SELECT chunk_id FROM provenance")} == ids
    finally:
        index.close()
