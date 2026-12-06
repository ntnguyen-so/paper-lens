"""Conservative, resumable arXiv OAI acquisition and page/block PDF extraction.

Native tables and optional integrated OCR retain page locators, not semantic guarantees.
Equations, figures and complex column order still require review. No abstract fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from paper_lens.corpus_policy import CHUNK_TARGET_TOKENS, EMBEDDING_INPUT_LIMIT_TOKENS
from paper_lens.extraction import ExtractionError, extract_pages, ocr_capability
from paper_lens.models import Chunk, Paper
from paper_lens.retrieval import (
    ENCODER_REPOSITORY,
    ENCODER_REVISION,
    MODEL,
    RetrievalIndex,
    _model_directory,
    build_embeddings,
    connect,
    embedding_text,
    initialize,
    lexical_text,
    token_count,
)

OAI = "https://oaipmh.arxiv.org/oai"
PARSER_VERSION = "pymupdf-native-tables-ocr-v6"
USER_AGENT = "PaperLens/0.1 (research corpus; serial requests; local evidence search)"
NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}
TOPICS = {
    "rag": r"\bretrieval.augmented\b|\bgrounded generation\b|\bgrounding\b.*\blanguage\b",
    "retrieval": r"\bretrieval\b|\brerank\w*\b|\bbi.encoder\b|\bdense passage\b",
    "adaptation": r"\blora\b|\bparameter.efficient\b|\bfine.tun\w*\b|\bquantiz\w*\b|"
    r"\bspeculative decod\w*\b|\blanguage model inference\b",
    "evaluation": r"\b(?:evaluat\w*|benchmark\w*|robustness)\b.*"
    r"\b(?:language model|llm|retrieval|rag)\b",
}


def allowed_license(value: str) -> bool:
    parsed = urlparse(value.strip().lower())
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname in {"creativecommons.org", "www.creativecommons.org"}
        and bool(
            re.fullmatch(
                r"/(?:licenses/by/(?:2\.0|2\.5|3\.0|4\.0)|"
                r"publicdomain/zero/1\.0)/?",
                parsed.path,
            )
        )
    )


def topic_for(title: str, abstract: str, categories: str) -> str | None:
    if not set(categories.split()) & {"cs.AI", "cs.CL", "cs.IR", "cs.LG", "stat.ML"}:
        return None
    text = f"{title} {abstract}".lower()
    if "cs.IR" not in categories.split() and not re.search(
        r"\b(?:language models?|llms?|natural language|text|documents?|passages?|"
        r"machine translation|question answering|information retrieval|rag)\b",
        text,
    ):
        return None
    for candidate in (title.lower(), text):
        topic = next(
            (name for name, pattern in TOPICS.items() if re.search(pattern, candidate)), None
        )
        if topic:
            return topic
    return None


def save_paper(database: str | Path, paper: Paper) -> None:
    with connect(database) as db:
        db.execute(
            "INSERT INTO papers(id,payload) VALUES (?,?) "
            "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (paper.id, paper.model_dump_json()),
        )


def _clear_chunks(db: Any, paper_id: str) -> None:
    if db.execute("SELECT 1 FROM chunks WHERE paper_id=? LIMIT 1", (paper_id,)).fetchone():
        # Delete old lexical rows in one set-based statement before replacing passages.
        db.execute(
            "DELETE FROM chunks_fts WHERE id IN (SELECT id FROM chunks WHERE paper_id=?)",
            (paper_id,),
        )
        db.execute(
            "DELETE FROM provenance WHERE chunk_id IN (SELECT id FROM chunks WHERE paper_id=?)",
            (paper_id,),
        )
    db.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
    db.execute("UPDATE papers SET parse_key=NULL WHERE id=?", (paper_id,))


def pdf_path(data: Path, paper: Paper) -> Path:
    return data / "pdfs" / f"{paper.id.replace('/', '_')}.pdf"


class PoliteClient:
    """One connection, serial requests, bounded retries and an explicit delay."""

    def __init__(self, *, delay: float = 3, client: Any = None):
        self.delay = max(3, delay)
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=90,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
        )
        self.last_request = 0.0
        self._robots: RobotFileParser | None = None

    def close(self) -> None:
        self.client.close()

    def get(self, url: str, *, params: dict | None = None) -> httpx.Response:
        for attempt in range(4):
            time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                response = self.client.get(url, params=params)
                if response.status_code not in {429, 500, 502, 503, 504}:
                    response.raise_for_status()
                    return response
                retry = response.headers.get("Retry-After", "")
                try:
                    seconds = float(retry)
                except ValueError:
                    try:
                        seconds = (parsedate_to_datetime(retry) - datetime.now(UTC)).total_seconds()
                    except (ValueError, TypeError):
                        seconds = 0
                if seconds > 120:
                    raise RuntimeError(f"Server requests Retry-After={seconds}s; retry later")
                if attempt < 3:
                    time.sleep(max(seconds, 3 * 2**attempt))
                else:
                    response.raise_for_status()
            except httpx.TransportError:
                if attempt == 3:
                    raise
                time.sleep(3 * 2**attempt)
        raise RuntimeError("Request retries exhausted")

    def check_pdf_policy(self) -> None:
        if self._robots is None:
            response = self.get("https://arxiv.org/robots.txt")
            parser = RobotFileParser()
            parser.parse(response.text.splitlines())
            self._robots = parser
            crawl_delay = parser.crawl_delay(USER_AGENT) or parser.crawl_delay("*")
            if isinstance(crawl_delay, (int, float)) and crawl_delay > 0:
                self.delay = max(self.delay, float(crawl_delay))
        if not self._robots.can_fetch(USER_AGENT, "https://arxiv.org/pdf/2501.00001"):
            raise RuntimeError("arXiv robots.txt disallows PDF acquisition for this client")


def _text(node: ET.Element, name: str) -> str:
    return " ".join((node.findtext(f"a:{name}", default="", namespaces=NS)).split())


def papers_from_oai(xml: str) -> tuple[list[tuple[Paper, dict]], str | None]:
    root = ET.fromstring(xml)
    error = root.find("o:error", NS)
    if error is not None:
        if error.attrib.get("code") == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"OAI error {error.attrib.get('code')}: {error.text}")
    records = []
    for record in root.findall(".//o:record", NS):
        node = record.find("o:metadata/a:arXiv", NS)
        if node is None:
            continue
        title, abstract, license_url = (
            _text(node, key) for key in ("title", "abstract", "license")
        )
        categories = _text(node, "categories")
        topic = topic_for(title, abstract, categories)
        if not topic or not allowed_license(license_url):
            continue
        identifier = _text(node, "id")
        if not re.fullmatch(
            r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", identifier
        ):
            continue
        authors = []
        for author in node.findall("a:authors/a:author", NS):
            authors.append(
                " ".join(filter(None, [_text(author, "forenames"), _text(author, "keyname")]))
            )
        paper = Paper(
            id=identifier,
            title=title,
            authors=authors,
            abstract=abstract,
            published=_text(node, "created"),
            license=license_url,
            source_url=f"https://arxiv.org/abs/{identifier}",
            pdf_url=f"https://arxiv.org/pdf/{identifier}",
            topic=topic,
        )
        records.append(
            (
                paper,
                {
                    "categories": categories,
                    "updated": _text(node, "updated"),
                    "oai_datestamp": record.findtext("o:header/o:datestamp", namespaces=NS),
                    "license_source": OAI,
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "version_note": "OAI omits PDF version; SHA256 pins downloaded bytes",
                },
            )
        )
    token = root.findtext(".//o:resumptionToken", namespaces=NS)
    return records, token.strip() if token and token.strip() else None


def discover(
    database: str | Path,
    data: Path,
    *,
    limit: int = 50,
    since: str = "2025-01-01",
    max_pages: int = 100,
    client: PoliteClient | None = None,
) -> dict:
    initialize(database)
    cache = data / "metadata"
    cache.mkdir(parents=True, exist_ok=True)
    existing = {paper.id for paper in RetrievalIndex(database).list_papers(limit=10000)}
    topics = Counter(paper.topic for paper in RetrievalIndex(database).list_papers(limit=10000))
    topic_cap = max(1, math.ceil(limit * 0.4))
    preexisting_excess = {
        topic: count - topic_cap for topic, count in topics.items() if count > topic_cap
    }
    original_count = len(existing)
    own = client is None
    client = client or PoliteClient()
    token = None
    pages = 0
    try:
        while len(existing) < limit and pages < max_pages:
            params = (
                {"verb": "ListRecords", "resumptionToken": token}
                if token
                else {
                    "verb": "ListRecords",
                    "metadataPrefix": "arXiv",
                    "set": "cs",
                    "from": since,
                }
            )
            key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
            path = cache / f"{key}.xml"
            fresh_cache = path.exists() and time.time() - path.stat().st_mtime < 86400
            xml = (
                path.read_text(encoding="utf-8")
                if fresh_cache
                else client.get(OAI, params=params).text
            )
            records, next_token = papers_from_oai(xml)
            path.write_text(xml, encoding="utf-8")
            pages += 1
            for paper, provenance in records:
                if paper.id in existing or topics[paper.topic] >= topic_cap:
                    continue
                save_paper(database, paper)
                with connect(database) as db:
                    db.execute(
                        "INSERT INTO corpus_meta VALUES (?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (
                            f"paper:{paper.id}",
                            json.dumps(provenance),
                        ),
                    )
                existing.add(paper.id)
                topics[paper.topic] += 1
                if len(existing) >= limit:
                    break
            if not next_token or next_token == token:
                break
            token = next_token
    finally:
        if own:
            client.close()
    with connect(database) as db:
        db.execute(
            "INSERT INTO corpus_meta VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (
                "selection_rule",
                json.dumps(
                    {
                        "categories": ["cs.AI", "cs.CL", "cs.IR", "cs.LG", "stat.ML"],
                        "requires_language_or_text_context_or_cs_IR": True,
                        "title_then_abstract_patterns": TOPICS,
                        "target_topic_fraction": 0.4,
                        "per_topic_admission_cap": topic_cap,
                        "cap_scope": "New admissions only; existing papers are never evicted",
                        "preexisting_topic_excess": preexisting_excess,
                        "since_oai_datestamp": since,
                        "target": limit,
                    }
                ),
            ),
        )
    return {
        "papers": len(existing),
        "added": len(existing) - original_count,
        "pages": pages,
        "target": limit,
        "complete": len(existing) >= limit,
    }


def download(
    database: str | Path,
    data: Path,
    *,
    limit: int = 1000,
    client: PoliteClient | None = None,
) -> dict:
    own = client is None
    client = client or PoliteClient()
    counts: Counter = Counter()
    papers = RetrievalIndex(database).list_papers(limit=limit)
    try:
        client.check_pdf_policy()
        for paper in papers:
            path = pdf_path(data, paper)
            if not allowed_license(paper.license):
                paper.status, paper.error = "rejected", "License is not CC BY or CC0"
                save_paper(database, paper)
                with connect(database) as db:
                    _clear_chunks(db, paper.id)
                counts["rejected"] += 1
                continue
            if path.exists() and paper.sha256 == hashlib.sha256(path.read_bytes()).hexdigest():
                with connect(database) as db:
                    row = db.execute(
                        "SELECT value FROM corpus_meta WHERE key=?", (f"download:{paper.id}",)
                    ).fetchone()
                    fresh = db.execute(
                        "SELECT payload FROM papers WHERE id=?", (paper.id,)
                    ).fetchone()
                if row:
                    audit = json.loads(row[0])
                    if fresh is None:
                        raise RuntimeError("Paper metadata disappeared during download")
                    paper = Paper.model_validate_json(fresh[0])
                    previous_urls = (paper.source_url, paper.pdf_url)
                    version = _pin_version(paper, audit.get("content_disposition") or "")
                    audit.update(version)
                    with connect(database) as db:
                        db.execute(
                            "UPDATE corpus_meta SET value=? WHERE key=?",
                            (json.dumps(audit), f"download:{paper.id}"),
                        )
                    if previous_urls != (paper.source_url, paper.pdf_url):
                        save_paper(database, paper)
                counts["cached"] += 1
                continue
            temporary = path.with_suffix(".pdf.part")
            try:
                response = client.get(paper.pdf_url)
                content = response.content
                content_type = response.headers.get("content-type", "").split(";")[0].lower()
                if content_type not in {"application/pdf", "application/octet-stream"}:
                    raise ValueError(f"Expected PDF content-type, received {content_type}")
                if not content.startswith(b"%PDF-") or b"%%EOF" not in content[-4096:]:
                    raise ValueError("Response is not a complete PDF")
                import pymupdf

                with pymupdf.open(stream=content, filetype="pdf") as document:
                    if not len(document) or document.needs_pass:
                        raise ValueError("PDF is empty or encrypted")
                    version = _pin_version(
                        paper,
                        response.headers.get("content-disposition", ""),
                        document[0].get_text(),
                    )
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_bytes(content)
                temporary.replace(path)
                paper.sha256 = hashlib.sha256(content).hexdigest()
                paper.status, paper.error = "downloaded", None
                with connect(database) as db:
                    _clear_chunks(db, paper.id)
                    db.execute(
                        "INSERT INTO corpus_meta VALUES (?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (
                            f"download:{paper.id}",
                            json.dumps(
                                {
                                    "url": str(response.url),
                                    "content_disposition": response.headers.get(
                                        "content-disposition"
                                    ),
                                    "retrieved_at": datetime.now(UTC).isoformat(),
                                    "sha256": paper.sha256,
                                    **version,
                                }
                            ),
                        ),
                    )
                counts["downloaded"] += 1
            except Exception as error:
                paper.status, paper.error = "download_failed", str(error)[:1000]
                counts["failed"] += 1
            finally:
                temporary.unlink(missing_ok=True)
            save_paper(database, paper)
    finally:
        if own:
            client.close()
    return dict(counts)


def _pin_version(paper: Paper, content_disposition: str, stamp: str = "") -> dict:
    base_id = re.sub(r"v\d+$", "", paper.id)
    header = re.search(re.escape(base_id) + r"(v\d+)\.pdf\b", content_disposition)
    pdf = re.search(r"arxiv:\s*" + re.escape(base_id) + r"(v\d+)\b", stamp, re.I)
    if header and pdf and header.group(1) != pdf.group(1):
        raise ValueError("PDF stamp and response filename disagree on arXiv version")
    version = header or pdf
    if version is not None:
        identifier = base_id + version.group(1)
        paper.source_url = f"https://arxiv.org/abs/{identifier}"
        paper.pdf_url = f"https://arxiv.org/pdf/{identifier}"
    return {
        "version": version.group(1) if version is not None else None,
        "version_source": "response_filename" if header else "pdf_stamp" if pdf else "unknown",
    }


def _is_heading(
    first: str,
    *,
    emphasized: bool,
    in_references: bool,
    allow_generic: bool = True,
) -> bool:
    if len(first) >= 120 or first.endswith((".", "!", "?", ",", ";")):
        return False
    appendix = bool(re.fullmatch(r"appendix(?:\s+[A-Z](?:\.\d+)*)?", first, re.I))
    lettered = bool(re.fullmatch(r"[A-Z](?:\.\d+)*\.?\s+[A-Z][^,;.!?]+", first))
    if re.match(r"^[A-Z]\.\s", first) and len(first.split()) < 3:
        lettered = False
    explicit_appendix = bool(re.match(r"^appendix\s+[A-Z](?:\.\d+)*[:.\s]", first, re.I))
    if in_references:
        # A cited title or an author's initials must not reopen evidence retrieval.
        return appendix or (emphasized and (lettered or explicit_appendix))
    named = bool(
        re.fullmatch(
            r"(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+)?"
            r"(?:abstract|introduction|references|bibliography|"
            r"related work|methods?|results|experiments|discussion|conclusions?|"
            r"limitations|acknowledg[e]?ments)",
            first,
            re.I,
        )
    )
    numbered = bool(re.match(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+[A-Za-z]", first))
    words = first.split()
    generic = (
        len(words) <= 12
        and bool(re.fullmatch(r"[A-Z][A-Za-z\s/&-]*", first))
        and (len(words) >= 2 or (first.istitle() and len(first) >= 6))
    )
    return (
        named
        or appendix
        or (
            emphasized
            and (numbered or explicit_appendix or (allow_generic and (lettered or generic)))
        )
    )


def _line_emphasized(
    style: list,
    text: str,
    body_size: float,
    *,
    allow_italic: bool = False,
) -> bool:
    total = sum(weight for _, _, weight in style)
    prominent = sum(
        weight
        for size, flags, weight in style
        if flags & 16 or (allow_italic and flags & 2) or size > body_size + 0.5
    )
    sizes = [size for size, _, weight in style if weight]
    small_caps = (
        text.isupper()
        and bool(re.search(r"[A-Z]{3}", text))
        and bool(sizes)
        and max(sizes) >= body_size - 0.2
        and (min(sizes) < max(sizes) * 0.9 or allow_italic)
    )
    return (
        bool(sizes)
        and max(sizes) >= body_size - 0.2
        and ((total > 0 and prominent >= total * 0.8) or small_caps)
    )


def _heading_details(
    text: str,
    styles: list,
    body_size: float,
    *,
    allow_generic: bool,
    in_references: bool,
    paper_title: str,
) -> tuple[str, str, int] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first, consumed = lines[0], 1
    inline_abstract = re.match(r"^abstract\s*[—–:-]\s*(.+)", first, re.I)
    if inline_abstract:
        return "Abstract", "\n".join([inline_abstract.group(1), *lines[1:]]), 0
    title_index = 0
    if len(lines) > 1 and re.fullmatch(r"(?:\d+(?:\.\d+)*|[A-Z]|[IVXLCDM]+)\.?", first):
        first += " " + lines[1]
        consumed, title_index = 2, 1
    labeled = bool(re.match(r"^(?:\d+(?:\.\d+)*|[A-Z]|[IVXLCDM]+)\.?\s+", first))
    emphasized = _line_emphasized(
        styles[title_index] if title_index < len(styles) else [],
        lines[title_index],
        body_size,
        allow_italic=labeled,
    )
    if emphasized:
        while consumed < len(lines) and consumed < len(styles):
            following = lines[consumed]
            if (
                len(first) + len(following) >= 120
                or following.endswith((".", "!", "?", ",", ";"))
                or re.match(r"^(?:\d+(?:\.\d+)*|[A-Z]|[IVXLCDM]+)\.?(?:\s+|$)", following)
                or not _line_emphasized(
                    styles[consumed],
                    following,
                    body_size,
                    allow_italic=labeled,
                )
            ):
                break
            first += " " + following
            consumed += 1
    normalized = " ".join(re.findall(r"\w+", first.casefold()))
    normalized_title = " ".join(re.findall(r"\w+", paper_title.casefold()))
    if len(normalized) >= 15 and normalized in normalized_title:
        return None
    if not _is_heading(
        first,
        emphasized=emphasized,
        in_references=in_references,
        allow_generic=allow_generic,
    ):
        return None
    return first, "\n".join(lines[consumed:]), consumed


def extract_chunks(
    path: Path, paper: Paper, count_tokens: Any, *, ocr: str = "auto", allow_partial: bool = False
) -> tuple[list[Chunk], dict]:
    pages, font_weights, extraction_report = extract_pages(
        path, ocr=ocr, allow_partial=allow_partial
    )
    body_size = font_weights.most_common(1)[0][0] if font_weights else 0
    furniture: Counter = Counter()
    for blocks in pages:
        furniture.update(
            {
                re.sub(r"\d+", "#", block[3]).strip()
                for block in blocks
                if block[2][1] < 60 or block[2][3] > block[4] - 60
            }
        )
    repeated = {text for text, count in furniture.items() if count >= max(3, len(pages) // 2)}
    chunks: list[Chunk] = []
    provenance: dict = {}
    section = ""
    section_page = 0
    body_started = False
    buffer: list[str] = []
    locators: list[dict] = []
    warnings = {
        **extraction_report,
        "removed_furniture": len(repeated),
        "parser": PARSER_VERSION,
        "reading_order": "Native PDF content stream; no geometric row sorting",
        "limitations": "Native detected table rows/columns; optional integrated Tesseract OCR. "
        "Figure captions are retained but figure pixels, plots and diagrams are not interpreted. "
        "No equation understanding or guaranteed multi-column reading order. "
        "Extraction completeness is not semantic or human verification.",
    }

    def make(text: str, location: list[dict]) -> Chunk:
        identity = f"{paper.id}:{paper.sha256}:{section}:{json.dumps(location)}:{text}"
        return Chunk(
            id=hashlib.sha256(identity.encode()).hexdigest()[:24],
            paper_id=paper.id,
            title=paper.title,
            text=text,
            section=section,
            page_start=location[0]["page"],
            page_end=location[-1]["page"],
            source_url=paper.source_url,
            license=paper.license,
        )

    def emit() -> None:
        nonlocal buffer, locators
        if buffer:
            chunk = make("\n\n".join(buffer), locators)
            chunks.append(chunk)
            provenance[chunk.id] = locators
            buffer, locators = [], []

    def fits(text: str, maximum: int = CHUNK_TARGET_TOKENS) -> bool:
        return count_tokens(f"{paper.title}\n{section}\n{text}".strip()) <= maximum

    def split_table(text: str, location: dict, grid: list[list[str]]) -> list[tuple[str, dict]]:
        if len(grid) < 2 or len(grid[0]) < 2:
            raise ExtractionError(
                "Detected table has no qualified header and data rows", warnings
            )
        caption = [location["caption"]] if location.get("caption") else []
        header, data_rows = grid[0], grid[1:]

        def render(rows: list[list[str]], columns: list[int] | None = None) -> str:
            selected = columns or list(range(len(header)))
            return "\n".join(
                [
                    *caption,
                    " | ".join(header[index] for index in selected),
                    *(" | ".join(row[index] for index in selected) for row in rows),
                ]
            )

        def located(
            *,
            row_start: int,
            row_end: int,
            column_start: int = 0,
            column_end: int | None = None,
            header_repeated: bool,
            column_sliced: bool = False,
        ) -> dict:
            effective_end = len(header) - 1 if column_end is None else column_end
            selected_columns = (
                list(range(1, len(header) + 1))
                if not column_sliced
                else [1, *range(column_start + 1, effective_end + 2)]
            )
            return {
                **location,
                "table_data_row_start": row_start,
                "table_data_row_end": row_end,
                "table_selected_columns": selected_columns,
                "table_header_repeated": header_repeated,
                "table_column_sliced": column_sliced,
            }

        if fits(text):
            return [
                (
                    text,
                    located(
                        row_start=1,
                        row_end=len(data_rows),
                        header_repeated=False,
                    ),
                )
            ]
        pieces: list[tuple[str, dict]] = []
        pending: list[list[str]] = []
        pending_start = 1

        def flush_pending() -> None:
            nonlocal pending
            if not pending:
                return
            pieces.append(
                (
                    render(pending),
                    located(
                        row_start=pending_start,
                        row_end=pending_start + len(pending) - 1,
                        header_repeated=bool(pieces),
                    ),
                )
            )
            pending = []

        for row_number, row in enumerate(data_rows, 1):
            candidate = [*pending, row]
            if fits(render(candidate)):
                if not pending:
                    pending_start = row_number
                pending = candidate
                continue
            flush_pending()
            if fits(render([row])):
                pending_start, pending = row_number, [row]
                continue
            if len(header) < 2 or not row[0]:
                raise ExtractionError(
                    "Detected table row cannot be column-sliced safely", warnings
                )
            start = 1
            while start < len(header):
                end = start + 1
                columns = [0, start]
                if not fits(render([row], columns)):
                    warnings["qualification"] = "partial"
                    warnings["extraction_flags"].append(
                        f"page:{location['page']}:table_cell_exceeds_budget"
                    )
                    raise ExtractionError(
                        "A table cell plus its row and column labels exceeds the passage token "
                        "budget; the structured table cannot be indexed safely",
                        warnings,
                    )
                while end < len(header) and fits(render([row], [0, *range(start, end + 1)])):
                    end += 1
                column_end = end - 1
                columns = [0, *range(start, column_end + 1)]
                pieces.append(
                    (
                        render([row], columns),
                        located(
                            row_start=row_number,
                            row_end=row_number,
                            column_start=start,
                            column_end=column_end,
                            header_repeated=True,
                            column_sliced=True,
                        ),
                    )
                )
                start = end
        flush_pending()
        return pieces

    if count_tokens(paper.title) > 160:
        raise ValueError("Title metadata too long for safe passage token budget")
    for blocks in pages:
        for page, block_id, bbox, text, height, block_styles, extraction in blocks:
            if section.casefold() == "abstract" and page > section_page:
                emit()
                section = ""
            if (
                extraction["kind"] == "text"
                and (bbox[1] < 60 or bbox[3] > height - 60)
                and (re.sub(r"\d+", "#", text).strip() in repeated)
            ):
                continue
            grid = extraction.get("_grid")
            public_extraction = {
                key: value for key, value in extraction.items() if not key.startswith("_")
            }
            location = {"page": page, "block": block_id, "bbox": bbox, **public_extraction}
            if extraction["kind"] in {"table", "figure_caption"}:
                emit()
                structured_pieces = (
                    split_table(text, location, grid)
                    if extraction["kind"] == "table"
                    else [(text, location)]
                )
                for piece, piece_location in structured_pieces:
                    buffer.append(piece)
                    locators.append(piece_location)
                    emit()
                continue
            while text and extraction["kind"] == "text":
                in_references = bool(
                    re.fullmatch(
                        r"(?:\d+[.\s]*)?(?:references|bibliography)",
                        section,
                        re.I,
                    )
                )
                heading = _heading_details(
                    text,
                    block_styles,
                    body_size,
                    allow_generic=body_started or page > 1,
                    in_references=in_references,
                    paper_title=paper.title,
                )
                if heading is None:
                    break
                emit()
                section, text, consumed = heading
                block_styles = block_styles[consumed:]
                section_page, body_started = page, True
            if not text:
                continue
            if re.fullmatch(r"(?:\d+[.\s]*)?(?:references|bibliography)", section, re.I):
                continue
            text_pieces = [text]
            if not fits(text):
                text_pieces = []
                units = re.findall(r"\S+\s*", text)
                start = 0
                while start < len(units):
                    if not fits(units[start]):
                        raise ValueError("Unbreakable PDF token exceeds passage budget")
                    low, high = start + 1, len(units)
                    while low < high:
                        middle = (low + high + 1) // 2
                        if fits("".join(units[start:middle]).rstrip()):
                            low = middle
                        else:
                            high = middle - 1
                    text_pieces.append("".join(units[start:low]).rstrip())
                    start = low
            for piece in text_pieces:
                if buffer and not fits("\n\n".join([*buffer, piece])):
                    emit()
                buffer.append(piece)
                locators.append(location)
    emit()
    if not chunks or sum(len(chunk.text) for chunk in chunks) < 100:
        raise ExtractionError(
            "PDF has insufficient extractable text; no abstract fallback", warnings
        )
    if any(count_tokens(embedding_text(chunk)) > EMBEDDING_INPUT_LIMIT_TOKENS for chunk in chunks):
        raise ValueError("Chunk exceeds model input budget")
    warnings["chunks"] = len(chunks)
    return chunks, {"chunks": provenance, "report": warnings}


def load_parse_token_counter(encoder: Any = None) -> Callable[[str], int]:
    """Load the same pinned tokenizer without allocating an ONNX inference session."""
    if encoder is not None:
        return partial(token_count, encoder)
    from tokenizers import Tokenizer

    root = _model_directory(ENCODER_REPOSITORY, ENCODER_REVISION, ("tokenizer.json",))
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_truncation()

    def count(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count


def parse(
    database: str | Path,
    data: Path,
    *,
    limit: int = 1000,
    encoder: Any = None,
    count_tokens: Any = None,
    force: bool = False,
    ocr: str = "auto",
    allow_partial: bool = False,
    paper_ids: list[str] | None = None,
) -> dict:
    import pymupdf

    if ocr not in {"auto", "off", "required"}:
        raise ValueError("ocr must be auto, off or required")
    if paper_ids is None:
        papers = RetrievalIndex(database).list_papers(limit=limit)
    else:
        papers = []
        with connect(database) as db:
            for paper_id in dict.fromkeys(paper_ids):
                row = db.execute("SELECT payload FROM papers WHERE id=?", (paper_id,)).fetchone()
                if row is None:
                    raise ValueError(f"Unknown paper ID: {paper_id}")
                papers.append(Paper.model_validate_json(row[0]))
        papers = papers[: max(0, min(limit, 10000))]
    ocr_identity = ocr_capability().get("model") if ocr != "off" else None
    counts: Counter = Counter()
    counter = count_tokens
    for paper in papers:
        path = pdf_path(data, paper)
        if not paper.sha256 or not path.exists() or not allowed_license(paper.license):
            continue
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        key = hashlib.sha256(
            json.dumps(
                [
                    PARSER_VERSION,
                    pymupdf.VersionBind,
                    MODEL,
                    checksum,
                    paper.title,
                    paper.source_url,
                    paper.license,
                    ocr,
                    allow_partial,
                    ocr_identity,
                ]
            ).encode()
        ).hexdigest()
        with connect(database) as db:
            previous = db.execute("SELECT parse_key FROM papers WHERE id=?", (paper.id,)).fetchone()
        if (
            not force
            and previous
            and previous[0] == key
            and paper.status in {"parsed", "parsed_partial"}
        ):
            counts["cached"] += 1
            continue
        try:
            if checksum != paper.sha256:
                raise ValueError("PDF checksum differs from downloaded manifest; redownload")
            if counter is None:
                counter = load_parse_token_counter(encoder)
            chunks, provenance = extract_chunks(
                path, paper, counter, ocr=ocr, allow_partial=allow_partial
            )
            partial_extraction = provenance["report"]["qualification"] != "complete"
            paper.status = "parsed_partial" if partial_extraction else "parsed"
            paper.error = (
                "Partial extraction; inspect persisted parse report" if partial_extraction else None
            )
            with connect(database) as db:
                _clear_chunks(db, paper.id)
                for chunk in chunks:
                    db.execute(
                        "INSERT INTO chunks VALUES (?,?,?)",
                        (chunk.id, paper.id, chunk.model_dump_json()),
                    )
                    db.execute(
                        "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                        (
                            chunk.id,
                            lexical_text(chunk.title),
                            lexical_text(chunk.section),
                            lexical_text(chunk.text),
                        ),
                    )
                    db.execute(
                        "INSERT INTO provenance VALUES (?,?)",
                        (chunk.id, json.dumps(provenance["chunks"][chunk.id])),
                    )
                db.execute(
                    "UPDATE papers SET payload=?,parse_key=? WHERE id=?",
                    (paper.model_dump_json(), key, paper.id),
                )
                db.execute(
                    "INSERT INTO corpus_meta VALUES (?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (f"parse:{paper.id}", json.dumps(provenance["report"])),
                )
            counts["partial" if partial_extraction else "parsed"] += 1
        except Exception as error:
            paper.status, paper.error = "parse_failed", str(error)[:1000]
            save_paper(database, paper)
            with connect(database) as db:
                _clear_chunks(db, paper.id)
                report = (
                    {**error.report, "parser": PARSER_VERSION, "error": str(error)[:1000]}
                    if isinstance(error, ExtractionError)
                    else {
                        "parser": PARSER_VERSION,
                        "qualification": "failed",
                        "error": str(error)[:1000],
                    }
                )
                db.execute(
                    "INSERT INTO corpus_meta VALUES (?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (f"parse:{paper.id}", json.dumps(report)),
                )
            counts["failed"] += 1
    return dict(counts)


def _database_argument(value: str) -> str | Path:
    if value.startswith(("postgresql://", "postgres://")) or "=" in value:
        return value
    return Path(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["discover", "download", "parse", "index", "stats"])
    parser.add_argument(
        "--database",
        type=_database_argument,
        default=os.getenv("PAPER_LENS_DATABASE_URL"),
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--since", default="2025-01-01")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--ocr", choices=["auto", "off", "required"], default="auto")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--paper-id", action="append", dest="paper_ids")
    parser.add_argument("--previous-database", type=_database_argument)
    args = parser.parse_args(argv)
    if not args.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    initialize(args.database)
    if args.command == "discover":
        result = discover(
            args.database, args.data, limit=args.limit, since=args.since, max_pages=args.max_pages
        )
    elif args.command == "download":
        result = download(args.database, args.data, limit=args.limit)
    elif args.command == "parse":
        result = parse(
            args.database,
            args.data,
            limit=args.limit,
            force=args.force,
            ocr=args.ocr,
            allow_partial=args.allow_partial,
            paper_ids=args.paper_ids,
        )
    elif args.command == "index":
        result = build_embeddings(
            args.database, force=args.force, previous_database=args.previous_database
        )
    else:
        index = RetrievalIndex(args.database)
        try:
            result = index.stats()
        finally:
            index.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
