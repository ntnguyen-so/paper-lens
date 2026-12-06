# Corpus and Data Pipeline

Paper Lens treats corpus construction as part of the retrieval system, not as a
one-time preprocessing script. Every answer depends on the sequence that selected
the papers, acquired the files, extracted the content, formed the chunks, created
the search artifacts, and published a release. The pipeline therefore preserves
enough identity and provenance to reproduce that sequence and to reject artifacts
that no longer agree.

The shipped research corpus contains 997 papers and 57,860 passages. Of those
papers, 114 completed the parser's strict qualification path and 883 were retained
with an explicit partial status, mainly because complex table layouts could not be
represented safely. Those numbers describe the frozen corpus used by the project;
they are not a claim that every relevant paper was collected or that every visual
element was interpreted correctly.

## 1. Discovery and admission

The acquisition stage queries the arXiv OAI interface and caches each response
under a hash of the request parameters. Topic selection is deterministic: the
record metadata is evaluated against fixed category and text rules rather than an
LLM classifier. The stored selection rule makes it possible to explain why a
record entered a particular corpus build.

A record is admitted only when its license is an accepted Creative Commons
attribution license or CC0. Paper Lens does not infer a license from an author,
venue, or host. The original source identifier, version, retrieval time, license,
and download URL are retained so the acquired document can be traced back to the
record that authorized its use.

Downloads are written to a temporary `.part` file before they replace a cached
artifact. The downloader checks the response type, the PDF marker, and whether
PyMuPDF can open the result. It then records a SHA-256 digest. A cached PDF is
reused only when that digest still agrees with the acquisition record; a file at
the expected path is not accepted merely because it exists.

## 2. Page extraction and qualification

PyMuPDF is the primary extractor. It reads pages, text blocks, coordinates, and
native table structures. Repeated page furniture is detected across the document
and removed so headers and footers do not become retrieval evidence. A qualified
native table becomes a standalone evidence unit rather than being merged with
nearby prose. Its caption and first header row stay with the table; when the table
exceeds the chunk budget, it is split only between complete data rows and the
caption and header are repeated in every continuation chunk. Provenance records the
original table dimensions and the one-based data-row interval represented by each
chunk, so downstream review can check row and column alignment.
External, blank or mismatched headers, missing row labels and replacement
characters produced by failed PDF font decoding reject structured-table evidence.

When a page is empty or the document is scan-dominant, the optional OCR path can
render pages and use pinned Tesseract assets. OCR is not used to conceal a weak
native parse: the extraction report records which method handled each page and
which OCR assets were used. A paper with insufficient extractable full text fails
instead of silently falling back to the abstract.

The extractor deliberately reports limitations that it cannot resolve
deterministically. Native PDF content order can be wrong for multi-column pages;
equations are not semantically interpreted; and complex, merged or otherwise
unqualified table layouts can lose structure. These cases produce warnings or a
partial qualification rather than a false complete result. Figure captions are
isolated and retained with their page and bounding box, but the figure pixels,
axes, plotted marks and diagram geometry are explicitly marked as uninterpreted.
The answer and review prompts may use facts stated in the caption or surrounding
qualified text, but must refuse a visual-only question instead of estimating a
value from an unseen plot.

Reference sections are excluded from answer evidence because citation lists can
produce strong lexical matches without supporting the paper's claims. Evidence
collection can resume for a later appendix, so the exclusion is based on section
transitions rather than truncating every document at the first reference heading.

## 3. Section-aware chunking

Chunking begins from the extracted block stream. A detected heading changes the
active section and flushes the current chunk, which keeps passages aligned with
the document's argument instead of cutting every fixed number of characters.
Paper Lens targets 350 tokens for the complete embedding input:

```text
paper title
section heading
chunk text
```

The limit therefore includes context added around the passage, not only the
passage body. There is no fixed sliding-window overlap. Repeating neighboring
text would increase storage and can make retrieval results appear more diverse
than they are, so the current policy favors distinct section-aware passages.

Oversized prose is split at whitespace boundaries. Tables are handled
differently: they are isolated from prose, complete rows remain atomic, and each
continuation chunk repeats the original caption and header. If one row plus that
context exceeds the target, or the extractor cannot preserve the row/column
structure safely, the paper remains partial or fails qualification rather than
emitting apparently precise evidence.

At query time, table-like questions routed through the default dense mode receive a
bounded lexical rescue. Once one continuation chunk matches, caption/header lookup
collects its siblings and verifies complete one-based row coverage. Minimum and
maximum predicates run only when every source row and column is present; the derived
result records the exact winning cell and its original chunk for citation. If the
grid is incomplete or the requested numeric column is ambiguous, no deterministic
result is emitted.

After chunking, every final embedding input is checked against the encoder's
512-token ceiling. A violating chunk stops the build.

The policy values are defined once in
`src/paper_lens/corpus_policy.py`, used by the parser, and returned by the
`paper-lens stats` command and `/api/stats`. This makes the running artifact
inspectable and prevents the documentation from becoming a second independent
configuration.

## 4. Identity and provenance

Each chunk receives a stable 24-character hexadecimal identifier derived from the
paper identifier, PDF checksum, section, source locators, and chunk text. A text
change, a source-file change, or a locator change therefore produces a different
identity. The identifier is deterministic for the same source and parser output,
which supports incremental rebuilds and release comparisons.

The public chunk model remains compact, while the corpus metadata stores detailed
page, block, bounding-box, and extraction-kind provenance. Parse reports record
page methods, table observations, removed furniture, warnings, parser identity,
and the final qualification. Provenance demonstrates where a passage came from;
it does not prove that the passage is factually correct or that it supports a
later answer.

## 5. PostgreSQL corpus and search artifacts

PostgreSQL stores paper records, chunk payloads, lexical rows, corpus metadata,
acquisition records, download records, and parse reports. Lexical retrieval is
built from the chunk text and its document context.

Dense retrieval uses the pinned `BAAI/bge-small-en-v1.5` encoder artifacts. The
embedding string is exactly the title, section, and chunk text used by the token
budget. Vectors are normalized and stored in a compressed snapshot together with
the ordered chunk identifiers, dimensions, corpus signature, model name, and
encoder identity. An existing vector can be reused only when both the embedding
text and encoder identity are unchanged.

Paper Lens uses exact cosine search over the current corpus snapshot. It does not
claim an approximate nearest-neighbor service or a vector database. Exact search
is a deliberate correctness and operational-simplicity choice for this corpus
size; replacing it would require a measured latency and recall justification.

## 6. Immutable releases

A release binds a PostgreSQL corpus schema, vector snapshot, parse and acquisition
metadata, and encoder identity. Publication verifies that these artifacts agree
before writing a checksummed manifest. Activation then swaps a small checksummed
pointer atomically under a lock.

Requests borrow a release snapshot. An activation or rollback can change the
release used by new requests, but an in-flight request retains the release it
already borrowed. This prevents a single answer from retrieving against one
corpus generation and validating citations against another.

## 7. Relationship to request-time retrieval

Corpus construction determines the evidence units that request-time retrieval can
see. A request pins one release, resolves any selected papers, runs lexical,
dense, or hybrid search, and applies the configured evidence limits. The shipped
defaults allow eight passages for an unscoped question, up to 16 passages for
each selected paper, and at most 32 passages overall within a 32,000-byte evidence
payload.

These are request-time limits, not chunking parameters. The 350-token chunk target
controls how source documents become retrievable units; the 32-passage cap
controls how many of those units can enter one answer attempt.

## 8. Inspecting a build

After loading the development environment, the corpus contract and current
artifact counts can be inspected without reading implementation code:

```bash
paper-lens stats
```

The response includes paper and chunk counts, extraction statuses, topic and year
distributions, dense-index readiness, encoder identity, metadata counts, selection
rules, and the machine-readable `corpus_build` policy. A paper's stored source
record and its chunks can then be inspected through the API or the corresponding
PostgreSQL rows when an extraction issue needs to be traced.

The operational sequence for rebuilding and publishing is documented in
[Operations](06_OPERATIONS.md). The retrieval algorithms and evidence budgets are
documented in [Retrieval Design](05_RETRIEVAL_DESIGN.md).

## 9. Quality boundary

The pipeline establishes artifact identity, reproducibility, traceability, and
explicit handling of known extraction failures. It does not establish that the
corpus is duplicate-free, that every relevant publication was discovered, that
every table or equation was recovered, or that a generated answer is supported.
Those are separate quality questions and require corpus review, retrieval
evaluation, citation validation, and human qualification.
