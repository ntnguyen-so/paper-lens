"""Self-contained sample corpus seeder for quickstart testing without PDF parsing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paper_lens.models import Chunk, Paper
from paper_lens.retrieval import (
    DatabaseTarget,
    build_embeddings,
    connect,
    initialize,
    lexical_text,
    snapshot_path,
)

DEMO_PARSER_VERSION = "demo-seed-v1"


@dataclass(frozen=True)
class _SeedPassage:
    section: str
    page: int
    text: str


@dataclass(frozen=True)
class _SeedPaper:
    id: str
    title: str
    authors: tuple[str, ...]
    abstract: str
    published: str
    license: str
    source_url: str
    pdf_url: str
    topic: str
    passages: tuple[_SeedPassage, ...]


DEMO_PAPERS: tuple[_SeedPaper, ...] = (
    _SeedPaper(
        id="demo:2309.12871",
        title="AnglE-optimized Text Embeddings",
        authors=("Xianming Li", "Jing Li"),
        abstract=(
            "Cosine similarity suffers from gradient saturation near -1 and +1 during "
            "embedding training. AnglE optimizes angle differences in complex space to "
            "mitigate cosine saturation and improves Spearman correlation on STS benchmarks."
        ),
        published="2023-09-22",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2309.12871",
        pdf_url="https://arxiv.org/pdf/2309.12871",
        topic="retrieval",
        passages=(
            _SeedPassage(
                section="1 Introduction",
                page=1,
                text=(
                    "Existing text embedding models commonly train with a cosine similarity "
                    "objective, which exhibits saturation zones where gradients vanish as "
                    "cosine values approach -1 or +1. AnglE addresses cosine saturation by "
                    "projecting sentence representations into complex space and optimizing "
                    "the angle difference between paired texts."
                ),
            ),
            _SeedPassage(
                section="3 Method",
                page=3,
                text=(
                    "AnglE splits each pooled hidden state into real and imaginary components "
                    "and combines three training terms: an in-batch negative contrastive loss, "
                    "a cosine objective for ranked pairs, and an angle objective computed via "
                    "complex division. The complex angle term remains sensitive in regions "
                    "where standard cosine similarity saturates."
                ),
            ),
            _SeedPassage(
                section="4 Experiments",
                page=5,
                text=(
                    "On the standard seven-task STS benchmark (STS 2012-2016, STS-B, and "
                    "SICK-R), AnglE-BERT-base reaches an average Spearman correlation of "
                    "86.44%, outperforming SimCSE-BERT-base (81.57%) and SBERT baselines "
                    "under identical evaluation splits."
                ),
            ),
        ),
    ),
    _SeedPaper(
        id="demo:2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=(
            "Patrick Lewis",
            "Ethan Perez",
            "Aleksandra Piktus",
            "Fabio Petroni",
            "Vladimir Karpukhin",
        ),
        abstract=(
            "Retrieval-Augmented Generation (RAG) pairs a parametric sequence-to-sequence "
            "generator with a non-parametric dense Wikipedia index accessed via Dense "
            "Passage Retrieval, improving factual accuracy on open-domain question answering."
        ),
        published="2020-05-22",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2005.11401",
        pdf_url="https://arxiv.org/pdf/2005.11401",
        topic="rag",
        passages=(
            _SeedPassage(
                section="2 Methods",
                page=2,
                text=(
                    "RAG combines a pre-trained Dense Passage Retriever (DPR) bi-encoder over "
                    "a 21-million-passage Wikipedia dump with a BART-Large sequence-to-sequence "
                    "generator (400M parameters). Two marginalization variants are evaluated: "
                    "RAG-Sequence conditions the entire output sequence on the same retrieved "
                    "document, whereas RAG-Token allows each generated token to attend to a "
                    "different retrieved passage."
                ),
            ),
            _SeedPassage(
                section="4 Results",
                page=5,
                text=(
                    "On Natural Questions open-domain QA, RAG-Sequence achieves 44.5 exact "
                    "match (EM) and RAG-Token achieves 44.1 EM, outperforming closed-book "
                    "T5-11B (34.5 EM) while requiring fewer parameters. On TriviaQA, "
                    "RAG-Sequence reaches 56.8 EM on the open test split."
                ),
            ),
            _SeedPassage(
                section="4.4 Index Hot-Swapping",
                page=7,
                text=(
                    "Because world knowledge resides in the non-parametric document index, "
                    "updating the Wikipedia index from a 2016 snapshot to a 2018 snapshot "
                    "changes answers to time-dependent questions without retraining the "
                    "parametric BART weights, achieving 70% accuracy on updated world leaders."
                ),
            ),
        ),
    ),
    _SeedPaper(
        id="demo:2004.04906",
        title="Dense Passage Retrieval for Open-Domain Question Answering",
        authors=(
            "Vladimir Karpukhin",
            "Barlas Oguz",
            "Sewon Min",
            "Patrick Lewis",
            "Ledell Wu",
        ),
        abstract=(
            "Dense Passage Retrieval (DPR) shows that dual BERT-base bi-encoders trained "
            "on question-passage pairs with in-batch and BM25 hard negatives outperform "
            "Lucene BM25 on open-domain retrieval benchmarks."
        ),
        published="2020-04-10",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2004.04906",
        pdf_url="https://arxiv.org/pdf/2004.04906",
        topic="retrieval",
        passages=(
            _SeedPassage(
                section="3 Dense Passage Retriever",
                page=2,
                text=(
                    "DPR uses two independent BERT-base encoders: a question encoder E_Q and "
                    "a passage encoder E_P that map inputs to 768-dimensional vectors. "
                    "Similarity is measured by the inner product between question and passage "
                    "embeddings, enabling sub-linear lookup with FAISS over 21M Wikipedia passages."
                ),
            ),
            _SeedPassage(
                section="5 Experiments",
                page=5,
                text=(
                    "Top-20 passage retrieval accuracy on Natural Questions reaches 78.4% for "
                    "DPR trained with in-batch negatives plus one BM25 hard negative per "
                    "question, compared with 59.1% for Lucene BM25 alone. Combining BM25 and "
                    "DPR scores in a hybrid linear sum raises Natural Questions top-20 "
                    "accuracy to 78.0% on single-dataset training and improves WebQuestions "
                    "from 73.2% to 75.1%."
                ),
            ),
            _SeedPassage(
                section="5.2 Negative Sampling Ablation",
                page=6,
                text=(
                    "Training with 128 in-batch negatives improves top-20 retrieval accuracy on "
                    "Natural Questions development data by more than 4 points over random "
                    "negatives, and adding a single high-scoring BM25 negative that does not "
                    "contain the answer span yields the highest accuracy across all five datasets."
                ),
            ),
        ),
    ),
    _SeedPaper(
        id="demo:2106.09685",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        authors=(
            "Edward J. Hu",
            "Yelong Shen",
            "Phillip Wallis",
            "Zeyuan Allen-Zhu",
            "Yuanzhi Li",
        ),
        abstract=(
            "Low-Rank Adaptation (LoRA) freezes pretrained transformer weights and injects "
            "trainable rank-decomposition matrices into each layer, cutting trainable "
            "parameters and optimizer memory without adding inference latency."
        ),
        published="2021-06-17",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2106.09685",
        pdf_url="https://arxiv.org/pdf/2106.09685",
        topic="adaptation",
        passages=(
            _SeedPassage(
                section="4 Our Method",
                page=4,
                text=(
                    "For a pretrained weight matrix W_0 in R^(d x k), LoRA constrains the "
                    "update to a low-rank decomposition Delta W = B A where B is in R^(d x r), "
                    "A is in R^(r x k), and rank r << min(d, k). Matrix A uses random Gaussian "
                    "initialization and B is initialized to zero so Delta W is zero at start "
                    "of training. At deployment, B A merges directly into W_0 with zero extra "
                    "inference latency."
                ),
            ),
            _SeedPassage(
                section="5 Empirical Experiments",
                page=6,
                text=(
                    "On GPT-3 175B, applying LoRA with rank r=4 to attention projections W_q "
                    "and W_v reduces trainable parameters by 10,000x (from 175B to 4.7M) and "
                    "cuts GPU memory consumption by 3x (from 1.2TB to 350GB). On WikiSQL, "
                    "LoRA reaches 74.0% validation accuracy versus 73.8% for full fine-tuning."
                ),
            ),
            _SeedPassage(
                section="7 Understanding Low-Rank Updates",
                page=10,
                text=(
                    "Adapting both W_q and W_v simultaneously with rank r=4 outperforms "
                    "adapting a single weight matrix with rank r=8 under the same parameter "
                    "budget (18M parameters on GPT-3), indicating that distributing rank "
                    "across query and value projections is more effective than increasing rank "
                    "on a single projection."
                ),
            ),
        ),
    ),
    _SeedPaper(
        id="demo:2103.10320",
        title=(
            "A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers"
        ),
        authors=(
            "Pradeep Dasigi",
            "Kyle Lo",
            "Iz Beltagy",
            "Arman Cohan",
            "Noah A. Smith",
            "Matt Gardner",
        ),
        abstract=(
            "QASPER contains 5,049 information-seeking questions over 1,585 NLP papers "
            "written by practitioners reading only titles and abstracts, paired with "
            "full-text evidence paragraphs and explicit unanswerable annotations."
        ),
        published="2021-03-18",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2103.10320",
        pdf_url="https://arxiv.org/pdf/2103.10320",
        topic="evaluation",
        passages=(
            _SeedPassage(
                section="2 Dataset Collection",
                page=2,
                text=(
                    "QASPER comprises 5,049 questions across 1,585 NLP papers from the S2ORC "
                    "corpus. Question writers saw only the paper title and abstract so queries "
                    "reflect genuine information needs rather than lexical overlap with body "
                    "text. Separate NLP practitioners read the full paper to select minimal "
                    "evidence paragraphs and write extractive, abstractive, yes/no, or "
                    "unanswerable responses."
                ),
            ),
            _SeedPassage(
                section="3 Dataset Analysis",
                page=4,
                text=(
                    "Across QASPER annotations, 55.5% of answerable questions require evidence "
                    "from multiple paragraphs or sections, and 10.2% of questions are labeled "
                    "unanswerable because the paper omits the requested experimental detail. "
                    "Evidence-grounded evaluation scores both evidence F1 and answer F1."
                ),
            ),
            _SeedPassage(
                section="5 Baseline Experiments",
                page=7,
                text=(
                    "A Longformer-Encoder-Decoder (LED-base) model trained jointly for "
                    "evidence selection and answer generation reaches 23.94 evidence F1 and "
                    "32.80 answer F1 on the QASPER test set, far behind human agreement "
                    "(71.62 evidence F1 and 60.95 answer F1), highlighting the difficulty of "
                    "document-level scientific retrieval and abstention."
                ),
            ),
        ),
    ),
    _SeedPaper(
        id="demo:2310.11511",
        title="Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        authors=(
            "Akari Asai",
            "Zeqiu Wu",
            "Yizhong Wang",
            "Avirup Sil",
            "Hannaneh Hajishirzi",
        ),
        abstract=(
            "Self-RAG trains a single language model to retrieve passages on demand and "
            "generate special reflection tokens that verify passage relevance, factual "
            "support, and overall response utility."
        ),
        published="2023-10-17",
        license="http://creativecommons.org/licenses/by/4.0/",
        source_url="https://arxiv.org/abs/2310.11511",
        pdf_url="https://arxiv.org/pdf/2310.11511",
        topic="rag",
        passages=(
            _SeedPassage(
                section="3 Self-RAG Framework",
                page=3,
                text=(
                    "Unlike standard retrieve-then-generate pipelines that always fetch a "
                    "fixed number of passages, Self-RAG predicts a Retrieve token on demand "
                    "and critiques each candidate passage and generated segment using three "
                    "critique tokens: ISREL (passage relevance), ISSUP (whether the claim is "
                    "fully, partially, or not supported by the passage), and ISUSE (response "
                    "utility on a 1 to 5 scale)."
                ),
            ),
            _SeedPassage(
                section="5 Experimental Results",
                page=6,
                text=(
                    "Self-RAG 7B achieves 54.9% accuracy on PopQA and 72.4% accuracy on "
                    "PubHealth fact verification, outperforming Llama2-Chat 13B with standard "
                    "retrieval augmentation (45.7% on PopQA and 60.1% on PubHealth). Self-RAG "
                    "13B further improves citation precision on ASQA to 70.3%."
                ),
            ),
            _SeedPassage(
                section="6 Analysis",
                page=8,
                text=(
                    "Ablating the ISSUP support critique causes citation precision on ASQA "
                    "to drop by more than 12 percentage points, showing that explicit "
                    "segment-level verification reduces unsupported claims during grounded "
                    "generation."
                ),
            ),
        ),
    ),
)


def _seed_sha256(seed: _SeedPaper) -> str:
    payload = {
        "id": seed.id,
        "title": seed.title,
        "passages": [{"section": p.section, "page": p.page, "text": p.text} for p in seed.passages],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def seed_demo_corpus(
    database: str | Path | DatabaseTarget,
    *,
    reset: bool = False,
    with_embeddings: bool = False,
    encoder: Any = None,
) -> dict[str, Any]:
    """Initialize PostgreSQL corpus tables and load the bundled sample papers.

    The operation is idempotent by default (re-running updates the bundled demo
    papers in place without creating duplicates). Pass ``reset=True`` to clear
    all rows in the target schema before seeding.
    """
    initialize(database)
    total_chunks = 0
    with connect(database) as db:
        if reset:
            db.execute("DELETE FROM chunks_fts")
            db.execute("DELETE FROM provenance")
            db.execute("DELETE FROM chunks")
            db.execute("DELETE FROM papers")
            db.execute("DELETE FROM corpus_meta")

        for seed in DEMO_PAPERS:
            digest = _seed_sha256(seed)
            paper = Paper(
                id=seed.id,
                title=seed.title,
                authors=list(seed.authors),
                abstract=seed.abstract,
                published=seed.published,
                license=seed.license,
                source_url=seed.source_url,
                pdf_url=seed.pdf_url,
                topic=seed.topic,
                status="parsed",
                error=None,
                sha256=digest,
            )
            parse_key = hashlib.sha256(
                f"{DEMO_PARSER_VERSION}:{seed.id}:{digest}".encode()
            ).hexdigest()

            db.execute(
                "DELETE FROM chunks_fts WHERE id IN (SELECT id FROM chunks WHERE paper_id=?)",
                (paper.id,),
            )
            db.execute(
                "DELETE FROM provenance WHERE chunk_id IN (SELECT id FROM chunks WHERE paper_id=?)",
                (paper.id,),
            )
            db.execute("DELETE FROM chunks WHERE paper_id=?", (paper.id,))
            db.execute(
                "INSERT INTO papers(id,payload,parse_key) VALUES (?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, "
                "parse_key=excluded.parse_key",
                (paper.id, paper.model_dump_json(), parse_key),
            )

            for index, passage in enumerate(seed.passages, start=1):
                chunk = Chunk(
                    id=f"{paper.id}:p{passage.page}:{index}",
                    paper_id=paper.id,
                    title=paper.title,
                    text=passage.text,
                    section=passage.section,
                    page_start=passage.page,
                    page_end=passage.page,
                    source_url=paper.source_url,
                    license=paper.license,
                )
                locator = [
                    {
                        "page": passage.page,
                        "block": index,
                        "bbox": [
                            72.0,
                            80.0 + index * 96.0,
                            540.0,
                            164.0 + index * 96.0,
                        ],
                        "kind": "text",
                    }
                ]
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
                    (chunk.id, json.dumps(locator)),
                )
                total_chunks += 1

            parse_report = {
                "parser": DEMO_PARSER_VERSION,
                "qualification": "complete",
                "extraction_flags": [],
                "chunks": len(seed.passages),
            }
            db.execute(
                "INSERT INTO corpus_meta VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"parse:{paper.id}", json.dumps(parse_report)),
            )
            db.execute(
                "INSERT INTO corpus_meta VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (
                    f"paper:{paper.id}",
                    json.dumps({"source": DEMO_PARSER_VERSION, "bundled": True}),
                ),
            )

        db.execute(
            "INSERT INTO corpus_meta VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (
                "selection_rule",
                json.dumps(
                    {
                        "source": DEMO_PARSER_VERSION,
                        "bundled": True,
                        "papers": len(DEMO_PAPERS),
                    }
                ),
            ),
        )

    summary: dict[str, Any] = {
        "status": "seeded",
        "reset": reset,
        "papers": len(DEMO_PAPERS),
        "chunks": total_chunks,
        "embeddings": "skipped",
        "ready_commands": [
            "paper-lens stats",
            'paper-lens search "retrieval" --mode lexical',
            "paper-lens serve --port 8090",
        ],
    }
    if with_embeddings:
        snapshot_path(database).parent.mkdir(parents=True, exist_ok=True)
        summary["embeddings"] = build_embeddings(database, encoder=encoder, force=reset)
    return summary
