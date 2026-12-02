# Paper Lens

I am building a research assistant that helps engineers find, compare and verify
evidence across a curated collection of AI and machine-learning papers.

The project will compare lexical, dense and hybrid retrieval, then measure whether
reranking improves answers enough to justify its latency and cost. Answers will
link claims to source passages and identify questions the collection cannot answer.

## Project stage

Research and implementation planning. Application code, downloaded papers and
evaluation results will follow after the plan is reviewed.

[Read the research and delivery plan](docs/PLAN.md).

## Planned demonstration

Ask a question, inspect the retrieved passages, open the cited paper and compare
the answer with the baseline. The demonstration will include a question requiring
two papers and a question with insufficient evidence.

## Engineering approach

Start with one Python application, SQLite and an exact vector-search baseline.
Add complexity when a measured failure or deployment constraint justifies it.
Keep retrieval quality, answer quality and operational measurements separate.

## Data and attribution

The public demonstration will use papers with verified redistribution permissions.
Paper licenses remain separate from this project's code license. Original PDFs,
local indexes, credentials and generated runtime data stay outside Git.

Research sources and planned evaluation methods are listed in the
[project plan](docs/PLAN.md#12-research-sources).
