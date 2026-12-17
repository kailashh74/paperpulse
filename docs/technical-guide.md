# Technical guide

[Return to PaperPulse](../README.md)

## Reproducing the retrieval baseline

Run these commands from the repository root after installing the requirements. The first run needs the MiniLM weights, pinned in encoder.py. Subsequent runs can use the local model cache.

```powershell
python baseline.py
python test_pipeline.py
python test_recent.py
```

The baseline creates an isolated temporary index, compares semantic and hybrid retrieval, and checks every target rank against [the reference results](../benchmark/baseline.json). Use the following commands to keep a sample index for a Streamlit smoke test in a fresh checkout. Choose a new directory each time.

```powershell
python baseline.py --build sample-index
$env:PAPERPULSE_DATA_DIR = (Resolve-Path sample-index).Path
$env:PAPERPULSE_AUTO_REFRESH = '0'
python test_app.py
python -m streamlit run app.py
```

Open a new PowerShell window for normal live ingestion. The sample has titles only, so date filters, digests and comparison excerpts require the live corpus. The smoke test mocks Groq. For a live rebuild in a separate folder, set PAPERPULSE_DATA_DIR to a new absolute directory and run python live_ingest.py. The refresh paginates across the seven categories, overlapping the last successful date by seven days to catch late postings.

### Fixed known-paper benchmark

The fixture contains 300 arXiv titles and IDs sampled from the local research collection with seed 17, restricted to records with ASCII titles and explicit IDs. Each of the 30 manually authored paraphrases has one intended paper. The target is a known item, and other relevant papers may exist. Queries are development examples for diagnosing ranking errors. Keep a separate unseen set for final model selection.

| Retrieval | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Mean | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic | 26/30 | 30/30 | 30/30 | 0.9250 | 16.2 ms | 22.9 ms |
| Hybrid | 20/30 | 24/30 | 25/30 | 0.7381 | 20.9 ms | 24.9 ms |

Hit@k counts queries where the target appears in the first k items. MRR@10 averages reciprocal rank, with zero for a miss. The ranks array follows queries.json order and null marks a miss. Latency covers one warm local retrieval per query, excluding index construction and generation. Timings vary by hardware and load. The reference run used Windows, Python 3.13, sentence-transformers 5.5.1, torch 2.14.0, transformers 5.9.0, numpy 2.4.4, faiss-cpu 1.14.2 and rank-bm25 0.2.2.

For experiments, run `python baseline.py --record candidate.json` and compare ranks by query. Keep the reference file frozen. The older `python evaluation.py --save` command evaluates 20 keyword-scored questions on the active collection. Its scores depend on corpus contents and have different relevance criteria.

### Index and retrieval architecture

- fetchers.py retrieves records. live_ingest.py and ingest.py feed storage.py, which serializes writers, validates the new pair and publishes it through active_index.json. A failed publication leaves the previous generation active.
- retriever.py loads a single index and metadata pair. Both benchmarks call its retrieve method. routing.py handles date filters, follow-ups, external fallback and the excerpts used by app.py.
- The fixed benchmark measures local search. It excludes routing, answer generation and citation accuracy.

### Retrieval experiments

Run `python retrieval_experiment.py` for development queries, then `python retrieval_experiment.py --split heldout` for the 18 distinct held-out targets. Add `--models` to include E5-small-v2 and a cross-encoder on the top 20 MiniLM candidates. The optional models use separate in-memory indexes or candidate lists. The first model run requires a download.

All five development targets missed by equal-weight RRF scored zero for BM25 and ranked first or second for MiniLM. Their fused ranks were 14, 25, 14, 15 and 14 in query order. Doubling the candidate pool reduced hybrid Hit@10 from 25/30 to 24/30. Weighting semantic ranks four times as heavily with RRF constant 10 recovered 30/30, with lower MRR than semantic search alone (0.9083 versus 0.9250).

On 18 held-out known-paper queries, semantic search put 18 targets in the top five, versus 14 for the original fusion. The live corpus gave a different result on 20 keyword-scored topic questions. Hybrid search found a keyword match in the top five for 19 questions, versus 14 for semantic search. These evaluations address different search intents. The held-out queries were written from titles in the same 300-paper collection. Larger, independently judged workloads are needed to estimate generalization.

| Held-out method | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Mean / p95 CPU search |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM semantic | 16/18 | 18/18 | 18/18 | 0.9185 | 16 / 19 ms |
| BM25 | 11/18 | 13/18 | 14/18 | 0.6543 | 1 / 2 ms |
| Original RRF | 13/18 | 14/18 | 14/18 | 0.7407 | 17 / 19 ms |
| Weighted RRF, 4:1, constant 10 | 14/18 | 17/18 | 18/18 | 0.8611 | 17 / 19 ms |
| E5-small-v2 | 17/18 | 18/18 | 18/18 | 0.9630 | 30 / 35 ms |
| MiniLM with cross-encoder on top 20 | 15/18 | 16/18 | 17/18 | 0.8524 | 231 / 289 ms |

Warm title-only measurements use two OpenMP threads. On this run, building the 300-title index took 2.03 s for MiniLM and 4.16 s for E5. Each used 460,800 bytes of vector data. Model parameters occupied 86.6 MiB and 127.3 MiB, respectively. E5 gained one first-place hit on held-out queries and had slightly lower development MRR (0.9204 versus 0.9250). MiniLM remains the default given the small sample, faster CPU search, and compatibility with the existing corpus. The reranker added latency and reduced held-out ranking quality.

## Title matching and confidence

The CPU training experiment pairs the first abstract sentence with the title of the same paper. The 720 paper IDs are disjoint from the 300-title benchmark. A seeded paper-level split allocates 480 papers to training, 120 to validation, and 120 to testing. Each positive title is paired with its eight highest-scoring incorrect training titles. Four contrastive training epochs update a linear query adapter over frozen MiniLM embeddings. Run `python train_retrieval.py` to reproduce the experiment with the committed embedding snapshot and pinned base encoder.

| Test | Pretrained MiniLM | Trained adapter |
| --- | ---: | ---: |
| Abstract sentence → title, Hit@1 | 98/120 | 100/120 |
| Abstract sentence → title, Hit@10 | 114/120 | 117/120 |
| Abstract sentence → title, MRR@10 | 0.8580 | 0.8770 |
| 18 manually phrased held-out queries, Hit@1 | 16/18 | 16/18 |
| 18 manually phrased held-out queries, MRR@10 | 0.9185 | 0.9213 |

The adapter is experimental. The manual test showed no increase in first-place hits. The app retains pretrained embeddings. In the React **Find a paper** workflow, it retrieves a semantic shortlist and compares the query against distinct candidate titles. A logistic model uses top title similarity and the gap to the runner-up. The validation split selects the decision threshold. Test cases include the correct target and a second search with that target removed.

On 240 test decisions (98 correct top results), precision was 0.805, recall 0.714, F1 0.757, AUROC 0.880 and Brier score 0.134. There were 17 false accepts and 28 false rejects. This benchmark uses small, controlled candidate pools and proxy descriptions. The title-match label is an aid to finding a paper. Factual support for a statement requires checking the cited passage. The full precision–recall and calibration summaries are in `experiments/results.json`.

## Full text and research reviews

Place text-based PDFs under `docs/` and run `python ingest.py`. Ingestion preserves page numbers, recognized section headings and the file digest. Token offsets keep chunks within MiniLM's input limit with a 64-token overlap. Re-ingesting a changed document replaces its indexed passages through the generation manifest. Image-only pages need OCR before ingestion. Multi-column layouts and unusual section headings may require checking the page in the viewer.

A review retrieves evidence in three passes. The last pass targets missing limitations or additional evaluation evidence. The comparison table groups quoted passages by source and facet. Opposing reported directions for a shared metric are flagged for manual comparison of datasets and conditions. A reported limitation can yield a follow-up question. Publication-year counts describe the selected sources only. Bibliography passages and title-only records are excluded from evidence extraction.

Each evidence item carries its source ID, passage digest, exact character offset and page when available. **Verify passage** checks the displayed quote against the current index. **Open page** resolves a local PDF only when its bytes match the indexed digest. These checks establish attribution. They do not establish that a study's conclusion is true or that a suggested research question is novel. The browser reading list is stored in the active browser profile.

### Data flow

```mermaid
flowchart LR
    A[arXiv abstracts] --> I[Ingestion]
    P[Local PDFs] --> I
    I --> S[FAISS and metadata generation]
    S --> R[Retriever]
    R --> F[FastAPI research workspace]
    R --> T[Streamlit assistant]
    F --> M[Fine-tuned FLAN-T5 Small]
    F --> Q[Local Qwen3 4B]
    Q --> V
    M --> V[Evidence checks and cited survey]
    V --> E[Passage verification and Markdown export]
```

### Reproduce, test and demonstrate

```powershell
python -m unittest -v test_pipeline test_workspace
python test_recent.py
python baseline.py
$env:PAPERPULSE_AUTO_REFRESH = '0'
python test_app.py
```

The Streamlit smoke test needs an indexed corpus. The full browser test needs the historical reading set, recent papers and Qwen3 4B running in Ollama. With the research API running, `python -m pip install playwright` and `python test_browser.py --channel msedge` exercise real browser interactions on a machine with Edge. Other platforms can install Chromium via `python -m playwright install chromium` and omit the channel argument.

For a demo, open **Transformers & attention** in Study, reveal the answer and follow a citation. In Research, search for a question and select **Write survey**. Verify the passage, compare methods and results, and export the report. Choose Full-text PDFs in the filters to inspect a page citation.

The local-first deployment uses one Uvicorn worker and persistent model/index storage. The API schema is available at `/openapi.json` and interactive documentation at `/docs`. To try the Docker configuration on a machine with Docker:

```powershell
docker build -t paperpulse .
docker run --rm -v paperpulse-data:/data -v paperpulse-models:/cache paperpulse python live_ingest.py --demo
docker run --rm -p 127.0.0.1:8765:8000 -v paperpulse-data:/data -v paperpulse-models:/cache paperpulse
```

For full-text viewing in a container, also mount the local PDF directory at `/app/docs`. The build context excludes local credentials, downloaded PDFs and indexes. The GitHub Actions workflow runs retrieval, API, PDF and Streamlit checks on pushes and pull requests. Public multi-user hosting would additionally need access controls and resource limits. The supplied configuration targets a private local library.

## Survey model and evidence

The saved run used 192 papers, with 160 for training and 32 for validation. Augmentation and pairing yielded 274 training tasks and 56 validation tasks. Updating 3,147,264 parameters for three epochs reduced validation loss from 0.452 to 0.154. The seed, losses, model revision and weight digest are recorded in `experiments/survey_training.json`.

Run `python train_survey.py` to reproduce the CPU training run from the saved examples. The training script freezes the encoder and earlier decoder blocks, then optimizes the last decoder block with AdamW. Weak labels come from removing introductory language in author-reported findings. Paired examples teach separate attribution of two findings. Training and validation are partitioned by paper before pairing. The 300 retrieval benchmark papers and 720 earlier adapter papers are excluded. The checkpoint with the lowest validation loss is stored in `experiments/survey_decoder.safetensors`. Loss measures prediction of these constructed references. Independent expert ratings of survey quality are still needed.

The survey retrieves sources across three passes and prioritizes papers covering multiple concepts in the question. The model reads selected evidence and drafts individual findings and paired comparisons. Number, qualification, negation and word-overlap checks filter the drafts. Rejected summaries use a marked direct quotation, and unsupported comparisons are omitted. Counts of shared evaluation terms come from the source passages. Each citation points to its source and passage number, such as [2.1] for the first passage of the second paper. **Verify passage** checks the exact indexed wording. Readers should assess whether the interpretation follows from that wording.

With the local server running and a populated research collection, run `python test_survey_live.py` to check the saved weights and responses for three survey questions. This verifies every linked excerpt against the active index.

## Corpus management

`python catalog.py --target 50000` pages backwards through arXiv metadata until the library reaches the requested number of distinct research IDs. The optional `--archive PATH` form supplements completed live pages with a deterministic sample from a local Parquet split of [TheDima's arXiv computer-science metadata archive](https://huggingface.co/datasets/TheDima/arxiv-cs-2022-2026). The archive spans January 2022 to July 2026. The resulting collection is a sample, with gaps in historical coverage. It includes abstracts and only the full papers indexed separately with `python ingest.py`.

The backfill stores page and embedding checkpoints under the ignored `.catalog/` directory. New research records use normalized MiniLM title vectors for candidate search. BM25 reads both titles and abstracts through a compact inverted index. Previously indexed records retain their existing vectors. The writer validates a separate FAISS and metadata generation before switching the active manifest. PDF passages are counted separately.

Run `python live_ingest.py --daily` from an OS scheduler for background updates while the app is closed. The app checks on startup and hourly while running. Both paths share a writer lock and a daily success marker. An interrupted fetch leaves the last successful date in place. `python live_ingest.py` triggers an immediate manual refresh. The target is an initial size and daily ingestion can increase the count. Refreshes retain the last two successful daily snapshots alongside separately created backfills and PDF imports.
