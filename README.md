# PaperPulse

PaperPulse is a research discovery and reading assistant for AI papers indexed from arXiv. It combines semantic and keyword search, date-filtered discovery, source excerpts, and paper comparison in a Streamlit app.

## Features

- **Hybrid retrieval** combines MiniLM sentence embeddings searched with FAISS and BM25 keyword rankings using reciprocal rank fusion. Search text is normalized for punctuation and common abbreviations such as LLM, RAG, NLP, and GNN.
- **Recent-paper search** understands requests such as “very recent RAG papers,” “papers today,” and “papers from the last 30 days.” Results are filtered by publication date and ranked by topic match.
- **Grounded answers** show the excerpts provided to the answer model, with links to the source papers. Weak local matches can use Semantic Scholar as a fallback.
- **Paper comparison** lets users choose two to five papers and inspect method and evaluation passages from their abstracts. Comparisons can be exported as CSV.
- **Research digest and topic pulse** provide a digest of recent indexed work and keyword-based topic counts.
- **Automatic corpus refresh** checks arXiv daily while the app is running. The app also has a manual refresh action.
- **PDF ingestion** supports local PDFs and creates token-aware chunks with page references.

## How retrieval works

The app embeds a query with `sentence-transformers/all-MiniLM-L6-v2`, retrieves semantic candidates from a FAISS inner-product index, retrieves lexical candidates with BM25, and combines their rankings with reciprocal rank fusion. The answer model receives excerpts from the displayed sources. PaperPulse does not fine-tune the embedding model or answer model.

## Requirements

- Python 3.10 or later
- A Groq API key for generated answers and digests
- Internet access for arXiv refreshes, Semantic Scholar fallback, and first-time model download

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set `GROQ_API_KEY` in the shell or create a local `.env` file in the project directory. You can set `PAPERPULSE_MODEL` to a Groq model available to your account.

Build the initial arXiv index and start the app:

```powershell
python live_ingest.py
python -m streamlit run app.py
```

Initial indexing may take several minutes because arXiv results are fetched and embedded. To add local PDFs, place them under `docs/` and run:

```powershell
python ingest.py
```

## Evaluation and checks

Run the retrieval benchmark with:

```powershell
python evaluation.py --save
```

The included benchmark has 20 queries and uses keyword-based relevance labels. `Hit@k` reports the share of queries with at least one keyword-matching result among the first *k* results. These measurements are a small retrieval check, not a human-rated assessment of answer quality.

Run the recent-query regression check with `python test_recent.py`. Run the Streamlit smoke test with `python test_app.py` after building the local index. The app test mocks Groq generation.

## Index files

The active corpus is stored as a manifest and a matching immutable FAISS index and metadata file. These generated files, local credentials, and benchmark output are excluded from Git. A new checkout creates its own index by running `python live_ingest.py`.

## Project author

Kailash S  
B.Tech Artificial Intelligence & Data Science (Medical Engineering)  
Amrita Vishwa Vidyapeetham
