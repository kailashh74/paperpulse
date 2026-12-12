# PaperPulse

PaperPulse tracks AI research from arXiv and answers questions with links and excerpts from retrieved papers.

- Hybrid search combines MiniLM and FAISS with BM25 and reciprocal rank fusion. Keyword search recognizes abbreviations such as LLM and RAG.
- Recent-paper search supports publication windows such as today, this week, and the last 30 days.
- Ask displays the excerpts supplied to the answer model. Semantic Scholar provides a fallback for weak local matches.
- Compare papers displays method and evaluation excerpts from two to five indexed abstracts and exports the comparison as CSV.
- Daily arXiv refreshes run while the app is open. Manual refresh is available from the app.

## Getting started

```sh
python -m pip install -r requirements.txt
python live_ingest.py
python -m streamlit run app.py
```

The first ingestion builds a local index and can take several minutes. Set GROQ_API_KEY in your environment or in a local .env file for generated answers and digests. Use PAPERPULSE_MODEL to select a Groq model.

Place local PDFs in a docs directory and run python ingest.py to add token-aware chunks.

## Evaluation

Run python evaluation.py --save for the 20-query retrieval benchmark. Hit@k counts queries with at least one keyword-scored match in the first k results. Run python test_recent.py for the date and topic regression check. Run python test_app.py after creating the local index for an app smoke test with mocked generation.

## Author

Kailash S  
B.Tech Artificial Intelligence & Data Science (Medical Engineering)  
Amrita Vishwa Vidyapeetham
