# PaperPulse

Study a concept, trace its development through research papers and turn a published limitation into a question you can test. PaperPulse runs locally and links its notes to passages in research abstracts and PDFs.

![PaperPulse Study view with core concepts and weekly publication trends](docs/study.png)

## Explore the workspace

- **Study** connects 15 guided lessons to foundational papers, recent work and self-tests. Select a citation to inspect the passage behind an explanation.
- **Research** searches by topic or title. Open **Research potential** on a paper to explore a possible question, its value, an experiment and related work.
- **Literature surveys** bring findings from several papers together. Check the source passages, save papers to a reading list or export a Markdown report.

The example library contained **50,963 distinct research records** and **102 PDF passages** on 17 December 2026. Its publication dates span 1950–2026 with gaps in coverage. Each installation builds its own library. The repository includes the trained decoder, evaluation data and import tools. Personal PDFs, credentials and generated indexes stay local.

## Quick start

The following commands use PowerShell and Python 3.13. The first run downloads public metadata and model weights.

```powershell
git clone https://github.com/kailashh74/paperpulse.git
cd paperpulse
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe foundations.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8765
```

Open [PaperPulse](http://127.0.0.1:8765) and try **Transformers & attention**. The historical import uses 77 arXiv identifiers and seven journal records from [OpenAlex](https://openalex.org/). The app checks for recent arXiv submissions on startup and once per day while running.

### Enable deeper explanations

Install [Ollama](https://ollama.com/) and run `ollama pull qwen3:4b`. Keep Ollama running locally on port 11434. PaperPulse uses [structured responses](https://docs.ollama.com/capabilities/structured-outputs) from Qwen3 4B for expanded lessons, project suggestions and comparisons. Core lessons, search and the fine-tuned FLAN-T5 Small survey model work independently of Ollama.

### Build your library

Run these commands from the checkout with its virtual environment active.

| Task | Command |
| --- | --- |
| Import a larger arXiv sample | `python catalog.py --target 50000` |
| Fetch new papers now | `python live_ingest.py` |
| Check once daily from an OS scheduler | `python live_ingest.py --daily` |
| Index text-based PDFs placed in `docs/` | `python ingest.py` |

Set `PAPERPULSE_DATA_DIR` before launch to use a separate index. Set `PAPERPULSE_AUTO_REFRESH=0` to disable refreshes in the running app. The optional Streamlit interface runs with `python -m streamlit run app.py` and uses `GROQ_API_KEY` for its hosted chat and digest features.

## How the evidence works

MiniLM and FAISS retrieve semantically similar papers. BM25 scores keyword matches across titles and abstracts. Reciprocal rank fusion combines both rankings. The workspace assigns citations from retrieved records and checks quoted wording against the indexed text. Verification establishes where a passage came from. Check interpretations against the full paper and look for later work before claiming a research gap.

Weekly trends compare topic mentions per 1,000 indexed papers across consecutive seven-day windows. The figures describe the local sample.

## Tests and reproducibility

```powershell
python -m unittest test_pipeline test_workspace
python test_recent.py
python baseline.py
```

The [technical guide](docs/technical-guide.md) covers model training, benchmark results, limitations, browser tests, Docker and index management. The [training report](experiments/survey_training.json) records the selected checkpoint, validation losses and weight digest.

## Author

**Kailash S**<br>
B.Tech Artificial Intelligence & Data Science (Medical Engineering)<br>
Amrita Vishwa Vidyapeetham
