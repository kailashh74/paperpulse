from fetchers import fetch_papers, fetch_arxiv_papers
from storage import update, paths, BASE

LAST_REFRESH = BASE / ".last_refresh"
from encoder import load_encoder

def run_update():
    docs = fetch_papers() if paths()[0].exists() else fetch_arxiv_papers(days_back=90, max_per_category=500)
    if not docs:
        raise RuntimeError("arXiv returned no usable records for this refresh")
    update(docs, load_encoder)
    LAST_REFRESH.touch()

if __name__ == "__main__":
    run_update()
