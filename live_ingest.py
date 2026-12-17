import logging
from datetime import date, timedelta

from filelock import FileLock, Timeout

from catalog import collect
from fetchers import ARXIV_API, _parse_arxiv_response
from storage import BASE, key, paths, read_pair, update

LAST_REFRESH = BASE / ".last_refresh"
logger = logging.getLogger(__name__)


def load_encoder():
    # A sign-in check often exits with no work. Only load the model for new titles.
    from encoder import load_encoder as get_model

    return get_model()


def run_update(*, scheduled=False):
    BASE.mkdir(parents=True, exist_ok=True)
    with FileLock(str(BASE / ".refresh.lock"), timeout=0 if scheduled else -1):
        last = (
            date.fromtimestamp(LAST_REFRESH.stat().st_mtime)
            if LAST_REFRESH.exists()
            else None
        )
        if scheduled and last and last >= date.today() and paths()[0].exists():
            return 0
        _, rows = read_pair(*paths())
        existing = {key(r) for r in rows if r.get("type") == "research"}
        # Include late announcements and catch up after the laptop has been offline.
        start = min(last or date.today(), date.today()) - timedelta(days=7)
        docs = collect(existing, None, since=start)
        added = update(docs, load_encoder, daily=True)
        LAST_REFRESH.touch()
        return added


def refresh_loop(stop):
    """Check for a new local calendar day and retry failures hourly."""
    while not stop.is_set():
        try:
            run_update(scheduled=True)
        except Timeout:
            pass
        except Exception:
            logger.exception("Scheduled arXiv refresh failed")
        stop.wait(3600)


def seed_demo():
    import requests

    ids = [
        "2005.11401",
        "2004.04906",
        "2002.08909",
        "2212.10496",
        "2310.11511",
        "2305.06983",
    ]
    response = requests.get(
        ARXIV_API,
        params={"id_list": ",".join(ids), "max_results": len(ids)},
        headers={"User-Agent": "PaperPulse/2.0"},
        timeout=45,
    )
    response.raise_for_status()
    papers = _parse_arxiv_response(response.text)
    if {p["arxiv_id"] for p in papers} != set(ids):
        raise RuntimeError("Incomplete demo response from arXiv. Retry the command.")
    return update(papers, load_encoder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Index six public abstracts for a small working demo",
    )
    parser.add_argument(
        "--daily", action="store_true", help="Skip if this day's refresh has succeeded"
    )
    args = parser.parse_args()
    if args.demo:
        print(f"Added {seed_demo()} demo papers.")
    elif args.daily:
        log_dir = BASE / ".catalog"
        log_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=log_dir / "refresh.log",
            format="%(asctime)s %(levelname)s %(message)s",
            level=logging.INFO,
        )
        try:
            logger.info("Checking for new papers")
            added = run_update(scheduled=True)
            logger.info("Daily check finished. New papers: %d", added)
            print("New records:", added)
        except Timeout:
            logger.info("Another refresh is already in progress")
        except Exception:
            logger.exception("Daily update failed")
            raise
    else:
        print("New records:", run_update())
