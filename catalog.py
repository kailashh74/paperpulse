"""Resumable arXiv backfill and date-bounded refresh."""

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests
from filelock import FileLock

from fetchers import ARXIV_API, ARXIV_CATEGORIES, NS, _parse_arxiv_response
from storage import BASE, key, paths, read_pair, update

CACHE = BASE / ".catalog"
PAGE = 1000


def cached_pages(extension):
    """Only API page checkpoints use the SHA-256 digest of the query as a name."""
    return (
        p for p in CACHE.glob("*." + extension) if re.fullmatch(r"[a-f0-9]{64}", p.stem)
    )


def fetch_page(session, start, end, offset, cache):
    cats = " OR ".join("cat:" + cat for cat in ARXIV_CATEGORIES)
    params = {
        "search_query": f"({cats}) AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]",
        "start": offset,
        "max_results": PAGE,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    path = CACHE / (hashlib.sha256(json.dumps(params).encode()).hexdigest() + ".json")
    if cache and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(5):
        time.sleep(3.2 if not attempt else 10 * attempt)
        try:
            response = session.get(ARXIV_API, params=params, timeout=75)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            count = len(root.findall(NS + "entry"))
            total = int(
                root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
            )
            papers = _parse_arxiv_response(response.content)
            if (not count and offset < total) or (count and not papers):
                raise ValueError("Incomplete Atom page")
            result = [papers, count, total]
            if cache:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf-8")
                tmp.replace(path)
            return result
        except (
            requests.RequestException,
            ET.ParseError,
            TypeError,
            ValueError,
        ) as error:
            print("Retrying", start, offset, str(error)[:120], flush=True)
            if attempt == 4:
                raise


def collect(existing, target, since=None):
    CACHE.mkdir(exist_ok=True)
    end = date.today()
    additions = {}
    with requests.Session() as session:
        session.headers.update(
            {"User-Agent": "PaperPulse/3.0 (personal academic library)"}
        )
        while end >= (since or date(2020, 1, 1)):
            start = max(end - timedelta(days=13), since or date(2020, 1, 1))
            offset = 0
            while True:
                batch, count, total = fetch_page(
                    session, start, end, offset, cache=since is None
                )
                for paper in batch:
                    pid = key(paper)
                    if pid not in existing:
                        paper["embedding_input"] = "title"
                        additions[pid] = paper
                    if target and len(existing) + len(additions) >= target:
                        return list(additions.values())
                offset += count
                print(start, end, offset, total, "new", len(additions), flush=True)
                if offset >= total:
                    break
            end = start - timedelta(days=1)
    return list(additions.values())


def historical(path, existing, target):
    """Combine completed live pages with a supplied TheDima arXiv CS metadata split."""
    import pyarrow.parquet as pq

    additions = {}
    for page in sorted(cached_pages("json")):
        for paper in json.loads(page.read_text(encoding="utf-8"))[0]:
            if key(paper) not in existing:
                additions[key(paper)] = paper
    latest = sorted(additions.values(), key=lambda p: p["timestamp"], reverse=True)
    additions = {key(p): p for p in latest[: target - len(existing)]}
    remaining = target - len(existing) - len(additions)
    if remaining:
        # Deterministic sampling avoids taking just the earliest year in a sorted file.
        pool = {}
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            for record in batch.to_pylist():
                if not set(record["categories"]).intersection(ARXIV_CATEGORIES):
                    continue
                pid = record["id"].split("/abs/")[-1]
                if (
                    not re.fullmatch(r"\d{4}\.\d{4,5}", pid)
                    or pid in existing
                    or pid in additions
                ):
                    continue
                title = " ".join(record["title"].split())
                abstract = " ".join(record["summary"].split())
                if len(abstract) < 50 or not title:
                    continue
                names = [author["name"] for author in record["authors"]]
                pool[pid] = {
                    "type": "research",
                    "source": "arXiv",
                    "arxiv_id": pid,
                    "title": title,
                    "text": f"{title}. {abstract}",
                    "timestamp": str(record["published"])[:10],
                    "authors": ", ".join(names[:3])
                    + (" et al." if len(names) > 3 else ""),
                    "fields": record["categories"],
                    "page": "N/A",
                    "citations": 0,
                    "url": "https://arxiv.org/abs/" + pid,
                }
        for pid in sorted(pool, key=lambda k: hashlib.sha256(k.encode()).digest())[
            :remaining
        ]:
            additions[pid] = pool[pid]
    for paper in additions.values():
        paper["embedding_input"] = "title"
    return list(additions.values())


def populate(target=50000, since=None, archive=None):
    BASE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with FileLock(str(BASE / ".refresh.lock")):
        _, rows = read_pair(*paths())
        existing = {key(r) for r in rows if r.get("type") == "research"}
        if since is None and len(existing) >= target:
            return 0
        with ThreadPoolExecutor(max_workers=1) as worker:
            if archive:
                future = worker.submit(historical, archive, existing, target)
            else:
                future = worker.submit(
                    collect, existing, target if since is None else None, since
                )
            from encoder import load_encoder

            model = load_encoder()
            while not future.done():
                # Encode completed cached pages during network waits.
                if since is None:
                    for page in cached_pages("json"):
                        vectors = page.with_suffix(".npy")
                        if vectors.exists():
                            continue
                        docs = json.loads(page.read_text(encoding="utf-8"))[0]
                        if docs:
                            array = model.encode(
                                [p["title"] for p in docs],
                                normalize_embeddings=True,
                                batch_size=64,
                            )
                            with page.with_suffix(".part").open("wb") as stream:
                                np.save(stream, array, allow_pickle=False)
                            page.with_suffix(".part").replace(vectors)
                time.sleep(1)
            docs = future.result()
        if since is None and len(existing) + len(docs) < target:
            raise RuntimeError("Backfill ended before reaching target")
        vectors = {}
        if since is None:
            for path in cached_pages("npy"):
                batch = json.loads(
                    path.with_suffix(".json").read_text(encoding="utf-8")
                )[0]
                for paper, vec in zip(
                    batch, np.load(path, allow_pickle=False), strict=True
                ):
                    vectors[paper["title"]] = vec
        missing = [doc["title"] for doc in docs if doc["title"] not in vectors]
        for offset in range(0, len(missing), 1000):
            titles = missing[offset : offset + 1000]
            digest = hashlib.sha256(json.dumps(titles).encode()).hexdigest()
            file = CACHE / (digest + ".vectors")
            if file.exists():
                values = np.load(file, allow_pickle=False)
            else:
                values = model.encode(titles, normalize_embeddings=True, batch_size=64)
                temporary = file.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                temporary.replace(file)
            vectors.update(zip(titles, values, strict=True))
            print("Embedded", offset + len(titles), "of", len(missing), flush=True)
        added = update(docs, load_encoder, title_vectors=vectors)
        print("Published", added, "new records", flush=True)
        return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=50000)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    populate(args.target, archive=args.archive)
