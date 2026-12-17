"""Measure known-paper retrieval against a frozen title corpus."""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from encoder import REVISION, load_encoder
from retriever import Retriever
from storage import paths, update

DATA = Path(__file__).resolve().parent / "benchmark"


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def evaluate_fixed(directory):
    papers = read_json("papers.json")
    queries = read_json("queries.json")
    ids = {row["id"] for row in papers}
    if len(ids) != len(papers) or any(q["target"] not in ids for q in queries):
        raise ValueError("Duplicate paper IDs or missing query targets")
    docs = [
        dict(arxiv_id=row["id"], title=row["title"], text=row["title"],
             url="https://arxiv.org/abs/" + row["id"], type="research", source="arXiv")
        for row in papers
    ]
    update(docs, load_encoder, directory)
    search = Retriever(*paths(directory))
    if search.metadata != docs:
        raise ValueError("Benchmark directory contains a different corpus")
    result = {"revision": REVISION, "papers": len(papers), "queries": len(queries)}
    payload = json.dumps([papers, queries], sort_keys=True).encode()
    result["dataset_sha256"] = hashlib.sha256(payload).hexdigest()
    for mode in ("semantic", "hybrid"):
        hybrid = mode == "hybrid"
        search.retrieve("warm up", 10, hybrid=hybrid)
        ranks, times = [], []
        for case in queries:
            start = time.perf_counter()
            hits = search.retrieve(case["query"], 10, hybrid=hybrid)
            times.append((time.perf_counter() - start) * 1000)
            rank = next((i for i, row in enumerate(hits, 1) if row["arxiv_id"] == case["target"]), None)
            ranks.append(rank)
        scores = {f"hit_at_{k}": sum(bool(r and r <= k) for r in ranks) / len(ranks) for k in (1, 5, 10)}
        scores["mrr_at_10"] = sum(1 / r for r in ranks if r) / len(ranks)
        result[mode] = {"scores": scores, "ranks": ranks}
        print(mode, scores, f"mean {np.mean(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, help="Write a new baseline for review")
    parser.add_argument("--build", type=Path, help="Keep the title index in a fresh directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        if args.build:
            args.build.mkdir(parents=True, exist_ok=False)
        result = evaluate_fixed(args.build or Path(temp))
    if args.record:
        args.record.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif result != read_json("baseline.json"):
        raise SystemExit("Ranking or dataset changed. Compare per-query ranks with benchmark/baseline.json.")
    else:
        print("All ranks and scores match the fixed baseline.")
