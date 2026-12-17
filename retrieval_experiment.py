"""Compare retrieval methods on the frozen title collection, entirely in memory."""
import argparse
import time

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from baseline import read_json
from encoder import load_encoder
from retriever import Retriever
from search_text import semantic_query, tokens


def measure(name, cases, search):
    search("warm up")
    ranks, elapsed = [], []
    for case in cases:
        start = time.perf_counter()
        order = search(case["query"])
        elapsed.append((time.perf_counter() - start) * 1000)
        ranks.append(order.index(case["target"]) + 1 if case["target"] in order else 0)
    hits = [sum(0 < r <= k for r in ranks) for k in (1, 5, 10)]
    mrr = np.mean([1 / r if 0 < r <= 10 else 0 for r in ranks])
    print(f"{name:20} hits {hits}, MRR@10 {mrr:.4f}, "
          f"mean/p50/p95 ms {np.mean(elapsed):.1f}/{np.median(elapsed):.1f}/{np.percentile(elapsed,95):.1f}")
    return ranks


def run(split, models):
    papers = read_json("papers.json")
    dev, heldout = read_json("queries.json"), read_json("heldout.json")
    ids = [p["id"] for p in papers]
    if {c["target"] for c in dev} & {c["target"] for c in heldout}:
        raise ValueError("Development and held-out targets overlap")
    cases = dev if split == "dev" else heldout
    if any(c["target"] not in ids for c in cases):
        raise ValueError("Missing target")
    titles = [p["title"] for p in papers]
    lexical = BM25Okapi([tokens(title) for title in titles])
    encoder = load_encoder()

    def build(model, prefix):
        start = time.perf_counter()
        vectors = model.encode([prefix + t for t in titles], normalize_embeddings=True)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        weights = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"Index built in {time.perf_counter()-start:.2f}s, {vectors.nbytes:,} vector bytes,"
              f" {weights / 2**20:.1f} MiB model parameters")
        return index

    index = build(encoder, "")

    def dense(q, model=encoder, db=index, prefix=""):
        vector = model.encode([prefix + semantic_query(q)], normalize_embeddings=True)
        return db.search(vector, len(ids))[1][0].tolist()

    def bm25(q):
        scores = lexical.get_scores(tokens(q))
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def fused(q, width, k, weight):
        return [i for i, _ in Retriever._rrf(dense(q)[:width], bm25(q)[:width], k, weight)]

    def evaluate(name, search):
        return measure(name, cases, lambda q: [ids[i] for i in search(q)])

    evaluate("MiniLM semantic", dense)
    evaluate("BM25", bm25)
    base = evaluate("RRF k60 pool60", lambda q: fused(q, 60, 60, 1))
    if split == "dev":
        expected = read_json("baseline.json")["hybrid"]["ranks"]
        if [r if 0 < r <= 10 else None for r in base] != expected:
            raise ValueError("Experiment diverges from frozen hybrid baseline")
        for case, rank in zip(cases, base):
            if not 0 < rank <= 10:
                q, target = case["query"], ids.index(case["target"])
                lexical_order = bm25(q)
                print(case["target"], "dense", dense(q).index(target)+1, "BM25",
                      lexical_order.index(target)+1 if target in lexical_order else "absent",
                      "fused", rank or "absent")
    evaluate("RRF k60 pool120", lambda q: fused(q, 120, 60, 1))
    evaluate("RRF k10 pool60", lambda q: fused(q, 60, 10, 1))
    evaluate("weighted k10 4:1", lambda q: fused(q, 60, 10, 4))
    if models:
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder, SentenceTransformer
        e5 = SentenceTransformer("intfloat/e5-small-v2", device="cpu",
                                 revision="ffb93f3bd4047442299a41ebb6fa998a38507c52")
        e5_index = build(e5, "passage: ")
        evaluate("E5 semantic", lambda q: dense(q, e5, e5_index, "query: "))
        checkpoint = snapshot_download("cross-encoder/ms-marco-MiniLM-L6-v2",
                                       revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
                                       allow_patterns=["*.safetensors", "*.json", "*.txt"],
                                       ignore_patterns=["onnx/*", "openvino/*"])
        scorer = CrossEncoder(checkpoint, device="cpu")

        def rerank(q):
            candidates = dense(q)[:20]
            scores = scorer.predict([(q, titles[i]) for i in candidates], show_progress_bar=False)
            return [candidates[i] for i in np.argsort(-scores, kind="stable")]

        evaluate("MiniLM rerank@20", rerank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()
    run(args.split, args.models)
