"""Check real local generation and every cited passage against a running API."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import requests

QUESTIONS = (
    "How do retrieval systems reduce hallucinations in language models?",
    "What are the limitations of graph neural networks?",
    "How is the performance of medical image segmentation evaluated?",
)


def check(base):
    assets = Path(__file__).resolve().parent / "experiments"
    report = json.loads((assets / "survey_training.json").read_text())
    decoder = (assets / "survey_decoder.safetensors").read_bytes()
    assert hashlib.sha256(decoder).hexdigest() == report["weights_sha256"]
    assert min(report["epoch_losses"]) < report["base_loss"]
    totals = Counter()
    with requests.Session() as client:
        for question in QUESTIONS:
            response = client.post(
                base + "/api/search",
                json={"mode": "survey", "query": question, "source": "research"},
                timeout=300,
            )
            response.raise_for_status()
            data = response.json()
            survey = data["survey"]
            assert "fine-tuned" in survey["engine"], survey["engine"]
            assert survey["insights"], question
            counts = Counter()
            for item in survey["comparisons"] + survey["insights"]:
                counts[item.get("kind", "Comparison")] += 1
                assert item["refs"]
                for paper, passage in item["refs"]:
                    source = data["sources"][paper]
                    e = source["evidence"][passage]
                    if item.get("kind") == "Excerpt":
                        assert item["text"] == e["quote"]
                    verified = client.post(
                        base + "/api/verify",
                        json={"source": source["id"], **e},
                        timeout=30,
                    )
                    verified.raise_for_status()
                    assert verified.json()["verified"]
                    counts["Citations"] += 1
            print(question, dict(counts), flush=True)
            totals.update(counts)
    assert totals["Summary"] + totals["Comparison"] > 0, totals
    print("Total", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    check(parser.parse_args().url)
