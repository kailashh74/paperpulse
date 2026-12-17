"""CPU contrastive query-adapter and top-result reliability experiment."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from baseline import read_json
from encoder import REVISION, load_encoder
from storage import key, paths, read_pair

OUT = Path(__file__).resolve().parent / "experiments"
SEED = 74


def rank_metrics(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = (order == np.arange(len(scores))[:, None]).argmax(axis=1) + 1
    return {
        "hit1": float(np.mean(ranks == 1)),
        "hit10": float(np.mean(ranks <= 10)),
        "mrr10": float(np.mean(np.where(ranks <= 10, 1 / ranks, 0))),
    }


def examples(scores):
    features, labels = [], []
    for i, row in enumerate(scores):
        order = np.argsort(-row)
        for candidates in (order, order[order != i]):
            top, second = row[candidates[:2]]
            features.append([float(top), float(top - second)])
            labels.append(int(candidates[0] == i))
    return np.asarray(features), np.asarray(labels)


def features():
    cache = OUT / "title_pairs.npz"
    manifest = OUT / "training_ids.json"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as pair:
            ids = json.loads(manifest.read_text())
            if pair["ids"].tolist() != ids or pair["revision"].item() != REVISION:
                raise ValueError("Training manifest and feature snapshot disagree")
            return ids, pair["queries"], pair["titles"]
    blocked = {p["id"] for p in read_json("papers.json")}
    _, rows = read_pair(*paths())
    pool = {}
    for r in rows:
        pid = key(r)
        if r.get("type") != "research" or pid in blocked or not r.get("title"):
            continue
        abstract = r["text"].removeprefix(r["title"]).lstrip(". :\n")
        if len(abstract) >= 200 and len(r["title"].split()) >= 5:
            pool[pid] = (r["title"], abstract)
    ids = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else sorted(
            pool, key=lambda x: hashlib.sha256(f"{SEED}/{x}".encode()).hexdigest()
        )[:720]
    )
    if len(ids) != 720 or not set(ids) <= pool.keys():
        raise ValueError(
            "Reproduction requires the 720 papers listed in experiments/training_ids.json"
        )
    OUT.mkdir(exist_ok=True)
    model = load_encoder()
    titles = [pool[k][0] for k in ids]
    # Descriptions use the first abstract sentence. Titles alone form the candidate index.
    descriptions = [re.split(r"(?<=[.!?])\s+", pool[k][1])[0][:650] for k in ids]
    q, d = [
        model.encode(texts, normalize_embeddings=True, batch_size=32)
        for texts in (descriptions, titles)
    ]
    np.savez_compressed(
        cache, queries=q, titles=d, ids=np.asarray(ids), revision=REVISION
    )
    manifest.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    return ids, q, d


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    ids, q, d = features()
    train, val, test = slice(0, 480), slice(480, 600), slice(600, 720)
    x, y = map(torch.from_numpy, (q[train], d[train]))
    logits = x @ y.T
    logits.fill_diagonal_(-float("inf"))
    negatives = logits.topk(8, dim=1).indices
    adapter = torch.nn.Linear(x.shape[1], x.shape[1], bias=False)
    with torch.no_grad():
        adapter.weight.copy_(torch.eye(x.shape[1]))
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.0002)
    for _ in range(4):
        for batch in torch.randperm(len(x)).split(32):
            options = torch.cat([batch[:, None], negatives[batch]], dim=1)
            queries = torch.nn.functional.normalize(adapter(x[batch]))
            scores = (queries[:, None, :] * y[options]).sum(-1) / 0.07
            loss = torch.nn.functional.cross_entropy(
                scores, torch.zeros(len(batch), dtype=torch.long)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        adapted = torch.nn.functional.normalize(adapter(torch.from_numpy(q))).numpy()
    report = {
        "seed": SEED,
        "revision": REVISION,
        "train_validation_test": [480, 120, 120],
        "epochs": 4,
        "hard_negatives": 8,
        "temperature": 0.07,
    }
    for name, s in [("validation", val), ("test", test)]:
        report[name] = {
            label: rank_metrics(v[s] @ d[s].T)
            for label, v in [("pretrained", q), ("adapter", adapted)]
        }
    # Only pretrained features are used by the reliability model.
    splits = [examples(q[s] @ d[s].T) for s in (train, val, test)]
    clf = LogisticRegression(C=10, random_state=SEED).fit(*splits[0])
    vx, vy = splits[1]
    vp = clf.predict_proba(vx)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)

    def f1(t):
        return precision_recall_fscore_support(
            vy, vp >= t, average="binary", zero_division=0
        )[2]

    threshold = float(max(thresholds, key=f1))
    tx, ty = splits[2]
    prob = clf.predict_proba(tx)[:, 1]
    pred = prob >= threshold
    precision, recall, score, _ = precision_recall_fscore_support(
        ty, pred, average="binary", zero_division=0
    )
    report["reliability"] = {
        "precision": precision,
        "recall": recall,
        "f1": score,
        "auroc": roc_auc_score(ty, prob),
        "average_precision": average_precision_score(ty, prob),
        "brier": brier_score_loss(ty, prob),
        "false_accept": int(sum(pred & (ty == 0))),
        "false_reject": int(sum(~pred & (ty == 1))),
        "positive": int(ty.sum()),
        "negative": int(sum(ty == 0)),
    }
    observed, predicted = calibration_curve(ty, prob, n_bins=5, strategy="quantile")
    pr, rc, _ = precision_recall_curve(ty, prob)
    points = np.linspace(0, len(pr) - 1, 11, dtype=int)
    report["calibration_bins"] = list(zip(predicted.tolist(), observed.tolist()))
    report["precision_recall_points"] = list(
        zip(rc[points].tolist(), pr[points].tolist())
    )
    papers = read_json("papers.json")
    model = load_encoder()
    titles = model.encode([p["title"] for p in papers], normalize_embeddings=True)
    paper_ids = [p["id"] for p in papers]
    for name in ("queries.json", "heldout.json"):
        cases = read_json(name)
        targets = np.asarray([paper_ids.index(c["target"]) for c in cases])
        vectors = model.encode([c["query"] for c in cases], normalize_embeddings=True)
        with torch.no_grad():
            projected = torch.nn.functional.normalize(
                adapter(torch.from_numpy(vectors))
            ).numpy()
        report[name] = {}
        for label, v in [("pretrained", vectors), ("adapter", projected)]:
            order = np.argsort(-(v @ titles.T), axis=1)
            ranks = (order == targets[:, None]).argmax(axis=1) + 1
            report[name][label] = {
                "hit1": int(sum(ranks == 1)),
                "hit10": int(sum(ranks <= 10)),
                "mrr10": float(np.mean(np.where(ranks <= 10, 1 / ranks, 0))),
            }
    config = {
        "weights": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": threshold,
    }
    for name, obj in [
        ("training_ids", ids),
        ("results", report),
        ("reliability", config),
    ]:
        (OUT / f"{name}.json").write_text(
            json.dumps(obj, indent=2) + "\n", encoding="utf-8"
        )
    np.save(
        OUT / "query_adapter.npy", adapter.weight.detach().numpy(), allow_pickle=False
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
