"""Publish matching FAISS and metadata files through a single manifest."""

import json
import logging
import os
import re
import uuid
from pathlib import Path

import faiss
import numpy as np
from filelock import FileLock

BASE = Path(
    os.environ.get("PAPERPULSE_DATA_DIR") or Path(__file__).resolve().parent
).resolve()
DIMENSION = 384


def paths(directory=BASE):
    manifest = directory / "active_index.json"
    if manifest.exists():
        name = json.loads(manifest.read_text(encoding="utf-8"))["generation"]
        if not re.fullmatch(r"generation_[0-9a-f]{32}", name):
            raise ValueError("Invalid index generation")
        return directory / (name + ".index"), directory / (name + ".json")
    return directory / "faiss.index", directory / "metadata.json"


def key(doc):
    if doc.get("type") == "pdf":
        return (doc["source"], doc["page"], doc["text"])
    url = doc.get("url") or ""
    paper_id = doc.get("arxiv_id")
    if not paper_id and "arxiv.org/abs/" in url:
        paper_id = url.split("/abs/", 1)[1].split("?")[0]
    if paper_id:
        return re.sub(r"v[0-9]+$", "", paper_id.strip())
    return url or doc["text"]


def read_pair(index_path, meta_path):
    ip, mp = Path(index_path), Path(meta_path)
    if not ip.exists() and not mp.exists() and ip.name == "faiss.index":
        return faiss.IndexFlatIP(DIMENSION), []
    if not ip.is_file() or not mp.is_file():
        raise FileNotFoundError(
            "Incomplete index. Restore the matching metadata and FAISS files."
        )
    index = faiss.read_index(str(ip))
    rows = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != index.ntotal:
        raise ValueError("Index and metadata counts disagree")
    if index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Expected a 384-dimensional inner product index")
    if any(
        not isinstance(row, dict) or not isinstance(row.get("text"), str)
        for row in rows
    ):
        raise ValueError("Invalid index metadata")
    return index, rows


def distinct_records(index, rows, *, copy_index=False):
    """Select the same last stored row and embedding for each document key."""
    keep = {key(doc): i for i, doc in enumerate(rows)}
    if len(keep) == len(rows) and not copy_index:
        return index, rows
    positions = np.fromiter(keep.values(), dtype=np.int64)
    distinct = faiss.IndexFlatIP(index.d)
    if positions.size:
        distinct.add(index.reconstruct_batch(positions))
    return distinct, [rows[i] for i in positions]


def update(
    docs,
    encoder,
    directory=BASE,
    *,
    replace_pdfs=False,
    title_vectors=None,
    daily=False,
):
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "index.lock")):
        active = directory / "active_index.json"
        index, old = read_pair(*paths(directory))
        # Only rotate snapshots registered by this daily writer. Older libraries
        # and user-created backfills are never candidates for cleanup.
        snapshots = (
            json.loads(active.read_text(encoding="utf-8")).get("daily", [])
            if active.exists()
            else []
        )
        snapshots = [
            s
            for s in snapshots
            if isinstance(s, str) and re.fullmatch(r"generation_[0-9a-f]{32}", s)
        ]
        if replace_pdfs:

            def signatures(records):
                groups = {}
                for d in records:
                    if d.get("type") == "pdf":
                        groups.setdefault(d["source"], set()).add(
                            (key(d), d.get("section"), d.get("file_sha256"))
                        )
                return groups

            incoming, current = signatures(docs), signatures(old)
            changed = {
                name
                for name in incoming.keys() & current.keys()
                if incoming[name] != current[name]
            }
            if changed:
                keep = [
                    i
                    for i, d in enumerate(old)
                    if d.get("type") != "pdf" or d["source"] not in changed
                ]
                filtered = faiss.IndexFlatIP(index.d)
                if keep:
                    filtered.add(
                        index.reconstruct_batch(np.asarray(keep, dtype=np.int64))
                    )
                index, old = filtered, [old[i] for i in keep]
        existing = {key(doc) for doc in old}
        additions = {key(doc): doc for doc in docs if key(doc) not in existing}
        if len(existing) == len(old) and not additions:
            return 0
        new, rows = distinct_records(index, old, copy_index=True)
        if additions:
            extra = list(additions.values())
            cache = title_vectors or {}
            vectors = np.empty((len(extra), DIMENSION), dtype="float32")
            pending, texts = [], []
            for i, doc in enumerate(extra):
                title_only = doc.get("embedding_input") == "title"
                if title_only and doc["title"] in cache:
                    vectors[i] = cache[doc["title"]]
                else:
                    pending.append(i)
                    texts.append(doc["title"] if title_only else doc["text"])
            if pending:
                encoded = np.asarray(
                    encoder().encode(texts, normalize_embeddings=True), dtype="float32"
                )
                if encoded.shape != (len(pending), DIMENSION):
                    raise ValueError("Invalid embedding shape")
                vectors[pending] = encoded
            if (
                vectors.shape != (len(extra), DIMENSION)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Invalid embedding count, dimension or values")
            new.add(vectors)
            rows.extend(extra)
        name = "generation_" + uuid.uuid4().hex
        ip, mp = directory / (name + ".index"), directory / (name + ".json")
        tmp = directory / "active_index.tmp"
        try:
            faiss.write_index(new, str(ip))
            mp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            read_pair(ip, mp)
            if daily:
                snapshots.append(name)
            manifest = {"generation": name, "daily": snapshots[-2:]}
            tmp.write_text(json.dumps(manifest), encoding="utf-8")
            os.replace(tmp, active)
        except Exception:
            for file in (tmp, ip, mp):
                file.unlink(missing_ok=True)
            raise
        for retired in set(snapshots[:-2]) - set(snapshots[-2:]) - {name}:
            for suffix in (".index", ".json"):
                try:
                    (directory / (retired + suffix)).unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning(
                        "Could not retire snapshot %s", retired
                    )
        return len(additions)
