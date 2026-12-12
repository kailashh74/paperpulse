from pathlib import Path
import json, uuid, os
import faiss
import numpy as np
from filelock import FileLock

BASE = Path(__file__).resolve().parent
MANIFEST = BASE / "active_index.json"

def paths():
    if MANIFEST.exists():
        name = json.loads(MANIFEST.read_text())["generation"]
        return BASE / (name + ".index"), BASE / (name + ".json")
    return BASE / "faiss.index", BASE / "metadata.json"

def key(doc):
    if doc.get("type") == "pdf":
        return (doc["source"], doc["page"], doc["text"])
    url = doc.get("url") or ""
    arxiv_id = doc.get("arxiv_id") or (url.split("/abs/", 1)[1] if "arxiv.org/abs/" in url else "")
    return arxiv_id or url or doc["text"]

def update(docs, encoder):
    with FileLock(str(BASE / "index.lock")):
        ip, mp = paths()
        old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else []
        index = faiss.read_index(str(ip)) if ip.exists() else faiss.IndexFlatIP(384)
        if index.ntotal != len(old):
            raise ValueError("Index and metadata counts disagree")
        keep = {}
        for i, doc in enumerate(old):
            keep[key(doc)] = i
        rows = [old[i] for i in keep.values()]
        additions = {key(d): d for d in docs if key(d) not in keep}
        if len(rows) == len(old) and not additions:
            return
        new = faiss.IndexFlatIP(index.d)
        if rows:
            new.add(np.stack([index.reconstruct(i) for i in keep.values()]))
        if additions:
            extra = list(additions.values())
            new.add(np.asarray(encoder().encode([r["text"] for r in extra], normalize_embeddings=True), dtype="float32"))
            rows.extend(extra)
        name = "generation_" + uuid.uuid4().hex
        faiss.write_index(new, str(BASE / (name + ".index")))
        (BASE / (name + ".json")).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps({"generation": name}))
        os.replace(tmp, MANIFEST)
