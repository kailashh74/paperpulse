import numpy as np

from encoder import load_encoder
from lexical import InvertedBM25
from search_text import semantic_query, tokens
from storage import distinct_records, paths, read_pair


class Retriever:
    def __init__(self, index_path=None, meta_path=None):
        self.dynamic = index_path is None and meta_path is None
        default_ip, default_mp = (
            paths() if index_path is None or meta_path is None else (None, None)
        )
        self.index_path = str(index_path or default_ip)
        self.meta_path = str(meta_path or default_mp)
        self.model = load_encoder()
        self.reload()

    def reload(self):
        ip, mp = paths() if self.dynamic else (self.index_path, self.meta_path)
        index, metadata = read_pair(ip, mp)
        self.stored_count = index.ntotal
        index, metadata = distinct_records(index, metadata)
        bm25 = (
            InvertedBM25(tokens(doc["text"]) for doc in metadata) if metadata else None
        )
        self.index_path, self.meta_path = str(ip), str(mp)
        self.index, self.metadata, self.bm25 = index, metadata, bm25

    @staticmethod
    def _rrf(sem_indices, bm25_indices, k=60, semantic_weight=1):
        scores = {}
        for rank, idx in enumerate(sem_indices):
            scores[idx] = scores.get(idx, 0) + semantic_weight / (k + rank + 1)
        for rank, idx in enumerate(bm25_indices):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def retrieve(
        self, query: str, top_k: int = 5, *, hybrid=True, eligible=None
    ) -> list:
        if top_k <= 0 or not tokens(query) or not self.metadata:
            print("[Retriever] Index not loaded — returning empty.")
            return []

        fetch_k = max(60, top_k)
        vec = self.model.encode([semantic_query(query)], normalize_embeddings=True)
        if eligible is None:
            sem_scores, sem_indices = self.index.search(
                np.array(vec, dtype="float32"), fetch_k
            )
        else:
            ids = np.asarray(eligible, dtype=np.int64)
            if not ids.size:
                return []
            scores = self.index.reconstruct_batch(ids) @ vec[0]
            order = np.argsort(-scores, kind="stable")[:fetch_k]
            sem_indices, sem_scores = ids[order][None, :], scores[order][None, :]
        sem_idx_list = [int(i) for i in sem_indices[0] if i != -1]
        sem_score_map = {
            int(i): float(s) for s, i in zip(sem_scores[0], sem_indices[0]) if i != -1
        }

        if hybrid and self.bm25:
            bm25_scores = self.bm25.get_scores(tokens(query))
            if eligible is not None:
                allowed = np.zeros(len(bm25_scores), dtype=bool)
                allowed[ids] = True
                bm25_scores[~allowed] = 0
            bm25_idx_list = [
                int(i)
                for i in np.argsort(-bm25_scores, kind="stable")
                if bm25_scores[i] > 0
            ][:fetch_k]
            # Review filtering needs an actual similarity for keyword candidates
            # outside the dense top-k, even though their fusion rank is unchanged.
            missing = [i for i in bm25_idx_list if i not in sem_score_map]
            if missing:
                extra = self.index.reconstruct_batch(
                    np.asarray(missing, dtype=np.int64)
                )
                sem_score_map.update(zip(missing, map(float, extra @ vec[0])))
            fused = self._rrf(sem_idx_list, bm25_idx_list)
        else:
            fused = [(idx, sem_score_map[idx]) for idx in sem_idx_list]

        results = []
        seen_urls = set()

        for idx, rrf_score in fused:
            if idx >= len(self.metadata):
                continue
            chunk = self.metadata[idx].copy()
            url = chunk.get("url", "")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            chunk["title_match"] = bool(tokens(query)) and set(tokens(query)) <= set(
                tokens(chunk.get("title", ""))
            )
            chunk["score"] = max(0.0, sem_score_map.get(idx, 0.0))
            chunk["rrf_score"] = float(rrf_score)
            chunk["sem_score"] = sem_score_map.get(idx, 0.0)
            results.append(chunk)
            if len(results) == top_k:
                break

        return results
