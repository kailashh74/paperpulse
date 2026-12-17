"""Route Ask queries without depending on Streamlit session state."""
import logging

import numpy as np

from fetchers import fetch_semantic_scholar
from recent import recent_request, recent_results
from search_text import tokens

FOLLOWUPS = {
    "explain", "simpler", "simple terms", "elaborate", "more detail",
    "tell me more", "go on", "continue", "what do you mean",
    "can you clarify", "rephrase", "in other words", "summarize that",
    "summarise that", "break it down", "dumb it down", "eli5",
}


def search_sources(retriever, query, limit, history, *, hybrid=True):
    if not tokens(query):
        return [], "none", None
    if query.lower().strip().rstrip(".!?") in FOLLOWUPS:
        for message in reversed(history):
            if message["role"] == "assistant" and message.get("sources"):
                return message["sources"], message.get("tier", "index"), None

    window = recent_request(query)
    if window:
        rows = recent_results(retriever, window, limit)
        return rows, "index" if rows else "none", window

    rows = retriever.retrieve(query, top_k=limit, hybrid=hybrid)
    if rows:
        first = rows[0]
        if first.get("title_match") or (first["score"] >= 0.40 and first["sem_score"] >= 0.35):
            return rows, "index", None

    try:
        live = fetch_semantic_scholar(query, max_results=limit)
        if not live:
            return [], "none", None
        texts = [query] + [doc["text"] for doc in live]
        vectors = retriever.model.encode(texts, normalize_embeddings=True)
        matches = []
        for doc, vector in zip(live, vectors[1:]):
            score = float(np.dot(vectors[0], vector))
            if score >= 0.35:
                matches.append(dict(doc, score=score, sem_score=score))
        matches.sort(key=lambda item: item["score"], reverse=True)
        return matches[:limit], "scholar" if matches else "none", None
    except (ValueError, RuntimeError, KeyError, TypeError):
        logging.exception("Could not score live results")
        return [], "none", None


def excerpts(rows):
    if not rows:
        return [], ""
    allowance = max(200, 3200 // len(rows))
    selected = [dict(row, text=row["text"][:allowance]) for row in rows]
    context = "\n\n".join(
        f"[{row.get('source', '')} | {row.get('timestamp', '')[:10]} | {row.get('authors', '')}]\n{row['text']}"
        for row in selected
    )
    return selected, context
