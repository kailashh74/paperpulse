from datetime import date, timedelta
import re
import numpy as np
from search_text import ALIASES, tokens

def recent_request(query, today=None):
    window = re.search(r"\blast\s+(\d+)\s+days?\b|\b(today|yesterday|latest|newest|recent(?:ly)?|this week|this month)\b", query, re.I)
    if not window:
        return None
    today = today or date.today()
    term = window.group().lower()
    days = max(1, min(365, int(window[1]))) if window[1] else 7
    if term == "this month":
        days = today.day
    elif term == "this week":
        days = today.weekday() + 1
    end = today - timedelta(days=1) if term == "yesterday" else today
    if term in ("today", "yesterday"):
        days = 1
    topic = query[:window.start()] + " " + query[window.end():]
    topic = re.sub(r"\b(very|papers?|research|please|show|me|find|what|are|the|on|about|in|from|list|some|give)\b", " ", topic, flags=re.I)
    return " ".join(topic.split()), (end-timedelta(days=days-1)).isoformat(), end.isoformat()

def recent_results(retriever, request, limit):
    topic, start, end = request
    eligible = [i for i,d in enumerate(retriever.metadata) if start <= d.get("timestamp","")[:10] <= end]
    terms = set(tokens(topic))
    expanded = " ".join(ALIASES.get(t,t) for t in tokens(topic))
    vector = retriever.model.encode([expanded], normalize_embeddings=True)[0] if terms and eligible else None
    similarities = np.zeros(len(eligible), dtype=np.float32)
    if vector is not None:
        for offset in range(0, len(eligible), 2048):
            ids = np.asarray(eligible[offset:offset + 2048], dtype=np.int64)
            similarities[offset:offset + len(ids)] = retriever.index.reconstruct_batch(ids) @ vector
    ranked = []
    for i, similarity in zip(eligible, similarities):
        doc = retriever.metadata[i]
        similarity = float(similarity)
        match = bool(terms) and terms.issubset(tokens(doc["text"]))
        if terms and not match and similarity < 0.4:
            continue
        title_match = match and terms.issubset(tokens(doc.get("title", "")))
        ranked.append((title_match, match, doc["timestamp"], similarity, i))
    return [dict(retriever.metadata[i], score=max(0,s), sem_score=s, title_match=title_match) for title_match, _, _, s, i in sorted(ranked, reverse=True)[:limit]]
