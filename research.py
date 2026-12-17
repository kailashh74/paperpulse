"""Bounded local literature reviews with verifiable, extractive evidence."""

import hashlib
import re
from collections import Counter
from urllib.parse import urlsplit

from recent import recent_request
from search_text import ALIASES, tokens

LIMIT = re.compile(
    r"\b(?:fail(?:s|ed|ure|ures)?|struggle\w*|unable|cannot|lack(?:s|ing)?|"
    r"underexplored|unexplored|poorly understood|insufficient|unresolved|open problem|"
    r"limited (?:to|by|in|understanding|evidence|ability|access|generalization)|"
    r"limitations? (?:of|in|include)|future work|remains? (?:a |an )?(?:open|unclear|"
    r"unknown|challeng\w*|difficult|limited|unexplored)|not yet|still (?:suffer|face)\w*|"
    r"computationally expensive|bottleneck|suffer(?:s)? from|sensitive to|"
    r"challenging to|difficult to|degrad\w*|out.of.distribution failures?)\b",
    re.IGNORECASE,
)


FACETS = {
    "Methods": re.compile(
        r"\b(method|propos\w*|introduc\w*|framework|approach|architecture)\b",
        re.IGNORECASE,
    ),
    "Results": re.compile(
        r"\b(result\w*|experiment\w*|benchmark\w*|outperform\w*|accuracy|dataset\w*)\b",
        re.IGNORECASE,
    ),
    "Limitations": re.compile(
        r"\b(limit\w*|however|fail\w*|future work|remain\w*|unable)\b", re.IGNORECASE
    ),
}
STOP = {
    "a",
    "an",
    "the",
    "is",
    "for",
    "of",
    "and",
    "or",
    "on",
    "with",
    "how",
    "what",
    "which",
    "to",
    "in",
    "by",
    "from",
    "compare",
    "recent",
    "papers",
    "methods",
    "results",
    "limitations",
    "research",
    "approaches",
    "identify",
    "potential",
    "gaps",
}


def source_id(row):
    identity = (
        (row.get("file_sha256") or row["source"])
        if row.get("type") == "pdf"
        else (row.get("arxiv_id") or row.get("url") or row.get("title") or row["text"])
    )
    return hashlib.sha256(str(identity).encode()).hexdigest()[:20]


def link(row):
    if row.get("type") == "pdf" and row.get("file_sha256"):
        return f"/api/pdfs/{row['file_sha256']}#page={int(row['page'])}"
    url = row.get("url") or ""
    try:
        return (
            url
            if urlsplit(url).scheme in {"https", "http"} and urlsplit(url).netloc
            else ""
        )
    except ValueError:
        return ""


QUESTION_WORDS = STOP | {
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "are",
    "was",
    "were",
    "has",
    "have",
    "will",
    "why",
    "when",
    "where",
    "their",
    "these",
    "that",
    "this",
    "into",
    "across",
    "about",
    "between",
    "through",
    "using",
    "based",
    "such",
    "than",
    "from",
    "more",
    "most",
    "system",
    "systems",
    "models",
    "model",
    "large",
    "improve",
    "reduce",
    "impact",
    "effect",
    "evaluate",
    "evaluated",
    "evaluation",
    "performance",
    "effective",
    "different",
    "study",
    "studies",
}


def concepts(text):
    words = tokens(text)
    for short, phrase in ALIASES.items():
        if short in words:
            words.extend(phrase.split())
    return {
        word[:-1]
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "is"))
        else word
        for word in words
        if word not in QUESTION_WORDS and len(word) > 1
    }


def passages(row, query):
    text = row["text"]
    if row.get("section") == "References" or text.strip().rstrip(".") == row.get(
        "title", ""
    ).strip().rstrip("."):
        return []
    start = (
        len(row["title"]) + 1
        if row.get("title") and text.startswith(row["title"] + ".")
        else 0
    )
    terms = concepts(query)
    spans = []
    # Use offsets in the original indexed string, including wrapped PDF lines.
    for match in re.finditer(r"\S[\s\S]*?(?:[.!?](?=\s|$)|$)", text[start:]):
        quote = match[0]
        if 24 <= len(quote) <= 1600:
            spans.append((len(terms & concepts(quote)), match.start() + start, quote))
    evidence = []
    for facet, rule in FACETS.items():
        hits = [
            s for s in spans if rule.search(s[2]) or rule.search(row.get("section", ""))
        ]
        if facet == "Limitations":
            hits = [s for s in spans if LIMIT.search(s[2])] or hits
        if hits:
            _, offset, quote = max(hits, key=lambda s: s[0])
            evidence.append({"facet": facet, "quote": quote, "offset": offset})
    if spans:
        overlap, offset, quote = max(spans, key=lambda s: s[0])
        if not evidence or (overlap and all(e["offset"] != offset for e in evidence)):
            evidence.append({"facet": "Passage", "quote": quote, "offset": offset})
    for item in evidence:
        offset, quote = item["offset"], item["quote"]
        if text[offset : offset + len(quote)] != quote:
            raise ValueError("Citation does not match indexed passage")
        item.update(
            page=row.get("page") if row.get("type") == "pdf" else None,
            section=row.get("section") or "Abstract",
            url=link(row),
            passage_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
    return evidence


def card(row, query):
    return {
        "id": source_id(row),
        "title": row.get("title") or row.get("source", "Untitled"),
        "date": row.get("timestamp", "")[:10],
        "authors": row.get("authors", ""),
        "field": (row.get("fields") or [""])[0],
        "kind": "Full text"
        if row.get("type") == "pdf"
        else row.get("section") or "Abstract",
        "url": link(row),
        "evidence": passages(row, query),
    }


def metric_direction(p, metric):
    for e in p["evidence"]:
        for sign, verbs in [
            (1, "increas|higher|improv"),
            (-1, "decreas|lower|reduc"),
        ]:
            if re.search(
                rf"\b(?:{verbs})\w*(?:\s+\w+){{0,2}}\s+{metric}\b",
                e["quote"],
                re.IGNORECASE,
            ):
                return sign, e["quote"]
    return 0, ""


def review(search, objective, max_papers=5, *, focused=False, lens=None):
    window = recent_request(objective)
    topic = window[0] if window and window[0] else objective
    parts = [
        part.strip(" ?,")
        for part in re.split(
            r"\s+(?:versus|vs\.?|compared with)\s+", topic, flags=re.IGNORECASE
        )
    ]
    plan = [
        parts[0],
        (parts[1] if len(parts) > 1 else f"{topic} methods and evaluation datasets"),
    ]
    terms = set(tokens(topic)) - STOP
    focus_terms = concepts(topic)
    wants_limitations = lens == "gaps" or bool(
        re.search(r"limitation|gap|failure", topic, re.IGNORECASE)
    )
    rerank = focused and len(parts) == 1 and bool(focus_terms)
    if rerank:
        keywords = [w for w in tokens(topic) if w not in QUESTION_WORDS]
        if keywords:
            plan[1] = " ".join(dict.fromkeys(keywords))
        if lens == "learn":
            plan[1] += " explained mechanism method example"
        elif lens == "gaps":
            plan[1] += " challenges limitations open problems"
    selected = {}
    matches = {}
    for step in range(3):
        if step == 2:
            facets = {e["facet"] for p in selected.values() for e in p["evidence"]}
            focus = (
                "limitations and failure cases"
                if "Limitations" not in facets
                else "replication datasets and evaluation metrics"
            )
            plan.append(f"{topic} {focus}")
        subquery = plan[step]
        budget = (
            min(max_papers, max(1, (max_papers + 1) // 2)) if step == 0 else max_papers
        )
        for row in search(subquery):
            if window and not window[1] <= row.get("timestamp", "")[:10] <= window[2]:
                continue
            overlap = (
                focus_terms & concepts(row["text"])
                if rerank
                else terms.intersection(tokens(row["text"]))
            )
            if not overlap or row.get("sem_score", 0) < 0.35:
                continue
            if rerank:
                pid = source_id(row)
                score = (
                    len(overlap),
                    int(wants_limitations and bool(LIMIT.search(row["text"]))),
                    len(focus_terms & concepts(row.get("title", ""))),
                    row["sem_score"],
                )
                matches[pid] = max(matches.get(pid, score), score)
            paper = card(row, topic)
            if not paper["evidence"]:
                continue
            if paper["id"] in selected:
                known = selected[paper["id"]]["evidence"]
                seen = {(e["quote"], e["page"]) for e in known}
                known.extend(
                    e for e in paper["evidence"] if (e["quote"], e["page"]) not in seen
                )
            elif rerank or len(selected) < budget:
                selected[paper["id"]] = paper
    sources = list(selected.values())
    if rerank and sources:
        sources.sort(key=lambda p: matches[p["id"]], reverse=True)
        best = matches[sources[0]["id"]][0]
        sources = [p for p in sources if matches[p["id"]][0] >= max(1, best - 1)][
            :max_papers
        ]
    questions = []
    for paper in sources:
        limitation = next(
            (e for e in paper["evidence"] if e["facet"] == "Limitations"), None
        )
        if limitation:
            questions.append(
                {
                    "question": "Under what conditions does this reported limitation persist?",
                    "source": paper["id"],
                    "quote": limitation["quote"],
                }
            )
    # Opposite directions alone cannot establish a contradiction. Flag pairs only
    # when the passages mention the same metric, for human comparison of conditions.
    tensions = []
    for i, left in enumerate(sources):
        for right in sources[i + 1 :]:
            for metric in ("accuracy", "latency", "precision", "recall"):
                a, b = metric_direction(left, metric), metric_direction(right, metric)
                if a[0] * b[0] == -1:
                    tensions.append(
                        {
                            "metric": metric,
                            "sources": [left["id"], right["id"]],
                            "quotes": [a[1], b[1]],
                        }
                    )
    facets = {e["facet"] for paper in sources for e in paper["evidence"]}
    coverage = (
        "Methods and results across multiple sources"
        if len(sources) > 1 and {"Methods", "Results"} <= facets
        else "Partial passage coverage"
        if sources
        else "Insufficient indexed evidence"
    )
    return {
        "objective": objective,
        "plan": plan,
        "sources": sources,
        "questions": questions,
        "tensions": tensions,
        "coverage": coverage,
        "years": dict(
            sorted(Counter(p["date"][:4] for p in sources if p["date"]).items())
        ),
        "status": "Evidence found" if sources else "Insufficient indexed evidence",
    }
