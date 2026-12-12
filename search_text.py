import re

ALIASES = {
    "llm": "large language model",
    "rag": "retrieval augmented generation",
    "nlp": "natural language processing",
    "gnn": "graph neural network",
}
WORDS = re.compile(r"[^\W_]+", re.UNICODE)

def tokens(text):
    words = WORDS.findall(text.casefold())
    words = [w[:-1] if w.endswith("s") and w[:-1] in ALIASES else w for w in words]
    joined = " ".join(words)
    for short, phrase in ALIASES.items():
        if short not in words and re.search(r"\b" + phrase + r"s?\b", joined):
            words.append(short)
    return words

def semantic_query(query):
    terms = tokens(query)
    if len(terms) == 1:
        return ALIASES.get(terms[0], query)
    return query

def evidence(doc, pattern):
    abstract = doc.get("text", "").removeprefix(doc.get("title", "") + ". ")
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", abstract):
        if re.search(pattern, sentence, re.I):
            return sentence
    return "No matching passage in the indexed abstract."
