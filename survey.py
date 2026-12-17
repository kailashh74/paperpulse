"""Generate cited literature survey notes from fixed, inspectable evidence."""

import logging
import re

from research import STOP, concepts
from search_text import tokens
from survey_model import comparison_prompt, generate, prompt

logger = logging.getLogger(__name__)
NUMBERS = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?")
NEGATION = re.compile(
    r"\b(no|not|never|without|cannot|failed|unable|lack|lacks|neither)\b", re.IGNORECASE
)
QUALIFIERS = re.compile(
    r"\b(may|might|could|only|suggests?|possibly|limited|potentially|approximately|up to|at most|at least)\b",
    re.IGNORECASE,
)
DIRECTION = re.compile(
    r"\b(?:higher|lower|better|worse|more|less|fewer|increas\w*|reduc\w*|decreas\w*|improv\w*|outperform\w*)\b",
    re.IGNORECASE,
)
GENERIC = {
    "paper",
    "study",
    "researchers",
    "authors",
    "reports",
    "reported",
    "model",
    "models",
    "propose",
    "presents",
    "approach",
    "work",
    "method",
    "results",
    "show",
    "find",
    "demonstrates",
    "demonstrated",
    "performance",
    "using",
    "data",
    "tasks",
    "evaluation",
    "experiments",
    "research",
    "dataset",
    "datasets",
} | STOP


def content(text):
    return {w for w in tokens(text) if len(w) > 3 and w not in GENERIC}


def supported(draft, passages):
    evidence = " ".join(passages)
    if (
        len(draft.split()) < 6
        or not draft.endswith((".", "?", "!"))
        or re.search(
            r"\[\d+\]|<unk>|\b(?:we|our|us|first step|second step|first sentence|second sentence)\b",
            draft,
            re.IGNORECASE,
        )
    ):
        return False
    if NUMBERS.findall(draft) != NUMBERS.findall(evidence):
        return False
    for pattern in (NEGATION, QUALIFIERS, DIRECTION):
        if pattern.findall(draft.casefold()) != pattern.findall(evidence.casefold()):
            return False
    words = tokens(draft)
    phrases = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    if len(phrases) != len(set(phrases)):
        return False
    terms = content(draft)
    if not terms or len(terms & content(evidence)) / len(terms) < 0.85:
        return False
    return all(len(terms & content(s)) >= min(2, len(content(s))) for s in passages)


def choose(paper, question):
    terms = concepts(question)
    priority = {"Results": 3, "Methods": 2, "Limitations": 1, "Passage": 1}
    if re.search(r"limitation|gap|failure", question, re.IGNORECASE):
        priority["Limitations"] = 10
    elif re.search(r"method|approach|architectur", question, re.IGNORECASE):
        priority["Methods"] = 5

    def score(i):
        item = paper["evidence"][i]
        text = item["quote"]
        return (
            int(len(text) < 580),
            priority.get(item["facet"], 0) + 2 * len(concepts(text) & terms),
            int(bool(NUMBERS.search(text))),
            -len(text),
        )

    return max(range(len(paper["evidence"])), key=score)


def shared_measures(papers):
    """Identify shared evaluation language without assuming comparable scores."""
    measures = (
        "hallucination rate",
        "factual accuracy",
        "answer quality",
        "faithfulness",
        "precision",
        "recall",
        "F1",
        "accuracy",
        "latency",
        "throughput",
        "Dice",
        "IoU",
        "AUC",
        "BLEU",
        "ROUGE",
        "perplexity",
        "robustness",
        "generalization",
        "computational cost",
        "inference time",
    )
    groups = []
    for measure in measures:
        pattern = re.compile(r"\b" + measure + r"s?\b", re.IGNORECASE)
        refs = []
        for i, paper in enumerate(papers):
            for j, passage in enumerate(paper["evidence"]):
                if pattern.search(passage["quote"]):
                    refs.append([i, j])
                    break
        if len(refs) >= 2:
            groups.append((measure, refs))
    if not groups:
        return []
    measure, refs = max(groups, key=lambda group: len(group[1]))
    return [
        {
            "text": f"{len(refs)} of the {len(papers)} selected sources mention {measure}. Check that they use the same test data and metric definition before comparing scores.",
            "kind": "Evidence count",
            "refs": refs,
        }
    ]


def framed(quote):
    """Use the training task's reported-speech form, keeping the original for checks."""
    if re.match(
        r"^(?:We (?:show|report|find|demonstrate)|Our results show) that ",
        quote,
        re.IGNORECASE,
    ):
        return quote
    sentence = re.sub(r"\b[Ww]e\b", "the authors", quote)
    sentence = re.sub(r"\b[Oo]ur\b", "the authors'", sentence)
    if re.match(
        r"^(?:The|This|These|In|A|An|Despite|However|Each|Although|When|For)\b",
        sentence,
    ):
        sentence = sentence[0].lower() + sentence[1:]
    return "We find that " + sentence


def synthesize(report):
    papers = report["sources"]
    if not papers:
        return {"engine": "none", "insights": [], "comparisons": []}
    objective = report["objective"]
    refs = [choose(p, objective) for p in papers]
    quotes = [p["evidence"][i]["quote"] for p, i in zip(papers, refs)]
    prompts = [
        prompt(p.get("title", objective)[:200], framed(quote))
        for p, quote in zip(papers, quotes)
    ]
    pairs = []
    # Compare pairs sharing a substantive concept, limiting the number of calls.
    for left in range(len(papers)):
        for right in range(left + 1, len(papers)):
            shared = content(quotes[left]) & content(quotes[right])
            if shared:
                pairs.append((len(shared), left, right))
    pairs = sorted(pairs, reverse=True)[:2]
    for _, a, b in pairs:
        prompts.append(
            comparison_prompt(framed(quotes[a][:480]), framed(quotes[b][:480]))
        )
    try:
        drafts = generate(prompts)
        engine = "FLAN-T5 Small · fine-tuned locally"
    except (OSError, ValueError, RuntimeError) as error:
        logger.warning("Survey generation unavailable (%s)", type(error).__name__)
        drafts = [""] * len(prompts)
        engine = "Model unavailable · source excerpts only"
    insights = []
    for i, quote in enumerate(quotes):
        draft = drafts[i].strip().replace(" a end-to-end ", " an end-to-end ")
        usable = supported(draft, [quote]) and tokens(draft) != tokens(quote)
        insights.append(
            {
                "text": draft if usable else quote,
                "kind": "Summary" if usable else "Excerpt",
                "refs": [[i, refs[i]]],
            }
        )
    comparisons = []
    for draft, (_, a, b) in zip(drafts[len(papers) :], pairs):
        left, right = quotes[a], quotes[b]
        words = content(draft)
        distinct = all(
            words & (content(x) - content(y)) for x, y in ((left, right), (right, left))
        )
        parts = re.fullmatch(
            r"The first study reports that (.+?)(?:, while the second|\. The second(?: study)?) reports that (.+)",
            draft,
            re.IGNORECASE,
        )
        if (
            distinct
            and parts
            and supported(parts[1] + ".", [left])
            and supported(parts[2], [right])
        ):
            text = draft
        else:
            # Avoid presenting a list of coincident keywords as a research conclusion.
            continue
        comparisons.append({"text": text, "refs": [[a, refs[a]], [b, refs[b]]]})
    comparisons.extend(shared_measures(papers))
    return {"engine": engine, "insights": insights, "comparisons": comparisons}
