"""Reading paths and recent publication patterns from the active local index."""

import re
from datetime import date, timedelta

from foundations import IDENTIFIERS
from research import card, concepts
from storage import key

# Titles, retrieval terms, source identifiers, intuition, exercise and answer.
PATHS = [
    (
        "Transformers & attention",
        "transformer|transformers|self attention|attention mechanism|attention",
        "1706.03762 1409.0473",
        "Attention lets each position weigh information from other positions. A Transformer uses attention to connect words without processing the sentence one word at a time.",
        "In ‘The glass broke because it fell’, which earlier word helps interpret ‘it’?",
        "Glass. Attention can connect a pronoun to relevant words, even when other words sit between them.",
    ),
    (
        "Neural networks",
        "neural networks|neural network|deep learning|backpropagation|gradient descent",
        "https://doi.org/10.1109/5.726791 1206.5533",
        "A neural network learns a sequence of transformations. Backpropagation tells each layer how its weights contributed to the prediction error.",
        "Why propagate the error back through earlier layers?",
        "Earlier layers also shape the output. The gradients tell the optimizer how to adjust their weights.",
    ),
    (
        "Retrieval-augmented generation",
        "rag|retrieval augmented generation|retrieval augmentation",
        "2005.11401 2004.04906",
        "A retriever selects passages relevant to a question. A generator reads those passages alongside the question to produce an answer.",
        "If a fact changes in a handbook, which part could you update first?",
        "Update the indexed handbook and check that the retriever returns the revised passage. You may not need to retrain the generator.",
    ),
    (
        "Diffusion models",
        "diffusion|diffusion models|diffusion model|latent diffusion",
        "2006.11239 2112.10752",
        "A diffusion model learns how to reverse the gradual addition of noise. Generation starts with noise and repeatedly moves toward a sample that resembles the training data.",
        "What does a denoising step learn to do?",
        "Estimate how to move from a noisy sample toward a slightly cleaner one.",
    ),
    (
        "Reinforcement learning",
        "reinforcement learning|deep reinforcement learning|q learning|dqn|ppo",
        "1312.5602 1707.06347",
        "An agent chooses actions and learns from the rewards that follow. A good action can be valuable because of what it makes possible several steps later.",
        "Why might an agent skip an immediate reward?",
        "A different action may lead to a larger total reward over the rest of the episode.",
    ),
    (
        "Word embeddings",
        "embeddings|word embeddings|word2vec|word vectors",
        "1301.3781 1310.4546",
        "An embedding represents a word with a list of numbers. Learning from word use can place related words near each other in that space.",
        "How would you check whether an embedding captures meaning?",
        "Compare its nearest neighbours against related words in a held-out set, then inspect mistakes and ambiguous words.",
    ),
    (
        "Convolutional networks",
        "convolutional networks|cnn|convolutional neural networks|resnet|computer vision",
        "https://doi.org/10.1109/5.726791 1512.03385",
        "A convolutional layer applies a shared filter to different parts of an image. Later layers can combine small patterns into larger structures.",
        "Why use the same filter in different image regions?",
        "The same feature may occur at different locations. Sharing weights also reduces the number of parameters.",
    ),
    (
        "Graph neural networks",
        "gnn|gnns|graph neural networks|graph neural network|graph convolution",
        "1609.02907 1710.10903",
        "A graph neural network updates a node using information from its neighbours. Stacking layers lets information travel farther across the graph.",
        "In a citation graph, what might a paper learn from its neighbours?",
        "Features of the papers it cites can provide context for classifying its topic.",
    ),
    (
        "Language models",
        "llm|llms|large language models|language models|bert|gpt",
        "1810.04805 2005.14165",
        "A language model learns patterns in sequences of tokens. Training objectives differ. BERT learns to recover hidden tokens, while autoregressive models learn to predict what comes next.",
        "What context can a masked-token model use?",
        "It can use the tokens on both sides of the hidden token.",
    ),
    (
        "Recurrent networks & LSTM",
        "lstm|rnn|recurrent networks|long short term memory",
        "https://doi.org/10.1162/neco.1997.9.8.1735 https://doi.org/10.1109/72.279181",
        "Recurrent networks pass a state from one step to the next. LSTM adds a memory path and gates to help preserve information across long intervals.",
        "Why is a long delay between a clue and a prediction difficult?",
        "The learning signal can shrink as it passes back through many steps, making the early clue hard to learn from.",
    ),
    (
        "Low-rank adaptation",
        "lora|qlora|low rank adaptation|fine tuning|finetuning",
        "2106.09685 2305.14314",
        "LoRA freezes the original weights and trains a small pair of matrices that express a change to them.",
        "What would you save when adapting one model to several tasks?",
        "Keep the shared base model and save the smaller learned updates for each task.",
    ),
    (
        "Generative adversarial networks",
        "gan|gans|generative adversarial networks",
        "1406.2661 1511.06434",
        "A generator creates samples. A discriminator learns to tell generated samples from real ones. Each network gives the other a moving target during training.",
        "What provides a learning signal to the generator?",
        "The discriminator’s assessment of the generated samples provides a signal for changing the generator.",
    ),
    (
        "Optimisation with Adam",
        "optimization|optimisation|adam|adam optimizer",
        "1412.6980 1206.5533",
        "Adam tracks moving averages of gradients and squared gradients. It uses these estimates to scale the size of updates for individual parameters.",
        "Why might two parameters take differently sized steps?",
        "Their gradient histories can have different magnitudes, which affects Adam’s scaling.",
    ),
    (
        "Vision and language",
        "clip|vision language models|multimodal learning",
        "2103.00020 2010.11929",
        "Contrastive image–text training brings matched image and caption representations closer together than mismatched pairs.",
        "How could you use this to search images with text?",
        "Encode the search phrase and rank images by how close their representations are to the text representation.",
    ),
    (
        "Tool-using agents",
        "agents|agentic ai|language agents|ai agents|tool use",
        "2210.03629 2302.04761",
        "A tool-using language model can take an action, observe the result and use that observation to decide what to do next.",
        "Why check a tool response before taking the next action?",
        "The observation may reveal a wrong assumption or change which step is useful next.",
    ),
]

TOPICS = {
    "Language agents": r"\b(?:agentic|multi.agent|llm agents?|language agents?|tool.use)\b",
    "Vision-language models": r"\b(?:vision.language|vlms?|multimodal (?:large )?language models?)\b",
    "Diffusion models": r"\bdiffusion (?:models?|polic\w+|transformers?)\b",
    "Retrieval-augmented generation": r"\b(?:retrieval.augmented generation|RAG)\b",
    "Reinforcement learning": r"\breinforcement learning\b",
    "Graph neural networks": r"\b(?:graph neural networks?|gnns?)\b",
    "World models": r"\bworld models?\b",
    "Test-time scaling": r"\b(?:test.time (?:scaling|compute)|inference.time scaling)\b",
    "Reasoning models": r"\b(?:reasoning models?|chain.of.thought|reasoning llms?)\b",
    "Model distillation": r"\b(?:knowledge|model) distillation\b",
    "Robotic manipulation": r"\b(?:robotic? manipulation|vision.language.action)\b",
    "Hallucination detection": r"\bhallucination(?:s| detection)?\b",
    "Mixture of experts": r"\b(?:mixture.of.experts|MoE)\b",
    "Federated learning": r"\bfederated learning\b",
    "Video generation": r"\bvideo (?:generation|synthesis)\b",
    "Language model safety": r"\b(?:jailbreak\w*|prompt injection|llm safety|safety alignment)\b",
}


def recent_topics(papers):
    try:
        end = date.fromisoformat(max(p.get("timestamp", "")[:10] for p in papers))
    except ValueError:
        return {}
    start = end - timedelta(days=6)
    dates = [
        (start - timedelta(days=7)).isoformat(),
        start.isoformat(),
        end.isoformat(),
    ]
    windows = [[], []]
    for p in papers:
        d = p.get("timestamp", "")[:10]
        if dates[0] <= d <= dates[2]:
            windows[int(d >= dates[1])].append(p)
    if min(map(len, windows)) < 10:
        return {}
    topics = []
    for name, expr in TOPICS.items():
        match = re.compile(expr, re.IGNORECASE).search
        old, new = ([p for p in window if match(p["text"])] for window in windows)
        if len(new) < 5:
            continue
        delta = 1000 * (len(new) / len(windows[1]) - len(old) / len(windows[0]))
        if delta <= 0:
            continue
        sample = sorted(
            new, key=lambda p: (bool(match(p["title"])), p["timestamp"]), reverse=True
        )[:6]
        topics.append(
            {
                "name": name,
                "count": len(new),
                "previous": len(old),
                "change": round(delta, 1),
                "papers": [card(p, name) for p in sample],
            }
        )
    return {
        "dates": dates,
        "sizes": list(map(len, windows)),
        "topics": sorted(topics, key=lambda t: -t["change"])[:5],
    }


def match_path(query):
    name = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
    name = re.sub(
        r"^(?:explain|teach me|what (?:is|are)|how (?:do|does)) (?:a |an |the )?",
        "",
        name,
    )
    name = re.sub(r" (?:work|works|in simple terms)$", "", name)
    return next(
        (
            p
            for p in PATHS
            if name in p[1].split("|")
            or name == re.sub(r"[^a-z0-9]+", " ", p[0].casefold()).strip()
        ),
        None,
    )


def reading_path(report, rows, eligible, limit):
    path = match_path(report["objective"])
    if not path:
        return
    catalog = {
        key(rows[i]): rows[i]
        for i in (range(len(rows)) if eligible is None else eligible)
        if rows[i].get("type") == "research" and key(rows[i]) in IDENTIFIERS
    }
    first = []
    for pid in path[2].split():
        if pid not in catalog:
            continue
        p = card(catalog[pid], path[0])
        if p["evidence"]:
            words = concepts(path[3]) | concepts(path[0])
            p["evidence"].sort(
                key=lambda e: len(words & concepts(e["quote"])), reverse=True
            )
            p["classic"] = True
            first.append(p)
    if not first:
        return
    ids = {p["id"] for p in first}
    others = [p for p in report["sources"] if p["id"] not in ids]
    report["sources"] = (first + sorted(others, key=lambda p: p["date"], reverse=True))[
        :limit
    ]
    report["lesson"] = {
        "name": path[0],
        "idea": path[3],
        "check": path[4],
        "answer": path[5],
        "refs": [[i, 0] for i in range(min(limit, len(first)))],
    }
    report["status"] = "Evidence found"
