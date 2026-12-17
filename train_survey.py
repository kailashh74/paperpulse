"""Fine-tune the final FLAN-T5 decoder block using sentence compression pairs."""

import hashlib
import json
import random
import re

import torch
from safetensors.torch import save_file

from storage import key, paths, read_pair
from survey_model import ASSETS, REVISION, WEIGHTS, base, comparison_prompt, prompt

SEED = 174
BATCH = 8
MANIFEST = ASSETS / "survey_examples.json"


def dataset():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    blocked = {
        p["id"]
        for p in json.loads((ASSETS.parent / "benchmark/papers.json").read_text())
    }
    blocked.update(json.loads((ASSETS / "training_ids.json").read_text()))
    prefix = re.compile(
        r"^(?:Our (?:results|experiments|findings) (?:show|demonstrate|indicate|suggest|reveal)|We (?:find|observe|demonstrate|show|report)|Experimental results (?:show|demonstrate|indicate)|Results (?:show|suggest)) that (.+[.])$",
        re.IGNORECASE,
    )
    pairs = []
    rows = read_pair(*paths())[1]
    for row in sorted(
        rows, key=lambda r: hashlib.sha256(str(key(r)).encode()).digest()
    ):
        if (
            row.get("type") != "research"
            or key(row) in blocked
            or not row.get("arxiv_id")
        ):
            continue
        for sentence in re.split(
            r"(?<=[.!?])\s+", row["text"].removeprefix(row["title"] + ". ")
        ):
            match = prefix.match(sentence)
            if (
                match
                and 9 <= len(match[1].split()) <= 34
                and not re.search(r"\b(we|our|us)\b", match[1], re.IGNORECASE)
            ):
                summary = match[1][0].upper() + match[1][1:]
                pairs.append([key(row), row["title"], sentence, summary])
                break
        if len(pairs) >= 192:
            break
    if len(pairs) < 64:
        raise RuntimeError(f"Only {len(pairs)} training examples available")
    MANIFEST.write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pairs


def tasks(rows):
    singles = [(prompt(t, s), answer) for _, t, s, answer in rows]
    # Practice attribution separately from copying a paper's first-person claims.
    for _, topic, _, answer in rows:
        if answer.startswith(("The ", "A ", "An ")):
            singles.append(
                (
                    prompt(
                        topic,
                        "In this work, we show that " + answer[0].lower() + answer[1:],
                    ),
                    answer,
                )
            )
    pairs = []
    # Both members come from the same split. Their reported outcomes keep
    # separate attribution even when they address a related topic.
    remaining = sorted(rows, key=lambda r: len(r[-1]))
    while len(remaining) > 1:
        left = remaining.pop(0)
        terms = set(re.findall(r"[a-z]{5,}", left[1].lower()))
        right = max(
            remaining, key=lambda row: len(terms.intersection(row[1].lower().split()))
        )
        remaining.remove(right)

        def finding(row):
            return row[2].split(" that ", 1)[-1].rstrip(".")

        pairs.append(
            (
                comparison_prompt(left[2], right[2]),
                f"The first study reports that {finding(left)}, while the second reports that {finding(right)}.",
            )
        )
    return singles + pairs


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    examples = dataset()
    rng = random.Random(SEED)
    rng.shuffle(examples)
    split = len(examples) // 6
    validation, training = tasks(examples[:split]), tasks(examples[split:])
    split = len(validation)
    tok, model = base()
    model.requires_grad_(False)
    block = model.decoder.block[-1]
    block.requires_grad_(True)
    optimizer = torch.optim.AdamW(block.parameters(), lr=0.0002)

    def loss(rows):
        inputs = tok(
            [question for question, _ in rows],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        targets = tok(
            [answer for *_, answer in rows], padding=True, return_tensors="pt"
        ).input_ids
        targets[targets == tok.pad_token_id] = -100
        return model(**inputs, labels=targets, use_cache=False).loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        return (
            sum(
                float(loss(validation[i : i + BATCH])) * len(validation[i : i + BATCH])
                for i in range(0, split, BATCH)
            )
            / split
        )

    initial = best = evaluate()
    print("Base validation loss", initial, flush=True)
    losses = []
    for epoch in range(3):
        rng.shuffle(training)
        block.train()
        for i in range(0, len(training), BATCH):
            optimizer.zero_grad()
            value = loss(training[i : i + BATCH])
            value.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
            optimizer.step()
        score = evaluate()
        print("Epoch", epoch + 1, score, flush=True)
        losses.append(score)
        if score < best:
            best = score
            tmp = WEIGHTS.with_suffix(".tmp")
            save_file(block.state_dict(), str(tmp))
            tmp.replace(WEIGHTS)
    if best >= initial:
        raise RuntimeError("Validation loss did not improve")
    report = {
        "base_revision": REVISION,
        "seed": SEED,
        "train": len(training),
        "validation": split,
        "base_loss": initial,
        "epoch_losses": losses,
        "selected_epoch": losses.index(best) + 1,
        "trainable_parameters": sum(p.numel() for p in block.parameters()),
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }
    (ASSETS / "survey_training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    train()
