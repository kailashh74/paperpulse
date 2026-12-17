"""Local sequence-to-sequence model for source-conditioned research summaries."""

import threading
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
MODEL = "google/flan-t5-small"
ASSETS = Path(__file__).resolve().parent / "experiments"
WEIGHTS = ASSETS / "survey_decoder.safetensors"
LOCK = threading.Lock()


def base():
    opts = {
        "repo_id": MODEL,
        "revision": REVISION,
        "allow_patterns": ["*.json", "model.safetensors", "spiece.model"],
    }
    try:
        path = snapshot_download(**opts, local_files_only=True)
        if not (Path(path) / "model.safetensors").exists():
            raise OSError("Incomplete checkpoint")
    except OSError:
        path = snapshot_download(**opts)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True)
    return tokenizer, model.eval()


@lru_cache(maxsize=1)
def trained():
    tok, model = base()
    model.decoder.block[-1].load_state_dict(load_file(str(WEIGHTS)), strict=True)
    return tok, model


def prompt(topic, passage):
    return f"Summarize the following research finding about {topic} in one sentence. Keep limitations and numbers accurate. Evidence: {passage}"


def comparison_prompt(left, right):
    return (
        "Compare these two published findings in one sentence. Attribute each result to its study. "
        f"First study: {left} Second study: {right}"
    )


@torch.inference_mode()
def generate(prompts):
    with LOCK:
        tok, model = trained()
        batch = tok(
            prompts, padding=True, truncation=True, max_length=384, return_tensors="pt"
        )
        output = model.generate(
            **batch, max_new_tokens=112, no_repeat_ngram_size=6, do_sample=False
        )
        return tok.batch_decode(output, skip_special_tokens=True)
