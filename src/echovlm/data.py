"""SLAKE loading, prompt construction and answer-restricted label masking.

Paper references: Section 4.2 (data), Section 4.3 (preprocessing),
Section 4.6 (training objective), Appendix A.1 and A.3.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np

DATASET_ID = "mdwiratathya/SLAKE-vqa-english"
SPLITS = ("train", "validation", "test")
EXPECTED_SIZES = {"train": 4919, "validation": 1053, "test": 1061}
IGNORE_INDEX = -1
SEQ_LEN = 64


def load_slake(cache_dir: str | None = None):
    """Load the official SLAKE partitions (English distribution) and verify sizes."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, cache_dir=cache_dir)
    for split in SPLITS:
        n = len(ds[split])
        print(f"{split:<10s} {n:>5d} items")
        if split in EXPECTED_SIZES and n != EXPECTED_SIZES[split]:
            print(f"  warning: paper reports {EXPECTED_SIZES[split]} items for {split}")
    return ds


def image_cluster_ids(split) -> np.ndarray:
    """Return one id per item identifying its source image.

    Clustered intervals and permutation tests (Section 4.10) resample images,
    not questions. Uses an explicit image-name column when the distribution
    provides one, otherwise hashes the decoded pixels.
    """
    for col in ("img_name", "image_name", "img_id", "image_id"):
        if col in split.column_names:
            return np.asarray(split[col])
    ids = []
    for img in split["image"]:
        arr = np.asarray(img.convert("RGB"))
        ids.append(hashlib.md5(arr.tobytes()).hexdigest())
    return np.asarray(ids)


def build_prompt(question: str) -> str:
    """Prompt string: 'Question: <q>\\nAnswer:' (Section 4.3)."""
    return f"Question: {question.strip()}\nAnswer:"


@dataclass
class EncodedExample:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]


def encode_example(question: str, answer: str, tokenizer, seq_len: int = SEQ_LEN) -> EncodedExample:
    """Answer-restricted supervision (Appendix A.3).

    * prompt and padding positions are set to IGNORE_INDEX;
    * answer tokens (tokenised with a leading space) and the terminal
      end-of-sequence token are supervised;
    * sequences are right-padded; overlong prompts are truncated from the
      LEFT so the answer survives intact.

    The mask is built from positions, never from token identity. The
    preliminary implementation described in the Limitations aliased the pad
    token to EOS and used it as the ignore index, so the model never learned
    to stop; that cannot happen here.
    """
    eos = tokenizer.eos_token_id
    prompt_ids = tokenizer.encode(build_prompt(question))
    answer_ids = tokenizer.encode(" " + str(answer).strip()) + [eos]

    budget = seq_len - len(answer_ids)
    if budget <= 0:
        raise ValueError("answer longer than the context window")
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[-budget:]

    ids = prompt_ids + answer_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
    attn = [1] * len(ids)

    pad = seq_len - len(ids)
    ids += [eos] * pad  # pad id value is irrelevant: masked by position below
    labels += [IGNORE_INDEX] * pad
    attn += [0] * pad
    return EncodedExample(ids, labels, attn)


def check_masking(example: EncodedExample, tokenizer) -> str:
    """Human-readable sanity check printed before training."""
    sup = [t for t, l in zip(example.input_ids, example.labels) if l != IGNORE_INDEX]
    return f"supervised span: {tokenizer.decode(sup)!r} ({len(sup)} tokens)"


def training_answer_vocabulary(answers: Iterable[str]) -> list[str]:
    """Distinct training answers (227 in SLAKE-English) used for answer ranking."""
    seen: dict[str, None] = {}
    for a in answers:
        seen.setdefault(str(a).strip(), None)
    return list(seen)
