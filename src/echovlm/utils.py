"""Shared helpers: seeding, normalisation, answer-type split."""

from __future__ import annotations

import os
import random
import re
import string

import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def set_seed(seed: int = 42) -> None:
    """Fix every random number generator used in the pipeline (paper: seed 42)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency elsewhere
        pass


def normalize_answer(text: str) -> str:
    """The single normalisation applied to predictions and references alike.

    Section 4.9.3: lower-case, strip punctuation, remove the articles
    a / an / the. No spelling correction or system-specific rewriting.
    """
    text = str(text).lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)


def answer_type(reference: str) -> str:
    """Closed-ended when the normalised reference is exactly yes or no."""
    return "closed" if normalize_answer(reference) in {"yes", "no"} else "open"
