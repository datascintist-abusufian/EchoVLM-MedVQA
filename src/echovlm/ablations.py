"""Visual grounding ablations (Section 4.11, Appendix A.9).

Both conditions keep the prefix but destroy its correspondence with the
question, at evaluation time only; trained weights are untouched.
"""

from __future__ import annotations

import numpy as np
import torch


def zero_embeddings(emb: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(emb)


def derangement(n: int, seed: int = 42) -> np.ndarray:
    """Random permutation with no fixed points (no item keeps its own index)."""
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def image_level_derangement(clusters: np.ndarray, seed: int = 42) -> np.ndarray:
    """Map every item to an item from a *different* image.

    Deranging at the image level guarantees no question retains its own image,
    even though several questions share one image.
    """
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    perm = derangement(len(uniq), seed)
    first_item = {c: int(np.flatnonzero(inv == c)[0]) for c in range(len(uniq))}
    return np.array([first_item[perm[c]] for c in inv])


def shuffled_embeddings(emb: torch.Tensor, clusters: np.ndarray, seed: int = 42) -> torch.Tensor:
    idx = image_level_derangement(clusters, seed)
    return emb[torch.as_tensor(idx)]
