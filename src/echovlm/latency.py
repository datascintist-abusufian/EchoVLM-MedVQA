"""End-to-end and decoder-only latency harness (Section 4.10, Table 4.5, Appendix A.10).

End-to-end covers what a deployed system executes for one query: CLIP
preprocessing, the frozen encoder forward pass and greedy decoding. Decoder-only
starts from a pre-computed embedding; a cached-feature benchmark measures only
this and understates deployment cost (the 0.2684 s vs 0.4550 s CPU correction).
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from .decoding import greedy_generate


def _summary(xs) -> dict:
    xs = np.asarray(xs)
    return {"mean": float(xs.mean()), "median": float(np.median(xs)), "sd": float(xs.std(ddof=1)),
            "p95": float(np.percentile(xs, 95)), "n": int(len(xs))}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def benchmark(encoder, decoder, tokenizer, images, questions, device: str, n: int, warmup: int = 10) -> dict:
    """Batch size 1. Returns end-to-end, encoder and decoder-only statistics."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        import psutil

        rss0 = psutil.Process(os.getpid()).memory_info().rss
    except ImportError:  # pragma: no cover
        psutil, rss0 = None, 0

    e2e, enc, dec = [], [], []
    total = warmup + n
    for i in range(total):
        img, q = images[i % len(images)], questions[i % len(questions)]
        _sync(device)
        t0 = time.perf_counter()
        z = encoder(img)[0]
        _sync(device)
        t1 = time.perf_counter()
        greedy_generate(decoder, tokenizer, q, z)
        _sync(device)
        t2 = time.perf_counter()
        if i >= warmup:
            e2e.append(t2 - t0)
            enc.append(t1 - t0)
            dec.append(t2 - t1)

    res = {"end_to_end": _summary(e2e), "encoder": _summary(enc), "decoder_only": _summary(dec)}
    res["encoder_share"] = res["encoder"]["mean"] / res["end_to_end"]["mean"]
    if dev.type == "cuda":
        res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    elif psutil is not None:
        res["activation_mem_gb"] = (psutil.Process(os.getpid()).memory_info().rss - rss0) / 1e9
    return res


def weight_footprint_gb(n_params: int) -> dict:
    return {"float32": n_params * 4 / 1e9, "float16": n_params * 2 / 1e9}
