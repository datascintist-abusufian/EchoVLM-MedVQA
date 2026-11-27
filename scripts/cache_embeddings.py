"""Step 1 - load SLAKE and cache frozen CLIP ViT-B/32 embeddings per partition.

    python scripts/cache_embeddings.py --cache-dir cache/
"""

import argparse

import torch

from echovlm.data import load_slake
from echovlm.embeddings import FrozenCLIPEncoder, build_or_load_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = load_slake()
    enc = FrozenCLIPEncoder(args.device)
    print(f"CLIP ViT-B/32 vision parameters (frozen): {enc.num_parameters():,}")
    cache = build_or_load_cache(enc, ds, args.cache_dir)
    for k, v in cache.items():
        print(f"{k:<10s} embeddings {tuple(v.shape)}  ok")


if __name__ == "__main__":
    main()
