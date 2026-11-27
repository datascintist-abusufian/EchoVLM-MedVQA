"""Step 2 - train the EchoVLM decoder with early stopping.

    python scripts/train_echovlm.py --cache-dir cache/ --out runs/echovlm
"""

import argparse

from transformers import AutoTokenizer

from echovlm.data import load_slake
from echovlm.embeddings import build_or_load_cache
from echovlm.data import encode_example, check_masking
from echovlm.train import TrainConfig, VQADataset, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="runs/echovlm")
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast on CUDA")
    args = ap.parse_args()

    ds = load_slake()
    cache = build_or_load_cache(None, ds, args.cache_dir, splits=("train", "validation"))
    tok = AutoTokenizer.from_pretrained("gpt2")

    ex = encode_example(ds["train"][0]["question"], ds["train"][0]["answer"], tok)
    print("masking check:", check_masking(ex, tok))

    tr = VQADataset(ds["train"], cache["train"], tok)
    va = VQADataset(ds["validation"], cache["validation"], tok)
    cfg = TrainConfig(max_epochs=args.max_epochs, seed=args.seed, amp=args.amp)
    res = train(tr, va, args.out, cfg)
    print(f"best validation loss: {res['best_val_loss']:.4f}  (paper: 0.2501 at epoch 10)")


if __name__ == "__main__":
    main()
