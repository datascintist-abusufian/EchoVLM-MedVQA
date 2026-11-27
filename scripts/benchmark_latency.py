"""Step 6 - computational cost at batch size 1 (Table 4.5).

    python scripts/benchmark_latency.py --ckpt runs/echovlm/best.pt --device cpu  --n 50
    python scripts/benchmark_latency.py --ckpt runs/echovlm/best.pt --device cuda --n 100
"""

import argparse
import json

from transformers import AutoTokenizer

from echovlm.data import load_slake
from echovlm.embeddings import FrozenCLIPEncoder
from echovlm.latency import benchmark, weight_footprint_gb
from echovlm.train import load_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/echovlm/best.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    test = load_slake()["test"]
    enc = FrozenCLIPEncoder(args.device)
    dec = load_decoder(args.ckpt, args.device)
    tok = AutoTokenizer.from_pretrained("gpt2")
    k = args.n + args.warmup
    res = benchmark(enc, dec, tok, test["image"][:k], test["question"][:k], args.device, args.n, args.warmup)
    n_params = dec.num_parameters() + enc.num_parameters()
    res["end_to_end_parameters"] = n_params
    res["weight_footprint_gb"] = weight_footprint_gb(n_params)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
