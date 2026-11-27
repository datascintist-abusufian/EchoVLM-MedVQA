"""Step 3 - evaluate EchoVLM on the SLAKE test partition, once, after weights are fixed.

Exports per-item predictions for:
  * free-form greedy generation (primary)
  * closed-vocabulary answer ranking over all distinct training answers
  * zero-embedding and shuffled-image grounding ablations

    python scripts/evaluate_echovlm.py --ckpt runs/echovlm/best.pt --out results/
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from echovlm.ablations import shuffled_embeddings, zero_embeddings
from echovlm.data import image_cluster_ids, load_slake, training_answer_vocabulary
from echovlm.decoding import greedy_generate, rank_answers
from echovlm.embeddings import build_or_load_cache
from echovlm.metrics import accuracy_by_type, exact_match_vector
from echovlm.train import load_decoder
from echovlm.utils import answer_type


def run(model, tok, questions, emb, fn):
    return [fn(q, emb[i]) for i, q in enumerate(tqdm(questions, leave=False))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/echovlm/best.pt")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-ranking", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_slake()
    test = ds["test"]
    cache = build_or_load_cache(None, ds, args.cache_dir, splits=("test",))
    emb = cache["test"]
    clusters = image_cluster_ids(test)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = load_decoder(args.ckpt, args.device)
    qs, refs = list(test["question"]), list(test["answer"])

    gen = lambda q, z: greedy_generate(model, tok, q, z, max_new_tokens=12)  # noqa: E731
    conditions = {
        "echovlm_free": (emb, gen),
        "echovlm_zero_embedding": (zero_embeddings(emb), gen),
        "echovlm_shuffled_image": (shuffled_embeddings(emb, clusters), gen),
    }
    if not args.skip_ranking:
        cands = training_answer_vocabulary(ds["train"]["answer"])
        cand_ids = [tok.encode(" " + c) for c in cands]
        print(f"answer ranking over {len(cands)} candidates")
        conditions["echovlm_ranking"] = (emb, lambda q, z: rank_answers(model, tok, q, z, cands, cand_ids))

    for name, (e, fn) in conditions.items():
        preds = run(model, tok, qs, e, fn)
        correct = exact_match_vector(preds, refs)
        pd.DataFrame({"idx": range(len(qs)), "image_id": clusters, "question": qs, "reference": refs,
                      "answer_type": [answer_type(r) for r in refs], "prediction": preds,
                      "correct": correct.astype(int)}).to_csv(out / f"predictions_{name}.csv", index=False)
        acc = accuracy_by_type(correct, refs)
        print(f"{name:<26s} overall {100*acc['overall']:.2f}  closed {100*acc['closed']:.2f}  open {100*acc['open']:.2f}")


if __name__ == "__main__":
    main()
