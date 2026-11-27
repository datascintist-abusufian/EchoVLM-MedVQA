"""Step 5 - every aggregate in the Results section, recomputed from exported
per-item predictions without re-running inference.

    python scripts/compare_systems.py --results results/
Writes results/summary.json and prints the main tables.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from echovlm.analysis import (ablation_categories, any_label_overlap, error_type, is_multilabel,
                              is_spatial, question_category)
from echovlm.data import load_slake
from echovlm.metrics import (accuracy_by_type, answer_prior_predictions, binary_metrics, cohen_kappa,
                             confusion_counts, exact_match_vector, majority_class_predictions)
from echovlm.stats import (clustered_bootstrap_ci, cluster_permutation_test, mcnemar, paired_contingency,
                           paired_difference, wilson_interval)


def load(res: Path, name: str):
    p = res / f"predictions_{name}.csv"
    return pd.read_csv(p, keep_default_na=False) if p.exists() else None


def pct(x):
    return round(100 * float(x), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--a", default="echovlm_free")
    ap.add_argument("--b", default="paligemma_lora")
    args = ap.parse_args()
    res = Path(args.results)
    summary: dict = {}

    a, b = load(res, args.a), load(res, args.b)
    refs, qs, clusters = a["reference"].tolist(), a["question"].tolist(), a["image_id"].to_numpy()

    # Reference baselines -----------------------------------------------------------
    ds = load_slake()
    tr_q, tr_a = ds["train"]["question"], ds["train"]["answer"]
    for name, preds in {"majority_class": majority_class_predictions(tr_a, len(qs)),
                        "answer_prior": answer_prior_predictions(tr_q, tr_a, qs)}.items():
        summary[name] = {k: pct(v) if isinstance(v, float) else v
                         for k, v in accuracy_by_type(exact_match_vector(preds, refs), refs).items()}

    # Accuracy table with Wilson and clustered intervals ---------------------------
    for name in [args.a, args.b, "echovlm_ranking", "paligemma_zero_shot",
                 "echovlm_zero_embedding", "echovlm_shuffled_image"]:
        df = load(res, name)
        if df is None:
            continue
        c = df["correct"].to_numpy().astype(bool)
        acc = accuracy_by_type(c, refs)
        lo, hi = wilson_interval(int(c.sum()), len(c))
        clo, chi = clustered_bootstrap_ci(c, clusters)
        summary[name] = {"overall": pct(acc["overall"]), "closed": pct(acc["closed"]), "open": pct(acc["open"]),
                         "wilson_ci": [pct(lo), pct(hi)], "clustered_ci": [pct(clo), pct(chi)]}
        # closed-ended confusion metrics
        cm = confusion_counts(df["prediction"], refs)
        summary[name]["confusion"] = cm
        summary[name]["closed_metrics"] = {k: round(v, 4) for k, v in binary_metrics(**cm).items()}
        # ablation categories (overlapping)
        cats = {}
        for cat in ("Modality", "Organ", "Position", "Abnormality"):
            m = np.array([cat in ablation_categories(q) for q in qs])
            cats[cat] = {"n": int(m.sum()), "acc": pct(c[m].mean()) if m.any() else None}
        summary[name]["ablation_categories"] = cats

    # Paired comparison ---------------------------------------------------------------
    if b is not None:
        ca, cb = a["correct"].to_numpy().astype(bool), b["correct"].to_numpy().astype(bool)
        types = a["answer_type"].to_numpy()
        tests = {}
        for subset, m in {"all": np.ones(len(ca), bool), "closed": types == "closed", "open": types == "open"}.items():
            ct = paired_contingency(ca[m], cb[m])
            mc = mcnemar(ct["a_only"], ct["b_only"])
            mc["p_cluster_permutation"] = cluster_permutation_test(ca[m], cb[m], clusters[m])
            tests[subset] = {"n": int(m.sum()), **ct, **{k: round(v, 4) for k, v in mc.items()}}
        pdiff = paired_difference(ca, cb)
        summary["paired"] = {"tests": tests, "agreement": pct((ca == cb).mean()),
                             "cohen_kappa": round(cohen_kappa(ca, cb), 3),
                             "difference_pp": pct(pdiff["diff"]), "se_pp": pct(pdiff["se"]),
                             "ci_pp": [pct(x) for x in pdiff["ci"]]}

        # Category-level results (exclusive taxonomy) ----------------------------------
        cat = [question_category(q, r) for q, r in zip(qs, refs)]
        rows = []
        for k, n in Counter(cat).most_common():
            m = np.array([c == k for c in cat])
            rows.append({"category": k, "n": n, args.a: pct(ca[m].mean()), args.b: pct(cb[m].mean())})
        summary["categories"] = rows
        sp = np.array([is_spatial(q) for q in qs])
        summary["spatial_broad"] = {"n": int(sp.sum()), args.a: pct(ca[sp].mean())}

        # Multi-label references ---------------------------------------------------------
        ml = np.array([is_multilabel(r) for r in refs])
        summary["multilabel"] = {
            "n": int(ml.sum()),
            f"{args.a}_exact": pct(ca[ml].mean()),
            f"{args.a}_any_label": pct(np.mean([any_label_overlap(p, r) for p, r, m in zip(a["prediction"], refs, ml) if m])),
            f"{args.b}_exact": pct(cb[ml].mean()),
        }

    # Error taxonomy -----------------------------------------------------------------------
    errs = Counter(error_type(p, r) for p, r, c in zip(a["prediction"], refs, a["correct"]) if not c)
    total = sum(errs.values())
    summary["error_taxonomy"] = {k: {"count": v, "share": pct(v / total)} for k, v in errs.most_common()}

    (res / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k not in ("categories",)}, indent=2)[:4000])
    if "categories" in summary:
        print(pd.DataFrame(summary["categories"]).to_string(index=False))


if __name__ == "__main__":
    main()
