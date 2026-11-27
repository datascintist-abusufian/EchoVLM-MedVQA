"""Evaluation metrics and reference baselines (Section 4.9, Table S8, Appendix A.7)."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .utils import answer_type, normalize_answer


def exact_match_vector(predictions, references) -> np.ndarray:
    return np.array([normalize_answer(p) == normalize_answer(r) for p, r in zip(predictions, references)])


def accuracy_by_type(correct: np.ndarray, references) -> dict:
    types = np.array([answer_type(r) for r in references])
    out = {"overall": float(correct.mean()), "n": int(len(correct))}
    for t in ("closed", "open"):
        m = types == t
        out[t] = float(correct[m].mean()) if m.any() else float("nan")
        out[f"n_{t}"] = int(m.sum())
    return out


def confusion_counts(predictions, references, positive: str = "yes") -> dict:
    """Binary confusion matrix on the closed-ended subset, 'yes' as positive class.

    Every closed-ended prediction in the paper was itself yes or no; any other
    prediction on a closed item is counted as a negative prediction and also
    reported separately as `other`.
    """
    tp = fp = fn = tn = other = 0
    for p, r in zip(predictions, references):
        r, p = normalize_answer(r), normalize_answer(p)
        if r not in {"yes", "no"}:
            continue
        if p not in {"yes", "no"}:
            other += 1
        pred_pos, ref_pos = p == positive, r == positive
        tp += pred_pos and ref_pos
        fp += pred_pos and not ref_pos
        fn += (not pred_pos) and ref_pos
        tn += (not pred_pos) and (not ref_pos)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "other": other}


def binary_metrics(TP: int, FP: int, FN: int, TN: int, **_) -> dict:
    acc = (TP + TN) / (TP + TN + FP + FN)
    prec = TP / (TP + FP) if TP + FP else float("nan")
    rec = TP / (TP + FN) if TP + FN else float("nan")
    spec = TN / (TN + FP) if TN + FP else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    den = np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
    mcc = (TP * TN - FP * FN) / den if den else float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec, "specificity": spec, "f1": f1, "mcc": mcc}


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Chance-corrected agreement between two per-item correctness vectors."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    p0 = float((a == b).mean())
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (p0 - pe) / (1 - pe)


# --------------------------------------------------------------------------- baselines

def majority_class_predictions(train_answers, n_test: int) -> list[str]:
    top = Counter(normalize_answer(a) for a in train_answers).most_common(1)[0][0]
    return [top] * n_test


def _trigram(q: str) -> str:
    return " ".join(normalize_answer(q).split()[:3])


def answer_prior_predictions(train_questions, train_answers, test_questions) -> list[str]:
    """Most frequent training answer among questions sharing the leading trigram.

    Sees no image. Falls back to the global majority answer for unseen trigrams.
    """
    table: dict[str, Counter] = defaultdict(Counter)
    for q, a in zip(train_questions, train_answers):
        table[_trigram(q)][normalize_answer(a)] += 1
    fallback = Counter(normalize_answer(a) for a in train_answers).most_common(1)[0][0]
    return [table[_trigram(q)].most_common(1)[0][0] if _trigram(q) in table else fallback for q in test_questions]
