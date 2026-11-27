"""Post-hoc error localisation: question categories and error taxonomy.

The eleven-way taxonomy (Table S12) and the overlapping ablation categories
(Table 4.13) are lexical devices derived from question surface form, used for
error localisation rather than headline reporting. The keyword lists below are
a reconstruction from the manuscript's description; per-category counts can
differ slightly from the published tables if the original rules differed.

The error taxonomy (Table S13) follows the exact order of precedence stated in
Section 2.7.
"""

from __future__ import annotations

import re

from .utils import normalize_answer

_W = lambda *ws: re.compile(r"\b(" + "|".join(ws) + r")\b")  # noqa: E731

# Order matters: the first matching rule wins (exclusive taxonomy).
CATEGORY_RULES: list[tuple[str, re.Pattern]] = [
    ("Knowledge", _W("function", "used for", "treat", "treatment", "cause", "causes", "prevent", "symptom", "symptoms")),
    ("Modality", _W("modality", "mri", "ct", "x ray", "xray", "t1", "t2", "scan type", "kind of scan", "kind of image", "type of image", "taken by")),
    ("Imaging plane", _W("plane", "transverse", "coronal", "sagittal", "axial")),
    ("Position / location", _W("where", "located", "location", "which side", "left", "right", "upper", "lower", "position")),
    ("Abnormality / disease", _W("abnormal", "abnormality", "disease", "diseases", "lesion", "lesions", "tumor", "tumour", "nodule", "mass", "effusion", "pneumonia", "cardiomegaly", "edema", "pneumothorax", "infiltration", "atelectasis", "healthy", "normal")),
    ("Quantity", _W("how many", "number of")),
    ("Size comparison", _W("larger", "bigger", "smaller", "largest", "smallest", "size")),
    ("Attribute (colour, shape)", _W("color", "colour", "shape")),
    ("Organ identification", _W("organ", "organs", "part", "body part", "which part", "what part", "contain", "contains", "include")),
    ("Presence (binary)", re.compile(r"^(is|are|does|do|was|were|can|could)\b")),
]


def question_category(question: str, reference: str | None = None) -> str:
    q = normalize_answer(question)
    for name, pat in CATEGORY_RULES:
        if pat.search(q):
            # Binary "is there ... organ" questions are presence questions.
            if name == "Organ identification" and reference is not None and normalize_answer(reference) in {"yes", "no"}:
                return "Presence (binary)"
            return name
    return "Other"


ABLATION_RULES = {
    "Modality": _W("modality", "mri", "ct", "x ray", "xray", "scan", "kind of image", "type of image"),
    "Organ": _W("organ", "organs", "part", "body part"),
    "Position": _W("where", "located", "left", "right"),
    "Abnormality": _W("abnormal", "abnormality", "disease", "diseases", "lesion", "tumor", "tumour", "nodule", "mass", "effusion", "pneumonia", "cardiomegaly", "edema", "healthy", "normal"),
}


def ablation_categories(question: str) -> list[str]:
    """Overlapping lexical categories used in the grounding ablations."""
    q = normalize_answer(question)
    return [k for k, pat in ABLATION_RULES.items() if pat.search(q)]


def is_spatial(question: str) -> bool:
    """Broad lexical definition of spatially grounded questions (214 test items)."""
    return bool(ABLATION_RULES["Position"].search(normalize_answer(question)))


def _labels(reference: str) -> list[str]:
    return [normalize_answer(x) for x in re.split(r"[,;/]| and ", str(reference)) if normalize_answer(x)]


def error_type(prediction: str, reference: str) -> str:
    """Rule order exactly as in Section 2.7."""
    p, r = normalize_answer(prediction), normalize_answer(reference)
    if r in {"yes", "no"}:
        return "Binary flip"
    if not p:
        return "Empty output"
    if len(p.split()) > 4:
        return "Verbose drift"
    labels = _labels(reference)
    if len(labels) > 1 and any(l in p for l in labels):
        return "Partial multi-label"
    pw, rw = set(p.split()), set(r.split())
    if pw < rw or rw < pw:
        return "Substring or granularity mismatch"
    return "Wrong entity"


def is_multilabel(reference: str) -> bool:
    return len(_labels(reference)) > 1


def any_label_overlap(prediction: str, reference: str) -> bool:
    p = normalize_answer(prediction)
    return any(l and l in p for l in _labels(reference))
