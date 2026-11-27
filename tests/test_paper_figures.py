"""Checks that the implementation reproduces figures stated in the manuscript.

None of these tests need network access or the dataset.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echovlm.analysis import error_type  # noqa: E402
from echovlm.metrics import binary_metrics, cohen_kappa  # noqa: E402
from echovlm.stats import mcnemar, wilson_interval  # noqa: E402
from echovlm.utils import answer_type, normalize_answer  # noqa: E402


# ----------------------------------------------------------------- model / training
torch = pytest.importorskip("torch")
from echovlm.ablations import derangement, image_level_derangement  # noqa: E402
from echovlm.model import EchoVLMDecoder, GPTConfig, parameter_budget  # noqa: E402
from echovlm.train import lr_at  # noqa: E402


def test_parameter_budget_matches_table_s4():
    b = parameter_budget(EchoVLMDecoder())
    assert b["token_embedding"] == 38_597_376
    assert b["output_head"] == 38_597_376
    assert b["attention"] == 9_437_184
    assert b["feed_forward"] == 18_874_368
    assert b["decoder_trainable"] == 105_506_304
    assert b["end_to_end"] == 192_962_304
    assert round(2_925_383_408 / b["end_to_end"], 1) == 15.2


def test_prefix_is_discarded_and_logits_align_with_tokens():
    m = EchoVLMDecoder(GPTConfig(vocab_size=101, n_embd=64, n_head=8, n_kv_head=8, n_layer=2))
    idx = torch.randint(0, 101, (3, 10))
    z = torch.randn(3, 64)
    assert m(idx, z).shape == (3, 10, 101)


def test_causal_text_cannot_leak_into_prefix_but_sees_it():
    torch.manual_seed(0)
    m = EchoVLMDecoder(GPTConfig(vocab_size=50, n_embd=64, n_head=4, n_kv_head=4, n_layer=2))
    for p in m.parameters():  # break zero-init so outputs depend on inputs
        torch.nn.init.normal_(p, std=0.2)
    idx = torch.randint(0, 50, (1, 6))
    z1, z2 = torch.randn(1, 64), torch.randn(1, 64)
    assert not torch.allclose(m(idx, z1), m(idx, z2))  # every text position is conditioned on z
    idx2 = idx.clone()
    idx2[0, -1] = (idx2[0, -1] + 1) % 50
    assert torch.allclose(m(idx, z1)[:, :-1], m(idx2, z1)[:, :-1])  # causality


def test_grouped_query_attention_supported():
    m = EchoVLMDecoder(GPTConfig(vocab_size=50, n_embd=64, n_head=8, n_kv_head=2, n_layer=1))
    assert m(torch.randint(0, 50, (2, 5)), torch.randn(2, 64)).shape == (2, 5, 50)


def test_learning_rate_column_of_table_s9():
    spe, total, warm, peak = 308, 25 * 308, 308, 3e-4
    reported = {1: 3.000e-4, 2: 2.987e-4, 3: 2.949e-4, 10: 2.074e-4, 13: 1.500e-4, 14: 1.304e-4}
    for epoch, lr in reported.items():
        assert math.isclose(lr_at(epoch * spe - 1, total, warm, peak), lr, rel_tol=2e-3)


def test_derangements_have_no_fixed_points():
    assert not np.any(derangement(1061) == np.arange(1061))
    clusters = np.repeat(np.arange(96), 11)[:1061]
    idx = image_level_derangement(clusters)
    assert not np.any(clusters[idx] == clusters)


# ----------------------------------------------------------------- data / labels
class ToyTokenizer:
    eos_token_id = 0

    def encode(self, s):
        return [ord(c) for c in s]  # ASCII only; id 0 is reserved for EOS

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_answer_restricted_masking_keeps_eos_supervised():
    from echovlm.data import IGNORE_INDEX, build_prompt, encode_example

    ex = encode_example("Which organ?", "Liver", ToyTokenizer(), seq_len=64)
    n_prompt = len(build_prompt("Which organ?"))
    sup = [l for l in ex.labels if l != IGNORE_INDEX]
    assert len(ex.input_ids) == len(ex.labels) == 64
    assert all(l == IGNORE_INDEX for l in ex.labels[:n_prompt])
    assert sup[-1] == ToyTokenizer.eos_token_id  # model learns to stop
    assert len(sup) == len(" Liver") + 1  # pad positions not supervised even though pad == eos


def test_left_truncation_preserves_answer():
    from echovlm.data import IGNORE_INDEX, encode_example

    ex = encode_example("x" * 200, "Right lung", ToyTokenizer(), seq_len=64)
    sup = [l for l in ex.labels if l != IGNORE_INDEX]
    assert ToyTokenizer().decode(sup[:-1]) == " Right lung"


# ----------------------------------------------------------------- evaluation
def test_normalisation():
    assert normalize_answer("The Liver.") == "liver"
    assert normalize_answer("  Lung, Spinal Cord ") == "lung spinal cord"
    assert answer_type("Yes") == "closed" and answer_type("Brain") == "open"


def test_closed_ended_metrics_table_4_4():
    e = binary_metrics(TP=148, FP=28, FN=27, TN=152)
    assert round(100 * e["accuracy"], 2) == 84.51
    assert round(100 * e["precision"], 2) == 84.09
    assert round(100 * e["recall"], 2) == 84.57
    assert round(100 * e["specificity"], 2) == 84.44
    assert round(100 * e["f1"], 2) == 84.33
    assert round(e["mcc"], 3) == 0.690
    p = binary_metrics(TP=149, FP=26, FN=26, TN=154)
    assert round(p["mcc"], 3) == 0.707 and round(100 * p["specificity"], 2) == 85.56


def test_mcnemar_and_kappa_section_2_5():
    r = mcnemar(98, 90)
    assert round(r["chi2"], 3) == 0.261 and round(r["p"], 3) == 0.610 and round(r["p_exact"], 3) == 0.610
    assert round(mcnemar(24, 27)["p"], 3) == 0.779
    assert round(mcnemar(74, 63)["p"], 3) == 0.393
    a = np.array([1] * 694 + [1] * 98 + [0] * 90 + [0] * 179, bool)
    b = np.array([1] * 694 + [0] * 98 + [1] * 90 + [0] * 179, bool)
    assert round(cohen_kappa(a, b), 3) == 0.536
    assert round(100 * a.mean(), 2) == 74.65 and round(100 * b.mean(), 2) == 73.89


def test_wilson_interval_table_4_2():
    lo, hi = wilson_interval(792, 1061)
    assert (round(100 * lo, 2), round(100 * hi, 2)) == (71.94, 77.17)


def test_error_taxonomy_precedence():
    assert error_type("no", "yes") == "Binary flip"
    assert error_type("", "liver") == "Empty output"
    assert error_type("the left lung lower lobe region", "liver") == "Verbose drift"
    assert error_type("lung", "lung, spinal cord") == "Partial multi-label"
    assert error_type("lung", "left lung") == "Substring or granularity mismatch"
    assert error_type("heart", "liver") == "Wrong entity"
