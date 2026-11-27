# EchoVLM: Resource-Efficient Medical Visual Question Answering

Code for the manuscript **"EchoVLM: A Resource-Efficient Vision-Language Pipeline for Medical Visual Question Answering"**, by Mingbo Niu and Md Abu Sufian (University of East London; IVR Low Carbon Research Institute, Chang'an University).

EchoVLM pairs a **frozen CLIP ViT-B/32** image encoder with a **four-layer autoregressive decoder** that sees the image as one pooled prefix token. It has **193.0 M parameters end to end** (105.5 M of them trainable). On the SLAKE radiology benchmark it was compared with **PaliGemma-3B adapted by LoRA** (2.93 B parameters), using the same test partition, the same metric and the same evaluation code.

> **Not for clinical use.** These are research artefacts evaluated on a public benchmark. About one answer in four is wrong. They have not been validated clinically or assessed as medical devices.

---

## Key results (SLAKE test set, n = 1,061 questions from 96 images)

| System | Params (end-to-end) | Overall | Clustered 95% CI | Closed (n=355) | Open (n=706) |
|---|---:|---:|---:|---:|---:|
| **EchoVLM, free generation** | **193.0 M** | **74.65%** | [72.22, 77.03] | 84.51% | **69.69%** |
| EchoVLM, answer ranking (227 candidates) | 193.0 M | 75.68% | — | 84.51% | 71.25% |
| PaliGemma-3B + LoRA | 2,925.4 M | 73.89% | [71.13, 76.55] | **85.35%** | 68.13% |
| PaliGemma-3B zero-shot | 2,925.4 M | 34.12% | — | 60.00% | 21.10% |
| Answer-prior control (no image) | 0 | 41.56% | — | 58.31% | 33.14% |
| Majority class | 0 | 16.49% | — | — | — |

* **No statistically significant difference was found** between the two systems, despite a **15.2-fold** difference in parameters. McNemar test on 188 discordant pairs: χ² = 0.261, p = 0.610. Image-clustered permutation test: p = 0.676. This means a difference was not detected. It does not show the two systems are equivalent.
* **The model really uses the image.** Replacing the image embedding with one from a different study cuts accuracy by 29.22 points, to 45.43%. Zeroing the embedding cuts it by 25.26 points, to 49.39%.
* **Main weakness: spatial and pathology questions.** Accuracy is 43.5% on position questions and 42.7% on abnormality questions, compared with 100% on modality. This fits the fact that global pooling throws away patch-level spatial information.
* **Cost:** end-to-end CPU latency is 0.455 s per query, using 0.77 GB of fp32 weights. PaliGemma-3B could not run on CPU at all within the 13.6 GB host memory used in the paper (it needs 11.7 GB at fp32).

All reported figures are in [`results/paper_results.json`](results/paper_results.json).

## Architecture

```
image ─► RGB, 224×224 bicubic, CLIP norm ─► frozen CLIP ViT-B/32 ─► pooled z ∈ R^768 (cached once per split)
                                                                          │
question ─► GPT-2 BPE ("Question: …\nAnswer:") ─► token embeddings        │
                                                     └──── concat [z ; tokens] at position 0, RMSNorm
                                                                 │
                         4 × pre-norm block: RoPE + QK-norm causal attention (8 heads) │ ReLU² MLP (4×)
                                                                 │
                       drop prefix position ─► untied LM head ─► tanh softcap 15 ─► answer tokens
```

| Decoder setting | Value | Decoder setting | Value |
|---|---|---|---|
| Layers / heads | 4 / 8 (KV heads 8) | Context length | 64 tokens |
| Width / head dim | 768 / 96 | Vocabulary | 50,257 (GPT-2) |
| FFN dim | 3,072 | Bias terms | none |
| Trainable params | 105,506,304 | Frozen encoder params | 87,456,000 |

There is no projection layer between the encoder and the decoder. The CLIP pooled output and the decoder width are both 768, so the link between image and text adds **zero** trainable parameters.

## Repository layout

```
src/echovlm/
  data.py         SLAKE loading, prompt format, answer-restricted label masking (A.1, A.3)
  embeddings.py   frozen CLIP encoder + per-split cache with alignment assertion (A.2)
  model.py        EchoVLM decoder with visual prefix conditioning (A.4)
  train.py        AdamW, cosine + 1-epoch warmup, clip 1.0, early stopping, checkpoints (A.5)
  decoding.py     greedy free-form generation; length-normalised answer ranking
  metrics.py      exact match, confusion-matrix metrics, kappa, majority / answer-prior baselines (A.7)
  stats.py        Wilson, image-clustered bootstrap, McNemar, exact binomial, cluster permutation (A.8)
  ablations.py    zero-embedding and image-level-derangement shuffle (A.9)
  analysis.py     question taxonomy, error taxonomy, multi-label analysis
  latency.py      end-to-end vs decoder-only timing harness, memory sampling (A.10)
baselines/paligemma_lora.py   PaliGemma-3B + LoRA training, LoRA and zero-shot evaluation (A.6)
scripts/                      runnable steps 1–6 (below)
app/dashboard.py              Streamlit dashboard: live inference, benchmark, prediction explorer (A.11)
results/paper_results.json    figures reported in the manuscript
tests/                        checks against figures stated in the paper
```

## Installation

```bash
git clone https://github.com/datascintist-abusufian/EchoVLM-MedVQA.git
cd EchoVLM-MedVQA
python -m venv .venv && source .venv/bin/activate
pip install -e ".[baseline,app,dev]"
pytest                     # 13 checks against the manuscript's tables
```

The PaliGemma checkpoint (`google/paligemma-3b-pt-224`) is gated. Accept its licence on Hugging Face and run `huggingface-cli login` before step 4.

## Reproducing the paper

| Step | Command | Paper reference |
|---|---|---|
| 1. Cache CLIP embeddings | `python scripts/cache_embeddings.py --cache-dir cache` | §4.3 |
| 2. Train EchoVLM | `python scripts/train_echovlm.py --cache-dir cache --out runs/echovlm` | §4.6, Table S6, S9 |
| 3. Evaluate + ablations | `python scripts/evaluate_echovlm.py --ckpt runs/echovlm/best.pt --out results` | §4.7, §4.11 |
| 4. PaliGemma-3B + LoRA | `python baselines/paligemma_lora.py --out runs/paligemma_lora --results results` | §4.5, Table S5, S16 |
| 5. Statistics and tables | `python scripts/compare_systems.py --results results` | §2.2–2.8 |
| 6. Latency | `python scripts/benchmark_latency.py --device cpu --n 50` (and `--device cuda --n 100`) | §2.4, Table 4.5 |
| Dashboard | `streamlit run app/dashboard.py` | §4.8 |

Step 3 writes per-item predictions (`results/predictions_*.csv`). Step 5 then recomputes every aggregate from those files without re-running inference: accuracies, Wilson and clustered intervals, McNemar and permutation tests, confusion metrics, category table, error taxonomy and multi-label analysis.

**Hardware used in the paper:** one NVIDIA Tesla T4 (15.6 GB), 2 vCPU Xeon, 13.6 GB RAM. EchoVLM trained for 14 epochs in 35.0 minutes. The best validation loss was 0.2501, at epoch 10.

## Protocol details worth knowing

* **Answer-restricted supervision.** Cross-entropy is computed only over answer tokens plus the final EOS. The mask is built from token positions, not token IDs, so padding with EOS can never stop the model learning when to stop.
* **One normalisation for every system:** lowercase, remove punctuation, remove *a/an/the*. A prediction counts as correct only on an exact match. No system gets its own post-processing.
* **Image-level clustering.** Several questions share each image, so confidence intervals resample images (10,000 bootstrap replicates), and the permutation test swaps outcomes image by image.
* **Two decoding protocols, reported separately.** Free-form greedy generation is the primary result (max 12 new tokens for EchoVLM, 20 for PaliGemma). Closed-vocabulary ranking over the 227 training answers is reported as an ablation.
* **The LoRA baseline uses fp16 weights with no quantisation, so it is LoRA, not QLoRA.** Only the 8-bit optimiser state is reduced precision.
* **Known asymmetry.** EchoVLM used early stopping (patience 4, up to 25 epochs). PaliGemma had a fixed 3 epochs with no validation-based selection.

## Limitations

The paper reports one run per system (seed 42), with training budgets that were not matched. The 0.75-point gap could easily be smaller than run-to-run variation. Only SLAKE was tested. The question categories come from wording cues in each question, not from dataset labels. The rules in `analysis.py` are a reconstruction of those cues, so per-category counts may differ slightly from Table S12. The planned next steps are: replicate across several seeds, rerun with matched budgets, condition on the 49 patch tokens instead of the pooled vector, and pre-train on biomedical data while keeping the model size fixed.

## Attribution and licence

The decoder block design is adapted from **[echovlm](https://github.com/vukadinovic936/echovlm) by Milos Vukadinovic (MIT licence)**, and the EchoVLM name comes from that project. This study contributes:

* swapping the encoder for general-domain CLIP ViT-B/32, so the pipeline works across CT, MRI and X-ray
* answer-restricted training
* the per-split embedding cache with an alignment check
* the shared evaluation and statistics protocol
* the visual-grounding ablations

Data: SLAKE (Liu et al., ISBI 2021), using the English distribution [`mdwiratathya/SLAKE-vqa-english`](https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english). The images and annotations are not redistributed in this repository.

Released under the [MIT licence](LICENSE).

## Citation

```bibtex
@misc{niu_sufian_echovlm_2026,
  title  = {EchoVLM: A Resource-Efficient Vision-Language Pipeline for Medical Visual Question Answering},
  author = {Niu, Mingbo and Sufian, Md Abu},
  year   = {2026},
  note   = {Manuscript; code at https://github.com/datascintist-abusufian/EchoVLM-MedVQA}
}
```

Contact: Md Abu Sufian, m.sufian@uel.ac.uk
