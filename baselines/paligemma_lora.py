"""Comparative arm: PaliGemma-3B (pt-224) adapted by LoRA (Section 4.5, Table S5, Appendix A.6).

* base weights float16, NOT quantised (this is LoRA, not QLoRA)
* adapters on attention query and value projections only: r=8, alpha=16, dropout=0.05
* paged AdamW with 8-bit optimiser state, lr 2e-4, cosine, clip 0.3
* per-device batch 2 x grad-accum 16 (effective 32), 3 fixed epochs, no
  validation-based selection (the protocol asymmetry stated in the paper)
* prompt = image token + question; answer via the processor `suffix`, which
  masks the prefix when building labels
* zero-shot reference = the same model with adapters disabled

The checkpoint is gated on Hugging Face: accept the licence and run
`huggingface-cli login` first.

    python baselines/paligemma_lora.py --out runs/paligemma_lora --results results/
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from echovlm.data import image_cluster_ids, load_slake
from echovlm.metrics import accuracy_by_type, exact_match_vector
from echovlm.utils import answer_type, set_seed

MODEL_ID = "google/paligemma-3b-pt-224"


def prompt(q: str) -> str:
    return "<image>" + q.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/paligemma_lora")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    set_seed(42)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (PaliGemmaForConditionalGeneration, PaliGemmaProcessor, Trainer,
                              TrainingArguments)

    ds = load_slake()
    processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
    base = PaliGemmaForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16,
                                                             device_map="auto")
    assert next(base.parameters()).dtype == torch.float16, "base weights must be float16"
    print(f"loaded parameters: {sum(p.numel() for p in base.parameters()):,}  (paper: 2,925,383,408)")

    if args.eval_only:
        model = PeftModel.from_pretrained(base, args.out)
    else:
        lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
                          task_type="CAUSAL_LM")
        model = get_peft_model(base, lora)
        for n, p in model.named_parameters():  # keep trainable adapters in fp32 for stable fp16 AMP
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()

        def collate(batch):
            enc = processor(text=[prompt(b["question"]) for b in batch],
                            images=[b["image"].convert("RGB") for b in batch],
                            suffix=[str(b["answer"]).strip() for b in batch],
                            return_tensors="pt", padding="longest")
            enc["pixel_values"] = enc["pixel_values"].to(torch.float16)
            return enc

        targs = TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=2,
            gradient_accumulation_steps=16, learning_rate=2e-4, lr_scheduler_type="cosine",
            optim="paged_adamw_8bit", max_grad_norm=0.3, fp16=True, logging_steps=10,
            save_strategy="epoch", eval_strategy="no", remove_unused_columns=False,
            dataloader_pin_memory=False, report_to="none", seed=42,
        )
        Trainer(model=model, args=targs, train_dataset=ds["train"], data_collator=collate).train()
        model.save_pretrained(args.out)

    # ---------------------------------------------------------------- evaluation
    model.eval()
    test = ds["test"]
    qs, refs = list(test["question"]), list(test["answer"])
    clusters = image_cluster_ids(test)

    @torch.no_grad()
    def generate_all():
        preds = []
        for ex in tqdm(test, leave=False):
            enc = processor(text=prompt(ex["question"]), images=ex["image"].convert("RGB"),
                            return_tensors="pt").to(model.device)
            enc["pixel_values"] = enc["pixel_values"].to(torch.float16)
            n = enc["input_ids"].shape[-1]
            out = model.generate(**enc, max_new_tokens=20, do_sample=False)
            preds.append(processor.decode(out[0][n:], skip_special_tokens=True).split("\n")[0].strip())
        return preds

    res_dir = Path(args.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    preds_lora = generate_all()
    with model.disable_adapter():  # zero-shot reference: identical model, adapters off
        preds_zero = generate_all()
    for name, preds in (("paligemma_lora", preds_lora), ("paligemma_zero_shot", preds_zero)):
        correct = exact_match_vector(preds, refs)
        pd.DataFrame({"idx": range(len(qs)), "image_id": clusters, "question": qs, "reference": refs,
                      "answer_type": [answer_type(r) for r in refs], "prediction": preds,
                      "correct": correct.astype(int)}).to_csv(res_dir / f"predictions_{name}.csv", index=False)
        acc = accuracy_by_type(correct, refs)
        print(f"{name:<22s} overall {100*acc['overall']:.2f}  closed {100*acc['closed']:.2f}  open {100*acc['open']:.2f}")


if __name__ == "__main__":
    main()
