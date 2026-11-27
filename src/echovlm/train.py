"""Training loop with answer-restricted teacher forcing, cosine schedule with
one-epoch linear warmup, unit-norm clipping and early stopping (Section 4.6,
Table S6, Appendix A.5).

Paper run: 14 epochs, best validation loss 0.2501 at epoch 10, 35.0 min on a
Tesla T4.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .data import encode_example
from .model import EchoVLMDecoder, GPTConfig
from .utils import set_seed


@dataclass
class TrainConfig:
    max_epochs: int = 25
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    patience: int = 4
    seed: int = 42
    amp: bool = False
    num_workers: int = 0


class VQADataset(Dataset):
    """Pairs tokenised (question, answer) with the cached embedding at the same index."""

    def __init__(self, split, embeddings: torch.Tensor, tokenizer, seq_len: int = 64):
        assert len(split) == embeddings.shape[0], "embedding/partition misalignment"
        self.emb = embeddings
        self.items = [encode_example(q, a, tokenizer, seq_len) for q, a in zip(split["question"], split["answer"])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        ids = torch.tensor(e.input_ids)
        lab = torch.tensor(e.labels)
        # inputs are tokens[:-1]; targets are labels[1:]  (standard next-token shift)
        return ids[:-1], lab[1:], self.emb[i]


def lr_at(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warmup then cosine decay to zero (Loshchilov and Hutter, 2017)."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps + 1) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for x, y, z in loader:
        x, y, z = x.to(device), y.to(device), z.to(device)
        _, loss = model(x, z, y)
        k = (y != -1).sum().item()
        tot += loss.item() * k
        n += k
    model.train()
    return tot / max(1, n)


def train(train_ds: VQADataset, val_ds: VQADataset, out_dir: str | Path, cfg: TrainConfig = TrainConfig(),
          model_cfg: GPTConfig = GPTConfig(), device: str | None = None) -> dict:
    set_seed(cfg.seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(cfg.seed)
    tl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g, num_workers=cfg.num_workers)
    vl = DataLoader(val_ds, batch_size=64, shuffle=False)

    model = EchoVLMDecoder(model_cfg).to(device)
    print(f"trainable decoder parameters: {model.num_parameters():,}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(tl)
    total = cfg.max_epochs * steps_per_epoch
    warm = cfg.warmup_epochs * steps_per_epoch
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, bad, step, t0 = [], float("inf"), 0, 0, time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        run, nb = 0.0, 0
        for x, y, z in tl:
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, total, warm, cfg.lr)
            x, y, z = x.to(device), y.to(device), z.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, z, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            nb += 1
            step += 1
        val = evaluate_loss(model, vl, device)
        rec = {"epoch": epoch, "train_loss": run / nb, "val_loss": val,
               "lr": opt.param_groups[0]["lr"], "elapsed_s": time.time() - t0}
        history.append(rec)
        print(f"epoch {epoch:2d}  train {rec['train_loss']:.4f}  val {val:.4f}  lr {rec['lr']:.3e}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "step": step, "history": history}, out / f"epoch_{epoch:02d}.pt")
        if val < best:
            best, bad = val, 0
            torch.save({"model": model.state_dict(), "config": asdict(model_cfg), "epoch": epoch},
                       out / "best.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stopping after epoch {epoch}; best val loss {best:.4f}")
                break
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_loss": best, "history": history}


def load_decoder(path: str | Path, device: str = "cpu") -> EchoVLMDecoder:
    ck = torch.load(path, map_location=device)
    model = EchoVLMDecoder(GPTConfig(**ck.get("config", {})))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
