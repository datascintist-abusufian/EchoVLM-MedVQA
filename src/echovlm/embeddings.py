"""Frozen CLIP ViT-B/32 encoder and per-partition embedding cache.

Section 4.3 / 4.4.3, Appendix A.2. Images are converted to RGB, resized to
224x224 (bicubic) and normalised with CLIP statistics by the CLIP processor;
the pooled 768-d classification-token output is the image representation.
"""

from __future__ import annotations

from pathlib import Path

import torch

CLIP_ID = "openai/clip-vit-base-patch32"
EMBED_DIM = 768


class FrozenCLIPEncoder:
    """Wraps CLIPVisionModel. No gradient ever reaches the encoder."""

    def __init__(self, device: str | torch.device = "cpu", model_id: str = CLIP_ID):
        from transformers import CLIPImageProcessor, CLIPVisionModel

        self.device = torch.device(device)
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPVisionModel.from_pretrained(model_id).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, images) -> torch.Tensor:
        if not isinstance(images, (list, tuple)):
            images = [images]
        images = [im.convert("RGB") for im in images]
        pixel = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        return self.model(pixel_values=pixel).pooler_output.float()  # (B, 768)


def embed_split(encoder: FrozenCLIPEncoder, split, batch_size: int = 64) -> torch.Tensor:
    out = []
    images = split["image"]
    for i in range(0, len(images), batch_size):
        out.append(encoder(images[i : i + batch_size]).cpu())
    return torch.cat(out, dim=0)


def build_or_load_cache(encoder, dataset, cache_dir: str | Path, splits=("train", "validation", "test")):
    """Compute embeddings once per partition and enforce the alignment invariant.

    A cache generated for one partition and indexed against another silently
    evaluates the model on the wrong images (the third defect of the
    preliminary pipeline). Execution halts if counts do not match.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for split in splits:
        path = cache_dir / f"clip_vitb32_{split}.pt"
        if path.exists():
            emb = torch.load(path)
        elif encoder is None:
            raise FileNotFoundError(f"{path} missing - run scripts/cache_embeddings.py first")
        else:
            emb = embed_split(encoder, dataset[split])
            torch.save(emb, path)
        assert emb.shape == (len(dataset[split]), EMBED_DIM), (
            f"embedding cache for '{split}' has shape {tuple(emb.shape)}, "
            f"partition has {len(dataset[split])} items"
        )
        cache[split] = emb
    return cache
