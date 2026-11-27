"""Inference protocols (Section 4.7).

* Free-form greedy generation (primary): arg-max each step, stop at EOS, a
  newline, or 12 new tokens; the answer space is unconstrained.
* Closed-vocabulary answer ranking (ablation): every distinct training answer
  is scored by its length-normalised conditional log-likelihood, Eq. (9).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import build_prompt


@torch.no_grad()
def greedy_generate(model, tokenizer, question: str, z: torch.Tensor, max_new_tokens: int = 12) -> str:
    device = next(model.parameters()).device
    ids = tokenizer.encode(build_prompt(question))
    max_ctx = model.cfg.sequence_len
    ids = ids[-(max_ctx - 1) :]
    z = z.reshape(1, -1).to(device)
    out: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids + out], device=device)
        logits = model(x, z)[0, -1]
        nxt = int(logits.argmax())
        if nxt == tokenizer.eos_token_id or "\n" in tokenizer.decode([nxt]):
            break
        out.append(nxt)
    return tokenizer.decode(out).strip()


@torch.no_grad()
def rank_answers(model, tokenizer, question: str, z: torch.Tensor, candidates: list[str],
                 candidate_ids: list[list[int]] | None = None) -> str:
    """Return argmax_a  (1/|a|) * sum_i log P(a_i | a_<i, z, p)."""
    device = next(model.parameters()).device
    prompt = tokenizer.encode(build_prompt(question))
    if candidate_ids is None:
        candidate_ids = [tokenizer.encode(" " + c) for c in candidates]
    max_ctx = model.cfg.sequence_len
    seqs, spans = [], []
    for a in candidate_ids:
        p = prompt[-(max_ctx - len(a)) :]
        seqs.append(p + a)
        spans.append((len(p), len(p) + len(a)))
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), tokenizer.eos_token_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    x = x.to(device)
    zz = z.reshape(1, -1).expand(len(seqs), -1).to(device)
    logp = F.log_softmax(model(x, zz), dim=-1)  # logits[t] predicts token t+1
    scores = []
    for i, (s, e) in enumerate(spans):
        tgt = x[i, s:e]
        lp = logp[i, s - 1 : e - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores.append(lp.mean().item())
    return candidates[int(torch.tensor(scores).argmax())]
