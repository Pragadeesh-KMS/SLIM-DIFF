
from __future__ import annotations

import torch
import torch.nn.functional as F

from config import CFG


def sample_noise_level(B: int, device: torch.device) -> torch.Tensor:
    return torch.empty(B, device=device).uniform_(
        CFG.training.t_min, CFG.training.t_max
    )


def apply_infill_masking(
    input_ids: torch.Tensor,
    mask_start: torch.Tensor,
    mask_end: torch.Tensor,
    target_mask: torch.Tensor,
    t: torch.Tensor,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L_total = input_ids.shape
    _, L_mask_max = target_mask.shape
    device = input_ids.device

    noisy = input_ids.clone()
    is_masked_full = torch.zeros(B, L_total, dtype=torch.bool, device=device)

    for b in range(B):
        ms, me = int(mask_start[b].item()), int(mask_end[b].item())
        L_mask = me - ms
        if L_mask <= 0:
            continue


        real = target_mask[b, :L_mask].bool()
        p_b = float(t[b].item())
        p_mask = torch.where(
            real,
            torch.full((L_mask,), p_b, device=device, dtype=torch.float),
            torch.zeros(L_mask, device=device, dtype=torch.float),
        )
        masked_here = torch.bernoulli(p_mask).bool()


        if real.any() and not masked_here.any():
            first = real.nonzero(as_tuple=False)[0, 0].item()
            masked_here[first] = True

        idxs = masked_here.nonzero(as_tuple=False).flatten() + ms
        noisy[b, idxs] = mask_token_id
        is_masked_full[b, idxs] = True

    return noisy, is_masked_full


def diffusion_infill_loss(
    logits: torch.Tensor,
    target_input_ids: torch.Tensor,
    is_masked_full: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    B, L_total, V = logits.shape

    if not is_masked_full.any():
        zero = logits.sum() * 0.0
        return zero, {"loss": 0.0, "token_accuracy": 0.0,
                      "n_masked": 0, "mean_t": float(t.mean().item())}

    flat_logits  = logits.reshape(-1, V)
    flat_targets = target_input_ids.reshape(-1)
    flat_masked  = is_masked_full.reshape(-1)

    sel_logits  = flat_logits[flat_masked]
    sel_targets = flat_targets[flat_masked]

    loss = F.cross_entropy(sel_logits, sel_targets, reduction="mean")

    with torch.no_grad():
        pred  = sel_logits.argmax(-1)
        n_mask = int(sel_targets.numel())
        acc = (pred == sel_targets).float().mean().item() if n_mask > 0 else 0.0

    return loss, {
        "loss":           float(loss.item()),
        "token_accuracy": float(acc),
        "n_masked":       int(n_mask),
        "mean_t":         float(t.mean().item()),
    }
