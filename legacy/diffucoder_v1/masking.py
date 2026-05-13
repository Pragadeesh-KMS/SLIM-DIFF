
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from config import CFG

log = logging.getLogger("slim_did.mask")


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    keep = cumprobs - F.softmax(sorted_logits, dim=-1) <= top_p
    sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
    return torch.scatter(logits, -1, sorted_idx, sorted_logits)


@torch.no_grad()
def diffusion_infill(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    mask_start: int,
    mask_end: int,
    mask_token_id: int,
    steps: int = 64,
    temperature: float = 0.2,
    top_p: float = 0.95,
    alg_temp: float = 0.0,
    device: str = "cuda",
) -> torch.Tensor:
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "infill expects batch=1"
    x = input_ids.to(device).clone()


    am = attention_mask.to(device).to(torch.bool)


    region = torch.arange(mask_start, mask_end, device=device)
    is_masked = (x[0, region] == mask_token_id)
    if not is_masked.any():
        return x

    for step in range(steps):
        n_remaining = int(is_masked.sum().item())
        if n_remaining == 0:
            break
        steps_left = max(steps - step, 1)
        k = max(1, -(-n_remaining // steps_left))


        out = model(input_ids=x, attention_mask=am)
        logits = out.logits if hasattr(out, "logits") else out[0]

        sub_logits = logits[0, mask_start:mask_end, :]


        scaled = sub_logits / max(temperature, 1e-6)
        scaled = _top_p_filter(scaled, top_p)
        probs  = F.softmax(scaled, dim=-1)


        if temperature > 0.0:
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            sampled = probs.argmax(-1)


        log_probs = torch.log(probs + 1e-12)
        conf = log_probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)


        conf_eff = conf.clone()
        conf_eff[~is_masked] = float("-inf")


        if alg_temp > 0.0:
            g = -torch.log(-torch.log(torch.rand_like(conf_eff) + 1e-12) + 1e-12)
            conf_eff = conf_eff + alg_temp * g


        topk = torch.topk(conf_eff, k=min(k, int(is_masked.sum().item())), largest=True).indices


        for idx in topk.tolist():
            x[0, mask_start + idx] = sampled[idx]
            is_masked[idx] = False


    if is_masked.any():
        out = model(input_ids=x, attention_mask=am)
        logits = out.logits if hasattr(out, "logits") else out[0]
        sub_logits = logits[0, mask_start:mask_end, :]
        argmax_tok = sub_logits.argmax(-1)
        for i in is_masked.nonzero(as_tuple=False).flatten().tolist():
            x[0, mask_start + i] = argmax_tok[i]

    return x


_PAD_TAGS = ("<|dlm_pad|>", "<|im_end|>", "<|endoftext|>")


def decode_filled_line(
    tokenizer,
    filled_ids: torch.Tensor,
    *,
    mask_start: int,
    mask_end: int,
) -> str:
    span_ids = filled_ids[0, mask_start:mask_end].tolist()
    raw = tokenizer.decode(span_ids, skip_special_tokens=False)

    for tag in _PAD_TAGS:
        raw = raw.replace(tag, "")


    for ln in raw.split("\n"):
        if ln.strip():
            return ln.rstrip()
    return raw.rstrip()


def reconstruct_code(buggy_code: str, buggy_line: str, generated_line: str) -> str:
    matched_line: str | None = None
    if buggy_line in buggy_code:


        matched_line = buggy_line
    else:
        for raw_line in buggy_code.split("\n"):
            if raw_line.strip() == buggy_line.strip():
                matched_line = raw_line
                break

    if matched_line is None:
        log.warning("reconstruct_code: buggy_line not located — returning unchanged")
        return buggy_code

    indent = matched_line[: len(matched_line) - len(matched_line.lstrip())]
    fixed_line = indent + generated_line.lstrip()
    return buggy_code.replace(matched_line, fixed_line, 1)
