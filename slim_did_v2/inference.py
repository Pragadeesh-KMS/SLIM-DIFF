
from __future__ import annotations

import logging
from typing import Optional

import torch
from tqdm import tqdm

from .config import CFG
from .dataset import (
    Record, build_infill_item,
    get_mask_token_id, get_space_token_id,
)
from .masking import diffusion_infill, decode_full_code, decode_filled_line
from .metrics import (
    aggregate, compute_all_metrics, RepairResult, extract_filled_line,
)

log = logging.getLogger("slim_did_v2.infer")


def infill_repair(
    model,
    tokenizer,
    rec: Record,
    *,
    steps: Optional[int] = None,
    block_length: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> tuple[str, str, int, int]:
    steps        = steps        if steps        is not None else CFG.training.infer_steps
    block_length = block_length if block_length is not None else CFG.training.infer_block_length
    temperature  = temperature  if temperature  is not None else CFG.training.infer_temperature
    top_p        = top_p        if top_p        is not None else CFG.training.infer_top_p

    mask_id  = get_mask_token_id(tokenizer)
    space_id = get_space_token_id(tokenizer)

    item = build_infill_item(
        rec, tokenizer, mask_id, space_id, for_training=False,
    )
    if item is None:
        return "", rec.buggy_code, 0, 0

    input_ids = torch.tensor([item["input_ids"]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)

    n_in_toks  = input_ids.shape[1]
    n_out_toks = item["mask_end"] - item["mask_start"]

    filled = diffusion_infill(
        model, input_ids, attn_mask,
        mask_start    = item["mask_start"],
        mask_end      = item["mask_end"],
        mask_token_id = mask_id,
        steps         = steps,
        block_length  = block_length,
        temperature   = temperature,
        top_p         = top_p,
        alg_temp      = CFG.training.infer_alg_temp,
        device        = CFG.device,
    )


    full_code = decode_full_code(
        tokenizer, filled,
        code_section_start=item["code_section_start"],
    )


    gen_line = extract_filled_line(full_code, rec.buggy_code, rec.buggy_line)


    if not gen_line.strip():
        gen_line = decode_filled_line(
            tokenizer, filled,
            mask_start=item["mask_start"],
            mask_end=item["mask_end"],
        )

    return gen_line, full_code, int(n_in_toks), int(n_out_toks)


@torch.no_grad()
def batch_evaluate(
    model,
    tokenizer,
    records: list[Record],
    *,
    desc: str = "Eval",
    steps: Optional[int] = None,
    block_length: Optional[int] = None,
    temperature: Optional[float] = None,
) -> tuple[dict, list[RepairResult], list[dict]]:
    model.eval()
    out: list[RepairResult] = []
    skipped: list[dict] = []

    pbar = tqdm(records, desc=desc, unit="rec", dynamic_ncols=True)
    for rec in pbar:
        gen_line, full_code, n_in, n_out = infill_repair(
            model, tokenizer, rec,
            steps=steps, block_length=block_length, temperature=temperature,
        )
        if n_in == 0 or not (gen_line and gen_line.strip()):
            skipped.append({
                "code_num":    rec.code_num,
                "buggy_line":  rec.buggy_line,
                "target_line": rec.original_line,
                "reason":      "empty_generation" if n_in else "no_item_built",
            })
            continue
        result = compute_all_metrics(
            generated_line   = gen_line,
            target_line      = rec.original_line,
            buggy_line       = rec.buggy_line,
            code_num         = rec.code_num,
            full_code        = full_code,
            target_full_code = rec.original_code,
            input_tokens     = n_in,
            output_tokens    = n_out,
        )
        out.append(result)

        if len(out) % 5 == 0 and len(out) > 0:
            pbar.set_postfix(
                exec=f"{sum(r.execution_pass for r in out)/len(out):.3f}",
                em  =f"{sum(r.exact_match    for r in out)/len(out):.3f}",
                tok =f"{sum(r.output_tokens  for r in out)/len(out):.1f}",
            )

    agg = aggregate(out)
    if agg:
        agg["skipped"]   = len(skipped)
        agg["attempted"] = len(records)
    return agg, out, skipped


@torch.no_grad()
def quick_eval(
    model, tokenizer, records: list[Record], *, n: int = 64,
) -> dict:
    subset = records[:n]
    if not subset:
        return {"execution_pass_rate": 0.0, "exact_match_rate": 0.0, "n": 0}
    agg, _, skipped = batch_evaluate(
        model, tokenizer, subset,
        desc="QuickEval",
        steps=CFG.training.train_eval_steps,
        block_length=CFG.training.infer_block_length,
        temperature=CFG.training.infer_temperature,
    )
    if agg:
        agg["skipped"] = len(skipped)
    return agg


def repair_single(
    model,
    tokenizer,
    *,
    buggy_code: str,
    buggy_line: str,
    content: str = "",
    buggy_error: str = "",
    original_line: str = "",
) -> dict:
    rec = Record(
        code_num      = 0,
        content       = content,
        original_code = "",
        original_line = original_line,
        buggy_line    = buggy_line,
        buggy_code    = buggy_code,
        buggy_error   = buggy_error,
    )
    gen_line, full_code, n_in, n_out = infill_repair(model, tokenizer, rec)

    metrics = None
    if original_line:
        metrics = compute_all_metrics(
            generated_line   = gen_line,
            target_line      = original_line,
            buggy_line       = buggy_line,
            code_num         = 0,
            full_code        = full_code,
            target_full_code = buggy_code,
            input_tokens     = n_in,
            output_tokens    = n_out,
        )

    return {
        "buggy_line":     buggy_line,
        "generated_line": gen_line,
        "full_code":      full_code,
        "input_tokens":   n_in,
        "output_tokens":  n_out,
        "metrics":        metrics,
    }
