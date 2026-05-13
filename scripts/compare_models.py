
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_V1 = _REPO / "legacy" / "diffucoder_v1"
if str(_V1) not in sys.path:
    sys.path.insert(0, str(_V1))

import argparse
import json
import logging
from dataclasses import asdict
from typing import Optional

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from config import CFG
from dataset import load_json, split_records
from masking import reconstruct_code
from metrics import aggregate, clean_generated_line, compute_all_metrics


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("slim_did.compare")


def _load_qwen(
    model_name: str,
    *,
    use_4bit: bool,
):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(
        torch_dtype="auto",
        device_map="auto",
    )
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tok


def _qwen_prompt(rec) -> str:


    sys_msg = (
        "You are an expert Python code repair assistant. "
        "You will be shown a buggy LeetCode solution and its error. "
        "Output ONLY the single corrected replacement line that fixes the bug. "
        "Preserve the exact indentation. No explanation. No markdown."
    )
    user_msg = (
        f"PROBLEM:\n{rec.content.strip()}\n\n"
        f"ERROR MESSAGE:\n{rec.buggy_error.strip()}\n\n"
        f"FULL BUGGY CODE:\n{rec.buggy_code.strip()}\n\n"
        f"BUGGY LINE TO FIX:\n{rec.buggy_line}\n\n"
        f"Write the corrected replacement line only."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    return messages


@torch.no_grad()
def qwen_eval(
    records,
    *,
    model_name: str,
    use_4bit: bool,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
):
    model, tok = _load_qwen(model_name, use_4bit=use_4bit)

    results = []
    for rec in tqdm(records, desc="Qwen Eval", unit="rec", dynamic_ncols=True):
        msgs = _qwen_prompt(rec)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        n_in = int(inputs["input_ids"].shape[1])

        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=top_p,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        new_ids = out[0, n_in:]
        n_out = int(new_ids.shape[0])

        raw = tok.decode(new_ids.tolist(), skip_special_tokens=True)
        gen_line = clean_generated_line(raw)
        if not gen_line.strip():


            gen_line = raw.strip()

        fixed_code = reconstruct_code(rec.buggy_code, rec.buggy_line, gen_line)
        results.append(
            compute_all_metrics(
                generated_line=gen_line,
                target_line=rec.original_line,
                buggy_line=rec.buggy_line,
                code_num=rec.code_num,
                reconstructed_code=fixed_code,
                input_tokens=n_in,
                output_tokens=n_out,
            )
        )

    return aggregate(results), results


def _print_metrics(title: str, m: dict):
    keys = [
        "execution_pass_rate",
        "exact_match_rate",
        "strict_exact_match_rate",
        "mean_input_tokens",
        "mean_output_tokens",
        "n",
    ]
    print("\n===", title, "===")
    for k in keys:
        if k in m:
            print(f"{k:<24} {m[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=CFG.data.json_path)
    ap.add_argument("--n", type=int, default=None, help="cap test records")
    ap.add_argument("--checkpoint", default="slim_did_checkpoints/best")

    ap.add_argument("--qwen", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--qwen-4bit", action="store_true", default=True)
    ap.add_argument("--qwen-temp", type=float, default=0.2)
    ap.add_argument("--qwen-top-p", type=float, default=0.95)
    ap.add_argument("--qwen-max-new", type=int, default=64)

    args = ap.parse_args()

    recs = load_json(args.json)
    splits = split_records(recs)
    test = splits["test"]
    if args.n:
        test = test[: args.n]
    print(f"Test records: {len(test)}")


    qwen_metrics, qwen_results = qwen_eval(
        test,
        model_name=args.qwen,
        use_4bit=bool(args.qwen_4bit),
        temperature=args.qwen_temp,
        top_p=args.qwen_top_p,
        max_new_tokens=args.qwen_max_new,
    )

    _print_metrics("Qwen2.5-Coder", qwen_metrics)


    failures = [r for r in qwen_results if not r.execution_pass]
    failures.sort(key=lambda r: (r.char_similarity, r.code_num))
    out = {
        "metrics": qwen_metrics,
        "failures": [asdict(r) for r in failures[:30]],
    }
    with open("qwen_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved Qwen details -> qwen_eval_results.json")


if __name__ == "__main__":
    main()

