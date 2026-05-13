
from __future__ import annotations

import argparse
import gc
import importlib
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
)

if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from .config import CFG
from .dataset import load_json, split_records
from .inference import batch_evaluate as v2_batch_evaluate
from .metrics import aggregate, compute_all_metrics


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("slim_did_v2.compare")


def _qwen_messages(rec):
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
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user",   "content": user_msg},
    ]


def _strip_markdown(s: str) -> str:
    s = s.strip()
    if s.startswith("```") and s.endswith("```") and len(s) >= 6:
        inner = s[3:-3]
        if "\n" in inner:
            head, _, rest = inner.partition("\n")
            if head.strip().isalpha():
                inner = rest
        s = inner.strip()
    if s.startswith("`") and s.endswith("`") and not s.startswith("``"):
        s = s[1:-1]
    return s


def _reconstruct_with_indent(buggy_code: str, buggy_line: str, gen_line: str) -> str:
    matched = None
    if buggy_line in buggy_code:
        matched = buggy_line
    else:
        for raw in buggy_code.split("\n"):
            if raw.strip() == buggy_line.strip():
                matched = raw
                break
    if matched is None:
        return buggy_code
    indent = matched[: len(matched) - len(matched.lstrip())]
    return buggy_code.replace(matched, indent + gen_line.lstrip(), 1)


@torch.no_grad()
def qwen_eval(
    records, *, model_name: str, use_4bit: bool,
    temperature: float, top_p: float, max_new_tokens: int,
):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(torch_dtype="auto", device_map="auto")
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()

    results = []
    for rec in tqdm(records, desc="Qwen", unit="rec", dynamic_ncols=True):
        msgs = _qwen_messages(rec)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        n_in = int(inputs["input_ids"].shape[1])

        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=(temperature if temperature > 0 else None),
            top_p=top_p,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        new_ids = out[0, n_in:]
        n_out = int(new_ids.shape[0])
        raw = tok.decode(new_ids.tolist(), skip_special_tokens=True)
        gen_line = _strip_markdown(raw).splitlines()[0].rstrip() if raw.strip() else ""
        if not gen_line:
            gen_line = raw.strip()

        full = _reconstruct_with_indent(rec.buggy_code, rec.buggy_line, gen_line)
        results.append(compute_all_metrics(
            generated_line   = gen_line,
            target_line      = rec.original_line,
            buggy_line       = rec.buggy_line,
            code_num         = rec.code_num,
            full_code        = full,
            target_full_code = rec.original_code,
            input_tokens     = n_in,
            output_tokens    = n_out,
        ))

    metrics = aggregate(results)
    metrics["attempted"] = len(records)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics, results


def _v1_eval(records, *, checkpoint: str | None):
    leg = Path(__file__).resolve().parent.parent / "legacy" / "diffucoder_v1"
    sleg = str(leg)
    if sleg not in sys.path:
        sys.path.insert(0, sleg)
    try:
        v1_model_mod   = importlib.import_module("model")
        v1_inference   = importlib.import_module("inference")
    except Exception as e:
        log.warning("v1 modules not importable (%s) — skipping", e)
        return None, None

    load_for_inference = getattr(v1_model_mod, "load_model_for_inference")
    batch_evaluate     = getattr(v1_inference, "batch_evaluate")

    log.info("Loading v1 model%s ...", f" + adapter {checkpoint}" if checkpoint else " (base)")
    model, tokenizer = load_for_inference(adapter_path=checkpoint)
    metrics, results, skipped = batch_evaluate(model, tokenizer, records, desc="v1")
    metrics["attempted"] = len(records)
    metrics["skipped"]   = len(skipped)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics, results


def _v2_eval(records, *, checkpoint: str | None, label: str):
    from .model import load_model_for_inference

    log.info("Loading v2 model%s ...", f" + adapter {checkpoint}" if checkpoint else " (base)")
    model, tokenizer = load_model_for_inference(adapter_path=checkpoint)
    metrics, results, skipped = v2_batch_evaluate(model, tokenizer, records, desc=label)
    metrics["attempted"] = len(records)
    metrics["skipped"]   = len(skipped)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics, results


_KEYS = [
    "execution_pass_rate", "exact_match_rate", "strict_exact_match_rate",
    "syntax_valid_rate", "mean_char_similarity", "mean_token_overlap",
    "mean_reward", "mean_input_tokens", "mean_output_tokens",
    "n", "skipped", "attempted",
]


def _print_summary(label_to_metrics: dict[str, dict]):
    print("\n=== Comparison Summary ===")
    width = 30
    print(f"{'metric':<{width}}" + "".join(f"{lbl[:18]:>20}" for lbl in label_to_metrics))
    for k in _KEYS:
        row = f"{k:<{width}}"
        for lbl, m in label_to_metrics.items():
            v = m.get(k, "—")
            row += f"{str(v):>20}"
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=CFG.data.json_path)
    ap.add_argument("--n", type=int, default=None, help="cap test records")

    ap.add_argument("--v2-checkpoint", default="slim_did_v2_ckpts/best",
                    help="LoRA checkpoint for v2 (Stable-DiffCoder)")
    ap.add_argument("--no-v2-base",   action="store_true",
                    help="skip Stable-DiffCoder zero-shot baseline")
    ap.add_argument("--no-v2-tuned", action="store_true",
                    help="skip Stable-DiffCoder fine-tuned eval")

    ap.add_argument("--include-v1",   action="store_true",
                    help="also evaluate the v1 DiffuCoder pipeline")
    ap.add_argument("--v1-checkpoint", default="slim_did_checkpoints/best")
    ap.add_argument("--no-v1-base", action="store_true")
    ap.add_argument("--no-v1-tuned", action="store_true")

    ap.add_argument("--include-qwen", action="store_true",
                    help="also evaluate Qwen2.5-Coder-7B-Instruct")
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

    res_dir = Path(CFG.training.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    label_to_metrics: dict[str, dict] = {}
    label_to_failures: dict[str, list] = {}


    if not args.no_v2_base:
        m, r = _v2_eval(test, checkpoint=None, label="V2-base")
        label_to_metrics["StableDC-base"] = m
        label_to_failures["StableDC-base"] = [asdict(x) for x in r if not x.execution_pass][:30]


    if not args.no_v2_tuned and Path(args.v2_checkpoint).exists():
        m, r = _v2_eval(test, checkpoint=args.v2_checkpoint, label="V2-tuned")
        label_to_metrics["StableDC-LoRA"] = m
        label_to_failures["StableDC-LoRA"] = [asdict(x) for x in r if not x.execution_pass][:30]
    elif not args.no_v2_tuned:
        log.warning("v2 checkpoint %s not found — skipping", args.v2_checkpoint)


    if args.include_v1:
        if not args.no_v1_base:
            m, r = _v1_eval(test, checkpoint=None)
            if m is not None:
                label_to_metrics["DiffuCoder-base"] = m
                label_to_failures["DiffuCoder-base"] = [asdict(x) for x in r if not x.execution_pass][:30]
        if not args.no_v1_tuned and Path(args.v1_checkpoint).exists():
            m, r = _v1_eval(test, checkpoint=args.v1_checkpoint)
            if m is not None:
                label_to_metrics["DiffuCoder-LoRA"] = m
                label_to_failures["DiffuCoder-LoRA"] = [asdict(x) for x in r if not x.execution_pass][:30]
        elif not args.no_v1_tuned:
            log.warning("v1 checkpoint %s not found — skipping", args.v1_checkpoint)


    if args.include_qwen:
        m, r = qwen_eval(
            test, model_name=args.qwen, use_4bit=bool(args.qwen_4bit),
            temperature=args.qwen_temp, top_p=args.qwen_top_p,
            max_new_tokens=args.qwen_max_new,
        )
        label_to_metrics["Qwen2.5-Coder"] = m
        label_to_failures["Qwen2.5-Coder"] = [asdict(x) for x in r if not x.execution_pass][:30]

    _print_summary(label_to_metrics)

    out_path = res_dir / "compare.json"
    out_path.write_text(json.dumps({
        "n_test":          len(test),
        "metrics":         label_to_metrics,
        "failures_top30":  label_to_failures,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
