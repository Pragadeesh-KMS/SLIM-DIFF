
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys


if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch

from config import CFG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("slim_did.cli")


def cmd_dataset(args):
    from dataset import load_json, split_records

    json_path = args.json or CFG.data.json_path
    print(f"Loading dataset: {json_path}")
    recs = load_json(json_path)
    splits = split_records(recs)

    print("\n=== Dataset Statistics ===")
    print(f"  Total records  : {len(recs)}")
    for name, rs in splits.items():
        print(f"  {name:<14}: {len(rs)}")

    if recs:
        avg_orig_lines = sum(r.original_code.count("\n") + 1 for r in recs) / len(recs)
        avg_buggy_lines = sum(r.buggy_code.count("\n") + 1 for r in recs) / len(recs)
        print(f"\n  avg original_code lines : {avg_orig_lines:.1f}")
        print(f"  avg buggy_code lines    : {avg_buggy_lines:.1f}")

    print("\n=== Sample Records ===")
    for i, r in enumerate(recs[:3]):
        print(f"\n  -- Record {i+1}  (code_num={r.code_num}) --")
        print(f"  original_line : {r.original_line!r}")
        print(f"  buggy_line    : {r.buggy_line!r}")
        print(f"  buggy_error[-160:]: {r.buggy_error[-160:]!r}")


def cmd_baseline(args):
    from dataset import load_json, split_records
    from inference import batch_evaluate
    from model import load_model_for_inference

    json_path = args.json or CFG.data.json_path
    print(f"Loading dataset: {json_path}")
    recs = load_json(json_path)
    splits = split_records(recs)
    test = splits["test"]
    n = min(args.n if args.n else 60, len(test))
    test = test[:n]

    print("Loading BASE model (no LoRA, zero-shot)...")
    model, tokenizer = load_model_for_inference(adapter_path=None)

    print(f"\nRunning zero-shot infill on {n} test records (steps={CFG.training.infer_steps})...")
    metrics, _, skipped = batch_evaluate(
        model, tokenizer, test, desc="Baseline",
    )
    if skipped:
        metrics["skipped"] = len(skipped)

    print("\n=== Zero-Shot Baseline ===")
    for k, v in metrics.items():
        print(f"  {k:<28} {v}")
    with open("baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved → baseline_results.json")


def cmd_train(args):
    if args.json:
        CFG.data.json_path = args.json
    if args.output:
        CFG.training.output_dir = args.output
    from train import train
    train(json_path=CFG.data.json_path, output_dir=CFG.training.output_dir)


def cmd_eval(args):
    assert args.checkpoint, "Provide --checkpoint path (e.g. slim_did_checkpoints/best)"
    from dataclasses import asdict
    from dataset import load_json, split_records
    from inference import batch_evaluate
    from model import load_model_for_inference

    json_path = args.json or CFG.data.json_path
    recs = load_json(json_path)
    splits = split_records(recs)

    print(f"Loading model + adapter: {args.checkpoint}")
    model, tokenizer = load_model_for_inference(adapter_path=args.checkpoint)

    test = splits["test"]
    if args.n:
        test = test[: args.n]
    print(f"\nEvaluating on {len(test)} test records (steps={CFG.training.infer_steps})...")
    metrics, results, skipped = batch_evaluate(
        model, tokenizer, test, desc="TestEval",
    )
    print("\n=== Test Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k:<28} {v}")


    failures  = [r for r in results if not r.execution_pass]
    successes = [r for r in results if     r.execution_pass]


    failures.sort(key=lambda r: (r.char_similarity, r.code_num))

    different_fixes = [r for r in successes if not r.exact_match]
    same_fixes      = [r for r in successes if     r.exact_match]

    def _rec_to_dict(r, *, full: bool):
        d = asdict(r)
        if not full:

            d.pop("execution_error", None)

        for k in ("char_similarity", "token_overlap", "reward"):
            if k in d and isinstance(d[k], float):
                d[k] = round(d[k], 4)
        return d

    out = {
        "metrics": metrics,
        "summary": {
            "attempted":             len(test),
            "included_in_metrics":   len(results),
            "execution_pass":        len(successes),
            "execution_fail":        len(failures),
            "exact_match":           sum(1 for r in results if r.exact_match),
            "different_valid_fixes": len(different_fixes),
            "exact_and_runs":        len(same_fixes),
            "skipped":               len(skipped),
        },

        "failures": [_rec_to_dict(r, full=True) for r in failures],


        "different_valid_fixes_sample": [
            _rec_to_dict(r, full=True) for r in different_fixes[:8]
        ],

        "exact_match_sample": [
            _rec_to_dict(r, full=False) for r in same_fixes[:5]
        ],
        "skipped": skipped,
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → eval_results.json")
    print(f"  failures: {len(failures)} (sorted worst-first by char_similarity)")
    print(f"  different valid fixes shown: {min(8, len(different_fixes))}")
    print(f"  exact-match samples shown: {min(5, len(same_fixes))}")


def cmd_repair(args):
    assert args.checkpoint, "Provide --checkpoint path"
    assert args.buggy_code,  "Provide --buggy-code"
    assert args.buggy_line,  "Provide --buggy-line"

    from inference import repair_single
    from model import load_model_for_inference

    model, tokenizer = load_model_for_inference(adapter_path=args.checkpoint)

    out = repair_single(
        model, tokenizer,
        buggy_code    = args.buggy_code,
        buggy_line    = args.buggy_line,
        content       = args.content    or "",
        buggy_error   = args.buggy_error or "",
        original_line = args.original_line or "",
    )

    print("\n=== Repair Result ===")
    print(f"  Buggy line       : {out['buggy_line']!r}")
    print(f"  Generated line   : {out['generated_line']!r}")
    print(f"  Input  tokens    : {out['input_tokens']}")
    print(f"  Output tokens    : {out['output_tokens']}   (= mask region size)")
    if out["metrics"] is not None:
        m = out["metrics"]
        print(f"  Exact match      : {m.exact_match}")
        print(f"  Execution pass   : {m.execution_pass}")
        print(f"  Char similarity  : {m.char_similarity:.3f}")

    print("\n--- Reconstructed code ---")
    print(out["reconstructed_code"])


def main():
    p = argparse.ArgumentParser(description="SLIM-DID")
    p.add_argument("--mode", required=True,
                   choices=["dataset", "baseline", "train", "eval", "repair"])
    p.add_argument("--json",        default=None, help="path to leetcode_with_errors.json")
    p.add_argument("--checkpoint",  default=None)
    p.add_argument("--output",      default=None, help="override training output_dir")
    p.add_argument("--n",           type=int, default=None,
                   help="cap records (baseline/eval)")


    p.add_argument("--buggy-code",     dest="buggy_code",     default=None)
    p.add_argument("--buggy-line",     dest="buggy_line",     default=None)
    p.add_argument("--content",        default=None)
    p.add_argument("--buggy-error",    dest="buggy_error",    default=None)
    p.add_argument("--original-line",  dest="original_line",  default=None)

    args = p.parse_args()
    {
        "dataset":  cmd_dataset,
        "baseline": cmd_baseline,
        "train":    cmd_train,
        "eval":     cmd_eval,
        "repair":   cmd_repair,
    }[args.mode](args)


if __name__ == "__main__":
    main()
