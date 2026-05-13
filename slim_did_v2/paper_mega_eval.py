
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from slim_did_v2 import paper_metrics as pm

log = logging.getLogger("slim_did_v2.paper")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_v1_importable() -> None:
    r = _repo_root()
    for p in (str(r / "legacy" / "diffucoder_v1"), str(r)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _causal_messages(rec, *, style: str) -> list[dict]:
    sys_common = (
        "You fix a single broken line in a Python LeetCode solution. "
        "Output ONLY that corrected line — same indentation as the buggy line, "
        "no markdown, no explanation, no code fences."
    )
    user = (
        f"PROBLEM:\n{rec.content.strip()}\n\n"
        f"SYNTAX ERROR / TRACEBACK:\n{rec.buggy_error.strip()}\n\n"
        f"FULL BUGGY PROGRAM:\n{rec.buggy_code.strip()}\n\n"
        f"BUGGY LINE (replace this exact line):\n{rec.buggy_line}\n\n"
        f"Write ONLY the corrected replacement line."
    )
    if style == "seed":
        sys_msg = sys_common + " Use standard Python 3 syntax."
    else:
        sys_msg = sys_common
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def _strip_markdown(s: str) -> str:
    s = s.strip()
    if s.startswith("```") and s.endswith("```") and len(s) >= 6:
        inner = s[3:-3]
        if "\n" in inner:
            head, _, rest = inner.partition("\n")
            if head.strip().replace("_", "").isalnum():
                inner = rest
        s = inner.strip()
    if s.startswith("`") and s.endswith("`") and not s.startswith("``"):
        s = s[1:-1]
    return s


def _repaired_program_from_row(row: dict, rec: Any) -> str:
    if row.get("skipped"):
        return ""
    rp = row.get("repaired_program")
    if isinstance(rp, str) and rp.strip():
        return rp
    gl = (row.get("generated_line") or "").strip()
    if not gl:
        return ""
    return _reconstruct_with_indent(rec.buggy_code, rec.buggy_line, gl)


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


def _paper_row_from_v2_result(r) -> dict:
    return {
        "execution_pass":     bool(r.execution_pass),
        "exact_match":        bool(r.exact_match),
        "syntax_valid":       bool(r.syntax_valid),
        "strict_full_match":  bool(r.strict_exact_match),
        "input_tokens":       int(r.input_tokens),
        "output_tokens":      int(r.output_tokens),
        "char_similarity":    round(float(r.char_similarity), 4),
        "token_overlap":      round(float(r.token_overlap), 4),
    }


def _paper_row_from_v1_result(r) -> dict:
    return {
        "execution_pass":     bool(r.execution_pass),
        "exact_match":        bool(r.exact_match),
        "syntax_valid":       bool(r.syntax_valid),
        "strict_full_match":  bool(r.strict_exact_match),
        "input_tokens":       int(r.input_tokens),
        "output_tokens":      int(r.output_tokens),
        "char_similarity":    round(float(r.char_similarity), 4),
        "token_overlap":      round(float(r.token_overlap), 4),
    }


def _jsonl_done_code_nums(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done: set[int] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["code_num"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return done


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_rows_by_codenum(path: Path) -> dict[int, dict]:
    mp: dict[int, dict] = {}
    if not path.exists():
        return mp
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            mp[int(o["code_num"])] = o
    return mp


def _paired_strict_canonical(
    by_a: dict[int, dict],
    by_b: dict[int, dict],
    code_nums: list[int],
    rec_by_cn: dict[int, Any],
) -> tuple[list[int], list[int]]:
    va, vb = [], []
    for cn in code_nums:
        ra, rb = by_a.get(cn), by_b.get(cn)
        if ra is None or rb is None:
            continue
        if ra.get("skipped") or rb.get("skipped"):
            continue
        rec = rec_by_cn.get(cn)
        if rec is None:
            continue
        pa = _repaired_program_from_row(ra, rec)
        pb = _repaired_program_from_row(rb, rec)
        va.append(1 if pm.strict_program_line_canonical(pa, rec.original_code) else 0)
        vb.append(1 if pm.strict_program_line_canonical(pb, rec.original_code) else 0)
    return va, vb


MODEL_ORDER = [
    "stable_diffcoder_base",
    "stable_diffcoder_ft",
    "diffucoder_base",
    "diffucoder_ft",
    "qwen25_coder",
    "seed_coder",
]

DISPLAY_NAMES = {
    "stable_diffcoder_base": "Stable-DiffCoder-8B (base)",
    "stable_diffcoder_ft":   "Stable-DiffCoder-8B + LoRA",
    "diffucoder_base":       "DiffuCoder-7B (base)",
    "diffucoder_ft":         "DiffuCoder-7B + LoRA",
    "qwen25_coder":          "Qwen2.5-Coder-7B-Instruct",
    "seed_coder":            "Seed-Coder-8B-Instruct",
}


@torch.no_grad()
def run_stable_diffcoder(
    records,
    *,
    adapter_path: str | None,
    out_jsonl: Path,
    model_key: str,
    resume: bool,
) -> int:
    from slim_did_v2.inference import infill_repair
    from slim_did_v2.metrics import compute_all_metrics, extract_filled_line
    from slim_did_v2.model import load_model_for_inference

    done = _jsonl_done_code_nums(out_jsonl) if resume else set()
    to_run = [r for r in records if r.code_num not in done]
    if not to_run:
        log.info("%s: nothing to run (resume)", model_key)
        return 0

    log.info("Loading Stable-DiffCoder%s ...", f" + {adapter_path}" if adapter_path else " (base)")
    model, tok = load_model_for_inference(adapter_path=adapter_path)
    n = 0
    for rec in tqdm(to_run, desc=model_key, dynamic_ncols=True):
        gen_line, full_code, n_in, n_out = infill_repair(model, tok, rec)
        if n_in == 0 or not (gen_line and gen_line.strip()):
            row = {
                "code_num": rec.code_num,
                "model": model_key,
                "skipped": True,
                "skip_reason": "no_infill_item" if n_in == 0 else "empty_generation",
                "repaired_program": "",
                "execution_pass": False,
                "exact_match": False,
                "syntax_valid": False,
                "strict_full_match": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "char_similarity": 0.0,
                "token_overlap": 0.0,
                "generated_line": "",
                "exec_error_head": "",
            }
        else:
            m = compute_all_metrics(
                generated_line   = gen_line,
                target_line      = rec.original_line,
                buggy_line       = rec.buggy_line,
                code_num         = rec.code_num,
                full_code        = full_code,
                target_full_code = rec.original_code,
                input_tokens     = n_in,
                output_tokens    = n_out,
            )
            err = (m.execution_error or "").strip()
            row = {
                "code_num": rec.code_num,
                "model": model_key,
                "skipped": False,
                "skip_reason": None,
                "repaired_program": full_code,
                **_paper_row_from_v2_result(m),
                "generated_line": gen_line,
                "exec_error_head": err.split("\n")[-1][:240] if err else "",
            }
        _append_jsonl(out_jsonl, row)
        n += 1

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


@torch.no_grad()
def run_diffucoder(
    records,
    *,
    adapter_path: str | None,
    out_jsonl: Path,
    model_key: str,
    resume: bool,
) -> int:
    _ensure_v1_importable()
    import inference as v1_infer
    import model as v1_model

    done = _jsonl_done_code_nums(out_jsonl) if resume else set()
    to_run = [r for r in records if r.code_num not in done]
    if not to_run:
        log.info("%s: nothing to run (resume)", model_key)
        return 0

    log.info("Loading DiffuCoder%s ...", f" + {adapter_path}" if adapter_path else " (base)")
    mdl, tok = v1_model.load_model_for_inference(adapter_path=adapter_path)
    import metrics as v1_metrics

    n = 0
    for rec in tqdm(to_run, desc=model_key, dynamic_ncols=True):
        gen_line, fixed_code, n_in, n_out = v1_infer.infill_repair(mdl, tok, rec)
        if n_in == 0 or not (gen_line and gen_line.strip()):
            row = {
                "code_num": rec.code_num,
                "model": model_key,
                "skipped": True,
                "skip_reason": "no_infill_item" if n_in == 0 else "empty_generation",
                "repaired_program": "",
                "execution_pass": False,
                "exact_match": False,
                "syntax_valid": False,
                "strict_full_match": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "char_similarity": 0.0,
                "token_overlap": 0.0,
                "generated_line": "",
                "exec_error_head": "",
            }
        else:
            r = v1_metrics.compute_all_metrics(
                generated_line     = gen_line,
                target_line        = rec.original_line,
                buggy_line         = rec.buggy_line,
                code_num           = rec.code_num,
                reconstructed_code = fixed_code,
                input_tokens       = n_in,
                output_tokens      = n_out,
            )
            err = (r.execution_error or "").strip()
            row = {
                "code_num": rec.code_num,
                "model": model_key,
                "skipped": False,
                "skip_reason": None,
                "repaired_program": fixed_code,
                **_paper_row_from_v1_result(r),
                "generated_line": gen_line,
                "exec_error_head": err.split("\n")[-1][:240] if err else "",
            }
        _append_jsonl(out_jsonl, row)
        n += 1

    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


@torch.no_grad()
def run_causal_coder(
    records,
    *,
    model_name: str,
    out_jsonl: Path,
    model_key: str,
    style: str,
    resume: bool,
    use_4bit: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from slim_did_v2.metrics import compute_all_metrics

    done = _jsonl_done_code_nums(out_jsonl) if resume else set()
    to_run = [r for r in records if r.code_num not in done]
    if not to_run:
        log.info("%s: nothing to run (resume)", model_key)
        return 0

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs: dict = dict(torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    log.info("Loading %s ...", model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    mdl.eval()

    n = 0
    for rec in tqdm(to_run, desc=model_key, dynamic_ncols=True):
        msgs = _causal_messages(rec, style=style)


        chat_tok = tok.apply_chat_template(
            msgs,
            tokenize=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        if isinstance(chat_tok, torch.Tensor):
            input_ids = chat_tok.to(mdl.device)
            gen_inputs: dict[str, torch.Tensor] = {"input_ids": input_ids}
        else:

            safe_keys = ("input_ids", "attention_mask")
            gen_inputs = {
                k: chat_tok[k].to(mdl.device)
                for k in safe_keys
                if k in chat_tok
            }
            input_ids = gen_inputs["input_ids"]
        n_in = int(input_ids.shape[1])
        gen_kw: dict = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if temperature > 0:
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = temperature
            gen_kw["top_p"] = top_p
        else:
            gen_kw["do_sample"] = False
        out = mdl.generate(**gen_inputs, **gen_kw)
        new_ids = out[0, n_in:]
        n_out = int(new_ids.shape[0])
        raw = tok.decode(new_ids.tolist(), skip_special_tokens=True)
        gen_line = _strip_markdown(raw)
        if gen_line:
            gen_line = gen_line.splitlines()[0].rstrip()
        if not gen_line:
            gen_line = raw.strip().splitlines()[0] if raw.strip() else ""

        full = _reconstruct_with_indent(rec.buggy_code, rec.buggy_line, gen_line)
        m = compute_all_metrics(
            generated_line   = gen_line,
            target_line      = rec.original_line,
            buggy_line       = rec.buggy_line,
            code_num         = rec.code_num,
            full_code        = full,
            target_full_code = rec.original_code,
            input_tokens     = n_in,
            output_tokens    = n_out,
        )
        err = (m.execution_error or "").strip()
        row = {
            "code_num": rec.code_num,
            "model": model_key,
            "skipped": False,
            "skip_reason": None,
            "repaired_program": full,
            **_paper_row_from_v2_result(m),
            "generated_line": gen_line,
            "exec_error_head": err.split("\n")[-1][:240] if err else "",
        }
        _append_jsonl(out_jsonl, row)
        n += 1

    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def merge_per_entry(out_dir: Path, records: list[Any]) -> None:
    raw_dir = out_dir / "raw"
    ent_dir = out_dir / "entries"
    ent_dir.mkdir(parents=True, exist_ok=True)

    rec_by_cn = {r.code_num: r for r in records}
    code_nums = sorted(rec_by_cn.keys())

    by_model: dict[str, dict[int, dict]] = {k: {} for k in MODEL_ORDER}
    for mk in MODEL_ORDER:
        p = raw_dir / f"{mk}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                by_model[mk][int(o["code_num"])] = o

    for cn in tqdm(code_nums, desc="merge entries", leave=False):
        rec = rec_by_cn[cn]
        blob: dict[str, Any] = {
            "code_num":     cn,
            "buggy_line":   rec.buggy_line,
            "target_line":  rec.original_line,
            "content_head": (rec.content or "")[:400],
            "models":       {},
        }
        for mk in MODEL_ORDER:
            if cn in by_model[mk]:
                o = dict(by_model[mk][cn])
                rp = _repaired_program_from_row(o, rec)
                o["strict_line_canonical_match"] = pm.strict_program_line_canonical(
                    rp, rec.original_code,
                )
                blob["models"][mk] = {k: v for k, v in o.items() if k not in ("code_num", "model")}
        (ent_dir / f"{cn:05d}.json").write_text(
            json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8",
        )


    wide_path = out_dir / "tables" / "per_entry_wide.csv"
    wide_path.parent.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        "execution_pass", "exact_match", "syntax_valid", "strict_full_match",
        "strict_line_canonical_match", "input_tokens", "output_tokens",
        "char_similarity", "skipped",
    ]
    fieldnames = ["code_num", "buggy_line", "target_line"]
    for mk in MODEL_ORDER:
        for mc in metric_cols:
            fieldnames.append(f"{mk}__{mc}")
    with wide_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for cn in code_nums:
            rec = rec_by_cn[cn]
            row: dict[str, Any] = {
                "code_num": cn,
                "buggy_line": rec.buggy_line,
                "target_line": rec.original_line,
            }
            for mk in MODEL_ORDER:
                o = by_model[mk].get(cn)
                if o is None:
                    for mc in metric_cols:
                        row[f"{mk}__{mc}"] = ""
                    continue
                for mc in metric_cols:
                    if mc == "strict_line_canonical_match":
                        rp = _repaired_program_from_row(o, rec)
                        row[f"{mk}__{mc}"] = pm.strict_program_line_canonical(
                            rp, rec.original_code,
                        )
                    else:
                        row[f"{mk}__{mc}"] = o.get(mc, "")
            w.writerow(row)


def aggregate_to_tables(out_dir: Path, records: list[Any]) -> dict[str, dict]:
    rec_by_cn = {r.code_num: r for r in records}
    raw_dir = out_dir / "raw"
    summary: dict[str, dict] = {}

    by_model_rows: dict[str, dict[int, dict]] = {
        mk: _load_rows_by_codenum(raw_dir / f"{mk}.jsonl") for mk in MODEL_ORDER
    }
    code_nums_union = sorted({cn for mp in by_model_rows.values() for cn in mp})

    for mk in MODEL_ORDER:
        rows = list(by_model_rows[mk].values())
        rows.sort(key=lambda r: int(r["code_num"]))
        if not rows:
            continue
        n = len(rows)
        incl = [r for r in rows if not r.get("skipped")]
        incl_pairs: list[tuple[dict, Any]] = []
        for r in incl:
            cn = int(r["code_num"])
            rec = rec_by_cn.get(cn)
            if rec is not None:
                incl_pairs.append((r, rec))
        ni = len(incl_pairs)
        if ni == 0:
            continue

        n_miss_rp = 0
        exec_hits = exact_hits = syn_hits = strict_can_hits = 0
        for r, rec in incl_pairs:
            rp = r.get("repaired_program")
            if not (isinstance(rp, str) and rp.strip()):
                n_miss_rp += 1
            repair = _repaired_program_from_row(r, rec)
            if r.get("execution_pass"):
                exec_hits += 1
            if r.get("exact_match"):
                exact_hits += 1
            if r.get("syntax_valid"):
                syn_hits += 1
            if pm.strict_program_line_canonical(repair, rec.original_code):
                strict_can_hits += 1

        w_exec = pm.wilson_score_interval(exec_hits, ni)
        w_ex = pm.wilson_score_interval(exact_hits, ni)
        w_syn = pm.wilson_score_interval(syn_hits, ni)
        w_st = pm.wilson_score_interval(strict_can_hits, ni)

        summary[mk] = {
            "display_name": DISPLAY_NAMES.get(mk, mk),
            "n_rows": n,
            "n_scored": ni,
            "n_rows_missing_nonempty_repaired_program": n_miss_rp,
            "execution_pass_rate": round(exec_hits / ni, 6),
            "execution_pass_wilson_low": round(w_exec[0], 6),
            "execution_pass_wilson_high": round(w_exec[1], 6),
            "exact_match_rate": round(exact_hits / ni, 6),
            "exact_match_wilson_low": round(w_ex[0], 6),
            "exact_match_wilson_high": round(w_ex[1], 6),
            "syntax_valid_rate": round(syn_hits / ni, 6),
            "syntax_valid_wilson_low": round(w_syn[0], 6),
            "syntax_valid_wilson_high": round(w_syn[1], 6),
            "strict_line_canonical_match_rate": round(strict_can_hits / ni, 6),
            "strict_line_canonical_wilson_low": round(w_st[0], 6),
            "strict_line_canonical_wilson_high": round(w_st[1], 6),
            "mean_input_tokens": round(sum(r["input_tokens"] for r, _ in incl_pairs) / ni, 2),
            "mean_output_tokens": round(sum(r["output_tokens"] for r, _ in incl_pairs) / ni, 2),
            "mean_char_similarity": round(sum(r["char_similarity"] for r, _ in incl_pairs) / ni, 4),
            "mean_token_overlap": round(sum(r["token_overlap"] for r, _ in incl_pairs) / ni, 4),
        }

    tab_dir = out_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    mcnemar_doc: dict[str, Any] = {
        "description": (
            "Paired tests on the same code_num items. McNemar exact two-sided tests "
            "discordant pairs only (appropriate for paired binary outcomes)."
        ),
        "comparisons": [],
    }
    train_pairs = (
        ("stable_diffcoder_base", "stable_diffcoder_ft", "Stable-DiffCoder base vs LoRA"),
        ("diffucoder_base", "diffucoder_ft", "DiffuCoder base vs LoRA"),
    )
    for a, b, label in train_pairs:
        if a not in summary or b not in summary:
            continue
        mp_a, mp_b = by_model_rows[a], by_model_rows[b]
        ve, vf = pm.paired_execution_vectors(mp_a, mp_b, code_nums_union)
        m_exec = pm.mcnemar_exact_two_sided(ve, vf)
        vs_a, vs_b = _paired_strict_canonical(mp_a, mp_b, code_nums_union, rec_by_cn)
        m_st = pm.mcnemar_exact_two_sided(vs_a, vs_b)
        mcnemar_doc["comparisons"].append(
            {
                "label": label,
                "model_a": a,
                "model_b": b,
                "n_paired_execution": len(ve),
                "mcnemar_execution_pass": m_exec,
                "n_paired_strict_canonical": len(vs_a),
                "mcnemar_strict_line_canonical_match": m_st,
            },
        )
    (tab_dir / "mcnemar_tests.json").write_text(
        json.dumps(mcnemar_doc, indent=2), encoding="utf-8",
    )

    ordered = {k: summary[k] for k in MODEL_ORDER if k in summary}
    ordered.update({k: v for k, v in summary.items() if k not in ordered})
    (tab_dir / "summary.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    summary = ordered

    with (tab_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model_key", "display_name", "n_rows", "n_scored",
            "n_rows_missing_nonempty_repaired_program",
            "execution_pass_rate", "execution_pass_wilson_low", "execution_pass_wilson_high",
            "exact_match_rate", "exact_match_wilson_low", "exact_match_wilson_high",
            "syntax_valid_rate", "syntax_valid_wilson_low", "syntax_valid_wilson_high",
            "strict_line_canonical_match_rate",
            "strict_line_canonical_wilson_low", "strict_line_canonical_wilson_high",
            "mean_input_tokens", "mean_output_tokens",
            "mean_char_similarity", "mean_token_overlap",
        ])
        for mk, s in summary.items():
            w.writerow([
                mk, s["display_name"], s["n_rows"], s["n_scored"],
                s["n_rows_missing_nonempty_repaired_program"],
                s["execution_pass_rate"], s["execution_pass_wilson_low"], s["execution_pass_wilson_high"],
                s["exact_match_rate"], s["exact_match_wilson_low"], s["exact_match_wilson_high"],
                s["syntax_valid_rate"], s["syntax_valid_wilson_low"], s["syntax_valid_wilson_high"],
                s["strict_line_canonical_match_rate"],
                s["strict_line_canonical_wilson_low"], s["strict_line_canonical_wilson_high"],
                s["mean_input_tokens"], s["mean_output_tokens"],
                s["mean_char_similarity"], s["mean_token_overlap"],
            ])

    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\hline",
        r"Model & $n$ & Exec.\ pass & Exact line & Syntax & Canon.\ program & In toks & Out toks \\",
        r"\hline",
    ]
    for mk, s in summary.items():
        dn = s["display_name"].replace("&", r"\&")
        lines.append(
            f"{dn} & {s['n_scored']} & "
            f"{s['execution_pass_rate']*100:.1f}\\% & {s['exact_match_rate']*100:.1f}\\% & "
            f"{s['syntax_valid_rate']*100:.1f}\\% & "
            f"{s['strict_line_canonical_match_rate']*100:.1f}\\% & "
            f"{s['mean_input_tokens']:.0f} & {s['mean_output_tokens']:.1f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    (tab_dir / "summary.tex").write_text("\n".join(lines), encoding="utf-8")

    return summary


def render_figures(out_dir: Path, summary: dict[str, dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dpi = 300

    keys = [k for k in MODEL_ORDER if k in summary]
    if not keys:
        log.warning("No summary data — run model passes first.")
        return

    labels = [summary[k]["display_name"] for k in keys]
    x = np.arange(len(keys))
    w = 0.35


    fig, ax = plt.subplots(figsize=(11, 4.5))
    exec_r = np.array([summary[k]["execution_pass_rate"] for k in keys])
    ex_m = np.array([summary[k]["exact_match_rate"] for k in keys])
    e_lo = np.array([summary[k]["execution_pass_wilson_low"] for k in keys])
    e_hi = np.array([summary[k]["execution_pass_wilson_high"] for k in keys])
    m_lo = np.array([summary[k]["exact_match_wilson_low"] for k in keys])
    m_hi = np.array([summary[k]["exact_match_wilson_high"] for k in keys])
    ax.bar(
        x - w / 2, exec_r, w, label="Execution pass", color="#2ca02c",
        yerr=[exec_r - e_lo, e_hi - exec_r], capsize=2.5, ecolor="#333333",
    )
    ax.bar(
        x + w / 2, ex_m, w, label="Exact line match", color="#1f77b4",
        yerr=[ex_m - m_lo, m_hi - ex_m], capsize=2.5, ecolor="#333333",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Rate (Wilson 95% CI)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Single-line repair — primary metrics (paired items; CI per model)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_exec_exact_grouped.png", dpi=dpi)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(11, 4.5))
    syn = np.array([summary[k]["syntax_valid_rate"] for k in keys])
    stm = np.array([summary[k]["strict_line_canonical_match_rate"] for k in keys])
    s_lo = np.array([summary[k]["syntax_valid_wilson_low"] for k in keys])
    s_hi = np.array([summary[k]["syntax_valid_wilson_high"] for k in keys])
    t_lo = np.array([summary[k]["strict_line_canonical_wilson_low"] for k in keys])
    t_hi = np.array([summary[k]["strict_line_canonical_wilson_high"] for k in keys])
    ax.bar(
        x - w / 2, syn, w, label="Syntax valid (eval-time program)", color="#ff7f0e",
        yerr=[syn - s_lo, s_hi - syn], capsize=2.5, ecolor="#333333",
    )
    ax.bar(
        x + w / 2, stm, w, label="Full program = gold (line-canonical)", color="#9467bd",
        yerr=[stm - t_lo, t_hi - stm], capsize=2.5, ecolor="#333333",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Rate (Wilson 95% CI)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Structural / gold program agreement (cross-model comparable)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_syntax_strictfull.png", dpi=dpi)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(11, 4.5))
    in_t  = [summary[k]["mean_input_tokens"] for k in keys]
    out_t = [summary[k]["mean_output_tokens"] for k in keys]
    ax.bar(x - w / 2, in_t,  w, label="Mean input tokens",  color="#8c564b")
    ax.bar(x + w / 2, out_t, w, label="Mean output tokens", color="#e377c2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Tokens")
    ax.legend()
    ax.set_title("Token budget (efficiency)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_token_budget.png", dpi=dpi)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(11, 4.5))
    ch = [summary[k]["mean_char_similarity"] for k in keys]
    ax.bar(x, ch, color="#17becf")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Mean char similarity (all rows)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Line-level similarity to gold (diagnostic)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_char_similarity.png", dpi=dpi)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(9, 5))
    order = sorted(keys, key=lambda k: summary[k]["execution_pass_rate"])
    y = np.arange(len(order))
    rates = [summary[k]["execution_pass_rate"] for k in order]
    labs = [summary[k]["display_name"] for k in order]
    ax.barh(y, rates, color="#2ca02c")
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.set_xlabel("Execution pass rate")
    ax.set_xlim(0, 1.05)
    ax.set_title("Models ranked by runnable repairs")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_rank_execution.png", dpi=dpi)
    plt.close(fig)


    raw_dir = out_dir / "raw"
    vecs: dict[str, list[int]] = {}

    all_cn: set[int] = set()
    for mk in MODEL_ORDER:
        p = raw_dir / f"{mk}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                all_cn.add(int(json.loads(line)["code_num"]))
    code_order = sorted(all_cn) if all_cn else []

    for mk in MODEL_ORDER:
        p = raw_dir / f"{mk}.jsonl"
        if not p.exists():
            continue
        mp: dict[int, int] = {}
        with p.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                cn = int(o["code_num"])
                if o.get("skipped"):
                    mp[cn] = 0
                else:
                    mp[cn] = 1 if o.get("execution_pass") else 0
        vecs[mk] = [mp.get(c, 0) for c in code_order]

    present = [k for k in MODEL_ORDER if k in vecs and len(vecs[k]) == len(code_order)]
    if len(present) >= 2 and code_order:
        M = len(present)
        corr = np.zeros((M, M))
        for i, ki in enumerate(present):
            vi = np.array(vecs[ki], dtype=float)
            for j, kj in enumerate(present):
                vj = np.array(vecs[kj], dtype=float)
                if i == j:
                    corr[i, j] = 1.0
                else:

                    agree = (vi == vj).mean()
                    corr[i, j] = agree
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(corr, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(M))
        ax.set_yticks(range(M))
        short = [k.replace("_", "\n") for k in present]
        ax.set_xticklabels(short, fontsize=7, rotation=45, ha="right")
        ax.set_yticklabels(short, fontsize=7)
        ax.set_title("Pairwise agreement on execution pass (per row)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig06_agreement_heatmap.png", dpi=dpi)
        plt.close(fig)


    fig, ax = plt.subplots(figsize=(10, 5))
    pass_c = []
    fail_c = []
    for k in keys:
        pth = out_dir / "raw" / f"{k}.jsonl"
        ps = fl = 0
        with pth.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                if o.get("skipped"):
                    fl += 1
                elif o.get("execution_pass"):
                    ps += 1
                else:
                    fl += 1
        pass_c.append(ps)
        fail_c.append(fl)
    ax.bar(x, pass_c, w * 2.2, label="Execution pass", color="#2ca02c")
    ax.bar(x, fail_c, w * 2.2, bottom=pass_c, label="Fail / skipped", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Count")
    ax.legend()
    ax.set_title("Absolute counts: runnable vs not")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_pass_fail_stacked.png", dpi=dpi)
    plt.close(fig)


    metrics_for_radar = [
        ("Exec. pass", "execution_pass_rate"),
        ("Exact line", "exact_match_rate"),
        ("Syntax ok", "syntax_valid_rate"),
        ("Canon. prog.", "strict_line_canonical_match_rate"),
    ]
    n_m = len(keys)
    n_ax = len(metrics_for_radar)
    angles = np.linspace(0, 2 * math.pi, n_m, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(1, n_ax, figsize=(4 * n_ax, 4), subplot_kw=dict(polar=True))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, field) in zip(axes, metrics_for_radar):
        vals = [summary[k][field] for k in keys]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2)
        ax.fill(angles, vals, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([summary[k]["display_name"][:14] + "…" if len(summary[k]["display_name"]) > 15
                            else summary[k]["display_name"] for k in keys], size=7)
        ax.set_ylim(0, 1)
        ax.set_title(title, size=10)
    fig.suptitle("Normalised metric profiles (0–1)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_radar_profiles.png", dpi=dpi)
    plt.close(fig)


    raw_h = out_dir / "raw"
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax_idx, mk in enumerate(MODEL_ORDER):
        ax = axes.ravel()[ax_idx]
        p = raw_h / f"{mk}.jsonl"
        if not p.exists():
            ax.set_visible(False)
            continue
        outs: list[int] = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                if not o.get("skipped"):
                    outs.append(int(o.get("output_tokens", 0)))
        if outs:
            ax.hist(outs, bins=min(40, max(8, len(set(outs)))), color="#1f77b4",
                    alpha=0.85, edgecolor="white")
        ax.set_title(DISPLAY_NAMES.get(mk, mk)[:32], fontsize=9)
        ax.set_xlabel("Output tokens")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Distribution of generated-token budget (mask / completion length)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_output_token_histograms.png", dpi=dpi)
    plt.close(fig)


    metric_keys = [
        "execution_pass_rate", "exact_match_rate", "syntax_valid_rate",
        "strict_line_canonical_match_rate", "mean_char_similarity", "mean_token_overlap",
    ]
    mat = []
    for mk in keys:
        row = []
        s = summary[mk]
        for mkey in metric_keys:
            v = float(s[mkey])
            if mkey.startswith("mean_input") or mkey.startswith("mean_output"):
                pass
            row.append(v)
        mot = float(s["mean_output_tokens"]) / 64.0
        row.append(min(1.0, mot))
        mat.append(row)
    mat_arr = np.array(mat, dtype=float)
    mlabels = [
        "Exec. pass", "Exact line", "Syntax", "Canon. prog.",
        "Char sim.", "Tok overlap", "Out toks/64",
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    im = ax.imshow(mat_arr, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(mlabels)))
    ax.set_xticklabels(mlabels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([summary[k]["display_name"] for k in keys], fontsize=8)
    ax.set_title("Model × metric heatmap (all rates / scores in [0, 1])")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_model_metric_heatmap.png", dpi=dpi)
    plt.close(fig)


    mc_path = out_dir / "tables" / "mcnemar_tests.json"
    mcnemar: dict = {}
    if mc_path.exists():
        try:
            mcnemar = json.loads(mc_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            mcnemar = {}
    def _mcnemar_p_exec(model_a: str, model_b: str) -> str:
        for c in mcnemar.get("comparisons", []):
            if c.get("model_a") == model_a and c.get("model_b") == model_b:
                m = c.get("mcnemar_execution_pass") or {}
                p = m.get("p_two_sided")
                lg = m.get("p_two_sided_log10")
                if p is not None and float(p) > 0.0:
                    return f"McNemar p={p:.4g}"
                if lg is not None:
                    return f"McNemar log10(p)={float(lg):.2f}"
                return ""
        return ""

    pairs_plot = [
        ("stable_diffcoder_base", "stable_diffcoder_ft", "Stable-DiffCoder-8B"),
        ("diffucoder_base", "diffucoder_ft", "DiffuCoder-7B"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for ax, (kb, kf, title) in zip(np.ravel(axes), pairs_plot):
        if kb not in summary or kf not in summary:
            ax.set_visible(False)
            continue
        sb, sf = summary[kb], summary[kf]
        xs = np.arange(2)
        rates = np.array([sb["execution_pass_rate"], sf["execution_pass_rate"]])
        lo = np.array([sb["execution_pass_wilson_low"], sf["execution_pass_wilson_low"]])
        hi = np.array([sb["execution_pass_wilson_high"], sf["execution_pass_wilson_high"]])
        ax.bar(
            xs, rates, 0.52, color=["#aec7e8", "#1f77b4"],
            yerr=[rates - lo, hi - rates], capsize=3.0, ecolor="#333333",
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(["Base", "+ LoRA"], rotation=0)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Execution pass rate")
        ax.grid(axis="y", alpha=0.3)
        sub = _mcnemar_p_exec(kb, kf)
        ax.set_title(f"{title}\n{sub}" if sub else title, fontsize=10)
    fig.suptitle(
        "Diffusion code editors: execution after SLIM-DID fine-tuning (same benchmark rows)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig11_training_execution_mcnemar.png", dpi=dpi)
    plt.close(fig)

    log.info("Wrote figures to %s", fig_dir)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    ap = argparse.ArgumentParser(description="Paper mega-eval (all models, all rows)")
    ap.add_argument("--out-dir", type=Path, default=_repo_root() / "eval" / "paper_bundle")
    ap.add_argument("--json-path", type=Path, default=_repo_root() / "data" / "leetcode_with_errors.json")

    ap.add_argument("--sdc-checkpoint", type=str, default="slim_did_v2_ckpts/best")
    ap.add_argument("--dfc-checkpoint", type=str, default="slim_did_checkpoints/best")

    ap.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--seed-model", type=str, default="ByteDance-Seed/Seed-Coder-8B-Instruct")

    ap.add_argument("--resume", action="store_true", help="append missing rows per model jsonl")
    ap.add_argument("--only", type=str, default=None,
                    help=f"comma-separated subset of: {','.join(MODEL_ORDER)}")

    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--skip-merge-figures", action="store_true")

    ap.add_argument("--causal-4bit", dest="causal_4bit", action="store_true", default=True)
    ap.add_argument("--no-causal-4bit", dest="causal_4bit", action="store_false",
                    help="load Qwen / Seed in bf16 (needs more VRAM)")
    ap.add_argument("--causal-max-new", type=int, default=96)
    ap.add_argument("--causal-temp", type=float, default=0.2)
    ap.add_argument("--causal-top-p", type=float, default=0.95)

    args = ap.parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)

    from slim_did_v2.dataset import load_json

    records = load_json(str(args.json_path))

    if args.figures_only:
        merge_per_entry(out_dir, records)
        summ = aggregate_to_tables(out_dir, records)
        render_figures(out_dir, summ)
        return

    if args.merge_only:
        merge_per_entry(out_dir, records)
        summ = aggregate_to_tables(out_dir, records)
        render_figures(out_dir, summ)
        return

    only_set = None
    if args.only:
        only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    def want(mk: str) -> bool:
        return only_set is None or mk in only_set

    raw_dir = out_dir / "raw"


    if want("stable_diffcoder_base"):
        run_stable_diffcoder(
            records, adapter_path=None,
            out_jsonl=raw_dir / "stable_diffcoder_base.jsonl",
            model_key="stable_diffcoder_base", resume=args.resume,
        )
    if want("stable_diffcoder_ft") and Path(args.sdc_checkpoint).exists():
        run_stable_diffcoder(
            records, adapter_path=args.sdc_checkpoint,
            out_jsonl=raw_dir / "stable_diffcoder_ft.jsonl",
            model_key="stable_diffcoder_ft", resume=args.resume,
        )
    elif want("stable_diffcoder_ft"):
        log.warning("Skipping stable_diffcoder_ft — checkpoint not found: %s", args.sdc_checkpoint)

    if want("diffucoder_base"):
        try:
            run_diffucoder(
                records, adapter_path=None,
                out_jsonl=raw_dir / "diffucoder_base.jsonl",
                model_key="diffucoder_base", resume=args.resume,
            )
        except Exception as e:
            log.exception("diffucoder_base failed: %s", e)

    if want("diffucoder_ft") and Path(args.dfc_checkpoint).exists():
        try:
            run_diffucoder(
                records, adapter_path=args.dfc_checkpoint,
                out_jsonl=raw_dir / "diffucoder_ft.jsonl",
                model_key="diffucoder_ft", resume=args.resume,
            )
        except Exception as e:
            log.exception("diffucoder_ft failed: %s", e)
    elif want("diffucoder_ft"):
        log.warning("Skipping diffucoder_ft — checkpoint not found: %s", args.dfc_checkpoint)

    if want("qwen25_coder"):
        run_causal_coder(
            records, model_name=args.qwen_model,
            out_jsonl=raw_dir / "qwen25_coder.jsonl",
            model_key="qwen25_coder", style="qwen", resume=args.resume,
            use_4bit=args.causal_4bit, max_new_tokens=args.causal_max_new,
            temperature=args.causal_temp, top_p=args.causal_top_p,
        )

    if want("seed_coder"):
        run_causal_coder(
            records, model_name=args.seed_model,
            out_jsonl=raw_dir / "seed_coder.jsonl",
            model_key="seed_coder", style="seed", resume=args.resume,
            use_4bit=args.causal_4bit, max_new_tokens=args.causal_max_new,
            temperature=args.causal_temp, top_p=args.causal_top_p,
        )

    if not args.skip_merge_figures:
        merge_per_entry(out_dir, records)
        summ = aggregate_to_tables(out_dir, records)
        render_figures(out_dir, summ)

    log.info("Done. Outputs under %s", out_dir)


if __name__ == "__main__":
    main()
