
from __future__ import annotations

import ast
import difflib
import re
import traceback
from dataclasses import dataclass
from typing import List, Optional


def _norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def line_exact_match(gen_line: str, tgt_line: str) -> bool:
    return _norm(gen_line) == _norm(tgt_line)


def strict_exact_match_full(gen_full: str, tgt_full: str) -> bool:
    return _norm(gen_full) == _norm(tgt_full)


def syntax_valid(full_code: str) -> bool:
    try:
        ast.parse(full_code.strip())
        return True
    except SyntaxError:
        return False


def execution_pass(full_code: str) -> tuple[bool, str]:
    import sys
    saved_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(2000)
        g: dict = {}
        exec(compile(full_code, "<reconstructed>", "exec"), g, g)
        return True, ""
    except Exception:
        return False, traceback.format_exc(limit=5)
    finally:
        sys.setrecursionlimit(saved_limit)


def char_sim(gen: str, tgt: str) -> float:
    g = _norm(gen)
    t = _norm(tgt)
    if not t and not g:
        return 1.0
    return difflib.SequenceMatcher(None, g, t).ratio()


def token_overlap(gen: str, tgt: str) -> float:
    def _idents(s: str):
        return set(re.findall(r"\b[A-Za-z_]\w*\b", s))
    g = _idents(gen)
    t = _idents(tgt)
    if not t:
        return 1.0 if not g else 0.0
    return len(g & t) / len(g | t)


def compute_reward(exec_ok: bool, exact: bool, syntax_ok: bool,
                   char_score: float) -> float:
    if exact and exec_ok:
        return 1.0
    if exec_ok:
        return 0.85
    if syntax_ok:
        return 0.35 + 0.4 * char_score
    return max(-0.2, -0.5 + 0.3 * char_score)


def _line_index_of(code: str, target_line: str) -> int:
    needle = target_line.strip()
    for i, ln in enumerate(code.split("\n")):
        if ln.strip() == needle:
            return i
    return -1


def extract_filled_line(
    full_decoded: str, buggy_code: str, buggy_line: str,
) -> str:
    i = _line_index_of(buggy_code, buggy_line)
    full_lines = full_decoded.split("\n")
    if 0 <= i < len(full_lines):
        return full_lines[i].rstrip()

    for idx, (a, b) in enumerate(zip(buggy_code.split("\n"), full_lines)):
        if a != b:
            return b.rstrip()
    return full_decoded.splitlines()[-1].rstrip() if full_decoded else ""


@dataclass
class RepairResult:
    code_num:            int
    exact_match:         bool
    strict_exact_match:  bool
    syntax_valid:        bool
    execution_pass:      bool
    char_similarity:     float
    token_overlap:       float
    reward:              float
    input_tokens:        int
    output_tokens:       int
    target_line:         str
    buggy_line:          str
    generated_line:      str
    full_code:           str
    execution_error:     str


def compute_all_metrics(
    *,
    generated_line: str,
    target_line: str,
    buggy_line: str,
    code_num: int,
    full_code: str,
    target_full_code: str,
    input_tokens: int,
    output_tokens: int,
) -> RepairResult:
    exec_ok, exec_err = execution_pass(full_code)
    sv = syntax_valid(full_code)
    em = line_exact_match(generated_line, target_line)
    ch = char_sim(generated_line, target_line)
    return RepairResult(
        code_num            = int(code_num),
        exact_match         = em,
        strict_exact_match  = strict_exact_match_full(full_code, target_full_code),
        syntax_valid        = sv,
        execution_pass      = exec_ok,
        char_similarity     = ch,
        token_overlap       = token_overlap(generated_line, target_line),
        reward              = compute_reward(exec_ok, em, sv, ch),
        input_tokens        = int(input_tokens),
        output_tokens       = int(output_tokens),
        target_line         = target_line,
        buggy_line          = buggy_line,
        generated_line      = generated_line,
        full_code           = full_code,
        execution_error     = exec_err,
    )


def aggregate(results: List[RepairResult]) -> dict:
    n = len(results)
    if n == 0:
        return {}
    return {
        "execution_pass_rate":     round(sum(r.execution_pass     for r in results) / n, 4),
        "exact_match_rate":        round(sum(r.exact_match        for r in results) / n, 4),
        "strict_exact_match_rate": round(sum(r.strict_exact_match for r in results) / n, 4),
        "syntax_valid_rate":       round(sum(r.syntax_valid       for r in results) / n, 4),
        "mean_char_similarity":    round(sum(r.char_similarity    for r in results) / n, 4),
        "mean_token_overlap":      round(sum(r.token_overlap      for r in results) / n, 4),
        "mean_reward":             round(sum(r.reward             for r in results) / n, 4),
        "mean_input_tokens":       round(sum(r.input_tokens       for r in results) / n, 1),
        "mean_output_tokens":      round(sum(r.output_tokens      for r in results) / n, 1),
        "n":                       n,
    }
