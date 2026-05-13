
from __future__ import annotations

import ast
import difflib
import re
import traceback
from dataclasses import dataclass
from typing import List, Optional


_LEADING_PROSE_RE = re.compile(
    r"""^\s*
        (?:
            here['\u2019]?s\s+(?:the\s+)?(?:corrected|fixed|repaired|right|solution|answer)?\s*
                (?:code|line|python(?:\s+code)?)?\s*[:\-]?
          | the\s+(?:corrected|fixed|right)\s+line\s+is\s*[:\-]?
          | corrected\s+(?:code|line)\s*[:\-]?
          | output\s*[:\-]
          | answer\s*[:\-]
          | fix\s*[:\-]
          | replacement\s+line\s*[:\-]?
        )\s*""",
    re.IGNORECASE | re.VERBOSE,
)

_FENCE_OPEN_RE = re.compile(r"^\s*```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*(?:\n|$)", re.MULTILINE)


def _strip_backticks(s: str) -> str:
    stripped = s.strip()
    if stripped.startswith("```") and stripped.endswith("```") and len(stripped) >= 6:
        inner = stripped[3:-3]
        if "\n" in inner:
            head, _, rest = inner.partition("\n")
            if re.fullmatch(r"[A-Za-z0-9_+\-]+", head.strip()):
                inner = rest
        return inner.strip()
    if stripped.startswith("`") and stripped.endswith("`") and not stripped.startswith("``"):
        return stripped[1:-1]
    if stripped.startswith("`") and not stripped.startswith("``"):
        return stripped[1:].lstrip(" ")
    if stripped.endswith("`") and stripped.count("`") == 1:
        return stripped[:-1]
    return s


def _strip_quotes(s: str) -> str:
    stripped = s.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('"', "'"):
        return stripped[1:-1]
    return s


def clean_generated_line(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = (
        raw.replace("<|dlm_pad|>", "")
           .replace("<|im_end|>", "")
           .replace("<|endoftext|>", "")
           .replace("\r\n", "\n").replace("\r", "\n")
    )
    s = _LEADING_PROSE_RE.sub("", s, count=1)


    m = _FENCE_OPEN_RE.search(s)
    candidate = ""
    if m:
        body = s[m.end():]
        close = body.find("```")
        if close >= 0:
            body = body[:close]
        for ln in body.splitlines():
            if ln.strip():
                candidate = ln.rstrip()
                break

    if not candidate:
        for ln in s.splitlines():
            stripped = ln.strip()
            if not stripped:
                continue
            if re.fullmatch(r"```[A-Za-z0-9_+\-]*", stripped):
                continue
            candidate = ln.rstrip()
            break

    candidate = _strip_backticks(candidate)
    candidate = _strip_quotes(candidate)
    candidate = _strip_backticks(candidate)
    return candidate.rstrip()


def _norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def line_exact_match(gen: str, tgt: str) -> bool:
    return clean_generated_line(gen).strip() == clean_generated_line(tgt).strip()


def strict_exact_match(gen: str, tgt: str) -> bool:
    return _norm(gen) == _norm(tgt)


def syntax_valid(full_code: str) -> bool:
    try:
        ast.parse(full_code.strip())
        return True
    except SyntaxError:
        return False


def execution_pass(full_code: str, timeout_seconds: float = 5.0) -> tuple[bool, str]:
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
    g = clean_generated_line(gen).strip()
    t = clean_generated_line(tgt).strip()
    if not t and not g:
        return 1.0
    return difflib.SequenceMatcher(None, g, t).ratio()


def token_overlap(gen: str, tgt: str) -> float:
    def _idents(s: str):
        return set(re.findall(r"\b[A-Za-z_]\w*\b", s))
    g = _idents(clean_generated_line(gen))
    t = _idents(clean_generated_line(tgt))
    if not t:
        return 1.0 if not g else 0.0
    return len(g & t) / len(g | t)


def compute_reward(
    exec_ok: bool, exact: bool, syntax_ok: bool, char_score: float,
) -> float:
    if exact and exec_ok:
        return 1.0
    if exec_ok:
        return 0.85
    if syntax_ok:
        return 0.35 + 0.4 * char_score
    return max(-0.2, -0.5 + 0.3 * char_score)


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
    reconstructed_code:  str
    execution_error:     str


def compute_all_metrics(
    *,
    generated_line: str,
    target_line: str,
    buggy_line: str,
    code_num: int,
    reconstructed_code: str,
    input_tokens: int,
    output_tokens: int,
) -> RepairResult:
    exec_ok, exec_err = execution_pass(reconstructed_code)
    sv = syntax_valid(reconstructed_code)
    em = line_exact_match(generated_line, target_line)
    ch = char_sim(generated_line, target_line)
    return RepairResult(
        code_num            = int(code_num),
        exact_match         = em,
        strict_exact_match  = strict_exact_match(generated_line, target_line),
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
        reconstructed_code  = reconstructed_code,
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
