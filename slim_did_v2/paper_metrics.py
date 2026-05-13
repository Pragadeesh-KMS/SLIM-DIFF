
from __future__ import annotations

import math
from typing import Optional, Sequence


def normalize_newlines(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def canonical_program_line_rstrip(s: str) -> str:
    s = normalize_newlines(s)
    lines = [ln.rstrip() for ln in s.split("\n")]
    return "\n".join(lines).strip()


def strict_program_line_canonical(generated: str, gold_original_code: str) -> bool:
    return canonical_program_line_rstrip(generated) == canonical_program_line_rstrip(
        gold_original_code
    )


def strict_program_outer_strip_only(generated: str, gold_original_code: str) -> bool:
    return normalize_newlines(generated).strip() == normalize_newlines(gold_original_code).strip()


def wilson_score_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    lo = (centre - rad) / denom
    hi = (centre + rad) / denom
    return (max(0.0, float(lo)), min(1.0, float(hi)))


def _binom_log_cdf_leq(k: int, n: int, p: float) -> float:
    if k < 0:
        return float("-inf")
    if k >= n:
        return 0.0
    logp = math.log(p)
    logq = math.log(1.0 - p)
    log_terms: list[float] = []
    for i in range(0, k + 1):
        log_terms.append(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * logp + (n - i) * logq,
        )
    m = max(log_terms)
    s = sum(math.exp(t - m) for t in log_terms)
    return float(m + math.log(s))


def _binom_cdf_leq(k: int, n: int, p: float) -> float:
    lx = _binom_log_cdf_leq(k, n, p)
    if lx == float("-inf"):
        return 0.0
    if lx >= 0.0:
        return 1.0
    return float(math.exp(lx))


def mcnemar_exact_two_sided(y_a: Sequence[int], y_b: Sequence[int]) -> Optional[dict]:
    if len(y_a) != len(y_b) or len(y_a) == 0:
        return None
    b = sum(1 for a, bb in zip(y_a, y_b) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(y_a, y_b) if a == 0 and bb == 1)
    n_d = b + c
    if n_d == 0:
        return {
            "test": "McNemar exact (two-sided)",
            "b_a1_b0": b,
            "c_a0_b1": c,
            "n_discordant": 0,
            "p_two_sided": 1.0,
            "note": "No discordant pairs",
        }
    k = min(b, c)
    log_tail = _binom_log_cdf_leq(k, n_d, 0.5)

    log_p_two = math.log(2.0) + log_tail
    p_two = min(1.0, math.exp(log_p_two)) if log_p_two > -745.0 else 0.0
    return {
        "test": "McNemar exact (two-sided)",
        "b_a1_b0": b,
        "c_a0_b1": c,
        "n_discordant": n_d,
        "p_two_sided": float(p_two),

        "p_two_sided_log10": float(log_p_two / math.log(10.0)),
    }


def paired_execution_vectors(
    rows_a: dict[int, dict], rows_b: dict[int, dict], code_nums: Sequence[int],
) -> tuple[list[int], list[int]]:
    va, vb = [], []
    for cn in code_nums:
        ra, rb = rows_a.get(cn), rows_b.get(cn)
        if ra is None or rb is None:
            continue
        if ra.get("skipped") or rb.get("skipped"):
            continue
        va.append(1 if ra.get("execution_pass") else 0)
        vb.append(1 if rb.get("execution_pass") else 0)
    return va, vb
