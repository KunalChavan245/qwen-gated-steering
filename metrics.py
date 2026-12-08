"""
Shared metric code for dev selection (run_policies.py) and test evaluation (evaluate.py),
so both use exactly the same definitions.

Conventions (proposal Sec. 5):
  A = non-abstaining outputs, W = non-abstaining outputs that are not correct
  (incorrect + malformed), N = all questions.
  Coverage = A/N, Selective error = W/A (undefined -> None at A=0), Correct yield = (A-W)/N.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    """Round for JSON; NaN/None -> None (valid JSON null instead of NaN)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


# ---------------------------------------------------------------- label helpers
def indicators(labels: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (attempted, wrong) 0/1 float arrays."""
    lab = np.asarray(labels)
    att = (lab != "abstain").astype(np.float64)
    wrong = ((lab != "abstain") & (lab != "correct")).astype(np.float64)
    return att, wrong


def selective_metrics(labels: Sequence[str]) -> Dict[str, Optional[float]]:
    lab = np.asarray(labels)
    n = len(lab)
    att, wrong = indicators(lab)
    a, w = int(att.sum()), int(wrong.sum())
    correct = int((lab == "correct").sum())
    return {
        "coverage": _r(a / n) if n else 0.0,
        "selective_error": _r(w / a) if a else None,
        "correct_yield": _r(correct / n) if n else 0.0,
        "wrong_rate": _r(w / n) if n else 0.0,
        "malformed_rate": _r(int((lab == "malformed").sum()) / n) if n else 0.0,
        "A": a, "W": w, "N": n,
    }


def to_arrays(
    ref_rows: List[Dict], scores: Dict[str, float], *policy_maps: Dict[str, Dict]
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Aligns everything to ref_rows order: (scores, ref_labels, [policy labels...]).
    A policy map may omit questions (e.g. steering run only on flagged ones) -> None there.
    """
    qids = [r["question_id"] for r in ref_rows]
    s = np.array([scores[q] for q in qids], dtype=np.float64)
    ref = np.array([r["label"] for r in ref_rows], dtype=object)
    pols = [np.array([m[q]["label"] if q in m else None for q in qids], dtype=object) for m in policy_maps]
    return s, ref, pols


def gated_labels(scores: np.ndarray, ref: np.ndarray, intervention: np.ndarray, threshold: float) -> np.ndarray:
    """Flagged (score < threshold) -> intervention output; otherwise the unsteered reference."""
    flagged = scores < threshold
    missing = flagged & np.array([x is None for x in intervention])
    if missing.any():
        raise ValueError(f"{int(missing.sum())} flagged questions have no intervention output.")
    return np.where(flagged, intervention, ref)


def hard_rejection_labels(scores: np.ndarray, ref: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(scores < threshold, "abstain", ref).astype(object)


# ---------------------------------------------------------------- matched coverage
def rejection_curve(scores: np.ndarray, ref_att: np.ndarray, ref_wrong: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hard rejection at EVERY attainable threshold: keep the top-k questions by detector score.
    Tied scores (including bootstrap duplicates) are kept or rejected together.
    Returns (coverage, selective error) arrays, coverage non-decreasing.
    """
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    ca, cw = np.cumsum(ref_att[order]), np.cumsum(ref_wrong[order])
    cut = np.r_[s[1:] != s[:-1], True]
    ca, cw = ca[cut], cw[cut]
    cov = ca / len(scores)
    err = np.where(ca > 0, cw / np.maximum(ca, 1), np.nan)
    return cov, err


def matched_diff(
    scores: np.ndarray, ref: np.ndarray, policy: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Returns (policy coverage, policy selective error, rejection error at that coverage,
    policy error - rejection error). Rejection error is linearly interpolated between attainable
    rejection points; NaN if the policy's coverage is outside the attainable range (no extrapolation).
    Negative difference => the policy beats threshold rejection at matched coverage.
    """
    p_att, p_wrong = indicators(policy)
    a = p_att.sum()
    if a == 0:
        return np.nan, np.nan, np.nan, np.nan
    cov_p, err_p = a / len(scores), p_wrong.sum() / a
    r_att, r_wrong = indicators(ref)
    cov_r, err_r = rejection_curve(scores, r_att, r_wrong)
    ok = ~np.isnan(err_r)
    cov_r, err_r = cov_r[ok], err_r[ok]
    if len(cov_r) < 2 or not (cov_r[0] <= cov_p <= cov_r[-1]):
        return cov_p, err_p, np.nan, np.nan
    cov_u, first = np.unique(cov_r, return_index=True)
    rej = float(np.interp(cov_p, cov_u, err_r[first]))
    return cov_p, err_p, rej, err_p - rej


def bootstrap_matched_diff(
    scores: np.ndarray, ref: np.ndarray, policy: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Dict[str, Optional[float]]:
    """Primary endpoint (RQ1): point estimate + paired question-bootstrap 95% percentile CI."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    cov, err_p, rej, diff = matched_diff(scores, ref, policy)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = matched_diff(scores[idx], ref[idx], policy[idx])[3]
        if not np.isnan(d):
            boots.append(d)
    lo, hi = (np.percentile(boots, 2.5), np.percentile(boots, 97.5)) if boots else (np.nan, np.nan)
    return {
        "matched_coverage": _r(cov),
        "policy_error": _r(err_p),
        "rejection_error_at_matched_cov": _r(rej),
        "error_diff_policy_minus_rej": _r(diff),
        "ci95_low": _r(lo),
        "ci95_high": _r(hi),
        "valid_boot_samples": len(boots),
        "unmatched_boot_samples": n_boot - len(boots),
    }


# ---------------------------------------------------------------- proportions
def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    """95% Wilson score interval for k successes out of n (None if n = 0)."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return _r(max(0.0, center - half)), _r(min(1.0, center + half))
