"""Run: python test_metrics.py  (CPU, a few seconds)"""
import numpy as np
from metrics import (bootstrap_matched_diff, gated_labels, hard_rejection_labels, matched_diff,
                     rejection_curve, selective_metrics, wilson_ci, indicators)

# 1. Basic metrics: malformed counts in A and W; selective error undefined at A = 0
m = selective_metrics(["correct", "incorrect", "malformed", "abstain"])
assert (m["A"], m["W"], m["N"], m["coverage"], m["selective_error"], m["correct_yield"]) == (3, 2, 4, 0.75, 0.6667, 0.25), m
assert selective_metrics(["abstain", "abstain"])["selective_error"] is None
print("PASS selective_metrics")

# 2. Ties stay together: two questions with the same score are never split by a threshold
s = np.array([0.9, 0.5, 0.5, 0.1]); att, wr = indicators(np.array(["correct", "incorrect", "correct", "correct"]))
cov, err = rejection_curve(s, att, wr)
assert list(cov) == [0.25, 0.75, 1.0], cov
print("PASS rejection_curve ties")

# 3. Synthetic test set
rng = np.random.default_rng(0); n = 1000
scores = rng.uniform(size=n)
ref = np.where(rng.uniform(size=n) < 0.15 + 0.7 * scores, "correct", "incorrect").astype(object)
ref[rng.uniform(size=n) < 0.03] = "abstain"
thr = float(np.median(scores))

# 3a. Hard rejection compared with itself must give exactly 0 difference
d = matched_diff(scores, ref, hard_rejection_labels(scores, ref, thr))[3]
assert abs(d) < 1e-12, d
print("PASS hard rejection vs itself = 0")

# 3b. A policy that never abstains on flagged items has coverage = reference coverage (attainable)
cov_p, _, _, d = matched_diff(scores, ref, gated_labels(scores, ref, ref.copy(), thr))
assert not np.isnan(d) and abs(d) < 1e-12
print("PASS no-op policy matches unthresholded rejection")

# 3c. Coverage above anything rejection can reach -> NaN, no extrapolation
always_answer = np.where(ref == "abstain", "incorrect", ref).astype(object)
assert np.isnan(matched_diff(scores, ref, gated_labels(scores, ref, always_answer, thr))[3])
print("PASS unattainable coverage -> NaN")

# 3d. Missing intervention output on a flagged question is an error, not a silent fallback
partial = np.array([None] * n, dtype=object)
try:
    gated_labels(scores, ref, partial, thr); raise AssertionError("should have raised")
except ValueError:
    print("PASS missing flagged outputs raise")

# 4. Bootstrap: a policy that keeps more correct answers than it leaks wrong ones
steer = ref.copy()
steer[(ref == "correct") & (rng.uniform(size=n) < 0.4)] = "abstain"
steer[(ref == "incorrect") & (rng.uniform(size=n) < 0.7)] = "abstain"
res = bootstrap_matched_diff(scores, ref, gated_labels(scores, ref, steer, thr), n_boot=500)
assert res["ci95_low"] <= res["error_diff_policy_minus_rej"] <= res["ci95_high"], res
print("PASS bootstrap CI brackets point estimate:", res)

# 5. Wilson interval
assert wilson_ci(5, 10) == (0.2366, 0.7634), wilson_ci(5, 10)
assert wilson_ci(0, 0) == (None, None)
print("PASS wilson_ci")
print("\nAll metrics tests passed.")
