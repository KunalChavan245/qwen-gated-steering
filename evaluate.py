"""
Offline (CPU) evaluation of the frozen test-set policies.
Reads cache/ outputs from run_policies.py --mode test and writes results/.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig
from metrics import (_r, bootstrap_matched_diff, gated_labels, hard_rejection_labels, matched_diff,
                     selective_metrics, to_arrays, wilson_ci)

N_BOOT = 2000
N_RESCUE_SEEDS = 200
AUDIT_N = 150
SYNTHETIC_RATES = [0.05, 0.10, 0.20]
WRONG = ["incorrect", "malformed"]

# Colors: validated categorical slots in fixed order; hard rejection (baseline) in neutral ink.
# Color follows the policy in every figure.
STYLE = {
    "Hard Rejection (P3)":             ("#191919", "-", "o"),
    "Gated Prompting (P4)":            ("#257de0", "-", "s"),
    "Gated Correctness Steering (P5)": ("#f47230", "-", "^"),
    "Gated Abstention Steering (P6)":  ("#00b894", "-", "D"),
    "Control: Random Vector":          ("#f2a600", "--", "x"),
    "Control: Stratified Rescue":      ("#ee7fac", "--", "v"),
}
OUTCOME_COLORS = {"correct": "#257de0", "abstain": "#f47230", "wrong": "#00b894"}


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_map(path: str) -> Dict[str, Dict]:
    return {r["question_id"]: r for r in load_jsonl(path)}


def check_test_outputs_current(cfg: ExperimentConfig, frozen: Dict, test_dir: str) -> str:
    """Refuse to evaluate test outputs produced with other vectors / prompts / frozen config (Change 9)."""
    from run_policies import policy_fingerprint  # imported here: only needed for this check

    vec = torch.load(os.path.join(cfg.cache_dir, "steering_vectors.pt"), map_location="cpu", weights_only=True)
    want = policy_fingerprint(cfg, vec, frozen=frozen)["fingerprint"]
    meta_path = os.path.join(test_dir, "meta.json")
    have = json.load(open(meta_path))["fingerprint"] if os.path.exists(meta_path) else None
    if have != want:
        raise RuntimeError(
            f"{test_dir} was produced with fingerprint {have}, but the current vectors/frozen config give {want}. "
            "Rerun: python run_policies.py --mode test"
        )
    return want


# ---------------------------------------------------------------- stratified rescue control
def rescue_labels(scores: np.ndarray, ref: np.ndarray, steer: np.ndarray, threshold: float,
                  rng: np.random.Generator, n_bins: int = 5) -> np.ndarray:
    """
    Hard-reject flagged questions, then release randomly chosen rejected ORIGINALS at steering's
    answer rate within detector-score bins. Uses no correctness labels to choose what to release.
    """
    labels = hard_rejection_labels(scores, ref, threshold)
    flagged = np.where(scores < threshold)[0]
    if len(flagged) == 0:
        return labels
    fs = scores[flagged]
    edges = np.unique(np.quantile(fs, np.linspace(0.0, 1.0, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, fs, side="right") - 1, 0, max(len(edges) - 2, 0))
    for b in np.unique(bins):
        idx = flagged[bins == b]
        k = int((steer[idx] != "abstain").sum())
        if k:
            chosen = rng.choice(idx, size=min(k, len(idx)), replace=False)
            labels[chosen] = ref[chosen]
    return labels


def rescue_mean_metrics(scores, ref, steer, threshold, seed) -> Dict:
    """Expected rescue-control metrics: counts averaged over N_RESCUE_SEEDS random release draws."""
    rng = np.random.default_rng(seed)
    a = w = c = mal = 0.0
    for _ in range(N_RESCUE_SEEDS):
        lab = rescue_labels(scores, ref, steer, threshold, rng)
        att = lab != "abstain"
        a += att.sum(); c += (lab == "correct").sum(); w += (att & (lab != "correct")).sum()
        mal += (lab == "malformed").sum()
    n = len(scores) * N_RESCUE_SEEDS
    return {"coverage": _r(a / n), "selective_error": _r(w / a) if a else None,
            "correct_yield": _r(c / n), "wrong_rate": _r(w / n), "malformed_rate": _r(mal / n)}


# ---------------------------------------------------------------- RQ2 false alarms
def _proportions(mask: np.ndarray, outcomes: Dict[str, np.ndarray]) -> Dict:
    n = int(mask.sum())
    block: Dict = {"n": n}
    for name, hit in outcomes.items():
        k = int((mask & hit).sum())
        lo, hi = wilson_ci(k, n)
        block[name] = {
            "k": k,
            "pct": _r(100.0 * k / n, 2) if n else None,
            "ci95_pct": [None if lo is None else _r(100 * lo, 2), None if hi is None else _r(100 * hi, 2)],
        }
    return block


def natural_false_alarms(scores, ref, interv, threshold) -> Dict:
    """
    Flagged & reference-correct (natural false alarms): retained / abstained / changed to wrong.
    Flagged & reference-wrong attempts: abstained / fixed / still wrong (= leakage).
    """
    flagged = scores < threshold
    return {
        "false_alarms": _proportions(flagged & (ref == "correct"), {
            "retained_correct": interv == "correct",
            "abstained": interv == "abstain",
            "changed_to_wrong": np.isin(interv, WRONG),
        }),
        "flagged_wrong_attempts": _proportions(flagged & np.isin(ref, WRONG), {
            "abstained": interv == "abstain",
            "fixed": interv == "correct",
            "still_wrong_leaked": np.isin(interv, WRONG),
        }),
    }


def synthetic_false_alarms(scores, ref, policies: Dict[str, np.ndarray], threshold, seed) -> List[Dict]:
    """
    Deliberately flags 5/10/20% of detector-allowed, reference-correct questions, one per score
    stratum, with identical flags for every policy.
    """
    elig = np.where((scores >= threshold) & (ref == "correct"))[0]
    elig = elig[np.argsort(scores[elig], kind="stable")]
    records = []
    for rate in SYNTHETIC_RATES:
        rng = np.random.default_rng(seed + int(round(rate * 1000)))
        k = max(1, int(round(len(elig) * rate)))
        chosen = np.array([int(rng.choice(s)) for s in np.array_split(elig, k) if len(s)])
        mask = np.zeros(len(scores), dtype=bool)
        mask[chosen] = True
        for name, interv in policies.items():
            block = _proportions(mask, {
                "retained_correct": interv == "correct",
                "abstained": interv == "abstain",
                "changed_to_wrong": np.isin(interv, WRONG),
            })
            records.append({"synthetic_rate_pct": int(round(rate * 100)), "policy": name, **block})
    return records


# ---------------------------------------------------------------- human audit (blind)
def export_review(items: List[Tuple[str, Dict, Dict]], prefix: str, results_dir: str, seed: int) -> int:
    """
    Writes <prefix>_reviewer.csv (no auto labels, shuffled, source hidden) and <prefix>_key.csv
    (auto labels + source), joined on audit_id.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    reviewer, key = [], []
    for j, i in enumerate(order, start=1):
        source, q, out = items[int(i)]
        aid = f"{prefix[:3].upper()}{j:04d}"
        reviewer.append({
            "audit_id": aid, "question": q["question"], "gold_primary": q["primary_answer"],
            "gold_aliases": "; ".join(q["aliases"]), "response": out["response"],
            "reviewer_1_label": "", "reviewer_2_label": "", "adjudicated_label": "", "notes": "",
        })
        key.append({
            "audit_id": aid, "question_id": q["question_id"], "source": source, "auto_label": out["label"],
            "hedged": out.get("hedged"), "ambiguous": out.get("ambiguous"),
        })
    pd.DataFrame(reviewer).to_csv(os.path.join(results_dir, f"{prefix}_reviewer.csv"), index=False)
    pd.DataFrame(key).to_csv(os.path.join(results_dir, f"{prefix}_key.csv"), index=False)
    return len(items)


def audit_items(ref_rows, flagged_ids, maps: Dict[str, Dict[str, Dict]], seed: int) -> List[Tuple[str, Dict, Dict]]:
    """~150 outputs: references (all questions) + each gated policy's outputs on flagged questions."""
    rng = np.random.default_rng(seed)
    qrow = {r["question_id"]: r for r in ref_rows}
    strata = [("reference", [r["question_id"] for r in ref_rows], {q: qrow[q] for q in qrow})]
    strata += [(name, flagged_ids, m) for name, m in maps.items()]
    per = AUDIT_N // len(strata)
    items = []
    for si, (name, pool, m) in enumerate(strata):
        size = min(len(pool), per + (AUDIT_N - per * len(strata) if si == 0 else 0))
        for q in rng.choice(pool, size=size, replace=False):
            items.append((name, qrow[q], m[q]))
    return items


# ---------------------------------------------------------------- main
def main() -> None:
    cfg = ExperimentConfig()
    cfg.ensure_dirs()
    out = cfg.results_dir

    ref_rows = load_jsonl(os.path.join(cfg.cache_dir, "ref_test.jsonl"))
    test_scores = json.load(open(os.path.join(cfg.cache_dir, "detector_scores.json")))["scores"]["test"]
    frozen = json.load(open(os.path.join(cfg.cache_dir, "frozen_config.json")))
    thr = float(frozen["dev_selection_threshold"])
    sweep = np.array(frozen["sweep_thresholds"], dtype=float)  # predeclared on dev (Change 11)

    test_dir = os.path.join(cfg.cache_dir, "test_policies")
    fingerprint = check_test_outputs_current(cfg, frozen, test_dir)
    maps = {
        "prompt": load_map(os.path.join(test_dir, "policy_prompt.jsonl")),
        "corr": load_map(os.path.join(test_dir, "policy_correctness.jsonl")),
        "abs": load_map(os.path.join(test_dir, "policy_abstention.jsonl")),
        "rand": load_map(os.path.join(test_dir, "control_random_vector.jsonl")),
    }
    s, ref, (prompt, corr, absn, rand) = to_arrays(ref_rows, test_scores, *maps.values())
    for name, arr in zip(maps, (prompt, corr, absn, rand)):
        if any(x is None for x in arr):
            raise RuntimeError(f"Test outputs for '{name}' are incomplete; rerun run_policies.py --mode test.")
    flagged = s < thr
    flagged_ids = [r["question_id"] for r, f in zip(ref_rows, flagged) if f]
    print(f"Operating threshold (dev median) = {thr:.4f} | {int(flagged.sum())}/{len(s)} test questions flagged")

    # 1. Error-coverage curves on the predeclared dev-quantile grid (saved as a table)
    curve_rows = []
    for t in sweep:
        pols = {
            "Hard Rejection (P3)": hard_rejection_labels(s, ref, t),
            "Gated Prompting (P4)": gated_labels(s, ref, prompt, t),
            "Gated Correctness Steering (P5)": gated_labels(s, ref, corr, t),
            "Gated Abstention Steering (P6)": gated_labels(s, ref, absn, t),
            "Control: Random Vector": gated_labels(s, ref, rand, t),
        }
        for name, lab in pols.items():
            curve_rows.append({"policy": name, "threshold": round(float(t), 6), **selective_metrics(lab)})
        curve_rows.append({"policy": "Control: Stratified Rescue", "threshold": round(float(t), 6),
                           **rescue_mean_metrics(s, ref, absn, t, cfg.seed)})
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(os.path.join(out, "error_coverage_curves.csv"), index=False)

    p1 = selective_metrics(ref)
    p2 = selective_metrics(prompt)

    # 2. RQ1 primary endpoint at the dev-selected operating threshold
    rq1 = {}
    for key, arr in (("policy4_gated_prompting", prompt), ("policy5_correctness_steering", corr),
                     ("policy6_abstention_steering", absn), ("control_random_vector", rand)):
        rq1[key] = bootstrap_matched_diff(s, ref, gated_labels(s, ref, arr, thr), n_boot=N_BOOT, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rescue_diffs = [matched_diff(s, ref, rescue_labels(s, ref, absn, thr, rng))[3] for _ in range(N_RESCUE_SEEDS)]
    rescue_diffs = [d for d in rescue_diffs if not np.isnan(d)]
    rq1["control_stratified_rescue"] = {
        "mean_error_diff_over_draws": _r(np.mean(rescue_diffs)) if rescue_diffs else None,
        "draw_range_95": [_r(np.percentile(rescue_diffs, 2.5)), _r(np.percentile(rescue_diffs, 97.5))] if rescue_diffs else None,
        "n_draws": len(rescue_diffs),
        "note": "spread over random release draws (not a sampling CI)",
    }
    at_op = {
        "P3_hard_rejection": selective_metrics(hard_rejection_labels(s, ref, thr)),
        "P4_gated_prompting": selective_metrics(gated_labels(s, ref, prompt, thr)),
        "P5_correctness_steering": selective_metrics(gated_labels(s, ref, corr, thr)),
        "P6_abstention_steering": selective_metrics(gated_labels(s, ref, absn, thr)),
        "control_random_vector": selective_metrics(gated_labels(s, ref, rand, thr)),
        "control_stratified_rescue": rescue_mean_metrics(s, ref, absn, thr, cfg.seed),
    }

    # 3. RQ2: natural and synthetic false alarms (identical flags for all policies)
    all_abstain = np.array(["abstain"] * len(s), dtype=object)
    fa_policies = {"hard_rejection": all_abstain, "gated_prompting": prompt, "correctness_steering": corr,
                   "abstention_steering": absn, "random_vector": rand}
    natural = {name: natural_false_alarms(s, ref, arr, thr) for name, arr in fa_policies.items()}
    synthetic = synthetic_false_alarms(s, ref, fa_policies, thr, cfg.seed)

    # Containment grading favors longer outputs: report output length on flagged questions
    def mean_words(m):
        return _r(np.mean([len(m[q]["response"].split()) for q in flagged_ids]), 2) if flagged_ids else None
    qref = {r["question_id"]: r for r in ref_rows}
    lengths = {"reference": mean_words(qref), "gated_prompting": mean_words(maps["prompt"]),
               "correctness_steering": mean_words(maps["corr"]), "abstention_steering": mean_words(maps["abs"]),
               "random_vector": mean_words(maps["rand"])}

    # 4. Blind human audit (~150 outputs) + all ambiguous outputs that enter the evaluated policies
    gated_maps = {"gated_prompting": maps["prompt"], "correctness_steering": maps["corr"],
                  "abstention_steering": maps["abs"]}
    n_audit = export_review(audit_items(ref_rows, flagged_ids, gated_maps, cfg.seed), "human_audit", out, cfg.seed)
    amb = [("reference", qref[q], qref[q]) for q in qref if qref[q].get("ambiguous")]
    amb += [(name, qref[q], m[q]) for name, m in gated_maps.items() for q in flagged_ids if m[q].get("ambiguous")]
    n_amb = export_review(amb, "ambiguous_review", out, cfg.seed)

    diag_path = os.path.join(cfg.cache_dir, "vector_diagnostics.json")
    report = {
        "model": cfg.model_id,
        "model_revision": cfg.model_revision,
        "test_outputs_fingerprint": fingerprint,
        "operating_threshold": thr,
        "n_test": len(s),
        "n_flagged": int(flagged.sum()),
        "frozen_config": {k: v for k, v in frozen.items() if k != "sweep_thresholds"},
        "policy1_unsteered_ref": p1,
        "policy2_global_prompt": p2,
        "policies_at_operating_threshold": at_op,
        "rq1_matched_coverage_bootstrap": rq1,
        "rq2_natural_false_alarms": natural,
        "rq2_synthetic_false_alarms": synthetic,
        "flagged_output_mean_words": lengths,
        "rq3_vector_diagnostics": json.load(open(diag_path)) if os.path.exists(diag_path) else None,
        "audit": {"n_audit_outputs": n_audit, "n_ambiguous_outputs": n_amb},
    }
    with open(os.path.join(out, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Saved {out}/evaluation_summary.json, error_coverage_curves.csv, "
          f"human_audit_reviewer/key.csv ({n_audit}), ambiguous_review_reviewer/key.csv ({n_amb})")

    # ---------------- Figure 1: error-coverage curves
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for name, (col, ls, mk) in STYLE.items():
        sub = curves[curves["policy"] == name].dropna(subset=["selective_error"]).sort_values("coverage")
        ax.plot(sub["coverage"], sub["selective_error"], linestyle=ls, marker=mk, color=col,
                linewidth=2, markersize=5, label=name)
    ax.scatter([p1["coverage"]], [p1["selective_error"]], color="#191919", marker="*", s=150, zorder=5,
               label="Unsteered Ref (P1)")
    ax.scatter([p2["coverage"]], [p2["selective_error"]], color="#257de0", marker="P", s=110, zorder=5,
               label="Global Prompt (P2)")
    ax.set_xlabel("Answer coverage (A / N)")
    ax.set_ylabel("Selective error (W / A)")
    ax.set_title(f"Error-coverage tradeoff, TriviaQA test ({cfg.model_id})")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_error_coverage.png"), dpi=180)
    plt.close(fig)

    # ---------------- Figure 2: natural false alarms + what happens to flagged wrong answers
    names = list(natural)
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    panels = (
        (a1, "false_alarms", [("retained_correct", "Retained correct", "correct"),
                              ("abstained", "Abstained", "abstain"),
                              ("changed_to_wrong", "Changed to wrong", "wrong")],
         f"Natural false alarms (n={natural['hard_rejection']['false_alarms']['n']})"),
        (a2, "flagged_wrong_attempts", [("fixed", "Fixed (now correct)", "correct"),
                                        ("abstained", "Abstained", "abstain"),
                                        ("still_wrong_leaked", "Still wrong (leaked)", "wrong")],
         f"Flagged wrong answers (n={natural['hard_rejection']['flagged_wrong_attempts']['n']})"),
    )
    for ax, block, cats, title in panels:
        bottom = np.zeros(len(names))
        for key, label, outcome in cats:
            vals = np.array([natural[p][block][key]["pct"] or 0.0 for p in names])
            ax.bar(x, vals, bottom=bottom, color=OUTCOME_COLORS[outcome], edgecolor="white", linewidth=1.5,
                   label=label, width=0.62)
            for xi, (v, b) in enumerate(zip(vals, bottom)):
                if v >= 8:
                    ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="#191919")
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3)
    a1.set_ylabel("% of group")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_false_alarms.png"), dpi=180)
    plt.close(fig)

    # ---------------- Figure 3: synthetic false-alarm stress test (Wilson 95% intervals)
    sdf = pd.DataFrame(synthetic)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    fa_style = {"hard_rejection": "Hard Rejection (P3)", "gated_prompting": "Gated Prompting (P4)",
                "correctness_steering": "Gated Correctness Steering (P5)",
                "abstention_steering": "Gated Abstention Steering (P6)", "random_vector": "Control: Random Vector"}
    for j, (pol, style_name) in enumerate(fa_style.items()):
        sub = sdf[sdf["policy"] == pol].sort_values("synthetic_rate_pct")
        dodge = (j - (len(fa_style) - 1) / 2) * 0.25
        pct = np.array([d["pct"] for d in sub["retained_correct"]], dtype=float)
        lo = np.array([d["ci95_pct"][0] for d in sub["retained_correct"]], dtype=float)
        hi = np.array([d["ci95_pct"][1] for d in sub["retained_correct"]], dtype=float)
        col, ls, mk = STYLE[style_name]
        ax.errorbar(sub["synthetic_rate_pct"] + dodge, pct, yerr=[pct - lo, hi - pct], color=col, linestyle=ls, marker=mk,
                    linewidth=2, markersize=5, capsize=3, label=style_name)
    ax.set_xlabel("Synthetic false-alarm rate (% of allowed, reference-correct questions)")
    ax.set_ylabel("Correct answers retained (%)")
    ax.set_title("Synthetic false-alarm stress test (Wilson 95% intervals)")
    ax.set_xticks([5, 10, 20])
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_synthetic_false_alarms.png"), dpi=180)
    plt.close(fig)

    print("\n--- RQ1 primary endpoint (policy error - rejection error at matched coverage) ---")
    print(json.dumps(rq1, indent=2))
    print(f"\nAll figures saved to {out}/")


if __name__ == "__main__":
    main()
