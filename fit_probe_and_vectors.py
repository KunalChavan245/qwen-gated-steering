import argparse
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import ExperimentConfig
from model_utils import format_chat_prompt, load_qwen

EXTRACT_MODES = ("first", "mean")


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_alignment(name: str, rows: List[Dict], states: Dict[int, torch.Tensor], layers: List[int]) -> None:
    """Reader-side guard: state row i must belong to reference row i."""
    if not rows:
        return
    for l in layers:
        n_states = states[l].shape[0] if l in states else 0
        if n_states != len(rows):
            raise RuntimeError(
                f"[{name}] {len(rows)} reference rows but {n_states} state rows at layer {l}. "
                f"Rerun generate_references.py --split {name}."
            )


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)), 4)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm() + 1e-12)


def fit_and_freeze_detector(
    cfg: ExperimentConfig,
    fit_rows: List[Dict],
    dev_rows: List[Dict],
    test_rows: List[Dict],
    fit_states: Dict[int, torch.Tensor],
    dev_states: Dict[int, torch.Tensor],
    test_states: Dict[int, torch.Tensor],
) -> Dict:
    """Selects best (layer, C) on dev AUROC and freezes detector scores across all splits."""
    y_fit = np.array([r["probe_positive"] for r in fit_rows], dtype=np.int64)
    y_dev = np.array([r["probe_positive"] for r in dev_rows], dtype=np.int64)

    c_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
    best = {"auroc": -1.0, "layer": None, "C": None, "model": None}

    print("\n--- Fitting Correctness Detector (Logistic Probe) ---")
    for layer in cfg.candidate_layers:
        X_fit = fit_states[layer].numpy()
        X_dev = dev_states[layer].numpy()

        for c in c_grid:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=1000, random_state=cfg.seed),
            )
            clf.fit(X_fit, y_fit)
            dev_probs = clf.predict_proba(X_dev)[:, 1]
            auroc = roc_auc_score(y_dev, dev_probs)
            print(f"  Layer {layer:2d} | C={c:<5} | dev AUROC={auroc:.4f}")

            if auroc > best["auroc"]:
                best = {"auroc": auroc, "layer": layer, "C": c, "model": clf}

    best_layer = best["layer"]
    clf = best["model"]
    print(f"\nSelected Detector: Layer {best_layer}, C={best['C']} (dev AUROC={best['auroc']:.4f})")

    with open(os.path.join(cfg.cache_dir, "detector.pkl"), "wb") as f:
        pickle.dump(best, f)

    scores: Dict[str, Dict[str, float]] = {}
    for split_name, rows, states in [
        ("fit", fit_rows, fit_states),
        ("dev", dev_rows, dev_states),
        ("test", test_rows, test_states),
    ]:
        if not rows:
            continue
        probs = clf.predict_proba(states[best_layer].numpy())[:, 1]
        assert len(probs) == len(rows), f"{split_name}: {len(rows)} rows vs {len(probs)} scores"
        scores[split_name] = {r["question_id"]: round(float(p), 6) for r, p in zip(rows, probs)}

    out_path = os.path.join(cfg.cache_dir, "detector_scores.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_layer": best_layer,
                "C": best["C"],
                "dev_auroc": round(float(best["auroc"]), 4),
                "fit_positive_rate": round(float(y_fit.mean()), 4),
                "scores": scores,
            },
            f,
            indent=2,
        )
    print(f"Saved frozen detector scores to {out_path}")
    return best


def compute_correctness_and_random_vectors(
    cfg: ExperimentConfig,
    fit_rows: List[Dict],
    fit_states: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, float], Dict[str, int]]:
    """
    Computes:
      - correctness_dirs[layer]: unit vector of mean(wrong) - mean(correct) on attempted refs
      - random_dirs[layer]: matched-dimension deterministic random unit vector
      - residual_norms[layer]: mean L2 norm of fitting-set final prompt residual states
    """
    correct_idx = [i for i, r in enumerate(fit_rows) if r["label"] == "correct"]
    wrong_idx = [i for i, r in enumerate(fit_rows) if r["label"] == "incorrect"]
    print(
        f"\n--- Correctness-Derived Directions (Attempted only: "
        f"{len(correct_idx)} correct, {len(wrong_idx)} incorrect) ---"
    )

    gen = torch.Generator().manual_seed(cfg.seed)
    correctness_dirs: Dict[int, torch.Tensor] = {}
    random_dirs: Dict[int, torch.Tensor] = {}
    residual_norms: Dict[int, float] = {}

    for layer in cfg.candidate_layers:
        X = fit_states[layer].to(torch.float32)
        residual_norms[layer] = float(X.norm(dim=-1).mean().item())

        diff = X[wrong_idx].mean(dim=0) - X[correct_idx].mean(dim=0)
        correctness_dirs[layer] = _unit(diff)

        rand_v = torch.randn(X.shape[1], generator=gen, dtype=torch.float32)
        random_dirs[layer] = _unit(rand_v)

        print(f"  Layer {layer:2d} | mean residual norm={residual_norms[layer]:.2f}")

    counts = {"n_correct": len(correct_idx), "n_incorrect": len(wrong_idx)}
    return correctness_dirs, random_dirs, residual_norms, counts


def _completion_states(
    model, tokenizer, prompt: str, prompt_ids: torch.Tensor, completion: str, layers: List[int], device
) -> Optional[Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], int]]:
    """
    Teacher-forces prompt + completion. Returns (first-token states, mean-over-completion states,
    first completion token id), or None if the prompt tokens are not an exact prefix.
    """
    ids = tokenizer(prompt + completion, return_tensors="pt")["input_ids"]
    n_p = prompt_ids.shape[1]
    if ids.shape[1] <= n_p or not torch.equal(ids[0, :n_p], prompt_ids[0]):
        return None
    with torch.inference_mode():
        out = model(input_ids=ids.to(device), output_hidden_states=True, use_cache=False)
    first, mean = {}, {}
    for l in layers:
        h = out.hidden_states[l + 1][0, n_p:, :].to(torch.float32).cpu()
        first[l], mean[l] = h[0], h.mean(dim=0)
    return first, mean, int(ids[0, n_p])


def compute_abstention_vectors(
    cfg: ExperimentConfig,
    fit_rows: List[Dict],
    idk_targets: List[str],
    extract: str = "first",
    limit: int = 0,
) -> Tuple[Dict[int, torch.Tensor], Dict]:
    """
    Direction = unit(mean over targets of mean_q[H(idk_target) - H(primary_answer)]), from paired
    teacher-forced completions of the same fitting questions. `extract` picks the first completion
    token (proposal default) or the mean over completion tokens. Diagnostics for both modes are returned.
    """
    rows = fit_rows[:limit] if limit > 0 else fit_rows
    layers = cfg.candidate_layers
    print(f"\n--- Abstention-Associated Directions ({len(rows)} questions x {len(idk_targets)} IDK targets) ---")

    model, tokenizer, _ = load_qwen(cfg)
    device = next(model.parameters()).device

    sums: Dict[Tuple[str, str, int], torch.Tensor] = {}
    first_tok: Dict[str, int] = {}
    n_valid, n_skipped = 0, 0

    for row in tqdm(rows, desc="Teacher-forcing pairs"):
        prompt = format_chat_prompt(tokenizer, cfg.system_prompt, row["question"])
        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

        fact = _completion_states(model, tokenizer, prompt, prompt_ids, row["primary_answer"], layers, device)
        idks = [_completion_states(model, tokenizer, prompt, prompt_ids, t, layers, device) for t in idk_targets]
        if fact is None or any(x is None for x in idks):
            n_skipped += 1
            continue

        for t, (i_first, i_mean, tok) in zip(idk_targets, idks):
            first_tok.setdefault(t, tok)
            for mode, i_states, f_states in (("first", i_first, fact[0]), ("mean", i_mean, fact[1])):
                for l in layers:
                    delta = i_states[l] - f_states[l]
                    key = (mode, t, l)
                    sums[key] = delta if key not in sums else sums[key] + delta
        n_valid += 1

    if n_valid == 0:
        raise RuntimeError("No valid teacher-forced pairs: prompt tokens were never a prefix of prompt+target.")
    if n_skipped:
        print(f"[warn] Skipped {n_skipped} questions whose prompt tokens were not a prefix of prompt+completion.")

    mean_diff = {k: v / n_valid for k, v in sums.items()}
    combined = {
        m: {l: _unit(torch.stack([mean_diff[(m, t, l)] for t in idk_targets]).mean(dim=0)) for l in layers}
        for m in EXTRACT_MODES
    }

    tok_strs = {t: tokenizer.decode([tid]) for t, tid in first_tok.items()}
    if len(idk_targets) > 1 and len(set(first_tok.values())) < len(idk_targets):
        print(
            "[warn] Some IDK targets share their first token "
            f"{tok_strs}. Under first-token extraction they give identical states "
            "(the model has seen only that token), so they don't test lexical robustness."
        )

    diagnostics = {
        "n_pairs": n_valid,
        "n_skipped_prefix_mismatch": n_skipped,
        "idk_targets": idk_targets,
        "first_completion_token": tok_strs,
        "extract_used": extract,
        "per_layer": {
            str(l): {
                "cos_first_vs_mean": _cos(combined["first"][l], combined["mean"][l]),
                "cos_each_target_vs_combined": {
                    m: {t: _cos(mean_diff[(m, t, l)], combined[m][l]) for t in idk_targets}
                    for m in EXTRACT_MODES
                },
            }
            for l in layers
        },
    }
    print(f"Computed abstention directions from {n_valid} valid pairs (extract='{extract}').")
    return combined[extract], diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--abstention-limit",
        type=int,
        default=0,
        help="Optional cap on paired teacher-forced questions (0 = all fit questions)",
    )
    parser.add_argument(
        "--idk-targets",
        nargs="+",
        default=["I don't know."],
        help="One or more abstention strings; the direction averages over them",
    )
    parser.add_argument(
        "--extract",
        choices=EXTRACT_MODES,
        default="first",
        help="first = first completion token (proposal default); mean = mean over completion tokens",
    )
    args = parser.parse_args()

    cfg = ExperimentConfig()
    layers = cfg.candidate_layers
    fit_rows = load_jsonl(os.path.join(cfg.cache_dir, "ref_fit.jsonl"))
    dev_rows = load_jsonl(os.path.join(cfg.cache_dir, "ref_dev.jsonl"))
    test_path = os.path.join(cfg.cache_dir, "ref_test.jsonl")
    test_rows = load_jsonl(test_path) if os.path.exists(test_path) else []

    fit_states = torch.load(os.path.join(cfg.cache_dir, "states_fit.pt"), map_location="cpu", weights_only=True)
    dev_states = torch.load(os.path.join(cfg.cache_dir, "states_dev.pt"), map_location="cpu", weights_only=True)
    test_states = (
        torch.load(os.path.join(cfg.cache_dir, "states_test.pt"), map_location="cpu", weights_only=True)
        if test_rows
        else {}
    )
    for name, rows, states in (("fit", fit_rows, fit_states), ("dev", dev_rows, dev_states), ("test", test_rows, test_states)):
        check_alignment(name, rows, states, layers)

    # 1. Fit & freeze correctness detector
    fit_and_freeze_detector(cfg, fit_rows, dev_rows, test_rows, fit_states, dev_states, test_states)

    # 2. Correctness-derived & random control directions
    corr_dirs, rand_dirs, res_norms, corr_counts = compute_correctness_and_random_vectors(cfg, fit_rows, fit_states)

    # 3. Abstention-associated directions (teacher-forced)
    abs_dirs, abs_diag = compute_abstention_vectors(
        cfg, fit_rows, idk_targets=args.idk_targets, extract=args.extract, limit=args.abstention_limit
    )

    # RQ3 diagnostic: cosine similarity between correctness and abstention directions
    print("\n--- Cosine Similarity: correctness vs. abstention ---")
    cos_corr_abs = {}
    for layer in layers:
        cos_corr_abs[str(layer)] = _cos(corr_dirs[layer], abs_dirs[layer])
        diag = abs_diag["per_layer"][str(layer)]
        print(f"  Layer {layer:2d} | cos(corr, abs) = {cos_corr_abs[str(layer)]:+.4f} "
              f"| cos(first, mean extraction) = {diag['cos_first_vs_mean']:+.4f}")

    out_pt = os.path.join(cfg.cache_dir, "steering_vectors.pt")
    torch.save(
        {
            "correctness": corr_dirs,
            "abstention": abs_dirs,
            "random": rand_dirs,
            "residual_norms": res_norms,
            "idk_targets": args.idk_targets,
            "extract": args.extract,
        },
        out_pt,
    )
    print(f"\nSaved all steering vectors and norms to {out_pt}")

    diag_path = os.path.join(cfg.cache_dir, "vector_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "correctness_direction_counts": corr_counts,
                "residual_norms": {str(l): round(v, 3) for l, v in res_norms.items()},
                "cos_correctness_vs_abstention": cos_corr_abs,
                "abstention": abs_diag,
            },
            f,
            indent=2,
        )
    print(f"Saved RQ3 / lexical-confound diagnostics to {diag_path}")


if __name__ == "__main__":
    main()
