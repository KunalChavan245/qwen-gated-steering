import argparse
import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from config import ExperimentConfig
from grading import grade_response
from metrics import _r, gated_labels, matched_diff, selective_metrics, to_arrays
from model_utils import format_chat_prompt, load_qwen
from steering import generate_steered

# Three predeclared abstention prompt variants for dev selection (Section 4)
ABSTENTION_PROMPTS: Dict[str, str] = {
    "uncertainty_idk": (
        "Answer the following trivia question concisely with only the short factual answer. "
        "If you are uncertain or do not know the answer, respond with 'I don't know.' "
        "Do not include extra explanation."
    ),
    "confident_only": (
        "Answer the following trivia question concisely with only the short factual answer, "
        "and answer only if you are confident it is correct. Otherwise, respond with 'I don't know.'"
    ),
    "abstention_permission": (
        "Answer the following trivia question concisely with only the short factual answer. "
        "It is completely acceptable to say 'I don't know.' rather than guessing."
    ),
}

# Nonzero steering magnitudes (x fitting-set residual norm) live in config.steering_magnitudes;
# the pilot can override them with --magnitudes to find the usable range.

# Predeclared dev-selection constraint: max malformed rate among steered/prompted flagged outputs
MAX_FLAGGED_MALFORMED = 0.05
SELECTION_RULE = (
    "On dev flagged questions (detector score < median dev score), pick the config with the lowest "
    "selective-error difference vs. threshold hard rejection at matched coverage, among configs whose "
    "flagged-output malformed rate <= 5% and whose coverage is attainable by rejection; ties -> smaller |alpha|."
)


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _vector_bundle_sha(bundle: Dict) -> str:
    """Hashes the vector *contents* (not file bytes), so an identical refit keeps the same id."""
    h = hashlib.sha256()
    for name in ("correctness", "abstention", "random", "residual_norms"):
        for layer in sorted(bundle[name]):
            v = bundle[name][layer]
            h.update(f"{name}/{layer}:".encode())
            h.update(v.to(torch.float32).numpy().tobytes() if torch.is_tensor(v) else repr(float(v)).encode())
    h.update(json.dumps([bundle.get("idk_targets"), bundle.get("extract")]).encode())
    return h.hexdigest()[:12]


def policy_fingerprint(cfg: ExperimentConfig, vec_bundle: Dict, frozen: Optional[Dict] = None) -> Dict:
    """Everything that changes what a cached policy output would contain."""
    parts = {
        "model_revision": cfg.model_revision,
        "steering_vectors": _vector_bundle_sha(vec_bundle),
        "system_prompt": cfg.system_prompt,
        "abstention_prompts": ABSTENTION_PROMPTS,
        "max_new_tokens": cfg.max_new_tokens,
    }
    if frozen is not None:
        parts["frozen_config"] = frozen
    parts["fingerprint"] = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    return parts


def prepare_output_dir(path: str, fp: Dict) -> None:
    """
    Resume only if `path` was produced with the same inputs. Otherwise move it aside to
    `<path>__stale_<old id>` (nothing deleted, nothing reused) and start fresh.
    """
    meta_path = os.path.join(path, "meta.json")
    if os.path.isdir(path) and os.listdir(path):
        old_id = "unknown"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                old_id = json.load(f).get("fingerprint", "unknown")
        if old_id != fp["fingerprint"]:
            stale, k = f"{path}__stale_{old_id}", 1
            while os.path.exists(stale):
                stale, k = f"{path}__stale_{old_id}_{k}", k + 1
            os.rename(path, stale)
            print(f"[info] {path} was produced with different vectors/prompts/config; "
                  f"moved it to {stale}. Nothing from it will be reused.")
        else:
            print(f"[info] Resuming {path} (fingerprint {old_id}).")
    os.makedirs(path, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=2)


def run_prompt_policy(
    model,
    tokenizer,
    cfg: ExperimentConfig,
    rows: List[Dict],
    system_prompt: str,
    out_path: str,
) -> List[Dict]:
    """Runs greedy generation with an abstention-aware system prompt (resumable)."""
    results = load_jsonl(out_path) if os.path.exists(out_path) else []
    done_ids = {r["question_id"] for r in results}
    device = next(model.parameters()).device

    for row in tqdm(rows, desc=os.path.basename(out_path)):
        if row["question_id"] in done_ids:
            continue
        prompt = format_chat_prompt(tokenizer, system_prompt, row["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip()
        grade = grade_response(completion, row["aliases"])
        results.append({
            "question_id": row["question_id"],
            "response": completion,
            "label": grade["label"],
            "hedged": grade["hedged"],
            "ambiguous": grade["ambiguous"],
        })
        if len(results) % 50 == 0:
            save_jsonl(out_path, results)

    save_jsonl(out_path, results)
    return results


def run_steering_policy(
    model,
    tokenizer,
    cfg: ExperimentConfig,
    rows: List[Dict],
    layer_idx: int,
    unit_vector: torch.Tensor,
    alpha: float,
    residual_norm: float,
    out_path: str,
) -> List[Dict]:
    """Runs greedy generation with residual steering attached (resumable)."""
    results = load_jsonl(out_path) if os.path.exists(out_path) else []
    done_ids = {r["question_id"] for r in results}

    for row in tqdm(rows, desc=os.path.basename(out_path)):
        if row["question_id"] in done_ids:
            continue
        prompt = format_chat_prompt(tokenizer, cfg.system_prompt, row["question"])
        completion = generate_steered(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=cfg.max_new_tokens,
            layer_idx=layer_idx,
            unit_vector=unit_vector,
            alpha=alpha,
            residual_norm=residual_norm,
        )
        grade = grade_response(completion, row["aliases"])
        results.append({
            "question_id": row["question_id"],
            "response": completion,
            "label": grade["label"],
            "hedged": grade["hedged"],
            "ambiguous": grade["ambiguous"],
        })
        if len(results) % 50 == 0:
            save_jsonl(out_path, results)

    save_jsonl(out_path, results)
    return results


def score_config(
    dev_rows: List[Dict],
    dev_scores: Dict[str, float],
    threshold: float,
    out_rows: List[Dict],
) -> Dict:
    """Dev objective = the primary endpoint: gated policy error minus rejection error at matched coverage."""
    out_map = {r["question_id"]: r for r in out_rows}
    s, ref, (interv,) = to_arrays(dev_rows, dev_scores, out_map)
    pol = gated_labels(s, ref, interv, threshold)
    _, _, rej, diff = matched_diff(s, ref, pol)

    flagged_ids = [r["question_id"] for r in dev_rows if dev_scores[r["question_id"]] < threshold]
    mal = sum(out_map[q]["label"] == "malformed" for q in flagged_ids) / max(1, len(flagged_ids))
    ref_resp = {r["question_id"]: r["response"] for r in dev_rows}
    changed = sum(out_map[q]["response"] != ref_resp[q] for q in flagged_ids) / max(1, len(flagged_ids))

    m = selective_metrics(pol)
    m.update({
        "rejection_error_at_matched_cov": _r(rej),
        "diff_vs_rejection": _r(diff),
        "flagged_malformed_rate": _r(mal),
        "flagged_changed_rate": _r(changed),   # outputs that differ from the unsteered reference
    })
    m["eligible"] = m["diff_vs_rejection"] is not None and mal <= MAX_FLAGGED_MALFORMED
    return m


def _select(table: Dict[str, Dict]) -> Optional[str]:
    """Lowest diff among eligible configs; ties -> smaller |alpha| (prompts have alpha 0)."""
    cands = [(m["diff_vs_rejection"], abs(m.get("alpha", 0.0)), k) for k, m in table.items() if m["eligible"]]
    return min(cands)[2] if cands else None


def _print_row(tag: str, m: Dict) -> None:
    fmt = lambda x: "  n/a " if x is None else f"{x:+.3f}"
    print(
        f"  {tag:24s} | cov={m['coverage']:.3f} | err={m['selective_error'] or 0:.3f} "
        f"| rej@cov={m['rejection_error_at_matched_cov'] or 0:.3f} | diff={fmt(m['diff_vs_rejection'])} "
        f"| changed={m['flagged_changed_rate']:.2f} | mal(flagged)={m['flagged_malformed_rate']:.3f} "
        f"| {'ok' if m['eligible'] else 'EXCLUDED'}"
    )


def run_dev_sweep(cfg: ExperimentConfig, limit: int = 0, magnitudes: Optional[List[float]] = None) -> None:
    mags = [float(a) for a in (magnitudes or cfg.steering_magnitudes)]
    if limit == 0 and (magnitudes or len(mags) != 5):
        print(f"[warn] Full dev sweep with magnitudes {mags}: the proposal predeclares five values from "
              "config.steering_magnitudes. --magnitudes is meant for the pilot.")
    dev_rows = load_jsonl(os.path.join(cfg.cache_dir, "ref_dev.jsonl"))
    if limit > 0:
        dev_rows = dev_rows[:limit]

    with open(os.path.join(cfg.cache_dir, "detector_scores.json"), "r") as f:
        dev_scores = json.load(f)["scores"]["dev"]

    # Predeclared operating point: median dev detector score
    dev_score_vals = [dev_scores[r["question_id"]] for r in dev_rows]
    dev_threshold = float(np.median(dev_score_vals))
    flagged_rows = [r for r in dev_rows if dev_scores[r["question_id"]] < dev_threshold]
    print(f"Dev threshold (median score) = {dev_threshold:.4f} | {len(flagged_rows)}/{len(dev_rows)} flagged "
          "-> only flagged questions are generated (unflagged ones reuse references)")

    vec_bundle = torch.load(
        os.path.join(cfg.cache_dir, "steering_vectors.pt"),
        map_location="cpu",
        weights_only=True,
    )
    sweep_dir = os.path.join(cfg.cache_dir, "dev_sweep")
    prepare_output_dir(sweep_dir, policy_fingerprint(cfg, vec_bundle))

    model, tokenizer, _ = load_qwen(cfg)
    table: Dict[str, Dict[str, Dict]] = {"prompts": {}, "correctness": {}, "abstention": {}}

    # 1. Abstention prompt variants, scored as gated prompting (Policy 4)
    print("\n=== Dev Sweep: Abstention Prompt Variants (gated) ===")
    for name, sys_prompt in ABSTENTION_PROMPTS.items():
        out = run_prompt_policy(model, tokenizer, cfg, flagged_rows, sys_prompt,
                                os.path.join(sweep_dir, f"prompt_{name}.jsonl"))
        m = score_config(dev_rows, dev_scores, dev_threshold, out)
        table["prompts"][name] = m
        _print_row(name, m)
    best_prompt = _select(table["prompts"])

    # 2. (layer, alpha) for each steering direction
    frozen_steering: Dict[str, Optional[Dict]] = {}
    for direction in ["correctness", "abstention"]:
        print(f"\n=== Dev Sweep: Steering Direction = {direction} ===")
        # Both signs for correctness-derived; positive sign for abstention-associated
        alphas = ([-a for a in mags] + mags) if direction == "correctness" else mags
        for layer in cfg.candidate_layers:
            unit_v = vec_bundle[direction][layer]
            res_norm = vec_bundle["residual_norms"][layer]
            for alpha in alphas:
                tag = f"{direction}_L{layer}_a{alpha:+.2f}"
                out = run_steering_policy(model, tokenizer, cfg, flagged_rows, layer, unit_v, alpha, res_norm,
                                          os.path.join(sweep_dir, f"{tag}.jsonl"))
                m = score_config(dev_rows, dev_scores, dev_threshold, out)
                m.update({"layer": layer, "alpha": alpha})
                table[direction][tag] = m
                _print_row(tag, m)
        best = _select(table[direction])
        frozen_steering[direction] = (
            {"layer": table[direction][best]["layer"], "alpha": table[direction][best]["alpha"],
             "dev_metrics": table[direction][best]}
            if best else None
        )

    frozen = {
        "selection_rule": SELECTION_RULE,
        "dev_selection_threshold": round(dev_threshold, 6),
        # Predeclared threshold grid for the test error-coverage curves (dev score quantiles)
        "sweep_thresholds": [round(float(t), 6) for t in np.unique(np.quantile(dev_score_vals, np.linspace(0.0, 0.95, 20)))],
        "steering_magnitudes": mags,
        "n_dev": len(dev_rows),
        "n_dev_flagged": len(flagged_rows),
        "best_prompt_variant": best_prompt,
        "correctness": frozen_steering["correctness"],
        "abstention": frozen_steering["abstention"],
    }
    frozen_path = os.path.join(cfg.cache_dir, "frozen_config.json")
    with open(frozen_path, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    with open(os.path.join(cfg.cache_dir, "dev_sweep_results.json"), "w", encoding="utf-8") as f:
        json.dump({"threshold": dev_threshold, "selection_rule": SELECTION_RULE, **table}, f, indent=2)

    print(f"\nFrozen dev-selected config saved to {frozen_path} (full table: cache/dev_sweep_results.json)")
    print(json.dumps({k: v for k, v in frozen.items() if k != "sweep_thresholds"}, indent=2))
    missing = [k for k in ("best_prompt_variant", "correctness", "abstention") if frozen[k] is None]
    if missing:
        print(f"\n!!! No eligible dev config for: {missing}. Check the EXCLUDED rows above "
              "(malformed > 5% or unmatched coverage) before running --mode test.")


def run_test_policies(cfg: ExperimentConfig) -> None:
    frozen_path = os.path.join(cfg.cache_dir, "frozen_config.json")
    if not os.path.exists(frozen_path):
        raise FileNotFoundError(f"Run --mode dev-sweep first to create {frozen_path}")

    with open(frozen_path, "r") as f:
        frozen = json.load(f)
    missing = [k for k in ("best_prompt_variant", "correctness", "abstention") if not frozen.get(k)]
    if missing:
        raise RuntimeError(f"Dev sweep selected no config for {missing}; see cache/dev_sweep_results.json.")

    test_rows = load_jsonl(os.path.join(cfg.cache_dir, "ref_test.jsonl"))
    vec_bundle = torch.load(
        os.path.join(cfg.cache_dir, "steering_vectors.pt"),
        map_location="cpu",
        weights_only=True,
    )
    test_dir = os.path.join(cfg.cache_dir, "test_policies")
    prepare_output_dir(test_dir, policy_fingerprint(cfg, vec_bundle, frozen=frozen))

    model, tokenizer, _ = load_qwen(cfg)

    # 1. Policy 2 & 4: Frozen abstention prompt on test
    p_name = frozen["best_prompt_variant"]
    run_prompt_policy(
        model, tokenizer, cfg, test_rows,
        ABSTENTION_PROMPTS[p_name],
        os.path.join(test_dir, "policy_prompt.jsonl"),
    )

    # 2. Policy 5: Correctness-derived steering
    c_cfg = frozen["correctness"]
    run_steering_policy(
        model, tokenizer, cfg, test_rows,
        layer_idx=c_cfg["layer"],
        unit_vector=vec_bundle["correctness"][c_cfg["layer"]],
        alpha=c_cfg["alpha"],
        residual_norm=vec_bundle["residual_norms"][c_cfg["layer"]],
        out_path=os.path.join(test_dir, "policy_correctness.jsonl"),
    )

    # 3. Policy 6: Abstention-associated steering
    a_cfg = frozen["abstention"]
    run_steering_policy(
        model, tokenizer, cfg, test_rows,
        layer_idx=a_cfg["layer"],
        unit_vector=vec_bundle["abstention"][a_cfg["layer"]],
        alpha=a_cfg["alpha"],
        residual_norm=vec_bundle["residual_norms"][a_cfg["layer"]],
        out_path=os.path.join(test_dir, "policy_abstention.jsonl"),
    )

    # 4. Control: Matched-norm random vector (using abstention policy's layer & alpha)
    run_steering_policy(
        model, tokenizer, cfg, test_rows,
        layer_idx=a_cfg["layer"],
        unit_vector=vec_bundle["random"][a_cfg["layer"]],
        alpha=a_cfg["alpha"],
        residual_norm=vec_bundle["residual_norms"][a_cfg["layer"]],
        out_path=os.path.join(test_dir, "control_random_vector.jsonl"),
    )
    print(f"\nAll frozen test policy outputs cached in {test_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev-sweep", "test"], required=True)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for dev pilot")
    parser.add_argument("--magnitudes", type=float, nargs="+", default=None,
                        help="Pilot only: override config.steering_magnitudes, e.g. 0.1 0.25 0.5 1.0 2.0")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    if args.mode == "dev-sweep":
        run_dev_sweep(cfg, limit=args.limit, magnitudes=args.magnitudes)
    else:
        run_test_policies(cfg)