import json
import os
import random
from typing import Dict, List, Set

from datasets import load_dataset

from config import ExperimentConfig
from grading import normalize_text


def save_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_splits(cfg: ExperimentConfig) -> None:
    cfg.ensure_dirs()
    total_needed = cfg.n_fit + cfg.n_dev + cfg.n_test

    print("Loading TriviaQA (unfiltered.nocontext, train)...")
    assert "PASTE" not in cfg.dataset_revision, "Set dataset_revision in config.py"
    ds = load_dataset(cfg.dataset_id, cfg.dataset_config, split="train", revision=cfg.dataset_revision)
    
    # Deterministic shuffle before deduplication
    indices = list(range(len(ds)))
    rng = random.Random(cfg.seed)
    rng.shuffle(indices)

    seen_questions: Set[str] = set()
    seen_targets: Set[str] = set()
    selected: List[Dict] = []

    skipped_dup_q = 0
    skipped_dup_entity = 0

    for idx in indices:
        row = ds[idx]
        q_text = row["question"].strip()
        answer_obj = row["answer"]
        primary_val = answer_obj["value"].strip()
        # sorted(): set order changes between Python runs (hash randomization)
        aliases = sorted({primary_val} | set(answer_obj.get("aliases", [])))

        norm_q = normalize_text(q_text)
        norm_target = normalize_text(primary_val)

        if not norm_q or not norm_target:
            continue
        if norm_q in seen_questions:
            skipped_dup_q += 1
            continue
        if norm_target in seen_targets:
            skipped_dup_entity += 1
            continue

        seen_questions.add(norm_q)
        seen_targets.add(norm_target)

        selected.append({
            "question_id": row["question_id"],
            "question": q_text,
            "primary_answer": primary_val,
            "aliases": aliases,
        })

        if len(selected) >= total_needed:
            break

    assert len(selected) == total_needed, f"Only found {len(selected)} unique questions."

    fit_set = selected[: cfg.n_fit]
    dev_set = selected[cfg.n_fit : cfg.n_fit + cfg.n_dev]
    test_set = selected[cfg.n_fit + cfg.n_dev :]

    save_jsonl(os.path.join(cfg.data_dir, "fit.jsonl"), fit_set)
    save_jsonl(os.path.join(cfg.data_dir, "dev.jsonl"), dev_set)
    save_jsonl(os.path.join(cfg.data_dir, "test.jsonl"), test_set)

    # Document residual overlap: held-out questions whose answer set shares any alias with fit
    fit_aliases = {normalize_text(a) for r in fit_set for a in r["aliases"]} - {""}

    def n_overlapping(rows: List[Dict]) -> int:
        return sum(1 for r in rows if {normalize_text(a) for a in r["aliases"]} & fit_aliases)

    stats = {
        "dataset": f"{cfg.dataset_id}/{cfg.dataset_config}@{cfg.dataset_revision}",
        "seed": cfg.seed,
        "n_fit": len(fit_set), "n_dev": len(dev_set), "n_test": len(test_set),
        "skipped_duplicate_questions": skipped_dup_q,
        "skipped_repeated_primary_targets": skipped_dup_entity,
        "dev_questions_with_alias_overlap_vs_fit": n_overlapping(dev_set),
        "test_questions_with_alias_overlap_vs_fit": n_overlapping(test_set),
    }
    with open(os.path.join(cfg.data_dir, "split_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved splits to {cfg.data_dir}/ (stats in split_stats.json):")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    build_splits(ExperimentConfig())