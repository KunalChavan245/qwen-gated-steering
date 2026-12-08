import argparse
import json
import os
from collections import Counter
from typing import Callable, Dict, List, Tuple

import torch
from tqdm import tqdm

from config import ExperimentConfig
from grading import grade_response
from model_utils import format_chat_prompt, load_qwen


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _atomic_write(path: str, write_fn: Callable[[str], None]) -> None:
    """Write to path.tmp, then rename: a crash mid-write never leaves a half-written file."""
    tmp = path + ".tmp"
    write_fn(tmp)
    os.replace(tmp, path)


def save_checkpoint(
    jsonl_path: str,
    pt_path: str,
    records: List[Dict],
    states_by_layer: Dict[int, List[torch.Tensor]],
) -> None:
    stacked = {
        layer: torch.stack(vecs, dim=0) if vecs else torch.empty(0)
        for layer, vecs in states_by_layer.items()
    }

    def _write_jsonl(p: str) -> None:
        with open(p, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # States first, then records: a crash between the two leaves extra state rows,
    # which load_checkpoint trims. Never the other way round.
    _atomic_write(pt_path, lambda p: torch.save(stacked, p))
    _atomic_write(jsonl_path, _write_jsonl)


def load_checkpoint(
    jsonl_path: str,
    pt_path: str,
    layers: List[int],
    split_ids: List[str],
) -> Tuple[List[Dict], Dict[int, List[torch.Tensor]]]:
    """Loads a checkpoint, trims records/states to a common length, and checks question order."""
    empty: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    has_jsonl, has_pt = os.path.exists(jsonl_path), os.path.exists(pt_path)
    if not (has_jsonl and has_pt):
        if has_jsonl or has_pt:
            print(f"[warn] Only one of {jsonl_path} / {pt_path} exists; starting this split from scratch.")
        return [], empty

    records = load_jsonl(jsonl_path)
    saved = torch.load(pt_path, map_location="cpu", weights_only=True)
    n_states = min((saved[l].shape[0] if l in saved else 0) for l in layers)
    n = min(len(records), n_states)
    if n != len(records) or n != n_states:
        print(f"[warn] Checkpoint had {len(records)} records vs {n_states} state rows; keeping the first {n}.")
    records = records[:n]

    cached_ids = [r["question_id"] for r in records]
    if cached_ids != split_ids[:n]:
        raise RuntimeError(
            f"Cached question order in {jsonl_path} does not match the current data split. "
            "Did data_prep.py change? Delete this split's ref_*.jsonl and states_*.pt and rerun."
        )
    return records, {l: [saved[l][i] for i in range(n)] for l in layers}


def run_split(
    split: str,
    cfg: ExperimentConfig,
    model,
    tokenizer,
    limit: int = 0,
    save_every: int = 100,
) -> None:
    in_path = os.path.join(cfg.data_dir, f"{split}.jsonl")
    out_jsonl = os.path.join(cfg.cache_dir, f"ref_{split}.jsonl")
    out_pt = os.path.join(cfg.cache_dir, f"states_{split}.pt")

    all_rows = load_jsonl(in_path)
    rows = all_rows[:limit] if limit > 0 else all_rows

    # Resume from existing cache if present (validated against the full split order)
    records, states_by_layer = load_checkpoint(
        out_jsonl, out_pt, cfg.candidate_layers, [r["question_id"] for r in all_rows]
    )
    done_ids = {r["question_id"] for r in records}
    if records:
        print(f"[{split}] Resuming from {len(records)} cached items.")

    device = next(model.parameters()).device
    processed_since_save = 0

    for row in tqdm(rows, desc=f"Generating {split}"):
        qid = row["question_id"]
        if qid in done_ids:
            continue

        prompt = format_chat_prompt(tokenizer, cfg.system_prompt, row["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            # 1. Forward pass on prompt to capture final prompt token residual states
            fwd = model(**inputs, output_hidden_states=True, use_cache=False)
            for l in cfg.candidate_layers:
                # hidden_states[0] is embeddings; hidden_states[l + 1] is block l output
                vec = fwd.hidden_states[l + 1][0, -1, :].detach().to(torch.float32).cpu()
                states_by_layer[l].append(vec)

            # 2. Greedy decoding (settings fixed in model.generation_config by load_qwen)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        completion = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip()
        grade = grade_response(completion, row["aliases"])

        records.append({
            "question_id": qid,
            "question": row["question"],
            "primary_answer": row["primary_answer"],
            "aliases": row["aliases"],
            "response": completion,
            "label": grade["label"],
            "probe_positive": grade["probe_positive"],
            "hedged": grade["hedged"],
            "ambiguous": grade["ambiguous"],
        })
        done_ids.add(qid)
        processed_since_save += 1

        if processed_since_save >= save_every:
            save_checkpoint(out_jsonl, out_pt, records, states_by_layer)
            processed_since_save = 0

    save_checkpoint(out_jsonl, out_pt, records, states_by_layer)
    assert all(len(states_by_layer[l]) == len(records) for l in cfg.candidate_layers), "records/states misaligned"

    counts = Counter(r["label"] for r in records)
    n_amb = sum(1 for r in records if r.get("ambiguous"))
    print(f"[{split}] Done ({len(records)} total) | Class counts: {dict(counts)} | ambiguous: {n_amb}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["fit", "dev", "test", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="Cap items per split (e.g. 200 for pilot)")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    cfg.ensure_dirs()
    model, tokenizer, _ = load_qwen(cfg)

    splits = ["fit", "dev", "test"] if args.split == "all" else [args.split]
    for s in splits:
        run_split(s, cfg, model, tokenizer, limit=args.limit)


if __name__ == "__main__":
    main()
