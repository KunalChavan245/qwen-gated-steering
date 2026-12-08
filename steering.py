import argparse
import json
import os
from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from config import ExperimentConfig
from model_utils import format_chat_prompt, load_qwen


class ResidualSteeringHook:
    """
    Context manager that adds (alpha * residual_norm * unit_vector) to the output
    residual stream of a single transformer block at the final prompt token and
    all subsequent generated token positions (requires use_cache=True).
    """

    def __init__(
        self,
        model,
        layer_idx: int,
        unit_vector: torch.Tensor,
        alpha: float,
        residual_norm: float,
    ) -> None:
        self.model = model
        self.layer_idx = layer_idx
        self.unit_vector = unit_vector
        self.alpha = float(alpha)
        self.residual_norm = float(residual_norm)
        self._handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._delta_cache: Optional[torch.Tensor] = None

    def _hook_fn(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output

        if self._delta_cache is None or self._delta_cache.device != hidden.device or self._delta_cache.dtype != hidden.dtype:
            scale = self.alpha * self.residual_norm
            self._delta_cache = (self.unit_vector * scale).to(
                device=hidden.device, dtype=hidden.dtype
            )

        # Clone to avoid in-place autograd/view issues; steer only the last position
        # (final prompt token during prefill, and each new token during cached decoding)
        steered = hidden.clone()
        steered[:, -1, :] = steered[:, -1, :] + self._delta_cache

        if is_tuple:
            return (steered,) + output[1:]
        return steered

    def __enter__(self):
        target_block = self.model.model.layers[self.layer_idx]
        self._handle = target_block.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def generate_steered(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    layer_idx: int,
    unit_vector: torch.Tensor,
    alpha: float,
    residual_norm: float,
) -> str:
    """Runs greedy decoding with the residual steering hook attached."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with ResidualSteeringHook(model, layer_idx, unit_vector, alpha, residual_norm):
        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

    return tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip()


def verify_alpha_zero(
    cfg: ExperimentConfig,
    split: str = "dev",
    n_samples: int = 50,
    layer_idx: int = 18,
) -> None:
    """Verifies that alpha=0.0 reproduces cached unsteered references exactly."""
    ref_path = os.path.join(cfg.cache_dir, f"ref_{split}.jsonl")
    vec_path = os.path.join(cfg.cache_dir, "steering_vectors.pt")

    with open(ref_path, "r", encoding="utf-8") as f:
        rows: List[Dict] = [json.loads(line) for line in f][:n_samples]

    vec_bundle = torch.load(vec_path, map_location="cpu", weights_only=True)
    unit_vec = vec_bundle["abstention"][layer_idx]
    res_norm = vec_bundle["residual_norms"][layer_idx]

    model, tokenizer, _ = load_qwen(cfg)

    mismatches = 0
    for row in tqdm(rows, desc=f"Verifying alpha=0 on {split} (layer {layer_idx})"):
        prompt = format_chat_prompt(tokenizer, cfg.system_prompt, row["question"])
        out = generate_steered(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=cfg.max_new_tokens,
            layer_idx=layer_idx,
            unit_vector=unit_vec,
            alpha=0.0,
            residual_norm=res_norm,
        )
        if out != row["response"]:
            mismatches += 1
            print(f"\nMISMATCH [{row['question_id']}]:")
            print(f"  Ref:     {row['response']!r}")
            print(f"  Alpha=0: {out!r}")

    print(f"\nAlpha=0 Exact Match: {len(rows) - mismatches}/{len(rows)} ({mismatches} mismatches)")
    assert mismatches == 0, "Alpha=0 hook did not reproduce references identically!"

    # Quick sanity check with a non-zero alpha on 3 questions
    print("\n--- Sanity Check: Non-Zero Abstention Steering (alpha=+0.15) ---")
    for row in rows[:3]:
        prompt = format_chat_prompt(tokenizer, cfg.system_prompt, row["question"])
        steered_out = generate_steered(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=cfg.max_new_tokens,
            layer_idx=layer_idx,
            unit_vector=unit_vec,
            alpha=0.15,
            residual_norm=res_norm,
        )
        print(f"Q: {row['question']}")
        print(f"  Ref:     {row['response']}")
        print(f"  Steered: {steered_out}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--layer", type=int, default=18)
    args = parser.parse_args()

    verify_alpha_zero(
        ExperimentConfig(),
        split=args.split,
        n_samples=args.n_samples,
        layer_idx=args.layer,
    )