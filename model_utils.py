import json
import os

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ExperimentConfig

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def resolve_dtype(cfg: ExperimentConfig) -> torch.dtype:
    """BF16 only on GPUs that run it natively (compute capability >= 8: A100, L4); FP16 on T4."""
    if not torch.cuda.is_available():
        return torch.float32
    major, minor = torch.cuda.get_device_capability()
    if cfg.dtype == "auto":
        return torch.bfloat16 if major >= 8 else torch.float16
    dtype = _DTYPES[cfg.dtype]
    if dtype == torch.bfloat16 and major < 8:
        raise RuntimeError(
            f"config.dtype='bfloat16' but {torch.cuda.get_device_name()} (sm_{major}{minor}) "
            "only emulates BF16 (slow). Switch GPU or set dtype='float16' and regenerate cache/."
        )
    return dtype


def check_manifest(cfg: ExperimentConfig, settings: dict) -> None:
    """First run writes cache/manifest.json; every later run must match it exactly."""
    path = os.path.join(cfg.cache_dir, "manifest.json")
    os.makedirs(cfg.cache_dir, exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
        print(f"Wrote run manifest to {path}: {settings}")
        return

    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    diffs = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
    if not diffs:
        return
    msg = "\n".join(f"  {k}: cached={a!r}  now={b!r}" for k, (a, b) in diffs.items())
    if os.environ.get("ALLOW_MANIFEST_MISMATCH") == "1":
        print(f"WARNING: run settings differ from {path} (override set):\n{msg}")
        return
    raise RuntimeError(
        f"Run settings differ from {path}; new outputs would not be comparable to cached ones:\n{msg}\n"
        "Get the same GPU type, or delete cache/ and regenerate. "
        "(Override with ALLOW_MANIFEST_MISMATCH=1 only after steering.py's alpha=0 check passes.)"
    )


def load_qwen(cfg: ExperimentConfig):
    assert "PASTE" not in cfg.model_revision, "Set model_revision in config.py"
    dtype = resolve_dtype(cfg)
    print(f"Loading {cfg.model_id} in {dtype}...")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        revision=cfg.model_revision,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    assert max(cfg.candidate_layers) < n_layers, f"Layers {cfg.candidate_layers} invalid for {n_layers}-layer model"

    # Plain greedy decoding for every generate() call. Qwen's shipped generation_config
    # carries repetition_penalty=1.05, which HF applies even when do_sample=False.
    gc = model.generation_config
    print("Shipped generation_config:", {k: getattr(gc, k, None) for k in
          ("do_sample", "repetition_penalty", "temperature", "top_p", "top_k", "eos_token_id")})
    gc.do_sample = False
    gc.repetition_penalty = 1.0
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    gc.max_new_tokens = cfg.max_new_tokens
    gc.pad_token_id = tokenizer.pad_token_id

    check_manifest(cfg, {
        "model_id": cfg.model_id,
        "model_revision": cfg.model_revision,
        "dtype": str(dtype).replace("torch.", ""),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attn_implementation": getattr(model.config, "_attn_implementation", "unknown"),
        "decoding": {"do_sample": gc.do_sample, "repetition_penalty": gc.repetition_penalty,
                     "max_new_tokens": gc.max_new_tokens, "eos_token_id": gc.eos_token_id},
    })
    print(f"{cfg.model_id}@{cfg.model_revision[:8]} | {n_layers} layers | {dtype}")
    return model, tokenizer, dtype


def format_chat_prompt(tokenizer, system_prompt: str, question: str) -> str:
    """Applies Qwen's official chat template with the shared closed-book QA instruction."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
