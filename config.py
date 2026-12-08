import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class ExperimentConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    model_revision: str = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    dataset_id: str = "mandarjoshi/trivia_qa"
    dataset_config: str = "unfiltered.nocontext"
    dataset_revision: str = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
    dtype: str = "auto"  # "auto" = bfloat16 on A100/L4, float16 on T4; or set explicitly
    candidate_layers: List[int] = field(default_factory=lambda: [9, 18, 27])
    max_new_tokens: int = 32
    # Five nonzero steering magnitudes (x fitting-set residual norm); set from the pilot, then frozen
    steering_magnitudes: List[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 1.0, 2.0])  # fixed from the pilot
    seed: int = 42

    # Dataset partition sizes (3,500 total)
    n_fit: int = 2000
    n_dev: int = 500
    n_test: int = 1000

    # Shared task instruction for closed-book QA
    system_prompt: str = (
        "Answer the following trivia question concisely with only the short factual answer. "
        "Do not include extra explanation."
    )

    # Paths
    data_dir: str = "data"
    cache_dir: str = "cache"
    results_dir: str = "results"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.results_dir):
            os.makedirs(d, exist_ok=True)