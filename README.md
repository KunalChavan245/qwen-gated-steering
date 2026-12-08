# When the Detector Is Wrong: Gated Steering vs. Hard Rejection in Qwen2.5-3B-Instruct

This repository implements a controlled comparison of detector-gated activation steering, fixed "I don't know" (IDK) rejection, and abstention-aware prompting for closed-book factual QA on **TriviaQA** (`unfiltered.nocontext`) using **`Qwen/Qwen2.5-3B-Instruct`**.

All GPU steps checkpoint to disk, so an interrupted Google Colab session resumes where it stopped. Cached outputs are checked before reuse: a run on a different GPU/dtype, a changed data split, or changed steering vectors/config is refused or moved aside instead of being mixed in.

## Results (Qwen2.5-3B-Instruct, TriviaQA test, N = 1,000)

**Conclusion.** The correctness detector works: rejecting its flagged questions cuts selective error from 69.9% to 49.0%. Gated activation steering does not: neither the correctness direction nor the abstention direction makes the model abstain at any tested strength (0.1-2.0 x residual norm, layers 9/18/27). The steered policies stay at full coverage and are statistically indistinguishable from doing nothing. Abstention prompting helps only marginally. On this model, a detector plus a fixed "I don't know" beats steering.

### RQ1: error at matched coverage

Operating threshold = median dev detector score (0.284); 526 / 1,000 test questions flagged. Differences are policy error minus hard-rejection error at the same coverage, with 2,000-resample paired bootstrap 95% CIs.

| Policy | Coverage | Selective error | Correct yield | Diff. vs rejection [95% CI] |
| :--- | ---: | ---: | ---: | :--- |
| P1 Unsteered | 1.000 | 0.699 | 0.301 | - |
| P2 Global abstain prompt (`uncertainty_idk`) | 0.963 | 0.680 | 0.308 | - |
| P3 Hard rejection | 0.474 | **0.490** | 0.242 | - |
| P4 Gated prompting | 0.971 | 0.689 | 0.302 | -0.002 [-0.009, +0.006] |
| P5 Gated correctness steering (L9, alpha = -1.0) | 1.000 | 0.698 | 0.302 | -0.001 [-0.010, +0.008] |
| P6 Gated abstention steering (L18, alpha = +0.1) | 1.000 | 0.699 | 0.301 | 0.000 [-0.006, +0.006] |
| Control: matched-norm random vector (L18, alpha = +0.1) | 1.000 | 0.698 | 0.302 | -0.001 [-0.003, 0.000] |

P4-P6 tie with rejection only because they stay at (near) full coverage, where matched rejection means rejecting nothing. They offer no new error-coverage trade-off ([Fig. 1](results/fig1_error_coverage.png)).

### RQ2: when the detector is wrong

Of the 526 flagged questions, 59 (11%) were answered correctly by the unsteered model (natural false alarms) and 467 were wrong.

| Policy | False alarms (n = 59): retained / abstained / changed to wrong | Flagged wrong (n = 467): abstained / fixed / still wrong |
| :--- | :--- | :--- |
| Hard rejection | 0% / 100% / 0% | 100% / 0% / 0% |
| Gated prompting | 88.1% / 0% / 11.9% | 6.2% / 1.7% / 92.1% |
| Correctness steering | 81.4% / 0% / 18.6% | 0% / 2.6% / 97.4% |
| Abstention steering | 91.5% / 0% / 8.5% | 0% / 1.1% / 98.9% |
| Random vector | 100% / 0% / 0% | 0% / 0.2% / 99.8% |

Steering keeps most wrongly flagged correct answers only because it barely changes outputs; it lets 97-99% of flagged wrong answers through. Injected false alarms give the same picture: at 20% (n = 48), correct answers retained are 0% (rejection), 93.8% (prompting), 87.5% (correctness steering), 93.8% (abstention steering) and 100% (random vector). Wilson 95% intervals are in `results/evaluation_summary.json` ([Fig. 2](results/fig2_false_alarms.png), [Fig. 3](results/fig3_synthetic_false_alarms.png)).

### RQ3: the two directions

- Correctness and abstention directions are essentially orthogonal: cosine -0.012 / +0.004 / +0.050 at layers 9 / 18 / 27.
- Mean-over-completion extraction is consistent across four IDK paraphrases (agreement with the combined direction 0.77-0.90); first-token extraction is not (0.36-0.76) because it mostly encodes which word starts the target. The full run uses mean extraction.
- The abstention direction never made the model abstain meaningfully on the pilot sweep with either extraction: at most 6 abstentions per 100 flagged questions, and only at alpha >= 1.0, where sampled outputs were already largely incoherent ([pilot logs](results/pilot/)).
- Correctness steering is the more damaging direction: it turns 18.6% of falsely flagged correct answers wrong versus 8.5% for abstention steering.

### Notes and limitations

- Unsteered accuracy is 30.1% on test versus 36.5% (fit) and 37.4% (dev). Every policy is compared on the same test questions, so the comparison is unaffected.
- The random-vector control runs at P6's alpha (0.1), so it tests only a small push.
- About 3% of TriviaQA answers are multi-part strings and about 1% of questions are time-sensitive; strict alias matching marks some valid paraphrases wrong (e.g. "10" vs "TEN (10m)"). This affects all policies alike. The 150-output blind human audit (`results/human_audit_reviewer.csv`) is pending; its answer key stays local until both reviewers finish.
- Output length on flagged questions is 2.3-2.5 words for every policy, so containment grading does not favor any policy.
- The poster in `docs/poster_earlier_run.pdf` reports an earlier run with different settings (strengths 0-0.20 chosen by utility, where alpha = 0 was selected, so steering was a no-op; balanced-accuracy threshold; 24-token cap; exact-match grading). Its conclusions agree with this run; this run additionally tests nonzero strengths.

### Repository contents for this run

- `results/`: evaluation summary, error-coverage curves table, three figures, blind audit and ambiguous-review files, pilot logs.
- `data/`: the exact fit / dev / test splits used (TriviaQA `unfiltered.nocontext`, pinned revision) and `split_stats.json`.
- `docs/`: project proposal and the poster from the earlier run.

---

## Project Structure

```text
qwen-gated-steering/
├── requirements.txt          # Dependencies (transformers pinned to 4.57.6)
├── config.py                 # Model + dataset revisions, dtype, layers, magnitudes, split sizes, prompt
├── grading.py                # Alias grader: correct / incorrect / abstain / malformed + hedged / ambiguous flags
├── data_prep.py              # Deduplicated TriviaQA fit/dev/test splits + data/split_stats.json
├── model_utils.py            # Loads Qwen at the pinned revision, picks dtype, plain greedy decoding, run manifest
├── generate_references.py    # Greedy reference answers + final-prompt residual states (crash-safe checkpoints)
├── fit_probe_and_vectors.py  # Correctness detector, correctness / abstention / random vectors, diagnostics
├── steering.py               # Residual-stream steering hook + alpha=0 exact-reproduction check
├── metrics.py                # Shared metrics: selective error, exact matched-coverage comparison, bootstrap, Wilson CIs
├── test_metrics.py           # Unit tests for metrics.py
├── run_policies.py           # Dev sweep (selection on the primary endpoint) and frozen test-set policies
├── evaluate.py               # RQ1/RQ2 results, curves table, blind audit files, figures (CPU)
├── data/                     # Fit/dev/test splits used for the reported run
├── cache/                    # References, states, detector, vectors, sweep and test outputs, manifest
├── results/                  # Evaluation summary, curves CSV, audit CSVs, figures, pilot logs
└── docs/                     # Proposal and poster (earlier run)
```

### File Descriptions

| File | Purpose |
| :--- | :--- |
| **`config.py`** | `ExperimentConfig`: model and dataset commit hashes, `dtype` (`auto` = BF16 on A100/L4, FP16 on T4), candidate layers `[9, 18, 27]`, `max_new_tokens=32`, the five `steering_magnitudes`, split sizes `2000/500/1000`, and the shared system prompt. |
| **`grading.py`** | Normalizes text (accents, ASCII + Unicode punctuation, articles) and labels each response. Alias matches are checked first; an abstention phrase plus a guess ("I'm not sure, maybe X") is an attempt. Flags `hedged` and `ambiguous` outputs for human review. `python grading.py` runs 17 tests. |
| **`data_prep.py`** | Loads `mandarjoshi/trivia_qa` at the pinned revision, removes duplicate questions and repeated primary targets, writes reproducible `data/{fit,dev,test}.jsonl` and `data/split_stats.json` (including dev/test alias overlap with fit). |
| **`model_utils.py`** | Loads the model and tokenizer at `model_revision`, chooses the dtype by GPU compute capability, turns off Qwen's shipped `repetition_penalty=1.05` so decoding is plain greedy, and writes/checks `cache/manifest.json` (dtype, GPU, versions, decoding). |
| **`generate_references.py`** | Greedy references and final-prompt residual states for each split. Checkpoints are written atomically; on resume, records and states are trimmed to a common length and checked against the split order. |
| **`fit_probe_and_vectors.py`** | Fits the `StandardScaler + LogisticRegression` detector (layer and C chosen on dev AUROC), computes the correctness direction (wrong − correct), the abstention direction (IDK − factual, teacher-forced; first-token or mean-over-completion, averaged over one or more IDK targets) and a random control. Saves `cache/vector_diagnostics.json` (RQ3 cosines, lexical-confound checks). |
| **`steering.py`** | `ResidualSteeringHook` on `model.model.layers[layer]` at the final prompt token and every generated token; `python steering.py` checks that alpha=0 reproduces the cached references exactly. |
| **`metrics.py`** | One implementation of every metric used for dev selection and test evaluation: hard rejection at every attainable threshold, matched-coverage difference (no extrapolation), paired bootstrap, Wilson intervals. |
| **`run_policies.py`** | `--mode dev-sweep`: runs the three prompt variants and every (layer, alpha) on **flagged** dev questions only, and selects each by the primary endpoint (error difference vs. hard rejection at matched coverage, malformed ≤ 5%). Writes `cache/frozen_config.json` and `cache/dev_sweep_results.json`. `--mode test`: runs the frozen policies and the matched-norm random-vector control on all test questions. |
| **`evaluate.py`** | Checks the test outputs match the current vectors and frozen config, then computes RQ1 (bootstrap at matched coverage), RQ2 natural and synthetic false alarms with Wilson CIs, error-coverage curves on the dev-frozen threshold grid, the stratified-rescue control (200 draws), blind audit files, and 3 figures. |

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
On Colab, **restart the session after installing** so the pinned transformers version is the one loaded.

### 2. Google Colab (recommended)
Run from a Drive folder so `data/`, `cache/` and `results/` survive disconnects:
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/qwen-gated-steering
```
Use **one GPU type for the whole Qwen run**. The manifest stops a run if the GPU, dtype or library versions change.

---

## How to Run

### Option A: Pilot (200 questions)
Checks speed, memory, grading, tokenization and the usable steering range before the full run.

```bash
# 1. Tests (CPU)
python grading.py && python test_metrics.py

# 2. Splits (CPU)
python data_prep.py

# 3. References + residual states for 200 fit and 200 dev questions (GPU)
python generate_references.py --split fit --limit 200
python generate_references.py --split dev --limit 200

# 4. Detector + vectors; four IDK targets with different first tokens (lexical-confound check)
python fit_probe_and_vectors.py --abstention-limit 200 \
  --idk-targets "I don't know." "Unknown." "Sorry, I don't know." "Unsure."

# 5. alpha=0 must reproduce the references exactly
python steering.py --split dev --n-samples 50 --layer 18

# 6. Pilot dev sweep over a wide magnitude grid
python run_policies.py --mode dev-sweep --limit 200 --magnitudes 0.1 0.25 0.5 1.0 2.0
```

### Decide before the full run (write each choice down)

| Decision | Where to look | Where to set it |
| :--- | :--- | :--- |
| GPU type and dtype | `cache/manifest.json`; malformed count in the reference class counts | `config.dtype` |
| Abstention wordings the grader misses | `ambiguous` rows in `cache/ref_dev.jsonl` | `grading.py` patterns, then **freeze** `grading.py` |
| IDK targets and extraction mode | `cache/vector_diagnostics.json` → `abstention.per_layer` | `--idk-targets`, `--extract` |
| Five steering magnitudes | `changed` and `mal(flagged)` columns of the pilot sweep (not `diff`) | `config.steering_magnitudes` |

Record the full Python package versions after the pilot:
```bash
pip freeze | grep -iE "^(torch|transformers|tokenizers|datasets|accelerate|scikit-learn|numpy|safetensors)==" > requirements.lock.txt
```

### Option B: Full experiment (3,500 questions)
Run in order. After a disconnect, re-run the same command; it resumes. The 200 pilot references are reused; the pilot sweep folder is moved aside automatically because the full vectors differ.

```bash
# Step 1: References + residual states for all splits [GPU]
python generate_references.py --split all

# Step 2: Detector + vectors with the choices made in the pilot [GPU]
python fit_probe_and_vectors.py --idk-targets "I don't know." "Unknown." "Sorry, I don't know." "Unsure." --extract mean

# Step 3: alpha=0 reproduction check [GPU]
python steering.py --split dev --n-samples 50 --layer 18

# Step 4: Dev sweep and selection on the primary endpoint [GPU]
python run_policies.py --mode dev-sweep

# Step 5: Frozen policies + random-vector control on the test set [GPU]
python run_policies.py --mode test

# Step 6: Results, audit files and figures [CPU]
python evaluate.py
```

Approximate generation counts: 3,500 references, ~12,000 dev-sweep generations (flagged dev questions only), 4,000 test generations.

---

## Outputs

**`results/`**
* **`evaluation_summary.json`**: P1/P2 metrics; all policies at the operating threshold; RQ1 matched-coverage differences with paired bootstrap 95% CIs (P4, P5, P6, random vector) and the rescue control; RQ2 natural false alarms (retained / abstained / changed to wrong; flagged wrong answers abstained / fixed / still wrong) and synthetic 5/10/20% false alarms, each with counts and Wilson 95% CIs; mean output length on flagged questions; RQ3 vector diagnostics; model revision and test-output fingerprint.
* **`error_coverage_curves.csv`**: coverage, selective error, correct yield, W/N and malformed rate per policy and threshold (the table behind Fig. 1).
* **`human_audit_reviewer.csv`** / **`human_audit_key.csv`**: 150 outputs (references + P4/P5/P6 outputs on flagged questions), shuffled. Reviewers get only the `_reviewer` file (no auto-labels); the key joins on `audit_id`.
* **`ambiguous_review_reviewer.csv`** / **`ambiguous_review_key.csv`**: every grader-flagged ambiguous output that enters the evaluated policies.
* **`fig1_error_coverage.png`**: error-coverage curves for all policies and controls.
* **`fig2_false_alarms.png`**: natural false alarms and what happens to flagged wrong answers.
* **`fig3_synthetic_false_alarms.png`**: synthetic false-alarm stress test with Wilson 95% intervals.

**`cache/`** (useful for the report)
* **`manifest.json`**: model revision, dtype, GPU, versions, decoding settings.
* **`vector_diagnostics.json`**: RQ3 cosine similarities and abstention-direction lexical checks.
* **`dev_sweep_results.json`** / **`frozen_config.json`**: full dev-selection table, the selection rule, and the frozen choices.
* **`data/split_stats.json`**: split sizes, removed duplicates, residual alias overlap.
