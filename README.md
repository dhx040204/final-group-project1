# Fixed-Budget LoRA Rank Allocation Across Transformer Depth

This repository contains the code, fixed data splits, experiment records, figures, and audit artifacts for the DASE7506 group project **“LoRA Rank Allocation Under a Fixed Trainable-Parameter Budget.”**

We compare uniform, shallow-focused, middle-focused, and deep-focused LoRA rank allocations on GPT-2 Small for SST-2 classification. All four schemes have **591,360 trainable parameters**, use seeds **42, 43, and 44**, and share the same optimization and checkpoint-selection protocol.

> **Reproduction status of this organized upload:** A’s three complete baseline runs, B’s implementation and audits, and C’s published tables, predictions, figures, freeze records, and final-evaluation audits are included. C’s nine full training directories and selected adapters are **not yet included**, and the uploaded materials did not contain `outputs/run_member_c.py` or `outputs/summarize_member_c.py`. Therefore, this snapshot must not be described as containing all 12 checkpoints or as supporting an immediate rerun of the frozen final evaluation. See [Completing the repository](#completing-the-repository).

## Main findings

Internal validation is used for checkpoint selection. The retained final-evaluation split is the official 872-example SST-2 validation set; it is **not** the hidden SST-2 test set.

| Scheme | Blocks 1–4 | Blocks 5–8 | Blocks 9–12 | Internal-validation Accuracy | Final Accuracy |
|---|---:|---:|---:|---:|---:|
| uniform | 4 | 4 | 4 | 91.9624% ± 0.0702 pp | 91.7431% ± 0.4135 pp |
| shallow | 8 | 2 | 2 | **92.1158% ± 0.1029 pp** | 91.4373% ± 0.2387 pp |
| middle | 2 | 8 | 2 | 91.9921% ± 0.2016 pp | 91.4373% ± 0.4774 pp |
| deep | 2 | 2 | 8 | 91.9277% ± 0.3151 pp | **91.9343% ± 0.5297 pp** |

Values are means ± sample standard deviations across three seeds (`ddof=1`), not confidence intervals. Shallow-focused allocation has the highest internal-validation mean, whereas deep-focused allocation has the highest final-evaluation mean. The reversed rankings do not establish statistical significance or a generally superior allocation.

Unrounded results and per-seed values are in:

- `outputs/member-c-results/per-seed.csv`
- `outputs/member-c-results/summary-display.csv`
- `outputs/member-c-results/differences.csv`
- `outputs/member-c-results/final-evaluation/per-seed.csv`
- `outputs/member-c-results/final-evaluation/summary.csv`
- `outputs/member-c-results/final-evaluation/differences.csv`

## Repository layout

```text
.
├── README.md
├── TEAM_TASKS.md
├── setup_environment.ps1
├── verify_handoff.py
├── checksums.json                 # SHA-256 manifest for this organized snapshot
├── docs/handoffs/                 # Original member B/C handoff and run documentation
├── outputs/
│   ├── requirements-lock.txt      # Locked training environment
│   ├── requirements-figures.txt   # Plot-only Matplotlib version
│   ├── prepare_model_data.py      # Pinned model/data acquisition and split construction
│   ├── run_baseline_full.py       # One uniform-rank baseline run
│   ├── run_baseline_repeats.py    # Baseline audit and three-seed summary
│   ├── rank_allocation.py         # Layer-wise LoRA configuration and audits
│   ├── run_rank_allocation.py     # One rank-allocation training run
│   ├── rank_configs/              # Twelve ranks for each allocation scheme
│   ├── rank_checks/               # Parameter-budget and short-run checks
│   ├── plot_member_c.py           # Internal-validation figures
│   ├── plot_member_c_final.py     # Final-evaluation figure
│   ├── prepare_member_c_freeze.py # Historical freeze-proposal generator
│   ├── evaluate_member_c_final.py # Hash-gated evaluation of frozen checkpoints
│   ├── baseline-full-seed{42,43,44}/
│   ├── sst2-fixed/                # Fixed Arrow datasets and split indices
│   └── member-c-results/          # Tables, predictions, figures, logs, freeze and audits
└── work/
    ├── member-c-acceptance/       # Archived acceptance evidence and helper scripts
    └── member-c-partial-evidence/ # Partial deep-seed42 JSON evidence; not a checkpoint
```

The helper scripts under `work/member-c-acceptance/` are acceptance artifacts, not the primary reproduction entry points. The original handoffs are preserved under `docs/handoffs/`; their historical claims describe the complete experiment archive, not the completeness of this lightweight snapshot.

## 1. Environment

The locked training environment is Windows x64, CPython 3.14.3, CUDA-enabled PyTorch, and BF16-capable NVIDIA hardware. Important versions include:

| Component | Version |
|---|---|
| Python | 3.14.3 |
| PyTorch | 2.12.0.dev20260408+cu128 |
| Transformers | 5.24.0 |
| PEFT | 0.22.0 |
| Datasets | 5.2.0 |
| Accelerate | 1.16.0 |
| NumPy | 2.5.5 |
| scikit-learn | 1.9.1 |
| Matplotlib, figures only | 3.10.0 |

See `outputs/requirements-lock.txt` for the complete locked dependency list. From PowerShell at the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_environment.ps1
```

The script installs the pinned Windows CPython 3.14 PyTorch wheel from the official PyTorch repository and then installs the remaining locked dependencies. On another operating system or Python version, use a compatible PyTorch build and record the environment difference; exact numerical agreement is not guaranteed across hardware or library versions.

To verify the environment without running training:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .\outputs\verify_baseline_dependencies.py
```

## 2. Base model and fixed data

### Download the pinned base model

The approximately 500 MB GPT-2 base weights are intentionally not stored in Git. Download the exact revision before training, inference, or frozen evaluation:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', revision='607a30d783dfa663caf39e06633721c8d4cfcd7e', local_dir='outputs/model-gpt2', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'])"
```

`outputs/model-gpt2/` is ignored by Git to avoid committing the large base-model file. Do not substitute a different GPT-2 revision.

### Use the included fixed splits

The repository includes `outputs/sst2-fixed/` and `outputs/sst2-split-indices.json`:

| Split | Examples | Purpose |
|---|---:|---|
| train | 60,543 | Training only |
| validation | 6,735 | Internal validation and checkpoint selection |
| final_eval | 872 | Retained final evaluation after freezing |

The source is `nyu-mll/glue`, configuration `sst2`, revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`. Starting from 67,349 official training examples, a stratified 10% internal-validation split uses `random_state=42`; 71 training rows whose text exactly matches internal-validation text are removed. The official validation set is retained as `final_eval`.

No split regeneration is needed for normal reproduction. To audit the construction procedure, run the following **in a separate copy of the repository**, because it writes to the fixed asset paths:

```powershell
.\.venv\Scripts\python.exe .\outputs\prepare_model_data.py
```

Do not regenerate or modify assets before running the original hash-gated frozen evaluation.

## 3. Fixed parameter budget and training protocol

Each of the 12 Transformer blocks adapts `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, and `mlp.c_proj`, giving 48 adapted modules. Each block contributes `12,288 × rank` LoRA parameters. Every scheme has block ranks summing to 48:

- LoRA parameters: 589,824.
- Trainable classifier parameters: 1,536.
- Total trainable parameters: 591,360.
- Per-layer `alpha = rank`, so `alpha/r = 1`.

Shared settings: batch size 8, gradient accumulation 1, three epochs, 22,704 optimizer updates, AdamW, learning rate `2e-4`, weight decay 0.01, gradient clipping 1.0, 1,363 warmup steps (6%), then linear decay, LoRA dropout 0.05, CUDA BF16 training, and FP32 validation/evaluation. Text uses `max_length=128`, right-side dynamic padding to a multiple of 8, and EOS as PAD.

Checkpoint selection uses internal validation only: highest Accuracy, then lowest loss, then earliest epoch. All 12 archived runs selected epoch 3.

## 4. Verify the included artifacts

After installing the environment and downloading the base model:

```powershell
.\.venv\Scripts\python.exe .\verify_handoff.py
.\.venv\Scripts\python.exe .\outputs\run_baseline_repeats.py --audit-only
```

The first command checks this snapshot’s SHA-256 manifest, Python syntax, core dependency versions, fixed splits and indices, A’s three baseline logs and metrics, and eight-sample prediction agreement for each selected baseline checkpoint. It uses internal-validation samples, not the retained final-evaluation split.

To run B’s real-model parameter and update check with two fixed training examples:

```powershell
.\.venv\Scripts\python.exe .\outputs\check_rank_allocation.py --device cuda --assets outputs --baseline-audit outputs/baseline-full-seed42/parameter-audit.json --output outputs/rank-check-local
```

Use a new output name if `outputs/rank-check-local` already exists. An offline synthetic-module check is also available by omitting `--assets outputs`; see `docs/handoffs/member_b_handoff/MEMBER_B_HANDOFF.md`.

## 5. Training

### Uniform baseline

A’s complete seed 42/43/44 runs are already included. To retrain without overwriting them, use new output names:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_baseline_full.py --seed 42 --output rerun-uniform-seed42
.\.venv\Scripts\python.exe .\outputs\run_baseline_full.py --seed 43 --output rerun-uniform-seed43
.\.venv\Scripts\python.exe .\outputs\run_baseline_full.py --seed 44 --output rerun-uniform-seed44
```

Resume a run that has saved at least one complete epoch:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_baseline_full.py --seed 43 --output rerun-uniform-seed43 --resume
```

### Shallow, middle, and deep allocations

Run one experiment:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42
```

The default output is `outputs/rank-shallow-seed42/`. To generate all nine original run directories in a clean workspace where they do not already exist:

```powershell
foreach ($scheme in 'shallow','middle','deep') {
    foreach ($seed in 42,43,44) {
        .\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme $scheme --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $scheme, seed=$seed" }
    }
}
```

For an independent retrain that preserves existing formal runs, add a new output name, for example:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42 --output rerun-shallow-seed42
```

Resume an existing run from its latest complete epoch:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42 --resume
```

Custom rerun directories are not automatically incorporated into C’s original summary paths. The original sequential wrapper was `outputs/run_member_c.py`; it must be restored from the complete C archive before using that wrapper.

## 6. Summary tables and figures

### Published tables

The included CSV files are the authoritative published summaries and can be read without GPU inference. C’s original internal-validation recomputation entry point is:

```powershell
.\.venv\Scripts\python.exe .\outputs\summarize_member_c.py
```

**This script is not present in the current lightweight upload.** Restore it from the complete C archive before running the command. It also requires the 12 formal run directories and their original result files.

### Figures

The original figure environment was Python 3.13.5 with Matplotlib 3.10.0, separate from the locked training environment. One way to create a separate Windows plotting environment is:

```powershell
python -m venv .venv-figures
.\.venv-figures\Scripts\python.exe -m pip install -r .\outputs\requirements-figures.txt
```

After restoring all nine formal C run directories and their `history.json`, `results.json`, and `training.jsonl` files:

```powershell
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c.py
```

The final comparison figure uses only the included final summary and evaluation record, so it can be regenerated directly:

```powershell
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c_final.py
```

Figures are exported as PNG, PDF, and SVG. Error bars are three-seed sample standard deviations, not confidence intervals.

## 7. Frozen final evaluation

The published final-evaluation predictions, metrics, summary tables, figure, and completion audit are already included in `outputs/member-c-results/final-evaluation/`. Reading these files does not require the missing training checkpoints.

To **rerun inference**, the original `outputs/evaluate_member_c_final.py` first verifies every model, data, configuration, code, and checkpoint file hash in `outputs/member-c-results/freeze/freeze-manifest.json`. It requires:

1. The pinned base model in `outputs/model-gpt2/`.
2. All 12 selected epoch-3 adapters and their associated files.
3. All configuration/code files listed in the freeze manifest.
4. The original tokenization cache files listed in the freeze manifest.
5. A CUDA device and the locked evaluation environment.

The script intentionally refuses to overwrite an existing `final-evaluation/` directory. To preserve the published record and create a fresh evaluation in a disposable working copy:

```powershell
Move-Item .\outputs\member-c-results\final-evaluation .\outputs\member-c-results\final-evaluation-published
.\.venv\Scripts\python.exe .\outputs\evaluate_member_c_final.py
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c_final.py
```

Do not delete the published evaluation record. Do not run `prepare_member_c_freeze.py` over the approved freeze: it is a historical proposal generator, not a command for changing an already frozen experiment. Any new settings or further tuning after final evaluation must be documented as additional use of that evaluation set.

## 8. Completing the repository

Before stating that the public repository contains complete source, configurations, checkpoints, and one-command final-evaluation reproduction, restore the following from the original full C experiment archive (the approximately 617 MB package):

### Required: nine complete C run directories

```text
outputs/rank-shallow-seed42/
outputs/rank-shallow-seed43/
outputs/rank-shallow-seed44/
outputs/rank-middle-seed42/
outputs/rank-middle-seed43/
outputs/rank-middle-seed44/
outputs/rank-deep-seed42/
outputs/rank-deep-seed43/
outputs/rank-deep-seed44/
```

Copy the complete directories rather than adapters alone. The freeze manifest binds each run’s configuration, result/history files, parameter audits, code snapshots, and every file in the selected adapter directory. For checkpoint selection and final evaluation, the selected adapter is `epoch-3/adapter/` for all nine runs. Full run directories also provide the logs and predictions required by the summary, audit, and plotting scripts. `latest-state.pt` is needed for interruption/resume support, though not for inference alone.

The files in `work/member-c-partial-evidence/rank-deep-seed42/` are only supplemental JSON evidence. They are not a substitute for `outputs/rank-deep-seed42/` and contain no adapter weights.

### Required: original C orchestration and summary scripts

```text
outputs/run_member_c.py
outputs/summarize_member_c.py
```

The single-run training entry point is already included; the two files above are still needed to match the original documented workflow.

### Required for the original hash-gated final-evaluation rerun

Restore the cache files listed in `freeze-manifest.json` under:

```text
outputs/sst2-fixed/train/cache-*.arrow
outputs/sst2-fixed/validation/cache-*.arrow
```

There are 19 such cache records in the frozen manifest. The raw fixed datasets are already included, but the original evaluation script checks these derived files before inference. Do not edit the frozen manifest to bypass missing inputs.

The GPT-2 base model can be obtained with the pinned download command above rather than committed to Git.

After restoring files, verify their paths and SHA-256 values against:

```text
outputs/member-c-results/freeze/freeze-manifest.json
outputs/member-c-results/freeze/checkpoint-list.csv
```

Then regenerate this snapshot’s root `checksums.json` or remove its outdated entries before using `verify_handoff.py` for whole-snapshot integrity checks.

### Privacy review for archived evidence

Original logs, dependency exports, and adapter metadata retain some Windows user-profile paths from the machines used for the experiments. They are archived evidence, not paths that new users must reproduce. Some of these files are hash-bound by the frozen manifest, so they have been preserved byte-for-byte. Review them before making the repository public; if redaction is necessary, keep the original evidence privately and create an explicitly new public manifest rather than silently modifying the frozen record.

## 9. Efficiency and limitations

A’s uniform baselines were trained on an RTX 5060 Laptop GPU; C’s shallow/middle/deep runs used an RTX 5080 Laptop GPU. Cross-device wall-clock differences must not be interpreted as allocation speed advantages. On the RTX 5080, average recorded times for shallow, middle, and deep were approximately 13.81, 13.60, and 13.41 minutes, respectively; peak allocated memory was approximately 1,226 MiB. See `outputs/member-c-results/efficiency.csv` and `efficiency-notes.txt` for the exact timing scope and caveats.

The study covers one model–task pair, three seeds, static three-group depth allocation, and one training configuration. Exact-text deduplication does not remove all phrase-level or semantic overlap within SST-2. Small observed differences should not be presented as statistically significant or universally generalizable.

## Contributions

| Member | Contribution |
|---|---|
| Yu Yue (A) | Environment, fixed data splits, and three-seed uniform-rank baselines |
| Zhang Yimai (B) | Shallow/middle/deep rank implementations, parameter-budget audits, and short-run checks |
| Zeng Junchao (C) | Nine controlled training runs, result aggregation, unified final evaluation, and figures |
| Ma Yingyue (D) | Introduction, related work, method, and references |
| Deng Hanxi (E) | Experiments/results, discussion/limitations, conclusion, integration, and formatting |

See `TEAM_TASKS.md` and the original handoffs for detailed interfaces and archived evidence.
