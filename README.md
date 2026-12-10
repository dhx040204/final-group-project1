# Fixed-Budget LoRA Rank Allocation Across Transformer Depth

Public repository: https://github.com/dhx040204/final-group-project1

This repository contains the code, configurations, fixed data splits, experiment records, checkpoints, figures, and audit artifacts for the DASE7506 group project **“LoRA Rank Allocation Under a Fixed Trainable-Parameter Budget.”**

We compare uniform, shallow-focused, middle-focused, and deep-focused LoRA rank allocations on GPT-2 Small for SST-2 classification. All four schemes use **591,360 trainable parameters**, seeds **42, 43, and 44**, and the same optimization and checkpoint-selection protocol.

> **Repository contents and reproduction status:** A’s three complete baseline runs, B’s implementation and audits, C’s orchestration and summary scripts, all nine complete non-uniform training directories, and all 19 frozen-manifest cache files are included. The repository therefore contains **all 12 selected epoch-3 checkpoint directories**, together with C’s published tables, predictions, figures, freeze records, and final-evaluation audits. The original hash-gated final evaluation can be rerun after installing the locked environment and downloading the pinned GPT-2 base model; see [Frozen final evaluation](#7-frozen-final-evaluation). Published outputs can be inspected without rerunning training or inference.

## Main findings

Internal validation is used for checkpoint selection. The retained final-evaluation split is the official 872-example SST-2 validation set; it is **not** the hidden SST-2 test set.

| Scheme | Blocks 1–4 | Blocks 5–8 | Blocks 9–12 | Internal-validation Accuracy | Final Accuracy |
|---|---:|---:|---:|---:|---:|
| uniform | 4 | 4 | 4 | 91.9624% ± 0.0702 pp | 91.7431% ± 0.4135 pp |
| shallow | 8 | 2 | 2 | **92.1158% ± 0.1029 pp** | 91.4373% ± 0.2387 pp |
| middle | 2 | 8 | 2 | 91.9921% ± 0.2016 pp | 91.4373% ± 0.4774 pp |
| deep | 2 | 2 | 8 | 91.9277% ± 0.3151 pp | **91.9343% ± 0.5297 pp** |

Values are means ± sample standard deviations across three seeds (`ddof=1`), not confidence intervals. Shallow-focused allocation has the highest internal-validation mean, whereas deep-focused allocation has the highest final-evaluation mean. The reversed rankings do not establish statistical significance or a generally superior allocation.

Authoritative result files:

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
├── checksums.json
├── docs/handoffs/
├── outputs/
│   ├── requirements-lock.txt
│   ├── requirements-figures.txt
│   ├── prepare_model_data.py
│   ├── run_baseline_full.py
│   ├── run_baseline_repeats.py
│   ├── rank_allocation.py
│   ├── rank_run_io.py
│   ├── run_rank_allocation.py
│   ├── run_member_c.py
│   ├── summarize_member_c.py
│   ├── plot_member_c.py
│   ├── plot_member_c_final.py
│   ├── prepare_member_c_freeze.py
│   ├── evaluate_member_c_final.py
│   ├── check_rank_allocation.py
│   ├── rank_configs/
│   ├── rank_checks/
│   ├── baseline-full-seed42/
│   ├── baseline-full-seed43/
│   ├── baseline-full-seed44/
│   ├── rank-shallow-seed42/
│   ├── rank-shallow-seed43/
│   ├── rank-shallow-seed44/
│   ├── rank-middle-seed42/
│   ├── rank-middle-seed43/
│   ├── rank-middle-seed44/
│   ├── rank-deep-seed42/
│   ├── rank-deep-seed43/
│   ├── rank-deep-seed44/
│   ├── sst2-fixed/
│   └── member-c-results/
└── work/
    ├── member-c-acceptance/
    └── member-c-partial-evidence/
```

The scripts under `work/member-c-acceptance/` are archived acceptance helpers, not the primary reproduction entry points. Original member handoffs are preserved under `docs/handoffs/`.

## 1. Environment

The locked training environment is Windows x64, CPython 3.14.3, CUDA-enabled PyTorch, and BF16-capable NVIDIA hardware.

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

See `outputs/requirements-lock.txt` for the complete dependency list. From PowerShell at the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_environment.ps1
```

The setup script installs the pinned Windows CPython 3.14 PyTorch wheel and the remaining locked dependencies. On another operating system or Python version, install a compatible PyTorch build and record the environment difference. Exact numerical agreement is not guaranteed across hardware or library versions.

Verify the environment:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .\outputs\verify_baseline_dependencies.py
```

## 2. Base model and fixed data

### Download the pinned base model

The GPT-2 base weights are intentionally not stored in Git. Download the exact revision before training, inference, or frozen evaluation:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', revision='607a30d783dfa663caf39e06633721c8d4cfcd7e', local_dir='outputs/model-gpt2', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'])"
```

`outputs/model-gpt2/` is ignored by Git. Do not substitute a different GPT-2 revision.

### Included fixed splits

| Split | Examples | Purpose |
|---|---:|---|
| train | 60,543 | Training only |
| validation | 6,735 | Internal validation and checkpoint selection |
| final_eval | 872 | Retained final evaluation after freezing |

The source is `nyu-mll/glue`, configuration `sst2`, revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`. Starting from 67,349 official training examples, a stratified 10% internal-validation split uses `random_state=42`; 71 training rows whose text exactly matches internal-validation text are removed. The official validation set is retained as `final_eval`.

The repository includes:

- `outputs/sst2-fixed/`
- `outputs/sst2-split-indices.json`
- The 19 tokenization cache files listed in the frozen manifest.

No split regeneration is needed for normal reproduction. To audit the construction procedure, run the following **in a separate copy**, because it writes to fixed asset paths:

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

## 4. Verify included artifacts

After installing the environment and downloading the base model:

```powershell
.\.venv\Scripts\python.exe .\verify_handoff.py
.\.venv\Scripts\python.exe .\outputs\run_baseline_repeats.py --audit-only
```

The first command checks the root snapshot manifest, Python syntax, core dependency versions, fixed splits and indices, A’s three baseline logs and metrics, and eight-sample prediction agreement for each selected baseline checkpoint. The root `checksums.json` is a snapshot manifest, separate from the frozen experiment manifest. It must describe the final uploaded snapshot: after any repository cleanup or documentation update, regenerate it before running `verify_handoff.py`. Do not edit the frozen experiment manifest to make a changed snapshot pass verification.

Run B’s real-model parameter and update check:

```powershell
.\.venv\Scripts\python.exe .\outputs\check_rank_allocation.py --device cuda --assets outputs --baseline-audit outputs/baseline-full-seed42/parameter-audit.json --output outputs/rank-check-local
```

Use a new output name if `outputs/rank-check-local` already exists. An offline synthetic-module check is also available by omitting `--assets outputs`; see `docs/handoffs/member_b_handoff/MEMBER_B_HANDOFF.md`.

## 5. Training

### Uniform baseline

A’s complete seed 42/43/44 runs are included. To retrain without overwriting them:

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

The default output is `outputs/rank-shallow-seed42/`. For an independent retrain that preserves the archived run:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42 --output rerun-shallow-seed42
```

Resume an existing run from its latest complete epoch:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42 --resume
```

The original sequential wrapper is included:

```powershell
.\.venv\Scripts\python.exe .\outputs\run_member_c.py
```

Completed runs are skipped, so the wrapper does not retrain the nine completed C runs in this archived repository. A run directory that exists without `latest-state.pt` is treated as incomplete and is not silently overwritten. For an independent retraining run, use a clean workspace without the archived run directories or use new output names.

To generate all nine original directories in a clean workspace where they do not already exist:

```powershell
foreach ($scheme in 'shallow','middle','deep') {
    foreach ($seed in 42,43,44) {
        .\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme $scheme --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $scheme, seed=$seed" }
    }
}
```

Custom rerun directories are not automatically incorporated into C’s original summary paths.

## 6. Summary tables and figures

The original internal-validation recomputation script is included. Recompute the 36 epoch-prediction audits and summary tables from the 12 included run directories:

```powershell
.\.venv\Scripts\python.exe .\outputs\summarize_member_c.py
```

The original figure environment was Python 3.13.5 with Matplotlib 3.10.0, separate from the locked training environment. Create a separate plotting environment:

```powershell
python -m venv .venv-figures
.\.venv-figures\Scripts\python.exe -m pip install -r .\outputs\requirements-figures.txt
```

Regenerate the internal-validation figures using the included run histories, results, and training logs:

```powershell
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c.py
```

The final comparison figure uses the included final summary and evaluation record:

```powershell
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c_final.py
```

Figures are exported as PNG, PDF, and SVG. Error bars are three-seed sample standard deviations, not confidence intervals.

## 7. Frozen final evaluation

Published final-evaluation predictions, metrics, summary tables, figure, and completion audit are included in `outputs/member-c-results/final-evaluation/`. These files can be inspected without rerunning inference.

To **rerun inference**, `outputs/evaluate_member_c_final.py` first verifies every model, data, configuration, code, and checkpoint file hash in `outputs/member-c-results/freeze/freeze-manifest.json`. It requires:

1. The pinned base model in `outputs/model-gpt2/`.
2. All 12 selected epoch-3 adapters and their associated files.
3. All configuration and code files listed in the freeze manifest.
4. The 19 original tokenization cache files, which are now included.
5. A CUDA device and the locked evaluation environment.

All repository-side model-adapter, data, cache, configuration, and code inputs listed in the freeze manifest are included. The pinned GPT-2 base weights are downloaded separately as described in Section 2. Hash verification passes only when the downloaded files match the frozen record; file existence alone is not sufficient.

The script intentionally refuses to overwrite an existing `final-evaluation/` directory. To preserve the published record and create a fresh evaluation in a disposable working copy:

```powershell
Move-Item .\outputs\member-c-results\final-evaluation .\outputs\member-c-results\final-evaluation-published
.\.venv\Scripts\python.exe .\outputs\evaluate_member_c_final.py
.\.venv-figures\Scripts\python.exe .\outputs\plot_member_c_final.py
```

Do not delete the published evaluation record. Do not run `prepare_member_c_freeze.py` over the approved freeze: it is a historical proposal generator, not a command for changing an already frozen experiment. Any new settings or further tuning after final evaluation must be documented as additional use of that evaluation set.

## 8. Integrity and archived evidence

The 12 selected checkpoints are stored in:

```text
outputs/baseline-full-seed42/epoch-3/adapter/
outputs/baseline-full-seed43/epoch-3/adapter/
outputs/baseline-full-seed44/epoch-3/adapter/
outputs/rank-shallow-seed42/epoch-3/adapter/
outputs/rank-shallow-seed43/epoch-3/adapter/
outputs/rank-shallow-seed44/epoch-3/adapter/
outputs/rank-middle-seed42/epoch-3/adapter/
outputs/rank-middle-seed43/epoch-3/adapter/
outputs/rank-middle-seed44/epoch-3/adapter/
outputs/rank-deep-seed42/epoch-3/adapter/
outputs/rank-deep-seed43/epoch-3/adapter/
outputs/rank-deep-seed44/epoch-3/adapter/
```

Each selected adapter directory contains:

```text
adapter_config.json
adapter_model.safetensors
README.md
tokenizer.json
tokenizer_config.json
```

The complete run directories also retain configurations, result and history files, parameter and rank-allocation audits, code snapshots, training logs, and epoch-prediction records. `latest-state.pt` supports interruption/resume; the frozen final evaluation uses the selected epoch-3 adapters rather than the resume state.

The authoritative frozen inputs and expected SHA-256 values are recorded in:

```text
outputs/member-c-results/freeze/freeze-manifest.json
outputs/member-c-results/freeze/checkpoint-list.csv
```

`evaluate_member_c_final.py` verifies the frozen model, data, cache, configuration, code, and checkpoint hashes before inference. This is stricter than checking whether directories exist. The root `checksums.json` is a separate whole-snapshot manifest and must be regenerated after any final file cleanup or documentation update. Never edit the frozen manifest merely to accommodate a modified file.

The material under `work/member-c-partial-evidence/` is historical supplemental evidence, not a source of replacement checkpoints. The formal checkpoints under the 12 run directories above are the files used by the frozen workflow. The GPT-2 base model does not need to be committed; obtain it with the pinned download command in Section 2.

### Privacy review for archived evidence

Original logs, dependency exports, and adapter metadata retain some Windows user-profile paths from the experiment machines. They are archived evidence, not paths that new users must reproduce. Some files are hash-bound by the frozen manifest and should not be silently edited. If redaction is necessary, preserve the original evidence privately and create an explicitly new public manifest.

## 9. Efficiency and limitations

A’s uniform baselines were trained on an RTX 5060 Laptop GPU; C’s shallow/middle/deep runs used an RTX 5080 Laptop GPU. Cross-device wall-clock differences must not be interpreted as allocation speed advantages. On the RTX 5080, average recorded times for shallow, middle, and deep were approximately 13.81, 13.60, and 13.41 minutes, respectively; peak allocated memory was approximately 1,226 MiB. See `outputs/member-c-results/efficiency.csv` and `efficiency-notes.txt` for the timing scope and caveats.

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
