# Member C reproduction and output guide

Run PowerShell from the project root.

## Run all nine experiments

```powershell
.\.venv\Scripts\python.exe .\outputs\run_member_c.py
```

Do not launch another copy while the current batch is running. Completed runs are skipped. Interrupted runs with latest-state.pt resume from the last complete epoch; an interruption before epoch one needs a preserved old directory and a fresh run directory.

## Run one experiment

```powershell
.\.venv\Scripts\python.exe .\outputs\run_rank_allocation.py --scheme shallow --seed 42
```

Schemes: shallow, middle, deep. Seeds: 42, 43, 44.
Resume an existing run with the same command plus --resume.

## Output locations

- outputs/rank-{scheme}-seed{seed}/: nine formal training directories.
- results.json: selected epoch, internal validation metrics, relative best_adapter path, runtime and reload verification.
- epoch-N/adapter/: adapter and classifier checkpoint; load with outputs/model-gpt2.
- config.json and source snapshots: exact run configuration and training code.
- training.jsonl, history.json, progress.json: step log, epoch metrics and current progress.
- latest-state.pt: most recently committed full-epoch training state.
- outputs/member-c-results/batch-status.json: batch status.
- outputs/member-c-results/{scheme}-seed{seed}.log: raw execution logs.
- outputs/member-c-results/per-seed.csv: baseline plus completed experimental results.
- outputs/member-c-results/summary.csv: complete three-seed groups, mean and sample standard deviation (ddof=1).
- outputs/member-c-results/differences.csv: per-seed accuracy difference from A baseline, in percentage points.
- outputs/member-c-results/checkpoint-candidates.json: candidate checkpoint paths awaiting team freeze, not an approved freeze record.

The summary tables are generated after each completed run. They describe internal validation. The 872-example final evaluation is pending team configuration/checkpoint freeze. A baseline results are reused and remain identifiable by source paths; hardware differs from A and should be disclosed in the report.

## Inspect progress

```powershell
Get-Content .\outputs\member-c-results\batch-status.json
Get-Content .\outputs\rank-shallow-seed42\progress.json
```

Keep the computer powered, awake, and connected to power during training. Closing the execution host or stopping Python can interrupt the batch.
