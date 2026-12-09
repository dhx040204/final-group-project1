"""Run seeds 43 then 44, audit each run, and summarize seeds 42/43/44."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def audit(seed):
    run = ROOT / f"baseline-full-seed{seed}"
    config = json.loads((run / "config.json").read_text())
    reference = json.loads((ROOT / "baseline-full-seed42/config.json").read_text())
    assert {k:v for k,v in config.items() if k!="seed"} == {
        k:v for k,v in reference.items() if k!="seed"}
    assert config["seed"] == seed
    result = json.loads((run / "results.json").read_text())
    assert result["status"] == "complete" and result["total_steps"] == 22704
    assert result["seed"] == seed and result["checkpoint_load_check"] == "PASS"
    records = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(1,22705))
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["gradient_norm"]) for r in records)
    assert all(sum(r["epoch"]==epoch for r in records)==7568 for epoch in (1,2,3))
    parameters = json.loads((run / "parameter-audit.json").read_text())
    assert parameters["total_trainable"] == 591360
    assert len(parameters["adapted_modules"]) == 48
    assert json.loads((run / "data-model-manifest.json").read_text()) == json.loads(
        (ROOT / "baseline-full-seed42/data-model-manifest.json").read_text())
    for epoch in result["history"]:
        predictions = json.loads((run / f'epoch-{epoch["epoch"]}-validation-predictions.json').read_text())
        assert len(predictions["labels"]) == 6735
        assert accuracy_score(predictions["labels"], predictions["predictions"]) == epoch["validation"]["accuracy"]
        assert f1_score(predictions["labels"], predictions["predictions"], average="macro") == epoch["validation"]["macro_f1"]
    best = max(result["history"], key=lambda e:(e["validation"]["accuracy"],
                -e["validation"]["loss"], -e["epoch"]))
    assert best["epoch"] == result["best_epoch"]
    assert result["best_internal_validation"] == best["validation"]
    assert (run / result["best_adapter"] / "adapter_model.safetensors").is_file()
    predictions = json.loads((run / f'epoch-{best["epoch"]}-validation-predictions.json').read_text())
    report = {
        "status":"PASS", "seed":seed, "steps":len(records),
        "training_config_matches_seed42_except_seed":True,
        "data_manifest_matches_seed42":True,
        "all_losses_and_gradient_norms_finite":True,
        "all_epoch_prediction_metrics_verified":True,
        "best_checkpoint_selection_verified":True,
        "best_validation_confusion_matrix_labels_0_1":confusion_matrix(
            predictions["labels"], predictions["predictions"]).tolist(),
        "script_sha256":hashlib.sha256((run / "run_baseline_full.py").read_bytes()).hexdigest()
    }
    save_json(run / "completion-audit.json", report)
    with (run / "epoch-metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer=csv.writer(file)
        writer.writerow(["epoch","step","train_loss","validation_loss","validation_accuracy","validation_macro_f1"])
        for epoch in result["history"]:
            metrics=epoch["validation"]
            writer.writerow([epoch["epoch"], epoch["step"], epoch["train_loss"],
                             metrics["loss"],metrics["accuracy"],metrics["macro_f1"]])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for seed in (() if args.audit_only else (43,44)):
        folder = ROOT / f"baseline-full-seed{seed}"
        save_json(ROOT / "baseline-repeat-progress.json",
                  {"status":"running", "seed":seed,
                   "started_at":datetime.now(timezone(timedelta(hours=8))).isoformat()})
        log = ROOT.parent / "work" / f"baseline-full-seed{seed}.log"
        command=[sys.executable, str(ROOT/"run_baseline_full.py"),
                 "--seed",str(seed),"--output",folder.name]
        with log.open("w",encoding="utf-8") as output:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
        (folder / "execution.log").write_bytes(log.read_bytes())
        result = audit(seed)
        print(json.dumps({"seed":seed,"audit":"PASS",
                          "best_internal_validation":result["best_internal_validation"]}),flush=True)
    results = [audit(seed) for seed in (42,43,44)]
    rows = [{
        "seed":result["seed"],"best_epoch":result["best_epoch"],
        "internal_validation_accuracy":result["best_internal_validation"]["accuracy"],
        "internal_validation_macro_f1":result["best_internal_validation"]["macro_f1"],
        "internal_validation_loss":result["best_internal_validation"]["loss"],
        "elapsed_seconds":result["elapsed_training_validation_checkpoint_seconds"],
        "best_adapter":f'baseline-full-seed{result["seed"]}/{result["best_adapter"]}'
    } for result in results]
    summary = {"status":"complete","seeds":[42,43,44],"runs":rows,
        "accuracy_mean":statistics.mean(r["internal_validation_accuracy"] for r in rows),
        "accuracy_sample_std":statistics.stdev(r["internal_validation_accuracy"] for r in rows),
        "macro_f1_mean":statistics.mean(r["internal_validation_macro_f1"] for r in rows),
        "macro_f1_sample_std":statistics.stdev(r["internal_validation_macro_f1"] for r in rows),
        "std_definition":"Sample standard deviation across 3 training seeds (ddof=1)",
        "evaluation_split":"Internal validation, 6735 examples",
        "final_evaluation":"pending"}
    save_json(ROOT/"baseline-three-seed-summary.json",summary)
    with (ROOT/"baseline-three-seed-summary.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(ROOT/"baseline-repeat-progress.json",{"status":"complete","seeds":[43,44]})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
