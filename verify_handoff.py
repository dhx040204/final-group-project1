"""Verify packaged files, splits, recorded metrics, and best-checkpoint inference."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-integrity", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = {"status": "PASS", "checks": {}}
    if not args.skip_integrity:
        manifest = read(ROOT / "checksums.json")
        for record in manifest["files"]:
            path = ROOT / record["path"]
            assert path.is_file(), record["path"]
            assert path.stat().st_size == record["bytes"], record["path"]
            hasher = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(8*1024*1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            assert digest == record["sha256"], record["path"]
        result["checks"]["sha256_files"] = len(manifest["files"])
    for path in ROOT.rglob("*.py"):
        compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
    result["checks"]["python_syntax"] = "PASS"
    expected = {"torch":"2.12.0.dev20260408+cu128", "numpy":"2.5.5",
        "transformers":"5.24.0", "datasets":"5.2.0", "peft":"0.22.0",
        "accelerate":"1.16.0", "scikit-learn":"1.9.1"}
    versions = {name: importlib.metadata.version(name) for name in expected}
    assert versions == expected, versions
    result["checks"]["core_versions"] = versions
    data = load_from_disk(str(OUTPUTS / "sst2-fixed"))
    assert {name:len(split) for name,split in data.items()} == {
        "train":60543,"validation":6735,"final_eval":872}
    indices = read(OUTPUTS / "sst2-split-indices.json")
    train_ids = indices["train_original_positions"]
    val_ids = indices["validation_original_positions"]
    removed = indices["removed_train_positions_exact_validation_duplicates"]
    assert list(data["train"]["idx"]) == train_ids
    assert list(data["validation"]["idx"]) == val_ids
    assert len(removed) == 71
    assert not set(train_ids)&set(val_ids)
    assert not set(train_ids)&set(removed)
    assert not set(val_ids)&set(removed)
    assert set(train_ids+val_ids+removed) == set(range(67349))
    assert not set(data["train"]["sentence"]) & set(data["validation"]["sentence"])
    result["checks"]["fixed_splits_and_indices"] = "PASS"
    # Reuse the archived metric audit without starting training.
    import sys
    sys.path.insert(0, str(OUTPUTS))
    from run_baseline_repeats import audit
    for seed in (42,43,44):
        audit(seed)
    result["checks"]["three_seed_logs_metrics_and_configs"] = "PASS"
    tokenizer = AutoTokenizer.from_pretrained(OUTPUTS / "model-gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = tokenizer(data["validation"][:8]["sentence"], return_tensors="pt",
        padding=True, truncation=True, max_length=128, pad_to_multiple_of=8)
    tokens = {name:value.to(device) for name,value in tokens.items()}
    result["checks"]["best_model_probe"] = {}
    for seed in (42,43,44):
        run = OUTPUTS / f"baseline-full-seed{seed}"
        summary = read(run / "results.json")
        base = AutoModelForSequenceClassification.from_pretrained(
            OUTPUTS / "model-gpt2", num_labels=2, local_files_only=True)
        base.config.pad_token_id = tokenizer.pad_token_id
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, run / summary["best_adapter"],
                                         local_files_only=True).to(device).eval()
        with torch.no_grad():
            predictions = model(**tokens).logits.argmax(-1).cpu().tolist()
        expected_predictions = read(run / f'epoch-{summary["best_epoch"]}-validation-predictions.json')["predictions"][:8]
        assert predictions == expected_predictions, seed
        result["checks"]["best_model_probe"][str(seed)] = "8/8 archived predictions match"
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()
    result["checks"]["final_evaluation"] = "Held out; inference uses internal validation only"
    if args.report:
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
