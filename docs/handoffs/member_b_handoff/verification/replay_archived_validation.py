"""Replay A's released best adapters on the internal validation split, in archived row order."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import zipfile

from verify_fixed_inputs import RELEASE_SHA, WEIGHT_SHA, hash_file


def require(value, message):
    if not value:
        raise ValueError(message)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode("ascii")).hexdigest()


def compare_staged(validation_root, z, member, hashes):
    path = validation_root / member
    with z.open("LoRA_Baseline_Handoff/outputs/" + member) as source:
        reference = hashlib.file_digest(source, "sha256").hexdigest()
    current = hash_file(path)[0]
    require(reference == current, f"Staged file differs from the pinned archive: {member}")
    hashes[member] = current


def summarize_labels(labels, predictions):
    from sklearn.metrics import accuracy_score, f1_score

    return {"count": len(labels), "correct": sum(a == b for a, b in zip(labels, predictions, strict=True)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0))}


def replay(z, seeds, assets, workspace, report, persist):
    from datasets import load_from_disk
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    require(torch.cuda.is_available(), "Replaying A's evaluation requires an available CUDA GPU")
    report["environment"] = {"python": platform.python_version(), "gpu": torch.cuda.get_device_name(),
                             "build_cuda": torch.version.cuda,
                             "packages": {k: importlib.metadata.version(k) for k in ("torch", "datasets", "transformers", "peft")}}
    for name in ("model-gpt2/model.safetensors", "model-gpt2/config.json", "model-gpt2/tokenizer.json",
                 "model-gpt2/tokenizer_config.json", "model-gpt2/merges.txt", "model-gpt2/vocab.json",
                 "sst2-fixed/validation/data-00000-of-00001.arrow", "sst2-fixed/validation/state.json",
                 "sst2-fixed/validation/dataset_info.json", "sst2-split-indices.json"):
        compare_staged(assets, z, name, report["verified_input_sha256"])
    require(report["verified_input_sha256"]["model-gpt2/model.safetensors"] == WEIGHT_SHA, "Unexpected model revision")
    ds = load_from_disk(str(assets / "sst2-fixed/validation"))
    require(len(ds) == 6735, "Expected the 6,735-member internal validation split")
    row_ids = list(ds["idx"])
    expected_ids = json.loads((assets / "sst2-split-indices.json").read_text())["validation_original_positions"]
    require(row_ids == expected_ids and len(set(row_ids)) == 6735, "Original row IDs/order differ")
    report["validation"] = {"rows": len(row_ids), "ordered_original_ids_sha256_json": json_hash(row_ids),
                            "all_ids_match_saved_indices_in_order": True,
                            "fingerprint": json.loads((assets / "sst2-fixed/validation/state.json").read_text())["_fingerprint"]}
    tokenizer = AutoTokenizer.from_pretrained(assets / "model-gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def collate(rows):
        tokens = tokenizer([r["sentence"] for r in rows], truncation=True, max_length=128,
                           padding=True, pad_to_multiple_of=8, return_tensors="pt")
        tokens["labels"] = torch.tensor([r["label"] for r in rows])
        return {key: val.cuda() for key, val in tokens.items()}

    for seed in seeds:
        folder = f"LoRA_Baseline_Handoff/outputs/baseline-full-seed{seed}/"

        def read_member(rel):
            contents = z.read(folder + rel)
            hashes[rel] = hashlib.sha256(contents).hexdigest()
            return contents

        hashes = {}
        settings = json.loads(read_member("config.json"))
        official = json.loads(read_member("results.json"))
        epoch = official["best_epoch"]
        adapter_rel = f"epoch-{epoch}/adapter"
        require(official["best_adapter"] == adapter_rel, "Unexpected path to best checkpoint")
        require(settings["max_length"] == 128 and settings["eval_batch_size"] == 8 and settings["seed"] == seed,
                "Baseline evaluation configuration differs")
        archived = json.loads(read_member(f"epoch-{epoch}-validation-predictions.json"))
        directory = workspace / f"seed-{seed}"
        directory.mkdir()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (directory / name).write_bytes(read_member(f"{adapter_rel}/{name}"))
        torch.manual_seed(seed)
        base = AutoModelForSequenceClassification.from_pretrained(assets / "model-gpt2", num_labels=2, local_files_only=True)
        base.config.pad_token_id = tokenizer.pad_token_id
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, directory, local_files_only=True).cuda().eval()
        reference = load_file(str(directory / "adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
        require(set(reference) == set(loaded) and len(reference) == 97, "Adapter/head tensor names differ")
        require(all(torch.equal(reference[k], loaded[k].detach().cpu()) for k in reference),
                "At least one adapter/head tensor differs after loading")
        del reference, loaded
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (directory / name).unlink()
        directory.rmdir()
        labels, predictions = [], []
        logits_sha = hashlib.sha256()
        total = 0.0
        batches = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
        with torch.no_grad():
            for batch in batches:
                out = model(**batch)
                require(torch.isfinite(out.logits).all().item() and torch.isfinite(out.loss).item(), "Nonfinite validation forward")
                require(out.logits.dtype == torch.float32, "Archived evaluator uses FP32 logits")
                logits_sha.update(out.logits.detach().cpu().contiguous().numpy().astype("<f4", copy=False))
                total += out.loss.item() * batch["labels"].shape[0]
                labels.extend(batch["labels"].tolist())
                predictions.extend(out.logits.argmax(dim=-1).tolist())
        require(len(archived["labels"]) == len(archived["predictions"]) == len(predictions) == 6735, "Archive row counts differ")
        label_mismatches = [row_ids[i] for i, (a, b) in enumerate(zip(archived["labels"], labels, strict=True)) if a != b]
        pred_mismatches = [row_ids[i] for i, (a, b) in enumerate(zip(archived["predictions"], predictions, strict=True)) if a != b]
        metrics = summarize_labels(labels, predictions)
        metrics["loss"] = total / len(labels)
        raw_metrics = summarize_labels(archived["labels"], archived["predictions"])
        expected = official["best_internal_validation"]
        require(all(abs(raw_metrics[k] - expected[k]) <= 1e-15 for k in ("accuracy", "macro_f1", "count")),
                "Archived scores do not reproduce from archived labels and predictions")
        matches = not label_mismatches and not pred_mismatches
        result = {"seed": seed, "best_epoch": epoch, "archive_files_sha256": hashes,
                  "adapter_tensor_count_verified_exactly": 97,
                  "labels_with_different_values": len(label_mismatches), "predictions_with_different_values": len(pred_mismatches),
                  "first_20_label_difference_ids": label_mismatches[:20], "first_20_prediction_difference_ids": pred_mismatches[:20],
                  "replayed_predictions_sha256_json": json_hash(predictions),
                  "saved_predictions_sha256_json": json_hash(archived["predictions"]),
                  "replayed_fp32_logits_sha256": logits_sha.hexdigest(),
                  "archived_prediction_fields": list(archived), "archived_logits_available": "logits" in archived,
                  "archived_metrics": expected, "archived_predictions_recomputed_metrics": raw_metrics,
                  "replayed_metrics": metrics, "replay_loss_minus_archived": metrics["loss"] - expected["loss"],
                  "rowwise_prediction_replay": "exact" if matches else "different"}
        report["runs"].append(result)
        persist()
        print(seed, len(predictions), len(pred_mismatches), metrics, flush=True)
        del model, base
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True, help="A's staged outputs folder on D:")
    p.add_argument("--release-archive", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True, help="New output JSON")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    require(all(s in (42, 43, 44) for s in args.seeds) and len(set(args.seeds)) == len(args.seeds), "Invalid seed list")
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
    require(os.name != "nt" or args.report.resolve().drive.upper() == "D:", "Write the report to D:")
    with args.report.open("x", encoding="utf-8") as stream:
        stream.write("{}")
    workspace = args.report.with_name(args.report.stem + "-temporary-adapters")
    workspace.mkdir()
    report = {"purpose": "Re-evaluate frozen A adapters on internal validation, without training or final-set use",
              "precision": "A's evaluation uses FP32 without autocast", "started_utc": datetime.now(timezone.utc).isoformat(),
              "release": "v0.1-baseline", "status": "running", "verified_input_sha256": {}, "runs": []}

    def persist():
        tmp = args.report.with_suffix(".pending")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        tmp.replace(args.report)

    try:
        require(hash_file(args.release_archive)[0] == RELEASE_SHA, "Release ZIP SHA-256 differs")
        report["archive_sha256"] = RELEASE_SHA
        with zipfile.ZipFile(args.release_archive) as z:
            replay(z, args.seeds, args.assets, workspace, report, persist)
        exact = all(v["rowwise_prediction_replay"] == "exact" for v in report["runs"])
        report["status"] = "exact_predictions" if exact else "different_predictions"
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        report["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        persist()
        if not any(workspace.iterdir()):
            workspace.rmdir()
    return 0 if report["status"] == "exact_predictions" else 2


if __name__ == "__main__":
    sys.exit(main())
