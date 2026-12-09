"""Train one GPT-2/SST-2 LoRA allocation using member A's fixed training protocol."""
import argparse
import json
import random
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from datasets import load_from_disk
from peft import PeftModel, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from rank_allocation import audit_model, build_lora_config, compare_uniform, load_scheme
from rank_run_io import exclusive_run, recover_training_log, snapshot_rank_sources

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def new_base(tokenizer):
    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / "model-gpt2", num_labels=2, local_files_only=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    return model


def evaluate(model, loader, prediction_path=None):
    model.eval()
    labels, predictions = [], []
    loss_sum, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.cuda() for key, value in batch.items()}
            output = model(**batch)
            if not torch.isfinite(output.loss).item():
                raise RuntimeError("Nonfinite validation loss")
            size = batch["labels"].shape[0]
            loss_sum += output.loss.item() * size
            count += size
            labels.extend(batch["labels"].cpu().tolist())
            predictions.extend(output.logits.argmax(-1).cpu().tolist())
    if prediction_path:
        write_json(prediction_path, {"labels": labels, "predictions": predictions})
    return {"loss": loss_sum / count, "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
            "count": count}


def output_name(value):
    """Accept a portable directory name, never a path or Windows device name."""
    if (not value or value[-1] in ". " or PureWindowsPath(value).is_reserved()
            or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in value)):
        raise argparse.ArgumentTypeError("Use a single directory name inside outputs")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=output_name, help="Single run directory name under outputs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, help="Defaults to the seed in A's confirmed config")
    parser.add_argument("--scheme", required=True, type=output_name, metavar="NAME",
                        help="uniform, shallow, middle, deep, or a config name in rank_configs/")
    args = parser.parse_args()
    scheme = load_scheme(args.scheme)
    confirmed = ROOT / "baseline-full-seed42" / "config.json"
    config = json.loads(confirmed.read_text(encoding="utf-8"))
    if (config["status"], config["rank"], config["alpha"]) != ("confirmed", 4, 4):
        raise ValueError(f"Unexpected uniform baseline settings in {confirmed}")
    del config["rank"], config["alpha"]
    config.update(purpose=f"Fixed-budget GPT-2/SST-2 comparison: {args.scheme}",
                  rank_allocation=scheme, alpha_by_block=list(scheme["block_ranks"]),
                  settings_source="baseline-full-seed42/config.json")
    if args.seed is not None:
        config["seed"] = args.seed
    destination = (ROOT / (args.output or f"rank-{args.scheme}-seed{config['seed']}")).resolve()
    if destination.parent != ROOT:
        parser.error("Run directory must resolve to a direct child of outputs")
    if args.resume:
        previous_config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
        if previous_config != config:
            raise ValueError("Resume configuration mismatch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This confirmed configuration requires CUDA with BF16")
    with exclusive_run(destination, resume=args.resume):
        train(destination, config, scheme, resume=args.resume)


def train(destination, config, scheme, *, resume):
    if resume:
        state = torch.load(destination / "latest-state.pt", map_location="cpu", weights_only=False)
    else:
        state = None
        write_json(destination / "config.json", config)
        write_json(destination / "data-model-manifest.json",
                   json.loads((ROOT / "data-model-manifest.json").read_text()))
        snapshot_rank_sources(ROOT, destination, Path(__file__), scheme)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model-gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    encoded = {}
    for name in ("train", "validation"):
        # Read only these split directories. The reserved final evaluation is C's task.
        split = load_from_disk(str(ROOT / "sst2-fixed" / name))
        encoded[name] = split.map(
            lambda batch: tokenizer(batch["sentence"], truncation=True,
                                    max_length=config["max_length"]),
            batched=True, remove_columns=["sentence", "idx"]).rename_column("label", "labels")
    assert len(encoded["train"]) == config["train_rows"]
    assert len(encoded["validation"]) == config["internal_validation_rows"]
    generator = torch.Generator().manual_seed(seed)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(encoded["train"], batch_size=config["train_batch_size"],
                              shuffle=True, generator=generator, collate_fn=collator, num_workers=0)
    validation_loader = DataLoader(encoded["validation"], batch_size=config["eval_batch_size"],
                                   shuffle=False, collate_fn=collator, num_workers=0)
    assert len(train_loader) == config["steps_per_epoch"]
    base = new_base(tokenizer).cuda()
    probe = {key: value.cuda() for key, value in next(iter(validation_loader)).items()}
    base.eval()
    with torch.no_grad():
        initial_logits = base(**probe).logits.cpu()
    if state:
        model = PeftModel.from_pretrained(base, destination / state["checkpoint"] / "adapter",
                                         is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, build_lora_config(scheme, config["lora_dropout"]))
    detailed = audit_model(model, scheme)
    if scheme["name"] == "uniform":
        baseline_audit = ROOT / "baseline-full-seed42" / "parameter-audit.json"
        detailed["uniform_baseline_comparison"] = compare_uniform(
            detailed, json.loads(baseline_audit.read_text(encoding="utf-8")))
    if state:
        detailed["restored_checkpoint"] = state["checkpoint"]
        write_json(destination / "rank-allocation-audit-resume.json", detailed)
    else:
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(initial_logits, model(**probe).logits.cpu(), rtol=0, atol=0)
        detailed["initial_output_equality"] = "PASS"
        write_json(destination / "parameter-audit.json",
                   {key: detailed[key] for key in ("total_trainable", "trainable_tensors",
                                                   "adapted_modules", "initial_output_equality")})
        write_json(destination / "rank-allocation-audit.json", detailed)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, config["warmup_steps"], config["total_optimizer_steps"])
    history = []
    start_epoch, step, elapsed_previous = 0, 0, 0.0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step = state["completed_epoch"], state["step"]
        history = state["history"]
        elapsed_previous = state["elapsed_seconds"]
        generator.set_state(state["loader_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        recover_training_log(destination, step)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    log = (destination / "training.jsonl").open("a" if state else "w", encoding="utf-8")
    try:
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            loss_sum, sample_count = 0.0, 0
            for batch in train_loader:
                batch = {key: value.cuda() for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                lr_used = optimizer.param_groups[0]["lr"]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(**batch)
                if not torch.isfinite(output.loss).item():
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                output.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"],
                                                       error_if_nonfinite=True)
                if step == 1:
                    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                    assert any(p.grad is not None and p.grad.abs().sum().item() > 0
                               for name, p in model.named_parameters() if "lora_B" in name)
                optimizer.step()
                scheduler.step()
                step += 1
                size = batch["labels"].shape[0]
                loss = output.loss.item()
                loss_sum += loss * size
                sample_count += size
                log.write(json.dumps({"epoch": epoch+1, "step": step, "loss": loss,
                                      "gradient_norm": norm.item(), "lr": lr_used})+"\n")
                if step % 100 == 0:
                    log.flush()
                    progress = {"status": "training", "epoch": epoch+1, "step": step,
                                "total_steps": config["total_optimizer_steps"],
                                "epoch_mean_loss": loss_sum/sample_count,
                                "elapsed_seconds": elapsed_previous+time.perf_counter()-started}
                    write_json(destination / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
            assert sample_count == config["train_rows"]
            log.flush()
            metrics = evaluate(model, validation_loader,
                               destination / f"epoch-{epoch+1}-validation-predictions.json")
            checkpoint = f"epoch-{epoch+1}"
            model.save_pretrained(destination / checkpoint / "adapter")
            tokenizer.save_pretrained(destination / checkpoint / "adapter")
            epoch_result = {"epoch": epoch+1, "step": step, "train_loss": loss_sum/sample_count,
                            "validation": metrics, "checkpoint": checkpoint}
            history.append(epoch_result)
            write_json(destination / "history.json", history)
            print("EPOCH_RESULT "+json.dumps(epoch_result), flush=True)
            training_state = {"completed_epoch": epoch+1, "step": step, "checkpoint": checkpoint,
                "history": history, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "loader_rng": generator.get_state(),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "elapsed_seconds": elapsed_previous+time.perf_counter()-started}
            torch.save(training_state, destination / "latest-state.pt.tmp")
            (destination / "latest-state.pt.tmp").replace(destination / "latest-state.pt")
        assert step == config["total_optimizer_steps"]
        best = max(history, key=lambda item: (item["validation"]["accuracy"],
                   -item["validation"]["loss"], -item["epoch"]))
        if best["epoch"] != config["epochs"]:
            selected = PeftModel.from_pretrained(new_base(tokenizer),
                destination / best["checkpoint"] / "adapter", local_files_only=True).cuda().eval()
        else:
            selected = model.eval()
        with torch.no_grad():
            reference = selected(**probe).logits.cpu()
        restored = PeftModel.from_pretrained(new_base(tokenizer),
            destination / best["checkpoint"] / "adapter", local_files_only=True).cuda().eval()
        with torch.no_grad():
            restored_logits = restored(**probe).logits.cpu()
        torch.testing.assert_close(reference, restored_logits, rtol=1e-5, atol=1e-5)
        results = {"status": "complete", "seed": seed, "total_steps": step,
            "best_epoch": best["epoch"], "best_adapter": best["checkpoint"]+"/adapter",
            "best_internal_validation": best["validation"], "history": history,
            "elapsed_training_validation_checkpoint_seconds":
                elapsed_previous+time.perf_counter()-started,
            "peak_allocated_MiB": torch.cuda.max_memory_allocated()/1024**2,
            "checkpoint_load_check": "PASS",
            "reload_max_logit_difference": (reference-restored_logits).abs().max().item(),
            "final_evaluation": "pending", "gpu": torch.cuda.get_device_name()}
        write_json(destination / "results.json", results)
        write_json(destination / "progress.json", {"status": "complete", "step": step})
        print("RESULT "+json.dumps(results), flush=True)
    except Exception as error:
        write_json(destination / "progress.json",
                   {"status": "failed", "step": step, "error": repr(error)})
        raise
    finally:
        log.close()


if __name__ == "__main__":
    main()
