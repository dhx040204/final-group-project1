"""Validate four rank schedules with a real Hugging Face GPT-2 Small and PEFT.

Run this file next to rank_allocation.py. By default the smoke test is offline:
random GPT-2 weights and synthetic token IDs. Use --assets to test the fixed
model-gpt2 weights and examples from the provided SST-2 TRAIN split.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from peft import PeftModel, get_peft_model
from safetensors import safe_open
from transformers import AutoTokenizer, GPT2Config, GPT2ForSequenceClassification, set_seed

from rank_allocation import audit_model, build_lora_config, compare_uniform, load_scheme


SCHEMES = ("uniform", "shallow", "middle", "deep")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True, help="New evidence directory; existing runs are preserved")
    p.add_argument("--assets", type=Path, help="A's outputs directory containing model-gpt2 and sst2-fixed/train")
    p.add_argument("--model-dir", type=Path, help="Explicit local fixed GPT-2 model directory")
    p.add_argument("--train-dir", type=Path, help="Explicit local fixed SST-2 train split; use with --model-dir")
    p.add_argument("--baseline-audit", type=Path, help="Member A's original parameter-audit.json")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=3)
    args = p.parse_args()
    if args.steps < 2:
        p.error("--steps must be at least 2 to check that LoRA A receives gradients after the first update")
    if args.assets:
        if args.model_dir or args.train_dir:
            p.error("Use either --assets or the two explicit directories")
        args.model_dir = args.assets / "model-gpt2"
        args.train_dir = args.assets / "sst2-fixed" / "train"
    if bool(args.model_dir) != bool(args.train_dir):
        p.error("Supply both --model-dir and --train-dir for fixed-asset checks")
    if args.train_dir and args.train_dir.name.lower() != "train":
        p.error("--train-dir must point directly to the fixed split directory named train")
    return args


def new_base(args):
    # The classifier is generated before get_peft_model in every run/reload.
    set_seed(args.seed)
    if args.model_dir:
        model = GPT2ForSequenceClassification.from_pretrained(
            str(args.model_dir), num_labels=2, local_files_only=True
        )
    else:
        model = GPT2ForSequenceClassification(GPT2Config(num_labels=2))
    cfg = model.config
    require((cfg.model_type, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size) ==
            ("gpt2", 12, 768, 12, 50257), "Expected the 124M-class GPT-2 Small backbone")
    cfg.pad_token_id = cfg.eos_token_id
    cfg.use_cache = False
    return model.to(args.device)


def make_batch(args):
    if args.train_dir:
        from datasets import load_from_disk
        data = load_from_disk(str(args.train_dir))
        require(len(data) == 60543, "Fixed SST-2 train split should have 60,543 rows")
        examples = data[:2]
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        tokens = tokenizer(examples["sentence"], padding=True, truncation=True, max_length=128,
                           pad_to_multiple_of=8, return_tensors="pt")
        batch = dict(tokens)
        batch["labels"] = torch.tensor(examples["label"], dtype=torch.long)
    else:
        ids = torch.tensor([[32, 719, 513, 257, 50256, 50256, 50256, 50256],
                            [40, 716, 257, 1813, 13, 50256, 50256, 50256]])
        batch = {"input_ids": ids, "attention_mask": ids.ne(50256).long(), "labels": torch.tensor([0, 1])}
    return {key: x.to(args.device) for key, x in batch.items()}


@torch.no_grad()
def logits(model, batch):
    model.eval()
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.detach().cpu()


def tensor_digest(items):
    # Bounded CPU copies for the full frozen backbone, including its embedding.
    digest = hashlib.sha256()
    for name, tensor in items:
        digest.update(name.encode("utf-8"))
        digest.update(str((tensor.shape, tensor.dtype)).encode("ascii"))
        for chunk in tensor.detach().reshape(-1).split(1 << 20):
            digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def grad_and_update_checks(args, model, batch, emit):
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    frozen = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
    require(len(trainable) == 97, "Expected two matrices per target module and one classifier")
    groups = {
        "A": [name for name in trainable if ".lora_A." in name],
        "B": [name for name in trainable if ".lora_B." in name],
        "head": [name for name in trainable if ".score.modules_to_save." in name],
    }
    require([len(group) for group in groups.values()] == [48, 48, 1], "Unexpected trainable group names")
    before = {name: p.detach().cpu().clone() for name, p in trainable.items()}
    frozen_before = tensor_digest(frozen)
    optimizer = torch.optim.AdamW(trainable.values(), lr=2e-4, weight_decay=0.01)
    model.train()
    history = []
    for i in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        require(torch.isfinite(loss).item(), f"Nonfinite loss at step {i + 1}")
        loss.backward()
        require(all(p.grad is None for _, p in frozen), "Frozen parameters received gradients")
        require(all(p.grad is not None for p in trainable.values()), "Missing trainable gradient")
        # The clipped norm checks finiteness for every participating gradient.
        norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        counts = {group: sum(bool(torch.count_nonzero(trainable[name].grad).item()) for name in names)
                  for group, names in groups.items()}
        require(counts == {"A": 0 if i == 0 else 48, "B": 48, "head": 1},
                f"Unexpected gradient coverage at step {i + 1}: {counts}")
        optimizer.step()
        event = {"step": i + 1, "loss_before_update": float(loss.detach()), "preclip_grad_norm": float(norm),
                 "nonzero_gradient_tensors": counts}
        history.append(event)
        emit({"event": "training_step", **event})
    changed = {group: sum(not torch.equal(trainable[n].detach().cpu(), before[n]) for n in names)
               for group, names in groups.items()}
    require(changed == {"A": 48, "B": 48, "head": 1}, "One or more trainable tensors did not update")
    frozen_after = tensor_digest(frozen)
    require(frozen_after == frozen_before, "A frozen tensor changed")
    return {"steps": history, "changed_trainable_tensors": changed, "frozen_tensor_count": len(frozen),
            "frozen_gradients_absent_at_every_step": True, "frozen_before_sha256": frozen_before,
            "frozen_after_sha256": frozen_after}


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def temporary_adapter(folder):
    # The run directory is exclusive. Inherit its ACL (some shared Windows
    # drives reject traversal of Python's restrictive mode-0700 temp folders).
    path = folder / "reload-adapter"
    path.mkdir()
    try:
        yield str(path)
    finally:
        for filename in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
            (path / filename).unlink(missing_ok=True)
        path.rmdir()


def run_scheme(args, scheme_name, batch, common, emit):
    scheme = load_scheme(scheme_name)
    folder = args.output / scheme_name
    folder.mkdir()
    model = new_base(args)
    original_logits = logits(model, batch)
    head_digest = tensor_digest([("score.weight", model.score.weight)])
    if common:
        require(torch.equal(original_logits, common["logits"]) and head_digest == common["head"],
                f"Seeded classifier or initial outputs differ for {scheme_name}")
    else:
        common.update({"logits": original_logits, "head": head_digest})
    model = get_peft_model(model, build_lora_config(scheme, 0.05))
    wrapped_logits = logits(model, batch)
    require(torch.equal(wrapped_logits, original_logits), "PEFT attachment changed initial evaluation logits")
    audit = audit_model(model, scheme)
    save_json(folder / "parameter-audit.json", audit)
    if args.baseline_audit and scheme_name == "uniform":
        original_audit = json.loads(args.baseline_audit.read_text(encoding="utf-8-sig"))
        comparison = compare_uniform(audit, original_audit)
        save_json(folder / "comparison-to-A.json", comparison)
    emit({"event": "initialization_verified", "scheme": scheme_name, "classifier_sha256": head_digest})
    checks = grad_and_update_checks(args, model, batch, lambda event: emit({"scheme": scheme_name, **event}))
    expected = logits(model, batch)
    require(not torch.equal(original_logits, expected), "Optimizer updates left logits unchanged")
    reload_diffs = {}
    with temporary_adapter(folder) as tmp:
        model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        adapter_file = Path(tmp) / "adapter_model.safetensors"
        with safe_open(str(adapter_file), framework="pt", device="cpu") as saved:
            names = list(saved.keys())
        require(sum(".lora_A." in n for n in names) == 48 and sum(".lora_B." in n for n in names) == 48
                and sum(n.endswith(".score.weight") for n in names) == 1, "Saved adapter is missing a target/head")
        del model
        cleanup()
        for trainable in (False, True):
            base = new_base(args)
            require(torch.equal(logits(base, batch), original_logits), "Fresh base reconstruction differs")
            restored = PeftModel.from_pretrained(base, tmp, is_trainable=trainable, local_files_only=True)
            if trainable:
                audit_model(restored, scheme)
            actual = logits(restored, batch)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            label = "trainable" if trainable else "inference"
            reload_diffs[label] = (actual - expected).abs().max().item()
            del base, restored
            cleanup()
    result = {"scheme": scheme_name, "status": "pass", "block_ranks": scheme["block_ranks"],
              "initial_classifier_sha256": head_digest, "bare_logits": original_logits.tolist(),
              "same_seed_bare_logits_across_schemes": True, "adapter_initial_max_abs_logit_diff": 0.0,
              **checks, "trained_logits": expected.tolist(), "saved_tensors": len(names),
              "reload_max_abs_logit_diff": reload_diffs, "reload_rtol": 1e-6, "reload_atol": 1e-6}
    save_json(folder / "short-check.json", result)
    emit({"event": "scheme_passed", "scheme": scheme_name, "reload_max_abs_logit_diff": reload_diffs})
    return {"scheme": scheme_name, "audit": f"{scheme_name}/parameter-audit.json",
            "short_check": f"{scheme_name}/short-check.json", "status": "pass"}


def main():
    args = arguments()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # PyTorch's math SDPA supports strict deterministic backward here.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    mode = "fixed-local-gpt2-plus-two-sst2-training-examples" if args.assets or args.model_dir else "random-gpt2-small-plus-synthetic-token-ids"
    info = {"scope": mode, "purpose": "Implementation smoke test, not a task-performance estimate",
            "seed": args.seed, "steps_per_scheme": args.steps, "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "packages": {n: importlib.metadata.version(n) for n in ("torch", "peft", "transformers", "safetensors")},
            "python": platform.python_version(), "platform": platform.platform(), "cuda": torch.version.cuda,
            "precision": "float32", "attention": "deterministic; CUDA math SDPA enabled",
            "baseline_audit_file_supplied": bool(args.baseline_audit), "started_utc": datetime.now(timezone.utc).isoformat()}
    batch = make_batch(args)
    info["batch"] = {k: v.detach().cpu().tolist() for k, v in batch.items()}
    common = {}
    with (args.output / "short-training.jsonl").open("x", encoding="utf-8") as log:
        def emit(value):
            line = json.dumps(value, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        try:
            emit({"event": "start", **info})
            info["schemes"] = [run_scheme(args, name, batch, common, emit) for name in SCHEMES]
            info["status"] = "pass"
        except Exception:
            info["status"] = "failed"
            info["failure"] = traceback.format_exc()
            raise
        finally:
            info["ended_utc"] = datetime.now(timezone.utc).isoformat()
            save_json(args.output / "summary.json", info)


if __name__ == "__main__":
    main()
