"""Run the actual B entry for three scheduled CUDA/BF16 updates per scheme.

Pass A's outputs directory, the directory containing B's delivered scripts,
and a new D-drive output directory. Use --references or --git for preflight.
By default all input identities and all locked packages must verify before
training. --diagnostic explicitly permits a differently sourced environment
and labels the report accordingly.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from verify_fixed_inputs import preflight


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class ProbeComplete(BaseException):
    """Exit after step three without entering production's failed-training handler."""


def probe(module, scheme, args, directory):
    import torch
    from peft import PeftModel
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from transformers import AutoTokenizer
    from check_rank_allocation import tensor_digest, temporary_adapter

    audit, snapshot = module.audit_model, module.snapshot_rank_sources
    tracker = {}
    steps = []
    config = json.loads((args.assets / "baseline-full-seed42/config.json").read_text(encoding="utf-8-sig"))
    scheme_cfg = module.load_scheme(scheme)
    config.pop("rank")
    config.pop("alpha")
    config["rank_allocation"] = scheme_cfg
    config["alpha_by_block"] = scheme_cfg["block_ranks"]
    require(config["train_batch_size"] == 8 and config["warmup_steps"] > 1 and config["precision"] == "bfloat16"
            and config["steps_per_epoch"] == 7568 and config["total_optimizer_steps"] == 22704,
            "Probe requires the full baseline training schedule")
    directory.mkdir()

    def on_forward(model, positional, kwargs, output):
        if model.training:
            tracker["autocast"] = torch.is_autocast_enabled("cuda")
            tracker["dtype"] = str(output.logits.dtype)
            tracker["batch"] = {key: v.detach() for key, v in kwargs.items()}
            tracker["loss"] = output.loss.detach().item()

    def on_audit(model, cfg):
        result = audit(model, cfg)
        tracker["model"] = model
        tracker["frozen"] = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
        tracker["frozen_digest"] = tensor_digest(tracker["frozen"])
        tracker["trainable"] = {n: p for n, p in model.named_parameters() if p.requires_grad}
        tracker["initial"] = {n: p.detach().cpu().clone() for n, p in tracker["trainable"].items()}
        tracker["forward_hook"] = model.register_forward_hook(on_forward, with_kwargs=True)
        return result

    def on_step(optimizer, positional, kwargs):
        require(isinstance(optimizer, torch.optim.AdamW), "Expected production AdamW")
        i = len(steps) + 1
        require(tracker["autocast"] and tracker["dtype"] == "torch.bfloat16", "Model logits did not use CUDA BF16")
        batch = tracker["batch"]
        require(len(batch["labels"]) == 8 and batch["input_ids"].shape[1] % 8 == 0, "Expected eight padded examples")
        require(all(p.grad is None for _, p in tracker["frozen"]), "Frozen parameters received gradients")
        active = []
        for name, weight in tracker["trainable"].items():
            require(weight.grad is not None and torch.isfinite(weight.grad).all().item(), f"Gradient failed: {name}")
            if torch.count_nonzero(weight.grad).item():
                active.append(name)
        counts = {"A": sum(".lora_A." in n for n in active), "B": sum(".lora_B." in n for n in active),
                  "head": sum(".score.modules_to_save." in n for n in active)}
        # Production's first LR is zero, so B remains zero through step one.
        require(counts == {"A": 48 if i >= 3 else 0, "B": 48, "head": 1}, f"Incorrect gradient coverage: {counts}")
        lr = optimizer.param_groups[0]["lr"]
        expected = config["learning_rate"] * ((i - 1) / config["warmup_steps"])
        require(abs(lr - expected) < 1e-15, "Unexpected production warmup LR")
        steps.append({"step": i, "lr": lr, "training_loss": tracker["loss"], "logit_dtype": tracker["dtype"],
                      "nonzero_gradients": counts, "input_ids_sha256": tensor_digest([("input_ids", batch["input_ids"])])})
        if i == 3:
            raise ProbeComplete

    def capture_sources(root, dest, runner, scheme_def):
        return snapshot(args.code_dir, dest, runner, scheme_def)

    module.audit_model = on_audit
    module.snapshot_rank_sources = capture_sources
    try:
        with register_optimizer_step_post_hook(on_step):
            try:
                module.train(directory, config, scheme_cfg, resume=False)
            except ProbeComplete:
                pass
    finally:
        module.audit_model = audit
        module.snapshot_rank_sources = snapshot
        if "forward_hook" in tracker:
            tracker["forward_hook"].remove()
    require(len(steps) == 3, "Did not observe three production optimizer steps")
    require(json.loads((directory / "rank-allocation-audit.json").read_text())["initial_output_equality"] == "PASS",
            "Production initial equivalence check missing")
    require(tensor_digest(tracker["frozen"]) == tracker["frozen_digest"], "Frozen parameter bytes changed")
    changed = [n for n, p in tracker["trainable"].items() if not torch.equal(tracker["initial"][n], p.detach().cpu())]
    require(len(changed) == 97, f"Only {len(changed)} of the 97 trainable tensors updated")
    model = tracker["model"].eval()
    batch = tracker["batch"]
    with torch.no_grad(), temporary_adapter(directory) as tmp:
        expected_logits = model(**batch).logits.detach().cpu()
        model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        tokenizer = AutoTokenizer.from_pretrained(args.assets / "model-gpt2", local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        model = PeftModel.from_pretrained(module.new_base(tokenizer).cuda(), tmp, local_files_only=True)
        model.eval()
        restored_logits = model(**batch).logits.detach().cpu()
    torch.testing.assert_close(expected_logits, restored_logits, rtol=1e-6, atol=1e-6)
    save(directory / "progress.json", {"status": "short_probe_complete", "step": len(steps),
                                       "planned_probe_steps": 3})
    return {"scheme": scheme, "steps": steps, "frozen_tensors": len(tracker["frozen"]), "updated_tensors": len(changed),
            "frozen_digest": tracker["frozen_digest"], "reload_logit_max_abs_diff": (expected_logits-restored_logits).abs().max().item(),
            "status": "pass"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True, help="Path to B's delivered outputs directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, help="A's trusted local checksums")
    parser.add_argument("--git", type=Path, help="Optional existing local Git checkout")
    parser.add_argument("--revision", default="6ade2dfa7cc414ba2a8442011ec5f88765a8e5e2")
    parser.add_argument("--release-archive", type=Path, help="Existing verified complete v0.1-baseline ZIP")
    parser.add_argument("--diagnostic", action="store_true", help="Allow a restricted diagnostic probe on locally available inputs")
    args = parser.parse_args()
    for key in ("assets", "code_dir", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if os.name == "nt":
        require(args.output.drive.upper() == "D:" and args.assets.drive.upper() == "D:",
                "Keep output and asset-side dataset caches on D:")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "precision": "CUDA BF16 in production train",
              "scope": "three scheduled steps for engineering validation", "runs": []}
    try:
        check = preflight(args.assets, args.references, args.git, args.revision, args.release_archive)
        save(args.output / "preflight.json", check)
        result["matches_reference_assets_and_software"] = check["status"] == "pass"
        weight = check["assets"].get("model-gpt2/model.safetensors", {})
        if not result["matches_reference_assets_and_software"] and not args.diagnostic:
            result["status"] = "blocked"
            return 2
        if weight.get("verification") != "pass":
            result["status"] = "blocked"
            result["blocker"] = "Official GPT-2 Small weights are missing or have the wrong digest"
            return 2
        sys.path.insert(0, str(args.code_dir))
        import run_rank_allocation as production
        import torch
        production.ROOT = args.assets
        result["code_sha256"] = {name: hashlib.sha256((args.code_dir / name).read_bytes()).hexdigest()
                                 for name in ("run_rank_allocation.py", "rank_allocation.py", "rank_run_io.py", "check_rank_allocation.py")}
        for scheme in ("uniform", "shallow", "middle", "deep"):
            result["runs"].append(probe(production, scheme, args, args.output / scheme))
            gc.collect()
            torch.cuda.empty_cache()
        result["status"] = "pass" if result["matches_reference_assets_and_software"] else "diagnostic_pass"
    except Exception:
        result["status"] = "failed"
        result["error"] = traceback.format_exc()
        raise
    finally:
        result["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save(args.output / "summary.json", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
