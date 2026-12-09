"""Trace the archived A seed-42 script and B's uniform CLI for three real updates.

Both entries run in the same installed CUDA environment with the same pinned
weights and fixed train/validation data. A reads a DatasetDict, so the isolated
working copy advertises only the two eligible splits. No holdout is opened.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from uuid import uuid4
from zipfile import ZipFile


class CompletedThreeSteps(BaseException):
    pass


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def copy_input(source, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def setup(args, root):
    source = args.assets
    for name in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt"]:
        copy_input(source / "model-gpt2" / name, root / "model-gpt2" / name)
    for split in ("train", "validation"):
        for name in ["data-00000-of-00001.arrow", "dataset_info.json", "state.json"]:
            copy_input(source / "sst2-fixed" / split / name, root / "sst2-fixed" / split / name)
    (root / "sst2-fixed/dataset_dict.json").write_text(json.dumps({"splits": ["train", "validation"]}))
    for name in ("baseline-full-seed42/config.json", "baseline-full-seed42/parameter-audit.json",
                 "data-model-manifest.json"):
        copy_input(source / name, root / name)
    with ZipFile(args.archive) as archive:
        prefix = "LoRA_Baseline_Handoff/outputs/"
        archive_script = prefix + "baseline-full-seed42/run_baseline_full.py"
        (root / "run_a.py").write_bytes(archive.read(archive_script))
        (root / "baseline-full-proposed-config.json").write_bytes(
            archive.read(prefix + "baseline-full-proposed-config.json"))
        with archive.open(prefix + "baseline-full-seed42/training.jsonl") as history:
            reference = [json.loads(history.readline()) for _ in range(3)]
    for name in ("run_rank_allocation.py", "rank_allocation.py", "rank_run_io.py"):
        shutil.copyfile(args.code_dir / name, root / name)
    return reference


def trace(root, which):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from check_rank_allocation import tensor_digest

    script = root / ("run_a.py" if which == "A" else "run_rank_allocation.py")
    spec = util.spec_from_file_location("trace_" + which, script)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_base, original_wrap = module.new_base, module.get_peft_model
    state = {}
    result = {"script_sha256": sha(script), "step_trace": []}

    def pre_hook(_, __, kwargs, output):
        result["initial_bare_validation_logits"] = output.logits.detach().float().cpu().tolist()

    def construct_base(tokenizer):
        model = original_base(tokenizer)
        result["initial_score_head_sha256"] = tensor_digest([("head", model.score.weight)])
        state["base_probe_hook"] = model.register_forward_hook(pre_hook, with_kwargs=True)
        return model

    def forward_hook(model, _, batch, output):
        logits = output.logits.detach()
        if not model.training:
            result["initial_wrapped_validation_logits"] = logits.float().cpu().tolist()
            return
        state["batch"] = {
            "batch_sha256": tensor_digest(sorted(batch.items())),
            "input_ids_sha256": tensor_digest([("input_ids", batch["input_ids"])]),
            "logit_dtype": str(logits.dtype),
            "logits": logits.float().cpu().tolist(),
            "loss": float(output.loss.item()),
        }

    def wrap(base, *args, **kwargs):
        state["base_probe_hook"].remove()
        model = original_wrap(base, *args, **kwargs)
        state["model"] = model
        trainable = [(n, t) for n, t in model.named_parameters() if t.requires_grad]
        state["trainable"] = trainable
        result["initial_all_trainables_sha256"] = tensor_digest(trainable)
        model.register_forward_hook(forward_hook, with_kwargs=True)
        return model

    def post_step(optimizer, _args, _kwargs):
        step = len(result["step_trace"]) + 1
        sampled = state.pop("batch")
        sampled["step"] = step
        sampled["lr"] = optimizer.param_groups[0]["lr"]
        sampled["updated_trainables_sha256"] = tensor_digest(state["trainable"])
        sampled["clipped_gradients_sha256"] = tensor_digest(
            [(name, p.grad) for name, p in state["trainable"] if p.grad is not None])
        result["step_trace"].append(sampled)
        if step == 3:
            raise CompletedThreeSteps

    module.new_base = construct_base
    module.get_peft_model = wrap
    saved_argv = sys.argv
    sys.argv = [str(script), "--output", "observed-" + which]
    if which == "B":
        sys.argv.extend(["--scheme", "uniform", "--seed", "42"])
    try:
        with register_optimizer_step_post_hook(post_step):
            try:
                module.main()
            except CompletedThreeSteps:
                pass
    finally:
        sys.argv = saved_argv
    if len(result["step_trace"]) != 3:
        raise RuntimeError("failed to observe three actual AdamW updates")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    sys.path.insert(0, str(args.code_dir.resolve()))
    root = (args.work_dir / ("ab-uniform-" + uuid4().hex[:12])).resolve()
    root.mkdir(parents=True)
    reference = setup(args, root)
    a = trace(root, "A")
    gc.collect()
    torch.cuda.empty_cache()
    b = trace(root, "B")
    fields = ["initial_score_head_sha256", "initial_bare_validation_logits",
              "initial_wrapped_validation_logits", "initial_all_trainables_sha256", "step_trace"]
    exact_matches = {key: a[key] == b[key] for key in fields}
    losses = [item["loss"] for item in a["step_trace"]]
    archived_losses = [item["loss"] for item in reference]
    info = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Original archived A seed-42 program versus delivered B uniform CLI, same runtime, three actual scheduled optimizer steps.",
        "scope_limit": "Does not establish equivalence after step three or on A's original runtime.",
        "entry_A_archive_path": "LoRA_Baseline_Handoff/outputs/baseline-full-seed42/run_baseline_full.py",
        "entry_B": "outputs/run_rank_allocation.py --scheme uniform --seed 42",
        "capture": "Side-effect-free forward and optimizer post-step observers on both entry points; abort after third update; isolated DatasetDict exposes train and internal validation only.",
        "seed": 42, "software": {n: metadata.version(n) for n in ("torch", "transformers", "peft", "datasets", "numpy")},
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "archive_sha256": sha(args.archive), "weights_sha256": sha(root / "model-gpt2/model.safetensors"),
        "seed42_runs": {"A_original": a, "B_uniform": b}, "archived_actual_losses": archived_losses,
        "local_A_losses_minus_archived": [x-y for x,y in zip(losses, archived_losses)],
        "exact_match_local_A_and_local_B": exact_matches,
        "status": "pass" if all(exact_matches.values()) else "mismatch",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": info["status"], "A": losses, "B": [s["loss"] for s in b["step_trace"]],
                      "archived_A": archived_losses, "exact_matches": exact_matches}), flush=True)
    return 0 if info["status"] == "pass" else 2


if __name__ == "__main__":
    sys.exit(main())
