"""Uniform-rank GPT-2 LoRA pilot. Run with the project's .venv Python."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="baseline-smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--train-samples", type=int, default=256)
    parser.add_argument("--validation-samples", type=int, default=128)
    args = parser.parse_args()
    if min(args.steps, args.train_samples, args.validation_samples) <= 0:
        parser.error("steps and sample counts must be positive")
    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot")
    torch.backends.cudnn.benchmark = False
    settings = dict(vars(args), model="GPT-2 Small", rank=4, alpha=4,
        lora_dropout=0.05, batch_size=8, max_length=128, learning_rate=2e-4,
        weight_decay=0.01, precision="bfloat16" if torch.cuda.is_bf16_supported() else "float32",
        purpose="Engineering pilot, not a final experimental result")
    write_json(destination / "config.json", settings)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model-gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    data = load_from_disk(str(ROOT / "sst2-fixed"))

    def encode_subset(name, count):
        subset = data[name].shuffle(seed=args.seed).select(range(min(count, len(data[name]))))
        write_json(destination / f"{name}-original-ids.json", list(subset["idx"]))
        encoded = subset.map(lambda batch: tokenizer(batch["sentence"], truncation=True,
            max_length=128), batched=True, remove_columns=["sentence", "idx"])
        return encoded.rename_column("label", "labels")

    train_data = encode_subset("train", args.train_samples)
    validation_data = encode_subset("validation", args.validation_samples)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=8, shuffle=True, generator=generator,
        collate_fn=collator, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=8, shuffle=False,
        collate_fn=collator, num_workers=0)

    def new_base():
        base = AutoModelForSequenceClassification.from_pretrained(ROOT / "model-gpt2",
            num_labels=2, local_files_only=True)
        base.config.pad_token_id = tokenizer.pad_token_id
        base.config.use_cache = False
        return base

    base = new_base().cuda()
    probe = {k: v.cuda() for k, v in next(iter(validation_loader)).items()}
    base.eval()
    with torch.no_grad():
        initial_base_logits = base(**probe).logits.detach()
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=4,
        lora_alpha=4, lora_dropout=0.05, bias="none", fan_in_fan_out=True,
        target_modules=["c_attn", "c_proj", "c_fc"], modules_to_save=["score"]))
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    unexpected = [name for name in trainable if "lora_" not in name and "score.modules_to_save" not in name]
    assert not unexpected, unexpected
    lora_count = sum(size for name, size in trainable.items() if "lora_" in name)
    head_count = sum(size for name, size in trainable.items() if "score.modules_to_save" in name)
    assert lora_count == 589824 and head_count == 1536, (lora_count, head_count)
    adapted_modules = [name for name, module in model.named_modules() if hasattr(module, "lora_A")]
    assert len(adapted_modules) == 48, len(adapted_modules)
    for block in range(12):
        assert sum(f".h.{block}." in name for name in adapted_modules) == 4
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(**probe).logits, initial_base_logits, rtol=0, atol=0)
    parameter_audit = dict(lora_parameters=lora_count, classifier_parameters=head_count,
        total_trainable=sum(trainable.values()), trainable_tensors=trainable,
        adapted_modules=adapted_modules, zero_adapter_initialization_check="PASS")
    write_json(destination / "parameter-audit.json", parameter_audit)

    def evaluate(current):
        current.eval()
        truth, predictions = [], []
        loss_sum, count = 0.0, 0
        with torch.no_grad():
            for batch in validation_loader:
                batch = {k: v.cuda() for k, v in batch.items()}
                out = current(**batch)
                size = batch["labels"].shape[0]
                loss_sum += out.loss.item() * size
                count += size
                truth.extend(batch["labels"].cpu().tolist())
                predictions.extend(out.logits.argmax(-1).cpu().tolist())
        return dict(loss=loss_sum/count, accuracy=accuracy_score(truth, predictions),
            macro_f1=f1_score(truth, predictions, average="macro", zero_division=0))

    before = evaluate(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=2e-4, weight_decay=0.01)
    watched_name, watched = next((n,p) for n,p in model.named_parameters() if "lora_B" in n)
    original_value = watched.detach().clone()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    iterator = iter(train_loader)
    losses = []
    with (destination / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(args.steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            batch = {k: v.cuda() for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                    enabled=settings["precision"] == "bfloat16"):
                out = model(**batch)
            assert torch.isfinite(out.loss).item(), "Nonfinite loss"
            out.loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            if step == 0:
                assert watched.grad is not None and watched.grad.abs().sum().item() > 0
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            optimizer.step()
            losses.append(out.loss.item())
            record = dict(step=step+1, loss=losses[-1], gradient_norm=grad_norm.item())
            log.write(json.dumps(record)+"\n")
            log.flush()
            print(record, flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated()/1024**2
    assert not torch.equal(original_value, watched.detach()), "LoRA weights did not update"
    after = evaluate(model)
    model.save_pretrained(destination / "adapter")
    tokenizer.save_pretrained(destination / "adapter")
    with torch.no_grad():
        expected_logits = model(**probe).logits.cpu()
    del optimizer, model, base, probe, watched
    torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(new_base(), destination / "adapter",
        local_files_only=True).cuda().eval()
    probe = {k: v.cuda() for k, v in next(iter(validation_loader)).items()}
    with torch.no_grad():
        restored_logits = reloaded(**probe).logits.cpu()
    torch.testing.assert_close(restored_logits, expected_logits, rtol=1e-5, atol=1e-5)
    result = dict(status="PASS", train_samples=len(train_data), validation_samples=len(validation_data),
        steps=args.steps, gpu=torch.cuda.get_device_name(), training_seconds=elapsed,
        peak_training_allocated_MiB=peak, before=before, after=after,
        mean_training_loss=float(np.mean(losses)), reload_max_logit_difference=
        (restored_logits-expected_logits).abs().max().item(),
        lora_update_check="PASS", frozen_parameter_gradient_check="PASS",
        checkpoint_reload_check="PASS")
    write_json(destination / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
