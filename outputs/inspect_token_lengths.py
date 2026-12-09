"""Inspect token lengths in training and internal validation before training."""
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer

root = Path(__file__).resolve().parent
tokenizer = AutoTokenizer.from_pretrained(root / "model-gpt2", local_files_only=True)
data = load_from_disk(str(root / "sst2-fixed"))
report = {}
for name in ("train", "validation"):
    lengths = []
    sentences = data[name]["sentence"]
    for start in range(0, len(sentences), 512):
        tokens = tokenizer(sentences[start:start+512], truncation=False, padding=False)
        lengths.extend(map(len, tokens["input_ids"]))
    values = np.array(lengths)
    report[name] = {
        "count": len(lengths),
        "minimum": int(values.min()),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "maximum": int(values.max()),
        "truncation": {
            str(cap): {
                "examples_over_limit": int((values > cap).sum()),
                "percentage": float((values > cap).mean()*100),
                "discarded_tokens": int(np.maximum(values-cap, 0).sum())
            } for cap in (64, 96, 128)
        }
    }
(root / "token-length-statistics.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
