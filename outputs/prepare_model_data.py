import os
os.environ["HF_HOME"] = os.path.abspath("work/hf-cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"
import json, hashlib
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from datasets import load_dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

root = Path("outputs")
api = HfApi()
model_revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
data_revision = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
print("Revisions:", model_revision, data_revision, flush=True)
model_dir = root / "model-gpt2"
snapshot_download("openai-community/gpt2", revision=model_revision, local_dir=str(model_dir),
    allow_patterns=["config.json","model.safetensors","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"], max_workers=3)
print("Model download complete", flush=True)
data = load_dataset("nyu-mll/glue", "sst2", revision=data_revision)
indices = list(range(len(data["train"])))
train_indices, valid_indices = train_test_split(indices, test_size=0.1, random_state=42,
    stratify=data["train"]["label"])
train_indices, valid_indices = sorted(train_indices), sorted(valid_indices)
assert not set(train_indices) & set(valid_indices)
assert len(train_indices)+len(valid_indices)==len(indices)
validation_texts = {data["train"][i]["sentence"] for i in valid_indices}
removed_indices = [i for i in train_indices if data["train"][i]["sentence"] in validation_texts]
train_indices = [i for i in train_indices if data["train"][i]["sentence"] not in validation_texts]
splits = DatasetDict(train=data["train"].select(train_indices),
    validation=data["train"].select(valid_indices), final_eval=data["validation"])
assert all(set(s["label"]) == {0,1} for s in splits.values())
splits.save_to_disk(str(root/"sst2-fixed"))
(root/"sst2-split-indices.json").write_text(json.dumps({
    "train_original_positions":train_indices,"validation_original_positions":valid_indices,
    "removed_train_positions_exact_validation_duplicates":removed_indices,"final_eval_source":"official validation","seed":42},indent=2),encoding="utf-8")
stats = {name:{"count":len(s),"label_0":s["label"].count(0),"label_1":s["label"].count(1)}
    for name,s in splits.items()}
texts = {name:set(s["sentence"]) for name,s in splits.items()}
overlaps = {f"{a}__{b}":len(texts[a]&texts[b]) for a,b in
    [("train","validation"),("train","final_eval"),("validation","final_eval")]}
tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), num_labels=2, local_files_only=True)
assert model.config.n_layer == 12
assert len(tokenizer("A good movie.")["input_ids"]) > 0
manifest={"date":"2026-11-25","model":"openai-community/gpt2","model_revision":model_revision,
    "dataset":"nyu-mll/glue","dataset_config":"sst2","dataset_revision":data_revision,
    "split_seed":42,"internal_validation_fraction_before_overlap_removal":0.1,"removed_training_rows":len(removed_indices),"statistics":stats,
    "exact_sentence_overlap":overlaps,"local_model_load":"PASS",
    "note":"Classification head is newly initialized. Official validation is held out as final evaluation."}
(root/"data-model-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(json.dumps(manifest,indent=2),flush=True)


