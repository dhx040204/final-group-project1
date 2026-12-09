import torch, numpy, transformers, datasets, peft, accelerate, sklearn
from transformers import GPT2Config, GPT2ForSequenceClassification
from peft import LoraConfig, TaskType, get_peft_model
from datasets import Dataset
from sklearn.metrics import accuracy_score
from accelerate import Accelerator
for module in (torch,numpy,transformers,datasets,peft,accelerate,sklearn):
    print(module.__name__, module.__version__)
assert torch.cuda.is_available()
config = GPT2Config(vocab_size=100, n_positions=32, n_embd=32, n_layer=2, n_head=2, num_labels=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
model = GPT2ForSequenceClassification(config)
model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=4, lora_alpha=4, target_modules=["c_attn", "c_proj", "c_fc"], fan_in_fan_out=True))
model.cuda().train()
ids = torch.randint(1,100,(2,16),device="cuda")
out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=torch.tensor([0,1],device="cuda"))
assert torch.isfinite(out.loss).item()
out.loss.backward()
assert any(p.grad is not None and p.grad.abs().sum().item()>0 for n,p in model.named_parameters() if "lora_" in n)
torch.cuda.synchronize()
assert len(Dataset.from_dict({"text":["good","bad"],"label":[1,0]}))==2
assert accuracy_score([0,1],[0,1])==1
assert Accelerator().device.type=="cuda"
assert numpy.array([1,2]).sum()==3
print("PASS: imports, Dataset, metrics, Accelerator, GPT-2 LoRA CUDA forward/backward")

