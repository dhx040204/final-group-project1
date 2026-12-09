"""Layer-wise LoRA configurations and a read-only audit of the installed adapters."""

import json
import re
from pathlib import Path


GROUP_RANKS = {
    "uniform": (4, 4, 4),
    "shallow": (8, 2, 2),
    "middle": (2, 8, 2),
    "deep": (2, 2, 8),
}
# GPT-2 Small uses Conv1D weights stored as [input_features, output_features].
PROJECTIONS = {
    "attn.c_attn": (768, 2304),
    "attn.c_proj": (768, 768),
    "mlp.c_fc": (768, 3072),
    "mlp.c_proj": (3072, 768),
}
TRANSFORMER_PREFIX = "base_model.model.transformer.h"
HEAD_PREFIX = "base_model.model.score"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate_name(name):
    # These names become filenames on both Windows and POSIX, including on resume.
    _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name)
             and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", name, re.I),
             f"Invalid scheme name {name!r}; use a portable name with letters, digits, '-' or '_'.")


def _validate_scheme(scheme):
    _require(isinstance(scheme, dict) and set(scheme) == {"name", "block_ranks"},
             "Expected a scheme object with exactly 'name' and 'block_ranks'.")
    name = scheme["name"]
    _validate_name(name)
    ranks = scheme["block_ranks"]
    _require(isinstance(ranks, list) and len(ranks) == 12
             and all(type(rank) is int and rank > 0 for rank in ranks),
             f"Scheme {name!r} must specify exactly 12 positive integer block ranks.")
    _require(sum(ranks) == 48, f"Scheme {name!r}: block ranks must sum to 48, got {sum(ranks)}.")
    if name.casefold() in GROUP_RANKS:
        _require(name in GROUP_RANKS, f"Use lowercase for built-in scheme {name.casefold()!r}.")
        expected = [rank for rank in GROUP_RANKS[name] for _ in range(4)]
        _require(ranks == expected, f"Built-in scheme {name!r} must use block ranks {expected}.")


def load_scheme(name: str) -> dict:
    """Load rank_configs/<name>.json, or construct A's uniform control."""
    _validate_name(name)
    if name == "uniform":
        return {"name": "uniform", "block_ranks": [4] * 12}
    config_path = Path(__file__).with_name("rank_configs") / f"{name}.json"
    _require(config_path.is_file(), f"No rank configuration found at {config_path}.")
    scheme = json.loads(config_path.read_text(encoding="utf-8-sig"))
    _validate_scheme(scheme)
    _require(scheme["name"] == name, f"{config_path.name} declares {scheme['name']!r}.")
    return scheme


def build_lora_config(scheme: dict, dropout: float):
    """Return A's LoRA configuration, with rank/alpha overrides only when requested."""
    from peft import LoraConfig, TaskType

    _validate_scheme(scheme)
    overrides = {}
    if scheme["name"] != "uniform":
        # PEFT matches regex suffixes against unwrapped module names. Leave the
        # leading transformer prefix out so both older and newer matchers work.
        patterns = {
            re.escape(f"h.{index}.{projection}"): rank
            for index, rank in enumerate(scheme["block_ranks"])
            for projection in PROJECTIONS
        }
        overrides = {"rank_pattern": patterns, "alpha_pattern": patterns.copy()}
    return LoraConfig(
        task_type=TaskType.SEQ_CLS, r=4, lora_alpha=4, lora_dropout=dropout,
        target_modules=["c_attn", "c_proj", "c_fc"], bias="none",
        fan_in_fan_out=True, modules_to_save=["score"], **overrides,
    )


def _check_weight(tensor, shape, trainable, path):
    _require(list(tensor.shape) == list(shape),
             f"{path}: expected shape {shape}, got {list(tensor.shape)}.")
    _require(tensor.requires_grad == trainable,
             f"{path}: expected requires_grad={trainable}, got {tensor.requires_grad}.")


def audit_model(model, scheme: dict) -> dict:
    """Read actual PEFT modules and parameters. Raise on any deviation from the design."""
    _validate_scheme(scheme)
    layers = {
        path: module for path, module in model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B")
    }
    expected_paths = {
        f"{TRANSFORMER_PREFIX}.{index}.{projection}"
        for index in range(12) for projection in PROJECTIONS
    }
    _require(set(layers) == expected_paths,
             f"Unexpected adapter locations: missing={sorted(expected_paths - layers.keys())}, "
             f"extra={sorted(layers.keys() - expected_paths)}.")

    rows, expected_trainable = [], {}
    for index, expected_rank in enumerate(scheme["block_ranks"]):
        for projection, (in_features, out_features) in PROJECTIONS.items():
            path = f"{TRANSFORMER_PREFIX}.{index}.{projection}"
            layer = layers[path]
            _require(set(layer.lora_A) == {"default"} and set(layer.lora_B) == {"default"},
                     f"{path}: expected only the default adapter.")
            _require(layer.fan_in_fan_out, f"{path}: GPT-2 Conv1D needs fan_in_fan_out=True.")
            _require(list(layer.active_adapters) == ["default"]
                     and not layer.disable_adapters and not layer.merged,
                     f"{path}: default adapter must be active, enabled and unmerged.")
            rank = layer.r["default"]
            alpha = layer.lora_alpha["default"]
            scaling = layer.scaling["default"]
            _require(rank == expected_rank and alpha == rank and scaling == 1.0,
                     f"{path}: expected r/alpha/scale={expected_rank}/{expected_rank}/1, "
                     f"got {rank}/{alpha}/{scaling}.")
            original = layer.get_base_layer().weight
            a_weight = layer.lora_A["default"].weight
            b_weight = layer.lora_B["default"].weight
            a_name, b_name = (f"{path}.lora_{side}.default.weight" for side in ("A", "B"))
            _check_weight(original, (in_features, out_features), False, path)
            _check_weight(a_weight, (rank, in_features), True, a_name)
            _check_weight(b_weight, (out_features, rank), True, b_name)
            expected_trainable[a_name] = a_weight.numel()
            expected_trainable[b_name] = b_weight.numel()
            rows.append({
                "block_index": index, "module_path": path, "rank": rank, "alpha": alpha,
                "scaling": scaling, "base_shape": list(original.shape),
                "fan_in_fan_out": layer.fan_in_fan_out,
                "a_shape": list(a_weight.shape), "b_shape": list(b_weight.shape),
                "base_requires_grad": original.requires_grad,
                "a_requires_grad": a_weight.requires_grad, "b_requires_grad": b_weight.requires_grad,
                "trainable_parameters": a_weight.numel() + b_weight.numel(),
            })

    parameters = dict(model.named_parameters())
    head = model.get_submodule(HEAD_PREFIX)
    _require(set(head.modules_to_save) == {"default"} and list(head.active_adapters) == ["default"]
             and not head.disable_adapters,
             "The trainable default classification head must be active and enabled.")
    head_name = f"{HEAD_PREFIX}.modules_to_save.default.weight"
    frozen_head_name = f"{HEAD_PREFIX}.original_module.weight"
    for name, trainable in ((head_name, True), (frozen_head_name, False)):
        _require(name in parameters, f"Missing expected classification head tensor {name}.")
        _check_weight(parameters[name], (2, 768), trainable, name)
    lora_count = sum(expected_trainable.values())
    head_count = parameters[head_name].numel()
    expected_trainable[head_name] = head_count
    trainable = {name: param.numel() for name, param in parameters.items() if param.requires_grad}
    _require(trainable == expected_trainable,
             f"Trainable tensor mismatch: missing={sorted(expected_trainable.keys() - trainable)}, "
             f"extra={sorted(trainable.keys() - expected_trainable)}.")
    _require((lora_count, head_count, sum(trainable.values())) == (589824, 1536, 591360),
             "Trainable parameter budget differs from A's GPT-2 Small baseline.")

    return {
        "name": scheme["name"], "block_ranks": list(scheme["block_ranks"]),
        "total_trainable": sum(trainable.values()), "lora_trainable": lora_count,
        "head_trainable": head_count, "trainable_tensors": trainable,
        "adapted_modules": list(layers), "modules": rows,
        "head": {
            "trainable_name": head_name, "frozen_name": frozen_head_name,
            "shape": list(parameters[head_name].shape),
            "active_requires_grad": parameters[head_name].requires_grad,
            "original_requires_grad": parameters[frozen_head_name].requires_grad,
        },
        "all_other_parameters_frozen": True,
        "frozen_tensor_count": len(parameters) - len(trainable),
    }


def compare_uniform(audit: dict, A_audit: dict) -> dict:
    """Compare the uniform control's live inventory with A's archived audit JSON."""
    _require(audit["name"] == "uniform", "Only the uniform control can be compared to A's audit.")
    for key in ("total_trainable", "trainable_tensors"):
        _require(audit[key] == A_audit[key], f"Uniform {key} differs from A's archived audit.")
    _require(sorted(audit["adapted_modules"]) == sorted(A_audit["adapted_modules"]),
             "Uniform adapter locations differ from A's archived audit.")
    return {
        "status": "PASS",
        "total_trainable": audit["total_trainable"],
        "matched_trainable_tensors": len(audit["trainable_tensors"]),
        "matched_adapted_modules": len(audit["adapted_modules"]),
        "same_module_order": audit["adapted_modules"] == A_audit["adapted_modules"],
    }
