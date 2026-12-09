"""Offline preflight for A's GPT-2/SST-2 data, interpreter and pinned packages.

An independent reference may be A's trusted package checksum manifest or a
JSON mapping of relative file paths to trusted SHA-256 hex values. A local git
checkout of A's commit can supply reference identities for its tracked files.
No final-evaluation data is opened and no training or network IO is performed.
"""

import argparse
import hashlib
import importlib.metadata as meta
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import zipfile


REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
WEIGHT_SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
TORCH = "2.12.0.dev20260408+cu128"
RELEASE_SHA = "59a8a90a59af0c358e7f34e3023b3561071df243898d3c599f761ec49c484ae7"
LOCK_SHA = "7a42a2ec66cee47582c3d791fbf0266a33cd864b3b35198b29c2cff00a22d34f"
SPLIT_META = {"train": ("a873a150734b859c", 26773, 33770),
              "validation": ("c7c3424114d0fdc9", 2978, 3757)}
MODEL_FILES = ("model.safetensors", "config.json", "tokenizer_config.json",
               "tokenizer.json", "merges.txt", "vocab.json")
STAGE = ("requirements-lock.txt", "data-model-manifest.json", "baseline-full-seed42/config.json",
         "baseline-full-seed42/parameter-audit.json", "sst2-split-indices.json")
SPLITS = ("train", "validation")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def manifest(path):
    if path is None:
        return {}
    ref = load(path)
    if isinstance(ref, dict) and "files" in ref:
        ref = ref["files"]
    if isinstance(ref, list):
        ref = {row["path"]: row["sha256"] for row in ref}
    result = {}
    for name, value in ref.items():
        if isinstance(value, dict):
            value = value.get("sha256")
        if isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value):
            name = name.replace("\\", "/").removeprefix("./").removeprefix("outputs/")
            result[name] = value.lower()
    return result


def release_manifest(archive):
    """Trust A's complete release ZIP by its external checksum; stream only the requested files."""
    if hash_file(archive)[0] != RELEASE_SHA:
        raise ValueError("Complete handoff ZIP differs from A's v0.1-baseline SHA-256")
    allowed = set(STAGE) | {"model-gpt2/" + name for name in MODEL_FILES}
    for split in SPLITS:
        for name in ("state.json", "dataset_info.json", "data-00000-of-00001.arrow"):
            allowed.add(f"sst2-fixed/{split}/{name}")
    result = {}
    with zipfile.ZipFile(archive) as content:
        for obj in content.infolist():
            name = obj.filename.replace("\\", "/")
            parts = name.split("/")
            if "outputs" not in parts:
                continue
            rel = "/".join(parts[parts.index("outputs") + 1:])
            if rel in allowed:
                if rel in result:
                    raise ValueError(f"Duplicate release member: {rel}")
                with content.open(obj) as fp:
                    result[rel] = hashlib.file_digest(fp, "sha256").hexdigest()
    return result


def tracked_id(git, rel, revision):
    """Look up only the exact path in local git; pointers identify materialized LFS bytes."""
    cmd = ["git", "-C", str(git), "cat-file"]
    spec = f"{revision}:outputs/{rel}"
    sha = subprocess.run(["git", "-C", str(git), "rev-parse", "--verify", spec], capture_output=True)
    if sha.returncode:
        return None
    oid = sha.stdout.decode().strip()
    size = int(subprocess.check_output([*cmd, "-s", spec]))
    if size < 400:
        blob = subprocess.check_output([*cmd, "blob", spec])
        if blob.startswith(b"version https://git-lfs.github.com/spec/v1"):
            m = re.search(rb"(?m)^oid sha256:([0-9a-f]{64})$", blob)
            if not m:
                raise ValueError(f"Invalid LFS pointer for {rel}")
            return ("sha256", m.group(1).decode())
    return ("git_sha256" if len(oid) == 64 else "git_sha1", oid)


def hash_file(path, git_alg=None):
    digest = hashlib.sha256()
    git = None
    if git_alg:
        git = hashlib.new(git_alg)
        git.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
            if git:
                git.update(chunk)
    return digest.hexdigest(), git.hexdigest() if git else None


def inventory(assets, ref, git, rev):
    rows, issues = {}, []
    needed = [*STAGE, *(f"model-gpt2/{x}" for x in MODEL_FILES)]
    for split in SPLITS:
        folder = assets / "sst2-fixed" / split
        prefix = f"sst2-fixed/{split}/"
        needed += [prefix + "state.json", prefix + "dataset_info.json"]
        if (folder / "state.json").is_file():
            names = [v["filename"] for v in load(folder / "state.json")["_data_files"]]
            if not names or any(not re.fullmatch(r"data-[0-9]+-of-[0-9]+\.arrow", n) for n in names):
                raise ValueError(f"Unexpected data file names in {prefix}state.json")
            needed.extend(prefix + n for n in names)
    for rel in needed:
        path = assets / rel
        if not path.resolve().is_relative_to(assets.resolve()) or not path.is_file():
            issues.append(f"missing file or unexpected path: {rel}")
            continue
        reference = None
        if rel == "model-gpt2/model.safetensors":
            reference = ("sha256", WEIGHT_SHA)
        elif rel == "requirements-lock.txt":
            reference = ("normalized_text_sha256", LOCK_SHA)
        elif rel in ref:
            reference = ("sha256", ref[rel])
        elif git and not rel.startswith("model-gpt2/"):
            reference = tracked_id(git, rel, rev)
        algorithm = reference[0] if reference else None
        sha, git_id = hash_file(path, algorithm.removeprefix("git_") if algorithm and algorithm.startswith("git_") else None)
        actual = git_id if algorithm and algorithm.startswith("git_") else sha
        if algorithm == "normalized_text_sha256":
            normalized = path.read_text(encoding="utf-8-sig").rstrip() + "\n"
            actual = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        status = "unverified" if not reference else "pass" if actual == reference[1] else "mismatch"
        if status != "pass":
            issues.append(f"{status} identity: {rel}")
        rows[rel] = {"sha256": sha, "verification": status, "reference_algorithm": algorithm,
                     "reference_digest": reference[1] if reference else None}
    return rows, issues


def split_semantics(assets):
    reports, issues = {}, []
    for name, (fingerprint, negatives, positives) in SPLIT_META.items():
        folder = assets / "sst2-fixed" / name
        state_file = folder / "state.json"
        if not state_file.is_file():
            continue
        try:
            from datasets import load_from_disk
            state = load(state_file)
            require_names = [item["filename"] for item in state["_data_files"]]
            if require_names != ["data-00000-of-00001.arrow"]:
                issues.append(f"{name} split shard names differ")
                continue
            ds = load_from_disk(str(folder))
            counts = [0, 0]
            for start in range(0, len(ds), 4096):
                for label in ds[start:start + 4096]["label"]:
                    if label not in (0, 1):
                        raise ValueError(f"unexpected label {label!r}")
                    counts[label] += 1
            observed_fp = state["_fingerprint"]
            reports[name] = {"rows": len(ds), "labels": counts, "state_fingerprint": observed_fp,
                             "expected_fingerprint": fingerprint}
            if observed_fp != fingerprint or counts != [negatives, positives]:
                issues.append(f"{name} fingerprint or label counts differ")
        except Exception as exc:
            issues.append(f"{name} split validation: {type(exc).__name__}: {exc}")
    return reports, issues


def environment(lock):
    versions, issues = {}, []
    if platform.python_version() != "3.14.3":
        issues.append(f"Python {platform.python_version()} differs from A's 3.14.3")
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        issues.append("A's recorded platform is Windows x64")
    pins = {"torch": TORCH}
    if not lock.exists():
        issues.append("requirements-lock.txt absent")
    else:
        for number, raw in enumerate(lock.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s,;]+)", line)
            if not match:
                issues.append(f"unverified package specification on lock line {number}: {line}")
            else:
                pins[match[1].lower()] = match[2]
    if pins["torch"] != TORCH:
        issues.append(f"lock torch {pins['torch']} differs from project README ({TORCH})")
    for name, pin in pins.items():
        try:
            installed = meta.version(name)
        except meta.PackageNotFoundError:
            installed = None
        versions[name] = {"expected": pin, "installed": installed}
        if installed != pin:
            issues.append(f"{name}: require {pin}, observed {installed}")
    capabilities = {}
    try:
        import torch
        capabilities = {"cuda_available": torch.cuda.is_available(), "version": torch.__version__,
                        "native_bf16": False, "build_cuda": torch.version.cuda}
        if capabilities["cuda_available"]:
            capabilities.update(device=torch.cuda.get_device_name(),
                                native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
            a = torch.ones(8, 8, dtype=torch.float32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                product = a @ a
            capabilities["observed_matmul_dtype"] = str(product.dtype)
            capabilities["matmul_correct"] = bool((product == 8).all())
        if not (capabilities["native_bf16"] and capabilities.get("matmul_correct")
                and capabilities.get("observed_matmul_dtype") == "torch.bfloat16"):
            issues.append("native CUDA BF16 computation not demonstrated")
        if torch.__version__ != TORCH:
            issues.append(f"imported torch {torch.__version__} differs from {TORCH}")
    except (ImportError, TypeError, RuntimeError, OSError) as exc:
        issues.append(f"torch probe: {exc}")
    return {"python": platform.python_version(), "platform": platform.platform(), "versions": versions,
            "cuda_capabilities": capabilities}, issues


def preflight(assets, refs=None, git=None, rev="6ade2dfa7cc414ba2a8442011ec5f88765a8e5e2", archive=None):
    refs = refs or ((assets.parent / "checksums.json") if (assets.parent / "checksums.json").is_file() else None)
    issues = []
    archive_verified = False
    try:
        expected = manifest(refs) if archive is None else release_manifest(archive)
        archive_verified = archive is not None
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as error:
        issues.append(f"reference evidence unavailable or invalid: {error}")
        expected = {}
    try:
        rows, asset_issues = inventory(assets, expected, git, rev)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        rows, asset_issues = {}, [f"input inventory could not be verified: {error}"]
    asset_issues.extend(issues)
    split_records, split_issues = split_semantics(assets)
    asset_issues.extend(split_issues)
    env, env_issues = environment(assets / "requirements-lock.txt")
    return {"purpose": "Offline identity/dependency/CUDA preflight; no model training",
            "model_revision": REV, "weight_hash_source": f"https://huggingface.co/openai-community/gpt2/blob/{REV}/model.safetensors",
            "reference_manifest": str(refs) if refs else None, "git_source_revision": rev if git else None,
            "complete_release_zip_sha256": RELEASE_SHA if archive_verified else None,
            "assets": rows, "split_semantics": split_records, "identity_issues": asset_issues, "environment": env, "environment_issues": env_issues,
            "status": "pass" if not asset_issues and not env_issues else "blocked"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="A's outputs directory")
    parser.add_argument("--references", type=Path, help="Independently trusted SHA-256 manifest")
    parser.add_argument("--git", type=Path, help="Optional existing local repository for tracked inputs")
    parser.add_argument("--revision", default="6ade2dfa7cc414ba2a8442011ec5f88765a8e5e2", help="A's trusted Git commit when using --git")
    parser.add_argument("--release-archive", type=Path, help="Existing complete v0.1-baseline ZIP; validates archived identities directly")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = preflight(args.assets, args.references, args.git, args.revision, args.release_archive)
    with args.report.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(result["status"], len(result["identity_issues"]), "asset issues,", len(result["environment_issues"]), "environment issues")
    sys.exit(0 if result["status"] == "pass" else 2)
