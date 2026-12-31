"""Run configuration and immutable index contracts shared by CPU/GPU entry points."""
import hashlib
import json
import math
from pathlib import Path

import yaml


DEFAULT = Path(__file__).resolve().parent / "configs" / "qwen38_27b.yaml"
LIMITS = ("max_length", "agent_max_images", "agent_max_tokens", "require_full_reserve")


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_config(path, model=None, mode=None):
    cfg = yaml.safe_load(path.read_text())
    if model is not None:
        cfg["model"] = str(model)
    if mode is not None:
        cfg["mode"] = mode
    cfg["model"] = str(Path(cfg["model"]).resolve(strict=True))
    cfg["zero_config"] = str((path.parent / cfg["zero_config"]).resolve(strict=True))
    if cfg["mode"] not in ("agent_only", "joint"):
        raise ValueError("unknown mode")
    for key in ("epochs", "micro_batch", "grad_accum", "max_length", "agent_max_tokens", "agent_max_images"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"expected positive integer {key}")
    for key in ("general_sample_fraction", "general_loss_weight"):
        if cfg["mode"] == "agent_only":
            cfg[key] = 0.0
        elif not 0 < cfg[key] < 1:
            raise ValueError(f"joint mode requires 0 < {key} < 1")
    if not (0 <= cfg["warmup_ratio"] < 1 and 0 < cfg["learning_rate"] and cfg["max_grad_norm"] > 0
            and cfg["weight_decay"] >= 0 and type(cfg["require_full_reserve"]) is bool
            and type(cfg["keep_all_states"]) is bool
            and all(math.isfinite(cfg[k]) for k in ("learning_rate", "weight_decay", "max_grad_norm"))):
        raise ValueError("invalid optimizer or reserve settings")
    if cfg["max_length"] > 73728 or cfg["agent_max_images"] > 9 or cfg["agent_max_tokens"] > 16384:
        raise ValueError("limits exceed the deployment contract")
    return cfg


def sources(cfg):
    return ("agent", "general") if cfg["mode"] == "joint" else ("agent",)


def limits(cfg):
    return {key: cfg[key] for key in LIMITS}


def check_index(data, source, cfg, fingerprint):
    root = data / source
    info = json.loads((root / "index_report.json").read_text())
    if info["limits"] != limits(cfg) or info["processor_sha256"] != fingerprint:
        raise ValueError(f"rebuild {source} index after changing processor or length limits")
    for name, digest in info["files"].items():
        if digest != file_sha(root / name):
            raise ValueError(f"{source}/{name} changed since indexing")
    if not info["splits"]["train"]["accepted"]:
        raise ValueError(f"empty {source} training split")
    return file_sha(root / "index_report.json")
