"""Opt-in torchrun entry point for Qwen3.8-27B action and general co-training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch
import torch.distributed as dist
import yaml

from .dataset import IndexedDataset, collate
from .evaluate import validate
from .loss import scaled_loss, token_sums
from .qwen_format import load_processor
from .sampler import UpdateSampler
from .settings import DEFAULT, check_index, file_sha, read_config, sources


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=("agent_only", "joint"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--check-world-size", type=int, help="Simulate DP layout with --check-data")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--smoke", action="store_true", help="One real update, no checkpoint")
    group.add_argument("--check-data", action="store_true", help="CPU only; no training or model loading")
    args = parser.parse_args()
    if not args.check_data and (not args.output or args.check_world_size is not None):
        parser.error("training needs --output and uses the actual torchrun world size")
    if args.grad_accum is not None and args.grad_accum < 1:
        parser.error("--grad-accum must be positive")
    return args


def prepare(data, cfg, proc, world):
    fp = proc.sft_sha256
    train, val, hashes = {}, {}, {}
    for name in sources(cfg):
        if not (data / name / "index_report.json").is_file():
            raise FileNotFoundError(f"{name} index missing. Prepare {name} and run sft.build_index --source {name}")
        hashes[name] = check_index(data, name, cfg, fp)
        train[name] = IndexedDataset(data, name, "train", proc, fp)
        val[name] = IndexedDataset(data, name, "val", proc, fp)
    sampler = UpdateSampler(train["agent"].lengths, train["general"].lengths if "general" in train else [],
                            world, cfg["micro_batch"], cfg["grad_accum"], cfg["general_sample_fraction"], cfg["seed"])
    return train, val, sampler, hashes


def counts_for(update, datasets):
    """All ranks have the same index and global update, so no extra collective."""
    counts = {name: 0 for name in datasets}
    for source, i in update:
        counts[source] += datasets[source].target_lengths[i]
    if min(counts.values()) <= 0:
        raise ValueError("update lacks supervision for an enabled data source")
    return counts


def schedule_summary(sampler, train, epoch):
    draws = {"agent": sampler.agent_per_update, "general": sampler.general_per_update}
    summary = {"epoch": epoch + 1, "updates": len(sampler), "global_batch": sampler.batch_size}
    for source, ds in train.items():
        n = draws[source] * len(sampler)
        count = len(ds)
        # A general-data epoch can straddle two shuffled permutations.
        unique = count if source == "agent" else len({i for u in sampler.epoch(epoch)
                                                      for name, i in u if name == source})
        summary[source] = dict(pool=count, per_update=draws[source], draws=n, unique=unique,
                               repeats=n - unique, repeat_fraction=(n - unique) / n)
    return summary


def lr_at(index, steps, cfg):
    """Zero-based optimizer update index; resume needs only the completed step count."""
    warmup = math.ceil(steps * cfg["warmup_ratio"])
    if index < warmup:
        return cfg["learning_rate"] * (index + 1) / warmup
    progress = (index - warmup) / max(1, steps - warmup)
    return cfg["learning_rate"] * 0.5 * (1 + math.cos(math.pi * progress))


def engine_config(cfg, world):
    ds = yaml.safe_load(Path(cfg["zero_config"]).read_text())
    if ds["zero_optimization"]["stage"] != 2 or ds["bf16"]["enabled"] is not True:
        raise ValueError("this runner is for BF16 ZeRO-2 only")
    ds.update(train_micro_batch_size_per_gpu=cfg["micro_batch"],
              gradient_accumulation_steps=cfg["grad_accum"],
              train_batch_size=world * cfg["micro_batch"] * cfg["grad_accum"],
              gradient_clipping=cfg["max_grad_norm"])
    return ds


def train_update(engine, update, train, cfg, rank, world, device, pad):
    counts = counts_for(update, train)
    total = torch.zeros(len(train), device=device, dtype=torch.float64)
    mb = cfg["micro_batch"]
    for micro in range(cfg["grad_accum"]):
        start = (micro * world + rank) * mb
        local = update[start:start+mb]
        names = [name for name, _ in local]
        batch = collate([train[name][i] for name, i in local], pad)
        sums = token_sums(engine, {k: v.to(device) for k, v in batch.items()}, names)
        loss = scaled_loss(sums, counts, cfg["general_loss_weight"], world)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite microbatch loss")
        for j, name in enumerate(train):
            if name in sums:
                total[j] += sums[name].detach()
        # Global denominators already include accumulation. Do not divide by GA again.
        engine.backward(loss, scale_wrt_gas=False)
        engine.step()
    if world > 1:
        dist.all_reduce(total)
    return {name: dict(nll=total[j].item()/counts[name], target_tokens=counts[name])
            for j, name in enumerate(train)}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def publish_state(out, marker, keep_all):
    """Only rotate a preceding checkpoint published by this same training run."""
    path = out / "resume.json"
    previous = json.loads(path.read_text()) if path.is_file() else None
    states = out / "states"
    write_json(states / marker["tag"] / "sft_state.json", marker)
    write_json(path, marker)
    if keep_all or not previous or previous.get("signature") != marker["signature"]:
        return
    prior_step = previous["step"]
    if type(prior_step) is not int or not 0 < prior_step < marker["step"]:
        return
    prior = states / f"update-{prior_step:08d}"
    stamp = prior / "sft_state.json"
    if (prior.name == previous["tag"] and prior.resolve() == prior and stamp.is_file()
            and not stamp.is_symlink() and json.loads(stamp.read_text()) == previous):
        shutil.rmtree(prior)


def checkpoint(engine, out, rank, step, signature, device, keep_all):
    tag = f"update-{step:08d}"
    states = out / "states"
    # All ranks call save_checkpoint. Publish the tag only after each local RNG state is durable.
    if states.is_symlink() or (states / tag).is_symlink():
        raise ValueError("invalid checkpoint directory")
    engine.save_checkpoint(str(states), tag=tag, client_state={"step": step, "signature": signature},
                           save_latest=False)
    torch.save((random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state(device)),
               states / tag / f"rng-{rank}.pt")
    dist.barrier()
    if rank == 0:
        publish_state(out, {"step": step, "tag": tag, "signature": signature}, keep_all)
    dist.barrier()


def restore(engine, out, rank, signature, device):
    marker = json.loads((out / "resume.json").read_text())
    tag = f"update-{marker['step']:08d}"
    if marker["signature"] != signature or marker["tag"] != tag:
        raise ValueError("resume requires the same data, model, configuration and world size")
    path, client = engine.load_checkpoint(str(out / "states"), tag=tag)
    if not path or client["signature"] != signature or client["step"] != marker["step"]:
        raise ValueError("invalid checkpoint")
    prng, cpu, gpu = torch.load(out / "states" / tag / f"rng-{rank}.pt",
                                map_location="cpu", weights_only=True)
    random.setstate(prng)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu, device)
    return marker["step"]


def log(out, **entry):
    line = json.dumps(entry, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (out / "metrics.jsonl").open("a") as f:
        f.write(line + "\n")


def optimizer_groups(model):
    """Bound the transient buffer for ZeRO-2 flattening by grouping whole parameters."""
    groups, pending, elements = [], [], 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if pending and elements + p.numel() > 1_500_000_000:
            groups.append({"params": pending})
            pending, elements = [], 0
        pending.append(p)
        elements += p.numel()
    if pending:
        groups.append({"params": pending})
    return groups


def main():
    args = parse_args()
    cfg = read_config(args.config, args.model, args.mode)
    if args.grad_accum:
        cfg["grad_accum"] = args.grad_accum
    model_path = Path(cfg["model"])
    data = args.data.resolve(strict=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.check_data and args.check_world_size is not None:
        world = args.check_world_size
    zero = engine_config(cfg, world)
    proc = load_processor(model_path)
    train, val, sampler, hashes = prepare(data, cfg, proc, world)
    if args.check_data:
        # Re-read one representative row from every nonempty split for this preflight.
        # Full validation and all row filters run earlier in build_index.
        for split in (train, val):
            for ds in split.values():
                if len(ds):
                    sample = ds[ds.lengths.index(max(ds.lengths))]
                    collate([sample], proc.tokenizer.pad_token_id)
        for epoch in range(cfg["epochs"]):
            print(json.dumps(schedule_summary(sampler, train, epoch)))
        weights = model_path / "model.safetensors.index.json"
        manifest = json.loads(weights.read_text())
        for name in set(manifest["weight_map"].values()):
            if not (model_path / name).is_file():
                raise FileNotFoundError(f"missing weight shard {name}")
        print("CHECK_OK", {s: len(d) for s, d in val.items()})
        return
    if "LOCAL_RANK" not in os.environ or not torch.cuda.is_available():
        raise RuntimeError("use the dedicated torchrun script with BF16-capable CUDA GPUs")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 support required")
    import deepspeed
    from transformers import AutoModelForImageTextToText
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    rank = dist.get_rank()
    out = args.output.resolve()
    if out.is_relative_to(data) or out.is_relative_to(model_path):
        raise ValueError("separate output required, outside data and base model")
    steps = cfg["epochs"] * len(sampler)
    run = dict(config=cfg, data=str(data), index_reports=hashes, processor_sha256=proc.sft_sha256,
               world_size=world, deepspeed=zero, smoke=args.smoke, steps=steps,
               model_index=file_sha(model_path / "model.safetensors.index.json"),
               warmup_steps=math.ceil(steps * cfg["warmup_ratio"]))
    signature = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    if args.resume:
        if json.loads((out / "run.json").read_text()) != run or (out / "model").exists():
            raise ValueError("incompatible resume or final export exists")
    elif rank == 0:
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(out / "run.json", run)
    dist.barrier()
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="sdpa")
    if model.config.model_type != "qwen3_5":
        raise ValueError("expected the Qwen3.8 dense multimodal model")
    model.model.visual.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(optimizer_groups(model),
                                  lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
                                  betas=(0.9, 0.999), eps=1e-8)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=zero)
    done = restore(engine, out, rank, signature, device) if args.resume else 0
    engine.train()
    # Check an output row that is targeted by every sample.
    probe = None
    if args.smoke:
        end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        probe = model.get_output_embeddings().weight[end_id].detach().clone()
    halfway = math.ceil(len(sampler) / 2)
    for epoch in range(done // len(sampler), cfg["epochs"]):
        if rank == 0:
            log(out, sampling=schedule_summary(sampler, train, epoch))
        for i, update in enumerate(sampler.epoch(epoch)):
            step = epoch * len(sampler) + i + 1
            if step <= done:
                continue
            torch.cuda.reset_peak_memory_stats(device)
            start = time.monotonic()
            lr = cfg["learning_rate"] if args.smoke else lr_at(step - 1, steps, cfg)
            for group in engine.optimizer.param_groups:
                group["lr"] = lr
            metrics = train_update(engine, update, train, cfg, rank, world, device, proc.tokenizer.pad_token_id)
            if engine.global_steps != step or any(p.grad is not None for p in model.model.visual.parameters()):
                raise RuntimeError("unexpected update counter or visual encoder gradient")
            grad_norm = float(engine.get_global_grad_norm())
            if not math.isfinite(grad_norm):
                raise FloatingPointError("non-finite gradient norm")
            # Log the maximum memory and slowest update time, not only rank zero.
            elapsed = time.monotonic() - start
            peak = torch.cuda.max_memory_allocated(device) / (1024**3)
            diag = torch.tensor([elapsed, peak], device=device)
            dist.all_reduce(diag, op=dist.ReduceOp.MAX)
            if rank == 0:
                tokens = sum(m["target_tokens"] for m in metrics.values())
                log(out, step=step, epoch=epoch+1, train=metrics, lr=lr,
                    grad_norm=grad_norm, max_peak_gib=diag[1].item(),
                    seconds=diag[0].item(), target_tokens_per_sec=tokens/diag[0].item())
            if args.smoke:
                if torch.equal(probe, model.get_output_embeddings().weight[end_id].detach()):
                    raise RuntimeError("sampled end-token output weights did not change")
                if rank == 0:
                    print("SMOKE_OK")
                return
            if i + 1 in (halfway, len(sampler)):
                metrics = validate(engine.module, val, device)
                if rank == 0:
                    log(out, step=step, validation=metrics)
                checkpoint(engine, out, rank, step, signature, device, cfg["keep_all_states"])
    # ZeRO-2 keeps all parameters replicated. Only one rank writes the final HF model.
    if rank == 0:
        stage = out / "model.partial"
        engine.module.save_pretrained(stage, max_shard_size="4GB")
        proc.save_pretrained(stage)
        stage.rename(out / "model")
        print("TRAIN_OK", out / "model", flush=True)
    dist.barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
