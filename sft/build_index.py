"""Index every decision with the actual student processor, without loading weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from .qwen_format import encode, fingerprint, load_processor
from .settings import DEFAULT, file_sha, limits, read_config, sources


def length_flags(info, source, cfg):
    flags = []
    if info["total_tokens"] > cfg["max_length"]:
        flags.append("total_over_limit")
    if source == "agent":
        if info["image_count"] > cfg["agent_max_images"]:
            flags.append("image_over_limit")
        if info["target_tokens"] > cfg["agent_max_tokens"]:
            flags.append("target_over_limit")
        if info["prompt_tokens"] + cfg["agent_max_tokens"] > 73728:
            flags.append("cannot_reserve")
    return flags


def index_split(root, dest, source, split, proc, fp, cfg, seen, partitions, rejects):
    rejected, flags = Counter(), Counter()
    maxima, totals = Counter(), Counter()
    offset = accepted = 0
    with (root / f"{split}.jsonl").open("rb") as src, (dest / f"{split}.index.jsonl").open("w") as out:
        for n, raw in enumerate(src, 1):
            row = json.loads(raw)
            key = row["id"]
            if key in seen or row["source"] != source:
                raise ValueError(f"duplicate id or incorrect source at {source}/{split}:{n}")
            seen.add(key)
            group = row["group_id"]
            if partitions.setdefault(group, split) != split:
                raise ValueError(f"group appears in both splits: {group}")
            entry = dict(id=key, source=source, offset=offset, sha256=hashlib.sha256(raw).hexdigest(),
                         processor_sha256=fp)
            offset += len(raw)
            reason = None
            try:
                batch, info = encode(row, root, proc)
                if int(batch["labels"][:, 1:].ne(-100).sum()) != info["target_tokens"] or not info["target_tokens"]:
                    raise ValueError("invalid target count")
                del batch
                problems = length_flags(info, source, cfg)
                flags.update(problems)
                fatal = [p for p in problems if p != "cannot_reserve" or cfg["require_full_reserve"]]
                if fatal:
                    reason = fatal[0]
                entry.update(info)
            except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
                reason = "encode_" + type(exc).__name__
                entry["detail"] = str(exc)[:200]
            if reason:
                rejected[reason] += 1
                rejects.write(json.dumps(dict(entry, split=split, reason=reason), ensure_ascii=False) + "\n")
                continue
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            accepted += 1
            for k in ("total_tokens", "target_tokens", "prompt_tokens", "image_count"):
                totals[k] += info[k]
                maxima[k] = max(maxima[k], info[k])
    return dict(accepted=accepted, rejected=dict(rejected), flags=dict(flags),
                totals=dict(totals), maxima=dict(maxima))


def build(data, source, cfg, proc, fp):
    root = data / source
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"missing or invalid source {root}")
    report = dict(source=source, limits=limits(cfg), processor_sha256=fp, splits={}, files={})
    seen, partitions = set(), {}
    with tempfile.TemporaryDirectory(dir=root, prefix=".index-") as tmp:
        dest = Path(tmp)
        with (dest / "index_rejects.jsonl").open("w") as bad:
            for split in ("train", "val"):
                report["splits"][split] = index_split(root, dest, source, split, proc, fp, cfg, seen, partitions, bad)
                report["files"][f"{split}.jsonl"] = file_sha(root / f"{split}.jsonl")
                report["files"][f"{split}.index.jsonl"] = file_sha(dest / f"{split}.index.jsonl")
        serialized = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2)
        (dest / "index_report.json").write_text(serialized + "\n")
        for name in ("train.index.jsonl", "val.index.jsonl", "index_rejects.jsonl", "index_report.json"):
            (dest / name).replace(root / name)
    print(json.dumps(report["splits"], ensure_ascii=False), flush=True)
    if not report["splits"]["train"]["accepted"]:
        raise ValueError(f"no eligible {source} training rows, inspect index_rejects.jsonl")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", choices=("agent", "general"))
    args = parser.parse_args()
    cfg = read_config(args.config, args.model)
    model = Path(cfg["model"])
    proc, fp = load_processor(model), fingerprint(model)
    for source in ([args.source] if args.source else sources(cfg)):
        print("Indexing", source, flush=True)
        build(args.data, source, cfg, proc, fp)


if __name__ == "__main__":
    main()
