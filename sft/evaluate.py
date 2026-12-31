"""Teacher-forced validation and separate offline scoring of student predictions."""
import argparse
import json
from pathlib import Path
import re


def validate(model, datasets, device):
    """Use the unwrapped ZeRO-2 model: ranks can handle unequal validation counts."""
    import torch
    import torch.distributed as dist
    from .loss import token_sums

    distributed = dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    was_training = model.training
    metrics = {}
    try:
        model.eval()
        with torch.no_grad():
            for source, split in datasets.items():
                stats = torch.zeros(2, device=device, dtype=torch.float64)
                for i in range(rank, len(split), world):
                    batch = {k: v.to(device) for k, v in split[i].items()}
                    stats[0] += token_sums(model, batch, [source])[source]
                    stats[1] += split.target_lengths[i]
                if distributed:
                    dist.all_reduce(stats)
                if stats[1]:
                    value = (stats[0] / stats[1]).item()
                    if not torch.isfinite(stats).all():
                        raise FloatingPointError("non-finite validation loss")
                    metrics[source] = {"nll": value, "target_tokens": int(stats[1]), "rows": len(split)}
    finally:
        model.train(was_training)
    return metrics


# Expected decoded assistant tail, with or without the final end marker.
CALL = re.compile(r"<tool_call>\n<function=bash>\n<parameter=command>\n(.*?)"
                  r"\n</parameter>\n</function>\n</tool_call>(?:<\|im_end\|>)?\s*\Z", re.S)


def command(text):
    if text.count("<tool_call>") != 1 or text.count("</parameter>") != 1:
        return None
    match = CALL.search(text)
    if match and match[1].strip():
        return match[1]
    return None


def score(data, predictions, review):
    """Score only the indexed validation rows. Never run any predicted command."""
    root = data / "agent"
    with (root / "val.index.jsonl").open() as f:
        expected = {r["id"]: r for r in map(json.loads, f)}
    if not expected:
        raise ValueError("empty validation index")
    seen = {}
    with predictions.open() as f:
        for line in f:
            row = json.loads(line)
            key = row["id"]
            if key not in expected or key in seen or not isinstance(row["text"], str):
                raise ValueError("unknown, duplicated or malformed prediction")
            seen[key] = command(row["text"])
    parsed = exact = 0
    with (root / "val.jsonl").open("rb") as raw, review.open("x") as out:
        for key, meta in expected.items():
            raw.seek(meta["offset"])
            row = json.loads(raw.readline())
            if row["id"] != key:
                raise ValueError("stale index")
            gold = row["messages"][-1]["tool_calls"][0]["function"]["arguments"]["command"]
            ok = seen.get(key) is not None
            matched = seen.get(key) == gold
            parsed += ok
            exact += matched
            out.write(json.dumps(dict(id=key, missing=key not in seen, valid_bash_call=ok,
                                     command_exact=matched), ensure_ascii=False) + "\n")
    n = len(expected)
    return dict(rows=n, missing=n - len(seen), valid_bash_call_rate=parsed/n, command_exact_rate=exact/n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.data, args.predictions, args.review)))
