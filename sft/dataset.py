"""Lazy, byte-addressed Qwen datasets and right-padded, non-packed batches."""
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .qwen_format import encode


class IndexedDataset(Dataset):
    """Trust the split only after checking model, row, media and length fingerprints."""

    def __init__(self, data_dir: Path, source: str, split: str, processor, processor_sha256: str):
        if source not in ("agent", "general") or split not in ("train", "val"):
            raise ValueError("unknown source or split")
        if processor.sft_sha256 != processor_sha256:
            raise ValueError("processor fingerprint differs from the expected version")
        self.processor = processor
        self.root = Path(data_dir) / source
        self.path = self.root / f"{split}.jsonl"
        self.entries = []
        size = self.path.stat().st_size
        seen = set()
        with (self.root / f"{split}.index.jsonl").open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if (rec["processor_sha256"] != processor_sha256 or rec["source"] != source
                        or rec["id"] in seen or not 0 <= rec["offset"] < size
                        or rec["target_tokens"] < 1 or rec["prompt_tokens"] < 1
                        or rec["total_tokens"] < rec["target_tokens"] + rec["prompt_tokens"]):
                    raise ValueError(f"inconsistent {source}/{split} index entry {rec['id']}")
                seen.add(rec["id"])
                self.entries.append(rec)
        self.lengths = [rec["total_tokens"] for rec in self.entries]
        self.target_lengths = [rec["target_tokens"] for rec in self.entries]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        rec = self.entries[index]
        with self.path.open("rb") as f:
            f.seek(rec["offset"])
            line = f.readline()
        if sha256(line).hexdigest() != rec["sha256"]:
            raise ValueError(f"data changed after indexing {rec['id']}")
        row = json.loads(line)
        if (row["id"], row["source"]) != (rec["id"], rec["source"]):
            raise ValueError(f"indexed row does not match {rec['id']}")
        batch, info = encode(row, self.root, self.processor)
        if any(rec[key] != value for key, value in info.items()):
            raise ValueError(f"encoded lengths changed for {rec['id']}")
        return batch


def collate(rows, pad_token_id: int):
    """Right pad language tensors; concatenate Qwen image patches in prompt order."""
    if not rows or pad_token_id is None:
        raise ValueError("empty batch or missing pad token")
    pads = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100,
            "mm_token_type_ids": 0}
    visual = {"pixel_values", "image_grid_thw"}
    for row in rows:
        if (row.keys() - visual != pads.keys() or len(row.keys() & visual) == 1
                or row["input_ids"].size(0) != 1):
            raise ValueError("expected a single Qwen3.8 processor row")
    result = {key: pad_sequence([r[key][0] for r in rows], batch_first=True, padding_value=fill)
              for key, fill in pads.items()}
    for key in visual:
        tensors = [r[key] for r in rows if key in r]
        if tensors:
            result[key] = torch.cat(tensors, dim=0)
    return result
