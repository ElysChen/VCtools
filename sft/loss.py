"""Causal target-token sums and source-wise normalization for one global update."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_ce(logits, targets):
    return F.cross_entropy(logits.float(), targets, reduction="sum", ignore_index=-100)


def token_sums(model, batch, sources):
    """Sum CE per source without projecting all the prompt tokens to vocabulary.

    Qwen accepts one shared vector of LM-head positions for the microbatch.
    At batch size >1 take the union of supervised columns, then apply the
    per-row label masks. Never pass labels to the model for another shift.
    """
    labels = batch["labels"]
    if labels.ndim != 2 or labels.size(0) != len(sources) or not sources:
        raise ValueError("need one source per nonempty row")
    if any(s not in ("agent", "general") for s in sources):
        raise ValueError("unknown supervision source")
    valid = labels[:, 1:] != -100
    if (labels[:, 0] != -100).any() or not valid.any(dim=1).all():
        raise ValueError("each row needs a prefix and at least one supervised next token")
    positions = torch.where(valid.any(dim=0))[0]
    targets = labels[:, 1:].index_select(1, positions)
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs, use_cache=False, logits_to_keep=positions).logits
    if logits.shape[:2] != targets.shape:
        raise ValueError("model must support selecting logits by position")
    sums = {}
    for source, row, ids in zip(sources, logits.unbind(), targets.unbind()):
        # Keep the large vocabulary projection in model dtype. Recompute just
        # one 128-token FP32 CE block at a time in backward.
        for x, y in zip(row.split(128), ids.split(128)):
            if torch.is_grad_enabled() and x.requires_grad:
                value = checkpoint(_chunk_ce, x, y, use_reentrant=False)
            else:
                value = _chunk_ce(x, y)
            sums[source] = sums.get(source, 0) + value
    return sums


def scaled_loss(sums, counts, general_loss_weight, world_size):
    """Weight local sums by global valid-token counts for the entire update.

    Counts span all DP ranks and accumulation steps. A microbatch may contain
    just one source. Compensate for DP gradient averaging here, but leave any
    engine-specific gradient-accumulation scaling to the caller.
    """
    if not 0 <= general_loss_weight < 1 or world_size < 1:
        raise ValueError("invalid loss weight or data-parallel world size")
    weights = {"agent": 1 - general_loss_weight, "general": general_loss_weight}
    if not sums or not sums.keys() <= weights.keys():
        raise ValueError("missing or unexpected source sums")
    for name, weight in weights.items():
        if (weight or name in sums) and counts.get(name, 0) <= 0:
            raise ValueError(f"missing global target tokens for {name}")
    return sum(value * (world_size * weights[name] / counts[name])
               for name, value in sums.items())
