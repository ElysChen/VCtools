"""Deterministic, length-aware schedules for data-parallel optimizer updates."""

import math
from random import Random


class UpdateSampler:
    """Yield lists of (source, row) in [accumulation step, rank, microbatch] order.

    One epoch covers the action pool, padding the last update to its full quota.
    General rows come from a continuous sequence of shuffled permutations. Every
    rank constructs the same schedule, so the caller can compute global token
    counts from the index before loading images or running a forward pass.
    """

    def __init__(self, agent_lengths, general_lengths, world_size, micro_batch,
                 grad_accum, general_sample_fraction, seed):
        for value in (world_size, micro_batch, grad_accum):
            if type(value) is not int or value < 1:
                raise ValueError("world_size, micro_batch and grad_accum must be positive integers")
        if not 0 <= general_sample_fraction < 1:
            raise ValueError("general_sample_fraction must be in [0, 1)")
        self.batch_size = world_size * micro_batch * grad_accum
        n = self.batch_size * general_sample_fraction
        if not math.isclose(n, round(n), rel_tol=0, abs_tol=1e-9):
            raise ValueError("general_sample_fraction must give an integer quota per global update")
        self.general_per_update = round(n)
        self.agent_per_update = self.batch_size - self.general_per_update
        if not self.agent_per_update or (general_sample_fraction and not self.general_per_update):
            raise ValueError("requested source has no slots in the global update")
        if not agent_lengths or (self.general_per_update and not general_lengths):
            raise ValueError("empty training pool for a requested source")
        self.lengths = {"agent": agent_lengths, "general": general_lengths}
        if any(x <= 0 for values in self.lengths.values() for x in values):
            raise ValueError("row lengths must be positive")
        self.seed = seed
        self.micro_batch = micro_batch

    def __len__(self):
        count = len(self.lengths["agent"])
        return (count + self.agent_per_update - 1) // self.agent_per_update

    def _draw(self, source, epoch, quota):
        """Jump straight to the first permutation needed after a restart."""
        count = len(self.lengths[source])
        remaining = len(self) * quota
        if not remaining:
            return
        cycle, offset = divmod(epoch * remaining, count) if source == "general" else (0, 0)
        # Keep action permutations independent of how many rows were padded.
        scope = epoch if source == "agent" else "stream"
        while remaining:
            ids = list(range(count))
            permutation = cycle if source == "general" else 0
            Random(f"{self.seed}/{source}/{scope}/{permutation}").shuffle(ids)
            end = min(count, offset + remaining)
            for i in range(offset, end):
                yield source, ids[i]
            remaining -= end - offset
            cycle += 1
            offset = 0

    def _length(self, key):
        return self.lengths[key[0]][key[1]]

    def epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        rng = Random(f"{self.seed}/mix/{epoch}")
        a, g = self.agent_per_update, self.general_per_update
        agent = self._draw("agent", epoch, a)
        general = self._draw("general", epoch, g)
        mb = self.micro_batch
        # Form batches from similarly sized rows, then shuffle batch order.
        # Avoid clustering copies of the same example when the general pool
        # is small. Only one update can straddle a permutation boundary.
        start = 0
        while start < len(self):
            size = min(20, len(self) - start)
            for source, quota, offset in (("agent", a, 0), ("general", g, epoch * len(self))):
                if quota:
                    count = len(self.lengths[source])
                    left = count - ((offset + start) * quota) % count
                    size = min(size, max(1, left // quota))
            actions = sorted((next(agent) for _ in range(size * a)), key=self._length)
            questions = sorted((next(general) for _ in range(size * g)), key=self._length)
            for i in rng.sample(range(size), size):
                rows = actions[i * a:(i + 1) * a] + questions[i * g:(i + 1) * g]
                rng.shuffle(rows)
                rows.sort(key=self._length)
                chunks = [rows[j:j + mb] for j in range(0, len(rows), mb)]
                rng.shuffle(chunks)
                yield [item for chunk in chunks for item in chunk]
            start += size
