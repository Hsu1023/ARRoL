# Copyright 2026 ARRoL contributors
# Licensed under the Apache License, Version 2.0.
"""Filter pruned rollouts while preserving alignment and zero-gradient padding."""

from collections import Counter

import torch

from verl import DataProto


def filter_pruned_rollouts(data: DataProto, config=None, dp_size: int | None = None) -> DataProto:
    """Keep completed rollouts and pad with masked rows for equal DP dispatch.

    Integer indices are necessary: a boolean mask cannot duplicate padding rows.
    Padding always has ``early_exit=True``, including when a survivor is copied.
    """
    early_exit = data.batch.get("early_exit")
    if early_exit is None or len(data) == 0:
        return data
    if dp_size is not None and dp_size < 1:
        raise ValueError("dp_size must be positive")

    stopped = early_exit.bool().reshape(-1).clone()
    min_n = config.get("min_n", -1) if config is not None else -1
    if min_n > 0:
        groups = data.non_tensor_batch["uid"]
        counts = Counter(groups[i] for i in range(len(data)) if not stopped[i].item())
        for i, group in enumerate(groups):
            if counts[group] <= min_n:
                stopped[i] = True

    keep = torch.nonzero(~stopped, as_tuple=True)[0]
    divisor = dp_size or 1
    padding = (-len(keep)) % divisor if len(keep) else divisor
    indices = keep
    if padding:
        candidates = torch.nonzero(stopped, as_tuple=True)[0]
        if not len(candidates):
            candidates = keep
        copies = candidates.repeat((padding + len(candidates) - 1) // len(candidates))[:padding]
        indices = torch.cat((keep, copies))

    result = data.select_idxs(indices)
    result.batch["early_exit"] = torch.zeros(len(indices), dtype=torch.bool, device=early_exit.device)
    result.batch["early_exit"][len(keep):] = True
    return result
