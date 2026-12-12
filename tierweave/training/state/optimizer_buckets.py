"""Optimizer-local views of a communication bucket. Collective geometry stays fixed."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ..optimizers.config import OptimizerConfig
from ..optimizers.registry import builtin_calculation
from .layout import BucketLayout


def cpu_adamw_split(
    bucket: BucketLayout, config_for_key: Callable[[str], OptimizerConfig | None], *, compiled: bool = False,
) -> tuple[BucketLayout | None, BucketLayout | None]:
    """Select ordinary CPU-master/state AdamW and pack each calculation's transfers."""
    if (compiled or bucket.optimizer_unit is not None or bucket.master_weight_residency != "cpu"
            or bucket.optimizer_state_residency != "cpu"):
        return None, bucket
    selected = {key for key in bucket.keys if getattr(config_for_key(key), "kind", None) == "adamw"}
    if not selected or not builtin_calculation("adamw").matches():
        return None, bucket
    if len(selected) == len(bucket.keys):
        return bucket, None

    def subset(include: bool) -> BucketLayout:
        regions, offset = [], 0
        for region in bucket.regions:
            if (region.key in selected) == include:
                regions.append(replace(region, offset_elements=offset))
                offset += region.numel
        return replace(bucket, keys=tuple(region.key for region in regions), regions=tuple(regions), numel=offset)

    return subset(True), subset(False)
