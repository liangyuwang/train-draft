"""Execute a replica leader's ordered serving commands on follower ranks."""
from __future__ import annotations

from typing import Any


def run_serving_worker(engine: Any, *, control_store: Any) -> None:
    """Follow one replica leader until its serving worker stops.

    The caller creates the model, engine, native group and CPU control store.
    Followers neither schedule requests nor sample logits. Idle notification
    waits on the CPU store before entering a native command collective.
    Borrowed engines remain open after stop; own_engine on the leader closes
    every member's engine. All group members may then retire the borrowed group.
    """
    from ..backends.distributed import CommandRejected

    if engine.parallel is None or engine.parallel.rank == 0:
        raise ValueError("run_serving_worker requires a nonleader distributed engine")
    if control_store is None:
        raise ValueError("Distributed serving requires an explicit CPU control_store")
    if engine.cache is None:
        raise ValueError("Generation serving requires an engine with KV pages")
    commands = engine._distributed
    commands.prepare_commands(engine.max_batch_size, engine.limits.max_seq_len,
                              control_store=control_store)
    while True:
        try:
            operation, ids, tokens, rows, close_engine = commands.exchange_command()
        except CommandRejected:
            if commands.failed:
                raise
            # Invalid leader inputs have already been rejected collectively.
            # Stay available for the leader's cleanup and stop commands.
            continue
        if operation == "stop":
            if close_engine:
                engine.close()
            return
        try:
            if operation in ("create", "release"):
                getattr(engine, operation)(ids[0])
            else:
                engine.generation_step(ids, tokens, phase=operation, rows=rows)
        except Exception:
            if commands.failed or engine._drain_error is not None:
                raise
            # Engine admission/outcomes are already collective. The leader
            # reports the request failure and drives release/stop on all ranks.
            continue


__all__ = ("run_serving_worker",)
