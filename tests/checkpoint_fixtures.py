"""Read isolated DCP payloads for checkpoint assertions outside a worker world."""
from pathlib import Path


def read_payload(step_directory, *, rank=0):
    from tierweave.training.checkpointing import dcp_backend

    staging = dcp_backend.prepare_load(Path(step_directory) / "data", rank=rank)
    return dcp_backend.load(staging, process_group=None)


__all__ = ("read_payload",)
