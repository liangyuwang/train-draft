"""Evaluate a trusted source checkout with this checkout's independent, versioned suite."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# Source, seeds, sample counts and required implementations are evaluator policy.
# A target registry can add optional implementations without changing this set.
MANIFESTS = (
    "modeling/gpt/components/norm", "modeling/gpt/components/attention",
    "training/state", "training/engine", "inference",
)
REQUIRED = {"norm.rms": "torch_rms_norm", "attention.causal.training": "sdpa"}
SEEDS = (2026, 1729)


def _stage(root: Path, paths, destination: Path):
    digest = sha256()
    for path in sorted(paths):
        relative = path.relative_to(root)
        data = path.read_bytes()
        digest.update(relative.as_posix().encode() + b"\0" + sha256(data).digest())
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    return digest.hexdigest()


def stage_sources(target: Path, destination: Path):
    """Freeze two disjoint source sets before importing either. This is not a sandbox."""
    package = target / "tierweave"
    if not (package / "__init__.py").is_file():
        raise ValueError("Expected a TierWeave checkout containing tierweave/__init__.py")
    implementation = (path for path in package.rglob("*.py")
                      if path.relative_to(package).parts[0] != "benchmarking"
                      and not path.stem.startswith(("benchmark", "_benchmark")))
    harness = [*(ROOT / "tierweave/benchmarking").rglob("*.py"),
               *(ROOT / "benchmarks").rglob("*.py"),
               *(ROOT / "tierweave" / owner / "benchmark.json" for owner in MANIFESTS)]
    return {"target_sha256": _stage(target, implementation, destination),
            "evaluator_sha256": _stage(ROOT, harness, destination)}


def _run(root, target, device, output_format, provenance):
    from benchmarks.catalog import load_comparisons
    from benchmarks.suite import evaluate, source_metadata, suite_result

    points = []
    for folder in MANIFESTS:
        for point in load_comparisons(root / "tierweave" / folder / "benchmark.json"):
            required = REQUIRED.get(point.workload)
            if required:
                if required not in point.candidates:
                    raise ValueError(f"Missing required implementation {required!r}")
                point = replace(point, candidates=(required,))
            points.append(point)

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    target_info = source_metadata(target)
    rows = evaluate(points, seeds=SEEDS, device=device, warmup=2, repeats=5, source=target_info, official=True)
    return suite_result(rows, policy="official-v1", output_format=output_format,
                        provenance={**provenance, "evaluator": source_metadata(ROOT), "target": target_info})


def main(target, device, output_format):
    with TemporaryDirectory(prefix="tierweave-evaluation-") as directory:
        root = Path(directory)
        provenance = stage_sources(target, root)
        sys.path.insert(0, str(root))
        with redirect_stdout(sys.stderr):
            ok, body = _run(root, target, device, output_format, provenance)
        if output_format == "text":
            print(f"Evaluator SHA-256  {provenance['evaluator_sha256']}")
            print(f"Target SHA-256     {provenance['target_sha256']}")
            print(body)
        else:
            print(json.dumps(body, allow_nan=False))
        return int(not ok)


if __name__ == "__main__":
    try:
        raise SystemExit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
    except Exception as error:
        print(f"official benchmark: {error}", file=sys.stderr)
        raise SystemExit(1)
