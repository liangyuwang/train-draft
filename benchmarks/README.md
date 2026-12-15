# Benchmark suite

Run the suite from a source checkout. The production package contains one
`benchmark.json` beside each measured feature. All executable workloads and
references live here. [Shared measurement utilities](../tierweave/benchmarking/README.md)
depend only on core and the Python standard library at import time.

## Run a comparison

```sh
python -S scripts/benchmark.py list
python scripts/benchmark.py run tierweave/training/engine/benchmark.json --name weight_prefetch --format text
python scripts/benchmark.py official --target ../TierWeave-candidate > report.json
```

Listing validates every declaration without importing PyTorch. Running a
comparison requires PyTorch. Omit `--name` to run a complete manifest.
`run` accepts a device, seed, warmup count and repeat count. It emits JSON by
default. The [interactive commands](../tierweave/benchmarking/README.md#run-a-comparison)
also support one-off configurations.

## Declare an experiment

For a new comparison of an existing workload, edit only its manifest.
This [training example](../tierweave/training/engine/benchmark.json)
times two independent pairs at fixed weight offload. Depth 1 is measured
afresh for both depth 2 and depth 4.

```json
{
  "schema_version": 1,
  "benchmarks": [
    {
      "name": "weight_prefetch",
      "workload": "training.gpt.adamw_step",
      "parameters": {"hidden_size": 16, "num_layers": 2, "batch_size": 8, "microbatches": 4},
      "fixed": {"offload.weight": true},
      "variable": {"engine.prefetch_depth": [1, 2, 4]},
      "baseline": {"engine.prefetch_depth": 1}
    }
  ]
}
```

- Training steps vary one key. Include the baseline among distinct values of
  the same type. The catalog fixes the other controls before applying `fixed`.
- For named implementations, use a string baseline and a list of `candidates`
  as in [prefix reuse](../tierweave/inference/benchmark.json). Only component
  workloads accept `"registered"` for discovery.
- The [parser](../tierweave/benchmarking/schema.py) rejects duplicate keys,
  unknown fields and mixed comparison styles. The [catalog](catalog.py)
  validates the entire manifest before selection or model allocation.
  Identifiers select known factories. Declarations cannot specify imports,
  callbacks, timers, tolerances or scoring rules.

For a new workload, add a factory under [workloads](workloads/), bind its
parameters in the catalog and test its failure cases. Keep independent
calculations in the suite. Run `python -S scripts/check_structure.py` to
check file placement and dependency direction. Production modules must
not import the suite, the shared runner or scripts, even from initializers.
Exercise existing production interfaces without adding benchmark switches.

## Reproduce a fixed evaluation

Run [official.py](official.py) via the CLI from a separate, pinned evaluator
checkout. Pass a trusted candidate source tree to `--target`. Using `.` is a
local smoke test. A fresh isolated Python interpreter stages production Python
sources from the target and takes the manifests, workload bindings, references
and runner from the evaluator. It ignores the target's own benchmark files.

The `official-v1` policy uses seeds 2026 and 1729, one CPU thread per Torch
thread pool, two warmups and five timed samples per implementation. It
requires the declared comparisons including Torch RMSNorm and SDPA. Each
timed result is checked after synchronization and before reset. Compare
only reports with the same evaluator digest, policy, device and environment.
The JSON includes separate SHA-256 digests and Git revision and dirty flags
when available. A digest identifies the source bytes used in the run.

A failed reference blocks its candidates. A failed numerical check retains
the samples and suppresses the speedup. A passing suite requires a successful
comparison in every row. A pass alone makes no performance claim.
Independent checks cover component formulas and gradients, storage rounding,
eager training updates and full-context logits. Training and inference still
share model code with the target. The runner executes target Python with
normal process privileges. Source separation cannot establish that arbitrary
target code is trustworthy.
