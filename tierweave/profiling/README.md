# Measured costs and graph simulation

This package stores caller-supplied performance observations and simulates
`core` task graphs using explicit duration estimates. It does not launch kernels
or time operations itself. Public entries are exported by [__init__.py](__init__.py);
imports do not load PyTorch or the runtime.

| Source | Responsibility and entry points |
| --- | --- |
| [database.py](database.py) | `ProfileKey`, `TensorSignature`, `MeasurementSource`, `ProfileBinding`, statistics and JSON persistence through `ProfileDatabase` |
| [simulation.py](simulation.py) | `simulate`, `SimulatedSpan` and `Simulation`: dependency-aware list scheduling over lanes, communication queues and shared capacities |

Use `ProfileDatabase.record` for observations, `estimate` for stored statistics,
and `attach_estimates` to produce a graph with selected task-duration estimates.
Records keep measurement sources separate and preserve unobserved memory peaks
as unknown. Missing observations raise rather than supplying fictional timings.
Database writes are intended for the planner/controller thread, without built-in
concurrent-writer synchronization.

Encode relevant hardware, backend, precision, layout and parallel configuration
in `ProfileKey.attributes`. The database does not infer compatibility between
different signatures. Host-observed submission/completion intervals include
waiting and require explicit opt-in when attaching them as operation costs.

`simulate` executes no numerical work. It models queue occupancy, declared
dependencies and resource claims; bandwidth interference and durations require
calibration on the target system. Its makespan is a modeled result, not measured
training throughput.

Actual runtime timing and trace collection live in
[runtime/profiling.py](../runtime/profiling.py) and the execution backends. Read
[runtime profiling](../../docs/runtime_profiling.md) for timing boundaries and
[planning](../../docs/planning.md) for consumers of profile estimates.

A module/model benchmarking runner, numerical-alignment sweeps and automatic
configuration tuning are not implemented here. Future comparison tooling can
consume component and collective declarations and submit measured records;
storing those records does not select or tune a configuration.
See the [package rules](../../docs/package_structure.md) and
[repository overview](../../README.md) for neighboring responsibilities.
