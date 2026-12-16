# Training placement planning

Planners select placement and ownership from explicit metadata. They do not
allocate tensors or execute communication. Start with the planner matching the
decision you need to change.

| File | Responsibility |
| --- | --- |
| [profiles.py](profiles.py) | Parameter/invocation profiles and bandwidth inputs |
| [cost_model.py](cost_model.py) | Shared segment, memory and transfer cost accounting |
| [sharded_windows.py](sharded_windows.py) | Forward weight windows, shard bytes and exposed gather time for a given rank |
| [placement.py](placement.py) | Ordinary pipeline partitioning and owner assignment |
| [virtual_pipeline.py](virtual_pipeline.py) | Virtual chunks with shared physical-rank budgets |
| [buckets.py](buckets.py) | Whole-parameter buckets, optimizer scope and arena planning |
| [optimizer_tasks.py](optimizer_tasks.py) | Local independent units, TP assembly, state-host load balancing and bounded microgroups |

Public entry points include `partition_pipeline`, `search_pipeline_plans`,
`partition_virtual_pipeline`, `plan_bucket_layout` and
[`ShardedWeightPlanner`](../../../docs/training_sharding.md#unequal-blocks-and-scheduling-costs).
Parameter/layout contracts live in [state](../state/README.md); schedule views
live in [pipeline](../pipeline/README.md). Callers provide the schedule policy.

A selected layout is later consumed by [compilation](../compilation/README.md).
Keep cost estimates separate from runtime capability evidence and measured
performance; unknown timing or memory values must remain explicit.
