# Pipeline policy and lowering

This package owns ordinary and virtual pipeline schedules and matched boundary
transfers. Start at [builder.py](builder.py) for the graph-building entry point.

| File | Responsibility |
| --- | --- |
| [config.py](config.py) | `PipelineConfig`, boundary metadata and chunk mapping |
| [schedule_contracts.py](schedule_contracts.py) | Schedule views and stage-cost contracts |
| [schedules.py](schedules.py) | Ordinary/interleaved synchronous 1F1B schedules |
| [common.py](common.py) | Stage-lowering protocols, graph results and retirement helpers |
| [builder.py](builder.py) | `PipelineGraphBuilder` and ordinary PP task construction |
| [interleaved.py](interleaved.py) | VPP chunk/rank projection and bounded activation slots |

Public entries include `PipelineGraphBuilder`, `PipelineConfig`,
`make_1f1b_schedule` and `make_interleaved_1f1b_schedule` from `tierweave.training`.
The package facade retains the established builder/protocol imports.

Pipeline builders use declared lowerer protocols; concrete training block
lowering lives in [compilation/blocks.py](../compilation/blocks.py). Global
PP/DP ordering lives in [compilation/joint.py](../compilation/joint.py).
Physical group/stream execution remains in runtime.
