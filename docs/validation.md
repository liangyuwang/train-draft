# Validation boundaries

## Local validation at scale

Four disjoint unittest batches covered all 367 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,271 tests, 3,220 passed and 51 were skipped.

On 2026-12-16, the [training-scale manifest case](benchmarking.md#measure-training-plan-scale)
compared revision `8a649c5` and the indexed validator. One logical group
declared 100 FP32 scalar all-reduces per rank with no P2P calls. A temporary
driver alternated the two versions in fresh Python 3.11.10 processes
with `-B -S` on macOS arm64, four samples per version and size. Times
cover a complete call to `validate_manifests` in milliseconds, with the
median and range. Median peak RSS includes imports and the driver.

| Logical ranks | Original ms | Indexed ms | Original RSS MiB | Indexed RSS MiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.256 (0.255–0.257) | 0.261 (0.258–0.262) | 41.30 | 41.14 |
| 8 | 1.378 (1.358–1.414) | 1.317 (1.281–1.347) | 41.30 | 41.28 |
| 64 | 16.313 (15.976–16.718) | 9.917 (9.709–10.017) | 45.17 | 45.31 |
| 256 | 146.710 (145.796–148.312) | 43.431 (43.401–43.778) | 60.41 | 60.70 |
| 1,024 | 1,901.676 (1,870.472–1,949.550) | 244.433 (240.606–260.465) | 118.95 | 119.17 |

The single-rank median increased by 5 microseconds. At 1,024 ranks the
index added about 0.23 MiB to median process peak RSS while avoiding
the scan of every possible rank pair.

For that largest case the old peer loop made 104,755,200 extra record visits.
[Regression tests](../tests/test_communication.py) check zero pairs for
pure DP and two pairs for a sparse exchange on the same number of ranks.
The [joint graph test](../tests/test_joint_schedule.py) detects a cycle
through the first and last participants of two eight-rank collectives.
Temporary differential checks compared 45,730 manifest validations and
240 joint graph cases to their previous implementations. Results and
exceptions matched, including message text and completion-node assignments
in the manifest comparison.

A separate two-process CPU/Gloo probe on PyTorch 2.5.1 timed plan selection
in the [FP32 FSDP test](../tests/test_fsdp_gloo.py) with a 5 × 3 weight,
two microbatches per rank and one PyTorch thread per worker. A barrier
preceded each sample. On the first selection, a warm hit and revalidation
after one rank dropped its certification, the slower worker took 1.93,
0.47 and 1.37 ms. Per-process peak RSS reached 257.3 MiB. The selection
packet serialized to 304–305 bytes per rank. Both full checks included
a 4,200-byte packet per rank. Pickling its certificate, manifest, graph
description and recipe digests separately gave 779, 960, 2,484 and 80
bytes. Shared references affect the combined size. The warm hit exchanged
only the selection packet.

These single observations describe local preflight and Python payload
sizes. The protocol still gathers full plans on a cold or invalidated
entry. Cluster bandwidth, GPU execution and training throughput remain
unmeasured.

## Stage 6 unequal blocks

Four disjoint unittest batches covered all 367 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,268 tests, 3,217 passed and 51 were skipped.

On 2026-12-16, [metadata-only tests](../tests/test_sharded_windows.py)
reused one layout across 64 ranks. Each rank held 22 MiB of FP32 weight
shards and 88 MiB of persistent AdamW training fields in total. The
estimated full-view peaks were 1,024 MiB for serial gathers, 1,280 MiB
for unrestricted adjacent overlap and 1,152 MiB after declining the
B/C overlap. A 4 ms gather following 1 or 8 ms of compute left 3 or 0 ms
of exposed wait. These durations are test inputs and estimates.

[Preview and phase checks](../tests/test_fsdp_weight_budget.py) cover
tied retained leases, unequal recompute uses, HSDP padding and rollback.
In the [two-rank Gloo test](../tests/test_fsdp_gloo.py), one rank could
hold the required 64 bytes and the other allowed 63. Both stopped before
payload execution. Hardware memory peaks and overlap remain unmeasured.

## Stage 6 expert parallelism

Four disjoint unittest batches covered all 365 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,259 tests, 3,208 passed and 51 were skipped.

On 2026-12-16, the [NanoGPT comparison](../tests/test_fsdp_model_parallel.py)
used four CPU/Gloo ranks with EP=2 and EP=4. Two top-k choices for a
single token left experts 2 and 3 idle for the first update. The test
checked zero gradients on those experts, a nonzero router gradient,
the exact number of AG/RS calls per group, loss and two updates of every
master and AdamW moment. Additional cases combined EP=2 with CP and with
TP plus SP. Ranks rejected an inconsistent expert count during setup.
[Preview](../tests/test_fsdp_model_parallel_preview.py) checked local-only
expert keys and the router collectives around dispatch and return. This
covers the direct native layout. Packed kernels and GPU transport were
not exercised.

## Stage 6 context parallelism

Four disjoint unittest batches covered all 365 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,257 tests, 3,206 passed and 51 were skipped.

On 2026-12-16, the [FSDP reference](../tests/test_fsdp_model_parallel.py)
used four Gloo ranks for DP=2 with CP=2 and TP=2 with CP=2, the latter
both with and without sequence parallelism. It checked each lane's input
and target interval, the per-group AG/RS counts and two AdamW steps against
dense loss, gradients and state. The existing [eight-rank CPU reference](../tests/test_nanogpt_joint_tp_cp.py)
also passed. The setup tests reject context groups crossing independent
samples, an indivisible sequence length on one participant and different
valid lengths inside one context group before model communication.
After narrowing batch-shape agreement to the participants, 13 focused
tests passed with one GPU skip. Both model-parallel tests passed again
with unequal batch sizes on independent data replicas.

## Stage 6 tensor and sequence parallelism

Four disjoint unittest batches covered all 365 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,256 tests, 3,205 passed and 51 were skipped.

On 2026-12-16 [four CPU/Gloo workers](../tests/test_fsdp_model_parallel.py)
ran NanoGPT with two data replicas, two TP lanes and SP off then on.
Two steps of two microbatches checked the loss, unclipped gradients,
masters and both AdamW moments against dense training. QKV rows occupy
three disjoint ranges. The replicated projection bias uses a canonical
lane with duplicate tokens and sums distinct SP contributions.

[Preview](../tests/test_fsdp_model_parallel_preview.py) exercised retained
and recomputed calls, local-only modules and swapped equal-sized keys.
[Checkpoint recovery](../tests/test_fsdp_model_parallel_state.py) kept TP=2
while DP changed from 2 to 3. A wrong lane on one source failed the save,
and changed TP ranges on the target failed before writes. These checks
cover CPU execution and declared layouts. GPU overlap remains unverified.

## Stage 6 hybrid sharding

Four disjoint unittest batches covered all 362 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,249 tests, 3,198 passed and 51 were skipped.

The two batches affected by statistics binding were rerun after review.
An additional column-route admission test passed in the focused runtime suite.

On 2026-12-16, [four CPU/Gloo ranks](../tests/test_hsdp_gloo.py)
checked two AdamW updates with shard degrees 1, 2 and 4. The degree-2
case used rows (0, 1) and (2, 3) for AG/RS and columns (0, 2) and (1, 3)
for summed gradients. The dense reference supplied the unclipped norm,
loss, gradient slices, updated masters and moments. Initialization
disagreement, replica drift, nonfinite gradients and empty owners have
separate checks. [Preview](../tests/test_hsdp_preview.py) checks singleton
elision and per-rank capacities. The [restore audit](../tests/test_hsdp_layout.py)
detected a changed master or moment on a redundant DCP source before
applying any state. No native async or throughput claim.

## Stage 5b sharded recovery

Four disjoint unittest batches covered all 359 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,237 tests, 3,186 passed and 51 were skipped.

A follow-up run passed all 15 FSDP checkpoint and preview tests after
tightening source descriptor admission, including one additional test.

On 2026-12-16 the [AdamW resume test](../tests/test_sliced_checkpoint_gloo.py)
matched an uninterrupted third update exactly at DP=2. At DP=3 each rank
restored five FP32 elements in three fields under a 60-byte staging cap.
The larger DP=2 source stored 96 bytes. The same checkpoint restored to
one whole owner and replicated compute with CPU moments. [Muon](../tests/test_sliced_muon_gloo.py)
also resumed across a changed head boundary. The [format checks](../tests/test_fsdp_checkpoint_validation.py)
exercise empty targets, invalid intervals and unexpected fields.

[Shared parameters](../tests/test_fsdp_reuse_gloo.py) matched AdamW across
two microbatches with recomputation, mixed lifetimes and retained calls.
[Four CPU/Gloo ranks](../tests/test_fsdp_handoff.py) transferred a committed
matrix to new row partitions, rejected stale versions and retried after a
receiver failure. The CPU wire allocation stayed within 8 bytes per rank,
zero on the empty sender. These staging figures exclude destination stores,
metadata, allocator and DCP decode scratch. GPU lifetime and peak memory
remain unmeasured.

## Stage 5a single-stage FSDP

Four disjoint unittest batches covered all 356 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,222 tests, 3,171 passed and 51 were skipped.

On 2026-12-16, [two-rank CPU/Gloo training](../tests/test_fsdp_gloo.py)
ran two AdamW updates with two microbatches each. For one use per batch,
the manifest and submitted calls contained four weight AGs and two gradient
RSs per step. Every AG read the same committed version within a step.
Loss, reduced gradient slices, clipped updates and both moments matched a
single-process reference. The 15-element case held 128 and 112 bytes in
persistent arenas on the two ranks. Empty owners still joined the schedule.
After the step, no observed full communication storage remained reachable.

[State tests](../tests/test_fsdp_state.py) checked lease ownership, failed
execution cleanup, padding and publication order. [Preview tests](../tests/test_fsdp_preview.py)
checked per-key cuts, bounded views, implicit and explicit single-stage
layouts and rejection of PP and VPP. A mismatched invocation on one rank
failed before executor submission. CPU evidence covers the explicit
lifecycle and does not establish device peak memory or communication speed.

## Stage 4 sliced Muon

Four disjoint unittest batches covered all 353 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,209 tests, 3,158 passed and 51 were skipped.

On 2026-12-16, the [Gloo test](../tests/test_sliced_muon_gloo.py)
compared three updates with complete-unit references in FP32. For row
pairs of a 6-by-4 weight on two ranks, just four elements per owner entered
the outbound exchange. After the second step a three-rank DCP restore
aligned all heads. The third update used no optimizer all-to-all and matched
the reference, including momentum. Separate cases covered entirely local
heads, an empty owner, three split column units under a two-group window,
and a tall whole matrix with AdamW bias. A nonfinite gradient prevented
optimizer exchange and kept persistent values unchanged.

[State checks](../tests/test_sliced_muon_state.py) exercised whole-matrix
BF16 orthogonalization and rejected incomplete, stale or repeated commits.
[Restore checks](../tests/test_sliced_checkpoint_validation.py) rejected
a different head axis with identical storage shapes. [Preview checks](../tests/test_sliced_muon_preview.py)
covered workspace declarations, zero splits and VPP. Matrix kernel scratch,
GPU throughput and overlap are unmeasured.

## Stage 3e sliced placement

Four disjoint unittest batches covered all 350 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,198 tests, 3,147 passed and 51 were skipped.

On 2026-12-16, [two Gloo ranks](../tests/test_sliced_adamw_gloo.py)
compared the all-device control and each of the three [host placement
choices](training_sharding.md#sliced-optimizer-placement) against a single
AdamW reference. The test covers uneven and empty owners, keys with
different settings, clipping, runtime learning rates, invalid gradients,
warm route changes and zero outstanding staging leases. The
[four-rank pipeline test](../tests/test_sliced_pipeline_gloo.py) also placed
masters on CPU on one physical stage and moments on CPU on the other.
After a two-to-three rank [restore](../tests/test_sliced_checkpoint_gloo.py),
the third update matched the all-device control exactly with CPU moments.

[State tests](../tests/test_sliced_update_state.py) rejected copied and
foreign packets, changed placements and replaced moment regions. Aborting
between a device update and its host commit released the slot on backend
drain and prevented a checkpoint of mixed epochs. [Preview tests](../tests/test_sliced_preview.py)
checked staging and domain capacity, including empty owners. CPU tests
exercise the declared copy order and logical byte counts. They do not
measure GPU DMA completion, overlap or allocator peaks.

## Stage 3d sliced pipelines

Four disjoint unittest batches covered all 349 test modules on macOS arm64
with Python 3.11 and PyTorch 2.5.1 CPU. Of 3,190 tests, 3,139 passed and 51 were skipped.

On 2026-12-16, the [four-rank Gloo test](../tests/test_sliced_pipeline_gloo.py)
used two physical stages with two data replicas each and nonidentity mesh
order. Both one and two virtual chunks per stage matched single-process
AdamW over two updates with global clipping. Each chunk issued one RS
and one AG per update. The comparison included loss, resident weights,
valid master intervals, both moments, replica checks and reader retirement.
Changing the last chunk's learning rate on just one rank caused every
rank to reject the step before executor submission.

[Metadata checks](../tests/test_sliced_pipeline_preview.py) covered
per-stage readiness, P2P order, a single optimizer window, publication and
the final fence. Invalid communication queues and manifest members failed
certification. These CPU checks leave device overlap and throughput unmeasured.

## Stage 3c sliced recovery

On 2026-12-16, four disjoint unittest batches covered all 347 test
modules on macOS arm64 with Python 3.11 and PyTorch 2.5.1 CPU.
Of 3,185 tests, 3,134 passed and 51 were skipped.

The [Gloo recovery test](../tests/test_sliced_checkpoint_gloo.py) saved a
15-element weight and its sliced AdamW fields after the second update.
With two ranks the next step matched uninterrupted training bit for bit.
Explicit redistribution into one whole owner and three sliced owners
matched the global reference on the same six examples, including both
moments, loss, weights and the scheduled learning rate.

[Negative checks](../tests/test_sliced_checkpoint_validation.py) rejected
changed cuts, padding in persisted tensors, gaps, overlaps, conflicting
update counts and unequal saved replicas before provider application.
The planner also moved whole tensors into four slices, then into two,
preserving an optimizer step below the weight version. An [asymmetric
DCP read](../tests/test_checkpoint_reshard_io.py) checked that idle ranks
can share the same top-level request schema. [Preview checks](../tests/test_sliced_preview.py)
rejected insufficient state capacity on a newly selected owner.
These checks cover CPU recovery with unchanged model-parallel regions.

## Stage 3b sliced AdamW

On 2026-12-16, the [sliced path](training_sharding.md#sliced-adamw) ran
on macOS arm64 with Python 3.11 and PyTorch 2.5.1 CPU. Four disjoint
unittest batches covered all 345 test modules with 3,126 passes and 51 skips.

- [Two Gloo ranks](../tests/test_sliced_adamw_gloo.py) ran two updates
  with two microbatches each. A 15-element matrix split 8/7, two keys
  of lengths five and seven split 6/6 across the second key, and a
  single element left one rank without optimizer fields. Loss, full
  weights, valid reduced gradients, masters and moments matched a global
  AdamW reference with clipping and a scheduled rate. Every rank issued
  one RS and one AG per accepted update. A separate four-process run
  covered the same shapes without clipping or finite checks.
- NaNs injected into RS padding did not affect updates. A real NaN on
  the rank without optimizer fields prevented publication and mutation.
  Replacing one rank's master view after certification failed on both
  ranks before executor submission. [Observer tests](../tests/test_parallel_training_observer.py)
  checked field-specific coordinates and missing coverage.
- The [eight-rank embedding preview](../tests/test_sliced_preview.py)
  used no tensors. For 65,536 rows of width 4,096, each rank had 128 MiB
  of master, 256 MiB of moments, 1 GiB each of weights and full gradients,
  no padding, and 384 MiB of temporary optimizer capacity. Each native
  communication task reserved 1,152 MiB. These are declared capacities.
  GPU execution, allocator peaks and throughput remain unmeasured.

## Stage 3a whole-owner transfer

On 2026-12-16, the [internal transfer](training_sharding.md#whole-owner-transfer)
was tested on macOS arm64 with Python 3.11.10 and PyTorch 2.5.1 CPU.
Full discovery passed 3,120 tests and skipped 51 out of 3,171.
The focused metadata run passed 104 tests with `-B -S`, including the joint
and virtual pipeline schedulers and the training scale baseline. A separate
32-test run covered CPU/Gloo, admission, plan reuse and preview checks.

- The [two-rank test](../tests/test_whole_owner_transfer_gloo.py) placed two
  FP32 `[2, 3]` weights in separate buckets in reverse owner order. Both
  owners kept the master and two moments on the compute device. Each step
  used two microbatches per rank and one optimizer slot. The ordinary manifest
  contained two reductions and two broadcasts. The shared path submitted one
  sum RS and one AG per accepted update, excluding statistics and the fence.
- Over two steps, the loss, owner gradients, global squared norm, clipped
  updates, resident weights, masters and both moments matched an independent
  `torch.optim.AdamW` reference. Only one key's learning rate changed on the
  second step. The engine reused its compiled and certified plan. Both paths
  produced identical checkpoint descriptors and the shared path validated
  the ordinary snapshot. A NaN in one rank's last microbatch prevented AG
  and left committed weights, moments and counters unchanged. In a separate
  run, inconsistent static settings failed before executor submission.
  With a 96-byte RS request and capacities of 96 and 95 bytes, both ranks
  reported rank 1's shortfall before either submitted work.
- A separate three-process Gloo check used owners `[2, 0, 1]`, a nine-element
  weight and three-element bias per bucket, and six learning rates. The first
  layer ran twice with retained activations. The other layers recomputed.
  Without clipping or finite checks, both steps used one RS and one AG.
  The maximum absolute difference from the global AdamW reference was
  `7.45e-9` for both resident weights and masters.
- [Plan tests](../tests/test_whole_owner_transfer.py) checked readiness,
  reader retirement, shared ordinals, commits, reversed owners, multiple
  keys in a bucket and rejection of a 95-byte budget for a 96-byte request.
  Additional metadata checks used 4, 8, 16 and 32 ranks with one six-element
  bucket per rank and confirmed rank-ordered offsets and two payload calls
  per rank. Looking up the final backward boundary once per rank in each
  joint plan preserved the 4-, 8- and 16-rank preview IDs. Across all 16
  rank plans, this reduced RS boundary lookups from 4,096 to 256. Local
  lowering still waits for every key's last contribution.
- The default layout signatures and preview IDs matched `f9217e0`
  for one or two Blocks, resident or streamed weights and field reporting
  enabled or disabled. Twelve further comparisons with that revision used
  eight ranks, two physical stages and weight/bias pairs in each bucket.
  Dependencies, order and manifests matched for one or two chunks per
  stage, with and without module collectives, across three statistics modes.

GPU execution, large-cluster behavior and end-to-end speedups were not
measured. Slicing a parameter across owners and restoring sliced state
remain separate milestones.

## Stage 2 field maps and shard collectives

On 2026-12-16, full discovery on macOS arm64 with Python 3.11.10 and PyTorch
2.5.1 CPU passed 3,115 tests and skipped 51 out of 3,166. The focused field,
preview, manifest, runtime, policy and configuration suites passed 77 checks
with `-B -S`. A separate 44-test run covered Gloo, route selection, plan
reuse and the [scale baseline](#stage-0-training-baseline).

- [Coordinate checks](../tests/test_field_coordinates.py) inverted disjoint
  QKV rows, compared every nonempty interval of a small 3D shard to an
  element-wise oracle and represented a column slice across a trillion
  logical rows with at most nine rectangles. [Field queries](../tests/test_training_field_map.py)
  split a 12-element transfer at element six across keys of lengths five and
  seven. They rejected reserved gaps and conflicting compute dtypes or
  optimizer state names across shards of the same logical weight.
- [Previews](../tests/test_training_preview.py) traced both one Block using
  two buckets and two independently loaded Blocks sharing an arena. With the
  optional report disabled, layout signatures and preview IDs matched
  `6c5f27e` across both cases with streamed and resident weights.
- [Two Gloo ranks](../tests/test_shard_collectives_gloo.py) exercised both
  communication lanes on CPU. Sum RS took a 4-by-3 FP32 input to a 2-by-3
  local shard. AG reconstructed the element-wise sum and the input remained
  unchanged. A 48-byte RS reservation succeeded. A 47-byte declaration on
  one rank, mismatched shapes or rank order, an incompatible executor device
  declaration and divergent route selections failed preflight before payload
  communication.
- [Graph checks](../tests/test_shard_collective_manifests.py) rejected
  conflicting orders under shared scratch capacity, including a producer
  blocked by a local collective that needed its output on another rank.
  [Runtime checks](../tests/test_shard_collective_runtime.py) rejected
  under-reserved tasks before cloning the RS input. They used test doubles
  for mismatched accelerator devices, asynchronous submission and completion
  failures.

The scale checks use metadata. GPU execution, large-cluster performance and
the [multi-owner AdamW step](training_sharding.md#3-prove-ownership-and-storage-separately)
remain unverified.

## Stage 1 optimizer selection

On 2026-12-16, [logical-name selection](training_sharding.md#1-deliver-name-selection-on-todays-storage)
was tested on macOS arm64 with Python 3.11.10 and PyTorch 2.5.1 CPU.
The full discovery run passed 3,075 tests and skipped 51 out of 3,126.
The [resolver](../tests/test_optimizer_policy.py), [training preview](../tests/test_training_preview.py)
and configuration and optimizer planning suites passed 61 checks with
`-B -S`. Previews reject overlapping or incomplete direct shards and
split matrix updates without optimizer tasks, with or without an attached
policy. A focused run of the schedule and parallel training tests passed
nine checks and skipped the eight-GPU case.

- [Dense updates](../tests/test_nanogpt_training.py) checked separate AdamW
  settings on same-shaped tensors and one update for a tied embedding and
  head. The [JSON example](../examples/training/configs/README.md#optimizer-rules-and-learning-rate-groups)
  ran for two CPU steps. Its exact first-layer QKV rule selected AdamW and
  its second layer used head-wise Muon with `optimizer.qkv.lr`.
- [Two-rank Gloo cases](../tests/test_nanogpt_training_parallel.py) exercised
  DP, TP, PP and EP with a Muon override on an AdamW default. They checked a
  same-shaped router and expert, ranks with no match, plan reuse and rejection
  of divergent declarations before store creation. A third rollout-only rank
  stayed outside the trainer group in the subgroup test. A separate two-rank
  CPU check simulated a non-Gloo parent backend label and verified that both
  setup exchanges used the default Gloo world.
- [Entry point tests](../tests/test_nanogpt_optimizer_schedules.py) checked
  the update indices in training, GRPO and OPD. GRPO accepted a zero main
  rate with a positive named schedule. A [mixed checkpoint](../tests/test_nanogpt_checkpoint.py)
  reproduced the next update and rejected changes to the recipe or schedule.
  Separately, single-rank AdamW and Muon runs from `eb6571f` each saved steps
  one and two. Resuming step one on this implementation produced a step-two
  `data/__0_0.distcp` payload identical byte for byte to its respective baseline.

These checks cover CPU correctness. No GPU execution, large-cluster startup
cost or distributed throughput was measured. The example resolves the full
inventory on each training rank. It exchanges a policy digest at setup and
still gathers layout metadata when parallel execution or managed units require it.

## Stage 0 training baseline

On 2026-12-16, the full suite ran 3,106 tests on macOS arm64 with
Python 3.11.10 and PyTorch 2.5.1 CPU. It passed 3,055 and skipped 51.
The final focused run passed 143 checks and skipped two GPU tests.
All 21 scale and distributed optimizer planning tests passed with `-B -S`.

The [two-rank Gloo comparison](../tests/test_parallel_training_benchmark.py)
ran the unchanged DP and optimizer replication workloads. Separate checks
verified explicit AdamW and Muon assignments, including router and headwise
units. The [four-rank suite](../tests/test_optimizer_sharding_training.py)
covered 16 configurations. Its tied case used two different microbatches
per step for two steps, two optimizer subgroups, and independent dense
gradients, clipping and AdamW equations. Each rank performed full graph
certification on the first step and reused it on the second.
See the [Stage 0 checks](training_sharding.md#0-establish-a-reference-that-can-detect-the-wrong-policy-or-layout)
for rejection, no-update steps, PP/VPP order and publication fences.

Each FP32 field in the tiny placement control occupied 3,968 bytes.
Published weights, masters and AdamW moments matched within test tolerances
across inherited placement and `offload=[]`. Each replica kept a CPU weight mirror.
For singleton optimizer groups every rank follows the owner row.

| Role | All store arenas on CPU in this simulation | Host-designated arenas, inherited → empty list | Peak leased staging, inherited → empty list |
| --- | ---: | ---: | ---: |
| Owner | 23,808 B | 15,872 → 3,968 B | 3,968 → 0 B |
| Other replica | 11,904 B | 3,968 → 3,968 B | 3,968 → 0 B |

These counts exclude initialization peaks and allocator overhead. CPU
execution exercises both logical tiers. GPU transfers remain unmeasured.

### Cold planning with logical ranks

Each [training-scale command](benchmarking.md#measure-training-plan-scale)
ran once in a fresh Python process with `-B -S`. Full previews passed joint
validation. Time includes description, layout and compilation. Peak RSS
includes the subsequent JSON export. The last two columns count unique
P2P peers by group and record visits in the original pair loop for one
pass, derived from the generated manifests.

| Case | DP | Blocks | Tasks | Effective edges | Calls | JSON bytes | Seconds | RSS MiB | Peers | Visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1 | 32 | 529 | 35,021 | 34 | 1,550,605 | 0.076 | 53.8 | 0 | 0 |
| Dense | 8 | 32 | 3,400 | 210,598 | 528 | 8,616,081 | 0.433 | 115.5 | 0 | 11,088 |
| Dense | 64 | 32 | 25,856 | 1,580,771 | 4,224 | 63,508,079 | 5.684 | 526.1 | 0 | 798,336 |
| Dense | 1 | 80 | 1,297 | 107,645 | 82 | 4,815,535 | 0.194 | 80.3 | 0 | 0 |
| Dense | 1 | 128 | 2,065 | 198,704 | 130 | 9,023,227 | 0.370 | 116.8 | 0 | 0 |
| Uneven | 8 | 32 | 3,400 | 210,608 | 528 | 8,619,286 | 0.436 | 116.6 | 0 | 11,088 |
| Uneven | 64 | 3 | 3,410 | 9,773 | 512 | 3,018,656 | 0.705 | 78.0 | 0 | 96,768 |
| Pipeline, 16 ranks | 8 | 32 | 5,192 | 296,058 | 1,088 | 13,688,495 | 0.794 | 157.4 | 8 | 29,376 |

Dense 32-Block previews at DP 256 and 1,024 returned `skipped` before mesh
creation. Both exceed the default 64-rank and 2,048 rank-Block budgets.
The following two experiments ran independently at all five DP sizes.

| DP | Whole master layout ms | Ranks without masters | Max master GiB | Manifest validation ms | Validator process RSS MiB | Group pairs | Record visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.025 | 0 | 32 | 0.242 | 39.2 | 0 | 0 |
| 8 | 1.383 | 0 | 4 | 1.495 | 39.8 | 28 | 5,600 |
| 64 | 6.859 | 32 | 1 | 16.203 | 43.7 | 2,016 | 403,200 |
| 256 | 61.866 | 224 | 1 | 145.048 | 58.7 | 32,640 | 6,528,000 |
| 1,024 | 878.148 | 992 | 1 | 1,850.823 | 117.7 | 523,776 | 104,755,200 |

The layout planner assigned 32 one-GiB matrices. At DP 1,024 the mean
master load was 32 MiB. [Cuts within each matrix](training_sharding.md#shard-groups-replicas-and-capacity)
at shard degree 1,024 would give every rank that load. The validator
received a separate single group of 100 all-reduces per rank, with zero
P2P peers. The [later comparison](#local-validation-at-scale) replaces
this original pair scan with declared-peer matching.

The uneven three-Block input gives 22 MiB per rank under hypothetical
64-way cuts. The first two full views total 1,152 MiB. Assuming 4 ms for
the gather and 1 ms for overlapping compute gives a 3 ms wait lower bound.
The [equal-byte Muon control](../tests/test_distributed_optimizer_planning.py)
shows the planner balances one square matrix against four rectangular ones
before assigning the next unit. Even with known local shard timings,
the duration of each assembled unit remains unknown.

These single observations set no timing thresholds. They do not measure
FSDP/HSDP execution, distributed certification latency, network traffic,
GPU memory or cluster throughput.

## Native backend ownership and ordinary CPU execution

On 2026-12-15, the full suite ran 3,097 tests on macOS arm64 with
Python 3.11.10 and PyTorch 2.5.1 CPU. It passed 3,046 and skipped 51.

- A [fresh interpreter](../tests/test_modeling_device.py) imported all 255
  production modules outside benchmarking while blocking Torch, optional
  kernels and the benchmark package. With Torch available, CPU GPT forward,
  backward and inference prefill ran with selected CUDA probes disabled.
- Eight tests from [GPT](../tests/test_gpt.py), [communication](../tests/test_communication_runtime.py)
  and [inference](../tests/test_inference_engine.py) ran in three paired
  comparisons against `798cf06`. Main-thread Python traces under GPT forward,
  communicator all-reduce, prefill, decode and score differed only in
  asynchronous completion polling counts. Neither version loaded benchmarking.
- In the [simulated two-rank test](../tests/test_coalescing_engine.py), a
  cached plan with concurrent queues and coalescing read CUDA availability
  and NCCL version once each during preflight and once each during execution
  admission. [Copied contexts](../tests/test_collective_batch_runtime.py)
  could not reuse those readings after validation. The
  [weight handoff test](../tests/test_weight_handoff_distributed.py) exercised
  four real Gloo ranks.

These checks cover selected call paths and CPU behavior. Native GPU kernels,
NCCL stream ordering and steady-state throughput remain unverified. See the
[CUDA migration map](cuda_dependencies.md#backend-ownership-rule) for upstream
CPU probe exceptions.

## Benchmark backend isolation

On 2026-12-15, the full suite ran 3,062 tests on macOS arm64 with
Python 3.11.10 and PyTorch 2.5.1 CPU. It passed 3,011 and skipped 51.
The learned embedding CLI also completed two stable rounds with timed
verification and independent resource observation.

- Compared with `7b2d9b0`, all 38 built-in comparisons retained identical
  default manifests, candidate names, case conditions and timing scopes for
  both `cpu` and `cuda:0`. All 76 configurations were constructed without
  importing PyTorch. With site packages disabled, 177 benchmark tests
  passed and 184 were skipped.
- Eleven local CPU module and optimizer comparisons ran accuracy, timing
  and resource observation. Python call tracing saw no entries into
  `torch.cuda`. CUDA was uninitialized before and after the runs.
- The seven ordinary execution tests described [below](#operation-ownership-and-execution-paths)
  produced the same 6,411 project calls under the selected entry points as
  `7b2d9b0`. Per-function counts matched and no benchmark code ran within
  those calls. Adding three [inference tests](../tests/test_inference_engine.py)
  covered chunked prefill, decode, generation and scoring. In three paired
  runs only asynchronous completion polling counts varied. Neither revision
  loaded the benchmark package. This checks call paths only and provides no
  latency guarantee.
- [Group regressions](../tests/test_benchmark_groups.py) exercised two real
  Gloo ranks, including a one-rank exclusion followed by a cleanup failure,
  a changed implementation setting and a failed result copy.
  [Device timing](../tests/test_benchmark_measurement.py),
  [allocator](../tests/test_benchmark_resources.py) and NCCL placement checks
  used CPU substitutes. Native GPU execution and performance remain unverified.

## Operation ownership and execution paths

On 2026-12-15, macOS arm64, Python 3.11.10 and PyTorch 2.5.1 CPU, the
full suite ran 3,037 tests with 51 skips and no failures. All 251 focused
tests passed. Without site packages the CLI listed 38 built-ins.

- [Parallel component tests](../tests/test_parallel_component_comparisons.py)
  exercised CPU/Gloo layouts and gradient reductions. In same-version pickle
  round trips with protocols 0 through 5, all 36 component records with
  comparisons retained their metadata. All 11 [comparison factories](../tests/test_prepared_module_benchmark.py)
  retained their identity and prepared their defaults without loading PyTorch.
  [Cross-version comparisons](benchmarking.md#compare-saved-reports) use JSON reports.
- Seven ordinary execution tests ran against both `f2e21ed` and the updated
  package. Python call tracing under GPT forwards, storage signature reads,
  CPU AdamW application and communicator all-reduce counted 6,411 project
  calls in each run, with identical per-function counts and no entries into
  `tierweave.benchmarking`. This check covers the selected execution paths
  and provides no bound on latency or initialization cost.
- For the two-rank [Gloo test fixture](../tests/test_communication_runtime.py),
  the serialized plan selection packet was 2,202 bytes at `f2e21ed`, 2,325 bytes
  at `af3e20f` and 112 bytes with the cached digest. Two consecutive calls
  reused the same digest and both rejected a simulated peer mismatch.
  These sizes measure the Python object payload before transport framing.
- [Routing](../tests/test_communication_routing_comparisons.py) and
  [native batch admission](../tests/test_communication_runtime.py) used CPU
  substitutes. GPU kernels, native NCCL batching and GPU timing remain unverified.

## Benchmark isolation and performance evaluation

On 2026-12-15, macOS arm64, Python 3.11.10 and PyTorch 2.5.1 CPU with
one thread per process, the full suite passed 2,969 of 3,020 tests with
51 skips and no failures. All 43 focused component, discovery, metric and
block tests passed after the final export changes. Without site packages,
67 of 84 focused tests passed and 17 skipped. The CLI listed all 38
built-in declarations in that environment.

- [Isolation tests](../tests/test_prepared_module_benchmark.py) checked
  import boundaries and factory identity. A review of changed function
  bodies against `8bf9129` found changes confined to discovery, private
  comparison fixtures and benchmark execution. Ordinary component,
  optimizer and communication calls gained no benchmark checks or probes.
  Two CPU runs against that revision and the reviewed tree gave identical
  sequences of 4,891 TierWeave Python calls across GPT construction,
  training, gradient statistics, AdamW, inference and communication registry
  queries. Outputs, gradients, update directions and optimizer state matched.
- [Execution modes](benchmarking.md#execution-modes) passed for all 14 CPU
  built-ins, including an accuracy run with no timed samples. Performance
  and combined runs with one warmup and two samples passed for the same
  14 points and 23 default example points. Each eligible timing received
  separate resource evidence with `--resources`. After moving the logical
  work counts into the [component families](benchmark_metrics.md#logical-work),
  the same commands and a stable attention run retained all 125 comparable
  timings with identical metric definitions and fixed work amounts.
- Two-rank CPU/Gloo stable runs exercised AllReduce with two selected
  implementations and All-to-All with per-rank resource collection.
  A two-rank parallel MoE run passed for the functional and expert-parallel
  implementations and excluded the inference-only variant during training.
  [Timing tests](../tests/test_benchmark_measurement.py) and
  [resource tests](../tests/test_benchmark_resources.py) checked boundaries
  with controlled clocks and simulated CUDA event and allocator interfaces.
- The [comparison command](benchmarking.md#compare-saved-reports) matched
  31 timed rows and listed 18 exclusions from real built-in reports generated
  at `8bf9129` and the updated workspace. These short runs check compatibility
  only. They provide no evidence of a speedup or an absolute runtime overhead
  bound. Native CUDA events, allocator peaks and GPU performance remain unverified.

## Prepared components and composed benchmark workloads

On 2026-12-15, CPU tests ran on macOS arm64 with Python 3.11.10 and
PyTorch 2.5.1, using one CPU thread per process. Without site packages,
the CLI discovered 38 built-in comparisons, including 19 distributed
comparisons. The GPT registry reported 48 declared implementations and
one covered selector (`auto`). These counts describe declarations.
All 14 local CPU defaults and 23 default example points passed under
the CLI with seed 2026, one warmup and two verified samples. The full
suite passed 2,920 of 2,971 tests with the same 51 skips as the earlier
communication run. Without site packages the focused suite passed 134
of 206 tests and skipped 72.

- [Parallel components](../tests/test_parallel_component_comparisons.py)
  exercised TP, CP, SP and EP with Gloo, including a four-rank TP × CP
  rectangle. A separate two-rank `parallel_moe_gelu` run with 128 experts,
  widths 16 and 32, and `routing="spread"` passed 259 checks on each
  participant and retained the full representative report. [Exchange tests](../tests/test_communication_benchmark.py)
  covered inverse routing with empty senders and receivers.
- [Attention inference](../tests/test_attention_inference_benchmark.py)
  compared cached attention and K/V contents against full-history eager
  evaluation. [Low-precision tests](../tests/test_low_precision_comparisons.py)
  ran all 20 component candidates with CPU substitutes for native kernels.
  The [paged backend tests](../tests/test_inference_flashinfer.py) used real
  page management and a substitute for the native FlashInfer interface.
- The [five heterogeneous cases](../examples/benchmarking/heterogeneous.json)
  and [six two-rank training cases](../examples/benchmarking/parallel_training.json)
  passed. A four-rank run of `training_tp_sp` with `cp=2` also passed.
  [Negative tests](../tests/test_parallel_training_benchmark.py) distinguished
  a wrong second moment on just one owner rank.
- [Scoring and mixed serving](../examples/benchmarking/online.json),
  [handoff](../examples/benchmarking/handoff.json) and
  [overlap](../examples/benchmarking/overlap.json) passed their eligible
  CPU comparisons. Fault injection detected reordered top-k IDs, stale
  generations and an incorrect reduction. CPU excludes concurrent NCCL queues.

### Cross-precision training diagnostic

The following additional probe intentionally keeps the default absolute
drift budget of 0.001. It returns a failing comparison on this CPU.

```sh
python scripts/benchmark.py training-step --workload gpt --warmup 1 --repeats 2 \
  --candidate '{"precision.weight_dtype":"bfloat16"}'
```

At seed 2026, both configurations passed all 202 checks against their
respective eager calculations. The initial masters and moments agreed
exactly. Of 193 cross-configuration checks, 14 exceeded the budget.
Six elements in five master tensors exceeded it, all at positions where
the gradients changed sign. AdamW's first nonzero update after a zero-gradient
prime amplified these differences. Maximum master drift was 0.001487.
Nine published tensors exceeded the budget, with maximum drift 0.007694.
Every BF16 publication matched the exact BF16 cast of its own FP32 master.
This distinguishes precision drift from an incorrect cast or publication.
The diagnostic does not establish convergence or justify a looser tolerance.

No native GPU, NCCL, FlashInfer, DeepEP, FlashComm or Transformer Engine
performance or numerical results were obtained in this run.

## Built-in communication comparisons

On 2026-12-15 the [group comparisons](benchmarking.md#compare-communication-primitives)
ran on macOS arm64 with Python 3.11.10, PyTorch 2.5.1 and one CPU thread
per process. Without site packages the CLI listed 27 built-in experiments,
including 14 communication operations with 16 registered candidates.
All 13 single-process defaults and 23 mixed-suite points still passed.
CPU/Gloo discovery passed 2,885 of 2,936 tests with the same 51 skips
as before the change. All 196 focused tests passed. Without site packages,
152 passed and 44 skipped.

- Two Gloo ranks under `torchrun` passed all ten applicable default
  operations at seed 2026, one warmup and two verified samples.
  The native tensor gather and native reduce-scatter were ineligible.
  Their explicitly named Gloo alternatives passed. A separate Gloo run
  selecting only `combine` returned a failing exit status as expected.
  Its timed reference passed, but the DeepEP candidate was ineligible
  and the report assigned no speedup.
- A three-rank Gloo sweep used seed 2^63−1, one warmup and two verified
  samples. It covered all nine ordinary payload dtypes, four floating
  dtypes for differentiable exchange, SUM and MAX, root 2, equal and
  variable splits including empty blocks, and synchronous and asynchronous
  completion where supported. All 145 references and 290 eligible timed
  results passed exact comparisons. There were 36 NCCL-only exclusions.
- [Integration tests](../tests/test_communication_benchmark.py) checked
  borrowed WORLD, a noncontiguous subgroup with global ranks 0 and 2,
  and additional Gloo barrier and batch providers.
  [Coordination tests](../tests/test_benchmark_groups.py) covered different
  slowest ranks per sample, rank-local observation and cleanup failures,
  mismatched plans and preparation exclusions.
  The [exchange tests](../tests/test_communication_exchange_comparisons.py)
  verified inverse splits and receiver cotangents with numbered rows.
- A separate two-rank BF16 all-reduce probe registered an alternative
  provider. It joined discovery and passed. Corrupting rank 1 alone
  disqualified the measurement on both ranks. Different provider signatures
  under the same candidate name failed agreement before execution.
- The Gloo transport references also exercised the four GPU-only operations.
  The [routing tests](../tests/test_communication_routing_comparisons.py)
  used a CPU buffer substitute for padding, handle reuse, input mutation
  and first-order gradients. The [CLI tests](../tests/test_benchmark_suite_cli.py)
  checked NCCL setup order and cleanup with test doubles.
  No GPU, NCCL or native DeepEP implementation ran. These checks
  establish no throughput or overlap claim.

## Built-in optimizer comparisons

On 2026-12-15 the [four optimizer declarations](../tierweave/training/optimizers/README.md#built-in-comparisons)
ran on macOS arm64 with Python 3.11.10, PyTorch 2.5.1 and one CPU thread.
All 13 built-in defaults and all 23 mixed-suite points passed with seed
2026, one warmup and two verified samples. Without site packages, the CLI
listed all 13 built-ins and reported their references as unavailable at run
time. CPU/Gloo discovery passed 2,868 of 2,919 tests with the same 51 skips
as before this change. The focused suite passed 245 of 247 tests with
two skips. Without site packages, 145 passed and 102 skipped.

- A separate CPU sweep covered 96 configurations across four operations,
  FP32 and BF16 gradient storage, seeds 0, 2026 and 2^63−1 and four
  shapes per operation. All 96 FP64 references and 264 eligible timed
  results passed. Compilation was off for the sweep. Coverage included
  AdamW scalars and vectors, tall and wide Muon matrices, and all four
  local statistics modes. The CLI also passed all four modes with both
  automatic and clear flags. With BF16 orthogonalization, the default Muon
  eager and split paths passed for both gradient dtypes. FP32-only
  implementations were excluded.
- The [direction tests](../tests/test_optimizer_direction_benchmark.py)
  cover state mutation, mixed return dtypes, batch tails, byte limits,
  compiler opt-in and an incorrect high-precision reference. Independent
  [math tests](../tests/test_optimizer_reference_math.py) use a scalar
  AdamW example and a singular-value check of the Muon polynomial.
  [Private AdamW updates](../tests/test_adamw_apply_benchmark.py) exercised
  the native fused CPU kernel and the unfused path.
- CPU Inductor compiled AdamW, Muon and batched Muon directions for two
  4 × 8 matrices. Each passed one warmup and two verified measurements.
  The interpreter lacked `Python.h`, so this probe used existing Python
  3.11.10 SDK headers through a process-local include path. No GPU ran.

An additional [squared-norm check](../tests/test_optimizer_statistics_benchmark.py)
used one 1024 × 1024 gradient at seed 0. The FP64 sum of squares agreed
with `math.fsum` of the same squared values within one FP64 rounding unit.
The table gives signed relative errors against that high-precision result.
The [clipping coefficient](../tierweave/training/optimizers/norms.py)
uses a bound of 1 and the same epsilon for both calculations.

| Gradient storage | FP32 L2 norm | FP32 squared norm | Clipping coefficient |
| --- | ---: | ---: | ---: |
| FP32 | −9.90e-6 | −1.98e-5 | +9.88e-6 |
| BF16 | +3.12e-5 | +6.23e-5 | −3.12e-5 |

The error arose mainly during the FP32 norm reduction. Rounding the
final scalar square contributed less than 3e-8 in relative terms.
Summing elementwise squares in FP32 gave relative errors below 5e-8
but requires a gradient-sized temporary. Both eager results retain
`mismatch` at `rtol=1e-5` and receive no speedup. Both flags matched exactly.

Direct FP32 `torch.linalg.vector_norm` followed by squaring reproduced
the eager result exactly in 80 CPU comparisons across both storage
dtypes, one and four threads, seeds 0, 1, 2, 42 and 2026, and lengths
2^16, 2^18, 2^20 and 2^22. No result at 2^16 exceeded the threshold.
All results at 2^20 and 2^22 exceeded it, with a maximum absolute
relative error of 1.65e-4. Other reduction orders and devices may differ.

## Logical references and mixed precision

On 2026-12-15 the nine [built-in module comparisons](benchmarking.md#numerical-references-and-performance-baselines)
passed their default FP32 CPU runs on macOS 26.5.1 arm64, Python 3.11.10,
PyTorch 2.5.1 and one CPU thread. The 23-point mixed suite also passed.
Each run used seed 2026, one warmup and two verified samples.
Full CPU/Gloo discovery passed 2,840 of 2,891 tests with the same
51 skips as before the component migration.
The focused suite passed 405 of 412 tests with seven skips.
Without site packages, 147 passed and 114 skipped.

The [four-rank Gloo test](../tests/test_attention_parallel_reference.py)
checked TP, TP with SP, CP, TP × CP and TP × CP with SP for both bias
settings. It compared full eager reference outputs, input gradients and
every parameter gradient after projection and replica reductions. TP
prefill and two cached decode appends were compared with full-prefix eager
results. [Dense TP](../tests/test_tensor_parallel_cached_components.py)
and [expert parallelism](../tests/test_parallel_experts.py) exercised
GELU and SwiGLU. These are correctness checks. No GPU ran.

With the same default geometry and seed, zero warmups and one verified
sample, FP16 against FP32 and FP32 against FP64 passed for the available
CPU implementations. BF16 against BF16 passed. With BF16 against FP32,
all outputs passed but the following gradient elements exceeded the
unchanged `rtol=atol=0.03` limits. Each row reports counts per
implementation and the relative L2 error over the concatenated input and
parameter gradients of the measured module against FP32.

| Workload | BF16 implementations | Outside / total | Relative L2 | Affected gradients |
| --- | --- | ---: | ---: | --- |
| `attention.causal.training` | `eager` | 1 / 17,664 | 0.351% | `projection.weight` |
| `attention.gated_delta` | `functional`, `gated_delta` | 253 / 22,368 | 0.824% | Input and seven parameter tensors |
| `ffn.dense.gelu` | `functional`, `gelu` | 1 / 34,112 | 0.322% | `down.weight` |
| `ffn.dense.swiglu` | `functional`, `swiglu` | 2 / 50,752 | 0.371% | `down.weight` |
| `ffn.moe.gelu` | `all_experts`, `routed` | 2 / 67,584 | 0.405% | `router.weight` |

### BF16 gradient review

The evidence points to intermediate rounding. The checks used the same
BF16 inputs, weights and upstream gradients for both precisions. Switching
the reference boundary to FP64 preserved every failing index. Rounding only
the final FP32 outputs and gradients to BF16 produced zero failures.
Some operations [retain FP32 arithmetic](benchmarking.md#numerical-references-and-performance-baselines)
at an FP64 boundary.

- For attention and dense FFNs, recomputing the final weight gradient as
  `upstream.T @ activation` after rounding intermediate projections and
  activations reproduced every failing index. For MoE, differentiating
  selected softmax explicitly reproduced both router errors. All 16 tokens
  selected the same ordered experts at BF16 and FP32.
- For Gated DeltaNet, 111 errors came from Q projection weights and 102
  from K projection weights. A separate transposed-state recurrence with
  explicit BF16 rounding reproduced the measured output and all gradients
  bit for bit. Keeping Q and K in FP32 reduced the count to 21. In FP64,
  four central differences of the independent equation along joint input
  and parameter directions agreed with autograd to within `4.6e-9` after
  dividing by `max(1, abs(analytic derivative))`.
- Across seeds 0 through 15, 42, 99, 2026 and 2^63−1, the independent
  calculations reproduced the exact sets of failing indices for the eager
  output projection, both dense down projections and the GELU MoE router.
  At seed 8, two MoE scores for one token
  rounded to a tie and changed the second expert. This changed 56 output
  and 16,593 gradient elements beyond tolerance. Both BF16 dispatch paths
  still agreed within tolerance.

SDPA passed the FP32 eager check in the attention example. The failed
BF16 eager row kept its timings and had no speedup. The higher-precision
reference had no timing. Passing the same-precision check alone would
have missed these differences. Results depend on operands and arithmetic.
For `[2, 16, 32]` with seed 42, Gated DeltaNet had eight FP16 and 358 BF16
gradient elements outside tolerance against FP32, with matching outputs.
The [recurrence](../tests/test_gated_delta_benchmark.py) and
[SwiGLU](../tests/test_dense_ffn_benchmark.py) regressions compare the
reported counts with elementwise checks on the actual samples.

## Built-in GPT comparisons

The [standalone CLI](../scripts/benchmark.py) ran all nine
[component comparisons](../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison)
without the example, training or inference trees. Without PyTorch, listing
returned all nine entries and execution reported each reference as
unavailable. The [discovery tests](../tests/test_gpt_benchmark_discovery.py)
cover import isolation, registration order, backend discovery and manifest
checks. A test-only projection ran directly and via `--builtin` from its
declaration alone.

The same-precision replay against `9bc746a` preserved the CPU RNG state
and reproduced all 1,632 output and gradient tensors byte for byte.
For learned embedding, linear head, Gated DeltaNet and both activations
of dense FFN and local MoE, 160 configurations accounted for 1,272
tensors. All 2,544 reference and candidate checks passed on both
revisions. The comparison covered FP16, BF16, FP32 and FP64, seeds 0 and
2026, default and custom shapes, training and prefill, and one-token
decode where supported.

RMSNorm and attention accounted for the remaining 60 configurations
and 360 tensors. The runs used FP16, BF16, FP32 and FP64,
seeds 0, 2026 and 2^63−1, all three RMSNorm modes and causal attention
training with and without bias. Both revisions reported the same two
BF16 SDPA gradient mismatches against eager for shape `(2, 8, 64)` with
four heads and bias. Across the QKV weight, QKV bias and output projection
weight gradients, four elements exceeded tolerance at seed 0 and six at
seed 2^63−1. The `rtol` and `atol` limits remain 0.03.

## Local routing, recurrence, training and inference

On 2026-12-15, the [default suite](../examples/benchmarking/defaults.json)
passed all 23 comparison points across 22 experiments on macOS 26.5.1 arm64,
Python 3.11.10 and PyTorch 2.5.1 with one CPU thread. The CLI used seed
2026, one warmup and two verified samples. Disabling site packages or
requesting unavailable CUDA retained all 23 reports with exit status 1.
Full CPU/Gloo discovery passed 2,788 of 2,839 tests, with the same 51
skips as the preceding component and block run. Focused regression passed
326 of 330 tests. With site packages disabled, 72 passed and 92 skipped.

The eight additional experiments also passed 24 CPU comparisons with
overrides at seeds 0, 2026 and 2^63−1. These covered single-token top-1
GELU routing, eight SwiGLU experts, full-sequence Gated DeltaNet prefill,
seven 19-by-17 AdamW matrices, a three-layer GPT step, uneven prefill
chunks, a longer decode history and KV page sizes 8 and 16.

- [Local MoE](benchmarking.md#compare-local-moe-and-gated-deltanet) passed
  240 training comparisons across GELU and SwiGLU, both bias choices,
  FP32, FP64, BF16 and FP16, five seeds and three routing configurations.
  After sharing the local router, 32 dense and routed nanoGPT configurations
  matched `23d4e15` exactly for initial weights, logits, parameter gradients
  and CPU RNG state.
  Gated DeltaNet passed 480 training comparisons across six shapes, both
  bias choices, four dtypes and ten seeds. Both used the existing local
  component tolerances.
- The [inference stages](benchmarking.md#measure-prefill-decode-and-kv-paging)
  passed 18 default and modified CPU comparisons across three seeds.
  Maximum absolute error against full-context eager was below 3e-7.
  For two sequences of 18 tokens, page sizes 4 and 8 used 10 and 6 pages
  respectively, with allocated KV pools of 40,960 and 49,152 bytes.
  An attention candidate missing the KV interface was excluded and the
  following SDPA candidate completed normally.
- The [AdamW group](benchmarking.md#compare-a-cpu-adamw-update) passed
  24 combinations of shape, seed and verification mode. A single nonfinite
  master or moment disqualified the timed sample in both verification modes.
  The [activation policy tests](../tests/test_training_step_configuration.py)
  checked retained and recomputed GPT updates with resident and streamed
  weights. A deliberately ignored policy disqualified the comparison.

The CPU MoE candidate composes local dense experts. This run did not measure
expert-parallel communication, CUDA, FLA, ScatterMoE, SonicMoE, allocator
peaks or production speedups.

## Local component and block comparisons

On 2026-12-15, the [default suite](../examples/benchmarking/defaults.json)
passed all 15 comparison points on macOS 26.5.1 arm64 with Python 3.11.10,
PyTorch 2.5.1 and one intra-op thread. Each implementation used one warmup
and two timed repeats. Requesting unavailable CUDA or disabling site packages
kept all 15 reports and returned status 1. Full CPU/Gloo discovery passed
2,747 of 2,798 tests with the same 51 skips as the previous run. The focused
tests passed 249 of 250 with one skip. With site packages disabled, 57 passed
and 41 skipped. The [RMSNorm regression](../tests/test_rms_norm_benchmark.py)
also verifies that prefill and decode accept frozen scale buffers without
requesting parameter gradients.

A separate CPU run exercised all three modes of the
[local modules](benchmarking.md#compare-embedding-dense-ffn-and-lm-head)
and both FFNs in the [training block](benchmarking.md#compare-a-transformer-block).
It used the default dimensions (sequence length 1 for decode), seeds 0, 2026
and 2^63−1, no warmup and one verified sample. All 42 comparisons per dtype
passed in FP32, FP64 and FP16. BF16 passed 36 of 42. In all six BF16 block
comparisons the eager reference passed, but SDPA gradients exceeded the
shared tolerances. The reports retained the mismatches without a speedup.
The CPU RNG state was unchanged. These checks establish no GPU performance
or memory peak.

### BF16 block gradient review

Repeating the six BF16 comparisons with one warmup and two timed samples
reproduced every mismatch. Each side received identical input, parameters
and upstream gradient. The projected Q, K and V tensors matched exactly.
The first observed difference was the attention result before the output
projection, with maximum absolute error between 0.0078125 and 0.015625.
All six block outputs met the tolerance. The counts below cover the input
gradient and every parameter gradient in one sample per configuration.

| FFN | Gradient elements | Outside tolerance at seed 0 | At seed 2026 | At seed 2^63−1 |
| --- | ---: | ---: | ---: | ---: |
| GELU | 50,880 | 79 | 42 | 69 |
| SwiGLU | 67,520 | 167 | 91 | 77 |

Direct replay outside the runner reproduced each implementation's tensors
exactly. In a diagnostic replay, replacing only SDPA with the
[eager attention calculation](../tierweave/modeling/gpt/components/attention/softmax.py)
made all six outputs and gradients identical. Eager casts FP32 softmax
probabilities to BF16 before multiplying by V. SDPA has backend-defined
arithmetic. Replaying the same BF16 operands promoted to FP32 with the
original implementations gave maximum absolute error below 1.5e-5.
The [regression test](../tests/test_transformer_block_benchmark.py) checks
actual errors against `0.03 + 0.03 * abs(eager)` independently of the
observed counts, which can vary across kernels and hardware.

## Benchmark preparation and timed checks (2026-12-15)

On macOS 26.5.1 arm64 with Python 3.11.10 and PyTorch 2.5.1, all ten
[default comparisons](../examples/benchmarking/defaults.json) passed on CPU
with one warmup and two timed repeats. The [training test](../tests/test_training_step_benchmark.py)
detected a one-ULP change to the starting master weight and both AdamW moments
on the second timed baseline and blocked the candidate. The
[prefix test](../tests/test_prefix_reuse_benchmark.py) checked prefill and
decode with output vocabulary sizes of 19 and 32 on a 32-token model.

Requesting unavailable CUDA or disabling site packages retained all ten
reports with exit status 1 and no speedups. The [single-case command](../tests/test_benchmark_cli.py)
also failed its requested speedup threshold when preparation was unavailable.
Full CPU/Gloo discovery passed 2,725 of 2,776 tests with 51 skips. After aligning
the single-case `decode_steps` field across successful and unavailable reports,
all 169 focused tests passed. With site packages disabled, 52 runner, registry,
manifest, report and CLI tests passed and 10 skipped. No GPU execution or
throughput comparison was performed.

## Configuration, transfer ownership and checkpoint retries

On 2026-12-15, full CPU/Gloo discovery passed 2,646 of 2,697 tests.
The same 51 tests were skipped as on `bd54bba`. All 15 selected regression
cases failed on that revision and passed here. They cover RNG replay and
cached decode after configuration changes, task-map copies, linked checkpoint
outputs, pool leases, [update ownership](../tests/test_update_ownership.py)
and resident publication. Tests include synchronous and asynchronous DCP
retries and a two-rank rejection before writing.

The CPU comparison used macOS 26.5.1 arm64, Python 3.11.10 and PyTorch
2.5.1 with one intra-op and one inter-op thread. Two runs reversed process
startup order. Each used three warmups and 12 paired blocks alternating
revision order. The table reports medians and ranges of the 24 block medians
in milliseconds. The timing ranges overlap. These small workloads do not
measure GPU throughput or checkpoint I/O.

| Completed work | `bd54bba` | Updated |
| --- | --- | --- |
| Resident training step | 3.117 (3.029–3.199) | 3.148 (3.060–3.217) |
| Weight offload step | 3.348 (3.319–3.387) | 3.377 (3.292–3.463) |
| Gradient offload step | 3.360 (3.302–3.406) | 3.390 (3.338–3.443) |
| Decode one token | 0.686 (0.674–0.697) | 0.686 (0.678–0.704) |

Each training block timed ten independent second steps of the
[FP32 AdamW case](../examples/benchmarking/workloads/training_step.py) with width 32,
four microbatches of eight, seed 2026 and two CPU workers. Restore and priming
were outside timing. Loss, gradients, moments, masters and published weights
matched byte for byte in separate snapshots. Each [decode trace](../examples/benchmarking/workloads/inference.py)
used one two-layer GPT (0.031456M parameters, width 32, four heads, seed 314)
with a guarded tuple. Tokens 0–7 primed the cache, 8–11 warmed decode and
12–27 timed completed calls including CPU logits. All 20 decode outputs
matched byte for byte across revisions.

## Mixed resource contention

On 2026-12-14, the [executor](../tierweave/runtime/README.md#resource-admission)
comparison used `046da7d` and the working tree on an Apple M4, macOS 26.5.1,
Python 3.11.10 and PyTorch 2.5.1. Full discovery ran 2,684 tests with
2,633 passes and 51 skips. All six added tests passed. Skipped cases and
reasons matched the baseline, including GPU, NCCL, optional kernel and
compilation prerequisites. The focused run passed 185 tests and skipped
one CUDA test. With site packages disabled, 173 passed and 13 were skipped.

The [ready queue tests](../tests/test_executor_ready_queue.py) check
interleaved priorities, changing bottlenecks, higher-priority successors,
backend refusal and independent CPU collective progress. A task ID with
numeric string ordering exposed a stalled group when the representative
selection used a different comparison from the ready heap. Using the same
less-than comparison restored the baseline submission order. A separate
comparison used numeric string IDs that raised on greater-than comparison.
All 4,000 graphs (seeds 20,000–23,999) matched the baseline, including 870
expected failures. With the previous executor the two- and four-repeat cases
exceeded the heap work bound.
Separate mutations that prevented priority replacement, omitted queue
advancement or combined admission domains also failed the relevant tests.

Across 20,000 deterministic CPU graphs (seeds 0–19,999, 814,619 tasks),
backend admission, submission, completion, output retirement, returned values,
wait reasons and failure behavior matched. The comparison included 4,000
shared-slot graphs and 5,061 profiled graphs. There were 15,650 successful
runs and 870 expected errors each for backend admission, submission,
completion polling, stalled progress and missing capacity. Another check
failed completion polling at every position in 64-task graphs with one slot
and 1, 4, 16 or 32 distinct claims. In all 256 cases the original failure
surfaced, the failed handle retained its value, no later task submitted
and the backend rejected reuse. In 250 successful executions of one warm
128-task graph with varying completion delays (seed 773), submission order
and outputs matched, every queue drained and all capacities were restored.

### Shared slot measurements

Both versions ran the same warm plans with tracing off and 64 ordinary
in-flight slots. Three warmups preceded 12 paired samples alternating version
order. Times cover completed `Executor.run` calls. The CPU double from the
ready queue tests ran empty actions with zero poll delay. Each task took one
poll except for the [alternating streams](#contended-graphs). With N tasks
and R repeats, task i (zero-based) claimed one slot and `1 + i // R` units
of a second resource with capacity N. Slot capacity was one unless specified.
Submission order matched on every run. Heap counts came from separate runs.

| Tasks and claims | All heap pops before → after | Before, median ms [min–max] | After, median ms [min–max] |
| --- | ---: | ---: | ---: |
| 64, R = 2 | 3,134 → 315 | 1.291 [1.270–1.314] | 0.304 [0.282–0.328] |
| 128, R = 2 | 12,414 → 635 | 4.985 [4.888–5.322] | 0.635 [0.588–0.739] |
| 256, R = 2 | 49,406 → 1,275 | 20.391 [20.047–20.877] | 1.235 [1.206–1.265] |
| 512, R = 2 | 197,118 → 2,555 | 84.406 [83.321–86.295] | 2.465 [2.361–2.563] |
| 256, R = 4 | 25,025 → 1,271 | 10.123 [9.971–10.509] | 1.190 [1.153–1.222] |
| 512, all distinct | 2,046 → 2,046 | 2.249 [2.138–2.347] | 2.230 [2.086–2.289] |
| 512, all identical | 2,046 → 1,534 | 2.162 [2.066–2.200] | 2.195 [2.083–2.325] |
| 512, slot only | 2,046 → 2,046 | 2.151 [2.118–2.215] | 2.166 [2.064–2.205] |
| 384, alternating streams | 2,296 → 1,910 | 1.955 [1.866–2.039] | 1.912 [1.814–1.999] |
| 512, R = 2, capacities 512 and 262,144 | 512 → 512 | 1.461 [1.359–1.540] | 1.475 [1.374–1.530] |
| 512, no claims | 512 → 512 | 1.334 [1.259–1.388] | 1.325 [1.254–1.371] |

Separate `tracemalloc` runs during execution measured peak traced Python
allocations of 227,416 → 195,056 bytes for 512 tasks at R = 2 and
149,704 → 149,672 bytes for alternating streams. These exclude setup and
native allocations. The slot-only median rose slightly.

Repeated shifts between bottlenecks can still require checking each distinct
group. In a separate alternating-stream check each task claiming both A and B
also needed `1 + i // 2` units of a third resource with capacity equal to the
number of dual claimants. For 192 and 384 total tasks, heap pops changed
from 15,931 to 9,045 and from 62,587 to 34,485 respectively. Submission
order matched. Doubling the workload still nearly quadrupled the counts.

With `TorchBackend("cpu")`, 512 independent FP32 row additions used R = 2,
secondary capacity 65,792, two workers and default polling. Intra-op,
inter-op, OpenMP and MKL each used one thread. Inputs were two fixed
512 × 1,024 standard normal tensors (seed 1701). Outside timing, each run
reset outputs to NaN and matched the full addition exactly. Separate traced
runs verified submission order. At one slot, median completed time fell
from 97.378 ms [96.300–106.036] to 12.733 ms [12.601–12.893]. At 512
slots it was 11.095 ms [10.454–29.706] and 11.130 ms [10.476–11.559].
These probes do not establish training or inference throughput, GPU
performance or device memory usage.

## Shared KV references, model bindings and session release

On 2026-12-14, CPU validation used Python 3.11.10 and PyTorch 2.5.1 with
one OpenMP and MKL thread per process. Full discovery ran 2,678 tests with
2,627 passes and 51 skips. All 23 additional tests passed. The skipped
cases and reasons matched `8fbf88d` and covered GPU and NCCL execution,
optional kernels, compiled artifacts and Inductor prerequisites.
The focused run passed 318 tests and skipped three. With site packages
disabled, 39 tests passed and 286 were skipped. FlashInfer and graph replay
used CPU doubles. This run does not establish native GPU accuracy, memory
peaks or throughput.

- [Ordinary and replayed decode](../tests/test_inference_flashinfer_graph.py)
  matched full forward with 14 page references occupying eight physical
  pages in a 12-page pool. Reordered prefill used 16 references. Three
  branches reached the prepared limit of 24 references while preserving
  the parent's partial tail. [Memory previews](../tests/test_inference_memory_declarations.py)
  covered 280 combinations of pool, batch and context limits, int32
  overflow and rejection one byte below the declared budget.
- A separate CPU exercise used seed 197, 196 cache configurations and
  70 operations per configuration. It included 2,013 forks, 722 appends
  with copied tails and 147 appends with more references than physical
  pages. All 1,012 rollbacks and 3,713 rejected appends preserved committed
  lengths and page counts. Declared metadata and workspace bytes matched
  the allocated buffers. Releasing all sequences returned every page.
- [A CPU embedding](../tests/test_inference_adapters.py) rejected another
  instance's `forward` and returned the original scores after restoration.
  [Model guards](../tests/test_inference_guard_cache.py) covered ordinary
  and revision-based checks, dynamic lookup and callable wrappers. A
  changed receiver blocked both replay and fallback before KV append.
- [Connection tests](../tests/test_inference_serving_connection.py) used
  real local pipes with CPU test engines. Malformed replies failed pending
  waiters and an older success could not restore a stopped endpoint.
  A separate two-replica check injected a release `KeyError`. The failed
  release ran once, its session stayed closed to new turns and the healthy
  replica completed 31 new requests. The client rejected a version 1
  handshake.

## OPD and GRPO weight exports

On 2026-12-14, CPU validation used Python 3.11.10 and PyTorch 2.5.1 with
one OpenMP and MKL thread per process. Full discovery ran 2,655 tests with
2,604 passes and 51 skips. The skipped tests and reasons matched `3e7c240`
and covered GPU and NCCL execution, optional kernels, compiled artifacts
and Inductor prerequisites. With site packages disabled, 16 focused tests
passed and 16 were skipped.

The [export checks](../tests/test_example_weight_export.py) exercised
run metadata with and without a latest pointer, future step names, path
aliases, linked data directories and shards, CLI overrides and a destination
that changed during the gather. A separate export beside a checkpoint or
unrelated `.metadata` file remained valid. A failed serialization released
the assembled CPU tensors even while the caller held the exception. A
failed replacement preserved the previous file. A simulated directory
sync error after replacement surfaced to the caller and left a complete,
reloadable new file.

- One CPU training step produced a teacher run with five files. OPD rejected
  exports to its config and latest pointer. Two local Gloo ranks rejected a
  new file inside the step's data directory before training. With seed 27,
  one OPD update from the run and one from the explicit step produced 15
  identical canonical tensors. The teacher file inventory and SHA-256
  digests were unchanged.
- [Two OPD ranks](../tests/test_nanogpt_opd_parallel.py) used the same
  relative teacher argument from different working directories. Both
  rejected a destination that matched the teacher rank's input before
  model loading.
- The [two-trainer test](../tests/test_example_colocated_snapshot.py) failed
  during a partial write. Both ranks saw the error, the previous bytes
  remained intact, and retrying the same version restored both shards.
  The [disjoint GRPO test](../tests/test_nanogpt_grpo_placement.py) placed
  the only trainer on rank 1. Rank 0 received both the input conflict and
  the injected export error.
- Three local Gloo ranks ran GRPO with one trainer, two rollout replicas,
  three prompts, three responses per prompt and one policy epoch per round.
  Sync, semi-async and async runs each reached version 2, replaced an
  existing file and reloaded nine finite canonical tensors. No temporary
  files remained.

## Tracked work and weight ownership

On 2026-12-14, validation used Python 3.11.10 and PyTorch 2.5.1 on CPU
with one OpenMP and MKL thread per process. Full discovery ran 2,642 tests
with 2,591 passes and 51 skips. The skipped cases and reasons matched
`1ccf038` and covered GPU and NCCL execution, optional kernels, compiled
artifacts and Inductor prerequisites. With site packages disabled, 164
focused tests passed and nine were skipped.

- [Worker and fused operation tests](../tests/test_fused_runtime.py) injected
  explicit `False` returns, timeouts and finalizer failures. The backends
  attempted the remaining waits, blocked dependent actions and retained
  resources through repeated close calls. A simulated CUDA event completed
  locally while a second backend was still denied the same device claim.
  The [batch tests](../tests/test_collective_batch_runtime.py) exercised
  the installed c10d manager with a substitute process group, including a
  missing aggregate handle and a wait returning `False`.
- [CUDA submission tests](../tests/test_torch_backend.py) simulated failures
  while restoring the previous stream or device. Close drained the recorded
  event in all four cases. When an earlier wait also failed, the original
  action error was reported and the device and storage stayed reserved.
  These tests did not exercise CUDA hardware.
- [Training communication](../tests/test_communication_runtime.py) and
  [inference pipeline transport](../tests/test_inference_pipeline_transport.py)
  rejected nonempty P2P batches with no completion handles. In a separate
  threaded graph, a missing handle and a partial post both blocked the
  consumer and kept both tensors alive after the task caught the error.
  One aggregate handle completed two transfers. A rejected dtype allowed
  normal cleanup without posting.
- A CPU GPT prefill used two layers, two heads, width eight, seed 72 and
  three tokens. A tracked wait at output download returned `True` or
  `None` in the successful runs. Logits matched a full forward at relative
  tolerance 1e-5 and absolute tolerance 1e-6. Returning `False` or raising
  a timeout kept both reserved KV pages and all 24 weight readers held.
  Each run also attempted the next registered wait exactly once.
- Two threads each acquired a reader on a separate store with the same
  key and version for 100 iterations per residency mode. All 800 attempts
  to release a foreign or copied lease were rejected. Each of the 400
  original leases retired safely, including a repeated release. The
  [store tests](../tests/test_weight_store.py) also check staged payload
  identity, version reuse after restore and stale CPU publication.
  [Retained weight tests](../tests/test_weight_staging_concurrency.py)
  checked that ordinary staging could not install an empty cache.
- Two threads raced single-weight and bucket staging on one replica for
  100 successive versions per configuration. Resident and streamed storage
  each ran with and without pooling. In all 400 races exactly one path
  acquired the reservation. Each winner published the expected CPU value
  and version and left no active staging or device slot.
- [Weight handoff](../tests/test_weight_handoff_distributed.py) ran on four
  local Gloo ranks. A separate two-rank probe injected `False` after a real
  receive completed. Both waits ran, both peers rejected publication and
  the previous generation remained readable.

## Training storage and replica agreement

On 2026-12-14, CPU tests used Python 3.11.10 and PyTorch 2.5.1 with
one OpenMP and MKL thread per process. Distributed tests used local Gloo
groups. Full discovery ran 2,619 tests with 2,568 passes and 51 skips
covering GPU and NCCL execution, optional kernels, shared compiled artifacts
and Inductor build prerequisites. With site packages disabled, 78 focused
tests passed and 10 were skipped. The following probes exercised the
failures observed at `af7acfd`.

- With one FP32 weight initialized to 1, two AdamW steps used gradients
  of +1 and −1, a learning rate of 0.1 and zero weight decay. Replacing
  the gradient between steps previously left +1 in the download view
  and produced a master weight of 0.800000. The rebound and uninterrupted
  runs now both read −1 and finish at 0.905263. The [bucket tests](../tests/test_bucket_store.py)
  compare the full master and moments exactly. They also exercise invalid
  offsets, overlapping replacements, live readers, warm view reuse and
  changes made to the weight registry alone.
- A separate CPU comparison crossed resident and streamed FP32 weights
  with activation retention and recomputation. Each run trained a pair
  of linear layers (3 → 5 → 2) with tanh for eight AdamW steps using
  seed 1701 and batches of four. Replacing gradients, backing and any
  resident weights with independent nonzero-offset views before steps
  2–8 matched uninterrupted execution exactly for every loss, gradient
  and checkpoint state. These tests do not measure GPU transfer behavior.
- With two compute copies and one optimizer owner, a difference in a
  non-owner's compute weight previously passed both the live diagnostic
  and an exact save. Both now reject the difference on both ranks.
  The [checkpoint tests](../tests/test_checkpoint_distributed.py) also
  cover a one-ULP difference, exact and relaxed restore, mismatched policies
  and invalid storage on just one rank. With private storage, an injected
  copy failure on one rank reaches the checkpoint manager on both ranks
  without a shared-memory barrier.
- Changing the second rank's base learning rate from 0.01 to 0.2 after
  one step previously produced different masters. Both ranks now reject
  the step at version 1 and retain the same master. The [four-rank tests](../tests/test_optimizer_replica_distributed.py)
  check DDP and HSDP on initial and cached plans, including successful
  changes to an agreed step control and rejection before executor entry.

## Executor resource contention

On 2026-12-14 the [resource admission](../tierweave/runtime/README.md#resource-admission)
comparison used `71c48d9` and the working tree with changes to execution
planning and the executor. The host was an Apple M4 running macOS 26.5.1, Python
3.11.10 and PyTorch 2.5.1. Torch runs used two backend workers, one thread
each for intra-op, inter-op, OpenMP and MKL, and one rank.

Full discovery ran 2,611 tests with 2,560 passes and 51 skips. The skipped
tests and reasons matched the baseline and covered GPU and NCCL execution,
optional kernels, compiled artifacts and Inductor build prerequisites.
With site packages disabled, 111 focused tests passed and two were skipped.

An initial run exposed a race in the [serving connection test](../tests/test_inference_serving_connection.py).
It resumed a paused engine before the server necessarily processed cancellation.
The cancellation assertion failed in five of 100 baseline trials and four of
100 working-tree trials. Waiting for a subsequent reply on the ordered connection
before resuming the engine passed 250 trials on each version. The serving
implementation and cancellation assertions stayed unchanged.

The [ready queue tests](../tests/test_executor_ready_queue.py) cover partial
release, alternating bottlenecks, distinct request sizes, CPU collective
progress, priority across polls, backend refusal, profiling and completion
failure. They also check warm plan reuse without sorting, invalidation and
unhashable integer resource amounts. A separate comparison
ran 182 directed or enumerated cases and 20,000 random graphs (seeds 0–19,999)
against the previous executor with deterministic completions. Admission,
submission, polling, releases, output retirement, values, wait reasons and
expected errors matched, including retries and repeated graph runs. Running
the new tests with the old executor exceeded the heap operation bound in
all four contention cases. Removing the capacity threshold check from the
new executor also failed the staggered release test.

### Contended graphs

The following probes used a completion double with no tensor work. They timed
complete `Executor.run` calls on a warm plan with tracing off, 64 ordinary
slots and zero poll delay. Twelve paired samples alternated version order
after three warmups. All tasks submitted exactly once in matching order.
Counts include pops from **all** executor heaps on a separate run.

| Tasks and capacity | Heap pops before → after | Before, median ms [min–max] | After, median ms [min–max] |
| --- | ---: | ---: | ---: |
| 64, one slot | 2,080 → 254 | 1.553 [1.454–1.594] | 0.186 [0.172–0.200] |
| 128, one slot | 8,256 → 510 | 6.276 [6.268–6.325] | 0.363 [0.357–0.375] |
| 256, one slot | 32,896 → 1,022 | 26.330 [25.524–26.378] | 0.735 [0.723–0.754] |
| 512, one slot | 131,328 → 2,046 | 110.268 [106.754–111.708] | 1.526 [1.487–1.563] |
| 384, alternating releases | 57,536 → 2,296 | 47.504 [45.670–47.691] | 1.466 [1.419–1.487] |
| 256, distinct requests | 32,896 → 1,022 | 25.939 [25.688–25.991] | 0.773 [0.747–0.782] |
| 512, capacity 512 | 512 → 512 | 0.842 [0.835–0.853] | 0.804 [0.795–0.823] |
| 512, no claims | 512 → 512 | 0.782 [0.772–0.789] | 0.721 [0.710–0.733] |

Each task completed on the next poll except in the alternating case. There,
128 tasks claimed A, 128 claimed B and 128 claimed both, with one unit
per claim and capacity one per resource. The first A task completed on poll
one and the first B task on poll two. Later single-resource tasks each took
two polls. Dual-resource tasks had priority over those later tasks.

In the distinct case all tasks claimed a common slot and 1 through 256 units
of a second resource with capacity 256. An earlier implementation created
one queue per distinct request and woke all queues on each slot release.
Grouping by the common blocker removed that repeated work. The measured
pop counts do not bound graphs with many simultaneously eligible queues.
Separate `tracemalloc` runs measured peak traced Python allocations of
131,760 → 125,816 bytes for 512 tasks sharing one slot and 107,688 →
110,664 bytes for alternating releases. These peaks exclude plan preparation.

Another graph ran 512 independent FP32 row additions on `TorchBackend("cpu")`
with one shared slot, 64 ordinary slots and the default polling interval.
Each task added 1,024 elements from two fixed inputs (seed 1701) into its own
output row. Twelve paired runs alternated order after three warmups. Median
completed graph time fell from 118.388 ms [117.222–122.390] to 12.443 ms
[12.211–12.849]. Resetting output to NaN and comparing every element to
the full tensor addition took place outside timing. Every comparison passed
exactly. This artificial contention includes worker and completion waits.

### Completed CPU training and inference

Both versions used the [nanoGPT smoke model](../examples/model/nanogpt/configs/smoke.json)
with 0.109M parameters, FP32, SDPA, zero dropout, model seed 1337 and input
seed 1701. Sixteen paired rounds alternated version order in separate
processes. Each round rebuilt state and measured three calls after two
warmups per version. Setup, input preparation, numerical checks, profiling
and session creation and release were outside timing.

| Workload | Before, median ms [min–max] | After, median ms [min–max] | Input tokens/s at median before → after |
| --- | ---: | ---: | ---: |
| Streamed training | 13.951 [13.416–16.803] | 13.971 [13.621–15.805] | 18,350 → 18,323 |
| Resident training | 11.179 [10.766–11.752] | 11.127 [10.872–11.431] | 22,901 → 23,008 |
| Cached inference | 5.905 [5.353–6.272] | 5.874 [5.065–6.084] | 5,419 → 5,448 |

Each `train_step` included recomputation, clipping at 1.0, AdamW at a constant
0.0006 and publication for two microbatches of four 32-token sequences.
Streamed training used a capacity-one CPU link, 512-byte bucket target and
prefetch and optimizer windows of 16. Resident training used no link limit,
a 25 MiB target and windows of two. In diagnostic steps, 171 of 172 streamed
tasks observed a resource wait, with 16 weight staging tasks. None of the
92 resident tasks observed a resource wait or staged weights. Both versions peaked at
936,448 bytes in each staging pool for streamed training and 435,456 host
and zero device staging bytes for resident training. Both pools were on CPU.
Losses, gradients, published and master weights, optimizer moments, versions
and final CPU RNG state matched exactly.

Each inference sample included an eight-token prefill and eight single-token
decode calls for two sequences with fixed inputs. All logits matched exactly.
The cache used eight of 16 four-token pages at length 16 and returned to zero
after release.

An earlier version grouped even lone waiters. Over eight paired rounds its
streamed median was 14.160 ms versus 13.903 ms before the change. In a
separate 15-step check, all 2,565 releases with waiters found exactly one
task waiting. The final version keeps a lone waiter individually. Median
changes were below 0.6% for all three final comparisons, with overlapping
ranges. These samples establish no clear end-to-end gain. Process memory
peaks, GPU throughput and distributed overlap remain unmeasured.

## Training startup and checkpoint resume

On 2026-12-14 full discovery on the working tree based on `4305003` ran
2,600 tests with 51 skips and no failures. The CPU environment used Python
3.11.10 and PyTorch 2.5.1 with one OpenMP and MKL thread. Skips covered GPU
execution, NCCL, optional kernels, compiled artifacts and Inductor build
prerequisites. Of 79 focused tests, 78 passed and one required CUDA placement
and host transfers. With site packages disabled, 14 configuration, preparation
and launcher tests passed.

- The [control tests](../tests/test_nanogpt_control.py) check that two Gloo
  ranks accept different mapping orders, reject numeric representation
  mismatches and report invalid metadata on both ranks. Seven additional
  two-process CLI runs covered a `min_lr` mismatch, synchronous and asynchronous
  saves, continuation from a run or its explicit latest step, branching and
  two rejected output paths. The mismatched run created no output. File hashes
  stayed unchanged after rejected historical and cross-run writes.
- The [training CLI tests](../tests/test_nanogpt_cli.py) reproduce an attempt
  to publish step four over a run already at step five. On a case-insensitive
  volume both a single-process CPU run and a two-process Gloo run resumed
  through a case variant of the run directory. Both Gloo ranks rejected
  mixed-case paths inside an existing checkpoint and at the next step's
  directory. The rejected runs left file hashes unchanged. A separate CPU
  check injected a configuration replacement failure and supplied a malformed
  pointer. Each failure left the original files intact and emitted no training
  events.
- A three-step CPU run with dropout 0.2 saved synchronously at step one using
  `4305003`, resumed with the updated code for an asynchronous save at step
  two, then resumed with `4305003` for step three. Losses, learning rates and
  the entire final checkpoint payload matched uninterrupted training with
  `4305003` exactly. The v2 contract preserved integer `min_lr=0`.

## Backend shutdown and distributed serving

On 2026-12-14 the working tree based on `90d2909` ran 2,597 tests with
51 skips and no failures using Python 3.11.10 and PyTorch 2.5.1 on CPU with
one OpenMP and MKL thread. Skips covered GPU execution, NCCL, optional kernels,
compiled artifacts and Inductor build prerequisites. Of 228 focused tests,
225 passed and three required CUDA or NCCL. With site packages disabled,
77 focused tests passed.

- The [runtime tests](../tests/test_fused_runtime.py) cover overlapping
  shutdown, worker self-close and unconfirmed device completion using CUDA
  event doubles. A separate CPU check ran 50 cycles on each of the CPU,
  CPU communication and device communication lanes of both `ThreadBackend`
  and `TorchBackend`. All 300 cycles rejected worker self-close, reentry and
  submission during retirement. The [executor tests](../tests/test_executor.py)
  use weak references to check that repeated shutdown after a callback failure
  releases completed callbacks and intermediate callers.
- The [engine tests](../tests/test_inference_engine.py) inject a rejected
  close vote and failures during KV, control and pipeline cleanup. A separate
  adapter failure check verified one shutdown vote and one runtime drain
  across two close attempts.
- The [transport tests](../tests/test_inference_serving_transport.py) cover
  a 64-byte test capacity, split prefill and decode batches, command rejection,
  release failure and Store failures on both ranks. They check that an idle
  session's failed release is reported once per caller without replay and
  that failure before the first release still allows cleanup. In 24 additional
  runs with multiple sessions, the test engine retained only the sequence
  whose release failed. A separate check compared 5,000 one- and two-ID
  lists against UTF-8 JSON encoding (seed 20261214).
  All 2,731 fitting lists and 2,269 oversized lists were classified correctly.
  A rejected decode on one retained session left another session usable.
  The [two-process Gloo test](../tests/test_inference_tp_serving.py) completed
  the next request after rejecting an oversized ID and an invalid UTF-8 ID.

## Step controls, task lifetimes and serving

On 2026-12-14 full discovery on the working tree based on `09e5bee` ran
2,582 tests with 51 skips and no failures. The run used Python 3.11.10 and
PyTorch 2.5.1 on CPU with one OpenMP and MKL thread. Skips covered CUDA,
NCCL, optional kernels, native compiler artifacts and a development-header
check for Inductor. All 230 focused tests passed. With site packages
disabled, 137 dependency-free tests passed.

- The [training tests](../tests/test_nanogpt_training.py) cover a zero-rate
  update and compare two AdamW and Muon steps against reference updates.
  A separate metadata check used 601 synthetic parameter entries, decay
  of 0 or 0.1 and five scheduled steps ending at zero. Per-step resolved
  configurations fell from 601 to two for AdamW and three for mixed Muon
  and AdamW. Serialized settings for every entry matched the per-parameter
  reference at setup and on every step. This counts configurations only.
- The [executor tests](../tests/test_executor.py) check lifetime after the
  last consumer. Ten additional CPU Torch runs released the projected
  tensor before a downstream check. Both communication lanes rejected a
  missing order before the first action.
- A CPU comparison with the previous sampler matched token IDs and generator
  state for 576 seeded draws across FP16, BF16 and FP32 inputs, including
  ties, top-k and top-p. All 81 nonfinite rows left generator state unchanged.
  The [serving tests](../tests/test_inference_serving.py) also compare extreme
  finite logits against FP64 probabilities and check mixed-batch retirement.
- The [router](../tests/test_inference_routing.py) and
  [connection tests](../tests/test_inference_serving_connection.py) gate
  submission and release separately. An additional 20 cycles each with a
  local endpoint and a multiprocessing pipe verified timeout, retry, name
  reuse and page cleanup using a test engine. These checks did not measure
  throughput or peak allocator memory.

## Local GPT scheduling windows

On 2026-12-14 the [two-layer GPT case](../tierweave/training/engine/README.md#compare-completed-training-steps)
ran in the working tree based on `09e5bee` on Apple M1, macOS 26.0.1,
Python 3.11.13, PyTorch 2.8.0, one Torch thread and two backend workers.
Default shape and seed 2026 gave four microbatches of eight sequences of
length eight, hidden width 16, 24 parameter tensors and eight buckets.
Each row changes one control from 1 to 2, with two warmups and five timed
second steps per side. Times are medians in milliseconds with observed ranges.

| Window and common placement | 1 | 2 | Peak leased host staging bytes, 1 → 2 |
| --- | ---: | ---: | ---: |
| `prefetch_depth`, streamed weights | 30.607 (29.830–31.439) | 29.661 (29.021–30.804) | 14,144 → 17,536 |
| `grad_transfer_window`, CPU gradients | 30.716 (29.590–31.242) | 28.629 (28.207–38.075) | 8,768 → 17,536 |
| `optimizer_window`, resident weights and local gradients | 27.813 (27.290–27.857) | 27.217 (26.548–28.574) | 3,392 → 6,592 |

Each pair passed the whole-model PyTorch and publication checks with zero
observed cross-configuration drift. The streamed workload completed 32
weight staging tasks per step. CPU accumulation completed 16 contribution
transfers. Both the slot capacities and the actual dependency maps changed
in all three comparisons. The optimizer comparison kept the same edge counts.
With resident weights, increasing prefetch depth from 64 to 128 changed neither
the nonempty slot capacities nor the dependencies. The command returned 1
with a failed `window_effect` check, retained samples and no speedup.

Timing ranges overlap on this CPU. These observations do not establish a
stable throughput improvement or GPU overlap. Focused regression ran 533
tests with five skips and no failures. With site packages disabled, 85 tests
ran with 22 skips and no failures.

## Completed training step comparisons

On 2026-12-14 the [training-step case](../tierweave/training/engine/README.md#compare-completed-training-steps)
ran on an Apple M1, macOS 26.0.1, Python 3.11.13 and PyTorch 2.8.0, with one
Torch thread and two backend workers. Runs used the working tree based on
`b95ca35`, seed 2026, four microbatches of eight rows, width 16, two warmups
and five timed samples per implementation. Each row has its own baseline.
Both sides include task tracing and exclude the first update. Times below
are medians with the observed minimum and maximum in parentheses.
These Linear measurements predate the switch to planned buckets. Use a fresh
baseline with the current layout when evaluating a performance change.

| Changed setting | Baseline (ms) | Candidate (ms) | Observed candidate behavior |
| --- | ---: | ---: | --- |
| `offload.weight` | 4.333 (4.110–4.629) | 4.779 (4.596–5.239) | Eight weight staging tasks. Resident tensor payload fell from 1,088 bytes to zero. |
| `offload.grad` | 4.409 (4.046–4.733) | 4.763 (4.620–4.936) | Four host accumulation tasks. Peak leased host staging rose from 1,088 to 2,176 bytes. |
| `precision.grad_storage_dtype` | 4.645 (4.190–4.727) | 4.350 (4.247–4.610) | Gradient payload fell from 1,088 to 544 bytes. |

Timing ranges overlap. A previous run of the same workload had a slower
BF16 median than FP32, so these samples do not establish a consistent
speedup. Both offload comparisons had zero observed numerical drift. With BF16 the
largest absolute drift was 2.20e-4 across gradients and 3.05e-6 across
published weights. All three passed the independent reference and path
checks. On a single row of width one with one microbatch, BF16 bias-gradient
drift reached 0.001270, above the default 0.001. The independent checks still
passed. That report retained the samples and withheld the speedup.

The [case tests](../tests/test_training_step_benchmark.py) also perturb the
starting momentum, inject matching faults in both paths and suppress the
requested offload. Focused regression ran 391 tests with five skips and no
failures. With site packages disabled, 44 tests ran with 16 skips and no
failures. These CPU measurements cover
local execution and staging leases. GPU transfers, total allocator peaks,
distributed updates and learning quality remain unmeasured.

## Benchmark and configuration checks (2026-12-14)

On an Apple M1 with macOS 26.0.1, Python 3.11.13 and PyTorch 2.8.0, the
focused suite ran 258 tests with three skips and no failures. A separate
run with site packages disabled ran 33 tests with seven skips and no failures.
All three option schemas could be inspected without PyTorch. The four default
[benchmark commands](../scripts/benchmark.py)
completed on one CPU thread with two warmups and five timed samples per
implementation. Liger RMSNorm was inapplicable on CPU. CUDA and NCCL were
not exercised.

Full discovery during development ran 2,552 tests with 50 skips and did
not pass. Both Inductor subtests passed with the SDK headers available,
and a serving cancellation test passed on rerun. Two distributed failures
also reproduced on the unmodified base revision `a35e6d2` in this environment.
The [disjoint GRPO placement](../tests/test_nanogpt_grpo_placement.py)
timed out during CPU group creation. The [OPD spare-replica comparison](../tests/test_nanogpt_opd_parallel.py)
had one weight outside tolerance in `blocks.0.mlp.up.weight` with an
absolute difference of 5.97e-6. The acceptance limits remain unchanged.

## Configuration effects and gradient storage

The [registry tests](../tests/test_configuration.py) compare scalar defaults,
origins, invalid inputs and unknown effects. The [precision tests](../tests/test_block_precision_config.py)
check the five effect domains and an explicit override that resolves to
the inherited metadata. The [gradient tests](../tests/test_gradient_accumulation_benchmark.py)
exercise fresh accumulators, per-addition rounding and a separate drift
budget. They reject rounding only at the end even with a loose drift budget.

The default [gradient case](../tierweave/training/state/README.md#compare-gradient-storage)
ran with Python 3.11.13, PyTorch 2.8.0 and one CPU thread. For 4,096 elements,
eight contributions and seed 2026, both gradients matched their respective
storage recipes exactly. The maximum absolute difference between the two
FP32 representations was 0.00410712. The gradient tensors held 16,384 bytes
in FP32 and 8,192 bytes in BF16. This comparison excludes optimizer work,
collectives and allocator peaks. It does not evaluate convergence.

## Explicit prefix reuse benchmark

The [benchmark command tests](../tests/test_benchmark_cli.py) exercise four
CPU workloads, JSON output and failure status. The
[prefix tests](../tests/test_prefix_reuse_benchmark.py) check repeated trials
with aligned and partial pages, zero and nonzero decode steps, detection of
perturbed logits, duplicate KV allocation with matching logits, and sequence
release after a failed append workload.

With Python 3.11.13, PyTorch 2.8.0 and one CPU thread, the default
[`prefix-reuse` command](../scripts/benchmark.py)
ran eight branches with a 32-token prompt, three fixed decode inputs per
branch and 16 tokens per page. Independent prefill processed 256 tokens and
occupied 24 pages at completion. Explicit fork processed 32 prompt tokens and
occupied 10 pages. Both used the same 24-page pool. The last prompt logits
and all three decode outputs matched exactly on this run. The test covers
engine-level sharing only. CUDA performance and automatic cache hits remain
unmeasured.

## Uncached scoring and explicit KV forks

The [engine tests](../tests/test_inference_engine.py) compare `score_full`
against full-sequence PyTorch logits, selected token log probabilities and
top-k. They run with zero KV pages and alongside a live sequence in a full
pool. [Cache tests](../tests/test_inference_cache.py) cover shared aligned
and partial pages, independent writes, failed admission, rollback, and
releasing a parent while its children still hold the prefix.
The [TP](../tests/test_inference_tp.py) and [PP](../tests/test_inference_pipeline.py)
comparisons check fork agreement and divergent continuations on real Gloo
ranks. Decode replay also exercises forked page tables with the existing
[FlashInfer test backend](../tests/test_inference_flashinfer_graph.py).

The [GRPO rollout comparison](../tests/test_nanogpt_grpo_rollout.py)
checks the seeded samples and their behavior log probabilities after sharing
prompt prefill. In a CPU run with one 32-token prompt, eight four-token
responses and 16 tokens per page, prefill processed 32 tokens and the
pool peaked at ten pages. Independently prefilling the eight sequences
requires 256 prompt tokens and 24 pages at the same batch width.
With an explicit 12-page limit, a 128-token prompt and four two-token
responses fit in one batch using eight shared prefix pages and four private pages.
The measured peak was 12 pages and prefill processed 128 tokens.

The [eight-rank OPD configuration](../examples/configs/dp2-tp2.json) was
rerun with the same four-rank teacher checkpoint, student seed and sampling
streams as the cached teacher run below. The zero-page teacher produced the
same logged losses and sampled reverse KLs. All 108,864 exported FP32
student parameters were bitwise identical after two updates on CPU/Gloo.
Full unittest discovery ran 2,528 tests with 51 skips and zero failures.
Real CUDA/NCCL execution and GPU throughput remain unmeasured for this change.

## Token scoring and on-policy distillation

A frozen two-layer teacher scored the sampled responses of a one-layer
student with a different hidden size. Two CPU AdamW updates used three
prompts per batch, three response tokens per prompt and temperature 0.75.
The eager PyTorch reference sampled from each updated student and computed
both models' full-vocabulary logits. The example requested one teacher
log-probability per sampled token.

| CPU placement | Maximum final weight difference | Maximum step loss difference | Maximum sampled reverse KL difference |
| --- | ---: | ---: | ---: |
| Teacher and student in one process | 1.38e-7 | 5.22e-8 | 2.61e-8 |
| Student on rank 0, teacher on rank 1 (Gloo) | 1.38e-7 | 5.22e-8 | 2.61e-8 |

The [OPD comparison](../tests/test_nanogpt_opd.py) checks every logical
student parameter. The [scoring tests](../tests/test_inference_engine.py)
check selected logits, full-vocabulary normalization, empty selections,
cached prefixes and admission failure. [Tensor-parallel](../tests/test_inference_tp.py)
and [pipeline-parallel](../tests/test_inference_pipeline.py) execution
also exercised score selection on CPU/Gloo. The documented smoke command
loaded a training checkpoint, completed three OPD updates and exported a
student that the inference engine could load and score.

The [distributed OPD comparison](../tests/test_nanogpt_opd_parallel.py) checks
two optimizer updates against eager PyTorch, including every exported student
weight, the global loss and the sampled reverse KL. Its CPU/Gloo layouts include

- Colocated TP2 × CP2 training with all four offload components, a PP4 sampler
  and two TP2 teacher replicas. One context shard contains only prompt tokens.
- Interleaved PP2 training with two virtual chunks per rank, a disjoint sampler
  and a PP2 teacher spanning a training rank and the sampling rank.
- MoE training with DP2, sequence-parallel TP2 and EP2, per-block offload,
  DP2 replicas of TP2 + EP2 student inference, and DP2 replicas of EP2 teacher inference.
- A single trainer on rank 2, two disjoint sampler replicas with one prompt
  between them, and a TP2 teacher.

The [eight-rank example](../examples/configs/dp2-tp2.json) also ran two FP32
updates after loading a four-rank training checkpoint. With the same teacher
checkpoint and rollout RNG streams, a single-rank trainer and a single-rank
teacher gave a maximum final parameter difference of 3.15e-6 over 108,864
elements. The maximum absolute differences in the two logged losses and
sampled reverse KLs were 1.38e-7 and 2.98e-8. With one dense replica per role,
moving the sampler and teacher from the trainer rank to two dedicated ranks
gave bitwise identical weights and matching logged losses for the two updates.
A separate CPU run trained a
BF16 DP2 student with optimizer sharding, CPU gradient and optimizer-state
placement, a colocated TP2 sampler and an FP32 teacher. Both updates completed
and all exported BF16 parameters were finite. On PyTorch 2.5.1, full unittest
discovery ran 2,519 tests with 51 skips and zero failures. Distributed
verification used CPU/Gloo. CUDA/NCCL numerical parity and physical offload
bandwidth remain unmeasured.

## Local attention training benchmark

On 2026-12-13, eager and SDPA ran full-sequence causal attention on an Apple
M4 CPU with macOS 26.5.1 and PyTorch 2.5.1. The batch size was 2, hidden width
128, with four heads, projection biases, FP32, and zero dropout. The runs used
seed 2026, one PyTorch thread and `highest` FP32 matmul precision. Each
implementation received the same inputs, parameters and upstream gradient for
each sequence length. The working tree was based on `7dcc963`.

Times in milliseconds cover one completed forward and its input and parameter
gradients. Each entry summarizes 40 samples after 10 warmups. Fixture
construction, optimizer updates and numerical checks are outside this interval.

| Sequence length | Eager median | SDPA median | Eager p95 | SDPA p95 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.374 | 0.354 | 0.392 | 0.376 |
| 256 | 2.024 | 2.332 | 2.131 | 2.390 |

The table below gives maximum absolute errors against eager. All six tensors
had zero nonfinite or out-of-tolerance elements at both lengths, with
`atol=3e-5` and `rtol=3e-4`.

| Sequence length | Output | Input gradient | QKV weight gradient | QKV bias gradient | Output projection weight gradient | Output projection bias gradient |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4.77e-7 | 1.55e-6 | 5.72e-6 | 5.72e-6 | 5.72e-6 | 0 |
| 256 | 4.81e-7 | 2.03e-6 | 1.14e-5 | 1.53e-5 | 1.53e-5 | 0 |

This host had no CUDA device. To reproduce a row, use the documented case
with its corresponding sequence length. [Attention benchmark example](../tierweave/modeling/gpt/components/attention/README.md#compare-attention-training-implementations)

Full unittest discovery during integration ran 2,505 tests with 51 skips and
zero failures. The focused tests also cover training without biases, discovery
of a newly registered implementation, a mismatch in just one parameter's
gradient, and exclusions for incompatible backward contracts or layouts.
[Attention benchmark tests](../tests/test_attention_benchmark.py)

## Framework benchmarking (2026-12-13)

The [RMSNorm case](../tierweave/modeling/gpt/components/norm/rms.py)
ran in training mode on CPU with PyTorch 2.5.1, FP32, shape `(2, 16, 128)`,
seed 2026, two warmup calls and five completed timing samples per implementation.
For these operands, PyTorch RMSNorm matched the reference with zero maximum
absolute error in the output, input gradient and scale gradient. The Liger
registration reported its CUDA device requirement. The report serialized as
strict JSON. This machine had no CUDA device.

Full test discovery during development ran 2,498 tests with 51 skips and zero
failures. After the final reporting and cleanup changes, 45 targeted runner,
RMSNorm, decode, cost-database and runtime-profiling tests ran with one CUDA
skip and zero failures. They cover reference-buffer reuse, propagation of
execution errors after cleanup, gradient-only mismatches and retained latency evidence after
a decode tolerance failure.

## Joint tensor- and context-parallel attention (2026-12-13)

Eight CPU/Gloo training ranks used TP=4 and CP=2 in each attention layer.
Both comparisons used FP32, two microbatches per update, and two AdamW
updates. The reference ran ordinary PyTorch autograd on a single CPU
over the same complete sequences. The table gives the largest elementwise
absolute difference over all parameters and both updates.

| Workflow | Optimizer input gradient | Updated weight | Loss |
| --- | ---: | ---: | ---: |
| Standalone language-model training | 4.47e-8 | 4.48e-7 | 2.38e-7 |
| GRPO actor with a separate dense rollout rank | 5.96e-8 | 5.28e-7 | 2.24e-8 |

The standalone test reconstructs each logical tensor from the optimizer
owners and checks identical parameter copies, including the tied embedding.
It enables CPU placement for compute weights, gradients, master weights and
optimizer state. GRPO compares both actors on the same online responses
through two weight publications. Their six-position causal input splits
the four response actions 1:3 across the context ranks. An eight-rank
training checkpoint also loaded into a single dense inference rank.
Prefill and cached decode logits agreed with the independently updated
dense model to 1.49e-8. Separate TP=2, CP=2 runs exercised sequence
parallelism with activation recomputation, and a two-stage pipeline.
These runs used PyTorch 2.5.1. Full unittest discovery ran 2,484 tests
with 51 skips and zero failures. CUDA/NCCL parity requires GPU hardware.
[Standalone comparison](../tests/test_nanogpt_joint_tp_cp.py) ·
[GRPO comparison](../tests/test_nanogpt_grpo_tp_cp.py) ·
[Sequence-parallel comparison](../tests/test_nanogpt_training_parallel.py)

To reproduce the standalone comparison and print per-step errors, run
`TIERWEAVE_REPORT_NUMERICS=1 python -m unittest tests.test_nanogpt_joint_tp_cp -v`.
With eight visible CUDA devices and NCCL, this also compares the eight-GPU
layout against the dense reference on GPU 0.

## Parallel LLM examples (2026-12-13)

The same [DP2/TP2 configuration](../examples/configs/dp2-tp2.json) ran through
standalone training on four CPU/Gloo ranks, semi-async GRPO on eight ranks and
standalone generation on four ranks. GRPO published four optimizer updates.
The generation CLI loaded its canonical export and completed both requests.

Training comparisons checked parameter updates and global loss against a
single model, including DP2 × PP2 × TP2, PP2 × CP2, interleaved PP and
expert-parallel MoE. A PP2 × TP2 run offloaded compute weights, gradients,
master weights and optimizer state, saved a checkpoint and resumed to the
next update. Inference comparisons covered prefill and decode with TP, PP
and EP, and requests to two serving replicas. Colocated and disjoint GRPO
comparisons checked exported parameters against a single-rank trainer.
These runs used one host and PyTorch 2.5.1. Full unittest discovery ran
2,480 tests with 50 skips and zero failures. CUDA/NCCL was unavailable.
[Training](../tests/test_nanogpt_training_parallel.py) ·
[Pipelines](../tests/test_nanogpt_pipeline_training.py) ·
[Inference](../tests/test_example_inference_parallel.py) ·
[GRPO](../tests/test_nanogpt_grpo_placement.py)

## GRPO scheduling modes (2026-12-13)

All three [schedules](../examples/grpo/README.md#scheduling) ran for 20 batches
and 40 AdamW updates on CPU/Gloo with streamed trainer weights and two TP2
rollout replicas (five processes). Each mode's saved weights reproduced its
final fixed-seed TP evaluation in a dense inference engine. Sync admitted
only current-version groups. Semi-async admitted one group two optimizer steps
old in each batch after the first. In this async run, each replica supplied
ten accepted batches and nine additional batches exceeded the lag limit.
A separate async run with a zero-step limit admitted only current-version
groups. Completion order and discard counts can vary between runs.

Two tests control progress with process events. The
[semi-async test](../tests/test_nanogpt_grpo_phased.py) holds a replica after
prefill until the trainer finishes two optimizer steps. Its completed group
then joins a fresh group in the next batch. The
[async test](../tests/test_nanogpt_grpo_async.py) holds one replica through
two updates from the other. The older batch is rejected and the idle replica
receives fresh weights and resumes. CUDA/NCCL was unavailable on this host.

## LLM example entry points (2026-12-13)

The reorganized [examples](../examples/README.md) passed full unittest
discovery on CPU with PyTorch 2.5.1. It ran 2,455 tests in 158.4 seconds with
50 skips and zero failures. The training CLI and a two-worker Gloo launch
from outside the repository each published a step-one checkpoint. The
inference CLI loaded a local character-model checkpoint, generated two tokens,
then appended a second prompt and continued the session. The GRPO regression
ran two rounds with a dense trainer and two tensor-parallel rollout workers.

## Online nanoGPT GRPO (2026-12-13)

The [GRPO recipe](../examples/grpo/README.md) ran on CPU/Gloo with
one dense training rank and two tensor-parallel rollout ranks. With seed 42,
100 rounds and two AdamW updates per round, the fixed-seed evaluation's mean
copy reward went from 0.4883 to 0.9336 and token accuracy from 11.46% to 73.96%.
Reloading the saved canonical weights into a single-rank inference engine
reproduced both final scores. A separate evaluation drew 64 three-token prompts
with seed 20261213, eight answers per prompt and three tokens per answer. On
that sample, mean reward went from 0.5148 to 0.8818 and token accuracy from
13.67% to 57.03%. These measurements describe the eight-token copying task.

The [end-to-end test](../tests/test_nanogpt_grpo.py) checks the first update's
policy ratio against the probabilities recorded by TP rollout, the second
update's drift on the same answers, KL against the initial policy, and the
versions evaluated before and after training. Separate runs exercised dense
rollout and a TP3 rollout with an untied vocabulary head and single-token
responses. A 20-round streamed-weight TP2 run
produced the same evaluation reward and token accuracy as resident weights.
Full unittest discovery ran 2,455 tests with 50 skips and zero failures.
CUDA/NCCL was unavailable on this host.

## Live weight handoff across disjoint groups (2026-12-13)

The [four-worker regression](../tests/test_weight_handoff_distributed.py) ran
with PyTorch 2.5.1 on CPU/Gloo. Training ranks 0 and 2 published versions 0
and 2 to TP inference ranks 1 and 3 through a 256-byte staging budget. Streamed
column shards of fused QKV became three row ranges on each receiver. The case
also exercised stale host mirrors on resident source weights, BF16-to-FP32
conversion, renamed store keys and equal source replicas. Prefill and decode
matched the dense reference for both generations.

A version disagreement and a single receiver's finalization failure rejected
the candidate on every rank. The next attempt succeeded on the same link.
A simulated Work error following a real P2P transfer invalidated the link.
A request using the previously published version continued decoding correctly
after the failed transfer.

The opt-in NCCL test requires four CUDA devices. This host had no CUDA
devices or NCCL backend.
A separate three-process Gloo check sent a byte tensor and a scalar from rank 2
to rank 0 using a seven-byte wire buffer while rank 1 stayed outside the bridge.
Full unittest discovery ran 2,448 tests in 155.2 seconds with 50 skips and
zero failures.

## Shared reshard planner, training resume and inference loading (2026-12-13)

Validation used arm64 macOS, Python 3.11.10 and PyTorch 2.5.1. A separate
seeded coordinate check (seed 20261213) compared 400 randomly generated pairs
of one- through four-dimensional layouts, including reordered local pieces and
replicas. All 4,288 copies reproduced the reference values at 27,485 target
elements with exact coverage. The [planner tests](../tests/test_resharding.py)
also cover scalars, incomplete source coverage, overlapping rectangles and
determinism under replica reordering.

- [Distributed DCP resume](../tests/test_checkpoint_reshard_distributed.py)
  restored direct AdamW from two interleaved row partitions to three uneven
  column partitions. The whole-matrix Muon case changed axes over a 2→4→2
  process sequence and compared subsequent updates to a full-matrix reference.
  The tests used real local Gloo processes and shared-filesystem DCP reads.
- [Placement and continuation](../tests/test_checkpoint_weights.py) exercised
  14 supported combinations of compute residency, master and optimizer-state
  placement, gradient residency and reduction placement on the CPU backend.
  An AdamW update was saved, restored into different placements and local keys,
  and continued. Restored tensors and counters matched exactly. The next
  update matched uninterrupted training within FP32 tolerances.
- [Checkpoint-to-inference loading](../tests/test_checkpoint_weights_distributed.py)
  read a column-partitioned checkpoint into a two-rank TP model with three
  disjoint QKV row ranges per rank. Local weights matched the dense reference
  exactly. Prefill and decode logits matched within the test tolerances. A
  separate checkpoint with divergent source replicas failed admission.
  Single-process tests exercised an older committed generation after a later
  update and validated tied nanoGPT logits after AdamW and Muon training.
- [TP](../tests/test_inference_tp.py), [EP](../tests/test_inference_ep.py) and
  [PP](../tests/test_inference_pipeline.py) exercised full canonical weights
  through the shared planner on their supported distributed model paths.
- A seeded DCP round trip (seed 121326) saved 24 two- to four-dimensional
  tensors in 80 physical slots, including 12 same-rank replicas. Restore
  changed the partition axis and checked the backing, master and both AdamW
  moments in all 62 destination slots against dense reference tensors. Both
  inferred and explicit inference layouts reproduced the selected regions
  exactly after conversion to FP32, BF16 or FP16.
- The [checkpoint validation tests](../tests/test_checkpoint_weights.py)
  exercise rectangle reads after the checkpoint manager closes. A checkpoint
  with a misshapen backing fails in both consumers. A misshapen AdamW moment
  fails before restore applies state, while inference can still read the
  compute weights. The [target layout test](../tests/test_inference_weights.py)
  also checks the number of layout constructions during loading.

Full unittest discovery ran 2,435 tests in 154.1 seconds with 48 skips and
zero failures. The structure check passed for 526 Python files.
The placement matrix also has a CUDA variant, and the TP test includes an
opt-in two-GPU NCCL run. This host had no CUDA devices or NCCL backend.

## Overlap of device-reduced owner updates (2026-12-12)

The [completed-step benchmark](../examples/benchmarking/experiments/training_optimizer.py) compared
`53741cb` and framework source digest `ff54c5e09ac4` on an arm64 Mac using
PyTorch 2.5.1, one Torch thread and two executor CPU workers. One rank trained
64 FP32 matrices of shape 64×64 (0.262M elements) in eight mixed AdamW/Muon
buckets with two microbatches, device-designated gradient reduction, CPU master
and state, resident compute weights, a norm limit of 1.0 and a 16 MiB matrix
batch budget. Four alternating pairs each ran eight warmup and 31 timed steps
per version. Each sample ends after weight publication.

| Version | Completed steps | p50 (ms) | p95 (ms) | Range of per-run medians (ms) |
| --- | ---: | ---: | ---: | ---: |
| `53741cb` | 124 | 15.29 | 15.83 | 15.19–15.36 |
| Independent owner updates | 124 | 15.34 | 16.40 | 15.13–15.75 |

Final loss and state digests matched exactly. Both graphs had 153 logical tasks
and 1.125 MiB of host staging capacity. A separate diagnostic step on each run
confirmed eight fused CPU AdamW calls and eight batched Muon orthogonalizations.
The CPU results show no end-to-end speedup. NVIDIA transfer/compute overlap and
GPU step latency still require device measurements.

A four-rank Gloo comparison exercised 28 blocks with 14 combinations of
weight, gradient, master, state and reduction placement. DDP and ZeRO-1 each
completed two clipped training steps. Per-rank checks compared weights, owner
gradients and optimizer state with a reference and verified checkpoint restore
and slot retirement. Graph regressions also cover final owner synchronization,
window reuse, publication joins, custom callbacks, storage aliasing and
rejection of nonfinite gradients with a download in flight. Full test discovery
ran 2,409 tests with 47 skips and zero failures.

## Training communication and buffer planning (2026-12-12)

The [TP optimizer benchmark](../examples/benchmarking/experiments/tp_optimizer.py) compared
`425ab2e` with the refactor (framework source digest `36c0a8f5a685`). Four
Mac CPU/Gloo processes ran TP2 × DP2 with alternating shard owners, 32 FP32
Muon matrices of shape 32×32, two microbatches, CPU master/state and a global
norm limit of 1.0. Both versions used PyTorch 2.5.1 with one Torch thread and
two executor CPU workers per rank, a 256 MiB microgroup target and a 16 MiB
matrix batch budget. Each version ran first in two of the four pairs. Each process
warmed up for eight steps and measured 41. Each sample includes publication
and uses the slowest rank's completed-step time.

| Version | Completed steps | p50 (ms) | p95 (ms) | Range of per-run medians (ms) |
| --- | ---: | ---: | ---: | ---: |
| `425ab2e` | 164 | 34.12 | 45.13 | 33.49–35.58 |
| Refactor | 164 | 33.87 | 37.42 | 33.44–34.17 |

The per-run medians overlap. Every rank retained 296 logical tasks and
136 KiB of host staging capacity. Final loss and state digests matched
exactly per rank across all runs, and every step completed its publication.
Separate comparisons matched 72 baseline graph and preview descriptions across
PP, TP, optimizer ownership, gradient reduction domains and window sizes.
Full test discovery ran 2,398 tests with 47 skips and zero failures.
NVIDIA training-step latency and NCCL overlap remain unmeasured.

## Owner-side fused CPU AdamW (2026-12-11)

The completed-step benchmark compared the working tree immediately before the
CPU routing change (including the extracted phase functions) against the new
eager path. The framework source digests start with `34e9232e58d8` and
`df88a7767832`, respectively. Apple M4, PyTorch 2.5.1, one Torch thread and two
executor CPU workers ran 64 FP32 matrices of shape 128×128 in eight buckets,
with two microbatches, a global norm limit of 1.0 and resident weight publication.
Each of four rounds alternated checkout order. Each process warmed five steps
and measured 21. The table gives pooled p50 / p95 over 84 completed steps per cell.

| Accumulated gradient and setup | Previous (ms/step) | Fused CPU AdamW (ms/step) | Median reduction | Optimizer graph tasks per rank |
| --- | ---: | ---: | ---: | ---: |
| CPU | 15.73 / 16.55 | 12.00 / 12.74 | 23.7% | 16 → 8 |
| Device placement on CPU backend | 20.48 / 22.14 | 11.73 / 13.15 | 42.7% | 56 → 16 |
| Device placement, two Gloo ranks, DDP | 29.26 / 30.79 | 19.27 / 20.14 | 34.1% | 56 → 16 |
| Device placement, two Gloo ranks, ZeRO-1 | 25.84 / 27.10 | 18.66 / 19.92 | 27.8% | 28 → 8 |

An untimed single-rank step observed eight calls to PyTorch's native fused AdamW
for each gradient placement. Host staging capacity remained 9 MiB for CPU gradients and
fell from 7 to 3 MiB for device gradients. After 26 steps, all 320 tensors
(published weights, masters, accumulated gradients and moments) matched the
baseline within `rtol=3e-5, atol=1e-6`. The largest absolute difference was
`7.53e-7` in both single-rank configurations.

The two-rank measurements use the same workload dimensions and sampling protocol
and take the slower rank for each completed step. Each DDP rank owned all eight
buckets. ZeRO-1 assigned four to each rank. After 26 steps the maximum absolute
master difference across versions was `1.85e-7` in both modes. Replicated DDP
state matched exactly within each version. Four-rank Gloo regressions also
verified owner selection and publication. Full discovery ran 2,372 tests with
46 skips and zero failures. NVIDIA training latency, PCIe transfers and NCCL
overlap remain unmeasured. See the [benchmark options](runtime_profiling.md#optimizer-step-comparisons).

## Extracted AdamW and Muon phase functions (2026-12-11)

Against `8f286df`, the AdamW functions matched the original results exactly
for scalar, vector and matrix parameters with Python or tensor controls.
Muon orthogonalization matched for tall, wide and batched matrices in FP32,
BF16 and FP16. The input tensors retained their original values.

The [completed-step benchmark](runtime_profiling.md#optimizer-step-comparisons)
ran six CPU training steps with TorchInductor on Apple M4 using 64 FP32
32×32 Muon matrices and four matrices per bucket. The two revisions produced
identical loss and state digests at step six. On both revisions the diagnostic
step issued 240 compiled `bmm` calls, and the graph count remained at 16 after
warmup. Full unittest discovery ran 2,365 tests with 45 skips and zero
failures. CUDA execution was not measured.

## TP microgroup device apply by rank (2026-12-11)

Four-rank graph tests assign a device master shard to one rank and a
device optimizer state in another microgroup to its task host. They check
the copy, reader and commit dependencies on both the writing ranks and
the ranks that retire directly. With CPU master and state, a two-slot
window allows the second group's math to start independently of the first
group's output copy. A one-slot window waits for retirement.

Two CPU/Gloo ranks completed five FP32 Muon training steps with four
512×256 matrices assembled across TP shards, CPU master and optimizer
state, two microbatches and two 1 MiB optimizer microgroups. Both ranks
finished with all candidates and leases retired. A separate dispatch
trace recorded gather 0, gather 1, scatter 0, scatter 1 on both ranks.

Full unittest discovery ran 2,364 tests in 135.5 seconds with 45 skips
and zero failures. NVIDIA execution and overlap remain unmeasured.

## Intermediate rollback with unconditional TP device apply (2026-12-11)

The [completed-step benchmark](runtime_profiling.md#optimizer-step-comparisons)
compared `ce2d2d1` with an intermediate graph that restored ordinary bucket
tasks and unconditionally scheduled TP device apply on participating ranks.
The timing predates the per-rank device-write check. The four-layer nanoGPT
workload used 0.857M parameters, width 128, sequence length 32 and two
microbatches of two. Both variants used FP32 eager Muon with a 16 MiB matrix
budget, resident weights, device gradients and CPU master and optimizer state.
Four paired rounds alternated execution order on Apple M4 CPU with
PyTorch 2.5.1, one Torch thread and two executor CPU workers. Each process
warmed four steps and measured eleven complete steps through publication.

| | Merged tasks (`ce2d2d1`) | Intermediate rollback |
| --- | ---: | ---: |
| Median of four round medians (ms/step) | 26.74 | 26.54 |
| Range of round medians (ms/step) | 25.67–27.51 | 26.01–26.80 |
| Logical tasks per step | 133 | 144 |
| Backend submissions in the separate diagnostic step | 128 | 139 |

The intermediate graph was faster in two rounds and slower in two. Both
graphs used nine buckets, reserved the same 48,088,064 host slot bytes
and dispatched the same four Muon orthogonalization shapes. Final loss
and the digest of published weights, master weights, gradients and
optimizer state matched at step 15 in every pair.

Full unittest discovery on the intermediate graph ran 2,364 tests with 45
skips and zero failures. The TP graph tests covered collective order and
unconditional device apply across consecutive microgroups. Distributed
execution used CPU Gloo. NVIDIA step latency and communication overlap
remain unmeasured.

## Compiled Muon matrix batches (2026-12-11)

The compiled-math tests capture stack, batched products and per-parameter
candidate writes in a full Torch graph. A warmed CPU profiler saw twelve
`aten::bmm` calls for four matrices split into two chunks with two
Newton–Schulz iterations. Both chunks reused one captured graph. Ordinary
bucket tests change momentum and per-parameter update counts between calls,
including transitions into and out of a batch. Placement tests compare
resident and streamed weights, CPU preparation/device continuation,
candidate commits and publication through an update, skip and update.

Real Gloo tests exercise complete heads on ZeRO owners with TP2×DP2 and
heads assembled across two TP ranks with two microgroups in flight. Captured
graphs include both the task and head dimensions. Weight and momentum
updates match a per-head reference. The two-rank communicator executes
gather 0, gather 1, scatter 0, scatter 1. Managed candidates retain distinct
storage, including strided output-projection heads, and a failure after
native execution preserves the buffers until completion is confirmed.
With matching shapes and different update counts, the TP test observes the
first task's state staging and calculation before the second task is staged.
Replicated-state protocol tests use different local matrix budgets and a
serialized math test double to check agreement across four ranks.

Full unittest discovery ran 2,365 tests in 151.2 seconds with 45 skips and
zero failures. This machine has no NVIDIA GPU. The distributed execution
tests used Gloo on CPU.

The [completed-step benchmarks](runtime_profiling.md#optimizer-step-comparisons)
ran FP32 Inductor on Apple M4, PyTorch 2.5.1 and Python 3.11.10. Each of three
rounds rotated the parent commit `2991b68` and the compiled-batch implementation
in `ce2d2d1` with zero and 16 MiB matrix budgets. Both revisions used merged
optimizer tasks. Each fresh process warmed four steps and timed eleven,
including backward, clipping, optimizer computation and
publication. The table reports pooled p50 / p95 in milliseconds, taking the
slowest rank at each step. Graph counts stayed constant during timing.

| Workload | Parent | New, 0 MiB | New, 16 MiB |
| --- | ---: | ---: | ---: |
| 64 matrices of 32×32, four per ordinary bucket | 15.90 / 16.77 | 15.87 / 19.38 | 15.87 / 17.38 |
| Four-layer nanoGPT, width 128, two microbatches | 24.77 / 28.53 | 24.64 / 25.75 | 25.59 / 26.17 |
| TP2, complete heads local | 17.74 / 18.63 | 17.95 / 21.14 | 16.62 / 22.39 |
| TP2×DP2, whole matrices assembled after ZeRO reduction | 34.81 / 46.22 | 33.87 / 36.02 | 33.28 / 36.28 |

Local-head p50 fell 7.4% with batching, with lower medians in every
round and a higher pooled p95. Assembled-matrix p50 fell 1.8%, with two
of three rounds faster. The ordinary bucket had essentially equal p50s.
NanoGPT was slower in all three rounds (+3.9% pooled p50).
The ordinary matrix bank used one executor CPU worker in all variants
because concurrent cold Inductor tracing failed on the parent with this
Torch build. The other workloads used two workers. All used one Torch thread.

Separate warmed CPU diagnostics observed 640 `mm` and 320 `addmm` calls
become 240 `bmm` calls per ordinary matrix-bank step. For TP2 local heads
the count per rank changed from 480 to 15 `bmm` calls. On the matrix bank,
the median cumulative time in the compiled callables fell from 2.63 to
2.36 ms per step. Argument preparation fell from 1.47 to 0.84 ms and
live matrix-batch admission took 0.89 ms. These diagnostic timings were
collected separately from the end-to-end samples.

At step 15 the zero-budget variants matched the parent's saved tensors bit
for bit in all four workloads. With 16 MiB, the largest absolute differences
were 1.79e-7 in published weights, 5.31e-8 in gradients and 4.31e-9 in Muon
momentum. Local TP heads matched bit for bit. Logical task counts, host
slot reservations and the per-rank all-to-all sequences matched the parent.

## TP optimizer microgroup batching (2026-12-11)

The distributed head-wise tests exercise complete QKV row units and
output-projection column units, and compare updates with independently
calculated dense head-wise Muon. Two Gloo ranks assemble split units in
two microgroups with a window of two. Tracing the communicator checks
gather 0, gather 1, scatter 0, scatter 1 on both steps. Four ranks exercise
TP2 with sharded DP owners and with replicated optimizer states. The latter
keep individual task calculations and check the copies for exact agreement.
The tests also cover streamed weights, CPU master/state, clipping, skipped
updates, nonfinite gradients, checkpoint restore and staging retirement.

Effective graph dependencies in the four-rank CPU-state fixture require DP
reductions and acceptance before TP math. With `max_in_flight=64` and
`optimizer_window=2`, gather 1 and compute 0 have no completion dependency
in either direction. The same is true for D2H 0 and compute 1. A window of
one orders both pairs. This checks eligibility for overlap. A CUDA trace
would be needed to measure physical copy, compute and communication overlap.

The [TP benchmark](runtime_profiling.md#optimizer-step-comparisons) measured
the slowest rank's completed training step on Apple M4 CPU, Gloo, PyTorch
2.5.1, FP32, two microbatches, device gradients and CPU master/state. The
32-matrix cases used 32×32 projections. Each of three rounds permuted the
order of the previous implementation, the updated scalar path, and a 16 MiB
matrix workspace. Each variant warmed up for four steps and measured eleven.
The rows below give pooled p50 / p95 in milliseconds.

| Workload | Before managed batching | Updated, 0 MiB | Updated, 16 MiB |
| --- | ---: | ---: | ---: |
| TP2×DP2, ZeRO shard owners, whole matrices assembled on their assigned hosts | 35.88 / 38.14 | 34.58 / 36.34 | 34.87 / 36.57 |
| TP2, complete heads local to each rank | 18.75 / 19.49 | 18.92 / 19.65 | 16.41 / 17.38 |

Local heads shortened the median step by 13.3% relative to zero workspace.
Across TP2×DP2, eight orthogonalizations per rank became one, with mixed
step-time results across rounds. The final change moved custom store
dispatch outside the group lock. An additional 11 steps per configuration
on that checkout gave 35.53 / 33.79 ms for assembled matrices and 19.05 /
16.45 ms for local heads (p50, off / on). Final losses and per-rank hashes
of weights, gradients and momentum matched across variants. The collective
order, logical task counts and required host slots matched at a fixed
transport target.

With matrix batching disabled, 18 whole 32×32768 projections supplied
72 MiB of FP32 gradients to two TP ranks. Four rounds alternated the 64
and 256 MiB transport targets, with two warmup and five timed steps each.
The larger target changed two microgroups into one, four all-to-all calls
per rank into two, and host slot reservations from 136 to 152 MiB per rank.
The p50 rose from 151.44 to 164.37 ms (+8.5%) and p95 went from 174.04 to
170.93 ms. All four round medians favored the smaller target. This CPU
comparison does not establish a latency benefit for a 256 MiB default on
NVIDIA GPUs.

Full unittest discovery on the final checkout ran 2,359 tests in 139.3
seconds, with 45 skips and zero failures. This includes the real Gloo
collective sequence, scalar and batched candidate rollback, and the
lock/candidate visibility of custom store callbacks.

## Training bucket default and Muon dispatch (2026-12-11)

With the 256 MiB gradient target, two 128 MiB FP32 gradients fill a bucket
exactly and the next parameter starts a new bucket. A ten-layer nanoGPT
with width 128, FP32 per-head Muon, a 16 MiB matrix workspace and two
microbatches ran two steps on Apple M4 CPU with both the old 4 MiB target
and the new default. The layout went from 22 to 21 buckets and the planned
host transfer slots from 80.14 to 107.33 MiB. Step losses and versions
matched. The maximum absolute difference across 212 final weight and
optimizer tensors was 1.20e-7 or less. Both stores retired their staging leases.

On PyTorch 2.5.1 CPU, four independent 8×16 matrices with five Muon
Newton–Schulz iterations produced 60 `aten::mm` calls on the individual
path. In one batch, the profiler observed two stacks (gradients and momenta)
and 15 `aten::bmm` calls. The existing four-head tensor input also used
15 batched products, with no cross-parameter stacking.

Full unittest discovery ran 2,355 tests in 140.9 seconds with 45 skips and
zero failures. Gloo exercised four-rank TP2×DP2 and TP2×HSDP head ownership
and the two-rank path that assembles a head split across TP shards.

## Ready optimizer tasks and same-device Muon batches (2026-12-11)

The [completed-step benchmark](runtime_profiling.md#optimizer-step-comparisons)
compared the original graph at `74d0360` with the merged-task graph introduced
in `2991b68` at two eager Muon workspace budgets, zero and 16 MiB. Runs used
Apple M4 CPU, CPython 3.11.10, PyTorch 2.5.1, one Torch thread and two
executor CPU workers. Each
round warmed up for four steps and measured 13 complete steps, including
backward, clipping, optimizer updates and weight publication. Six rounds
balanced the order of the three variants. All used FP32, resident weights,
device-gradient placement, CPU master and optimizer state, and two microbatches.

| Workload | Original step | Merged tasks, 0 MiB | Merged tasks, 16 MiB | Logical tasks before → after |
| --- | ---: | ---: | ---: | ---: |
| 64 independent 32×32 matrices, one per bucket (0.066M parameters) | 52.554 ms | 49.150 ms | 49.350 ms | 865 → 736 |
| Same matrices, four per bucket | 27.681 ms | 26.687 ms | 20.288 ms | 241 → 208 |
| Four-layer nanoGPT with width 128, sequence length 32, batch size 2 per microbatch (0.857M parameters) | 27.026 ms | 26.893 ms | 27.016 ms | 144 → 133 |

These values are medians of the six round medians. Merging tasks shortened
each matrix-bank step in all six paired rounds. For the four-matrix buckets,
enabling Muon batching shortened the step by a further 20.4–27.8% across the
six rounds. Single-matrix buckets had zero batched calls under both budgets.

On dense GPT, merging tasks reduced actual backend submissions from 139 to
128, with four of six rounds faster. Dispatch tracing confirmed that the
eight MLP matrices now used two orthogonalization calls, each covering four
matrices. The original per-head attention batches kept their geometry.
Adding matrix batching slowed four of six dense GPT rounds. The completed
step with both changes was within 0.01 ms of the original median, with no
consistent latency improvement on this model.

In separate deterministic two-step checks, both updated variants matched
`74d0360` byte for byte after each step for the loss, gradients, master and
published weights, backing and optimizer states (321 tensors per matrix-bank
case and 147 for dense GPT). Versions and drained readers also matched.
Deep-copying the registered algorithms preserved the same batch shapes.
Replacing a calculation on the instance or class, or replacing its Python
code in place, selected the ordinary calls with their original operands.

Four Gloo ranks checked that only the unique owners computed batched directions
and that loss, published weights, momentum and restored checkpoints matched the
per-matrix reference. Graph tests compare collective order and reader and slot
fences across ranks. Mixed-placement tests cover CPU gradients with a device
continuation, resident and streamed weights, split master/state placement and
a skipped update between two accepted steps. Injected allocation failures check
that candidate writes leave authoritative state intact and that an unconfirmed
device completion retains its leases. macOS CPU runs exercise the logical
transfer boundaries. NCCL, physical H2D overlap, GPU peak memory and NVIDIA
training-step latency remain unmeasured here.

Full unittest discovery ran 2,354 tests in 141.4 seconds, with 45 skips
and zero failures. The two-device CUDA isolation case was among the skips.

## Training recompute RNG and bound logical tasks (2026-12-11)

On Apple M4 CPU, adding a sampling `__call__` wrapper or replacing the code
of the existing `forward` function after preparing an RNG-free block used to
produce incorrect input and parameter gradients and advance the default
generator a second time. Both reproductions now match the mask from the
original forward and preserve the caller's RNG state across backward. Two
outstanding microbatches also matched when differentiated in reverse order.
Changing the implementation after a recorded forward was rejected before any
gradient reached the sink.

A graph with a communication task, its retirement join and a consumer now
reads a custom binding's `step_context` three times, up from two. A logical
join alone also raises the expected error for an invalid context. Standard
training bindings still elide the join submission. The 24-layer,
32-microbatch resident retain probe matched `54b5ce6` on every lane, with
3,738 logical tasks and 3,673 backend submissions. The two-step dense AdamW
state comparison matched the same baseline byte for byte.

Full unittest discovery on CPython 3.11.10 and PyTorch 2.5.1 ran 2,333
tests in 140 seconds with 44 skips and zero failures. Four-rank Gloo
training and checkpoint validation passed. The skipped cases require
unavailable hardware, optional backends or native compilation support.

## Checked warm decode admission and completion polling (2026-12-10)

On macOS ARM64, CPython 3.11.10 and PyTorch 2.5.1, two GPT adapters checked
the same unchanged meta-device model with hidden size 16, two heads and one
Torch CPU thread. The warm adapter used the local decode revision checks.
Seven rounds alternated the order of 100 checks per adapter. Median host
time per `adapter.check()` fell from 0.315 to 0.055 ms for 12 layers and
from 1.109 to 0.181 ms for 48 layers.

The host graph-admission comparison used two copied tensors, 488 borrowed
tensors and 96 resources. Real CPU tensors exercised the layout and storage
checks with the CUDA device requirement lifted. Median time per
`matches()` fell from 0.443 to 0.265 ms for separate allocations and from
0.486 to 0.266 ms for a shared arena, relative to `b9ae342`.

In 120 pairs of short CPU backend tasks, reducing the idle polling cap from
500 to 20 microseconds reduced the median time from task completion to
executor return from 445 to 35 microseconds. Median scheduler-thread CPU
time per call increased from 115 to 395 microseconds.

Full unittest discovery ran 2,327 tests in 138 seconds, with 44 skips and
zero failures. Coverage included same-size module replacements, same-address
tensor layout changes, a fault after KV writes and multi-rank Gloo inference.

The [decode latency benchmark](../examples/benchmarking/experiments/decode_graph.py)
reported `not_run` because this host has no NVIDIA GPU. End-to-end acceptance
requires completed decode latency and greedy inter-token latency on the
same NVIDIA workload as the baseline.

## Training guard and reader rollback (2026-12-10)

On Apple M4 CPU, the 24-layer, 32-microbatch identity-block probe produced
3,738 logical tasks and 3,673 backend submissions, matching `54b5ce6` on
each lane. In the two-step dense GPT check, loss and all 24 parameters'
gradients, master and published weights, and both AdamW moments matched the
parent after each step. All readers retired on both completed steps.

Two guard regressions cover a change to the existing module getter's code
and an unrelated registered child name with a custom hash. On the failure
path, injecting an exception into the first CPU forward after reader
acquisition left one reader outstanding at version zero. `ParameterStore.close()`
then rejected the undrained store.

Full unittest discovery ran 2,327 tests with 44 skips and zero failures,
including four-rank Gloo training. This host had no NVIDIA GPU.

## Training graph and adapter overhead (2026-12-10)

The measurements below compare `54b5ce6` with `e2b0704` on Apple M4 CPU.
Training has since restored the separate resident reader task and per-field
Python attribute lookup. Both checkouts used Python 3.11.10, PyTorch 2.5.1,
one Torch intra-op thread and two backend CPU workers. They ran the
[same training probe](../examples/benchmarking/experiments/python_overhead.py) with 24 layers,
hidden size 16, 32 microbatches, batch size 2, sequence length 8, trace off,
three warmups and 11 timed steps. Times are median drained step wall times.

| Workload | Logical tasks before → after | Before | After |
| --- | ---: | ---: | ---: |
| Resident retain, identity Transformer blocks | 3,738 → 2,906 | 326.70 ms | 244.59 ms |
| Resident retain, real dense GPT | 3,700 → 2,868 | 608.07 ms | 526.15 ms |
| Resident recompute, real dense GPT | 6,196 → 6,196 | 869.27 ms | 798.34 ms |
| Streamed retain, real dense GPT | 3,692 → 3,692 | 606.22 ms | 539.70 ms |
| Streamed recompute, real dense GPT | 7,848 → 7,848 | 1,014.97 ms | 918.04 ms |

The resident retain graph removed one reader submission for each embedding,
Transformer block and head invocation, 832 per step. Separate runs of the
identity-block workload measured 309.94 ms with only reader acquisition moved
into forward and 264.81 ms with only the adapter guard change. A separate
three-step worker diagnostic measured 47.0 µs of active CPU time per Transformer
contract check, down from 90.3 µs, with the same 1,536 worker checks per step.

A deterministic two-step run used a two-layer dense GPT, three microbatches
and resident AdamW. The loss and all 24 parameters' gradients, master weights,
published weights and both optimizer moments matched byte for byte after each
step, with no outstanding readers. This study measured training latency on CPU.
At `e2b0704`, the full suite ran 2,290 tests with 44 skips and zero failures.
It covered the original lease, custom output access order, failure cleanup,
communication boundaries and both metadata lookup paths.

## Training task overhead on Apple M4 CPU (2026-12-10)

The [identity-block probe](runtime_profiling.md#comparing-runs) used Python
3.11.10, PyTorch 2.5.1, one Torch intra-op thread and two backend CPU workers.
With 24 Transformer layers, hidden size 16, 32 microbatches and trace disabled,
the resident retain step at `54b5ce6` had 3,738 logical tasks and 3,673 backend submissions.
After three warmups, the median of 13 drained steps was 327.95 ms, or 87.73 µs
per logical task. The calling thread used 85.69 ms of CPU time per step.
A separate CPU run of the same bound graph retained its dependencies, lanes
and inlined value nodes and replaced the other actions with a constant return.
Its median was 75.30 ms per graph, or 20.14 µs per logical task. Worker
scheduling and completion polling contribute to both wall times.

## Compact serving outputs (2026-12-09)

The final CPU suite ran 2,278 tests in 130.373 seconds with 44 skips and zero
failures. Structure validation checked 502 Python files and 223 project modules.
All 202 local links in the changed guides and `git diff --check` passed.

Against the previous full-logits serving path at `5d691d2`, a CPU run of
12 requests produced the same 84 token IDs using identical weights, prompts
and seeds. Each batch combined greedy and stochastic requests with chunked
prefill, top-k and top-p. The [engine tests](../tests/test_inference_engine.py)
observe the actual host-copy shapes for skipped, greedy and stochastic rows.
The [pipeline tests](../tests/test_inference_pipeline.py) exercise two- and
three-rank Gloo, including mixed outputs and receive allocation failure before
the first send. The [TP tests](../tests/test_inference_tp.py) cover leader-only
output and collectively rejected row selections.

The [benchmark](../examples/benchmarking/experiments/decode_graph.py) reports full-logits
decode latency, greedy time to first token and intervals between published
tokens. On this Apple Silicon host it returned `not_run` because NVIDIA CUDA
was unavailable.

## Local dense GPT whole-model decode (2026-12-09)

The full CPU suite ran 2,270 tests in 130.639 seconds on macOS ARM64 with
PyTorch, including local Gloo tests. It completed with 44 skips and zero
failures. Static validation checked 501 Python files and 222 project modules
with zero errors. Changed documentation links and `git diff --check` passed.

The [engine tests](../tests/test_inference_flashinfer_graph.py) exercise a
two-layer GPT against a full-sequence reference. A native replay double verifies
one token-to-logits calculation per admitted decode, including tied weights, a
meta template, strided token slices, page growth, batch reordering and page reuse.
The tests also cover ordinary batch sizes, failed replay and storage retirement
following failed setup or close. [Cache tests](../tests/test_inference_cache.py)
cover preparation before forward and the lifetime of a reservation's views.

The [latency benchmark](../examples/benchmarking/experiments/decode_graph.py) reported
`not_run` on this Apple Silicon host. GPU numerical parity, native replay and
end-to-end decode latency remain unmeasured here. The
[performance acceptance procedure](native_graphs.md#decode-latency-acceptance)
compares completed eager and whole-model decode calls for identical token traces.

### Warm whole-model decode host overhead (2026-12-10)

The revised code ran 2,285 tests on macOS ARM64 with PyTorch 2.5.1 and local
Gloo, with 44 skips and zero failures. The [decode tests](../tests/test_inference_flashinfer_graph.py)
change a live model after preparation and retry on the same sequence. The
[graph tests](../tests/test_cuda_graph_calls.py) exercise same-address stride
changes, stream switches and release of borrowed tensor wrappers. The
[FlashInfer tests](../tests/test_inference_flashinfer.py) check page crossings
and the contents of the host staging buffers. The [latency benchmark](../examples/benchmarking/experiments/decode_graph.py)
reported `not_run` on this host because it requires an NVIDIA GPU.

The following measurements compare PR revision `abcafd2` with `54b5ce6` on
one NVIDIA H100 80GB HBM3 with PyTorch 2.14.0+cu130 and FlashInfer
0.7.6.post1. The measured revision deferred module checks, used a pointer-based
replay shortcut and shortened executor polling. Revision `ab1f11d`
restored admission and the default polling interval. Its end-to-end CUDA
decode latency still requires a new measurement.

For GPT-2 1.5B shapes at batch 1, a `54b5ce6` decode
step took 10.2 ms, but only 4.3 ms of that was the graph replay. The rest was
host work outside the graph:

- The per-call module guard walk took about 2.5 ms.
- Re-admitting all 490 graph operands, plus `record_stream`, took about 1.9 ms.
- FlashInfer host planning took 0.25 ms. At batch 64 the baseline spent about
  1 ms, mostly in per-row tensor writes. Revision `abcafd2` took 0.36 ms.
- Completion polling backed off to 0.5 ms intervals.

The reference `rms_norm` accounted for about 1.4 ms of 4.6 ms of eager decode
kernel time.

The CUDA suite for the original change ran 2,281 tests with 18 skips. One new engine test
initially decoded after changing the model, but the replay double runs the
Python calculation; that step was removed and the two changed test modules then
passed (30 tests). The remaining failures matched the baseline plus the
intermittent DP/TP serving routing test. The baseline `54b5ce6` ran 2,278 tests
with 3 failures and 18 skips on the same environment:
`test_block_compile_parallel` (a `torch.distributed.nn` all-reduce under
`torch.compile` in PyTorch 2.14), a four-rank optimizer sharding worker timeout,
and the three-stage pipeline serving concurrency test. That pipeline test and
the DP/TP serving routing test were intermittent on both trees in repeated
targeted runs. Static validation checked 502 Python files and 223 project
modules with zero errors. `git diff --check` passed.

- With default `rms_norm`, teacher-forced last-position logits for prefill plus
  32 decode steps were bitwise identical to `54b5ce6`. The models were GPT-2
  124M, 1.5B and 6.7B shapes with random bf16 weights, batch 4 and 512 prompt
  tokens. Greedy serving output (64 tokens, batches 1/5/64) was also
  token-identical.
- With `torch_rms_norm`, logits RMSE against an fp32 full-sequence reference
  was 0.0054/0.0128/0.0189. For `rms_norm` it was 0.0057/0.0131/0.0197.
- The [decode benchmark](../examples/benchmarking/experiments/decode_graph.py) defaults use 12
  layers and hidden size 768. Graph decode median latency fell from
  3.01/3.09/3.13/3.15 ms to 1.67/1.66/1.85/1.90 ms. The cases are batch 1 and 4,
  each with 128 and 512 prompt tokens. Graph serving inter-token medians fell
  from 2.85–3.36 ms to 1.78–1.96 ms. There were zero greedy mismatches and zero
  argmax differences. Eager latency was unchanged within 2.5%.

In-process greedy serving used 512 prompt and 256 output tokens with random
bf16 weights. Values are decode ms per token, the median of 3 runs on one node:

| Model shape | Batch | `54b5ce6` | `abcafd2` | `abcafd2` with `torch_rms_norm` |
| --- | --- | --- | --- | --- |
| 124M | 1 / 16 / 64 / 256 | 2.92 / 3.56 / 4.95 / 10.70 | 1.79 / 2.17 / 2.96 / 6.92 | 1.46 / 1.83 / 2.52 / 6.27 |
| 1.5B | 1 / 16 / 64 / 256 | 10.06 / 12.40 / 15.80 / 34.95 | 5.56 / 7.18 / 10.79 / 28.44 | 4.44 / 6.15 / 9.58 / 26.01 |
| 6.7B | 1 / 16 / 64 / 128 | 10.69 / 13.70 / 19.31 / 27.89 | 7.56 / 10.12 / 15.67 / 23.73 | 7.04 / 9.37 / 14.73 / 22.53 |

Whole-model replay counts confirmed graph use in every timed run. Prefill at
batch 16 and above is unchanged with `rms_norm`. Batch-1 prefill measured
4–12% slower in three same-node runs. An interleaved per-commit rerun placed it
within run-to-run variation: `54b5ce6` itself ranged from 24.9 to 33.5 ms for
1.5B. With `torch_rms_norm`, prefill is 11–23% faster at batch 16 and above.
Every timed run computed the vocabulary projection for all prompt positions.

## Automatic FlashInfer Attention and bounded decode graphs (2026-12-09)

The complete suite ran **2,264 tests with 44 skips and no failures** in
134.120 seconds using the existing macOS ARM64 CPU/PyTorch environment with
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Local OpenMP/Gloo IPC ran outside the
restricted sandbox; no dependencies were installed. Static validation checked
500 Python files and 221 project modules with zero errors. Changed Markdown
links and `git diff --check` passed.

- [Model tests](../tests/test_auto_attention.py) compare default `auto` with
  explicit SDPA: training outputs, dropout RNG progression and parameter
  gradients are bit-identical on this CPU run. Cached computation selects only
  the explicit state's prepared capability; native failure never retries.
- [Selection tests](../tests/test_inference_auto_attention.py) cover bounded
  automatic graph shapes, explicit overrides, environment-free memory previews,
  one-time resolution, compiled-state mutation, capacity invalidation and budget
  rejection before native allocation. A numerical backend double runs through
  actual engine prefill/decode transactions and matches the SDPA reference.
- [Backend admission tests](../tests/test_flashinfer_auto_admission.py) cover
  device/dtype/schema/geometry/API restrictions, absent optional libraries,
  native initialization errors and int32 capacity limits without allocations.
  Native limits do not constrain a declined auto path's ordinary Torch cache.
- The [CUDA tests](../tests/test_inference_flashinfer_graph_cuda.py) now also
  check that default auto selection prepares and actually replays decode graphs.
  They remain skipped here. No GPU numerical or latency result follows from CPU
  doubles; use the [end-to-end benchmark](../examples/benchmarking/experiments/decode_graph.py)
  on an NVIDIA GPU for performance acceptance.

Automatic selection covers local engines and independent DP replicas.
Model-parallel implementations retain explicit backend/graph configuration;
no collective capture, automatic precision conversion or whole-model graph was
added. The CUDA dependency inventory includes stable borrowed/mutable buffers,
preparation completion and failure quarantine.

## Decode metadata reuse, append capture and backend ownership (2026-12-09)

The complete suite ran **2,240 tests with 43 skips and no failures** in
129.009 seconds using the existing macOS ARM64 CPU/PyTorch environment and
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Local Gloo/OpenMP IPC ran outside the
restricted sandbox; no dependency was installed. Static validation checked
497 Python files and 221 project modules with zero errors. Changed Markdown
links and `git diff --check` passed.

- [FlashInfer backend tests](../tests/test_inference_flashinfer.py) cover bounded
  host/device metadata, no host-buffer refill before pending DMA completes,
  event-record failure retaining its exact stream, failed-completion quarantine,
  and complete plan signatures. Equal page counts with changed sequence lengths
  and equal lengths with reordered pages must replan. Repeated identical
  metadata may reuse the plan, including after a completed append rollback.
- [Engine graph tests](../tests/test_inference_flashinfer_graph.py) check that
  current K/V append and Attention occur inside the same replay, with no eager
  append on that path. Current Q/K/V, page-boundary growth, request reuse/reorder,
  shape misses, rollback and resource retirement remain covered. The
  [CUDA test](../tests/test_inference_flashinfer_graph_cuda.py) additionally
  asserts replay across prepared/unprepared batch transitions, but is skipped
  here without an NVIDIA GPU.
- [Resource tests](../tests/test_inference_resources.py) and
  [declaration tests](../tests/test_inference_memory_declarations.py) verify
  generic `host.` placement and separate host persistent storage. CUDA budgets
  exclude it, CPU budgets include it, and unknown host costs stay explicit.
- [Admission tests](../tests/test_inference_graph_admission.py) cover local DP
  replicas, native EP plus local FlashInfer Attention, basic PP stage-local
  Attention, standard TP rejection of an unselected FlashInfer backend, and
  continued distributed rejection for head/compute graph options. These are
  declaration tests with group discovery replaced; they do not run collectives
  or establish multi-GPU graph correctness.
- The existing prepared computation implementation moved from the GPT adapter
  into [the inference backend](../tierweave/inference/backends/computation.py),
  with no old alias or forwarding wrapper. Structure checks permit native
  modeling backends and their existing binder there, while keeping model
  discovery in adapters. Existing head/Linear/MoE regressions remain passing.

Ordinary growing decode lengths still require native planning: this change does
not assume that identical page counts imply an identical scheduling plan.
Graph mode supplies host planning metadata to fixed native device buffers;
ordinary wrappers retain their existing device inputs. Capturing append adds
bounded K/V input copies, so fewer Python dispatches do not establish a net
speedup. Use the [same end-to-end benchmark](../examples/benchmarking/experiments/decode_graph.py)
for NVIDIA GPU acceptance. Its replay probe still expects one Attention region
per layer; preparation and probes remain outside timing. No GPU numerical or
performance result is claimed from this validation.

## FlashInfer decode and prepared computation graphs (2026-12-09)

The complete suite ran **2,226 tests with 43 skips and no failures** in
129.545 seconds in the existing macOS ARM64 CPU/PyTorch environment, with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Local Gloo/OpenMP IPC required
execution outside the restricted sandbox; no dependencies were installed.
After the final constructor-failure cleanup adjustment, the affected suites ran
**33 tests with 1 CUDA skip and no failures**. This also covers a native wrapper
constructor that fails after submitting work, followed by a failed stream drain:
the backend and workspace remain quarantined without device-wide synchronization.
Static validation checked 495 Python files and 220 project modules with zero
errors. Changed Markdown links and `git diff --check` passed.

- [Runtime graph tests](../tests/test_cuda_graph_calls.py) cover stable borrowed
  operands, read-only aliases and disjoint arena views, mutable resource
  bindings, changed storage, current values, independent outputs and ordering
  external writes across streams. Preparation/replay failures retain allocations
  until actual completion; failed private-stream cleanup is propagated so the
  inference engine also retains the logical weight reader.
- [Device-operation tests](../tests/test_device_operations.py) cover explicit
  setup completion, failed-drain quarantine and retry of the same native target.
  [Compilation tests](../tests/test_compile_artifacts.py) cover propagation of
  unconfirmed setup completion without hiding the original error chain.
- [FlashInfer integration tests](../tests/test_inference_flashinfer_graph.py)
  run the actual inference engine with numerical CPU native doubles. They cover
  chunked prefill, decode, page growth, request reorder/reuse, current metadata,
  planning reuse across layers, graph/ordinary transitions, changed batch sizes,
  replay failure rollback, shutdown ordering and memory declarations.
- [Computation graph tests](../tests/test_inference_compute_graphs.py) use actual
  loaded weights rather than model templates, including tied reuse and current
  routing, bias and scales. They cover version guards, missing shapes without
  online capture, setup failure and retention of a weight lease after an
  unconfirmed drain. Existing default low-precision paths remain covered.
- The [benchmark tests](../tests/test_decode_graph_benchmark.py) check full-call
  timing and its untimed actual-replay probe; silent fallback fails the probe.
  A local smoke run of [the script](../examples/benchmarking/experiments/decode_graph.py) returned
  `not_run: Requires an NVIDIA GPU` with exit code 2, as intended.

[Real CUDA decode tests](../tests/test_inference_flashinfer_graph_cuda.py) and
the Linear/MoE CUDA tests are present but skipped here. They assert actual replay
and numerical results, including changed routing and KV histories. **Native
capture compatibility, GPU numerical behavior and end-to-end speedup are not
established by the CPU run.** The user will run the same-weight eager/graph
benchmark on an NVIDIA GPU; its median/p95 complete-decode latency and tokens/s
are the performance evidence. Setup/capture and the replay probe are outside
timing. Known graph payloads and unknown native pool/workspace costs are reported
separately; outputs still use independent copies. See
[native graph scope and commands](native_graphs.md).

## Native graph review fixes (2026-12-09)

The complete suite ran **2,186 tests with 41 skips and no failures** in
129.514 seconds in the existing macOS ARM64 CPU/PyTorch environment, with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Local Gloo/OpenMP IPC required
execution outside the restricted sandbox; no dependencies were installed.
Static validation checked 490 Python files and 220 project modules with zero
errors. Changed Markdown links and `git diff --check` passed.

- [Training graph tests](../tests/test_training_cuda_graph.py) check that
  `compile_options`, compiled module wrappers, in-place compilation and compiled
  forwards on root/child modules reject before native allocation. Compilation
  after preparation invalidates existing guards. Numerical CPU replay doubles
  verify that a nonleaf upstream gradient with `requires_grad=True` still hits
  backward replay, matches eager gradients and preserves the caller's tensor
  and autograd history.
- [Inference graph tests](../tests/test_inference_head_graph.py) use the same
  setup-only native compilation inspection. The CUDA integration test now
  supplies CPU int64 tokens to the engine and device tokens to its direct model
  reference. Training and inference CUDA tests assert actual replay calls, so
  silent eager fallback cannot make the numerical comparisons pass.

The CUDA tests remain skipped without an NVIDIA GPU. Native capture/backward
compatibility and performance are not established by this run. Input/weight
copies, detached output copies and separate training graph buffers are unchanged;
their ownership and costs remain explicit in [native graphs](native_graphs.md).

## Explicit native graph preparation (2026-12-09)

The complete suite ran **2,181 tests with 41 skips and no failures** in
129.096 seconds in the existing macOS ARM64 CPU/PyTorch environment, with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Local Gloo/OpenMP IPC required
execution outside the restricted sandbox; no dependencies were installed.
After the final inference-mode binding guard, detached static-output and
incomplete-preparation admission changes, the affected suites ran **45 tests
with 5 skips and no failures** in 2.606 seconds.
Static validation checked 490 Python files and 220 project modules with zero
errors. Changed Markdown links and `git diff --check` passed.

The subsequent capability-name cleanup uses `native_graph_backends` for fields
and serialized keys, and `native_graph_backend` for query filters. Its targeted
component/communication/native-graph/training/inference regression ran **66 tests
with 4 CUDA skips and no failures** in 1.657 seconds. Static and whitespace checks
passed; no deprecated-name aliases or compatibility paths were introduced.

- [Native graph calls](../tests/test_cuda_graph_calls.py): CPU doubles cover
  private operands, current input values, output ownership, shape/context misses,
  cross-stream dependencies, failed replay, failed-drain quarantine and successful
  retirement. Weak references check that preparation does not retain caller
  inputs or Python autograd contexts. These doubles do not execute CUDA capture.
- [Training integration](../tests/test_training_cuda_graph.py): numerical CPU
  replay doubles cover changed weights, multiple forwards before backward,
  gradient accumulation, shape fallback, configuration/hook invalidation,
  StepContext ownership, input/version/lease checks and partial-preparation
  cleanup. Eval-mode training cannot consume an inference kernel binding.
- [Inference head integration](../tests/test_inference_head_graph.py): the actual
  inference engine runs chunked prefill and decode with CPU replay doubles;
  tests cover matching/missing shapes, tied/current weights, output lifetimes,
  setup failure, cache rollback on replay failure, resource reporting and
  compilation guards. Existing block-compilation tests remain passing.
- Component and communication catalogue tests cover correlated graph capability
  filters, conservative defaults, serialization/signatures and explicit math
  configuration guards.

Four added real-CUDA tests are present but skipped because this environment has
no NVIDIA GPU. Native capture/backward compatibility, numerical behavior on GPU
and performance are therefore **not established by this run**. This first path
copies current operands into private graph buffers and clones outputs; it has
extra persistent storage and transfer costs. It enables neither distributed
capture nor cross-task admission reduction. See the
[implemented scope and ownership](native_graphs.md).

## Empty TaskValue candidate execution (2026-12-08)

The complete suite ran **2,148 tests with 37 skips and no failures** in
127.835 seconds in the existing macOS ARM64 CPU/PyTorch environment, with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Local Gloo/OpenMP IPC required
execution outside the restricted sandbox; no dependencies were installed.
Static validation checked 486 Python files and 219 project modules with zero
errors; `git diff --check` passed.

[`test_executor_task_values_empty.py`](../tests/test_executor_task_values_empty.py)
checks that empty candidate graphs skip capability queries and logical-state
construction, and that backend-rejected candidates retain native submission
without logical-state construction. Warm executions cover current bindings,
empty/eligible/empty transitions on one executor and changed device eligibility.
Communication order, actual completion before resource reuse, output retirement
and processing earlier completions before a later polling error remain covered.

The same executor loop handles all graphs. Empty paths omit logical-state
allocation, candidate lookup and polling filters; a few boolean branches remain.
Existing logical-value tests and the full suite cover the eligible path,
training and inference. These results do not measure inference latency or
NVIDIA GPU throughput.

## Declared logical task values (2026-12-08)

The complete suite ran **2,142 tests with 37 skips and no failures** in
129.689 seconds in the existing macOS ARM64 CPU/PyTorch environment. Local
Gloo/OpenMP IPC required execution outside the restricted sandbox; no
dependencies were installed. Static validation checked 485 Python files and
219 project modules with zero errors; `git diff --check` passed.

[`test_task_values.py`](../tests/test_task_values.py) checks reference capture
before source cleanup, public outputs and multiple consumers, current bindings
on cached plans, selector invalidation, completion/error propagation, and
resource/communication/custom-backend fallback. It also checks that core and
standard-library runtime execution do not import Torch. Projection rejection
cannot call mapping-key equality, metaclass methods, a forged `__class__` or
custom indexing/index conversion. Field and mapping callbacks retain ordinary
worker execution; supported projections use only exact tuple/list values and
exact integer indices.
[`test_task_value_backend_contract.py`](../tests/test_task_value_backend_contract.py)
checks unknown backend subclasses retain native submission, extra finalizers
and their tracked Work. Explicit opt-in preserves device eligibility, rejects
unknown descendants and is read only once per graph execution.
[`test_task_value_plans.py`](../tests/test_task_value_plans.py) covers graph
snapshots, bound action replacement, coalesced producers and preview identity.

[`test_training_task_values.py`](../tests/test_training_task_values.py) covers
resident/streamed placement, retain/recompute, CPU/device gradients, PP/VPP,
and numerical apply/no-update/apply with fresh inputs and loss scales. Reader,
DMA, publication and retirement dependencies remain intact. Custom forward
records with output properties continue through their ordinary callback.

[`test_cuda_task_values.py`](../tests/test_cuda_task_values.py) uses controlled
native-event substitutes to verify that a 32-node alias chain adds no native
events or recursive queries, retains cross-stream/FIFO dependencies, waits for
actual completion before CPU consumers, and preserves storage after failure
until drain. Its actual NVIDIA GPU numerical test is skipped on this host.
Logical ready/admission nodes and capacity accounting remain; this change
omits eligible native submissions, Futures and events, not all scheduler work.
These tests do not establish NVIDIA GPU throughput or reproduce the reported
training trace. The full suite also covers existing inference and distributed
training behavior.

## Ready replicated-gradient communication (2026-12-08)

The complete suite ran **2,103 tests with 36 skips and no failures** in
118.823 seconds on the existing Python 3.11.10/PyTorch 2.5.1 macOS ARM64 CPU
environment, with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Local distributed
IPC required execution outside the restricted sandbox; no dependencies were
installed. Static validation checked 478 Python files and 217 project modules
with zero errors; `git diff --check` passed.

[`test_gradient_communication_order.py`](../tests/test_gradient_communication_order.py)
checks four-rank DDP/HSDP bucket ordering in serial and concurrent modes,
CPU/device/mixed gradient layouts, shared-parameter final contributions and
statistics/acceptance/publication fences. Its 24-block, two-microbatch compiled
graph verifies that the default 64-task admission waves do not make the first
owner synchronization wait for later backward producers. Multi-bucket PP graphs
retain joint certification and optimizer/prefetch windows of one and two.

[`test_fused_graph.py`](../tests/test_fused_graph.py) checks priority-aware
capacity admission without bypassing resource limits, producer completion or
collective launch order. The VPP clipping regression checks the actual CPU
gradient accumulation producer, separately retaining the public input-gradient
projection in the final completion dependencies. Existing four-rank Gloo
training tests cover DDP/HSDP numerical updates, shared CPU gradients, mixed
placements, checkpoint restore and released leases. The full suite also covers
inference, coalescing, PP/VPP and compiled optimizer paths.

These results establish dependency and CPU numerical behavior, not physical
NCCL overlap or NVIDIA GPU throughput. No block merging or new communication
stream/lifetime mechanism was introduced.

## Replicated optimizer choices and checkpoint audits (2026-12-08)

The complete suite ran **2,077 tests with 33 skips and no failures** in
125.382 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Final compiler
environment and managed-task refinements were followed by 32 targeted tests
with one GPU skip and no failures. Tests used the existing environment with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`; local Gloo IPC required execution
outside the restricted sandbox. No dependencies were installed.

[`test_compile_choices.py`](../tests/test_compile_choices.py) checks local
fixed compiler choices, rejection of conflicting or unsupported settings,
effective native configuration, ambient option types and unchanged global
settings. [`test_optimizer_replica_distributed.py`](../tests/test_optimizer_replica_distributed.py)
runs four Gloo ranks through DDP and HSDP: corresponding owners reject different
compilation choices or compute environments during setup, while different HSDP
shards may use different implementations. Three compiled updates pass explicit
replica checks; a deliberate one-ULP moment change is detected without modifying
the numerical state. This injected divergence tests validation, not a claim that
native compiled updates naturally diverged.

[`test_headwise_optimizer_training.py`](../tests/test_headwise_optimizer_training.py)
also covers compiled managed Muon tasks with TP2 and DP2/HSDP, checking task
`replica_key` admission, three updates against an independent reference, cache
reuse and detection of a one-ULP task-state change. Checkpoint tests cover exact
and disabled value audits, preservation of per-rank values across same-layout
save/restore, mandatory schema/version/step checks, coordinated capture failure
and strict source-replica validation during resharded restore.

Separate temporary four-rank probes executed actual CPU Inductor AdamW and
managed Muon kernels for three steps. Because this environment lacks `Python.h`,
the probes used a temporary ctypes host binding for the generated C++ kernels;
the calculation, compiler options and repository dependencies were unchanged.
These probes supplement the committed `aot_eager` tests; they do not establish
NVIDIA GPU determinism or reproduce the reported GPU failure. Fixed optimizer
choices do not certify arbitrary external kernels, and checkpoint validation
does not reconcile state. No periodic synchronization or default step audit was
introduced. See [optimizer calculations](optimizers.md#replicated-optimizer-calculations)
and [checkpoint policy](checkpointing.md#replica-value-validation).

Static validation checked 473 Python files and 215 project modules with zero
errors. `git diff --check` passed.

## Optional grouped optimizer compilation (2026-12-07)

The complete suite ran **2,066 tests with 33 skips and no failures** in
111.853 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Tests used the
existing environment with `OMP_NUM_THREADS=1`; local Gloo/OpenMP IPC required
execution outside the restricted sandbox. The final removal of unnecessary
non-scalar AdamW views was followed by 44 optimizer math/state/example/protocol
tests in 4.718 seconds, with one GPU skip and no failures. No dependencies were
installed. Existing training, inference, checkpoint and distributed regressions
passed.

[`test_optimizer_compiled_math.py`](../tests/test_optimizer_compiled_math.py)
uses real `aot_eager` and counting compiler callbacks. It verifies grouped
AdamW/Muon results, FP32/BF16 independent Muon matrices, scalar AdamW parameters,
CPU prepare/device continuation math without double clipping, and changing
floating controls/update counts on one captured graph. Structural settings
invalidate the calculation; custom algorithms explicitly opt in and cannot
bypass lifecycle wrappers. Candidate writes reject overlapping inputs, outputs
and tensor clipping coefficients. Weak references verify that prepared calls
do not retain invocation tensors. Host controls remain on CPU even under a
different default tensor device.

[`test_optimizer_compile_state.py`](../tests/test_optimizer_compile_state.py)
checks current reader/version guards, candidate purity, apply/skip/apply,
resident/streamed and mixed component placement, single/bucket updates, managed
Muon tasks and checkpoint equality with eager. A 257-bucket test proves that
all declared boundaries keep their prepared entries on the next sweep, while
changed structure and store close release old entries.
[`test_nanogpt_optimizer_compile.py`](../tests/test_nanogpt_optimizer_compile.py)
checks independent CLI flags and two complete AdamW/Muon training updates,
including changed LR, dropout, tied weights, state snapshots and drained leases.

The NVIDIA GPU Inductor test is present but skipped on this machine. The native
CPU Inductor test from block compilation also remains skipped because this
environment lacks `Python.h`. AOT capture does not establish native kernel
fusion, GPU speedup or peak memory. Scalar preparation and local metadata guards
still have host cost; measure warmed end-to-end steps on the target backend.
Master application, publication and communication remain outside the compiled
candidate math. See the [optimizer contract](optimizers.md#optional-optimizer-computation-compilation).

Static validation checked 471 Python files and 215 project modules with zero
errors. Changed documentation links and `git diff --check` passed.

## Optional training block compilation (2026-12-07)

The complete suite ran **2,047 tests with 32 skips and no failures** in
118.341 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, inference, checkpoint and distributed regressions passed. Tests used
the existing environment with `OMP_NUM_THREADS=1`; Gloo/OpenMP IPC required
execution outside the restricted sandbox. No dependencies were installed.

[`test_block_compile.py`](../tests/test_block_compile.py) exercises real
`aot_eager` capture/autograd for retain/recompute, successive fresh weight
versions, poisoned retired storage, meta placeholders, tied aliases, hooks,
packed gradient ownership and dropout RNG replay. Counting compiler callbacks
verify warm reuse and shape specialization without retaining example tensors.
Tests also check failure restoration, saved/current step controls, retired
invocation weak references, forward/call and hook invalidation, unchanged eager
defaults and rejection of unsafe compiler options.

[`test_block_compile_parallel.py`](../tests/test_block_compile_parallel.py)
runs two real Gloo ranks. A differentiable all-reduce inside a full-graph
compiled block matches analytic output/input/weight gradients across both
activation policies and successive versions. The existing prepared native TP
Attention passes explicit partial-compilation comparisons against eager with
the same leases, parameters and protocol contracts. Tests observe actual
`CompiledFunctionBackward` execution instead of treating an enabled flag as
evidence of compilation. Native TP full-graph capture on this Torch version
still rejects its inference-mode check; no component guard was removed.

[`test_nanogpt_compile.py`](../tests/test_nanogpt_compile.py) checks the opt-in
CLI/configuration and two AdamW updates against a complete eager model, including
dropout, shared embedding/head weights, retained/resident and recomputed/streamed
execution, snapshot optimizer state and drained resources. A 12-layer model
performs two updates without exhausting a shared forward-code specialization
limit. Per-region code identity fixes that case without raising global cache
limits or modifying module forwards.

The native CPU Inductor numerical test is skipped because the existing Python
environment lacks `Python.h`; a separate probe failed at native C++ compilation
before numerical execution. Safe Inductor option preparation is checked, but
`aot_eager` results do not establish Inductor fusion, NVIDIA GPU correctness,
throughput or memory usage. External TE/DeepEP/DeepGEMM/SonicMoE/FlashComm compile
support is not newly certified. Existing explicit rejection guards remain.
See the [compilation contract](gpt.md#optional-block-computation-compilation)
for ownership, supported options and full/partial-graph boundaries.

Static validation checked 467 Python files and 214 project modules with zero
errors. Changed documentation links and `git diff --check` passed. No inference
compilation, task/block merging, global compiler-cache override or compatibility
path was added.

## Resident weight publication without per-step host mirrors (2026-12-07)

The final complete suite ran **2,026 tests with 31 skips and no failures** in
103.811 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, checkpoint/resharding, inference and distributed serving regressions
passed. Local Gloo/OpenMP tests required execution outside the restricted IPC
sandbox; no dependencies were installed.

Publication now follows each bucket's resolved block placement. Resident
device-master/device-gradient buckets update their fixed compute-weight storage
on device and use their existing replica broadcast when required. Local/DDP
publication skips that broadcast. Ordinary component updates and managed
optimizer task shards both avoid weight D2H mirrors, host publication staging
and publication H2D on this route. CPU optimizer-state transfers remain separate;
CPU-master, streamed-weight and shared CPU-gradient publication paths retain
their required host operations. Slot planning excludes the removed transfers
while retaining the persistent CPU backing allocation.

[Runtime tests](../tests/test_weight_publication.py) cover repeated publication,
owner/replica targets, fixed storage, FP8 raw-byte fidelity, valid stale CPU
mirrors, reader/pending guards, invalid physical targets and invalid mirror
versions. Copy failures keep versions uncommitted and sources retained. Explicit
drained materialization refreshes only stale requested mirrors and does not
advance their version on failure. Compute-weight acquisition never performs a
host refresh.

[Mixed-placement tests](../tests/test_device_publication.py) compare two AdamW
steps across retain/recompute, shared parameter uses and four component
placements, then exercise a no-update epoch, checkpoint materialization and
exact next-step resume. Component state tests cover FP16/BF16 conversion and
whole-bucket validation before mutation. Real four-rank Gloo tests cover
device-resident sharded Muon and DDP AdamW along with existing mixed placements;
all replicas save consistent CPU snapshots. DDP/ZeRO graph previews retain
communication certification, completion fences and placement-specific capacity
accounting. Existing checkpoint fixture epochs now initialize resident versions
consistently, and manual update tests select the matching publication route.

Static validation checked 464 Python files and 214 project modules with zero
errors; 157 local links in the changed documentation and `git diff --check`
passed.

No block merging, checkpoint-format change or compatibility publication path
was added. A native mixed-placement NVIDIA GPU test is included but skipped on
this host. CPU/Gloo correctness and removed graph transfers do not establish
NVIDIA GPU latency, throughput or communication overlap; those remain to be
measured on the deployment configuration.

## Backward task granularity (2026-12-07)

The final complete suite ran **2,013 tests with 30 skips and no failures** in
109.184 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Training,
checkpoint, cached inference and distributed serving regressions passed.
Local Gloo/OpenMP tests required execution outside the restricted IPC sandbox;
no dependencies were installed.

The backward boundary now uses the final input-gradient producer directly,
removing one identity COMPUTE task per microbatch/chunk for both recompute and
retain. With CPU gradients, the public projection remains separate from the
backward packet and its D2H/accumulation lifetime. Fused communication contracts,
resources and cost metadata still bind to actual computation. PP/VPP keep their
public Tensor boundaries and separate CPU retirement fences.

Retain also combines record cleanup and reader release into one CPU task after
actual backward completion, removing one CPU task per retained invocation per
microbatch. Record cleanup still precedes reader release, and failures prevent
dependent publication. Recompute's independent cleanups remain separate. No
block computation was merged and no compatibility task aliases were retained.

[Cleanup tests](../tests/test_training_cleanup.py) cover task counts, public
output identity, simulated CUDA completion gating, release order and errors,
and independent CPU-gradient packet lifetimes. Existing numerical tests compare
two AdamW steps across retain/recompute and resident/streamed/mixed storage;
graph checks cover fused contracts, publication, PP and VPP. The two targeted
runs passed 44 and 63 tests respectively.

Static validation checked 462 Python files and 214 project modules with zero
errors; 70 local links in the changed documentation and `git diff --check`
passed. The implementation changes are confined to training compilation;
shared runtime and inference implementation are unchanged.

Task-count checks establish less scheduling work, not a measured latency gain.
The default activation policy remains recompute: it benefits from boundary-task
removal, not the retain-only cleanup merge. NVIDIA GPU performance and the
remaining end-to-end scheduling overhead require deployment measurements.

## Native stream waits and completion polling (2026-12-07)

The complete suite ran **2,008 tests with 30 skips and no failures** in
101.563 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, checkpoint, cached inference and distributed serving regressions
passed. Local Gloo/OpenMP tests required execution outside the restricted IPC
sandbox; no dependencies were installed.

[Stream tests](../tests/test_cuda_stream_waits.py) verify that known completions
on the same native stream omit redundant waits, including distinct wrappers
and lane aliases. Different communication queues and identical handles on
different devices retain waits. Unknown stream identity and custom completions
keep the conservative path. CPU consumers still wait for actual completion,
retained storage survives pending events, and fused action/finalizer failures
still join tracked work before recording the event and draining on close.

[Polling tests](../tests/test_cuda_completion_polling.py) verify per-sweep
submission-order polling: 32 pending events on one simulated stream produce one
native query per sweep, while other streams and CPU futures continue. A newly
completed prefix releases CPU consumers and resource slots before a pending
tail. Queries retry next sweep; stored errors are not hidden behind a blocked
stream. Custom submission methods and completion types preserve individual
checks. Query/drain failures retain unconfirmed storage, timing records once,
and stream references remain alive through consumer lifetimes.

Existing queue and fused tests changed only their redundant same-stream wait
expectations; explicit cross-stream waits, ordering and lifetime assertions
remain. The task graph, per-task completion events, training/inference policy
and public APIs are unchanged. No event pooling or block merging was added.

Static validation checked 461 Python files and 214 project modules with zero
errors; changed documentation links and `git diff --check` passed. The added
native CUDA correctness test is present but skipped on this host. Simulated
query/wait counts establish the control-path reduction, not native timing,
NVIDIA GPU speedups or CUDA/NCCL overlap. Those require deployment measurements.

## Inference resource preparation and capacity admission (2026-12-06)

The complete suite ran **1,989 tests with 29 skips and no failures** in
104.368 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, checkpoint, cached inference and distributed serving regressions
passed. Local Gloo/OpenMP tests required execution outside the restricted IPC
sandbox; no dependencies were installed.

[Resource tests](../tests/test_inference_resources.py) verify meta-model previews
without tensor allocation, transfers, CUDA queries or native group binding;
unique target-weight/buffer accounting; snapshots that retain no model or
adapter; and budget/schema rejection before backend, weight or KV allocation.
Actual local persistent payloads match their declarations. Oversized calls
reject before staging/reservation and remain retryable; serving batches respect
the prepared token capacity. Warm calls reject any attempt to rebuild a plan,
walk model structure or aggregate resource reports. Real two-rank Gloo tests
cover collective rejection of a local budget failure or mismatched token limits,
and successful setup with unequal sufficient local budgets.

[Graph tests](../tests/test_inference_plan_graph.py) compare preview and execution
topology, including PP task order and communication certificates.
[Memory declaration tests](../tests/test_inference_memory_declarations.py) cover
buffer target dtypes/aliases, deduplicated cache and compute instances, lazy
imports, borrowed prequantized FP8 payloads and explicit unknown native costs.
Training and shared runtime/compiler implementation are unchanged. Resource
preparation adds a setup agreement, not a per-call collective or task split.

A temporary warmed CPU probe compared HEAD `89a887b` with this working change
in baseline/current/current/baseline order: **0.676M** FP32 parameters, batch one,
one thread, 64-token prefill followed by 64 token decodes, with 192 measured
decode calls per process after warmup. Setup and prefill were excluded. Pooled
p50 was 1.062 ms before and 1.056 ms after; pooled p95 was 1.207 ms before and
1.857 ms after, with substantial jitter in the first current run. Final logits
checksums matched. This short probe found no obvious median regression but
cannot establish unchanged tail latency. Benchmark scripts/results were kept
outside the repository.

Static validation checked 459 Python files and 214 project modules with zero
errors; changed documentation links and `git diff --check` passed. CUDA/NCCL,
native FlashInfer allocation and NVIDIA GPU performance remain unmeasured. The plan
accounts declared payload capacities plus a caller reserve, not total allocator
usage or a proven peak. Unknown activations, native workspace and padding, and
explicitly excluded caller/source storage and serving transport still need
separate allowance or measurement. Budget admission is not an OOM guarantee.

## Native EP and basic PP cached inference (2026-12-06)

The final complete suite ran **1,966 tests with 29 skips and no failures** in
102.787 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, distributed gradients, optimizer, checkpoint and cached-inference
regressions passed. Local Gloo/OpenMP tests required execution outside the
restricted IPC sandbox; no dependencies were installed.

[EP tests](../tests/test_inference_ep.py) compare independent EP and same-group
TP+EP against complete reference models across chunked prefill, token decode,
mixed history lengths and tool-result continuation. Single-token decode covers
an empty token owner that still participates in expert execution. Serving tests
cover multiple requests, sessions and cancellation. Adapter admission rejects
independent-token EP, changed expert ownership and parallel modules without
registered native communication contracts for both cached phases. Registered
extensions and unregistered local computation remain supported.

[PP integration tests](../tests/test_inference_pipeline.py) run two and three
Gloo ranks, including unequal local weight/cache schemas. They compare complete
reference logits for chunked prefill and decode, verify local checkpoint names,
exercise concurrent serving and retained sessions, and check collective
reservation rejection and rollback after a stage fails following its KV append.
[Model tests](../tests/test_pipeline_gpt.py) cover stage-local construction,
manual stage-chain output/gradient equivalence, explicit layout guards, output
boundaries, meta weight injection and cache backend selection.
[Transport tests](../tests/test_inference_pipeline_transport.py) check global
peer mapping, payload validation before posting, runtime Work retention,
group lifetime and actual P2P/logit broadcast.

The shared runtime, communication and training schedules are reused unchanged.
The old TP-only execution descriptor has no compatibility alias. Static
validation checked 455 Python files and 213 project modules with zero errors;
319 links in the changed feature/source-map Markdown files, including 52 heading
anchors, and `git diff --check` passed.

These results establish CPU/Gloo correctness only. CUDA/NCCL execution and GPU
performance remain unmeasured. EP uses the native path, with one common group
for optional TP+EP; external DeepEP completion and orthogonal groups are not
implemented. PP has one path and one nonempty chunk per rank, no overlapping
microbatches or stage-local TP/EP. CP/SP cached history and online train/inference
coordination remain outside this change. Native communication failure remains
fail-stop; confirmed local rollback does not imply communicator recovery.

## TE and DeepGEMM computation backends (2026-12-06)

The complete suite ran **1,948 tests with 29 skips and no failures** in
94.153 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, checkpoint, cached inference and distributed serving regressions passed.
Local Gloo/OpenMP tests required execution outside the restricted IPC sandbox;
no dependencies were installed.

Native TE preparation, precision/device checks, core construction and complete
CP calls now live in `modeling/backends/transformer_engine.py`. Tests preserve
projection initialization/RNG, the `core_attention` child and its extra state,
hooks, exception stream joins, two-rank DualChunkSwap output/gradient math,
meta parameter rebinding and both retain/recompute policies.

`modeling/backends/deep_gemm.py` owns native loading, CUDA/alignment guards and
grouped linear autograd. Existing tests cover padding, unused experts, empty
tokens, an empty origin in two-rank backward, fresh parameter injection,
retain/recompute and collective input rejection before dispatch. Added checks
cover unsupported device/alignment preparation and cold-import independence.
TE's cold-import test also rejects training, inference and runtime dependencies.

Source comparison confirmed unchanged component registration declarations and
DeepGEMM forward/backward formulas, apart from deriving the expert count from
the explicit weight tensor instead of the component closure. Native setup now
checks DeepGEMM alignment before EP buffer capacity; when both are invalid,
the reported validation error can differ. Successful computation and warm-call
collective admission order are unchanged. Shared communication and training
completion implementations were not modified; removed private helpers have
no compatibility aliases.

Static validation checked 448 Python files and 210 project modules; 954 relative
Markdown file links, 110 anchors and `git diff --check` passed. Native TE,
DeepEP/DeepGEMM CUDA/NCCL execution and performance remain unmeasured on this
CPU-only host. This extraction adds no new precision, inference-cache or
parallel capability.

## Modeling-owned prepared computation backends (2026-12-06)

The complete suite ran **1,946 tests with 29 skips and no failures** in
93.633 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. A targeted
run covered 138 tests with five skips, including FP8 numerical substitutes,
NVFP4 operand/scale layouts, prequantized projections and MoE, component
selection, adapter binding, weak source references and resource retirement.
Training, checkpoint and actual Gloo distributed inference regressions passed.

The prepared Linear and MoE implementations now live in
`modeling/backends/flashinfer_linear.py` and `flashinfer_moe.py`. Constructors
consume an explicit device instead of a runtime device-operations object.
Inference adapters still own instances, weight-version binding, byte accounting
and completion-safe release. Paged Attention retains its inference-specific
page/length planning and workspace adaptation. Component precision and mode
declarations, quantization mathematics and kernel arguments are unchanged.

Two existing cold-import subprocess tests now reject any inference, training
or runtime import from these modeling backends, as well as eager Torch,
FlashInfer or Triton loading. Old inference kernel paths have no compatibility
aliases. Existing tests and mocks use the new leaf modules and explicit-device
interface; the standalone MoE kernel tests are in `test_flashinfer_moe_backend.py`.

Static validation checked 446 Python files and 208 project modules; 930 relative
Markdown file links, 110 anchors and `git diff --check` passed. Native GPU
kernels, CUDA/NCCL execution and NVIDIA GPU performance remain unmeasured in this
environment. This ownership change adds no training backward or parallel mode.

## Inference feature packages (2026-12-06)

The complete suite ran **1,946 tests with 29 skips and no failures** in
97.616 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. A preceding
targeted run covered 177 tests with one skip, including inference adapters,
warm guards, cache transactions, weight loading, sessions and actual two/four
process TP/DP serving. Existing training, optimizer and checkpoint regressions
passed; training, modeling and shared runtime source files were unchanged.

Execution and graph preparation now live in `inference/engine`; logical cache
state lives in `inference/state`; generation handles, scheduling, TP followers
and DP routing live in `inference/serving`. Prepared model guards have one owner
in `adapters/guards.py`, and the connection backend is named `connection.py`.
Tests and examples use the owning implementation modules. Removed module paths
have no compatibility aliases, and public inference imports remain Torch-free.

AST comparisons confirmed that moved cache, routing and connection definitions
and retained engine execution/lifecycle methods are unchanged. Existing guard
tests continue to reject stale model declarations and preserve dynamic lookup
fallbacks without rediscovering modules or rebuilding attribute/layout plans on
warm calls. Real Gloo tests preserve leader scheduling, session affinity, safe
retirement, startup rejection and borrowed-engine reuse after serving stops.

Static validation checked 445 Python files and 207 project modules; 917 relative
Markdown file links, 111 anchors and `git diff --check` passed. No additional
parallel strategy or kernel was introduced. Native CUDA/NCCL execution and NVIDIA GPU
performance were not measured by this CPU refactor validation.

## TP serving and DP replica routing (2026-12-06)

The final complete suite ran **1,946 tests with 29 skips and no failures** in
93.043 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, TP/SP/EP gradients, optimizer and checkpoint regressions passed.
Static validation checked 438 Python files and 200 project modules; 886 relative
Markdown file links, 110 anchors and `git diff --check` passed. Public inference
imports remain usable without importing Torch.

[Real distributed serving tests](../tests/test_inference_tp_serving.py) run a
two-rank TP replica and two independent TP replicas across four Gloo processes.
The parent routes requests through actual standard-library Pipe connections.
Streaming, seeded sampling, chunked prefill, decode and tool-result continuation
match a complete dense reference. Two retained sessions choose different
replicas and keep their original owners across turns. Cancellation waits for
actual worker retirement before returning routing capacity.

A three-second tool wait exceeds the test TP group's two-second native timeout;
the next turn succeeds because idle followers wait on the CPU Store. Collective
setup rejects a leader-only invalid serving policy, and a scheduling-thread
startup failure stops followers without closing a borrowed engine. Subsequent
serving reuses prepared command storage, and direct collective engine calls
still work after borrowed-service shutdown. Owned shutdown closes all engines
and caches before caller-owned groups are retired.

Transport and endpoint tests cover bounded command storage, input rejection,
group lifecycle, injected transport failure, remote admission errors, stream
cancellation races, lost connections, cleanup failures and forwarding-thread
startup failure. Routing tests cover capacity, session affinity, concurrent
admission/close, nonblocking retirement bookkeeping, weak completed-handle
references and reporting a failed retirement even after its handle has left
the routing table. Healthy replicas can continue accepting work independently.

These results establish CPU/Gloo correctness. CUDA/NCCL execution, NVIDIA GPU decode
overhead and distributed serving throughput remain unmeasured. Sampling and
logits downloads remain on CPU, command and engine control votes remain present,
and the implementation provides no communicator recovery or replica migration.
Cached SP/CP, PP, distributed inference EP and train/inference coordination are
outside this stage.

## Tensor-parallel cached inference (2026-12-05)

The complete suite ran **1,902 tests with 29 skips and no failures** in
90.082 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. Existing
training, TP/SP/EP gradients, checkpointing and single-rank serving regressions
passed. Static validation checked 432 Python files and 198 project modules;
`git diff --check` passed.

Real two-process Gloo checks compare native and official PyTorch DTensor TP
attention, TP GELU/SwiGLU FFNs and complete cached GPT execution against dense
references. They cover explicit local checkpoint tensors, local KV head storage,
chunked prefill, token decode, unequal history lengths, multi-sequence batches,
tool-result continuation and page reuse. Component tests also compare parameter
and input gradients and functional weight injection. Warm calls reject model
and layout mutations without rediscovering the model or native group membership.

Collective admission tests reject divergent tokens, phases, sequence identities,
history lengths, configuration and close/call order. Rank-local reservation,
adapter and weight-reader failures roll back before successful retries. Backend
tests cover bounded control storage, group lifetime and transport failure.
Four native-event substitutes verify that an observed action error cannot hide
a later drain failure or prematurely release retained resources.

The opt-in two-GPU NCCL test was skipped because this environment has no CUDA.
No NVIDIA GPU throughput, native NCCL overlap or distributed-serving performance was
measured. The admitted layout is replicated current tokens and complete context,
with TP-sharded attention heads and dense FFN intermediates. Cached SP/CP,
distributed request scheduling and full-checkpoint resharding remain outside
this implementation. Per-component dynamic shape collectives and per-call
control votes are still present; these results establish correctness, not a
low-overhead decode path.

## Physical quantized weights and independent inference precision (2026-12-05)

The complete suite ran **1,884 tests with 28 skips and no failures** in
85.560 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. A final rerun
of the six prequantized-MoE tests passed with no skips in 0.909 seconds, including
invalid global-scale and mutation checks. Existing training, checkpoint and
distributed regressions passed.

The four new test modules cover lossless raw FP8/integer weight storage,
publication, leases, staging and restore; per-parameter loading with distinct
output, buffer and KV dtypes; and prequantized attention projections, FFNs,
heads and local MoE. Real engine tests compare full, chunked-prefill and
one-token decode results against floating reference computations using loaded
weights. Custom block/model tests pass FP8 activations with explicit scales
without re-encoding them. Invalid physical types, missing scales and conflicting
component declarations fail before execution.

CPU substitutes verify actual FP8 conversion/math, NVFP4 packed-data and scale
layout forwarding, global dequantization scale direction, version guards,
weak source references and derived-storage accounting. NVFP4 substitutes do not
validate native E2M1 quantization numerically. Optional native projection checks
cover one-token/48-token inputs and ragged output widths; this environment has
no CUDA. Native prequantized projection/MoE accuracy, model quality, NVIDIA GPU speed
and memory use remain unmeasured. KV storage remains ordinary floating point;
no quantized KV, online weight synchronization or distributed inference MoE was
added.

Static validation checked 428 Python files and 197 project modules; 905 relative
Markdown links, 108 Markdown anchors and `git diff --check` passed.

## Internal FP8/NVFP4 inference components (2026-12-05)

Attention QKV/output projections, dense GELU/SwiGLU FFNs and vocabulary heads
keep FP16/BF16 input, weight and output contracts. Local fused SwiGLU MoE keeps
BF16 boundaries and selected-top-k softmax routing. Inference-owned backends
prepare internal quantized weights from the current lease and reuse them across
calls. Internal conversion and arithmetic do not add framework precision
controls. Existing defaults, training paths and weight-loading formats are unchanged.

The complete suite ran **1,847 tests with 27 skips and no failures** in
86.030 seconds on Python 3.11.10/PyTorch 2.5.1, macOS ARM64 CPU. The five new
test modules and component-registry suite ran **57 tests with three native-GPU
skips and no failures** in 1.740 seconds.

CPU checks use real Torch E4M3 conversion and reference matrix multiplication
at the FlashInfer boundary. They cover full-sequence versus chunked cached
logits, explicit attention/FFN/head combinations, ragged projection/vocabulary
widths, tied heads, zero inputs and actual loaded weights rather than template
values. MoE checks cover block-scaled FP8 expert math, sparse selected routes,
FP32 routing weights, public preparation/API arguments and cached engine calls.
NVFP4 substitutes verify packed-data/opaque-scale forwarding, preparation and
global-scale direction; they do not implement the native quantizer numerically.

Resource checks cover warm weight reuse with current activations/routing,
observable mutation/version rejection, unique-storage accounting, weak
references, outer component/router hooks, failed preparation and
completion-before-cleanup ordering. Fused MoE bypasses individual expert
forward calls, as do existing grouped implementations. No test claims those
child forward hooks execute through a native fused kernel.

The selected public interfaces were reviewed against FlashInfer v0.7.6 source.
Optional native checks cover one-token/48-token projections, ragged widths,
combined cached GPT components and both fused MoE variants; this environment
has no CUDA, so these checks were skipped. Native NVIDIA GPU accuracy, model quality,
throughput and cross-engine concurrency have not been measured. Original weights
remain resident and derived copies add memory; library-managed workspace/JIT
resources are outside adapter accounting and cleanup. Attention-core arithmetic
and KV precision are unchanged; no distributed inference MoE was added. See the
[projection limits](component_backends.md#flashinfer-low-precision-projections)
and [MoE limits](component_backends.md#flashinfer-low-precision-moe).

Static validation checked 424 Python files and 197 project modules; 902 relative
Markdown links, 108 Markdown anchors and `git diff --check` passed.

## Prepared inference attribute guards (2026-12-05)

Inference guards now reuse prepared metadata/forward attribute access,
configuration comparison modes and static layout declarations. Relevant class
slots and method-resolution order invalidate only the access shortcut; dynamic
attributes and layout providers retain live checks against the original expected
values. Nonempty registries, hooks, parameter shapes and execution lifetimes
remain checked. No model dictionary or class is replaced by the adapter.

The targeted adapter/engine suite ran **49 tests with no failures or skips**.
The final complete suite ran **1,797 tests with 24 skips and no failures** in
84.194 seconds in the same existing CPU environment.
Twenty guard tests cover warm lookup reuse, instance/class/MRO and descriptor
changes, custom attribute and dictionary behavior, metadata normalization,
parameter shape mutation, dynamic layouts and hook ordering. Existing execution
tests retain logits, cache append, mutation and failure-restoration coverage.

An unprofiled same-process comparison against `7c81751` used Python 3.11.10,
PyTorch 2.5.1, macOS ARM64, one CPU thread and meta model parameters. Each adapter
received 20 warm checks, then seven alternating samples of 100 checks. Median
milliseconds per check were:

| Model geometry | Before | After |
| --- | ---: | ---: |
| 123.7M, 12 layers | 1.318 | 0.257 |
| 0.536B, 24 layers | 2.433 | 0.498 |

These isolate host-side guard cost, not model computation or end-to-end NVIDIA GPU
decode throughput. Ordinary dictionary checks still scale with model structure;
the optimization does not claim constant-time validation. Temporary measurement
scripts and outputs remain outside the repository. Static checks validated 417
Python files and 195 project modules; all 838 relative Markdown links and
`git diff --check` passed.

## nanoGPT workflow organization and shared model configuration (2026-12-04)

After grouping training entry points under `training/` and separating shared
model JSON from training settings, all **45 nanoGPT tests passed with no skips**
in 15.760 seconds on Python 3.11.10/PyTorch 2.5.1 CPU. Coverage includes AdamW/Muon
updates and resume, distributed agreement, launcher paths, cached inference and
the HTTP bridge. New checks exercise independent configuration selection,
CLI overrides before validation, strict field ownership, and shared JSON versus
checkpoint configuration. Both inference entry points reject configuration
conflicts before model construction, including differences that do not affect
parameter shapes.

The retained smoke and GPT-2 model/training configurations resolve to the same
values as before the split. Model JSON lives alongside `model.py`; training
settings live under `training/configs/`. Model mathematics, framework code and
checkpoint contracts are unchanged. No old entry-point aliases or combined
configuration format were retained. Static checks validated 416 Python files
and 195 project modules; all 837 relative Markdown links and `git diff --check`
passed. CLI help remains available without Torch.

## nanoGPT inference example organization (2026-12-04)

After grouping checkpoint adaptation, generation and HTTP entry points under the
example's inference directory, all **39 nanoGPT tests passed with no skips** in
16.047 seconds on Python 3.11.10/PyTorch 2.5.1 CPU. Coverage includes existing
training/checkpoint behavior and the inference adapter, tokenizer and HTTP bridge.
Synthetic checkpoint tests compare cached logits with independent equations and
cover strict format validation, tied parameters, source isolation and vocabulary
limits. Both CLI help entry points work without loading Torch. Static checks
validated 415 Python files and 195 project modules; relative documentation links
and `git diff --check` passed. Model and framework implementations were unchanged
by this organization. No old module-path aliases were retained.

## Canonical inference compute-weight loading (2026-12-04)

The framework-only tree ran **1,756 tests with 24 skips and no failures** in
85.410 seconds using Python 3.11.10/PyTorch 2.5.1 CPU. It includes 18 new
weight-loading tests. Static validation checked 408 Python files and 195 project
modules; `git diff --check` and 792 relative Markdown links passed.

Coverage includes exact canonical parameter names and shapes, source tensor
constraints, validation before store allocation, explicit compute-dtype
conversion, plain weights-only files and rejection of unsafe pickle objects.
Duplicate tied aliases and buffer entries are rejected instead of ignored.
Tests exercise model-name to store-key mappings, independent source/target
storage, meta templates, tied parameters and actual chunked prefill/decode.
Engine-owned and caller-owned store lifetimes are checked after successful
execution, partial allocation failure and later engine setup failure.

Warm execution cannot reread files or rediscover model parameters/modules.
Public imports keep Torch, optional kernels and training unloaded. Existing
training, checkpoint and distributed regressions passed; actual CUDA execution
remains hardware-skipped. Training, modeling and runtime implementations were
unchanged. The loading API does not implement inference DCP import, online
weight synchronization, cross-layout resharding or live model-version switching.

## Retained agent sessions and multi-turn continuation (2026-12-04)

The full suite ran **1,738 tests with 24 skips and no failures** in 79.961 seconds
using Python 3.11.10/PyTorch 2.5.1 CPU. The new session subset ran **16 tests with
no skips or failures** in 0.801 seconds. Static validation checked 406 Python
files and 194 project modules; `git diff --check` and 787 relative documentation
links passed.

A real tiny GPT matches full-history greedy generation across an initial turn,
a tool-result suffix and an empty-input continuation. KV lengths exclude the
last sampled token until the next call; stop tokens are appended exactly once.
Tests verify that tool waits release execution slots, differing session histories
can batch without cross-contamination, and only new tokens enter prefill.

Lifecycle coverage includes bounded session metadata, one live job per session,
incremental page budgets, blocked-head scheduling, capacity errors without
service failure, queued versus admitted cancellation, async turns, independent
request/cache identities, version checks and borrowed-engine cleanup. A gated
notification test covers release between the worker's cleanup scan and idle wait.
Failed-completion tests end all request futures/streams while retaining unsafe
cache allocations and reporting cleanup errors.

Production changes are confined to serving policy/state; modeling, cache storage,
native kernels and runtime remain unchanged. No prefix sharing, branches,
eviction, tool execution or compatibility layer is introduced. Real CUDA
execution remains hardware-skipped.

## Inference-owned FlashInfer workspace configuration (2026-12-04)

The full suite ran **1,722 tests with 24 skips and no failures** in 82.374 seconds
using Python 3.11.10/PyTorch 2.5.1 CPU. The adapter, FlashInfer, modeling-cache and
component-registry subset ran **46 tests with 1 skip and no failures** in 1.178
seconds. Static validation checked 405 Python files and 194 project modules;
`git diff --check` and 786 relative documentation links passed.

CPU kernel substitutes verify unchanged chunked-prefill/decode logits with both
the backend's default workspace and an explicit inference `backend_options`
budget. Tests cover configuration snapshots, compatible-layer sharing, byte
accounting, release, and invalid/unused options. Attention no longer accepts a
workspace budget or carries the old tuple declaration. Real FlashInfer/CUDA
execution remains hardware-skipped.

## Explicit inference configuration guards (2026-12-04)

After narrowing `TorchModelAdapter` configuration checks, the full suite ran
**1,720 tests with 24 skips and no failures** in 80.740 seconds using Python
3.11.10/PyTorch 2.5.1 CPU. After correcting the Liger native field names and
excluding its backward-only setting, the inference/modeling-cache/dense-backend
subset ran **88 tests with 2 skips and no failures** in 1.724 seconds. Static
validation checked 405 Python files and 194 project modules with zero errors;
`git diff --check` and relative documentation link checks passed.

Regressions allow forward counters, log settings and unrelated frozen diagnostic
records to change across chunked prefill/decode, while preserving full-forward
logits. Explicit custom computation changes are rejected before cache append.
Known Torch mathematical fields, GPT configuration, cache identities/static
flags and declared attributes remain guarded, including declarations whose
values changed before adaptation. Existing topology, binding, layout, hook and
buffer checks remain covered.

The Liger CPU substitute mirrors native `variance_epsilon`, `offset`,
`casting_mode` and `row_mode` fields. Their mutation is rejected; the
backward-only `in_place` flag is not frozen by inference. This verifies adapter
integration, not real CUDA kernel behavior. No train/inference coordinator,
session-resume API or compatibility alias was added.

## Cached inference and adapter boundaries (2026-12-04)

The full suite ran **1,714 tests with 24 skips and no failures** in 80.277 seconds
using Python 3.11.10/PyTorch 2.5.1 CPU. This includes existing training, real Gloo
and checkpoint regressions. Static validation checked 405 Python files and 194
project modules with zero errors; `git diff --check` and relative documentation
link/directory-guide checks passed.

After the final native-kernel context adjustment, the inference-focused subset
ran **68 tests with 1 CUDA skip and no failures** in 0.806 seconds.

Numerical tests compare SDPA/eager full sequences with chunked prefill and
token decode, including unequal prefix lengths, page boundaries, recycled pages
and uninitialized padding. Real tiny-GPT concurrent serving produces the same
greedy continuations as full-forward generation. Inference leaves caller model
parameters, gradients and subsequent training results unchanged; tied parameters
and externally named `WeightStore` entries retain their semantics.

Lifecycle tests cover whole-batch capacity rejection, reservation rollback,
expired views, metadata mutation rejection, version mismatch, successful drain
before lease/page retirement, and retained resources when drain cannot be
confirmed. Serving tests cover bounded admission, decode fairness, per-request
seeded sampling, streaming, async cancellation, in-flight shutdown, failed requests
and request-ID collisions. Import tests and structure guards keep inference
independent of training and keep Torch/optional kernels lazy. Source rules require
model discovery and capability admission to stay in inference adapters.

Adapter tests reject changed child order, explicit precision mismatches, layout,
hook and configuration changes. Warm tests prohibit named-module/parameter
discovery, generic functional-call injection and repeated static state schema
construction. Training and inference use the same prepared injection mechanism,
with ties, keyword arguments, buffers and exception restoration covered. Custom
dynamic modules retain the strict fallback, while an external model needs no GPT
configuration or cache-declaration methods to satisfy the explicit adapter API.

Modeling is tested with a completely custom nonpaged state, with no inference
batch, workspace or lifecycle API. Weak-reference tests show that retired views
do not keep cache owners or page allocations alive. Fake FlashInfer tests verify
workspace/metadata accounting, setup failure cleanup, backend-owned plan buffers,
interleaved batch replanning, cross-context persistent storage and real SDPA
mathematics through the complete adapter/engine path. The
optional real CUDA/FlashInfer prefill/decode parity test is skipped on this CPU
host, alongside existing hardware/dependency skips. These results do not prove
GPU kernel correctness, CUDA overlap, serving throughput or performance comparable
to a mature inference framework. See the [inference guide](inference_design.md)
for the implemented scope and deferred capabilities.

## DP and optimizer-owner checkpoint resharding (2026-12-04)

The explicit `CheckpointManager.load(..., reshard=True)` path indexes the existing
rank-namespaced DCP format, plans state by global parameter/unit identities and
regions, audits source replicas, and stages selected tensors before any live
write. It preserves parameter and optimizer-unit partitions, dtypes, recipes and
device type. Default exact-layout loading and the save format remain unchanged.

The full suite ran **1,635 tests with 23 skips and no failures** in 81.044 seconds
using Python 3.11.10/PyTorch 2.5.1 CPU. The checkpoint subset ran **92 tests with
2 skips and no failures** in 23.829 seconds. Static validation checked 381 Python
files and 178 project modules with zero errors; `git diff --check` passed.

Real Gloo tests exercise 1→2→1 and 2→4→2 restores. AdamW cases change DP owners,
HSDP copies, store keys, buckets and packs; fixed-TP whole/head Muon cases move
optimizer task hosts/copies while preserving their global units. Restored jobs
perform real TrainingEngine updates, save again and resume in the smaller world;
weights, masters, moments and update counters match the reference continuation.
Same-world repacking keeps existing live tensor allocations.

Negative cases reject changed/undeclared mathematical identity, changed TP
partitions, malformed source optimizer signatures, divergent backing/optimizer
replicas, invalid application source policies and staging-budget overruns before
provider application. A late application validator failure leaves all live
providers unchanged. Region I/O tests load a three-rank checkpoint on two current
ranks, including empty requests and metadata-only reads.

These tests do not establish CUDA/NCCL recovery, arbitrary TP/EP partition
conversion, cross-device-backend portability, large-world metadata scalability or
bitwise-equivalent RNG/data continuation across world sizes. File checksums still
read the published files; DCP reader scratch can include a complete source tensor
chunk. The budget covers selected tensor staging and replica-audit batches.

## TP2 and EP4 setup and execution (2026-12-04)

`BlockCommunication` and nested precision metadata now survive pickle object
exchange, restoring their validation and immutable mappings. Tests cover every
supported pickle protocol and compare forward/backward signatures after reload.

A four-process Gloo reproduction against `dbf2090` registered only each rank's
local TP group plus a shared EP4 group. One TP group completed its first reduction
while the other timed out or remained in subgroup creation. The bounded test
terminated remaining workers after 20 seconds. `ProcessGroups.create` now agrees
on the complete registry and setup settings over WORLD before any subgroup is
created. The [setup regression](../tests/test_process_group_agreement.py) checks
six divergent/error configurations, collective rejection before `new_group`, and
successful TP2/EP4 collectives afterward using the same WORLD.

The [training regression](../tests/test_tp_ep_training.py) uses four processes,
two TP2 attention groups and one EP4 group. Native and official PyTorch TP both
match a dense reference's loss and AdamW updates across retain/recompute,
two microbatches and two steps, including expert owners with no routed tokens.
Block plans are exchanged as real distributed objects. Fake CUDA tests vary
rank priorities and event delays to check host launch order and stream waits.

The full suite ran **1,614 tests with 23 skips and no failures** in 70.457 seconds
using Python 3.11.10 and PyTorch 2.5.1 on CPU. Static validation checked 374 Python
files and 175 project modules with zero errors. A four-GPU NCCL entry point reuses
the same training checks in [the opt-in NCCL suite](../tests/test_nccl_communication_queues.py);
it was not executed on this host. The reproduced registry bug is a confirmed
hang path, not proof that every reported NVIDIA GPU/NCCL hang has the same cause.
Group agreement runs only during initialization; runtime overlap policy is unchanged.

## CPU regression (2026-12-04)

The current main workspace ran **1,607 tests with 22 skips and no failures** in
62.574 seconds. Static validation checked 372 Python files and 175 project
modules with zero errors. These CPU checks cover the retained framework and
nanoGPT example; they do not establish CUDA/NCCL performance or numerical results.

## Shared device and transport metadata (2026-12-04)

Runtime's [device capabilities](../tierweave/runtime/backends/device.py) now
own the CPU/CUDA support check, host-pinning requirement and topology transfer
kinds consumed by preview/resource compilation. The
[PyTorch transport adapter](../tierweave/communication/backends/torch_distributed.py)
owns group-backend validation, device defaults and concrete TP placement, using
the same immutable backend descriptions registered in the communication catalogue.
Native parallel adapters and communication bindings share that support check.

An isolated source snapshot excluding local benchmark tools and measurements
ran **1,632 tests with 24 skips and no failures** in 86.712 seconds using
Python 3.11.10/PyTorch 2.5.1 CPU. Static validation checked 393 Python files and
175 project modules with zero errors; `git diff --check` passed.

Tests cover Torch-free CPU/CUDA previews and transport metadata, explicit
rejection of unsupported selections, resource claims derived from declared
transfer kinds, and real Gloo native/official Torch TP/SP outputs, gradients
and recomputation. Concrete TP device selection occurs once during construction
and is forbidden during warmed forward/backward tests. Existing full validation
for custom/mutable groups still checks backend metadata without a native
availability probe or registry scan. Gloo-specific communication formulas,
component support declarations and checkpoint schemas retain their behavior.
These checks do not establish CUDA/NCCL numerical results, overlap or throughput.

## Prepared device operations (2026-12-04)

The first [device-boundary stage](../tierweave/runtime/README.md#prepared-device-operations)
binds CPU/CUDA transfer, native external-event and RNG operations before repeated
execution. Runtime owns these mechanics; training retains policy, checkpoint
schemas, optimizer math and version/lease rules. Scheduler, submission fast paths,
native CUDA completion types and communication implementations are unchanged.

The isolated commit snapshot ran **1,621 tests with 24 skips and no failures** in
86.472 seconds using Python 3.11.10/PyTorch 2.5.1 CPU. Static validation checked
392 Python files and 175 project modules with zero errors; `git diff --check`
passed. Tests cover real local Gloo execution, metadata-only compilation,
pin/copy conditions and retention, native event identity and current-stream waits,
deterministic zero-RNG execution, stochastic recompute and exception restoration,
custom weight-view fallback, checkpoint schema and validation-before-write.
CUDA device-operation call ordering uses explicit fake providers; the new real
CUDA RNG replay test is skipped on this host.

These CPU and fake-provider checks do not establish CUDA/NCCL overlap or
NVIDIA GPU throughput. Performance validation on the target hardware remains separate.

## Shared communication catalogue (2026-12-04)

The [communication layer](communication_operations.md) registers executable
tensor collectives, expanded expert routing and native homogeneous batching,
with correlated backend/device/dtype/layout/topology/completion conditions.
Metadata listing does not import PyTorch or create distributed state. Native
modeling and runtime paths use prepared immutable bindings; opaque fused
compute/communication implementations retain their complete protocols.

The initial integration snapshot ran **1,605 tests with 23 skips and no failures** in
82.235 seconds using Python 3.11/PyTorch 2.5.1 CPU. Static validation checked
388 Python files and 172 project modules with zero errors; `git diff --check`
passed. Skips cover unavailable hardware/optional kernels and opt-in tests.

After separating all-reduce/reduce and P2P/barrier into distinct files and moving
the DeepEP implementation to `collectives/moe_routing.py`, all 71 focused
registry, collective, routing, runtime, model-layout and structure tests passed
in 4.005 seconds. Static validation checked 389 Python files and 173 project
modules with zero errors; diff and 31 local documentation link checks passed.

Tests cover real two-rank Gloo collectives and autograd, variable/zero splits,
P2P, explicit reference implementations, alternative CP/EP/TP/SP selections,
output/input/weight gradients, warm binding reuse and rank-selection disagreement.
Runtime regressions cover Work ownership, coalescing, failed group creation
cleanup, CPU hierarchy, Muon and distributed checkpoint restoration. DeepEP
adjoints and third-party integration use explicit CPU test providers where
native libraries or hardware are unavailable.

These CPU/Gloo results do not establish CUDA/NCCL or NVIDIA GPU throughput, overlap,
or native DeepEP/FlashComm numerical behavior. No external dependency was
installed or vendored. Benchmarking and automatic tuning are not implemented by
this catalogue.

## nanoGPT model example (2026-12-04)

[nanoGPT](../examples/model/nanogpt/README.md) provides the architecture and
configuration for the [training example](../examples/training/README.md), which
includes local data preparation and worker launch. The model uses
RMSNorm, learned positions, causal attention, GELU blocks, scaled residual
initialization and tied token/output weights. Its README documents the differences
from the original LayerNorm-based model. No library or dataset was vendored.

The isolated example commit snapshot passed **all 24 nanoGPT tests** in
15.761 seconds using Python 3.11/PyTorch 2.5.1 CPU. Static validation checked
361 Python files and 153 project modules with zero errors. Staged diff, launcher
shell syntax and 111 local Markdown link checks passed.

Tests compare forward/gradients and AdamW/per-head Muon updates against independent
references, including accumulation, tied gradients, dropout, retain/recompute and
two-process Gloo DP. Evaluation preserves persistent state and module modes.
CLI and checkpoint tests cover local character data, warmup/cosine schedules,
progress validation, RNG restoration and switching between sync and async DCP
saves. Resumed dropout training matches uninterrupted training in losses and
parameter/optimizer/RNG state. Distributed checks reject divergent controls and
coordinate evaluation/I/O failures.

The recipe supports single-worker and dense-DP training. TP/PP/EP integration
remains future work. CUDA/NCCL, BF16 kernels, multi-host execution, NVIDIA GPU throughput
and convergence of the larger recipes remain unmeasured here. See the
[checkpointing guide](checkpointing.md) for persistence and staging guarantees.

## Framework checkpointing (2026-12-04)

The framework-only commit snapshot ran **1,549 tests with 23 skips and no
failures** in 69.425 seconds using Python 3.11/PyTorch 2.5.1 CPU. It includes
71 new checkpoint tests. Static validation checked 348 Python files and
153 project modules with zero errors; the staged diff check passed. Skips
cover unavailable CUDA/NCCL and optional kernels. This snapshot excludes the
pending model recipes.

Checkpoint tests exercise public PyTorch DCP synchronous and asynchronous saves,
native tensor payloads, independent restore staging, logical/layout contracts,
provider and store validation before mutation, RNG restoration and same-layout
DP/TP/HSDP optimizer state. Real two- and four-process Gloo tests verify that
background saves use an isolated group while training collectives and parameter
updates continue, and that recovery returns the frozen checkpoint state.

Async tests cover one in-flight snapshot, backpressure before the next capture,
preallocation staging budgets, underreported estimates, immutable CPU copies,
snapshot release, interrupted waits, publication submission fallback, coordinated
write/checksum/publication failures and retention of the previous complete latest
checkpoint. The manager joins persistence before releasing its resources.

Snapshot capture and device-to-host staging remain synchronous. These CPU tests
do not establish CUDA transfer overlap, NVIDIA GPU throughput, multi-node or
thousand-rank scalability. Cross-layout resharding, node-failure recovery and
object-store publication are outside this first implementation.

## Runtime optimizer hyperparameters (2026-12-04)

`RuntimeOptimizerConfig` separates static task declarations from per-step scalar
values. Muon supports LR, decay, momentum, Nesterov, Newton–Schulz iterations and
normalization epsilon; AdamW also binds its numerical fields. Both `train_step`
and public `compile_step` validate and bind immutable snapshots before execution.
Old plain configurations retain their checkpoint schema. Bindings remain part
of the checkpoint contract; schedule state remains caller-owned.

The framework-only snapshot ran **1,478 tests with 21 skips and no failures**
in 55.059 seconds using Python 3.11/PyTorch 2.5.1 CPU. Static validation
checked 331 Python files and 145 project modules with zero errors;
`git diff --cached --check` passed. Skips cover CUDA/NCCL and optional kernels.

New tests cover local heads, complete TP matrices, crossed DP optimizer owners,
HSDP copies and a compute host without a local parameter entry. Multiple dynamic
updates match independent constant-config references for weights and momentum.
Warm graph reuse, stable state buffers, separate parameter-group schedules,
no-update, zero LR, discarded candidates, immutable compiled snapshots, invalid
input rejection and distributed controls agreement are covered. Checkpoint
replay compares all persistent tensors exactly. Legacy single, bucket, CPU split
and component placement paths use the same resolver. Custom fields retain their
config validation, and controls that change a state/phase contract are rejected.

CUDA/NCCL behavior and NVIDIA GPU performance remain unmeasured in this CPU environment.

## Independent optimizer units and per-head Muon (2026-12-04)

The [explicit unit policy](optimizers.md#independent-matrix-units-and-per-head-muon)
preserves fixed mathematical block sizes across TP degrees. QKV row-head units
and O column-head units run as batched independent matrices. Complete local
batches stay on the actual DP owner and emit no optimizer collectives; units
crossing TP boundaries use the existing assembly/scatter path with the same math.

The full suite ran **1,449 tests with 21 skips and no failures** in 45.508 seconds
using the existing Python 3.11/PyTorch 2.5.1 CPU environment. Static validation
checked 326 Python files and 144 project modules with zero errors;
`git diff --check` passed. Skips cover CUDA/NCCL or optional external kernel
backends unavailable or not enabled in this environment.

Real Gloo full-model tests compare native TP=1/2/4 and official PyTorch TP=2 with
the same dense reference for two updates. The reference calls Muon separately on
each 2D head slice, checking normalization, Newton–Schulz, aspect-ratio scaling,
momentum, loss and parameter values. The local path rejects any attempted
optimizer all-to-all. Four-rank TP2×DP2 tests cover deliberately crossed ZeRO
owners, HSDP state copies, global clipping, checkpoint roundtrips and lease cleanup.
A separate TP2 test cuts units across ranks and checks actual all-to-all counts
and numerical agreement with independent units.

The local path also checks no-update state preservation, nonfinite rejection
before persistent writes, and recovery followed by a correct update. Metadata and
state tests cover row/column blocks, disjoint QKV intervals, uneven complete-unit
counts, exact coverage, batch-capability rejection, original coordinate validation,
checkpoint layout mismatch and conservative layout-conversion memory. Graph tests
certify mixed local/communicating windows without cross-rank cycles and preserve
reader, commit and publication dependencies.

No dependency was installed or vendored. These CPU/Gloo checks establish neither
CUDA/NCCL numerical behavior nor NVIDIA GPU performance, overlap or a convergence
advantage over whole-matrix Muon.

## Official PyTorch TP/SP backend (2026-12-03)

The optional `torch_tensor_parallel` Attention backend uses public PyTorch
DTensor, DeviceMesh and TP styles with local ordinary parameter storage. Its
canonical QKV/O shapes and shard coordinates match the native implementation,
including the complete fused QKV matrix used by Muon. See the
[backend contract](component_backends.md#official-pytorch-tpsp-attention).

The full suite ran **1,425 tests with 21 skips and no failures** in 37.371 seconds
using the existing Python 3.11/PyTorch 2.5.1 CPU environment. Static validation
checked 321 Python files and 143 project modules with zero errors;
`git diff --check` passed. No dependency was installed or vendored.

Real Gloo subgroup tests compare outputs, input gradients and all local
parameter gradients with both native TP and complete-model references, with SP
on/off, bias on/off, recompute, and inference-mode prefill. They verify ordinary
completed Tensor results, current-weight injection after moving placeholders to
meta, meta construction, unchanged canonical shards, and wrapping the actual
weight tensors without repacking. Warm calls reject repartitioning, mesh/group
rediscovery and the native backend's communication path. Invalid input layouts,
external DTensors, meta weights and destroyed groups are rejected.

Two-rank complete-model training checks AdamW and full-matrix Muon across
retain/recompute and resident/streamed storage for two steps, including cached
plan reuse, host optimizer states and released leases/buffers.

Communication uses synchronous official layout redistribution with its own
autograd. PyTorch 2.5.1 inference-mode collective allocation is handled by an
ordinary no-grad execution scope; gradients remain disabled. These CPU/Gloo
checks do not establish CUDA/NCCL execution, NVIDIA GPU throughput, or improved
communication/computation overlap.

## TP matrix optimizer tasks (2026-12-03)

The [optimizer task protocol](optimizers.md#tp-task-execution) routes TP gradient
shards to statically balanced hosts, executes complete optimizer units, and
returns update shards through fused all-to-all microgroups. Full optimizer state
lives on the task host; local master updates and publication retain the existing
training lifecycle. The protocol supports independently shaped state and does
not dispatch on Muon by name.

The full suite ran **1,422 tests with 21 skips and no failures** in 34.271 seconds
using the existing Python 3.11/PyTorch 2.5.1 CPU environment. Static validation
checked 319 Python files and 142 project modules with zero errors;
`git diff --check` passed. No dependency was installed or vendored.

Real Gloo tests cover two-rank TP and four-rank TP with DP or HSDP, row/column
shards, disjoint QKV ranges, mixed optimizers, factored state, clipping,
microbatches, no-update steps, nonfinite rejection, and checkpoint restoration.
They compare multiple accepted updates with complete-matrix references. HSDP
copies retain identical state, and damage to one checkpoint copy is rejected by
every rank before any state is restored. Graph checks cover bounded lookahead,
collective ordering, and publication without dependency cycles.

A real TP/SP attention and EP MoE model matches its complete-model reference
through two Muon steps. Device-designated tensors ran on CPU locally;
CUDA/NCCL execution, overlap, and NVIDIA GPU throughput remain unverified. Checkpoints
require the same task layout. Baseline task configurations remain fixed by the
plan; numerical fields can now use explicit runtime bindings without rebuilding
it (see [runtime hyperparameters](optimizers.md#runtime-hyperparameters)).

## Step-dependent behavior (2026-12-03)

The [step behavior contract](step_behavior.md) separates phase-owned structure
from fresh typed controls. The full suite ran **1,354 tests with 21 skips and
no failures** in 26.642 seconds using the existing Python 3.11/PyTorch 2.5.1 CPU
environment. Static AST/compile and dependency validation checked 301 Python
files with zero errors; `git diff --check` passed. No dependency was installed
or vendored.

Regression coverage checks strict scalar types, signed zero, immutable snapshots,
warm template reuse, distributed schema/value agreement, worker/finalizer context
restoration, retained backward, recompute and custom autograd saved controls.
No-update tests compare apply / no-update / apply with two AdamW updates across
resident/streamed weights, CPU/device-designated gradients and supported
master/state placements. Parameters, moments and update counters stay unchanged
on the skipped update; publication advances the epoch and retires readers.
Device-designated tensors execute on CPU in these local checks.

A real two-rank Gloo test covers two optimizer owners, shared CPU gradients,
resident/retain and streamed/recompute, changed controls on cached steps, an
unchanged-state step and the following gradient epoch. It compares loss and
updates with a serial reference and rejects divergent controls before execution.

CUDA context/autograd checks remain skipped locally; these results do not
establish NVIDIA GPU/NCCL correctness, overlap or throughput. Arbitrary autograd
threads do not inherit Python context variables: custom functions explicitly
save backward controls during forward. The update policy is global to a phase;
per-parameter freezing and dynamic optimizer-state schemas are not implemented.

## Physical parameter layouts (2026-12-03)

The temporary per-expert packing optimization was replaced by generic physical
layout contracts and a storage/autograd path. All 21 builtins now declare complete
`ParameterLayoutContract`s: 17 direct implementations and four packed MoE
implementations, whose routers are direct. The framework does not dispatch on
backend names. Unknown custom modules and explicitly parameter-free modules are
distinct. See [physical parameter layouts](parameter_layouts.md) for declarations
and planning. Existing plans without packed layouts retain their original storage
behavior. No external dependency was installed or vendored.

The full suite ran **1268 tests with 20 skips and no failures** in 24.300 seconds
using Python 3.11.10/PyTorch 2.5.1 CPU. Static validation checked 282 Python files
and 128 project modules with zero errors; `git diff --check` passed.

Universal-contract tests construct all 21 factories with optional-library CPU
substitutes and verify complete parameter coverage, shapes, supported bias flags,
router weights, EP expert IDs and Gated DeltaNet's independent parameters. They
check dependency-free catalogue queries, registry/instance agreement, unknown
custom factories, explicit empty contracts and malformed declarations. Adapter
tests reject hidden nested packs and changed declarations, including before
planning; direct injection checks shape/contiguity without copies or allocations.
Nested direct views and tied aliases of packed members preserve outputs and
gradients under retain and recompute.

A non-MoE projection fixture covers resident/streamed weights, retain/recompute,
CPU/device-designated gradients, AdamW/Muon, two steps with two microbatches,
logical parameter/state shapes, checkpoint restoration, aliases and phase
rejection. Two-rank Gloo execution covers one physical family split across
two optimizer owners and buckets, shared CPU gradient accumulation, publication
and checkpoint restoration. Device-designated state ran on CPU here.

SonicMoE/ScatterMoE CPU substitutes check outputs and every gradient against
references, with bias and both activation policies. Their planned path has no
weight `stack`/`cat`; packing guards include backward recomputation. Runtime
tests check one copy/add per compatible physical span, original version/lease
rules, shared-arena epochs, registration-order-independent transfer alignment,
and exact padded slot admission. These are PyTorch operation and storage checks,
not measurements of CUDA kernels, overlap or throughput. Persistent parameter
payload is not duplicated; transfer alignment padding is explicitly budgeted.

Real NVIDIA GPU execution was unavailable. DeepEP's reference weight-gradient
computation and FlashComm's reference backward remain unchanged; no end-to-end
speedup is claimed.

## Functional training packages (2026-12-03)

Training now has nine functional packages: engine, state, planning, compilation,
pipeline, policy, inspection, optimizers and adapters. The
[source map](../tierweave/training/README.md) indexes their responsibilities and
file entry points. Contracts live with their feature; the original aggregate
step/configuration facade remains. The 71 top-level public exports retain their
names and order, and legacy engine configuration/step pickle globals resolve.

The engine and store were split into private method groups sharing their
existing instance state. All 29 engine and 79 store methods have identical
ASTs before and after extraction, excluding source locations. This changes
source organization, not training behavior or checkpoint capabilities.

The full suite ran **1199 tests with 20 skips and no failures** in 21.947 seconds,
including the multi-process Gloo regressions and imports with PyTorch forbidden.
The existing 57 numerical baseline records remained exactly equal for
initialization, parameter paths, outputs, gradients, RNG and two streamed AdamW
steps under retain/recompute. Static validation checked 268 Python files and
125 project modules with zero errors; `git diff --check` passed. Validation used
the existing Python 3.11.10/PyTorch 2.5.1 CPU environment; CUDA/NCCL execution
was unavailable. No dependency was installed or vendored.

## Planned DP collective coalescing (2026-12-03)

The opt-in `EngineConfig.coalescing_mode` selects `off`, `safe` or `ready`.
Both enabled policies require a shared readiness boundary; `safe` additionally
requires consumers already to depend on all batch members. `ready` permits a
new joint completion boundary. Limits bound operation count and payload bytes.
Only typed DP reduction, owner synchronization and publication candidates are
considered. Group participants agree on proposals before graph certification;
unsupported CUDA/NCCL/PyTorch environments retain the original communication
path. See [collective coalescing](collective_coalescing.md).

The final full suite ran **1199 tests with 20 skips and no failures** in 20.310
seconds. The four-process Gloo optimizer-sharding regression also ran separately:
`safe` and `ready` requests selected the original path and retained numerical
agreement for two-step training and checkpoint restoration. Real PP metadata
graphs were rewritten with agreed reduction batches and passed joint graph
certification. The existing 57 default-behavior numerical baseline records
remained exactly equal. Static validation checked 251 Python files and 108
project modules with zero errors; `git diff --check` passed.

Validation distinguishes metadata and simulated-event checks, CPU/Gloo fallback
execution, and opt-in GPU execution. The available local environment is Python
3.11.10 with PyTorch 2.5.1 CPU, Gloo available and no CUDA/NCCL backend. Local
tests cannot establish native NCCL grouping, GPU overlap or throughput benefits.
The 20 engine integration checks passed, including exact participant agreement,
settings and capability failures, unsupported-backend fallback, cached selection,
replanning from original operations after a peer cache miss, and execution of
typed batch actions with their original consumer values. Normal selection tests
use real joint graph certification with substituted control exchanges; they do
not execute native NCCL. No dependency is installed or vendored by this feature.

Fourteen runtime checks cover aggregate-only completion, malformed/aliased
inputs, partial submission failures, CUDA event ordering and tensor retention.
One uses the installed PyTorch Python coalescing manager/all-reduce capture path
with only the final process-group transport substituted. The optional
`tests/test_nccl_coalescing.py` two-GPU test covers reduce, broadcast and sum/max
all-reduce with varied shapes and roots; it was skipped here. Its graph has a
separately executed metadata test proving that independent compute has no batch
completion dependency. These tests do not measure physical overlap or speedup.

## Configurable optimizer sharding scope (2026-12-03)

`plan_bucket_layout(..., optimizer_shard_groups=...)` now separates complete
parameter replicas from optimizer-state sharding subgroups. Each subgroup owns
one complete master/state copy per parameter. Subgroup gradient reductions feed
an owner-cohort SUM all-reduce; every state copy updates from the full gradient,
then publishes within its subgroup. Only the canonical owner contributes each
logical parameter to the global norm; all state owners contribute finite checks.
See [optimizer sharding](optimizer_sharding.md) for the public API and setup.

The full suite ran **1141 tests with 19 skips and no failures** using the existing
Python 3.11.10/PyTorch 2.5.1 CPU environment. Real multi-process tests ran outside
the sandbox because of its shared-memory/network restrictions. New four-rank
Gloo execution covers equal, interleaved, unequal and singleton subgroups;
device-path and shared CPU gradients; streamed and resident weights; CPU and
device-designated state; retain and recompute; clipping; and two-step AdamW/Muon
updates against a full-gradient reference. The device-designated paths executed
on CPU here and are not CUDA/NCCL evidence.

Initialization rejects disagreeing parameter/optimizer recipes and actual state
copies, including a deliberately divergent custom initializer. Collective
checkpoint tests restore valid copies and reject mismatched state or ownership
metadata before changing any authoritative state. Shared CPU arenas are refined
by optimizer subgroup and reject manual layouts that merge incompatible sharing
partitions. Capacity regressions cover all owners' persistent and temporary
storage, mixed component placement and BF16 CPU transform buffers. PP/VPP and
preview regressions validate explicit groups, owner-sync dependencies, collective
manifests, independent subgroup completion and resource bindings; they do not
establish numerical PP/VPP execution for this new scope.

The 57 existing default-behavior baseline records remain exactly equal:
initialization, parameter paths, outputs, gradients, RNG and two streamed AdamW
steps under retain/recompute. Static validation checked 244 Python files and
105 project modules with zero errors; `git diff --check` passed. Default layout
serialization and v1 checkpoints remain supported; explicitly scoped local
parameters use v2 checkpoints and require matching ownership topology. Automatic
checkpoint resharding, GPU numerical behavior and performance remain unvalidated.
No dependency was installed or added.

## Component mode, precision and communication contracts (2026-12-03)

All 21 builtin component registrations now contain 69 correlated contracts.
Records distinguish forward/backward ports and arithmetic guarantees, logical
communication slots, payload dtypes, protocols and backend requirements.
Catalogue queries and JSON export remain independent of PyTorch and optional
libraries. Explicit bindings feed the existing training precision profiles;
unbound modules retain their previous execution behavior.

The final full suite ran **1103 tests with 19 skips and no failures** in the
existing Python 3.11.10/PyTorch 2.5.1 CPU environment. Multi-process Gloo/OpenMP
cases ran outside the sandbox because of its shared-memory/network restrictions.
New regressions cover correlated filtering, immutable export, unknown versus
local declarations, integer embedding inputs, group/adapter/backend binding,
nested communication declarations, final storage and actual lease validation,
autocast conflicts, recipe drift and rank-independent shared precision identity.
An actual default GPT with explicitly bound BF16 components matches native BF16
logits and all parameter gradients under both retain and recompute, while the
model's original parameters remain FP32. A CPU audit of 40 local builtin
combinations also matched declared output/input-gradient/parameter-gradient
dtypes. None of these checks proves a backend's internal accumulation arithmetic.

All 57 pre-existing baseline records still match exactly, including initialization,
parameter paths, outputs, gradients, RNG and two streamed AdamW updates under
retain/recompute. Static validation checked 240 Python files and 105 project
modules with zero errors; `git diff --check` passed.

Composite invocation profiles preserve namespaced component declarations and
validate their weights; they do not infer dataflow or inspect intermediate
activation tensors. Bindings do not cast tensors or configure kernels. FP64
metadata support does not extend training weight storage. CUDA/backend numerical
validation, automatic precision alignment and inference execution remain outside
this change; external libraries were neither installed nor added to the repo.

## Gated DeltaNet and additional MoE adapters (2026-12-03)

Added `attention/gated_delta.py` with the PyTorch Gated DeltaNet reference and
FLA chunk variant, plus SonicMoE, DeepEP/DeepGEMM and FlashComm implementations
in `ffn/moe.py`. Package maps and all 21 factory indices are current. Optional
libraries remain external: no vendored sources, submodules, binaries, automatic
installation or new packaging extras were added. Reviewed source pins and
environment constraints are in [component backends](component_backends.md).

The full suite ran **1068 tests with 19 skips and no failures** using Python
3.11.10/PyTorch 2.5.1 CPU. Multi-process Gloo/OpenMP tests ran outside the sandbox
because its shared-memory/network restrictions prevented those cases. The four
new real-backend CUDA tests (FLA, SonicMoE, two-GPU DeepEP/DG and two-GPU
FlashComm) skipped because compatible libraries/hardware are absent; existing
GPU/optional-runtime skips remain. No dependency was installed for this work.

New execution evidence covers:

- An independent matrix-form Gated Delta recurrence substitute, FP64
  recurrence/module gradcheck, causality, zero initial state, exact initialization
  and parameter recipes, and FLA gate/scale/layout/return-contract wiring.
- SonicMoE's public API layout, router/expert gradients, bias, top-k and empty
  local batches, current stream selection and dependency failures.
- DeepEP dispatch/combine adjoints using a CPU substitute with real two-rank
  Gloo exchanges, padding, empty experts/source ranks, router gradient SUM,
  unchanged graph handles across multiple forwards and explicit input rejection.
- FlashComm forward substitutes with real two-rank native all-to-all backward,
  BF16 SwiGLU experts and router gradients. Unsupported empty source/destination
  ranks are collectively rejected before fused calls; individual empty experts
  work. Tests check int32 upstream routes, layout/capacity binding and a malformed
  router's device without moving collective control metadata to that device.
- Retain/recompute with fresh functional parameter versions and meta modules,
  complete expert matrices, buffer-free model state, lazy imports, dedicated
  distributed protocol binding, borrowed-context lifetime and failure cleanup.

The 57 existing baseline records remain exactly equal: parameter initialization,
names, logits, gradients, RNG and two streamed AdamW updates under retain and
recompute for default, alternate and dropout GPTs. Static validation checked
235 Python files and 102 project modules with zero errors; all 65 local links
in the updated component/package guides resolved, and `git diff --check` passed.

CPU substitutes validate TierWeave's mathematics, API arguments and integration
logic, not external CUDA code. GPU numerical behavior, topology-specific
communication, end-to-end memory use and speedups remain unvalidated here.
DeepEP/DG uses BF16 forward/input gradients with PyTorch FP32 weight gradients;
FlashComm fuses only forward and uses native/PyTorch replay backward. No FP8,
automatic precision alignment, inference engine or decode-state implementation
was added.

## Component families and RMSNorm default (2026-12-03)

Components now use functional packages with mathematical-family files:
`attention/softmax.py`, `ffn/dense.py`, `ffn/moe.py`, `norm/rms.py`,
`embedding/learned.py` and `head/linear.py`. Package maps and opening implementation
indices describe the shared math, supported configurations and backend limits.
The `mlp` selection slot still covers dense FFN and MoE. LayerNorm and its Liger
implementation were removed, and GPT now defaults to
`rms_norm`. This default change intentionally changes the model; no equivalence
to the previous LayerNorm default is claimed. No new backend or automatic
precision-alignment mechanism was added.

The full suite ran 1023 tests with 15 skips and no failures using the existing
Python 3.11.10/PyTorch 2.5.1 CPU environment. The initial sandbox run could not
open OpenMP shared memory in five multiprocess cases; rerunning outside the
sandbox passed, including CP, EP, their training integration, the TE numerical
substitute and the shared CPU hierarchy. GPU and optional-runtime skips remain
unvalidated on real CUDA hardware.

All 57 pre/post records for explicitly selected RMSNorm configurations were
exactly equal: initialization, parameter paths, logits, gradients, RNG and two
streamed AdamW steps under retain/recompute, including nonzero dropout and
alternate Attention/FFN selections. All retained factory/helper definitions
also matched by AST after relocation. New regressions verify the RMSNorm default
at every normalization boundary and rejection of removed LayerNorm selections;
existing backend, import-isolation and construction-scope tests were updated.

Static validation checked 224 Python files and 99 project modules with zero
errors. All 16 registered implementations occur in their family-file indices;
62 local links in the updated guides resolved, and `git diff --check` passed.

## Neutral shared arenas and auxiliary compute lane (2026-12-02)

Shared arenas now expose locked `read_version()` / `write_version()` operations;
writing a version never changes tensor contents. Training owns first-contribution
clearing, stale-gradient rejection and checkpoint reset. The complete epoch
check, whole-arena clear, publication and accumulation remain inside one lock;
checkpoint restore retains its cross-rank completion barrier. Allocation-time
zero initialization and first-touch placement remain unchanged.

`Lane.AUX_COMPUTE` replaces the optimizer-named shared lane while retaining its
independent stream and scheduling position. Training still assigns optimizer
and gradient-statistics tasks to that lane. Trace/preview labels and graph
signatures now use `aux_compute`; task dependencies, resource admission and
numerical computation are unchanged. No old API aliases were added.

The full suite ran 1022 tests with 15 skips and no failures on the existing
Python 3.11.10/PyTorch 2.5.1 CPU environment. Eight new tests cover payload-preserving
version writes/rewinds, lock and closed-state checks, cross-thread exclusion,
visibility through a second mapping, shared multi-parameter initialization,
first `None` contributions, stale-epoch rejection, receive-slot cleanup and
failed clears that do not publish an epoch. The existing four-process Gloo
hierarchy test passed, including two steps, owner updates, publication and
checkpoint rewind. Real CUDA/optional-backend cases remain skipped here.

All 57 stored GPT records remained exactly equal, including initialization,
parameter paths, logits, gradients, RNG and two streamed AdamW steps under
retain/recompute. Static validation checked 219 Python files and 94 project
modules with zero errors; `git diff --check` passed. No inference implementation
was added.

## Development API cleanup and local simplification (2026-12-02)

Removed old import facades under `core`, `modeling` and the top-level `planning`
package, together with their loader and static-checker exceptions. Optimizer
callers now use registered algorithm methods directly. Offload configuration
contains four placement controls; gradient precision and placement are applied
through `BlockConfig`/`apply_block_config`. Old import paths, method aliases and
offload-only configuration helpers are no longer supported. Historical results
below describe the interfaces that existed when those checks ran.

Liger validation now lives in the existing component utilities, and FA2/FA4
share their identical input checks. Bucket planning retains one public entry
point with private packing, owner-assignment and storage-layout functions in
the same file. No numerical kernel, scheduler or communication completion
semantics changed.

The full suite ran 1014 tests with 15 skips and no failures on the existing
Python 3.11.10/PyTorch 2.5.1 CPU environment. The skipped CUDA/optional-backend
cases remain unvalidated on real GPUs. Three stale test files were updated to
supply the already-required bucket target and assert the existing optimizer
plan signature; their original numerical/state checks remain intact.

Direct pre/post comparisons passed:

- All 57 stored GPT records match exactly: parameter initialization/paths,
  logits, gradients, RNG and two streamed AdamW steps under retain/recompute,
  across default, alternate and dropout configurations.
- Running 52 existing bucket-planning tests against both implementations
  produced 72 identical layouts/signatures and 28 identical rejections.
- 120 valid old offload configurations migrated to the central block API
  produced identical layout/store metadata. Migration explicitly supplies the
  former FP32 gradient default where applicable. Another 78 existing canonical
  block configurations produced identical results or errors.

Static validation checked 218 Python files, 94 project modules and 243 text
files with zero errors. `git diff --check` passed. Shared/modeling imports remain
independent of training and PyTorch; training metadata/adapters still import
without loading PyTorch. No inference or RL implementation was added.

## Direct module group arguments (2026-12-02)

Communicating components and adapters now consume the existing `GroupSpec`
and native process-group handle directly. Tests preserve explicit WORLD
normalization, subgroup-local rank semantics, exact membership/order, handle
identity and per-phase declaration checks. Added cases distinguish an omitted
adapter handle from an explicitly supplied WORLD handle and reject incomplete
or changed declarations without weakening the pure adapter boundary.

The complete suite ran 1023 tests with 15 skips, one failure and seven errors;
the failure/error cases exactly match the pre-refactor suite. Actual Gloo
subgroup CP, EP empty/uneven routing, two-step EP+CP training and the two-rank
TE numerical substitute all passed. All 57 default/alternate/dropout GPT records
remain exactly equal, including retain/recompute streamed AdamW updates. Static
validation checked 232 Python files and 108 project modules with zero errors;
`git diff --check` passed. Real CUDA validation boundaries remain unchanged.

## FlashAttention-4 and Transformer Engine CP (2026-12-02)

The 25 added tests completed with 23 passes and two real-GPU skips. FA4 CPU
substitutions check the public tuple return contract, QKV layout, causality,
input/parameter gradients, initialization/RNG, deterministic forwarding and
functional meta-parameter injection under retain/recompute. A conditional test
uses the actual FA4 FP16/BF16 kernel on a supported installed CUDA device.

TE wrapper tests check explicit group/stream/backend arguments, lazy loading,
version and precision restrictions, local Tensor guards, parameter schema and
the upstream empty extra-state checkpoint entry. A two-rank Gloo numerical
substitute for TE's public DPA restores DualChunkSwap positions and validates
outputs, input gradients and SUM-reduced parameter gradients against full causal
attention. It exercises `use_components`, all three communication selections,
retain/recompute and two fresh parameter versions injected into a meta blueprint.
The substitute checks wrapper/layout wiring; it does not execute TE's p2p,
all-gather or all-to-all GPU implementations. A conditional two-GPU NCCL test
executes those actual TE paths through the same training adapter.

Completion tests check stream identity/device binding, native-adapter rejection,
current-stream joins, phase failure cleanup and preservation of the original
error. Both CUDA tests were skipped because this macOS CPU environment has no
CUDA devices. No real GPU performance or throughput result is claimed.

All 57 existing default/alternate/dropout GPT baseline records remained exactly
equal, including two streamed AdamW steps under retain/recompute. The complete
suite ran 1018 tests with 15 skips, one failure and seven errors; the failing
cases exactly match the previously verified unchanged baseline below. Static
validation passed for 233 Python files and 109 project modules with zero errors;
`git diff --check` passed. Default attention, native EP/CP and training policies
remain unchanged.

## Scoped component selection decorators (2026-12-02)

All 47 focused GPT, composition, registry and parallel-adapter tests passed on
Python 3.11.10/PyTorch 2.5.1 CPU, including seven new `use_components` tests.
They cover Block/Model selection equivalence, nested precedence, inherited
per-layer choices, explicit partial bindings, capability checks, exception
isolation, shared fresh-module checks, late registration and lazy imports.

Both the unchanged explicit-configuration path and equivalent decorated Block
and Model factories matched all 57 stored baseline records exactly: parameter
initialization/paths, logits, gradients, RNG and two streamed AdamW steps with
retain/recompute, for default, alternate and dropout configurations. Static
checks passed for 228 Python files and 107 project modules, with zero errors;
`git diff --check` passed. The full-suite results below are from the preceding
backend integration; this change used the focused regression suite.

## Optional training kernels and capability metadata (2026-12-02)

The first optional backend batch adds FlashAttention-2, Liger RMSNorm/LayerNorm
and SwiGLU, ScatterMoE, and opt-in native PyTorch RMSNorm. All implementations
register immutable capability metadata; registration and catalogue queries are
tested with PyTorch and optional library imports blocked. Mode tests cover
training/prefill/decode filtering, multi-mode baselines, partial-bound factories,
legacy aliases, and rejection of non-training declarations at the GPT training
adapter boundary. This does not implement inference.

All 40 new tests completed: 36 passed and 4 real-CUDA tests were skipped because
this environment has no CUDA device or these optional GPU libraries. CPU tests
use explicitly substituted PyTorch math for FlashAttention/Liger/ScatterMoE to
check wrapper layouts, routing, initialization/parameter schemas, functional
weight injection, retain/recompute gradients and unsupported input rejection.
They are integration checks, not validation of the external GPU kernels.
The conditional CUDA tests exercise actual upstream forward/backward, including
FlashAttention dropout replay, when run in an appropriate installed environment.

The 57-record default/alternate/dropout GPT comparison remained exactly equal
for initialization, parameter paths, logits, gradients, RNG and two streamed
AdamW steps under retain/recompute. These are synthetic execution checks, not
convergence or throughput evidence.

The final full suite ran 986 tests with 13 skips, 1 failure and 7 errors. Its
failure/error cases exactly match the unchanged `4315889` baseline below; the
four added skips are the explicit optional CUDA tests. Static validation checked
227 Python files and 107 project modules with zero errors; diff whitespace and
77 local documentation links passed. No external GPU backend was installed here.
See [component backends](component_backends.md) for the attribute list, supported
input contracts and separate optional dependency declarations.

## Component package and communication binding refactor (2026-12-02)

Component implementations now share `modeling/gpt/components/`, with a stable
package import entry point. Factory selections accept registered names or direct
callables, including explicitly bound group handles. Communication declarations
remain on the components; the training factory resolves them independently for
each execution unit. The default pure adapter rejects declared collectives.

The same 57-record GPT comparison described below remained exactly equal,
including initialization, parameter paths, logits, gradients, RNG and two-step
retain/recompute AdamW updates. Actual CP subgroup, EP routing and combined
CP/EP training checks also passed through the component factory path. New tests
cover independent per-model/per-layer factory bindings, fresh module ownership,
per-unit group discovery, malformed/mixed declarations and the pure-adapter
guard. The implementations retain their prior CPU-only validation boundary.

After the final directory migration, all 39 relevant GPT/component/parallel
tests passed. The complete suite ran 946 tests with 9 skips, 1 failure and 7
errors, matching exactly the failing cases in the unchanged `4315889` baseline
recorded below. Static checks passed for 221 Python files and 106 project
modules, with zero errors; `git diff --check` and 71 local documentation links
also passed. No CUDA/NCCL or performance claim is added by this refactor.

## EP/CP module validation (2026-12-02)

The 12 new module/adapter/integration tests passed with Python 3.11.10,
PyTorch 2.5.1 and NumPy 1.26.4 on macOS ARM64 CPU. NumPy was added only to the
isolated temporary test environment for PyTorch's distributed object exchange.
Local Gloo communication and shared memory were enabled for these tests.

Actual multiprocess checks cover:

- CP outputs, local input gradients and SUM-reduced parameter gradients against
  dense causal Attention, using a two-member `(1, 2)` subgroup in a three-rank
  world. They also cover global causal positions, meta parameter injection and
  collective rejection of inconsistent input shards.
- EP outputs, input gradients, summed router gradients and local expert gradients
  against a dense MoE, including uneven token counts, empty sources/destinations,
  entirely empty batches and frozen-router/no-input-gradient participation.
  Input shape/dtype disagreement is rejected before dispatch.
- CP+EP composed through the existing TrainingEngine: two AdamW steps match the
  dense reference under retain/recompute crossed with resident/streamed weights.
  Loss, every local backing/owner master, versions and released leases are checked.
- Lazy imports, native group/protocol binding, declaration drift rejection and
  completion-only backend registration. CP requires dropout zero.

The full suite ran 939 tests with 9 skips, 1 failure and 7 errors.
An isolated checkout of the unchanged baseline (`4315889`, 927 tests) reproduced
the identical failing cases under the same environment and permissions: old
tests omit `bucket_target_bytes` and one old checkpoint assertion omits
`optimizer_plan_signature`. The previous OpenMP shared-memory failure no longer
occurs with local IPC enabled. No unrelated tests or training behavior were
changed to remove these baseline failures.

Static checks passed for 218 Python files and 103 project modules, with zero
errors; `git diff --check` passed. CUDA/NCCL, mixed precision, communication
overlap and throughput were not validated. These are native PyTorch reference
implementations, not evidence of an optimized grouped-GEMM or ring-attention
backend. TP/SP, inference and KV cache execution remain unimplemented.

## GPT composition refactor validation (2026-12-02)

The component/block/model factory refactor was compared against an isolated
snapshot of the reference GPT immediately before this change. All 57 captured
records were exactly equal: initialized state dictionaries and key order, RNG
states, logits, parameter gradients, invocation IDs/mappings, and two streamed
AdamW steps under both retain and recompute. The comparison covered default
components, eager attention with RMSNorm/SwiGLU, and nonzero dropout.

All 20 GPT and composition tests passed with Python 3.11.10/PyTorch 2.5.1 on CPU.
New coverage includes heterogeneous layers, whole-block replacement, a custom
model with shared differentiable cross-layer input trained as one invocation,
explicit custom partitions, library adapter hooks and inert communication
contract preservation. Invalid partitions and altered invocation identities,
policies or parameter keys are rejected. Extracting a submodule from a temporary
library-style component does not keep discarded modules alive.

Static architecture checking passed for 208 Python files and 98 project modules;
`git diff --check` passed.
The complete suite ran 927 tests and retained the same baseline 1 failure,
8 errors and 9 skips documented below. No parallel library kernel, distributed
GPT execution, structured-state pipeline boundary, inference or RL was added
or validated by this refactor.

## Reference GPT validation (2026-12-02)

Python 3.11.10 and PyTorch 2.5.1 were used on macOS ARM64 CPU in an isolated
temporary environment. PyTorch was installed there for numerical validation;
the existing Python environments and project dependency declarations were not
changed. All 11 tests in `tests.test_gpt` passed, covering:

- Configuration, registration and imports without PyTorch/training/runtime.
- Causal prefix invariance and SDPA/eager forward and gradient agreement.
- Custom component replacement and RMSNorm/SwiGLU gradients.
- Parameter-path and gradient preservation across the training partition.
- Rejection of buffered, frozen or cross-block tied training parameters.
- Nonzero-dropout gradient and outer RNG agreement for retain/recompute.
- Two AdamW steps against ordinary PyTorch for retain/recompute and
  resident/streamed compute weights.

The complete suite ran 918 tests with 9 skips, 1 failure and 8 errors. An isolated
checkout of the unchanged baseline (`688bd48`, 907 tests) reproduced exactly the
same failing cases: old test calls omit the required `bucket_target_bytes`, an
old checkpoint assertion omits `optimizer_plan_signature`, and the local
multiprocess hierarchy test aborts because OpenMP cannot open shared memory.
These existing failures were not changed as part of the GPT implementation.

Static architecture validation passed for 205 Python files and 97 project
modules; `git diff --check` passed. CUDA, distributed GPT, mixed precision and
inference execution were not validated.

## Shared-layer refactor validation (2026-12-02)

The refactor was checked using an existing Python 3.11.10 interpreter without
installing dependencies. The pre-refactor checkout ran 883 tests successfully
with 93 skips. After migration, `python -B -m unittest discover -s tests` ran
907 tests successfully with the same 93 skips. PyTorch is unavailable in this
interpreter; these results do not establish CPU tensor, CUDA or NCCL numerical
correctness.

The added regressions exercise shared-package imports and execution with both
training and PyTorch imports blocked, weight-only storage descriptions, neutral
CPU communication routes, legacy import and pickle-global resolution, and
architecture-checker enforcement of canonical dependencies. CPU route tests
observe representative selection, local fences, preparation and completion
using transport spies; they do not initialize a distributed backend.

Migrated training block, optimizer and precision contracts, schedule protocols
and functional adapter were also compared by AST to confirm their executable
definitions were preserved.
The storage and communication boundary changes have dedicated regression tests.

`python3 scripts/check_structure.py` passed for 198 Python files and 92 project
modules with zero errors. `git diff --check` passed. This refactor introduces no
inference or RL implementation. The feature notes below describe their original
validation history; the current metadata results above do not imply that the
optional numerical or hardware tests have run.

## Original validation history

In the original sessions below, no PyTorch, CUDA, NCCL, virtual environment or
other dependency was downloaded.
The component-placement update runs metadata-only tests using an existing
Python 3.12 interpreter. Optional tensor tests are skipped because PyTorch is
absent, so CPU tensor arithmetic, CUDA and distributed training remain untested
in this environment. Static validation additionally uses:

```sh
python3 scripts/check_structure.py
```

This standard-library script parses source with AST and compiles it in memory
without executing compiled code. It checks internal module/import-name
resolution, public exports, import cycles, package dependency boundaries,
undefined global references and eager PyTorch imports. It does not import the
framework, run test suites or examples, launch training, or exercise a backend. Documentation and source
inspection accompany these checks.

Static architecture validation establishes source and dependency consistency.
It does not establish tensor correctness, distributed liveness or measured
overlap. The source-only feature notes below record their original implementation
validation; they do not establish numerical execution. Current metadata tests
exercise imports, graph compilation and configuration without a tensor runtime.

Per-block recompute/retain, saved-graph reader lifetimes, independent streamed
weight caches and retained-state admission also have source-only validation.
Their added graph and numerical regression definitions have not been executed.
No claim of CUDA lifetime correctness, numerical equivalence or throughput
improvement follows from their static compilation.

Block phase communication declarations now feed the same joint planner and
metadata preview. Added definitions cover custom groups, phase manifests,
resource policy, missing participants and incompatible replay policies. RNG
isolation and input-version guards have regression definitions for stochastic
backward and mutation. These definitions were not executed, including their
metadata-only cases; no native module-parallel kernel was implemented or tested.
The [engine definitions](../tests/test_block_training_engine.py) also cover the
initial collective setup/error exchange, backend support and executor policy
checks; [preview definitions](../tests/test_block_training_preview.py) inspect
serialized contracts without tensor allocation when run later.

The bucketized ZeRO-1/layout change follows the same boundary: planner coverage,
owner balancing, arena aliases, slot generations, bucket dependencies,
publication and checkpoint regression definitions were added or updated, but
not executed.
Static checks cannot confirm runtime address stability, numerical equivalence,
CUDA buffer lifetimes or any reduction in measured copies or communication time.

The [resource topology](resource_topology.md) change follows the same source-only
boundary. Added definitions cover logical rank permutations and PP peers,
memory domains spanning/splitting physical hosts, bucket-group intersections,
capacity accounting, backend admission and immutable control-plane serialization
([topology](../tests/test_resource_topology.py),
[mesh](../tests/test_topology_mesh.py),
[layout](../tests/test_topology_layout.py),
[backends](../tests/test_shared_memory_backend.py)). These definitions were not
executed. No custom cross-host shared-memory backend was implemented or measured;
declarations do not establish hardware coherence or communication overlap.

Locality/resource extensions also received source-only checks. Definitions
cover splitting accumulation within a coherent domain, contiguous arena targets,
complete-cost selection and unknown-cost fallback, planned endpoint accounting,
strict backend placement admission and initialization first-touch. The
[resource-envelope definitions](../tests/test_topology_resources.py) cover PP/DP,
local pinned transfers, CPU allocation accesses, fused contract preservation,
missing path/capacity rejection and preview integration. None was executed.
No NUMA binding, actual NVLink/IB route, distributed liveness or throughput claim
follows from these static checks; admission capacities remain per executor.

Topology-binding performance definitions additionally guard the no-claim fast
path, inactive kinds, repeated-group analysis reuse, distinct CPU representative
sets and binding-local cache lifetime. These use traversal guards and analysis
call counts rather than timing thresholds. Missing-path/capacity rejection and
transactional failure remain covered. They were not executed; removing repeated
metadata work is not a measured startup or training speedup.

The [offload component policies](cpu_offload.md) now independently select owner
master/state CPU or device placement. `grad` selects CPU FP32 accumulation;
`master_grad` is only its compatibility alias. Device gradients select FP32 or
BF16 storage, with FP32 addition and BF16 rounding after each contribution when
BF16 is selected. Metadata tests cover alias/dependency validation, mixed
component arenas and accounting, bounded transfer slots, update dependencies,
and preview serialization. See the [registry](../tests/test_offload_configuration.py),
[layout](../tests/test_component_layout.py), [update graph](../tests/test_component_updates.py)
and [preview](../tests/test_component_preview.py) tests.

[Component-state numerical tests](../tests/test_component_state.py) cover
independent allocations, CPU/device update routes, authoritative commit gates,
CPU-normalized checkpoints, and native BF16 accumulation without a separate
full-gradient FP32 cast. They require an existing PyTorch installation and were
skipped here. CUDA variants additionally require an existing CUDA device.
BF16 gradient storage changes numerical update semantics and uses BF16 wire
storage for device reduction; it does not promise FP32 collective arithmetic.
Neither metadata validation nor FP32 per-add arithmetic establishes bitwise
equivalence, convergence quality, hardware memory peaks or throughput.

The fused distributed-operation interface also has static-only validation in
this environment. Contract, resource-admission, certification, backend-finalizer
and preview regression definitions are provided. None of these definitions
has been executed here. No native fused implementation is bundled or certified
by the presence of the interface; see [its integration contract](fused_operations.md).

The [reusable schedule](scheduling.md) change also has source-only validation.
New definitions cover action-free graph-analysis reuse and invalidation
([graph cache](../tests/test_graph_plan_cache.py)), incremental readiness and
backend/resource admission ([ready queue](../tests/test_executor_ready_queue.py)),
fresh version/input/loss/event binding and template lifetime
([step bindings](../tests/test_step_bindings.py)), and compatible phase admission
([training cache](../tests/test_training_plan_cache.py)). These definitions have
not been executed. Static checks do not establish a scheduling speedup or
distributed phase-switch liveness.

## Inspection APIs have separate validation meanings

Configuration and plan inspection are implemented APIs, described in
[public interfaces](public_interfaces.md). They were not invoked for this change;
their regression tests were not executed. Reading source
and compiling its syntax is distinct from calling a metadata graph compiler.

When invoked later, the registry validates registered types, ranges, defaults
and constraints. A training candidate without a model/placement description is
`needs_context`; with that description, `valid` means the actual compiled rank
graphs, manifests, replica metadata and conservative staging admission checks
passed. It does not mean a runtime is installed, tensors are correct or a GPU
has sufficient total memory.

An execution preview contains no executable actions. Its stable identifier covers
declared metadata, not kernel equivalence. Effective dependencies and joint
communication order are structural information. Critical-path estimates use
supplied durations and omit contention; default zero durations are not measured
zero cost. Known persistent storage and staging bounds exclude unknown saved
activations, input staging, temporaries, workspace and allocator overhead, so
total peak memory is not certified.

Capability catalogs distinguish implementation status from evidence. Runtime
test references are currently marked `not_run`, and availability is `not_probed`.
Neither capability queries nor candidate previews run hardware probes or tuning
experiments.

## Tests to run later

These are future validation commands, not results of the current static review:

```sh
python3 -m unittest discover -s tests -v
```

The dependency-free suite checks cycles, communication order, lifetimes, resource
accounting, concurrent Python actions, failure propagation, heterogeneous
placement, shared identities, 1F1B liveness, matching peer declarations, global PP
dependencies and profile persistence. Compile-only engine tests use tensor
descriptors, not a numerical torch substitute.

New integration definitions cover PP degrees 1/2/4, fewer microbatches than
stages, mixed residency, repeated parameter keys, windows of 1/2, owner and
nonowner ranks, clipping, whole-graph dependency certification and step-version
signature stability. An optional CPU numerical definition compares all three
residency modes with a serial reference. Their outcomes remain unverified.

Additional definitions cover registry registration/freeze, scalar/constraint
validation, CLI/JSON parsing, capability evidence, inert plan serialization and
stable IDs. Training-preview cases include mixed residency, repeated keys,
complete rank/replica membership, owner-only Muon/AdamW state accounting,
dtype-aware staging bounds and rejection of tensor/runtime initialization.
These definitions have not been run.

Synthetic planner inputs are not measurements. Execution traces record host-
observed intervals; CUDA events/device profilers measure kernel/transfer service
times. The profile database keeps these sources separate.

## Existing PyTorch environment

Run optional CPU/CUDA tests and check:

1. Resident, streamed and mixed modes agree on gradients, optimizer states,
   masters and publications over multiple steps.
2. Microbatch accumulation and repeated parameter uses match ordinary PyTorch
   with identical loss normalization and optimizer formulas.
3. Dropout replay preserves RNG semantics; streamed weights are released between
   forward and backward, including with asynchronous consumers.
4. Clipping counts owner gradients once and nonfinite gradients do not commit.
5. D2H reads and pinned-buffer recycling wait for actual DMA completion.
6. A drained checkpoint restores the same next-step result.

Muon uses explicit EMA momentum, Nesterov interpolation, independent matrix
normalization and Newton–Schulz coefficients. Comparing Muon implementations
requires matching these conventions and shape scaling, not only learning rate.

## Existing distributed environment

The grouped-P2P and single-replica-publication changes have source inspection
and AST/compile validation only in this development environment. Their added
regression definitions have not been executed; no dependency was installed.
In an existing target environment, run the suite before measuring performance.
For these changes specifically, compare PP degrees 2/3/4 with both fewer
microbatches than stages and several steady-state iterations. Device traces
should show paired forward/backward P2P launches and sends preceding the next
warmup/drain receive. Repeat with skewed stage compute times to expose ordering
stalls. Check several optimizer steps against the serial reference.

For each residency policy, compare parameter groups of size one and greater
than one. Single-replica streamed publication should have no publication H2D,
broadcast or D2H; resident publication retains its H2D but has no broadcast or
D2H. Check master/backing/device versions, numerical updates, zero outstanding
leases, bounded memory and drained checkpoint restoration. Global PP commit
and finite/norm collectives remain even when each parameter has one replica.

Begin with two ranks, then validate the intended mesh:

- Owner-only updates and reduce/broadcast agree with a serial reference.
- Dense/Expert DP groups contain exactly the intended replicas; global owner
  ranks and unequal group sizes work.
- Variable-split all-to-all matches a reference permutation, including empty
  partitions; reverse exchange returns expected gradients.
- PP agrees with a serial reference for one microbatch, fewer microbatches than
  stages, and multiple steady steps.
- Integrated PP/DP resident, streamed and mixed stages agree with a serial
  reference at the same global batch and loss scale.
- Preflight rejects mismatched collectives, roots, peers, dtypes and split sizes.
- Alternate admitted phases and microbatch counts across several steps. Exercise
  asymmetric local cache eviction and cached templates from different joint
  certification generations; all ranks must enter the same selection and
  recertification exchanges before training work.
- CUDA peaks stabilize, pinned leases return to zero and completion chains do
  not retain an unbounded history.
- Deployment timeout/process-failure behavior is tested. One rank cannot safely
  recover by retrying a distributed operation independently.

## Prepared execution and cache guards (2026-12-03)

The hot-path changes separate reusable metadata from invocation data and add
the [development guide](development/README.md), linked from the documentation
and package READMEs. Regression coverage lives in `test_adapter_prepared_execution`,
`test_module_forward_effects`, `test_engine_prepared_admission`,
`test_state_prepared_execution`, and `test_runtime_prepared_metadata`.
Final CPU/Gloo validation ran 1,320 tests successfully with 20 CUDA/optional
skips. The in-memory AST/compile and dependency checks passed for 293 Python
files; `git diff --check` also passed. No external kernel library was installed
or vendored for these checks.

The tests prohibit repeated discovery/construction on warm calls, then exercise
invalidation: task/map replacement, module and hook order, tied parameters,
parametrization, RNG declarations, optimizer recipe changes, storage generations,
process-group routes and changed tensor overlap. They also verify numerical
updates, fresh autograd leaves, exception restoration, slot retirement and
custom-backend fallbacks. Generic metadata mappings alone do not certify tensor
storage; cached packed views require a current runtime owner and its live lease.

A CPU main-thread profile used the same four-layer GPT (hidden size 32, vocabulary
64, two microbatches, recompute, resident weights and AdamW), one warmup step and
three measured steps, against the preceding `1003ddc` implementation:

| Repeated operation | Before | After |
| --- | ---: | ---: |
| `Optimizer.plan` | 312 | 0 |
| Task descriptor validation/construction | 654 | 0 |
| Parameter precision resolution | 156 | 0 |
| Full adapter layout validation | 36 | 0 |
| Backend pending-list pruning | 654 | 3 |

The corresponding cheap guards still run. These are call counts, not GPU speedup
claims; the profile does not include worker-thread functions. CPU wall time is
not used as a regression threshold. The warmed-call tests are the durable
acceptance checks. Run with an existing PyTorch environment:

```sh
python -B -m unittest discover -s tests
python3 scripts/check_structure.py
git diff --check
```

CUDA event pooling and pinned CUDA loss-scalar pooling remain separate work:
they require explicit ownership, retirement and memory-budget treatment. This
change caches terminal completion state and avoids CPU loss-scalar copies.
Reference-kernel fusion, dynamic EP/CP routing synchronization and new backend
backward kernels still require target-device traces and numerical validation;
their current-input results cannot be cached as static metadata.

## Attention TP/SP and unified composition validation (2026-12-03)

The native SDPA/MHA TP implementation defaults to sequence parallelism and
leaves MoE experts complete. It uses ordinary `build_gpt` component factories,
with explicit generic execution parts for separate attention/FFN boundaries.
No TP-specific model constructor or SP-specific embedding remains.
Validation used the existing Python 3.11 / PyTorch
2.5.1 CPU environment; Gloo loopback and local IPC required execution outside
the restricted process sandbox. No dependency sources were added to the repo.

- `test_tensor_parallel_attention`: actual `(1, 2)` subgroup in a three-process
  world; SP on/off, bias/no-bias, batch sizes 1/2, dense output/input/parameter
  gradient equivalence, causal masking, meta functional injection and rejection
  of inconsistent distributed inputs/configuration. Explicit fixed `input_spec`
  preparation covers shape/dtype/configuration agreement, local guards and
  destroyed groups. Warm forward/backward and checkpoint recompute execute the
  expected data collectives without metadata all-gather, member rediscovery or
  host metadata extraction. Meta construction and functional injection pass.
- `test_tensor_parallel_gpt`: two-process full GPT position offsets, residuals,
  replica gradients and split execution units using unchanged parameter paths;
  four-process full GPT with
  orthogonal TP `(0,1)/(2,3)` and EP `(0,2)/(1,3)` groups matches dense outputs
  and gradients after the declared replica reductions. This EP recipe uses SP;
  composition does not infer token multiplicity from communication markers.
- `test_execution_parts`: original state-dict/parameter identities, explicit
  aliases and coverage, separate residual output/gradient equivalence, shared
  dropout train/eval and retain/recompute through the training engine, metadata
  and topology guards, and rejection of parent forward/backward hooks that a
  default split would bypass.
- `test_embedding_positions`: unchanged default initialization/dropout,
  caller-supplied offsets or position IDs, unequal local slices and summed table
  gradients, input validation and prepared offset guards. No communicator or
  distributed gradient policy is introduced into embedding math.
- `test_parameter_sharding`: immutable global/local regions, QKV disjoint row
  intervals, alias/coverage checks, store-key mappings, declaration mutation,
  rejection of matrix optimizers on TP shards and incorrect TP/SP replica
  groups at engine initialization and phase registration.

Final full regression: **1385 tests, 21 skips, no failures**, 29.727 seconds.
Static structure validation: 309 Python files, 137 project modules, zero errors.
`git diff --check` passed. The public capability catalog records test references
as `not_run`; this log records the actual execution evidence separately.

NCCL/GPU execution, BF16 performance, communication/compute overlap and NVIDIA GPU
throughput were not tested. The dynamic reference path still validates input
metadata collectively each forward; the prepared path validates it once at
construction. GQA, Gated DeltaNet TP, CP+TP and
distributed full-matrix optimizer execution are outside this initial subset.

## Performance acceptance

Compare end-to-end tokens/s at the same global work and numerical policy.
Inspect exposed stalls on device timelines; measure concurrent whole-node DMA
instead of extrapolating a single GPU's bandwidth. Record CUDA peaks, pinned
memory, CPU DRAM/NUMA pressure, collective tails and stage imbalance, then
calibrate the simulator using these measurements.

A valid graph and passing standard-library suite do not establish numerical
correctness on CUDA or any particular multi-node throughput.
