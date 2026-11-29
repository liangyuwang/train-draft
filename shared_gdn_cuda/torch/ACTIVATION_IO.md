# Native activation IO changes and validation

Training still stores BF16/FP32 hidden boundaries for every loop in a device
`tape`; backward still reconstructs internal workspaces. This change does not
claim SRAM residency, physical DRAM traffic reduction, or a measured speedup.

The final loop now writes directly into its output/tape destination whenever
its dense backend layout matches the destination: a single batch row, or a
whole-sequence window. It skips the former scratch-to-tape D2D copy. Packed
multi-row windows retain the pitched copy because their full-sequence batch
stride differs. The behavior is identical for `overlap=False` and `True`.
For eligible training layouts this removes `B*N*D*element_size` copy payload
per forward, not all per-loop checkpoints. A one-loop contiguous execution
also allocates no hidden ping-pong scratch; two loops need one slot. Existing
session scratch can remain allocated when reused across differently sized calls.

The source-slot wait is skipped only when that kernel writes the separate final
destination. Every later scratch overwrite still waits for that slot's pending
checkpoint; final transfers are joined to the caller stream as before.

`WeightCacheSession.stats()` now includes `activation_io_schema=1` and cumulative
logical binding counters: hidden checkpoint/prefetch calls and payload bytes,
direct-final output calls/bytes, initial hidden and state checkpoint payload,
module recomputation calls, and sparse state replay calls. Device capabilities are
also reported separately as `device_l2_capacity_bytes`,
`device_persisting_l2_max_bytes`, and `device_access_policy_max_window_bytes`;
these are not the chosen cache budget or a residency guarantee. Counters are host
bookkeeping of enqueued work. A D2D payload byte may cause a cached source read
and destination write; these counters are **not DRAM counters**, copy duration,
or proof of transfer/compute overlap. Use before/after differences for one phase.

The arithmetic API is unchanged (binding ABI 10), but rebuild the extension with
the existing local toolchain before testing. A missing counter schema explicitly
rejects a stale extension in the focused regression:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.build --arch 10.0 --force
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.test_activation_io \
  --report reports/activation_io_accuracy.json
```

Use the architecture of the actual GPU; the command above is the SM100 example,
not the RTX5090 target (SM120). No command installs missing packages. Existing
batch/mixed/FLA tests remain required mathematical checks; the focused regression
checks counter values, output/state, and input/shared-weight/initial-state VJPs
for overlap off/on, packed windows/tails, batch groups, one-loop and multi-loop.

Host-only routing/lifetime regression, using the existing C++ compiler:

```bash
bash shared_gdn_cuda/build.sh activation-io-check
```

It compares the optimized route with the former copied-output route over 1,620
schedules. Deferred copies read their source only when waited on, so premature
scratch reuse corrupts the test instead of being hidden by synchronous mocks.
Address canaries and byte-accounting overflow checks are included. This model
cannot validate CUDA stream concurrency or the PyTorch extension build.
