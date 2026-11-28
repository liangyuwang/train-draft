# Windowed strict-FP32 GDN

This implementation changes execution, not the shared GDN model. It keeps the original recurrent path for short windows and single-token decode, and adds exact chunk-WY forward plus its analytic backward. There is no dense affine prefix-scan implementation, model approximation, state truncation, or low-rank compression.

The GPU kernels have not been compiled or executed on the development Mac. Host finite differences, independent recurrent comparisons, extracted scheduling tests, and CUDA-body host simulations are distinct from GPU validation. Use the installed official FLA tests on the target machine before interpreting speed measurements.

## Window and microchunk are separate

`window_size=M` is the maximum number of hidden-state rows processed through each shared loop before advancing to the next outer window. Each loop owns its true recurrent/short-convolution entrance cache. Inside a window, projections and convolution are prepared for all rows; independent WY microchunks then run together. Completing the loop's output makes the next loop's content-adaptive Q/K/V/gates ready. Carrying all loop caches to the next window preserves causal semantics.

`wy_chunk_size=C` is the local triangular-system size, currently 16, 32, or 64. Increasing M does not create an M-by-M triangular system. `state_stride` counts outer-window checkpoints. Increasing it trades boundary storage for replay of earlier windows; it never detaches BPTT.

`SharedGDN` defaults: M=2048, C=32, recurrence=auto, wy_min_tokens=256. These are initial configurable values, not measured GPU-optimal thresholds. The functional `native_forward` retains `window_size=0` (use legacy `chunk_size`) for compatibility. The automatic choice uses each window's actual length; a short final window may use recurrence even if preceding windows use WY. Singleton decode always uses recurrence, including forced-WY sessions.

All native benchmark variants retain the same session lifecycle. Compare old small-window recurrence against window recurrence to isolate scheduling. Compare window recurrence against window WY with the same M to isolate the algorithm. Cache policy, explicit prewarm, projection precision, and D2D overlap remain independent options. Optional `native_window_auto_policy` and `native_window_auto_prewarm` benchmark variants isolate policy and prewarm separately at the same window; the default `native_window_auto_cache` combines both.

## Algebra implemented

For one head, omit chunk indices, with S in R^(K×V). Let u_i denote the beta-scaled write residual:

```text
u_i = beta_i (v_i - alpha_i S_(i-1)^T k_i)
S_i = alpha_i S_(i-1) + k_i u_i^T
p_i = product(alpha_0 ... alpha_i)
D_ij = product(alpha_(j+1) ... alpha_i), j<=i; D_ii=1
T_ii = 1
T_ij = beta_i D_ij <k_i,k_j>, j<i
T_ij = 0, j>i
```

All rows below are token rows; W is a WY factor, not a model parameter matrix:

```text
T W = diag(beta*p) K
T Z = diag(beta) V
U = Z - W S_entry
S_exit = p_last S_entry + sum_i D_last,i k_i U_i^T
O_i = p_i q_i^T S_entry + sum_j<=i D_ij <q_i,k_j> U_j
```

`prepare_matrix_job` builds pairwise factors independently. `solve_feature_job` performs forward substitution for each key/value feature; it never forms T inverse. CUDA launches these jobs for all ready chunks/heads. A head/value-tile boundary kernel keeps live S and U in shared memory while walking microchunks. Readout jobs then run in parallel across microchunks and output features.

The default strict kernels use full-precision scalar/SIMT dot products, with deterministic owners and no gradient atomics. They implement the WY algorithm but are not a copy of FLA's Tensor Core-tuned kernels. Kernel launch count, global factor traffic, and boundary-pass occupancy still need real GPU profiling. Shell projection/dW GEMMs continue using cuBLAS; `allow_tf32` affects those GEMMs only, never the WY core.

## Analytic backward without token matrix tape

With F_ij = D_ij <q_i,k_j>, E_i = D_last,i k_i, and outgoing state adjoint G:

```text
dU = F^T dO + E G
T^T R = dU
dS_entry = p_last G + sum_i p_i (q_i dO_i^T - beta_i k_i R_i^T)
```

The reverse boundary pass computes R and each microchunk's entrance adjoint. Independent local jobs compute the full q/k/v/beta/p/D VJPs of the implicit equation `T U = beta V - beta p K S_entry`, including both occurrences of K in the Gram matrix, and output/final-state contributions. Reverse product differentiation propagates dP/dD to alpha without division by alpha or cumulative decay, including alpha=0. The unchanged shell then differentiates normalization, convolution, gates, and projections. Initial and terminal recurrent/conv cache gradients remain complete.

CUDA stage boundaries enforce the dependencies between local jobs. `state_product_job` provisionally writes dK=dS_exit*U and reuses dead W-factor storage for S_entry*R; the decay-partial stage consumes these before the final local dK overwrites them. No stage reads another thread's unfinished accumulated gradient. dW uses the existing shared allocation and GEMM beta=1 accumulation across windows/loops.

## Memory and numerical contract

WY stores microchunk boundary S/dS, O(number_of_chunks*H*K*V), plus local pairwise/factor/adjoint arrays, O(M*H*(C+K+V)). It does not allocate M matrices S_t. Some scratch reuse reduces live storage, but pair matrices, projected activations, and boundaries still live in GPU global memory; this is not zero-HBM execution. The saved hidden tape remains `(L+1)*N*D` and sparse outer-window caches remain necessary for exact training.

For M=2048,H=4,K=64,V=96,C=32, the core layout alone is 15,859,712 bytes forward and 30,670,848 bytes for backward in FP32. This excludes shell workspace, hidden/state checkpoint tapes, outputs and weights. These are layout sizes, not measured device traffic. A short recurrent tail can need MORE backward workspace than a full WY window: callers allocate the maximum of full/tail and forward/backward layouts. `planned_workspace_size` rejects overflow before constructing layouts.

The strict WY path uses T (FP32 or FP64) for inputs, products, solves, boundary states and gradients, with no lower-precision casts and no implicit TF32 dot products. The optional compensated BF16x6 local-product path is described below; it does not change state/adjoint/solve precision. The implementation uses local products rather than division by decays; products can still underflow in FP32, and changing reduction order can change rounding. Strict FP32 does not promise bitwise equivalence or a universal 1e-6 error bound. Higher precision is used as a test oracle, not silently substituted for failing GPU cases.

## Validation and real-GPU commands

Build the ABI 8 extension explicitly with existing dependencies:

```bash
python -m shared_gdn_cuda.torch.build --arch 12.0 --force
python -m shared_gdn_cuda.torch.test_wy --report reports/wy_accuracy.json
python -m shared_gdn_cuda.torch.test_accuracy --report reports/attention_accuracy.json
python -m shared_gdn_cuda.torch.test_weight_cache --report reports/cache_accuracy.json
python -m shared_gdn_cuda.torch.benchmark --lengths 128 2048 8192 32768 \
    --window-size 2048 --wy-chunk-size 32 --report reports/wy_speed.json
```

The WY test independently executes native recurrent FP64, native recurrent FP32, native WY FP32, and installed official FLA FP32 with identical FP32-valued input/weights/caches (converted to FP64 for the oracle). It measures output/cache/input/parameter/initial-cache gradients. FLA uses the identical attention shell, not an altered parameter structure. Existing FLA tolerances remain unchanged; a separate, reported FP64-error budget checks that WY has not materially degraded the original FP32 recurrent path. Budget defaults are configurable engineering thresholds, not mathematical guarantees.

Coverage includes C=16/32/64, several M, short/empty/tail inputs, weak/strong forgetting, beta near zero/one, cross-call cache VJP, prefill/decode continuation, 32768-token prefill and 2049-token BPTT. Tests fail rather than install dependencies, switch to CPU, change dtype, or silently relax tolerances.

Host checks (existing compiler and Python standard library only):

```bash
bash shared_gdn_cuda/build.sh cpu
bash shared_gdn_cuda/build.sh wy-gradcheck
bash shared_gdn_cuda/build.sh workspace-check
python3 shared_gdn_cuda/verify.py --recurrence wy --wy-chunk-size 32 \
    --report shared_gdn_cuda/results/verification_wy_cpu.json
python3 tests/check_binding_schedule.py
python3 tests/check_wy_cuda_schedule.py
```

The host CUDA-body simulation tests indexing and synchronization dependencies of extracted kernel bodies using host adapters. It is not nvcc compilation, GPU racecheck, or GPU numerical validation. For real profiling, see `torch/PROFILE.txt`; separate local WY stages from forward/reverse boundary passes. A coarse affine scan should only be considered after those boundary passes are measured to dominate end-to-end time.

## Benchmark gate versus strict accuracy suites

`torch.benchmark` now collects all native/FLA/FP64 diagnostics before gating. Its
default `--accuracy-gate fp64` requires native output, cache, gradients and decode
continuation to meet independently configurable FP64 budgets; a finite FLA
agreement tail remains visible but need not stop timing. `--accuracy-gate both`
also requires the original native-versus-FLA elementwise agreement. The numeric
default tolerances are unchanged; no length-dependent relaxation is applied.
Invalid shape/device/nonfinite data always blocks timing. An FLA baseline that
fails its FP64 budget is timed diagnostically with `speedup_vs_fla=null`.

Use `--atol/--rtol/--grad-atol/--grad-rtol` for FLA agreement and the corresponding
`--fp64-*` flags for the independent oracle budget. Oracle inputs and cotangents
are promoted from the exact same FP32 fixture values; FP64 is never a timed
competitor. Oracle results are released before timing. The oracle is native
recurrence, so FLA disagreement still needs semantic review. This benchmark fix
does not change `test_wy` or the strict FLA accuracy suites' acceptance rules.

Batch execution preserves this WY math. The full-module API accepts [B,T,D]
and cache [L,B,S]; each active batch group has an independent WY scratch
partition per sample, with B folded only into the projection GEMM rows and
CUDA task grids. batch_tile bounds active samples; window_size still bounds
each sample's token window. Parameter gradients sum into the shared buffer.
For batch tests, timing units and remaining GPU validation, see the root README.

Mixed precision preserves FP32 WY factors, triangular solves, boundary states,
state contractions and adjoints. BF16 is used for module weights/loop hidden
storage and optionally the projection GEMM operands; it does not select a
BF16 WY solve or state dot. BF16 projection outputs remain FP32 before the
core. See root README for exact rounding boundaries and FLA baseline differences.


The optional ABI 8 `wy_precision=bf16x6` path implements real WMMA for local
Gram/QK, output products and backward pair dots. It retains the equations above,
with three-component BF16 operands and six products accumulated in FP32.
State/adjoint propagation, state contractions and triangular solves stay on the
strict path. See README for precise coverage, independent reduction options,
unchanged accuracy gates, GPU commands and current validation limitations.

## Measured startup plans

ABI 8 exposes boundary `wy_value_tile` (0 or 1/2/4/8/16/32),
`wy_tensor_warps` (1/2/4), and nonmatrix `param_grad_rows` (128/256/512).
Explicit boundary tiles are checked against shared-memory capacity before any
WY kernel launch. Two/four-warp Tensor Core CTAs cover 16x32/16x64 outputs and
share the A decomposition within each K tile; different products still launch
separately. Exceptional operands retain strict per-output-tile fallback.

`torch/autotune.py` measures existing compiled variants on isolated tensors and
freezes one plan through training forward/replay/backward. It includes strict
SIMT candidates, never changes projection precision, and rejects accuracy or
capacity failures under unchanged benchmark budgets. Calibration is explicit;
`recurrence=auto` alone remains a fixed threshold. See root README for workload
keys, cache revalidation, memory scope, commands and unverified GPU limits.

The optional `parallel_shell` path is outside the WY recurrence: FP32 warp
reductions replace serial feature loops in shell normalization/gating and their
VJPs. It changes the reduction order, not formulas, state or hidden-storage
rounding points, and allocates no new global workspace. It is off by default
and is independently accuracy-gated during startup tuning. The training plan
also retains any selected checkpoint stride for its complete replay/backward.
