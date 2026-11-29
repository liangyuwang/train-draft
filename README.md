# train-draft：共享权重 GDN CUDA 实验

`dev-shared-attn` 提供完整 hidden-state GDN 模块的 CUDA C++/PyTorch 实现，以及**实际调用官方 FLA**的同权重、同输入精度和速度对比。所有 loops 使用同一个 `model.weight`；不是只接收 Q/K/V 的核心算子演示。目标 RTX 5090 / SM120，也可为 H100/H200 的 SM90、B200 的 SM100 编译。

本机只有 Apple Silicon C++/Python 环境。CPU 数学、状态布局和容量规划已验证；CUDA 编译、PyTorch/FLA 集成、GPU 精度和速度尚未验证。实际检查记录见 `reports/local_validation.json`。构建和测试不自动安装任何依赖。

## 本轮：精度归因、稳定调优和固定配置实验

新增显式的 [`fla_distribution` 精度政策](shared_gdn_cuda/torch/ACCURACY_POLICY.md)：按每个张量和参数组比较原预算归一化后的 RMS、分位数和极值；保留原 strict 与逐元素 FLA 判定及失败坐标。默认仍 strict，没有提高 atol/rtol，也不承诺新政策一定能接受现有 BF16 候选。

[梯度诊断](shared_gdn_cuda/torch/GRADIENT_DIAGNOSTICS.md)直接读取扩展返回的 raw FP32 dW，检查最终 BF16 leaf 转换，分别对照官方 FLA、FP64 oracle 和独立投影舍入实验。[稳定 autotune](shared_gdn_cuda/torch/AUTOTUNE_STABILITY.md)增加均衡次序的候选复测、成对比较和持平保留原计划；明确训练目标是完整 forward+backward。缓存 schema 升至 6，旧计划重新调优。

[固定配置矩阵](shared_gdn_cuda/torch/EXPERIMENT_MATRIX.md)新增 D512/1024/2048、B1/8、loops1/4/16 的 base/overlap 对照，以及单独的 2/4 warps 对照，不依赖 autotune 选出计划。速度、显存及实际 Nsight DRAM/L2、搬运/计算重叠分别记录，缺采集或失败不算完成。

```bash
# 先诊断一个可控尺寸，完整主组及 B8 命令见梯度文档
python3 -m shared_gdn_cuda.torch.diagnose_gradients \
  --length 256 --windows 128 --loops 1 --seeds 2027 \
  --variants native_window_wy_core_reference --report reports/grad_smoke.json
# 不依赖 autotune 的固定计划；plan 不需要 GPU/torch
python3 -m shared_gdn_cuda.torch.experiment_matrix plan --preset fixed \
  --accuracy-policy fla_distribution --output-dir reports/matrix_fixed
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset fixed \
  --accuracy-policy fla_distribution --output-dir reports/matrix_fixed
# 以 matrix.json 里的实际 CASE_ID 选择一次有界采集
python3 -m shared_gdn_cuda.torch.experiment_matrix collect \
  --output-dir reports/matrix_fixed --case-id CASE_ID \
  --profile-phases forward_backward --profile-tools nsys ncu
```

本轮只修改 Python 判定、调优、诊断与实验组织，没有修改 CUDA/GDN 数学。GPU 需使用包含此前 activation IO 更新的 ABI 10 扩展；本轮未改变扩展接口。未安装依赖，本机无法验证 CUDA 数值或性能。

## 模型尺寸、激活 IO 与缓存对照

新增[分阶段实验矩阵](shared_gdn_cuda/torch/EXPERIMENT_MATRIX.md)，覆盖 D=128/512/1024/2048、可选 D=4096，B=1/8、loops=1/4/16、head 配置、长上下文、窗口及状态检查点间隔。BF16 为主，FP32 作控制。每项独立进程、保存原始失败和容量下界，不自动缩小问题、不放宽容差。默认只生成计划：

```bash
python3 -m shared_gdn_cuda.torch.experiment_matrix plan --preset primary \
  --output-dir reports/size_io_primary
# GPU 上先重建扩展，然后用小组检查新执行路径
python3 -m shared_gdn_cuda.torch.test_activation_io --report reports/activation_io.json
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset smoke \
  --output-dir reports/size_io_smoke
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset primary \
  --output-dir reports/size_io_primary
```

严格预算默认保留；如采用此前约定的 FLA 相近精度策略，须显式传 `--accuracy-policy fla_comparable`，报告同时保留 strict 结果。失败、OOM、未采集的 profiler 数据均不会被标成实验完成。

实现同步改进了[激活保存与缓冲复用](shared_gdn_cuda/torch/ACTIVATION_IO.md)：连续布局的最后一轮直接写输出/tape，减少一次拷贝；单轮及两轮减少 hidden scratch。训练 autotune 增加 overlap 实测候选和 C64＋直接 BF16 核心的联合候选。state/累计梯度仍为 FP32，未改变 GDN 数学；当前活跃工作区仍有 global memory 分配，没有宣称全模块片上驻留。

矩阵中的 overlap/cache/prewarm 对照只调优一次，固定窗口/状态间隔，保持同一 kernel 计划后仅切一个开关。速度与显存由普通 benchmark 测量；[独立 Nsight 采集](shared_gdn_cuda/torch/NATIVE_PROFILE.md)重放报告中的配置，分别记录 DRAM/L2 counters、D2D payload 和实际计算/搬运重叠。逻辑字节与硬件访存分开报告，profiler 耗时不充当正常延迟。

## 同一官方 FLA 核心的调度隔离实验

独立实验不使用原生扩展，无需 rebuild。三组使用同一官方 FLA BF16 核心和同一份共享权重：`loop_major`、同窗口粒度的 `loop_major_windowed`、`window_major`。主实验为 **N=8192、W=2048、loops=1/4/16**；N=2048 单窗口只作退化对照。

本版修复旧实验的 BF16 局部 dW 舍入和 BF16 跨窗口/loop 累加：**三组及参考统一 BF16 forward、FP32 局部 dW 与共享累加**。state/dstate 仍为 FP32；官方 FLA 核心和 GDN 数学不变。FP32 master 的额外存储及旧 PyTorch 的显式 FP32 GEMM fallback 均写入报告，容差未放宽。

```bash
python3 -m shared_gdn_cuda.torch.test_fla_schedule_gradients \
  --length 8192 --window-size 2048 --loops 1 4 16 --batch-sizes 1 8 \
  --report reports/fla_schedule_gradients.json
python3 -m shared_gdn_cuda.torch.benchmark_fla_schedule \
  --loops 1 4 16 --batch-sizes 1 8 --lengths 8192 2048 \
  --window-sizes 2048 --checkpoint-modes none module --gradient-policy fp32 \
  --warmup 3 --repeats 10 --report reports/fla_schedule.json
python3 -m shared_gdn_cuda.torch.fla_schedule_traffic collect-sweep \
  --benchmark-report reports/fla_schedule.json --output-dir reports/fla_schedule_traffic \
  --require-primary
```

[梯度修复、验证与结果解释](shared_gdn_cuda/torch/FLA_SCHEDULE_EXPERIMENT.md)；[Nsight 流量采集](shared_gdn_cuda/torch/FLA_SCHEDULE_PROFILE.md)。分别检查投影的 FP64 点积参考、FLA 状态边界 VJP 和完整模型；记录 prefill/backward/完整训练时间、显存及独立测得的 DRAM/L2。缺失或失败的多窗口项会显示 incomplete，不能由单窗口对照替代。本机无 GPU/torch/FLA，真实验收仍待 GPU 执行。

## BF16 吞吐路径与 FLA 相近精度策略（ABI 10）

当前目标是**在与官方 FLA 相近的精度下选择最快方案**，额外精度不再是所有候选必须承担的成本。GDN 数学和模型结构不变；直接 BF16 路径改变矩阵乘积的舍入行为，不保证与 FP32 或 FLA 逐位相同。

| 选项 | 用途 |
|---|---|
| `wy_precision="fp32" / "bf16x6" / "bf16"` | 局部 KK/QK、输出和反向 pair dots：SIMT、六乘积补偿、单乘积直接 BF16 |
| `wy_core_precision="bf16x6" / "bf16"` | 独立控制启用的 backward/boundary Tensor Core 点积 |
| `wy_tensor_backward=True` | state/local gradient 的批量乘积 |
| `wy_tensor_boundary=True` | 因果 chunk 边界乘积；固定 16 个 value 列，仍需实机调优 |

直接路径每个 contraction tile 使用一份 BF16 操作数和一次 MMA，累加为 FP32；不执行三分量拆分或六次 MMA。它与补偿路径是不同的编译期特化。live state/dstate、state checkpoint、三角求解、衰减和同次 backward 的共享 dW 累计仍为 FP32。没有新增全序列 BF16 打包副本；打包仅占有界 shared memory。异常操作数范围保留 FP32 fallback。所有 TC 选项关闭时，原严格路径保持原样；单 token decode 仍走递推。

`accuracy_policy="strict"` 保留原精度门。显式指定 `"fla_comparable"` 后，autotune 在同权重、同输入、同上游梯度下调用**实际安装的官方 FLA**和原 FP64 递推参考。逐元素使用：

```text
native_error <= max(original_atol + original_rtol * abs(FP64_reference),
                    1.10 * abs(FLA - FP64_reference))
```

同时检查每个输出/cache/梯度张量、以及每个参数梯度切片的 RMSE；一处 FLA 大误差不能扩大其它位置的预算。这是固定版本的工程比较策略，10% 是显式比较余量，不是理论误差保证。原 strict native/FLA 检查及失败位置均保留在报告里；通过新策略不会被标成原严格门通过。非有限/缺失参考直接拒绝。完整模型的 BF16 量化边界仍与 FLA 有差别，必须用这些实测结果评估精度。

调优默认最多 56 个候选，包含直接、补偿和 SIMT 路径，分别优化 prefill、训练和 decode。在通过相应精度及容量门的候选中，经独立复测和稳定性规则选择计划；保留原配置作为候选，不强制启用任何 TC 路径。Schema 6 的缓存包含精度策略及 FLA 源码/运行环境信息，命中后仍重新校验当前输入。单次校准不代表所有训练数据均通过。

```bash
# GPU 上重建；5090 用 12.0，B200 用 10.0，H100/H200 用 9.0
python -m shared_gdn_cuda.torch.build --arch 12.0 --force

# 独立检查各直接 BF16 核心路径、batch/tail/长上下文/VJP/decode
python -m shared_gdn_cuda.torch.test_wy_core \
  --dtype bfloat16 --precision direct --accuracy-policy fla_comparable \
  --report reports/wy_direct_bf16_accuracy.json

# 原逐元素政策的独立对照；分布政策见上方新工作流
python -m shared_gdn_cuda.torch.benchmark \
  --dtype bfloat16 --matmul-precision bf16 --accuracy-policy fla_comparable \
  --lengths 2048 8192 --batch-sizes 1 8 \
  --variants native_window_autotuned --warmup 3 --repeats 10 \
  --report reports/bf16_throughput.json
```

报告分别提供原 strict 资格与 `policy_speedup_vs_fla`，并记录实际选路计数；计数说明软件选路，实际 MMA 指令与瓶颈须由 profiler 确认。若某个固定候选未通过新策略，测试会如实失败；调优会拒绝该候选。本机已做 host kernel-body/量化参考、调度及 policy 检查，**没有 CUDA 编译、GPU FLA 精度或速度验证**，不承诺直接 BF16 一定胜过补偿/SIMT/FLA。

## 数学合同与官方基线

核心对齐 `fla.ops.gated_delta_rule`：Q/K `[B,T,H,K]`、V `[B,T,H,V]`、已激活的 beta 与 log-decay g `[B,T,H]`、key-major 状态 `[B,H,K,V]`。Q/K 原样传入算子，`use_qk_l2norm_in_kernel=False`，无 input gate、负特征值 gate、GVA 或 packed sequences：

```text
D_t = exp(g_t) * S_(t-1)
e_t = v_t - k_t^T D_t
S_t = D_t + beta_t * k_t * e_t^T
o_t = scale * q_t^T S_t
```

完整模块保留 pre-RMSNorm → QKV 投影 → causal shortconv+SiLU → Q/K L2 → GDN → 输出 RMSNorm/SiLU gate/O projection → residual。所有 loops 共享权重，各轮拥有独立 recurrent/conv cache。分块不重置状态，不截断 BPTT；完整历史可改变每一轮的 Q/K/门控。没有修改模型结构、添加 RoPE 或近似历史补偿。

外围模型保留 NVlabs 参数合同（包括 beta bias）；当前 FLA 完整层的对应投影没有该 bias，因此完整模块的标准基线是“**官方 FLA GDN 算子 + 相同外围计算**”，不声称直接等于未经修改的 `fla.layers.GatedDeltaNet`。核心另有直接算子对照（独立 `rule` API 目前仍限 FP32/FP64；BF16 在完整 hidden-state 模块路径实现）。本实现同时保留直接递推和严格 FP32 chunk-WY；实数数学相同，浮点归约次序不同。

报告记录实际安装的 FLA 版本、源码 hash、可获得的 Git SHA、算子签名和精度策略。`shared_gdn/` 标准库参考及冻结 fixture 只用于本机数学排错，不充当 FLA 速度基线。

## GPU 构建与验收

使用已安装的 CUDA Toolkit、兼容的 CUDA PyTorch、setuptools 和官方 [FLA](https://github.com/fla-org/flash-linear-attention)。RTX 5090 需要支持 SM120 的工具链（CUDA 12.8 起）；不执行 pip，不需要 ninja。旧扩展需要重编译，本版 binding ABI 为 10。构建追踪头文件依赖，`--force` 可显式强制重编译。

```bash
python -m shared_gdn_cuda.torch.build --arch 12.0 --force
# H100/H200: --arch 9.0；B200: --arch 10.0

python -m shared_gdn_cuda.torch.test_rule --report reports/rule_accuracy.json
python -m shared_gdn_cuda.torch.test_accuracy --report reports/attention_accuracy.json
python -m shared_gdn_cuda.torch.test_weight_cache --report reports/cache_accuracy.json
python -m shared_gdn_cuda.torch.test_wy --report reports/wy_accuracy.json
python -m shared_gdn_cuda.torch.test_batch --report reports/batch_accuracy.json
python -m shared_gdn_cuda.torch.test_mixed_precision --report reports/mixed_precision_accuracy.json
python -m shared_gdn_cuda.torch.benchmark --report reports/attention_speed.json

# 显式启用 TF32，并再次做精度对照；不自动放宽容差
python -m shared_gdn_cuda.torch.test_weight_cache --allow-tf32 --report reports/cache_tf32_accuracy.json
python -m shared_gdn_cuda.torch.benchmark --allow-tf32 --report reports/attention_tf32_speed.json
```

主对比为 FP32。默认 cuBLAS 使用 `CUBLAS_COMPUTE_32F_PEDANTIC`，`allow_tf32=True` 才请求 Tensor Core 可用的 TF32 路径；实际是否选择 Tensor Core 需要 profiler 确认。TF32 对比同时设置 PyTorch 外围 GEMM 的 TF32 策略，但 FLA Triton 内部 dot/solve 精度由其实现决定。没有逐位一致承诺。原生 FP64 可作数学排错；BF16 使用独立的存储与计算精度策略，见下节。

精度测试覆盖共享参数梯度、非零初末状态梯度、切分透明、跨调用反向、prefill/decode 续接、长上下文，以及独立缓存/计算开关、权重更新后的重新预热、会话与 stream 生命周期。缺依赖写 `unavailable` 并以 2 退出；计算/数值失败以 1 退出。不会安装包、退回 CPU、detach 状态梯度或静默放宽容差。FLA fused-recurrent 用于推理 decode，反向对照使用 chunk 算子。

## BF16 存储与投影计算精度

`SharedGDN(..., dtype=torch.bfloat16, matmul_precision="auto")` 接收 BF16 hidden state 和 BF16 共享权重，返回 BF16 输出。训练 hidden tape、loop 间 hidden 和 dx 也使用 BF16。每轮 recurrent **和卷积** cache、checkpoint、replay state/dstate 保持 FP32，`cache_shape` 不变，`cache_dtype(x.dtype)` 给出对应 cache dtype。默认初始 cache 自动创建为 FP32；传入 BF16 cache 会报错。

默认路径中，内部 QKV 投影输出、归一化/卷积/门控、Q/K/V、WY 因子/边界/三角求解/状态点积仍保持 FP32。ABI 9 的可选 compensated Tensor Core 核心保留这些数组的 FP32 存储，仅在 shared memory 中分解矩阵操作数，见下方独立核心路径。这里只降低 loop activation 存储与投影 dot 精度，不声称所有临时激活都缩成 BF16。FP32 recurrent state 的优势不只在最终 cache：高精度边界状态和 state contraction/replay 同样需要保留。FLA 自身已有 FP32 活跃状态及最终 cache，其 BF16 chunk 中仍有输入 dtype 的边界存储和状态点积转换；来源见 [FLA chunk state](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py)。新的 BF16 精度优势必须重新实测，不能从旧 FP32 结果直接推断。

| 存储 dtype | `matmul_precision` | 投影、输入梯度和矩阵 dW 的计算 |
| --- | --- | --- |
| FP32 | `auto` / `fp32` | cuBLAS strict FP32 |
| FP32 | `tf32` | FP32 存储，cuBLAS FAST_TF32 |
| FP32 | `bf16` | FP32 存储，cuBLAS FAST_16BF 自动下转换 |
| BF16 | `auto` / `bf16` | 真正 BF16 A/B，FP32 C/累加 |
| BF16 | `fp32` / `tf32` | 每次提升一个矩阵及窗口操作数后计算；含额外转换和工作区 |

BF16 存储模式中，normalized/mixed 投影操作数先按 BF16 舍入；FP32 输出保留到 norm/conv/state 阶段，末端 residual 加法之后才写 BF16 loop 输出。BF16 dot 的投影反向会将 GEMM 上游操作数转为 BF16，FP32/TF32 模式则保留 FP32 上游。没有完整持久 FP32 权重副本；FP32/TF32 模式提升一块矩阵的额外空间必须计入容量。上述模式只控制投影 GEMM，**不会降低 WY/state 计算精度**。FP64 验证路径始终 FP64。`allow_tf32=True` 保留为旧 FP32 开关；BF16 请使用明确的 `matmul_precision`，冲突配置会拒绝。

同一个 backward 调用里的所有 loops、窗口和 batch group 仍累加到一份 **FP32 dW**。返回 BF16 参数叶子时只转换一次，所以 `model.weight.grad` 是 BF16；跨多次独立 backward 的 `.grad` 累加遵循 PyTorch 叶子 dtype。这一版没有 FP32 optimizer master-weight 管理，也没有自动 autocast。

```python
model = SharedGDN(cfg, device="cuda", dtype=torch.bfloat16,
                  matmul_precision="bf16", window_size=2048, batch_tile=0)
x = torch.randn(16, 2048, cfg.dim, device="cuda", dtype=torch.bfloat16,
                requires_grad=True)
with model.weight_cache():
    y, cache = model(x)  # y BF16；cache FP32
    y.float().square().mean().backward()
```

FLA BF16 基线实际调用 BF16 linear、BF16 Q/K/V GDN 算子，并保留 FP32 scalar/norm/conv/cache；其 projection output 和 readout 也会按 BF16 舍入。native 的这些内部数组保留 FP32，因此两者是相同模型数学、相同存储值下的不同舍入策略，不是相同内部精度。报告明确记录这一点；PyTorch TF32 开关不能控制 FLA Triton 内部每个 dot/solve。

```bash
# 主 BF16 测试与端到端速度；必须先用现有依赖重编译 ABI 10
python -m shared_gdn_cuda.torch.test_mixed_precision
python -m shared_gdn_cuda.torch.benchmark --dtype bfloat16 --matmul-precision bf16 \
    --batch-sizes 1 16 --lengths 128 2048 8192 --report reports/bf16_speed.json
# 存储不变，仅切换投影策略，便于分开看计算与存储收益
python -m shared_gdn_cuda.torch.benchmark --dtype float32 --matmul-precision bf16 \
    --lengths 2048 8192 --report reports/fp32_storage_bf16_dot.json
python -m shared_gdn_cuda.torch.benchmark --dtype float32 --matmul-precision tf32 \
    --lengths 2048 8192 --report reports/tf32_speed.json
```

FP32 容差保持原值。benchmark 的 BF16 预算由 `--bf16-atol/--bf16-rtol`、`--bf16-grad-*` 及独立的 `--bf16-fp64-*` 控制，是显式工程阈值，不是精度保证；`test_mixed_precision --help` 列出独立的测试预算。两个入口都记录实际误差、越界尾部、FP64 oracle 和官方 FLA 对照，不能用通过宽松容差证明精度优势。新测试同时检查 cache 保留非 BF16 可表示的 FP32 位、共享梯度、跨调用 VJP、batch/decode 和长上下文。

BF16 GEMM 的类型合同见 [cuBLAS GemmEx](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex)。实际 Tensor Core 使用率、额外 packing 开销和相对 FLA 的提速仍需 GPU profiling；本地没有 CUDA 编译或 GPU 数值/性能结果。

## 完整模块与跨调用复用

```python
import torch
from shared_gdn_cuda.torch.module import Config, SharedGDN

cfg = Config(dim=128, heads=2, key_dim=64, value_dim=96, loops=4)
model = SharedGDN(cfg, device="cuda", dtype=torch.float32,
                  window_size=2048, wy_chunk_size=32,
                  recurrence="auto", state_stride=2)
x = torch.randn(256, cfg.dim, device="cuda", requires_grad=True)

# scope 覆盖 backward：共享 stream、cuBLAS handle、scratch 和权重缓存策略
with model.weight_cache() as scope:
    y, cache = model(x)
    y.square().mean().backward()
    print(scope.stats())
# model.weight.grad 是所有 loops 的累计梯度

with model.weight_cache(), torch.no_grad():
    y, cache = model(x.detach())
    for _ in range(8):
        token = torch.randn(1, cfg.dim, device="cuda")
        y, cache = model.decode(token, cache)
```

`SharedGDN` 默认启用 cache policy 和显式 prewarm。函数 `native_forward` 默认关闭二者，便于建立基线；也可显式使用 `WeightCacheSession(params, **options)`。省略的函数后端选项继承 session 设置。训练输出和检查点由各自 autograd 图持有，不复用为下一次调用的 scratch。

会话绑定参数 allocation、dtype、device 和创建时的 PyTorch current stream。作用域须包含 backward；关闭后再反向会报错。正常 optimizer 原地更新通过张量 version 检测，下次使用重新预热；不要用绕过 version 的 `.data` 修改。无 version 的 inference tensor 每次调用都预热。更新权重后历史 cache 不再对应新模型，需要重新 prefill。

会话内正常调用不做入口/出口 host synchronize；通过 events 将 copy stream 接回 compute stream。退出时同步并恢复旧 L2 policy/set-aside。临时单次调用仍有销毁同步成本。当前不支持一个会话并发使用、跨 stream 调度、CUDA Graph capture、autocast 或高阶反向。完整模块支持 `[T,D]` 和 `[B,T,D]`；显式 B=1 通过无复制视图沿用旧路径。

## 完整模块 batch

输入 `[B,T,D]` 对应输出 `[B,T,D]`，cache 为 `[L,B,S]`；`cache_shape(cfg, batch_size=B)` 给出实际形状。S 仍是原来的每轮 flat cache：recurrent `[H,K,V]` 加 Q/K/V 的原始投影卷积历史。旧 `[T,D]` / `[L,S]` API 保留，decode 使用 `[B,1,D]`，不把 `[B,D]` 隐式解释为批量 decode。B=0 或 T=0 返回恒等空输出和原 cache，参数梯度为零。

只支持等长 dense batch。样本之间没有注意力或状态交互；当前没有 lengths、padding mask、ragged/packed sequence 或 continuous batching 调度。零填充仍会被当作真实 token 处理，不能用它冻结已结束样本的 cache。

投影、输出和矩阵梯度的 GEMM 合并 `B_tile*T_window` 行，所有样本共用一份权重和累计 dW；卷积与递推沿各自序列执行。直接递推使用 `B_tile*heads` 个 CTA，WY 的局部任务和边界传播也增加 batch 轴。没有在 Python 中逐样本调用来代替原生 batch，也不把 B 拼接到时间轴。共享参数梯度按所有样本、窗口和 loops **求和**，loss 的平均仍由调用方决定。

`batch_tile=0`（默认）一次执行全部 B；正值限制同时活跃的样本数，按 batch group→window→loop 调度。例如 `SharedGDN(..., batch_tile=4)` 将 B=16 分为四组，减少局部工作区，但可能牺牲吞吐。它是执行选项，不改变权重、cache 或计算数学，不保证相同浮点归约顺序。`window_size` 独立限制时间方向工作区；两者都不会缩小完整输出及训练 tape 的必要存储。`auto` 目前仍按每条序列的窗口长度分流，尚无实测校准的 batch-aware 阈值。

```python
model = SharedGDN(cfg, device="cuda", dtype=torch.float32,
                  batch_tile=0, window_size=2048, recurrence="auto")
x = torch.randn(16, 2048, cfg.dim, device="cuda", requires_grad=True)
with model.weight_cache():
    y, cache = model(x)
    y.square().mean().backward()
# 参数数量不随 batch 改变；cache 中每个样本、每个 loop 的状态独立。
with model.weight_cache(), torch.no_grad():
    _, cache = model(x.detach())
    token = torch.randn(16, 1, cfg.dim, device="cuda")
    y, cache = model.decode(token, cache)
```

`test_batch` 检查 FP32 native batch、逐样本 native、同值 FP64 oracle 和真实 batched 官方 FLA，包含 B=1/2/5/16、batch/window 尾部、共享 dW、只对输出/末状态求导、跨调用 VJP、decode、样本重排/隔离及长上下文。官方 FLA 对照使用真实 B 轴，flat cache 打包/解包也计入端到端测速。单独的 serial control 与 `native_window_recurrent` 使用相同外层窗口和计算选项，只把当前分支原递推模块逐样本运行，不声称运行了 `d5e82e` 的旧二进制。

```bash
python -m shared_gdn_cuda.torch.benchmark --batch-sizes 1 16 32 \
    --lengths 128 2048 --batch-tile 0 \
    --variants native_batch_serial native_window_recurrent native_window_wy native_window_auto \
    --report reports/batch_speed.json
# 单独测长上下文并限制活跃 batch，避免把工作区容量与算法速度混淆
python -m shared_gdn_cuda.torch.benchmark --batch-sizes 1 4 \
    --lengths 32768 --batch-tile 2 --phases prefill decode \
    --variants native_window_recurrent native_window_wy native_window_auto \
    --report reports/batch_long_speed.json
```

报告分别给出 batch 总 tokens/s、摊销 ms/token 和 `decode_step_ms`（一次更新整个 batch 的平均步延迟）。B=16 的摊销 token 时间不能直接当作单请求延迟。`effective_batch_tile`、算法计数和内存峰值用于核对实际执行路径；新增 `batched_forward_calls` / `batched_backward_calls` 只计 B>1 的后端调用。

## 窗口化 chunk-WY

完整模块默认 `window_size=2048, recurrence="auto", wy_chunk_size=32, wy_min_tokens=256`。`native_forward` 函数的 `window_size=0` 保留旧 `chunk_size` 调度，便于对照。窗口内依次执行各 loop，每轮一次性为多个 WY 微块准备投影、卷积和局部因子；窗口之间携带每个 loop 的真实 recurrent/conv cache。`state_stride` 现在计数的是外层窗口。

WY 准备、读出和局部 VJP 跨微块并行；边界状态及其伴随量按微块顺序传播，按 head/value tile 分工。三角求解采用直接代入，不显式求逆、不除以累计衰减。数学、causal 和参数结构不变。`recurrence="wy"` 强制多 token 窗口走 WY；单 token 始终走递推。`auto` 根据每个窗口的实际长度切换；阈值是初始工程默认值，尚未在目标 GPU 调优。

WY backward 使用转置三角求解和解析 VJP，只保留微块边界矩阵及局部因子，不展开整个窗口的逐 token K×V 状态。QKV/因子/边界仍有显存流量；较短的 recurrent 尾块可能需要比大 WY 窗口更多的反向 scratch，分配会同时考虑两者。未实现完整稠密仿射 scan。

新精度测试分别执行 native WY FP32、原递推 FP32、原递推 FP64 oracle 和实际官方 FLA FP32，检查 output/cache/dx/dweight/dinitial。保留现有 FLA 容差，同时单独检查 WY 相对 FP64 的误差预算；阈值和每条路径的误差都写入报告，不把 FLA 当 FP64 真值。覆盖微块/窗口大小、完整 BPTT、强弱衰减、零衰减边界、跨调用 cache VJP、decode 分流和长上下文。

详细推导、存储与验收范围见 [`WY_DESIGN.md`](shared_gdn_cuda/WY_DESIGN.md)。

## 独立开关与容量边界

| 开关 | 控制内容 |
| --- | --- |
| `gemm="cublas"` | QKV/gates/O、反向输入梯度和矩阵 dW；不读取缓存开关 |
| `parallel_shell=False` | 可选 warp 协作 normalization/gating；默认关闭，调优可独立选择，FP32 累加 |
| `parallel_recurrence=True` | 直接递推路径的协作 CTA；WY 路径独立选择，不由该开关控制 |
| `recurrence="auto"` | 按窗口长度选择严格 FP32 WY 或原递推；也可显式指定 `wy`/`recurrent` |
| `batch_tile` | 活跃样本数上限，0 为全部 B；不改变模型/cache，不裁剪训练 tape |
| `window_size` / `wy_chunk_size` | 外层并行窗口与内层数值微块，分别控制调度/临时存储和三角求解规模 |
| `cache_weights=True` | 设置 bounded L2 persisting access-policy window；不切换 GEMM |
| `prewarm_weights=True` | 首次 loop 前用真实 `ld.global.cg` 读取选定权重窗口；不修改参数 |
| `stage_weights=True` | 小于等于 8 KiB 的参数在标量 phase kernel 内暂存 shared；不改变矩阵实现 |
| `overlap=True` | 双 copy/compute stream 的 D2D checkpoint/prefetch；默认关闭 |
| `matmul_precision` / `allow_tf32` | 投影计算精度；旧 TF32 开关仅用于 FP32 存储，与缓存无关 |
| `l2_fraction/window_bytes/offset_bytes` | 容量预算、可选窗口大小和起始偏移；Python 名为 `l2_fraction`、`l2_window_bytes`、`l2_offset_bytes` |

普通前向和数值 replay 不写逐 token 的矩阵状态或反向 scratch；仅 backward 当前块的重算生成它们。例 `D256/H4/K64/V96/C256/FP32` 的单轮工作区从 34,195,968 B 降到 4,420,608 B（布局计算，非 GPU 流量测量）。这是原递推路径的容量对照；WY 使用不同布局，将局部算术跨微块并行，只保存微块边界状态。两条路径的边界状态传递仍有序，未做全序列 affine scan。

所有 batch group/chunk/loop 的矩阵梯度直接以 GEMM `beta=1` 累加到同一个 dW allocation，避免每轮完整梯度副本。寄存器中的部分和仅活到当前 kernel；**没有保证全量 W/dW 跨 kernel 永久驻留 SRAM**。QKV、训练 tape、局部重算状态仍可访问显存。

预热窗口受真实 L2 大小、请求比例、硬件 persistence/window 上限限制。`stats()` 返回总权重字节、窗口/偏移、覆盖比例判定、实际排入 stream 的预热字节及次数、policy 状态、算法计数、scratch 分配/复用计数。`full_coverage` 仅表示选中了全部参数；显式预热和 persisting policy 都不能锁住 L2。超容量只预热选定子集，不声称全部缓存。不支持 persistence 时记录原因，可继续普通 L2 预热。

BF16 参数数目可以是奇数。预热按 4 字节读取，窗口长度向下取整，尾部不足 4 字节时不预热；权重计算仍使用完整参数。例 7,397 个 BF16 参数共 14,794 字节，最大预热窗口为 14,792 字节，`full_coverage=False`。显式 `l2_offset_bytes` 仍须 4 字节对齐；`persisting_bytes` 是设备实际 set-aside 容量，可能因硬件取整大于窗口长度。

同一设备只允许一个本实现的 persisting-policy owner；不能与外部 context-wide L2 策略修改并发使用。退出恢复原策略，但不会恢复先前的物理 cache 内容。自然 L2 复用也可能已经足够，不能按每轮完整读取权重估算收益。

## Prefill、backward、decode 与访存

Prefill 在每个 batch group 内按 chunk→loop 执行，hidden 用双缓冲，初始输入和末轮输出尽量直接读写，state buffer 交换代替逐层复制。Decode 使用各 loop 的 recurrent/conv cache，大小与历史长度无关，不存完整 KV 序列。

训练保存 `(L+1)*B*N*D` hidden 边界和每 `state_stride` 窗口的完整入口 cache `[L,checks,B,S]`；反向逆窗口→逆 loop，局部重算内部激活。递推路径保存该窗口逐 token state，WY 路径只保存微块边界及因子；两者都完整传递 recurrent/conv 伴随量。增大 stride 减少检查点但增加 replay。局部工作区随 chunk 容量增长，训练 tape 仍随上下文增长，不承诺训练中间零显存访问或零通信 CP。

单序列或连续完整窗口在不开 overlap 时直接读取 tape；batched 时间窗口跨样本有 stride 时，使用单次 pitched copy 打包/散写，超出设备 pitch 上限时用一个行复制 kernel。开启 overlap 时双缓冲预取并保护 producer/consumer 生命周期；decode 直接读取连续 batch，末轮 cache 直接写入返回张量，避免额外打包。这是 GPU global-memory D2D 搬运，不是 CPU offload 或 TMA，可能增加流量，必须单独测量。会话复用 handles、events 和 scratch，减少重复分配和逐调用 host 同步。cuBLAS 可能增加某些阶段的 kernel 数量；不能据此声称总 launch 数必然减少。

速度报告默认比较 FLA、旧小块递推、窗口化递推、窗口化 WY、自动分流，以及自动分流加 cache/overlap。窗口化递推与 WY 使用相同窗口，单独隔离调度收益和算法收益；WY/auto/cache 组合共享同一计算配置。原来的 policy/prewarm/GEMM/staging 诊断选项仍保留。所有 native 组使用相同会话生命周期。每组先完成精度预检，分别报告首次设置与首调用成本、稳态 prefill/backward/forward+backward/decode 的 host wall/CUDA event 时间；首次调用不等于冷显存测试。仅 backward 的建图、decode 的 prompt prefill 在稳态计时外。

`benchmark.py` 默认 `--accuracy-gate fp64`：用原递推 FP64 检查 native 精度，独立记录与官方 FLA 的一致性；`--accuracy-gate both` 额外要求 FLA 逐元素对照通过。若 native 通过 FP64 而 FLA 对照越界，测速可以继续，报告标记 `passed_with_fla_mismatch`，不把 FLA 对照写成通过。FP64 oracle 来自本项目原递推，不能独立证明模型结构与 FLA 一致，因此 FLA 差异仍须审查。`test_accuracy.py`、`test_rule.py` 和 `test_wy.py` 的严格验收规则没有因此改变。

容差不再在 benchmark 内硬编码：`--atol/--rtol` 控制 output/cache 对 FLA 的对照，`--grad-atol/--grad-rtol` 控制梯度；对应的 `--fp64-*` 参数独立控制 FP64 预算。两套默认值分别保留原来的 `5e-4/3e-3` 和梯度 `2e-3/5e-3`，不按长度放宽，也不自动追随观测误差。全部比较以 FP64 计算误差，记录越界数量/比例，以及最大 scaled error 的位置、实际值、参考值和允许误差。先写出所有张量诊断，再决定是否测速；形状、设备或非有限数值错误始终阻止测速。

FP64 oracle 使用同一批 FP32 输入、权重、cache 和 cotangent 转换而来，每个 B/长度组合只计算一次完整前缀（批量 oracle 使用独立逐样本原递推）；decode 各自续接本实现的 prefill cache，逐步检查输出和状态。预检耗时单独记录，FP64 校验可能较慢，且不计入速度结果；预检输出/梯度张量在所有计时和显存统计之前释放。若 FLA 自身未通过 FP64 预算，其计时明确标为诊断测量，`speedup_vs_fla` 为 null，原始时间比保留为 `raw_speed_ratio_vs_fla`。

```bash
# 针对原来发生容差尾部越界的长度；默认值未放宽
python -m shared_gdn_cuda.torch.benchmark --lengths 2048 \
    --accuracy-gate fp64 --report reports/accuracy_tail_2048.json
# 同时强制要求 FLA 一致性；失败前仍保存完整诊断
python -m shared_gdn_cuda.torch.benchmark --lengths 2048 \
    --accuracy-gate both --report reports/strict_alignment_2048.json
```

PyTorch allocator peak 包括 session scratch，`scratch_bytes` 是其子集，不应再相加；cuBLAS/runtime 的内部内存不包含在此数值中。没有已测得的 GPU 加速结论。权重缓存收益必须结合 DRAM 流量、L2 命中、实际 Tensor Core 使用、占用率和端到端时间判断，profiling 入口及 Nsight 指令见 [`PROFILE.txt`](shared_gdn_cuda/torch/PROFILE.txt)。

## WY Tensor Core 与 batch 梯度归约（ABI 8）

`wy_precision="fp32"` 保留原有 WY 点积；`wy_precision="bf16x6"` 显式启用真正的 BF16 WMMA。每个 FP32 操作数拆成 `hi + mid + lo` 三个 BF16 残差分量，计算总阶数不超过 2 的六个乘积，主项、交叉项和小残差分别以 FP32 累加，再合并。它保持 GDN 方程，改变浮点乘加顺序；不承诺逐位等于原 FP32，也不等于单次 BF16 点积。

本次覆盖 `KKᵀ/QKᵀ`、前向局部 `(decay*QK)*U`、反向 `dO*Uᵀ/R*Uᵀ`。边界 state/dstate、状态点积、三角求解、decay 和累计 dW 保持 FP32；其余 WY 阶段仍是原 SIMT 实现。每个 warp 处理一个 16×16 tile，`wy_tensor_warps=1/2/4` 选择 CTA 的列方向并行度。2/4-warp CTA 共同覆盖 16×32/16×64 输出，同一 reduction tile 的 A 分解在 CTA 内共享，B 与累加器由各 warp 独立持有；KK/QK 等不同乘积仍分开 launch。grid 跨 batch/head/chunk，奇数 K/V 与尾块补零。遇到超出安全指数范围的操作数，该输出 tile 回退到 FP32 点积。WMMA 的硬件与布局合同见 [NVIDIA CUDA Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)。FP64 oracle 继续使用原路径；此选项需要 SM80 或更新 GPU 的 CUDA 构建。

`parallel_param_grads=True`（默认）在 FP32/BF16、cuBLAS/tiled 投影、当前窗口 `T>1` 且 `active_B*T>=512` 时并行归约非矩阵参数梯度。默认每 256 行产生 FP32 部分和（`param_grad_rows=128/256/512` 可选），再按固定 tile 顺序累加到共享 dW，不使用浮点 atomic。`False` 保留旧归约供对照。例默认 D128/H2/K64/V96、B8/T2048，部分和需要 518,144 字节；它与投影 GEMM 临时缓冲按生命周期复用，容量取二者最大值。矩阵参数梯度继续走 GEMM；FP64、短窗口与单 token decode 不启用新归约。

Prefill 使用相同有限窗口及 checkpoint 布局；Tensor Core 的分解 tile 只存 shared memory，不生成全序列 BF16 分量副本。Backward 按原策略重算当前窗口，重算与前向使用相同 WY 精度，新增部分和只活到当前参数归约结束。Decode 沿用每轮 FP32 recurrent/conv cache，无历史长度相关 KV cache；新选项不会让单 token decode 走 WY。长上下文仍由有限窗口控制临时容量，输出和训练 tape 仍占显存，不承诺无 HBM 访问。

先重编译，再运行未放宽预算的两套精度测试及四组独立性能对照：

```bash
# SM100 沿用此次 GPU 测试环境；RTX 5090 改用 --arch 12.0，Hopper 用 9.0
python -m shared_gdn_cuda.torch.build --arch 10.0 --force
python -m shared_gdn_cuda.torch.test_wy --wy-precision bf16x6
python -m shared_gdn_cuda.torch.test_mixed_precision --wy-precision bf16x6
python -m shared_gdn_cuda.torch.benchmark \
    --dtype bfloat16 --matmul-precision bf16 \
    --lengths 2048 8192 --batch-sizes 1 8 \
    --variants native_window_wy_reference native_window_wy_parallel \
               native_window_wy_tensor native_window_wy_optimized \
    --report reports/wy_tensor_batch_speed.json
```

`recurrence="auto"` 本身仍是固定长度阈值；测量选参使用下面的显式启动 autotune。未调优时 boundary `wy_value_tile=0` 保留容量启发式，`wy_tensor_warps=1` 与 `param_grad_rows=256` 保留旧默认。现有四组测量仍可用于固定配置的独立对照。

四个 variant 分别强制 strict/串行归约、strict/并行归约、BF16x6/串行归约、BF16x6/并行归约，外层窗口相同；名称带来的设置会覆盖对应全局开关。精度测试同时检查相同输入/权重的 strict WY 控制组、FP64 oracle 和官方 FLA，保留原容差；失败继续记录并返回非零，不通过放宽预算获得通过。`wy_tensor_*_calls` 记录选择了新路径的调用，`param_reduction_*` 记录并行归约；它们不证明具体 Tensor Core 利用率或总加速。默认仍用 `wy_precision="fp32"`，便于保留稳定对照。

Cache 开关不改变结果的回归使用独立的精确相等检查（相同 dtype/shape/device、有限值、`torch.equal`），不传零容差给有 scaled-error 约定的误差统计器。Prefill→decode 训练用例仍验证 native 的完整链式 VJP；FLA fused decode 在无梯度模式下核对输出/cache，梯度则使用同输入、初始 cache 和 cotangent 的完整序列官方 chunk 图，报告明确标注 `fla_gradient_path`。不支持的 fused-decode backward 不再作为测试调用，梯度对照和原容差均保留。

本地只能运行 host 数学、真实 CUDA 源码的 host adapter、调度/工作区检查；这些不能替代 nvcc 编译、真实 WMMA 精度、CUDA 内存检查或 GPU 性能实测。所有速度结论待真实 GPU 测量；六次 MMA、分解/打包和状态串行阶段都有成本。

## 启动时 autotune（ABI 8）

新增 `SharedGDN.autotune(...)` 与 `torch.autotune.autotune(...)`。它在现有预编译 CUDA C++ 变体中测量选参，不需要 Triton、JIT 编译或安装包，也不会在每个 forward 内隐式试跑。显式调优后返回不可变 `TunedPlan`，model 方法同时安装该计划；`plan.run(...)` 额外检查 shape、dtype、配置和训练/推理阶段是否匹配。换 workload 时应重新调优。调优输入、参数及 cache 须 contiguous，以保证隔离副本与正式执行的布局一致。

候选覆盖 strict SIMT/guarded BF16x6/direct BF16、WY 微块 16/32/64、Tensor Core 的 1/2/4-warp CTA、boundary value tile、非矩阵梯度 128/256/512 行分块、有限外层窗口、训练 checkpoint stride 及 batch 分组。先联合探测 boundary tile 与 batch，变更 kernel/window/checkpoint 后预留名额重测 batch，避免把旧配置下的 batch_tile=1 固定到新配置上。训练会在容量允许时探测 state_stride=1，减少稀疏 checkpoint 引起的窗口重放。这是有上限的组合/坐标搜索，不穷举所有组合，也不保证超过 FLA。允许选回旧 FP32 路径。投影 `matmul_precision`、模型权重、方程、state 精度、累计梯度精度及精度预算均不由调优修改；`allow_tensor_core=False` 排除所有 WY Tensor Core 候选；原严格精度策略仍为默认，新 FLA 相近精度策略需显式选择。

```python
# x: [T,D] 或 [B,T,D]，initial: 各 loop 的 recurrent/conv cache
plan = model.autotune(x, initial, phase="training",
                      budget_bytes=2 * 1024**3,
                      max_candidates=24, cache_path="reports/gdn_tuning.json")
with model.weight_cache():
    y, final_cache = model(x, initial)
    loss = y.float().square().mean()
    loss.backward()
print(plan.options)
print(plan.report)
# 有实际 loss 的 VJP 种子时，可在 phase="training" 下提供 cotangents=(dy, ds)。
# 调优、控制组和 FP64 oracle 都使用这两个张量的原始数值，不重缩放。
```

`phase="training"` 优化完整 forward+backward，选定参数在同一 autograd 图的前向、重算及反向中固定。`prefill` 测无梯度前向；`decode` 要求 T=1，可传真实 prompt cache，只调度 batch 分组，仍走递推。必须在 `weight_cache()` scope 外调优，避免改变活跃 session 的后端参数。后续调优不会改写已生成图中保存的参数。

每个候选在独立输入、权重、cache 和梯度上试跑；不更新用户 `.grad` 或 RNG。精度门同时比较相同投影策略的 strict 控制组与同数值输入的 FP64 recurrent oracle，包括训练时的完整 VJP，使用现有 benchmark 默认预算，没有按长度或测量误差放宽。当前输入上的筛选不等于所有输入的数值证明；官方 FLA 测试仍独立保留。没有候选通过时返回失败及诊断，不能把失败配置作为测速赢家。

`budget_bytes` 是调优新增 GPU 张量的容量预算，包含候选副本、输出、tape、scratch 和返回梯度，排除调用者原有驻留数据、CUDA 库内部空间及 CPU 参考结果；它不是 L2/SRAM 驻留承诺。工作区按真实后端规划、full/tail 和 forward/backward 最大值预筛，再检查实际 allocated peak。FP64 校准按样本执行，结果在 CPU 汇总；校准也先做容量检查，默认沿用候选预算，只有显式设置 `validation_budget_bytes` 才允许校准使用更高容量。预算是保守预筛和峰值拒绝规则，不是 CUDA allocator 的硬配额。输出/训练 tape 不会因 window/batch 分块消失。未指定时根据当前空闲显存取预算；默认预算的缓存键记录预算策略，命中后按当前空闲显存重新检查；显式指定预算有利于复现实验。

缓存键包含 GPU/SM、extension ABI 与构建指纹、shape/layout、模型配置、dtype、阶段、计算策略和预算。磁盘缓存只存配置；命中后仍用当前输入验证精度/容量，失败会重新搜索。报告将 `tuning_wall_ms`、候选误差、内存峰值、host/event 样本与最终配置单独记录，首次调优及缓存验证时间不计入稳态吞吐。

```bash
python -m shared_gdn_cuda.torch.build --arch 10.0 --force
python -m shared_gdn_cuda.torch.test_autotune --report reports/autotune_contract.json
python -m shared_gdn_cuda.torch.benchmark \
    --dtype bfloat16 --matmul-precision bf16 \
    --batch-sizes 1 8 --lengths 2048 8192 \
    --variants native_window_wy_reference native_window_autotuned \
    --autotune-budget-mib 2048 --autotune-max-candidates 40 \
    --autotune-cache reports/gdn_tuning.json \
    --report reports/autotuned_speed.json
```

没有修改容差。包含 backward 的 benchmark 会先按 training 目标选一套计划，再用该计划测各阶段；它不是每个阶段各自最优的结果。单独用 `--phases prefill` 或 `--phases decode` 才分别针对该阶段校准。每条结果保留 `autotuning` 报告，常规 FP64/官方 FLA preflight 继续执行。固定配置复现可用 `--wy-value-tile`、`--wy-tensor-warps`、`--param-grad-rows`，其余窗口/微块参数沿用已有 CLI。

本机没有 CUDA/PyTorch/FLA，自动搜索的真实计时、硬件 WMMA 数值与加速尚未验证。多 warp 提高复用也可能减少 CTA 数、增加 shared/register 压力；host 测试不能替 GPU 选择赢家。shell、边界状态传播与重算仍可能限制总体收益。

## GPU 反馈后的 batch 与 shell 优化

`parallel_shell=True` 用一个 warp 协作处理一个 token 或 token/head 的输入 RMSNorm、Q/K L2 normalization、输出 RMSNorm/gating 及对应反向。旧路径由单线程串行遍历特征维；新路径按特征连续读取并用 FP32 shuffle 归约，不增加 kernel 阶段或全局工作区。state、累计 dW、归一化 epsilon、门控公式及 BF16 存储边界均不变，浮点归约顺序可以不同。它默认关闭，作为 autotune 候选接受同样的精度/容量检查；FP64、scalar 投影和单 token decode 保留原路径。

`wy_value_tile=4` 表示一个 boundary CTA 负责四个 value 列；CTA 数约为 `active_B * H * ceil(V/4)`，不是整个模型只有四块。用户 GPU 测量支持该配置在被测 workload 上有收益，因此搜索优先探测它与不同 batch 分组的组合，仍保留其它 tile 和原始配置，不将 B=1 的赢家硬编码为所有形状的默认值。

BF16 调优失败不能仅凭旧版通用错误文字判断为“用了 FP32 容差”：0546c84 已按 activation dtype 选取 BF16 预算。本版显式记录 `accuracy_dtype`、预算、失败张量、最大 scaled error 与违规元素数，并拒绝无法识别的 dtype；所有预算数字保持不变。还修复了 benchmark 的 VJP 对照不一致：原 benchmark 的 dy/ds 缩放为 0.1/0.05，而旧 tuner 使用另一组单位尺度探针；现在训练 benchmark 将同一组 dy/ds 传给调优、精度预检与计时。通用 API 未提供 cotangents 时仍使用原单位尺度探针，独立测试仍保留它；不会在失败后缩小探针或跳过检查。

测速结果新增 `configuration_label`、`native_ablations` 和 `batch_scaling`。只有其余设置一致时，才将 native 配对比值归因于某个开关；batch 延迟和总吞吐分别统计，并标注执行计划是否变化。FLA 未通过其 FP64 门槛时，原始测速比值保留为 diagnostic，`speedup_vs_fla` 继续为 null。B 从 1 增到 8、耗时增约 2 倍对应约 4 倍总吞吐，单凭该比值不能断言 batch 未并行或只有 Tensor Core 才能改善。

先构建 ABI 10，然后用固定配置隔离 shell 收益，再比较调优结果：

```bash
python -m shared_gdn_cuda.torch.build --arch 10.0 --force
python -m shared_gdn_cuda.torch.test_wy --parallel-shell --wy-value-tile 4
python -m shared_gdn_cuda.torch.test_mixed_precision --parallel-shell --wy-value-tile 4
python -m shared_gdn_cuda.torch.test_autotune --report reports/autotune_contract.json
python -m shared_gdn_cuda.torch.benchmark \
    --dtype bfloat16 --matmul-precision bf16 \
    --batch-sizes 1 2 4 8 --lengths 2048 8192 \
    --wy-value-tile 4 --param-grad-rows 128 \
    --variants native_window_wy_parallel native_window_wy_shell native_window_autotuned \
    --autotune-cache reports/gdn_tuning_v2.json \
    --report reports/shell_batch_speed.json
```

`native_window_wy_parallel` 与 `native_window_wy_shell` 的唯一后端差异是 shell 开关；其它配置与精度门相同。FP32 对照可将 dtype/投影改为 float32/fp32。本机仅有 host 检查结果，新 kernel 的 CUDA 编译、真实精度、GPU 内存安全和加速幅度仍待实机验证。

## 独立 backward 与边界 Tensor Core 路径（ABI 9）

BF16 的投影原已通过 cuBLAS 接收 BF16 操作数和 FP32 累加；本版补充原先主要使用 SIMT 的 GDN 核心。三个选项独立于 `wy_precision`，默认均关闭，autotune 只从通过原有精度和容量检查的候选中选取：

| 选项 | 覆盖范围 |
|---|---|
| `wy_tensor_backward=True` | `dO*S_entryᵀ`、`R*S_entryᵀ`、`U*dS_exitᵀ` 三组乘积，以及局部 dQ/dK 的三组乘积；每组三个乘积融合为一个 WMMA launch，共享操作数分解 |
| `wy_tensor_boundary=True` | forward/reverse chunk 边界矩阵收缩；同一 CTA 内推进 chunk、更新 FP32 live S/dS，并执行 FP32 三角求解 |
| `wy_parallel_solve=True` | SIMT backward 边界的逐列求解改为 warp 协作 FP32 求解；Tensor Core 边界已内置协作求解，不重复启用 |

两个 Tensor Core 选项都采用 BF16x6 残差分解，不是将 FP32 中间状态直接截断为一次 BF16 乘积。主项、交叉项、残差分别 FP32 累加。操作数超出安全范围时回退到 FP32 点积；GDN 方程、causal 顺序、短卷积、norm/gate、共享权重和缓存格式不变。分解/乘加顺序仍不同于 strict FP32，是否保留当前精度必须按相同权重、输入和 cotangents 实测；不承诺逐位一致，也不放宽 atol/rtol。state、dstate、工作区和跨 loop 累计 dW 始终保持 FP32。

梯度乘积的 grid 跨 batch/head/chunk，1/2/4 warp 由 `wy_tensor_warps` 选择。Tensor Core 边界固定每 CTA 16 个 value 列，1/2/4 warp 协作处理行方向并共享 B 操作数；`wy_value_tile` 仅控制原 SIMT 边界。动态与静态 shared memory 总量在启动前检查。新路径没有全序列分解副本，也没有新增 global scratch；有限窗口、hidden/checkpoint tape 和 backward 重算规则保持原有合同。prefill/重算采用相同计划；单 token decode 不进入 WY，继续原递推路径。

当前 Autotune cache schema 为 6，默认最多 56 个候选（ABI 9 引入的补偿路径继续保留）。除了分别探测梯度 TC、边界 TC、组合和协作求解，也在容量门下探测 4096/8192 窗口及 checkpoint 策略。可以显式减小候选数，但搜索不再保证覆盖全部组合。`allow_tensor_core=False` 禁止所有 WY TC 候选，不改变用户指定的投影精度。

真实 GPU 验证请先重编扩展（下例 SM100；RTX 5090 改为 `--arch 12.0`，Hopper 改为 `9.0`）：

```bash
python -m shared_gdn_cuda.torch.build --arch 10.0 --force
python -m shared_gdn_cuda.torch.test_wy_core --report reports/wy_core_accuracy.json
python -m shared_gdn_cuda.torch.test_mixed_precision --wy-tensor-backward --wy-tensor-boundary \
    --wy-tensor-warps 4 --report reports/wy_core_fla_accuracy.json
python -m shared_gdn_cuda.torch.test_autotune --report reports/autotune_core_contract.json
python -m shared_gdn_cuda.torch.benchmark \
    --dtype bfloat16 --matmul-precision bf16 \
    --batch-sizes 1 2 4 8 --lengths 2048 8192 \
    --wy-value-tile 4 --wy-tensor-warps 4 --param-grad-rows 128 \
    --variants native_window_wy_core_reference native_window_wy_grad_tensor \
        native_window_wy_boundary_tensor native_window_wy_core_tensor \
        native_window_wy_solve native_window_autotuned \
    --autotune-max-candidates 40 --autotune-cache reports/gdn_tuning_v3.json \
    --report reports/core_tensor_speed.json
```

固定五个变体保留相同投影、parallel shell/参数归约和窗口设置，分别隔离新开关；TC 边界的 16 列内部布局是该实现的一部分。autotuned 变体可改变执行计划，其速度不能归因于单个开关。`wy_tensor_gradient_calls`、`wy_tensor_boundary_forward_calls/backward_calls`、`wy_parallel_solve_calls` 记录实际调度，硬件 MMA 使用率仍需 profiler；不能把请求选项视作硬件性能证据。FP32 对照将 dtype/投影改为 float32/fp32。GPU 检查失败仍报告失败，不应将 grad-atol 提到 2.0 作为通过的依据。

本机没有 torch、FLA、nvcc 或 NVIDIA GPU。新增 kernel 的 CUDA 编译、硬件数值、compute-sanitizer 和速度尚未验证；host 检查不代表这些 GPU 检查通过。现有 FP32 路径和原始误差门保留，真实 GPU 上只有精度合格且更快的候选才应进入选定计划。

## 无 GPU 的辅助检查

```bash
bash shared_gdn_cuda/build.sh cpu
python3 shared_gdn_cuda/verify.py --report shared_gdn_cuda/results/verification_cpu.json
bash shared_gdn_cuda/build.sh gradcheck
bash shared_gdn_cuda/build.sh rule-gradcheck
bash shared_gdn_cuda/build.sh compact-check
bash shared_gdn_cuda/build.sh cache-plan
bash shared_gdn_cuda/build.sh wy-gradcheck
bash shared_gdn_cuda/build.sh workspace-check
bash shared_gdn_cuda/build.sh batch-check
bash shared_gdn_cuda/build.sh mixed-check
python3 shared_gdn_cuda/verify.py --recurrence wy --wy-chunk-size 32 --report shared_gdn_cuda/results/verification_wy_cpu.json
python3 tests/check_binding_schedule.py
python3 tests/check_parameter_reduce.py
python3 tests/check_optimization_dispatch.py
python3 tests/check_wy_tensor_schedule.py
python3 tests/check_wy_backward_tensor_schedule.py --with-boundary
python3 tests/check_wy_boundary_tensor.py
bash shared_gdn_cuda/build.sh wy-backward-tensor-check
python3 tests/check_decode_vjp_contract.py
python3 tests/check_batch_binding_schedule.py
python3 tests/check_mixed_binding_schedule.py
python3 tests/check_mixed_gemm_schedule.py
python3 tests/check_fla_precision_contract.py
python3 tests/check_wy_cuda_schedule.py
python3 tests/check_accuracy_metrics.py
python3 tests/check_benchmark_accuracy.py
python3 tests/check_autotune.py
python3 tests/check_shell_schedule.py
```

独立 CLI 说明见 `shared_gdn_cuda/README.txt`。上游源码正文不随分支分发，保留 URL/hash 和数值 fixture。原仓库 `.gitmodules` 的 dataloader 配置与本实验无依赖关系。
