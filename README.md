# train-draft：共享权重 GDN CUDA 实验

`dev-shared-attn` 提供完整 hidden-state GDN 模块的 CUDA C++/PyTorch 实现，以及**实际调用官方 FLA**的同权重、同输入精度和速度对比。所有 loops 使用同一个 `model.weight`；不是只接收 Q/K/V 的核心算子演示。目标 RTX 5090 / SM120，也可为 H100/H200 的 SM90、B200 的 SM100 编译。

本机只有 Apple Silicon C++/Python 环境。CPU 数学、状态布局和容量规划已验证；CUDA 编译、PyTorch/FLA 集成、GPU 精度和速度尚未验证。实际检查记录见 `reports/local_validation.json`。构建和测试不自动安装任何依赖。

## 数学合同与官方基线

核心对齐 `fla.ops.gated_delta_rule`：Q/K `[B,T,H,K]`、V `[B,T,H,V]`、已激活的 beta 与 log-decay g `[B,T,H]`、key-major 状态 `[B,H,K,V]`。Q/K 原样传入算子，`use_qk_l2norm_in_kernel=False`，无 input gate、负特征值 gate、GVA 或 packed sequences：

```text
D_t = exp(g_t) * S_(t-1)
e_t = v_t - k_t^T D_t
S_t = D_t + beta_t * k_t * e_t^T
o_t = scale * q_t^T S_t
```

完整模块保留 pre-RMSNorm → QKV 投影 → causal shortconv+SiLU → Q/K L2 → GDN → 输出 RMSNorm/SiLU gate/O projection → residual。所有 loops 共享权重，各轮拥有独立 recurrent/conv cache。分块不重置状态，不截断 BPTT；完整历史可改变每一轮的 Q/K/门控。没有修改模型结构、添加 RoPE 或近似历史补偿。

外围模型保留 NVlabs 参数合同（包括 beta bias）；当前 FLA 完整层的对应投影没有该 bias，因此完整模块的标准基线是“**官方 FLA GDN 算子 + 相同外围计算**”，不声称直接等于未经修改的 `fla.layers.GatedDeltaNet`。核心另有直接算子对照。FLA 使用 chunk/WY，本实现使用递推；实数数学相同，浮点归约次序不同。

报告记录实际安装的 FLA 版本、源码 hash、可获得的 Git SHA、算子签名和精度策略。`shared_gdn/` 标准库参考及冻结 fixture 只用于本机数学排错，不充当 FLA 速度基线。

## GPU 构建与验收

使用已安装的 CUDA Toolkit、兼容的 CUDA PyTorch、setuptools 和官方 [FLA](https://github.com/fla-org/flash-linear-attention)。RTX 5090 需要支持 SM120 的工具链（CUDA 12.8 起）；不执行 pip，不需要 ninja。旧扩展需要重编译，本版 binding ABI 为 2。

```bash
python -m shared_gdn_cuda.torch.build --arch 12.0
# H100/H200: --arch 9.0；B200: --arch 10.0

python -m shared_gdn_cuda.torch.test_rule --report reports/rule_accuracy.json
python -m shared_gdn_cuda.torch.test_accuracy --report reports/attention_accuracy.json
python -m shared_gdn_cuda.torch.test_weight_cache --report reports/cache_accuracy.json
python -m shared_gdn_cuda.torch.benchmark --report reports/attention_speed.json

# 显式启用 TF32，并再次做精度对照；不自动放宽容差
python -m shared_gdn_cuda.torch.test_weight_cache --allow-tf32 --report reports/cache_tf32_accuracy.json
python -m shared_gdn_cuda.torch.benchmark --allow-tf32 --report reports/attention_tf32_speed.json
```

主对比为 FP32。默认 cuBLAS 使用 `CUBLAS_COMPUTE_32F_PEDANTIC`，`allow_tf32=True` 才请求 Tensor Core 可用的 TF32 路径；实际是否选择 Tensor Core 需要 profiler 确认。TF32 对比同时设置 PyTorch 外围 GEMM 的 TF32 策略，但 FLA Triton 内部 dot/solve 精度由其实现决定。没有逐位一致承诺。原生 FP64 可作数学排错；BF16 路径尚未实现。

精度测试覆盖共享参数梯度、非零初末状态梯度、切分透明、跨调用反向、prefill/decode 续接、长上下文，以及独立缓存/计算开关、权重更新后的重新预热、会话与 stream 生命周期。缺依赖写 `unavailable` 并以 2 退出；计算/数值失败以 1 退出。不会安装包、退回 CPU、detach 状态梯度或静默放宽容差。FLA fused-recurrent 用于推理 decode，反向对照使用 chunk 算子。

## 完整模块与跨调用复用

```python
import torch
from shared_gdn_cuda.torch.module import Config, SharedGDN

cfg = Config(dim=128, heads=2, key_dim=64, value_dim=96, loops=4)
model = SharedGDN(cfg, device="cuda", dtype=torch.float32,
                  chunk_size=64, state_stride=2)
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

会话内正常调用不做入口/出口 host synchronize；通过 events 将 copy stream 接回 compute stream。退出时同步并恢复旧 L2 policy/set-aside。临时单次调用仍有销毁同步成本。当前不支持一个会话并发使用、跨 stream 调度、CUDA Graph capture、autocast 或高阶反向；完整模块输入为单序列 `[T,D]`，独立核心支持 batch。

## 独立开关与容量边界

| 开关 | 控制内容 |
| --- | --- |
| `gemm="cublas"` | QKV/gates/O、反向输入梯度和矩阵 dW；不读取缓存开关 |
| `parallel_recurrence=True` | 每 head 一个协作 CTA；shared memory 保存活跃 S/dS；容量不足显式计数并退回标量路径 |
| `cache_weights=True` | 设置 bounded L2 persisting access-policy window；不切换 GEMM |
| `prewarm_weights=True` | 首次 loop 前用真实 `ld.global.cg` 读取选定权重窗口；不修改参数 |
| `stage_weights=True` | 小于等于 8 KiB 的参数在标量 phase kernel 内暂存 shared；不改变矩阵实现 |
| `overlap=True` | 双 copy/compute stream 的 D2D checkpoint/prefetch；默认关闭 |
| `allow_tf32=True` | 仅 cuBLAS 的显式计算精度选项；与缓存无关 |
| `l2_fraction/window_bytes/offset_bytes` | 容量预算、可选窗口大小和起始偏移；Python 名为 `l2_fraction`、`l2_window_bytes`、`l2_offset_bytes` |

普通前向和数值 replay 不写逐 token 的矩阵状态或反向 scratch；仅 backward 当前块的重算生成它们。例 `D256/H4/K64/V96/C256/FP32` 的单轮工作区从 34,195,968 B 降到 4,420,608 B（布局计算，非 GPU 流量测量）。活跃矩阵状态按 head 在 shared memory 中递推；时间依赖仍顺序推进，没有实现 FLA 的并行 WY prefill。

所有 chunk/loop 的矩阵梯度直接以 GEMM `beta=1` 累加到同一个 dW allocation，避免每轮完整梯度副本。寄存器中的部分和仅活到当前 kernel；**没有保证全量 W/dW 跨 kernel 永久驻留 SRAM**。QKV、训练 tape、局部重算状态仍可访问显存。

预热窗口受真实 L2 大小、请求比例、硬件 persistence/window 上限限制。`stats()` 返回总权重字节、窗口/偏移、覆盖比例判定、实际排入 stream 的预热字节及次数、policy 状态、算法计数、scratch 分配/复用计数。`full_coverage` 仅表示选中了全部参数；显式预热和 persisting policy 都不能锁住 L2。超容量只预热选定子集，不声称全部缓存。不支持 persistence 时记录原因，可继续普通 L2 预热。

同一设备只允许一个本实现的 persisting-policy owner；不能与外部 context-wide L2 策略修改并发使用。退出恢复原策略，但不会恢复先前的物理 cache 内容。自然 L2 复用也可能已经足够，不能按每轮完整读取权重估算收益。

## Prefill、backward、decode 与访存

Prefill 按 chunk→loop 执行，hidden 用双缓冲，初始输入和末轮输出尽量直接读写，state buffer 交换代替逐层复制。Decode 使用各 loop 的 recurrent/conv cache，大小与历史长度无关，不存完整 KV 序列。

训练保存 `(L+1)*N*D` hidden 边界和每 `state_stride` 块的完整入口 cache；反向逆 chunk→逆 loop，局部重算内部激活和逐 token state，完整传递 recurrent/conv 伴随量。增大 stride 减少检查点但增加 replay。局部工作区随 chunk 容量增长，训练 tape 仍随上下文增长，不承诺训练中间零显存访问或零通信 CP。

不开 overlap 时直接读取 tape，省去 staging 复制；开启时双缓冲预取并保护 producer/consumer 生命周期。这是 GPU global-memory D2D 搬运，不是 CPU offload 或 TMA，可能增加流量，必须单独测量。会话复用 handles、events 和 scratch，减少重复分配和逐调用 host 同步。cuBLAS 可能增加某些阶段的 kernel 数量；不能据此声称总 launch 数必然减少。

速度报告默认比较 FLA 和五种相同 cuBLAS/recurrence 调度的组合：无缓存、仅 policy、仅 prewarm、policy+prewarm、再加 overlap。另有 scalar/tiled/串行 recurrence/staging 诊断选项。所有 native 组使用相同会话生命周期。每组先过精度门槛，分别报告首次设置与首调用成本、稳态 prefill/backward/forward+backward/decode 的 host wall/CUDA event 时间；首次调用不等于冷显存测试。仅 backward 的建图、decode 的 prompt prefill 在稳态计时外。

PyTorch allocator peak 包括 session scratch，`scratch_bytes` 是其子集，不应再相加；cuBLAS/runtime 的内部内存不包含在此数值中。没有已测得的 GPU 加速结论。权重缓存收益必须结合 DRAM 流量、L2 命中、实际 Tensor Core 使用、占用率和端到端时间判断，profiling 入口及 Nsight 指令见 [`PROFILE.txt`](shared_gdn_cuda/torch/PROFILE.txt)。

## 无 GPU 的辅助检查

```bash
bash shared_gdn_cuda/build.sh cpu
python3 shared_gdn_cuda/verify.py --report shared_gdn_cuda/results/verification_cpu.json
bash shared_gdn_cuda/build.sh gradcheck
bash shared_gdn_cuda/build.sh rule-gradcheck
bash shared_gdn_cuda/build.sh compact-check
bash shared_gdn_cuda/build.sh cache-plan
python3 tests/check_binding_schedule.py
```

独立 CLI 说明见 `shared_gdn_cuda/README.txt`。上游源码正文不随分支分发，保留 URL/hash 和数值 fixture。原仓库 `.gitmodules` 的 dataloader 配置与本实验无依赖关系。
