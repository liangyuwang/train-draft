# 同一个官方 FLA BF16 核心的调度隔离实验

本实验只改变执行顺序、窗口容量与显式 checkpoint 边界。所有组都使用当前仓库的完整 attention shell、实际安装的官方 `chunk_gated_delta_rule`、相同输入和同一个共享参数 tensor；不调用原生 CUDA backend，不需要重新编译扩展，也不安装任何依赖。用途是判断共享权重的跨 loop 窗口调度是否有效，避免把原生核心与 FLA 核心的性能差异混进结论。

## 三组对照

| schedule | 执行顺序 | 每次完整 module 的输入 |
| --- | --- | --- |
| `loop_major` | 逐 loop 处理整个 sequence | `[B,N,D]` |
| `loop_major_windowed` | loop 外层、window 内层 | `[B,W,D]`，尾块可以较短 |
| `window_major` | window 外层、loop 内层 | 与上一组完全相同 |

窗口组保留每个逻辑 loop 的独立 recurrent state 和短卷积 history。一个窗口内执行全部 loops 后才进入下一窗口；前面窗口在各轮的真实状态会参与后续窗口。不 detach、不重置状态、不截断 BPTT，也不改变后续轮的 Q/K/gates。两个窗口组都按需连续化输入、只在最后拼接输出，避免额外的整序列拼接影响对照。

报告同时提供两种比值：

- `total_windowing_and_order_effect`：`loop_major / window_major`，包含计算块大小、checkpoint 粒度和顺序的共同影响。
- `matched_window_order_effect`：`loop_major_windowed / window_major`，调用数量、形状及 checkpoint 单元相同，隔离执行顺序的影响。

**N≤W 时，不论 loops 是 1、4 还是 16，两个窗口组都是同一执行顺序；loops=1 时也没有跨 loop 顺序变化。** 这些配置标记为退化对照，输出、状态及梯度要求精确相等，不能据此判断真正多窗口的收益。默认先测 N=8192、W=2048、loops=1/4/16，再测 N=2048 单窗口对照。若只有第一个比值改善，不能把收益全部归于跨 loop 复用。即使总访存下降，也不能仅凭总量判断下降全部来自权重：activation/state 的复用同时发生。

## 精度与 checkpoint 合同

本版修复两个由代码明确确认的低精度累加问题：旧版每个投影的 dW 先舍入到 BF16，然后各窗口/loop 的贡献又在 BF16 leaf 中累加。切窗口改变了舍入次数和顺序；不能把最后的结果转成 FP32 就当作修复。

默认 `--gradient-policy fp32` 在**所有组及完整序列参考**中统一使用：

- 输入、输出、前向投影权重、FLA 核心 Q/K/V 仍为 BF16；官方 FLA chunk 核心没有替换。
- 一份 BF16 前向权重存储和一份由该存储提升得到的 FP32 master leaf；各轮复用同一存储，绝不每轮转换整份权重。
- 投影 custom backward 直接产生 FP32 dW，再由 FP32 master 汇总所有窗口/loop 的梯度。归一化、卷积、标量门控参数也在 FP32 中接收并累加梯度。
- recurrent/conv cache 与其梯度保持 FP32；激活及 dX 的既有 BF16 边界保留。
- 在运行前探测现有 PyTorch 是否支持 [`torch.mm(BF16, BF16, out_dtype=torch.float32)`](https://docs.pytorch.org/docs/stable/generated/torch.mm.html)；不支持时明确记录 `fp32_gemm_fallback`。fallback 的转换与 FP32 GEMM 开销仍计入反向测速，不能把它说成 Tensor Core 速度。探针算错或 OOM 会失败，不静默换路线。实验统一禁用 PyTorch BF16 reduced-precision reduction，实际 flags 记录在报告中。

此修复改变的是所有组共同的反向计算精度，不改变 GDN 公式、前向量化位置或模型结构。原生 CUDA 实现保持不变。`--gradient-policy bf16` 保留旧累加路径作显式诊断；两种 policy 的结果不能冒充仅调度不同的 A/B。FP32 master 额外占用 `4×parameter_count` 字节，已纳入容量报告；不能称为零额外存储。master 和 BF16 buffer 在实验期间不可变，更新任一 tensor 后必须重建 workload，不能使用过期的 BF16 副本。

标准库回归用例能复现这两种误差：窗口贡献 `[256,1,-256,1]` 的 BF16 顺序累加得到 1，FP32 得到 2；贡献 `[256.75,-256,0,0]` 若每块先舍入 BF16，即使后续 FP32 累加仍得到 0，保留 FP32 局部 dW 才得到 0.75。这证明了修复针对的具体机制，**不等于已经证明真实 GPU 上全部误差都来自它**。

`none` 保存普通 autograd 所需中间结果。`module` 对每个完整 module 单元使用非重入 checkpoint，明确 `use_reentrant=False`，并通过 `set_checkpoint_early_stop(False)` 要求整单元重放。两个窗口组的 checkpoint 边界完全相同；整序列组的单元为整序列，这一粒度区别会写入报告。FLA 内部自带的重算同样保留在所有组中。[PyTorch checkpoint 文档](https://docs.pytorch.org/docs/stable/checkpoint.html) 描述了非重入和 early-stop 的差异。

每个 case 在测速前使用相同的非零 initial cache、输出 cotangent 和最终 cache cotangent，对比：output、完整 final cache、dX、共享 dW、dInitial。参考是采用相同 FP32 dW 策略、直接逐 loop 的 `fla_loop`。独立诊断另外检查修复前后 forward/cache 精确相等、投影 dW 对 FP64 点积，以及 FLA 核心窗口边界的所有 VJP，避免仅更换参考就宣称问题解决。checkpoint 还与同调度的无 checkpoint 结果比较；两个窗口顺序彼此比较。这些验证不依赖 CLI 选项顺序，即使只选择 `window_major`，也会构造必要的参考。

固定 schedule agreement 预算为 output/cache `atol=.02, rtol=.05`，梯度 `atol=.03, rtol=.10`；不随 B/N/loops 膨胀，不根据本次误差校准。它们检验调度一致性，不是 FP64 真值精度认证。浮点归约或参数梯度累加顺序可能导致不一致；失败位置、relative L2、逐元素误差及每个参数组都会保留。有限的梯度数值不一致不会掩盖独立通过的 prefill，但 backward/完整训练仍跳过（若验收执行本身抛出异常，则 case 明确失败），整个 case 仍失败并退出 1。单个测速任务失败也不会丢弃其它已经完成的结果；不完整的重复采样不进入合格比值。`--diagnostic-timing` 可显式收集有限但未通过的候选时间，仍退出 1，仍不输出合格加速比；它不会放宽门槛。

## 在 GPU 上运行

从仓库根目录运行；使用已经安装好的 torch/FLA 环境，必要时沿用已有的 `PYTHONPATH`。**不用 build 原生扩展，也不需要改容差。** 先跑三层梯度诊断：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.test_fla_schedule_gradients \
  --length 8192 --window-size 2048 --loops 1 4 16 --batch-sizes 1 8 \
  --report reports/fla_schedule_gradients.json
```

报告按 projection/core/full 区分失败阶段。旧 BF16 梯度只作诊断，不要求它通过；修复后的投影、核心边界和完整模块仍必须通过固定门槛。该诊断不输出速度。然后测速：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.benchmark_fla_schedule \
  --loops 1 4 16 --batch-sizes 1 8 --lengths 8192 2048 \
  --window-sizes 2048 --checkpoint-modes none module --gradient-policy fp32 \
  --warmup 3 --repeats 10 --report reports/fla_schedule.json
```

默认包含所有三种 schedule 和 `prefill / backward / forward_backward`。prefill 使用 no_grad，checkpoint 不生效，因此只测一次。backward 每次先在计时区外建立新 forward 图，计时区内包含 checkpoint 的重算。`forward_backward` 测完整训练计算。没有 optimizer step。使用 `autograd.grad`，避免重复计时样本之间累加 `.grad`。

可先跑小型 batch/尾块/conv1 验收，再跑正式网格：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.benchmark_fla_schedule \
  --dim 33 --heads 1 --key-dim 16 --value-dim 17 --conv-size 1 \
  --loops 1 4 16 --batch-sizes 1 2 --lengths 65 257 --window-sizes 64 \
  --warmup 1 --repeats 1 --report reports/fla_schedule_tails.json
```

测速窗口边界要求与 `--chunk-size` 对齐，默认 64；最后的尾块可以不完整。若 FLA 版本不支持请求的 chunk size，显式报错，不替换核心。普通 decode 不属于本轮调度隔离；该实验始终调用可反向的官方 chunk operator，不对 inference-only fused recurrent 路径求梯度。

默认模型 `D=128,H=2,K=64,V=96` 的 BF16 权重仅约 213 KiB，适合复现既有测试，但不足以验证大权重的缓存容量收益。可增加 `--dim 2048 --heads 16 --key-dim 128 --value-dim 128`，并扫描 `--window-sizes 512 2048 8192`；实际显存要求会大幅增长，先用较小 B/N 观察报告再扩展。模型配置和精确权重/hidden/state 字节数均写入报告，不假设权重主导访存。

## 测速、显存和真实访存

编译和首次调用不计入稳态时间，单独记录。所有候选预热之后，在每轮随机打乱候选顺序交错采样，报告每个样本、同步 host wall time 和 CUDA event time；不把 Nsight instrumentation/replay 的时间作为正常速度。两种测量都结束于 GPU 完成。

显存报告区分 resident allocated、absolute peak allocated、incremental peak allocated 和 reserved。backward 的 absolute peak 包含进入 backward 前已存在的 graph。基础 workload/cotangents 属于共同 resident 开销。PyTorch reserved 受整个 sweep 的 allocator 历史影响，不能独立当作调度所需显存；allocator 统计也不包含所有 CUDA/FLA 外部分配。

报告中的 `traffic` 默认是 **unmeasured/null**；不能把 tensor 大小或显存峰值当作 DRAM 访问量。真实 DRAM read/write 和 L2 read/write 来自已安装 Nsight Compute 的独立采集。可用一个命令按通过验收的 benchmark 行采集完整网格，或先选择小子集；详见 [FLA_SCHEDULE_PROFILE.md](FLA_SCHEDULE_PROFILE.md)。采集会核对工作负载、源码、运行环境并保留原始 counter 文件；缺工具或权限时如实失败，不安装、不填估计数字。完整主实验采集命令：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.fla_schedule_traffic collect-sweep \
  --benchmark-report reports/fla_schedule.json --output-dir reports/fla_schedule_traffic \
  --require-primary
```

`traffic_summary.json` 同时关联未 instrument 的 host/event 速度、显存峰值与真实 DRAM/L2 计数，给出基线/候选比值。`--require-primary` 要求 N=8192、W=2048、loops=1/4/16 的选定项目完成；精度跳过、采集失败、缺失结果不能被单窗口成功覆盖。默认完整 sweep 采集所有选定阶段，可用 `--phases forward_backward` 先检查较小子集。

普通张量和 Python/FLA 调用仍使用 global memory。本实验没有 persistent fused kernel、L2 锁定、零 DRAM 保证或独立 weight-cache hint；它检验这种调度在同一核心上的实际净收益。Nsight 的序列化/replay 也可能改变缓存，必须把计数与未 instrument 的时间结合看。

截图里的“差距 100% 来自 Tensor Core”或“加上 TC 必定胜过 FLA”不是本实验的前提。FP32 获胜证明已测操作点有效；这组对照进一步检验 BF16 下调度的收益和代价。若 matched-window 对照在 loops=4/16 降低流量、改善完整训练时间，才是复用方向的直接证据；若仅省显存却增加时间，应如实报告重算或调用开销的权衡。

## 本机验证边界

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_fla_schedule_precision.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_fla_schedule.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_fla_schedule_experiment.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_fla_schedule_traffic.py
```

这些 stdlib host 测试验证调度、完整梯度连接、计时与报告控制逻辑、counter CSV 解析及来源匹配，不是假装执行 FLA/CUDA。本机没有 torch/FLA/CUDA/Nsight；真实精度、checkpoint 重放、速度、GPU 显存和 DRAM/L2 计数尚待 GPU 验收。缺少运行条件时脚本退出 2，不生成虚构的性能结果。
