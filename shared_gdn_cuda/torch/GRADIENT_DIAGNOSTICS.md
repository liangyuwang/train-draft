# BF16 梯度舍入诊断

`diagnose_gradients` 将完整模块的误差、最后一次梯度转换、独立投影的舍入机制分开记录。它不修改 GDN、不修改现有 strict 容差、不调用 autotune、不产生速度结论，也不会安装或编译依赖。

先在已有 GPU 环境重建扩展，再运行一个小范围检查：

```bash
python3 -m shared_gdn_cuda.torch.diagnose_gradients \
  --length 256 --windows 128 --loops 1 --seeds 2027 \
  --variants native_window_wy_core_reference \
  --report reports/grad_diagnostic_smoke.json
```

默认主组为 N8192/W2048、loops=1/4/16、B1、两组固定 seed、两个固定核心配置。它共执行 12 个完整模块 case 和 2 个独立投影 case：

```bash
python3 -m shared_gdn_cuda.torch.diagnose_gradients \
  --report reports/grad_diagnostic_primary.json

# B8 单独运行，避免与 B1 的 GPU/CPU 内存占用混淆
python3 -m shared_gdn_cuda.torch.diagnose_gradients \
  --batch-sizes 8 --report reports/grad_diagnostic_batch8.json
```

`--scopes projection` 只需要本地 CUDA PyTorch，不要求 FLA 或原生扩展；完整模块诊断才要求这两项。

可显式指定 `--windows 2048 8192` 对比多窗口与单窗口；`--dtype float32` 提供原生 FP32 控制。`--variants` 只接受既有固定 native 配置，拒绝 autotuned 与 Python serial-batch 配置。所有变体关闭 overlap/cache/prewarm，并记录实际选项，使本实验主要比较算术路径。种子在每个 case 重置，同一个配置下各变体使用相同 stored input、权重、初态和 cotangent；不是旧 benchmark 多 case RNG 游标的逐位重放。

默认 `--max-cases 32` 会拒绝过大的组合，不会静默截短实验。大量 loops、B8 或更大的 hidden 会产生较大 tape、FP64 oracle 与 CPU 快照。OOM/执行异常将保留失败并停止剩余 case，不能视为通过。FP64 oracle 在 GPU 上逐样本执行，CPU 用 FP64 汇总 dW，从而限制其瞬时 GPU tape。

## 完整模块里的四种对象

| 报告字段 | 实际对象 |
| --- | --- |
| `raw_dweight_vs_fp64` | 真实 `_C.backward` 返回的 FP32 dW，尚未经过 PyTorch leaf dtype 转换 |
| `native_vs_fp64.dparams` | 正常 `native_forward → autograd.grad` 返回的参数梯度；BF16 参数对应 BF16 梯度 |
| `final_cast_delta` | 返回的 leaf dW 与 raw FP32 dW 之间的误差，仅隔离最后一次转换 |
| `official_fla_vs_oracle` | 同输入/权重/初态/cotangent 的普通官方 FLA 核心＋相同外围模块、普通 autograd |

`boundary_contract` 检查 raw dW 转为参数 dtype 后与公共 autograd 返回值**精确相等**，并检查 raw/leaf dtype。也核对输出、cache、dX、dInitial 的真实 API 接线。原生公开入口对 FP32 B1 有 squeeze 优化，raw 调用采用相同布局，避免把布局变化误认为 leaf 转换错误。

这里的完整模块 oracle 是 **native recurrent FP64 路径**对同一份已存储输入值的计算，不是独立实现，也不把内部 BF16 舍入逐处模拟进 FP64。Raw FP32 dW 本身已经包含上游 BF16 激活、局部乘积与反向传播的影响；它与 FP64 oracle 的差异不能直接归为 FP32 累加错误。

每个输出/cache/梯度及每个参数组都保留既有 strict 检查。参数组同时报告 raw FP32 和最终 leaf 的误差：RMSE、relative L2、max abs、原容差归一化误差分布、精确 nearest-rank p50/p90/p99/p99.9 和最差坐标。坐标同时包含参数内部索引和 flat parameter 全局索引。

逐元素 FLA 包络 `max(strict_budget_i,1.1*FLA_error_i)` 仅作定位信息，**不会改变本工具的 strict gate**。分布指标也不自动把失败改成通过；没有阈值扫描、长度相关容差或手动 `--atol` 参数。旧 strict 失败可以与整体误差更小同时存在，报告会同时保留两者。

## 独立投影实验

同一组 BF16 输入 X 与上游梯度 dY，使用独立 torch FP64 `dYᵀ @ X` 作为参考，对比：

- 全量 FP32 输出的乘积与按窗口 FP32 累加。
- 仅在最终转换一次 BF16。
- 每个窗口先转 BF16，再用 FP32 累加。
- 每个窗口先转 BF16，再用 BF16 累加。
- 普通 BF16 GEMM 输出。

如果本机 PyTorch 支持 BF16 GEMM 的 FP32 输出，就使用该 API；否则显式记录 FP32 GEMM fallback。这些是数值诊断，不做速度比较。它们可以区分不同舍入步骤的影响，**不代表已捕获真实 GDN 中间投影操作数，也不能单独证明完整模块误差来自某一步**。

默认投影 operands 始终 BF16，哪怕完整模块选择 `--dtype float32`，报告明确记录这一点。只需要完整 FP32 控制时用 `--scopes full`。

## 状态与本地验证

全部 strict 与边界检查通过才退出 0。任何数值/边界/基线失败保持诊断记录，退出 1，仍继续完成其余数值 case；执行异常会停止余下 case。缺少本地 torch/FLA/扩展/CUDA 退出 2，无伪造结果。安装但不兼容的 API 会报告 failed，不能冒充缺依赖。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_gradient_diagnostics.py
```

主机测试验证 quantile/坐标、严格门保留、原始 binding 的参数与 batch 布局、明确的网格边界和缺依赖处理。它们没有执行 CUDA 数值计算、真实 FLA、FP32 累加或硬件 BF16 舍入；GPU 结果须由上述脚本提供。
