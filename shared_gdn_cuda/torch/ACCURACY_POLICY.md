# 精度政策：严格门、逐元素比较与误差分布

这三个判定回答不同问题。默认仍为 `strict`；原有 atol/rtol、逐元素政策和 1.10 比较因子均未提高。新政策必须显式选择，不在拒绝候选后自动切换。

| 名称 | 检查对象 | 通过的含义 |
| --- | --- | --- |
| `strict` v1 | 每个元素相对同输入 FP64 oracle 的原预算 | 满足原工程精度门 |
| `fla_comparable` v1 | 相同坐标的 native/FLA 误差包络，加每组 RMSE | 满足原逐元素 FLA 比较门 |
| `fla_distribution` v1 | 每张量及每个参数组的归一化误差分布与极值 | 分布指标与 FLA 相近；不等于前两者通过 |

BF16 的不同舍入路径可能在不同坐标产生误差。native 整体 RMSE、max abs 更好，不代表每个坐标都比 FLA 好；FLA 某个坐标恰好误差很小，也不自动证明 native 在该坐标存在实现错误。新政策比较固定的分布统计量，同时保留原逐元素失败位置，以便继续定位。

## 固定分布判定

对每个元素，先用**原 strict 预算**归一化：

```text
budget_i = original_atol + original_rtol * abs(oracle_i)
z_native_i = abs(native_i - oracle_i) / budget_i
z_fla_i    = abs(fla_i    - oracle_i) / budget_i
```

然后逐项检查 RMS、p50、p90、p99、p99.9 和 max：

```text
stat(z_native) <= max(1, 1.10 * stat(z_fla))
```

分位数取完整张量的 nearest rank `sorted[ceil(q*n)-1]`，不抽样、不扫描阈值。同时保留绝对误差保护：RMSE 与 max abs 分别不得超过对应 strict budget 统计量和 1.10 倍 FLA 同项的较大值。所有输出、cache、dX、dInitial、dparams，以及每个具名参数梯度切片都必须通过，不能用整体平均掩盖一个参数组失败。非有限值、缺参考或形状不匹配拒绝。

这是单独的工程比较政策；它允许误差位置不同，因此可以在旧逐元素政策失败时通过。报告明确保留 `strict_native_passed`、`strict_fla_passed`、`pointwise_policy_passed`、超包络数量/最差位置和每项分布检查。`policy_reference_valid` 只表示参考可用，不表示候选通过。`policy_speedup_vs_fla` 仅表示选定政策下的速度，不称为原严格门合格速度。

该政策不是训练质量证明。固定多个 seed、长上下文、多轮、极端门控与任务损失检查仍有必要；不存在单次校准覆盖全部训练数据的保证。聚合指标改善也不能排除实现错误，须结合[梯度诊断](GRADIENT_DIAGNOSTICS.md)检查数据路径。

## GPU 执行

先独立验证，然后调优；没有容差覆盖参数：

```bash
python3 -m shared_gdn_cuda.torch.test_wy_core \
  --dtype bfloat16 --precision direct --accuracy-policy fla_distribution \
  --report reports/wy_distribution.json
python3 -m shared_gdn_cuda.torch.benchmark \
  --dtype bfloat16 --matmul-precision bf16 --accuracy-policy fla_distribution \
  --lengths 2048 8192 --batch-sizes 1 8 \
  --variants native_window_autotuned --autotune-objective training \
  --warmup 5 --repeats 20 --report reports/bf16_distribution.json
```

严格政策失败仍可另用 `--diagnostic-timing` 测固定配置，报告保留失败、退出非零，不能获得合格加速比。Autotune 无合格候选仍失败，不使用诊断计时绕过校验。

本地标准库测试覆盖交叉舍入误差、少量大误差、分位数恶化、参数组隔离、近零参考及溢出。未在本机执行 torch/FLA/CUDA；是否满足新分布政策以及真实速度，由 GPU 报告决定。
