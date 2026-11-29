# Native 固定计划、搬运重叠与真实访存

本工具支持同一报告的原生 variant 和 `--variant fla` 官方 FLA 基线。它读取 `benchmark.py` 已完成行中的 `native_options`、`native_schedule` 和未 instrument 的速度/显存，重放同一个配置，不重新 autotune。输入、权重、cotangent、seed、batch/length 的 RNG 消耗顺序一致；decode 还使用报告中的 `native_prompt_schedule` 建立同样的前缀。源码摘要、torch/CUDA/GPU 必须与 benchmark 相同；原生路径还核对 binding ABI 与扩展二进制，FLA 路径核对已安装 FLA 源码和精度元数据。旧报告缺少这些字段时应重新测速。

`profile_cache.py --benchmark-report ...` 是实际执行入口；`native_traffic collect` 管理外部 profiler、唯一 NVTX range、原始文件及 SHA256。不会安装 torch、FLA、CUDA 或 Nsight，不会改容差。缺少 profiler 返回 unavailable/退出 2；权限、计数器、schema、来源不匹配或执行失败返回 failed/退出 1。有限但未通过精度的已测行只有显式 `--allow-diagnostic` 才可分析，输出始终保留 diagnostic 标签。

先完成矩阵中的一个 benchmark，以下 `RUN.json` 替换为该 case 的 benchmark 报告。每次采集必须使用新输出前缀：

```bash
python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant native_window_autotuned \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool nsys --output-prefix reports/profiles/base_systems

python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant native_window_autotuned_overlap \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool nsys --output-prefix reports/profiles/overlap_systems

python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant native_window_autotuned \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool ncu --output-prefix reports/profiles/base_counters

python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant native_window_autotuned_overlap \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool ncu --output-prefix reports/profiles/overlap_counters
```

官方 FLA 的 DRAM/L2 和时间线必须独立采集同一基线行，例如：

```bash
python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant fla \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool nsys --output-prefix reports/profiles/fla_systems

python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report RUN.json --variant fla \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool ncu --output-prefix reports/profiles/fla_counters
```

FLA 调用的是 benchmark 原本的 `fla_loop` 与普通 autograd，包括相同 BF16 舍入及共享梯度策略；没有换成原生核心或另一套调度实验。FLA decode 使用同样的官方 recurrent 路径，仅推理，不对其求梯度。原生训练检查点重算与普通 FLA autograd 的策略差异仍保留、仍需披露。FLA 的 FP64 gate 失败也必须显式 `--allow-diagnostic`，不能把有限但失败的基线标为精度合格。

同一命令也支持 `prefill / backward / decode`。每个 profile 只有一个稳态样本；setup、预热和 backward-only 建图排除在 range 外，checkpoint 重算在 backward 内。range 在设备完成及 transfer-stream join 后结束，避免只截取 CPU 提交期间的 GPU 工作。需要重复 profile 时使用不同前缀，不把多次 replay 的记录直接相加。

## 读数及边界

| 输出 | 含义 |
| --- | --- |
| `unprofiled_speed_memory` | 关联原 benchmark 速度和显存，唯一可用于正常速度对照的数字 |
| `kernel_sum_ns` / `kernel_union_ns` | 所有 kernel 时长之和 / 时间并集；并发 kernel 不重复计入并集 |
| `copy_sum_ns` / `copy_union_ns` | 所有 copy-engine 事件的时长之和 / 并集 |
| `logical_d2d_bytes` | Nsight 记录的 D2D 拷贝 payload，不是 DRAM 读写字节；边界截断时设 null |
| `copy_compute_intersection_ns` | D2D 时间并集与 kernel 时间并集的交集 |
| `d2d_time_overlapped_fraction` | 上述交集 / D2D 并集；没有 D2D 时为 null，不冒充 100% 隐藏 |
| `uncovered_kernel_copy_time_ns` | range 内没有所选 kernel/copy 的时间；可能包括 memset、同步及其他活动，不能直接等同于 Python 或 CPU 开销 |
| NCU `dram_read/write_bytes` | 唯一 NVTX range 中 kernel 的实际 DRAM counters；不含独立 copy-engine 数据 |
| NCU `l2_read/write_bytes` | 实际 sector counters ×32；不是唯一字节或驻留量 |
| `optional_per_kernel_metrics` | 该 GPU/NCU 提供的 Tensor Pipe、SM、DRAM、L2 吞吐及 kernel 时长；保留单位和 invocation，百分比不相加 |

普通 global buffer 的 D2D copy 与 kernel 同时执行，只能证明时间上重叠；它们可能争用带宽。判断有效收益必须回到未 instrument 的固定计划 overlap on/off 完整训练时间。不要把 D2D payload 和 kernel DRAM bytes 相加，称作总 DRAM：二者不是同一层级的计数。

NCU 可用计数器会先通过 `--query-metrics` 发现。四项基本 DRAM/L2 计数器缺一即失败；可选 Tensor/SOL 指标缺失则明确列出，绝不从 `wy_tensor_*` 开关推断硬件利用率。kernel 名称及时长保留用于区分 GEMM/WY/shell/copy 等阶段，工具不凭名称伪造算子分组或瓶颈结论。

Nsight Systems 使用 SQLite 的 `NVTX_EVENTS`、kernel、memcpy 表，按唯一 range、serialized process ID、CUDA device 和 kernel context 过滤。缺少必要身份列或重复 range 会失败。没有 memcpy 表时明确标记；copy-kernel fallback 仍计在 kernel 时间，不能说“没有搬运”。不支持的 Nsight SQLite schema 会显式报错并保留原始文件。

主机测试：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_native_traffic.py
```

这些测试使用合成 SQLite，覆盖重叠/去重、边界裁剪、跨进程/设备/context 过滤、缺失 schema、来源与二进制校验、诊断门控及缺工具。它们没有执行 GPU/NCU/Nsight Systems。

参考：[Nsight Systems SQLite schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)、[Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/)、[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)、[Nsight Compute counters](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。


## 从矩阵收集固定配置

`experiment_matrix collect` 可按显式 case ID、phase 和工具列表有界调用本采集器，默认最多 12 个任务；每次新建收集目录并校验原报告与原始 artifact 的 hash。用法见 [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md)。原 strict、逐元素 `fla_comparable` 和显式 `fla_distribution` 的资格分别按实际所选政策处理；失败只能用显式 diagnostic 模式分析，不能被硬件采集改写成通过。
