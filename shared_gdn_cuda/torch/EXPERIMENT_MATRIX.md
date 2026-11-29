# 模型尺寸、激活 IO 与 Tensor Core 的分阶段实验

这一组实验检验三个问题：共享权重复用是否随模型尺寸变化；显式 checkpoint/prefetch overlap 是否降低完整训练时间；剩余成本主要来自计算、全局工作区 IO、D2D 搬运还是启动间隙。小模型与大模型都保留，不预设尺寸越大越好。

`experiment_matrix` 只组织已安装的工具。默认 `plan` 使用标准库生成清单，不 import torch、不分配 GPU 张量、不安装包、不构建扩展。`run` 每个 case 使用独立 benchmark 进程，保留日志和原始 JSON，不把失败、超时、缺工具或容量跳过计为通过。新版本 native CUDA 改动需要先按项目原有方式在 GPU 上重编译，runner 不会自动构建。ABI 仍为 10，因此 runner 还要求每个 native 测量行的 `session_stats.activation_io_schema==1` 及全部新 activation IO payload/call 字段；旧二进制缺这些字段时标记 `stale_extension`，后续 case 停止，整个矩阵保持 incomplete，并明确要求重编译。

## 测试矩阵

| preset | case 数 | 内容 |
| --- | ---: | --- |
| `smoke` | 2 | D128，B1，N512/W256，loops=1/4，先检查完整流程 |
| `primary` | 24 | D128/512/1024/2048；N8192/W2048；loops=1/4/16；先全部 B1，再 B8 |
| `geometry` | 12 | D1024；H8/K128/V128 与 H16/K64/V64；B1/8，loops=1/4/16 |
| `context` | 7 | D1024/B1/L4：N2048/8192/32768、W512/2048/8192、state_stride=1/2/4 的锚点及单因素变化 |
| `cache` | 12 | D128/1024/2048/4096，B1/N8192/W2048，L1/4/16，独立 cache hint 与 prewarm |
| `precision` | 4 | D128/1024，B1/N8192/W2048/L4，BF16 与严格 FP32 存储/计算控制 |
| `tensor` | 3 | D128/1024/2048，B1/N8192/W2048/L4，固定几何的 local/backward/boundary direct BF16 路径消融 |
| `fixed` | 18 | D512/1024/2048，B1/8，N8192/W2048，L1/4/16；不调优的 BF16 base/overlap 精确开关对照 |
| `warps` | 8 | D128/1024，B1/8，N2048/8192，L4；固定其它配置，仅比较 2/4 warps |
| `pressure` | 6 | D4096，B1/8，N8192/W2048，L1/4/16，明确的容量压力测试 |

除回归配置 `D128/H2/K64/V96` 外，宽度系列采用 `H=D/128,K=V=128`；D128 的比例不同，不把它直接拟合到纯 D 缩放曲线。`geometry` 固定总 Q/V 投影宽度，变化 head 数与每头状态维度。`state_stride` 只减少入口状态检查点，不减少各 loop 的 hidden tape；反向可能增加历史重放。

按实际参数布局计算，BF16 权重依次为 0.208、2.521、10.057、40.176、160.602 MiB。FP32 dW 是相应权重字节的两倍。显存容量包括 hidden、状态、梯度和工作区；权重大于/小于 L2 本身都不证明能加速。

默认每 case 测 `prefill/backward/forward_backward/decode`，内含官方 FLA 对照。原生与普通 FLA 的 activation 保存/重算策略不同，报告保留这一差别；只以端到端实现对照解释它，不能直接归因于某一个硬件优化。

## 执行顺序

先预览，再运行已有 GPU 环境中的小范围实验：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.experiment_matrix \
  --preset primary --output-dir reports/matrix_primary

PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.experiment_matrix run \
  --preset smoke --output-dir reports/matrix_smoke

PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.experiment_matrix run \
  --preset primary --output-dir reports/matrix_primary
```

`plan.json` 提供完整命令、稳定 case ID、参数/hidden/state 容量和已知 live allocation 下界。下界还考虑现有 benchmark 的 FP64 oracle；工作区、额外副本、保留快照和 allocator 开销未计入，**低于显存不保证能运行**。run 查询当前可用显存，下界超过默认可用量 85% 时明确跳过，绝不自动减小 B、N 或 loops。可用 `--capacity-limit-gib` 指定更小预算。

每个 case 默认超时 7200 秒，可通过 `--timeout-seconds` 设置。不要为跑完大尺寸而取消精度检查。主矩阵已有 B1→B8 顺序，可先 `--max-cases 12` 仅跑 B1，再以同一配置 `--resume` 继续完整 primary：

```bash
python3 -m shared_gdn_cuda.torch.experiment_matrix run \
  --preset primary --max-cases 12 --output-dir reports/matrix_primary
python3 -m shared_gdn_cuda.torch.experiment_matrix run \
  --preset primary --resume --output-dir reports/matrix_primary
```

也可用 plan 中的 `--case-id ID` 精确选择 case。相同输出目录已有 `matrix.json` 时必须明确 `--resume`，避免覆盖。只有源码、命令、参数、GPU/runtime/FLA/扩展二进制身份一致且原始报告 hash 完整的已完成 case 才复用。失败/跳过 case 会重试；每次尝试写入新目录。改变 GPU 或源码会使结果重新执行。

其余 preset 按需运行，建议使用独立目录：

```bash
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset geometry --output-dir reports/matrix_geometry
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset context --output-dir reports/matrix_context
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset cache --output-dir reports/matrix_cache
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset precision --output-dir reports/matrix_precision
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset tensor --output-dir reports/matrix_tensor
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset pressure --output-dir reports/matrix_pressure
```

## 本轮优先执行：固定配置隔离

`fixed` 使用显式固定的直接 BF16 配置，始终比较 `native_window_fixed_bf16` 与 `_overlap`。C64、2 warps、SIMT boundary value_tile4、parallel shell/参数归约及 parallel solve 保持相同，仅 overlap 不同；不执行 autotune，因此调优的精度门失败不会阻止我们诊断固定计划本身。它是预先声明的候选，不声称对每个尺寸最优。

```bash
python3 -m shared_gdn_cuda.torch.experiment_matrix plan --preset fixed \
  --output-dir reports/matrix_fixed
python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset fixed \
  --accuracy-policy fla_distribution --output-dir reports/matrix_fixed

python3 -m shared_gdn_cuda.torch.experiment_matrix run --preset warps \
  --accuracy-policy fla_distribution --output-dir reports/matrix_warps
```

默认仍保留严格门；示例显式选择新的、版本化的 `fla_distribution` 政策，原 strict 与逐元素 `fla_comparable` 结果不被改写。如果固定配置未通过选定政策，可另在新目录加 `--diagnostic-timing`，保留真实失败后采集有限结果的诊断速度。它不增加容差，不使失败结果成为合格加速。

`warps` 的 base 和 warp4 只有 `wy_tensor_warps` 不同。`fixed_plan_phase_comparisons` 分别报告 prefill、backward、forward_backward、decode 的原始样本与比例；**训练目标是完整 forward_backward，不能仅凭 prefill 较慢断言训练计划误选**。decode 的循环路径可能不使用 WY warps，它在此只是负对照。需要复测次序影响时，在新目录反转固定 variant 顺序；与原 autotuned 组比较时不要混同“固定 kernel”与“独立调优后的最佳计划”。

当前 matrix schema 为 2。旧 matrix 和旧源码报告必须重新跑，不能仅改 JSON schema 字段继续使用。

## 固定计划和精度合同

主矩阵默认使用 `native_window_autotuned` 与 `native_window_autotuned_overlap`。每 case 只调优一次，然后两者共享同一 kernel/精度/window/state_stride/batch 配置，仅 `overlap` 不同。runner 独立检查两个结果中只有这个开关变化，其他变化会使控制实验失败。`cache` 同理仅改变 `cache_weights` 或 `prewarm_weights`，不同时启用多个优化。所有命令传 `--autotune-fixed-window`，确保 context 轴请求的窗口与 stride 不被调优替换。

prefill/decode 没有训练 hidden tape，overlap 对这些阶段主要是负对照；训练收益以 `forward_backward` 为主，backward-only 保留 fresh forward 在计时区外的既有语义。autotuned presets 在每个尺寸独立调优，不能把 D128 的最优 tile 直接称为大尺寸最优；`fixed/warps` 不调优，专门隔离配置与尺寸。矩阵启动搜索默认使用 warmup=3/repeats=7，稳定性复测由 autotune 自身完成。

`tensor` preset 是固定几何候选比较，不声称这些配置已经调优。它使用 core_reference、local_bf16、grad_bf16、boundary_bf16、core_bf16、all_bf16，记录每个实际开关和执行计数。最终是否真的利用 Tensor Core、利用率及瓶颈，以 profiler 为准。

默认 `--accuracy-policy strict`，沿用 benchmark 现有预算，runner 不提供 atol/rtol 放宽参数，也不随长度/模型大小自动放宽。已有 `fla_comparable` 与新的 `fla_distribution` 只能显式选择且记录为不同实验政策。`--diagnostic-timing` 同样必须显式指定：有限但失败的结果可以做诊断，不能输出合格加速比。调优本身失败仍保留失败，不静默降级为另一个计划。

当前 benchmark 按 variant 顺序逐组执行，组内保留多次原始样本；它不是候选间随机交错计时。对决定优化方向的关键 case，应另用 `--variants native_window_autotuned_overlap native_window_autotuned` 反转 native 顺序、写入新的输出目录复测，观察温度、频率和运行次序影响。FLA 仍在 native 前测量，因此这项检查不能彻底消除 baseline 顺序偏差；不要仅凭时间近似平坦就断言 overhead-bound。

`matrix.json` 的原始结果保留 unprofiled host/event 时间、显存、plan、dispatch counters 与精度标签。任一 case 超时、OOM、精度失败、未完成或只完成 diagnostic 时，整组为 `incomplete` 并退出 1。缺本地依赖/CUDA 退出 2，未执行的 case 明确标注；完全合格退出 0。

## 真实搬运和硬件采集

每个有结果的 case 会生成 `profiling_todo`，其中包含 FLA 基线及每个 native variant/phase 的 `nsys` 和 `ncu` 命令。它们不自动执行，避免完整矩阵的 profiler replay 工作量掩盖正常测速，也不假设 Nsight 已安装。优先选 D1024/2048、L4、B1/8 的 base/overlap 配对；再选择长上下文和 cache 临界配置。

```bash
python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report CASE_BENCHMARK.json --variant native_window_autotuned_overlap \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool nsys --output-prefix reports/profiles/overlap_systems

python3 -m shared_gdn_cuda.torch.native_traffic collect \
  --benchmark-report CASE_BENCHMARK.json --variant native_window_autotuned_overlap \
  --phase forward_backward --length 8192 --batch-size 1 \
  --tool ncu --output-prefix reports/profiles/overlap_counters
```

使用不同 variant 重复同一 case，输出前缀必须唯一。NSYS 检查 D2D 与 kernel 的实际时间交集；NCU 检查 kernel 的 DRAM/L2 和可用的 Tensor/SM 指标。**D2D payload 不是 DRAM 字节，不能与 kernel counters 直接相加。** 相关定义与边界见 [NATIVE_PROFILE.md](NATIVE_PROFILE.md)。未采集 counters 的矩阵明确显示 `traffic_status=not_collected`，不推测访存量。

## 有界 profiler 收集与配对结果

已有 `matrix.json` 后，复制一个已完成 case 的 `case_id`，显式选择阶段与工具。以下示例对该 case 的 FLA/base/overlap 各执行 nsys 与 ncu，共 6 个任务；不重新 benchmark、不重新调优：

```bash
python3 -m shared_gdn_cuda.torch.experiment_matrix collect \
  --output-dir reports/matrix_fixed --case-id CASE_ID \
  --profile-phases forward_backward --profile-tools nsys ncu
```

必须提供 `--case-id`、`--profile-phases`、`--profile-tools`，默认最多 12 个任务。可用 `--profile-variants fla native_window_fixed_bf16 native_window_fixed_bf16_overlap` 选择行；需要更大收集时显式指定 `--max-profile-jobs`。每个任务使用现有 `--timeout-seconds` 上限。若选中的行是有限的精度失败诊断，必须另外传 `--allow-diagnostic-profile`；NCU/NSYS 缺失返回 unavailable，不安装任何工具。

每次收集生成独立 `traffic/collection-XXX/collection.json`，包含命令、原始文件 hash、来源、失败/超时、硬件结果和配对比较。`comparisons` 区分 FLA/native 实现对照和 native base/overlap 单开关对照。NCU 的 DRAM/L2 数字、NSYS 的 D2D/计算重叠、原 benchmark 的正常速度与显存分开保存，不能相加或相互替代。

完成只表示**本次显式选中的 profiler 行**采集齐全。整矩阵 benchmark 的原 pass/fail 状态不会改变；`completed_diagnostic` 不等于精度合格；未选择的行仍没有 counters。相同 case 多次采集写新目录，既有结果不覆盖；原 benchmark、源文件或 profiler 产物 hash 不匹配则失败。

## 大尺寸同 FLA 核心调度对照

plan/manifest 还提供 `same_fla_controls` 两组独立命令：D1024、D2048，B1，N8192/W2048，loops=1/4/16，三个 schedule 与 none/module checkpoint。它们**不会由 native matrix runner 自动执行，也不计入 native matrix 的通过率**。复制对应 `command` 和之后的 `counter_command` 执行即可；语义见 [FLA_SCHEDULE_EXPERIMENT.md](FLA_SCHEDULE_EXPERIMENT.md)。

这两组继续使用相同官方 BF16 核心和相同 FP32 局部 dW/共享累加壳层，额外 FP32 master 容量明确存在。它们用于判断大尺寸是否改变“执行顺序无收益”的观察；不能与 native 的梯度边界或 checkpoint 策略混为同一控制。

主机验证命令：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_experiment_matrix.py
```

主机测试验证计划、容量公式、命令合同、固定计划配对、失败/超时/缺依赖、来源与恢复逻辑。它们没有验证 CUDA 数值、性能、真实峰值显存、D2D 重叠或 DRAM/L2 流量。
