本文描述独立 C++ CLI 后端。新增 PyTorch binding、直接官方 FLA 算子接口及主精度/速度验收见仓库根 README.md。

CUDA C++ GDN baseline for RTX 5090 / SM120
=========================================

本目录保持 shared_gdn 已固定的 NVlabs GDN 默认 attention 数学与参数结构，
只改变共享权重、执行顺序、检查点保存及重算调度。没有引入新的 attention 结构。
它是可独立编译的 C++17/CUDA correctness baseline 和可开关的优化实验。
不依赖 PyTorch、NumPy、Triton、CUTLASS、cuLA 或其他 Python 扩展；构建脚本不安装包。

当前验证状态
------------
本机为 Apple Silicon，没有 nvcc、CUDA runtime 或 NVIDIA GPU。
CPU native build 和完整前向/解析反向已经实际运行；GPU build.sh cuda 会明确失败，
不会自动下载工具链。CUDA 编译、SM120 上的数值、同步、race、速度、带宽、spill、
occupancy 和 cache 命中率均未在本机验证。没有声称比 FLA/cuLA 快。

results/verification_cpu.json 是实际 CPU 对照结果。CPU 与 CUDA baseline 使用
同一个 gdn_math.hpp，但 CPU 测试不能证明 CUDA launch、并行同步或硬件舍入正确。
同权重/同输入验证使用独立 Python 数学参考，以及之前执行原始官方函数体生成的
冻结 fixture；没有实际运行官方 PyTorch/FLA CUDA 软件栈。

第一版支持 FP32 与 FP64；FP64 用于数值验收。尚未实现 BF16 混合精度/Tensor Core
路径，也未实现 BF16 main_grad 存储。当前累计梯度存储类型与所选 T 一致，
这只是 baseline 选择，不代表训练梯度必须永久用 FP32 保存。

模型合同
--------
每轮为 x + GDN(RMSNorm(x))，同一套参数重复使用；各轮拥有不同的历史缓存。
对应官方默认分支：qk_norm=l2, use_mamba_gate=True, gate_fn=swish,
fuse_norm=True, elementwise_affine=True, num_kv_heads=num_heads,
use_residual=False, use_input_gate=False。不包含 MLP、embedding、LM head。
use_residual=False 关闭的是模块内部可选 D*v；外部 x+attention residual 仍保留。
D 参数保留但不参与计算，梯度为零；没有额外 RoPE 或 residual 缩放。

  n = RMSNorm(x, in_norm, eps)
  q,k,v = SiLU(causal_depthwise_conv(Wq*n, Wk*n, Wv*n))
  q = q/sqrt(sum(q*q)+1e-6)/sqrt(key_dim)
  k = k/sqrt(sum(k*k)+1e-6)
  alpha = exp(-exp(A_log)*softplus(Wdt*n + dt_bias))
  beta = sigmoid(Wbeta*n + beta_bias)
  S = alpha*Sprev + beta*k*(v - alpha*k^T*Sprev)^T
  r = q^T*S
  y = x + Wout*(RMSNorm(r, out_norm, eps)*SiLU(Wgate*n))

输出 norm 的 gain 长度为 value_dim，在 heads 之间共享。卷积权重 oldest→current，
无 bias；缓存保存 raw projection，不能改存经过卷积/SiLU 的值。
softplus 的线性阈值为20；q/k L2 epsilon 和 RMSNorm epsilon 分开。
数学相同不代表与另一种精度或不同 GEMM 归约顺序逐位一致。

文件
----
include/gdn_types.hpp    参数、缓存、工作区布局和 phase/job 定义。
include/gdn_math.hpp     CPU/CUDA 共用标量计算和完整解析 VJP。
include/gdn_backend.hpp  分配、compute、checkpoint/prefetch 的设备接口。
include/gdn_runtime.hpp  chunk-major forward 与反向波前、稀疏检查点重算。
src/backend_cpu.cpp     本机数值验收后端。
src/backend_cuda.cu     CUDA phase kernels、可选 shared staging/GEMM、stream events。
src/main.cpp            独立原生 runner，文件输入/JSON 输出用于验证和 profiling。
verify.py               同权重同输入的完整测试；只用 Python 标准库。
tests/math_gradcheck.cpp 独立有限差分及梯度累加/覆盖测试。
make_case.py            导出固定官方样例或可调配置，用于单独运行/分析 GPU。

本机运行（从项目根目录）
------------------------
  bash shared_gdn_cuda/build.sh cpu
  PYTHONDONTWRITEBYTECODE=1 python3 shared_gdn_cuda/verify.py --backend cpu \
    --report shared_gdn_cuda/results/verification_cpu.json
  bash shared_gdn_cuda/build.sh gradcheck

verify 默认包括 FP64/FP32，固定官方 fixture，不同 chunk/stride，非零入口/出口
状态梯度，短卷积边界，prefill→decode，512-token 全量 BPTT 和32,768-token
prefill/decode。--long-length 0 --backward-length 0 可关闭两个较长测试。
FP64 容差 atol=3e-9, rtol=2e-9；FP32 atol=5e-4, rtol=3e-3；报告保存实际误差。

在已有 CUDA 工具链的 RTX 5090 机器上
------------------------------------
需要能编译 sm_120 的 nvcc（CUDA 12.8开始支持），以及匹配的 NVIDIA 驱动。
代码不使用 SM100 的 tcgen05/TMEM 指令，不把 B200 kernel 直接当成5090 kernel。

  bash shared_gdn_cuda/build.sh cuda
  PYTHONDONTWRITEBYTECODE=1 python3 shared_gdn_cuda/verify.py \
    --binary shared_gdn_cuda/build/gdn_cuda --backend cuda \
    --report shared_gdn_cuda/results/verification_cuda.json

CUDA 测试额外分别覆盖缓存优化、搬运 overlap、两者同时开启；较大的矩阵用例
触发 tile 路径，小 fixture 触发 whole-parameter shared staging 路径。
建议先通过测试，再对相同 case 比较优化开关的耗时和 DRAM traffic。

导出独立测试案例：
  PYTHONDONTWRITEBYTECODE=1 python3 shared_gdn_cuda/make_case.py --fixture \
    --output shared_gdn_cuda/build/fixture.bin --chunk-size 2 --state-stride 3
  shared_gdn_cuda/build/gdn_cuda --input shared_gdn_cuda/build/fixture.bin \
    --output shared_gdn_cuda/build/gpu_result.json --backend cuda --precision float

导出较大矩阵案例（不建立 Python AD 图）：
  PYTHONDONTWRITEBYTECODE=1 python3 shared_gdn_cuda/make_case.py \
    --output shared_gdn_cuda/build/profile.bin --dim 64 --heads 4 --key-dim 12 \
    --value-dim 24 --loops 4 --length 256 --chunk-size 64 --state-stride 2
  shared_gdn_cuda/build/gdn_cuda --input shared_gdn_cuda/build/profile.bin \
    --output shared_gdn_cuda/build/profile_result.json --backend cuda --precision float \
    --cache-weights --overlap

如果目标机器已经有 compute-sanitizer，可在上述 runner 命令前加
compute-sanitizer --tool memcheck --error-exitcode 1，分别再运行 racecheck 和
synccheck。只有工具实际运行并通过后，才可以声称验证了这些 GPU 行为。
forward_ms/backward_ms 是同步后的 host wall time，含 launch 调度；不是独立
kernel latency，也不是完整模型训练吞吐。输出序列化和输入文件读取不计入它们。

执行、状态和内存
----------------
Prefill：chunk 外循环、loop 内循环，每次从真实入口 recurrent/conv state 计算。
当前 chunk 的 hidden 用两个设备缓冲复用；共享权重只分配和上传一次。
QKV/control 投影按 token/channel 并行。基线 recurrence 每个 head 一个 job，
该 head 内沿时间顺序递推；这保证简单可审查，但不是高吞吐 chunk-WY 算法。
输出投影和下一轮都使用完整正确 hidden，全局历史能改变每一轮 Q/K/门控。

Decode：mode=2 强制每次一个 token，沿所有共享 loops 更新各自缓存。
缓存可直接接续 prefill，包含 L 份矩阵状态与三路短卷积历史，不保存历史 KV 序列。
当前 decode 复用正确性 phase kernels，尚未进行低延迟 fusion/CUDA Graph 优化。
CLI 的输入/输出经过 host，仅用于测试；一次 run 内缓存始终在所选 backend 上。
继续另一个 run 必须传回该 cache，并使用同一组权重。权重更新后需重新 prefill。

训练：保存 h0..hL 数值边界到设备 global memory，以及每 state_stride 个 chunk
的入口 recurrent/conv state。重算期间只保存当前 chunk 的逐 token S 与其他内部
量。Backward 逆 chunk、逆 loop，carry 完整 state/conv cotangent，求 input、
parameter 和 initial-cache 梯度；不 detach、不截断 BPTT、不丢出口缓存梯度。
稀疏 checkpoint 恢复时重放较早 chunk 只用来建立入口状态；该重放不会重复计梯度。

设 C=chunk容量、N=长度、L=loops、P=参数量，单轮 cache 大小为
  S = H*K*V + (conv_size-1)*H*(2*K+V) scalars。
持久 cache 为 L*S，和 N 无关。
训练 hidden tape 为 (L+1)*N*D scalars；state tape 为
  L*ceil(ceil(N/C)/state_stride)*S scalars。
局部工作区含 (C+1)*H*K*V 的状态及 O(C*(D+H*(K+V))) 的投影/梯度数组，
其容量不随 N 或 L 增长。还有整段输入/输出梯度、O(C*D)双缓冲、一份 W、一份 dW。
因此长上下文只保证局部工作区有界，不声称所有设备/host存储都与 N 无关。
原生 runner 先载入整条输入；容量不足时调用方可分段续接 cache，训练 tape仍需保存。

原始短卷积历史在启动时左补零，native 固定长度缓存包含这些存储槽。
Python 对照只对最初实际存在的历史槽比较 dinitial；不存在的 padding 不是原始
模型的可微输入。输出缓存及所有实际历史槽都会验证。

已实现的可选优化及边界
----------------------
--cache-weights：支持时给权重设置 L2 access-policy preference（查询容量并截断）；
这不是 cache 锁定。对于总参数字节数≤8KiB，CTA 合作加载到 shared memory，
在本次 kernel 的多个 jobs 间复用。它不会让 W 跨 kernel 永久留在 shared memory。
参数大于8KiB且 chunk tokens≥16时，投影/O 和矩阵 dW 使用16×16 shared-memory
tiles。dW 在寄存器中沿 token 维累加后写回一次，每个参数只有一个 owner，
不使用 atomics，也不产生每轮一整份 dW。其余逐元素参数沿用标量归约。
这是普通 scalar CUDA GEMM，不是 Tensor Core/CUTLASS 性能版本。

dW 跨 chunk/loop 累积在同一设备 allocation 中；寄存器局部和只活到当前 kernel
结束。尚未实现跨所有 loops 的 persistent register/shared dW，也没有承诺全量
W+dW 能同时驻留片上。没有自制跨 CTA 自旋屏障。

--overlap：两个 streams 和独立 events 控制 checkpoint 写出与下一份 hidden
预取。覆盖 pingpong 源之前等待 snapshot；使用 staging 之前等待预取；复用
staging 前等待旧 reader。compute 顺序保障所有 recurrence/反向依赖。
这些是 device-global↔device-global D2D copies，不是 CPU offload，也不是
GDDR7→shared 的 TMA/cp.async pipeline。它可能增加 traffic，实际能否隐藏延迟、
是否比直接访问 tape 快，必须在目标机测量。当前代码不保证中间零片外访存。

RTX 5090 片外显存是 GDDR7。训练边界保存默认就在GPU显存，不经过PCIe到CPU。
尚未实现多GPU transport、packed batches、padding mask、optimizer或分布式训练。
跨 rank 精确执行仍需要每轮正确的 recurrent/conv边界依赖，不能解释成零通信CP。

下一步应由5090实测决定：chunk-WY/Tensor Core prefill、并行 recurrent kernel、
decode fusion、BF16/FP32混合精度、dW tile跨更多ready贡献复用、真正global→shared
异步stage。优化需同时记录端到端训练时间、DRAM字节、L2命中、spill和occupancy。

参考来源
--------
数学固定版本和原始源码hash详见 ../shared_gdn/upstream/manifest.json。
NVlabs: https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921
FLA: https://github.com/fla-org/flash-linear-attention
cuLA: https://github.com/inclusionAI/cuLA
阅读了 FLA chunk/state/VJP 和 cuLA 的目标/接口说明，没有引入或安装这些依赖。
当前 cuLA README 目标列为 SM90/SM10X，不能据此推断其全部路径支持 SM120。
CUDA 12.8 SM120编译支持：
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/
L2 persistence语义：
https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
