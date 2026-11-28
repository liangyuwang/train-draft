独立 CUDA C++ GDN runner
========================
主入口是 PyTorch 完整 hidden-state 模块，官方 FLA 精度/速度测试、session用法和
独立优化开关详见根 README.md；真实 GPU profiling 见 torch/PROFILE.txt。
本文件描述无 PyTorch 的数学验收与 CLI。所有脚本只用已有工具，不安装包。

验证边界
--------
本机 Apple Silicon，无 torch、FLA、nvcc 或 NVIDIA GPU。已运行 CPU 数学、解析
反向、compact workspace、容量规划测试；CPU 结果不能证明 CUDA 编译、并行同步、
GPU 数值或加速效果。results/verification_cpu.json 与 ../reports/local_validation.json
记录实际检查。未声称比 FLA 快。

CUDA 后端包含 cuBLAS、协作 recurrence、严格FP32 chunk-WY及其解析反向和可选L2预热。默认 FP32 GEMM pedantic，
--allow-tf32 显式请求可使用 Tensor Core 的 TF32；FP64 保持 FP64。完整模块支持BF16权重/loop激活与FP32 state/dW；详见根README。
不使用 SM100-only tcgen05/TMEM 指令；SM120/SM100/SM90分别编译，均待实机验收。

数学合同
--------
每轮为 x + GDN(RMSNorm(x))；所有 loops 共享参数，各轮历史状态独立。

  n = RMSNorm(x, in_norm, eps)
  q,k,v = SiLU(causal_depthwise_conv(Wq*n, Wk*n, Wv*n))
  q = q/sqrt(sum(q*q)+1e-6)/sqrt(key_dim)
  k = k/sqrt(sum(k*k)+1e-6)
  alpha = exp(-exp(A_log)*softplus(Wdt*n + dt_bias))
  beta = sigmoid(Wbeta*n + beta_bias)
  S = alpha*Sprev + beta*k*(v - alpha*k^T*Sprev)^T
  r = q^T*S
  y = x + Wout*(RMSNorm(r, out_norm, eps)*SiLU(Wgate*n))

保持 NVlabs 默认分支 qk_norm=l2、use_mamba_gate=True、gate_fn=swish、
fuse_norm=True、elementwise_affine=True、num_kv_heads=num_heads、
use_residual=False、use_input_gate=False。use_residual=False只关闭内部可选D*v，
外部residual仍保留。D参数保留且梯度为0。无MLP、RoPE、额外residual缩放。
输出norm gain长度value_dim，在heads间共享；卷积无bias、oldest→current顺序，
cache存raw projection。softplus线性阈值20，q/k与RMSNorm的epsilon独立。

核心衰减/delta/read流程对齐官方FLA。完整模块外围保留beta bias，FLA比较实际
调用其GDN算子并使用相同外围计算，不称为未经修改的FLA完整层。数学相同不要求
不同GEMM/WY归约逐位一致。CPU oracle是独立Python数学参考及冻结fixture。

构建与本机检查（仓库根目录）
----------------------------
  bash shared_gdn_cuda/build.sh cpu
  PYTHONDONTWRITEBYTECODE=1 python3 shared_gdn_cuda/verify.py --backend cpu \
    --report shared_gdn_cuda/results/verification_cpu.json
  bash shared_gdn_cuda/build.sh gradcheck
  bash shared_gdn_cuda/build.sh rule-gradcheck
  bash shared_gdn_cuda/build.sh compact-check
  bash shared_gdn_cuda/build.sh cache-plan
  bash shared_gdn_cuda/build.sh wy-gradcheck
  bash shared_gdn_cuda/build.sh workspace-check
  bash shared_gdn_cuda/build.sh batch-check
  bash shared_gdn_cuda/build.sh mixed-check
  python3 tests/check_binding_schedule.py
  python3 tests/check_batch_binding_schedule.py
    python3 tests/check_wy_cuda_schedule.py

默认CPU对照包含FP32/FP64、同权重fixture、chunk/stride、非零初末状态梯度、
短卷积、空序列、512-token完整BPTT和32768-token prefill/decode。
compact-check在ASan/UBSan下比较full/compact/chunk/decode，cache-plan检查
窗口截断、偏移、硬件上限和非法配置；都不需要PyTorch或CUDA。
check_binding_schedule动态提取实际binding调度函数，在host tensor adapter上与
CPU runtime比较，验证缓冲索引/重算；不验证PyTorch allocator或CUDA streams。

GPU独立构建
-----------
需要现有的nvcc、cuBLAS和匹配驱动。5090须工具链支持sm_120（CUDA12.8起）。
  bash shared_gdn_cuda/build.sh cuda
  # H100/H200: GDN_CUDA_ARCH=sm_90 bash shared_gdn_cuda/build.sh cuda
  # B200:      GDN_CUDA_ARCH=sm_100 bash shared_gdn_cuda/build.sh cuda
  python3 shared_gdn_cuda/verify.py --binary shared_gdn_cuda/build/gdn_cuda \
    --backend cuda --report shared_gdn_cuda/results/verification_cuda.json

主GPU验收仍应执行根README里的真实FLA测试；verify.py不是FLA软件栈测试。
导出fixture并运行：
  python3 shared_gdn_cuda/make_case.py --fixture \
    --output shared_gdn_cuda/build/fixture.bin --chunk-size 2 --state-stride 3
  shared_gdn_cuda/build/gdn_cuda --input shared_gdn_cuda/build/fixture.bin \
    --output shared_gdn_cuda/build/gpu_result.json --backend cuda --precision float \
    --gemm cublas --cache-weights --prewarm-weights

CLI独立选项：
  --gemm scalar|tiled|cublas     矩阵算法；默认cublas
  --parallel-shell              FP32 warp协作norm/gating及反向；默认关闭
  --serial-recurrence           仅关闭直接递推路径的CTA/head协作
  --recurrence auto|recurrent|wy 默认auto；单token总走recurrent
  --window-size 0               0使用case文件chunk_size，否则覆盖为窗口容量
  --wy-chunk-size 32            WY微块，支持16/32/64；独立于window
  --wy-value-tile 0             boundary列宽；0容量启发式，或1/2/4/8/16/32
  --wy-tensor-warps 1           BF16x6 CTA列warp数，支持1/2/4
  --param-grad-rows 256         非矩阵梯度partial行宽，支持128/256/512
  --wy-min-tokens 256           auto在当前窗口达到此长度时使用WY
  --allow-tf32                  仅适用于cuBLAS；FP64不受影响
  --cache-weights               L2 access-policy preference
  --prewarm-weights             loop前真实读取选定权重窗口
  --stage-weights               <=8KiB参数在标量phase内shared staging
  --overlap                     D2D checkpoint/prefetch copy-stream实验
  --l2-fraction 0.5             L2预算比例，范围(0,1]
  --l2-window-bytes 0           可选窗口上限；0为自动
  --l2-offset-bytes 0           4-byte对齐的参数窗口起点

缓存/预热不切换矩阵算法。JSON记录requested选项、窗口、预热字节/次数及coverage。
预热是实际ld.global.cg读取，不改变权重；persisting只是优先级提示，不锁住L2。
超过预算时只覆盖子集。window/full_coverage不是实测命中率，DRAM/L2测量见PROFILE。

安装了compute-sanitizer时可在命令前加：
  compute-sanitizer --tool memcheck --error-exitcode 1
并分别执行racecheck、synccheck。未运行不能声称通过GPU race/sync验证。
CLI包含host文件输入/JSON输出，仅用于验证；不代表PyTorch异步session端到端吞吐。
CLI forward_ms/backward_ms是同步host时间；前向包含prepare_weights/预热，
但不含backend创建和权重上传，不能据此估计完整首次setup成本。主benchmark
另行报告session设置和首次执行成本。

状态、重算、存储
----------------
按chunk→loop前向，逆chunk→逆loop反向；切点携带真实recurrent/conv状态。
所有层可使用完整历史改变下轮Q/K/gates。与零通信CP近似无关。
持久cache为每loop一份矩阵+三个raw短卷积历史，不存完整历史KV序列；更新权重
后旧cache不再表示新模型历史，须重新prefill。

令C=chunk容量、N=长度、L=loops、P=参数量：
  S = H*K*V + (conv_size-1)*H*(2*K+V)
  cache = L*S
  hidden训练tape = (L+1)*N*D
  state训练tape = L*ceil(ceil(N/C)/state_stride)*S
普通forward/replay工作区不含逐token S/error/反向scratch，仅保留双state槽和
投影数组。CUDA协作recurrence将活跃S放在shared；协作backward将dS放在shared。
直接递推当前窗口的反向重算需要(C+1)*H*K*V token状态。WY改为微块边界
S/dS及O(N_window*H*(microchunk+K+V))的因子/局部VJP scratch，不保存逐tokenS。
例D256/H4/K64/V96/C256/FP32，full工作区34195968B，compact4420608B。
这是布局容量，不是测得的显存traffic。训练tape仍随L*N增长。

PyTorch session复用workspace/handles/events。前向直接读输入块，cache交换
代替逐层复制；反向直接读dy和tape（overlap=False）、直接写loop0的dx。各次
调用的tape、输出和state不作为可覆写的session scratch。正常会话调用只join
transfer events，不host synchronize；close时同步恢复策略。完整生命周期见README。
完整PyTorch模块支持dense [B,T,D] / cache [L,B,S]，batch_tile限制活跃样本工作区，
投影合并B*N行、卷积/递推保留独立历史，矩阵梯度向同一dW求和；详见根README。
独立CLI文件格式仍为单序列（批量数学通过batch-check验证），保留较保守的缓冲/host同步，适合数值验收，不是最佳调度性能入口。

cuBLAS投影、O、dx与矩阵dW独立于缓存开关；dW以beta=1累计到共享allocation。
非矩阵参数仍做解析归约。shared/register中的局部和不跨kernel永久保存，未实现
persistent全量dW。不能保证全量权重/梯度常驻SRAM。QKV/tape/局部状态仍在global。
原recurrence协作CTA按K/V分工，时间仍串行；新WY按微块并行准备/读出/局部VJP，
微块边界按head/value tile传递。BF16存储与投影计算策略已实现；稠密affine scan和低延迟decode融合尚未实现。cuBLAS可以增加部分阶段kernel数量，不宣称总launch数必降。

overlap是GPU global↔global D2D事件流水，不是CPU offload、TMA或cp.async。
显存搬运可能增加，必须独立对照测量。RTX5090显存为GDDR7；这里沿用训练中常说
的HBM/片外访存概念，不表示5090采用HBM。未实现多GPU transport/optimizer。

主要代码
--------
include/gdn_math.hpp          共享标量数学和完整VJP
include/gdn_types.hpp         参数/cache与compact/full workspace布局
include/gdn_cuda_compute.cuh  cuBLAS与协作shared S/dS kernels
include/gdn_cache_plan.hpp    无CUDA依赖的缓存容量计划
include/gdn_wy_math.hpp       exact WY因子、转置求解、解析VJP
include/gdn_wy_cuda.cuh       跨微块CUDA局部任务和shared边界S/dS
include/gdn_workspace.hpp     dispatch相关工作区及溢出检查
WY_DESIGN.md                 数学推导、精度与访存边界
src/backend_cuda.cu          独立策略、真实预热、stream/event与compute调度
include/gdn_runtime.hpp       独立CLI调度
 torch/binding.cpp           current-stream/session调度与autograd tape
 torch/module.py             hidden-state SharedGDN与WeightCacheSession
 torch/autotune.py           显式启动测量、精度/容量筛选及配置缓存（GPU待验证）

参考
----
版本/来源hash：../shared_gdn/upstream/manifest.json
NVlabs: https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921
FLA: https://github.com/fla-org/flash-linear-attention
cuLA: https://github.com/inclusionAI/cuLA
cuBLAS: https://docs.nvidia.com/cuda/cublas/index.html
L2: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html

ABI 9: independent core Tensor Core options
-------------------------------------------
--wy-tensor-backward: fused compensated state products and local dQ/dK products.
--wy-tensor-boundary: fused compensated forward/reverse boundary, fixed 16 value
columns, 1/2/4 warps, FP32 live state/adjoints and cooperative triangular solve.
--wy-parallel-solve: cooperative FP32 solve in the existing SIMT boundary path.
All are opt-in; CPU/FP64 references reject Tensor Core options. Decode remains
recurrent. No new full-sequence packed workspace. See root README for ABI 9
rebuild, unchanged accuracy gates, official FLA comparisons and GPU limitations.

ABI 10 direct BF16 throughput path
---------------------------------
--wy-precision fp32|bf16x6|bf16 selects local products.
--wy-core-precision bf16x6|bf16 selects enabled --wy-tensor-backward and
--wy-tensor-boundary products independently of local products. Direct BF16 uses
one MMA/operand pair tile, FP32 accumulation and no residual decomposition.
State/dstate/checkpoints/solve/shared dW remain FP32. CPU/FP64 rejects active
Tensor Core modes. No whole-sequence packed copy is introduced.
Official FLA-comparable accuracy policy and startup tuning live in the PyTorch
module/benchmark, documented in the root README. GPU validation is outstanding.
