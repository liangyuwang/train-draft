# train-draft：共享权重 GDN CUDA 实验

`dev-shared-attn` 分支包含 RTX 5090 / SM120 的 CUDA C++ 实现、PyTorch autograd binding，以及**实际调用官方 FLA**的精度和速度对比。没有自动安装或下载依赖的步骤。

本机只有 Apple Silicon C++/Python 环境：CPU 数学检查已运行，CUDA/PyTorch/FLA 的编译、GPU 精度与性能尚未验证。`reports/local_validation.json` 记录实际执行边界；不要把 CPU 结果当成 GPU 验收。

## 以官方 FLA GDN 算子为数学规范

低层接口直接对齐 `fla.ops.gated_delta_rule`，支持如下分支：

- Q/K `[B,T,H,K]`，V `[B,T,H,V]`，`g`/`beta` `[B,T,H]`，状态 `[B,H,K,V]`。
- `g` 已是 log-decay，`beta` 已激活；Q/K 原样传入，`use_qk_l2norm_in_kernel=False`。
- 先衰减状态，再作 delta 更新，最后按 `scale` 读出：

```text
D_t = exp(g_t) * S_(t-1)
e_t = v_t - k_t^T D_t
S_t = D_t + beta_t * k_t * e_t^T
o_t = scale * q_t^T S_t
```

保留完整初始/最终状态梯度。固定 key-major 状态布局，不使用 input gate、负特征值 gate 扩展、GVA 或 packed sequences。分块只改变执行/保存/重算，不在切点重置状态。FLA 使用 chunk/WY 算法；本实现当前使用递推基线，两者实数数学相同，浮点运算次序不同，不要求逐位一致。

完整 attention 保留此前的模型合同：pre-RMSNorm、QKV 投影、causal shortconv+SiLU、Q/K L2、上述 GDN 算子、输出 RMSNorm/SiLU gate/O projection 和 residual。所有 loops 共享参数，每轮 cache 独立。外层模型有 beta bias，而当前 `fla.layers.GatedDeltaNet` 的对应投影不带 bias；因此完整模块对比明确采用“**官方 FLA 算子 + 相同外围模型计算**”，不会通过删除 bias 改模型来凑一致。

主精度和速度基线都是真实官方 FLA，不是本仓库的标量 reference。运行报告记录实际安装的 FLA 版本、源码 SHA256、可获得的 Git SHA、算子签名、dtype 与精度策略。调研时的 upstream commit 单独标注，不冒充你的安装版本。

## GPU 机器：构建与验收

使用机器上已有的 CUDA Toolkit（能编译 `sm_120`，至少 CUDA 12.8）、兼容的 CUDA PyTorch、setuptools，以及官方 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)。扩展构建不需要 ninja，不执行 pip。当前主对比为 FP32；native 额外支持 FP64 数学检查，尚未实现 BF16/Tensor Core。

在仓库根目录运行：

```bash
python -m shared_gdn_cuda.torch.build --arch 12.0

# 第一层：无 projection/norm/conv 的直接算子精度
python -m shared_gdn_cuda.torch.test_rule --report reports/rule_accuracy.json

# 第二层：共享 loops 的完整模块、状态与反向精度
python -m shared_gdn_cuda.torch.test_accuracy --report reports/attention_accuracy.json

# 分别测核心算子和完整模块；预热与编译不计入速度
python -m shared_gdn_cuda.torch.benchmark_rule --report reports/rule_speed.json
python -m shared_gdn_cuda.torch.benchmark --report reports/attention_speed.json
```

精度测试包含同权重/输入/状态、非零初末状态伴随量、各输入与共享参数梯度、切分透明、跨调用 cache 反向、prefill/decode 续接和长上下文。缺失环境时写 `unavailable` 并以2退出；数值或执行失败以1退出，不偷偷切换到 CPU 或其他 recurrence。旧 FLA 若没有需要的初末状态梯度，测试会明确失败，不用 detach 绕过。

FLA 的 fused-recurrent backward 在调研版本中未实现，decode 对比限定推理；训练/反向使用官方 chunk 算子。FP32 的 FLA Triton 内部可能使用 TF32 dot/solve，PyTorch 的 TF32 开关不能控制所有 Triton 指令。容差与实际误差都记录在报告中。

## PyTorch 用法

```python
import torch
from shared_gdn_cuda.torch.module import Config, SharedGDN

cfg = Config(dim=128, heads=2, key_dim=64, value_dim=96, loops=4)
model = SharedGDN(cfg, device="cuda", dtype=torch.float32,
                  chunk_size=64, state_stride=2,
                  cache_weights=True, overlap=True)
x = torch.randn(256, cfg.dim, device="cuda", requires_grad=True)
y, state = model(x)
y.square().mean().backward()  # model.weight.grad 为所有 loops 的累计梯度

with torch.inference_mode():
    y, cache = model(x.detach())
    next_y, cache = model.decode(torch.randn(1, cfg.dim, device="cuda"), cache)
```

独立核心算子：

```python
from shared_gdn_cuda.torch.rule import native_rule
# q/k/v/g/beta/initial 均是同设备 FP32 张量；支持初始/最终状态的 autograd。
o, final_state = native_rule(q, k, v, g, beta, initial,
                             scale=q.shape[-1] ** -0.5, chunk_size=64)
```

参数更新后旧 cache 不再对应新模型的历史，应重新 prefill。完整模块当前一次一条序列 `[T,D]`；低层算子支持 batch。两者只支持一阶反向，不支持 autocast 或 CUDA Graph capture。

## 保存、重算、片上复用与计时范围

完整模块按 chunk→loop 前向，逆 chunk→逆 loop 反向。训练保存 hidden 边界与稀疏 recurrent/conv 检查点，内部 QKV/gates/逐 token state 按块重算，不截断 BPTT。长序列仍需 O(loops × sequence × hidden) 的训练边界存储；局部工作区随 chunk 容量而非整段长度增长。

- `cache_weights=True`：可选 L2 偏好；小参数集每 CTA 载入 shared memory，大投影/dW 使用16×16 shared-memory tiles。dW 对 token 在局部累计后写回，共用一份跨轮参数梯度缓冲。没有宣称整个 W/dW 跨所有 loops 常驻 SRAM。
- `overlap=True`：双 stream 的设备 global-memory D2D checkpoint/预取，事件保护缓冲复用。这不是 CPU offload，也不是 TMA global→shared，可能增加显存流量。
- L2 策略退出时恢复旧 set-aside/普通优先级，防止影响后续 FLA 基线；这是 context-wide API，不适合与外部策略修改并发运行，基准按单线程执行。
- 完整模块 binding 在入口/出口同步，换取首版明确的 allocator/stream 生命周期；低层 rule 在 PyTorch current stream 上异步调度。两者性能结果分开报告。
- 当前 recurrence 每个 batch/head 由单个 owner 顺序推进，尚未做 FLA 式高吞吐 chunk/WY、Tensor Core、decode fusion 或跨 kernel persistent dW；不能预先假定比 FLA 快。

速度报告分别测 prefill、仅 backward、forward+backward（不含 optimizer）和 decode。仅 backward 每次创建新前向图并在计时外同步；decode 排除 prompt prefill。主数值为同步后的 host wall time，另报 CUDA event 区间与 PyTorch allocator peak；不是只挑单个 kernel 的时间。每组先通过精度门槛，再预热与计时。同 dtype、同输入、同权重；FLA 普通 autograd 与 native checkpoint/recompute 的内存策略会明确记入报告。

## 无 GPU 的辅助检查

```bash
bash shared_gdn_cuda/build.sh cpu
python shared_gdn_cuda/verify.py --report shared_gdn_cuda/results/verification_cpu.json
bash shared_gdn_cuda/build.sh gradcheck
bash shared_gdn_cuda/build.sh rule-gradcheck
```

辅助数学参考与冻结数值 fixture 在 `shared_gdn/`，只用于排错，不用于 FLA 速度对比。上游源码正文不随分支分发，保留来源 URL/hash；官方 FLA 从你的实际安装导入。

原仓库的 dataloader 配置仍在 `.gitmodules`，与本实验无依赖关系。
