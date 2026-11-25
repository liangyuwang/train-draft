// CUDA correctness baseline and opt-in staging/pipeline experiments.
// This source is intended for nvcc -arch=sm_120. It contains no SM100-only
// tcgen05/TMEM instructions and does not require a Python CUDA package.
#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace gdn {
namespace {

inline void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}

template <class T> std::size_t byte_count(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::overflow_error("CUDA allocation/copy size overflows size_t");
    return count * sizeof(T);
}

// Compact parameter sets may be cooperatively staged once per CTA. This is
// bounded reuse inside one kernel, not whole-model persistent shared memory.
// Larger parameter sets use ordinary device pointers plus an optional L2 hint.
template <class T> __global__ void forward_kernel(
    int phase, std::size_t jobs, Config cfg, std::size_t tokens,
    const T* parameters, const T* input, const T* initial_state,
    T* workspace, T* output, T* final_state, std::size_t staged_parameters) {
    extern __shared__ double shared_storage[];
    T* shared_parameters = reinterpret_cast<T*>(shared_storage);
    const T* weights = parameters;
    if (staged_parameters) {
        for (std::size_t i = threadIdx.x; i < staged_parameters; i += blockDim.x)
            shared_parameters[i] = parameters[i];
        __syncthreads();
        weights = shared_parameters;
    }
    for (std::size_t job = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         job < jobs; job += std::size_t(blockDim.x) * gridDim.x)
        forward_job<T>(phase, job, cfg, tokens, weights, input, initial_state,
                       workspace, output, final_state);
}

template <class T> __global__ void backward_kernel(
    int phase, std::size_t jobs, Config cfg, std::size_t tokens,
    const T* parameters, const T* input, const T* initial_state,
    T* workspace, const T* output_grad, const T* final_state_grad,
    T* input_grad, T* initial_state_grad, T* parameter_grad,
    std::size_t staged_parameters, bool skip_matrix_gradients) {
    extern __shared__ double shared_storage[];
    T* shared_parameters = reinterpret_cast<T*>(shared_storage);
    const T* weights = parameters;
    if (staged_parameters) {
        for (std::size_t i = threadIdx.x; i < staged_parameters; i += blockDim.x)
            shared_parameters[i] = parameters[i];
        __syncthreads();
        weights = shared_parameters;
    }
    const ParamLayout layout(cfg);
    for (std::size_t job = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         job < jobs; job += std::size_t(blockDim.x) * gridDim.x) {
        if (skip_matrix_gradients && phase == 7 &&
            job >= layout.q && job < layout.beta_bias) continue;
        backward_job<T>(phase, job, cfg, tokens, weights, input, initial_state,
                        workspace, output_grad, final_state_grad, input_grad,
                        initial_state_grad, parameter_grad);
    }
}

constexpr unsigned matrix_tile = 16;

// output[token, out] = input[token, in] * weight[out, in]^T.
// Ordinary FP32/FP64 scalar arithmetic: these are tiled GEMMs, not Tensor Core
// kernels. Shared weights are reused across 16 token rows inside each CTA.
template <class T> __global__ void projection_kernel(
    std::size_t tokens, std::size_t inputs, std::size_t outputs,
    const T* input, const T* weight, T* output, const T* residual) {
    __shared__ T input_tile[matrix_tile][matrix_tile + 1];
    __shared__ T weight_tile[matrix_tile][matrix_tile + 1];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const std::size_t output_tiles = (outputs + matrix_tile - 1) / matrix_tile;
    const std::size_t token_tiles = (tokens + matrix_tile - 1) / matrix_tile;
    for (std::size_t tile = blockIdx.x; tile < token_tiles * output_tiles;
         tile += gridDim.x) {
        const std::size_t token_base = (tile / output_tiles) * matrix_tile;
        const std::size_t output_base = (tile % output_tiles) * matrix_tile;
        const std::size_t token = token_base + ty, out = output_base + tx;
        T accumulator = T(0);
        for (std::size_t start = 0; start < inputs; start += matrix_tile) {
            input_tile[ty][tx] = token < tokens && start + tx < inputs
                ? input[token * inputs + start + tx] : T(0);
            // Coalesced row-major weight load, transposed only in shared SRAM.
            weight_tile[tx][ty] = output_base + ty < outputs && start + tx < inputs
                ? weight[(output_base + ty) * inputs + start + tx] : T(0);
            __syncthreads();
#pragma unroll
            for (unsigned k = 0; k < matrix_tile; ++k)
                accumulator += input_tile[ty][k] * weight_tile[k][tx];
            __syncthreads();
        }
        if (token < tokens && out < outputs) {
            const std::size_t at = token * outputs + out;
            output[at] = accumulator + (residual ? residual[at] : T(0));
        }
    }
}

// gradient[out, in] += sum_token(output_grad[token, out] * input[token, in]).
// Every dW element has one owner and one write per chunk. Its accumulator stays
// in a local scalar across the token reduction; the global dW buffer is shared
// by all loops. No atomic partial gradients or per-loop dW allocations.
template <class T> __global__ void weight_gradient_kernel(
    std::size_t tokens, std::size_t inputs, std::size_t outputs,
    const T* input, const T* output_grad, T* gradient) {
    __shared__ T grad_tile[matrix_tile][matrix_tile + 1];
    __shared__ T input_tile[matrix_tile][matrix_tile + 1];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const std::size_t input_tiles = (inputs + matrix_tile - 1) / matrix_tile;
    const std::size_t output_tiles = (outputs + matrix_tile - 1) / matrix_tile;
    for (std::size_t tile = blockIdx.x; tile < input_tiles * output_tiles;
         tile += gridDim.x) {
        const std::size_t output_base = (tile / input_tiles) * matrix_tile;
        const std::size_t input_base = (tile % input_tiles) * matrix_tile;
        const std::size_t out = output_base + ty, in = input_base + tx;
        T accumulator = T(0);
        for (std::size_t start = 0; start < tokens; start += matrix_tile) {
            // Coalesced reads; transpose output_grad into the shared tile.
            grad_tile[tx][ty] = start + ty < tokens && output_base + tx < outputs
                ? output_grad[(start + ty) * outputs + output_base + tx] : T(0);
            input_tile[ty][tx] = start + ty < tokens && in < inputs
                ? input[(start + ty) * inputs + in] : T(0);
            __syncthreads();
#pragma unroll
            for (unsigned k = 0; k < matrix_tile; ++k)
                accumulator += grad_tile[ty][k] * input_tile[k][tx];
            __syncthreads();
        }
        if (out < outputs && in < inputs)
            gradient[out * inputs + in] += accumulator;
    }
}

template <class T> class CudaBackend final : public Backend<T> {
    static constexpr unsigned threads_ = 128;
    static constexpr std::size_t shared_weight_limit_ = 8 * 1024;
    bool overlap_, cache_weights_;
    bool l2_policy_modified_ = false;
    std::size_t original_l2_limit_ = 0;
    cudaStream_t compute_ = nullptr, transfer_ = nullptr;
    cudaEvent_t checkpoint_ready_[2]{}, checkpoint_done_[2]{};
    cudaEvent_t prefetch_ready_[2]{}, prefetch_done_[2]{};
    bool checkpoint_active_[2]{}, prefetch_active_[2]{};
    std::unordered_set<T*> allocations_;

    static void check_slot(int slot) {
        if (slot < 0 || slot >= 2)
            throw std::invalid_argument("transfer slot must be 0 or 1");
    }

    static unsigned blocks(std::size_t jobs) {
        // Grid stride avoids limits on grid dimensions and large job counts.
        return unsigned(std::min<std::size_t>(65535, (jobs - 1) / threads_ + 1));
    }

    std::size_t staged_count(const Config& cfg) const {
        const std::size_t count = ParamLayout(cfg).total;
        return cache_weights_ && byte_count<T>(count) <= shared_weight_limit_
                   ? count : 0;
    }

    bool use_tiled_matrices(const Config& cfg, int tokens) const {
        return cache_weights_ && tokens >= int(matrix_tile) &&
               byte_count<T>(ParamLayout(cfg).total) > shared_weight_limit_;
    }

    static unsigned matrix_blocks(std::size_t rows, std::size_t columns) {
        const std::size_t row_tiles = (rows + matrix_tile - 1) / matrix_tile;
        const std::size_t column_tiles = (columns + matrix_tile - 1) / matrix_tile;
        return unsigned(std::min<std::size_t>(65535, row_tiles * column_tiles));
    }

    void projection(std::size_t tokens, std::size_t inputs, std::size_t outputs,
                    const T* input, const T* weights, T* output,
                    const T* residual = nullptr) {
        projection_kernel<T><<<matrix_blocks(tokens, outputs),
                               dim3(matrix_tile, matrix_tile), 0, compute_>>>(
            tokens, inputs, outputs, input, weights, output, residual);
        checked(cudaGetLastError(), "launch tiled GDN projection");
    }

    void weight_gradient(std::size_t tokens, std::size_t inputs, std::size_t outputs,
                         const T* input, const T* output_grad, T* gradient) {
        if (!gradient) return;
        weight_gradient_kernel<T><<<matrix_blocks(outputs, inputs),
                                    dim3(matrix_tile, matrix_tile), 0, compute_>>>(
            tokens, inputs, outputs, input, output_grad, gradient);
        checked(cudaGetLastError(), "launch tiled GDN weight gradient");
    }

    void destroy() noexcept {
        // Teardown must wait for both readers and writers before freeing memory.
        if (compute_) cudaStreamSynchronize(compute_);
        if (transfer_) cudaStreamSynchronize(transfer_);
        if (l2_policy_modified_) {
            // A scoped benchmark must not leave the next variant with our
            // device-wide set-aside or persisting-priority lines. This resets
            // priorities, not cache data. CUDA calls here cannot throw during
            // exception unwinding. The policy is context-wide: callers must
            // not concurrently change it or expect per-thread isolation.
            cudaStreamAttrValue attribute{};
            attribute.accessPolicyWindow.num_bytes = 0;
            if (compute_) cudaStreamSetAttribute(
                compute_, cudaStreamAttributeAccessPolicyWindow, &attribute);
            cudaCtxResetPersistingL2Cache();
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, original_l2_limit_);
            l2_policy_modified_ = false;
        }
        for (T* pointer : allocations_) cudaFree(pointer);
        allocations_.clear();
        for (int slot = 0; slot != 2; ++slot) {
            if (checkpoint_ready_[slot]) cudaEventDestroy(checkpoint_ready_[slot]);
            if (checkpoint_done_[slot]) cudaEventDestroy(checkpoint_done_[slot]);
            if (prefetch_ready_[slot]) cudaEventDestroy(prefetch_ready_[slot]);
            if (prefetch_done_[slot]) cudaEventDestroy(prefetch_done_[slot]);
        }
        if (transfer_) cudaStreamDestroy(transfer_);
        if (compute_) cudaStreamDestroy(compute_);
    }

public:
    explicit CudaBackend(bool overlap, bool cache_weights)
        : overlap_(overlap), cache_weights_(cache_weights) {
        try {
            checked(cudaStreamCreateWithFlags(&compute_, cudaStreamNonBlocking),
                    "create compute stream");
            checked(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking),
                    "create transfer stream");
            for (int slot = 0; slot != 2; ++slot) {
                checked(cudaEventCreateWithFlags(&checkpoint_ready_[slot], cudaEventDisableTiming),
                        "create checkpoint ready event");
                checked(cudaEventCreateWithFlags(&checkpoint_done_[slot], cudaEventDisableTiming),
                        "create checkpoint done event");
                checked(cudaEventCreateWithFlags(&prefetch_ready_[slot], cudaEventDisableTiming),
                        "create prefetch ready event");
                checked(cudaEventCreateWithFlags(&prefetch_done_[slot], cudaEventDisableTiming),
                        "create prefetch done event");
            }
        } catch (...) { destroy(); throw; }
    }

    ~CudaBackend() override { destroy(); }
    const char* name() const override { return "cuda"; }

    T* allocate(std::size_t count) override {
        T* pointer = nullptr;
        // A non-null minimal allocation makes empty tensor views safe to pass.
        checked(cudaMalloc(reinterpret_cast<void**>(&pointer),
                           byte_count<T>(std::max<std::size_t>(1, count))),
                "cudaMalloc");
        try { allocations_.insert(pointer); }
        catch (...) { cudaFree(pointer); throw; }
        return pointer;
    }

    void release(T* pointer) override {
        if (!pointer) return;
        const auto found = allocations_.find(pointer);
        if (found == allocations_.end())
            throw std::invalid_argument("release received a foreign CUDA allocation");
        synchronize();
        checked(cudaFree(pointer), "cudaFree");
        allocations_.erase(found);
    }

    void upload(T* dst, const T* host, std::size_t count) override {
        if (!count) return;
        synchronize();
        checked(cudaMemcpy(dst, host, byte_count<T>(count), cudaMemcpyHostToDevice),
                "upload");
    }

    void download(T* host, const T* src, std::size_t count) override {
        synchronize();
        if (!count) return;
        checked(cudaMemcpy(host, src, byte_count<T>(count), cudaMemcpyDeviceToHost),
                "download");
    }

    void copy(T* dst, const T* src, std::size_t count) override {
        if (!count || dst == src) return;
        checked(cudaMemcpyAsync(dst, src, byte_count<T>(count), cudaMemcpyDeviceToDevice,
                                compute_), "compute-stream copy");
    }

    void zero(T* dst, std::size_t count) override {
        if (!count) return;
        checked(cudaMemsetAsync(dst, 0, byte_count<T>(count), compute_), "zero");
    }

    void forward(const Config& cfg, int tokens, const T* parameters,
                 const T* input, const T* initial_state, T* workspace,
                 T* output, T* final_state) override {
        if (tokens < 0) throw std::invalid_argument("negative token count");
        const std::size_t staged = staged_count(cfg);
        const bool tiled = use_tiled_matrices(cfg, tokens);
        const ParamLayout a(cfg);
        const WorkspaceLayout w(cfg, std::size_t(tokens));
        for (int phase = 0; phase < forward_phases(); ++phase) {
            if (tiled && phase == 1) {
                const T* z = workspace + w.z;
                projection(tokens, cfg.dim, cfg.q_width(), z, parameters + a.q, workspace + w.raw_q);
                projection(tokens, cfg.dim, cfg.q_width(), z, parameters + a.k, workspace + w.raw_k);
                projection(tokens, cfg.dim, cfg.v_width(), z, parameters + a.v, workspace + w.raw_v);
                projection(tokens, cfg.dim, cfg.v_width(), z, parameters + a.gate, workspace + w.gate);
                projection(tokens, cfg.dim, cfg.heads, z, parameters + a.dt_proj, workspace + w.dt);
                projection(tokens, cfg.dim, cfg.heads, z, parameters + a.beta, workspace + w.beta_logit);
                continue;
            }
            if (tiled && phase == 6) {
                projection(tokens, cfg.v_width(), cfg.dim, workspace + w.mixed,
                           parameters + a.out, output, input);
                continue;
            }
            const std::size_t jobs = forward_jobs(phase, cfg, std::size_t(tokens));
            if (!jobs) continue;
            forward_kernel<T><<<blocks(jobs), threads_, byte_count<T>(staged), compute_>>>(
                phase, jobs, cfg, std::size_t(tokens), parameters, input,
                initial_state, workspace, output, final_state, staged);
            checked(cudaGetLastError(), "launch GDN forward phase");
        }
    }

    void backward(const Config& cfg, int tokens, const T* parameters,
                  const T* input, const T* initial_state, T* workspace,
                  const T* output_grad, const T* final_state_grad,
                  T* input_grad, T* initial_state_grad,
                  T* parameter_grad) override {
        if (tokens < 0) throw std::invalid_argument("negative token count");
        const std::size_t staged = staged_count(cfg);
        const bool tiled = use_tiled_matrices(cfg, tokens);
        const ParamLayout a(cfg);
        const WorkspaceLayout w(cfg, std::size_t(tokens));
        for (int phase = 0; phase < backward_phases(); ++phase) {
            const std::size_t jobs = backward_jobs(phase, cfg, std::size_t(tokens));
            if (!jobs) continue;
            backward_kernel<T><<<blocks(jobs), threads_, byte_count<T>(staged), compute_>>>(
                phase, jobs, cfg, std::size_t(tokens), parameters, input,
                initial_state, workspace, output_grad, final_state_grad,
                input_grad, initial_state_grad, parameter_grad, staged, tiled && phase == 7);
            checked(cudaGetLastError(), "launch GDN backward phase");
            if (tiled && phase == 7 && parameter_grad) {
                const T* z = workspace + w.z;
                weight_gradient(tokens, cfg.dim, cfg.q_width(), z, workspace + w.d_raw_q, parameter_grad + a.q);
                weight_gradient(tokens, cfg.dim, cfg.q_width(), z, workspace + w.d_raw_k, parameter_grad + a.k);
                weight_gradient(tokens, cfg.dim, cfg.v_width(), z, workspace + w.d_raw_v, parameter_grad + a.v);
                weight_gradient(tokens, cfg.dim, cfg.v_width(), z, workspace + w.d_gate, parameter_grad + a.gate);
                weight_gradient(tokens, cfg.v_width(), cfg.dim, workspace + w.mixed, output_grad, parameter_grad + a.out);
                weight_gradient(tokens, cfg.dim, cfg.heads, z, workspace + w.d_dt, parameter_grad + a.dt_proj);
                weight_gradient(tokens, cfg.dim, cfg.heads, z, workspace + w.d_beta_logit, parameter_grad + a.beta);
            }
        }
    }

    void checkpoint(T* dst, const T* src, std::size_t count, int slot) override {
        check_slot(slot);
        if (!overlap_) { copy(dst, src, count); return; }
        if (checkpoint_active_[slot])
            checked(cudaStreamWaitEvent(compute_, checkpoint_done_[slot], 0),
                    "checkpoint slot reuse");
        checked(cudaEventRecord(checkpoint_ready_[slot], compute_), "record checkpoint ready");
        checked(cudaStreamWaitEvent(transfer_, checkpoint_ready_[slot], 0),
                "checkpoint waits for producer");
        if (count && dst != src)
            checked(cudaMemcpyAsync(dst, src, byte_count<T>(count), cudaMemcpyDeviceToDevice,
                                    transfer_), "checkpoint D2D copy");
        checked(cudaEventRecord(checkpoint_done_[slot], transfer_), "record checkpoint done");
        checkpoint_active_[slot] = true;
    }

    void wait_checkpoint(int slot) override {
        check_slot(slot);
        if (overlap_ && checkpoint_active_[slot])
            checked(cudaStreamWaitEvent(compute_, checkpoint_done_[slot], 0),
                    "wait checkpoint before source reuse");
    }

    void prefetch(T* dst, const T* src, std::size_t count, int slot) override {
        check_slot(slot);
        if (!overlap_) { copy(dst, src, count); return; }
        // Capture the compute tail before reusing staging memory. This allows
        // prefetch of chunk i+1 to overlap subsequently queued compute for i,
        // without a cross-stream write-after-read race on the two slots.
        checked(cudaEventRecord(prefetch_ready_[slot], compute_), "record prefetch ready");
        checked(cudaStreamWaitEvent(transfer_, prefetch_ready_[slot], 0),
                "prefetch waits for previous staging readers");
        if (count && dst != src)
            checked(cudaMemcpyAsync(dst, src, byte_count<T>(count), cudaMemcpyDeviceToDevice,
                                    transfer_), "prefetch D2D copy");
        checked(cudaEventRecord(prefetch_done_[slot], transfer_), "record prefetch done");
        prefetch_active_[slot] = true;
    }

    void wait_prefetch(int slot) override {
        check_slot(slot);
        if (overlap_ && prefetch_active_[slot])
            checked(cudaStreamWaitEvent(compute_, prefetch_done_[slot], 0),
                    "wait prefetch before consumption");
    }

    void prefer_weights(const T* parameters, std::size_t count) override {
        if (!cache_weights_ || !parameters || !count) return;
        int device = 0;
        cudaDeviceProp properties{};
        checked(cudaGetDevice(&device), "query active CUDA device");
        checked(cudaGetDeviceProperties(&properties, device), "query CUDA properties");
        if (!properties.persistingL2CacheMaxSize || !properties.accessPolicyMaxWindowSize)
            return; // Optional hint is not supported on every device/configuration.
        const std::size_t window = std::min<std::size_t>(byte_count<T>(count),
                                                        properties.accessPolicyMaxWindowSize);
        const std::size_t desired = std::min<std::size_t>(window,
                                                        properties.persistingL2CacheMaxSize);
        if (!l2_policy_modified_)
            checked(cudaDeviceGetLimit(&original_l2_limit_, cudaLimitPersistingL2CacheSize),
                    "save prior L2 persistence set-aside");
        checked(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, desired),
                "configure optional L2 persistence set-aside");
        // Mark immediately after the successful mutation so even a later
        // query/attribute failure restores the old limit during teardown.
        l2_policy_modified_ = true;
        std::size_t actual = 0;
        checked(cudaDeviceGetLimit(&actual, cudaLimitPersistingL2CacheSize),
                "query L2 persistence set-aside");
        if (!actual) return;
        cudaStreamAttrValue attribute{};
        attribute.accessPolicyWindow.base_ptr = const_cast<T*>(parameters);
        attribute.accessPolicyWindow.num_bytes = window;
        attribute.accessPolicyWindow.hitRatio =
            float(std::min<std::size_t>(actual, window)) / float(window);
        attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        checked(cudaStreamSetAttribute(compute_, cudaStreamAttributeAccessPolicyWindow,
                                       &attribute), "set weight L2 access policy");
    }

    void synchronize() override {
        checked(cudaStreamSynchronize(compute_), "synchronize compute stream");
        checked(cudaStreamSynchronize(transfer_), "synchronize transfer stream");
    }
};

} // namespace

template <class T>
std::unique_ptr<Backend<T>> make_cuda_backend(bool overlap, bool cache_weights) {
    return std::unique_ptr<Backend<T>>(new CudaBackend<T>(overlap, cache_weights));
}

template std::unique_ptr<Backend<float>> make_cuda_backend<float>(bool, bool);
template std::unique_ptr<Backend<double>> make_cuda_backend<double>(bool, bool);

} // namespace gdn
