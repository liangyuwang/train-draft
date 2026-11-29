// CUDA correctness baseline and opt-in staging/pipeline experiments.
// This source is intended for nvcc -arch=sm_120. It contains no SM100-only
// tcgen05/TMEM instructions and does not require a Python CUDA package.
#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include "gdn_cache_plan.hpp"
#include "gdn_cuda_compute.cuh"
#include "gdn_wy_cuda.cuh"
#include "gdn_parameter_reduce.cuh"
#include "gdn_shell_cuda.cuh"
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <mutex>
#include <cstdint>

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
template <class T,class Storage> __global__ void forward_kernel(
    int phase, std::size_t jobs, Config cfg, std::size_t tokens,
    const Storage* parameters, const Storage* input, const T* initial_state,
    T* workspace, Storage* output, T* final_state, std::size_t staged_parameters,
    bool save_intermediates,int wy_chunk,std::size_t batches,bool bf16_dot) {
    extern __shared__ double shared_storage[];
    Storage* shared_parameters = reinterpret_cast<Storage*>(shared_storage);
    const Storage* weights = parameters;
    if (staged_parameters) {
        for (std::size_t i = threadIdx.x; i < staged_parameters; i += blockDim.x)
            shared_parameters[i] = parameters[i];
        __syncthreads();
        weights = shared_parameters;
    }
    for (std::size_t job = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         job < jobs; job += std::size_t(blockDim.x) * gridDim.x)
        forward_job<T,Storage>(phase, job, cfg, tokens, weights, input, initial_state,
                       workspace, output, final_state, save_intermediates,wy_chunk,batches,bf16_dot);
}

template <class T,class Storage> __global__ void backward_kernel(
    int phase, std::size_t jobs, Config cfg, std::size_t tokens,
    const Storage* parameters, const Storage* input, const T* initial_state,
    T* workspace, const Storage* output_grad, const T* final_state_grad,
    Storage* input_grad, T* initial_state_grad, T* parameter_grad,
    std::size_t staged_parameters, bool skip_matrix_gradients,int wy_chunk,std::size_t batches,bool bf16_dot) {
    extern __shared__ double shared_storage[];
    Storage* shared_parameters = reinterpret_cast<Storage*>(shared_storage);
    const Storage* weights = parameters;
    if (staged_parameters) {
        for (std::size_t i = threadIdx.x; i < staged_parameters; i += blockDim.x)
            shared_parameters[i] = parameters[i];
        __syncthreads();
        weights = shared_parameters;
    }
    const ParamLayout layout(cfg);
    for (std::size_t local_job = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         local_job < jobs; local_job += std::size_t(blockDim.x) * gridDim.x) {
        // cuBLAS/tiled GEMMs already own the contiguous matrix-parameter
        // interval. Launch only norm/bias/decay/convolution jobs and remap the
        // compressed tail, rather than launching idle threads over all dW.
        const std::size_t job=skip_matrix_gradients && phase==7 && local_job>=layout.q
            ? local_job+(layout.beta_bias-layout.q) : local_job;
        backward_job<T,Storage>(phase, job, cfg, tokens, weights, input, initial_state,
                        workspace, output_grad, final_state_grad, input_grad,
                        initial_state_grad, parameter_grad,wy_chunk,batches,bf16_dot);
    }
}

// cudaMemcpy2DAsync rejects pitches above the device limit. Extremely long
// context views can exceed that limit while their gathered window remains
// small; this single grid-stride copy handles such views on the same stream.
template<class T> __global__ void copy_rows_kernel(
    T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
    std::size_t row_elements,std::size_t rows) {
    for (std::size_t job=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         job<rows*row_elements;job+=std::size_t(blockDim.x)*gridDim.x) {
        const std::size_t row=job/row_elements,column=job%row_elements;
        dst[row*dst_stride+column]=src[row*src_stride+column];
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

// Policy ownership is device/context-wide. This registry prevents two GDN
// sessions from restoring each other's set-aside, without keeping a mutex
// locked across Python calls (which may run on different host threads).
std::mutex policy_registry_mutex;
std::unordered_set<int> policy_devices;

// Every selected 32-bit word is read with a real L2-only global load. The
// checksum store makes the read observable; asm volatile also prevents dead
// load removal. This is cache warming, not residency locking or a CPU copy.
__global__ void prewarm_weight_window(const std::uint32_t* words,
                                      std::size_t count,std::uint32_t* sink) {
    __shared__ std::uint32_t sums[256];
    std::uint32_t checksum=0;
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i<count; i+=std::size_t(blockDim.x)*gridDim.x) {
        std::uint32_t bits;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(bits) : "l"(words+i) : "memory");
        checksum^=bits;
    }
    sums[threadIdx.x]=checksum;
    __syncthreads();
    for (unsigned width=blockDim.x/2; width; width/=2) {
        if (threadIdx.x<width) sums[threadIdx.x]^=sums[threadIdx.x+width];
        __syncthreads();
    }
    if (!threadIdx.x) sink[blockIdx.x]=sums[0];
}

template <class T,class Storage> class CudaBackend final : public Backend<T,Storage> {
    static constexpr unsigned threads_ = 128;
    static constexpr std::size_t shared_weight_limit_ = 8 * 1024;
    BackendOptions options_;
    MatmulPrecision precision_=MatmulPrecision::FP32;
    WeightCacheStats stats_;
    cudaDeviceProp properties_{};
    int device_=-1;
    bool borrow_compute_=false, compute_initialized_=false;
    bool l2_policy_modified_=false, stream_policy_modified_=false, policy_lease_=false;
    cudaStreamAttrValue original_stream_policy_{};
    std::size_t original_l2_limit_=0;
    cudaStream_t compute_=nullptr, transfer_=nullptr;
    cublasHandle_t cublas_=nullptr;
    std::uint32_t* warm_sink_=nullptr;
    const Storage* prepared_weights_=nullptr;
    std::size_t prepared_count_=0;
    std::uint64_t prepared_version_=0;
    bool prepared_=false;
    cudaEvent_t checkpoint_ready_[2]{}, checkpoint_done_[2]{};
    cudaEvent_t prefetch_ready_[2]{}, prefetch_done_[2]{};
    bool checkpoint_active_[2]{}, prefetch_active_[2]{};
    std::unordered_set<T*> allocations_;

    bool use_param_reduction(std::size_t n,std::size_t batches) const {
        if constexpr (std::is_same<T,float>::value)
            return options_.parallel_param_grads && options_.gemm!=GemmMode::Scalar &&
                parameter_reduce::eligible(n,batches);
        return false; // FP64 reference retains its original reduction order.
    }
    bool use_parallel_shell(std::size_t n) const {
        return std::is_same<T,float>::value && options_.parallel_shell &&
            options_.gemm!=GemmMode::Scalar && n>1;
    }
    bool use_tensor_wy() const {
        return std::is_same<T,float>::value && options_.wy_precision!=WYPrecision::FP32;
    }

    bool direct_local() const { return options_.wy_precision==WYPrecision::BF16; }
    bool direct_core() const { return options_.wy_core_precision==WYCorePrecision::BF16; }

    bool use_tensor_gradients() const {
        return std::is_same<T,float>::value && options_.wy_tensor_backward;
    }
    bool use_tensor_boundary() const {
        return std::is_same<T,float>::value && options_.wy_tensor_boundary;
    }
    bool use_parallel_solve() const {
        return std::is_same<T,float>::value && options_.wy_parallel_solve;
    }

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
        return options_.stage_weights && byte_count<Storage>(count) <= shared_weight_limit_
                   ? count : 0;
    }

    bool use_tiled_matrices(const Config&, int tokens) const {
        return options_.gemm==GemmMode::Tiled && tokens>0;
    }

    void acquire_policy() {
        if (policy_lease_) return;
        std::lock_guard<std::mutex> guard(policy_registry_mutex);
        if (!policy_devices.insert(device_).second)
            throw std::runtime_error("another GDN weight-cache session already owns this CUDA device; close it before creating a second persistence policy");
        policy_lease_=true;
    }
    void release_policy() noexcept {
        if (!policy_lease_) return;
        std::lock_guard<std::mutex> guard(policy_registry_mutex);
        policy_devices.erase(device_); policy_lease_=false;
    }
    void restore_policy() noexcept {
        if (l2_policy_modified_) {
            if (stream_policy_modified_)
                cudaStreamSetAttribute(compute_,cudaStreamAttributeAccessPolicyWindow,&original_stream_policy_);
            cudaCtxResetPersistingL2Cache();
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,original_l2_limit_);
            l2_policy_modified_=false;
            stream_policy_modified_=false;
        }
        stats_.policy_active=false;
        release_policy();
    }
    static bool policy_unavailable(cudaError_t status) {
        return status==cudaErrorUnsupportedLimit || status==cudaErrorNotSupported;
    }
    void note_policy_unavailable(cudaError_t status,const char* operation) {
        stats_.policy_supported=false;
        stats_.reason=std::string(operation)+": "+cudaGetErrorString(status);
        // Consume the handled optional-feature failure so a later kernel's
        // launch check does not report it as a prewarm/compute failure.
        const auto pending=cudaGetLastError();
        if (pending!=cudaSuccess && !policy_unavailable(pending))
            checked(pending,"CUDA error while handling unavailable persistence");
    }
    void apply_policy(const Storage* parameters,WeightCachePlan& plan) {
        if (!options_.cache_weights || !plan.persisting_bytes) return;
        acquire_policy();
        if (!l2_policy_modified_) {
            const auto status=cudaDeviceGetLimit(&original_l2_limit_,cudaLimitPersistingL2CacheSize);
            if (policy_unavailable(status)) {
                note_policy_unavailable(status,"persistence unavailable");
                release_policy(); return;
            }
            checked(status,"save prior L2 persistence set-aside");
            const auto stream_status=cudaStreamGetAttribute(compute_,cudaStreamAttributeAccessPolicyWindow,
                                                            &original_stream_policy_);
            if (policy_unavailable(stream_status)) {
                note_policy_unavailable(stream_status,"stream persistence unavailable");
                release_policy(); return;
            }
            checked(stream_status,"save prior stream L2 access policy");
        }
        const auto status=cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,plan.persisting_bytes);
        if (policy_unavailable(status)) {
            note_policy_unavailable(status,"persistence unavailable");
            restore_policy(); return;
        }
        checked(status,"configure bounded L2 persistence set-aside");
        l2_policy_modified_=true;
        std::size_t actual=0;
        checked(cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize),"query actual L2 set-aside");
        if (!actual) {
            stats_.reason="device reported a zero persistence set-aside; prewarm remains ordinary L2";
            restore_policy(); return;
        }
        plan.window_bytes=std::min(plan.window_bytes,actual);
        plan.window_bytes-=plan.window_bytes%4;
        plan.persisting_bytes=actual;
        plan.full_coverage=plan.offset_bytes==0 && plan.window_bytes==plan.total_bytes;
        if (!plan.window_bytes) { restore_policy(); return; }
        cudaStreamAttrValue attribute{};
        attribute.accessPolicyWindow.base_ptr=reinterpret_cast<unsigned char*>(const_cast<Storage*>(parameters))+plan.offset_bytes;
        attribute.accessPolicyWindow.num_bytes=plan.window_bytes;
        attribute.accessPolicyWindow.hitRatio=1.0f;
        attribute.accessPolicyWindow.hitProp=cudaAccessPropertyPersisting;
        attribute.accessPolicyWindow.missProp=cudaAccessPropertyNormal;
        const auto stream_status=cudaStreamSetAttribute(compute_,cudaStreamAttributeAccessPolicyWindow,&attribute);
        if (policy_unavailable(stream_status)) {
            note_policy_unavailable(stream_status,"stream persistence unavailable");
            restore_policy(); return;
        }
        checked(stream_status,"set bounded weight L2 access policy");
        stream_policy_modified_=true;
        stats_.policy_active=true;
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

    template<class U> void copy_rows_on_stream(cudaStream_t stream,U* dst,std::size_t dst_stride,
                             const U* src,std::size_t src_stride,std::size_t row_elements,std::size_t rows) {
        const auto dst_bytes=byte_count<U>(dst_stride),src_bytes=byte_count<U>(src_stride);
        const auto width_bytes=byte_count<U>(row_elements);
        if (dst_bytes<=properties_.memPitch && src_bytes<=properties_.memPitch) {
            checked(cudaMemcpy2DAsync(dst,dst_bytes,src,src_bytes,width_bytes,rows,
                        cudaMemcpyDeviceToDevice,stream),"pitched D2D copy");
        } else {
            if (rows>std::numeric_limits<std::size_t>::max()/row_elements)
                throw std::overflow_error("pitched copy element count overflows size_t");
            copy_rows_kernel<U><<<blocks(rows*row_elements),threads_,0,stream>>>(
                dst,dst_stride,src,src_stride,row_elements,rows);
            checked(cudaGetLastError(),"launch oversized-pitch row copy");
        }
    }

    void destroy() noexcept {
        int prior=-1;
        if (device_>=0 && cudaGetDevice(&prior)==cudaSuccess && prior!=device_) cudaSetDevice(device_);
        if (compute_initialized_) cudaStreamSynchronize(compute_);
        if (transfer_) cudaStreamSynchronize(transfer_);
        restore_policy();
        if (cublas_) cublasDestroy(cublas_);
        if (warm_sink_) cudaFree(warm_sink_);
        for (T* pointer:allocations_) cudaFree(pointer);
        allocations_.clear();
        for (int slot=0;slot<2;++slot) {
            if (checkpoint_ready_[slot]) cudaEventDestroy(checkpoint_ready_[slot]);
            if (checkpoint_done_[slot]) cudaEventDestroy(checkpoint_done_[slot]);
            if (prefetch_ready_[slot]) cudaEventDestroy(prefetch_ready_[slot]);
            if (prefetch_done_[slot]) cudaEventDestroy(prefetch_done_[slot]);
        }
        if (transfer_) cudaStreamDestroy(transfer_);
        if (compute_initialized_ && !borrow_compute_) cudaStreamDestroy(compute_);
        if (prior>=0 && prior!=device_) cudaSetDevice(prior);
    }

public:
    explicit CudaBackend(const BackendOptions& options,void* stream,bool borrow)
        : options_(options),borrow_compute_(borrow) {
        validate_tuning_options(options_);
        precision_=resolved_matmul_precision<T,Storage>(options_);
        if constexpr (!std::is_same<T,float>::value) {
            if (options_.wy_precision!=WYPrecision::FP32 || options_.wy_tensor_backward || options_.wy_tensor_boundary)
                throw std::invalid_argument("FP64 tensors require all WY Tensor Core options disabled (FP64 arithmetic)");
        }
        if constexpr (!std::is_same<T,Storage>::value) {
            if (options_.gemm==GemmMode::Tiled) throw std::invalid_argument("BF16 storage supports cuBLAS or scalar GEMM, not tiled");
        }
        stats_.prewarm_enabled=options_.prewarm_weights;
        try {
            // Validate the independent numeric policy before mutating CUDA.
            plan_weight_cache(0,0,0,0,options_.l2_fraction,options_.l2_window_bytes,0,false);
            checked(cudaGetDevice(&device_),"query active CUDA device");
            checked(cudaGetDeviceProperties(&properties_,device_),"query CUDA device properties");
            stats_.device_l2_capacity_bytes=std::size_t(std::max(0,properties_.l2CacheSize));
            stats_.device_persisting_l2_max_bytes=std::size_t(std::max(0,properties_.persistingL2CacheMaxSize));
            stats_.device_access_policy_max_window_bytes=std::size_t(std::max(0,properties_.accessPolicyMaxWindowSize));
            if (properties_.major<8 && (precision_==MatmulPrecision::BF16 || precision_==MatmulPrecision::TF32 || use_tensor_wy() || use_tensor_gradients() || use_tensor_boundary()))
                throw std::runtime_error("BF16/TF32 GEMM or WY Tensor Core arithmetic requires compute capability 8.0 or newer");
            if (borrow_compute_) compute_=reinterpret_cast<cudaStream_t>(stream);
            else checked(cudaStreamCreateWithFlags(&compute_,cudaStreamNonBlocking),"create compute stream");
            compute_initialized_=true;
            if (options_.overlap) {
                checked(cudaStreamCreateWithFlags(&transfer_,cudaStreamNonBlocking),"create transfer stream");
                for (int slot=0;slot<2;++slot) {
                    checked(cudaEventCreateWithFlags(&checkpoint_ready_[slot],cudaEventDisableTiming),"create checkpoint ready");
                    checked(cudaEventCreateWithFlags(&checkpoint_done_[slot],cudaEventDisableTiming),"create checkpoint done");
                    checked(cudaEventCreateWithFlags(&prefetch_ready_[slot],cudaEventDisableTiming),"create prefetch ready");
                    checked(cudaEventCreateWithFlags(&prefetch_done_[slot],cudaEventDisableTiming),"create prefetch done");
                }
            }
            if (options_.gemm==GemmMode::Cublas) {
                if (cublasCreate(&cublas_)!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("cublasCreate failed");
                if (cublasSetStream(cublas_,compute_)!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("cublasSetStream failed");
            }
            if (options_.prewarm_weights)
                checked(cudaMalloc(reinterpret_cast<void**>(&warm_sink_),256*sizeof(std::uint32_t)),"allocate prewarm checksum sink");
        } catch (...) { destroy(); throw; }
    }

    ~CudaBackend() override { destroy(); }
    const char* name() const override { return "cuda"; }

    std::size_t workspace_size(const Config& cfg,std::size_t n,bool training,std::size_t batches=1) const override {
        const auto base=planned_workspace_size(cfg,n,training,selected_wy_chunk(options_,n),batches);
        std::size_t extra=0;
        if constexpr (!std::is_same<T,Storage>::value) {
            if (options_.gemm==GemmMode::Cublas)
                extra=MixedGemmLayout(cfg,n,batches,precision_!=MatmulPrecision::BF16).total;
        }
        // Nonmatrix dW runs after the phase-7 cuBLAS GEMMs on the same stream. Their
        // temporary operands are dead, so the two scratch regions can overlap.
        if (training && use_param_reduction(n,batches))
            extra=std::max(extra,parameter_reduce::Plan(cfg,n,batches,std::size_t(options_.param_grad_rows)).elements);
        if (extra>std::numeric_limits<std::size_t>::max()/sizeof(T)-base)
            throw std::overflow_error("CUDA workspace size overflow");
        return base+extra;
    }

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

    void copy_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                   std::size_t row_elements,std::size_t rows) override {
        if (!rows || !row_elements || (dst==src && dst_stride==src_stride)) return;
        if (row_elements>dst_stride || row_elements>src_stride)
            throw std::invalid_argument("copy row width exceeds pitch");
        if (rows==1) { copy(dst,src,row_elements); return; }
        copy_rows_on_stream(compute_,dst,dst_stride,src,src_stride,row_elements,rows);
    }

    void copy_activation_rows(Storage* dst,std::size_t dst_stride,const Storage* src,std::size_t src_stride,
                              std::size_t width,std::size_t rows) override {
        if (!rows || !width || (dst==src && dst_stride==src_stride)) return;
        if (width>dst_stride || width>src_stride) throw std::invalid_argument("activation width exceeds pitch");
        copy_rows_on_stream(compute_,dst,dst_stride,src,src_stride,width,rows);
    }
    void checkpoint_activation_rows(Storage* dst,std::size_t ds,const Storage* src,std::size_t ss,
                                     std::size_t width,std::size_t rows,int slot) override {
        check_slot(slot);
        if (!rows || !width) return;
        if (!options_.overlap) { copy_activation_rows(dst,ds,src,ss,width,rows); return; }
        if (width>ds || width>ss) throw std::invalid_argument("activation checkpoint width exceeds pitch");
        if (checkpoint_active_[slot]) checked(cudaStreamWaitEvent(compute_,checkpoint_done_[slot],0),"activation checkpoint reuse");
        checked(cudaEventRecord(checkpoint_ready_[slot],compute_),"record activation ready");
        checked(cudaStreamWaitEvent(transfer_,checkpoint_ready_[slot],0),"activation checkpoint producer");
        if (dst!=src || ds!=ss) copy_rows_on_stream(transfer_,dst,ds,src,ss,width,rows);
        checked(cudaEventRecord(checkpoint_done_[slot],transfer_),"record activation checkpoint done");
        checkpoint_active_[slot]=true;
    }
    void prefetch_activation_rows(Storage* dst,std::size_t ds,const Storage* src,std::size_t ss,
                                   std::size_t width,std::size_t rows,int slot) override {
        check_slot(slot);
        if (!rows || !width) return;
        if (!options_.overlap) { copy_activation_rows(dst,ds,src,ss,width,rows); return; }
        if (width>ds || width>ss) throw std::invalid_argument("activation prefetch width exceeds pitch");
        checked(cudaEventRecord(prefetch_ready_[slot],compute_),"record activation prefetch ready");
        checked(cudaStreamWaitEvent(transfer_,prefetch_ready_[slot],0),"activation prefetch waits for readers");
        if (dst!=src || ds!=ss) copy_rows_on_stream(transfer_,dst,ds,src,ss,width,rows);
        checked(cudaEventRecord(prefetch_done_[slot],transfer_),"record activation prefetch done");
        prefetch_active_[slot]=true;
    }

    void zero(T* dst, std::size_t count) override {
        if (!count) return;
        checked(cudaMemsetAsync(dst, 0, byte_count<T>(count), compute_), "zero");
    }

    void forward(const Config& cfg,int tokens,const Storage* parameters,
                 const Storage* input,const T* initial_state,T* workspace,
                 Storage* output,T* final_state,bool save_intermediates=true,std::size_t batches=1) override {
        if (tokens<0) throw std::invalid_argument("negative token count");
        if (!batches) return;
        const std::size_t rows=std::size_t(tokens)*batches;
        const std::size_t staged=staged_count(cfg);
        const bool tiled=use_tiled_matrices(cfg,tokens);
        const ParamLayout a(cfg);
        const int wc=selected_wy_chunk(options_,std::size_t(tokens));
        planned_workspace_size(cfg,std::size_t(tokens),save_intermediates,wc,batches);
        if (batches>1) ++stats_.batched_forward_calls;
        const WorkspaceLayout w(cfg,std::size_t(tokens),save_intermediates,wc,batches);
        const std::size_t smem=std::max(properties_.sharedMemPerBlock,properties_.sharedMemPerBlockOptin);
        for (int phase=0;phase<forward_phases();++phase) {
            if constexpr (std::is_same<T,float>::value) {
                if (use_parallel_shell(std::size_t(tokens)) &&
                    shell_cuda::forward(compute_,phase,cfg,std::size_t(tokens),parameters,input,workspace,
                                        save_intermediates,wc,batches)) {
                    ++stats_.parallel_shell_forward_launches; continue;
                }
            }
            if (options_.gemm==GemmMode::Cublas &&
                cuda_compute::forward_gemm(cublas_,compute_,precision_,phase,cfg,
                    std::size_t(tokens),parameters,input,workspace,output,save_intermediates,wc,batches)) {
                ++stats_.cublas_phase_calls; continue;
            }
            if (phase==4 && wc) {
                wy_cuda::forward(compute_,cfg,std::size_t(tokens),wc,workspace+w.q,workspace+w.k,
                    workspace+w.v,workspace+w.alpha,workspace+w.beta,initial_state,
                    workspace+w.total,workspace+w.readout,final_state,save_intermediates,smem,batches,use_tensor_wy(),options_.wy_value_tile,options_.wy_tensor_warps,use_tensor_boundary(),direct_local(),direct_core());
                ++stats_.wy_forward_calls;
                if (use_tensor_wy()) {
                    ++stats_.wy_tensor_forward_calls;
                    if (direct_local()) ++stats_.wy_direct_forward_calls;
                }
                if (use_tensor_boundary()) {
                    ++stats_.wy_tensor_boundary_forward_calls;
                    if (direct_core()) ++stats_.wy_direct_boundary_forward_calls;
                }
                stats_.wy_chunks+=batches*((std::size_t(tokens)+std::size_t(wc)-1)/std::size_t(wc));
                continue;
            }
            if (phase==4 && options_.parallel_recurrence) {
                if (cuda_compute::parallel_forward(compute_,cfg,std::size_t(tokens),initial_state,
                                                   workspace,final_state,save_intermediates,smem,batches)) {
                    ++stats_.parallel_forward_launches; continue;
                }
                ++stats_.recurrence_fallbacks;
            }
            if constexpr (std::is_same<T,Storage>::value) {
            if (tiled && phase==1) {
                const T* z=workspace+w.z;
                projection(rows,cfg.dim,cfg.q_width(),z,parameters+a.q,workspace+w.raw_q);
                projection(rows,cfg.dim,cfg.q_width(),z,parameters+a.k,workspace+w.raw_k);
                projection(rows,cfg.dim,cfg.v_width(),z,parameters+a.v,workspace+w.raw_v);
                projection(rows,cfg.dim,cfg.v_width(),z,parameters+a.gate,workspace+w.gate);
                projection(rows,cfg.dim,cfg.heads,z,parameters+a.dt_proj,workspace+w.dt);
                projection(rows,cfg.dim,cfg.heads,z,parameters+a.beta,workspace+w.beta_logit);
                continue;
            }
            if (tiled && phase==6) {
                projection(rows,cfg.v_width(),cfg.dim,workspace+w.mixed,parameters+a.out,output,input);
                continue;
            }
            }
            const std::size_t jobs=forward_jobs(phase,cfg,std::size_t(tokens),batches);
            if (!jobs) continue;
            forward_kernel<T,Storage><<<blocks(jobs),threads_,byte_count<Storage>(staged),compute_>>>(
                phase,jobs,cfg,std::size_t(tokens),parameters,input,initial_state,
                workspace,output,final_state,staged,save_intermediates,wc,batches,precision_==MatmulPrecision::BF16);
            checked(cudaGetLastError(),"launch GDN forward phase");
        }
    }

    void backward(const Config& cfg,int tokens,const Storage* parameters,
                  const Storage* input,const T* initial_state,T* workspace,
                  const Storage* output_grad,const T* final_state_grad,
                  Storage* input_grad,T* initial_state_grad,T* parameter_grad,std::size_t batches=1) override {
        if (tokens<0) throw std::invalid_argument("negative token count");
        if (!batches) return;
        const std::size_t rows=std::size_t(tokens)*batches;
        const std::size_t staged=staged_count(cfg);
        const bool tiled=use_tiled_matrices(cfg,tokens);
        const ParamLayout a(cfg);
        const int wc=selected_wy_chunk(options_,std::size_t(tokens));
        planned_workspace_size(cfg,std::size_t(tokens),true,wc,batches);
        if (batches>1) ++stats_.batched_backward_calls;
        const WorkspaceLayout w(cfg,std::size_t(tokens),true,wc,batches);
        const std::size_t smem=std::max(properties_.sharedMemPerBlock,properties_.sharedMemPerBlockOptin);
        for (int phase=0;phase<backward_phases();++phase) {
            if constexpr (std::is_same<T,float>::value) {
                if (use_parallel_shell(std::size_t(tokens)) &&
                    shell_cuda::backward(compute_,phase,cfg,std::size_t(tokens),parameters,input,workspace,
                                         output_grad,input_grad,wc,batches)) {
                    ++stats_.parallel_shell_backward_launches; continue;
                }
            }
            bool cublas_done=false;
            if (options_.gemm==GemmMode::Cublas)
                cublas_done=cuda_compute::backward_gemm(cublas_,compute_,precision_,
                    phase,cfg,std::size_t(tokens),parameters,workspace,output_grad,parameter_grad,wc,batches);
            if (cublas_done) {
                ++stats_.cublas_phase_calls;
                if (phase!=7) continue;
            }
            if (phase==2 && wc) {
                wy_cuda::backward(compute_,cfg,std::size_t(tokens),wc,workspace+w.q,workspace+w.k,
                    workspace+w.v,workspace+w.alpha,workspace+w.beta,workspace+w.total,
                    workspace+w.d_readout,final_state_grad,workspace+w.d_q,workspace+w.d_k,
                    workspace+w.d_v,workspace+w.d_alpha,workspace+w.d_beta,initial_state_grad,smem,batches,use_tensor_wy(),options_.wy_value_tile,options_.wy_tensor_warps,
                    use_tensor_gradients(),use_tensor_boundary(),use_parallel_solve(),direct_local(),direct_core());
                ++stats_.wy_backward_calls;
                if (use_tensor_wy()) {
                    ++stats_.wy_tensor_backward_calls;
                    if (direct_local()) ++stats_.wy_direct_backward_calls;
                }
                if (use_tensor_gradients()) {
                    ++stats_.wy_tensor_gradient_calls;
                    if (direct_core()) ++stats_.wy_direct_gradient_calls;
                }
                if (use_tensor_boundary()) {
                    ++stats_.wy_tensor_boundary_backward_calls;
                    if (direct_core()) ++stats_.wy_direct_boundary_backward_calls;
                }
                if (use_parallel_solve() && !use_tensor_boundary()) ++stats_.wy_parallel_solve_calls;
                continue;
            }
            if (phase==2 && options_.parallel_recurrence) {
                if (cuda_compute::parallel_backward(compute_,cfg,std::size_t(tokens),workspace,
                                                    final_state_grad,initial_state_grad,smem,batches)) {
                    ++stats_.parallel_backward_launches; continue;
                }
                ++stats_.recurrence_fallbacks;
            }
            const bool skip_matrices=phase==7 && (tiled || cublas_done);
            const std::size_t jobs=skip_matrices
                ? a.q+(a.total-a.beta_bias)
                : backward_jobs(phase,cfg,std::size_t(tokens),batches);
            if (!jobs) continue;
            bool reduced=false;
            if constexpr (std::is_same<T,float>::value) {
                if (skip_matrices && parameter_grad && use_param_reduction(std::size_t(tokens),batches)) {
                    const auto base=planned_workspace_size(cfg,std::size_t(tokens),true,wc,batches);
                    const parameter_reduce::Plan plan(cfg,std::size_t(tokens),batches,std::size_t(options_.param_grad_rows));
                    parameter_reduce_cuda::launch<T,Storage>(compute_,cfg,std::size_t(tokens),batches,wc,
                        input,initial_state,workspace,parameter_grad,workspace+base,std::size_t(options_.param_grad_rows));
                    ++stats_.param_reduction_calls;
                    stats_.param_reduction_tiles+=plan.tiles;
                    reduced=true;
                }
            }
            if (!reduced) {
                backward_kernel<T,Storage><<<blocks(jobs),threads_,byte_count<Storage>(staged),compute_>>>(
                    phase,jobs,cfg,std::size_t(tokens),parameters,input,initial_state,workspace,
                    output_grad,final_state_grad,input_grad,initial_state_grad,parameter_grad,
                    staged,skip_matrices,wc,batches,precision_==MatmulPrecision::BF16);
                checked(cudaGetLastError(),"launch GDN backward phase");
            }
            if constexpr (std::is_same<T,Storage>::value) {
            if (tiled && phase==7 && parameter_grad) {
                const T* z=workspace+w.z;
                weight_gradient(rows,cfg.dim,cfg.q_width(),z,workspace+w.d_raw_q,parameter_grad+a.q);
                weight_gradient(rows,cfg.dim,cfg.q_width(),z,workspace+w.d_raw_k,parameter_grad+a.k);
                weight_gradient(rows,cfg.dim,cfg.v_width(),z,workspace+w.d_raw_v,parameter_grad+a.v);
                weight_gradient(rows,cfg.dim,cfg.v_width(),z,workspace+w.d_gate,parameter_grad+a.gate);
                weight_gradient(rows,cfg.v_width(),cfg.dim,workspace+w.mixed,output_grad,parameter_grad+a.out);
                weight_gradient(rows,cfg.dim,cfg.heads,z,workspace+w.d_dt,parameter_grad+a.dt_proj);
                weight_gradient(rows,cfg.dim,cfg.heads,z,workspace+w.d_beta_logit,parameter_grad+a.beta);
            }
            }
        }
    }

    void checkpoint(T* dst, const T* src, std::size_t count, int slot) override {
        check_slot(slot);
        if (!options_.overlap) { copy(dst, src, count); return; }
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

    void checkpoint_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                         std::size_t row_elements,std::size_t rows,int slot) override {
        check_slot(slot);
        if (!rows || !row_elements) return;
        if (!options_.overlap) { copy_rows(dst,dst_stride,src,src_stride,row_elements,rows); return; }
        if (row_elements>dst_stride || row_elements>src_stride)
            throw std::invalid_argument("checkpoint row width exceeds pitch");
        if (rows==1) { checkpoint(dst,src,row_elements,slot); return; }
        if (checkpoint_active_[slot])
            checked(cudaStreamWaitEvent(compute_,checkpoint_done_[slot],0),"checkpoint row slot reuse");
        checked(cudaEventRecord(checkpoint_ready_[slot],compute_),"record checkpoint rows ready");
        checked(cudaStreamWaitEvent(transfer_,checkpoint_ready_[slot],0),"checkpoint rows wait for producer");
        if (rows && row_elements && (dst!=src || dst_stride!=src_stride))
            copy_rows_on_stream(transfer_,dst,dst_stride,src,src_stride,row_elements,rows);
        checked(cudaEventRecord(checkpoint_done_[slot],transfer_),"record checkpoint rows done");
        checkpoint_active_[slot]=true;
    }

    void wait_checkpoint(int slot) override {
        check_slot(slot);
        if (options_.overlap && checkpoint_active_[slot])
            checked(cudaStreamWaitEvent(compute_, checkpoint_done_[slot], 0),
                    "wait checkpoint before source reuse");
    }

    void prefetch(T* dst, const T* src, std::size_t count, int slot) override {
        check_slot(slot);
        if (!options_.overlap) { copy(dst, src, count); return; }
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

    void prefetch_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                       std::size_t row_elements,std::size_t rows,int slot) override {
        check_slot(slot);
        if (!rows || !row_elements) return;
        if (!options_.overlap) { copy_rows(dst,dst_stride,src,src_stride,row_elements,rows); return; }
        if (row_elements>dst_stride || row_elements>src_stride)
            throw std::invalid_argument("prefetch row width exceeds pitch");
        if (rows==1) { prefetch(dst,src,row_elements,slot); return; }
        // Protect every row in the staging tile with the same producer/reader
        // ordering as the contiguous transfer path, using one pitched copy.
        checked(cudaEventRecord(prefetch_ready_[slot],compute_),"record prefetch rows ready");
        checked(cudaStreamWaitEvent(transfer_,prefetch_ready_[slot],0),"prefetch rows wait for readers");
        if (rows && row_elements && (dst!=src || dst_stride!=src_stride))
            copy_rows_on_stream(transfer_,dst,dst_stride,src,src_stride,row_elements,rows);
        checked(cudaEventRecord(prefetch_done_[slot],transfer_),"record prefetch rows done");
        prefetch_active_[slot]=true;
    }

    void wait_prefetch(int slot) override {
        check_slot(slot);
        if (options_.overlap && prefetch_active_[slot])
            checked(cudaStreamWaitEvent(compute_, prefetch_done_[slot], 0),
                    "wait prefetch before consumption");
    }

    void prepare_weights(const Storage* parameters,std::size_t count,std::uint64_t version=0) override {
        ++stats_.prepare_calls;
        if (count && !parameters) throw std::invalid_argument("weight pointer is null");
        if (prepared_ && parameters==prepared_weights_ && count==prepared_count_ && version==prepared_version_)
            return;
        const std::size_t bytes=byte_count<Storage>(count);
        auto plan=plan_weight_cache(bytes,std::max(0,properties_.l2CacheSize),
            std::max(0,properties_.persistingL2CacheMaxSize),
            std::max(0,properties_.accessPolicyMaxWindowSize),options_.l2_fraction,
            options_.l2_window_bytes,options_.l2_offset_bytes,options_.cache_weights);
        const bool had_prepared=prepared_;
        prepared_=false; // A failed rebind must not make a subsequent retry skip work.
        stats_.version=version;
        stats_.policy_supported=plan.policy_supported;
        stats_.reason=options_.cache_weights?
            (plan.policy_supported?"bounded L2 policy requested; residency is not guaranteed":
             "device/configuration has no L2 persistence support; ordinary prewarm remains available"):
            "L2 persistence disabled independently of prewarm and GEMM";
        if (l2_policy_modified_ && !plan.persisting_bytes) restore_policy();
        if (had_prepared && parameters!=prepared_weights_ && l2_policy_modified_)
            checked(cudaCtxResetPersistingL2Cache(),"reset previous weight priority before rebind");
        // The content version changes after an optimizer step, but the same
        // address/window does not require reconfiguring the stream policy.
        if (!(stats_.policy_active && parameters==prepared_weights_ &&
              plan.offset_bytes==stats_.offset_bytes && plan.window_bytes==stats_.window_bytes))
            apply_policy(parameters,plan);
        else plan.persisting_bytes=stats_.persisting_bytes;
        stats_.total_bytes=plan.total_bytes;
        stats_.offset_bytes=plan.offset_bytes;
        stats_.window_bytes=plan.window_bytes;
        stats_.l2_budget_bytes=plan.l2_budget_bytes;
        stats_.persisting_bytes=stats_.policy_active?plan.persisting_bytes:0;
        stats_.full_coverage=plan.full_coverage;
        if (options_.prewarm_weights && plan.window_bytes) {
            const auto* words=reinterpret_cast<const std::uint32_t*>(
                reinterpret_cast<const unsigned char*>(parameters)+plan.offset_bytes);
            const std::size_t word_count=plan.window_bytes/sizeof(std::uint32_t);
            const unsigned grid=unsigned(std::min<std::size_t>(256,(word_count+255)/256));
            prewarm_weight_window<<<grid,256,0,compute_>>>(words,word_count,warm_sink_);
            checked(cudaGetLastError(),"launch explicit L2 weight prewarm");
            stats_.prewarmed_bytes+=plan.window_bytes;
            ++stats_.prewarm_launches;
        }
        prepared_weights_=parameters; prepared_count_=count; prepared_version_=version;
        prepared_=true;
    }
    WeightCacheStats cache_stats() const override { return stats_; }
    void finish_transfers() override {
        if (!options_.overlap) return;
        for (int slot=0;slot<2;++slot) {
            if (checkpoint_active_[slot])
                checked(cudaStreamWaitEvent(compute_,checkpoint_done_[slot],0),"join checkpoint on caller stream");
            if (prefetch_active_[slot])
                checked(cudaStreamWaitEvent(compute_,prefetch_done_[slot],0),"join prefetch on caller stream");
        }
    }
    void synchronize() override {
        if (compute_initialized_) checked(cudaStreamSynchronize(compute_),"synchronize compute stream");
        if (transfer_) checked(cudaStreamSynchronize(transfer_),"synchronize transfer stream");
    }

};

} // namespace

template <class T,class Storage>
std::unique_ptr<Backend<T,Storage>> make_cuda_backend(const BackendOptions& options,void* stream,bool borrow) {
    return std::unique_ptr<Backend<T,Storage>>(new CudaBackend<T,Storage>(options,stream,borrow));
}

template std::unique_ptr<Backend<float>> make_cuda_backend<float>(const BackendOptions&,void*,bool);
template std::unique_ptr<Backend<double>> make_cuda_backend<double>(const BackendOptions&,void*,bool);

template std::unique_ptr<Backend<float,BFloat16>> make_cuda_backend<float,BFloat16>(const BackendOptions&,void*,bool);

} // namespace gdn
