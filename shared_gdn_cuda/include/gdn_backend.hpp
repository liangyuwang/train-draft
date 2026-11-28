#pragma once

#include "gdn_types.hpp"
#include "gdn_workspace.hpp"
#include <cstddef>
#include <memory>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace gdn {

enum class GemmMode { Scalar, Tiled, Cublas };
enum class RecurrenceMode { Recurrent, WY, Auto };
struct BackendOptions {
    bool overlap=false, cache_weights=false, prewarm_weights=false;
    bool stage_weights=false, parallel_recurrence=true, allow_tf32=false;
    GemmMode gemm=GemmMode::Cublas;
    RecurrenceMode recurrence=RecurrenceMode::Auto;
    int wy_chunk_size=32, wy_min_tokens=256;
    double l2_fraction=0.5;
    std::size_t l2_window_bytes=0, l2_offset_bytes=0;
};
struct WeightCacheStats {
    std::size_t total_bytes=0, offset_bytes=0, window_bytes=0;
    std::size_t l2_budget_bytes=0, persisting_bytes=0, prewarmed_bytes=0;
    std::uint64_t prewarm_launches=0, prepare_calls=0, version=0;
    std::uint64_t parallel_forward_launches=0, parallel_backward_launches=0;
    std::uint64_t recurrence_fallbacks=0, cublas_phase_calls=0;
    std::uint64_t wy_forward_calls=0, wy_backward_calls=0, wy_chunks=0;
    std::uint64_t batched_forward_calls=0, batched_backward_calls=0;
    bool policy_supported=false, policy_active=false, full_coverage=false;
    bool prewarm_enabled=false;
    std::string reason;
};


inline int selected_wy_chunk(const BackendOptions& options,std::size_t tokens) {
    if (options.wy_chunk_size!=16 && options.wy_chunk_size!=32 && options.wy_chunk_size!=64)
        throw std::invalid_argument("wy_chunk_size must be 16, 32 or 64");
    if (options.wy_min_tokens<1)
        throw std::invalid_argument("wy_min_tokens must be positive");
    // Dispatch depends on each sequence length, never B*tokens. This threshold
    // is intentionally unchanged until batched GPU measurements can tune it.
    // Decode has no time-parallel work; even forced WY keeps this exact path.
    if (tokens<=1 || options.recurrence==RecurrenceMode::Recurrent) return 0;
    if (options.recurrence==RecurrenceMode::Auto && tokens<std::size_t(options.wy_min_tokens)) return 0;
    return options.wy_chunk_size;
}

// All pointers returned by allocate() belong to the backend. Host code may add
// offsets, but must use upload/download to access their contents. Operations
// other than upload/download/synchronize are allowed to enqueue asynchronously.
template <class T> class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;
    virtual T* allocate(std::size_t count) = 0;
    virtual void release(T* pointer) = 0;
    virtual void upload(T* dst, const T* host, std::size_t count) = 0;
    virtual void download(T* host, const T* src, std::size_t count) = 0;
    virtual void copy(T* dst, const T* src, std::size_t count) = 0;
    virtual void zero(T* dst, std::size_t count) = 0;
    // Pitched D2D views, measured in elements. Rows must not overlap each other.
    virtual void copy_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                           std::size_t row_elements,std::size_t rows) = 0;

    // Dispatch-dependent layouts are not monotonic in token count: a short
    // tail may select recurrent storage after a larger window selected WY.
    virtual std::size_t workspace_size(const Config&,std::size_t tokens,bool training,std::size_t batches=1) const = 0;

    // Inputs/outputs are packed [batches,tokens,dim]; cache is [batches,S],
    // where S=StateLayout(config).total. Parameters and accumulated gradients
    // are shared across samples. B=1 preserves the original layout.
    virtual void forward(const Config&, int tokens, const T* parameters,
                         const T* input, const T* initial_state, T* workspace,
                         T* output, T* final_state, bool save_intermediates=true,std::size_t batches=1) = 0;
    // workspace must contain forward intermediates for this exact input/state.
    // Parameter gradients accumulate; input/state gradients are overwritten.
    virtual void backward(const Config&, int tokens, const T* parameters,
                          const T* input, const T* initial_state, T* workspace,
                          const T* output_grad, const T* final_state_grad,
                          T* input_grad, T* initial_state_grad,
                          T* parameter_grad,std::size_t batches=1) = 0;

    // A checkpoint copies from a just-produced compute buffer into a stable
    // device tape. The caller must wait before overwriting its source or
    // reusing the same event slot. Merely reading the source is safe.
    virtual void checkpoint(T* dst, const T* src, std::size_t count, int slot) = 0;
    virtual void wait_checkpoint(int slot) = 0;
    virtual void checkpoint_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                                 std::size_t row_elements,std::size_t rows,int slot) = 0;

    // Prefetch copies an immutable checkpoint into a staging buffer. Queue a
    // wait before consumption. The implementation also protects a staging
    // buffer from reuse before earlier compute-stream readers have finished.
    virtual void prefetch(T* dst, const T* src, std::size_t count, int slot) = 0;
    virtual void wait_prefetch(int slot) = 0;
    virtual void prefetch_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                               std::size_t row_elements,std::size_t rows,int slot) = 0;

    // If prewarm is enabled, enqueue a real weight read on the compute stream
    // once per pointer/size/version. Call after initialization, before loops.
    virtual void prepare_weights(const T* parameters, std::size_t count,
                                 std::uint64_t version=0) = 0;
    virtual WeightCacheStats cache_stats() const = 0;
    // Compatibility for the standalone runtime; this now prepares, not merely
    // suggests persistence. New callers should use the explicit method above.
    void prefer_weights(const T* parameters, std::size_t count) {
        prepare_weights(parameters,count,0);
    }
    // Join copy completion onto compute, without blocking the host. Borrowed
    // PyTorch streams use this before returning allocator-owned tensors.
    virtual void finish_transfers() = 0;
    virtual void synchronize() = 0;
};

template <class T> std::unique_ptr<Backend<T>> make_cpu_backend(const BackendOptions& options=BackendOptions{});
template <class T>
std::unique_ptr<Backend<T>> make_cuda_backend(const BackendOptions& options,
                                             void* compute_stream=nullptr,
                                             bool borrow_compute=false);

} // namespace gdn
