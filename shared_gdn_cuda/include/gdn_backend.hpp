#pragma once

#include "gdn_types.hpp"
#include <cstddef>
#include <memory>

namespace gdn {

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

    virtual void forward(const Config&, int tokens, const T* parameters,
                         const T* input, const T* initial_state, T* workspace,
                         T* output, T* final_state) = 0;
    // workspace must contain forward intermediates for this exact input/state.
    // Parameter gradients accumulate; input/state gradients are overwritten.
    virtual void backward(const Config&, int tokens, const T* parameters,
                          const T* input, const T* initial_state, T* workspace,
                          const T* output_grad, const T* final_state_grad,
                          T* input_grad, T* initial_state_grad,
                          T* parameter_grad) = 0;

    // A checkpoint copies from a just-produced compute buffer into a stable
    // device tape. The caller must wait before overwriting its source or
    // reusing the same event slot. Merely reading the source is safe.
    virtual void checkpoint(T* dst, const T* src, std::size_t count, int slot) = 0;
    virtual void wait_checkpoint(int slot) = 0;

    // Prefetch copies an immutable checkpoint into a staging buffer. Queue a
    // wait before consumption. The implementation also protects a staging
    // buffer from reuse before earlier compute-stream readers have finished.
    virtual void prefetch(T* dst, const T* src, std::size_t count, int slot) = 0;
    virtual void wait_prefetch(int slot) = 0;

    // Optional L2 persistence preference, never a residency guarantee.
    virtual void prefer_weights(const T* parameters, std::size_t count) = 0;
    virtual void synchronize() = 0;
};

template <class T> std::unique_ptr<Backend<T>> make_cpu_backend();
template <class T>
std::unique_ptr<Backend<T>> make_cuda_backend(bool overlap, bool cache_weights);

} // namespace gdn
