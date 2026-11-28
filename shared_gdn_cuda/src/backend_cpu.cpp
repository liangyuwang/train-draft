#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include "gdn_wy_math.hpp"
#include <algorithm>
#include <cstring>

namespace gdn {
template <class T> class CpuBackend final : public Backend<T> {
    WeightCacheStats stats_;
    BackendOptions options_;
public:
    explicit CpuBackend(const BackendOptions& options):options_(options) { selected_wy_chunk(options_,0); }
    std::size_t workspace_size(const Config& c,std::size_t n,bool training) const override {
        const int chunk=selected_wy_chunk(options_,n);
        return planned_workspace_size(c,n,training,chunk);
    }
    const char* name() const override { return "cpu"; }
    T* allocate(std::size_t n) override { return new T[std::max<std::size_t>(n, 1)]; }
    void release(T* p) override { delete[] p; }
    void upload(T* dst, const T* src, std::size_t n) override { copy(dst, src, n); }
    void download(T* dst, const T* src, std::size_t n) override { copy(dst, src, n); }
    void copy(T* dst, const T* src, std::size_t n) override {
        if (n) std::memmove(dst, src, n*sizeof(T));
    }
    void zero(T* p, std::size_t n) override { std::fill_n(p, n, T(0)); }
    void forward(const Config& c, int n, const T* p, const T* x,
                 const T* si, T* w, T* y, T* so, bool save_intermediates=true) override {
        const int chunk=selected_wy_chunk(options_,n);
        const WorkspaceLayout b(c,n,save_intermediates,chunk);
        for (int phase=0; phase<forward_phases(); ++phase) {
            if (phase==4 && chunk) {
                const wy::Shape shape(c,n,chunk);
                const wy::Inputs<T> in{w+b.q,w+b.k,w+b.v,w+b.alpha,w+b.beta};
                wy::forward(shape,in,si,w+b.total,w+b.readout,so,save_intermediates);
                ++stats_.wy_forward_calls; stats_.wy_chunks+=(std::size_t(n)+chunk-1)/chunk;
            } else for (std::size_t j=0; j<forward_jobs(phase,c,n); ++j)
                forward_job(phase,j,c,n,p,x,si,w,y,so,save_intermediates,chunk);
        }
    }
    void backward(const Config& c, int n, const T* p, const T* x,
                  const T* si, T* w, const T* dy, const T* dso,
                  T* dx, T* dsi, T* dp) override {
        const int chunk=selected_wy_chunk(options_,n);
        const WorkspaceLayout b(c,n,true,chunk);
        for (int phase=0; phase<backward_phases(); ++phase) {
            if (phase==2 && chunk) {
                const wy::Shape shape(c,n,chunk);
                const wy::Inputs<T> in{w+b.q,w+b.k,w+b.v,w+b.alpha,w+b.beta};
                const wy::Gradients<T> grad{w+b.d_q,w+b.d_k,w+b.d_v,w+b.d_alpha,w+b.d_beta};
                wy::backward(shape,in,w+b.total,w+b.d_readout,dso,grad,dsi);
                ++stats_.wy_backward_calls;
            } else for (std::size_t j=0; j<backward_jobs(phase,c,n); ++j)
                backward_job(phase,j,c,n,p,x,si,w,dy,dso,dx,dsi,dp,chunk);
        }
    }
    void checkpoint(T* dst, const T* src, std::size_t n, int) override { copy(dst,src,n); }
    void wait_checkpoint(int) override {}
    void prefetch(T* dst, const T* src, std::size_t n, int) override { copy(dst,src,n); }
    void wait_prefetch(int) override {}
    void prepare_weights(const T*, std::size_t count, std::uint64_t version=0) override {
        ++stats_.prepare_calls; stats_.total_bytes=count*sizeof(T); stats_.version=version;
        stats_.reason="CPU backend has no device cache or GPU prewarm";
    }
    WeightCacheStats cache_stats() const override { return stats_; }
    void finish_transfers() override {}
    void synchronize() override {}
};
template <class T> std::unique_ptr<Backend<T>> make_cpu_backend(const BackendOptions& options) {
    return std::unique_ptr<Backend<T>>(new CpuBackend<T>(options));
}
template std::unique_ptr<Backend<float>> make_cpu_backend<float>(const BackendOptions&);
template std::unique_ptr<Backend<double>> make_cpu_backend<double>(const BackendOptions&);
} // namespace gdn
