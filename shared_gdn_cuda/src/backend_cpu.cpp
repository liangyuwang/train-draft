#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include <algorithm>
#include <cstring>

namespace gdn {
template <class T> class CpuBackend final : public Backend<T> {
    WeightCacheStats stats_;
public:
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
        for (int phase=0; phase<forward_phases(); ++phase)
            for (std::size_t j=0; j<forward_jobs(phase,c,n); ++j)
                forward_job(phase,j,c,n,p,x,si,w,y,so,save_intermediates);
    }
    void backward(const Config& c, int n, const T* p, const T* x,
                  const T* si, T* w, const T* dy, const T* dso,
                  T* dx, T* dsi, T* dp) override {
        for (int phase=0; phase<backward_phases(); ++phase)
            for (std::size_t j=0; j<backward_jobs(phase,c,n); ++j)
                backward_job(phase,j,c,n,p,x,si,w,dy,dso,dx,dsi,dp);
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
template <class T> std::unique_ptr<Backend<T>> make_cpu_backend() {
    return std::unique_ptr<Backend<T>>(new CpuBackend<T>());
}
template std::unique_ptr<Backend<float>> make_cpu_backend<float>();
template std::unique_ptr<Backend<double>> make_cpu_backend<double>();
} // namespace gdn
