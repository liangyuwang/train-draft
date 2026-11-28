#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include "gdn_wy_math.hpp"
#include <algorithm>
#include <cstring>

namespace gdn {
template <class T,class Storage> class CpuBackend final : public Backend<T,Storage> {
    WeightCacheStats stats_;
    BackendOptions options_;
public:
    explicit CpuBackend(const BackendOptions& options):options_(options) {
        selected_wy_chunk(options_,0); resolved_matmul_precision<T,Storage>(options_);
        if (options_.wy_precision!=WYPrecision::FP32 || options_.wy_tensor_backward || options_.wy_tensor_boundary)
            throw std::invalid_argument("bf16x6 WY requires a CUDA backend; CPU reference stays full precision");
    }
    std::size_t workspace_size(const Config& c,std::size_t n,bool training,std::size_t batches=1) const override {
        const int chunk=selected_wy_chunk(options_,n);
        return planned_workspace_size(c,n,training,chunk,batches);
    }
    const char* name() const override { return "cpu"; }
    T* allocate(std::size_t n) override { return new T[std::max<std::size_t>(n, 1)]; }
    void release(T* p) override { delete[] p; }
    void upload(T* dst, const T* src, std::size_t n) override { copy(dst, src, n); }
    void download(T* dst, const T* src, std::size_t n) override { copy(dst, src, n); }
    void copy(T* dst, const T* src, std::size_t n) override {
        if (n) std::memmove(dst, src, n*sizeof(T));
    }
    void copy_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                   std::size_t row_elements,std::size_t rows) override {
        if (!rows || !row_elements) return;
        for (std::size_t row=0;row<rows;++row) copy(dst+row*dst_stride,src+row*src_stride,row_elements);
    }
    void copy_activation_rows(Storage* dst,std::size_t dst_stride,const Storage* src,std::size_t src_stride,
                              std::size_t row_elements,std::size_t rows) override {
        if (!rows || !row_elements) return;
        if (row_elements>dst_stride || row_elements>src_stride) throw std::invalid_argument("activation row width exceeds pitch");
        for (std::size_t row=0;row<rows;++row)
            std::memmove(dst+row*dst_stride,src+row*src_stride,row_elements*sizeof(Storage));
    }
    void checkpoint_activation_rows(Storage* dst,std::size_t ds,const Storage* src,std::size_t ss,
                                    std::size_t width,std::size_t rows,int) override { copy_activation_rows(dst,ds,src,ss,width,rows); }
    void prefetch_activation_rows(Storage* dst,std::size_t ds,const Storage* src,std::size_t ss,
                                  std::size_t width,std::size_t rows,int) override { copy_activation_rows(dst,ds,src,ss,width,rows); }
    void zero(T* p, std::size_t n) override { std::fill_n(p, n, T(0)); }
    void forward(const Config& c,int n,const Storage* p,const Storage* x,
                 const T* si,T* w,Storage* y,T* so,bool save_intermediates=true,
                 std::size_t batches=1) override {
        if (n<0) throw std::invalid_argument("negative token count");
        const int chunk=selected_wy_chunk(options_,std::size_t(n));
        const WorkspaceLayout b(c,n,save_intermediates,chunk,batches);
        const auto state_size=StateLayout(c).total;
        if (batches>1) ++stats_.batched_forward_calls;
        for (int phase=0;phase<forward_phases();++phase) {
            if (phase==4 && chunk) {
                const wy::Shape shape(c,n,chunk);
                const auto core=wy::Layout(shape,save_intermediates).total;
                for (std::size_t sample=0;sample<batches;++sample) {
                    const auto row=sample*std::size_t(n);
                    const wy::Inputs<T> in{w+b.q+row*c.q_width(),w+b.k+row*c.q_width(),
                        w+b.v+row*c.v_width(),w+b.alpha+row*c.heads,w+b.beta+row*c.heads};
                    wy::forward(shape,in,si?si+sample*state_size:nullptr,w+b.total+sample*core,
                                w+b.readout+row*c.v_width(),so?so+sample*state_size:nullptr,save_intermediates);
                }
                ++stats_.wy_forward_calls;
                stats_.wy_chunks+=batches*((std::size_t(n)+chunk-1)/chunk);
            } else for (std::size_t j=0;j<forward_jobs(phase,c,n,batches);++j)
                forward_job<T,Storage>(phase,j,c,n,p,x,si,w,y,so,save_intermediates,chunk,batches,resolved_matmul_precision<T,Storage>(options_)==MatmulPrecision::BF16);
        }
    }
    void backward(const Config& c,int n,const Storage* p,const Storage* x,
                  const T* si,T* w,const Storage* dy,const T* dso,
                  Storage* dx,T* dsi,T* dp,std::size_t batches=1) override {
        if (n<0) throw std::invalid_argument("negative token count");
        const int chunk=selected_wy_chunk(options_,std::size_t(n));
        const WorkspaceLayout b(c,n,true,chunk,batches);
        const auto state_size=StateLayout(c).total;
        if (batches>1) ++stats_.batched_backward_calls;
        for (int phase=0;phase<backward_phases();++phase) {
            if (phase==2 && chunk) {
                const wy::Shape shape(c,n,chunk);
                const auto core=wy::Layout(shape,true).total;
                for (std::size_t sample=0;sample<batches;++sample) {
                    const auto row=sample*std::size_t(n);
                    const wy::Inputs<T> in{w+b.q+row*c.q_width(),w+b.k+row*c.q_width(),
                        w+b.v+row*c.v_width(),w+b.alpha+row*c.heads,w+b.beta+row*c.heads};
                    const wy::Gradients<T> grad{w+b.d_q+row*c.q_width(),w+b.d_k+row*c.q_width(),
                        w+b.d_v+row*c.v_width(),w+b.d_alpha+row*c.heads,w+b.d_beta+row*c.heads};
                    wy::backward(shape,in,w+b.total+sample*core,w+b.d_readout+row*c.v_width(),
                        dso?dso+sample*state_size:nullptr,grad,dsi?dsi+sample*state_size:nullptr);
                }
                ++stats_.wy_backward_calls;
            } else for (std::size_t j=0;j<backward_jobs(phase,c,n,batches);++j)
                backward_job<T,Storage>(phase,j,c,n,p,x,si,w,dy,dso,dx,dsi,dp,chunk,batches,resolved_matmul_precision<T,Storage>(options_)==MatmulPrecision::BF16);
        }
    }
    void checkpoint(T* dst, const T* src, std::size_t n, int) override { copy(dst,src,n); }
    void wait_checkpoint(int) override {}
    void checkpoint_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                         std::size_t row_elements,std::size_t rows,int) override {
        copy_rows(dst,dst_stride,src,src_stride,row_elements,rows);
    }
    void prefetch(T* dst, const T* src, std::size_t n, int) override { copy(dst,src,n); }
    void wait_prefetch(int) override {}
    void prefetch_rows(T* dst,std::size_t dst_stride,const T* src,std::size_t src_stride,
                       std::size_t row_elements,std::size_t rows,int) override {
        copy_rows(dst,dst_stride,src,src_stride,row_elements,rows);
    }
    void prepare_weights(const Storage*, std::size_t count, std::uint64_t version=0) override {
        ++stats_.prepare_calls; stats_.total_bytes=count*sizeof(Storage); stats_.version=version;
        stats_.reason="CPU backend has no device cache or GPU prewarm";
    }
    WeightCacheStats cache_stats() const override { return stats_; }
    void finish_transfers() override {}
    void synchronize() override {}
};
template <class T,class Storage> std::unique_ptr<Backend<T,Storage>> make_cpu_backend(const BackendOptions& options) {
    return std::unique_ptr<Backend<T,Storage>>(new CpuBackend<T,Storage>(options));
}
template std::unique_ptr<Backend<float>> make_cpu_backend<float>(const BackendOptions&);
template std::unique_ptr<Backend<double>> make_cpu_backend<double>(const BackendOptions&);
template std::unique_ptr<Backend<float,BFloat16>> make_cpu_backend<float,BFloat16>(const BackendOptions&);
} // namespace gdn
