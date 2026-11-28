#include "gdn_wy_boundary_tensor_math.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using __nv_bfloat16=gdn::BFloat16;
inline __nv_bfloat16 __float2bfloat16_rn(float x) { return gdn::BFloat16(x); }
inline void __syncwarp() {}
// Each participating host thread stands for one whole logical warp. Barriers
// implement the real cross-warp dependency instead of becoming no-ops.
class CtaBarrier {
    std::mutex mutex; std::condition_variable cv;
    unsigned width,arrived=0,epoch=0; bool aggregate=false,result=false;
public:
    explicit CtaBarrier(unsigned n):width(n) {}
    int wait(bool value=false) {
        std::unique_lock<std::mutex> lock(mutex);
        const auto previous=epoch;
        aggregate=aggregate || value;
        if (++arrived==width) {
            result=aggregate; aggregate=false; arrived=0; ++epoch; cv.notify_all();
        } else cv.wait(lock,[&]{return epoch!=previous;});
        return result;
    }
};
static CtaBarrier* current_barrier=nullptr;
inline int __syncthreads_or(bool value) { return current_barrier->wait(value); }
inline void __syncthreads() { current_barrier->wait(); }
static std::atomic<std::size_t> a_loads{0},b_loads{0},mma_calls{0};
inline void host_count_a() { ++a_loads; }
inline void host_count_b() { ++b_loads; }
static int active_warps=1;
inline bool __any_sync(unsigned,bool x) { return x; }
#define __CUDA_ARCH__ 800
#define __device__
#define __global__
#define __shared__
#define __align__(n) alignas(n)
struct Index { std::size_t x; };
static thread_local Index threadIdx{0};
static Index blockIdx{0},gridDim{1},blockDim{32};
namespace nvcuda { namespace wmma {
enum use { matrix_a,matrix_b,accumulator };
struct row_major {}; struct col_major {};
enum memory_layout { mem_row_major };
template<use U,int M,int N,int K,class T,class Layout=void> struct fragment {
    float x[256]; static constexpr int num_elements=256;
};
template<class F> void fill_fragment(F& f,float x) { std::fill(f.x,f.x+256,x); }
template<use U,int M,int N,int K,class T,class Layout>
void load_matrix_sync(fragment<U,M,N,K,T,Layout>& f,const T* src,int stride) {
    if (reinterpret_cast<std::uintptr_t>(src)%32 || stride!=16)
        throw std::runtime_error("WMMA load alignment or stride");
    for (int i=0;i<16;++i) for(int j=0;j<16;++j)
        f.x[i*16+j]=float(src[std::is_same<Layout,row_major>::value?i*stride+j:j*stride+i]);
}
template<class C,class A,class B> void mma_sync(C& dst,const A& a,const B& b,const C& old) {
    ++mma_calls;
    for (int i=0;i<16;++i) for (int j=0;j<16;++j) {
        float sum=old.x[i*16+j];
        for (int p=0;p<16;++p) sum=std::fma(a.x[i*16+p],b.x[p*16+j],sum);
        dst.x[i*16+j]=sum;
    }
}
template<class C> void store_matrix_sync(float* dst,const C& c,int stride,memory_layout) {
    if (reinterpret_cast<std::uintptr_t>(dst)%32 || stride!=16)
        throw std::runtime_error("WMMA store alignment or stride");
    std::copy(c.x,c.x+256,dst);
}
} }

namespace gdn { namespace wy_cooperative {
// Emulates the exact warp-lane reduction order of backward_solve. Its shuffle
// intrinsics require GPU execution (separate adapter tests cover warp shuffles).
template<class T> void backward_solve(const wy::Shape& s,const T* work,T* rhs,
    std::size_t b,std::size_t h,std::size_t length,std::size_t tile,std::size_t valid) {
    const wy::Layout a(s,true);const auto warp=threadIdx.x/32,warps=blockDim.x/32;
    for(std::size_t j=warp;j<valid;j+=warps)for(std::size_t stop=length;stop>0;--stop) {
        const auto i=stop-1;T sums[32]{};
        for(std::size_t lane=0;lane<32;++lane)
            for(std::size_t r=i+1+lane;r<length;r+=32)
                sums[lane]+=work[a.lower+s.matrix(b,h,r,i)]*rhs[r*tile+j];
        for(unsigned delta=16;delta;delta/=2)
            for(unsigned lane=0;lane<32-delta;++lane)sums[lane]+=sums[lane+delta];
        rhs[i*tile+j]-=sums[0];
    }
    __syncthreads();
}
} }
namespace gdn { namespace wy_boundary_tensor {
alignas(32) double storage[65536];
// @BOUNDARY_KERNELS@
} }
std::size_t cases=0,checks=0;
double max_output=0,max_state=0,max_gradient=0,max_strict=0;
double max_direct_contract=0,max_direct_output=0,max_direct_state=0,max_direct_gradient=0;
std::size_t direct_cases=0;
void require(bool value,const char* msg){++checks;if(!value)throw std::runtime_error(msg);}
template<bool Backward,bool Direct=false> void boundary(const gdn::wy::Shape& s,const gdn::wy::Inputs<float>& in,
    float* work,const float* dout,const float* initial,float* final,std::size_t batches,
    std::size_t work_stride,std::size_t state_stride) {
    gridDim.x=3;blockDim.x=32*active_warps;
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) {
        CtaBarrier barrier(active_warps);current_barrier=&barrier;
        std::vector<std::thread> threads;
        for(int warp=0;warp<active_warps;++warp)threads.emplace_back([&,warp] {
            threadIdx.x=32*warp;
            if(active_warps==1)gdn::wy_boundary_tensor::boundary_kernel<Backward,1,Direct>(s,in,work,dout,initial,final,batches,work_stride,state_stride);
            if(active_warps==2)gdn::wy_boundary_tensor::boundary_kernel<Backward,2,Direct>(s,in,work,dout,initial,final,batches,work_stride,state_stride);
            if(active_warps==4)gdn::wy_boundary_tensor::boundary_kernel<Backward,4,Direct>(s,in,work,dout,initial,final,batches,work_stride,state_stride);
        });
        for(auto& thread:threads)thread.join();current_barrier=nullptr;
    }
}
// Independent scalar implementation of the direct-BF16 boundary arithmetic.
// It rounds dense-product operands at the same operation boundaries, but has
// no shared-memory packs, WMMA fragments, CTA indexing or device stores.
// This is an arithmetic-contract check, not an FLA/FP64 accuracy endorsement.
template<bool Backward> void quantized_boundary(const gdn::wy::Shape& s,
    const gdn::wy::Inputs<float>& in,float* work,const float* dout,
    const float* initial,float* final) {
    const gdn::wy::Layout a(s,Backward);
    const auto safe=[](float x) {
        return x==0 || (std::abs(x)>=0x1p-126f && std::abs(x)<=0x1p+46f);
    };
    const auto rounded=[](float x){return float(gdn::BFloat16(x));};
    for(std::size_t h=0;h<s.h;++h)for(std::size_t v0=0;v0<s.v;v0+=16) {
        const auto valid=std::min<std::size_t>(16,s.v-v0);
        std::vector<float> live(s.k*16),rhs(s.c*16);
        for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<valid;++j) {
            live[k*16+j]=initial?initial[s.state(0,h,k,v0+j)]:0;
            work[(Backward?a.d_states:a.states)+s.state(Backward?s.blocks():0,h,k,v0+j)]=live[k*16+j];
        }
        for(std::size_t step=0;step<s.blocks();++step) {
            const auto b=Backward?s.blocks()-1-step:step,length=s.length(b),last=length-1;
            auto multiply=[&](int product) {
                const auto rows=product==0 || product==2 || product==3?length:s.k;
                const auto reduction=product==0 || product==2?s.k:length;
                auto left=[&](std::size_t i,std::size_t p) {
                    if(i>=rows)return 0.f;
                    const auto rp=s.row(b,h,p);
                    switch(product) {
                        case 0:return work[a.w+s.row(b,h,i)*s.k+p];
                        case 1:return work[a.decay+s.matrix(b,h,last,p)]*in.k[rp*s.k+i];
                        case 2:return in.k[s.row(b,h,i)*s.k+p];
                        case 3:return p<i?0.f:work[a.decay+s.matrix(b,h,p,i)]*work[a.qk+s.matrix(b,h,p,i)];
                        case 4:return work[a.prefix+rp]*in.q[rp*s.k+i];
                        default:return work[a.prefix+rp]*in.beta[rp]*in.k[rp*s.k+i];
                    }
                };
                auto right=[&](std::size_t p,std::size_t j) {
                    if(j>=valid)return 0.f;
                    if(product==0 || product==2)return live[p*16+j];
                    if(product==1 || product==5)return rhs[p*16+j];
                    return dout[s.row(b,h,p)*s.v+v0+j];
                };
                for(std::size_t i0=0;i0<rows;i0+=16) {
                    bool unsafe=false;
                    for(std::size_t p=0;p<reduction;++p)for(std::size_t at=0;at<16;++at)
                        unsafe=unsafe || !safe(left(i0+at,p)) || !safe(right(p,at));
                    for(std::size_t i=i0;i<std::min(i0+16,rows);++i)for(std::size_t j=0;j<valid;++j) {
                        float dot=0;
                        for(std::size_t p=0;p<reduction;++p) {
                            const float x=left(i,p),y=right(p,j);
                            if(unsafe)dot+=x*y;
                            else dot=std::fma(rounded(x),rounded(y),dot);
                        }
                        const auto ij=i*16+j;
                        if(product==0) {
                            rhs[ij]=work[a.u+s.row(b,h,i)*s.v+v0+j]-dot;
                            work[a.u+s.row(b,h,i)*s.v+v0+j]=rhs[ij];
                        } else if(product==1) {
                            live[ij]=work[a.prefix+s.row(b,h,last)]*live[ij]+dot;
                            work[a.states+s.state(b+1,h,i,v0+j)]=live[ij];
                        } else if(product==2)rhs[ij]=work[a.decay+s.matrix(b,h,last,i)]*dot;
                        else if(product==3)rhs[ij]+=dot;
                        else if(product==4)live[ij]=work[a.prefix+s.row(b,h,last)]*live[ij]+dot;
                        else {
                            live[ij]-=dot;work[a.d_states+s.state(b,h,i,v0+j)]=live[ij];
                        }
                    }
                }
            };
            if constexpr(!Backward) {multiply(0);multiply(1);}
            else {
                multiply(2);multiply(3);
                for(std::size_t j=0;j<valid;++j)for(std::size_t stop=length;stop>0;--stop) {
                    const auto i=stop-1;float sums[32]{};
                    for(std::size_t lane=0;lane<32;++lane)for(std::size_t r=i+1+lane;r<length;r+=32)
                        sums[lane]+=work[a.lower+s.matrix(b,h,r,i)]*rhs[r*16+j];
                    for(unsigned delta=16;delta;delta/=2)for(unsigned lane=0;lane<32-delta;++lane)
                        sums[lane]+=sums[lane+delta];
                    rhs[i*16+j]-=sums[0];
                    work[a.r+s.row(b,h,i)*s.v+v0+j]=rhs[i*16+j];
                }
                multiply(4);multiply(5);
            }
        }
        if(final)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<valid;++j)
            final[s.state(0,h,k,v0+j)]=live[k*16+j];
    }
}

template<bool Backward> void boundary_reference(const gdn::wy::Shape& s,
    const gdn::wy::Inputs<float>& in,float* work,const float* dout,
    const float* initial,float* final,std::size_t batches,
    std::size_t work_stride,std::size_t state_stride) {
    const auto rows=s.n*s.h;
    for(std::size_t b=0;b<batches;++b) {
        const gdn::wy::Inputs<float> sample{in.q?in.q+b*rows*s.k:nullptr,
            in.k?in.k+b*rows*s.k:nullptr,in.v?in.v+b*rows*s.v:nullptr,
            in.alpha?in.alpha+b*rows:nullptr,in.beta?in.beta+b*rows:nullptr};
        quantized_boundary<Backward>(s,sample,work+b*work_stride,
            dout?dout+b*rows*s.v:nullptr,initial?initial+b*state_stride:nullptr,
            final?final+b*state_stride:nullptr);
    }
}
struct Data {
    gdn::wy::Shape s;std::size_t batches,state_stride;
    std::vector<float> q,k,v,alpha,beta,initial,dout,dfinal;
    Data(std::size_t n,std::size_t h,std::size_t key,std::size_t val,std::size_t chunk,std::size_t b,int mode)
        :s(n,h,key,val,chunk),batches(b),state_stride(h*key*val+7),q(b*n*h*key),k(q.size()),v(b*n*h*val),
         alpha(b*n*h),beta(alpha.size()),initial(b*state_stride),dout(v.size()),dfinal(initial.size()) {
        for(std::size_t i=0;i<q.size();++i){q[i]=float(.3*std::sin(i*.137+1)/std::sqrt(double(key)));k[i]=float(.7*std::sin(i*.179+2)/std::sqrt(double(key)));}
        for(std::size_t i=0;i<v.size();++i){v[i]=float(.3*std::cos(i*.193));dout[i]=float(.2*std::sin(i*.173+3));}
        for(std::size_t i=0;i<alpha.size();++i){alpha[i]=mode==1 && i%17==0?0:float(.94+.06*std::abs(std::sin(i*.231)));beta[i]=mode==2?.999999f:float(.3+.6*std::abs(std::cos(i*.19)));}
        for(std::size_t i=0;i<initial.size();++i){initial[i]=mode==4?1e-40f:(mode==3?1e-35f:float(.2*std::sin(i*.17)));dfinal[i]=float(.2*std::cos(i*.13));}
    }
    gdn::wy::Inputs<float> inputs(std::size_t b=0)const {
        const auto rows=s.n*s.h;return {q.data()+b*rows*s.k,k.data()+b*rows*s.k,v.data()+b*rows*s.v,alpha.data()+b*rows,beta.data()+b*rows};
    }
};
struct Result {std::vector<double> out,final,dq,dk,dv,da,db,di;};
template<class T,bool Direct=false> Result reference(const Data& d) {
    const auto s=d.s;const gdn::wy::Layout a(s,true);const auto rows=s.n*s.h,sn=d.state_stride;
    std::vector<T> q(d.q.begin(),d.q.end()),k(d.k.begin(),d.k.end()),v(d.v.begin(),d.v.end()),
        al(d.alpha.begin(),d.alpha.end()),be(d.beta.begin(),d.beta.end()),ini(d.initial.begin(),d.initial.end()),
        dout(d.dout.begin(),d.dout.end()),df(d.dfinal.begin(),d.dfinal.end()),w(a.total),
        out(d.v.size()),final(d.initial.size()),dq(d.q.size()),dk(d.k.size()),dv(d.v.size()),da(d.alpha.size()),db(da.size()),di(final.size());
    for(std::size_t b=0;b<d.batches;++b){
        const gdn::wy::Inputs<T> in{q.data()+b*rows*s.k,k.data()+b*rows*s.k,v.data()+b*rows*s.v,al.data()+b*rows,be.data()+b*rows};
        if constexpr(!Direct) {
            gdn::wy::forward(s,in,ini.data()+b*sn,w.data(),out.data()+b*rows*s.v,final.data()+b*sn,true);
            gdn::wy::backward(s,in,w.data(),dout.data()+b*rows*s.v,df.data()+b*sn,
                {dq.data()+b*rows*s.k,dk.data()+b*rows*s.k,dv.data()+b*rows*s.v,da.data()+b*rows,db.data()+b*rows},di.data()+b*sn);
        } else {
            static_assert(std::is_same<T,float>::value,"direct arithmetic reference uses FP32 state");
            for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::prepare_matrix_job(j,s,in,w.data(),true);
            for(std::size_t j=0;j<gdn::wy::solve_jobs(s);++j)gdn::wy::solve_feature_job(j,s,in,w.data(),true);
            quantized_boundary<false>(s,in,w.data(),nullptr,ini.data()+b*sn,final.data()+b*sn);
            for(std::size_t j=0;j<gdn::wy::output_jobs(s);++j)gdn::wy::output_job(j,s,in,w.data(),out.data()+b*rows*s.v,true);
            quantized_boundary<true>(s,in,w.data(),dout.data()+b*rows*s.v,df.data()+b*sn,di.data()+b*sn);
            const gdn::wy::Gradients<T> gr{dq.data()+b*rows*s.k,dk.data()+b*rows*s.k,dv.data()+b*rows*s.v,da.data()+b*rows,db.data()+b*rows};
            for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::pair_dot_job(j,s,in,w.data(),dout.data()+b*rows*s.v);
            for(std::size_t j=0;j<gdn::wy::state_product_jobs(s);++j)gdn::wy::state_product_job(j,s,in,w.data(),dout.data()+b*rows*s.v,gr);
            for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::decay_partial_job(j,s,in,w.data(),gr);
            for(std::size_t j=0;j<gdn::wy::local_gradient_jobs(s);++j)gdn::wy::local_gradient_job(j,s,in,w.data(),gr);
            for(std::size_t j=0;j<gdn::wy::product_vjp_jobs(s);++j)gdn::wy::product_vjp_job(j,s,in,w.data());
            for(std::size_t j=0;j<rows;++j)gdn::wy::alpha_reduce_job(j,s,in,w.data(),gr);
        }
    }
    return {{out.begin(),out.end()},{final.begin(),final.end()},{dq.begin(),dq.end()},{dk.begin(),dk.end()},
        {dv.begin(),dv.end()},{da.begin(),da.end()},{db.begin(),db.end()},{di.begin(),di.end()}};
}
void compare(const std::vector<float>& x,const std::vector<double>& ref,double& maximum,const char* msg){
    require(x.size()==ref.size(),"shape");for(std::size_t i=0;i<x.size();++i){
        const double e=std::abs(double(x[i])-ref[i]);maximum=std::max(maximum,e);
        if(!std::isfinite(x[i]) || e>2e-5+2e-4*std::abs(ref[i])){
            std::cerr<<msg<<" i="<<i<<" got="<<x[i]<<" ref="<<ref[i]<<" error="<<e<<'\n';require(false,msg);
        }++checks;
    }
}
template<bool Direct=false> void run(const Data& d){
    const auto s=d.s;const gdn::wy::Layout a(s,true);const auto rows=s.n*s.h,sn=d.state_stride;
    constexpr float guard=8765.25f;std::vector<float> allocation(d.batches*a.total+32,guard);
    float* work=allocation.data()+16;
    std::vector<float> out(d.v.size()),final(d.initial.size()),dq(d.q.size()),dk(d.k.size()),dv(d.v.size()),da(d.alpha.size()),db(da.size()),di(final.size());
    for(std::size_t b=0;b<d.batches;++b){const auto in=d.inputs(b);float* w=work+b*a.total;
        for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::prepare_matrix_job(j,s,in,w,true);
        for(std::size_t j=0;j<gdn::wy::solve_jobs(s);++j)gdn::wy::solve_feature_job(j,s,in,w,true);
    }
    boundary<false,Direct>(s,d.inputs(),work,nullptr,d.initial.data(),final.data(),d.batches,a.total,sn);
    for(std::size_t b=0;b<d.batches;++b){const auto in=d.inputs(b);float* w=work+b*a.total;
        for(std::size_t j=0;j<gdn::wy::output_jobs(s);++j)gdn::wy::output_job(j,s,in,w,out.data()+b*rows*s.v,true);
    }
    boundary<true,Direct>(s,d.inputs(),work,d.dout.data(),d.dfinal.data(),di.data(),d.batches,a.total,sn);
    for(std::size_t b=0;b<d.batches;++b){const auto in=d.inputs(b);float* w=work+b*a.total;
        const gdn::wy::Gradients<float> gr{dq.data()+b*rows*s.k,dk.data()+b*rows*s.k,dv.data()+b*rows*s.v,da.data()+b*rows,db.data()+b*rows};
        for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::pair_dot_job(j,s,in,w,d.dout.data()+b*rows*s.v);
        for(std::size_t j=0;j<gdn::wy::state_product_jobs(s);++j)gdn::wy::state_product_job(j,s,in,w,d.dout.data()+b*rows*s.v,gr);
        for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)gdn::wy::decay_partial_job(j,s,in,w,gr);
        for(std::size_t j=0;j<gdn::wy::local_gradient_jobs(s);++j)gdn::wy::local_gradient_job(j,s,in,w,gr);
        for(std::size_t j=0;j<gdn::wy::product_vjp_jobs(s);++j)gdn::wy::product_vjp_job(j,s,in,w);
        for(std::size_t j=0;j<rows;++j)gdn::wy::alpha_reduce_job(j,s,in,w,gr);
    }
    const auto fp64=reference<double>(d);
    if constexpr(Direct) {
        const auto rounded=reference<float,true>(d);
        // Same tight check as the compensated mode, against the deliberately
        // rounded arithmetic contract. FP64 errors below are diagnostic only.
        compare(out,rounded.out,max_direct_contract,"direct output contract");compare(final,rounded.final,max_direct_contract,"direct state contract");
        compare(dq,rounded.dq,max_direct_contract,"direct dq contract");compare(dk,rounded.dk,max_direct_contract,"direct dk contract");
        compare(dv,rounded.dv,max_direct_contract,"direct dv contract");compare(da,rounded.da,max_direct_contract,"direct da contract");
        compare(db,rounded.db,max_direct_contract,"direct db contract");compare(di,rounded.di,max_direct_contract,"direct di contract");
        const auto diagnostic=[](const auto& x,const auto& ref,double& maximum) {
            for(std::size_t i=0;i<x.size();++i)maximum=std::max(maximum,std::abs(double(x[i])-ref[i]));
        };
        diagnostic(out,fp64.out,max_direct_output);diagnostic(final,fp64.final,max_direct_state);
        diagnostic(dq,fp64.dq,max_direct_gradient);diagnostic(dk,fp64.dk,max_direct_gradient);diagnostic(dv,fp64.dv,max_direct_gradient);
        diagnostic(da,fp64.da,max_direct_gradient);diagnostic(db,fp64.db,max_direct_gradient);diagnostic(di,fp64.di,max_direct_gradient);
        ++direct_cases;
    } else {
        const auto strict=reference<float>(d);
    compare(out,fp64.out,max_output,"output FP64");compare(final,fp64.final,max_state,"state FP64");
    compare(dq,fp64.dq,max_gradient,"dq FP64");compare(dk,fp64.dk,max_gradient,"dk FP64");compare(dv,fp64.dv,max_gradient,"dv FP64");
    compare(da,fp64.da,max_gradient,"da FP64");compare(db,fp64.db,max_gradient,"db FP64");compare(di,fp64.di,max_gradient,"di FP64");
    compare(out,strict.out,max_strict,"output strict");compare(final,strict.final,max_strict,"state strict");
    compare(dq,strict.dq,max_strict,"dq strict");compare(dk,strict.dk,max_strict,"dk strict");compare(dv,strict.dv,max_strict,"dv strict");
    compare(da,strict.da,max_strict,"da strict");compare(db,strict.db,max_strict,"db strict");compare(di,strict.di,max_strict,"di strict");
    }
    for(unsigned i=0;i<16;++i)require(allocation[i]==guard && allocation[allocation.size()-1-i]==guard,"guard");++cases;
}
int main(){
    static_assert(sizeof(gdn::wy_boundary_tensor::Packed<1,true>)<sizeof(gdn::wy_boundary_tensor::Packed<1>),"one-component pack");
    static_assert(sizeof(gdn::wy_boundary_tensor::Packed<4,true>)<sizeof(gdn::wy_boundary_tensor::Packed<4>),"one-component four-warp pack");
    const gdn::wy::Shape resource_shape(17,2,33,21,32);
    for(int warps:{1,2,4}) {
        const auto direct_bytes=gdn::wy_boundary_tensor::shared_bytes(resource_shape,warps,true);
        const auto default_bytes=gdn::wy_boundary_tensor::shared_bytes(resource_shape,warps);
        require(direct_bytes<default_bytes,"direct shared-memory footprint");
        const auto packed=warps==1?sizeof(gdn::wy_boundary_tensor::Packed<1,true>):
            (warps==2?sizeof(gdn::wy_boundary_tensor::Packed<2,true>):sizeof(gdn::wy_boundary_tensor::Packed<4,true>));
        require(direct_bytes==packed+(resource_shape.k+resource_shape.c)*16*sizeof(float),"FP32 live state and RHS storage");
    }
    require(!gdn::wy_boundary_tensor::direct_safe(1e-40f),"BF16 subnormal fallback");
    require(!gdn::wy_boundary_tensor::direct_safe(0x1p+47f),"BF16 product overflow fallback");
    require(!gdn::wy_boundary_tensor::direct_safe(std::numeric_limits<float>::infinity()),"infinite operand fallback");
    require(!gdn::wy_boundary_tensor::direct_safe(std::numeric_limits<float>::quiet_NaN()),"NaN operand fallback");
    for(active_warps=1;active_warps<=4;active_warps*=2){
        run(Data(0,1,7,3,16,2,0));run(Data(1,1,7,3,16,2,0));run(Data(17,2,19,21,16,3,0));
        run(Data(65,2,33,17,32,2,1));run(Data(129,1,31,33,64,2,2));run(Data(67,2,17,19,32,1,3));
        run(Data(2049,1,17,17,64,1,2));
        run<true>(Data(0,1,7,3,16,2,0));run<true>(Data(1,1,7,3,16,2,0));run<true>(Data(17,2,19,21,16,3,0));
        run<true>(Data(65,2,33,17,32,2,1));run<true>(Data(129,1,31,33,64,2,2));run<true>(Data(67,2,17,19,32,1,3));
        run<true>(Data(67,2,17,19,32,1,4));run<true>(Data(2049,1,17,17,64,1,2));
        const Data count_input(17,1,19,21,16,2,0);
        const auto before=mma_calls.load();run(count_input);const auto compensated=mma_calls.load()-before;
        const auto direct_start=mma_calls.load();run<true>(count_input);const auto direct=mma_calls.load()-direct_start;
        require(direct>0 && compensated==6*direct,"direct performs one MMA per six compensated MMAs");
    }
    std::cout<<std::setprecision(12)<<"boundary WMMA host adapter cases="<<cases<<" checks="<<checks
        <<" max_output_vs_fp64="<<max_output<<" max_state_vs_fp64="<<max_state<<" max_gradient_vs_fp64="<<max_gradient
        <<" max_vs_strict="<<max_strict<<" GPU execution unverified\n";
    std::cout<<"direct BF16 boundary cases="<<direct_cases<<" max_vs_quantized_contract="<<max_direct_contract
        <<" diagnostic_max_output_vs_fp64="<<max_direct_output<<" diagnostic_max_state_vs_fp64="<<max_direct_state
        <<" diagnostic_max_gradient_vs_fp64="<<max_direct_gradient
        <<" FLA-equivalent accuracy and GPU performance unverified\n";
}
