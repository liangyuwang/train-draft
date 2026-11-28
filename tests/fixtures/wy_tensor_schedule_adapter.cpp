#include "gdn_wy_tensor_math.hpp"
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

// Compile-time footprint check: the direct specialization owns no residual
// components/accumulators, even before any CUDA register-allocation decisions.
static_assert(sizeof(gdn::wy_tensor::ProductAccumulator<true,float>)==sizeof(float));
static_assert(sizeof(gdn::wy_tensor::ProductAccumulator<false,float>)==3*sizeof(float));
static_assert(sizeof(gdn::wy_tensor::OperandParts<true>)<sizeof(gdn::wy_tensor::OperandParts<false>));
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
static std::atomic<std::size_t> a_loads{0},b_loads{0};
inline void host_count_a() { ++a_loads; }
inline void host_count_b() { ++b_loads; }
static int active_warps=1;
static bool host_direct=false,host_reference=false,host_expect_dense_mma=false;
static std::atomic<std::size_t> mma_calls{0};
// Independent round-to-nearest-even BF16 oracle; no production pack/split code.
inline float host_bf16(float value) {
    std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    bits=(bits+0x7fffU+((bits>>16)&1U))&0xffff0000U;
    float result;std::memcpy(&result,&bits,sizeof(result));return result;
}
inline bool __any_sync(unsigned,bool x) { return x; }
#define __CUDA_ARCH__ 800
#define __global__
#define __shared__
#define __align__(n) alignas(n)
struct Index { std::size_t x; };
static thread_local Index threadIdx{0};
static Index blockIdx{0},gridDim{1};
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
namespace gdn { namespace wy_tensor {
// @WY_TENSOR_KERNEL@
} }

std::size_t checks=0,cases=0;
double max_output=0,max_state=0,max_gradient=0,max_vs_strict=0;
void require(bool test,const char* message) { ++checks; if(!test) throw std::runtime_error(message); }

template<int Stage,int Product,bool Direct=false> void product_impl(const gdn::wy::Shape& s,
    const gdn::wy::Inputs<float>& in,float* work,float* output,const float* dout,
    std::size_t batches,std::size_t stride) {
    // Exercise nontrivial grid-stride iteration as well as multiple CTA ids.
    const auto before_a=a_loads.load(),before_b=b_loads.load(),before_mma=mma_calls.load();
    gridDim.x=3;
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) {
        if (active_warps==1) {
            gdn::wy_tensor::product_kernel<Stage,Product,Direct>(s,in,work,output,dout,batches,stride);
        } else {
            CtaBarrier barrier(active_warps); current_barrier=&barrier;
            std::vector<std::thread> warps;
            for(int warp=0;warp<active_warps;++warp) warps.emplace_back([&,warp]{
                threadIdx.x=unsigned(warp)*32;
                if (active_warps==2)
                    gdn::wy_tensor::multi_product_kernel<Stage,Product,2,Direct>(s,in,work,output,dout,batches,stride);
                else gdn::wy_tensor::multi_product_kernel<Stage,Product,4,Direct>(s,in,work,output,dout,batches,stride);
            });
            for(auto& warp:warps) warp.join();
            current_barrier=nullptr;
        }
    }
    const auto tiles=batches*s.blocks()*s.h*((s.c+15)/16)*
        ((gdn::wy_tensor::columns<Stage>(s)+16*active_warps-1)/(16*active_warps));
    const auto reduction_tiles=(gdn::wy_tensor::reduction<Stage>(s)+15)/16;
    require(a_loads.load()-before_a==tiles*reduction_tiles*256,
            "A decomposition must occur once per CTA tile, not once per warp");
    require(b_loads.load()-before_b==tiles*reduction_tiles*256*active_warps,
            "B decomposition must cover each independent column warp");
    if(host_expect_dense_mma)require(mma_calls.load()-before_mma==tiles*reduction_tiles*active_warps*(Direct?1:6),
        "direct products must issue one MMA, compensated products six, per tile");
}
template<int Stage,int Product> void product(const gdn::wy::Shape& s,
    const gdn::wy::Inputs<float>& all,float* work,float* output,const float* dout,
    std::size_t batches,std::size_t stride) {
    if(host_reference) {
        const auto rows=s.n*s.h;
        for(std::size_t sample=0;sample<batches;++sample) {
            const gdn::wy::Inputs<float> in{all.q+sample*rows*s.k,all.k+sample*rows*s.k,
                all.v+sample*rows*s.v,all.alpha+sample*rows,all.beta+sample*rows};
            float* w=work+sample*stride;
            const float* dy=dout?dout+sample*rows*s.v:nullptr;
            float* y=output?output+sample*rows*s.v:nullptr;
            for(std::size_t b=0;b<s.blocks();++b)for(std::size_t h=0;h<s.h;++h)
                for(std::size_t i=0;i<s.length(b);++i)for(std::size_t j=0;j<gdn::wy_tensor::columns<Stage>(s);++j) {
                    float sum=0;
                    for(std::size_t p=0;p<gdn::wy_tensor::reduction<Stage>(s);++p)
                        sum=std::fma(host_bf16(gdn::wy_tensor::left<Stage,Product>(s,in,w,dy,b,h,i,p)),
                            host_bf16(gdn::wy_tensor::right<Stage>(s,in,w,b,h,p,j)),sum);
                    gdn::wy_tensor::store<Stage,Product>(sum,s,in,w,y,b,h,i,j);
                }
        }
    } else if(host_direct)product_impl<Stage,Product,true>(s,all,work,output,dout,batches,stride);
    else product_impl<Stage,Product>(s,all,work,output,dout,batches,stride);
}

struct Data {
    gdn::wy::Shape s;
    std::size_t batches;
    std::vector<float> q,k,v,alpha,beta,initial,dout,dfinal;
    Data(std::size_t n,std::size_t h,std::size_t kd,std::size_t vd,std::size_t c,std::size_t b,bool weak)
        :s(n,h,kd,vd,c),batches(b),q(b*n*h*kd),k(q.size()),v(b*n*h*vd),alpha(b*n*h),beta(alpha.size()),
        initial(b*h*kd*vd),dout(v.size()),dfinal(initial.size()) {
        auto fill=[](auto& a,double scale,double phase) {
            for(std::size_t i=0;i<a.size();++i) a[i]=float(scale*std::sin(double(i)*1.173+phase));
        };
        fill(q,.7/std::sqrt(double(kd)),.19);fill(k,1.,1.27); fill(v,.6,2.1);
        fill(initial,.1,1.3);fill(dout,.4,.7);fill(dfinal,.05,1.2);
        for(std::size_t row=0;row<b*n*h;++row) {
            double norm=0;
            for(std::size_t p=0;p<kd;++p) norm+=double(k[row*kd+p])*k[row*kd+p];
            norm=std::sqrt(norm+1e-8);
            for(std::size_t p=0;p<kd;++p) k[row*kd+p]/=float(norm);
            alpha[row]=weak?.9999f:float(.8+.19*double(row%17)/16);
            beta[row]=float(.1+.7*double(row%13)/12);
        }
    }
};
template<class T> std::vector<T> convert(const std::vector<float>& x) { return std::vector<T>(x.begin(),x.end()); }
template<class T> struct Result { std::vector<T> output,state,dq,dk,dv,da,db,ds; };

template<class T> Result<T> run(const Data& d,bool tensor) {
    using namespace gdn;
    const auto s=d.s; const wy::Layout a(s,true);
    auto q=convert<T>(d.q),k=convert<T>(d.k),v=convert<T>(d.v),alpha=convert<T>(d.alpha),beta=convert<T>(d.beta);
    auto initial=convert<T>(d.initial),dout=convert<T>(d.dout),dfinal=convert<T>(d.dfinal);
    std::vector<T> work(d.batches*a.total,T(0));
    Result<T> r{std::vector<T>(v.size()),std::vector<T>(initial.size()),std::vector<T>(q.size()),
        std::vector<T>(k.size()),std::vector<T>(v.size()),std::vector<T>(alpha.size()),std::vector<T>(beta.size()),
        std::vector<T>(initial.size())};
    const wy::Inputs<T> all{q.data(),k.data(),v.data(),alpha.data(),beta.data()};
    if constexpr (std::is_same<T,float>::value) if(tensor) {
        product<0,0>(s,all,work.data(),nullptr,nullptr,d.batches,a.total);
        product<0,1>(s,all,work.data(),nullptr,nullptr,d.batches,a.total);
    }
    const auto rows=s.n*s.h,state=s.h*s.k*s.v;
    for(std::size_t b=0;b<d.batches;++b) {
        const wy::Inputs<T> in{q.data()+b*rows*s.k,k.data()+b*rows*s.k,v.data()+b*rows*s.v,
            alpha.data()+b*rows,beta.data()+b*rows};
        T* w=work.data()+b*a.total;
        if(!tensor) for(std::size_t j=0;j<wy::matrix_jobs(s);++j) wy::prepare_matrix_job(j,s,in,w,true);
        for(std::size_t j=0;j<wy::solve_jobs(s);++j) wy::solve_feature_job(j,s,in,w,true);
        for(std::size_t j=0;j<wy::boundary_jobs(s);++j)
            wy::forward_boundary_column(j,s,in,w,initial.data()+b*state,r.state.data()+b*state,true);
        if(!tensor) for(std::size_t j=0;j<wy::output_jobs(s);++j)
            wy::output_job(j,s,in,w,r.output.data()+b*rows*s.v,true);
    }
    if constexpr (std::is_same<T,float>::value) if(tensor)
        product<2,0>(s,all,work.data(),r.output.data(),nullptr,d.batches,a.total);
    for(std::size_t b=0;b<d.batches;++b) {
        const wy::Inputs<T> in{q.data()+b*rows*s.k,k.data()+b*rows*s.k,v.data()+b*rows*s.v,
            alpha.data()+b*rows,beta.data()+b*rows};
        T* w=work.data()+b*a.total;
        for(std::size_t j=0;j<wy::boundary_jobs(s);++j)
            wy::backward_boundary_column(j,s,in,w,dout.data()+b*rows*s.v,dfinal.data()+b*state,r.ds.data()+b*state);
        if(!tensor) for(std::size_t j=0;j<wy::matrix_jobs(s);++j)
            wy::pair_dot_job(j,s,in,w,dout.data()+b*rows*s.v);
    }
    if constexpr (std::is_same<T,float>::value) if(tensor) {
        product<3,0>(s,all,work.data(),nullptr,dout.data(),d.batches,a.total);
        product<3,1>(s,all,work.data(),nullptr,dout.data(),d.batches,a.total);
    }
    for(std::size_t b=0;b<d.batches;++b) {
        const wy::Inputs<T> in{q.data()+b*rows*s.k,k.data()+b*rows*s.k,v.data()+b*rows*s.v,
            alpha.data()+b*rows,beta.data()+b*rows};
        const wy::Gradients<T> grad{r.dq.data()+b*rows*s.k,r.dk.data()+b*rows*s.k,r.dv.data()+b*rows*s.v,
            r.da.data()+b*rows,r.db.data()+b*rows};
        T* w=work.data()+b*a.total;
        for(std::size_t j=0;j<wy::state_product_jobs(s);++j) wy::state_product_job(j,s,in,w,dout.data()+b*rows*s.v,grad);
        for(std::size_t j=0;j<wy::matrix_jobs(s);++j) wy::decay_partial_job(j,s,in,w,grad);
        for(std::size_t j=0;j<wy::local_gradient_jobs(s);++j) wy::local_gradient_job(j,s,in,w,grad);
        for(std::size_t j=0;j<wy::product_vjp_jobs(s);++j) wy::product_vjp_job(j,s,in,w);
        for(std::size_t j=0;j<rows;++j) wy::alpha_reduce_job(j,s,in,w,grad);
    }
    return r;
}
void compare(const std::vector<float>& actual,const std::vector<double>& expected,double& peak,bool grad) {
    require(actual.size()==expected.size(),"shape mismatch");
    for(std::size_t i=0;i<actual.size();++i) {
        const double error=std::abs(double(actual[i])-expected[i]);
        peak=std::max(peak,error);
        // Unchanged project FP32-vs-FP64 budgets, not adapted to observed errors.
        require(std::isfinite(actual[i]) && error <= (grad?.002:.0005)+(grad?.005:.003)*std::abs(expected[i]),
                "BF16x6 host arithmetic exceeded existing FP32 oracle budget");
    }
}
void check(const Data& d) {
    const auto reference=run<double>(d,false);
    const auto strict=run<float>(d,false), tensor=run<float>(d,true);
    compare(tensor.output,reference.output,max_output,false);
    compare(tensor.state,reference.state,max_state,false);
    compare(tensor.dq,reference.dq,max_gradient,true);compare(tensor.dk,reference.dk,max_gradient,true);
    compare(tensor.dv,reference.dv,max_gradient,true);compare(tensor.da,reference.da,max_gradient,true);
    compare(tensor.db,reference.db,max_gradient,true);compare(tensor.ds,reference.ds,max_gradient,true);
    for(std::size_t i=0;i<tensor.output.size();++i) max_vs_strict=std::max(max_vs_strict,double(std::abs(tensor.output[i]-strict.output[i])));
    ++cases;
}
void check_direct(const Data& d) {
    host_direct=true;host_reference=true;
    const auto expected=run<float>(d,true);
    host_reference=false;host_expect_dense_mma=true;
    const auto actual=run<float>(d,true);
    host_expect_dense_mma=false;
    const std::vector<float>* av[]={&actual.output,&actual.state,&actual.dq,&actual.dk,&actual.dv,&actual.da,&actual.db,&actual.ds};
    const std::vector<float>* ev[]={&expected.output,&expected.state,&expected.dq,&expected.dk,&expected.dv,&expected.da,&expected.db,&expected.ds};
    for(int k=0;k<8;++k)for(std::size_t i=0;i<av[k]->size();++i)
        require(std::isfinite((*av[k])[i])&&(*av[k])[i]==(*ev[k])[i],"direct actual-body path disagrees with independently rounded dot oracle");
    host_direct=false;++cases;
}
void cancellation_check() {
    using namespace gdn;
    Data d(17,1,65,5,16,2,false);
    for(std::size_t row=0;row<d.batches*d.s.n;++row) {
        for(std::size_t p=0;p<64;++p) {
            d.q[row*65+p]=1.f+float(p/2+1)*0x1p-15f+(p%2?0x1p-20f:0.f);
            d.k[row*65+p]=p%2?-1.f:1.f;
        }
        d.q[row*65+64]=d.k[row*65+64]=0;
    }
    const wy::Layout a(d.s,true);
    std::vector<float> work(d.batches*a.total,0);
    const wy::Inputs<float> in{d.q.data(),d.k.data(),d.v.data(),d.alpha.data(),d.beta.data()};
    product<0,1>(d.s,in,work.data(),nullptr,nullptr,d.batches,a.total);
    double expected=0; float single_bf16=0;
    for(std::size_t p=0;p<65;++p) {
        expected+=double(d.q[p])*d.k[p];
        single_bf16+=float(BFloat16(d.q[p]))*float(BFloat16(d.k[p]));
    }
    const float actual=work[a.qk+d.s.matrix(0,0,0,0)];
    require(std::abs(expected)>0,"cancellation witness must retain a small nonzero result");
    require(std::abs(double(actual)-expected)<=0x1p-24,"six-product cancellation residual was lost");
    require(std::abs(double(single_bf16)-expected)>0x1p-16,"single BF16 comparison should lose the residual");
    for(unsigned i=0;i<500;++i) {
        union { std::uint32_t u; float f; } bits;
        bits.u=((123+i%9)<<23)|((i*1664525U+1013904223U)&0x7fffffU)|((i%2)<<31);
        const auto e=wy_tensor::split(bits.f);
        require(e.safe && (double(e.hi)+double(e.mid)+double(e.lo))==double(bits.f),
                "normal FP32 operand was not represented by three BF16 components");
    }
}

void warp_guard_isolation() {
    using namespace gdn;
    // Only the second column warp sees an unsafe B value, and only after the
    // first K tile has accumulated. It must recompute its entire tile while
    // neighboring warps keep their independent six-product result.
    Data d(33,1,17,19,64,2,false);
    for(std::size_t sample=0;sample<d.batches;++sample)
        d.k[(sample*d.s.n+20)*d.s.k+16]=0x1p+48f;
    const wy::Layout a(d.s,true);
    std::vector<float> single(d.batches*a.total,0),multi(single.size(),0);
    const wy::Inputs<float> in{d.q.data(),d.k.data(),d.v.data(),d.alpha.data(),d.beta.data()};
    const int selected=active_warps;
    active_warps=1;
    product<0,1>(d.s,in,single.data(),nullptr,nullptr,d.batches,a.total);
    active_warps=selected;
    product<0,1>(d.s,in,multi.data(),nullptr,nullptr,d.batches,a.total);
    for(std::size_t sample=0;sample<d.batches;++sample)
        for(std::size_t i=0;i<wy::matrix_jobs(d.s);++i)
            require(single[sample*a.total+a.qk+i]==multi[sample*a.total+a.qk+i],
                    "per-warp B guard changed neighboring warp or missed earlier partial sums");
}

void guard_checks() {
    using namespace gdn;
    for(float x:{0.f,1.f,-1.f,0x1p-100f,0x1p+46f}) require(wy_tensor::split(x).safe,"normal decomposition rejected");
    for(float x:{0x1p-101f,0x1p+47f,std::numeric_limits<float>::max(),std::numeric_limits<float>::min(),
                 std::numeric_limits<float>::denorm_min(),std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::quiet_NaN()}) require(!wy_tensor::split(x).safe,"exceptional decomposition not guarded");
    // Rounding both operands to BF16 can overflow the leading product even
    // though the original FP32 product is finite. The guard must prevent this.
    {
        Data d(1,1,3,5,16,1,false);
        std::fill(d.q.begin(),d.q.end(),0.f); std::fill(d.k.begin(),d.k.end(),0.f);
        d.q[0]=d.k[0]=std::nextafter(0x1p+64f,0.f);
        const float expected=d.q[0]*d.k[0];
        require(std::isfinite(expected),"near-overflow fixture must be finite in FP32");
        require(!std::isfinite(float(BFloat16(d.q[0]))*float(BFloat16(d.k[0]))),
                "near-overflow fixture must overflow its BF16 leading product");
        const wy::Layout a(d.s,true);
        std::vector<float> work(a.total,0);
        const wy::Inputs<float> in{d.q.data(),d.k.data(),d.v.data(),d.alpha.data(),d.beta.data()};
        product<0,1>(d.s,in,work.data(),nullptr,nullptr,1,a.total);
        require(work[a.qk]==expected,"BF16 leading overflow did not use strict FP32 fallback");
    }
    // Force actual extracted-kernel tile fallback while all reference products
    // remain finite. A tiny operand must not silently disappear in BF16 packing.
    for(float scale:{host_direct?0x1p-130f:0x1p-110f,0x1p+124f}) {
        Data d(17,1,3,5,16,2,false);
        for(auto& x:d.q) x*=scale;
        const wy::Layout a(d.s,true);
        std::vector<float> work(d.batches*a.total,0);
        wy::Inputs<float> in{d.q.data(),d.k.data(),d.v.data(),d.alpha.data(),d.beta.data()};
        product<0,1>(d.s,in,work.data(),nullptr,nullptr,d.batches,a.total);
        for(std::size_t sample=0;sample<d.batches;++sample) {
            const auto rows=d.s.n*d.s.h;
            wy::Inputs<float> one{d.q.data()+sample*rows*d.s.k,d.k.data()+sample*rows*d.s.k,
                d.v.data()+sample*rows*d.s.v,d.alpha.data()+sample*rows,d.beta.data()+sample*rows};
            for(std::size_t b=0;b<d.s.blocks();++b) for(std::size_t i=0;i<d.s.length(b);++i) for(std::size_t j=0;j<=i;++j) {
                const float expected=wy_tensor::strict_dot<0,1>(d.s,one,work.data()+sample*a.total,nullptr,b,0,i,j);
                const float actual=work[sample*a.total+a.qk+d.s.matrix(b,0,i,j)];
                require(actual==expected,"exceptional tensor tile did not use strict FP32 fallback");
            }
        }
    }
}
int main() {
  for (int warps:{1,2,4}) {
    active_warps=warps;
    for(auto n:{1U,17U,65U})for(auto c:{16U,32U,64U})check_direct(Data(n,2,17,19,c,2,false));
    check_direct(Data(257,1,33,35,32,8,false));
    check_direct(Data(2049,1,5,7,64,1,true));
    host_direct=true;guard_checks();warp_guard_isolation();host_direct=false;
    guard_checks();
    warp_guard_isolation();
    cancellation_check();
    for(auto n:{1U,15U,16U,17U,33U,65U}) for(auto c:{16U,32U,64U})
        check(Data(n,2,17,19,c,3,false));
    Data strong(257,2,17,19,32,2,false);
    std::fill(strong.alpha.begin(),strong.alpha.end(),1.f);
    std::fill(strong.beta.begin(),strong.beta.end(),.9999f);
    check(strong);
    for(std::size_t row=0;row<strong.alpha.size();++row) {
        strong.alpha[row]=row%7?1.f:0.f;
        strong.beta[row]=row%5?.9999f:0.f;
    }
    check(strong);
    check(Data(257,1,64,96,32,1,false));
    check(Data(2049,1,5,7,16,2,true));
    check(Data(8193,1,3,5,32,1,true));
  }
    std::cout<<std::setprecision(12)<<"HOST ONLY WY WMMA body/index/arithmetic checks: "<<cases<<" cases, "<<checks
        <<" checks; compensated max output="<<max_output<<", state="<<max_state<<", gradient="<<max_gradient
        <<", output vs strict="<<max_vs_strict<<"\nDirect BF16 independently rounded-dot equality + one-MMA count checked; compensated gates unchanged. Logical-warp threads and CTA barriers exercised for 1/2/4 warps. No CUDA compilation, hardware WMMA or speed validation.\n";
}
