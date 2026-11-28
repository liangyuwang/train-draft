#include "gdn_wy_tensor_math.hpp"
#include <algorithm>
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
inline bool __any_sync(unsigned,bool x) { return x; }
#define __CUDA_ARCH__ 800
#define __global__
#define __shared__
#define __align__(n) alignas(n)
struct Index { std::size_t x; };
static Index threadIdx{0},blockIdx{0},gridDim{1};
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

template<int Stage,int Product> void product(const gdn::wy::Shape& s,
    const gdn::wy::Inputs<float>& in,float* work,float* output,const float* dout,
    std::size_t batches,std::size_t stride) {
    // Exercise nontrivial grid-stride iteration as well as multiple CTA ids.
    gridDim.x=3;
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x)
        gdn::wy_tensor::product_kernel<Stage,Product>(s,in,work,output,dout,batches,stride);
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
    for(float scale:{0x1p-110f,0x1p+124f}) {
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
    guard_checks();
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
    std::cout<<std::setprecision(12)<<"HOST ONLY WY WMMA body/index/arithmetic checks: "<<cases<<" cases, "<<checks
        <<" checks; max output="<<max_output<<", state="<<max_state<<", gradient="<<max_gradient
        <<", output vs strict="<<max_vs_strict<<"\nNo CUDA compilation, hardware WMMA or speed validation.\n";
}
