// Host-only checks of mixed BF16 storage / FP32 state arithmetic. No packages.
// Quantizers are discontinuous: this suite does NOT finite-difference BF16
// inputs/weights. It checks their storage/rounding contract, independent sample
// execution, exact cache continuity, shared FP32 accumulation and the analytic
// derivative of the unquantized recurrent state transition.
#include "gdn_backend.hpp"
#include "gdn_bfloat16.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using BF=gdn::BFloat16;
template<class T> using Vec=std::vector<T>;
struct Statistics {
    std::size_t cases=0,codec=0,exact=0,close=0,copies=0,state_vjp=0;
    double max_dp=0,max_wy=0,max_state_vjp=0;
    bool state_precision=false,gradient_precision=false;
} stats;
void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
std::uint16_t bits(BF value) { std::uint16_t result;std::memcpy(&result,&value,2);return result; }
BF from_bits(std::uint16_t value) { BF result;std::memcpy(&result,&value,2);return result; }
float float_bits(std::uint32_t value) { float result;std::memcpy(&result,&value,4);return result; }
float value(BF v) { return float(v); }
void exact(float a,float b,const char* message) {
    require(std::isfinite(a)&&a==b,message);++stats.exact;
}
void exact(BF a,BF b,const char* message) {
    require(std::isfinite(value(a))&&bits(a)==bits(b),message);++stats.exact;
}
double close(float a,float b,double atol,double rtol,const char* message) {
    const double error=std::abs(double(a)-b);
    if(!std::isfinite(a)||!std::isfinite(b)||error>atol+rtol*std::abs(double(b)))
        throw std::runtime_error(std::string(message)+" abs="+std::to_string(error)+" actual="+std::to_string(a)+" expected="+std::to_string(b));
    ++stats.close;return error;
}
Vec<float> floats(std::size_t n,double scale,double shift) {
    Vec<float> out(n);for(std::size_t i=0;i<n;++i)out[i]=float(scale*std::sin(i*.71+shift));return out;
}
Vec<BF> bfloat(std::size_t n,double scale,double shift) {
    Vec<BF> out(n);for(std::size_t i=0;i<n;++i)out[i]=BF(float(scale*std::sin(i*.71+shift)));return out;
}
void codec() {
    static_assert(sizeof(BF)==2,"BF16 storage must occupy two bytes");
    static_assert(std::is_trivially_copyable<BF>::value,"BF16 must be a copyable storage format");
    for(unsigned u=0;u<65536;++u) {
        const auto b=std::uint16_t(u);const float f=value(from_bits(b));
        const bool nan=(b&0x7f80)==0x7f80 && (b&0x007f);
        if(nan)require(std::isnan(f)&&std::isnan(value(BF(f))),"BF16 NaN codec");
        else require(bits(BF(f))==b,"BF16 full-domain exact roundtrip");
        ++stats.codec;
    }
    // Halfway values round to the even BF16 significand, independent of sign.
    for(unsigned sign:{0u,0x80000000u})for(unsigned top=0x3e00;top<0x4200;++top) {
        const std::uint32_t word=sign|(top<<16)|0x8000u;
        const std::uint16_t expected=std::uint16_t((sign>>16)+top+(top&1u));
        require(bits(BF(float_bits(word)))==expected,"BF16 ties-to-even");++stats.codec;
        require(bits(BF(float_bits(word-1)))==std::uint16_t((sign>>16)+top),"BF16 just below halfway");++stats.codec;
        require(bits(BF(float_bits(word+1)))==std::uint16_t((sign>>16)+top+1),"BF16 just above halfway");++stats.codec;
    }
    for(auto word:{0x00000001u,0x00008000u,0x00008001u,0x7f800001u,0xff800001u}) {
        float f=float_bits(word);float q=value(BF(f));
        if(std::isnan(f))require(std::isnan(q),"small payload NaN must not become infinity");
        else if(word==1u||word==0x8000u)require(q==0,"BF16 subnormal ties round to zero");
        else require(bits(BF(f))==1,"BF16 smallest subnormal rounds up");
        ++stats.codec;
    }
}
struct Result { Vec<BF> y,dx;Vec<float> s,ds,dp,work; };
Result run(gdn::Backend<float,BF>& backend,const gdn::Config& c,std::size_t n,std::size_t B,
           const Vec<BF>& p,const Vec<BF>& x,const Vec<float>& si,const Vec<BF>& dy,const Vec<float>& ds,bool train=true) {
    const float poison=std::numeric_limits<float>::quiet_NaN();
    Result r{Vec<BF>(x.size(),BF(poison)),Vec<BF>(x.size(),BF(poison)),
             Vec<float>(si.size(),poison),Vec<float>(si.size(),poison),Vec<float>(p.size(),0),
             Vec<float>(backend.workspace_size(c,n,train,B)+2,poison)};
    r.work.front()=123.25f;r.work.back()=-456.5f;
    backend.forward(c,int(n),p.data(),x.data(),si.data(),r.work.data()+1,r.y.data(),r.s.data(),train,B);
    if(train)backend.backward(c,int(n),p.data(),x.data(),si.data(),r.work.data()+1,
                             dy.data(),ds.data(),r.dx.data(),r.ds.data(),r.dp.data(),B);
    exact(r.work.front(),123.25f,"workspace prefix guard");exact(r.work.back(),-456.5f,"workspace suffix guard");return r;
}
void batch_case(std::size_t B,std::size_t n,int conv,gdn::RecurrenceMode mode,int micro=32) {
    const gdn::Config c{7,2,3,5,2,conv,1e-5};const auto S=gdn::StateLayout(c).total,ND=n*c.dim;
    gdn::BackendOptions opts;opts.recurrence=mode;opts.wy_chunk_size=micro;opts.wy_min_tokens=8;
    auto backend=gdn::make_cpu_backend<float,BF>(opts);
    const auto p=bfloat(gdn::ParamLayout(c).total,.2,.3),x=bfloat(B*ND,.6,.7),dy=bfloat(B*ND,.2,1.1);
    const auto si=floats(B*S,.13,.5),ds=floats(B*S,.1,1.3);
    auto actual=run(*backend,c,n,B,p,x,si,dy,ds),inference=run(*backend,c,n,B,p,x,si,dy,ds,false);
    for(std::size_t i=0;i<x.size();++i)exact(actual.y[i],inference.y[i],"training/inference BF16 output");
    for(std::size_t i=0;i<si.size();++i)exact(actual.s[i],inference.s[i],"training/inference FP32 cache");
    Vec<float> sum_dp(p.size(),0);
    for(std::size_t b=0;b<B;++b) {
        Vec<BF> bx(x.begin()+b*ND,x.begin()+(b+1)*ND),by(dy.begin()+b*ND,dy.begin()+(b+1)*ND);
        Vec<float> bs(si.begin()+b*S,si.begin()+(b+1)*S),bd(ds.begin()+b*S,ds.begin()+(b+1)*S);
        const auto ref=run(*backend,c,n,1,p,bx,bs,by,bd);
        for(std::size_t i=0;i<ND;++i){exact(actual.y[b*ND+i],ref.y[i],"mixed batch output");exact(actual.dx[b*ND+i],ref.dx[i],"mixed batch dx");}
        for(std::size_t i=0;i<S;++i){exact(actual.s[b*S+i],ref.s[i],"mixed batch state");exact(actual.ds[b*S+i],ref.ds[i],"mixed batch dstate");}
        for(std::size_t i=0;i<p.size();++i)sum_dp[i]+=ref.dp[i];
    }
    for(std::size_t i=0;i<p.size();++i)stats.max_dp=std::max(stats.max_dp,close(actual.dp[i],sum_dp[i],4e-5,4e-5,"mixed shared dW sum"));
    // The storage type is actually used by cache preparation, rather than a
    // hidden full-size FP32 weight copy masquerading as BF16.
    backend->prepare_weights(p.data(),p.size(),9);
    require(backend->cache_stats().total_bytes==2*p.size(),"BF16 weight footprint");
    for(float f:actual.s)if(f!=value(BF(f)))stats.state_precision=true;
    for(float f:actual.dp)if(f!=value(BF(f)))stats.gradient_precision=true;
    if(B&&n) {
        Vec<float> accumulated(p.size(),1.f);
        backend->backward(c,int(n),p.data(),x.data(),si.data(),actual.work.data()+1,
                          dy.data(),ds.data(),actual.dx.data(),actual.ds.data(),accumulated.data(),B);
        for(std::size_t i=0;i<p.size();++i)close(accumulated[i],1.f+actual.dp[i],2e-6,2e-6,"FP32 gradient accumulates existing destination");
    }
    ++stats.cases;
}
void sequence_case(std::size_t B,std::size_t n,std::size_t chunk,int conv) {
    const gdn::Config c{5,2,3,4,3,conv,1e-5};const auto S=gdn::StateLayout(c).total,D=std::size_t(c.dim);
    gdn::BackendOptions opts;opts.recurrence=gdn::RecurrenceMode::Recurrent;
    auto backend=gdn::make_cpu_backend<float,BF>(opts);
    const auto p=bfloat(gdn::ParamLayout(c).total,.2,.3),x=bfloat(B*n*D,.5,.7),dy=bfloat(x.size(),.2,.1);
    const auto si=floats(B*S,.11,.9),ds=floats(B*S,.1,.3);
    const auto ref=run(*backend,c,n,B,p,x,si,dy,ds,false);
    auto state=si;Vec<BF> output(x.size());
    for(std::size_t start=0;start<n;start+=chunk) {
        const auto count=std::min(chunk,n-start);Vec<BF> part(B*count*D),part_dy(part.size());
        for(std::size_t b=0;b<B;++b)std::copy_n(x.data()+(b*n+start)*D,count*D,part.data()+b*count*D);
        auto actual=run(*backend,c,count,B,p,part,state,part_dy,ds,false);state=std::move(actual.s);
        for(std::size_t b=0;b<B;++b)std::copy_n(actual.y.data()+b*count*D,count*D,output.data()+(b*n+start)*D);
    }
    for(std::size_t i=0;i<x.size();++i)exact(output[i],ref.y[i],"BF16 sequence split output");
    for(std::size_t i=0;i<state.size();++i)exact(state[i],ref.s[i],"FP32 sequence split cache");
    ++stats.cases;
}
void wy_case(std::size_t B,std::size_t n,int micro) {
    const gdn::Config c{5,2,3,4,2,4,1e-5};const auto S=gdn::StateLayout(c).total;
    gdn::BackendOptions ro,wo;ro.recurrence=gdn::RecurrenceMode::Recurrent;wo.recurrence=gdn::RecurrenceMode::WY;wo.wy_chunk_size=micro;
    auto rb=gdn::make_cpu_backend<float,BF>(ro),wb=gdn::make_cpu_backend<float,BF>(wo);
    const auto p=bfloat(gdn::ParamLayout(c).total,.2,.3),x=bfloat(B*n*c.dim,.5,.7),dy=bfloat(x.size(),.2,.1);
    const auto si=floats(B*S,.11,.9),ds=floats(B*S,.1,.3);
    const auto ref=run(*rb,c,n,B,p,x,si,dy,ds),actual=run(*wb,c,n,B,p,x,si,dy,ds);
    for(std::size_t i=0;i<x.size();++i) {
        close(value(actual.y[i]),value(ref.y[i]),5e-5,8e-3,"WY BF16 output");
        close(value(actual.dx[i]),value(ref.dx[i]),5e-5,8e-3,"WY BF16 dx");
    }
    for(std::size_t i=0;i<si.size();++i) {
        stats.max_wy=std::max(stats.max_wy,close(actual.s[i],ref.s[i],2e-6,2e-5,"WY FP32 cache"));
        stats.max_wy=std::max(stats.max_wy,close(actual.ds[i],ref.ds[i],2e-5,2e-4,"WY FP32 dstate"));
    }
    for(std::size_t i=0;i<p.size();++i)stats.max_wy=std::max(stats.max_wy,close(actual.dp[i],ref.dp[i],2e-5,2e-4,"WY FP32 dW"));
    ++stats.cases;
}
void promoted_storage_case(std::size_t B,std::size_t n,int conv,gdn::RecurrenceMode mode) {
    // A separate FP32-storage backend uses the same BF16 dot operand policy.
    // Promotion is exact: no BF16 arithmetic is hidden inside the BF16 class.
    // Only the public output/dx storage boundary should distinguish the runs.
    const gdn::Config c{5,2,3,4,2,conv,1e-5};const auto S=gdn::StateLayout(c).total;
    gdn::BackendOptions o;o.recurrence=mode;o.matmul_precision=gdn::MatmulPrecision::BF16;
    auto mixed=gdn::make_cpu_backend<float,BF>(o);
    auto reference=gdn::make_cpu_backend<float>(o);
    const auto p=bfloat(gdn::ParamLayout(c).total,.2,.3),x=bfloat(B*n*c.dim,.5,.7),dy=bfloat(x.size(),.2,.1);
    const auto si=floats(B*S,.11,.9),ds=floats(B*S,.1,.3);
    const auto actual=run(*mixed,c,n,B,p,x,si,dy,ds);
    Vec<float> pp(p.size()),xx(x.size()),dd(dy.size());
    for(std::size_t i=0;i<p.size();++i)pp[i]=value(p[i]);
    for(std::size_t i=0;i<x.size();++i){xx[i]=value(x[i]);dd[i]=value(dy[i]);}
    Vec<float> work(reference->workspace_size(c,n,true,B)),y(x.size()),state(si.size()),dx(x.size()),dstate(si.size()),dp(p.size(),0.f);
    reference->forward(c,int(n),pp.data(),xx.data(),si.data(),work.data(),y.data(),state.data(),true,B);
    reference->backward(c,int(n),pp.data(),xx.data(),si.data(),work.data(),dd.data(),ds.data(),dx.data(),dstate.data(),dp.data(),B);
    for(std::size_t i=0;i<x.size();++i){exact(actual.y[i],BF(y[i]),"BF16 output vs promoted storage reference");exact(actual.dx[i],BF(dx[i]),"BF16 dx vs promoted storage reference");}
    for(std::size_t i=0;i<si.size();++i){exact(actual.s[i],state[i],"BF16 state vs promoted storage reference");exact(actual.ds[i],dstate[i],"BF16 state gradient vs promoted reference");}
    for(std::size_t i=0;i<p.size();++i)exact(actual.dp[i],dp[i],"BF16 shared gradient vs promoted storage reference");
    ++stats.cases;
}
void state_transition_derivative() {
    // With scalar K=V=H=1, fixed token inputs and terminal-cache-only loss,
    // dS_n/dS_0 = product_t alpha_t*(1-beta_t*k_t^2). No quantizer lies on
    // this state path; check against an independently evaluated FP64 product.
    const gdn::Config c{3,1,1,1,1,1,1e-5};const auto S=gdn::StateLayout(c).total;
    for(auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY})for(std::size_t n:{1,3,17,67}) {
        gdn::BackendOptions o;o.recurrence=mode;o.wy_chunk_size=16;
        auto backend=gdn::make_cpu_backend<float,BF>(o);
        const auto p=bfloat(gdn::ParamLayout(c).total,.2,.3),x=bfloat(n*c.dim,.5,.7);
        Vec<BF> dy(x.size(),BF(0.f));Vec<float> si(S,.1234567f),ds(S,.312345f);
        auto r=run(*backend,c,n,1,p,x,si,dy,ds);
        const gdn::WorkspaceLayout layout(c,n,true,gdn::selected_wy_chunk(o,n));
        double expected=ds[0];
        for(std::size_t t=0;t<n;++t) {
            const double k=r.work[1+layout.k+t],a=r.work[1+layout.alpha+t],beta=r.work[1+layout.beta+t];
            expected*=a*(1-beta*k*k);
        }
        const double e=std::abs(double(r.ds[0])-expected);
        require(e<=2e-7+1e-5*std::abs(expected),"independent FP32 state-transition VJP");
        stats.max_state_vjp=std::max(stats.max_state_vjp,e);++stats.state_vjp;
    }
}
void activation_copies() {
    auto backend=gdn::make_cpu_backend<float,BF>();
    const Vec<BF> source{BF(1.f),BF(2.f),BF(91.f),BF(3.f),BF(4.f),BF(92.f),BF(5.f),BF(6.f),BF(93.f)};
    const Vec<BF> expected{BF(1.f),BF(2.f),BF(-7.f),BF(-7.f),BF(-7.f),BF(3.f),BF(4.f),BF(-7.f),BF(-7.f),BF(-7.f),BF(5.f),BF(6.f),BF(-7.f),BF(-7.f),BF(-7.f)};
    for(int op=0;op<3;++op) {
        Vec<BF> dest(15,BF(-7.f));
        if(op==0)backend->copy_activation_rows(dest.data(),5,source.data(),3,2,3);
        if(op==1)backend->checkpoint_activation_rows(dest.data(),5,source.data(),3,2,3,0);
        if(op==2)backend->prefetch_activation_rows(dest.data(),5,source.data(),3,2,3,1);
        for(std::size_t i=0;i<dest.size();++i)exact(dest[i],expected[i],"BF16 pitched activation copy");++stats.copies;
    }
    backend->copy_activation_rows(nullptr,0,nullptr,0,0,4);
    backend->checkpoint_activation_rows(nullptr,0,nullptr,0,4,0,0);
    backend->prefetch_activation_rows(nullptr,0,nullptr,0,0,4,1);
}
} // namespace
int main() {
    try {
        codec();activation_copies();
        for(auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto})
            for(int conv:{1,4})for(std::size_t B:{0,1,3,16})for(std::size_t n:{0,1,2,17,67})batch_case(B,n,conv,mode);
        for(std::size_t B:{1,3,16})for(int conv:{1,4})for(std::size_t chunk:{1,2,16})sequence_case(B,37,chunk,conv);
        for(int micro:{16,32,64})for(std::size_t n:{17,67,257})wy_case(3,n,micro);
        batch_case(2,2049,4,gdn::RecurrenceMode::WY);
        sequence_case(2,4096,127,4);
        for(auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY})
            for(std::size_t B:{1,3})for(std::size_t n:{1,17,257})for(int conv:{1,4})promoted_storage_case(B,n,conv,mode);
        state_transition_derivative();
        require(stats.state_precision,"no FP32-only recurrent/cache value observed");
        require(stats.gradient_precision,"no FP32-only accumulated gradient value observed");
        std::cout<<std::setprecision(12)<<"PASS mixed math cases="<<stats.cases<<" codec_checks="<<stats.codec
                 <<" exact_values="<<stats.exact<<" close_values="<<stats.close<<" copies="<<stats.copies
                 <<" state_vjp_checks="<<stats.state_vjp<<" max_shared_gradient_abs="<<stats.max_dp
                 <<" max_wy_abs="<<stats.max_wy<<" max_state_vjp_abs="<<stats.max_state_vjp
                 <<" fp32_state_witness="<<stats.state_precision<<" fp32_gradient_witness="<<stats.gradient_precision<<'\n';
    }catch(const std::exception& e){std::cerr<<"FAIL mixed_math: "<<e.what()<<'\n';return 1;}
}
