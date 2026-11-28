// Host-only batched full-attention arithmetic, isolation and shared-gradient checks.
// Uses installed C++17 and no third-party packages. Does not validate CUDA.
#include "gdn_backend.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T> using Vec=std::vector<T>;
struct Stats { std::size_t cases=0,exact_values=0,gradient_values=0,finite_differences=0,copy_checks=0; double max_dp=0,max_fd=0; };
Stats stats;

template<class T> void exact(T a,T b,const char* label) {
    if (!std::isfinite(a)||a!=b) throw std::runtime_error(std::string(label)+" expected exact independent-sample equality");
    ++stats.exact_values;
}
template<class T> void close(T a,T b,const char* label) {
    const double e=std::abs(double(a)-double(b));
    const double tol=(sizeof(T)==sizeof(float)?3e-5:3e-12)*(1+std::abs(double(b)));
    if (!std::isfinite(a)||!std::isfinite(b)||e>tol)
        throw std::runtime_error(std::string(label)+" error="+std::to_string(e));
    stats.max_dp=std::max(stats.max_dp,e); ++stats.gradient_values;
}
template<class T> Vec<T> values(std::size_t n,double scale,double shift) {
    Vec<T> out(n); for (std::size_t i=0;i<n;++i) out[i]=T(scale*std::sin(double(i)*.71+shift)); return out;
}
template<class T> struct Result { Vec<T> y,s,dx,ds,dp; };

template<class T> Result<T> run(gdn::Backend<T>& backend,const gdn::Config& c,std::size_t n,std::size_t batch,
    const Vec<T>& p,const Vec<T>& x,const Vec<T>& si,const Vec<T>& dy,const Vec<T>& ds,bool train,
    bool null_initial=false,bool null_terminal=false) {
    const auto count=backend.workspace_size(c,n,train,batch);
    const T poison=std::numeric_limits<T>::quiet_NaN();
    Vec<T> work(count+2,poison); work.front()=T(123.25); work.back()=T(-456.5);
    Result<T> r{Vec<T>(x.size(),poison),Vec<T>(si.size(),poison),Vec<T>(x.size(),poison),Vec<T>(si.size(),poison),Vec<T>(p.size(),T(0))};
    backend.forward(c,int(n),p.data(),x.data(),null_initial?nullptr:si.data(),work.data()+1,r.y.data(),r.s.data(),train,batch);
    if (train) backend.backward(c,int(n),p.data(),x.data(),null_initial?nullptr:si.data(),work.data()+1,
                               dy.data(),null_terminal?nullptr:ds.data(),r.dx.data(),r.ds.data(),r.dp.data(),batch);
    exact(work.front(),T(123.25),"workspace first canary"); exact(work.back(),T(-456.5),"workspace last canary");
    return r;
}

template<class T> void sample_case(std::size_t batch,std::size_t n,int conv,gdn::RecurrenceMode mode,int micro,bool nulls=false) {
    gdn::Config c{7,2,3,5,2,conv,1e-5};
    gdn::BackendOptions opts; opts.recurrence=mode; opts.wy_chunk_size=micro; opts.wy_min_tokens=8;
    auto backend=gdn::make_cpu_backend<T>(opts);
    const auto S=gdn::StateLayout(c).total,ND=n*c.dim;
    const auto p=values<T>(gdn::ParamLayout(c).total,.2,.3),x=values<T>(batch*ND,.6,.7);
    const auto si=values<T>(batch*S,.13,.5),dy=values<T>(x.size(),.2,1.1),ds=values<T>(si.size(),.1,1.3);
    const auto actual=run(*backend,c,n,batch,p,x,si,dy,ds,true,nulls,nulls);
    const auto inference=run(*backend,c,n,batch,p,x,si,dy,ds,false,nulls,nulls);
    for(std::size_t i=0;i<x.size();++i) exact(inference.y[i],actual.y[i],"compact/train output");
    for(std::size_t i=0;i<si.size();++i) exact(inference.s[i],actual.s[i],"compact/train cache");
    Vec<T> total_dp(p.size(),T(0));
    for(std::size_t b=0;b<batch;++b) {
        Vec<T> bx(x.begin()+b*ND,x.begin()+(b+1)*ND),bs(si.begin()+b*S,si.begin()+(b+1)*S);
        Vec<T> by(dy.begin()+b*ND,dy.begin()+(b+1)*ND),bd(ds.begin()+b*S,ds.begin()+(b+1)*S);
        auto single=run(*backend,c,n,1,p,bx,bs,by,bd,true,nulls,nulls);
        for(std::size_t i=0;i<ND;++i) {exact(actual.y[b*ND+i],single.y[i],"batched output");exact(actual.dx[b*ND+i],single.dx[i],"batched dx");}
        for(std::size_t i=0;i<S;++i) {exact(actual.s[b*S+i],single.s[i],"batched cache");exact(actual.ds[b*S+i],single.ds[i],"batched initial VJP");}
        for(std::size_t i=0;i<p.size();++i) total_dp[i]+=single.dp[i];
    }
    for(std::size_t i=0;i<p.size();++i) close(actual.dp[i],total_dp[i],"shared dW sum");
    if(batch>1 && n) {
        auto changed=x;changed[(batch-1)*ND]+=T(.17);
        auto shifted=si;shifted[(batch-1)*S]+=T(.11);
        auto changed_result=run(*backend,c,n,batch,p,changed,shifted,dy,ds,true,nulls,nulls);
        for(std::size_t i=0;i<(batch-1)*ND;++i) {exact(changed_result.y[i],actual.y[i],"input isolation");exact(changed_result.dx[i],actual.dx[i],"dx isolation");}
        for(std::size_t i=0;i<(batch-1)*S;++i) {exact(changed_result.s[i],actual.s[i],"state isolation");exact(changed_result.ds[i],actual.ds[i],"cache VJP isolation");}
        auto px=x,ps=si,pdy=dy,pds=ds;
        for(std::size_t b=0;b<batch;++b) {
            std::copy_n(x.data()+b*ND,ND,px.data()+(batch-b-1)*ND);
            std::copy_n(dy.data()+b*ND,ND,pdy.data()+(batch-b-1)*ND);
            std::copy_n(si.data()+b*S,S,ps.data()+(batch-b-1)*S);
            std::copy_n(ds.data()+b*S,S,pds.data()+(batch-b-1)*S);
        }
        auto permuted=run(*backend,c,n,batch,p,px,ps,pdy,pds,true,nulls,nulls);
        for(std::size_t b=0;b<batch;++b) {
            for(std::size_t i=0;i<ND;++i) {exact(permuted.y[(batch-b-1)*ND+i],actual.y[b*ND+i],"permutation output");exact(permuted.dx[(batch-b-1)*ND+i],actual.dx[b*ND+i],"permutation dx");}
            for(std::size_t i=0;i<S;++i) {exact(permuted.s[(batch-b-1)*S+i],actual.s[b*S+i],"permutation cache");exact(permuted.ds[(batch-b-1)*S+i],actual.ds[b*S+i],"permutation initial VJP");}
        }
        for(std::size_t i=0;i<p.size();++i) close(permuted.dp[i],actual.dp[i],"permuted shared dW");
    }
    if (backend->workspace_size(c,n,true,batch)!=batch*backend->workspace_size(c,n,true,1))
        throw std::runtime_error("workspace is not linear in batch");
    ++stats.cases;
}

double objective(gdn::Backend<double>& backend,const gdn::Config& c,std::size_t n,std::size_t B,
    const Vec<double>& p,const Vec<double>& x,const Vec<double>& si,const Vec<double>& dy,const Vec<double>& ds) {
    auto r=run(backend,c,n,B,p,x,si,dy,ds,false); double loss=0;
    for(std::size_t i=0;i<x.size();++i) loss+=r.y[i]*dy[i];
    for(std::size_t i=0;i<si.size();++i) loss+=r.s[i]*ds[i];
    return loss;
}
void finite_differences(gdn::RecurrenceMode mode,std::size_t n) {
    gdn::Config c{3,2,2,3,2,4,1e-5}; const std::size_t B=2,S=gdn::StateLayout(c).total;
    gdn::BackendOptions opts;opts.recurrence=mode;opts.wy_chunk_size=16;
    auto backend=gdn::make_cpu_backend<double>(opts);
    auto p=values<double>(gdn::ParamLayout(c).total,.2,.2),x=values<double>(B*n*c.dim,.4,.9),si=values<double>(B*S,.1,.4);
    auto dy=values<double>(x.size(),.2,.7),ds=values<double>(si.size(),.1,1.4);
    const auto r=run(*backend,c,n,B,p,x,si,dy,ds,true);
    const std::array<Vec<double>*,3> variables{&p,&x,&si};
    const std::array<const Vec<double>*,3> grads{&r.dp,&r.dx,&r.ds};
    constexpr double step=1e-6;
    for(std::size_t kind=0;kind<3;++kind) for(std::size_t i=0;i<variables[kind]->size();++i) {
        auto& value=(*variables[kind])[i];const double saved=value;
        value=saved+step;const double plus=objective(*backend,c,n,B,p,x,si,dy,ds);
        value=saved-step;const double minus=objective(*backend,c,n,B,p,x,si,dy,ds);value=saved;
        const double error=std::abs((plus-minus)/(2*step)-(*grads[kind])[i]);
        if(!std::isfinite(error)||error>2e-7) throw std::runtime_error("batched finite difference failed");
        stats.max_fd=std::max(stats.max_fd,error);++stats.finite_differences;
    }
}
void copies_and_overflow() {
    auto b=gdn::make_cpu_backend<double>();
    const Vec<double> source{1,2,91,3,4,92,5,6,93};
    const Vec<double> expected{1,2,-7,-7,-7,3,4,-7,-7,-7,5,6,-7,-7,-7};
    for(int operation=0;operation<3;++operation) {
        Vec<double> dest(15,-7);
        if(!operation)b->copy_rows(dest.data(),5,source.data(),3,2,3);
        if(operation==1)b->checkpoint_rows(dest.data(),5,source.data(),3,2,3,0);
        if(operation==2)b->prefetch_rows(dest.data(),5,source.data(),3,2,3,1);
        for(std::size_t i=0;i<dest.size();++i)exact(dest[i],expected[i],"pitched copy");
        ++stats.copy_checks;
    }
    b->copy_rows(nullptr,0,nullptr,0,0,4);b->checkpoint_rows(nullptr,0,nullptr,0,4,0,0);b->prefetch_rows(nullptr,0,nullptr,0,0,4,1);
    gdn::Config c;
    for(int wc:{0,16}) {
        bool threw=false;try{gdn::planned_workspace_size(c,4,true,wc,std::numeric_limits<std::size_t>::max());}catch(const std::overflow_error&){threw=true;}
        if(!threw)throw std::runtime_error("batch workspace overflow was not rejected");
    }
    c.dim=c.heads=c.key_dim=c.value_dim=1;c.conv_size=std::numeric_limits<int>::max();
    bool threw=false;
    try{gdn::planned_workspace_size(c,0,false,0,std::numeric_limits<std::size_t>::max()/2048);}
    catch(const std::overflow_error&){threw=true;}
    if(!threw)throw std::runtime_error("batch convolution-history overflow was not rejected");
}
}
int main() {
    try {
        copies_and_overflow();
        for(auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto})
          for(int conv:{1,4})for(std::size_t B:{0,1,2,3,16})for(std::size_t n:{0,1,2,7,17,65,257}) {
            sample_case<float>(B,n,conv,mode,32);
            sample_case<double>(B,n,conv,mode,32);
          }
        for(int micro:{16,64})for(auto mode:{gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto}) {
            sample_case<float>(3,33,4,mode,micro,true);sample_case<double>(3,33,4,mode,micro,true);
        }
        sample_case<float>(2,32768,4,gdn::RecurrenceMode::WY,32);
        sample_case<double>(2,2048,4,gdn::RecurrenceMode::WY,32);
        for(auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY})for(std::size_t n:{0,1,3})finite_differences(mode,n);
        std::cout<<std::setprecision(12)<<"PASS batch math cases="<<stats.cases<<" exact_values="<<stats.exact_values
                 <<" gradient_values="<<stats.gradient_values<<" max_shared_gradient_abs="<<stats.max_dp
                 <<" finite_differences="<<stats.finite_differences<<" max_fd_abs="<<stats.max_fd
                 <<" pitched_copy_checks="<<stats.copy_checks<<"\n";
    }catch(const std::exception& e){std::cerr<<"FAIL batch_math: "<<e.what()<<'\n';return 1;}
}
