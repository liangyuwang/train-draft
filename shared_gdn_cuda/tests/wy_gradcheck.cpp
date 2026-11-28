// Tests the actual host/device WY algebra against the pre-existing recurrent
// arithmetic and finite differences. This does NOT compile or test CUDA kernels.
#include "gdn_wy_math.hpp"
#include "gdn_math.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec=std::vector<double>;
std::size_t compared=0,fd_checks=0,cases=0;
double max_double=0,max_float=0,max_float_recurrent=0,max_fd=0;

template<class T> struct Sample {
    gdn::wy::Shape s;
    std::vector<T> q,k,v,alpha,beta,initial,dy,ds,work,y,final,di;
    std::vector<T> dq,dk,dv,da,db;
    Sample(std::size_t n,std::size_t h,std::size_t kd,std::size_t vd,std::size_t c,int pattern)
        :s(n,h,kd,vd,c),q(n*h*kd),k(q.size()),v(n*h*vd),alpha(n*h),beta(n*h),
         initial(h*kd*vd),dy(v.size()),ds(initial.size()),
         work(gdn::wy::Layout(s,true).total),y(v.size()),final(initial.size()),di(initial.size()),
         dq(q.size()),dk(k.size()),dv(v.size()),da(alpha.size()),db(beta.size()) {
        for (std::size_t t=0;t<n;++t) for (std::size_t head=0;head<h;++head) {
            const auto row=t*h+head;
            double norm=1e-6;
            for (std::size_t p=0;p<kd;++p) {
                const double key=pattern>=2?std::sin(p*.77+.4)+.0001*std::sin(t*.3+p):std::sin(t*.41+head*.7+p*.77+.4);
                k[row*kd+p]=T(key); norm+=key*key;
                q[row*kd+p]=T(.3*std::cos(t*.3+p+.7)/std::sqrt(double(kd)));
            }
            for (std::size_t p=0;p<kd;++p) k[row*kd+p]/=T(std::sqrt(norm));
            for (std::size_t p=0;p<vd;++p) {
                v[row*vd+p]=T(.2*std::sin(t*.17+p*.61+head));
                dy[row*vd+p]=T(.03*std::sin(t*.51+p*.39+.4));
            }
            alpha[row]=T(.7+.2*std::sin(t*.12+head*.3));
            beta[row]=T(.5+.3*std::sin(t*.11+head));
            if (pattern==1) { alpha[row]=t%3==0?T(0):T(.95); beta[row]=t%2?T(1):T(0); }
            if (pattern==2) { alpha[row]=T(1); beta[row]=T(.99999); }
            if (pattern==3) { alpha[row]=t%7?T(1e-4):T(1); beta[row]=T(1e-7); }
            if (pattern==4) { alpha[row]=T(1); beta[row]=T(0); }
            if (pattern==5) { alpha[row]=T(1-1e-6); beta[row]=T(1e-4); }
            if (pattern==6) {
                alpha[row]=T(1); beta[row]=T(.999999);
                for (std::size_t p=0;p<vd;++p)
                    v[row*vd+p]=T((t%2?.2:-.2)+1e-5*std::sin(t*.09+p));
            }
        }
        for (std::size_t p=0;p<initial.size();++p) {
            initial[p]=T(.04*std::cos(p*.31)); ds[p]=T(.02*std::sin(p*.19+.5));
        }
    }
    gdn::wy::Inputs<T> input() const { return {q.data(),k.data(),v.data(),alpha.data(),beta.data()}; }
    gdn::wy::Gradients<T> gradient() { return {dq.data(),dk.data(),dv.data(),da.data(),db.data()}; }
    void forward(bool training=true) {
        work.assign(gdn::wy::Layout(s,training).total,std::numeric_limits<T>::quiet_NaN());
        gdn::wy::forward(s,input(),initial.data(),work.data(),y.data(),final.data(),training);
    }
    void backward() {
        for (auto* a:{&dq,&dk,&dv,&da,&db,&di}) std::fill(a->begin(),a->end(),std::numeric_limits<T>::quiet_NaN());
        gdn::wy::backward(s,input(),work.data(),dy.data(),ds.data(),gradient(),di.data());
    }
    std::vector<std::vector<T>> results() const { return {y,final,dq,dk,dv,da,db,di}; }
    double loss() {
        forward(false);
        double result=0;
        for (std::size_t j=0;j<y.size();++j) result+=double(y[j])*dy[j];
        for (std::size_t j=0;j<final.size();++j) result+=double(final[j])*ds[j];
        return result;
    }
};

// Existing per-token arithmetic is an independent execution path, including
// its full S_t tape and direct recurrent adjoint. It consumes the same alpha
// (rather than exp(log(alpha))), so zero decay is tested without a conversion.
template<class T> std::vector<std::vector<T>> recurrent(const Sample<T>& x) {
    gdn::Config c; c.heads=int(x.s.h); c.key_dim=int(x.s.k); c.value_dim=int(x.s.v);
    const gdn::WorkspaceLayout a(c,x.s.n,true);
    std::vector<T> w(a.total,std::numeric_limits<T>::quiet_NaN()),final(x.initial.size()),di(x.initial.size());
    for (const auto& pair:std::vector<std::pair<std::size_t,const std::vector<T>*>>{
            {a.q,&x.q},{a.k,&x.k},{a.v,&x.v},{a.alpha,&x.alpha},{a.beta,&x.beta},{a.d_readout,&x.dy}})
        std::copy(pair.second->begin(),pair.second->end(),w.begin()+pair.first);
    for (std::size_t h=0;h<x.s.h;++h)
        gdn::forward_job<T>(4,h,c,x.s.n,nullptr,nullptr,x.initial.data(),w.data(),nullptr,final.data());
    for (std::size_t h=0;h<x.s.h;++h)
        gdn::backward_job<T>(2,h,c,x.s.n,nullptr,nullptr,x.initial.data(),w.data(),nullptr,x.ds.data(),nullptr,di.data(),nullptr);
    auto slice=[&](std::size_t offset,std::size_t count){ return std::vector<T>(w.begin()+offset,w.begin()+offset+count); };
    return {slice(a.readout,x.v.size()),final,slice(a.d_q,x.q.size()),slice(a.d_k,x.k.size()),
            slice(a.d_v,x.v.size()),slice(a.d_alpha,x.alpha.size()),slice(a.d_beta,x.beta.size()),di};
}

template<class A,class B> double compare(const std::vector<A>& actual,const std::vector<B>& expected,
    double atol,double rtol,const std::string& label) {
    if (actual.size()!=expected.size()) throw std::runtime_error(label+": shape mismatch");
    double maximum=0;
    for (std::size_t i=0;i<actual.size();++i) {
        const double error=std::abs(double(actual[i])-double(expected[i]));
        if (!std::isfinite(error) || error>atol+rtol*std::abs(double(expected[i]))) {
            std::cerr<<std::setprecision(17)<<label<<" i="<<i<<" actual="<<actual[i]<<" expected="<<expected[i]<<" error="<<error<<'\n';
            throw std::runtime_error("WY comparison failed");
        }
        maximum=std::max(maximum,error); ++compared;
    }
    return maximum;
}

void check_case(std::size_t n,std::size_t h,std::size_t k,std::size_t v,std::size_t chunk,int pattern) {
    Sample<double> d(n,h,k,v,chunk,pattern); d.forward(); d.backward();
    auto oracle=recurrent(d),actual=d.results();
    for (std::size_t i=0;i<actual.size();++i)
        max_double=std::max(max_double,compare(actual[i],oracle[i],2e-11,2e-10,"FP64 recurrent"));
    auto training_y=d.y,training_s=d.final;
    d.forward(false);
    compare(d.y,training_y,0,0,"inference equality"); compare(d.final,training_s,0,0,"cache equality");
    Sample<float> f(n,h,k,v,chunk,pattern);
    // Exact same FP32 inputs are lifted to double for a fair core-only oracle.
    Sample<double> fd(n,h,k,v,chunk,pattern);
    for (const auto& pair:std::vector<std::pair<Vec*,const std::vector<float>*>>{
            {&fd.q,&f.q},{&fd.k,&f.k},{&fd.v,&f.v},{&fd.alpha,&f.alpha},{&fd.beta,&f.beta},
            {&fd.initial,&f.initial},{&fd.dy,&f.dy},{&fd.ds,&f.ds}})
        pair.first->assign(pair.second->begin(),pair.second->end());
    const auto oracle32=recurrent(fd);
    f.forward(); f.backward();
    const auto actual32=f.results();
    const auto recurrent32=recurrent(f);
    for (std::size_t i=0;i<actual32.size();++i)
        max_float=std::max(max_float,compare(actual32[i],oracle32[i],i<2?2e-6:2e-5,2e-4,"FP32 vs FP64 recurrent"));
    for (std::size_t i=0;i<recurrent32.size();++i)
        max_float_recurrent=std::max(max_float_recurrent,compare(recurrent32[i],oracle32[i],i<2?2e-6:2e-5,2e-4,"recurrent FP32 vs FP64"));
    ++cases;
}

void finite_difference(std::size_t n,std::size_t h,std::size_t chunk,int pattern) {
    Sample<double> d(n,h,3,2,chunk,pattern);
    d.forward(); d.backward();
    const std::vector<Vec> derivatives={d.dq,d.dk,d.dv,d.da,d.db,d.di};
    std::vector<Vec*> inputs={&d.q,&d.k,&d.v,&d.alpha,&d.beta,&d.initial};
    for (std::size_t argument=0;argument<inputs.size();++argument)
        for (std::size_t i=0;i<inputs[argument]->size();++i) {
            auto& value=(*inputs[argument])[i]; const auto saved=value;
            value=saved+1e-6; const auto hi=d.loss();
            value=saved-1e-6; const auto lo=d.loss(); value=saved;
            const double fd=(hi-lo)/2e-6,error=std::abs(fd-derivatives[argument][i]);
            if (!std::isfinite(error)||error>2e-8) {
                std::cerr<<"FD n="<<n<<" h="<<h<<" c="<<chunk<<" pattern="<<pattern<<" arg="<<argument<<" i="<<i
                         <<" actual="<<derivatives[argument][i]<<" fd="<<fd<<'\n';
                throw std::runtime_error("WY finite difference failed");
            }
            max_fd=std::max(max_fd,error); ++fd_checks;
        }
}
}

int main() {
    try {
        for (std::size_t n:{0,1,2,5,17,33,65}) for (std::size_t c:{1,3,16,32,64})
            for (int pattern:{0,1,2,3,4,5,6}) check_case(n,2,3,5,c,pattern);
        for (std::size_t n:{0,1,5}) for (std::size_t h:{1,2}) for (std::size_t c:{1,3,8})
            for (int pattern:{0,1,2}) finite_difference(n,h,c,pattern);
        for (std::size_t c:{16,32,64}) {
            check_case(129,2,64,96,c,0);
            check_case(1025,2,8,12,c,2);
            check_case(32768,1,3,5,c,0);
            check_case(1025,1,3,5,c,4);
            check_case(32768,1,3,5,c,5);
            check_case(1025,2,8,12,c,6);
        }
        const gdn::Config cfg{256,4,64,96,4,4,1e-5};
        const gdn::wy::Shape example(cfg,2048,32);
        std::cout<<std::setprecision(12)<<"PASS WY cases="<<cases<<" compared_values="<<compared
                 <<" finite_differences="<<fd_checks<<" fd_max_abs="<<max_fd
                 <<" fp64_max_abs="<<max_double<<" fp32_vs_fp64_max_abs="<<max_float
                 <<" recurrent_fp32_vs_fp64_max_abs="<<max_float_recurrent
                 <<" example_forward_core_bytes="<<4*gdn::wy::Layout(example,false).total
                 <<" example_backward_core_bytes="<<4*gdn::wy::Layout(example,true).total<<'\n';
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
