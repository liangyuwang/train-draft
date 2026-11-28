// Host checks for the actual backward WMMA operand maps and epilogues.
// These validate the factorization, masking, batch/warp tile ownership, FP32
// accumulation policy and fallback. They do not emulate hardware MMA order.
#include "gdn_wy_backward_tensor_math.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T> using Vec=std::vector<T>;
using gdn::wy::Shape;
std::size_t checks=0,cases=0,guards=0,tiles=0;
double max_reference=0,max_compensated=0;
void require(bool ok,const char* label) { if(!ok)throw std::runtime_error(label); }
void close(float a,double b,const char* label) {
    const double error=std::abs(double(a)-b);
    if(!std::isfinite(a)||!std::isfinite(b)||error>2e-5+3e-4*std::abs(b))
        throw std::runtime_error(std::string(label)+" error="+std::to_string(error));
    max_reference=std::max(max_reference,error);++checks;
}
Vec<float> values(std::size_t n,float scale,double shift) {
    Vec<float> out(n);for(std::size_t i=0;i<n;++i)out[i]=float(scale*std::sin(i*.73+shift));return out;
}
template<class T> struct Result {
    Vec<T> q,k,v,alpha,beta,initial,dout,dfinal,work,y,final,dq,dk,dv,da,db,di;
    explicit Result(const Shape& s) : q(s.n*s.h*s.k),k(q.size()),v(s.n*s.h*s.v),
        alpha(s.n*s.h),beta(alpha.size()),initial(s.h*s.k*s.v),dout(v.size()),dfinal(initial.size()),
        work(gdn::wy::Layout(s,true).total),y(v.size()),final(initial.size()),dq(q.size()),dk(q.size()),
        dv(v.size()),da(alpha.size()),db(alpha.size()),di(initial.size()) {}
    gdn::wy::Inputs<T> inputs() const { return {q.data(),k.data(),v.data(),alpha.data(),beta.data()}; }
    gdn::wy::Gradients<T> grads() { return {dq.data(),dk.data(),dv.data(),da.data(),db.data()}; }
};
template<class T> void initialize(Result<T>& r,const Shape& s,int seed) {
    auto copy=[&](Vec<T>& dst,const Vec<float>& src){for(std::size_t i=0;i<dst.size();++i)dst[i]=T(src[i]);};
    copy(r.q,values(r.q.size(),.13f,.1+seed));copy(r.k,values(r.k.size(),.17f,.7+seed));
    copy(r.v,values(r.v.size(),.47f,.9+seed));copy(r.initial,values(r.initial.size(),.19f,.2+seed));
    copy(r.dout,values(r.dout.size(),.31f,.8+seed));copy(r.dfinal,values(r.dfinal.size(),.23f,.3+seed));
    for(std::size_t i=0;i<s.n*s.h;++i) {
        const float a=i%37==0?0.f:(i%11==0?1.f:.98f);
        const float b=seed%3==0?.9999f:(.2f+.4f*(1.f+std::sin(float(i)*.71f)));
        r.alpha[i]=T(a);r.beta[i]=T(b);
    }
}
// Same six retained component orders as the real WMMA path. Separate FP32
// sums are intentional, but this scalar order is not a GPU arithmetic oracle.
template<bool Local,int Product> float compensated(const Shape& s,const gdn::wy::Inputs<float>& in,
    const float* work,const float* dout,std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    namespace bt=gdn::wy_backward_tensor;
    constexpr int operand=Local?(Product==1?1:0):(Product==2?1:0);
    float main=0,cross=0,residual=0;
    for(std::size_t p=0;p<bt::reduction<Local>(s);++p) {
        const auto a=gdn::wy_tensor::split(bt::left<Local,Product>(s,in,work,dout,b,h,i,p));
        const auto d=gdn::wy_tensor::split(bt::right<Local,operand>(s,in,work,b,h,p,j));
        require(a.safe&&d.safe,"ordinary test operands unexpectedly unsafe");
        residual=std::fma(a.hi,d.lo,residual);residual=std::fma(a.mid,d.mid,residual);
        residual=std::fma(a.lo,d.hi,residual);cross=std::fma(a.hi,d.mid,cross);
        cross=std::fma(a.mid,d.hi,cross);main=std::fma(a.hi,d.hi,main);
    }
    return main+(cross+residual);
}
template<bool Local> void products(const Shape& s,Result<float>& r,int warps,bool reduced) {
    namespace bt=gdn::wy_backward_tensor;
    const auto in=r.inputs();const auto grad=r.grads();
    const auto mt=(s.c+15)/16,nt=(s.k+16*std::size_t(warps)-1)/(16*std::size_t(warps));
    Vec<int> owners(s.n*s.h*s.k,0);
    for(std::size_t tile=0;tile<s.blocks()*s.h*mt*nt;++tile) {
        const auto i0=((tile/nt)%mt)*16,bh=tile/(mt*nt),h=bh%s.h,b=bh/s.h;
        ++tiles;
        for(int warp=0;warp<warps;++warp)for(unsigned at=0;at<256;++at) {
            const auto i=i0+at/16,j=(tile%nt)*(16*warps)+warp*16+at%16;
            if(i<s.length(b)&&j<s.k)++owners[s.row(b,h,i)*s.k+j];
            const float a=reduced?compensated<Local,0>(s,in,r.work.data(),r.dout.data(),b,h,i,j):
                bt::strict_dot<Local,0>(s,in,r.work.data(),r.dout.data(),b,h,i,j);
            const float c=reduced?compensated<Local,1>(s,in,r.work.data(),r.dout.data(),b,h,i,j):
                bt::strict_dot<Local,1>(s,in,r.work.data(),r.dout.data(),b,h,i,j);
            const float d=reduced?compensated<Local,2>(s,in,r.work.data(),r.dout.data(),b,h,i,j):
                bt::strict_dot<Local,2>(s,in,r.work.data(),r.dout.data(),b,h,i,j);
            bt::store<Local>(a,c,d,s,in,r.work.data(),grad,b,h,i,j);
        }
    }
    for(int owners_at:owners){require(owners_at==1,"tile owner count");++guards;}
}
void new_backward(const Shape& s,Result<float>& r,int warps,bool reduced) {
    const auto in=r.inputs();const auto grad=r.grads();
    for(std::size_t j=0;j<gdn::wy::boundary_jobs(s);++j)
        gdn::wy::backward_boundary_column(j,s,in,r.work.data(),r.dout.data(),r.dfinal.data(),r.di.data());
    for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)
        gdn::wy::pair_dot_job(j,s,in,r.work.data(),r.dout.data());
    products<false>(s,r,warps,reduced);
    for(std::size_t j=0;j<gdn::wy::matrix_jobs(s);++j)
        gdn::wy::decay_partial_job(j,s,in,r.work.data(),grad);
    products<true>(s,r,warps,reduced);
    for(std::size_t row=0;row<s.n*s.h;++row)for(std::size_t f=0;f<s.v+1;++f)
        gdn::wy::local_gradient_job(row*(2*s.k+s.v+1)+2*s.k+f,s,in,r.work.data(),grad);
    for(std::size_t j=0;j<gdn::wy::product_vjp_jobs(s);++j)
        gdn::wy::product_vjp_job(j,s,in,r.work.data());
    for(std::size_t j=0;j<s.n*s.h;++j)gdn::wy::alpha_reduce_job(j,s,in,r.work.data(),grad);
}
void one_case(const Shape& s,int seed,int warps) {
    Result<float> strict(s);Result<double> reference(s);
    initialize(strict,s,seed);initialize(reference,s,seed);
    gdn::wy::forward(s,strict.inputs(),strict.initial.data(),strict.work.data(),strict.y.data(),strict.final.data(),true);
    gdn::wy::forward(s,reference.inputs(),reference.initial.data(),reference.work.data(),reference.y.data(),reference.final.data(),true);
    auto factored=strict,reduced=strict;
    gdn::wy::backward(s,strict.inputs(),strict.work.data(),strict.dout.data(),strict.dfinal.data(),strict.grads(),strict.di.data());
    gdn::wy::backward(s,reference.inputs(),reference.work.data(),reference.dout.data(),reference.dfinal.data(),reference.grads(),reference.di.data());
    new_backward(s,factored,warps,false);new_backward(s,reduced,warps,true);
    const Vec<float>* fp[]={&strict.dq,&strict.dk,&strict.dv,&strict.da,&strict.db,&strict.di};
    const Vec<float>* fa[]={&factored.dq,&factored.dk,&factored.dv,&factored.da,&factored.db,&factored.di};
    const Vec<float>* rc[]={&reduced.dq,&reduced.dk,&reduced.dv,&reduced.da,&reduced.db,&reduced.di};
    const Vec<double>* rf[]={&reference.dq,&reference.dk,&reference.dv,&reference.da,&reference.db,&reference.di};
    for(int t=0;t<6;++t)for(std::size_t i=0;i<fp[t]->size();++i) {
        close((*fa[t])[i],(*rf[t])[i],"FP32 factorization versus FP64");
        close((*rc[t])[i],(*rf[t])[i],"compensated factorization versus FP64");
        close((*rc[t])[i],(*fp[t])[i],"compensated factorization versus strict");
        max_compensated=std::max(max_compensated,std::abs(double((*rc[t])[i])-(*fp[t])[i]));
    }
    // Strict fallback uses the original equations (including their summation
    // order), not the factored low-precision coefficients.
    auto fallback=factored;
    initialize(fallback,s,seed);
    gdn::wy::forward(s,fallback.inputs(),fallback.initial.data(),fallback.work.data(),fallback.y.data(),fallback.final.data(),true);
    for(std::size_t j=0;j<gdn::wy::boundary_jobs(s);++j)
        gdn::wy::backward_boundary_column(j,s,fallback.inputs(),fallback.work.data(),fallback.dout.data(),fallback.dfinal.data(),fallback.di.data());
    auto scalar=fallback;
    for(std::size_t j=0;j<gdn::wy::state_product_jobs(s);++j)
        gdn::wy::state_product_job(j,s,scalar.inputs(),scalar.work.data(),scalar.dout.data(),scalar.grads());
    for(std::size_t b=0;b<s.blocks();++b)for(std::size_t h=0;h<s.h;++h)
        for(std::size_t i=0;i<s.length(b);++i)for(std::size_t j=0;j<s.k;++j)
            gdn::wy_backward_tensor::store_strict<false>(s,fallback.inputs(),fallback.work.data(),fallback.dout.data(),fallback.grads(),b,h,i,j);
    require(scalar.work==fallback.work&&scalar.dk==fallback.dk,"state fallback changed strict arithmetic");
    ++cases;
}
void guards_check() {
    for(float x:{0.f,1.f,-1.f,0x1p-100f,0x1p46f}){require(gdn::wy_tensor::split(x).safe,"valid split range");++guards;}
    for(float x:{0x1p-101f,0x1p47f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        require(!gdn::wy_tensor::split(x).safe,"unsafe split range");++guards;
    }
}
}
int main() {
    try {
        guards_check();
        int seed=0;
        for(int warps:{1,2,4}) {
            for(auto n:{1u,17u,33u,65u})one_case(Shape(n,2,17,19,32),++seed,warps);
            one_case(Shape(19,1,3,5,16),++seed,warps);
            one_case(Shape(129,2,32,33,64),++seed,warps);
            // Same shapes with distinct sample contents exercise independent
            // batch slices without sharing any recurrent state or cotangents.
            for(int b=0;b<8;++b)one_case(Shape(17,1,7,9,16),++seed,warps);
        }
        std::cout<<std::setprecision(12)<<"{\"cases\":"<<cases<<",\"comparisons\":"<<checks
            <<",\"ownership_and_range_checks\":"<<guards<<",\"tiles\":"<<tiles
            <<",\"max_abs_vs_fp64_or_strict\":"<<max_reference<<",\"max_abs_compensated_vs_strict\":"<<max_compensated
            <<",\"gpu_mma_verified\":false}\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
