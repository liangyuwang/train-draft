// Thread/block adapters only. The Python driver injects the exact CUDA kernel
// bodies; no copied implementation of their shared-state scheduling lives here.
#include "gdn_wy_math.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace wy=gdn::wy;
#define __global__
#define __shared__
struct Index { unsigned x=0; };
thread_local Index threadIdx,blockIdx,blockDim,gridDim;
struct Barrier {
    std::mutex mutex;
    std::condition_variable ready;
    unsigned arrived=0,generation=0;
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const auto current=generation;
        if (++arrived==128) { arrived=0; ++generation; ready.notify_all(); }
        else ready.wait(lock,[&](){ return generation!=current; });
    }
};
thread_local Barrier* barrier=nullptr;
void __syncthreads() { barrier->wait(); }
alignas(64) double storage[65536];

// @WY_LOCAL_KERNEL@

// @WY_FORWARD_KERNEL@

// @WY_BACKWARD_KERNEL@

template<class Function> void launch(unsigned grid,Function function) {
    for (unsigned block=0;block<grid;++block) {
        std::fill_n(storage,65536,std::numeric_limits<double>::quiet_NaN());
        Barrier sync;
        std::vector<std::thread> workers;
        for (unsigned thread=0;thread<128;++thread) workers.emplace_back([&,thread,block]() {
            threadIdx.x=thread; blockIdx.x=block; blockDim.x=128; gridDim.x=grid;
            barrier=&sync; function();
        });
        for (auto& worker:workers) worker.join();
    }
}
template<int Stage,class T> void launch_local(std::size_t jobs,const wy::Shape& s,
    const wy::Inputs<T>& in,T* work,T* output=nullptr,const T* dout=nullptr,
    const wy::Gradients<T>& gradients={}) {
    // Independent local jobs have no CTA barriers. Reversing logical thread
    // order checks that a stage does not depend on another job's arrival.
    blockIdx.x=0; blockDim.x=128; gridDim.x=1;
    for (unsigned stop=128;stop;--stop) {
        threadIdx.x=stop-1;
        local_stage<Stage,T>(jobs,s,in,work,output,dout,gradients);
    }
}
std::size_t compared=0;
template<class T> void compare(const std::vector<T>& actual,const std::vector<T>& expected,const char* label) {
    if (actual.size()!=expected.size()) throw std::runtime_error("shape mismatch");
    for (std::size_t i=0;i<actual.size();++i) {
        if (!std::isfinite(actual[i]) || actual[i]!=expected[i]) {
            std::cerr<<label<<" index "<<i<<" actual="<<actual[i]<<" expected="<<expected[i]<<'\n';
            throw std::runtime_error("CUDA body differs from host WY math");
        }
        ++compared;
    }
}
struct Case { std::size_t n,h,k,v,c; int tile; unsigned grid; };

template<class T> void check(const Case& test) {
    const wy::Shape s(test.n,test.h,test.k,test.v,test.c);
    const wy::Layout a(s,true);
    const auto rows=s.n*s.h,ss=s.h*s.k*s.v;
    const T nan=std::numeric_limits<T>::quiet_NaN();
    std::vector<T> q(rows*s.k),k(q.size()),v(rows*s.v),alpha(rows),beta(rows),si(ss),dout(v.size()),ds(ss);
    for (std::size_t i=0;i<q.size();++i) {
        q[i]=T(.13*std::sin(double(i)+.7)); k[i]=T(.3*std::cos(double(i)+.2)/std::sqrt(double(s.k)));
    }
    for (std::size_t i=0;i<v.size();++i) { v[i]=T(.2*std::cos(double(i)+.4)); dout[i]=T(.07*std::sin(double(i)+.8)); }
    for (std::size_t i=0;i<rows;++i) {
        alpha[i]=(i%17==0)?T(0):(i%19==0?T(1e-30):(i%13==0?T(1):T(.98)));
        beta[i]=(i%11==0)?T(0):(i%7==0?T(1):T(.6));
    }
    for (std::size_t i=0;i<ss;++i) { si[i]=T(.04*std::sin(double(i)+.1)); ds[i]=T(.05*std::cos(double(i)+.5)); }
    const wy::Inputs<T> in{q.data(),k.data(),v.data(),alpha.data(),beta.data()};
    std::vector<T> reference(a.total,nan),actual(a.total+32,nan),out0(v.size(),nan),out1(v.size(),nan),end0(ss,nan),end1(ss,nan);
    for (std::size_t i=0;i<16;++i) actual[i]=actual[a.total+16+i]=T(12345);
    T* work=actual.data()+16;
    wy::forward(s,in,si.data(),reference.data(),out0.data(),end0.data(),true);
    launch_local<0>(wy::matrix_jobs(s),s,in,work);
    launch_local<1>(wy::solve_jobs(s),s,in,work);
    launch(test.grid,[&](){ forward_state_kernel(s,in,work,si.data(),end1.data(),test.tile); });
    launch_local<2>(wy::output_jobs(s),s,in,work,out1.data());
    compare(out1,out0,"readout"); compare(end1,end0,"final state");
    std::vector<T> q0(q.size(),nan),k0(k.size(),nan),v0(v.size(),nan),a0(rows,nan),b0(rows,nan),i0(ss,nan);
    std::vector<T> q1(q.size(),nan),k1(k.size(),nan),v1(v.size(),nan),a1(rows,nan),b1(rows,nan),i1(ss,nan);
    const wy::Gradients<T> g0{q0.data(),k0.data(),v0.data(),a0.data(),b0.data()};
    const wy::Gradients<T> g1{q1.data(),k1.data(),v1.data(),a1.data(),b1.data()};
    wy::backward(s,in,reference.data(),dout.data(),ds.data(),g0,i0.data());
    launch(test.grid,[&](){ backward_state_kernel(s,in,work,dout.data(),ds.data(),i1.data(),test.tile); });
    launch_local<3>(wy::matrix_jobs(s),s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    launch_local<4>(wy::state_product_jobs(s),s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    launch_local<5>(wy::matrix_jobs(s),s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    launch_local<6>(wy::local_gradient_jobs(s),s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    launch_local<7>(wy::product_vjp_jobs(s),s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    launch_local<8>(rows,s,in,work,static_cast<T*>(nullptr),dout.data(),g1);
    compare(q1,q0,"dq"); compare(k1,k0,"dk"); compare(v1,v0,"dv");
    compare(a1,a0,"dalpha"); compare(b1,b0,"dbeta"); compare(i1,i0,"dinitial");
    for (std::size_t i=0;i<16;++i)
        if (actual[i]!=T(12345) || actual[a.total+16+i]!=T(12345))
            throw std::runtime_error("workspace guard changed");
}
int main() {
    const std::array<Case,6> cases{{
        {0,2,3,5,4,8,1}, {1,2,3,5,4,8,1}, {7,2,5,11,4,8,2},
        {33,2,64,96,32,32,1}, {65,1,129,65,64,16,2}, {129,2,7,17,32,1,2}
    }};
    for (const auto& c:cases) { check<float>(c); check<double>(c); }
    std::cout<<"Actual CUDA WY local/boundary bodies: "<<2*cases.size()<<" cases, "<<compared
             <<" FP32/FP64 values exactly match host WY math.\n";
    std::cout<<"CUDA compilation, GPU floating point, inter-CTA concurrency, streams and performance are NOT tested.\n";
}
