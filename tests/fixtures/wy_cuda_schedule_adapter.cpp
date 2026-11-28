// Thread/block adapters only. The Python driver injects the exact CUDA kernel
// bodies; no copied implementation of their shared-state scheduling lives here.
#include "gdn_wy_math.hpp"
#include "gdn_math.hpp"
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
using gdn::Config; using gdn::WorkspaceLayout; using gdn::StateLayout;
#define __device__
#define __global__
#define __shared__
struct Index { unsigned x=0; };
thread_local Index threadIdx,blockIdx,blockDim,gridDim;
struct Barrier {
    std::mutex mutex;
    std::condition_variable ready;
    unsigned arrived=0,generation=0,width;
    explicit Barrier(unsigned count=128):width(count) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const auto current=generation;
        if (++arrived==width) { arrived=0; ++generation; ready.notify_all(); }
        else ready.wait(lock,[&](){ return generation!=current; });
    }
};
thread_local Barrier* barrier=nullptr;
void __syncthreads() { barrier->wait(); }
thread_local Barrier* warp_barrier=nullptr;
thread_local double* shuffle=nullptr;
void __syncwarp() { warp_barrier->wait(); }
template<class T> T __shfl_down_sync(unsigned,T value,unsigned delta) {
    const auto lane=threadIdx.x%32;
    shuffle[lane]=double(value);warp_barrier->wait();
    const T result=T(shuffle[lane+delta<32?lane+delta:lane]);
    warp_barrier->wait();return result;
}
#include "gdn_wy_cooperative.cuh"
namespace wy_cooperative=gdn::wy_cooperative;
alignas(64) double storage[65536];

// @WY_VALUE_TILE@

// @WY_LOCAL_KERNEL@

// @WY_FORWARD_KERNEL@

// @WY_BACKWARD_KERNEL@

// @RECURRENT_FORWARD_KERNEL@

// @RECURRENT_BACKWARD_KERNEL@

// @ROW_COPY_KERNEL@

template<class Function> void launch(unsigned grid,Function function) {
    for (unsigned block=0;block<grid;++block) {
        std::fill_n(storage,65536,std::numeric_limits<double>::quiet_NaN());
        Barrier sync,warp0(32),warp1(32),warp2(32),warp3(32);
        Barrier* warp_sync[]={&warp0,&warp1,&warp2,&warp3};
        double values[4][32]{};
        std::vector<std::thread> workers;
        for (unsigned thread=0;thread<128;++thread) workers.emplace_back([&,thread,block]() {
            threadIdx.x=thread; blockIdx.x=block; blockDim.x=128; gridDim.x=grid;
            barrier=&sync;warp_barrier=warp_sync[thread/32];shuffle=values[thread/32]; function();
        });
        for (auto& worker:workers) worker.join();
    }
}
template<int Stage,class T> void launch_local(std::size_t jobs,const wy::Shape& s,
    const wy::Inputs<T>& in,T* work,std::size_t batches,std::size_t stride,
    T* output=nullptr,const T* dout=nullptr,
    const wy::Gradients<T>& gradients={}) {
    // Independent local jobs have no CTA barriers. Reversing logical thread
    // order checks that a stage does not depend on another job's arrival.
    blockIdx.x=0; blockDim.x=128; gridDim.x=1;
    for (unsigned stop=128;stop;--stop) {
        threadIdx.x=stop-1;
        local_stage<Stage,T>(jobs,s,in,work,output,dout,gradients,batches,stride);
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
double recurrent_max_scaled_error=0;
template<class T> void compare_roundoff(const std::vector<T>& actual,const std::vector<T>& expected,const char* label) {
    if (actual.size()!=expected.size()) throw std::runtime_error("shape mismatch");
    for (std::size_t i=0;i<actual.size();++i) {
        const double scale=double(std::numeric_limits<T>::epsilon())*(.001+std::abs(double(expected[i])));
        const double error=std::abs(double(actual[i])-double(expected[i]))/scale;
        recurrent_max_scaled_error=std::max(recurrent_max_scaled_error,error);
        if (!std::isfinite(actual[i]) || error>64) {
            std::cerr<<label<<" index "<<i<<" scaled_error="<<error<<'\n';
            throw std::runtime_error("recurrent adjoint exceeds FP reduction roundoff budget");
        }
        ++compared;
    }
}
struct Case { std::size_t n,h,k,v,c; int tile; unsigned grid; std::size_t batches=1; };

template<class T> void check_wy(const Case& test,bool training,bool cooperative=false) {
    const wy::Shape s(test.n,test.h,test.k,test.v,test.c);
    const wy::Layout a(s,training);
    const auto rows=s.n*s.h,ss=s.h*s.k*s.v,batches=test.batches;
    // Deliberate non-recurrent cache padding and scratch guards catch both a
    // missing batch stride and use of the wrong training/inference layout.
    const auto cache_stride=ss+13,work_stride=a.total+16;
    const T nan=std::numeric_limits<T>::quiet_NaN(),guard=T(12345);
    std::vector<T> q(batches*rows*s.k),k(q.size()),v(batches*rows*s.v),alpha(batches*rows),beta(alpha.size());
    std::vector<T> si(batches*cache_stride),dout(v.size()),ds(si.size());
    for (std::size_t i=0;i<q.size();++i) {
        q[i]=T(.13*std::sin(double(i)+.7)); k[i]=T(.3*std::cos(double(i)+.2)/std::sqrt(double(s.k)));
    }
    for (std::size_t i=0;i<v.size();++i) { v[i]=T(.2*std::cos(double(i)+.4)); dout[i]=T(.07*std::sin(double(i)+.8)); }
    for (std::size_t i=0;i<alpha.size();++i) {
        alpha[i]=(i%17==0)?T(0):(i%19==0?T(1e-30):(i%13==0?T(1):T(.98)));
        beta[i]=(i%11==0)?T(0):(i%7==0?T(1):T(.6));
    }
    for (std::size_t i=0;i<si.size();++i) { si[i]=T(.04*std::sin(double(i)+.1)); ds[i]=T(.05*std::cos(double(i)+.5)); }
    const wy::Inputs<T> in{q.data(),k.data(),v.data(),alpha.data(),beta.data()};
    std::vector<T> reference(batches*work_stride,nan),actual(batches*work_stride+16,guard);
    std::vector<T> out0(v.size(),nan),out1(v.size(),nan),end0(si.size(),guard),end1(si.size(),guard);
    T* work=actual.data()+16;
    for (std::size_t b=0;b<batches;++b) {
        const wy::Inputs<T> sample{in.q+b*rows*s.k,in.k+b*rows*s.k,in.v+b*rows*s.v,in.alpha+b*rows,in.beta+b*rows};
        wy::forward(s,sample,si.data()+b*cache_stride,reference.data()+b*work_stride,
                    out0.data()+b*rows*s.v,end0.data()+b*cache_stride,training);
        std::fill_n(work+b*work_stride,a.total,nan);
    }
    launch_local<0>(wy::matrix_jobs(s),s,in,work,batches,work_stride);
    launch_local<1>(wy::solve_jobs(s),s,in,work,batches,work_stride);
    launch(test.grid,[&](){ forward_state_kernel(s,in,work,si.data(),end1.data(),test.tile,batches,work_stride,cache_stride); });
    launch_local<2>(wy::output_jobs(s),s,in,work,batches,work_stride,out1.data());
    compare(out1,out0,"WY readout"); compare(end1,end0,"WY final state plus cache padding");
    if (training) {
        std::vector<T> q0(q.size(),nan),k0(k.size(),nan),v0(v.size(),nan),a0(alpha.size(),nan),b0(beta.size(),nan),i0(si.size(),guard);
        std::vector<T> q1(q.size(),nan),k1(k.size(),nan),v1(v.size(),nan),a1(alpha.size(),nan),b1(beta.size(),nan),i1(si.size(),guard);
        const wy::Gradients<T> g0{q0.data(),k0.data(),v0.data(),a0.data(),b0.data()};
        const wy::Gradients<T> g1{q1.data(),k1.data(),v1.data(),a1.data(),b1.data()};
        for (std::size_t b=0;b<batches;++b) {
            const wy::Inputs<T> sample{in.q+b*rows*s.k,in.k+b*rows*s.k,in.v+b*rows*s.v,in.alpha+b*rows,in.beta+b*rows};
            const wy::Gradients<T> gradients{g0.dq+b*rows*s.k,g0.dk+b*rows*s.k,g0.dv+b*rows*s.v,g0.dalpha+b*rows,g0.dbeta+b*rows};
            wy::backward(s,sample,reference.data()+b*work_stride,dout.data()+b*rows*s.v,ds.data()+b*cache_stride,
                         gradients,i0.data()+b*cache_stride);
        }
        launch(test.grid,[&](){ backward_state_kernel(s,in,work,dout.data(),ds.data(),i1.data(),test.tile,batches,work_stride,cache_stride,cooperative); });
        launch_local<3>(wy::matrix_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        launch_local<4>(wy::state_product_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        launch_local<5>(wy::matrix_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        launch_local<6>(wy::local_gradient_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        launch_local<7>(wy::product_vjp_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        launch_local<8>(rows,s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout.data(),g1);
        const auto compare_gradient=cooperative?compare_roundoff<T>:compare<T>;
        compare_gradient(q1,q0,"WY dq"); compare_gradient(k1,k0,"WY dk"); compare_gradient(v1,v0,"WY dv");
        compare_gradient(a1,a0,"WY dalpha"); compare_gradient(b1,b0,"WY dbeta"); compare_gradient(i1,i0,"WY dinitial plus cache padding");
    }
    for (std::size_t i=0;i<16;++i) {
        if (actual[i]!=guard) throw std::runtime_error("WY leading workspace guard changed");
        for (std::size_t b=0;b<batches;++b)
            if (work[b*work_stride+a.total+i]!=guard) throw std::runtime_error("WY per-sample workspace guard changed");
    }
}

template<class T> void check_recurrent(const Case& test,bool training,bool null_cache=false) {
    Config c; c.heads=int(test.h); c.key_dim=int(test.k); c.value_dim=int(test.v);
    const auto n=test.n,batches=test.batches,qn=c.q_width(),vn=c.v_width();
    const StateLayout state(c); const WorkspaceLayout a(c,n,training,0,batches);
    const auto rows=batches*n,sn=qn*c.value_dim;
    const T nan=std::numeric_limits<T>::quiet_NaN(),guard=T(12345);
    std::vector<T> reference(a.total,nan),actual(a.total+32,guard),si(batches*state.total),dso(si.size());
    std::vector<T> end0(si.size(),guard),end1(si.size(),guard),di0(si.size(),guard),di1(si.size(),guard);
    T* work=actual.data()+16;
    std::fill_n(work,a.total,nan);
    for (std::size_t i=0;i<rows*qn;++i) {
        reference[a.q+i]=T(.2*std::sin(double(i)+.1));
        reference[a.k+i]=T(.3*std::cos(double(i)+.6)/std::sqrt(double(c.key_dim)));
    }
    for (std::size_t i=0;i<rows*vn;++i) reference[a.v+i]=T(.2*std::sin(double(i)+.7));
    for (std::size_t i=0;i<rows*c.heads;++i) {
        reference[a.alpha+i]=(i%13==0)?T(0):(i%17==0?T(1):T(.97));
        reference[a.beta+i]=(i%11==0)?T(0):(i%19==0?T(1):T(.6));
    }
    for (std::size_t i=0;i<si.size();++i) { si[i]=T(.03*std::sin(double(i)+.1)); dso[i]=T(.04*std::cos(double(i)+.3)); }
    std::copy(reference.begin(),reference.end(),work);
    const T* initial=null_cache?nullptr:si.data();
    for (std::size_t j=0;j<gdn::forward_jobs(4,c,n,batches);++j)
        gdn::forward_job<T>(4,j,c,n,nullptr,nullptr,initial,reference.data(),nullptr,end0.data(),training,0,batches);
    launch(test.grid,[&](){ recurrence_forward_kernel(c,n,initial,work,end1.data(),training,batches); });
    compare(end1,end0,"recurrent final state plus cache padding");
    compare(std::vector<T>(work+a.readout,work+a.readout+rows*vn),
            std::vector<T>(reference.begin()+a.readout,reference.begin()+a.readout+rows*vn),"recurrent readout");
    if (training) {
        compare(std::vector<T>(work+a.states,work+a.states+batches*(n+1)*sn),
                std::vector<T>(reference.begin()+a.states,reference.begin()+a.states+batches*(n+1)*sn),"recurrent state tape");
        compare(std::vector<T>(work+a.error,work+a.error+rows*vn),
                std::vector<T>(reference.begin()+a.error,reference.begin()+a.error+rows*vn),"recurrent error tape");
        for (std::size_t i=0;i<rows*vn;++i) work[a.d_readout+i]=reference[a.d_readout+i]=T(.05*std::cos(double(i)+.8));
        const T* final_grad=null_cache?nullptr:dso.data();
        for (std::size_t j=0;j<gdn::backward_jobs(2,c,n,batches);++j)
            gdn::backward_job<T>(2,j,c,n,nullptr,nullptr,initial,reference.data(),nullptr,final_grad,nullptr,di0.data(),nullptr,0,batches);
        launch(test.grid,[&](){ recurrence_backward_kernel(c,n,work,final_grad,di1.data(),batches); });
        compare_roundoff(di1,di0,"recurrent dinitial plus cache padding");
        for (const auto& region:std::array<std::pair<std::size_t,std::size_t>,5>{{{a.d_q,rows*qn},{a.d_k,rows*qn},{a.d_v,rows*vn},{a.d_beta,rows*c.heads},{a.d_alpha,rows*c.heads}}})
            compare_roundoff(std::vector<T>(work+region.first,work+region.first+region.second),
                    std::vector<T>(reference.begin()+region.first,reference.begin()+region.first+region.second),"recurrent gradients");
        // Cooperative dalpha reduces K rows; other scalar/vectorized adjoint
        // expressions can differ in contraction. The 64-epsilon check above
        // allows only FP roundoff while the forward/tape checks remain exact.
    }
    for (std::size_t i=0;i<16;++i)
        if (actual[i]!=guard || actual[a.total+16+i]!=guard) throw std::runtime_error("recurrent workspace guard changed");
}

template<class T> void check_rows(std::size_t rows,std::size_t width) {
    const auto src_stride=width+13,dst_stride=width+31;
    std::vector<T> src(rows*src_stride),dst(rows*dst_stride,T(-12345)),expected(dst);
    for (std::size_t i=0;i<src.size();++i) src[i]=T(i);
    for (std::size_t row=0;row<rows;++row)
        std::copy_n(src.data()+row*src_stride,width,expected.data()+row*dst_stride);
    // Reverse independent logical execution; include enough elements to take
    // multiple grid strides and leave both source/destination padding intact.
    blockDim.x=128; gridDim.x=3;
    for (unsigned block=0;block<3;++block) for (unsigned stop=128;stop;--stop) {
        blockIdx.x=block; threadIdx.x=stop-1;
        copy_rows_kernel(dst.data(),dst_stride,src.data(),src_stride,width,rows);
    }
    compare(dst,expected,"pitched row copy");
}

void check_tile_capacity() {
    const wy::Shape shape(33,2,129,65,64);
    const auto rows=shape.k+shape.c;
    std::size_t checks=0;
    for (std::size_t scalar_bytes:{4,8}) for (int tile:{1,2,4,8,16,32}) {
        const auto exact=rows*scalar_bytes*std::size_t(tile);
        if (value_tile(shape,exact,scalar_bytes,tile)!=tile ||
            value_tile(shape,exact,scalar_bytes)!=tile)
            throw std::runtime_error("incorrect WY tile capacity selection");
        bool threw=false;
        try { value_tile(shape,exact-1,scalar_bytes,tile); }
        catch(const std::invalid_argument&) { threw=true; }
        if (!threw) throw std::runtime_error("oversize forced WY tile accepted");
        if (tile>1 && value_tile(shape,exact-1,scalar_bytes)!=tile/2)
            throw std::runtime_error("automatic WY tile did not preserve capacity fallback");
        ++checks;
    }
    for (int bad:{-1,3,64}) {
        bool threw=false;
        try { value_tile(shape,48*1024,4,bad); }
        catch(const std::invalid_argument&) { threw=true; }
        if (!threw) throw std::runtime_error("invalid WY tile accepted");
        ++checks;
    }
    for (std::size_t bytes:{0,4}) {
        bool threw=false;
        try { value_tile(shape,bytes?rows*bytes-1:48*1024,bytes); }
        catch(const std::invalid_argument&) { threw=true; }
        if (!threw) throw std::runtime_error("invalid WY capacity accepted");
        ++checks;
    }
    bool overflow=false;
    try { value_tile(wy::Shape(0,1,std::numeric_limits<std::size_t>::max(),1,1),48*1024,4); }
    catch(const std::overflow_error&) { overflow=true; }
    if (!overflow) throw std::runtime_error("WY state shape overflow accepted");
    std::cout<<"Actual CUDA WY tile selector: "<<checks+1<<" capacity/validation cases.\n";
}

int main() {
    check_tile_capacity();
    std::vector<Case> cases{
        {0,2,3,5,4,8,1}, {1,2,3,5,4,8,1}, {7,2,5,11,4,8,2},
        {33,2,64,96,32,32,1}, {65,1,129,65,64,16,2}, {129,2,7,17,32,1,2},
        {0,2,3,5,4,8,2,3}, {1,2,3,5,4,8,3,16}, {7,2,5,11,4,8,2,3}, {33,2,7,17,32,8,3,3}
    };
    // Every selectable boundary tile, including column tails and shared batch strides.
    for (int tile:{1,2,4,8,16,32}) cases.push_back({7,2,5,11,4,tile,2,3});
    for (const auto& c:cases) for (bool training:{false,true}) { check_wy<float>(c,training); check_wy<double>(c,training); }
    const auto wy_compared=compared;
    std::cout<<"Actual CUDA WY local/boundary bodies: "<<4*cases.size()<<" cases, "<<wy_compared
             <<" FP32/FP64 values exactly match host WY math; B=1/3/16, training/inference.\n";
    // Real lane shuffles and per-warp barriers exercise the integrated optional
    // solve under the same existing 64-epsilon reduction allowance.
    for (const auto& c:cases) check_wy<float>(c,true,true);
    std::cout<<"Integrated cooperative WY solve: "<<cases.size()<<" FP32 cases, existing 64-epsilon budget.\n";
    const auto recurrent_start=compared;
    const std::array<Case,9> recurrent{{
        {0,2,3,5,0,0,1}, {1,2,3,5,0,0,1}, {7,2,5,11,0,0,2},
        {0,2,3,5,0,0,2,3}, {1,2,3,5,0,0,3,16}, {7,2,5,11,0,0,2,3},
        {33,2,7,17,0,0,3,3}, {2,1,129,7,0,0,1,3}, {2,1,5,129,0,0,1,3}
    }};
    for (const auto& c:recurrent) for (bool training:{false,true}) {
        check_recurrent<float>(c,training); check_recurrent<double>(c,training);
        check_recurrent<float>(c,training,true); check_recurrent<double>(c,training,true);
    }
    std::cout<<"Actual CUDA recurrent bodies: "<<8*recurrent.size()<<" cases, "<<compared-recurrent_start
             <<" FP32/FP64 values checked (adjoints allow 64 eps*(.001+abs(ref))); B=1/3/16, null/nonzero cache.\n"
             <<"Maximum observed adjoint scaled error="<<recurrent_max_scaled_error<<" eps*(.001+abs(ref)).\n";
    for (std::size_t rows:{0,1,3,16}) for (std::size_t width:{0,1,33,2057}) {
        check_rows<float>(rows,width); check_rows<double>(rows,width);
    }
    std::cout<<"Actual oversized-pitch copy kernel body: 32 padded-view cases exactly match host copy.\n";
    std::cout<<"CUDA compilation, GPU floating point, inter-CTA concurrency, streams and performance are NOT tested.\n";
}
