#pragma once

// Strict FP32/FP64 chunk-WY dispatch. These kernels never request TF32, cast
// intermediates to a reduced dtype, invert a full triangular matrix, or retain
// the per-token KxV states. The dense matrix phases run across all ready chunks;
// only the bounded state/adjoint pass is sequential across chunk boundaries.
#include "gdn_wy_math.hpp"
#include "gdn_cuda_compute.cuh"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gdn { namespace wy_cuda {

inline wy::Shape shape(const Config& c,std::size_t n,int microchunk) {
    return wy::Shape{n,std::size_t(c.heads),std::size_t(c.key_dim),
                     std::size_t(c.value_dim),std::size_t(microchunk)};
}
inline unsigned blocks(std::size_t jobs,unsigned threads=128) {
    return unsigned(std::min<std::size_t>(65535,(jobs+threads-1)/threads));
}

// Each stage has independent deterministic owners. Kernel boundaries provide
// the global dependencies; no global spin barrier or atomic gradient reduction.
template<int Stage,class T> __global__ void local_stage(
    std::size_t jobs,wy::Shape s,wy::Inputs<T> in,T* work,
    T* output,const T* dout,wy::Gradients<T> grads) {
    for (std::size_t job=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         job<jobs;job+=std::size_t(blockDim.x)*gridDim.x) {
        if constexpr (Stage==0) wy::prepare_matrix_job(job,s,in,work,false);
        else if constexpr (Stage==1) wy::solve_feature_job(job,s,in,work,false);
        else if constexpr (Stage==2) wy::output_job(job,s,in,work,output,false);
        else if constexpr (Stage==3) wy::pair_dot_job(job,s,in,work,dout);
        else if constexpr (Stage==4) wy::state_product_job(job,s,in,work,dout,grads);
        else if constexpr (Stage==5) wy::decay_partial_job(job,s,in,work,grads);
        else if constexpr (Stage==6) wy::local_gradient_job(job,s,in,work,grads);
        else if constexpr (Stage==7) wy::product_vjp_job(job,s,in,work);
        else if constexpr (Stage==8) wy::alpha_reduce_job(job,s,in,work,grads);
    }
}

template<int Stage,class T> inline void local(cudaStream_t stream,std::size_t jobs,
    const wy::Shape& s,const wy::Inputs<T>& in,T* work,T* output=nullptr,
    const T* dout=nullptr,const wy::Gradients<T>& grads={}) {
    if (!jobs) return;
    local_stage<Stage,T><<<blocks(jobs),128,0,stream>>>(jobs,s,in,work,output,dout,grads);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY local stage");
}

// One CTA per head/value tile advances chunk boundaries, not individual token
// recurrences. CxV U and KxV S operations are cooperatively distributed over
// all threads; both the live state and the current U tile stay in shared memory.
template<class T> __global__ void forward_state_kernel(wy::Shape s,
    wy::Inputs<T> in,T* work,const T* initial,T* final_state,int tile) {
    extern __shared__ double storage[];
    T* live=reinterpret_cast<T*>(storage);
    T* residual=live+s.k*std::size_t(tile);
    const wy::Layout a(s,false);
    const std::size_t nv=(s.v+std::size_t(tile)-1)/std::size_t(tile);
    for (std::size_t part=blockIdx.x;part<s.h*nv;part+=gridDim.x) {
        const std::size_t h=part/nv,vstart=(part%nv)*std::size_t(tile);
        for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
            const std::size_t ki=at/std::size_t(tile),vj=vstart+at%std::size_t(tile);
            const T value=vj<s.v && initial?initial[s.state(0,h,ki,vj)]:T(0);
            live[at]=value;
            if (vj<s.v) work[a.states+s.state(0,h,ki,vj)]=value;
        }
        __syncthreads();
        for (std::size_t b=0;b<s.blocks();++b) {
            const std::size_t length=s.length(b);
            for (std::size_t at=threadIdx.x;at<length*std::size_t(tile);at+=blockDim.x) {
                const std::size_t i=at/std::size_t(tile),j=at%std::size_t(tile),vj=vstart+j;
                const std::size_t row=s.row(b,h,i);
                T value=T(0);
                if (vj<s.v) {
                    value=work[a.u+row*s.v+vj];
                    for (std::size_t ki=0;ki<s.k;++ki)
                        value-=work[a.w+row*s.k+ki]*live[ki*std::size_t(tile)+j];
                    work[a.u+row*s.v+vj]=value;
                }
                residual[at]=value;
            }
            __syncthreads();
            const T decay=work[a.prefix+s.row(b,h,length-1)];
            for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
                const std::size_t ki=at/std::size_t(tile),j=at%std::size_t(tile),vj=vstart+j;
                if (vj<s.v) {
                    T value=decay*live[at];
                    for (std::size_t i=0;i<length;++i)
                        value+=work[a.decay+s.matrix(b,h,length-1,i)]*
                               in.k[s.row(b,h,i)*s.k+ki]*residual[i*std::size_t(tile)+j];
                    live[at]=value;
                    work[a.states+s.state(b+1,h,ki,vj)]=value;
                }
            }
            __syncthreads();
        }
        if (final_state)
            for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
                const std::size_t ki=at/std::size_t(tile),vj=vstart+at%std::size_t(tile);
                if (vj<s.v) final_state[s.state(0,h,ki,vj)]=live[at];
            }
        __syncthreads();
    }
}

// Reverse boundary propagation plus the transposed unit-triangular solve.
// Only boundary dS is saved. Every value column has an independent solve; its
// result R is subsequently used by parallel, local analytic q/k/v/gate VJPs.
template<class T> __global__ void backward_state_kernel(wy::Shape s,
    wy::Inputs<T> in,T* work,const T* dout,const T* dfinal,T* dinitial,int tile) {
    extern __shared__ double storage[];
    T* live=reinterpret_cast<T*>(storage);
    T* rhs=live+s.k*std::size_t(tile);
    const wy::Layout a(s,true);
    const std::size_t nv=(s.v+std::size_t(tile)-1)/std::size_t(tile);
    for (std::size_t part=blockIdx.x;part<s.h*nv;part+=gridDim.x) {
        const std::size_t h=part/nv,vstart=(part%nv)*std::size_t(tile);
        for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
            const std::size_t ki=at/std::size_t(tile),vj=vstart+at%std::size_t(tile);
            const T value=vj<s.v && dfinal?dfinal[s.state(0,h,ki,vj)]:T(0);
            live[at]=value;
            if (vj<s.v) work[a.d_states+s.state(s.blocks(),h,ki,vj)]=value;
        }
        __syncthreads();
        for (std::size_t end=s.blocks();end>0;--end) {
            const std::size_t b=end-1,length=s.length(b);
            for (std::size_t at=threadIdx.x;at<length*std::size_t(tile);at+=blockDim.x) {
                const std::size_t i=at/std::size_t(tile),j=at%std::size_t(tile),vj=vstart+j;
                T value=T(0);
                if (vj<s.v) {
                    for (std::size_t ki=0;ki<s.k;++ki)
                        value+=in.k[s.row(b,h,i)*s.k+ki]*live[ki*std::size_t(tile)+j];
                    value*=work[a.decay+s.matrix(b,h,length-1,i)];
                    for (std::size_t r=i;r<length;++r) {
                        const std::size_t index=s.matrix(b,h,r,i);
                        value+=work[a.decay+index]*work[a.qk+index]*dout[s.row(b,h,r)*s.v+vj];
                    }
                }
                rhs[at]=value;
            }
            __syncthreads();
            // A thread owns one full triangular solve column. Distinct columns
            // never read each other's partially solved values.
            for (std::size_t j=threadIdx.x;j<std::size_t(tile);j+=blockDim.x) {
                const std::size_t vj=vstart+j;
                if (vj<s.v) for (std::size_t stop=length;stop>0;--stop) {
                    const std::size_t i=stop-1;
                    T value=rhs[i*std::size_t(tile)+j];
                    for (std::size_t r=i+1;r<length;++r)
                        value-=work[a.lower+s.matrix(b,h,r,i)]*rhs[r*std::size_t(tile)+j];
                    rhs[i*std::size_t(tile)+j]=value;
                    work[a.r+s.row(b,h,i)*s.v+vj]=value;
                }
            }
            __syncthreads();
            const T decay=work[a.prefix+s.row(b,h,length-1)];
            for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
                const std::size_t ki=at/std::size_t(tile),j=at%std::size_t(tile),vj=vstart+j;
                if (vj<s.v) {
                    T value=decay*live[at];
                    for (std::size_t i=0;i<length;++i) {
                        const std::size_t row=s.row(b,h,i);
                        value+=work[a.prefix+row]*(in.q[row*s.k+ki]*dout[row*s.v+vj]-
                            in.beta[row]*in.k[row*s.k+ki]*rhs[i*std::size_t(tile)+j]);
                    }
                    live[at]=value;
                    work[a.d_states+s.state(b,h,ki,vj)]=value;
                }
            }
            __syncthreads();
        }
        if (dinitial)
            for (std::size_t at=threadIdx.x;at<s.k*std::size_t(tile);at+=blockDim.x) {
                const std::size_t ki=at/std::size_t(tile),vj=vstart+at%std::size_t(tile);
                if (vj<s.v) dinitial[s.state(0,h,ki,vj)]=live[at];
            }
        __syncthreads();
    }
}

inline int value_tile(const wy::Shape& s,std::size_t max_shared,std::size_t scalar_bytes) {
    if (s.k>std::numeric_limits<std::size_t>::max()-s.c)
        throw std::overflow_error("WY shared-state dimensions overflow");
    const std::size_t rows=s.k+s.c;
    for (int tile=32;tile;tile/=2)
        if (rows<=max_shared/(scalar_bytes*std::size_t(tile))) return tile;
    throw std::invalid_argument("WY needs at least one K+C state column in shared memory");
}

template<class T> inline void forward(cudaStream_t stream,const Config& c,std::size_t n,int microchunk,
    const T* q,const T* k,const T* v,const T* alpha,const T* beta,const T* initial,
    T* work,T* output,T* final_state,bool training,std::size_t max_shared) {
    (void)training; // common WY offsets do not change between forward/training
    const auto s=shape(c,n,microchunk);
    const wy::Inputs<T> in{q,k,v,alpha,beta};
    const std::size_t pairs=wy::matrix_jobs(s);
    local<0>(stream,pairs,s,in,work);
    local<1>(stream,wy::solve_jobs(s),s,in,work);
    const int tile=value_tile(s,max_shared,sizeof(T));
    const std::size_t bytes=(s.k+s.c)*std::size_t(tile)*sizeof(T);
    if (bytes>48*1024)
        cuda_compute::cuda_check(cudaFuncSetAttribute(forward_state_kernel<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),"opt in WY forward shared memory");
    const unsigned grid=unsigned(std::min<std::size_t>(65535,s.h*((s.v+tile-1)/tile)));
    forward_state_kernel<T><<<grid,128,bytes,stream>>>(s,in,work,initial,final_state,tile);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY boundary forward");
    local<2>(stream,wy::output_jobs(s),s,in,work,output);
}

template<class T> inline void backward(cudaStream_t stream,const Config& c,std::size_t n,int microchunk,
    const T* q,const T* k,const T* v,const T* alpha,const T* beta,T* work,const T* dout,
    const T* dfinal,T* dq,T* dk,T* dv,T* dalpha,T* dbeta,T* dinitial,std::size_t max_shared) {
    const auto s=shape(c,n,microchunk);
    const wy::Inputs<T> in{q,k,v,alpha,beta};
    const wy::Gradients<T> grads{dq,dk,dv,dalpha,dbeta};
    const int tile=value_tile(s,max_shared,sizeof(T));
    const std::size_t bytes=(s.k+s.c)*std::size_t(tile)*sizeof(T);
    if (bytes>48*1024)
        cuda_compute::cuda_check(cudaFuncSetAttribute(backward_state_kernel<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),"opt in WY backward shared memory");
    const unsigned grid=unsigned(std::min<std::size_t>(65535,s.h*((s.v+tile-1)/tile)));
    backward_state_kernel<T><<<grid,128,bytes,stream>>>(s,in,work,dout,dfinal,dinitial,tile);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY boundary backward");
    const std::size_t pairs=wy::matrix_jobs(s);
    local<3>(stream,pairs,s,in,work,static_cast<T*>(nullptr),dout,grads);
    local<4>(stream,wy::state_product_jobs(s),s,in,work,static_cast<T*>(nullptr),dout,grads);
    local<5>(stream,pairs,s,in,work,static_cast<T*>(nullptr),dout,grads);
    local<6>(stream,wy::local_gradient_jobs(s),s,in,work,static_cast<T*>(nullptr),dout,grads);
    local<7>(stream,wy::product_vjp_jobs(s),s,in,work,static_cast<T*>(nullptr),dout,grads);
    local<8>(stream,n*s.h,s,in,work,static_cast<T*>(nullptr),dout,grads);
}

} } // namespace gdn::wy_cuda
