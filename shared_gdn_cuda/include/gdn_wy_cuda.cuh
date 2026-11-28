#pragma once

// Chunk-WY dispatch: strict FP32/FP64 by default, optional direct BF16 or
// compensated BF16x6 WMMA. State/adjoints/solve/decay remain FP32 (or
// FP64 reference); no inverse or per-token KxV state history is introduced.
// Only the bounded state/adjoint pass is sequential across chunk boundaries.
#include "gdn_wy_math.hpp"
#include "gdn_cuda_compute.cuh"
#include "gdn_wy_tensor.cuh"
#include "gdn_wy_backward_tensor.cuh"
#include "gdn_wy_boundary_tensor.cuh"
#include "gdn_wy_cooperative.cuh"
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
    std::size_t jobs,wy::Shape s,wy::Inputs<T> all_in,T* all_work,
    T* all_output,const T* all_dout,wy::Gradients<T> all_grads,
    std::size_t batches,std::size_t work_stride) {
    const std::size_t rows=s.n*s.h;
    for (std::size_t global=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         global<jobs*batches;global+=std::size_t(blockDim.x)*gridDim.x) {
        const std::size_t sample=batches==1?0:global/jobs,job=batches==1?global:global%jobs;
        const std::size_t qoff=sample*rows*s.k,voff=sample*rows*s.v,hoff=sample*rows;
        const wy::Inputs<T> in{all_in.q?all_in.q+qoff:nullptr,all_in.k?all_in.k+qoff:nullptr,
            all_in.v?all_in.v+voff:nullptr,all_in.alpha?all_in.alpha+hoff:nullptr,
            all_in.beta?all_in.beta+hoff:nullptr};
        T* work=all_work+sample*work_stride;
        T* output=all_output?all_output+voff:nullptr;
        const T* dout=all_dout?all_dout+voff:nullptr;
        const wy::Gradients<T> grads{all_grads.dq?all_grads.dq+qoff:nullptr,
            all_grads.dk?all_grads.dk+qoff:nullptr,all_grads.dv?all_grads.dv+voff:nullptr,
            all_grads.dalpha?all_grads.dalpha+hoff:nullptr,all_grads.dbeta?all_grads.dbeta+hoff:nullptr};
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
    const wy::Shape& s,const wy::Inputs<T>& in,T* work,std::size_t batches,std::size_t work_stride,
    T* output=nullptr,const T* dout=nullptr,const wy::Gradients<T>& grads={}) {
    if (!jobs || !batches) return;
    local_stage<Stage,T><<<blocks(jobs*batches),128,0,stream>>>(jobs,s,in,work,output,dout,grads,batches,work_stride);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY local stage");
}

// One CTA per sample/head/value tile advances chunk boundaries, not individual token
// recurrences. CxV U and KxV S operations are cooperatively distributed over
// all threads; both the live state and the current U tile stay in shared memory.
template<class T> __global__ void forward_state_kernel(wy::Shape s,
    wy::Inputs<T> all_in,T* all_work,const T* all_initial,T* all_final,int tile,
    std::size_t batches,std::size_t work_stride,std::size_t state_stride) {
    extern __shared__ double storage[];
    T* live=reinterpret_cast<T*>(storage);
    T* residual=live+s.k*std::size_t(tile);
    const wy::Layout a(s,false);
    const std::size_t nv=(s.v+std::size_t(tile)-1)/std::size_t(tile);
    const std::size_t rows=s.n*s.h;
    for (std::size_t part=blockIdx.x;part<batches*s.h*nv;part+=gridDim.x) {
        const std::size_t sample=part/(s.h*nv),h=(part/nv)%s.h,vstart=(part%nv)*std::size_t(tile);
        const wy::Inputs<T> in{all_in.q?all_in.q+sample*rows*s.k:nullptr,
            all_in.k?all_in.k+sample*rows*s.k:nullptr,all_in.v?all_in.v+sample*rows*s.v:nullptr,
            all_in.alpha?all_in.alpha+sample*rows:nullptr,all_in.beta?all_in.beta+sample*rows:nullptr};
        T* work=all_work+sample*work_stride;
        const T* initial=all_initial?all_initial+sample*state_stride:nullptr;
        T* final_state=all_final?all_final+sample*state_stride:nullptr;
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
    wy::Inputs<T> all_in,T* all_work,const T* all_dout,const T* all_dfinal,T* all_dinitial,int tile,
    std::size_t batches,std::size_t work_stride,std::size_t state_stride,bool parallel_solve=false) {
    extern __shared__ double storage[];
    T* live=reinterpret_cast<T*>(storage);
    T* rhs=live+s.k*std::size_t(tile);
    const wy::Layout a(s,true);
    const std::size_t nv=(s.v+std::size_t(tile)-1)/std::size_t(tile);
    const std::size_t rows=s.n*s.h;
    for (std::size_t part=blockIdx.x;part<batches*s.h*nv;part+=gridDim.x) {
        const std::size_t sample=part/(s.h*nv),h=(part/nv)%s.h,vstart=(part%nv)*std::size_t(tile);
        const wy::Inputs<T> in{all_in.q?all_in.q+sample*rows*s.k:nullptr,
            all_in.k?all_in.k+sample*rows*s.k:nullptr,all_in.v?all_in.v+sample*rows*s.v:nullptr,
            all_in.alpha?all_in.alpha+sample*rows:nullptr,all_in.beta?all_in.beta+sample*rows:nullptr};
        T* work=all_work+sample*work_stride;
        const T* dout=all_dout?all_dout+sample*rows*s.v:nullptr;
        const T* dfinal=all_dfinal?all_dfinal+sample*state_stride:nullptr;
        T* dinitial=all_dinitial?all_dinitial+sample*state_stride:nullptr;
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
            if (parallel_solve) {
                wy_cooperative::backward_solve(s,work,rhs,b,h,length,tile,
                    (s.v-vstart<std::size_t(tile)?s.v-vstart:std::size_t(tile)));
                for (std::size_t at=threadIdx.x;at<length*std::size_t(tile);at+=blockDim.x) {
                    const auto i=at/std::size_t(tile),j=at%std::size_t(tile),vj=vstart+j;
                    if (vj<s.v) work[a.r+s.row(b,h,i)*s.v+vj]=rhs[at];
                }
            } else {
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

inline int value_tile(const wy::Shape& s,std::size_t max_shared,std::size_t scalar_bytes,int requested=0) {
    if (s.k>std::numeric_limits<std::size_t>::max()-s.c)
        throw std::overflow_error("WY shared-state dimensions overflow");
    if (!scalar_bytes) throw std::invalid_argument("WY scalar size must be positive");
    const std::size_t rows=s.k+s.c;
    if (requested) {
        if (requested!=1 && requested!=2 && requested!=4 && requested!=8 && requested!=16 && requested!=32)
            throw std::invalid_argument("WY value tile must be 0, 1, 2, 4, 8, 16 or 32");
        if (rows>max_shared/scalar_bytes/std::size_t(requested))
            throw std::invalid_argument("requested WY value tile exceeds shared-memory capacity");
        return requested;
    }
    for (int tile=32;tile;tile/=2)
        if (rows<=max_shared/scalar_bytes/std::size_t(tile)) return tile;
    throw std::invalid_argument("WY needs at least one K+C state column in shared memory");
}

template<class T> inline void forward(cudaStream_t stream,const Config& c,std::size_t n,int microchunk,
    const T* q,const T* k,const T* v,const T* alpha,const T* beta,const T* initial,
    T* work,T* output,T* final_state,bool training,std::size_t max_shared,std::size_t batches=1,bool tensor_core=false,
    int requested_value_tile=0,int tensor_warps=1,bool tensor_boundary=false,
    bool direct_local=false,bool direct_core=false) {
    if (!batches) return;
    const auto s=shape(c,n,microchunk);
    const std::size_t work_stride=wy::Layout(s,training).total,state_stride=StateLayout(c).total;
    const wy::Inputs<T> in{q,k,v,alpha,beta};
    const std::size_t pairs=wy::matrix_jobs(s);
    // Check the selected boundary implementation before any kernel mutates work.
    // Its WMMA tile is fixed at 16 columns; the SIMT tile is an independent knob.
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_boundary && wy_boundary_tensor::shared_bytes(s,tensor_warps,direct_core)>max_shared)
            throw std::invalid_argument("boundary Tensor Core tile exceeds shared-memory capacity");
    }
    const int tile=tensor_boundary && std::is_same<T,float>::value?16:
        value_tile(s,max_shared,sizeof(T),requested_value_tile);
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_core) wy_tensor::local<0>(stream,s,in,work,batches,work_stride,nullptr,nullptr,tensor_warps,direct_local);
        else local<0>(stream,pairs,s,in,work,batches,work_stride);
    } else local<0>(stream,pairs,s,in,work,batches,work_stride);
    local<1>(stream,wy::solve_jobs(s),s,in,work,batches,work_stride);
    bool boundary_done=false;
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_boundary) {
            wy_boundary_tensor::forward(stream,s,in,work,initial,final_state,batches,work_stride,state_stride,max_shared,tensor_warps,direct_core);
            boundary_done=true;
        }
    }
    if (!boundary_done) {
        const std::size_t bytes=(s.k+s.c)*std::size_t(tile)*sizeof(T);
        if (bytes>48*1024)
            cuda_compute::cuda_check(cudaFuncSetAttribute(forward_state_kernel<T>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),"opt in WY forward shared memory");
        const unsigned grid=unsigned(std::min<std::size_t>(65535,batches*s.h*((s.v+tile-1)/tile)));
        forward_state_kernel<T><<<grid,128,bytes,stream>>>(s,in,work,initial,final_state,tile,batches,work_stride,state_stride);
        cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY boundary forward");
    }
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_core) wy_tensor::local<2>(stream,s,in,work,batches,work_stride,output,nullptr,tensor_warps,direct_local);
        else local<2>(stream,wy::output_jobs(s),s,in,work,batches,work_stride,output);
    } else local<2>(stream,wy::output_jobs(s),s,in,work,batches,work_stride,output);
}

template<class T> inline void backward(cudaStream_t stream,const Config& c,std::size_t n,int microchunk,
    const T* q,const T* k,const T* v,const T* alpha,const T* beta,T* work,const T* dout,
    const T* dfinal,T* dq,T* dk,T* dv,T* dalpha,T* dbeta,T* dinitial,std::size_t max_shared,std::size_t batches=1,bool tensor_core=false,
    int requested_value_tile=0,int tensor_warps=1,bool tensor_gradients=false,
    bool tensor_boundary=false,bool parallel_solve=false,bool direct_local=false,bool direct_core=false) {
    if (!batches) return;
    const auto s=shape(c,n,microchunk);
    const std::size_t work_stride=wy::Layout(s,true).total,state_stride=StateLayout(c).total;
    const wy::Inputs<T> in{q,k,v,alpha,beta};
    const wy::Gradients<T> grads{dq,dk,dv,dalpha,dbeta};
    // Check the selected boundary implementation before any kernel mutates work.
    // Its WMMA tile is fixed at 16 columns; the SIMT tile is an independent knob.
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_boundary && wy_boundary_tensor::shared_bytes(s,tensor_warps,direct_core)>max_shared)
            throw std::invalid_argument("boundary Tensor Core tile exceeds shared-memory capacity");
    }
    const int tile=tensor_boundary && std::is_same<T,float>::value?16:
        value_tile(s,max_shared,sizeof(T),requested_value_tile);
    bool boundary_done=false;
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_boundary) {
            wy_boundary_tensor::backward(stream,s,in,work,dout,dfinal,dinitial,batches,work_stride,state_stride,max_shared,tensor_warps,direct_core);
            boundary_done=true;
        }
    }
    if (!boundary_done) {
        const std::size_t bytes=(s.k+s.c)*std::size_t(tile)*sizeof(T);
        if (bytes>48*1024)
            cuda_compute::cuda_check(cudaFuncSetAttribute(backward_state_kernel<T>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),"opt in WY backward shared memory");
        const unsigned grid=unsigned(std::min<std::size_t>(65535,batches*s.h*((s.v+tile-1)/tile)));
        backward_state_kernel<T><<<grid,128,bytes,stream>>>(s,in,work,dout,dfinal,dinitial,tile,batches,work_stride,state_stride,parallel_solve);
        cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY boundary backward");
    }
    const std::size_t pairs=wy::matrix_jobs(s);
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_core) wy_tensor::local<3>(stream,s,in,work,batches,work_stride,nullptr,dout,tensor_warps,direct_local);
        else local<3>(stream,pairs,s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    } else local<3>(stream,pairs,s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_gradients) wy_backward_tensor::state_products(stream,s,in,work,dout,grads,batches,work_stride,tensor_warps,direct_core);
        else local<4>(stream,wy::state_product_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    } else local<4>(stream,wy::state_product_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    local<5>(stream,pairs,s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    if constexpr (std::is_same<T,float>::value) {
        if (tensor_gradients) wy_backward_tensor::local_gradients(stream,s,in,work,dout,grads,batches,work_stride,tensor_warps,direct_core);
        else local<6>(stream,wy::local_gradient_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    } else local<6>(stream,wy::local_gradient_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    local<7>(stream,wy::product_vjp_jobs(s),s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
    local<8>(stream,n*s.h,s,in,work,batches,work_stride,static_cast<T*>(nullptr),dout,grads);
}

} } // namespace gdn::wy_cuda
