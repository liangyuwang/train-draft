#pragma once

// Projection GEMMs have an explicit precision policy independent of storage,
// cache priority and the strict FP32 recurrent/WY core.
#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace gdn { namespace cuda_compute {

inline void cuda_check(cudaError_t status,const char* action) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
inline void blas_check(cublasStatus_t status,const char* action) {
    if (status!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(action)+" (cuBLAS status "+std::to_string(int(status))+")");
}
inline int blas_dimension(std::size_t value) {
    if (value>std::size_t(INT_MAX)) throw std::overflow_error("cuBLAS dimension exceeds int32");
    return int(value);
}
inline void configure(cublasHandle_t handle,cudaStream_t stream) {
    blas_check(cublasSetStream(handle,stream),"cuBLAS set stream");
    blas_check(cublasSetPointerMode(handle,CUBLAS_POINTER_MODE_HOST),"cuBLAS host scalars");
}
inline cublasComputeType_t fp32_compute(MatmulPrecision precision) {
    if (precision==MatmulPrecision::TF32) return CUBLAS_COMPUTE_32F_FAST_TF32;
    if (precision==MatmulPrecision::BF16) return CUBLAS_COMPUTE_32F_FAST_16BF;
    return CUBLAS_COMPUTE_32F_PEDANTIC;
}

template<class T> inline void gemm(cublasHandle_t handle,MatmulPrecision precision,
    cublasOperation_t op_a,cublasOperation_t op_b,int m,int n,int k,
    const T* a,int lda,const T* b,int ldb,T* out,int ldc,T accumulate=T(0)) {
    const T one=T(1);
    if constexpr (std::is_same<T,double>::value) {
        blas_check(cublasDgemm(handle,op_a,op_b,m,n,k,&one,a,lda,b,ldb,&accumulate,out,ldc),"GDN cuBLAS FP64 GEMM");
    } else {
        static_assert(std::is_same<T,float>::value,"GDN GEMM accumulators are FP32/FP64");
        blas_check(cublasGemmEx(handle,op_a,op_b,m,n,k,&one,a,CUDA_R_32F,lda,b,CUDA_R_32F,ldb,
            &accumulate,out,CUDA_R_32F,ldc,fp32_compute(precision),CUBLAS_GEMM_DEFAULT),"GDN cuBLAS FP32-storage GEMM");
    }
}
template<class T> inline void projection(cublasHandle_t handle,MatmulPrecision precision,std::size_t n,
    std::size_t in,std::size_t out,const T* input,const T* weight,T* output) {
    const int nn=blas_dimension(n),ii=blas_dimension(in),oo=blas_dimension(out);
    gemm(handle,precision,CUBLAS_OP_T,CUBLAS_OP_N,oo,nn,ii,weight,ii,input,ii,output,oo);
}
template<class T> inline void input_gradient(cublasHandle_t handle,MatmulPrecision precision,std::size_t n,
    std::size_t in,std::size_t out,const T* weight,const T* dout,T* din,T accumulate=T(0)) {
    const int nn=blas_dimension(n),ii=blas_dimension(in),oo=blas_dimension(out);
    gemm(handle,precision,CUBLAS_OP_N,CUBLAS_OP_N,ii,nn,oo,weight,ii,dout,oo,din,ii,accumulate);
}
template<class T> inline void weight_gradient(cublasHandle_t handle,MatmulPrecision precision,std::size_t n,
    std::size_t in,std::size_t out,const T* input,const T* dout,T* dweight) {
    const int nn=blas_dimension(n),ii=blas_dimension(in),oo=blas_dimension(out);
    gemm(handle,precision,CUBLAS_OP_N,CUBLAS_OP_T,ii,oo,nn,input,ii,dout,oo,dweight,ii,T(1));
}

template<class To,class From> __global__ void operand_cast_kernel(To* dst,const From* src,std::size_t count,bool round_bf16) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(blockDim.x)*gridDim.x) {
        float value=float(src[i]);
        if (round_bf16) value=bf16_round(value);
        dst[i]=To(value);
    }
}
// All mixed scratch is caller-owned FP32 storage; a BF16 packed view occupies
// only its first half. No persistent promoted copy of the shared weight exists.
template<class From> inline const void* mixed_operand(cudaStream_t stream,const From* src,std::size_t count,
    float* temporary,MatmulPrecision precision,bool round_bf16) {
    const unsigned grid=unsigned(std::min<std::size_t>(65535,(count+255)/256));
    if (precision==MatmulPrecision::BF16) {
        if constexpr (std::is_same<From,BFloat16>::value) return src;
        auto* dst=reinterpret_cast<BFloat16*>(temporary);
        operand_cast_kernel<BFloat16,From><<<grid,256,0,stream>>>(dst,src,count,false);
        cuda_check(cudaGetLastError(),"pack BF16 GEMM operand"); return dst;
    }
    if constexpr (std::is_same<From,float>::value) if (!round_bf16) return src;
    operand_cast_kernel<float,From><<<grid,256,0,stream>>>(temporary,src,count,round_bf16);
    cuda_check(cudaGetLastError(),"promote/round mixed GEMM operand"); return temporary;
}
inline void mixed_gemm(cublasHandle_t handle,MatmulPrecision precision,cublasOperation_t op_a,cublasOperation_t op_b,
    int m,int n,int k,const void* a,int lda,const void* b,int ldb,float* out,int ldc,float accumulate=0) {
    const float one=1;
    const auto input_type=precision==MatmulPrecision::BF16?CUDA_R_16BF:CUDA_R_32F;
    const auto compute=precision==MatmulPrecision::BF16?CUBLAS_COMPUTE_32F:fp32_compute(precision);
    // Real BF16 A/B and FP32 C for BF16 storage; every reduction and dW sum
    // stays FP32. The library may select Tensor Cores, verified by profiling.
    blas_check(cublasGemmEx(handle,op_a,op_b,m,n,k,&one,a,input_type,lda,b,input_type,ldb,
        &accumulate,out,CUDA_R_32F,ldc,compute,CUBLAS_GEMM_DEFAULT),"GDN native mixed BF16 GEMM");
}

template<class T> __global__ void residual_kernel(T* output,const T* residual,std::size_t count) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(blockDim.x)*gridDim.x)
        output[i]+=residual[i];
}
__global__ inline void mixed_residual_kernel(BFloat16* output,const BFloat16* residual,const float* projected,std::size_t count) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(blockDim.x)*gridDim.x)
        output[i]=BFloat16(float(residual[i])+projected[i]);
}

template<class T,class Storage=T> inline bool forward_gemm(cublasHandle_t handle,cudaStream_t stream,MatmulPrecision precision,
    int phase,const Config& c,std::size_t n,const Storage* p,const Storage* x,T* w,Storage* y,
    bool save_intermediates,int wy_chunk=0,std::size_t batches=1) {
    if (phase!=1 && phase!=6) return false;
    if (!n || !batches) return true;
    const std::size_t rows=n*batches;
    configure(handle,stream);
    const ParamLayout a(c); const WorkspaceLayout b(c,n,save_intermediates,wy_chunk,batches);
    if constexpr (std::is_same<T,Storage>::value) {
        if (phase==1) {
            const T* z=w+b.z;
            projection(handle,precision,rows,c.dim,c.q_width(),z,p+a.q,w+b.raw_q);
            projection(handle,precision,rows,c.dim,c.q_width(),z,p+a.k,w+b.raw_k);
            projection(handle,precision,rows,c.dim,c.v_width(),z,p+a.v,w+b.raw_v);
            projection(handle,precision,rows,c.dim,c.v_width(),z,p+a.gate,w+b.gate);
            projection(handle,precision,rows,c.dim,c.heads,z,p+a.dt_proj,w+b.dt);
            projection(handle,precision,rows,c.dim,c.heads,z,p+a.beta,w+b.beta_logit);
        } else {
            projection(handle,precision,rows,c.v_width(),c.dim,w+b.mixed,p+a.out,y);
            const std::size_t count=rows*c.dim;
            residual_kernel<T><<<unsigned(std::min<std::size_t>(65535,(count+255)/256)),256,0,stream>>>(y,x,count);
            cuda_check(cudaGetLastError(),"GDN residual launch");
        }
    } else {
        static_assert(std::is_same<T,float>::value && std::is_same<Storage,BFloat16>::value,"supported mixed dtype pair");
        const auto core=planned_workspace_size(c,n,save_intermediates,wy_chunk,batches);
        const MixedGemmLayout pack(c,n,batches,precision!=MatmulPrecision::BF16);
        float* ta=w+core;float* tb=ta+pack.second;
        const std::size_t in=phase==1?std::size_t(c.dim):c.v_width();
        const float* values=w+(phase==1?b.z:b.mixed);
        const void* input=mixed_operand(stream,values,rows*in,tb,precision,true);
        const auto project=[&](std::size_t out,std::size_t po,float* dest) {
            const void* weight=mixed_operand(stream,p+po,in*out,ta,precision,false);
            mixed_gemm(handle,precision,CUBLAS_OP_T,CUBLAS_OP_N,blas_dimension(out),blas_dimension(rows),blas_dimension(in),
                weight,blas_dimension(in),input,blas_dimension(in),dest,blas_dimension(out));
        };
        if (phase==1) {
            project(c.q_width(),a.q,w+b.raw_q);project(c.q_width(),a.k,w+b.raw_k);
            project(c.v_width(),a.v,w+b.raw_v);project(c.v_width(),a.gate,w+b.gate);
            project(c.heads,a.dt_proj,w+b.dt);project(c.heads,a.beta,w+b.beta_logit);
        } else {
            float* projected=ta+pack.output;project(c.dim,a.out,projected);
            const auto count=rows*c.dim;
            mixed_residual_kernel<<<unsigned(std::min<std::size_t>(65535,(count+255)/256)),256,0,stream>>>(y,x,projected,count);
            cuda_check(cudaGetLastError(),"BF16 residual/output cast");
        }
    }
    return true;
}

template<class T,class Storage=T> inline bool backward_gemm(cublasHandle_t handle,cudaStream_t stream,MatmulPrecision precision,
    int phase,const Config& c,std::size_t n,const Storage* p,T* w,const Storage* dy,T* dp,int wy_chunk=0,std::size_t batches=1) {
    if (phase!=0 && phase!=5 && phase!=7) return false;
    if (!n || !batches) return true;
    const std::size_t rows=n*batches;
    configure(handle,stream);
    const ParamLayout a(c); const WorkspaceLayout b(c,n,true,wy_chunk,batches);
    if constexpr (std::is_same<T,Storage>::value) {
        if (phase==0) input_gradient(handle,precision,rows,c.v_width(),c.dim,p+a.out,dy,w+b.d_mixed);
        else if (phase==5) {
            input_gradient(handle,precision,rows,c.dim,c.q_width(),p+a.q,w+b.d_raw_q,w+b.d_z);
            input_gradient(handle,precision,rows,c.dim,c.q_width(),p+a.k,w+b.d_raw_k,w+b.d_z,T(1));
            input_gradient(handle,precision,rows,c.dim,c.v_width(),p+a.v,w+b.d_raw_v,w+b.d_z,T(1));
            input_gradient(handle,precision,rows,c.dim,c.v_width(),p+a.gate,w+b.d_gate,w+b.d_z,T(1));
            input_gradient(handle,precision,rows,c.dim,c.heads,p+a.dt_proj,w+b.d_dt,w+b.d_z,T(1));
            input_gradient(handle,precision,rows,c.dim,c.heads,p+a.beta,w+b.d_beta_logit,w+b.d_z,T(1));
        } else if (dp) {
            const T* z=w+b.z;
            weight_gradient(handle,precision,rows,c.dim,c.q_width(),z,w+b.d_raw_q,dp+a.q);
            weight_gradient(handle,precision,rows,c.dim,c.q_width(),z,w+b.d_raw_k,dp+a.k);
            weight_gradient(handle,precision,rows,c.dim,c.v_width(),z,w+b.d_raw_v,dp+a.v);
            weight_gradient(handle,precision,rows,c.dim,c.v_width(),z,w+b.d_gate,dp+a.gate);
            weight_gradient(handle,precision,rows,c.v_width(),c.dim,w+b.mixed,dy,dp+a.out);
            weight_gradient(handle,precision,rows,c.dim,c.heads,z,w+b.d_dt,dp+a.dt_proj);
            weight_gradient(handle,precision,rows,c.dim,c.heads,z,w+b.d_beta_logit,dp+a.beta);
        }
    } else {
        static_assert(std::is_same<T,float>::value && std::is_same<Storage,BFloat16>::value,"supported mixed dtype pair");
        const auto core=planned_workspace_size(c,n,true,wy_chunk,batches);
        const MixedGemmLayout pack(c,n,batches,precision!=MatmulPrecision::BF16);
        float* ta=w+core;float* tb=ta+pack.second;
        const auto input_vjp=[&](std::size_t in,std::size_t out,std::size_t po,const auto* grad,float* dest,float accumulate) {
            const void* weight=mixed_operand(stream,p+po,in*out,ta,precision,false);
            const void* upstream=mixed_operand(stream,grad,rows*out,tb,precision,false);
            mixed_gemm(handle,precision,CUBLAS_OP_N,CUBLAS_OP_N,blas_dimension(in),blas_dimension(rows),blas_dimension(out),
                weight,blas_dimension(in),upstream,blas_dimension(out),dest,blas_dimension(in),accumulate);
        };
        if (phase==0) input_vjp(c.v_width(),c.dim,a.out,dy,w+b.d_mixed,0);
        else if (phase==5) {
            input_vjp(c.dim,c.q_width(),a.q,w+b.d_raw_q,w+b.d_z,0);
            input_vjp(c.dim,c.q_width(),a.k,w+b.d_raw_k,w+b.d_z,1);
            input_vjp(c.dim,c.v_width(),a.v,w+b.d_raw_v,w+b.d_z,1);
            input_vjp(c.dim,c.v_width(),a.gate,w+b.d_gate,w+b.d_z,1);
            input_vjp(c.dim,c.heads,a.dt_proj,w+b.d_dt,w+b.d_z,1);
            input_vjp(c.dim,c.heads,a.beta,w+b.d_beta_logit,w+b.d_z,1);
        } else if (dp) {
            const void* normalized=mixed_operand(stream,w+b.z,rows*c.dim,ta,precision,true);
            const auto parameter_vjp=[&](std::size_t in,std::size_t out,const void* input,const auto* grad,float* dest) {
                const void* upstream=mixed_operand(stream,grad,rows*out,tb,precision,false);
                mixed_gemm(handle,precision,CUBLAS_OP_N,CUBLAS_OP_T,blas_dimension(in),blas_dimension(out),blas_dimension(rows),
                    input,blas_dimension(in),upstream,blas_dimension(out),dest,blas_dimension(in),1);
            };
            parameter_vjp(c.dim,c.q_width(),normalized,w+b.d_raw_q,dp+a.q);
            parameter_vjp(c.dim,c.q_width(),normalized,w+b.d_raw_k,dp+a.k);
            parameter_vjp(c.dim,c.v_width(),normalized,w+b.d_raw_v,dp+a.v);
            parameter_vjp(c.dim,c.v_width(),normalized,w+b.d_gate,dp+a.gate);
            parameter_vjp(c.dim,c.heads,normalized,w+b.d_dt,dp+a.dt_proj);
            parameter_vjp(c.dim,c.heads,normalized,w+b.d_beta_logit,dp+a.beta);
            const void* mixed=mixed_operand(stream,w+b.mixed,rows*c.v_width(),ta,precision,true);
            parameter_vjp(c.v_width(),c.dim,mixed,dy,dp+a.out);
        }
    }
    return true; // phase 7 still needs scalar parameter jobs.
}

// One cooperative CTA owns a (sample, head). Value columns are independent recurrent
// streams, so different threads can advance them without a barrier per token.
// The live matrix stays in shared memory. Training's numeric forward and
// inference never write every S_t; only local backward reconstruction does.
template<class T> __global__ void recurrence_forward_kernel(Config c,std::size_t n,
    const T* si,T* w,T* so,bool save_intermediates,std::size_t batches) {
    extern __shared__ double storage[];
    T* state=reinterpret_cast<T*>(storage);
    const WorkspaceLayout b(c,n,save_intermediates,0,batches);
    const std::size_t kd=c.key_dim,vd=c.value_dim,kv=kd*vd;
    const std::size_t qn=c.q_width(),vn=c.v_width(),sn=qn*vd;
    const std::size_t cache_stride=StateLayout(c).total;
    const std::size_t state_stride=(save_intermediates?n+1:2)*sn;
    for (std::size_t bh=blockIdx.x;bh<batches*std::size_t(c.heads);bh+=gridDim.x) {
        const std::size_t sample=bh/std::size_t(c.heads),h=bh%std::size_t(c.heads);
        const std::size_t hs=h*kv,cs=sample*cache_stride,ss=sample*state_stride;
        for (std::size_t ij=threadIdx.x;ij<kv;ij+=blockDim.x) {
            state[ij]=si?si[cs+hs+ij]:T(0);
            if (save_intermediates) w[b.states+ss+hs+ij]=state[ij];
        }
        __syncthreads();
        for (std::size_t t=0;t<n;++t) {
            const std::size_t row=sample*n+t;
            const T alpha=w[b.alpha+row*c.heads+h],beta=w[b.beta+row*c.heads+h];
            for (std::size_t j=threadIdx.x;j<vd;j+=blockDim.x) {
                T prediction=0;
                for (std::size_t i=0;i<kd;++i)
                    prediction+=w[b.k+row*qn+h*kd+i]*state[i*vd+j];
                const T error=w[b.v+row*vn+h*vd+j]-alpha*prediction;
                if (save_intermediates) w[b.error+row*vn+h*vd+j]=error;
                T readout=0;
                for (std::size_t i=0;i<kd;++i) {
                    const T value=alpha*state[i*vd+j]+beta*w[b.k+row*qn+h*kd+i]*error;
                    state[i*vd+j]=value;
                    if (save_intermediates) w[b.states+ss+(t+1)*sn+hs+i*vd+j]=value;
                    readout+=w[b.q+row*qn+h*kd+i]*value;
                }
                w[b.readout+row*vn+h*vd+j]=readout;
            }
        }
        __syncthreads();
        if (so) for (std::size_t ij=threadIdx.x;ij<kv;ij+=blockDim.x) so[cs+hs+ij]=state[ij];
        __syncthreads();
    }
}

// Shared dS survives the entire reverse chunk. K-row and V-column work is
// distributed over threads, with barriers exactly where reductions depend on
// the other direction. No global dS read/write is needed for each token.
template<class T> __global__ void recurrence_backward_kernel(Config c,std::size_t n,
    T* w,const T* dso,T* dsi,std::size_t batches) {
    extern __shared__ double storage[];
    T* ds=reinterpret_cast<T*>(storage);
    const WorkspaceLayout b(c,n,true,0,batches);
    const std::size_t kd=c.key_dim,vd=c.value_dim,kv=kd*vd;
    // A padded row pitch prevents a full bank conflict when K-row threads
    // access a power-of-two value dimension at the same column.
    const std::size_t stride=vd+1;
    T* de=ds+kd*stride; T* beta_terms=de+vd; T* alpha_terms=beta_terms+vd;
    const std::size_t qn=c.q_width(),vn=c.v_width(),sn=qn*vd;
    const std::size_t cache_stride=StateLayout(c).total;
    for (std::size_t bh=blockIdx.x;bh<batches*std::size_t(c.heads);bh+=gridDim.x) {
        const std::size_t sample=bh/std::size_t(c.heads),h=bh%std::size_t(c.heads);
        const std::size_t hs=h*kv,cs=sample*cache_stride,ss=sample*(n+1)*sn;
        for (std::size_t ij=threadIdx.x;ij<kv;ij+=blockDim.x)
            ds[(ij/vd)*stride+ij%vd]=dso?dso[cs+hs+ij]:T(0);
        __syncthreads();
        for (std::size_t ti=n;ti>0;--ti) {
            const std::size_t t=ti-1,row=sample*n+t,hat=row*c.heads+h;
            const T alpha=w[b.alpha+hat],beta=w[b.beta+hat];
            for (std::size_t i=threadIdx.x;i<kd;i+=blockDim.x) {
                T dq=0;
                for (std::size_t j=0;j<vd;++j) {
                    const T dr=w[b.d_readout+row*vn+h*vd+j];
                    dq+=dr*w[b.states+ss+(t+1)*sn+hs+i*vd+j];
                    ds[i*stride+j]+=w[b.q+row*qn+h*kd+i]*dr;
                }
                w[b.d_q+row*qn+h*kd+i]=dq;
            }
            __syncthreads();
            for (std::size_t j=threadIdx.x;j<vd;j+=blockDim.x) {
                T dot=0;
                for (std::size_t i=0;i<kd;++i) dot+=w[b.k+row*qn+h*kd+i]*ds[i*stride+j];
                de[j]=beta*dot;
                w[b.d_v+row*vn+h*vd+j]=de[j];
                beta_terms[j]=dot*w[b.error+row*vn+h*vd+j];
            }
            __syncthreads();
            for (std::size_t i=threadIdx.x;i<kd;i+=blockDim.x) {
                const T k=w[b.k+row*qn+h*kd+i];
                T dk=0,da=0;
                for (std::size_t j=0;j<vd;++j) {
                    const T adjoint=ds[i*stride+j],previous=w[b.states+ss+t*sn+hs+i*vd+j];
                    dk+=beta*adjoint*w[b.error+row*vn+h*vd+j]-alpha*previous*de[j];
                    const T ddecayed=adjoint-k*de[j];
                    da+=ddecayed*previous;
                    ds[i*stride+j]=alpha*ddecayed;
                }
                w[b.d_k+row*qn+h*kd+i]=dk;
                alpha_terms[i]=da;
            }
            __syncthreads();
            if (threadIdx.x==0) {
                T da=0,db=0;
                for (std::size_t i=0;i<kd;++i) da+=alpha_terms[i];
                for (std::size_t j=0;j<vd;++j) db+=beta_terms[j];
                w[b.d_alpha+hat]=da; w[b.d_beta+hat]=db;
            }
            __syncthreads();
        }
        if (dsi) for (std::size_t ij=threadIdx.x;ij<kv;ij+=blockDim.x)
            dsi[cs+hs+ij]=ds[(ij/vd)*stride+ij%vd];
        __syncthreads();
    }
}

template<class T> inline bool parallel_forward(cudaStream_t stream,const Config& c,std::size_t n,
    const T* si,T* w,T* so,bool save_intermediates,std::size_t max_dynamic_shared,std::size_t batches=1) {
    if (!batches) return true;
    const std::size_t elements=std::size_t(c.key_dim)*c.value_dim;
    if (elements>max_dynamic_shared/sizeof(T)) return false;
    const std::size_t bytes=elements*sizeof(T);
    if (bytes>48*1024)
        cuda_check(cudaFuncSetAttribute(recurrence_forward_kernel<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),
                   "opt-in GDN forward shared memory");
    recurrence_forward_kernel<T><<<unsigned(std::min<std::size_t>(batches*std::size_t(c.heads),65535)),128,bytes,stream>>>(c,n,si,w,so,save_intermediates,batches);
    cuda_check(cudaGetLastError(),"launch cooperative GDN recurrence forward");
    return true;
}

template<class T> inline bool parallel_backward(cudaStream_t stream,const Config& c,std::size_t n,
    T* w,const T* dso,T* dsi,std::size_t max_dynamic_shared,std::size_t batches=1) {
    if (!batches) return true;
    const std::size_t elements=std::size_t(c.key_dim)*(std::size_t(c.value_dim)+1)+2*std::size_t(c.value_dim)+c.key_dim;
    if (elements>max_dynamic_shared/sizeof(T)) return false;
    const std::size_t bytes=elements*sizeof(T);
    if (bytes>48*1024)
        cuda_check(cudaFuncSetAttribute(recurrence_backward_kernel<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),
                   "opt-in GDN backward shared memory");
    recurrence_backward_kernel<T><<<unsigned(std::min<std::size_t>(batches*std::size_t(c.heads),65535)),128,bytes,stream>>>(c,n,w,dso,dsi,batches);
    cuda_check(cudaGetLastError(),"launch cooperative GDN recurrence backward");
    return true;
}

} } // namespace gdn::cuda_compute
