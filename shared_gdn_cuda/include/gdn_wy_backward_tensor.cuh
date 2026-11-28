#pragma once

// Three related contractions share one launch, operand decomposition, and
// shared-memory tiles. No full-sized packed buffers or additional global
// workspace. FP32 main/cross/residual sums are separate until the epilogue.
// BF16x6 is an arithmetic approximation, not a bitwise FP32 guarantee; the
// selected accuracy policy decides whether this opt-in path may be selected.
// Direct BF16 uses one MMA per contraction and retains FP32 destinations.
#include "gdn_wy_backward_tensor_math.hpp"
#include "gdn_cuda_compute.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>

namespace gdn { namespace wy_backward_tensor {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace wm = nvcuda::wmma;
using MA=wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major>;
using MB=wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major>;
using MC=wm::fragment<wm::accumulator,16,16,16,float>;
__device__ inline void accumulate(MC& main,MC& cross,MC& residual,
                                 const MA* a,const MB* b) {
    wm::mma_sync(residual,a[0],b[2],residual);
    wm::mma_sync(residual,a[1],b[1],residual);
    wm::mma_sync(residual,a[2],b[0],residual);
    wm::mma_sync(cross,a[0],b[1],cross);
    wm::mma_sync(cross,a[1],b[0],cross);
    wm::mma_sync(main,a[0],b[0],main);
}
#endif

template<bool Local,int Warps,bool Direct=false> __global__ void fused_products(
    wy::Shape s,wy::Inputs<float> all_in,float* all_work,const float* all_dout,
    wy::Gradients<float> all_grad,std::size_t batches,std::size_t work_stride) {
    static_assert(Warps==1 || Warps==2 || Warps==4,"backward WMMA warp count");
    const unsigned warp=threadIdx.x/32,lane=threadIdx.x%32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(32) __nv_bfloat16 pa[3][Direct?1:3][256];
    __shared__ __align__(32) __nv_bfloat16 pb[Warps][2][Direct?1:3][256];
    __shared__ __align__(32) float out[Warps][3][256];
#endif
    const std::size_t mt=(s.c+15)/16,nt=(s.k+16*Warps-1)/(16*Warps);
    const std::size_t per_sample=s.blocks()*s.h*mt*nt,rows=s.n*s.h;
    for (std::size_t tile=blockIdx.x;tile<batches*per_sample;tile+=gridDim.x) {
        const auto sample=tile/per_sample,local_tile=tile%per_sample;
        const auto j0=(local_tile%nt)*(16*Warps)+warp*16,i0=((local_tile/nt)%mt)*16;
        const auto bh=local_tile/(mt*nt),h=bh%s.h,b=bh/s.h;
        const wy::Inputs<float> in{
            all_in.q?all_in.q+sample*rows*s.k:nullptr,all_in.k?all_in.k+sample*rows*s.k:nullptr,
            all_in.v?all_in.v+sample*rows*s.v:nullptr,all_in.alpha?all_in.alpha+sample*rows:nullptr,
            all_in.beta?all_in.beta+sample*rows:nullptr};
        float* work=all_work+sample*work_stride;
        const float* dout=all_dout?all_dout+sample*rows*s.v:nullptr;
        const wy::Gradients<float> grad{
            all_grad.dq?all_grad.dq+sample*rows*s.k:nullptr,all_grad.dk?all_grad.dk+sample*rows*s.k:nullptr,
            all_grad.dv?all_grad.dv+sample*rows*s.v:nullptr,all_grad.dalpha?all_grad.dalpha+sample*rows:nullptr,
            all_grad.dbeta?all_grad.dbeta+sample*rows:nullptr};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        wy_tensor::ProductAccumulator<Direct,MC> acc[3];
        #pragma unroll
        for (int product=0;product<3;++product) {
            wm::fill_fragment(acc[product].main,0.f);
            if constexpr (!Direct) {
                wm::fill_fragment(acc[product].cross,0.f);wm::fill_fragment(acc[product].residual,0.f);
            }
        }
        bool unsafe=false;
        for (std::size_t p0=0;p0<reduction<Local>(s);p0+=16) {
            bool bad_a=false,bad_b=false;
            for (unsigned at=threadIdx.x;at<256;at+=32*Warps) {
                const auto p=p0+at%16,i=i0+at/16;
                const wy_tensor::OperandParts<Direct> parts[3]={
                    wy_tensor::operand_parts<Direct>(left<Local,0>(s,in,work,dout,b,h,i,p)),
                    wy_tensor::operand_parts<Direct>(left<Local,1>(s,in,work,dout,b,h,i,p)),
                    wy_tensor::operand_parts<Direct>(left<Local,2>(s,in,work,dout,b,h,i,p))};
                #pragma unroll
                for (int product=0;product<3;++product) {
                    const auto e=parts[product];
                    for (int component=0;component<(Direct?1:3);++component)
                        pa[product][component][at]=__float2bfloat16_rn(e.value[component]);
                    bad_a=bad_a || !e.safe;
                }
            }
            for (unsigned at=lane;at<256;at+=32) {
                const auto p=p0+at%16,j=j0+at/16;
                const wy_tensor::OperandParts<Direct> parts[2]={
                    wy_tensor::operand_parts<Direct>(right<Local,0>(s,in,work,b,h,p,j)),
                    wy_tensor::operand_parts<Direct>(right<Local,1>(s,in,work,b,h,p,j))};
                #pragma unroll
                for (int operand=0;operand<2;++operand) {
                    const auto e=parts[operand];
                    for (int component=0;component<(Direct?1:3);++component)
                        pb[warp][operand][component][at]=__float2bfloat16_rn(e.value[component]);
                    bad_b=bad_b || !e.safe;
                }
            }
            const bool block_bad=__syncthreads_or(bad_a)!=0;
            unsafe=unsafe || block_bad || (__any_sync(0xffffffffU,bad_b)!=0);
            if (!unsafe) {
                // Only two B decompositions for three products. A is shared
                // by all warps, and B[0] is reused twice within each warp.
                MB br[2][Direct?1:3];
                #pragma unroll
                for (int operand=0;operand<2;++operand)
                    #pragma unroll
                    for (int component=0;component<(Direct?1:3);++component)
                        wm::load_matrix_sync(br[operand][component],pb[warp][operand][component],16);
                #pragma unroll
                for (int product=0;product<3;++product) {
                    MA ar[Direct?1:3];
                    #pragma unroll
                    for (int component=0;component<(Direct?1:3);++component)
                        wm::load_matrix_sync(ar[component],pa[product][component],16);
                    const int operand=Local?(product==1?1:0):(product==2?1:0);
                    if constexpr (Direct)
                        wm::mma_sync(acc[product].main,ar[0],br[operand][0],acc[product].main);
                    else accumulate(acc[product].main,acc[product].cross,acc[product].residual,ar,br[operand]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int product=0;product<3;++product) {
            if constexpr (!Direct) {
                #pragma unroll
                for (int at=0;at<acc[product].main.num_elements;++at)
                    acc[product].main.x[at]+=(acc[product].cross.x[at]+acc[product].residual.x[at]);
            }
            wm::store_matrix_sync(out[warp][product],acc[product].main,16,wm::mem_row_major);
        }
        __syncwarp();
        for (unsigned at=lane;at<256;at+=32) {
            const auto i=i0+at/16,j=j0+at%16;
            if (unsafe) store_strict<Local>(s,in,work,dout,grad,b,h,i,j);
            else store<Local>(out[warp][0][at],out[warp][1][at],out[warp][2][at],s,in,work,grad,b,h,i,j);
        }
#else
        for (unsigned at=lane;at<256;at+=32)
            store_strict<Local>(s,in,work,dout,grad,b,h,i0+at/16,j0+at%16);
#endif
        __syncthreads();
    }
}

// dV/dbeta contain scalar gates/reductions, not dense GEMMs. The exact existing
// FP32 equations run once per output; dQ/dK are not recomputed here.
__global__ inline void scalar_gradients(wy::Shape s,wy::Inputs<float> all_in,
    float* all_work,wy::Gradients<float> all_grad,std::size_t batches,std::size_t work_stride) {
    const std::size_t rows=s.n*s.h,per_sample=rows*(s.v+1);
    for (std::size_t global=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         global<batches*per_sample;global+=std::size_t(blockDim.x)*gridDim.x) {
        const auto sample=global/per_sample,job=global%per_sample,row=job/(s.v+1),f=job%(s.v+1);
        const wy::Inputs<float> in{
            all_in.q?all_in.q+sample*rows*s.k:nullptr,all_in.k?all_in.k+sample*rows*s.k:nullptr,
            all_in.v?all_in.v+sample*rows*s.v:nullptr,all_in.alpha?all_in.alpha+sample*rows:nullptr,
            all_in.beta?all_in.beta+sample*rows:nullptr};
        const wy::Gradients<float> grad{
            all_grad.dq?all_grad.dq+sample*rows*s.k:nullptr,all_grad.dk?all_grad.dk+sample*rows*s.k:nullptr,
            all_grad.dv?all_grad.dv+sample*rows*s.v:nullptr,all_grad.dalpha?all_grad.dalpha+sample*rows:nullptr,
            all_grad.dbeta?all_grad.dbeta+sample*rows:nullptr};
        wy::local_gradient_job(row*(2*s.k+s.v+1)+2*s.k+f,s,in,all_work+sample*work_stride,grad);
    }
}
template<bool Local,int Warps,bool Direct=false> inline void launch(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,const float* dout,const wy::Gradients<float>& grad,
    std::size_t batches,std::size_t work_stride) {
    const auto jobs=batches*s.blocks()*s.h*((s.c+15)/16)*((s.k+16*Warps-1)/(16*Warps));
    if (!jobs) return;
    fused_products<Local,Warps,Direct><<<unsigned(std::min<std::size_t>(65535,jobs)),32*Warps,0,stream>>>(
        s,in,work,dout,grad,batches,work_stride);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN fused backward WMMA contractions");
}
template<bool Local> inline void dispatch(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,const float* dout,const wy::Gradients<float>& grad,
    std::size_t batches,std::size_t work_stride,int warps,bool direct_bf16=false) {
    if (direct_bf16) {
        if (warps==1) launch<Local,1,true>(stream,s,in,work,dout,grad,batches,work_stride);
        else if (warps==2) launch<Local,2,true>(stream,s,in,work,dout,grad,batches,work_stride);
        else if (warps==4) launch<Local,4,true>(stream,s,in,work,dout,grad,batches,work_stride);
        else throw std::invalid_argument("wy_tensor_warps must be 1, 2 or 4");
    } else {
        if (warps==1) launch<Local,1>(stream,s,in,work,dout,grad,batches,work_stride);
        else if (warps==2) launch<Local,2>(stream,s,in,work,dout,grad,batches,work_stride);
        else if (warps==4) launch<Local,4>(stream,s,in,work,dout,grad,batches,work_stride);
        else throw std::invalid_argument("wy_tensor_warps must be 1, 2 or 4");
    }
}
inline void state_products(cudaStream_t stream,const wy::Shape& s,const wy::Inputs<float>& in,
    float* work,const float* dout,const wy::Gradients<float>& grad,std::size_t batches,
    std::size_t work_stride,int warps=1,bool direct_bf16=false) {
    dispatch<false>(stream,s,in,work,dout,grad,batches,work_stride,warps,direct_bf16);
}
inline void local_gradients(cudaStream_t stream,const wy::Shape& s,const wy::Inputs<float>& in,
    float* work,const float* dout,const wy::Gradients<float>& grad,std::size_t batches,
    std::size_t work_stride,int warps=1,bool direct_bf16=false) {
    dispatch<true>(stream,s,in,work,dout,grad,batches,work_stride,warps,direct_bf16);
    const auto count=batches*s.n*s.h*(s.v+1);
    if (!count) return;
    scalar_gradients<<<unsigned(std::min<std::size_t>(65535,(count+127)/128)),128,0,stream>>>(
        s,in,work,grad,batches,work_stride);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN backward scalar gates");
}

} } // namespace gdn::wy_backward_tensor
