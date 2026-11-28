#pragma once

// Optional precision-preserving BF16x6 Tensor Core products for local WY work.
// Each FP32 operand is split into three BF16 residual components. Six products
// retain component orders 0, 1 and 2; order-3/4 products are omitted. This is a
// floating-point arithmetic choice, not a new attention equation or bitwise
// FP32 promise. Main/cross/residual sums remain separate until the final FP32
// addition. Boundary S/dS, state readout, solves and decay never use WMMA.
#include "gdn_wy_tensor_math.hpp"
#include "gdn_cuda_compute.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>

namespace gdn { namespace wy_tensor {

// Exactly one full warp owns one 16x16 output tile. Every lane participates in
// every WMMA call. All packed fragment pointers are 32-byte aligned, ldm=16.
// No batch/sequence padding is ever dereferenced; missing entries load zero.
template<int Stage,int Product> __global__ void product_kernel(
    wy::Shape s,wy::Inputs<float> all_in,float* all_work,float* all_output,
    const float* all_dout,std::size_t batches,std::size_t work_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __nv_bfloat16 packed_a[3][256];
    __shared__ __align__(32) __nv_bfloat16 packed_b[3][256];
    __shared__ __align__(32) float tile_output[256];
    using A=wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major>;
    using B=wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major>;
    using C=wm::fragment<wm::accumulator,16,16,16,float>;
#endif
    const std::size_t mt=(s.c+15)/16,nt=(columns<Stage>(s)+15)/16;
    const std::size_t tiles_per_sample=s.blocks()*s.h*mt*nt,rows=s.n*s.h;
    for (std::size_t tile=blockIdx.x;tile<batches*tiles_per_sample;tile+=gridDim.x) {
        const auto sample=tile/tiles_per_sample,local_tile=tile%tiles_per_sample;
        const auto j0=(local_tile%nt)*16,i0=((local_tile/nt)%mt)*16;
        const auto bh=local_tile/(mt*nt),h=bh%s.h,b=bh/s.h;
        const wy::Inputs<float> in{
            all_in.q?all_in.q+sample*rows*s.k:nullptr,
            all_in.k?all_in.k+sample*rows*s.k:nullptr,
            all_in.v?all_in.v+sample*rows*s.v:nullptr,
            all_in.alpha?all_in.alpha+sample*rows:nullptr,
            all_in.beta?all_in.beta+sample*rows:nullptr};
        float* work=all_work+sample*work_stride;
        float* output=all_output?all_output+sample*rows*s.v:nullptr;
        const float* dout=all_dout?all_dout+sample*rows*s.v:nullptr;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        C main,cross,residual;
        wm::fill_fragment(main,0.f); wm::fill_fragment(cross,0.f); wm::fill_fragment(residual,0.f);
        bool unsafe=false;
        for (std::size_t p0=0;p0<reduction<Stage>(s);p0+=16) {
            for (unsigned at=threadIdx.x;at<256;at+=32) {
                const auto p=p0+at%16;
                const auto aa=split(left<Stage,Product>(s,in,work,dout,b,h,i0+at/16,p));
                // B is packed column-major, one original feature vector per column.
                const auto bb=split(right<Stage>(s,in,work,b,h,p,j0+at/16));
                packed_a[0][at]=__float2bfloat16_rn(aa.hi);
                packed_a[1][at]=__float2bfloat16_rn(aa.mid);
                packed_a[2][at]=__float2bfloat16_rn(aa.lo);
                packed_b[0][at]=__float2bfloat16_rn(bb.hi);
                packed_b[1][at]=__float2bfloat16_rn(bb.mid);
                packed_b[2][at]=__float2bfloat16_rn(bb.lo);
                unsafe=unsafe || !aa.safe || !bb.safe;
            }
            // The same decision is taken by all 32 lanes. An exceptional tile
            // is recomputed in strict FP32 after its inputs have been checked.
            unsafe=__any_sync(0xffffffffU,unsafe)!=0;
            __syncwarp();
            if (!unsafe) {
                A a0,a1,a2; B b0,b1,b2;
                wm::load_matrix_sync(a0,packed_a[0],16); wm::load_matrix_sync(a1,packed_a[1],16);
                wm::load_matrix_sync(a2,packed_a[2],16); wm::load_matrix_sync(b0,packed_b[0],16);
                wm::load_matrix_sync(b1,packed_b[1],16); wm::load_matrix_sync(b2,packed_b[2],16);
                wm::mma_sync(residual,a0,b2,residual);
                wm::mma_sync(residual,a1,b1,residual);
                wm::mma_sync(residual,a2,b0,residual);
                wm::mma_sync(cross,a0,b1,cross);
                wm::mma_sync(cross,a1,b0,cross);
                wm::mma_sync(main,a0,b0,main);
            }
            __syncwarp();
        }
        for (int at=0;at<main.num_elements;++at)
            main.x[at]+=(cross.x[at]+residual.x[at]);
        wm::store_matrix_sync(tile_output,main,16,wm::mem_row_major);
        __syncwarp();
        for (unsigned at=threadIdx.x;at<256;at+=32) {
            const auto i=i0+at/16,j=j0+at%16;
            const float value=unsafe?strict_dot<Stage,Product>(s,in,work,dout,b,h,i,j):tile_output[at];
            store<Stage,Product>(value,s,in,work,output,b,h,i,j);
        }
        __syncwarp();
#else
        // Compile-safe fallback for lower-architecture build targets. A low-SM
        // PTX image can also JIT on newer GPUs, so selected-path statistics do
        // not prove hardware MMA execution. Build for SM80+ and profile it.
        for (unsigned at=threadIdx.x;at<256;at+=32) {
            const auto i=i0+at/16,j=j0+at%16;
            store<Stage,Product>(strict_dot<Stage,Product>(s,in,work,dout,b,h,i,j),
                                s,in,work,output,b,h,i,j);
        }
#endif
    }
}

template<int Stage,int Product> inline void launch_product(cudaStream_t stream,
    const wy::Shape& s,const wy::Inputs<float>& in,float* work,std::size_t batches,
    std::size_t work_stride,float* output,const float* dout) {
    const std::size_t tiles=batches*s.blocks()*s.h*((s.c+15)/16)*((columns<Stage>(s)+15)/16);
    if (!tiles) return;
    product_kernel<Stage,Product><<<unsigned(std::min<std::size_t>(65535,tiles)),32,0,stream>>>(
        s,in,work,output,dout,batches,work_stride);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY BF16x6 WMMA product");
}

template<int Stage> inline void local(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,std::size_t batches,std::size_t work_stride,
    float* output=nullptr,const float* dout=nullptr) {
    static_assert(Stage==0 || Stage==2 || Stage==3,"unsupported WY Tensor Core stage");
    launch_product<Stage,0>(stream,s,in,work,batches,work_stride,output,dout);
    if constexpr (Stage!=2) launch_product<Stage,1>(stream,s,in,work,batches,work_stride,output,dout);
}

} } // namespace gdn::wy_tensor
