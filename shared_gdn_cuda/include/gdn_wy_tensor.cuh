#pragma once

// Optional direct BF16 or compensated BF16x6 Tensor Core products for local WY work.
// Direct mode uses one BF16 product with FP32 accumulation, not FP32 accuracy.
// Each FP32 operand is split into three BF16 residual components. Six products
// retain component orders 0, 1 and 2; order-3/4 products are omitted. This is a
// floating-point arithmetic choice, not a new attention equation or bitwise
// FP32 promise. Main/cross/residual sums remain separate until the final FP32
// addition. This local path leaves boundary updates, state readout, solves and
// decay in their separately selected paths.
#include "gdn_wy_tensor_math.hpp"
#include "gdn_cuda_compute.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>

namespace gdn { namespace wy_tensor {

// Exactly one full warp owns one 16x16 output tile. Every lane participates in
// every WMMA call. All packed fragment pointers are 32-byte aligned, ldm=16.
// No batch/sequence padding is ever dereferenced; missing entries load zero.
template<int Stage,int Product,bool Direct=false> __global__ void product_kernel(
    wy::Shape s,wy::Inputs<float> all_in,float* all_work,float* all_output,
    const float* all_dout,std::size_t batches,std::size_t work_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __nv_bfloat16 packed_a[Direct?1:3][256];
    __shared__ __align__(32) __nv_bfloat16 packed_b[Direct?1:3][256];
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
        ProductAccumulator<Direct,C> acc;
        wm::fill_fragment(acc.main,0.f);
        if constexpr (!Direct) {
            wm::fill_fragment(acc.cross,0.f);wm::fill_fragment(acc.residual,0.f);
        }
        bool unsafe=false;
        for (std::size_t p0=0;p0<reduction<Stage>(s);p0+=16) {
            for (unsigned at=threadIdx.x;at<256;at+=32) {
                const auto p=p0+at%16;
                const auto aa=operand_parts<Direct>(left<Stage,Product>(s,in,work,dout,b,h,i0+at/16,p));
                // B is packed column-major, one original feature vector per column.
                const auto bb=operand_parts<Direct>(right<Stage>(s,in,work,b,h,p,j0+at/16));
                for (int component=0;component<(Direct?1:3);++component)
                    packed_a[component][at]=__float2bfloat16_rn(aa.value[component]);
                for (int component=0;component<(Direct?1:3);++component)
                    packed_b[component][at]=__float2bfloat16_rn(bb.value[component]);
                unsafe=unsafe || !aa.safe || !bb.safe;
            }
            // The same decision is taken by all 32 lanes. An exceptional tile
            // is recomputed in strict FP32 after its inputs have been checked.
            unsafe=__any_sync(0xffffffffU,unsafe)!=0;
            __syncwarp();
            if (!unsafe) {
                A a0; B b0;
                wm::load_matrix_sync(a0,packed_a[0],16);
                wm::load_matrix_sync(b0,packed_b[0],16);
                if constexpr (!Direct) {
                    A a1,a2; B b1,b2;
                    wm::load_matrix_sync(a1,packed_a[1],16);wm::load_matrix_sync(a2,packed_a[2],16);
                    wm::load_matrix_sync(b1,packed_b[1],16);wm::load_matrix_sync(b2,packed_b[2],16);
                    wm::mma_sync(acc.residual,a0,b2,acc.residual);
                    wm::mma_sync(acc.residual,a1,b1,acc.residual);
                    wm::mma_sync(acc.residual,a2,b0,acc.residual);
                    wm::mma_sync(acc.cross,a0,b1,acc.cross);
                    wm::mma_sync(acc.cross,a1,b0,acc.cross);
                }
                wm::mma_sync(acc.main,a0,b0,acc.main);
            }
            __syncwarp();
        }
        if constexpr (!Direct) for (int at=0;at<acc.main.num_elements;++at)
            acc.main.x[at]+=(acc.cross.x[at]+acc.residual.x[at]);
        wm::store_matrix_sync(tile_output,acc.main,16,wm::mem_row_major);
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

// A CTA owns 16 x (16*Warps) outputs. Warps share one A decomposition;
// each warp owns an independent B column tile and one (direct) or three
// (compensated) FP32 accumulators.
// Cooperative A loading and block barriers are essential: changing only the
// launch size of product_kernel would duplicate writes and violate its warp contract.
template<int Stage,int Product,int Warps,bool Direct=false> __global__ void multi_product_kernel(
    wy::Shape s,wy::Inputs<float> all_in,float* all_work,float* all_output,
    const float* all_dout,std::size_t batches,std::size_t work_stride) {
    static_assert(Warps==2 || Warps==4,"multiwarp WY supports two or four warps");
    const unsigned warp=threadIdx.x/32,lane=threadIdx.x%32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __nv_bfloat16 packed_a[Direct?1:3][256];
    __shared__ __align__(32) __nv_bfloat16 packed_b[Warps][Direct?1:3][256];
    __shared__ __align__(32) float tile_output[Warps][256];
    using A=wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major>;
    using B=wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major>;
    using C=wm::fragment<wm::accumulator,16,16,16,float>;
#endif
    const std::size_t mt=(s.c+15)/16,nt=(columns<Stage>(s)+16*Warps-1)/(16*Warps);
    const std::size_t tiles_per_sample=s.blocks()*s.h*mt*nt,rows=s.n*s.h;
    for (std::size_t tile=blockIdx.x;tile<batches*tiles_per_sample;tile+=gridDim.x) {
        const auto sample=tile/tiles_per_sample,local_tile=tile%tiles_per_sample;
        const auto j0=(local_tile%nt)*(16*Warps)+warp*16,i0=((local_tile/nt)%mt)*16;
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
        ProductAccumulator<Direct,C> acc;
        wm::fill_fragment(acc.main,0.f);
        if constexpr (!Direct) {
            wm::fill_fragment(acc.cross,0.f);wm::fill_fragment(acc.residual,0.f);
        }
        bool unsafe=false;
        for (std::size_t p0=0;p0<reduction<Stage>(s);p0+=16) {
            bool unsafe_a=false,unsafe_b=false;
            // Exactly one decomposition per A element across the whole CTA.
            for (unsigned at=threadIdx.x;at<256;at+=32*Warps) {
                const auto aa=operand_parts<Direct>(left<Stage,Product>(s,in,work,dout,b,h,i0+at/16,p0+at%16));
                for (int component=0;component<(Direct?1:3);++component)
                    packed_a[component][at]=__float2bfloat16_rn(aa.value[component]);
                unsafe_a=unsafe_a || !aa.safe;
            }
            for (unsigned at=lane;at<256;at+=32) {
                const auto bb=operand_parts<Direct>(right<Stage>(s,in,work,b,h,p0+at%16,j0+at/16));
                for (int component=0;component<(Direct?1:3);++component)
                    packed_b[warp][component][at]=__float2bfloat16_rn(bb.value[component]);
                unsafe_b=unsafe_b || !bb.safe;
            }
            // A is shared across warps, so its guard must be block-wide. B and
            // the accumulated unsafe flag are warp-local, allowing one B tile
            // to fall back without downgrading the other column tiles.
            const bool bad_a=__syncthreads_or(unsafe_a)!=0;
            const bool bad_b=__any_sync(0xffffffffU,unsafe_b)!=0;
            unsafe=unsafe || bad_a || bad_b;
            if (!unsafe) {
                A a0; B b0;
                wm::load_matrix_sync(a0,packed_a[0],16);
                wm::load_matrix_sync(b0,packed_b[warp][0],16);
                if constexpr (!Direct) {
                    A a1,a2; B b1,b2;
                    wm::load_matrix_sync(a1,packed_a[1],16);wm::load_matrix_sync(a2,packed_a[2],16);
                    wm::load_matrix_sync(b1,packed_b[warp][1],16);wm::load_matrix_sync(b2,packed_b[warp][2],16);
                    wm::mma_sync(acc.residual,a0,b2,acc.residual);
                    wm::mma_sync(acc.residual,a1,b1,acc.residual);
                    wm::mma_sync(acc.residual,a2,b0,acc.residual);
                    wm::mma_sync(acc.cross,a0,b1,acc.cross);
                    wm::mma_sync(acc.cross,a1,b0,acc.cross);
                }
                wm::mma_sync(acc.main,a0,b0,acc.main);
            }
            // All readers have finished before any warp overwrites shared A.
            __syncthreads();
        }
        if constexpr (!Direct) for (int at=0;at<acc.main.num_elements;++at)
            acc.main.x[at]+=(acc.cross.x[at]+acc.residual.x[at]);
        wm::store_matrix_sync(tile_output[warp],acc.main,16,wm::mem_row_major);
        __syncwarp();
        for (unsigned at=lane;at<256;at+=32) {
            const auto i=i0+at/16,j=j0+at%16;
            const float value=unsafe?strict_dot<Stage,Product>(s,in,work,dout,b,h,i,j):tile_output[warp][at];
            store<Stage,Product>(value,s,in,work,output,b,h,i,j);
        }
#else
        // Same mathematical fallback as the one-warp implementation for low
        // compiled architectures; actual Tensor Core use still needs profiling.
        for (unsigned at=lane;at<256;at+=32) {
            const auto i=i0+at/16,j=j0+at%16;
            store<Stage,Product>(strict_dot<Stage,Product>(s,in,work,dout,b,h,i,j),
                                s,in,work,output,b,h,i,j);
        }
#endif
        __syncthreads();
    }
}

template<int Stage,int Product,int Warps,bool Direct=false> inline void launch_product(cudaStream_t stream,
    const wy::Shape& s,const wy::Inputs<float>& in,float* work,std::size_t batches,
    std::size_t work_stride,float* output,const float* dout) {
    static_assert(Warps==1 || Warps==2 || Warps==4,"WY Tensor Core warp count must be 1, 2 or 4");
    const std::size_t tiles=batches*s.blocks()*s.h*((s.c+15)/16)*
        ((columns<Stage>(s)+16*Warps-1)/(16*Warps));
    if (!tiles) return;
    const unsigned grid=unsigned(std::min<std::size_t>(65535,tiles));
    if constexpr (Warps==1)
        product_kernel<Stage,Product,Direct><<<grid,32,0,stream>>>(s,in,work,output,dout,batches,work_stride);
    else multi_product_kernel<Stage,Product,Warps,Direct><<<grid,32*Warps,0,stream>>>(
        s,in,work,output,dout,batches,work_stride);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN WY WMMA product");
}

template<int Stage,int Warps,bool Direct=false> inline void local_config(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,std::size_t batches,std::size_t work_stride,
    float* output,const float* dout) {
    launch_product<Stage,0,Warps,Direct>(stream,s,in,work,batches,work_stride,output,dout);
    if constexpr (Stage!=2) launch_product<Stage,1,Warps,Direct>(stream,s,in,work,batches,work_stride,output,dout);
}

template<int Stage> inline void local(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,std::size_t batches,std::size_t work_stride,
    float* output=nullptr,const float* dout=nullptr,int warps=1,bool direct_bf16=false) {
    static_assert(Stage==0 || Stage==2 || Stage==3,"unsupported WY Tensor Core stage");
    if (direct_bf16) {
        if (warps==1) local_config<Stage,1,true>(stream,s,in,work,batches,work_stride,output,dout);
        else if (warps==2) local_config<Stage,2,true>(stream,s,in,work,batches,work_stride,output,dout);
        else if (warps==4) local_config<Stage,4,true>(stream,s,in,work,batches,work_stride,output,dout);
        else throw std::invalid_argument("wy_tensor_warps must be 1, 2 or 4");
    } else {
        if (warps==1) local_config<Stage,1>(stream,s,in,work,batches,work_stride,output,dout);
        else if (warps==2) local_config<Stage,2>(stream,s,in,work,batches,work_stride,output,dout);
        else if (warps==4) local_config<Stage,4>(stream,s,in,work,batches,work_stride,output,dout);
        else throw std::invalid_argument("wy_tensor_warps must be 1, 2 or 4");
    }
}

} } // namespace gdn::wy_tensor
