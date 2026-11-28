#pragma once

// Optional fused chunk-boundary WMMA paths: compensated BF16x6 (default),
// or direct BF16 operands with one MMA. Live S/dS, RHS/solve and boundary
// storage remain FP32; direct BF16 rounds only contraction operands. A CTA
// owns 16 value columns and advances causally across chunks. No extra global
// workspace, global synchronization or per-token KxV state history is added.
#include "gdn_wy_boundary_tensor_math.hpp"
#include "gdn_wy_cooperative.cuh"
#include "gdn_cuda_compute.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gdn { namespace wy_boundary_tensor {
template<int Warps,bool Direct=false> struct __align__(32) Packed {
    static constexpr int components=Direct?1:3;
    __nv_bfloat16 a[Warps][components][256];
    __nv_bfloat16 b[components][256];
    float output[Warps][256];
};

template<int Product,int Warps,bool Direct=false> __device__ inline void matrix(
    const wy::Shape& s,const wy::Inputs<float>& in,float* work,const float* dout,
    float* live,float* rhs,std::size_t b,std::size_t h,std::size_t vstart,Packed<Warps,Direct>& packed) {
    const unsigned warp=threadIdx.x/32,lane=threadIdx.x%32;
    const auto row_count=Product==0 || Product==2 || Product==3?s.length(b):s.k;
    for(std::size_t first=0;first<row_count;first+=16*Warps) {
        const auto i0=first+warp*16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        namespace wm=nvcuda::wmma;
        using A=wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major>;
        using B=wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major>;
        using C=wm::fragment<wm::accumulator,16,16,16,float>;
        // The direct specialization has one accumulator and one-component
        // packs, not inactive residual fragments or padded 3-component arrays.
        C sums[Direct?1:3];
        wm::fill_fragment(sums[0],0.f);
        if constexpr(!Direct) {wm::fill_fragment(sums[1],0.f);wm::fill_fragment(sums[2],0.f);}
        bool unsafe=false;
        for(std::size_t p0=0;p0<reduction<Product>(s,b);p0+=16) {
            bool bad_a=false,bad_b=false;
            for(unsigned at=lane;at<256;at+=32) {
                const float value=left<Product>(s,in,work,b,h,i0+at/16,p0+at%16);
                if constexpr(Direct) {
                    packed.a[warp][0][at]=__float2bfloat16_rn(value);
                    bad_a=bad_a || !direct_safe(value);
                } else {
                    const auto x=wy_tensor::split(value);
                    packed.a[warp][0][at]=__float2bfloat16_rn(x.hi);
                    packed.a[warp][1][at]=__float2bfloat16_rn(x.mid);
                    packed.a[warp][2][at]=__float2bfloat16_rn(x.lo);bad_a=bad_a || !x.safe;
                }
            }
            // B (live state / RHS / dO) is packed once for all CTA warps.
            for(unsigned at=threadIdx.x;at<256;at+=32*Warps) {
                const float value=right<Product>(s,dout,live,rhs,b,h,vstart,p0+at%16,at/16);
                if constexpr(Direct) {
                    packed.b[0][at]=__float2bfloat16_rn(value);
                    bad_b=bad_b || !direct_safe(value);
                } else {
                    const auto x=wy_tensor::split(value);
                    packed.b[0][at]=__float2bfloat16_rn(x.hi);
                    packed.b[1][at]=__float2bfloat16_rn(x.mid);
                    packed.b[2][at]=__float2bfloat16_rn(x.lo);bad_b=bad_b || !x.safe;
                }
            }
            const bool unsafe_b=__syncthreads_or(bad_b)!=0;
            const bool unsafe_a=__any_sync(0xffffffffU,bad_a)!=0;
            unsafe=unsafe || unsafe_a || unsafe_b;
            if(!unsafe) {
                A a0;B b0;
                wm::load_matrix_sync(a0,packed.a[warp][0],16);
                wm::load_matrix_sync(b0,packed.b[0],16);
                if constexpr(!Direct) {
                    A a1,a2;B b1,b2;
                    wm::load_matrix_sync(a1,packed.a[warp][1],16);wm::load_matrix_sync(a2,packed.a[warp][2],16);
                    wm::load_matrix_sync(b1,packed.b[1],16);wm::load_matrix_sync(b2,packed.b[2],16);
                    wm::mma_sync(sums[2],a0,b2,sums[2]);wm::mma_sync(sums[2],a1,b1,sums[2]);
                    wm::mma_sync(sums[2],a2,b0,sums[2]);wm::mma_sync(sums[1],a0,b1,sums[1]);
                    wm::mma_sync(sums[1],a1,b0,sums[1]);
                }
                wm::mma_sync(sums[0],a0,b0,sums[0]);
            }
            __syncthreads();
        }
        if constexpr(!Direct)
            for(int at=0;at<sums[0].num_elements;++at) sums[0].x[at]+=(sums[1].x[at]+sums[2].x[at]);
        wm::store_matrix_sync(packed.output[warp],sums[0],16,wm::mem_row_major);
        __syncwarp();
        for(unsigned at=lane;at<256;at+=32) {
            const std::size_t i=i0+at/16,j=at%16;
            const float value=unsafe?strict_dot<Product>(s,in,work,dout,live,rhs,b,h,vstart,i,j):packed.output[warp][at];
            store<Product>(value,s,work,live,rhs,b,h,vstart,i,j);
        }
#else
        for(unsigned at=lane;at<256;at+=32) {
            const std::size_t i=i0+at/16,j=at%16;
            store<Product>(strict_dot<Product>(s,in,work,dout,live,rhs,b,h,vstart,i,j),
                           s,work,live,rhs,b,h,vstart,i,j);
        }
#endif
        // Stages that write live state only read RHS/dO, never live state as a
        // matrix operand. All row tiles are therefore independent in place.
        __syncthreads();
    }
}

template<bool Backward,int Warps,bool Direct=false> __global__ void boundary_kernel(wy::Shape s,
    wy::Inputs<float> all_in,float* all_work,const float* all_dout,
    const float* all_initial,float* all_final,std::size_t batches,
    std::size_t work_stride,std::size_t state_stride) {
    static_assert(Warps==1 || Warps==2 || Warps==4,"boundary WMMA supports 1, 2 or 4 warps");
    __shared__ Packed<Warps,Direct> packed;
    extern __shared__ double storage[];
    float* live=reinterpret_cast<float*>(storage);float* rhs=live+s.k*value_width;
    const wy::Layout a(s,Backward);const auto rows=s.n*s.h,nv=(s.v+15)/16;
    for(std::size_t part=blockIdx.x;part<batches*s.h*nv;part+=gridDim.x) {
        const auto sample=part/(s.h*nv),h=(part/nv)%s.h,vstart=(part%nv)*16;
        const std::size_t valid=s.v-vstart<16?s.v-vstart:16;
        const wy::Inputs<float> in{all_in.q?all_in.q+sample*rows*s.k:nullptr,
            all_in.k?all_in.k+sample*rows*s.k:nullptr,all_in.v?all_in.v+sample*rows*s.v:nullptr,
            all_in.alpha?all_in.alpha+sample*rows:nullptr,all_in.beta?all_in.beta+sample*rows:nullptr};
        float* work=all_work+sample*work_stride;
        const float* dout=all_dout?all_dout+sample*rows*s.v:nullptr;
        const float* initial=all_initial?all_initial+sample*state_stride:nullptr;
        float* final=all_final?all_final+sample*state_stride:nullptr;
        for(std::size_t at=threadIdx.x;at<s.k*value_width;at+=32*Warps) {
            const auto i=at/16,j=at%16;
            live[at]=j<valid && initial?initial[s.state(0,h,i,vstart+j)]:0;
            if(j<valid)work[(Backward?a.d_states:a.states)+s.state(Backward?s.blocks():0,h,i,vstart+j)]=live[at];
        }
        __syncthreads();
        for(std::size_t step=0;step<s.blocks();++step) {
            const auto b=Backward?s.blocks()-1-step:step;
            if constexpr(!Backward) {
                matrix<0,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
                matrix<1,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
            } else {
                matrix<2,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
                matrix<3,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
                wy_cooperative::backward_solve(s,work,rhs,b,h,s.length(b),value_width,valid);
                for(std::size_t at=threadIdx.x;at<s.length(b)*value_width;at+=32*Warps) {
                    const auto i=at/16,j=at%16;
                    if(j<valid)work[a.r+s.row(b,h,i)*s.v+vstart+j]=rhs[at];
                }
                __syncthreads();
                matrix<4,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
                matrix<5,Warps,Direct>(s,in,work,dout,live,rhs,b,h,vstart,packed);
            }
        }
        if(final)for(std::size_t at=threadIdx.x;at<s.k*value_width;at+=32*Warps) {
            const auto i=at/16,j=at%16;
            if(j<valid)final[s.state(0,h,i,vstart+j)]=live[at];
        }
        __syncthreads();
    }
}

inline std::size_t shared_bytes(const wy::Shape& s,int warps,bool direct_bf16=false) {
    if(warps!=1 && warps!=2 && warps!=4)throw std::invalid_argument("boundary Tensor Core warps must be 1, 2 or 4");
    const std::size_t fixed=direct_bf16?
        (warps==1?sizeof(Packed<1,true>):(warps==2?sizeof(Packed<2,true>):sizeof(Packed<4,true>))):
        (warps==1?sizeof(Packed<1>):(warps==2?sizeof(Packed<2>):sizeof(Packed<4>)));
    if(s.k>std::numeric_limits<std::size_t>::max()-s.c ||
       s.k+s.c>(std::numeric_limits<std::size_t>::max()-fixed)/(value_width*sizeof(float)))
        throw std::overflow_error("boundary Tensor Core shared memory overflow");
    return fixed+(s.k+s.c)*value_width*sizeof(float);
}
template<bool Backward,int Warps,bool Direct=false> inline void launch(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,const float* dout,const float* initial,float* final,
    std::size_t batches,std::size_t work_stride,std::size_t state_stride,std::size_t max_shared) {
    const auto total=shared_bytes(s,Warps,Direct),dynamic=(s.k+s.c)*value_width*sizeof(float);
    if(total>max_shared)throw std::invalid_argument("boundary Tensor Core tile exceeds shared-memory capacity");
    if(!s.n || !batches || !s.h || !s.v)return;
    if(total>48*1024)cuda_compute::cuda_check(cudaFuncSetAttribute(boundary_kernel<Backward,Warps,Direct>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,int(dynamic)),"opt in WY boundary Tensor Core shared memory");
    const unsigned grid=unsigned(std::min<std::size_t>(65535,batches*s.h*((s.v+15)/16)));
    boundary_kernel<Backward,Warps,Direct><<<grid,32*Warps,dynamic,stream>>>(s,in,work,dout,initial,final,batches,work_stride,state_stride);
    cuda_compute::cuda_check(cudaGetLastError(),Direct?"launch GDN WY fused direct BF16 boundary":"launch GDN WY fused BF16x6 boundary");
}
template<bool Backward,bool Direct=false> inline void dispatch_mode(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,const float* dout,const float* initial,float* final,
    std::size_t batches,std::size_t work_stride,std::size_t state_stride,std::size_t max_shared,int warps) {
    if(warps==1)launch<Backward,1,Direct>(stream,s,in,work,dout,initial,final,batches,work_stride,state_stride,max_shared);
    else if(warps==2)launch<Backward,2,Direct>(stream,s,in,work,dout,initial,final,batches,work_stride,state_stride,max_shared);
    else if(warps==4)launch<Backward,4,Direct>(stream,s,in,work,dout,initial,final,batches,work_stride,state_stride,max_shared);
    else throw std::invalid_argument("boundary Tensor Core warps must be 1, 2 or 4");
}
template<bool Backward> inline void dispatch(cudaStream_t stream,const wy::Shape& s,
    const wy::Inputs<float>& in,float* work,const float* dout,const float* initial,float* final,
    std::size_t batches,std::size_t work_stride,std::size_t state_stride,std::size_t max_shared,int warps,
    bool direct_bf16=false) {
    if(direct_bf16)dispatch_mode<Backward,true>(stream,s,in,work,dout,initial,final,batches,work_stride,state_stride,max_shared,warps);
    else dispatch_mode<Backward,false>(stream,s,in,work,dout,initial,final,batches,work_stride,state_stride,max_shared,warps);
}
inline void forward(cudaStream_t stream,const wy::Shape& s,const wy::Inputs<float>& in,float* work,
    const float* initial,float* final,std::size_t batches,std::size_t work_stride,
    std::size_t state_stride,std::size_t max_shared,int warps=1,bool direct_bf16=false) {
    dispatch<false>(stream,s,in,work,nullptr,initial,final,batches,work_stride,state_stride,max_shared,warps,direct_bf16);
}
inline void backward(cudaStream_t stream,const wy::Shape& s,const wy::Inputs<float>& in,float* work,
    const float* dout,const float* dfinal,float* dinitial,std::size_t batches,std::size_t work_stride,
    std::size_t state_stride,std::size_t max_shared,int warps=1,bool direct_bf16=false) {
    dispatch<true>(stream,s,in,work,dout,dfinal,dinitial,batches,work_stride,state_stride,max_shared,warps,direct_bf16);
}
} }
