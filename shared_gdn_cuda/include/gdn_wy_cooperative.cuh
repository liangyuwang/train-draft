#pragma once
#include "gdn_wy_math.hpp"

namespace gdn { namespace wy_cooperative {
// One warp owns one RHS column. Each reverse-substitution dot is distributed
// across its lanes; columns never observe each other's partial solution.
// The caller launches whole warps and every CTA thread calls this function.
// Different reduction order from the serial strict path: FP32/FP64 throughout.
template<class T> __device__ inline void backward_solve(const wy::Shape& s,
    const T* work,T* rhs,std::size_t b,std::size_t h,std::size_t length,
    std::size_t tile,std::size_t valid_columns) {
    const wy::Layout a(s,true);
    const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32;
    for(std::size_t j=warp;j<valid_columns;j+=warps) {
        for(std::size_t stop=length;stop>0;--stop) {
            const auto i=stop-1;
            T sum=0;
            for(std::size_t r=i+1+lane;r<length;r+=32)
                sum+=work[a.lower+s.matrix(b,h,r,i)]*rhs[r*tile+j];
            for(unsigned delta=16;delta;delta/=2)
                sum+=__shfl_down_sync(0xffffffffU,sum,delta);
            if(!lane) rhs[i*tile+j]-=sum;
            __syncwarp();
        }
    }
    __syncthreads();
}
} }
