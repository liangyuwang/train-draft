#pragma once

// Six boundary matrix contractions. Shared by CUDA WMMA packing and host
// checks; state/adjoints and every destination remain FP32. No prefix inverse.
#include "gdn_wy_tensor_math.hpp"
namespace gdn { namespace wy_boundary_tensor {
constexpr std::size_t value_width=16;
// Direct mode avoids decomposition, but keeps out-of-range tiles on the FP32
// path. Share the dense kernels' guard for BF16 subnormals and for
// separately accumulated products overflowing FP32 before cancellation.
GDN_HD inline bool direct_safe(float value) {
    return wy_tensor::operand_parts<true>(value).safe;
}
template<int Product> GDN_HD inline std::size_t reduction(const wy::Shape& s,std::size_t b) {
    return Product==0 || Product==2?s.k:s.length(b);
}
template<int Product> GDN_HD inline float left(const wy::Shape& s,
    const wy::Inputs<float>& in,const float* work,std::size_t b,std::size_t h,
    std::size_t i,std::size_t p) {
    const wy::Layout a(s,Product>=2);const auto length=s.length(b);
    const auto row_count=Product==0 || Product==2 || Product==3?length:s.k;
    if(i>=row_count || p>=reduction<Product>(s,b)) return 0;
    if constexpr(Product==0) return work[a.w+s.row(b,h,i)*s.k+p];
    if constexpr(Product==1) return work[a.decay+s.matrix(b,h,length-1,p)]*in.k[s.row(b,h,p)*s.k+i];
    if constexpr(Product==2) return in.k[s.row(b,h,i)*s.k+p];
    if constexpr(Product==3) {
        if(p<i) return 0;
        const auto at=s.matrix(b,h,p,i);return work[a.decay+at]*work[a.qk+at];
    }
    if constexpr(Product==4) return work[a.prefix+s.row(b,h,p)]*in.q[s.row(b,h,p)*s.k+i];
    if constexpr(Product==5) return work[a.prefix+s.row(b,h,p)]*in.beta[s.row(b,h,p)]*in.k[s.row(b,h,p)*s.k+i];
    return 0;
}
template<int Product> GDN_HD inline float right(const wy::Shape& s,
    const float* dout,const float* live,const float* rhs,std::size_t b,std::size_t h,
    std::size_t vstart,std::size_t p,std::size_t j) {
    if(j>=value_width || vstart+j>=s.v || p>=reduction<Product>(s,b)) return 0;
    if constexpr(Product==0 || Product==2) return live[p*value_width+j];
    if constexpr(Product==1 || Product==5) return rhs[p*value_width+j];
    return dout[s.row(b,h,p)*s.v+vstart+j];
}
template<int Product> GDN_HD inline float strict_dot(const wy::Shape& s,
    const wy::Inputs<float>& in,const float* work,const float* dout,
    const float* live,const float* rhs,std::size_t b,std::size_t h,
    std::size_t vstart,std::size_t i,std::size_t j) {
    float value=0;
    for(std::size_t p=0;p<reduction<Product>(s,b);++p)
        value+=left<Product>(s,in,work,b,h,i,p)*right<Product>(s,dout,live,rhs,b,h,vstart,p,j);
    return value;
}
template<int Product> GDN_HD inline void store(float value,const wy::Shape& s,
    float* work,float* live,float* rhs,std::size_t b,std::size_t h,
    std::size_t vstart,std::size_t i,std::size_t j) {
    const wy::Layout a(s,Product>=2);const auto length=s.length(b);
    const auto row_count=Product==0 || Product==2 || Product==3?length:s.k;
    if(i>=row_count || j>=value_width || vstart+j>=s.v) return;
    const auto at=i*value_width+j;
    if constexpr(Product==0) {
        rhs[at]=work[a.u+s.row(b,h,i)*s.v+vstart+j]-value;
        work[a.u+s.row(b,h,i)*s.v+vstart+j]=rhs[at];
    } else if constexpr(Product==1) {
        live[at]=work[a.prefix+s.row(b,h,length-1)]*live[at]+value;
        work[a.states+s.state(b+1,h,i,vstart+j)]=live[at];
    } else if constexpr(Product==2) {
        rhs[at]=work[a.decay+s.matrix(b,h,length-1,i)]*value;
    } else if constexpr(Product==3) rhs[at]+=value;
    else if constexpr(Product==4) live[at]=work[a.prefix+s.row(b,h,length-1)]*live[at]+value;
    else {
        live[at]-=value;work[a.d_states+s.state(b,h,i,vstart+j)]=live[at];
    }
}
} }
