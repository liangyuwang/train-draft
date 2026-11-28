#pragma once

// Indexing/epilogues shared by the real WMMA kernels and host numerical checks.
// This does not emulate Tensor Core accumulation order or hardware timing.
#include "gdn_wy_math.hpp"
#include "gdn_bfloat16.hpp"

namespace gdn { namespace wy_tensor {

struct Expansion { float hi,mid,lo; bool safe; };
GDN_HD inline Expansion split(float value) {
    const float hi=float(BFloat16(value));
    const float mid=float(BFloat16(value-hi));
    const float lo=float(BFloat16((value-hi)-mid));
    const float magnitude=value<0?-value:value;
    // Guard residual/subnormal flushing and overflow of separate main/cross
    // sums. K/V are int32-bounded: operands <=2^46 give absolute main sum
    // <=2^123 even at the largest reduction width, below FP32 overflow. A
    // whole output tile falls back to strict FP32 outside this range.
    const bool safe=value==0 || (magnitude>=0x1p-100f && magnitude<=0x1p+46f);
    return {hi,mid,lo,safe};
}

// Direct BF16 keeps the FP32 destinations/state, but deliberately rounds each
// dense-product operand once. Its smaller register/shared footprint is a real
// arithmetic variant, not the precision-preserving six-product expansion.
template<bool Direct> struct OperandParts { float value[Direct?1:3]; bool safe; };
template<bool Direct> GDN_HD inline OperandParts<Direct> operand_parts(float value) {
    if constexpr (Direct) {
        const float magnitude=value<0?-value:value;
        // Avoid BF16 subnormal flushing and a separately accumulated product
        // overflow. The upper bound covers int32-bounded reduction widths.
        return {{value},value==0 || (magnitude>=0x1p-126f && magnitude<=0x1p+46f)};
    } else {
        const auto e=split(value);
        return {{e.hi,e.mid,e.lo},e.safe};
    }
}
template<bool Direct,class Fragment> struct ProductAccumulator;
template<class Fragment> struct ProductAccumulator<true,Fragment> { Fragment main; };
template<class Fragment> struct ProductAccumulator<false,Fragment> { Fragment main,cross,residual; };

// Stage 0: KK^T and QK^T; stage 2: masked (D*QK)*U;
// stage 3: dO*U^T and R*U^T. All arrays, products and destinations remain FP32.
template<int Stage> GDN_HD inline std::size_t columns(const wy::Shape& s) {
    return Stage==2?s.v:s.c;
}
template<int Stage> GDN_HD inline std::size_t reduction(const wy::Shape& s) {
    return Stage==0?s.k:(Stage==2?s.c:s.v);
}
template<int Stage,int Product> GDN_HD inline float left(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,const float* dout,
    std::size_t b,std::size_t h,std::size_t i,std::size_t p) {
    if (i>=s.length(b) || p>=reduction<Stage>(s)) return 0;
    const wy::Layout a(s,Stage==3);
    const auto row=s.row(b,h,i);
    if constexpr (Stage==0) return (Product==0?in.k:in.q)[row*s.k+p];
    else if constexpr (Stage==2) {
        if (p>i) return 0;
        const auto at=s.matrix(b,h,i,p);
        return work[a.decay+at]*work[a.qk+at];
    } else return (Product==0?dout:work+a.r)[row*s.v+p];
}
template<int Stage> GDN_HD inline float right(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,
    std::size_t b,std::size_t h,std::size_t p,std::size_t j) {
    if (p>=reduction<Stage>(s) || j>=columns<Stage>(s)) return 0;
    if constexpr (Stage==0) {
        return j<s.length(b)?in.k[s.row(b,h,j)*s.k+p]:0;
    } else {
        const wy::Layout a(s,Stage==3);
        if constexpr (Stage==2) return p<s.length(b)?work[a.u+s.row(b,h,p)*s.v+j]:0;
        else return j<s.length(b)?work[a.u+s.row(b,h,j)*s.v+p]:0;
    }
}

template<int Stage,int Product> GDN_HD inline float strict_dot(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,const float* dout,
    std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    float value=0;
    for (std::size_t p=0;p<reduction<Stage>(s);++p)
        value+=left<Stage,Product>(s,in,work,dout,b,h,i,p)*right<Stage>(s,in,work,b,h,p,j);
    return value;
}

template<int Stage,int Product> GDN_HD inline void store(
    float value,const wy::Shape& s,const wy::Inputs<float>& in,float* work,float* output,
    std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    const wy::Layout a(s,Stage==3);
    const auto length=s.length(b);
    if constexpr (Stage==2) {
        if (i>=length || j>=s.v) return;
        const auto row=s.row(b,h,i);
        // Preserve the FP32 state contraction; never pack S into BF16.
        float state_readout=0;
        for (std::size_t p=0;p<s.k;++p)
            state_readout+=in.q[row*s.k+p]*work[a.states+s.state(b,h,p,j)];
        output[row*s.v+j]=work[a.prefix+row]*state_readout+value;
    } else {
        if (i>=s.c || j>=s.c) return;
        const auto at=s.matrix(b,h,i,j);
        const bool valid=i<length && j<=i;
        if constexpr (Stage==3) {
            work[(Product==0?a.du_dot:a.ru_dot)+at]=valid?value:0;
        } else if constexpr (Product==1) {
            work[a.qk+at]=valid?value:0;
        } else {
            float decay=0;
            if (valid) {
                decay=1;
                for (std::size_t r=j+1;r<=i;++r) decay*=in.alpha[s.row(b,h,r)];
                if (!j) {
                    float prefix=1;
                    for (std::size_t r=0;r<=i;++r) prefix*=in.alpha[s.row(b,h,r)];
                    work[a.prefix+s.row(b,h,i)]=prefix;
                }
            }
            work[a.gram+at]=valid?value:0;
            work[a.decay+at]=decay;
            work[a.lower+at]=valid && j<i?in.beta[s.row(b,h,i)]*decay*value:0;
        }
    }
}

} } // namespace gdn::wy_tensor
