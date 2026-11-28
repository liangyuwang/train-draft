#pragma once

// Matrix indexing and FP32 epilogues shared by backward WMMA and host checks.
// Tensor products use residual BF16 expansions; state/work/adjoints never
// change storage precision. The unchanged scalar equations remain the fallback.
#include "gdn_wy_tensor_math.hpp"

namespace gdn { namespace wy_backward_tensor {

template<bool Local> GDN_HD inline std::size_t reduction(const wy::Shape& s) {
    return Local?s.c:s.v;
}
template<bool Local,int Product> GDN_HD inline float left(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,const float* dout,
    std::size_t b,std::size_t h,std::size_t i,std::size_t p) {
    if (i>=s.length(b) || p>=reduction<Local>(s)) return 0;
    const wy::Layout a(s,true);
    const auto row=s.row(b,h,i);
    if constexpr (!Local) {
        return (Product==0?dout:work+(Product==1?a.r:a.u))[row*s.v+p];
    } else {
        if (p>=s.length(b)) return 0;
        if constexpr (Product==0) {
            if (p>i) return 0;
            const auto at=s.matrix(b,h,i,p);
            return work[a.decay+at]*work[a.du_dot+at];
        } else if constexpr (Product==1) {
            if (p<i) return 0;
            const auto at=s.matrix(b,h,p,i);
            return work[a.decay+at]*work[a.du_dot+at];
        } else {
            // -(C+C^T), C_ij=beta_i D_ij (R U^T)_ij, strictly lower.
            // Only one side can be nonzero, so no extra FP32 addition occurs.
            if (p==i) return 0;
            const auto r=i>p?i:p,c=i>p?p:i;
            const auto at=s.matrix(b,h,r,c);
            return -(in.beta[s.row(b,h,r)]*work[a.decay+at]*work[a.ru_dot+at]);
        }
    }
}
template<bool Local,int Operand> GDN_HD inline float right(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,
    std::size_t b,std::size_t h,std::size_t p,std::size_t j) {
    if (j>=s.k || p>=reduction<Local>(s)) return 0;
    if constexpr (Local) {
        if (p>=s.length(b)) return 0;
        return (Operand==0?in.k:in.q)[s.row(b,h,p)*s.k+j];
    } else {
        const wy::Layout a(s,true);
        return work[(Operand==0?a.states:a.d_states)+s.state(b+(Operand==1),h,j,p)];
    }
}
template<bool Local,int Product> GDN_HD inline float strict_dot(
    const wy::Shape& s,const wy::Inputs<float>& in,const float* work,const float* dout,
    std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    constexpr int operand=Local?(Product==1?1:0):(Product==2?1:0);
    float result=0;
    for (std::size_t p=0;p<reduction<Local>(s);++p)
        result+=left<Local,Product>(s,in,work,dout,b,h,i,p)*right<Local,operand>(s,in,work,b,h,p,j);
    return result;
}
template<bool Local> GDN_HD inline void store(
    float x,float y,float z,const wy::Shape& s,const wy::Inputs<float>& in,float* work,
    const wy::Gradients<float>& grad,std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    if (i>=s.length(b) || j>=s.k) return;
    const wy::Layout a(s,true);
    const auto row=s.row(b,h,i),at=row*s.k+j;
    if constexpr (Local) {
        grad.dq[at]=work[a.prefix+row]*work[a.sdo+at]+x;
        const float base=work[a.decay+s.matrix(b,h,s.length(b)-1,i)]*grad.dk[at]
            -in.beta[row]*work[a.prefix+row]*work[a.w+at];
        grad.dk[at]=(base+y)+z;
    } else {
        work[a.sdo+at]=x;work[a.w+at]=y;grad.dk[at]=z;
    }
}
template<bool Local> GDN_HD inline void store_strict(
    const wy::Shape& s,const wy::Inputs<float>& in,float* work,const float* dout,
    const wy::Gradients<float>& grad,std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    if (i>=s.length(b) || j>=s.k) return;
    const auto row=s.row(b,h,i);
    if constexpr (Local) {
        const auto width=2*s.k+s.v+1;
        wy::local_gradient_job(row*width+j,s,in,work,grad);
        wy::local_gradient_job(row*width+s.k+j,s,in,work,grad);
    } else wy::state_product_job(row*s.k+j,s,in,work,dout,grad);
}

} } // namespace gdn::wy_backward_tensor
