#pragma once

// Row-tiled reduction of the nonmatrix shared-parameter gradients. All partials
// and the persistent accumulator have type T (FP32 for both FP32/BF16 storage).
// This changes summation order only; phase 7 in gdn_math.hpp is the independent
// serial reference. Matrix gradients remain owned by their GEMM implementation.
#include "gdn_math.hpp"
#include <limits>
#include <stdexcept>

namespace gdn { namespace parameter_reduce {

constexpr std::size_t row_tile=256;
constexpr unsigned threads=128;

inline std::size_t multiply(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::overflow_error("parameter reduction workspace size overflow");
    return a*b;
}
struct Plan {
    std::size_t rows,parameters,tiles,elements,rows_per_tile;
    Plan(const Config& c,std::size_t n,std::size_t batches,std::size_t tile_rows=row_tile)
        : rows_per_tile(tile_rows) {
        if (rows_per_tile!=128 && rows_per_tile!=256 && rows_per_tile!=512)
            throw std::invalid_argument("parameter gradient row tile must be 128, 256 or 512");
        const ParamLayout a(c);
        rows=multiply(n,batches);
        parameters=a.q+(a.total-a.beta_bias);
        tiles=rows?1+(rows-1)/rows_per_tile:0;
        elements=multiply(parameters,tiles);
    }
};
inline bool eligible(std::size_t n,std::size_t batches) {
    return n>1 && multiply(n,batches)>=512; // Selection threshold is independent of tuning granularity.
}
GDN_HD inline std::size_t parameter_index(const ParamLayout& a,std::size_t compressed) {
    return compressed<a.q?compressed:a.beta_bias+compressed-a.q;
}
GDN_HD inline bool used_parameter(const ParamLayout& a,std::size_t index) {
    return index<a.D || index>=a.dt_bias; // Official D is registered but unused.
}

template<class T,class Storage> GDN_HD inline T partial_sum(
    std::size_t compressed,std::size_t tile,const Config& c,std::size_t n,
    std::size_t batches,int wy_chunk,const Storage* input,const T* si,const T* w,
    std::size_t rows_per_tile=row_tile) {
    const ParamLayout a(c); const StateLayout s(c);
    const WorkspaceLayout b(c,n,true,wy_chunk,batches);
    const std::size_t job=parameter_index(a,compressed),rows=n*batches;
    const std::size_t begin=tile*rows_per_tile,remaining=rows-begin;
    const std::size_t end=begin+(remaining<rows_per_tile?remaining:rows_per_tile);
    const std::size_t d=c.dim,hcount=c.heads,vd=c.value_dim,qn=c.q_width(),vn=c.v_width();
    const ReadStorage<T,Storage> x{input};
    T sum=0;
    if (job<a.out_norm) {
        const std::size_t i=job-a.in_norm;
        for (std::size_t t=begin;t<end;++t)
            sum+=w[b.d_z+t*d+i]*x[t*d+i]*w[b.inv_x+t];
    } else if (job<a.q) {
        const std::size_t j=job-a.out_norm;
        for (std::size_t t=begin;t<end;++t) for (std::size_t h=0;h<hcount;++h) {
            const std::size_t at=t*vn+h*vd+j;
            sum+=w[b.d_mixed+at]*silu(w[b.gate+at])*w[b.readout+at]*w[b.inv_r+t*hcount+h];
        }
    } else if (job<a.conv_q) {
        std::size_t h,go;
        if (job<a.A_log) { h=job-a.beta_bias;go=b.d_beta_logit; }
        else if (job<a.D) { h=job-a.A_log;go=b.d_A_log; }
        else if (job<a.dt_bias) return T(0);
        else { h=job-a.dt_bias;go=b.d_dt; }
        for (std::size_t t=begin;t<end;++t) sum+=w[go+t*hcount+h];
    } else {
        std::size_t po,raw,pre,hoff,width;
        if (job<a.conv_k) { po=a.conv_q;raw=b.raw_q;pre=b.d_pre_q;hoff=s.conv_q;width=qn; }
        else if (job<a.conv_v) { po=a.conv_k;raw=b.raw_k;pre=b.d_pre_k;hoff=s.conv_k;width=qn; }
        else { po=a.conv_v;raw=b.raw_v;pre=b.d_pre_v;hoff=s.conv_v;width=vn; }
        const std::size_t channel=(job-po)/c.conv_size,tap=(job-po)%c.conv_size;
        const int history=c.conv_size-1;
        for (std::size_t t=begin;t<end;++t) {
            const std::size_t sample=t/n,local=t%n;
            const long long pos=static_cast<long long>(local)-history+static_cast<long long>(tap);
            sum+=w[pre+t*width+channel]*history_value(w+raw+sample*n*width,
                si?si+sample*s.total:nullptr,hoff,width,history,pos,channel);
        }
    }
    return sum;
}

template<class T> GDN_HD inline void finalize(
    std::size_t compressed,const ParamLayout& a,std::size_t parameters,
    std::size_t tiles,const T* partials,T* dp) {
    const std::size_t job=parameter_index(a,compressed);
    if (!used_parameter(a,job)) return;
    T sum=0;
    for (std::size_t tile=0;tile<tiles;++tile) sum+=partials[tile*parameters+compressed];
    dp[job]+=sum;
}

} } // namespace gdn::parameter_reduce
