#pragma once
#include "gdn_types.hpp"
#include "gdn_wy_math.hpp"
#include <initializer_list>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gdn {
// Validate all shape products before constructing host/device offset layouts.
// The conservative allowance covers all fields, both layouts and FP64 bytes.
inline std::size_t planned_workspace_size(const Config& c,std::size_t n,bool training,int wy_chunk,std::size_t batches=1) {
    if (c.dim<1 || c.heads<1 || c.key_dim<1 || c.value_dim<1 || c.conv_size<1 || c.loops<1)
        throw std::invalid_argument("workspace dimensions must be positive");
    if (wy_chunk<0 || wy_chunk>64)
        throw std::invalid_argument("invalid WY microchunk for workspace");
    constexpr std::size_t limit=std::numeric_limits<std::size_t>::max()/(128*sizeof(double));
    const auto term=[](std::initializer_list<std::size_t> factors) {
        std::size_t value=1;
        for (auto factor:factors) {
            if (factor && value>limit/factor) throw std::overflow_error("GDN workspace size overflow");
            value*=factor;
        }
    };
    const auto h=std::size_t(c.heads),k=std::size_t(c.key_dim),v=std::size_t(c.value_dim);
    term({batches,n,std::size_t(c.dim)}); term({batches,n,h,k}); term({batches,n,h,v}); term({batches,h,k,v});
    const auto history=std::size_t(c.conv_size-1);
    if (n==std::numeric_limits<std::size_t>::max() || n>std::numeric_limits<std::size_t>::max()-history)
        throw std::overflow_error("GDN token count overflow");
    // Convolution gather jobs and external per-sample caches use n+history,
    // even when the forward workspace itself contains no history rows.
    term({batches,n+history,h,k}); term({batches,n+history,h,v});
    if (wy_chunk) {
        const auto micro=std::size_t(wy_chunk),blocks=n?1+(n-1)/micro:0;
        term({batches,blocks,h,micro,micro}); term({batches,blocks+1,h,k,v});
    } else if (training) term({batches,n+1,h,k,v});
    const auto base=WorkspaceLayout(c,n,training,wy_chunk,batches).total;
    return base+(wy_chunk?batches*wy::Layout(c,n,wy_chunk,training).total:0);
}
// Scratch for native BF16-storage GEMMs. Operands reuse two temporary arrays;
// the returned output staging buffer lets residual addition round only once.
// FP32/TF32 compute additionally promotes ONE matrix at a time, never a full
// persistent FP32 parameter shadow. Counts are in FP32 workspace elements.
struct MixedGemmLayout {
    std::size_t operand_capacity, second, output, total;
    MixedGemmLayout(const Config& c,std::size_t n,std::size_t batches,bool promote_weights) {
        const auto maximum=std::max({std::size_t(c.dim),c.q_width(),c.v_width(),std::size_t(c.heads)});
        const auto limit=std::numeric_limits<std::size_t>::max()/(8*sizeof(float));
        if (n && batches>limit/n) throw std::overflow_error("mixed rows overflow");
        const auto rows=n*batches;
        if (maximum && rows>limit/maximum) throw std::overflow_error("mixed activation scratch overflow");
        operand_capacity=rows*maximum;
        if (promote_weights) {
            if (maximum && std::size_t(c.dim)>limit/maximum) throw std::overflow_error("mixed matrix scratch overflow");
            operand_capacity=std::max(operand_capacity,std::size_t(c.dim)*maximum);
        }
        second=operand_capacity; output=2*operand_capacity;
        total=output+rows*std::size_t(c.dim);
    }
};
} // namespace gdn
