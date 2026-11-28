#pragma once
#include "gdn_types.hpp"
#include "gdn_wy_math.hpp"
#include <initializer_list>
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
} // namespace gdn
