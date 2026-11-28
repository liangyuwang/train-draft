#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace gdn {

// Pure host arithmetic: a requested cache window is a bounded, explicit slice
// of the weight allocation, never a claim that arbitrary weights fit in L2.
struct WeightCachePlan {
    std::size_t total_bytes=0, offset_bytes=0, window_bytes=0;
    std::size_t l2_budget_bytes=0, persisting_bytes=0;
    bool policy_supported=false, full_coverage=false;
};

inline WeightCachePlan plan_weight_cache(
    std::size_t weights, std::size_t device_l2, std::size_t max_persisting,
    std::size_t max_window, double fraction, std::size_t requested_window,
    std::size_t offset, bool request_persistence) {
    if (!std::isfinite(fraction) || fraction<=0 || fraction>1)
        throw std::invalid_argument("l2_fraction must be finite and in (0, 1]");
    // BF16 allocations can end in a two-byte tail. Only the prewarm read
    // address and window must be word-aligned, not the allocation length.
    // Round the bounded window down below; an uncovered tail is valid.
    if (offset%4)
        throw std::invalid_argument("L2 offset must be 4-byte aligned");
    if (offset>weights || (weights && offset==weights))
        throw std::invalid_argument("L2 window offset is outside the weight allocation");
    WeightCachePlan p;
    p.total_bytes=weights; p.offset_bytes=offset;
    p.policy_supported=max_persisting!=0 && max_window!=0;
    p.l2_budget_bytes=(fraction==1.0?device_l2:
        static_cast<std::size_t>(static_cast<long double>(device_l2)*fraction));
    p.l2_budget_bytes-=p.l2_budget_bytes%4;
    std::size_t cap=p.l2_budget_bytes;
    if (requested_window) cap=std::min(cap,requested_window);
    if (request_persistence && p.policy_supported)
        cap=std::min(cap,std::min(max_persisting,max_window));
    p.window_bytes=std::min(weights-offset,cap);
    p.window_bytes-=p.window_bytes%4;
    p.persisting_bytes=request_persistence && p.policy_supported?p.window_bytes:0;
    p.full_coverage=(offset==0 && p.window_bytes==weights);
    return p;
}

} // namespace gdn
