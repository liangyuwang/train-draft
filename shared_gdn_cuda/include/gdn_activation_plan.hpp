#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gdn {

// Backend outputs are densely packed [batch,tokens,dim]. A full-sequence tape
// has a different batch stride when tokens<sequence, except for a single row.
// No storage/compute precision or checkpoint policy depends on this decision.
struct ActivationOutputPlan {
    bool direct_final;
    bool save_checkpoint;
    bool copy_final;
    bool wait_hidden_slot;
};
inline ActivationOutputPlan activation_output_plan(std::size_t batch,std::size_t tokens,
    std::size_t sequence,std::size_t loop,std::size_t loops,bool training) {
    if (!batch || !tokens || tokens>sequence || !loops || loop>=loops)
        throw std::invalid_argument("invalid activation output shape/loop");
    const bool final=loop==loops-1;
    const bool direct=final && (batch==1 || tokens==sequence);
    return {direct,training && !direct,!training && final && !direct,!direct};
}
inline std::size_t activation_hidden_slots(std::size_t max_batch,std::size_t window,
    std::size_t sequence,std::size_t loops) {
    if (!max_batch || !window || !sequence || !loops)
        throw std::invalid_argument("invalid activation scratch shape");
    const bool packed=max_batch>1 && window<sequence;
    return std::min<std::size_t>(2,packed?loops:loops-1);
}

// Logical payload counters, never DRAM bytes or measured overlap. For D2D a
// payload byte is read at the source and written at the destination, possibly
// via caches. Callers record only operations actually enqueued by the binding.
struct ActivationIOStats {
    std::uint64_t hidden_checkpoint_calls=0,hidden_checkpoint_payload_bytes=0;
    std::uint64_t hidden_prefetch_calls=0,hidden_prefetch_payload_bytes=0;
    std::uint64_t direct_final_calls=0,direct_final_payload_bytes=0;
    std::uint64_t initial_hidden_copy_payload_bytes=0,state_checkpoint_payload_bytes=0;
    std::uint64_t module_recompute_calls=0,state_replay_calls=0;
    static void add(std::uint64_t& field,std::size_t elements,std::size_t bytes) {
        if (bytes && elements>(std::numeric_limits<std::uint64_t>::max()-field)/bytes)
            throw std::overflow_error("activation IO counter overflow");
        field+=std::uint64_t(elements)*bytes;
    }
    void checkpoint(std::size_t elements,std::size_t bytes) {
        add(hidden_checkpoint_payload_bytes,elements,bytes); ++hidden_checkpoint_calls;
    }
    void prefetch(std::size_t elements,std::size_t bytes) {
        add(hidden_prefetch_payload_bytes,elements,bytes); ++hidden_prefetch_calls;
    }
    void direct(std::size_t elements,std::size_t bytes) {
        add(direct_final_payload_bytes,elements,bytes); ++direct_final_calls;
    }
};
} // namespace gdn
