#pragma once

#include "gdn_backend.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdn {

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max()/b)
        throw std::overflow_error("tensor size overflow");
    return a*b;
}

struct Schedule {
    std::size_t tokens=0, chunk_size=64, state_stride=1;
    int mode=0; // 0 prefill, 1 training, 2 one-token decode
};

struct RunStats {
    std::size_t parameter_scalars=0, cache_scalars=0, workspace_scalars=0;
    std::size_t hidden_checkpoint_scalars=0, state_checkpoint_scalars=0;
    std::size_t peak_allocated_bytes=0, chunks=0, recomputed_tokens=0;
    std::size_t forward_layer_calls=0, backward_layer_calls=0;
    std::size_t checkpoint_copy_bytes=0, prefetch_copy_bytes=0;
    double forward_ms=0, backward_ms=0;
};

template <class T> struct RunResult {
    std::vector<T> outputs, cache, dx, dparams, dinitial;
    RunStats stats;
};

// Allocations are outside all chunk/loop kernels. Destruction waits for both
// compute and transfer streams before freeing any source/destination buffers.
template <class T> class Arena {
    Backend<T>& backend;
    std::vector<T*> pointers;
public:
    std::size_t bytes=0;
    explicit Arena(Backend<T>& b): backend(b) {}
    ~Arena() {
        try { backend.synchronize(); } catch (...) {}
        for (T* p:pointers) { try { backend.release(p); } catch (...) {} }
    }
    T* get(std::size_t n) {
        const auto added=checked_mul(std::max<std::size_t>(1,n),sizeof(T));
        if (bytes>std::numeric_limits<std::size_t>::max()-added)
            throw std::overflow_error("arena byte count overflow");
        T* p=backend.allocate(n);
        try { pointers.push_back(p); } catch (...) { backend.release(p); throw; }
        bytes+=added;
        return p;
    }
};

template <class T> RunResult<T> run(
    Backend<T>& b, const Config& c, Schedule schedule,
    const std::vector<T>& params, const std::vector<T>& input,
    const std::vector<T>& initial, const std::vector<T>& dy,
    const std::vector<T>& dfinal) {
    if (!schedule.chunk_size || !schedule.state_stride || schedule.mode<0 || schedule.mode>2)
        throw std::invalid_argument("invalid schedule");
    if (schedule.mode==2) schedule.chunk_size=1;
    const bool training=schedule.mode==1;
    const std::size_t N=schedule.tokens,D=c.dim,L=c.loops;
    const std::size_t S=StateLayout(c).total,P=ParamLayout(c).total,ND=checked_mul(N,D);
    const std::size_t LS=checked_mul(L,S);
    if (params.size()!=P || input.size()!=ND || initial.size()!=LS ||
        dy.size()!=ND || dfinal.size()!=LS)
        throw std::invalid_argument("tensor length does not match configuration");
    RunResult<T> result;
    auto& stats=result.stats;
    stats.parameter_scalars=P; stats.cache_scalars=LS;
    if (!N) {
        result.cache=initial;
        if (training) { result.dinitial=dfinal; result.dparams.assign(P,T(0)); }
        return result;
    }
    const std::size_t C=std::min(schedule.chunk_size,N);
    if (C>std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("chunk exceeds kernel token range");
    const std::size_t chunks=1+(N-1)/C;
    const std::size_t checks=1+(chunks-1)/schedule.state_stride;
    const auto tail=N%C;
    const auto work_count=std::max(b.workspace_size(c,C,training),
                                  tail?b.workspace_size(c,tail,training):std::size_t(0));
    const auto CD=checked_mul(C,D);
    Arena<T> arena(b);
    T* p=arena.get(P); b.upload(p,params.data(),P);
    T* state=arena.get(LS); b.upload(state,initial.data(),LS);
    T* work=arena.get(work_count);
    T* hidden[2]={arena.get(CD),arena.get(CD)};
    T* state_temp=arena.get(S);
    // A single allocation holds h_0..h_L. No per-token matrix states survive
    // beyond the current chunk. Inference only keeps input and final output.
    const auto hidden_count=training?checked_mul(L+1,ND):checked_mul(2,ND);
    T* tape=arena.get(hidden_count); b.upload(tape,input.data(),ND);
    T* final_output=tape+(training?L:1)*ND;
    T* state_tape=nullptr;
    if (training) state_tape=arena.get(checked_mul(checked_mul(L,checks),S));
    stats.workspace_scalars=work_count;
    stats.hidden_checkpoint_scalars=training?hidden_count:0;
    stats.state_checkpoint_scalars=training?L*checks*S:0;
    stats.chunks=chunks;
    auto start=std::chrono::steady_clock::now();
    b.prepare_weights(p,P,0);
    for (std::size_t chunk=0; chunk<chunks; ++chunk) {
        const std::size_t begin=chunk*C,n=std::min(C,N-begin),count=n*D;
        b.wait_checkpoint(0); b.copy(hidden[0],tape+begin*D,count);
        int current=0;
        for (std::size_t loop=0; loop<L; ++loop) {
            if (training && chunk%schedule.state_stride==0)
                b.copy(state_tape+(loop*checks+chunk/schedule.state_stride)*S,state+loop*S,S);
            const int next=1-current;
            b.wait_checkpoint(next); // the old snapshot may still read this slot
            b.forward(c,int(n),p,hidden[current],state+loop*S,work,hidden[next],state_temp,false);
            ++stats.forward_layer_calls;
            b.copy(state+loop*S,state_temp,S);
            if (training) {
                b.checkpoint(tape+(loop+1)*ND+begin*D,hidden[next],count,next);
                stats.checkpoint_copy_bytes+=count*sizeof(T);
            }
            current=next;
        }
        if (!training) b.copy(final_output+begin*D,hidden[current],count);
    }
    b.synchronize(); // all checkpoint destinations become immutable here
    stats.forward_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    result.outputs.resize(ND); b.download(result.outputs.data(),final_output,ND);
    result.cache.resize(LS); b.download(result.cache.data(),state,LS);

    if (training) {
        // One shared gradient allocation; every parameter owner accumulates
        // its chunk reduction once. No separate full dW tensor per loop.
        T* dp=arena.get(P); b.zero(dp,P);
        T* gstate=arena.get(LS); b.upload(gstate,dfinal.data(),LS);
        T* gstate_temp=arena.get(S);
        T* grad[2]={arena.get(CD),arena.get(CD)};
        T* dy_full=arena.get(ND); b.upload(dy_full,dy.data(),ND);
        T* dx_full=arena.get(ND);
        T* entrance=arena.get(S);
        T* replay_next=arena.get(S);
        T* replay_output=arena.get(CD);
        T* staged[2]={arena.get(CD),arena.get(CD)};
        // Reverse chunk-major wavefront. Both dependencies are ready:
        // d hidden from loop+1, and state adjoint from the following chunk.
        // Only chunk-sized hidden gradients are live, even for long context.
        std::size_t task=0;
        b.prefetch(staged[0],tape+(L-1)*ND+(chunks-1)*C*D,
                   std::min(C,N-(chunks-1)*C)*D,0);
        start=std::chrono::steady_clock::now();
        for (std::size_t rev=chunks; rev>0; --rev) {
            const std::size_t chunk=rev-1,begin=chunk*C,n=std::min(C,N-begin),count=n*D;
            b.copy(grad[0],dy_full+begin*D,count);
            int current=0;
            for (std::size_t lr=L; lr>0; --lr,++task) {
                const std::size_t loop=lr-1;
                const int slot=int(task%2);
                b.wait_prefetch(slot);
                // Queue the next immutable hidden boundary before computing
                // this task, so transfers have independent work to overlap.
                if (loop>0 || chunk>0) {
                    const std::size_t nc=loop>0?chunk:chunk-1;
                    const std::size_t nl=loop>0?loop-1:L-1;
                    const std::size_t nn=std::min(C,N-nc*C);
                    b.prefetch(staged[1-slot],tape+nl*ND+nc*C*D,nn*D,1-slot);
                    stats.prefetch_copy_bytes+=nn*D*sizeof(T);
                }
                const std::size_t check=chunk/schedule.state_stride;
                b.copy(entrance,state_tape+(loop*checks+check)*S,S);
                // Sparse checkpoint restoration replays numeric forward only;
                // it does not backpropagate twice through these earlier chunks.
                for (std::size_t r=check*schedule.state_stride; r<chunk; ++r) {
                    const std::size_t rn=std::min(C,N-r*C);
                    b.forward(c,int(rn),p,tape+loop*ND+r*C*D,entrance,work,replay_output,replay_next,false);
                    b.copy(entrance,replay_next,S);
                    stats.recomputed_tokens+=rn;
                }
                b.forward(c,int(n),p,staged[slot],entrance,work,replay_output,replay_next);
                stats.recomputed_tokens+=n;
                const int next=1-current;
                b.backward(c,int(n),p,staged[slot],entrance,work,grad[current],gstate+loop*S,
                           grad[next],gstate_temp,dp);
                ++stats.backward_layer_calls;
                b.copy(gstate+loop*S,gstate_temp,S);
                current=next;
            }
            b.copy(dx_full+begin*D,grad[current],count);
        }
        stats.prefetch_copy_bytes+=std::min(C,N-(chunks-1)*C)*D*sizeof(T);
        b.synchronize();
        stats.backward_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        result.dx.resize(ND); b.download(result.dx.data(),dx_full,ND);
        result.dparams.resize(P); b.download(result.dparams.data(),dp,P);
        result.dinitial.resize(LS); b.download(result.dinitial.data(),gstate,LS);
    }
    stats.peak_allocated_bytes=arena.bytes;
    return result;
}
} // namespace gdn
