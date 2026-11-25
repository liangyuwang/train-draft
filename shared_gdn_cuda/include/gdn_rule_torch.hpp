#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__)
#define GDN_RULE_HD __host__ __device__
#else
#define GDN_RULE_HD
#endif

namespace gdn_torch {
namespace rule_detail {

// Canonical official-FLA layout: q/k [B,T,H,K], v/o [B,T,H,V],
// log-decay g and post-gate beta [B,T,H], state [B,H,K,V].
struct Shape {
    std::size_t batch, tokens, heads, key, value;
    GDN_RULE_HD std::size_t state_size() const { return key*value; }
    GDN_RULE_HD std::size_t heads_total() const { return batch*heads; }
    GDN_RULE_HD std::size_t chunks(std::size_t chunk) const {
        return tokens ? 1+(tokens-1)/chunk : 0;
    }
};

// One independent batch/head owner. This scalar baseline deliberately follows
// FLA's recurrence: decay first, predict from decayed state, delta write, read.
// q/k normalization and sigmoid are outside this raw operator contract.
template<class T> GDN_RULE_HD inline void forward_head(
    std::size_t owner, Shape s, const T* q, const T* k, const T* v,
    const T* g, const T* beta, const T* h0, T scale, std::size_t chunk,
    bool training, T* output, T* final, T* checkpoints) {
    const std::size_t batch=owner/s.heads, head=owner%s.heads;
    const std::size_t kv=s.state_size(), ck_count=s.chunks(chunk)+1;
    T* state=final+owner*kv;
    for (std::size_t ij=0;ij<kv;++ij) {
        state[ij]=h0[owner*kv+ij];
        if (training) checkpoints[(batch*ck_count*s.heads+head)*kv+ij]=state[ij];
    }
    for (std::size_t t=0;t<s.tokens;++t) {
        const std::size_t at=(batch*s.tokens+t)*s.heads+head;
        const T alpha=::exp(g[at]), b=beta[at];
        for (std::size_t ij=0;ij<kv;++ij) state[ij]*=alpha;
        for (std::size_t j=0;j<s.value;++j) {
            T prediction=0;
            for (std::size_t i=0;i<s.key;++i)
                prediction+=k[at*s.key+i]*state[i*s.value+j];
            const T error=v[at*s.value+j]-prediction;
            T readout=0;
            for (std::size_t i=0;i<s.key;++i) {
                T& cell=state[i*s.value+j];
                cell+=b*k[at*s.key+i]*error;
                readout+=(q[at*s.key+i]*scale)*cell;
            }
            output[at*s.value+j]=readout;
        }
        if (training && ((t+1)%chunk==0 || t+1==s.tokens)) {
            const std::size_t ck=1+t/chunk;
            for (std::size_t ij=0;ij<kv;++ij)
                checkpoints[((batch*ck_count+ck)*s.heads+head)*kv+ij]=state[ij];
        }
    }
}

// Per owner scratch: (min(chunk,T)+1)*K*V state replay + 2*V error arrays.
// No full-sequence per-token state tape is retained. dh0 doubles as the live
// state adjoint, carrying the terminal-state cotangent across every chunk.
template<class T> GDN_RULE_HD inline void backward_head(
    std::size_t owner, Shape s, const T* q, const T* k, const T* v,
    const T* g, const T* beta, const T* checkpoints,
    const T* doutput, const T* dfinal, T scale, std::size_t chunk,
    T* workspace, T* dq, T* dk, T* dv, T* dg, T* dbeta, T* dh0) {
    const std::size_t batch=owner/s.heads, head=owner%s.heads;
    const std::size_t kv=s.state_size(), chunks=s.chunks(chunk), ck_count=chunks+1;
    const std::size_t capacity=s.tokens<chunk?s.tokens:chunk;
    const std::size_t work_size=(capacity+1)*kv+2*s.value;
    T* states=workspace+owner*work_size;
    T* error=states+(capacity+1)*kv;
    T* derror=error+s.value;
    T* ds=dh0+owner*kv;
    for (std::size_t ij=0;ij<kv;++ij) ds[ij]=dfinal[owner*kv+ij];
    for (std::size_t reverse=chunks;reverse>0;--reverse) {
        const std::size_t ck=reverse-1, begin=ck*chunk;
        const std::size_t count=s.tokens-begin<chunk?s.tokens-begin:chunk;
        for (std::size_t ij=0;ij<kv;++ij)
            states[ij]=checkpoints[((batch*ck_count+ck)*s.heads+head)*kv+ij];
        // Recompute exactly this chunk from its saved entrance state.
        for (std::size_t local=0;local<count;++local) {
            const std::size_t at=(batch*s.tokens+begin+local)*s.heads+head;
            const T alpha=::exp(g[at]), b=beta[at];
            const T* previous=states+local*kv;
            T* next=states+(local+1)*kv;
            for (std::size_t ij=0;ij<kv;++ij) next[ij]=alpha*previous[ij];
            for (std::size_t j=0;j<s.value;++j) {
                T prediction=0;
                for (std::size_t i=0;i<s.key;++i)
                    prediction+=k[at*s.key+i]*next[i*s.value+j];
                const T e=v[at*s.value+j]-prediction;
                for (std::size_t i=0;i<s.key;++i)
                    next[i*s.value+j]+=b*k[at*s.key+i]*e;
            }
        }
        for (std::size_t reverse_local=count;reverse_local>0;--reverse_local) {
            const std::size_t local=reverse_local-1;
            const std::size_t at=(batch*s.tokens+begin+local)*s.heads+head;
            const T alpha=::exp(g[at]), b=beta[at];
            const T* previous=states+local*kv;
            const T* current=states+(local+1)*kv;
            for (std::size_t i=0;i<s.key;++i) {
                T dquery=0;
                for (std::size_t j=0;j<s.value;++j) {
                    const T dout=doutput[at*s.value+j];
                    dquery+=dout*current[i*s.value+j]*scale;
                    ds[i*s.value+j]+=(q[at*s.key+i]*scale)*dout;
                }
                dq[at*s.key+i]=dquery;
            }
            T db=0;
            for (std::size_t j=0;j<s.value;++j) {
                T prediction=0,dot=0;
                for (std::size_t i=0;i<s.key;++i) {
                    const T key=k[at*s.key+i];
                    prediction+=key*(alpha*previous[i*s.value+j]);
                    dot+=key*ds[i*s.value+j];
                }
                error[j]=v[at*s.value+j]-prediction;
                derror[j]=b*dot;
                dv[at*s.value+j]=derror[j];
                db+=dot*error[j];
            }
            T dlog_decay=0;
            for (std::size_t i=0;i<s.key;++i) {
                T dkey=0;
                const T key=k[at*s.key+i];
                for (std::size_t j=0;j<s.value;++j) {
                    const T decayed=alpha*previous[i*s.value+j];
                    const T adjoint=ds[i*s.value+j];
                    dkey+=b*adjoint*error[j]-decayed*derror[j];
                    const T ddecayed=adjoint-key*derror[j];
                    dlog_decay+=ddecayed*decayed;
                    ds[i*s.value+j]=alpha*ddecayed;
                }
                dk[at*s.key+i]=dkey;
            }
            dg[at]=dlog_decay;
            dbeta[at]=db;
        }
    }
}

} // namespace rule_detail
} // namespace gdn_torch

// CPU finite-difference checks can include the exact arithmetic above without
// installing PyTorch. This does not validate CUDA compilation or scheduling.
#ifndef GDN_RULE_MATH_ONLY
#include <torch/extension.h>
#include <cstdint>
#include <vector>
namespace gdn_torch {
std::vector<torch::Tensor> rule_forward(
    const torch::Tensor& q,const torch::Tensor& k,const torch::Tensor& v,
    const torch::Tensor& g,const torch::Tensor& beta,const torch::Tensor& h0,
    double scale,int64_t chunk_size,bool training);
std::vector<torch::Tensor> rule_backward(
    const torch::Tensor& q,const torch::Tensor& k,const torch::Tensor& v,
    const torch::Tensor& g,const torch::Tensor& beta,const torch::Tensor& h0,
    const torch::Tensor& checkpoints,const torch::Tensor& doutput,
    const torch::Tensor& dfinal,double scale,int64_t chunk_size);
} // namespace gdn_torch
#endif
