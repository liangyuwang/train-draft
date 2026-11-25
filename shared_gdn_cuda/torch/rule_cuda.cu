// Raw official-FLA GDN contract, CUDA correctness baseline.
// Uses the caller's PyTorch stream; temporary tensors share that stream and are
// protected by the caching allocator. No private stream or host synchronization.
#include "gdn_rule_torch.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>

namespace gdn_torch {
namespace {
using torch::Tensor;
using rule_detail::Shape;
using Size=std::size_t;

Size multiply(Size a,Size b) {
    TORCH_CHECK(!b || a<=Size(std::numeric_limits<int64_t>::max())/b,"GDN rule shape overflows int64");
    return a*b;
}
void same_tensor(const Tensor& t,const Tensor& q,const char* name) {
    TORCH_CHECK(t.defined() && t.is_cuda(),name," must be a CUDA tensor");
    TORCH_CHECK(t.device()==q.device() && t.scalar_type()==q.scalar_type(),name," must match q device/dtype");
    TORCH_CHECK(t.layout()==c10::kStrided && t.is_contiguous(),name," must be a contiguous strided tensor");
}
Shape validate(const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
               const Tensor& beta,const Tensor& h0,double scale,int64_t chunk) {
    TORCH_CHECK(q.defined() && q.is_cuda(),"q must be a CUDA tensor");
    TORCH_CHECK(q.scalar_type()==torch::kFloat32 || q.scalar_type()==torch::kFloat64,
                "raw native GDN rule supports float32/float64, not BF16 yet");
    same_tensor(q,q,"q"); same_tensor(k,q,"k"); same_tensor(v,q,"v");
    same_tensor(g,q,"g"); same_tensor(beta,q,"beta"); same_tensor(h0,q,"h0");
    TORCH_CHECK(q.dim()==4 && q.size(0)>0 && q.size(2)>0 && q.size(3)>0,
                "q must be [B,T,H,K], B/H/K positive");
    TORCH_CHECK(k.sizes()==q.sizes(),"k shape must equal q shape");
    TORCH_CHECK(v.dim()==4 && v.size(0)==q.size(0) && v.size(1)==q.size(1) &&
                v.size(2)==q.size(2) && v.size(3)>0,"v must be [B,T,H,V]");
    TORCH_CHECK(g.dim()==3 && g.size(0)==q.size(0) && g.size(1)==q.size(1) &&
                g.size(2)==q.size(2),"g must be scalar log-decay [B,T,H]");
    TORCH_CHECK(beta.sizes()==g.sizes(),"beta must be post-gate scalar [B,T,H]");
    TORCH_CHECK(h0.dim()==4 && h0.size(0)==q.size(0) && h0.size(1)==q.size(2) &&
                h0.size(2)==q.size(3) && h0.size(3)==v.size(3),"h0 must be [B,H,K,V]");
    TORCH_CHECK(std::isfinite(scale),"scale must be finite");
    TORCH_CHECK(chunk>0 && chunk<=std::numeric_limits<int>::max(),"chunk_size must be a positive int32");
    Shape s{Size(q.size(0)),Size(q.size(1)),Size(q.size(2)),Size(q.size(3)),Size(v.size(3))};
    const Size owners=multiply(s.batch,s.heads),kv=multiply(s.key,s.value);
    multiply(multiply(owners,kv),s.chunks(chunk)+1);
    const Size capacity=std::min(Size(chunk),s.tokens);
    const Size states=multiply(capacity+1,kv);
    // Factor four conservatively covers the two V scratch arrays and bytes.
    multiply(multiply(owners,states),4*sizeof(double));
    return s;
}
unsigned blocks(Size owners) { return unsigned(std::min<Size>(65535,(owners+127)/128)); }

template<class T> __global__ void forward_kernel(
    Shape s,const T* q,const T* k,const T* v,const T* g,const T* beta,
    const T* h0,T scale,Size chunk,bool training,T* o,T* ht,T* checkpoints) {
    for (Size owner=Size(blockIdx.x)*blockDim.x+threadIdx.x; owner<s.heads_total();
         owner+=Size(blockDim.x)*gridDim.x)
        rule_detail::forward_head(owner,s,q,k,v,g,beta,h0,scale,chunk,training,o,ht,checkpoints);
}
template<class T> __global__ void backward_kernel(
    Shape s,const T* q,const T* k,const T* v,const T* g,const T* beta,
    const T* checkpoints,const T* doutput,const T* dfinal,T scale,Size chunk,
    T* workspace,T* dq,T* dk,T* dv,T* dg,T* dbeta,T* dh0) {
    for (Size owner=Size(blockIdx.x)*blockDim.x+threadIdx.x; owner<s.heads_total();
         owner+=Size(blockDim.x)*gridDim.x)
        rule_detail::backward_head(owner,s,q,k,v,g,beta,checkpoints,doutput,dfinal,scale,chunk,
                                   workspace,dq,dk,dv,dg,dbeta,dh0);
}

template<class T> std::vector<Tensor> forward_typed(
    Shape s,const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
    const Tensor& beta,const Tensor& h0,double scale,Size chunk,bool training) {
    const auto options=q.options().requires_grad(false);
    auto o=torch::empty_like(v,options),ht=torch::empty_like(h0,options);
    auto checkpoints=training?torch::empty({int64_t(s.batch),int64_t(s.chunks(chunk)+1),
        int64_t(s.heads),int64_t(s.key),int64_t(s.value)},options):torch::empty({0},options);
    const auto stream=c10::cuda::getCurrentCUDAStream(q.get_device());
    forward_kernel<T><<<blocks(s.heads_total()),128,0,stream.stream()>>>(
        s,q.data_ptr<T>(),k.data_ptr<T>(),v.data_ptr<T>(),g.data_ptr<T>(),beta.data_ptr<T>(),
        h0.data_ptr<T>(),T(scale),chunk,training,o.data_ptr<T>(),ht.data_ptr<T>(),
        training?checkpoints.data_ptr<T>():nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o,ht,checkpoints};
}

template<class T> std::vector<Tensor> backward_typed(
    Shape s,const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
    const Tensor& beta,const Tensor& h0,const Tensor& checkpoints,
    const Tensor& doutput,const Tensor& dfinal,double scale,Size chunk) {
    const auto options=q.options().requires_grad(false);
    auto dq=torch::empty_like(q,options),dk=torch::empty_like(k,options),dv=torch::empty_like(v,options);
    auto dg=torch::empty_like(g,options),db=torch::empty_like(beta,options),dh0=torch::empty_like(h0,options);
    const Size capacity=std::min(chunk,s.tokens);
    auto work=torch::empty({int64_t(s.heads_total()),int64_t((capacity+1)*s.state_size()+2*s.value)},options);
    const auto stream=c10::cuda::getCurrentCUDAStream(q.get_device());
    backward_kernel<T><<<blocks(s.heads_total()),128,0,stream.stream()>>>(
        s,q.data_ptr<T>(),k.data_ptr<T>(),v.data_ptr<T>(),g.data_ptr<T>(),beta.data_ptr<T>(),
        checkpoints.data_ptr<T>(),doutput.data_ptr<T>(),dfinal.data_ptr<T>(),T(scale),chunk,
        work.data_ptr<T>(),dq.data_ptr<T>(),dk.data_ptr<T>(),dv.data_ptr<T>(),dg.data_ptr<T>(),
        db.data_ptr<T>(),dh0.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq,dk,dv,dg,db,dh0};
}
} // namespace

std::vector<Tensor> rule_forward(
    const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
    const Tensor& beta,const Tensor& h0,double scale,int64_t chunk_size,bool training) {
    const Shape s=validate(q,k,v,g,beta,h0,scale,chunk_size);
    const c10::cuda::CUDAGuard guard(q.device());
    if (q.scalar_type()==torch::kFloat32)
        return forward_typed<float>(s,q,k,v,g,beta,h0,scale,chunk_size,training);
    return forward_typed<double>(s,q,k,v,g,beta,h0,scale,chunk_size,training);
}

std::vector<Tensor> rule_backward(
    const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
    const Tensor& beta,const Tensor& h0,const Tensor& checkpoints,
    const Tensor& doutput,const Tensor& dfinal,double scale,int64_t chunk_size) {
    const Shape s=validate(q,k,v,g,beta,h0,scale,chunk_size);
    same_tensor(checkpoints,q,"checkpoints"); same_tensor(doutput,q,"doutput"); same_tensor(dfinal,q,"dfinal");
    TORCH_CHECK(doutput.sizes()==v.sizes(),"doutput shape must equal v shape");
    TORCH_CHECK(dfinal.sizes()==h0.sizes(),"dfinal shape must equal h0 shape");
    TORCH_CHECK(checkpoints.dim()==5 && checkpoints.size(0)==int64_t(s.batch) &&
        checkpoints.size(1)==int64_t(s.chunks(chunk_size)+1) && checkpoints.size(2)==int64_t(s.heads) &&
        checkpoints.size(3)==int64_t(s.key) && checkpoints.size(4)==int64_t(s.value),
        "checkpoint tensor shape does not match this forward/chunk schedule");
    const c10::cuda::CUDAGuard guard(q.device());
    if (q.scalar_type()==torch::kFloat32)
        return backward_typed<float>(s,q,k,v,g,beta,h0,checkpoints,doutput,dfinal,scale,chunk_size);
    return backward_typed<double>(s,q,k,v,g,beta,h0,checkpoints,doutput,dfinal,scale,chunk_size);
}
} // namespace gdn_torch
