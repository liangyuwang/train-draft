// Tensor-only PyTorch binding for the CUDA GDN correctness backend.
// No tensor values travel through CPU vectors or files. All allocations below
// use PyTorch's allocator and all GDN arithmetic runs in backend_cuda.cu.
//
// Deliberately synchronous API: synchronize PyTorch's current stream before
// using its tensors on the backend's private streams, then synchronize both
// backend streams before return/destruction. This also protects caching-
// allocator lifetimes without pretending cross-stream record_stream support.
// It does not support CUDA graph capture or higher-order autograd.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "gdn_backend.hpp"
#include "gdn_rule_torch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {
using torch::Tensor;
using Size = std::size_t;

Size mul(Size a, Size b) {
    TORCH_CHECK(!b || a <= Size(std::numeric_limits<int64_t>::max())/b,
                "GDN tensor size exceeds int64 range");
    return a*b;
}
int64_t dim(Size n) {
    TORCH_CHECK(n <= Size(std::numeric_limits<int64_t>::max()), "GDN size exceeds int64");
    return static_cast<int64_t>(n);
}

gdn::Config configuration(const std::vector<int64_t>& values, double epsilon) {
    TORCH_CHECK(values.size()==6, "config must be [dim, heads, key_dim, value_dim, loops, conv_size]");
    for (auto value:values)
        TORCH_CHECK(value>0 && value<=std::numeric_limits<int>::max(),
                    "config dimensions must be positive integers in int32 range");
    TORCH_CHECK(std::isfinite(epsilon) && epsilon>0, "norm epsilon must be finite and positive");
    gdn::Config c;
    c.dim=int(values[0]); c.heads=int(values[1]); c.key_dim=int(values[2]);
    c.value_dim=int(values[3]); c.loops=int(values[4]); c.conv_size=int(values[5]);
    c.norm_epsilon=epsilon;
    const Size q=mul(c.heads,c.key_dim),v=mul(c.heads,c.value_dim);
    // Conservative bounds cover layout additions before constructors execute.
    for (Size count:{mul(q,c.dim),mul(v,c.dim),mul(q,c.value_dim),
                     mul(q,c.conv_size),mul(v,c.conv_size),mul(c.heads,c.dim)})
        mul(count,128);
    mul(mul(q,c.value_dim),Size(c.loops)*128);
    mul(mul(q+q+v,c.conv_size),Size(c.loops)*128);
    return c;
}

void tensor_check(const Tensor& t,const Tensor& anchor,const char* name) {
    TORCH_CHECK(t.defined(),name," must be a tensor");
    TORCH_CHECK(t.is_cuda(),name," must be on CUDA");
    TORCH_CHECK(t.device()==anchor.device(),name," must be on the same CUDA device");
    TORCH_CHECK(t.scalar_type()==anchor.scalar_type(),name," dtype differs from parameters");
    TORCH_CHECK(t.is_contiguous(),name," must be contiguous");
    TORCH_CHECK(t.layout()==c10::kStrided,name," must be strided");
}
void parameter_check(const Tensor& p,const gdn::Config& c) {
    TORCH_CHECK(p.defined() && p.is_cuda(),"parameters must be a CUDA tensor");
    TORCH_CHECK(p.scalar_type()==torch::kFloat32 || p.scalar_type()==torch::kFloat64,
                "this CUDA baseline supports float32 and float64 only");
    tensor_check(p,p,"parameters");
    TORCH_CHECK(p.dim()==1 && p.numel()==dim(gdn::ParamLayout(c).total),
                "flat parameter tensor has incorrect shape");
}
void schedule_check(int64_t chunk,int64_t stride) {
    TORCH_CHECK(chunk>0 && chunk<=std::numeric_limits<int>::max(),
                "chunk_size must be a positive int32");
    TORCH_CHECK(stride>0 && stride<=std::numeric_limits<int>::max(),
                "state_stride must be a positive int32");
}
void work_check(const gdn::Config& c,Size n,Size chunk) {
    const Size C=std::min(n,chunk),q=c.q_width(),v=c.v_width();
    for (Size count:{mul(C,c.dim),mul(C,q),mul(C,v),mul(C,c.heads),
                     mul(C+1,mul(q,c.value_dim)),mul(n,c.dim)}) mul(count,128);
    mul(mul(Size(c.loops)+1,n),c.dim);
}

template<class T> std::vector<Tensor> forward_typed(
    const Tensor& x,const Tensor& p,const Tensor& initial,const gdn::Config& c,
    Size chunk_size,Size stride,bool training,bool overlap,bool cache_weights) {
    const Size N=x.size(0),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size ND=mul(N,D),C=std::min(chunk_size,N),CD=mul(C,D);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=x.options().requires_grad(false);
    auto tape=training?torch::empty({dim(L+1),dim(N),dim(D)},options):torch::empty({0},options);
    auto state_tape=training?torch::empty({dim(L),dim(checks),dim(S)},options):torch::empty({0},options);
    if (!N) return {x.clone(),initial.clone(),tape,state_tape};
    // The final checkpoint is also the returned output; training does not
    // allocate or copy another full sequence merely to return h_L.
    auto y=training?tape.select(0,c.loops):torch::empty_like(x,options);
    auto state=torch::empty_like(initial,options);
    auto work=torch::empty({dim(gdn::WorkspaceLayout(c,C).total)},options);
    auto h0=torch::empty({dim(CD)},options),h1=torch::empty({dim(CD)},options);
    auto state_temp=torch::empty({dim(S)},options);
    // Construct backend after every temporary allocation. On exceptions its
    // destructor synchronizes before those allocator-owned tensors are freed.
    auto backend=gdn::make_cuda_backend<T>(overlap,cache_weights);
    c10::cuda::getCurrentCUDAStream(x.get_device()).synchronize();
    auto& b=*backend;
    const T* weights=p.data_ptr<T>();
    T* memory=work.data_ptr<T>();
    T* hidden[2]={h0.data_ptr<T>(),h1.data_ptr<T>()};
    T* states=state.data_ptr<T>();
    T* saved=training?tape.data_ptr<T>():nullptr;
    T* saved_state=training?state_tape.data_ptr<T>():nullptr;
    b.prefer_weights(weights,p.numel());
    b.copy(states,initial.data_ptr<T>(),L*S);
    if (training) b.copy(saved,x.data_ptr<T>(),ND);
    for (Size block=0;block<chunks;++block) {
        const Size start=block*C,n=std::min(C,N-start),count=n*D;
        b.wait_checkpoint(0);
        b.copy(hidden[0],x.data_ptr<T>()+start*D,count);
        int current=0;
        for (Size loop=0;loop<L;++loop) {
            if (training && block%stride==0)
                b.copy(saved_state+(loop*checks+block/stride)*S,states+loop*S,S);
            const int next=1-current;
            b.wait_checkpoint(next);
            b.forward(c,int(n),weights,hidden[current],states+loop*S,memory,
                      hidden[next],state_temp.data_ptr<T>());
            b.copy(states+loop*S,state_temp.data_ptr<T>(),S);
            if (training)
                b.checkpoint(saved+(loop+1)*ND+start*D,hidden[next],count,next);
            current=next;
        }
        if (!training) b.copy(y.data_ptr<T>()+start*D,hidden[current],count);
    }
    b.synchronize();
    return {y,state,tape,state_tape};
}

std::vector<Tensor> forward(
    const Tensor& x,const Tensor& p,const Tensor& initial,
    const std::vector<int64_t>& values,double epsilon,int64_t chunk_size,
    int64_t state_stride,bool training,bool overlap,bool cache_weights) {
    const auto c=configuration(values,epsilon);
    parameter_check(p,c); tensor_check(x,p,"input"); tensor_check(initial,p,"initial cache");
    TORCH_CHECK(x.dim()==2 && x.size(1)==c.dim,"input must be [tokens, dim]");
    TORCH_CHECK(initial.dim()==2 && initial.size(0)==c.loops &&
                initial.size(1)==dim(gdn::StateLayout(c).total),"initial cache must be [loops, state_size]");
    schedule_check(chunk_size,state_stride);
    work_check(c,x.size(0),chunk_size);
    const c10::cuda::CUDAGuard device_guard(x.device());
    if (p.scalar_type()==torch::kFloat32)
        return forward_typed<float>(x,p,initial,c,chunk_size,state_stride,training,overlap,cache_weights);
    return forward_typed<double>(x,p,initial,c,chunk_size,state_stride,training,overlap,cache_weights);
}

template<class T> std::vector<Tensor> backward_typed(
    const Tensor& p,const Tensor& tape,const Tensor& state_tape,
    const Tensor& dy,const Tensor& dfinal,const gdn::Config& c,
    Size chunk_size,Size stride,bool overlap,bool cache_weights) {
    const Size N=dy.size(0),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size C=std::min(chunk_size,N),CD=mul(C,D),ND=mul(N,D);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=p.options().requires_grad(false);
    if (!N) return {torch::empty_like(dy,options),torch::zeros_like(p,options),dfinal.clone()};
    auto dx=torch::empty_like(dy,options),dp=torch::empty_like(p,options);
    auto dstate=torch::empty_like(dfinal,options);
    auto work=torch::empty({dim(gdn::WorkspaceLayout(c,C).total)},options);
    auto dstate_temp=torch::empty({dim(S)},options);
    auto g0=torch::empty({dim(CD)},options),g1=torch::empty({dim(CD)},options);
    auto entrance=torch::empty({dim(S)},options),replay_next=torch::empty({dim(S)},options);
    auto replay_output=torch::empty({dim(CD)},options);
    auto stage0=torch::empty({dim(CD)},options),stage1=torch::empty({dim(CD)},options);
    // Backend is destroyed before allocator-owned temporaries, including when
    // a checked CUDA launch or stream operation throws.
    auto backend=gdn::make_cuda_backend<T>(overlap,cache_weights);
    c10::cuda::getCurrentCUDAStream(p.get_device()).synchronize();
    auto& b=*backend;
    const T* weights=p.data_ptr<T>();
    const T* saved=tape.data_ptr<T>();
    const T* saved_state=state_tape.data_ptr<T>();
    T* memory=work.data_ptr<T>();
    T* gradients[2]={g0.data_ptr<T>(),g1.data_ptr<T>()};
    T* staging[2]={stage0.data_ptr<T>(),stage1.data_ptr<T>()};
    b.prefer_weights(weights,p.numel());
    b.zero(dp.data_ptr<T>(),p.numel());
    b.copy(dstate.data_ptr<T>(),dfinal.data_ptr<T>(),L*S);
    Size task=0;
    b.prefetch(staging[0],saved+(L-1)*ND+(chunks-1)*C*D,
               std::min(C,N-(chunks-1)*C)*D,0);
    for (Size reverse=chunks;reverse>0;--reverse) {
        const Size block=reverse-1,start=block*C,n=std::min(C,N-start),count=n*D;
        b.copy(gradients[0],dy.data_ptr<T>()+start*D,count);
        int current=0;
        for (Size reverse_loop=L;reverse_loop>0;--reverse_loop,++task) {
            const Size loop=reverse_loop-1;
            const int slot=int(task%2);
            b.wait_prefetch(slot);
            if (loop>0 || block>0) {
                const Size next_block=loop>0?block:block-1;
                const Size next_loop=loop>0?loop-1:L-1;
                const Size next_n=std::min(C,N-next_block*C);
                b.prefetch(staging[1-slot],saved+next_loop*ND+next_block*C*D,next_n*D,1-slot);
            }
            const Size checkpoint=block/stride;
            b.copy(entrance.data_ptr<T>(),saved_state+(loop*checks+checkpoint)*S,S);
            for (Size replay=checkpoint*stride;replay<block;++replay) {
                const Size rn=std::min(C,N-replay*C);
                b.forward(c,int(rn),weights,saved+loop*ND+replay*C*D,entrance.data_ptr<T>(),memory,
                          replay_output.data_ptr<T>(),replay_next.data_ptr<T>());
                b.copy(entrance.data_ptr<T>(),replay_next.data_ptr<T>(),S);
            }
            b.forward(c,int(n),weights,staging[slot],entrance.data_ptr<T>(),memory,
                      replay_output.data_ptr<T>(),replay_next.data_ptr<T>());
            const int next=1-current;
            b.backward(c,int(n),weights,staging[slot],entrance.data_ptr<T>(),memory,
                       gradients[current],dstate.data_ptr<T>()+loop*S,gradients[next],
                       dstate_temp.data_ptr<T>(),dp.data_ptr<T>());
            b.copy(dstate.data_ptr<T>()+loop*S,dstate_temp.data_ptr<T>(),S);
            current=next;
        }
        b.copy(dx.data_ptr<T>()+start*D,gradients[current],count);
    }
    b.synchronize();
    return {dx,dp,dstate};
}

std::vector<Tensor> backward(
    const Tensor& p,const Tensor& tape,const Tensor& state_tape,
    const Tensor& dy,const Tensor& dfinal,const std::vector<int64_t>& values,
    double epsilon,int64_t chunk_size,int64_t state_stride,bool overlap,bool cache_weights) {
    const auto c=configuration(values,epsilon);
    parameter_check(p,c);
    for (const auto& entry:std::vector<std::pair<const Tensor*,const char*>>{
             {&tape,"hidden tape"},{&state_tape,"state tape"},{&dy,"output gradient"},{&dfinal,"final cache gradient"}})
        tensor_check(*entry.first,p,entry.second);
    schedule_check(chunk_size,state_stride);
    TORCH_CHECK(dy.dim()==2 && dy.size(1)==c.dim,"output gradient must be [tokens, dim]");
    const Size N=dy.size(0),C=std::min(Size(chunk_size),N),chunks=N?1+(N-1)/C:0;
    const Size checks=chunks?1+(chunks-1)/Size(state_stride):0,S=gdn::StateLayout(c).total;
    TORCH_CHECK(tape.dim()==3 && tape.size(0)==int64_t(c.loops)+1 && tape.size(1)==dy.size(0) &&
                tape.size(2)==c.dim,"hidden tape shape does not match training forward");
    TORCH_CHECK(state_tape.dim()==3 && state_tape.size(0)==c.loops && state_tape.size(1)==dim(checks) &&
                state_tape.size(2)==dim(S),"state tape shape does not match schedule");
    TORCH_CHECK(dfinal.dim()==2 && dfinal.size(0)==c.loops && dfinal.size(1)==dim(S),
                "final cache gradient must be [loops, state_size]");
    work_check(c,N,chunk_size);
    const c10::cuda::CUDAGuard device_guard(p.device());
    if (p.scalar_type()==torch::kFloat32)
        return backward_typed<float>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,overlap,cache_weights);
    return backward_typed<double>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,overlap,cache_weights);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("rule_forward", &gdn_torch::rule_forward, "Official-FLA-compatible GDN operator forward");
    m.def("rule_backward", &gdn_torch::rule_backward, "Full GDN operator VJP with sparse checkpoints");
    m.doc()="Synchronous CUDA GDN tensor binding; float32/float64; first-order gradients only";
    m.def("forward",&forward,"GDN forward with optional device checkpoints",
          pybind11::arg("x"),pybind11::arg("parameters"),pybind11::arg("initial"),
          pybind11::arg("config"),pybind11::arg("epsilon"),pybind11::arg("chunk_size"),
          pybind11::arg("state_stride"),pybind11::arg("training"),
          pybind11::arg("overlap"),pybind11::arg("cache_weights"));
    m.def("backward",&backward,"Full GDN VJP via checkpoint recomputation",
          pybind11::arg("parameters"),pybind11::arg("hidden_tape"),pybind11::arg("state_tape"),
          pybind11::arg("dy"),pybind11::arg("dfinal"),pybind11::arg("config"),
          pybind11::arg("epsilon"),pybind11::arg("chunk_size"),pybind11::arg("state_stride"),
          pybind11::arg("overlap"),pybind11::arg("cache_weights"));
}
