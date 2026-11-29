// Typed host adapters for ACTUAL extracted mixed binding functions below.
// Independent reference uses sample -> loop -> window order, full checkpoints,
// and a CPU mixed backend; it does not call or duplicate the binding scheduler.
#include "gdn_backend.hpp"
#include "gdn_activation_plan.hpp"
#include "gdn_bfloat16.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

using Size=std::size_t;
using BF=gdn::BFloat16;
Size mul(Size a,Size b) {
    if (b && a>std::numeric_limits<Size>::max()/b) throw std::overflow_error("shape overflow");
    return a*b;
}
int64_t dim(Size n) { return static_cast<int64_t>(n); }
enum class Kind { BF16, FP32 };
struct Options {
    Kind kind=Kind::BF16;
    Options requires_grad(bool) const { return *this; }
};
struct Storage {
    std::vector<BF> bf;
    std::vector<float> fp;
    Storage(Size n,Kind kind) {
        // Unwritten elements must not look like valid zeros.
        if (kind==Kind::BF16) bf.assign(n,BF(std::nanf("")));
        else fp.assign(n,std::nanf(""));
    }
};
struct Tensor {
    std::shared_ptr<Storage> storage;
    std::vector<int64_t> shape;
    Size offset=0;
    Kind kind=Kind::BF16;
    Tensor()=default;
    Tensor(std::vector<int64_t> dimensions,Options options):shape(std::move(dimensions)),kind(options.kind) {
        storage=std::make_shared<Storage>(numel(),kind);
    }
    Size numel() const { Size n=1; for (auto d:shape) n=mul(n,Size(d)); return n; }
    int64_t size(int axis) const { return shape.at(axis); }
    Size element_size() const { return kind==Kind::BF16?sizeof(BF):sizeof(float); }
    Options options() const { return {kind}; }
    template<class T> T* data_ptr() const {
        static_assert(std::is_same<T,float>::value || std::is_same<T,BF>::value,"unexpected host dtype");
        if (!storage) throw std::runtime_error("undefined tensor");
        if constexpr (std::is_same<T,float>::value) {
            if (kind!=Kind::FP32) throw std::runtime_error("FP32 access to BF16 buffer");
            return offset?storage->fp.data()+offset:storage->fp.data();
        } else {
            if (kind!=Kind::BF16) throw std::runtime_error("BF16 access to FP32 buffer");
            return offset?storage->bf.data()+offset:storage->bf.data();
        }
    }
    Tensor clone() const {
        Tensor result(shape,options());
        if (kind==Kind::BF16) std::copy_n(data_ptr<BF>(),numel(),result.data_ptr<BF>());
        else std::copy_n(data_ptr<float>(),numel(),result.data_ptr<float>());
        return result;
    }
    Tensor select(int axis,int index) const {
        if (axis!=0) throw std::runtime_error("adapter only supports axis 0 select");
        Tensor result=*this;
        result.shape.erase(result.shape.begin());
        result.offset+=Size(index)*result.numel();
        return result;
    }
};
Options compute_options(const Tensor&) { return {Kind::FP32}; }
template<class A> A* tensor_data(const Tensor& tensor) { return tensor.data_ptr<A>(); }
namespace torch {
Tensor empty(std::initializer_list<int64_t> shape,Options options) { return Tensor(shape,options); }
Tensor empty_like(const Tensor& tensor,Options options) { return Tensor(tensor.shape,options); }
Tensor zeros_like(const Tensor& tensor,Options options) {
    Tensor result(tensor.shape,options);
    if (result.kind==Kind::FP32) std::fill_n(result.data_ptr<float>(),result.numel(),0.f);
    else std::fill_n(result.data_ptr<BF>(),result.numel(),BF(0.f));
    return result;
}
}
struct WeightSession {
    gdn::ActivationIOStats activation_io_stats;
    gdn::ActivationIOStats& activation_io() { return activation_io_stats; }
    std::unique_ptr<gdn::Backend<float,BF>> cpu;
    std::unordered_map<std::string,Tensor> buffers;
    explicit WeightSession(const gdn::BackendOptions& options):cpu(gdn::make_cpu_backend<float,BF>(options)) {}
    template<class T,class A=T> gdn::Backend<T,A>& backend() {
        static_assert(std::is_same<T,float>::value && std::is_same<A,BF>::value,"mixed backend required");
        return *cpu;
    }
    Tensor scratch_impl(const std::string& name,Size n,Kind kind) {
        auto& tensor=buffers[name];
        if (!tensor.storage || tensor.numel()<n || tensor.kind!=kind) tensor=Tensor({dim(n)},{kind});
        return tensor;
    }
    Tensor scratch(const std::string& name,Size n) { return scratch_impl(name,n,Kind::BF16); }
    Tensor scratch_compute(const std::string& name,Size n) { return scratch_impl(name,n,Kind::FP32); }
    template<class T,class A=T> void prepare(const Tensor& parameters,int64_t version) {
        cpu->prepare_weights(tensor_data<A>(parameters),parameters.numel(),version);
    }
    void count_forward() {} void count_backward() {}
    void finish() { cpu->finish_transfers(); }
    void synchronize() { cpu->synchronize(); }
};
struct CallGuard {
    WeightSession& session;
    explicit CallGuard(WeightSession& value):session(value) {}
    void finish() { session.finish(); }
};

// @MIXED_FORWARD@

// @MIXED_BACKWARD@

template<class T> Tensor from(const std::vector<T>& values,std::vector<int64_t> shape) {
    constexpr Kind kind=std::is_same<T,BF>::value?Kind::BF16:Kind::FP32;
    Tensor tensor(std::move(shape),{kind});
    if (tensor.numel()!=values.size()) throw std::runtime_error("bad input shape");
    std::copy(values.begin(),values.end(),tensor.data_ptr<T>());
    return tensor;
}
struct Expected {
    std::vector<BF> y,dx;
    std::vector<float> cache,di,dp;
};
Expected independent_sample(const gdn::Config& c,int tokens,int window,const gdn::BackendOptions& options,
    const std::vector<BF>& p,const std::vector<BF>& x,const std::vector<float>& initial,
    const std::vector<BF>& dy,const std::vector<float>& final_grad) {
    const Size N=tokens,D=c.dim,L=c.loops,S=gdn::StateLayout(c).total,ND=N*D;
    const Size C=std::min(N,Size(window)),chunks=N?1+(N-1)/C:0;
    Expected result;
    result.y=x;result.dx=dy;result.cache=initial;result.di=final_grad;result.dp.assign(p.size(),0.f);
    if (!N) return result;
    auto cpu=gdn::make_cpu_backend<float,BF>(options);
    std::vector<BF> hidden((L+1)*ND),gradient=dy,next_gradient(ND),discard(C*D);
    std::copy(x.begin(),x.end(),hidden.begin());
    std::vector<float> entrances(L*chunks*S),out_state(S),current_state(S),dstate(S),next_dstate(S);
    for (Size loop=0;loop<L;++loop) {
        std::copy_n(initial.data()+loop*S,S,current_state.data());
        for (Size block=0;block<chunks;++block) {
            const Size start=block*C,n=std::min(C,N-start);
            float* si=entrances.data()+(loop*chunks+block)*S;
            std::copy(current_state.begin(),current_state.end(),si);
            std::vector<float> work(cpu->workspace_size(c,n,false));
            cpu->forward(c,int(n),p.data(),hidden.data()+loop*ND+start*D,si,work.data(),
                         hidden.data()+(loop+1)*ND+start*D,out_state.data(),false);
            current_state.swap(out_state);
        }
        std::copy(current_state.begin(),current_state.end(),result.cache.begin()+loop*S);
    }
    std::copy_n(hidden.data()+L*ND,ND,result.y.data());
    // Entire layer backpropagates before moving to the previous layer: this is
    // a different valid topological order from reverse-window -> reverse-loop.
    for (Size reverse=L;reverse>0;--reverse) {
        const Size loop=reverse-1;
        std::copy_n(final_grad.data()+loop*S,S,dstate.data());
        for (Size reverse_block=chunks;reverse_block>0;--reverse_block) {
            const Size block=reverse_block-1,start=block*C,n=std::min(C,N-start);
            const BF* input=hidden.data()+loop*ND+start*D;
            const float* si=entrances.data()+(loop*chunks+block)*S;
            std::vector<float> work(cpu->workspace_size(c,n,true));
            cpu->forward(c,int(n),p.data(),input,si,work.data(),discard.data(),nullptr,true);
            cpu->backward(c,int(n),p.data(),input,si,work.data(),gradient.data()+start*D,dstate.data(),
                          next_gradient.data()+start*D,next_dstate.data(),result.dp.data());
            dstate.swap(next_dstate);
        }
        std::copy(dstate.begin(),dstate.end(),result.di.begin()+loop*S);
        gradient.swap(next_gradient);
    }
    result.dx=gradient;
    return result;
}
Size values_checked=0,dtype_checks=0,batch_cases=0,empty_cases=0,decode_cases=0,replay_cases=0;
float max_gradient_abs=0;
template<class T> void check(const Tensor& actual,const std::vector<T>& expected,const char* label,bool parameter_grad=false) {
    const Kind expected_kind=std::is_same<T,BF>::value?Kind::BF16:Kind::FP32;
    if (actual.kind!=expected_kind || actual.numel()!=expected.size()) throw std::runtime_error(std::string(label)+" dtype/shape mismatch");
    ++dtype_checks;
    for (Size i=0;i<expected.size();++i) {
        const float value=float(actual.data_ptr<T>()[i]),wanted=float(expected[i]);
        const float error=std::abs(value-wanted),tolerance=parameter_grad?4e-6f+3e-5f*std::abs(wanted):0.f;
        if (parameter_grad) max_gradient_abs=std::max(max_gradient_abs,error);
        if (!std::isfinite(value) || error>tolerance) {
            std::cerr<<std::setprecision(12)<<label<<" mismatch index="<<i<<" actual="<<value<<" expected="<<wanted<<" error="<<error<<" tolerance="<<tolerance<<'\n';
            throw std::runtime_error("mixed binding differs from independent per-sample/per-layer schedule");
        }
        ++values_checked;
    }
}
void run_case(gdn::Config c,int batches,int tokens,int window,int stride,int tile,bool overlap,
              gdn::RecurrenceMode recurrence,gdn::MatmulPrecision precision,int micro=16) {
    const Size B=batches,N=tokens,L=c.loops,D=c.dim,ND=N*D,BND=B*ND;
    const Size P=gdn::ParamLayout(c).total,S=gdn::StateLayout(c).total;
    std::vector<BF> p(P),x(BND),dy(BND);
    std::vector<float> initial(L*B*S),dfinal(L*B*S);
    for (Size i=0;i<P;++i) p[i]=BF(.08f*std::sin(float(i)+.2f));
    const gdn::ParamLayout layout(c);
    for (Size i=layout.in_norm;i<layout.q;++i) p[i]=BF(1.f+.05f*std::cos(float(i)));
    for (Size i=0;i<BND;++i) { x[i]=BF(.2f*std::cos(float(i)+.6f));dy[i]=BF(.03f*std::sin(float(i)+.4f)); }
    for (Size i=0;i<L*B*S;++i) { initial[i]=.02f*std::sin(float(i)+.8f);dfinal[i]=.01f*std::cos(float(i)+.1f); }
    gdn::BackendOptions options;
    options.overlap=overlap;options.recurrence=recurrence;options.matmul_precision=precision;
    options.wy_chunk_size=micro;options.wy_min_tokens=32;
    Expected expected;
    expected.y.resize(BND);expected.dx.resize(BND);expected.cache.resize(L*B*S);
    expected.di.resize(L*B*S);expected.dp.assign(P,0.f);
    for (Size sample=0;sample<B;++sample) {
        std::vector<BF> sx(x.begin()+sample*ND,x.begin()+(sample+1)*ND),sdy(dy.begin()+sample*ND,dy.begin()+(sample+1)*ND);
        std::vector<float> si(L*S),ds(L*S);
        for (Size loop=0;loop<L;++loop) {
            std::copy_n(initial.data()+(loop*B+sample)*S,S,si.data()+loop*S);
            std::copy_n(dfinal.data()+(loop*B+sample)*S,S,ds.data()+loop*S);
        }
        const auto result=independent_sample(c,tokens,window,options,p,sx,si,sdy,ds);
        std::copy(result.y.begin(),result.y.end(),expected.y.begin()+sample*ND);
        std::copy(result.dx.begin(),result.dx.end(),expected.dx.begin()+sample*ND);
        for (Size loop=0;loop<L;++loop) {
            std::copy_n(result.cache.data()+loop*S,S,expected.cache.data()+(loop*B+sample)*S);
            std::copy_n(result.di.data()+loop*S,S,expected.di.data()+(loop*B+sample)*S);
        }
        for (Size i=0;i<P;++i) expected.dp[i]+=result.dp[i];
    }
    auto pt=from(p,{dim(P)}),xt=from(x,{batches,tokens,c.dim}),dyt=from(dy,{batches,tokens,c.dim});
    auto sit=from(initial,{c.loops,batches,dim(S)}),dst=from(dfinal,{c.loops,batches,dim(S)});
    WeightSession session(options);
    auto f=forward_batched_typed<float,BF>(xt,pt,sit,c,window,stride,tile,true,0,session);
    auto v=backward_batched_typed<float,BF>(pt,f[2],f[3],dyt,dst,c,window,stride,tile,0,options,session);
    auto alternative=backward_batched_typed<float,BF>(pt,f[2],f[3],dyt,dst,c,window,stride,tile==1?0:1,0,options,session);
    auto inference=forward_batched_typed<float,BF>(xt,pt,sit,c,window,stride,tile,false,0,session);
    check(f[0],expected.y,"output");check(f[1],expected.cache,"cache");
    check(v[0],expected.dx,"dx");check(v[1],expected.dp,"dweight FP32",true);check(v[2],expected.di,"dinitial");
    check(alternative[0],expected.dx,"retiled dx");check(alternative[1],expected.dp,"retiled dweight",true);check(alternative[2],expected.di,"retiled dinitial");
    check(inference[0],expected.y,"inference output");check(inference[1],expected.cache,"inference cache");
    if (f[2].element_size()!=2 || f[3].element_size()!=4 || v[1].element_size()!=4)
        throw std::runtime_error("activation tape must be 2 bytes; state/checkpoints/dW must be 4 bytes");
    dtype_checks+=3;
    const Size chunks=N?1+(N-1)/std::min(Size(window),N):0,checks=chunks?1+(chunks-1)/Size(stride):0;
    if (f[2].shape!=std::vector<int64_t>({dim(L+1),batches,tokens,c.dim}) ||
        f[3].shape!=std::vector<int64_t>({c.loops,dim(checks),batches,dim(S)}))
        throw std::runtime_error("mixed tape/cache shape is incorrect");
    if (B && N) {
        const Size active=tile?std::min(B,Size(tile)):B,capacity=active*std::min(N,Size(window))*D;
        if (session.buffers.at("batch_hidden_0").numel()<capacity || session.buffers.at("batch_hidden_0").kind!=Kind::BF16 ||
            session.buffers.at("batch_workspace").kind!=Kind::FP32)
            throw std::runtime_error("mixed scratch storage contract violated");
        if (B>1) ++batch_cases;
        if (N==1) ++decode_cases;
        if (stride>1 && chunks>1) ++replay_cases;
    } else ++empty_cases;
}
int main() {
    struct Shape {int b,n,window,stride,tile;bool overlap;};
    const Shape shapes[]={{0,7,4,2,0,false},{3,0,8,1,2,true},{1,35,16,3,0,false},
        {3,35,16,2,2,true},{16,1,1,1,5,false},{3,65,32,3,1,true},{1,1,1,2,0,true},{3,7,32,1,8,false}};
    int cases=0;
    for (auto precision:{gdn::MatmulPrecision::Auto,gdn::MatmulPrecision::FP32,gdn::MatmulPrecision::TF32,gdn::MatmulPrecision::BF16})
    for (auto recurrence:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto})
    for (const auto& shape:shapes) {
        try {
            gdn::Config c;
            c.dim=7;c.heads=2;c.key_dim=3;c.value_dim=5;c.loops=3;c.conv_size=shape.b==16?1:4;
            run_case(c,shape.b,shape.n,shape.window,shape.stride,shape.tile,shape.overlap,recurrence,precision);
            ++cases;
        } catch (const std::exception& error) {
            std::cerr<<"B="<<shape.b<<" N="<<shape.n<<" window="<<shape.window<<" recurrence="<<int(recurrence)
                     <<" precision="<<int(precision)<<": "<<error.what()<<'\n';
            return 1;
        }
    }
    for (int micro:{32,64}) {
        gdn::Config c;c.dim=9;c.heads=1;c.key_dim=5;c.value_dim=7;c.loops=2;c.conv_size=3;
        run_case(c,3,79,64,2,2,true,gdn::RecurrenceMode::WY,gdn::MatmulPrecision::BF16,micro);++cases;
    }
    std::cout<<std::setprecision(12)<<"PASS actual mixed binding cases="<<cases<<" values="<<values_checked
             <<" dtype_checks="<<dtype_checks<<" max_dweight_abs="<<max_gradient_abs<<'\n'
             <<"batch="<<batch_cases<<" empty="<<empty_cases<<" decode="<<decode_cases<<" replay="<<replay_cases<<'\n'
             <<"Host BF16 storage/FP32 arithmetic only. CUDA/cuBLAS/TF32 rounding, streams and GPU speed remain unverified.\n";
}
