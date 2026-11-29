// Minimal host Tensor/stream adapters, NOT an implementation of the schedule.
// check_binding_schedule.py injects the actual binding.cpp functions below.
// Host execution cannot verify CUDA stream order or PyTorch allocator behavior.
#include "gdn_runtime.hpp"
#include "gdn_activation_plan.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <unordered_map>

using Size=std::size_t;
#define TORCH_CHECK(condition,...) do { if (!(condition)) throw std::runtime_error("binding input rejected"); } while (false)
Size mul(Size a,Size b) { return gdn::checked_mul(a,b); }
int64_t dim(Size n) { return static_cast<int64_t>(n); }
struct Options { Options requires_grad(bool) const { return {}; } };

struct Tensor {
    std::shared_ptr<std::vector<double>> storage;
    std::vector<int64_t> shape;
    Size offset=0;
    Tensor()=default;
    explicit Tensor(std::vector<int64_t> dimensions):shape(std::move(dimensions)) {
        // NaNs expose unwritten outputs that zero initialization would hide.
        storage=std::make_shared<std::vector<double>>(numel(),std::nan(""));
    }
    Size numel() const { Size n=1; for (auto d:shape) n*=Size(d); return n; }
    int64_t size(int i) const { return shape.at(i); }
    Options options() const { return {}; }
    template<class T> T* data_ptr() const {
        static_assert(std::is_same<T,double>::value,"host adapter uses FP64");
        auto* pointer=storage->data();
        return offset?pointer+offset:pointer;
    }
    Tensor clone() const {
        Tensor result(shape);
        std::copy_n(data_ptr<double>(),numel(),result.data_ptr<double>());
        return result;
    }
    Tensor select(int axis,int index) const {
        if (axis!=0) throw std::runtime_error("host adapter only supports axis zero");
        Tensor result=*this;
        result.shape.erase(result.shape.begin());
        result.offset+=Size(index)*result.numel();
        return result;
    }
};
Options compute_options(const Tensor& tensor) { return tensor.options(); }
template<class A> A* tensor_data(const Tensor& tensor) { return tensor.data_ptr<A>(); }
namespace torch {
Tensor empty(std::initializer_list<int64_t> shape,Options) { return Tensor(shape); }
Tensor empty_like(const Tensor& tensor,Options) { return Tensor(tensor.shape); }
Tensor zeros_like(const Tensor& tensor,Options) {
    Tensor result(tensor.shape);
    std::fill_n(result.data_ptr<double>(),result.numel(),0);
    return result;
}
} // namespace torch

struct WeightSession {
    gdn::ActivationIOStats activation_io_stats;
    gdn::ActivationIOStats& activation_io() { return activation_io_stats; }
    std::unique_ptr<gdn::Backend<double>> cpu;
    explicit WeightSession(const gdn::BackendOptions& options):cpu(gdn::make_cpu_backend<double>(options)) {}
    std::unordered_map<std::string,Tensor> buffers;
    template<class T,class A=T> gdn::Backend<T,A>& backend() { return *cpu; }
    Tensor scratch(const std::string& name,Size n) {
        auto& tensor=buffers[name];
        if (!tensor.storage || tensor.numel()<n) tensor=Tensor({dim(n)});
        return tensor;
    }
    Tensor scratch_compute(const std::string& name,Size n) { return scratch(name,n); }
    template<class T,class A=T> void prepare(const Tensor& p,int64_t version) {
        cpu->prepare_weights(p.data_ptr<T>(),p.numel(),version);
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

// @BINDING_FORWARD@

// @BINDING_BACKWARD@

// Metadata-only checks stay after the shared adapter prefix reused by batch tests.
// @BINDING_CONFIGURATION@

// @BINDING_SAME_OPTIONS@

// CUDA tensor validity is covered on GPU. This metadata adapter checks the
// configuration's parameter count and uses the actual query/routing method.
void parameter_check(const Tensor& parameters,const gdn::Config& c) {
    if (parameters.numel()!=gdn::ParamLayout(c).total)
        throw std::runtime_error("incorrect parameter count");
}
struct WorkspaceSpy {
    mutable Size calls=0,tokens=0,batches=0;
    mutable bool training=false;
    mutable gdn::Config config;
    Size tag;
    explicit WorkspaceSpy(Size value):tag(value) {}
    Size workspace_size(const gdn::Config& c,Size n,bool train,Size B) const {
        ++calls;config=c;tokens=n;training=train;batches=B;
        return tag;
    }
};
struct WorkspaceQuery {
    bool closed_=false;
    Tensor parameters_;
    std::shared_ptr<WorkspaceSpy> f32_,f64_,bf16_;
    // @BINDING_WORKSPACE_SIZE@
};
void check_metadata_queries() {
    Size checks=0;
    auto require=[&](bool value) { if (!value) throw std::runtime_error("binding metadata check failed"); ++checks; };
    auto rejects=[&](auto function) {
        bool threw=false;try { function(); } catch(const std::exception&) { threw=true; }
        require(threw);
    };
    gdn::BackendOptions original;
    require(same_options(original,original));
    for (auto member:{&gdn::BackendOptions::parallel_shell,&gdn::BackendOptions::wy_tensor_backward,
                      &gdn::BackendOptions::wy_tensor_boundary,&gdn::BackendOptions::wy_parallel_solve}) {
        auto changed=original;changed.*member=!(changed.*member);
        require(!same_options(original,changed) && !same_options(changed,original));
    }
    for (auto member:{&gdn::BackendOptions::wy_value_tile,&gdn::BackendOptions::wy_tensor_warps,
                      &gdn::BackendOptions::param_grad_rows}) {
        auto changed=original; changed.*member+=1;
        require(!same_options(original,changed) && !same_options(changed,original));
    }
    const std::vector<int64_t> values{7,2,3,5,2,3};
    const auto c=configuration(values,1e-5);
    for (int kind:{0,1,2}) {
        WorkspaceQuery query;query.parameters_=Tensor({dim(gdn::ParamLayout(c).total)});
        auto backend=std::make_shared<WorkspaceSpy>(Size(12345+kind));
        if (kind==0) query.f32_=backend;
        else if (kind==1) query.f64_=backend;
        else query.bf16_=backend;
        for (int64_t n:{0,1,257}) for (int64_t B:{0,1,8}) for (bool train:{false,true}) {
            require(query.workspace_size(values,1e-5,n,train,B)==backend->tag);
            require(backend->tokens==Size(n) && backend->batches==Size(B) && backend->training==train);
            require(backend->config.dim==7 && backend->config.heads==2 && backend->config.key_dim==3 &&
                    backend->config.value_dim==5 && backend->config.loops==2 && backend->config.conv_size==3 &&
                    backend->config.norm_epsilon==1e-5);
        }
        const auto calls=backend->calls;
        for (int64_t invalid:{int64_t(-1),int64_t(std::numeric_limits<int>::max())+1}) {
            rejects([&] { query.workspace_size(values,1e-5,invalid,true,1); });
            rejects([&] { query.workspace_size(values,1e-5,1,true,invalid); });
        }
        rejects([&] { query.workspace_size({7,2,3},1e-5,1,true,1); });
        rejects([&] { query.workspace_size({7,2,0,5,2,3},1e-5,1,true,1); });
        rejects([&] { query.workspace_size(values,0,1,true,1); });
        rejects([&] { query.workspace_size(values,std::nan(""),1,true,1); });
        query.closed_=true;
        rejects([&] { query.workspace_size(values,1e-5,1,true,1); });
        query.closed_=false;query.parameters_.shape[0]-=1;
        rejects([&] { query.workspace_size(values,1e-5,1,true,1); });
        require(backend->calls==calls);
    }
    std::cout<<"Actual binding option/workspace metadata: "<<checks<<" checks (dtype dispatch spies).\n";
}

Tensor from(const std::vector<double>& values,std::vector<int64_t> shape) {
    Tensor result(std::move(shape));
    std::copy(values.begin(),values.end(),result.data_ptr<double>());
    return result;
}
Size compared=0;
Size wy_cases=0,auto_cases=0,recurrent_cases=0,mixed_workspace_cases=0;
double largest_absolute=0,largest_scaled=0;
void check(const Tensor& actual,const std::vector<double>& expected,const char* label,bool exact) {
    if (actual.numel()!=expected.size()) throw std::runtime_error(std::string(label)+" shape differs");
    for (Size i=0;i<expected.size();++i) {
        const double a=actual.data_ptr<double>()[i],e=expected[i];
        const double error=std::abs(a-e),tolerance=exact?0:2e-10+2e-9*std::abs(e);
        largest_absolute=std::max(largest_absolute,error);
        if (tolerance) largest_scaled=std::max(largest_scaled,error/tolerance);
        if (!std::isfinite(a) || error>tolerance) {
            std::cerr << std::setprecision(17) << label << " mismatch " << i << ": " << a << " vs " << e << '\n';
            throw std::runtime_error("binding schedule differs from recurrent CPU runtime");
        }
        ++compared;
    }
}
void run_case(gdn::Config c,int tokens,int window,int stride,bool overlap,
              gdn::RecurrenceMode mode,int wy_chunk=16,int wy_min=17) {
    const Size P=gdn::ParamLayout(c).total,S=gdn::StateLayout(c).total,ND=Size(tokens)*c.dim;
    std::vector<double> p(P),x(ND),initial(c.loops*S),dy(ND),dfinal(c.loops*S);
    for (Size i=0;i<P;++i) p[i]=.05*std::sin(double(i)+.2);
    for (Size i=0;i<ND;++i) {
        x[i]=.1*std::cos(double(i)+.6); dy[i]=.03*std::sin(double(i)+.4);
    }
    for (Size i=0;i<c.loops*S;++i) {
        initial[i]=.02*std::sin(double(i)+.8); dfinal[i]=.01*std::cos(double(i)+.1);
    }
    auto pt=from(p,{dim(P)}),xt=from(x,{tokens,c.dim});
    auto sit=from(initial,{c.loops,dim(S)}),dyt=from(dy,{tokens,c.dim}),dst=from(dfinal,{c.loops,dim(S)});
    gdn::BackendOptions reference_options;
    reference_options.recurrence=gdn::RecurrenceMode::Recurrent;
    auto cpu=gdn::make_cpu_backend<double>(reference_options);
    gdn::Schedule schedule;
    schedule.tokens=tokens; schedule.chunk_size=window; schedule.state_stride=stride; schedule.mode=1;
    auto reference=gdn::run(*cpu,c,schedule,p,x,initial,dy,dfinal);
    gdn::BackendOptions options;
    options.overlap=overlap; options.recurrence=mode;
    options.wy_chunk_size=wy_chunk; options.wy_min_tokens=wy_min;
    WeightSession session(options);
    if (tokens>window && tokens%window) {
        const Size full=session.cpu->workspace_size(c,window,true);
        const Size tail=session.cpu->workspace_size(c,tokens%window,true);
        if (tail>full) ++mixed_workspace_cases;
    }
    auto f=forward_typed<double>(xt,pt,sit,c,window,stride,true,0,session);
    auto v=backward_typed<double>(pt,f[2],f[3],dyt,dst,c,window,stride,0,options,session);
    // This call also checks compact reuse after backward enlarged the workspace.
    auto inference=forward_typed<double>(xt,pt,sit,c,window,stride,false,0,session);
    const bool exact=mode==gdn::RecurrenceMode::Recurrent;
    check(f[0],reference.outputs,"y",exact); check(f[1],reference.cache,"cache",exact);
    check(v[0],reference.dx,"dx",exact); check(v[1],reference.dparams,"dweight",exact);
    check(v[2],reference.dinitial,"dinitial",exact);
    check(inference[0],reference.outputs,"inference y",exact); check(inference[1],reference.cache,"inference cache",exact);
    if (mode==gdn::RecurrenceMode::Recurrent) ++recurrent_cases;
    else if (mode==gdn::RecurrenceMode::WY) ++wy_cases;
    else ++auto_cases;
}
int main() {
    check_metadata_queries();
    int cases=0;
    for (int loops:{1,2,3}) for (int heads:{1,2}) for (int conv:{1,3})
    for (int tokens:{0,1,7,18,35}) for (int window:{1,3,8,32,64}) for (int stride:{1,2,5})
    for (bool overlap:{false,true})
    for (auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto}) {
        try {
            gdn::Config c;
            c.dim=7; c.heads=heads; c.key_dim=4; c.value_dim=5; c.loops=loops; c.conv_size=conv;
            run_case(c,tokens,window,stride,overlap,mode);
            ++cases;
        } catch (const std::exception& e) {
            std::cerr << "loops=" << loops << " heads=" << heads << " conv=" << conv
                      << " tokens=" << tokens << " window=" << window << " stride=" << stride
                      << " overlap=" << overlap << " mode=" << int(mode) << ": " << e.what() << '\n';
            return 1;
        }
    }
    // Window-level parallelism: every call now contains several WY microchunks,
    // includes a partial microchunk/window, and carries complete state gradients.
    for (int micro:{16,32,64}) for (int window:{64,128}) for (int stride:{1,3})
    for (bool overlap:{false,true}) {
        gdn::Config c;
        c.dim=7; c.heads=2; c.key_dim=4; c.value_dim=5; c.loops=2; c.conv_size=4;
        run_case(c,257,window,stride,overlap,gdn::RecurrenceMode::WY,micro);
        ++cases;
    }
    // Non-monotonic Auto dispatch: a short recurrent tail may need more memory
    // than the larger WY window. Allocating only full-window scratch is unsafe.
    {
        gdn::Config c;
        c.dim=4; c.heads=1; c.key_dim=64; c.value_dim=96; c.loops=1; c.conv_size=2;
        run_case(c,95,64,1,false,gdn::RecurrenceMode::Auto,16,64);
        ++cases;
    }
    if (!mixed_workspace_cases) throw std::runtime_error("did not exercise a tail workspace larger than its full window");
    std::cout << std::setprecision(12)
              << "Actual binding forward/backward schedule: " << cases << " cases; " << compared << " doubles checked.\n"
              << "recurrent_exact_cases=" << recurrent_cases << " wy_cases=" << wy_cases << " auto_cases=" << auto_cases
              << " mixed_workspace_cases=" << mixed_workspace_cases << " max_abs=" << largest_absolute
              << " max_scaled=" << largest_scaled << "\n"
              << "CUDA streams, PyTorch allocator, extension compilation and GPU accuracy/performance are NOT tested.\n";
}
