// Minimal host Tensor/stream adapters, NOT an implementation of the schedule.
// check_binding_schedule.py injects the actual binding.cpp functions below.
// Host execution cannot verify CUDA stream order or PyTorch allocator behavior.
#include "gdn_runtime.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <type_traits>
#include <utility>
#include <unordered_map>

using Size=std::size_t;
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
    std::unique_ptr<gdn::Backend<double>> cpu=gdn::make_cpu_backend<double>();
    std::unordered_map<std::string,Tensor> buffers;
    template<class T> gdn::Backend<T>& backend() { return *cpu; }
    Tensor scratch(const std::string& name,Size n) {
        auto& tensor=buffers[name];
        if (!tensor.storage || tensor.numel()<n) tensor=Tensor({dim(n)});
        return tensor;
    }
    template<class T> void prepare(const Tensor& p,int64_t version) {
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

Tensor from(const std::vector<double>& values,std::vector<int64_t> shape) {
    Tensor result(std::move(shape));
    std::copy(values.begin(),values.end(),result.data_ptr<double>());
    return result;
}
Size compared=0;
void check(const Tensor& actual,const std::vector<double>& expected,const char* label) {
    if (actual.numel()!=expected.size()) throw std::runtime_error(std::string(label)+" shape differs");
    for (Size i=0;i<expected.size();++i) {
        const double a=actual.data_ptr<double>()[i],e=expected[i];
        if (!std::isfinite(a) || a!=e) {
            std::cerr << std::setprecision(17) << label << " mismatch " << i << ": " << a << " vs " << e << '\n';
            throw std::runtime_error("binding schedule differs from CPU runtime");
        }
        ++compared;
    }
}
int main() {
    int cases=0;
    for (int loops:{1,2,3}) for (int heads:{1,2}) for (int conv:{1,3})
    for (int tokens:{0,1,7,18}) for (int chunk:{1,3,8,64}) for (int stride:{1,2,5})
    for (bool overlap:{false,true}) {
        try {
            gdn::Config c;
            c.dim=7; c.heads=heads; c.key_dim=4; c.value_dim=5; c.loops=loops; c.conv_size=conv;
            const Size P=gdn::ParamLayout(c).total,S=gdn::StateLayout(c).total,ND=Size(tokens)*c.dim;
            std::vector<double> p(P),x(ND),initial(loops*S),dy(ND),dfinal(loops*S);
            for (Size i=0;i<P;++i) p[i]=.05*std::sin(double(i)+.2);
            for (Size i=0;i<ND;++i) {
                x[i]=.1*std::cos(double(i)+.6); dy[i]=.03*std::sin(double(i)+.4);
            }
            for (Size i=0;i<loops*S;++i) {
                initial[i]=.02*std::sin(double(i)+.8); dfinal[i]=.01*std::cos(double(i)+.1);
            }
            auto pt=from(p,{dim(P)}),xt=from(x,{tokens,c.dim});
            auto sit=from(initial,{loops,dim(S)}),dyt=from(dy,{tokens,c.dim}),dst=from(dfinal,{loops,dim(S)});
            auto cpu=gdn::make_cpu_backend<double>();
            gdn::Schedule schedule;
            schedule.tokens=tokens; schedule.chunk_size=chunk; schedule.state_stride=stride; schedule.mode=1;
            auto reference=gdn::run(*cpu,c,schedule,p,x,initial,dy,dfinal);
            WeightSession session;
            gdn::BackendOptions options; options.overlap=overlap;
            auto f=forward_typed<double>(xt,pt,sit,c,chunk,stride,true,0,session);
            auto v=backward_typed<double>(pt,f[2],f[3],dyt,dst,c,chunk,stride,0,options,session);
            // This call also checks reuse after backward enlarged the workspace.
            auto inference=forward_typed<double>(xt,pt,sit,c,chunk,stride,false,0,session);
            check(f[0],reference.outputs,"y"); check(f[1],reference.cache,"cache");
            check(v[0],reference.dx,"dx"); check(v[1],reference.dparams,"dweight");
            check(v[2],reference.dinitial,"dinitial");
            check(inference[0],reference.outputs,"inference y"); check(inference[1],reference.cache,"inference cache");
            ++cases;
        } catch (const std::exception& e) {
            std::cerr << "loops=" << loops << " heads=" << heads << " conv=" << conv
                      << " tokens=" << tokens << " chunk=" << chunk << " stride=" << stride
                      << " overlap=" << overlap << ": " << e.what() << '\n';
            return 1;
        }
    }
    std::cout << "Actual binding forward/backward schedule: " << cases << " cases; " << compared
              << " doubles exactly match CPU runtime.\n"
              << "CUDA streams, PyTorch allocator, extension compilation and GPU accuracy/performance are NOT tested.\n";
}
