#include "gdn_math.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

struct Index { unsigned x; };
static thread_local Index threadIdx{0};
static Index blockIdx{0},blockDim{32},gridDim{1};
class WarpBarrier {
    std::mutex mutex; std::condition_variable cv;
    unsigned arrived=0,epoch=0;
public:
    float values[32]{};
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const auto previous=epoch;
        if (++arrived==32) { arrived=0; ++epoch; cv.notify_all(); }
        else cv.wait(lock,[&]{return epoch!=previous;});
    }
};
static thread_local WarpBarrier* current_warp=nullptr;
float __shfl_sync(unsigned mask,float value,unsigned src) {
    if (mask!=0xffffffffU || src>=32) throw std::runtime_error("invalid full-warp shuffle");
    current_warp->values[threadIdx.x%32]=value;
    current_warp->wait();
    const float result=current_warp->values[src];
    current_warp->wait();
    return result;
}
float __shfl_down_sync(unsigned mask,float value,int offset) {
    const unsigned lane=threadIdx.x%32;
    return __shfl_sync(mask,value,lane+offset<32?lane+offset:lane);
}
#define __device__
#define __global__
namespace gdn { namespace shell_cuda {
// @SHELL_KERNELS@
} }

std::size_t checks=0,cases=0,phase_cases=0,full_cases=0;
unsigned active_threads=64;
double max_phase64=0,max_full64=0,max_full_strict=0,max_bf16_strict=0;
void require(bool value,const char* text) { ++checks; if(!value) throw std::runtime_error(text); }
void launch(const std::function<void()>& kernel,unsigned threads=0,unsigned blocks=2) {
    if (!threads) threads=active_threads;
    blockDim.x=threads;gridDim.x=blocks;
    for (blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x) {
        std::vector<std::unique_ptr<WarpBarrier>> warps;
        for (unsigned i=0;i<threads/32;++i) warps.emplace_back(new WarpBarrier);
        std::vector<std::thread> workers;
        for (unsigned lane=0;lane<threads;++lane) workers.emplace_back([&,lane]{
            threadIdx.x=lane;current_warp=warps[lane/32].get();kernel();
        });
        for (auto& worker:workers) worker.join();
    }
}

template<class T> std::vector<T> convert(const std::vector<float>& values) {
    std::vector<T> result;result.reserve(values.size());
    for(float value:values) result.emplace_back(T(value));return result;
}
template<class T,class S> std::vector<T> cast(const std::vector<S>& values) {
    std::vector<T> result;result.reserve(values.size());
    for(S value:values) result.emplace_back(T(value));return result;
}
template<class T,class U> void compare(const std::vector<T>& actual,const std::vector<U>& reference,
                                       double atol,double rtol,double& largest,const char* label) {
    require(actual.size()==reference.size(),"comparison size");
    for (std::size_t i=0;i<actual.size();++i) {
        const double a=double(actual[i]),b=double(reference[i]),error=std::abs(a-b);
        largest=std::max(largest,error);
        if (!(std::isfinite(a) && std::isfinite(b) && error<=atol+rtol*std::abs(b))) {
            std::cerr<<label<<" at "<<i<<" actual="<<a<<" reference="<<b<<" error="<<error<<"\n";
            throw std::runtime_error(label);
        }
        ++checks;
    }
}

struct Data {
    gdn::Config c;std::size_t n,B;
    std::vector<float> p,x,initial,dy,ds;
    Data(gdn::Config cfg,std::size_t tokens,std::size_t batches,bool zero=false):c(cfg),n(tokens),B(batches),
        p(gdn::ParamLayout(c).total),x(B*n*c.dim),initial(B*gdn::StateLayout(c).total),dy(x.size()),ds(initial.size()) {
        auto fill=[](auto& a,double scale,double phase){for(std::size_t i=0;i<a.size();++i)a[i]=float(scale*std::sin(double(i)*1.31+phase));};
        fill(p,.025,.37);fill(x,zero?0.:.3,.73);fill(initial,zero?0.:.02,.19);fill(dy,.1,2.2);fill(ds,.015,.42);
        const gdn::ParamLayout a(c);
        for(int i=0;i<c.dim;++i)p[a.in_norm+i]=1.f+.03f*float(i%3);
        for(int j=0;j<c.value_dim;++j)p[a.out_norm+j]=1.f+.02f*float(j%5);
        for(int h=0;h<c.heads;++h){p[a.A_log+h]=-1.f;p[a.dt_bias+h]=-.5f;}
    }
};

template<int Phase,class Storage> void shell_forward(const Data& d,const Storage* p,const Storage* x,float* w,bool save,int wc) {
    launch([&]{gdn::shell_cuda::forward_kernel<Phase,Storage>(d.c,d.n,p,x,w,save,wc,d.B);});
}
template<int Phase,class Storage> void shell_backward(const Data& d,const Storage* p,const Storage* x,float* w,const Storage* dy,Storage* dx,int wc) {
    launch([&]{gdn::shell_cuda::backward_kernel<Phase,Storage>(d.c,d.n,p,x,w,dy,dx,wc,d.B);});
}

template<class Storage> void phases(const Data& d,bool save,int wc) {
    using namespace gdn;
    const auto p=convert<Storage>(d.p),x=convert<Storage>(d.x),dy=convert<Storage>(d.dy);
    const auto pp=cast<double>(p),xx=cast<double>(x),ddy=cast<double>(dy);
    const WorkspaceLayout b(d.c,d.n,save,wc,d.B);
    std::vector<float> original(b.total+2,-313.25f);
    for(std::size_t i=1;i+1<original.size();++i)original[i]=float(.15*std::sin(double(i)*.31));
    // Positive inverse norms; input forward and head forward overwrite their
    // own inverses, backward consumes an independently initialized tape.
    for (auto offset:{b.inv_x,b.inv_q,b.inv_k,b.inv_r}) {
        const auto count=offset==b.inv_x?d.n*d.B:d.n*d.B*d.c.heads;
        for(std::size_t i=0;i<count;++i)original[offset+i+1]=.7f;
    }
    for(int phase:{0,3,5}) {
        auto actual=original;auto strict=original;auto oracle=cast<double>(original);
        for(std::size_t j=0;j<forward_jobs(phase,d.c,d.n,d.B);++j) {
            forward_job<float,Storage>(phase,j,d.c,d.n,p.data(),x.data(),nullptr,strict.data()+1,nullptr,nullptr,save,wc,d.B);
            forward_job<double,double>(phase,j,d.c,d.n,pp.data(),xx.data(),nullptr,oracle.data()+1,nullptr,nullptr,save,wc,d.B);
        }
        if(phase==0)shell_forward<0>(d,p.data(),x.data(),actual.data()+1,save,wc);
        if(phase==3)shell_forward<3>(d,p.data(),x.data(),actual.data()+1,save,wc);
        if(phase==5)shell_forward<5>(d,p.data(),x.data(),actual.data()+1,save,wc);
        compare(actual,strict,2e-6,1e-5,max_full_strict,"forward shell vs scalar");
        compare(actual,oracle,2e-6,1e-5,max_phase64,"forward shell vs FP64");
        require(actual.front()==-313.25f && actual.back()==-313.25f,"forward workspace guard");++phase_cases;
    }
    if(save)for(int phase:{1,3,6}) {
        auto actual=original;auto strict=original;auto oracle=cast<double>(original);
        std::vector<Storage> dx(d.x.size()+2,Storage(-313.25f)),strict_dx(dx);
        auto oracle_dx=cast<double>(dx);
        for(std::size_t j=0;j<backward_jobs(phase,d.c,d.n,d.B);++j) {
            backward_job<float,Storage>(phase,j,d.c,d.n,p.data(),x.data(),nullptr,strict.data()+1,dy.data(),nullptr,strict_dx.data()+1,nullptr,nullptr,wc,d.B);
            backward_job<double,double>(phase,j,d.c,d.n,pp.data(),xx.data(),nullptr,oracle.data()+1,ddy.data(),nullptr,oracle_dx.data()+1,nullptr,nullptr,wc,d.B);
        }
        if(phase==1)shell_backward<1>(d,p.data(),x.data(),actual.data()+1,dy.data(),dx.data()+1,wc);
        if(phase==3)shell_backward<3>(d,p.data(),x.data(),actual.data()+1,dy.data(),dx.data()+1,wc);
        if(phase==6)shell_backward<6>(d,p.data(),x.data(),actual.data()+1,dy.data(),dx.data()+1,wc);
        compare(actual,strict,2e-6,1e-5,max_full_strict,"backward shell vs scalar");
        compare(actual,oracle,2e-6,1e-5,max_phase64,"backward shell vs FP64");
        compare(dx,strict_dx,2e-6,1e-5,max_full_strict,"input VJP vs scalar");
        // BF16 dx is rounded at the same leaf boundary; compare to the rounded
        // FP64 reference here rather than mistaking storage rounding for error.
        auto rounded_dx=cast<Storage>(oracle_dx);
        compare(dx,rounded_dx,2e-6,1e-5,max_phase64,"input VJP vs FP64 rounded");
        require(actual.front()==-313.25f && actual.back()==-313.25f,"backward workspace guard");++phase_cases;
    }
    ++cases;
}

template<class T,class Storage> struct Result {std::vector<Storage> y,dx;std::vector<T> state,ds,dp;};
template<class T,class Storage> Result<T,Storage> full(const Data& d,bool parallel) {
    using namespace gdn;
    const auto p=convert<Storage>(d.p),x=convert<Storage>(d.x),dy=convert<Storage>(d.dy);
    const auto si=convert<T>(d.initial),ds=convert<T>(d.ds);
    std::vector<T> work(WorkspaceLayout(d.c,d.n,true,0,d.B).total);
    Result<T,Storage> r{std::vector<Storage>(d.x.size()),std::vector<Storage>(d.x.size()),
                        std::vector<T>(si.size()),std::vector<T>(si.size()),std::vector<T>(p.size(),T(.125))};
    for(int phase=0;phase<8;++phase) {
        bool done=false;
        if constexpr(std::is_same<T,float>::value)if(parallel) {
            if(phase==0){shell_forward<0>(d,p.data(),x.data(),work.data(),true,0);done=true;}
            if(phase==3){shell_forward<3>(d,p.data(),x.data(),work.data(),true,0);done=true;}
            if(phase==5){shell_forward<5>(d,p.data(),x.data(),work.data(),true,0);done=true;}
        }
        if(!done)for(std::size_t j=0;j<forward_jobs(phase,d.c,d.n,d.B);++j)
            forward_job<T,Storage>(phase,j,d.c,d.n,p.data(),x.data(),si.data(),work.data(),r.y.data(),r.state.data(),true,0,d.B);
    }
    for(int phase=0;phase<8;++phase) {
        bool done=false;
        if constexpr(std::is_same<T,float>::value)if(parallel) {
            if(phase==1){shell_backward<1>(d,p.data(),x.data(),work.data(),dy.data(),r.dx.data(),0);done=true;}
            if(phase==3){shell_backward<3>(d,p.data(),x.data(),work.data(),dy.data(),r.dx.data(),0);done=true;}
            if(phase==6){shell_backward<6>(d,p.data(),x.data(),work.data(),dy.data(),r.dx.data(),0);done=true;}
        }
        if(!done)for(std::size_t j=0;j<backward_jobs(phase,d.c,d.n,d.B);++j)
            backward_job<T,Storage>(phase,j,d.c,d.n,p.data(),x.data(),si.data(),work.data(),dy.data(),ds.data(),r.dx.data(),r.ds.data(),r.dp.data(),0,d.B);
    }
    return r;
}
template<class T,class S,class U,class V> void compare_full(const Result<T,S>& actual,const Result<U,V>& reference,double& largest) {
    compare(actual.y,reference.y,2e-6,2e-5,largest,"full output");
    compare(actual.state,reference.state,2e-6,2e-5,largest,"full final cache");
    compare(actual.dx,reference.dx,2e-5,2e-4,largest,"full input VJP");
    compare(actual.ds,reference.ds,2e-5,2e-4,largest,"full initial-cache VJP");
    compare(actual.dp,reference.dp,2e-5,2e-4,largest,"full accumulated parameter VJP");
}
int main() {
    try {
        for(auto c:{gdn::Config{1,1,1,1,1,1,1e-5},gdn::Config{33,2,17,9,2,3,1e-5},
                    gdn::Config{65,1,33,35,2,2,1e-5},gdn::Config{129,2,64,96,2,4,1e-5}}) {
            const std::size_t B=c.dim==129?3:2,n=c.dim==1?5:3;
            active_threads=c.dim==129?128:64;
            Data d(c,n,B);
            phases<float>(d,true,0);phases<gdn::BFloat16>(d,true,32);
            phases<float>(d,false,32);
            const auto actual=full<float,float>(d,true),strict=full<float,float>(d,false);
            const auto oracle=full<double,double>(d,false);
            compare_full(actual,strict,max_full_strict);compare_full(actual,oracle,max_full64);
            const auto mixed=full<float,gdn::BFloat16>(d,true),mixed_strict=full<float,gdn::BFloat16>(d,false);
            compare_full(mixed,mixed_strict,max_bf16_strict);full_cases+=2;
        }
        {
            active_threads=128;
            Data d({17,2,5,3,2,3,1e-5},2,8);
            phases<float>(d,true,16);phases<gdn::BFloat16>(d,true,0);
            compare_full(full<float,float>(d,true),full<double,double>(d,false),max_full64);
            compare_full(full<float,gdn::BFloat16>(d,true),full<float,gdn::BFloat16>(d,false),max_bf16_strict);
            full_cases+=2;
        }
        active_threads=64;
        for(auto n:{std::size_t(0),std::size_t(1),std::size_t(2)}) {
            Data d({7,3,5,3,2,3,1e-5},n,3,true);
            phases<float>(d,true,16);phases<gdn::BFloat16>(d,false,0);
            compare_full(full<float,float>(d,true),full<double,double>(d,false),max_full64);++full_cases;
        }
        std::cout<<std::setprecision(12)<<"PASS warp shell host cases="<<cases<<" phase_cases="<<phase_cases
                 <<" full_vjp_cases="<<full_cases<<" checks="<<checks<<"\n"
                 <<"max_phase_vs_fp64="<<max_phase64<<" max_full_vs_fp64="<<max_full64
                 <<" max_strict="<<max_full_strict<<" max_bf16_strict="<<max_bf16_strict<<"\n"
                 <<"Actual CUDA source with host 32-lane shuffle barriers only; GPU math/occupancy/speed unverified.\n";
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
