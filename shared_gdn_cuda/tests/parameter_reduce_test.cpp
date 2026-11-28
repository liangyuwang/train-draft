// Host numeric and actual extracted CUDA-schedule checks. No CUDA runtime or
// GPU is emulated: only the deterministic thread ownership/indexing and scalar
// arithmetic are checked here. Real GPU compilation and timing remain needed.
#include "gdn_parameter_reduce.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef GDN_PARAMETER_REDUCE_CUDA_ADAPTER
#include GDN_PARAMETER_REDUCE_CUDA_ADAPTER
#endif

namespace {
std::size_t cases=0,comparisons=0,exact=0,guards=0;
double max_serial=0,max_oracle=0;
void require(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
template<class T> std::vector<T> values(std::size_t count,double shift,double scale=0.2) {
    std::vector<T> result(count);
    for (std::size_t i=0;i<count;++i) result[i]=T(float(scale*std::sin(double(i)*.173+shift)));
    return result;
}
template<class T> void same(T actual,T expected,const char* message) {
    require(actual==expected,message);++exact;
}
void close(double actual,double expected,double atol,double rtol,const char* message) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual-expected)>atol+rtol*std::abs(expected)) {
        std::cerr << message << " actual=" << std::setprecision(17) << actual
                  << " expected=" << expected << " abs=" << std::abs(actual-expected) << '\n';
        throw std::runtime_error(message);
    }
    ++comparisons;
}

template<class T,class Storage> void apply(const gdn::Config& c,std::size_t n,std::size_t B,
    int wc,const Storage* x,const T* initial,const T* work,T* partials,T* dp,std::size_t tile_rows) {
    const gdn::parameter_reduce::Plan plan(c,n,B,tile_rows);
    const gdn::ParamLayout a(c);
#ifdef GDN_PARAMETER_REDUCE_CUDA_ADAPTER
    // A deliberately small grid exercises the kernels' grid-stride loops.
    blockDim.x=gdn::parameter_reduce::threads;
    gridDim.x=2;
    for (blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x)
        for (threadIdx.x=0;threadIdx.x<blockDim.x;++threadIdx.x)
            gdn::parameter_reduce_cuda::partial_kernel<T,Storage>(c,n,B,wc,x,initial,work,
                                                                 partials,plan.parameters,plan.tiles,plan.rows_per_tile);
    gridDim.x=1;
    for (blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x)
        for (threadIdx.x=0;threadIdx.x<blockDim.x;++threadIdx.x)
            gdn::parameter_reduce_cuda::finalize_kernel<T>(a,plan.parameters,plan.tiles,partials,dp);
#else
    for (std::size_t tile=0;tile<plan.tiles;++tile)
        for (std::size_t compressed=0;compressed<plan.parameters;++compressed)
            partials[tile*plan.parameters+compressed]=gdn::parameter_reduce::partial_sum<T,Storage>(
                compressed,tile,c,n,B,wc,x,initial,work,plan.rows_per_tile);
    for (std::size_t compressed=0;compressed<plan.parameters;++compressed)
        gdn::parameter_reduce::finalize(compressed,a,plan.parameters,plan.tiles,partials,dp);
#endif
}

template<class T,class Storage> void check(const gdn::Config& c,std::size_t n,std::size_t B,
                                          int wc,bool initial_present,std::size_t tile_rows=256) {
    const gdn::ParamLayout a(c);const gdn::StateLayout s(c);
    const gdn::WorkspaceLayout w(c,n,true,wc,B);
    const gdn::parameter_reduce::Plan plan(c,n,B,tile_rows);
    const auto x=values<Storage>(n*B*c.dim,.1,.7),p=values<Storage>(a.total,.4);
    auto work=values<T>(w.total,.8,.5),si=values<T>(B*s.total,1.3,.8);
    // Positive inverses and sample-distinct convolution histories expose a
    // reduction that accidentally treats [B,N] as one continuous sequence.
    for (std::size_t t=0;t<n*B;++t) {
        work[w.inv_x+t]=T(.7)+std::abs(work[w.inv_x+t]);
        for (std::size_t h=0;h<std::size_t(c.heads);++h)
            work[w.inv_r+t*c.heads+h]=T(.6)+std::abs(work[w.inv_r+t*c.heads+h]);
    }
    for (std::size_t batch=0;batch<B;++batch)
        for (std::size_t at=s.conv_q;at<s.total;++at) si[batch*s.total+at]+=T(.35*batch);
    const T guard=T(12345.25);
    std::vector<T> partials(plan.elements+2,guard),actual(a.total+2,guard),repeated(a.total+2,guard);
    auto serial=values<T>(a.total,.6,.01);
    const auto initial_dp=serial;
    std::copy(serial.begin(),serial.end(),actual.begin()+1);
    std::copy(serial.begin(),serial.end(),repeated.begin()+1);
    const T* initial=initial_present?si.data():nullptr;
    for (std::size_t compressed=0;compressed<plan.parameters;++compressed) {
        const auto index=gdn::parameter_reduce::parameter_index(a,compressed);
        gdn::backward_job<T,Storage>(7,index,c,n,p.data(),x.data(),initial,work.data(),
            static_cast<const Storage*>(nullptr),static_cast<const T*>(nullptr),
            static_cast<Storage*>(nullptr),static_cast<T*>(nullptr),serial.data(),wc,B);
    }
    apply<T,Storage>(c,n,B,wc,x.data(),initial,work.data(),partials.data()+1,actual.data()+1,tile_rows);
    apply<T,Storage>(c,n,B,wc,x.data(),initial,work.data(),partials.data()+1,repeated.data()+1,tile_rows);
    require(std::memcmp(actual.data(),repeated.data(),actual.size()*sizeof(T))==0,
            "fixed-order reduction is nondeterministic");
    for (std::size_t i=0;i<a.total;++i) {
        const bool scalar=(i<a.q || i>=a.beta_bias) && gdn::parameter_reduce::used_parameter(a,i);
        if (!scalar) same(actual[1+i],initial_dp[i],"GEMM-owned/unused parameter modified");
        else {
            // Existing FP32 gradient budget is 2e-3+5e-3*abs(reference).
            // This local test uses a stricter absolute/relative budget.
            close(actual[1+i],serial[i],std::is_same<T,double>::value?1e-10:2e-4,
                  std::is_same<T,double>::value?1e-12:2e-5,"parallel versus serial dW");
            max_serial=std::max(max_serial,std::abs(double(actual[1+i])-double(serial[i])));
        }
    }
    // Oracle executes the existing independent phase-7 implementation in
    // FP64 on exactly the stored input/work/cache values, without quantization.
    std::vector<double> xd(x.begin(),x.end()),pd(p.begin(),p.end()),wd(work.begin(),work.end()),
        sd(si.begin(),si.end()),oracle(initial_dp.begin(),initial_dp.end());
    for (std::size_t compressed=0;compressed<plan.parameters;++compressed) {
        const auto index=gdn::parameter_reduce::parameter_index(a,compressed);
        gdn::backward_job<double,double>(7,index,c,n,pd.data(),xd.data(),initial_present?sd.data():nullptr,
            wd.data(),nullptr,nullptr,nullptr,nullptr,oracle.data(),wc,B);
        close(actual[index+1],oracle[index],std::is_same<T,double>::value?1e-10:5e-5,
              std::is_same<T,double>::value?1e-12:2e-6,"parallel versus FP64 dW");
        max_oracle=std::max(max_oracle,std::abs(double(actual[index+1])-oracle[index]));
    }
    // Add a second window/loop contribution to the same accumulator, without
    // an intermediate BF16 cast, allocation reset or unrelated parameter write.
    const auto first=actual;
    apply<T,Storage>(c,n,B,wc,x.data(),initial,work.data(),partials.data()+1,actual.data()+1,tile_rows);
    for (std::size_t i=0;i<a.total;++i) {
        const bool scalar=(i<a.q || i>=a.beta_bias) && gdn::parameter_reduce::used_parameter(a,i);
        if (!scalar) same(actual[1+i],initial_dp[i],"accumulation modified a GEMM/unused parameter");
        else close(actual[1+i],double(first[1+i])+double(first[1+i])-double(initial_dp[i]),
                   std::is_same<T,double>::value?1e-10:5e-5,2e-7,"persistent dW accumulation");
    }
    same(partials.front(),guard,"partial prefix guard");same(partials.back(),guard,"partial suffix guard");
    same(actual.front(),guard,"dW prefix guard");same(actual.back(),guard,"dW suffix guard");guards+=4;
    ++cases;
}
void planning() {
    const gdn::Config c{128,2,64,96,4,4,1e-5};
    const gdn::parameter_reduce::Plan p(c,2048,8);
    require(p.parameters==2024 && p.tiles==64 && p.elements*sizeof(float)==518144,
            "default batch partial workspace estimate");
    require(!gdn::parameter_reduce::eligible(1,2048),"decode must preserve old path");
    require(!gdn::parameter_reduce::eligible(255,2),"short reduction threshold");
    require(gdn::parameter_reduce::eligible(256,2),"batch row threshold");
    for (std::size_t tile:{128,256,512}) {
        const gdn::parameter_reduce::Plan tuned(c,2048,8,tile);
        require(tuned.rows_per_tile==tile && tuned.tiles==16384/tile &&
                tuned.elements==tuned.parameters*tuned.tiles,"tuned partial workspace estimate");
        require(gdn::parameter_reduce::eligible(256,2),"row tile must not affect selection threshold");
    }
    for (std::size_t invalid:{0,64,129,1024}) {
        bool threw=false;
        try { const gdn::parameter_reduce::Plan bad(c,2048,8,invalid);(void)bad; }
        catch (const std::invalid_argument&) { threw=true; }
        require(threw,"invalid reduction row tile accepted");
    }
    const gdn::parameter_reduce::Plan zero(c,0,8);
    require(zero.tiles==0 && zero.elements==0,"empty reduction scratch");
    for (auto pair:{std::pair<std::size_t,std::size_t>{std::numeric_limits<std::size_t>::max(),2},
                   {std::numeric_limits<std::size_t>::max(),1}}) {
        bool threw=false;
        try { const gdn::parameter_reduce::Plan overflow(c,pair.first,pair.second);(void)overflow; }
        catch (const std::overflow_error&) { threw=true; }
        require(threw,"unchecked parameter-reduction size overflow");
    }
}
}
int main() {
    planning();
    for (std::size_t tile_rows:{128,256,512}) {
    for (int conv:{1,3,7}) for (auto n:{std::size_t(0),std::size_t(1),std::size_t(5),std::size_t(257),std::size_t(513)})
      for (auto B:{std::size_t(0),std::size_t(1),std::size_t(3)}) for (bool initial:{false,true}) {
        const gdn::Config c{7,2,3,5,2,conv,1e-5};
        check<float,float>(c,n,B,0,initial,tile_rows);
        check<float,gdn::BFloat16>(c,n,B,16,initial,tile_rows);
      }
    const gdn::Config odd{33,2,16,24,2,3,1e-5};
    check<float,float>(odd,513,3,16,true,tile_rows);
    check<float,gdn::BFloat16>(odd,513,3,16,true,tile_rows);
    check<double,double>(odd,513,3,16,true,tile_rows);
    const gdn::Config long_case{7,2,3,5,2,5,1e-5};
    check<float,float>(long_case,2048,8,16,true,tile_rows);
    check<float,gdn::BFloat16>(long_case,2048,8,16,true,tile_rows);
    check<float,gdn::BFloat16>(long_case,32768,1,16,true,tile_rows);
    }
    std::cout << "parameter reduction cases=" << cases << " close=" << comparisons
              << " exact=" << exact << " guards=" << guards
              << " max_serial=" << std::setprecision(10) << max_serial
              << " max_fp64=" << max_oracle << '\n';
}
