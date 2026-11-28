#include "gdn_backend.hpp"
#include "gdn_parameter_reduce.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
std::size_t cases=0,launches=0,guard_checks=0,shell_dispatch_checks=0;
void require(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
float* allocation_begin=nullptr;
float* allocation_end=nullptr;
}
namespace gdn { namespace parameter_reduce_cuda {
// Stream-ordered launch spy: validate the actual backend's selected pointer and
// touch both scratch endpoints. Actual reduction kernels are tested separately.
template<class T,class Storage> void launch(int stream,const Config& c,std::size_t n,
    std::size_t batches,int wc,const Storage*,const T*,const T* workspace,T* dp,T* scratch,
    std::size_t tile_rows) {
    static_assert(std::is_same<T,float>::value,"only FP32 reduction should instantiate");
    require(stream==19,"reduction did not use compute stream");
    require(dp!=nullptr,"null dW dispatched");
    const auto base=planned_workspace_size(c,n,true,wc,batches);
    const auto plan=parameter_reduce::Plan(c,n,batches,tile_rows);
    require(scratch==workspace+base,"reduction scratch overlaps core/WY factors");
    require(scratch>=allocation_begin && scratch+plan.elements<=allocation_end,
            "reduction scratch exceeds actual backend reservation");
    scratch[0]=51.25f;scratch[plan.elements-1]=-73.5f;
    ++launches;
}
} }

// The Python runner inserts methods/dispatch copied from backend_cuda.cu.
#include GDN_OPTIMIZATION_DISPATCH_METHODS

namespace {
template<class T,class Storage> void sweep() {
    const gdn::Config c{7,2,3,5,2,3,1e-5};
    for (auto gemm:{gdn::GemmMode::Scalar,gdn::GemmMode::Tiled,gdn::GemmMode::Cublas}) {
      if (!std::is_same<T,Storage>::value && gemm==gdn::GemmMode::Tiled) continue; // constructor rejects.
      for (auto precision:{gdn::MatmulPrecision::FP32,gdn::MatmulPrecision::BF16}) {
        if (std::is_same<T,double>::value && precision!=gdn::MatmulPrecision::FP32) continue;
        if (gemm!=gdn::GemmMode::Cublas && precision!=gdn::MatmulPrecision::FP32) continue;
        for (auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto})
          for (int tile_rows:{128,256,512}) for (bool enabled:{false,true}) for (auto n:{std::size_t(0),std::size_t(1),std::size_t(127),std::size_t(256),std::size_t(513)})
            for (auto B:{std::size_t(0),std::size_t(1),std::size_t(3),std::size_t(8)}) {
              gdn::BackendOptions options;options.gemm=gemm;options.recurrence=mode;
              options.matmul_precision=precision;options.parallel_param_grads=enabled;options.param_grad_rows=tile_rows;
              Probe<T,Storage> probe(options);
              const auto wc=gdn::selected_wy_chunk(options,n);
              const bool eligible=std::is_same<T,float>::value && enabled && gemm!=gdn::GemmMode::Scalar && n>1 && n*B>=512;
              require(probe.use_param_reduction(n,B)==eligible,"unexpected reduction eligibility");
              for (bool training:{false,true}) {
                const auto base=gdn::planned_workspace_size(c,n,training,wc,B);
                const auto total=probe.workspace_size(c,n,training,B);
                const std::size_t mixed=(!std::is_same<T,Storage>::value && gemm==gdn::GemmMode::Cublas)?
                    gdn::MixedGemmLayout(c,n,B,precision!=gdn::MatmulPrecision::BF16).total:0;
                const std::size_t reduction=training && eligible?gdn::parameter_reduce::Plan(c,n,B,std::size_t(tile_rows)).elements:0;
                // Both layouts must fit independently; the max, not their sum,
                // demonstrates deliberate aliasing without hidden extra storage.
                require(total>=base && total-base>=mixed && total-base>=reduction,"scratch under-reserved");
                require(total-base==std::max(mixed,reduction),"scratch not shared by sequential consumers");
                ++cases;
              }
              const auto base=gdn::planned_workspace_size(c,n,true,wc,B);
              const auto total=probe.workspace_size(c,n,true,B);
              std::vector<T> work(total+2,T(-314.25));
              T dp=T(0);
              if constexpr (std::is_same<T,float>::value) {
                allocation_begin=work.data()+1;allocation_end=work.data()+1+total;
              }
              // Actual phase7 dispatch must be skipped without dW and on every
              // other phase. For Cublas failure, skip_matrices is false and the
              // serial kernel remains responsible for ALL parameters.
              for (bool have_dp:{false,true}) for (bool cublas_done:{false,true})
                for (int phase:{0,2,7}) {
                  const bool tiled=gemm==gdn::GemmMode::Tiled && n>0;
                  const auto before=launches;
                  const bool result=probe.dispatch(phase,tiled,cublas_done,c,int(n),B,wc,
                      work.data()+1,have_dp?&dp:nullptr);
                  const bool expected=phase==7 && (tiled||cublas_done) && have_dp && eligible;
                  require(result==expected,"backend selected an unexpected reduction phase");
                  require(launches-before==std::size_t(expected),"unexpected launch count");
                  require(work.front()==T(-314.25) && work.back()==T(-314.25),"scratch guard overwrite");
                  if (base) require(work[base]==T(-314.25),"WY/core tail overwritten");
                  guard_checks+=3;
                }
              require(probe.stats_.param_reduction_calls<=2,"dispatch counter duplicated");
            }
      }
    }
}
void nonmonotonic_tail() {
    gdn::Config c;c.dim=32;c.heads=1;c.key_dim=64;c.value_dim=96;
    gdn::BackendOptions options;options.wy_min_tokens=64;
    for (int tile_rows:{128,256,512}) {
        options.param_grad_rows=tile_rows;
        Probe<float,float> fp32(options);Probe<float,gdn::BFloat16> bf16(options);
        for (auto B:{std::size_t(1),std::size_t(8),std::size_t(16)}) {
            require(gdn::selected_wy_chunk(options,64)==32 && gdn::selected_wy_chunk(options,31)==0,
                    "tail fixture must cross WY/recurrent dispatch");
            const auto full=fp32.workspace_size(c,64,true,B),tail=fp32.workspace_size(c,31,true,B);
            const auto mixed_full=bf16.workspace_size(c,64,true,B),mixed_tail=bf16.workspace_size(c,31,true,B);
            require(tail>full && mixed_tail>mixed_full,"short recurrent tail capacity is not monotonic");
            // Session reservation must include every selected window/tail shape;
            // changing row granularity must never erase its state capacity.
            require(tail>=gdn::planned_workspace_size(c,31,true,0,B),"FP32 tail state was truncated");
            require(mixed_tail>=gdn::planned_workspace_size(c,31,true,0,B),"BF16 tail state was truncated");
            ++cases;
        }
    }
}

void large_plan() {
    gdn::BackendOptions options;options.recurrence=gdn::RecurrenceMode::WY;
    const gdn::Config c{128,2,64,96,4,4,1e-5};
    for (int tile_rows:{128,256,512}) {
    options.param_grad_rows=tile_rows;
    Probe<float,float> fp32(options);Probe<float,gdn::BFloat16> bf16(options);
    for (auto B:{std::size_t(1),std::size_t(8),std::size_t(16)}) {
        const auto base=gdn::planned_workspace_size(c,2048,true,32,B);
        const auto partial=gdn::parameter_reduce::Plan(c,2048,B,std::size_t(tile_rows)).elements;
        require(fp32.workspace_size(c,2048,true,B)==base+partial,"FP32 large batch reduction scratch");
        require(bf16.workspace_size(c,2048,true,B)>=base+partial,"BF16 large batch reduction scratch");
    }
    }
    Probe<float,float> fp32(options);
    bool overflow=false;
    try { fp32.workspace_size(c,std::numeric_limits<std::size_t>::max(),true,8); }
    catch (const std::overflow_error&) { overflow=true; }
    require(overflow,"oversize workspace was not rejected");
    for (int tile:{0,1,2,4,8,16,32}) for (int warps:{1,2,4}) {
        options.wy_value_tile=tile;options.wy_tensor_warps=warps;
        gdn::validate_tuning_options(options);
    }
    for (int bad:{-1,3,64}) {
        options.wy_value_tile=bad;
        bool threw=false;try { gdn::selected_wy_chunk(options,512); }
        catch(const std::invalid_argument&) { threw=true; }
        require(threw,"invalid value tile accepted");
    }
    options.wy_value_tile=0;
    for (int bad:{0,3,8}) {
        options.wy_tensor_warps=bad;
        bool threw=false;try { gdn::selected_wy_chunk(options,512); }
        catch(const std::invalid_argument&) { threw=true; }
        require(threw,"invalid tensor warp count accepted");
    }
    options.wy_tensor_warps=1;
    for (int bad:{0,64,1024}) {
        options.param_grad_rows=bad;
        bool threw=false;try { gdn::selected_wy_chunk(options,512); }
        catch(const std::invalid_argument&) { threw=true; }
        require(threw,"invalid row tile accepted");
    }
    options.param_grad_rows=256;
    options.wy_precision=gdn::WYPrecision::BF16x6;
    for (bool enabled:{false,true}) for (auto gemm:{gdn::GemmMode::Scalar,gdn::GemmMode::Tiled,gdn::GemmMode::Cublas})
      for (std::size_t n:{std::size_t(0),std::size_t(1),std::size_t(2),std::size_t(2048)}) {
        options.parallel_shell=enabled;options.gemm=gemm;
        const bool eligible=enabled && gemm!=gdn::GemmMode::Scalar && n>1;
        require(Probe<float,float>(options).use_parallel_shell(n)==eligible,"FP32 warp shell eligibility");
        require(Probe<float,gdn::BFloat16>(options).use_parallel_shell(n)==eligible,"BF16 warp shell eligibility");
        require(!Probe<double,double>(options).use_parallel_shell(n),"FP64 shell must retain scalar order");
        shell_dispatch_checks+=3;
      }
    for (bool gradients:{false,true}) for (bool boundary:{false,true}) for (bool solve:{false,true}) {
        options.wy_tensor_backward=gradients;options.wy_tensor_boundary=boundary;options.wy_parallel_solve=solve;
        Probe<float,float> f(options);Probe<float,gdn::BFloat16> b(options);Probe<double,double> d(options);
        require(f.use_tensor_gradients()==gradients && b.use_tensor_gradients()==gradients && !d.use_tensor_gradients(),"gradient TC dtype policy");
        require(f.use_tensor_boundary()==boundary && b.use_tensor_boundary()==boundary && !d.use_tensor_boundary(),"boundary TC dtype policy");
        require(f.use_parallel_solve()==solve && b.use_parallel_solve()==solve && !d.use_parallel_solve(),"cooperative solve dtype policy");
        shell_dispatch_checks+=3;
    }
    for (auto local:{gdn::WYPrecision::FP32,gdn::WYPrecision::BF16x6,gdn::WYPrecision::BF16})
      for (auto core:{gdn::WYCorePrecision::BF16x6,gdn::WYCorePrecision::BF16}) {
        options.wy_precision=local;options.wy_core_precision=core;
        Probe<float,float> f(options);Probe<float,gdn::BFloat16> b(options);Probe<double,double> d(options);
        require(f.use_tensor_wy()==(local!=gdn::WYPrecision::FP32) && b.use_tensor_wy()==f.use_tensor_wy() && !d.use_tensor_wy(),"direct/local TC dtype policy");
        require(f.direct_local()==(local==gdn::WYPrecision::BF16),"direct local precision dispatch");
        require(f.direct_core()==(core==gdn::WYCorePrecision::BF16),"independent direct core precision dispatch");
        shell_dispatch_checks+=3;
      }
    Probe<float,float> tc(options);Probe<double,double> reference(options);
    require(tc.use_tensor_wy() && !reference.use_tensor_wy(),"Tensor Core dispatch dtype selection");
}
}
int main() {
    sweep<float,float>();sweep<float,gdn::BFloat16>();sweep<double,double>();large_plan();nonmonotonic_tail();
    std::cout << "actual backend workspace/dispatch checks=" << cases << " launch_spy_calls=" << launches
              << " guard_checks=" << guard_checks << " shell_dispatch_checks=" << shell_dispatch_checks << '\n';
}
