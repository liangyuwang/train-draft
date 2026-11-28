#include "gdn_wy_math.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
using cudaStream_t=int;
using __nv_bfloat16=std::uint16_t;
#define __align__(n) alignas(n)
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize=0;
template<class F> int cudaFuncSetAttribute(F,int,int){return 0;}
inline int cudaGetLastError(){return 0;}
static std::vector<std::string> launches;
static std::size_t checks=0,cases=0,expected_batches=0,expected_work_stride=0,expected_state_stride=0;
void require(bool ok,const char* message){++checks;if(!ok)throw std::runtime_error(message);}
template<class T> void launch(const std::string& event,T* work,std::size_t batches,std::size_t stride){
    require(batches==expected_batches,"batch count lost at dispatch");
    require(stride==expected_work_stride,"workspace stride lost at dispatch");
    launches.push_back(event);*work+=T(1);
}
namespace gdn {
namespace cuda_compute {inline void cuda_check(int,const char*){}}
namespace wy_tensor {
template<int Stage> void local(cudaStream_t,const wy::Shape&,const wy::Inputs<float>&,float* work,
    std::size_t batches,std::size_t stride,float*,const float*,int warps,bool direct=false){
    require(warps==1 || warps==2 || warps==4,"invalid local warps");
    launch("local"+std::to_string(Stage)+(direct?"/bf16":"/bf16x6"),work,batches,stride);
}}
namespace wy_backward_tensor {
inline void state_products(cudaStream_t,const wy::Shape&,const wy::Inputs<float>&,float* work,
    const float*,const wy::Gradients<float>&,std::size_t batches,std::size_t stride,int warps,bool direct=false){
    require(warps==1 || warps==2 || warps==4,"invalid gradient warps");
    launch(direct?"state4/bf16":"state4/bf16x6",work,batches,stride);
}
inline void local_gradients(cudaStream_t,const wy::Shape&,const wy::Inputs<float>&,float* work,
    const float*,const wy::Gradients<float>&,std::size_t batches,std::size_t stride,int warps,bool direct=false){
    require(warps==1 || warps==2 || warps==4,"invalid gradient warps");
    launch(direct?"gradient6/bf16":"gradient6/bf16x6",work,batches,stride);
}}
namespace wy_boundary_tensor {
constexpr std::size_t value_width=16;
// @BOUNDARY_PACKED@
// @BOUNDARY_SHARED@
inline void forward(cudaStream_t,const wy::Shape&,const wy::Inputs<float>&,float* work,const float*,float*,
    std::size_t batches,std::size_t stride,std::size_t state_stride,std::size_t,int warps,bool direct=false){
    require(warps==1 || warps==2 || warps==4,"invalid boundary warps");
    require(state_stride==expected_state_stride,"forward state stride lost");
    launch(direct?"boundary_f/bf16":"boundary_f/bf16x6",work,batches,stride);
}
inline void backward(cudaStream_t,const wy::Shape&,const wy::Inputs<float>&,float* work,const float*,const float*,float*,
    std::size_t batches,std::size_t stride,std::size_t state_stride,std::size_t,int warps,bool direct=false){
    require(warps==1 || warps==2 || warps==4,"invalid boundary warps");
    require(state_stride==expected_state_stride,"backward state stride lost");
    launch(direct?"boundary_b/bf16":"boundary_b/bf16x6",work,batches,stride);
}}
namespace wy_cuda {
template<int Stage,class T> void local(cudaStream_t,std::size_t,const wy::Shape&,const wy::Inputs<T>&,T* work,
    std::size_t batches,std::size_t stride,T* =nullptr,const T* =nullptr,const wy::Gradients<T>& ={}){
    launch("simt"+std::to_string(Stage),work,batches,stride);
}
template<class T> void forward_state_kernel(wy::Shape,wy::Inputs<T>,T* work,const T*,T*,int,
    std::size_t batches,std::size_t stride,std::size_t state_stride){
    require(state_stride==expected_state_stride,"SIMT forward state stride lost");
    launch("boundary_f/simt",work,batches,stride);
}
template<class T> void backward_state_kernel(wy::Shape,wy::Inputs<T>,T* work,const T*,const T*,T*,int,
    std::size_t batches,std::size_t stride,std::size_t state_stride,bool parallel=false){
    require(state_stride==expected_state_stride,"SIMT backward state stride lost");
    launch(parallel?"boundary_b/solve":"boundary_b/simt",work,batches,stride);
}
// @DISPATCH@
}}

template<class T> void check(bool local,bool grads,bool boundary,bool direct_local,bool direct_core,int warps,bool training){
    gdn::Config cfg;cfg.heads=2;cfg.key_dim=17;cfg.value_dim=19;
    constexpr std::size_t n=65,batches=3,max_shared=96*1024;
    const auto s=gdn::wy_cuda::shape(cfg,n,32);
    expected_batches=batches;expected_state_stride=gdn::StateLayout(cfg).total;
    expected_work_stride=gdn::wy::Layout(s,training).total;
    T a=T(0),w=T(0);launches.clear();
    gdn::wy_cuda::forward(0,cfg,n,32,&a,&a,&a,&a,&a,&a,&w,&a,&a,training,max_shared,batches,
                         local,4,warps,boundary,direct_local,direct_core);
    constexpr bool fp32=std::is_same<T,float>::value;
    const auto lc=direct_local?"/bf16":"/bf16x6",cc=direct_core?"/bf16":"/bf16x6";
    std::vector<std::string> expected={local && fp32?std::string("local0")+lc:"simt0","simt1",
        boundary && fp32?std::string("boundary_f")+cc:"boundary_f/simt",
        local && fp32?std::string("local2")+lc:"simt2"};
    require(launches==expected,"forward precision routes are not independent");
    require(w==T(expected.size()),"unexpected forward mutation count");
    launches.clear();w=T(0);expected_work_stride=gdn::wy::Layout(s,true).total;
    gdn::wy_cuda::backward(0,cfg,n,32,&a,&a,&a,&a,&a,&w,&a,&a,&a,&a,&a,&a,&a,&a,
                          max_shared,batches,local,4,warps,grads,boundary,true,direct_local,direct_core);
    expected={boundary && fp32?std::string("boundary_b")+cc:"boundary_b/solve",
        local && fp32?std::string("local3")+lc:"simt3",
        grads && fp32?std::string("state4")+cc:"simt4","simt5",
        grads && fp32?std::string("gradient6")+cc:"simt6","simt7","simt8"};
    require(launches==expected,"backward route or required state4->decay5->gradient6 ordering changed");
    require(w==T(expected.size()),"unexpected backward mutation count");++cases;
}
void rejected_before_mutation(bool backward,bool direct,int warps,bool simt=false){
    gdn::Config cfg;cfg.key_dim=17;cfg.value_dim=19;const auto s=gdn::wy_cuda::shape(cfg,65,32);
    float x=0,work=19;launches.clear();bool rejected=false;
    const auto bytes=simt?std::size_t(1):gdn::wy_boundary_tensor::shared_bytes(s,warps,direct)-1;
    try{
        if(backward)gdn::wy_cuda::backward(0,cfg,65,32,&x,&x,&x,&x,&x,&work,&x,&x,&x,&x,&x,&x,&x,&x,
            bytes,3,true,4,warps,true,!simt,true,true,direct);
        else gdn::wy_cuda::forward(0,cfg,65,32,&x,&x,&x,&x,&x,&x,&work,&x,&x,true,
            bytes,3,true,4,warps,!simt,true,direct);
    }catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"undersized shared memory unexpectedly accepted");
    require(launches.empty()&&work==19,"capacity rejection occurred after a launch mutated state");++cases;
}
void zero_batch(){
    gdn::Config cfg;float x=0,w=31;launches.clear();
    gdn::wy_cuda::forward(0,cfg,65,32,&x,&x,&x,&x,&x,&x,&w,&x,&x,true,0,0,true,4,4,true,true,true);
    gdn::wy_cuda::backward(0,cfg,65,32,&x,&x,&x,&x,&x,&w,&x,&x,&x,&x,&x,&x,&x,&x,0,0,true,4,4,true,true,true,true,true);
    require(launches.empty()&&w==31,"zero batch should bypass launch and capacity planning");++cases;
}
int main(){
    for(int warps:{1,2,4})for(int mask=0;mask<32;++mask)for(bool training:{false,true}){
        check<float>(mask&1,mask&2,mask&4,mask&8,mask&16,warps,training);
        check<double>(mask&1,mask&2,mask&4,mask&8,mask&16,warps,training);
    }
    for(int warps:{1,2,4})for(bool direct:{false,true})for(bool backward:{false,true}){
        rejected_before_mutation(backward,direct,warps);rejected_before_mutation(backward,direct,warps,true);
    }
    zero_batch();
    std::cout<<"HOST ONLY actual WY dispatch: "<<cases<<" cases, "<<checks<<" checks; direct-local/core independent, FP64 fallback, stage4->5->6 order, capacity rejection before mutation. No CUDA compilation.\n";
}
