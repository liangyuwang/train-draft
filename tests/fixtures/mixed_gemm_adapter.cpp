// Host-only adapter for extracted production CUDA mixed-GEMM helpers.
// TF32 numeric rounding is intentionally NOT emulated: only its requested
// cuBLAS compute mode is checked. BF16 conversion uses the real portable codec.
#include "gdn_backend.hpp"
#include "gdn_math.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using cudaStream_t=int;
using cudaError_t=int;
constexpr int cudaSuccess=0;
inline const char* cudaGetErrorString(int){return "host runtime adapter";}
inline int cudaGetLastError(){return cudaSuccess;}
struct HostDim { unsigned x=1,y=1,z=1; };
HostDim threadIdx{0,0,0},blockIdx{0,0,0},blockDim{1,1,1},gridDim{1,1,1};
using cublasHandle_t=int;
using cublasStatus_t=int;
constexpr int CUBLAS_STATUS_SUCCESS=0,CUBLAS_POINTER_MODE_HOST=0,CUBLAS_GEMM_DEFAULT=0;
enum cublasOperation_t { CUBLAS_OP_N,CUBLAS_OP_T };
enum cudaDataType_t { CUDA_R_32F,CUDA_R_16BF };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_COMPUTE_32F_FAST_TF32,
                           CUBLAS_COMPUTE_32F_FAST_16BF,CUBLAS_COMPUTE_32F };
inline int cublasSetStream(int,int){return 0;}
inline int cublasSetPointerMode(int,int){return 0;}
struct Call { cudaDataType_t a,b,c;cublasComputeType_t compute;float beta;bool fp64=false; };
std::vector<Call> calls;
float read_value(const void* p,cudaDataType_t dtype,std::size_t index) {
    if(dtype==CUDA_R_16BF)return float(static_cast<const gdn::BFloat16*>(p)[index]);
    return static_cast<const float*>(p)[index];
}
int cublasGemmEx(cublasHandle_t,cublasOperation_t opa,cublasOperation_t opb,int m,int n,int k,
    const float* alpha,const void* a,cudaDataType_t at,int lda,const void* b,cudaDataType_t bt,int ldb,
    const float* beta,void* out,cudaDataType_t ct,int ldc,cublasComputeType_t compute,int) {
    if(m<1||n<1||k<1||ct!=CUDA_R_32F||lda<(opa==CUBLAS_OP_N?m:k)||ldb<(opb==CUBLAS_OP_N?k:n)||ldc<m)
        throw std::runtime_error("invalid cuBLAS matrix dimension/dtype contract");
    calls.push_back({at,bt,ct,compute,*beta,false});
    auto* c=static_cast<float*>(out);
    for(int col=0;col<n;++col)for(int row=0;row<m;++row) {
        float sum=0;
        for(int inner=0;inner<k;++inner) {
            float av=read_value(a,at,opa==CUBLAS_OP_N?row+inner*lda:inner+row*lda);
            float bv=read_value(b,bt,opb==CUBLAS_OP_N?inner+col*ldb:col+inner*ldb);
            if(compute==CUBLAS_COMPUTE_32F_FAST_16BF){av=gdn::bf16_round(av);bv=gdn::bf16_round(bv);}
            sum+=av*bv;
        }
        c[row+col*ldc]=*alpha*sum+(*beta?*beta*c[row+col*ldc]:0.f);
    }
    return CUBLAS_STATUS_SUCCESS;
}
int cublasDgemm(cublasHandle_t,cublasOperation_t opa,cublasOperation_t opb,int m,int n,int k,
    const double* alpha,const double* a,int lda,const double* b,int ldb,const double* beta,double* c,int ldc) {
    calls.push_back({CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F_PEDANTIC,float(*beta),true});
    for(int col=0;col<n;++col)for(int row=0;row<m;++row) {
        double sum=0;
        for(int inner=0;inner<k;++inner)sum+=a[opa==CUBLAS_OP_N?row+inner*lda:inner+row*lda]*b[opb==CUBLAS_OP_N?inner+col*ldb:col+inner*ldb];
        c[row+col*ldc]=*alpha*sum+(*beta?*beta*c[row+col*ldc]:0.);
    }
    return CUBLAS_STATUS_SUCCESS;
}

// @EXTRACTED_GEMM_PREFIX@

namespace {
using BF=gdn::BFloat16;
template<class T>using Vec=std::vector<T>;
struct Statistics {std::size_t cases=0,values=0,dtype_calls=0,guard_checks=0;double max_error=0;} stats;
void require(bool yes,const char* message){if(!yes)throw std::runtime_error(message);}
template<class T>Vec<T> values(std::size_t count,double phase) {
    Vec<T> result(count);for(std::size_t i=0;i<count;++i)result[i]=T(float(.37*std::sin(i*.71+phase)));return result;
}
void check(float a,float b,const char* label) {
    const double error=std::abs(double(a)-b),limit=2e-6*(1+std::abs(double(b)));
    if(!std::isfinite(a)||!std::isfinite(b)||error>limit)throw std::runtime_error(std::string(label)+" error="+std::to_string(error));
    stats.max_error=std::max(stats.max_error,error);++stats.values;
}
void dtype_contract(gdn::MatmulPrecision precision,bool storage_bf16,bool fp64=false) {
    require(!calls.empty(),"expected cuBLAS calls absent");
    for(const auto& call:calls) {
        require(call.fp64==fp64,"FP64 compute branch mismatch");
        if(!fp64) {
            const auto input=storage_bf16&&precision==gdn::MatmulPrecision::BF16?CUDA_R_16BF:CUDA_R_32F;
            const auto compute=precision==gdn::MatmulPrecision::BF16
                ?(storage_bf16?CUBLAS_COMPUTE_32F:CUBLAS_COMPUTE_32F_FAST_16BF)
                :(precision==gdn::MatmulPrecision::TF32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F_PEDANTIC);
            require(call.a==input&&call.b==input&&call.c==CUDA_R_32F,"cuBLAS operand storage dtype mismatch");
            require(call.compute==compute,"cuBLAS requested arithmetic mode mismatch");
        }
        ++stats.dtype_calls;
    }
}
template<class T,class Storage>void gemm_case(const gdn::Config& c,std::size_t n,std::size_t B,int wc,gdn::MatmulPrecision precision) {
    constexpr bool mixed=!std::is_same<T,Storage>::value;
    const std::size_t rows=n*B;
    const gdn::ParamLayout pshape(c);
    const auto p=values<Storage>(pshape.total,.2),x=values<Storage>(rows*c.dim,.3),dy=values<Storage>(rows*c.dim,.4);
    const auto si=values<T>(B*gdn::StateLayout(c).total,.7);
    for(int phase:{1,6})for(bool save:{false,true}) {
        const auto core=gdn::planned_workspace_size(c,n,save,wc,B);
        const auto extra=mixed?gdn::MixedGemmLayout(c,n,B,precision!=gdn::MatmulPrecision::BF16).total:0;
        auto work=values<T>(core+extra+2,.9),expected=work;
        work.front()=expected.front()=T(321.125);work.back()=expected.back()=T(-123.75);
        auto actual_y=values<Storage>(x.size(),.8),expected_y=actual_y;
        calls.clear();
        const bool dispatched=gdn::cuda_compute::forward_gemm<T,Storage>(0,0,precision,phase,c,n,p.data(),x.data(),work.data()+1,
                                           actual_y.data(),save,wc,B);
        require(dispatched,"missing forward GEMM dispatch");
        for(std::size_t job=0;job<gdn::forward_jobs(phase,c,n,B);++job)
            gdn::forward_job<T,Storage>(phase,job,c,n,p.data(),x.data(),si.data(),expected.data()+1,expected_y.data(),nullptr,save,wc,B,
                                         precision==gdn::MatmulPrecision::BF16);
        for(std::size_t i=0;i<core;++i)check(float(work[i+1]),float(expected[i+1]),"forward GEMM workspace");
        for(std::size_t i=0;i<x.size();++i)check(float(actual_y[i]),float(expected_y[i]),"projection+residual output");
        require(work.front()==T(321.125)&&work.back()==T(-123.75),"forward pack workspace overrun");stats.guard_checks+=2;
        dtype_contract(precision,mixed,std::is_same<T,double>::value);
    }
    for(int phase:{0,5,7}) {
        const auto core=gdn::planned_workspace_size(c,n,true,wc,B);
        const auto extra=mixed?gdn::MixedGemmLayout(c,n,B,precision!=gdn::MatmulPrecision::BF16).total:0;
        auto work=values<T>(core+extra+2,1.2),expected=work;
        work.front()=expected.front()=T(321.125);work.back()=expected.back()=T(-123.75);
        auto dp=values<T>(p.size(),1.3),expected_dp=dp;
        calls.clear();
        require(gdn::cuda_compute::backward_gemm<T,Storage>(0,0,precision,phase,c,n,p.data(),work.data()+1,dy.data(),dp.data(),wc,B),"missing backward GEMM dispatch");
        const std::size_t first=phase==7?pshape.q:0,last=phase==7?pshape.beta_bias:gdn::backward_jobs(phase,c,n,B);
        for(std::size_t job=first;job<last;++job)
            gdn::backward_job<T,Storage>(phase,job,c,n,p.data(),x.data(),si.data(),expected.data()+1,dy.data(),nullptr,nullptr,nullptr,expected_dp.data(),wc,B,
                                          precision==gdn::MatmulPrecision::BF16);
        for(std::size_t i=0;i<core;++i)check(float(work[i+1]),float(expected[i+1]),"backward GEMM workspace");
        for(std::size_t i=0;i<dp.size();++i)check(float(dp[i]),float(expected_dp[i]),"GEMM shared dW sum");
        require(work.front()==T(321.125)&&work.back()==T(-123.75),"backward pack workspace overrun");stats.guard_checks+=2;
        dtype_contract(precision,mixed,std::is_same<T,double>::value);
        if(phase==7)for(const auto& call:calls)require(call.beta==1,"dW GEMM must accumulate into existing FP32 buffer");
    }
    ++stats.cases;
}
void empty_dispatch() {
    gdn::Config c;
    for(std::size_t n:{0,1})for(std::size_t B:{0,1})if(!n||!B) {
        calls.clear();
        require((gdn::cuda_compute::forward_gemm<float,BF>(0,0,gdn::MatmulPrecision::BF16,1,c,n,nullptr,nullptr,nullptr,nullptr,false,0,B)),"empty forward dispatch");
        require((gdn::cuda_compute::backward_gemm<float,BF>(0,0,gdn::MatmulPrecision::BF16,7,c,n,nullptr,nullptr,nullptr,nullptr,0,B)),"empty backward dispatch");
        require(calls.empty(),"empty tensors must not invoke cuBLAS");++stats.cases;
    }
}
} // namespace
int main() {
    try {
        empty_dispatch();
        for(auto c:{gdn::Config{7,2,3,5,2,4,1e-5},gdn::Config{3,1,2,7,1,1,1e-5},gdn::Config{19,3,2,1,2,4,1e-5}})
            for(std::size_t B:{1,3})for(std::size_t n:{1,5,17})for(int wc:{0,16})
                for(auto precision:{gdn::MatmulPrecision::FP32,gdn::MatmulPrecision::TF32,gdn::MatmulPrecision::BF16}) {
                    gemm_case<float,BF>(c,n,B,wc,precision);
                    gemm_case<float,float>(c,n,B,wc,precision);
                }
        gemm_case<double,double>(gdn::Config{7,2,3,5,1,4,1e-5},5,3,0,gdn::MatmulPrecision::FP32);
        std::cout<<std::setprecision(12)<<"PASS mixed GEMM host adapter cases="<<stats.cases<<" compared_values="<<stats.values
                 <<" dtype_dispatch_checks="<<stats.dtype_calls<<" guard_checks="<<stats.guard_checks<<" max_abs="<<stats.max_error<<'\n';
    }catch(const std::exception& error){std::cerr<<"FAIL mixed GEMM host adapter: "<<error.what()<<'\n';return 1;}
}
