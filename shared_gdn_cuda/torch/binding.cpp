// Tensor-only CUDA binding. A WeightSession borrows the current PyTorch stream,
// keeps streams/handles/workspaces alive across calls, and joins every transfer
// back onto that stream before allocator-owned tensors can be reused.
// A scoped session synchronizes/restores the context-wide L2 policy only when
// closed. The one-shot compatibility path closes its temporary session on return.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "gdn_backend.hpp"
#include "gdn_activation_plan.hpp"
#include "gdn_rule_torch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using torch::Tensor;
using Size=std::size_t;
namespace py=pybind11;

Size mul(Size a,Size b) {
    TORCH_CHECK(!b || a<=Size(std::numeric_limits<int64_t>::max())/b,"GDN tensor size exceeds int64");
    return a*b;
}
int64_t dim(Size value) {
    TORCH_CHECK(value<=Size(std::numeric_limits<int64_t>::max()),"GDN size exceeds int64");
    return static_cast<int64_t>(value);
}
gdn::Config configuration(const std::vector<int64_t>& values,double epsilon) {
    TORCH_CHECK(values.size()==6,"config must be [dim,heads,key_dim,value_dim,loops,conv_size]");
    for (auto value:values)
        TORCH_CHECK(value>0 && value<=std::numeric_limits<int>::max(),"config dimensions must be positive int32");
    TORCH_CHECK(std::isfinite(epsilon) && epsilon>0,"norm epsilon must be finite and positive");
    gdn::Config c;
    c.dim=int(values[0]); c.heads=int(values[1]); c.key_dim=int(values[2]);
    c.value_dim=int(values[3]); c.loops=int(values[4]); c.conv_size=int(values[5]); c.norm_epsilon=epsilon;
    const Size q=mul(c.heads,c.key_dim),v=mul(c.heads,c.value_dim);
    for (Size count:{mul(q,c.dim),mul(v,c.dim),mul(q,c.value_dim),mul(q,c.conv_size),mul(v,c.conv_size),mul(c.heads,c.dim)})
        mul(count,128);
    mul(mul(q,c.value_dim),Size(c.loops)*128);
    mul(mul(q+q+v,c.conv_size),Size(c.loops)*128);
    return c;
}
c10::ScalarType compute_dtype(const Tensor& tensor) {
    return tensor.scalar_type()==torch::kBFloat16?torch::kFloat32:tensor.scalar_type();
}
auto compute_options(const Tensor& tensor) {
    return tensor.options().dtype(compute_dtype(tensor)).requires_grad(false);
}
template<class A> A* tensor_data(const Tensor& tensor) {
    if constexpr (std::is_same<A,gdn::BFloat16>::value) {
        static_assert(sizeof(gdn::BFloat16)==sizeof(at::BFloat16),"BF16 storage size differs");
        return reinterpret_cast<A*>(tensor.data_ptr<at::BFloat16>());
    } else return tensor.data_ptr<A>();
}
void tensor_check(const Tensor& t,const Tensor& anchor,const char* name,bool compute=false) {
    TORCH_CHECK(t.defined() && t.is_cuda(),name," must be a CUDA tensor");
    TORCH_CHECK(t.device()==anchor.device() && t.scalar_type()==(compute?compute_dtype(anchor):anchor.scalar_type()),name," device/dtype differs from its storage/compute contract");
    TORCH_CHECK(t.layout()==c10::kStrided && t.is_contiguous(),name," must be contiguous and strided");
}
void parameter_check(const Tensor& p) {
    TORCH_CHECK(p.defined() && p.is_cuda(),"parameters must be a CUDA tensor");
    TORCH_CHECK(p.scalar_type()==torch::kFloat32 || p.scalar_type()==torch::kFloat64 || p.scalar_type()==torch::kBFloat16,"native GDN supports BF16/FP32/FP64");
    tensor_check(p,p,"parameters");
    TORCH_CHECK(p.dim()==1 && p.numel()>0,"parameters must be a nonempty flat tensor");
}
void parameter_check(const Tensor& p,const gdn::Config& c) {
    parameter_check(p);
    TORCH_CHECK(p.numel()==dim(gdn::ParamLayout(c).total),"incorrect parameter count");
}
void schedule_check(int64_t chunk,int64_t stride) {
    TORCH_CHECK(chunk>0 && chunk<=std::numeric_limits<int>::max(),"chunk_size must be a positive int32");
    TORCH_CHECK(stride>0 && stride<=std::numeric_limits<int>::max(),"state_stride must be a positive int32");
}
void work_check(const gdn::Config& c,Size n,Size chunk) {
    const Size C=std::min(n,chunk),q=c.q_width(),v=c.v_width();
    for (Size count:{mul(C,c.dim),mul(C,q),mul(C,v),mul(C,c.heads),mul(C+1,mul(q,c.value_dim)),mul(n,c.dim)})
        mul(count,128);
    mul(mul(Size(c.loops)+1,n),c.dim);
}

gdn::BackendOptions options_from_dict(const py::dict& d) {
    gdn::BackendOptions o;
    for (const auto& item:d) {
        const auto key=py::cast<std::string>(item.first);
        const auto value=item.second;
        if (key=="overlap") o.overlap=py::cast<bool>(value);
        else if (key=="cache_weights") o.cache_weights=py::cast<bool>(value);
        else if (key=="prewarm_weights") o.prewarm_weights=py::cast<bool>(value);
        else if (key=="stage_weights") o.stage_weights=py::cast<bool>(value);
        else if (key=="parallel_recurrence") o.parallel_recurrence=py::cast<bool>(value);
        else if (key=="parallel_shell") o.parallel_shell=py::cast<bool>(value);
        else if (key=="wy_tensor_backward") o.wy_tensor_backward=py::cast<bool>(value);
        else if (key=="wy_tensor_boundary") o.wy_tensor_boundary=py::cast<bool>(value);
        else if (key=="wy_parallel_solve") o.wy_parallel_solve=py::cast<bool>(value);
        else if (key=="parallel_param_grads") o.parallel_param_grads=py::cast<bool>(value);
        else if (key=="wy_value_tile" || key=="wy_tensor_warps" || key=="param_grad_rows") {
            const auto number=py::cast<int64_t>(value);
            TORCH_CHECK(number>=0 && number<=std::numeric_limits<int>::max(),key," must be a nonnegative int32");
            if (key=="wy_value_tile") o.wy_value_tile=int(number);
            else if (key=="wy_tensor_warps") o.wy_tensor_warps=int(number);
            else o.param_grad_rows=int(number);
        }
        else if (key=="wy_precision") {
            const auto name=py::cast<std::string>(value);
            if (name=="fp32") o.wy_precision=gdn::WYPrecision::FP32;
            else if (name=="bf16x6") o.wy_precision=gdn::WYPrecision::BF16x6;
            else if (name=="bf16") o.wy_precision=gdn::WYPrecision::BF16;
            else TORCH_CHECK(false,"wy_precision must be fp32, bf16x6 or bf16");
        }
        else if (key=="wy_core_precision") {
            const auto name=py::cast<std::string>(value);
            if (name=="bf16x6") o.wy_core_precision=gdn::WYCorePrecision::BF16x6;
            else if (name=="bf16") o.wy_core_precision=gdn::WYCorePrecision::BF16;
            else TORCH_CHECK(false,"wy_core_precision must be bf16x6 or bf16");
        }
        else if (key=="allow_tf32") o.allow_tf32=py::cast<bool>(value);
        else if (key=="matmul_precision") {
            const auto name=py::cast<std::string>(value);
            if (name=="auto") o.matmul_precision=gdn::MatmulPrecision::Auto;
            else if (name=="fp32") o.matmul_precision=gdn::MatmulPrecision::FP32;
            else if (name=="tf32") o.matmul_precision=gdn::MatmulPrecision::TF32;
            else if (name=="bf16") o.matmul_precision=gdn::MatmulPrecision::BF16;
            else TORCH_CHECK(false,"matmul_precision must be auto, fp32, tf32 or bf16");
        }
        else if (key=="l2_fraction") o.l2_fraction=py::cast<double>(value);
        else if (key=="l2_window_bytes" || key=="l2_offset_bytes") {
            const auto number=py::cast<int64_t>(value);
            TORCH_CHECK(number>=0,key," must be nonnegative");
            if (key=="l2_window_bytes") o.l2_window_bytes=Size(number); else o.l2_offset_bytes=Size(number);
        } else if (key=="recurrence") {
            const auto name=py::cast<std::string>(value);
            if (name=="recurrent") o.recurrence=gdn::RecurrenceMode::Recurrent;
            else if (name=="wy") o.recurrence=gdn::RecurrenceMode::WY;
            else if (name=="auto") o.recurrence=gdn::RecurrenceMode::Auto;
            else TORCH_CHECK(false,"recurrence must be auto, recurrent or wy");
        } else if (key=="wy_chunk_size" || key=="wy_min_tokens") {
            const auto number=py::cast<int64_t>(value);
            TORCH_CHECK(number>0 && number<=std::numeric_limits<int>::max(),key," must be a positive int32");
            if (key=="wy_chunk_size") o.wy_chunk_size=int(number); else o.wy_min_tokens=int(number);
        } else if (key=="gemm") {
            const auto name=py::cast<std::string>(value);
            if (name=="scalar") o.gemm=gdn::GemmMode::Scalar;
            else if (name=="tiled") o.gemm=gdn::GemmMode::Tiled;
            else if (name=="cublas") o.gemm=gdn::GemmMode::Cublas;
            else TORCH_CHECK(false,"gemm must be scalar, tiled or cublas");
        } else TORCH_CHECK(false,"unknown backend option: ",key);
    }
    TORCH_CHECK(std::isfinite(o.l2_fraction) && o.l2_fraction>0 && o.l2_fraction<=1,"l2_fraction must be in (0,1]");
    TORCH_CHECK(o.l2_offset_bytes%4==0,"l2_offset_bytes must be 4-byte aligned");
    TORCH_CHECK(!o.allow_tf32 || o.gemm==gdn::GemmMode::Cublas,"allow_tf32 requires gemm='cublas'");
    TORCH_CHECK(!o.allow_tf32 || o.matmul_precision==gdn::MatmulPrecision::Auto ||
                o.matmul_precision==gdn::MatmulPrecision::TF32,"allow_tf32 conflicts with matmul_precision");
    TORCH_CHECK(o.gemm==gdn::GemmMode::Cublas || o.matmul_precision==gdn::MatmulPrecision::Auto ||
                o.matmul_precision==gdn::MatmulPrecision::FP32,"reduced matmul precision requires cuBLAS");
    TORCH_CHECK(o.wy_chunk_size==16 || o.wy_chunk_size==32 || o.wy_chunk_size==64,
                "wy_chunk_size must be 16, 32 or 64");
    gdn::validate_tuning_options(o);
    return o;
}
bool same_options(const gdn::BackendOptions& a,const gdn::BackendOptions& b) {
    return a.overlap==b.overlap && a.cache_weights==b.cache_weights && a.prewarm_weights==b.prewarm_weights &&
        a.stage_weights==b.stage_weights && a.parallel_recurrence==b.parallel_recurrence && a.allow_tf32==b.allow_tf32 &&
        a.parallel_shell==b.parallel_shell && a.parallel_param_grads==b.parallel_param_grads && a.wy_precision==b.wy_precision && a.wy_core_precision==b.wy_core_precision &&
        a.wy_tensor_backward==b.wy_tensor_backward && a.wy_tensor_boundary==b.wy_tensor_boundary &&
        a.wy_parallel_solve==b.wy_parallel_solve && a.wy_value_tile==b.wy_value_tile && a.wy_tensor_warps==b.wy_tensor_warps && a.param_grad_rows==b.param_grad_rows &&
        a.matmul_precision==b.matmul_precision && a.gemm==b.gemm && a.recurrence==b.recurrence && a.wy_chunk_size==b.wy_chunk_size &&
        a.wy_min_tokens==b.wy_min_tokens && a.l2_fraction==b.l2_fraction && a.l2_window_bytes==b.l2_window_bytes && a.l2_offset_bytes==b.l2_offset_bytes;
}

class WeightSession {
    Tensor parameters_;
    gdn::BackendOptions options_;
    void* stream_=nullptr;
    bool closed_=false;
    std::uint64_t unknown_version_=0,forward_calls_=0,backward_calls_=0;
    std::uint64_t scratch_allocations_=0,scratch_reuses_=0;
    Size scratch_peak_bytes_=0;
    std::unique_ptr<gdn::Backend<float>> f32_;
    std::unique_ptr<gdn::Backend<double>> f64_;
    std::unique_ptr<gdn::Backend<float,gdn::BFloat16>> bf16_;
    std::unordered_map<std::string,Tensor> scratch_;
    gdn::WeightCacheStats final_stats_;
    gdn::ActivationIOStats activation_io_;
public:
    WeightSession(const Tensor& parameters,const py::dict& options):parameters_(parameters),options_(options_from_dict(options)) {
        parameter_check(parameters_);
        const c10::cuda::CUDAGuard guard(parameters_.device());
        stream_=reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(parameters_.get_device()).stream());
        if (parameters_.scalar_type()==torch::kBFloat16) {
            TORCH_CHECK(!options_.allow_tf32,"BF16 storage uses matmul_precision explicitly; allow_tf32 is a legacy FP32 switch");
            bf16_=gdn::make_cuda_backend<float,gdn::BFloat16>(options_,stream_,true);
        } else if (parameters_.scalar_type()==torch::kFloat32)
            f32_=gdn::make_cuda_backend<float>(options_,stream_,true);
        else f64_=gdn::make_cuda_backend<double>(options_,stream_,true);
    }
    ~WeightSession() {
        try { close(); }
        catch (...) {
            // Do not run CUDA destruction on a wrong/currently unavailable
            // device during Python interpreter or driver teardown.
            f32_.release(); f64_.release(); bf16_.release();
        }
    }
    void check(const Tensor& p,const gdn::BackendOptions& options) const {
        TORCH_CHECK(!closed_,"weight session is closed; include backward inside the session context");
        TORCH_CHECK(p.device()==parameters_.device() && p.scalar_type()==parameters_.scalar_type() &&
                    p.numel()==parameters_.numel() && p.data_ptr()==parameters_.data_ptr(),
                    "weight session belongs to a different parameter allocation/device/dtype");
        TORCH_CHECK(same_options(options,options_),"backend options differ from this weight session");
        TORCH_CHECK(reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(p.get_device()).stream())==stream_,
                    "weight sessions are bound to their original PyTorch CUDA stream");
    }
    template<class T,class A=T> gdn::Backend<T,A>& backend() {
        TORCH_CHECK(!closed_,"weight session is closed");
        if constexpr (std::is_same<A,gdn::BFloat16>::value) return *bf16_;
        else if constexpr (std::is_same<T,float>::value) return *f32_;
        else return *f64_;
    }
    Tensor scratch(const std::string& name,Size count,bool compute=false) {
        TORCH_CHECK(!closed_,"weight session is closed");
        auto& buffer=scratch_[name];
        const auto dtype=compute?compute_dtype(parameters_):parameters_.scalar_type();
        if (!buffer.defined() || Size(buffer.numel())<count || buffer.scalar_type()!=dtype) {
            buffer=torch::empty({dim(count)},parameters_.options().dtype(dtype).requires_grad(false));
            ++scratch_allocations_;
            Size bytes=0;
            for (const auto& item:scratch_) bytes+=Size(item.second.numel())*item.second.element_size();
            scratch_peak_bytes_=std::max(scratch_peak_bytes_,bytes);
        } else ++scratch_reuses_;
        return buffer;
    }
    Tensor scratch_compute(const std::string& name,Size count) { return scratch(name,count,true); }
    template<class T,class A=T> void prepare(const Tensor& p,int64_t version) {
        // Inference-mode tensors have no version counter: warm every call
        // rather than incorrectly treating a mutable tensor as unchanged.
        const auto value=version>=0?std::uint64_t(version):std::numeric_limits<std::uint64_t>::max()-unknown_version_++;
        backend<T,A>().prepare_weights(tensor_data<A>(p),p.numel(),value);
    }
    gdn::ActivationIOStats& activation_io() { return activation_io_; }
    void count_forward() { ++forward_calls_; }
    void count_backward() { ++backward_calls_; }
    void finish() {
        if (f32_) f32_->finish_transfers();
        else if (f64_) f64_->finish_transfers();
        else if (bf16_) bf16_->finish_transfers();
    }
    void synchronize() {
        TORCH_CHECK(!closed_,"weight session is closed");
        const c10::cuda::CUDAGuard guard(parameters_.device());
        if (f32_) f32_->synchronize(); else if (f64_) f64_->synchronize(); else bf16_->synchronize();
    }
    void close() {
        if (closed_) return;
        const c10::cuda::CUDAGuard guard(parameters_.device());
        finish(); synchronize();
        final_stats_=f32_?f32_->cache_stats():(f64_?f64_->cache_stats():bf16_->cache_stats());
        // Destruction restores this session's L2 lease before another variant
        // obtains one. Scratch tensors are freed only after the joined streams.
        f32_.reset(); f64_.reset(); bf16_.reset(); scratch_.clear(); closed_=true;
    }
    Size workspace_size(const std::vector<int64_t>& values,double epsilon,int64_t tokens,bool training,int64_t batches) const {
        TORCH_CHECK(!closed_,"weight session is closed");
        TORCH_CHECK(tokens>=0 && tokens<=std::numeric_limits<int>::max() &&
                    batches>=0 && batches<=std::numeric_limits<int>::max(),"workspace tokens/batches must be nonnegative int32");
        const auto c=configuration(values,epsilon);
        parameter_check(parameters_,c);
        if (f32_) return f32_->workspace_size(c,Size(tokens),training,Size(batches));
        if (f64_) return f64_->workspace_size(c,Size(tokens),training,Size(batches));
        return bf16_->workspace_size(c,Size(tokens),training,Size(batches));
    }
    py::dict stats() const {
        const auto s=closed_?final_stats_:(f32_?f32_->cache_stats():(f64_?f64_->cache_stats():bf16_->cache_stats()));
        py::dict result;
#define FIELD(name) result[#name]=py::cast(s.name)
        FIELD(device_l2_capacity_bytes); FIELD(device_persisting_l2_max_bytes); FIELD(device_access_policy_max_window_bytes);
        FIELD(total_bytes); FIELD(offset_bytes); FIELD(window_bytes); FIELD(l2_budget_bytes);
        FIELD(persisting_bytes); FIELD(prewarmed_bytes); FIELD(prewarm_launches); FIELD(prepare_calls); FIELD(version);
        FIELD(parallel_forward_launches); FIELD(parallel_backward_launches); FIELD(recurrence_fallbacks); FIELD(cublas_phase_calls);
        FIELD(parallel_shell_forward_launches); FIELD(parallel_shell_backward_launches);
        FIELD(wy_forward_calls); FIELD(wy_backward_calls); FIELD(wy_chunks);
        FIELD(wy_tensor_forward_calls); FIELD(wy_tensor_backward_calls);
        FIELD(wy_tensor_gradient_calls); FIELD(wy_tensor_boundary_forward_calls); FIELD(wy_tensor_boundary_backward_calls);
        FIELD(wy_parallel_solve_calls);
        FIELD(wy_direct_forward_calls); FIELD(wy_direct_backward_calls); FIELD(wy_direct_gradient_calls);
        FIELD(wy_direct_boundary_forward_calls); FIELD(wy_direct_boundary_backward_calls);
        FIELD(param_reduction_calls); FIELD(param_reduction_tiles);
        FIELD(batched_forward_calls); FIELD(batched_backward_calls);
        FIELD(policy_supported); FIELD(policy_active); FIELD(full_coverage); FIELD(prewarm_enabled); FIELD(reason);
#undef FIELD
        Size bytes=0;
        for (const auto& item:scratch_) bytes+=Size(item.second.numel())*item.second.element_size();
        result["scratch_bytes"]=py::cast(bytes);
        result["scratch_peak_bytes"]=py::cast(scratch_peak_bytes_);
        result["scratch_allocations"]=py::cast(scratch_allocations_);
        result["scratch_reuses"]=py::cast(scratch_reuses_);
        result["policy_active"]=py::cast(!closed_ && s.policy_active);
        result["closed"]=py::cast(closed_);
        result["forward_calls"]=py::cast(forward_calls_);
        result["backward_calls"]=py::cast(backward_calls_);
        result["stream_bound"]=true;
        result["host_sync_per_call"]=false;
        result["residency_verified"]=false;
        const bool mixed=parameters_.scalar_type()==torch::kBFloat16;
        result["storage_dtype"]=mixed?"bfloat16":(parameters_.scalar_type()==torch::kFloat64?"float64":"float32");
        result["state_dtype"]=parameters_.scalar_type()==torch::kFloat64?"float64":"float32";
        result["gradient_accumulation_dtype"]=parameters_.scalar_type()==torch::kFloat64?"float64":"float32";
        const auto precision=mixed?gdn::resolved_matmul_precision<float,gdn::BFloat16>(options_):
            (parameters_.scalar_type()==torch::kFloat64?gdn::resolved_matmul_precision<double>(options_):gdn::resolved_matmul_precision<float>(options_));
        result["matmul_precision"]=parameters_.scalar_type()==torch::kFloat64?"fp64":
            (precision==gdn::MatmulPrecision::BF16?"bf16":(precision==gdn::MatmulPrecision::TF32?"tf32":"fp32"));
        result["state_compute_precision"]=parameters_.scalar_type()==torch::kFloat64?"fp64":"fp32";
        result["persistent_fp32_weight_shadow"]=false;
        result["activation_io_schema"]=1;
        result["activation_io_counter_scope"]="cumulative logical binding payload, not DRAM traffic or overlap timing";
#define IO_FIELD(name) result[#name]=py::cast(activation_io_.name)
        IO_FIELD(hidden_checkpoint_calls); IO_FIELD(hidden_checkpoint_payload_bytes);
        IO_FIELD(hidden_prefetch_calls); IO_FIELD(hidden_prefetch_payload_bytes);
        IO_FIELD(direct_final_calls); IO_FIELD(direct_final_payload_bytes);
        IO_FIELD(initial_hidden_copy_payload_bytes); IO_FIELD(state_checkpoint_payload_bytes);
        IO_FIELD(module_recompute_calls); IO_FIELD(state_replay_calls);
#undef IO_FIELD
        return result;
    }
};

// On failure, drain all readers/writers before local Tensor destructors can
// return their allocations to PyTorch. Successful calls only join transfers.
class CallGuard {
    WeightSession& session_;
    bool finished_=false;
public:
    explicit CallGuard(WeightSession& s):session_(s) {}
    ~CallGuard() { if (!finished_) { try { session_.synchronize(); } catch (...) {} } }
    void finish() { session_.finish(); finished_=true; }
};

template<class T> std::vector<Tensor> forward_typed(
    const Tensor& x,const Tensor& p,const Tensor& initial,const gdn::Config& c,
    Size chunk_size,Size stride,bool training,int64_t version,WeightSession& session) {
    const Size N=x.size(0),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size ND=mul(N,D),C=std::min(chunk_size,N),CD=mul(C,D);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=x.options().requires_grad(false);
    auto tape=training?torch::empty({dim(L+1),dim(N),dim(D)},options):torch::empty({0},options);
    auto state_tape=training?torch::empty({dim(L),dim(checks),dim(S)},options):torch::empty({0},options);
    if (!N) return {x.clone(),initial.clone(),tape,state_tape};
    auto y=training?tape.select(0,c.loops):torch::empty_like(x,options);
    auto state0=torch::empty_like(initial,options);
    auto state1=chunks>1?torch::empty_like(initial,options):torch::empty({0},options);
    auto& b=session.backend<T>();
    const Size tail=N-(chunks-1)*C;
    // Auto may select a different kernel/layout for the final short window.
    const Size work_count=std::max(b.workspace_size(c,C,false),b.workspace_size(c,tail,false));
    auto work=session.scratch("workspace",work_count);
    const auto hidden_slots=gdn::activation_hidden_slots(1,C,N,L);
    auto h0=session.scratch("hidden_0",hidden_slots>0?CD:0),h1=session.scratch("hidden_1",hidden_slots>1?CD:0);
    // This guard is destroyed before all Tensor locals above on exceptions.
    CallGuard guard(session);
    const T* weights=p.data_ptr<T>();
    T* hidden[2]={h0.data_ptr<T>(),h1.data_ptr<T>()};
    T* states[2]={state0.data_ptr<T>(),chunks>1?state1.data_ptr<T>():nullptr};
    T* saved=training?tape.data_ptr<T>():nullptr;
    T* saved_state=training?state_tape.data_ptr<T>():nullptr;
    if (training) {
        b.copy(saved,x.data_ptr<T>(),ND);
        gdn::ActivationIOStats::add(session.activation_io().initial_hidden_copy_payload_bytes,ND,sizeof(T));
    }
    // The explicit cache read occurs after large initialization copies and
    // before the first projection. An unchanged scoped session skips repeats.
    session.prepare<T>(p,version);
    const T* entrance=initial.data_ptr<T>();
    for (Size block=0;block<chunks;++block) {
        const Size start=block*C,n=std::min(C,N-start),count=n*D;
        T* exit_state=states[block%2];
        const T* input=x.data_ptr<T>()+start*D;
        for (Size loop=0;loop<L;++loop) {
            if (training && block%stride==0) {
                b.copy(saved_state+(loop*checks+block/stride)*S,entrance+loop*S,S);
                gdn::ActivationIOStats::add(session.activation_io().state_checkpoint_payload_bytes,S,sizeof(T));
            }
            const int slot=int(loop%2);
            const auto route=gdn::activation_output_plan(1,n,N,loop,L,training);
            // y aliases the final tape layer during training. Write it directly
            // rather than producing a scratch output and copying it once more.
            T* output=route.direct_final?y.data_ptr<T>()+start*D:hidden[slot];
            if (route.wait_hidden_slot) b.wait_checkpoint(slot);
            b.forward(c,int(n),weights,input,entrance+loop*S,work.data_ptr<T>(),output,exit_state+loop*S,false);
            if (route.save_checkpoint) {
                b.checkpoint(saved+(loop+1)*ND+start*D,output,count,slot);
                session.activation_io().checkpoint(count,sizeof(T));
            }
            if (route.direct_final) session.activation_io().direct(count,sizeof(T));
            input=output;
        }
        entrance=exit_state;
    }
    session.count_forward(); guard.finish();
    return {y,(chunks-1)%2?state1:state0,tape,state_tape};
}

// Batch windows are packed only at strided tape/input boundaries. Every backend
// call processes the complete group at once; no per-sample module launches.
template<class T,class A=T> std::vector<Tensor> forward_batched_typed(
    const Tensor& x,const Tensor& p,const Tensor& initial,const gdn::Config& c,
    Size chunk_size,Size stride,Size batch_tile,bool training,int64_t version,WeightSession& session) {
    const Size B=x.size(0),N=x.size(1),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size ND=mul(N,D),BND=mul(B,ND),C=std::min(chunk_size,N);
    const Size BT=batch_tile?std::min(batch_tile,B):B,BCD=mul(mul(BT,C),D),BLS=mul(mul(BT,L),S);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=x.options().requires_grad(false);
    const auto state_options=compute_options(p);
    auto tape=training?torch::empty({dim(L+1),dim(B),dim(N),dim(D)},options):torch::empty({0},options);
    auto state_tape=training?torch::empty({dim(L),dim(checks),dim(B),dim(S)},state_options):torch::empty({0},options);
    if (!B || !N) return {x.clone(),initial.clone(),tape,state_tape};
    auto y=training?tape.select(0,c.loops):torch::empty_like(x,options);
    auto final=torch::empty_like(initial,state_options);
    auto& b=session.backend<T,A>();
    const Size tail=N-(chunks-1)*C;
    const Size work_count=std::max(b.workspace_size(c,C,false,BT),b.workspace_size(c,tail,false,BT));
    auto work=session.scratch_compute("batch_workspace",work_count);
    const auto hidden_slots=gdn::activation_hidden_slots(BT,C,N,L);
    auto h0=session.scratch("batch_hidden_0",hidden_slots>0?BCD:0),h1=session.scratch("batch_hidden_1",hidden_slots>1?BCD:0);
    auto input_pack=session.scratch("batch_input",BT>1 && C<N?BCD:0);
    auto state0=session.scratch_compute("batch_state_0",chunks>1?BLS:0),state1=session.scratch_compute("batch_state_1",chunks>2?BLS:0);
    CallGuard guard(session);
    const A* weights=tensor_data<A>(p);
    A* hidden[2]={tensor_data<A>(h0),tensor_data<A>(h1)};
    T* states[2]={chunks>1?state0.data_ptr<T>():nullptr,chunks>2?state1.data_ptr<T>():nullptr};
    A* saved=training?tensor_data<A>(tape):nullptr;
    T* saved_state=training?state_tape.data_ptr<T>():nullptr;
    if (training) {
        b.copy_activation_rows(saved,BND,tensor_data<A>(x),BND,BND,1);
        gdn::ActivationIOStats::add(session.activation_io().initial_hidden_copy_payload_bytes,BND,sizeof(A));
    }
    session.prepare<T,A>(p,version);
    for (Size first=0;first<B;first+=BT) {
        const Size batch=std::min(BT,B-first),BS=mul(batch,S);
        const T* entrance=initial.data_ptr<T>()+first*S;
        Size entrance_stride=B*S;
        for (Size block=0;block<chunks;++block) {
            const Size start=block*C,n=std::min(C,N-start),width=n*D;
            // Final caches already have the destination layout. Decode needs
            // no intermediate cache allocation or cache-copy kernel.
            T* exit_state=block+1==chunks?final.data_ptr<T>()+first*S:states[block%2];
            const Size exit_stride=block+1==chunks?B*S:BS;
            const bool packed=batch>1 && n<N;
            const A* input=tensor_data<A>(x)+first*ND+start*D;
            if (packed) {
                b.copy_activation_rows(tensor_data<A>(input_pack),width,input,ND,width,batch);
                input=tensor_data<A>(input_pack);
            }
            for (Size loop=0;loop<L;++loop) {
                if (training && block%stride==0) {
                    b.copy(saved_state+((loop*checks+block/stride)*B+first)*S,
                           entrance+loop*entrance_stride,BS);
                    gdn::ActivationIOStats::add(session.activation_io().state_checkpoint_payload_bytes,BS,sizeof(T));
                }
                const int slot=int(loop%2);
                const auto route=gdn::activation_output_plan(batch,n,N,loop,L,training);
                // A packed multi-row window cannot be written directly into
                // strided full-sequence tape. Single rows/full windows can.
                A* output=route.direct_final?tensor_data<A>(y)+first*ND+start*D:hidden[slot];
                if (route.wait_hidden_slot) b.wait_checkpoint(slot);
                b.forward(c,int(n),weights,input,entrance+loop*entrance_stride,work.data_ptr<T>(),
                          output,exit_state+loop*exit_stride,false,batch);
                if (route.save_checkpoint) {
                    b.checkpoint_activation_rows(saved+(loop+1)*BND+first*ND+start*D,ND,output,width,width,batch,slot);
                    session.activation_io().checkpoint(batch*width,sizeof(A));
                } else if (route.copy_final)
                    b.copy_activation_rows(tensor_data<A>(y)+first*ND+start*D,ND,output,width,width,batch);
                if (route.direct_final) session.activation_io().direct(batch*width,sizeof(A));
                input=output;
            }
            entrance=exit_state; entrance_stride=exit_stride;
        }
    }
    session.count_forward(); guard.finish();
    return {y,final,tape,state_tape};
}

// All groups accumulate into ONE dweight buffer. State adjoints stay separate
// by sample and loop; changing batch_tile never detaches or averages gradients.
template<class T,class A=T> std::vector<Tensor> backward_batched_typed(
    const Tensor& p,const Tensor& tape,const Tensor& state_tape,const Tensor& dy,const Tensor& dfinal,
    const gdn::Config& c,Size chunk_size,Size stride,Size batch_tile,int64_t version,
    const gdn::BackendOptions& opts,WeightSession& session) {
    const Size B=dy.size(0),N=dy.size(1),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size C=std::min(chunk_size,N),ND=mul(N,D),BND=mul(B,ND);
    const Size BT=batch_tile?std::min(batch_tile,B):B,BCD=mul(mul(BT,C),D),BLS=mul(mul(BT,L),S);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=p.options().requires_grad(false);
    const auto state_options=compute_options(p);
    if (!B || !N) return {torch::empty_like(dy,options),torch::zeros_like(p,state_options),dfinal.clone()};
    auto dx=torch::empty_like(dy,options),dp=torch::empty_like(p,state_options),dinitial=torch::empty_like(dfinal,state_options);
    auto& b=session.backend<T,A>();
    const Size tail=N-(chunks-1)*C;
    const Size work_count=std::max({b.workspace_size(c,C,true,BT),b.workspace_size(c,tail,true,BT),
                                   b.workspace_size(c,C,false,BT),b.workspace_size(c,tail,false,BT)});
    auto work=session.scratch_compute("batch_workspace",work_count);
    auto g0=session.scratch("batch_gradient_0",BCD),g1=session.scratch("batch_gradient_1",BCD);
    auto dstate0=session.scratch_compute("batch_dstate_0",chunks>1?BLS:0),dstate1=session.scratch_compute("batch_dstate_1",chunks>2?BLS:0);
    auto replay0=session.scratch_compute("batch_replay_state_0",BT*S),replay1=session.scratch_compute("batch_replay_state_1",BT*S);
    auto replay_output=session.scratch("batch_replay_output",BCD);
    auto replay_input=session.scratch("batch_replay_input",BT>1 && C<N?BCD:0);
    auto dy_pack=session.scratch("batch_dy",BT>1 && C<N?BCD:0);
    auto input_pack=session.scratch("batch_input",!opts.overlap && BT>1 && C<N?BCD:0);
    Tensor stage0,stage1;
    if (opts.overlap) { stage0=session.scratch("batch_prefetch_0",BCD); stage1=session.scratch("batch_prefetch_1",BCD); }
    CallGuard guard(session);
    const A* weights=tensor_data<A>(p);
    const A* saved=tensor_data<A>(tape);
    const T* saved_state=state_tape.data_ptr<T>();
    A* gradients[2]={tensor_data<A>(g0),tensor_data<A>(g1)};
    T* states[2]={chunks>1?dstate0.data_ptr<T>():nullptr,chunks>2?dstate1.data_ptr<T>():nullptr};
    T* replay[2]={replay0.data_ptr<T>(),replay1.data_ptr<T>()};
    A* staging[2]={opts.overlap?tensor_data<A>(stage0):nullptr,opts.overlap?tensor_data<A>(stage1):nullptr};
    b.zero(dp.data_ptr<T>(),p.numel());
    session.prepare<T,A>(p,version);
    for (Size first=0;first<B;first+=BT) {
        const Size batch=std::min(BT,B-first),BS=mul(batch,S);
        const T* outgoing=dfinal.data_ptr<T>()+first*S;
        Size outgoing_stride=B*S,task=0;
        if (opts.overlap) {
            const Size n=std::min(C,N-(chunks-1)*C),width=n*D;
            b.prefetch_activation_rows(staging[0],width,saved+(L-1)*BND+first*ND+(chunks-1)*C*D,ND,width,batch,0);
            session.activation_io().prefetch(batch*width,sizeof(A));
        }
        for (Size reverse=chunks;reverse>0;--reverse) {
            const Size block=reverse-1,start=block*C,n=std::min(C,N-start),width=n*D;
            const bool packed=batch>1 && n<N;
            T* incoming=block==0?dinitial.data_ptr<T>()+first*S:states[(chunks-reverse)%2];
            const Size incoming_stride=block==0?B*S:BS;
            const A* upstream=tensor_data<A>(dy)+first*ND+start*D;
            if (packed) {
                b.copy_activation_rows(tensor_data<A>(dy_pack),width,upstream,ND,width,batch);
                upstream=tensor_data<A>(dy_pack);
            }
            for (Size reverse_loop=L;reverse_loop>0;--reverse_loop,++task) {
                const Size loop=reverse_loop-1;
                const int slot=int(task%2);
                const A* input=saved+loop*BND+first*ND+start*D;
                if (opts.overlap) {
                    b.wait_prefetch(slot); input=staging[slot];
                    if (loop>0 || block>0) {
                        const Size nc=loop>0?block:block-1,nl=loop>0?loop-1:L-1;
                        const Size next_width=std::min(C,N-nc*C)*D;
                        b.prefetch_activation_rows(staging[1-slot],next_width,saved+nl*BND+first*ND+nc*C*D,
                                        ND,next_width,batch,1-slot);
                        session.activation_io().prefetch(batch*next_width,sizeof(A));
                    }
                } else if (packed) {
                    b.copy_activation_rows(tensor_data<A>(input_pack),width,input,ND,width,batch);
                    input=tensor_data<A>(input_pack);
                }
                const Size checkpoint=block/stride;
                const T* entrance=saved_state+((loop*checks+checkpoint)*B+first)*S;
                for (Size r=checkpoint*stride;r<block;++r) {
                    const Size rn=std::min(C,N-r*C),rw=rn*D;
                    const A* replay_x=saved+loop*BND+first*ND+r*C*D;
                    if (batch>1 && rn<N) {
                        b.copy_activation_rows(tensor_data<A>(replay_input),rw,replay_x,ND,rw,batch);
                        replay_x=tensor_data<A>(replay_input);
                    }
                    T* next=replay[(r-checkpoint*stride)%2];
                    b.forward(c,int(rn),weights,replay_x,entrance,work.data_ptr<T>(),
                              tensor_data<A>(replay_output),next,false,batch);
                    ++session.activation_io().state_replay_calls;
                    entrance=next;
                }
                b.forward(c,int(n),weights,input,entrance,work.data_ptr<T>(),tensor_data<A>(replay_output),nullptr,true,batch);
                ++session.activation_io().module_recompute_calls;
                A* dx_chunk=loop==0 && !packed?tensor_data<A>(dx)+first*ND+start*D:gradients[(L-reverse_loop)%2];
                b.backward(c,int(n),weights,input,entrance,work.data_ptr<T>(),upstream,outgoing+loop*outgoing_stride,
                           dx_chunk,incoming+loop*incoming_stride,dp.data_ptr<T>(),batch);
                if (loop==0 && packed)
                    b.copy_activation_rows(tensor_data<A>(dx)+first*ND+start*D,ND,dx_chunk,width,width,batch);
                upstream=dx_chunk;
            }
            outgoing=incoming; outgoing_stride=incoming_stride;
        }
    }
    session.count_backward(); guard.finish();
    return {dx,dp,dinitial};
}

std::vector<Tensor> forward(
    const Tensor& x,const Tensor& p,const Tensor& initial,const std::vector<int64_t>& values,
    double epsilon,int64_t chunk_size,int64_t state_stride,bool training,const py::dict& options,
    int64_t weight_version,std::shared_ptr<WeightSession> session,int64_t batch_tile) {
    const auto c=configuration(values,epsilon);
    parameter_check(p,c); tensor_check(x,p,"input"); tensor_check(initial,p,"initial cache",true);
    TORCH_CHECK((x.dim()==2 || x.dim()==3) && x.size(x.dim()-1)==c.dim,"input must be [tokens,dim] or [batch,tokens,dim]");
    TORCH_CHECK(batch_tile>=0 && batch_tile<=std::numeric_limits<int>::max(),"batch_tile must be a nonnegative int32");
    const bool batched=x.dim()==3;
    const Size B=batched?Size(x.size(0)):1,N=Size(x.size(batched?1:0));
    const Size S=gdn::StateLayout(c).total;
    TORCH_CHECK(B<=Size(std::numeric_limits<int>::max()),"batch size exceeds int32");
    TORCH_CHECK(initial.dim()==(batched?3:2) && initial.size(0)==c.loops &&
                initial.size(initial.dim()-1)==dim(S) && (!batched || initial.size(1)==dim(B)),
                "initial cache must be [loops,state_size] or [loops,batch,state_size]");
    schedule_check(chunk_size,state_stride); work_check(c,N,chunk_size);
    mul(mul(B,N),c.dim); mul(mul(Size(c.loops)+1,B),mul(N,c.dim)); mul(mul(c.loops,B),S);
    const c10::cuda::CUDAGuard device_guard(x.device());
    const auto opts=options_from_dict(options);
    if (!session) session=std::make_shared<WeightSession>(p,options);
    session->check(p,opts);
    if (p.scalar_type()==torch::kBFloat16) {
        TORCH_CHECK(batched,"BF16 binding expects [B,T,D]; native_forward adapts legacy [T,D] without copying");
        return forward_batched_typed<float,gdn::BFloat16>(x,p,initial,c,chunk_size,state_stride,batch_tile,training,weight_version,*session);
    }
    if (batched) {
        if (p.scalar_type()==torch::kFloat32)
            return forward_batched_typed<float>(x,p,initial,c,chunk_size,state_stride,batch_tile,training,weight_version,*session);
        return forward_batched_typed<double>(x,p,initial,c,chunk_size,state_stride,batch_tile,training,weight_version,*session);
    }
    if (p.scalar_type()==torch::kFloat32)
        return forward_typed<float>(x,p,initial,c,chunk_size,state_stride,training,weight_version,*session);
    return forward_typed<double>(x,p,initial,c,chunk_size,state_stride,training,weight_version,*session);
}

template<class T> std::vector<Tensor> backward_typed(
    const Tensor& p,const Tensor& tape,const Tensor& state_tape,const Tensor& dy,const Tensor& dfinal,
    const gdn::Config& c,Size chunk_size,Size stride,int64_t version,const gdn::BackendOptions& opts,WeightSession& session) {
    const Size N=dy.size(0),D=c.dim,L=c.loops,S=gdn::StateLayout(c).total;
    const Size C=std::min(chunk_size,N),CD=mul(C,D),ND=mul(N,D);
    const Size chunks=N?1+(N-1)/C:0,checks=chunks?1+(chunks-1)/stride:0;
    const auto options=p.options().requires_grad(false);
    if (!N) return {torch::empty_like(dy,options),torch::zeros_like(p,options),dfinal.clone()};
    auto dx=torch::empty_like(dy,options),dp=torch::empty_like(p,options);
    auto dstate0=torch::empty_like(dfinal,options);
    auto dstate1=chunks>1?torch::empty_like(dfinal,options):torch::empty({0},options);
    auto& b=session.backend<T>();
    const Size tail=N-(chunks-1)*C;
    // A short recurrent tail can need more state tape than a full WY window.
    const Size work_count=std::max({b.workspace_size(c,C,true),b.workspace_size(c,tail,true),
                                   b.workspace_size(c,C,false),b.workspace_size(c,tail,false)});
    auto work=session.scratch("workspace",work_count);
    auto g0=session.scratch("gradient_0",CD),g1=session.scratch("gradient_1",CD);
    auto replay0=session.scratch("replay_state_0",S),replay1=session.scratch("replay_state_1",S);
    auto replay_output=session.scratch("replay_output",CD);
    Tensor stage0,stage1;
    if (opts.overlap) { stage0=session.scratch("prefetch_0",CD); stage1=session.scratch("prefetch_1",CD); }
    CallGuard guard(session);
    const T* weights=p.data_ptr<T>();
    const T* saved=tape.data_ptr<T>();
    const T* saved_state=state_tape.data_ptr<T>();
    T* gradients[2]={g0.data_ptr<T>(),g1.data_ptr<T>()};
    T* states[2]={dstate0.data_ptr<T>(),chunks>1?dstate1.data_ptr<T>():nullptr};
    T* replay[2]={replay0.data_ptr<T>(),replay1.data_ptr<T>()};
    T* staging[2]={opts.overlap?stage0.data_ptr<T>():nullptr,opts.overlap?stage1.data_ptr<T>():nullptr};
    b.zero(dp.data_ptr<T>(),p.numel());
    if (opts.overlap) {
        b.prefetch(staging[0],saved+(L-1)*ND+(chunks-1)*C*D,std::min(C,N-(chunks-1)*C)*D,0);
        session.activation_io().prefetch(std::min(C,N-(chunks-1)*C)*D,sizeof(T));
        b.wait_prefetch(0);
    }
    session.prepare<T>(p,version);
    const T* outgoing=dfinal.data_ptr<T>();
    Size task=0;
    for (Size reverse=chunks;reverse>0;--reverse) {
        const Size block=reverse-1,start=block*C,n=std::min(C,N-start);
        const Size completed=chunks-reverse;
        T* incoming=states[completed%2];
        const T* upstream=dy.data_ptr<T>()+start*D;
        for (Size reverse_loop=L;reverse_loop>0;--reverse_loop,++task) {
            const Size loop=reverse_loop-1;
            const int slot=int(task%2);
            const T* input=saved+loop*ND+start*D;
            if (opts.overlap) {
                b.wait_prefetch(slot); input=staging[slot];
                if (loop>0 || block>0) {
                    const Size nc=loop>0?block:block-1,nl=loop>0?loop-1:L-1;
                    b.prefetch(staging[1-slot],saved+nl*ND+nc*C*D,std::min(C,N-nc*C)*D,1-slot);
                    session.activation_io().prefetch(std::min(C,N-nc*C)*D,sizeof(T));
                }
            }
            const Size checkpoint=block/stride;
            const T* entrance=saved_state+(loop*checks+checkpoint)*S;
            for (Size r=checkpoint*stride;r<block;++r) {
                const Size rn=std::min(C,N-r*C);
                T* next=replay[(r-checkpoint*stride)%2];
                b.forward(c,int(rn),weights,saved+loop*ND+r*C*D,entrance,work.data_ptr<T>(),
                          replay_output.data_ptr<T>(),next,false);
                ++session.activation_io().state_replay_calls;
                entrance=next;
            }
            // Reconstruct one window for its VJP. WY keeps microchunk boundary
            // states and local factors; recurrent fallback keeps token states.
            b.forward(c,int(n),weights,input,entrance,work.data_ptr<T>(),replay_output.data_ptr<T>(),nullptr,true);
            ++session.activation_io().module_recompute_calls;
            T* dx_chunk=loop==0?dx.data_ptr<T>()+start*D:gradients[(L-reverse_loop)%2];
            b.backward(c,int(n),weights,input,entrance,work.data_ptr<T>(),upstream,outgoing+loop*S,
                       dx_chunk,incoming+loop*S,dp.data_ptr<T>());
            upstream=dx_chunk;
        }
        outgoing=incoming;
    }
    session.count_backward(); guard.finish();
    return {dx,dp,(chunks-1)%2?dstate1:dstate0};
}

std::vector<Tensor> backward(
    const Tensor& p,const Tensor& tape,const Tensor& state_tape,const Tensor& dy,const Tensor& dfinal,
    const std::vector<int64_t>& values,double epsilon,int64_t chunk_size,int64_t state_stride,
    const py::dict& options,int64_t weight_version,std::shared_ptr<WeightSession> session,int64_t batch_tile) {
    const auto c=configuration(values,epsilon); parameter_check(p,c);
    for (const auto& entry:std::vector<std::pair<const Tensor*,const char*>>{{&tape,"hidden tape"},{&state_tape,"state tape"},
         {&dy,"output gradient"},{&dfinal,"final cache gradient"}}) tensor_check(*entry.first,p,entry.second,entry.first==&state_tape || entry.first==&dfinal);
    schedule_check(chunk_size,state_stride);
    TORCH_CHECK((dy.dim()==2 || dy.dim()==3) && dy.size(dy.dim()-1)==c.dim,"output gradient must be [tokens,dim] or [batch,tokens,dim]");
    TORCH_CHECK(batch_tile>=0 && batch_tile<=std::numeric_limits<int>::max(),"batch_tile must be a nonnegative int32");
    const bool batched=dy.dim()==3;
    const Size B=batched?Size(dy.size(0)):1,N=Size(dy.size(batched?1:0));
    const Size C=std::min(Size(chunk_size),N),chunks=N?1+(N-1)/C:0;
    const Size checks=chunks?1+(chunks-1)/Size(state_stride):0,S=gdn::StateLayout(c).total;
    TORCH_CHECK(B<=Size(std::numeric_limits<int>::max()),"batch size exceeds int32");
    TORCH_CHECK(tape.dim()==(batched?4:3) && tape.size(0)==int64_t(c.loops)+1 &&
                tape.size(tape.dim()-2)==dim(N) && tape.size(tape.dim()-1)==c.dim && (!batched || tape.size(1)==dim(B)),
                "hidden tape does not match training forward");
    TORCH_CHECK(state_tape.dim()==(batched?4:3) && state_tape.size(0)==c.loops && state_tape.size(1)==dim(checks) &&
                state_tape.size(state_tape.dim()-1)==dim(S) && (!batched || state_tape.size(2)==dim(B)),
                "state tape does not match schedule");
    TORCH_CHECK(dfinal.dim()==(batched?3:2) && dfinal.size(0)==c.loops && dfinal.size(dfinal.dim()-1)==dim(S) &&
                (!batched || dfinal.size(1)==dim(B)),"final cache gradient shape differs from batch/loop state");
    work_check(c,N,chunk_size); mul(mul(B,N),c.dim); mul(mul(Size(c.loops)+1,B),mul(N,c.dim)); mul(mul(c.loops,B),S);
    const c10::cuda::CUDAGuard guard(p.device());
    const auto opts=options_from_dict(options);
    if (!session) session=std::make_shared<WeightSession>(p,options);
    session->check(p,opts);
    if (p.scalar_type()==torch::kBFloat16) {
        TORCH_CHECK(batched,"BF16 binding backward expects [B,T,D]");
        return backward_batched_typed<float,gdn::BFloat16>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,batch_tile,weight_version,opts,*session);
    }
    if (batched) {
        if (p.scalar_type()==torch::kFloat32)
            return backward_batched_typed<float>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,batch_tile,weight_version,opts,*session);
        return backward_batched_typed<double>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,batch_tile,weight_version,opts,*session);
    }
    if (p.scalar_type()==torch::kFloat32)
        return backward_typed<float>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,weight_version,opts,*session);
    return backward_typed<double>(p,tape,state_tape,dy,dfinal,c,chunk_size,state_stride,weight_version,opts,*session);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.doc()="CUDA GDN with finite-window scheduling, WY/recurrent dispatch and weight-cache sessions";
    m.def("binding_api_version",[](){ return 10; });
    m.def("rule_forward",&gdn_torch::rule_forward,"Official-FLA-compatible GDN operator forward");
    m.def("rule_backward",&gdn_torch::rule_backward,"Full GDN operator VJP with sparse checkpoints");
    py::class_<WeightSession,std::shared_ptr<WeightSession>>(m,"WeightSession")
        .def(py::init<const Tensor&,const py::dict&>(),py::arg("parameters"),py::arg("options"))
        .def("workspace_size",&WeightSession::workspace_size,py::arg("config"),py::arg("epsilon"),
             py::arg("tokens"),py::arg("training"),py::arg("batches")=1)
        .def("stats",&WeightSession::stats).def("synchronize",&WeightSession::synchronize).def("close",&WeightSession::close);
    m.def("forward",&forward,"Full GDN forward on a borrowed PyTorch stream",
        py::arg("x"),py::arg("parameters"),py::arg("initial"),py::arg("config"),py::arg("epsilon"),
        py::arg("chunk_size"),py::arg("state_stride"),py::arg("training"),py::arg("options"),
        py::arg("weight_version"),py::arg("session")=nullptr,py::arg("batch_tile")=0);
    m.def("backward",&backward,"Full GDN VJP with compact replay workspaces",
        py::arg("parameters"),py::arg("hidden_tape"),py::arg("state_tape"),py::arg("dy"),py::arg("dfinal"),
        py::arg("config"),py::arg("epsilon"),py::arg("chunk_size"),py::arg("state_stride"),py::arg("options"),
        py::arg("weight_version"),py::arg("session")=nullptr,py::arg("batch_tile")=0);
}
