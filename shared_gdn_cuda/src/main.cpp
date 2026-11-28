#include "gdn_runtime.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
struct Options {
    std::string input,output,backend="cpu",precision="double";
    gdn::BackendOptions compute;
    std::string gemm="cublas",recurrence="auto";
    std::size_t window_size=0;
};

Options parse(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--help") {
            std::cout<<"gdn_native --input CASE.bin --output RESULT.json [--backend cpu|cuda]\n"
                       "           [--precision float|double] [--overlap] [--cache-weights] [--prewarm-weights]\n"
                       "           [--gemm scalar|tiled|cublas] [--allow-tf32] [--serial-recurrence]\n"
                       "           [--recurrence auto|recurrent|wy] [--wy-chunk-size 16|32|64]\n"
                       "           [--wy-min-tokens 256] [--window-size 0]\n"
                       "           [--wy-precision fp32|bf16x6|bf16] [--serial-param-grads] [--parallel-shell]\n"
                       "           [--wy-tensor-backward] [--wy-tensor-boundary] [--wy-parallel-solve] [--wy-core-precision bf16x6|bf16]\n"
                       "           [--wy-value-tile 0|1|2|4|8|16|32] [--wy-tensor-warps 1|2|4] [--param-grad-rows 128|256|512]\n";
            std::exit(0);
        }
        if (arg=="--overlap") { o.compute.overlap=true; continue; }
        if (arg=="--cache-weights") { o.compute.cache_weights=true; continue; }
        if (arg=="--prewarm-weights") { o.compute.prewarm_weights=true; continue; }
        if (arg=="--stage-weights") { o.compute.stage_weights=true; continue; }
        if (arg=="--allow-tf32") { o.compute.allow_tf32=true; continue; }
        if (arg=="--wy-tensor-backward") { o.compute.wy_tensor_backward=true; continue; }
        if (arg=="--wy-tensor-boundary") { o.compute.wy_tensor_boundary=true; continue; }
        if (arg=="--wy-parallel-solve") { o.compute.wy_parallel_solve=true; continue; }
        if (arg=="--parallel-shell") { o.compute.parallel_shell=true; continue; }
        if (arg=="--serial-param-grads") { o.compute.parallel_param_grads=false; continue; }
        if (arg=="--serial-recurrence") { o.compute.parallel_recurrence=false; continue; }
        if (i+1==argc) throw std::invalid_argument("missing option value: "+arg);
        const std::string value=argv[++i];
        if (arg=="--input") o.input=value;
        else if (arg=="--output") o.output=value;
        else if (arg=="--backend") o.backend=value;
        else if (arg=="--precision") o.precision=value;
        else if (arg=="--gemm") o.gemm=value;
        else if (arg=="--recurrence") o.recurrence=value;
        else if (arg=="--wy-precision") {
            if (value=="fp32") o.compute.wy_precision=gdn::WYPrecision::FP32;
            else if (value=="bf16x6") o.compute.wy_precision=gdn::WYPrecision::BF16x6;
            else if (value=="bf16") o.compute.wy_precision=gdn::WYPrecision::BF16;
            else throw std::invalid_argument("wy-precision must be fp32, bf16x6 or bf16");
        }
        else if (arg=="--wy-core-precision") {
            if (value=="bf16x6") o.compute.wy_core_precision=gdn::WYCorePrecision::BF16x6;
            else if (value=="bf16") o.compute.wy_core_precision=gdn::WYCorePrecision::BF16;
            else throw std::invalid_argument("wy-core-precision must be bf16x6 or bf16");
        }
        else if (arg=="--wy-value-tile") o.compute.wy_value_tile=std::stoi(value);
        else if (arg=="--wy-tensor-warps") o.compute.wy_tensor_warps=std::stoi(value);
        else if (arg=="--param-grad-rows") o.compute.param_grad_rows=std::stoi(value);
        else if (arg=="--wy-chunk-size") o.compute.wy_chunk_size=std::stoi(value);
        else if (arg=="--wy-min-tokens") o.compute.wy_min_tokens=std::stoi(value);
        else if (arg=="--window-size") o.window_size=std::stoull(value);
        else if (arg=="--l2-fraction") o.compute.l2_fraction=std::stod(value);
        else if (arg=="--l2-window-bytes") o.compute.l2_window_bytes=std::stoull(value);
        else if (arg=="--l2-offset-bytes") o.compute.l2_offset_bytes=std::stoull(value);
        else throw std::invalid_argument("unknown option: "+arg);
    }
    if (o.input.empty()) throw std::invalid_argument("--input is required");
    if (o.backend!="cpu" && o.backend!="cuda") throw std::invalid_argument("backend must be cpu or cuda");
    if (o.precision!="float" && o.precision!="double") throw std::invalid_argument("precision must be float or double");
    if (o.gemm=="scalar") o.compute.gemm=gdn::GemmMode::Scalar;
    else if (o.gemm=="tiled") o.compute.gemm=gdn::GemmMode::Tiled;
    else if (o.gemm=="cublas") o.compute.gemm=gdn::GemmMode::Cublas;
    else throw std::invalid_argument("gemm must be scalar, tiled or cublas");
    if (o.compute.allow_tf32 && o.compute.gemm!=gdn::GemmMode::Cublas)
        throw std::invalid_argument("allow-tf32 requires gemm=cublas");
    if (!std::isfinite(o.compute.l2_fraction) || o.compute.l2_fraction<=0 || o.compute.l2_fraction>1)
        throw std::invalid_argument("l2 fraction must be in (0,1]");
    if (o.recurrence=="auto") o.compute.recurrence=gdn::RecurrenceMode::Auto;
    else if (o.recurrence=="wy") o.compute.recurrence=gdn::RecurrenceMode::WY;
    else if (o.recurrence=="recurrent") o.compute.recurrence=gdn::RecurrenceMode::Recurrent;
    else throw std::invalid_argument("recurrence must be auto, recurrent or wy");
    gdn::selected_wy_chunk(o.compute,0);
    if (o.window_size>std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("window-size exceeds int32");
    return o;
}

std::uint64_t u64(std::istream& in) {
    unsigned char b[8];
    if (!in.read(reinterpret_cast<char*>(b),8)) throw std::runtime_error("truncated input file");
    std::uint64_t value=0;
    for (unsigned i=0;i<8;++i) value|=std::uint64_t(b[i])<<(i*8);
    return value;
}
double f64(std::istream& in) {
    static_assert(sizeof(double)==8,"binary protocol needs IEEE binary64");
    std::uint64_t bits=u64(in); double value;
    std::memcpy(&value,&bits,sizeof(value));
    if (!std::isfinite(value)) throw std::runtime_error("input contains a nonfinite number");
    return value;
}
template <class T> std::vector<T> read_vector(std::istream& in,std::size_t n) {
    std::vector<T> v(n);
    for (auto& value:v) {
        value=static_cast<T>(f64(in));
        if (!std::isfinite(value)) throw std::runtime_error("input exceeds selected dtype range");
    }
    return v;
}

void validate_sizes(const gdn::Config& c,const gdn::Schedule& s) {
    using gdn::checked_mul;
    const std::size_t q=checked_mul(c.heads,c.key_dim),v=checked_mul(c.heads,c.value_dim);
    const std::size_t S=checked_mul(q,c.value_dim),n=std::min(s.tokens,s.chunk_size);
    // Conservative upper bounds cover layout sums as well as products; reject
    // hostile headers before layout constructors or allocations can overflow.
    for (std::size_t a:{checked_mul(q,c.dim),checked_mul(v,c.dim),
                        checked_mul(q,c.conv_size),checked_mul(v,c.conv_size),
                        checked_mul(S,n+1),checked_mul(s.tokens,c.dim),
                        checked_mul(n,v),checked_mul(n,q),checked_mul(n,c.heads),
                        checked_mul(c.loops+std::size_t(1),checked_mul(s.tokens,c.dim)),
                        checked_mul(c.loops,checked_mul(S+q+q+v,c.conv_size))})
        checked_mul(a,128*sizeof(double));
}

template <class T> void array(std::ostream& out,const std::vector<T>& v) {
    out<<'[';
    for (std::size_t i=0;i<v.size();++i) {
        if (!std::isfinite(v[i])) throw std::runtime_error("native result is nonfinite");
        if (i) out<<',';
        out<<v[i];
    }
    out<<']';
}

template <class T> int execute(const Options& o) {
    std::ifstream in(o.input,std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: "+o.input);
    char magic[8];
    if (!in.read(magic,8) || std::memcmp(magic,"GDNCASE1",8))
        throw std::runtime_error("invalid case file magic");
    std::array<std::uint64_t,10> h;
    for (auto& item:h) item=u64(in);
    for (int i=0;i<6;++i)
        if (!h[i] || h[i]>std::uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("configuration dimension outside positive int range");
    if (h[6]>std::uint64_t(std::numeric_limits<int>::max()) || !h[7] || !h[8] || h[9]>2 ||
        h[7]>std::uint64_t(std::numeric_limits<int>::max()) || h[8]>std::uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("invalid token count, chunk, stride or mode");
    gdn::Config c;
    c.dim=int(h[0]); c.heads=int(h[1]); c.key_dim=int(h[2]); c.value_dim=int(h[3]);
    c.loops=int(h[4]); c.conv_size=int(h[5]); c.norm_epsilon=f64(in);
    if (c.norm_epsilon<=0) throw std::runtime_error("norm epsilon must be positive");
    gdn::Schedule s; s.tokens=h[6]; s.chunk_size=h[7]; s.state_stride=h[8]; s.mode=int(h[9]);
    if (o.window_size) s.chunk_size=o.window_size;
    validate_sizes(c,s);
    const std::size_t P=gdn::ParamLayout(c).total,ND=gdn::checked_mul(s.tokens,c.dim);
    const std::size_t LS=gdn::checked_mul(c.loops,gdn::StateLayout(c).total);
    const auto vector_begin=in.tellg();
    in.seekg(0,std::ios::end);
    const auto available=in.tellg()-vector_begin;
    const std::size_t required=gdn::checked_mul(P+2*ND+2*LS,sizeof(double));
    if (available<0 || std::uint64_t(available)!=required)
        throw std::runtime_error("case payload length does not match its shape");
    in.seekg(vector_begin);
    const auto params=read_vector<T>(in,P),x=read_vector<T>(in,ND),initial=read_vector<T>(in,LS);
    const auto dy=read_vector<T>(in,ND),dfinal=read_vector<T>(in,LS);
    std::unique_ptr<gdn::Backend<T>> backend;
    if (o.backend=="cpu") backend=gdn::make_cpu_backend<T>(o.compute);
    else {
#ifdef GDN_WITH_CUDA
        backend=gdn::make_cuda_backend<T>(o.compute);
#else
        throw std::runtime_error("this binary was built without CUDA; no GPU execution occurred");
#endif
    }
    auto result=gdn::run(*backend,c,s,params,x,initial,dy,dfinal);
    std::ofstream file;
    if (!o.output.empty()) { file.open(o.output); if (!file) throw std::runtime_error("cannot open output"); }
    std::ostream& out=o.output.empty()?std::cout:file;
    out<<std::setprecision(std::numeric_limits<T>::max_digits10);
    out<<"{\"backend\":\""<<backend->name()<<"\",\"precision\":\""<<o.precision<<"\",";
    out<<"\"gpu_execution_verified\":"<<(o.backend=="cuda"?"true":"false")<<',';
    out<<"\"overlap_requested\":"<<(o.compute.overlap?"true":"false")<<',';
    out<<"\"cache_weights_requested\":"<<(o.compute.cache_weights?"true":"false")<<',';
    out<<"\"prewarm_weights_requested\":"<<(o.compute.prewarm_weights?"true":"false")<<',';
    out<<"\"gemm\":\""<<o.gemm<<"\",\"allow_tf32\":"<<(o.compute.allow_tf32?"true":"false")<<',';
    out<<"\"recurrence\":\""<<o.recurrence<<"\",\"wy_chunk_size\":"<<o.compute.wy_chunk_size<<',';
    const auto cache=backend->cache_stats();
    out<<"\"weight_cache\":{\"total_bytes\":"<<cache.total_bytes
       <<",\"window_bytes\":"<<cache.window_bytes<<",\"prewarmed_bytes\":"<<cache.prewarmed_bytes
       <<",\"prewarm_launches\":"<<cache.prewarm_launches<<",\"full_coverage\":"<<(cache.full_coverage?"true":"false")
       <<",\"wy_forward_calls\":"<<cache.wy_forward_calls<<",\"wy_backward_calls\":"<<cache.wy_backward_calls
       <<",\"wy_chunks\":"<<cache.wy_chunks
       <<",\"wy_tensor_gradient_calls\":"<<cache.wy_tensor_gradient_calls
       <<",\"wy_tensor_boundary_forward_calls\":"<<cache.wy_tensor_boundary_forward_calls
       <<",\"wy_tensor_boundary_backward_calls\":"<<cache.wy_tensor_boundary_backward_calls
       <<",\"wy_parallel_solve_calls\":"<<cache.wy_parallel_solve_calls
       <<",\"wy_direct_forward_calls\":"<<cache.wy_direct_forward_calls
       <<",\"wy_direct_backward_calls\":"<<cache.wy_direct_backward_calls
       <<",\"wy_direct_gradient_calls\":"<<cache.wy_direct_gradient_calls
       <<",\"wy_direct_boundary_forward_calls\":"<<cache.wy_direct_boundary_forward_calls
       <<",\"wy_direct_boundary_backward_calls\":"<<cache.wy_direct_boundary_backward_calls
       <<",\"policy_active\":"<<(cache.policy_active?"true":"false")<<"},";
    out<<"\"outputs\":"; array(out,result.outputs);
    out<<",\"cache\":"; array(out,result.cache);
    out<<",\"dx\":"; array(out,result.dx);
    out<<",\"dparams\":"; array(out,result.dparams);
    out<<",\"dinitial\":"; array(out,result.dinitial);
    out<<",\"stats\":{";
    const auto& st=result.stats;
#define FIELD(name) out<<"\"" #name "\":"<<st.name<<','
    FIELD(parameter_scalars); FIELD(cache_scalars); FIELD(workspace_scalars);
    FIELD(hidden_checkpoint_scalars); FIELD(state_checkpoint_scalars); FIELD(peak_allocated_bytes);
    FIELD(chunks); FIELD(recomputed_tokens); FIELD(forward_layer_calls); FIELD(backward_layer_calls);
    FIELD(checkpoint_copy_bytes); FIELD(prefetch_copy_bytes); FIELD(forward_ms);
#undef FIELD
    out<<"\"backward_ms\":"<<st.backward_ms<<"}}\n";
    if (!out) throw std::runtime_error("failed to write result");
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    try {
        const auto options=parse(argc,argv);
        return options.precision=="float"?execute<float>(options):execute<double>(options);
    } catch (const std::exception& e) {
        std::cerr<<"gdn_native: "<<e.what()<<'\n';
        return 1;
    }
}
