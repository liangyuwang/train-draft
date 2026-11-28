std::size_t checks=0,cases=0;
double max_reference=0,max_strict=0,max_guard_reference=0,max_scaled=0;
static int active_paths=1; // bit 0: local backward MMA; bit 1: boundary MMA
void require(bool test,const char* label){++checks;if(!test)throw std::runtime_error(label);}
template<class T> using Vec=std::vector<T>;

// Nontrivial grid stride and multiple batches, every CTA processes disjoint
// tiles. Host threads represent full warps, never multiple lanes of one warp.
template<bool Local,bool Direct=false> void tensor_impl(const gdn::wy::Shape& s,const gdn::wy::Inputs<float>& in,
    float* work,const float* dout,const gdn::wy::Gradients<float>& grad,std::size_t batches,std::size_t stride) {
    const auto before_a=a_loads.load(),before_b=b_loads.load(),before_mma=mma_calls.load();
    gridDim.x=3;
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) {
        CtaBarrier barrier(active_warps);current_barrier=&barrier;
        Vec<std::thread> warps;
        for(int warp=0;warp<active_warps;++warp)warps.emplace_back([&,warp]{
            threadIdx.x=unsigned(warp)*32;
            if(active_warps==1)gdn::wy_backward_tensor::fused_products<Local,1,Direct>(s,in,work,dout,grad,batches,stride);
            else if(active_warps==2)gdn::wy_backward_tensor::fused_products<Local,2,Direct>(s,in,work,dout,grad,batches,stride);
            else gdn::wy_backward_tensor::fused_products<Local,4,Direct>(s,in,work,dout,grad,batches,stride);
        });
        for(auto& warp:warps)warp.join();current_barrier=nullptr;
    }
    const auto tiles=batches*s.blocks()*s.h*((s.c+15)/16)*((s.k+16*active_warps-1)/(16*active_warps));
    const auto reduction_tiles=(gdn::wy_backward_tensor::reduction<Local>(s)+15)/16;
    require(a_loads.load()-before_a==tiles*reduction_tiles*256,"A packing must be shared across all warps");
    require(b_loads.load()-before_b==tiles*reduction_tiles*256*active_warps,"two B tiles must serve three products");
    if(host_expect_dense_mma)require(mma_calls.load()-before_mma==tiles*reduction_tiles*active_warps*3*(Direct?1:6),
        "fused direct backward must issue three MMA per tile, compensated eighteen");
    if constexpr(Local) {
        for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x)
            for(threadIdx.x=0;threadIdx.x<blockDim.x;++threadIdx.x)
                gdn::wy_backward_tensor::scalar_gradients(s,in,work,grad,batches,stride);
    }
    threadIdx.x=0;
}
template<bool Local,int Product> float direct_reference_dot(const gdn::wy::Shape& s,const gdn::wy::Inputs<float>& in,
    const float* work,const float* dout,std::size_t b,std::size_t h,std::size_t i,std::size_t j) {
    constexpr int operand=Local?(Product==1?1:0):(Product==2?1:0);
    float sum=0;
    for(std::size_t p=0;p<gdn::wy_backward_tensor::reduction<Local>(s);++p)
        sum=std::fma(host_bf16(gdn::wy_backward_tensor::left<Local,Product>(s,in,work,dout,b,h,i,p)),
            host_bf16(gdn::wy_backward_tensor::right<Local,operand>(s,in,work,b,h,p,j)),sum);
    return sum;
}
template<bool Local> void tensor(const gdn::wy::Shape& s,const gdn::wy::Inputs<float>& all,
    float* work,const float* dout,const gdn::wy::Gradients<float>& all_grad,std::size_t batches,std::size_t stride) {
    if(host_reference) {
        const auto rows=s.n*s.h;
        for(std::size_t sample=0;sample<batches;++sample) {
            const gdn::wy::Inputs<float> in{all.q+sample*rows*s.k,all.k+sample*rows*s.k,
                all.v+sample*rows*s.v,all.alpha+sample*rows,all.beta+sample*rows};
            const gdn::wy::Gradients<float> grad{all_grad.dq+sample*rows*s.k,all_grad.dk+sample*rows*s.k,
                all_grad.dv+sample*rows*s.v,all_grad.dalpha+sample*rows,all_grad.dbeta+sample*rows};
            float* w=work+sample*stride;const float* dy=dout+sample*rows*s.v;
            for(std::size_t b=0;b<s.blocks();++b)for(std::size_t h=0;h<s.h;++h)
                for(std::size_t i=0;i<s.length(b);++i)for(std::size_t j=0;j<s.k;++j) {
                    const auto x=direct_reference_dot<Local,0>(s,in,w,dy,b,h,i,j);
                    const auto y=direct_reference_dot<Local,1>(s,in,w,dy,b,h,i,j);
                    const auto z=direct_reference_dot<Local,2>(s,in,w,dy,b,h,i,j);
                    gdn::wy_backward_tensor::store<Local>(x,y,z,s,in,w,grad,b,h,i,j);
                }
            if constexpr(Local)for(std::size_t row=0;row<rows;++row)for(std::size_t f=0;f<=s.v;++f)
                gdn::wy::local_gradient_job(row*(2*s.k+s.v+1)+2*s.k+f,s,in,w,grad);
        }
    } else if(host_direct)tensor_impl<Local,true>(s,all,work,dout,all_grad,batches,stride);
    else tensor_impl<Local>(s,all,work,dout,all_grad,batches,stride);
}
struct Data {
    gdn::wy::Shape s;std::size_t batches;
    Vec<float> q,k,v,alpha,beta,initial,dout,dfinal;
    Data(std::size_t n,std::size_t h,std::size_t kdim,std::size_t vdim,std::size_t c,std::size_t b)
        :s(n,h,kdim,vdim,c),batches(b),q(b*n*h*kdim),k(q.size()),v(b*n*h*vdim),
         alpha(b*n*h),beta(alpha.size()),initial(b*h*kdim*vdim),dout(v.size()),dfinal(initial.size()) {
        auto fill=[](auto& a,double scale,double phase){for(std::size_t i=0;i<a.size();++i)a[i]=float(scale*std::sin(double(i)*1.173+phase));};
        fill(q,.7/std::sqrt(double(kdim)),.19);fill(k,1.,1.27);fill(v,.6,2.1);
        fill(initial,.1,1.3);fill(dout,.4,.7);fill(dfinal,.05,1.2);
        for(std::size_t row=0;row<b*n*h;++row) {
            double norm=0;for(std::size_t p=0;p<kdim;++p)norm+=double(k[row*kdim+p])*k[row*kdim+p];
            norm=std::sqrt(norm+1e-8);for(std::size_t p=0;p<kdim;++p)k[row*kdim+p]/=float(norm);
            alpha[row]=float(.8+.19*double(row%17)/16);beta[row]=float(.1+.7*double(row%13)/12);
        }
    }
};
template<class T> struct Result { Vec<T> dq,dk,dv,da,db,ds,output,state; };
template<class T> Result<T> run(const Data& d,bool use_tensor,bool guard_witness=false) {
    using namespace gdn;
    const auto s=d.s;const wy::Layout a(s,true);const auto rows=s.n*s.h,st=s.h*s.k*s.v,stride=a.total+17;
    const bool local_tensor=use_tensor && (active_paths&1);
    const bool boundary_tensor=use_tensor && (active_paths&2);
    auto convert=[](const Vec<float>& x){return Vec<T>(x.begin(),x.end());};
    auto q=convert(d.q),k=convert(d.k),v=convert(d.v),alpha=convert(d.alpha),beta=convert(d.beta);
    auto initial=convert(d.initial),dout=convert(d.dout),dfinal=convert(d.dfinal);
    Vec<T> work(d.batches*stride,T(123.5));
    Result<T> r{Vec<T>(q.size()),Vec<T>(q.size()),Vec<T>(v.size()),Vec<T>(alpha.size()),
        Vec<T>(alpha.size()),Vec<T>(initial.size()),Vec<T>(v.size()),Vec<T>(initial.size())};
    const wy::Inputs<T> all{q.data(),k.data(),v.data(),alpha.data(),beta.data()};
    const wy::Gradients<T> all_grad{r.dq.data(),r.dk.data(),r.dv.data(),r.da.data(),r.db.data()};
    const auto input=[&](std::size_t b){return wy::Inputs<T>{q.data()+b*rows*s.k,k.data()+b*rows*s.k,
        v.data()+b*rows*s.v,alpha.data()+b*rows,beta.data()+b*rows};};
    const auto grad=[&](std::size_t b){return wy::Gradients<T>{r.dq.data()+b*rows*s.k,r.dk.data()+b*rows*s.k,
        r.dv.data()+b*rows*s.v,r.da.data()+b*rows,r.db.data()+b*rows};};
    for(std::size_t b=0;b<d.batches;++b) {
        auto in=input(b);T* w=work.data()+b*stride;
        for(std::size_t j=0;j<wy::matrix_jobs(s);++j)wy::prepare_matrix_job(j,s,in,w,true);
        for(std::size_t j=0;j<wy::solve_jobs(s);++j)wy::solve_feature_job(j,s,in,w,true);
        if(!boundary_tensor)for(std::size_t j=0;j<wy::boundary_jobs(s);++j)
            wy::forward_boundary_column(j,s,in,w,initial.data()+b*st,r.state.data()+b*st,true);
    }
#ifdef GDN_HOST_COMBINED_BOUNDARY
    if constexpr(std::is_same<T,float>::value)if(boundary_tensor) {
        if(host_direct) {
            if(host_reference)boundary_reference<false>(s,all,work.data(),nullptr,initial.data(),r.state.data(),d.batches,stride,st);
            else boundary<false,true>(s,all,work.data(),nullptr,initial.data(),r.state.data(),d.batches,stride,st);
        } else boundary<false>(s,all,work.data(),nullptr,initial.data(),r.state.data(),d.batches,stride,st);
    }
#endif
    for(std::size_t b=0;b<d.batches;++b) {
        auto in=input(b);T* w=work.data()+b*stride;
        for(std::size_t j=0;j<wy::output_jobs(s);++j)wy::output_job(j,s,in,w,r.output.data()+b*rows*s.v,true);
        if(!boundary_tensor)for(std::size_t j=0;j<wy::boundary_jobs(s);++j)
            wy::backward_boundary_column(j,s,in,w,dout.data()+b*rows*s.v,dfinal.data()+b*st,r.ds.data()+b*st);
    }
#ifdef GDN_HOST_COMBINED_BOUNDARY
    if constexpr(std::is_same<T,float>::value)if(boundary_tensor) {
        if(host_direct) {
            if(host_reference)boundary_reference<true>(s,all,work.data(),dout.data(),dfinal.data(),r.ds.data(),d.batches,stride,st);
            else boundary<true,true>(s,all,work.data(),dout.data(),dfinal.data(),r.ds.data(),d.batches,stride,st);
        } else boundary<true>(s,all,work.data(),dout.data(),dfinal.data(),r.ds.data(),d.batches,stride,st);
    }
#endif
    for(std::size_t b=0;b<d.batches;++b) {
        auto in=input(b);T* w=work.data()+b*stride;
        for(std::size_t j=0;j<wy::matrix_jobs(s);++j)wy::pair_dot_job(j,s,in,w,dout.data()+b*rows*s.v);
        if(guard_witness) {
            // Only the second K-column warp sees the exceptional state, after
            // one V-reduction tile was already accumulated. Earlier results
            // must be discarded for the affected warp, not its neighbors.
            w[a.states+s.state(0,0,16,16)]=T(0x1p+48f);
        }
        if(!local_tensor)for(std::size_t j=0;j<wy::state_product_jobs(s);++j)
            wy::state_product_job(j,s,in,w,dout.data()+b*rows*s.v,grad(b));
    }
    if constexpr(std::is_same<T,float>::value)if(local_tensor)
        tensor<false>(s,all,work.data(),dout.data(),all_grad,d.batches,stride);
    for(std::size_t b=0;b<d.batches;++b) {
        auto in=input(b);T* w=work.data()+b*stride;
        for(std::size_t j=0;j<wy::matrix_jobs(s);++j)wy::decay_partial_job(j,s,in,w,grad(b));
        if(!local_tensor)for(std::size_t j=0;j<wy::local_gradient_jobs(s);++j)wy::local_gradient_job(j,s,in,w,grad(b));
    }
    if constexpr(std::is_same<T,float>::value)if(local_tensor)
        tensor<true>(s,all,work.data(),dout.data(),all_grad,d.batches,stride);
    for(std::size_t b=0;b<d.batches;++b) {
        auto in=input(b);T* w=work.data()+b*stride;
        for(std::size_t j=0;j<wy::product_vjp_jobs(s);++j)wy::product_vjp_job(j,s,in,w);
        for(std::size_t j=0;j<rows;++j)wy::alpha_reduce_job(j,s,in,w,grad(b));
        for(std::size_t j=a.total;j<stride;++j)require(w[j]==T(123.5),"per-batch workspace guard overwritten");
    }
    return r;
}
void compare(const Vec<float>& actual,const Vec<double>& expected,double& peak,bool gradient=true) {
    require(actual.size()==expected.size(),"shape mismatch");
    for(std::size_t i=0;i<actual.size();++i) {
        const double e=std::abs(double(actual[i])-expected[i]);peak=std::max(peak,e);
        const double budget=(gradient?.002:.0005)+(gradient?.005:.003)*std::abs(expected[i]);
        max_scaled=std::max(max_scaled,e/budget);
        require(std::isfinite(actual[i])&&e<=budget,"original FP32-vs-FP64 budget exceeded");
    }
}
void check(const Data& d,bool guard=false) {
    const auto ref=run<double>(d,false,guard);
    const auto strict=run<float>(d,false,guard),actual=run<float>(d,true,guard);
    const Vec<float>* av[]={&actual.dq,&actual.dk,&actual.dv,&actual.da,&actual.db,&actual.ds};
    const Vec<float>* sv[]={&strict.dq,&strict.dk,&strict.dv,&strict.da,&strict.db,&strict.ds};
    const Vec<double>* rv[]={&ref.dq,&ref.dk,&ref.dv,&ref.da,&ref.db,&ref.ds};
    for(int k=0;k<6;++k) {
        compare(*av[k],*rv[k],guard?max_guard_reference:max_reference);
        compare(*av[k],Vec<double>(sv[k]->begin(),sv[k]->end()),max_strict);
    }
    compare(actual.output,ref.output,max_reference,false);compare(actual.state,ref.state,max_reference,false);
    compare(actual.output,Vec<double>(strict.output.begin(),strict.output.end()),max_strict,false);
    compare(actual.state,Vec<double>(strict.state.begin(),strict.state.end()),max_strict,false);
    ++cases;
}
void check_direct(const Data& d) {
    host_direct=true;host_reference=true;
    const auto expected=run<float>(d,true);
    host_reference=false;host_expect_dense_mma=true;
    const auto actual=run<float>(d,true);
    host_expect_dense_mma=false;
    const Vec<float>* av[]={&actual.dq,&actual.dk,&actual.dv,&actual.da,&actual.db,&actual.ds,&actual.output,&actual.state};
    const Vec<float>* ev[]={&expected.dq,&expected.dk,&expected.dv,&expected.da,&expected.db,&expected.ds,&expected.output,&expected.state};
    for(int k=0;k<8;++k)for(std::size_t i=0;i<av[k]->size();++i)
        require(std::isfinite((*av[k])[i])&&(*av[k])[i]==(*ev[k])[i],"direct backward differs from independent quantized-dot reference");
    host_direct=false;++cases;
}
void fallback_kernel_checks() {
    using namespace gdn;
    const wy::Shape s(17,1,33,33,32);const wy::Layout a(s,true);const auto rows=s.n*s.h;
    const auto stride=a.total+11;const std::size_t batches=2;
    Vec<float> q(batches*rows*s.k,.2f),k(q.size(),.3f),v(batches*rows*s.v,.1f),alpha(batches*rows,.9f),beta(alpha.size(),.7f);
    Vec<float> dout(v.size(),.11f),work(batches*stride,.125f),expected=work;
    Vec<float> dq(q.size()),dk(q.size()),dv(v.size()),da(alpha.size()),db(alpha.size());
    Vec<float> eq=dq,ek=dk,ev=dv,ea=da,eb=db;
    wy::Inputs<float> all{q.data(),k.data(),v.data(),alpha.data(),beta.data()};
    wy::Gradients<float> grad{dq.data(),dk.data(),dv.data(),da.data(),db.data()};
    // Unsafe A only in a later reduction tile propagates across all CTA warps.
    for(std::size_t sample=0;sample<batches;++sample)dout[sample*rows*s.v+16]=host_direct?0x1p-130f:0x1p-110f;
    for(std::size_t sample=0;sample<batches;++sample) {
        wy::Inputs<float> in{q.data()+sample*rows*s.k,k.data()+sample*rows*s.k,v.data()+sample*rows*s.v,
            alpha.data()+sample*rows,beta.data()+sample*rows};
        wy::Gradients<float> eg{eq.data()+sample*rows*s.k,ek.data()+sample*rows*s.k,ev.data()+sample*rows*s.v,
            ea.data()+sample*rows,eb.data()+sample*rows};
        for(std::size_t j=0;j<wy::state_product_jobs(s);++j)
            wy::state_product_job(j,s,in,expected.data()+sample*stride,dout.data()+sample*rows*s.v,eg);
    }
    tensor<false>(s,all,work.data(),dout.data(),grad,batches,stride);
    for(std::size_t sample=0;sample<batches;++sample)for(std::size_t i=0;i<s.k;++i) {
        require(work[sample*stride+a.sdo+i]==expected[sample*stride+a.sdo+i],"unsafe A tile fallback must retain original FP32 sum");
        require(work[sample*stride+a.w+i]==expected[sample*stride+a.w+i],"unsafe A fallback state-R sum");
        require(dk[sample*rows*s.k+i]==ek[sample*rows*s.k+i],"unsafe A fallback dS-U sum");
    }
    // Unsafe local coefficient must use the original local_gradient_job,
    // including its summation order and provisional dk input. It affects the
    // transpose and non-transpose token tiles, in both batch slices.
    for(std::size_t sample=0;sample<batches;++sample)
        work[sample*stride+a.du_dot+s.matrix(0,0,16,0)]=host_direct?0x1p-130f:0x1p-110f;
    expected=work;eq=dq;ek=dk;ev=dv;ea=da;eb=db;
    for(std::size_t sample=0;sample<batches;++sample) {
        wy::Inputs<float> in{q.data()+sample*rows*s.k,k.data()+sample*rows*s.k,v.data()+sample*rows*s.v,
            alpha.data()+sample*rows,beta.data()+sample*rows};
        wy::Gradients<float> eg{eq.data()+sample*rows*s.k,ek.data()+sample*rows*s.k,ev.data()+sample*rows*s.v,
            ea.data()+sample*rows,eb.data()+sample*rows};
        for(std::size_t j=0;j<wy::local_gradient_jobs(s);++j)
            wy::local_gradient_job(j,s,in,expected.data()+sample*stride,eg);
    }
    tensor<true>(s,all,work.data(),dout.data(),grad,batches,stride);
    for(std::size_t sample=0;sample<batches;++sample)for(std::size_t row:{0U,16U})for(std::size_t j=0;j<s.k;++j) {
        const auto at=(sample*rows+row)*s.k+j;
        require(dq[at]==eq[at]&&dk[at]==ek[at],"unsafe local coefficient must retain strict dQ/dK");
    }
    require(dv==ev&&db==eb,"scalar dV/dbeta changed during local fallback");
}
int main() {
    for(int warps:{1,2,4}) {
        active_warps=warps;
        for(auto n:{1U,17U,65U})for(auto c:{16U,32U,64U})check_direct(Data(n,2,17,19,c,2));
        check_direct(Data(257,1,33,35,32,8));
        check_direct(Data(2049,1,5,7,64,1));
        host_direct=true;fallback_kernel_checks();host_direct=false;
        for(auto n:{1U,17U,33U})for(auto c:{16U,32U,64U})check(Data(n,2,17,19,c,2));
        check(Data(65,1,33,35,32,8));
        Data stable(257,1,17,19,32,2);
        std::fill(stable.alpha.begin(),stable.alpha.end(),1.f);std::fill(stable.beta.begin(),stable.beta.end(),.9999f);
        check(stable);
        for(std::size_t i=0;i<stable.alpha.size();++i){stable.alpha[i]=i%7?1.f:0.f;stable.beta[i]=i%5?.9999f:0.f;}
        check(stable);check(Data(17,1,33,33,32,2),true);fallback_kernel_checks();
#ifdef GDN_HOST_COMBINED_BOUNDARY
        // Independently enabled boundaries, and the full combined path, use
        // the same inputs/seed cotangents and unchanged oracle budgets.
        for(int paths:{2,3}) {
            active_paths=paths;
            check(Data(65,2,33,35,32,2));
            Data long_context(2049,1,17,19,64,1);
            std::fill(long_context.alpha.begin(),long_context.alpha.end(),.9999f);
            std::fill(long_context.beta.begin(),long_context.beta.end(),.9999f);
            check(long_context);
            // Boundary and fused backward use independently quantized scalar
            // reference products in the same full WY forward/VJP schedule.
            check_direct(Data(65,2,33,35,32,2));
            check_direct(long_context);
        }
        active_paths=1;
#endif
    }
    std::cout<<std::setprecision(12)<<"HOST ONLY backward WMMA bodies: "<<cases<<" cases, "<<checks
        <<" checks; ordinary max vs FP64="<<max_reference<<", max vs strict="<<max_strict
        <<", maximum scaled error="<<max_scaled<<", extreme-guard max vs FP64="<<max_guard_reference
        <<". Direct BF16 independently quantized-dot equality and one-MMA counts checked; shared packing, 1/2/4-warp CTA barriers, batch/grid stride, padded tails, FP32 fallback checked. No GPU compilation/timing.\n";
}
