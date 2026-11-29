// This file supplies batch tests after the shared host Tensor/WeightSession
// adapters and the ACTUAL binding.cpp batch schedules have been injected.
// It intentionally contains no second implementation of the execution schedule.
Tensor from(const std::vector<double>& values,std::vector<int64_t> shape) {
    Tensor result(std::move(shape));
    std::copy(values.begin(),values.end(),result.data_ptr<double>());
    return result;
}
Size compared=0,batched_cases=0,empty_cases=0,decode_cases=0,replay_cases=0;
Size grouped_cases=0,wy_cases=0,auto_cases=0,mixed_workspace_cases=0;
double largest_absolute=0,largest_scaled=0;
void check(const Tensor& actual,const std::vector<double>& expected,const char* label,bool exact=false) {
    if (actual.numel()!=expected.size()) throw std::runtime_error(std::string(label)+" shape differs");
    for (Size i=0;i<expected.size();++i) {
        const double a=actual.data_ptr<double>()[i],e=expected[i];
        const double error=std::abs(a-e),tolerance=exact?0:2e-10+2e-9*std::abs(e);
        largest_absolute=std::max(largest_absolute,error);
        if (tolerance) largest_scaled=std::max(largest_scaled,error/tolerance);
        if (!std::isfinite(a) || error>tolerance) {
            std::cerr << std::setprecision(17) << label << " mismatch " << i << ": " << a << " vs " << e << '\n';
            throw std::runtime_error("batch binding differs from independent recurrent CPU samples");
        }
        ++compared;
    }
}
void run_case(gdn::Config c,int batches,int tokens,int window,int stride,int tile,bool overlap,
              gdn::RecurrenceMode mode,int wy_chunk=16,int wy_min=17) {
    const Size B=batches,P=gdn::ParamLayout(c).total,S=gdn::StateLayout(c).total;
    const Size L=c.loops,ND=Size(tokens)*c.dim,BND=B*ND,LS=L*S;
    std::vector<double> p(P),x(BND),initial(L*B*S),dy(BND),dfinal(L*B*S);
    for (Size i=0;i<P;++i) p[i]=.05*std::sin(double(i)+.2);
    for (Size i=0;i<BND;++i) {
        x[i]=.1*std::cos(double(i)+.6); dy[i]=.03*std::sin(double(i)+.4);
    }
    for (Size i=0;i<L*B*S;++i) {
        initial[i]=.02*std::sin(double(i)+.8); dfinal[i]=.01*std::cos(double(i)+.1);
    }
    auto pt=from(p,{dim(P)}),xt=from(x,{batches,tokens,c.dim});
    auto sit=from(initial,{c.loops,batches,dim(S)}),dyt=from(dy,{batches,tokens,c.dim});
    auto dst=from(dfinal,{c.loops,batches,dim(S)});
    std::vector<double> expected_y(BND),expected_cache(L*B*S),expected_dx(BND),expected_dp(P,0),expected_di(L*B*S);
    // Independent B=1 recurrence evaluates each real sample with the same
    // shared weights and its own full loop/cache gradients, then SUMS dW.
    gdn::BackendOptions reference_options;
    reference_options.recurrence=gdn::RecurrenceMode::Recurrent;
    auto cpu=gdn::make_cpu_backend<double>(reference_options);
    gdn::Schedule schedule;
    schedule.tokens=tokens; schedule.chunk_size=window; schedule.state_stride=stride; schedule.mode=1;
    for (Size b=0;b<B;++b) {
        std::vector<double> sx(x.begin()+b*ND,x.begin()+(b+1)*ND),sdy(dy.begin()+b*ND,dy.begin()+(b+1)*ND);
        std::vector<double> si(LS),ds(LS);
        for (Size l=0;l<L;++l) {
            std::copy_n(initial.data()+(l*B+b)*S,S,si.data()+l*S);
            std::copy_n(dfinal.data()+(l*B+b)*S,S,ds.data()+l*S);
        }
        auto reference=gdn::run(*cpu,c,schedule,p,sx,si,sdy,ds);
        std::copy(reference.outputs.begin(),reference.outputs.end(),expected_y.begin()+b*ND);
        std::copy(reference.dx.begin(),reference.dx.end(),expected_dx.begin()+b*ND);
        for (Size l=0;l<L;++l) {
            std::copy_n(reference.cache.data()+l*S,S,expected_cache.data()+(l*B+b)*S);
            std::copy_n(reference.dinitial.data()+l*S,S,expected_di.data()+(l*B+b)*S);
        }
        for (Size i=0;i<P;++i) expected_dp[i]+=reference.dparams[i];
    }
    gdn::BackendOptions options;
    options.overlap=overlap; options.recurrence=mode;
    options.wy_chunk_size=wy_chunk; options.wy_min_tokens=wy_min;
    WeightSession session(options);
    if (tokens>window && tokens%window && B) {
        const Size bt=tile?std::min(B,Size(tile)):B;
        const Size full=session.cpu->workspace_size(c,window,true,bt);
        const Size tail=session.cpu->workspace_size(c,tokens%window,true,bt);
        if (tail>full) ++mixed_workspace_cases;
    }
    auto f=forward_batched_typed<double>(xt,pt,sit,c,window,stride,tile,true,0,session);
    auto v=backward_batched_typed<double>(pt,f[2],f[3],dyt,dst,c,window,stride,tile,0,options,session);
    if (B && tokens) {
        const Size active=tile?std::min(B,Size(tile)):B;
        const Size hidden_capacity=active*std::min(Size(tokens),Size(window))*c.dim;
        // The final output bypasses scratch for one row or one full window.
        // Backward gradients still require both ping-pong slots.
        const Size scratch_loops=L-Size(active==1 || tokens<=window);
        for (Size slot=0;slot<2;++slot) {
            const auto name=std::string("batch_hidden_")+std::to_string(slot);
            const Size expected=slot<scratch_loops?hidden_capacity:0;
            if (session.buffers.at(name).numel()!=expected)
                throw std::runtime_error("hidden scratch did not respect live output slots");
        }
        for (const auto* name:{"batch_gradient_0","batch_gradient_1"})
            if (session.buffers.at(name).numel()!=hidden_capacity)
                throw std::runtime_error("gradient scratch did not respect active batch/window capacity");
        if (tokens<=window)
            for (const auto* name:{"batch_state_0","batch_state_1","batch_dstate_0","batch_dstate_1"})
                if (session.buffers.at(name).numel())
                    throw std::runtime_error("single-window/decode allocated unnecessary cache ping-pong");
    }
    // Changing the capacity between forward and backward must not change the
    // checkpoint semantics. It also catches stale scratch strides on reuse.
    const int alternate_tile=tile==1?0:1;
    auto alternative=backward_batched_typed<double>(pt,f[2],f[3],dyt,dst,c,window,stride,alternate_tile,0,options,session);
    auto inference=forward_batched_typed<double>(xt,pt,sit,c,window,stride,tile,false,0,session);
    const bool exact=mode==gdn::RecurrenceMode::Recurrent;
    check(f[0],expected_y,"y",exact); check(f[1],expected_cache,"cache",exact);
    check(v[0],expected_dx,"dx",exact); check(v[1],expected_dp,"dweight");
    check(v[2],expected_di,"dinitial",exact);
    check(alternative[0],expected_dx,"alternate tile dx",exact);
    check(alternative[1],expected_dp,"alternate tile dweight");
    check(alternative[2],expected_di,"alternate tile dinitial",exact);
    check(inference[0],expected_y,"inference y",exact); check(inference[1],expected_cache,"inference cache",exact);
    const Size chunks=tokens?1+(Size(tokens)-1)/std::min(Size(window),Size(tokens)):0;
    const Size checks=chunks?1+(chunks-1)/Size(stride):0;
    if (f[2].shape!=std::vector<int64_t>({dim(L+1),batches,tokens,c.dim}) ||
        f[3].shape!=std::vector<int64_t>({c.loops,dim(checks),batches,dim(S)}))
        throw std::runtime_error("batch checkpoint shape is wrong");
    if (B>1 && tokens) {
        ++batched_cases;
        // One backend call sees multiple samples when capacity allows it.
        if ((tile==0 || tile>1) && !session.cpu->cache_stats().batched_forward_calls)
            throw std::runtime_error("batch path silently issued only single-sample work");
    }
    if (!B || !tokens) ++empty_cases;
    if (tokens==1 && B) ++decode_cases;
    if (stride>1 && chunks>1 && B) ++replay_cases;
    if (tile>0 && B>Size(tile) && tokens) ++grouped_cases;
    if (mode==gdn::RecurrenceMode::WY) ++wy_cases;
    if (mode==gdn::RecurrenceMode::Auto) ++auto_cases;
}
int main() {
    int cases=0;
    for (int batches:{0,1,3,5}) for (int tokens:{0,1,7,35})
    for (int window:{1,8,32,64}) for (int stride:{1,3}) for (int tile:{0,1,2})
    for (bool overlap:{false,true})
    for (auto mode:{gdn::RecurrenceMode::Recurrent,gdn::RecurrenceMode::WY,gdn::RecurrenceMode::Auto}) {
        try {
            gdn::Config c;
            c.dim=5; c.heads=2; c.key_dim=3; c.value_dim=4; c.loops=2; c.conv_size=3;
            run_case(c,batches,tokens,window,stride,tile,overlap,mode);
            ++cases;
        } catch (const std::exception& e) {
            std::cerr << "B=" << batches << " tokens=" << tokens << " window=" << window << " stride=" << stride
                      << " tile=" << tile << " overlap=" << overlap << " mode=" << int(mode) << ": " << e.what() << '\n';
            return 1;
        }
    }
    for (int loops:{1,3}) for (int heads:{1,3}) for (int conv:{1,4})
    for (int batches:{2,16,33}) for (int tile:{0,2,64}) for (bool overlap:{false,true}) {
        gdn::Config c;
        c.dim=7; c.heads=heads; c.key_dim=4; c.value_dim=5; c.loops=loops; c.conv_size=conv;
        run_case(c,batches,1,1,1,tile,overlap,gdn::RecurrenceMode::Auto);
        ++cases;
    }
    for (int micro:{16,32,64}) for (int window:{64,128}) for (int stride:{1,3})
    for (bool overlap:{false,true}) {
        gdn::Config c;
        c.dim=7; c.heads=2; c.key_dim=4; c.value_dim=5; c.loops=3; c.conv_size=4;
        run_case(c,3,257,window,stride,2,overlap,gdn::RecurrenceMode::WY,micro);
        ++cases;
    }
    // A short recurrent tail may need more workspace than a full WY window.
    {
        gdn::Config c;
        c.dim=4; c.heads=1; c.key_dim=64; c.value_dim=96; c.loops=1; c.conv_size=2;
        run_case(c,2,95,64,1,0,false,gdn::RecurrenceMode::Auto,16,64);
        ++cases;
    }
    if (!mixed_workspace_cases) throw std::runtime_error("missing mixed tail workspace coverage");
    std::cout << std::setprecision(12)
              << "Actual batch binding schedules: " << cases << " cases; " << compared << " doubles checked.\n"
              << "batched=" << batched_cases << " empty=" << empty_cases << " decode=" << decode_cases
              << " replay=" << replay_cases << " grouped=" << grouped_cases << " wy=" << wy_cases
              << " auto=" << auto_cases << " mixed_workspace=" << mixed_workspace_cases
              << " max_abs=" << largest_absolute << " max_scaled=" << largest_scaled << "\n"
              << "CUDA stream order, PyTorch allocator, extension compilation and GPU accuracy/performance are NOT tested.\n";
}
