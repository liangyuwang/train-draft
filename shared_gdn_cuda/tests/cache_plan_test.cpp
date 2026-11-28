#include "gdn_cache_plan.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
std::size_t checks=0;
void require(bool value,const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
template<class F> void invalid(F&& action) {
    bool caught=false;
    try { action(); } catch (const std::invalid_argument&) { caught=true; }
    require(caught,"invalid plan did not throw invalid_argument");
}
}
int main() {
    using gdn::plan_weight_cache;
    constexpr std::size_t MiB=1024*1024;
    auto full=plan_weight_cache(16*MiB,96*MiB,72*MiB,128*MiB,.5,0,0,true);
    require(full.l2_budget_bytes==48*MiB,"fraction budget");
    require(full.window_bytes==16*MiB && full.persisting_bytes==16*MiB,"fit window");
    require(full.full_coverage && full.policy_supported,"full coverage");
    auto partial=plan_weight_cache(128*MiB,96*MiB,72*MiB,128*MiB,.5,0,0,true);
    require(partial.window_bytes==48*MiB && !partial.full_coverage,"bounded oversize window");
    auto offset=plan_weight_cache(128*MiB,96*MiB,72*MiB,128*MiB,.5,8*MiB,64*MiB,true);
    require(offset.offset_bytes==64*MiB && offset.window_bytes==8*MiB,"explicit window/offset");
    auto tail=plan_weight_cache(64,1024,1024,1024,1,128,48,true);
    require(tail.window_bytes==16 && !tail.full_coverage,"allocation tail clamp");
    auto device_cap=plan_weight_cache(64*MiB,96*MiB,24*MiB,16*MiB,.5,0,0,true);
    require(device_cap.window_bytes==16*MiB,"persistence/window maximum");
    auto ordinary=plan_weight_cache(64*MiB,96*MiB,0,0,.5,0,0,true);
    require(!ordinary.policy_supported && ordinary.persisting_bytes==0 && ordinary.window_bytes==48*MiB,
            "unsupported persistence must preserve ordinary prewarm plan");
    auto disabled=plan_weight_cache(64*MiB,96*MiB,8*MiB,4*MiB,.5,0,0,false);
    require(disabled.window_bytes==48*MiB && disabled.persisting_bytes==0,"independent prewarm/policy");
    auto rounded=plan_weight_cache(100,101,100,100,.5,47,4,true);
    require(rounded.l2_budget_bytes==48 && rounded.window_bytes==44,"safe word-aligned rounding");
    auto empty=plan_weight_cache(0,96*MiB,72*MiB,128*MiB,.5,0,0,true);
    require(empty.window_bytes==0 && empty.persisting_bytes==0 && empty.full_coverage,"empty allocation");
    auto zero=plan_weight_cache(16,0,0,0,.5,0,0,true);
    require(zero.window_bytes==0 && !zero.full_coverage,"zero L2 budget");
    const std::size_t largest=std::numeric_limits<std::size_t>::max()-3;
    auto huge=plan_weight_cache(largest,largest,largest,largest,1,0,0,true);
    require(huge.window_bytes==largest && huge.full_coverage,"large byte arithmetic");
    for (double fraction:{0.,-1.,1.1,std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        invalid([&]{ plan_weight_cache(16,64,64,64,fraction,0,0,true); });
    invalid([&]{ plan_weight_cache(15,64,64,64,.5,0,0,true); });
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,1,true); });
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,16,true); });
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,20,true); });
    invalid([&]{ plan_weight_cache(0,64,64,64,.5,0,4,true); });
    std::cout << "cache plan checks: " << checks << " passed\n";
}
