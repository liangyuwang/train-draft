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
    // Regression: D=33 BF16 module has 7,397 parameters (14,794 bytes).
    // Cache policy/prewarm are optional hints and must accept this allocation.
    for (bool persistence:{false,true}) {
        auto bf16=plan_weight_cache(14794,96*MiB,72*MiB,128*MiB,.5,0,0,persistence);
        require(bf16.total_bytes==14794 && bf16.window_bytes==14792,
                "odd BF16 count must round window down, not reject allocation");
        require(!bf16.full_coverage && bf16.persisting_bytes==(persistence?14792:0),
                "uncovered BF16 tail must be reported honestly");
        auto tiny=plan_weight_cache(2,1024,1024,1024,1,0,0,persistence);
        require(tiny.total_bytes==2 && tiny.window_bytes==0 && tiny.persisting_bytes==0 &&
                !tiny.full_coverage,"sub-word allocation must produce an empty safe window");
        auto last_word=plan_weight_cache(14794,96*MiB,72*MiB,128*MiB,1,128,14788,persistence);
        require(last_word.offset_bytes==14788 && last_word.window_bytes==4,
                "offset window must not include BF16 tail in a word read");
        auto last_tail=plan_weight_cache(14794,96*MiB,72*MiB,128*MiB,1,0,14792,persistence);
        require(last_tail.window_bytes==0,"tail-only window must skip prewarm");
    }
    auto unsupported_bf16=plan_weight_cache(14794,96*MiB,0,0,.5,0,0,true);
    require(unsupported_bf16.window_bytes==14792 && unsupported_bf16.persisting_bytes==0 &&
            !unsupported_bf16.policy_supported,"odd BF16 count without persistence support");
    auto byte_tail=plan_weight_cache(15,64,64,64,.5,0,0,true);
    require(byte_tail.total_bytes==15 && byte_tail.window_bytes==12 && !byte_tail.full_coverage,
            "arbitrary trailing bytes must stay outside word reads");
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,1,true); });
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,16,true); });
    invalid([&]{ plan_weight_cache(16,64,64,64,.5,0,20,true); });
    invalid([&]{ plan_weight_cache(0,64,64,64,.5,0,4,true); });
    std::cout << "cache plan checks: " << checks << " passed\n";
}
