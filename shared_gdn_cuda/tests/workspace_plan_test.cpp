#include "gdn_backend.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    int checks=0;
    auto check=[&](bool value) { if (!value) throw std::runtime_error("workspace planner check failed"); ++checks; };
    auto rejects=[&](auto fn) { bool thrown=false; try { fn(); } catch (const std::exception&) { thrown=true; } check(thrown); };
    gdn::BackendOptions options;
    check(gdn::selected_wy_chunk(options,0)==0);
    check(gdn::selected_wy_chunk(options,1)==0);
    check(gdn::selected_wy_chunk(options,255)==0);
    check(gdn::selected_wy_chunk(options,256)==32);
    options.recurrence=gdn::RecurrenceMode::WY;
    check(gdn::selected_wy_chunk(options,1)==0);
    check(gdn::selected_wy_chunk(options,2)==32);
    options.recurrence=gdn::RecurrenceMode::Recurrent;
    check(gdn::selected_wy_chunk(options,32768)==0);
    options.wy_chunk_size=17;
    rejects([&] { gdn::selected_wy_chunk(options,0); });
    options.wy_chunk_size=32; options.wy_min_tokens=0;
    rejects([&] { gdn::selected_wy_chunk(options,0); });
    gdn::Config c; c.dim=32; c.heads=1; c.key_dim=64; c.value_dim=96;
    const auto full=gdn::planned_workspace_size(c,64,true,32);
    const auto tail=gdn::planned_workspace_size(c,31,true,0);
    check(tail>full); // auto's short recurrent tail is not allocation-monotonic
    check(gdn::planned_workspace_size(c,64,true,32)>gdn::planned_workspace_size(c,64,false,32));
    rejects([&] { gdn::planned_workspace_size(c,std::numeric_limits<std::size_t>::max(),true,32); });
    rejects([&] { gdn::planned_workspace_size(c,std::numeric_limits<std::size_t>::max()/64,true,0); });
    rejects([&] { gdn::planned_workspace_size(c,64,true,-1); });
    rejects([&] { gdn::planned_workspace_size(c,64,true,65); });
    c.heads=-1;
    rejects([&] { gdn::planned_workspace_size(c,64,true,32); });
    c.heads=c.key_dim=c.value_dim=std::numeric_limits<int>::max();
    rejects([&] { gdn::planned_workspace_size(c,64,true,32); });
    std::cout << "PASS workspace/dispatch checks=" << checks << '\n';
}
