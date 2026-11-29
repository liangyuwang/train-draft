#include "gdn_activation_plan.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

using Size=std::size_t;
using Value=std::uint64_t;
constexpr Value poison=0x7fedcba987654321ULL;

void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct Result {
    std::vector<Value> tape,output,state;
    gdn::ActivationIOStats io;
};
// Deferred copies intentionally read their source only when the slot is waited
// on. A missing reuse wait corrupts saved data; a synchronous memcpy mock would
// hide that bug. This is a host lifetime model, not CUDA concurrency validation.
struct Transfers {
    std::array<std::function<void()>,2> pending;
    void wait(Size slot) { if(pending[slot]) {pending[slot]();pending[slot]={};} }
    void save(Size slot,Value* dst,Size ds,const Value* src,Size ss,Size width,Size rows,bool overlap) {
        require(!pending[slot],"checkpoint slot reused without waiting");
        auto copy=[=] {for(Size row=0;row<rows;++row) for(Size j=0;j<width;++j) dst[row*ds+j]=src[row*ss+j];};
        if(overlap)pending[slot]=copy;else copy();
    }
    void finish() {wait(1);wait(0);}
};

Result run(Size B,Size N,Size D,Size L,Size window,Size tile,bool train,bool overlap,bool optimized) {
    const Size C=std::min(N,window),BT=tile?std::min(B,tile):B,ND=N*D,BND=B*ND;
    Result r{std::vector<Value>(train?(L+1)*BND:0,poison),std::vector<Value>(BND,poison),std::vector<Value>(L*B,0),{}};
    std::vector<Value> x(BND);
    for(Size i=0;i<BND;++i)x[i]=Value(i*7+19);
    if(train) {std::copy(x.begin(),x.end(),r.tape.begin());r.io.add(r.io.initial_hidden_copy_payload_bytes,BND,sizeof(Value));}
    const Size slots=optimized?gdn::activation_hidden_slots(BT,C,N,L):2;
    std::array<std::vector<Value>,2> hidden;
    for(Size slot=0;slot<2;++slot)hidden[slot].assign(2+(slot<slots?BT*C*D:0),poison);
    Transfers transfers;
    for(Size first=0;first<B;first+=BT) {
        const Size batch=std::min(BT,B-first);
        for(Size start=0;start<N;start+=C) {
            const Size n=std::min(C,N-start),width=n*D;
            std::vector<Value> pack(batch*width);
            for(Size b=0;b<batch;++b)std::copy_n(x.data()+(first+b)*ND+start*D,width,pack.data()+b*width);
            const Value* input=pack.data();
            for(Size loop=0;loop<L;++loop) {
                const Size slot=loop%2;
                const auto route=optimized?gdn::activation_output_plan(batch,n,N,loop,L,train):
                    gdn::ActivationOutputPlan{!train&&loop==L-1&&(batch==1||n==N),train,!train&&loop==L-1&&batch>1&&n<N,true};
                if(route.wait_hidden_slot)transfers.wait(slot);
                Value* output=route.direct_final?(train?r.tape.data()+L*BND:r.output.data())+first*ND+start*D:hidden[slot].data()+1;
                // A small causal operator with persistent per-loop/sample state.
                // The independent legacy route has identical math and always
                // saves training outputs by copy; only address/lifetime differ.
                for(Size b=0;b<batch;++b) for(Size token=0;token<n;++token) {
                    Value& state=r.state[loop*B+first+b];
                    for(Size d=0;d<D;++d) {
                        const Size j=(b*n+token)*D+d;
                        output[j]=input[j]+state+Value(loop+1);
                    }
                    state=(state+input[(b*n+token)*D])%9973;
                }
                if(route.save_checkpoint) {
                    transfers.save(slot,r.tape.data()+(loop+1)*BND+first*ND+start*D,ND,output,width,width,batch,overlap);
                    r.io.checkpoint(batch*width,sizeof(Value));
                } else if(route.copy_final) {
                    for(Size b=0;b<batch;++b)std::copy_n(output+b*width,width,r.output.data()+(first+b)*ND+start*D);
                }
                if(route.direct_final)r.io.direct(batch*width,sizeof(Value));
                input=output;
            }
        }
    }
    transfers.finish();
    if(train)std::copy(r.tape.begin()+L*BND,r.tape.end(),r.output.begin());
    for(const auto& buffer:hidden)require(buffer.front()==poison&&buffer.back()==poison,"hidden scratch canary overwritten");
    return r;
}

int main() {
    Size cases=0;
    for(Size B:{1,3,4})for(Size N:{1,5,17})for(Size L:{1,2,3,4,16})
    for(Size W:{1,8,32})for(Size tile:{0,1,2})for(bool training:{false,true})for(bool overlap:{false,true}) {
        const Size D=3;
        auto reference=run(B,N,D,L,W,tile,training,overlap,false);
        auto actual=run(B,N,D,L,W,tile,training,overlap,true);
        require(actual.output==reference.output,"direct output differs from copied output");
        require(actual.tape==reference.tape,"saved per-loop tape differs");
        require(actual.state==reference.state,"causal state differs");
        const Size BT=tile?std::min(B,tile):B;
        Size eligible_rows=0;
        for(Size first=0;first<B;first+=BT) {
            const Size count=std::min(BT,B-first);
            if(count==1||W>=N)eligible_rows+=count;
        }
        const auto bytes=eligible_rows*N*D*sizeof(Value);
        require(actual.io.direct_final_payload_bytes==bytes,"direct final payload mismatch");
        if(training) {
            require(reference.io.hidden_checkpoint_payload_bytes-actual.io.hidden_checkpoint_payload_bytes==bytes,"checkpoint copy saving mismatch");
            require(actual.io.hidden_checkpoint_payload_bytes+bytes==L*B*N*D*sizeof(Value),"training tape writes lost or repeated");
        } else require(actual.io.hidden_checkpoint_calls==0,"inference unexpectedly saved training tape");
        ++cases;
    }
    require(gdn::activation_hidden_slots(1,16,33,1)==0,"one-loop contiguous allocates scratch");
    require(gdn::activation_hidden_slots(8,33,33,2)==1,"two-loop whole-sequence needs only one slot");
    require(gdn::activation_hidden_slots(8,16,33,1)==1,"packed one-loop needs one slot");
    for(auto args:std::vector<std::array<Size,5>>{{0,1,1,0,1},{1,0,1,0,1},{1,2,1,0,1},{1,1,1,1,1},{1,1,1,0,0}}) {
        bool threw=false;try{gdn::activation_output_plan(args[0],args[1],args[2],args[3],args[4],true);}catch(const std::invalid_argument&){threw=true;}
        require(threw,"invalid activation plan accepted");
    }
    gdn::ActivationIOStats io;
    io.checkpoint(17,2);io.prefetch(17,2);io.direct(17,2);
    require(io.hidden_checkpoint_payload_bytes==34&&io.hidden_prefetch_payload_bytes==34&&io.direct_final_payload_bytes==34,"BF16 logical payload accounting");
    bool overflow=false;try{gdn::ActivationIOStats::add(io.hidden_checkpoint_payload_bytes,std::numeric_limits<Size>::max(),8);}catch(const std::overflow_error&){overflow=true;}
    require(overflow,"logical byte overflow accepted");
    std::cout<<"activation IO host routing/lifetime checks: "<<cases<<" schedules passed; CUDA runtime unvalidated\n";
}
