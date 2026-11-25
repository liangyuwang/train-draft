// Host validation of the exact raw-GDN arithmetic called by rule_cuda.cu.
// This does not validate the CUDA compiler, launches, stream use or GPU results.
// Run with C++17 plus -fsanitize=address,undefined and -I shared_gdn_cuda/include.
#define GDN_RULE_MATH_ONLY
#include "gdn_rule_torch.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace gdn_torch::rule_detail;
using Vector=std::vector<double>;

struct Case {
    Shape shape;
    std::size_t chunk;
    // q, k, v, log-decay g, post-gate beta, nonzero initial state.
    std::vector<Vector> inputs,gradients;
    Vector output,final,checkpoints,doutput,dfinal,work;

    Case(Shape s,std::size_t c):shape(s),chunk(c) {
        const auto keys=s.batch*s.tokens*s.heads*s.key;
        const auto values=s.batch*s.tokens*s.heads*s.value;
        const auto gates=s.batch*s.tokens*s.heads;
        const auto states=s.heads_total()*s.state_size();
        inputs={Vector(keys),Vector(keys),Vector(values),Vector(gates),Vector(gates),Vector(states)};
        for (std::size_t argument=0;argument<inputs.size();++argument)
            for (std::size_t i=0;i<inputs[argument].size();++i) {
                if (argument==3) inputs[argument][i]=-0.1-0.03*std::abs(std::sin(i+2));
                else if (argument==4) inputs[argument][i]=0.5+0.1*std::sin(i+2);
                else inputs[argument][i]=0.2*std::sin(i*1.3+argument);
            }
        output.resize(values); final.resize(states);
        checkpoints.resize(s.batch*(s.chunks(chunk)+1)*s.heads*s.state_size());
        doutput.resize(values); dfinal.resize(states);
        for (std::size_t i=0;i<values;++i) doutput[i]=0.3*std::sin(i+0.4);
        for (std::size_t i=0;i<states;++i) dfinal[i]=0.4*std::cos(i+0.2);
        work.resize(s.heads_total()*((std::min(chunk,s.tokens)+1)*s.state_size()+2*s.value));
        for (const auto& input:inputs) gradients.emplace_back(input.size(),-99.0);
    }

    void forward(bool training=true) {
        for (std::size_t owner=0;owner<shape.heads_total();++owner)
            forward_head<double>(owner,shape,inputs[0].data(),inputs[1].data(),inputs[2].data(),
                inputs[3].data(),inputs[4].data(),inputs[5].data(),0.7,chunk,training,
                output.data(),final.data(),training?checkpoints.data():nullptr);
    }
    void backward() {
        for (std::size_t owner=0;owner<shape.heads_total();++owner)
            backward_head<double>(owner,shape,inputs[0].data(),inputs[1].data(),inputs[2].data(),
                inputs[3].data(),inputs[4].data(),checkpoints.data(),doutput.data(),dfinal.data(),
                0.7,chunk,work.data(),gradients[0].data(),gradients[1].data(),gradients[2].data(),
                gradients[3].data(),gradients[4].data(),gradients[5].data());
    }
    double loss() {
        forward();
        double value=0;
        for (std::size_t i=0;i<output.size();++i) value+=output[i]*doutput[i];
        for (std::size_t i=0;i<final.size();++i) value+=final[i]*dfinal[i];
        return value;
    }
};

double check(double actual,double expected,double tolerance,const char* label) {
    const double error=std::abs(actual-expected);
    if (!std::isfinite(error) || error>tolerance) {
        std::cerr<<label<<" actual="<<actual<<" expected="<<expected<<" error="<<error<<'\n';
        throw std::runtime_error("raw GDN arithmetic check failed");
    }
    return error;
}
} // namespace

int main() {
    try {
        std::size_t finite_differences=0,cases=0,overwrite_checks=0,inference_checks=0;
        double maximum_error=0;
        for (std::size_t batch:{1,2}) for (std::size_t heads:{1,2})
            for (std::size_t tokens:{0,1,5}) for (std::size_t chunk:{1,3,8}) {
                Case test(Shape{batch,tokens,heads,3,2},chunk);
                test.forward(); test.backward(); ++cases;
                const auto expected_gradients=test.gradients;
                const auto expected_output=test.output,expected_state=test.final;
                for (std::size_t argument=0;argument<test.inputs.size();++argument)
                    for (std::size_t i=0;i<test.inputs[argument].size();++i) {
                        const double previous=test.inputs[argument][i];
                        test.inputs[argument][i]=previous+1e-6; const double hi=test.loss();
                        test.inputs[argument][i]=previous-1e-6; const double lo=test.loss();
                        test.inputs[argument][i]=previous;
                        maximum_error=std::max(maximum_error,check((hi-lo)/2e-6,
                            expected_gradients[argument][i],2e-8,"finite difference"));
                        ++finite_differences;
                    }
                test.forward(); // restore unperturbed checkpoints before the VJP
                const double poison=std::numeric_limits<double>::quiet_NaN();
                std::fill(test.work.begin(),test.work.end(),poison);
                for (auto& gradient:test.gradients) std::fill(gradient.begin(),gradient.end(),poison);
                test.backward();
                for (std::size_t argument=0;argument<test.gradients.size();++argument)
                    for (std::size_t i=0;i<test.gradients[argument].size();++i) {
                        check(test.gradients[argument][i],expected_gradients[argument][i],0,"gradient overwrite");
                        ++overwrite_checks;
                    }
                std::fill(test.output.begin(),test.output.end(),poison);
                std::fill(test.final.begin(),test.final.end(),poison);
                test.forward(false); // no checkpoint allocation or writes in inference
                for (std::size_t i=0;i<test.output.size();++i) {
                    check(test.output[i],expected_output[i],0,"inference output"); ++inference_checks;
                }
                for (std::size_t i=0;i<test.final.size();++i) {
                    check(test.final[i],expected_state[i],0,"inference final state"); ++inference_checks;
                }
            }
        std::cout<<std::setprecision(12)<<"PASS cases="<<cases
                 <<" finite_difference_checks="<<finite_differences<<" max_abs="<<maximum_error
                 <<" overwrite_checks="<<overwrite_checks<<" inference_checks="<<inference_checks<<'\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
