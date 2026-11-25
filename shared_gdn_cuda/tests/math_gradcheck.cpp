// Standalone analytic-VJP check for the exact arithmetic shared by CPU/CUDA.
// No third-party dependencies. This validates host arithmetic and indexing;
// it does not validate CUDA compilation, device scheduling, or GPU numerics.
//
// Run from the repository root (Clang with ASAN/UBSAN):
//   clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror \
//     -fsanitize=address,undefined -I shared_gdn_cuda/include \
//     shared_gdn_cuda/tests/math_gradcheck.cpp -o /tmp/gdn_math_gradcheck
//   /tmp/gdn_math_gradcheck

#include "gdn_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Vector = std::vector<double>;
constexpr double kDifferenceStep = 1e-6;
constexpr double kDifferenceTolerance = 2e-7;
constexpr double kRepeatTolerance = 1e-14;

struct Statistics {
  std::size_t cases = 0;
  std::size_t finite_differences = 0;
  std::size_t accumulation_checks = 0;
  std::size_t overwrite_checks = 0;
  double maximum_difference = 0;
  double maximum_accumulation_difference = 0;
  double maximum_overwrite_difference = 0;
};

std::string context(const gdn::Config& config, std::size_t tokens,
                    const std::string& kind, std::size_t index) {
  std::ostringstream out;
  out << "conv_size=" << config.conv_size << " tokens=" << tokens
      << " tensor=" << kind << " index=" << index;
  return out.str();
}

double check_close(double actual, double expected, double tolerance,
                   const std::string& label) {
  const double error = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || error > tolerance) {
    std::ostringstream out;
    out << std::setprecision(17) << label << ": actual=" << actual
        << " expected=" << expected << " abs_error=" << error
        << " tolerance=" << tolerance;
    throw std::runtime_error(out.str());
  }
  return error;
}

void forward(const gdn::Config& config, std::size_t tokens,
             const Vector& parameters, const Vector& input,
             const Vector& initial_state, Vector& workspace,
             Vector& output, Vector& final_state) {
  for (int phase = 0; phase < gdn::forward_phases(); ++phase) {
    for (std::size_t job = 0; job < gdn::forward_jobs(phase, config, tokens); ++job) {
      gdn::forward_job(phase, job, config, tokens, parameters.data(), input.data(),
                       initial_state.data(), workspace.data(), output.data(),
                       final_state.data());
    }
  }
}

void backward(const gdn::Config& config, std::size_t tokens,
              const Vector& parameters, const Vector& input,
              const Vector& initial_state, Vector& workspace,
              const Vector& output_seed, const Vector& final_state_seed,
              Vector& input_gradient, Vector& initial_state_gradient,
              Vector& parameter_gradient) {
  for (int phase = 0; phase < gdn::backward_phases(); ++phase) {
    for (std::size_t job = 0; job < gdn::backward_jobs(phase, config, tokens); ++job) {
      gdn::backward_job(phase, job, config, tokens, parameters.data(), input.data(),
                        initial_state.data(), workspace.data(), output_seed.data(),
                        final_state_seed.data(), input_gradient.data(),
                        initial_state_gradient.data(), parameter_gradient.data());
    }
  }
}

double objective(const gdn::Config& config, std::size_t tokens,
                 const Vector& parameters, const Vector& input,
                 const Vector& initial_state, const Vector& output_seed,
                 const Vector& final_state_seed) {
  Vector workspace(gdn::WorkspaceLayout(config, tokens).total,
                   std::numeric_limits<double>::quiet_NaN());
  Vector output(input.size()), final_state(initial_state.size());
  forward(config, tokens, parameters, input, initial_state, workspace, output,
          final_state);
  double loss = 0;
  for (std::size_t i = 0; i < output.size(); ++i) loss += output_seed[i] * output[i];
  for (std::size_t i = 0; i < final_state.size(); ++i)
    loss += final_state_seed[i] * final_state[i];
  return loss;
}

void run_case(int convolution_size, std::size_t tokens, Statistics& statistics) {
  const gdn::Config config{3, 2, 2, 3, 2, convolution_size, 1e-5};
  const gdn::WorkspaceLayout layout(config, tokens);
  const double poison = std::numeric_limits<double>::quiet_NaN();
  Vector parameters(gdn::ParamLayout(config).total), input(tokens * config.dim);
  Vector initial_state(gdn::StateLayout(config).total), output_seed(input.size());
  Vector final_state_seed(initial_state.size());

  // Nonzero initial/final recurrent and convolution states exercise full BPTT,
  // including history retained by chunks shorter than the convolution kernel.
  for (std::size_t i = 0; i < parameters.size(); ++i)
    parameters[i] = 0.2 * std::sin(static_cast<double>(i) + 0.2);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = std::sin(static_cast<double>(i) + 0.5);
    output_seed[i] = std::cos(static_cast<double>(i) + 0.2);
  }
  for (std::size_t i = 0; i < initial_state.size(); ++i) {
    initial_state[i] = 0.13 * std::cos(static_cast<double>(i) + 0.3);
    final_state_seed[i] = 0.1 * std::sin(static_cast<double>(i) + 0.7);
  }

  Vector workspace(layout.total, poison), output(input.size());
  Vector final_state(initial_state.size()), input_gradient(input.size(), poison);
  Vector initial_state_gradient(initial_state.size(), poison);
  Vector parameter_gradient(parameters.size(), 0.0);
  forward(config, tokens, parameters, input, initial_state, workspace, output,
          final_state);
  backward(config, tokens, parameters, input, initial_state, workspace,
           output_seed, final_state_seed, input_gradient, initial_state_gradient,
           parameter_gradient);

  const std::array<Vector*, 3> variables{&parameters, &input, &initial_state};
  const std::array<const Vector*, 3> gradients{
      &parameter_gradient, &input_gradient, &initial_state_gradient};
  const std::array<const char*, 3> names{"parameters", "input", "initial_state"};
  for (std::size_t kind = 0; kind < variables.size(); ++kind) {
    Vector& variable = *variables[kind];
    const Vector& gradient = *gradients[kind];
    for (std::size_t i = 0; i < variable.size(); ++i) {
      const double saved = variable[i];
      variable[i] = saved + kDifferenceStep;
      const double plus = objective(config, tokens, parameters, input, initial_state,
                                    output_seed, final_state_seed);
      variable[i] = saved - kDifferenceStep;
      const double minus = objective(config, tokens, parameters, input, initial_state,
                                     output_seed, final_state_seed);
      variable[i] = saved;
      const double numerical = (plus - minus) / (2 * kDifferenceStep);
      const double error = check_close(gradient[i], numerical, kDifferenceTolerance,
                                      context(config, tokens, names[kind], i));
      statistics.maximum_difference = std::max(statistics.maximum_difference, error);
      ++statistics.finite_differences;
    }
  }

  // Poison every adjoint scratch element while preserving the forward tape.
  // The second backward must overwrite dx/dsi and add exactly one more VJP to
  // dp. This catches accidentally reusing scratch or clearing shared gradients.
  const Vector first_parameter_gradient = parameter_gradient;
  const Vector first_input_gradient = input_gradient;
  const Vector first_state_gradient = initial_state_gradient;
  std::fill(workspace.begin() + layout.d_mixed, workspace.end(), poison);
  std::fill(input_gradient.begin(), input_gradient.end(), poison);
  std::fill(initial_state_gradient.begin(), initial_state_gradient.end(), poison);
  backward(config, tokens, parameters, input, initial_state, workspace,
           output_seed, final_state_seed, input_gradient, initial_state_gradient,
           parameter_gradient);
  for (std::size_t i = 0; i < parameter_gradient.size(); ++i) {
    const double error = check_close(parameter_gradient[i], 2 * first_parameter_gradient[i],
                                    kRepeatTolerance,
                                    context(config, tokens, "accumulated_dp", i));
    statistics.maximum_accumulation_difference =
        std::max(statistics.maximum_accumulation_difference, error);
    ++statistics.accumulation_checks;
  }
  for (std::size_t kind = 0; kind < 2; ++kind) {
    const Vector& actual = kind == 0 ? input_gradient : initial_state_gradient;
    const Vector& expected = kind == 0 ? first_input_gradient : first_state_gradient;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      const double error = check_close(actual[i], expected[i], kRepeatTolerance,
          context(config, tokens, kind == 0 ? "overwritten_dx" : "overwritten_dsi", i));
      statistics.maximum_overwrite_difference =
          std::max(statistics.maximum_overwrite_difference, error);
      ++statistics.overwrite_checks;
    }
  }
  ++statistics.cases;
}

}  // namespace

int main() {
  try {
    Statistics statistics;
    for (int convolution_size : std::array<int, 3>{1, 2, 4})
      for (std::size_t tokens : std::array<std::size_t, 4>{0, 1, 2, 7})
        run_case(convolution_size, tokens, statistics);
    std::cout << std::setprecision(12)
              << "PASS cases=" << statistics.cases
              << " finite_difference_checks=" << statistics.finite_differences
              << " max_abs=" << statistics.maximum_difference
              << " accumulation_checks=" << statistics.accumulation_checks
              << " accumulation_max_abs=" << statistics.maximum_accumulation_difference
              << " overwrite_checks=" << statistics.overwrite_checks
              << " overwrite_max_abs=" << statistics.maximum_overwrite_difference << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL math_gradcheck: " << error.what() << '\n';
    return 1;
  }
}
