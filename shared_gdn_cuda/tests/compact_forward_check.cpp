// Dependency-free coverage of the numeric forward workspace. Compare the
// complete tape with compact scratch, then compare chunked and token-at-a-time
// execution against the same full sequence. This is host indexing/arithmetic
// coverage; it does not validate CUDA compilation, concurrency or performance.
#include "gdn_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T> using Vector = std::vector<T>;

struct Statistics {
  std::size_t cases = 0;
  std::size_t values = 0;
};

template<class T> void exact(const Vector<T>& actual, const Vector<T>& expected,
                             const char* label, Statistics& statistics) {
  if (actual.size() != expected.size()) throw std::runtime_error("size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || actual[i] != expected[i])
      throw std::runtime_error(std::string(label) + " mismatch at " + std::to_string(i));
    ++statistics.values;
  }
}

template<class T> void forward(const gdn::Config& config, std::size_t tokens,
                              const Vector<T>& parameters, const Vector<T>& input,
                              const T* initial_state, bool save_intermediates,
                              Vector<T>& output, Vector<T>& final_state) {
  const gdn::WorkspaceLayout layout(config, tokens, save_intermediates);
  const T poison = std::numeric_limits<T>::quiet_NaN();
  Vector<T> workspace(layout.total + 2, poison);
  workspace.front() = T(123.25); workspace.back() = T(-456.5);
  output.assign(tokens * config.dim, poison);
  final_state.assign(gdn::StateLayout(config).total, poison);
  for (int phase = 0; phase < gdn::forward_phases(); ++phase)
    for (std::size_t job = 0; job < gdn::forward_jobs(phase, config, tokens); ++job)
      gdn::forward_job(phase, job, config, tokens, parameters.data(), input.data(),
                       initial_state, workspace.data() + 1, output.data(),
                       final_state.data(), save_intermediates);
  if (workspace.front() != T(123.25) || workspace.back() != T(-456.5))
    throw std::runtime_error("workspace canary overwritten");
}

template<class T> void run_case(int convolution_size, std::size_t tokens,
                               bool zero_initial_state, Statistics& statistics) {
  const gdn::Config config{7, 3, 5, 6, 3, convolution_size, 1e-5};
  Vector<T> parameters(gdn::ParamLayout(config).total), input(tokens * config.dim);
  Vector<T> initial_state(gdn::StateLayout(config).total);
  for (std::size_t i = 0; i < parameters.size(); ++i)
    parameters[i] = T(0.2 * std::sin(double(i) + 0.3));
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = T(std::sin(double(i) + 0.5));
  for (std::size_t i = 0; i < initial_state.size(); ++i)
    initial_state[i] = zero_initial_state ? T(0) : T(0.1 * std::cos(double(i) + 0.7));
  const T* initial = zero_initial_state ? nullptr : initial_state.data();
  Vector<T> full_output, full_state, compact_output, compact_state;
  forward(config, tokens, parameters, input, initial, true, full_output, full_state);
  forward(config, tokens, parameters, input, initial, false, compact_output, compact_state);
  exact(compact_output, full_output, "compact output", statistics);
  exact(compact_state, full_state, "compact state", statistics);
  if (tokens > 0 && gdn::WorkspaceLayout(config, tokens, false).total >=
                        gdn::WorkspaceLayout(config, tokens, true).total)
    throw std::runtime_error("compact workspace did not shrink");

  // Unequal chunks exercise two-slot wraparound and chunks shorter than the
  // convolution history. Size one exercises the decode cache carry path.
  for (std::size_t chunk_size : std::array<std::size_t, 3>{1, 3, 19}) {
    Vector<T> assembled, state = initial_state;
    for (std::size_t start = 0; start < tokens; start += chunk_size) {
      const std::size_t count = std::min(chunk_size, tokens - start);
      Vector<T> chunk(input.begin() + start * config.dim,
                      input.begin() + (start + count) * config.dim);
      Vector<T> output, next_state;
      forward(config, count, parameters, chunk, state.data(), false, output, next_state);
      assembled.insert(assembled.end(), output.begin(), output.end());
      state.swap(next_state);
    }
    exact(assembled, full_output, "chunk/decode output", statistics);
    exact(state, full_state, "chunk/decode state", statistics);
  }
  ++statistics.cases;
}

template<class T> void run_type(Statistics& statistics) {
  for (int convolution_size : std::array<int, 3>{1, 2, 4})
    for (std::size_t tokens : std::array<std::size_t, 7>{0, 1, 2, 7, 33, 127, 1025})
      for (bool zero_initial_state : std::array<bool, 2>{false, true})
        run_case<T>(convolution_size, tokens, zero_initial_state, statistics);
}
}  // namespace

int main() {
  try {
    Statistics statistics;
    run_type<float>(statistics);
    run_type<double>(statistics);
    const gdn::Config representative{256, 4, 64, 96, 4, 4, 1e-5};
    std::cout << "PASS compact/full/chunk/decode exact cases=" << statistics.cases
              << " checked_values=" << statistics.values
              << " example_fp32_full_bytes=" << gdn::WorkspaceLayout(representative, 256, true).total * sizeof(float)
              << " example_fp32_compact_bytes=" << gdn::WorkspaceLayout(representative, 256, false).total * sizeof(float)
              << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL compact_forward_check: " << error.what() << '\n';
    return 1;
  }
}
