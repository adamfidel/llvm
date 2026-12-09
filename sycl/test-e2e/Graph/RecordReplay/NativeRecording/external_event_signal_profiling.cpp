// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES: aspect-ext_oneapi_per_event_profiling
// REQUIRES-INTEL-DRIVER: lin: 40734

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// Tests that two external events signaled either side of a spin kernel in a
// native recording graph carry timestamps that stay in order across replays.

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

#include <algorithm>

constexpr int NumIters = 10;
constexpr int SpinCount = 10000;

int main() {
  queue Queue{property::queue::in_order{}};
  context Ctx = Queue.get_context();

  exp_ext::properties Profiling{exp_ext::enable_profiling{true}};
  exp_ext::properties External{exp_ext::graph_external{}};
  event Before = exp_ext::make_event(Ctx, Profiling);
  event After = exp_ext::make_event(Ctx, Profiling);

  int *Counter = malloc_device<int>(1, Queue);

  exp_ext::command_graph Graph{
      Queue, {exp_ext::property::graph::enable_native_recording{}}};
  Graph.begin_recording(Queue);
  exp_ext::enqueue_signal_event(Queue, Before, External);
  Queue.single_task([=] {
    volatile int *Elem = Counter;
    for (int K = 0; K < SpinCount; ++K)
      *Elem = *Elem + 1;
  });
  exp_ext::enqueue_signal_event(Queue, After, External);
  Graph.end_recording();
  auto ExecGraph = Graph.finalize();

  std::vector<uint64_t> Timestamps;
  for (int I = 0; I < NumIters; ++I) {
    Queue.ext_oneapi_graph(ExecGraph).wait();
    for (event *Event : {&Before, &After}) {
      Timestamps.push_back(
          Event->get_profiling_info<info::event_profiling::command_start>());
      Timestamps.push_back(
          Event->get_profiling_info<info::event_profiling::command_end>());
    }
  }
  assert(std::is_sorted(Timestamps.begin(), Timestamps.end()));

  free(Counter, Queue);
  return 0;
}
