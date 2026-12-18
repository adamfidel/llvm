// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES-INTEL-DRIVER: lin: 40928

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// Tests that a graph_external wait on multiple events waits on all of them.
// The producer signals DecoyWaitEvent, then delays and uploads the operand,
// then signals TrueWaitEvent. A replay that only waits on DecoyWaitEvent reads
// the operand before the upload and copies a value other than 1.

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

constexpr size_t N = 1024;
constexpr int SpinCount = 5000;

void test(bool WaitOnDecoyFirst) {
  device Dev;
  context Ctx{Dev};

  queue Queue{Ctx, Dev, {property::queue::in_order{}}};
  queue Producer{Ctx, Dev, {property::queue::in_order{}}};

  event DecoyWaitEvent = exp_ext::make_event(Ctx);
  event TrueWaitEvent = exp_ext::make_event(Ctx);

  int *Data = malloc_device<int>(N, Dev, Ctx);
  int *Operand = malloc_device<int>(N, Dev, Ctx);
  std::vector<int> Ones(N, 1);
  Queue.fill(Operand, 0, N).wait();

  std::vector<event> WaitEvents{DecoyWaitEvent, TrueWaitEvent};
  if (!WaitOnDecoyFirst)
    std::swap(WaitEvents[0], WaitEvents[1]);

  exp_ext::command_graph Graph{
      Ctx, Dev, {exp_ext::property::graph::enable_native_recording{}}};
  Graph.begin_recording(Queue);
  exp_ext::enqueue_wait_events(Queue, WaitEvents,
                               exp_ext::properties{exp_ext::graph_external{}});
  Queue.memcpy(Data, Operand, N * sizeof(int));
  Graph.end_recording();
  auto ExecGraph = Graph.finalize();

  exp_ext::enqueue_signal_event(Producer, DecoyWaitEvent);
  Producer.parallel_for(range<1>{N}, [=](id<1> Idx) {
    volatile int *Elem = Operand + Idx;
    for (int K = 0; K < SpinCount; ++K)
      *Elem = *Elem + 1;
  });
  Producer.memcpy(Operand, Ones.data(), N * sizeof(int));
  exp_ext::enqueue_signal_event(Producer, TrueWaitEvent);

  Queue.ext_oneapi_graph(ExecGraph).wait();

  std::vector<int> HostData(N);
  Queue.memcpy(HostData.data(), Data, N * sizeof(int)).wait();
  for (size_t I = 0; I < N; ++I)
    assert(check_value(I, 1, HostData[I], "Data"));

  free(Data, Ctx);
  free(Operand, Ctx);
}

int main() {
  test(/*WaitOnDecoyFirst=*/true);
  test(/*WaitOnDecoyFirst=*/false);
  return 0;
}
