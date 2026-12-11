// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES: aspect-usm_host_allocations
// REQUIRES-INTEL-DRIVER: lin: 40734

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// Test that an external signal recorded into a native recording graph is
// waitable outside the graph on both the host and device

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

constexpr int SpinCount = 1000;

void test(bool WaitOnDevice) {
  device Dev;
  context Ctx{Dev};

  queue Queue1{Ctx, Dev, {property::queue::in_order{}}};
  // The consumer never takes part in the recording.
  queue Queue2{Ctx, Dev, {property::queue::in_order{}}};

  QueueStateVerifier verifier(Queue1, Queue2);

  exp_ext::properties External{exp_ext::graph_external{}};
  event ExtEvent = exp_ext::make_event(Ctx);

  const size_t N = 1024;
  int *Data = malloc_device<int>(N, Dev, Ctx);
  int *Tail = malloc_device<int>(N, Dev, Ctx);

  exp_ext::command_graph Graph{
      Ctx, Dev, {exp_ext::property::graph::enable_native_recording{}}};

  verifier.verify(EXECUTING, EXECUTING);

  Graph.begin_recording(Queue1);
  verifier.verify(RECORDING, EXECUTING);

  // The kernel delays writing its result, so a copy on Queue2 which is not
  // ordered behind the signal reads stale data.
  Queue1.parallel_for(range<1>{N}, [=](id<1> Idx) {
    volatile int *Elem = Data + Idx;
    for (int K = 0; K < SpinCount; ++K)
      *Elem = *Elem + 1;
    *Elem = static_cast<int>(Idx) * 2;
  });

  exp_ext::enqueue_signal_event(Queue1, ExtEvent, External);

  Queue1.parallel_for(range<1>{N},
                      [=](id<1> Idx) { Tail[Idx] = Data[Idx] + 1; });

  Graph.end_recording();
  verifier.verify(EXECUTING, EXECUTING);

  auto ExecutableGraph = Graph.finalize();

  int *HostData = malloc_host<int>(N, Ctx);
  for (unsigned Iter = 0; Iter < Iterations; Iter++) {
    Queue2.fill(Data, 0, N);
    Queue2.fill(Tail, 0, N);
    Queue2.wait();

    event GraphEvent = Queue1.submit(
        [&](handler &CGH) { CGH.ext_oneapi_graph(ExecutableGraph); });

    // Deliberately not GraphEvent.wait(): the external event is the only thing
    // ordering the copy against the graph.
    if (WaitOnDevice) {
      exp_ext::enqueue_wait_event(Queue2, ExtEvent);
    } else {
      ExtEvent.wait();
      assert(info::event_command_status::complete ==
             ExtEvent.get_info<info::event::command_execution_status>());
    }

    Queue2.memcpy(HostData, Data, N * sizeof(int)).wait();
    for (size_t i = 0; i < N; i++) {
      assert(check_value(i, static_cast<int>(i) * 2, HostData[i], "HostData"));
    }

    GraphEvent.wait();
    Queue2.memcpy(HostData, Tail, N * sizeof(int)).wait();
    for (size_t i = 0; i < N; i++) {
      assert(
          check_value(i, static_cast<int>(i) * 2 + 1, HostData[i], "HostData"));
    }
  }

  // The event goes back to being an ordinary reusable event outside the graph.
  exp_ext::enqueue_signal_event(Queue1, ExtEvent);
  ExtEvent.wait();

  free(Data, Ctx);
  free(Tail, Ctx);
  free(HostData, Ctx);
}

int main() {
  test(/*WaitOnDevice=*/false);
  test(/*WaitOnDevice=*/true);

  return 0;
}
