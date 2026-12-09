// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES: aspect-ext_oneapi_per_event_profiling
// REQUIRES: aspect-usm_host_allocations
// REQUIRES-INTEL-DRIVER: lin: 40734

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// A reusable event guards a critical section on Input and Data between eager
// copies on CopyQueue and a natively recorded graph. Each side enters by
// waiting on the event and leaves by signaling it: the graph with
// graph_external operations, CopyQueue with regular ones. Over 100 replays
// without host synchronization, the copy after replay i must read (i+1)(i+2)/2.
//
// Variants: profiling enabled on the event, and the graph reusing the event
// inside its section to fork a second queue in and join it back.

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

#include <string>

constexpr int NumIters = 100;
constexpr size_t N = 4 * 1024;
constexpr size_t Bytes = N * sizeof(int);

void test(bool WithTimestamp, bool WithForkJoin) {
  device Dev;
  context Ctx{Dev};

  queue GraphQueue{Ctx, Dev, {property::queue::in_order{}}};
  // Never takes part in the recording.
  queue CopyQueue{Ctx, Dev, {property::queue::in_order{}}};
  // Forked into the recording in fork-join mode.
  queue SideQueue{Ctx, Dev, {property::queue::in_order{}}};

  QueueStateVerifier verifier(GraphQueue, CopyQueue);

  exp_ext::properties External{exp_ext::graph_external{}};
  exp_ext::properties Profiling{exp_ext::enable_profiling{true}};
  // Grants exclusive access to Input and Data to CopyQueue or the graph.
  event Event = WithTimestamp ? exp_ext::make_event(Ctx, Profiling)
                              : exp_ext::make_event(Ctx);

  int *Input = malloc_device<int>(N, Dev, Ctx);
  int *Data = malloc_device<int>(N, Dev, Ctx);
  int *HostInputs = malloc_host<int>(N * NumIters, Ctx);
  int *Snapshot = malloc_host<int>(N * NumIters, Ctx);
  assert(Input && Data && HostInputs && Snapshot);
  GraphQueue.memset(Data, 0, Bytes).wait();
  for (int I = 0; I < NumIters; ++I)
    std::fill(HostInputs + I * N, HostInputs + (I + 1) * N, I + 1);
  std::memset(Snapshot, 0, Bytes * NumIters);

  exp_ext::command_graph Graph{
      Ctx, Dev, {exp_ext::property::graph::enable_native_recording{}}};

  verifier.verify(EXECUTING, EXECUTING);

  Graph.begin_recording(GraphQueue);
  verifier.verify(RECORDING, EXECUTING);

  exp_ext::enqueue_wait_event(GraphQueue, Event, External);
  // Compute the same result but use the external event normally
  // in between its usage as external wait and signal.
  if (WithForkJoin) {
    constexpr size_t Half = N / 2;
    // Fork
    exp_ext::enqueue_signal_event(GraphQueue, Event);
    exp_ext::enqueue_wait_event(SideQueue, Event);
    SideQueue.parallel_for(range<1>{N - Half}, [=](id<1> Idx) {
      Data[Half + Idx] += Input[Half + Idx];
    });
    GraphQueue.parallel_for(range<1>{Half},
                            [=](id<1> Idx) { Data[Idx] += Input[Idx]; });
    // Join
    exp_ext::enqueue_signal_event(SideQueue, Event);
    exp_ext::enqueue_wait_event(GraphQueue, Event);
  } else {
    GraphQueue.parallel_for(range<1>{N},
                            [=](id<1> Idx) { Data[Idx] += Input[Idx]; });
  }
  exp_ext::enqueue_signal_event(GraphQueue, Event, External);

  Graph.end_recording();
  verifier.verify(EXECUTING, EXECUTING);

  auto ExecutableGraph = Graph.finalize();

  // A wait on a reusable event binds to the most recent signal enqueued before
  // it, so the replay has to sit between CopyQueue's signal and CopyQueue's
  // wait: the graph's leading wait then consumes CopyQueue's signal, and
  // CopyQueue's wait consumes the graph's signal.
  for (int I = 0; I < NumIters; ++I) {
    CopyQueue.memcpy(Input, HostInputs + I * N, Bytes);
    exp_ext::enqueue_signal_event(CopyQueue, Event);

    GraphQueue.ext_oneapi_graph(ExecutableGraph);

    exp_ext::enqueue_wait_event(CopyQueue, Event);
    CopyQueue.memcpy(Snapshot + I * N, Data, Bytes);
  }

  CopyQueue.wait();
  GraphQueue.wait();

  for (int I = 0; I < NumIters; ++I) {
    const int Expected = (I + 1) * (I + 2) / 2;
    for (size_t J = 0; J < N; ++J) {
      assert(check_value(J, Expected, Snapshot[I * N + J],
                         "Snapshot after replay " + std::to_string(I + 1)));
    }
  }

  free(Input, Ctx);
  free(Data, Ctx);
  free(HostInputs, Ctx);
  free(Snapshot, Ctx);
}

int main() {
  for (bool WithTimeStamp : {false, true}) {
    for (bool WithForkJoin : {false, true}) {
      test(WithTimeStamp, WithForkJoin);
    }
  }
  return 0;
}
