// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES: aspect-usm_host_allocations
// REQUIRES-INTEL-DRIVER: lin: 40928

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// A reusable event guards a critical section on Input and Data between eager
// copies and a natively recorded graph, which waits on and signals it with
// graph_external operations. Over 100 replays without host synchronization, the
// snapshot after replay i must read (i+1)(i+2)/2. Variant: the graph reuses the
// event to fork a second queue in and join it back.

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

#include <string>

constexpr int NumIters = 100;
constexpr size_t N = 4 * 1024;
constexpr size_t Bytes = N * sizeof(int);
constexpr int SpinCount = 1000;

void test(bool WithForkJoin) {
  device Dev;
  context Ctx{Dev};

  queue GraphQueue{Ctx, Dev, {property::queue::in_order{}}};
  // Never takes part in the recording.
  queue CopyQueue{Ctx, Dev, {property::queue::in_order{}}};
  // Never signals the event.
  queue SnapshotQueue{Ctx, Dev, {property::queue::in_order{}}};
  // Forked into the recording in fork-join mode.
  queue SideQueue{Ctx, Dev, {property::queue::in_order{}}};

  QueueStateVerifier verifier(GraphQueue, CopyQueue);

  exp_ext::properties External{exp_ext::graph_external{}};
  // Grants exclusive access to Input and Data to CopyQueue, SnapshotQueue, or
  // the graph.
  event Event = exp_ext::make_event(Ctx);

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

  // Delays the actual write so an unordered snapshot reads incorrect data.
  auto AddInput = [&](queue &Q, size_t Offset, size_t Count) {
    Q.parallel_for(range<1>{Count}, [=](id<1> Idx) {
      volatile int *Elem = Data + Offset + Idx;
      const int Sum = *Elem + Input[Offset + Idx];
      for (int K = 0; K < SpinCount; ++K)
        *Elem = *Elem + 1;
      *Elem = Sum;
    });
  };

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
    AddInput(SideQueue, Half, N - Half);
    AddInput(GraphQueue, 0, Half);
    // Join
    exp_ext::enqueue_signal_event(SideQueue, Event);
    exp_ext::enqueue_wait_event(GraphQueue, Event);
  } else {
    AddInput(GraphQueue, 0, N);
  }
  exp_ext::enqueue_signal_event(GraphQueue, Event, External);

  Graph.end_recording();
  verifier.verify(EXECUTING, EXECUTING);

  auto ExecutableGraph = Graph.finalize();

  // Each wait binds to the most recent signal: the graph's wait to CopyQueue's,
  // the snapshot copy to the graph's. CopyQueue's copy waits on the previous
  // snapshot. CopyQueue and SnapshotQueue are separate queues due to a driver
  // bug in in-order queue event handling.
  event SnapshotDone;
  for (int I = 0; I < NumIters; ++I) {
    if (I > 0)
      exp_ext::enqueue_wait_event(CopyQueue, SnapshotDone);
    CopyQueue.memcpy(Input, HostInputs + I * N, Bytes);
    exp_ext::enqueue_signal_event(CopyQueue, Event);

    GraphQueue.ext_oneapi_graph(ExecutableGraph);

    SnapshotDone = SnapshotQueue.memcpy(Snapshot + I * N, Data, Bytes, Event);
  }

  SnapshotQueue.wait();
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
  test(/*WithForkJoin=*/false);
  test(/*WithForkJoin=*/true);
  return 0;
}
