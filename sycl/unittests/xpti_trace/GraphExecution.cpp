//==------ GraphExecution.cpp --- XPTI graph execution unit tests ----------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../Extensions/CommandGraph/NativeRecordingMock.hpp"

#include <detail/queue_impl.hpp>
#include <detail/xpti_registry.hpp>
#include <helpers/ScopedEnvVar.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include <gmock/gmock.h>

#include <set>

using ::testing::AllOf;
using ::testing::HasSubstr;
using namespace sycl;

XPTI_CALLBACK_API bool queryReceivedNotifications(uint16_t &TraceType,
                                                  std::string &Message);
XPTI_CALLBACK_API void resetReceivedNotifications();
XPTI_CALLBACK_API void addAnalyzedTraceType(uint16_t);
XPTI_CALLBACK_API void clearAnalyzedTraceTypes();

namespace {
using Notifications = std::vector<std::pair<uint16_t, std::string>>;

Notifications drainNotifications() {
  Notifications Result;
  uint16_t TraceType = 0;
  std::string Message;
  while (queryReceivedNotifications(TraceType, Message))
    Result.emplace_back(TraceType, Message);
  return Result;
}

std::string instanceOf(const std::string &Message) {
  return Message.substr(Message.find(";instance:"));
}

Notifications SeenInsideURCall;

ur_result_t captureInsideEnqueueGraph(void *) {
  SeenInsideURCall = drainNotifications();
  return UR_RESULT_SUCCESS;
}

ur_result_t failEnqueueGraph(void *) { return UR_RESULT_ERROR_UNKNOWN; }

// XPTI reads its environment when the first SYCL object is created, and
// NativeRecordingTest creates a queue in its constructor. This has to be a base
// class listed before it.
struct XPTIEnvironment {
  XPTIEnvironment() {
    xptiForceSetTraceEnabled(true);
    xptiTraceTryToEnable();
  }
  ~XPTIEnvironment() { xptiForceSetTraceEnabled(false); }

  unittest::ScopedEnvVar PathToXPTIFW{"XPTI_FRAMEWORK_DISPATCHER",
                                      "libxptifw.so", [] {}};
  unittest::ScopedEnvVar XPTISubscriber{"XPTI_SUBSCRIBERS",
                                        "libxptitest_subscriber.so", [] {}};
};
} // namespace

class GraphExecutionXPTI : private XPTIEnvironment, public NativeRecordingTest {
protected:
  void TearDown() override {
    clearAnalyzedTraceTypes();
    resetReceivedNotifications();
    SeenInsideURCall.clear();
  }

  // Recording and finalizing happen before the subscriber listens.
  ExecutableGraph makeExecutableGraph() {
    ModifiableGraph Graph = makeGraph();
    Graph.begin_recording(Queue);
    Queue.submit([&](handler &CGH) { CGH.single_task<TestKernel>([] {}); });
    Graph.end_recording(Queue);
    ExecutableGraph ExecGraph = Graph.finalize();

    clearAnalyzedTraceTypes();
    resetReceivedNotifications();
    addAnalyzedTraceType(xpti::trace_node_create);
    addAnalyzedTraceType(xpti::trace_task_begin);
    addAnalyzedTraceType(xpti::trace_task_end);
    return ExecGraph;
  }

  static auto taskMessage(const std::string &Type, const queue &Q, int Line) {
    std::string QueueID =
        std::to_string(sycl::detail::getSyclObjImpl(Q)->getQueueID());
    return AllOf(
        HasSubstr(Type + ":queue_id:" + QueueID + ";name:graph_execution;"),
        HasSubstr("GraphExecution.cpp:" + std::to_string(Line) + ";"));
  }
};

TEST_F(GraphExecutionXPTI, OnePairPerExecutionEnclosingURCall) {
  ExecutableGraph ExecGraph = makeExecutableGraph();
  queue OtherQueue{Queue.get_context(), Dev, sycl::property::queue::in_order{}};
  mock::getCallbacks().set_after_callback("urEnqueueGraphExp",
                                          &captureInsideEnqueueGraph);

  std::set<std::string> Instances;
  auto Check = [&](const queue &Q, int Line) {
    SCOPED_TRACE(Line);
    ASSERT_EQ(SeenInsideURCall.size(), 2u);
    // The subscriber reports a node only if it has kernel_name metadata.
    auto [NodeType, Node] = SeenInsideURCall[0];
    EXPECT_EQ(NodeType, xpti::trace_node_create);
    EXPECT_EQ(Node, "command_group_nodegraph_execution;queue_id:" +
                        std::to_string(
                            sycl::detail::getSyclObjImpl(Q)->getQueueID()) +
                        ";");
    auto [BeginType, Begin] = SeenInsideURCall[1];
    EXPECT_EQ(BeginType, xpti::trace_task_begin);
    EXPECT_THAT(Begin, taskMessage("task_begin", Q, Line));

    Notifications After = drainNotifications();
    ASSERT_EQ(After.size(), 1u);
    auto [EndType, End] = After[0];
    EXPECT_EQ(EndType, xpti::trace_task_end);
    EXPECT_THAT(End, taskMessage("task_end", Q, Line));

    EXPECT_EQ(instanceOf(Begin), instanceOf(End));
    EXPECT_TRUE(Instances.insert(instanceOf(Begin)).second);
    SeenInsideURCall.clear();
  };

  // clang-format off
  Queue.ext_oneapi_graph(ExecGraph); int Line = __LINE__;
  Check(Queue, Line);
  Queue.submit([&](handler &CGH) { CGH.ext_oneapi_graph(ExecGraph); }); Line = __LINE__;
  Check(Queue, Line);
  ext::oneapi::experimental::execute_graph(Queue, ExecGraph); Line = __LINE__;
  Check(Queue, Line);
  OtherQueue.ext_oneapi_graph(ExecGraph); Line = __LINE__;
  Check(OtherQueue, Line);
  // clang-format on
}

TEST_F(GraphExecutionXPTI, TaskEndSentWhenEnqueueFails) {
  ExecutableGraph ExecGraph = makeExecutableGraph();
  mock::getCallbacks().set_after_callback("urEnqueueGraphExp",
                                          &failEnqueueGraph);

  EXPECT_THROW(Queue.ext_oneapi_graph(ExecGraph), sycl::exception);

  Notifications Received = drainNotifications();
  ASSERT_EQ(Received.size(), 3u);
  EXPECT_EQ(Received[0].first, xpti::trace_node_create);
  EXPECT_EQ(Received[1].first, xpti::trace_task_begin);
  EXPECT_EQ(Received[2].first, xpti::trace_task_end);
}
