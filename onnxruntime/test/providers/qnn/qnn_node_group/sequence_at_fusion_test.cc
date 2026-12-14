// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <filesystem>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "test/providers/qnn/qnn_node_group/qnn_graph_checker.h"
#include "test/providers/qnn/qnn_node_group/sequence_test_utils.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// ---------------------------------------------------------------------------
// Helpers: build SequenceConstruct -> SequenceAt ONNX sub-graphs.
// ---------------------------------------------------------------------------

// Float32 element tensors, static or dynamic int32/int64 position.
template <typename PosType>
static GetTestModelFn BuildSequenceAtTestCase(
    const std::vector<int64_t>& elem_shape,
    int num_elements,          // N, the sequence length
    bool is_dynamic_pos,       // true => position is a graph input
    PosType static_pos_value,  // used when is_dynamic_pos == false
    bool use_heterogeneous_shapes = false) {
  return [=](ModelTestBuilder& builder) -> void {
    std::vector<std::string> elem_names;
    for (int i = 0; i < num_elements; ++i) {
      const std::string name = "elem_" + std::to_string(i);
      std::vector<int64_t> shape_i = elem_shape;
      if (use_heterogeneous_shapes && i > 0) {
        shape_i[0] += 1;
      }
      std::vector<float> values(static_cast<size_t>(SizeFromDims(shape_i)));
      std::iota(values.begin(), values.end(), static_cast<float>(10 * i));
      auto input_def = TestInputDef<float>(shape_i, /*is_initializer=*/false, values);
      MakeTestInput(builder, name, input_def);
      elem_names.push_back(name);
    }

    builder.AddNode("seq_construct", "SequenceConstruct", elem_names, {"sequence"});

    std::string pos_name = "position";
    if (is_dynamic_pos) {
      builder.MakeInput<PosType>(pos_name, {}, std::vector<PosType>{static_pos_value});
    } else {
      builder.MakeScalarInitializer<PosType>(pos_name, static_pos_value);
    }

    builder.MakeOutput<float>("output", elem_shape);
    builder.AddNode("seq_at", "SequenceAt", {"sequence", pos_name}, {"output"});
  };
}

// Float16 element tensors, static int64 position.
static GetTestModelFn BuildSequenceAtFloat16TestCase(
    const std::vector<int64_t>& elem_shape,
    int num_elements,
    int64_t static_pos_value) {
  return [=](ModelTestBuilder& builder) -> void {
    std::vector<std::string> elem_names;
    // Build FP32 input defs and convert to FP16.
    for (int i = 0; i < num_elements; ++i) {
      const std::string name = "elem_" + std::to_string(i);
      auto fp32_def = TestInputDef<float>(elem_shape, /*is_initializer=*/false, -1.0f, 1.0f);
      auto fp16_def = ConvertToFP16InputDef(fp32_def);
      MakeTestInput(builder, name, fp16_def);
      elem_names.push_back(name);
    }

    builder.AddNode("seq_construct", "SequenceConstruct", elem_names, {"sequence"});
    builder.MakeScalarInitializer<int64_t>("position", static_pos_value);
    builder.MakeOutput<Ort::Float16_t>("output", elem_shape);
    builder.AddNode("seq_at", "SequenceAt", {"sequence", "position"}, {"output"});
  };
}

// ---------------------------------------------------------------------------
// Provider options shared across all HTP tests
// ---------------------------------------------------------------------------

static ProviderOptions GetHTPProviderOptions() {
  ProviderOptions opts;
  opts["backend_type"] = "htp";
  opts["offload_graph_io_quantization"] = "0";
#if defined(__linux__) && !defined(__aarch64__)
  opts["soc_model"] = std::to_string(QNN_SOC_MODEL_SM8850);
#endif
  return opts;
}

enum class PositionSource { Input,
                            Constant,
                            Computed,
                            OverridableInitializer };

template <typename PosType>
static void CheckSequenceAtPositions(const ProviderOptions& options, PositionSource source) {
  std::vector<PosType> positions{-3, -1, 0, 2, -4, 3,
                                 std::numeric_limits<PosType>::min(), std::numeric_limits<PosType>::max()};
  if constexpr (std::is_same_v<PosType, int64_t>) {
    positions.push_back((int64_t{1} << 32) + 1);
  }
  for (const auto position : positions) {
    SCOPED_TRACE(position);
    const bool valid = position >= -3 && position < 3;
    if (source == PositionSource::Constant && valid) continue;
    auto build_fn = [=](ModelTestBuilder& builder) {
      BuildSequenceAtTestCase<PosType>({2, 3}, 3, source != PositionSource::Constant, position)(builder);
      if (source == PositionSource::OverridableInitializer) {
        builder.MakeScalarInitializer<PosType>("position", 0);
      } else if (source == PositionSource::Computed) {
        builder.MakeScalarInitializer<PosType>("offset", 0);
        builder.AddNode("position_add", "Add", {"position", "offset"}, {"computed_position"});
        builder.graph_->mutable_node(1)->set_input(1, "computed_position");
        builder.graph_->mutable_node()->SwapElements(0, 2);
        builder.graph_->mutable_node()->SwapElements(1, 2);
      }
    };
    const auto assignment = source == PositionSource::Computed
                                ? std::optional<ExpectedEPNodeAssignment>{}
                                : std::optional{ExpectedEPNodeAssignment::None};
    WithSequenceSession(build_fn, options, assignment,
                        [=](Ort::Session& session, const std::vector<const char*>& names,
                            std::vector<Ort::Value>& inputs, const std::vector<const char*>& outputs) {
                          size_t sequence_nodes = 0;
                          for (const auto& subgraph : session.GetEpGraphAssignmentInfo()) {
                            for (const auto& node : subgraph.GetNodes()) {
                              if (node.GetName() == "seq_construct" || node.GetName() == "seq_at") {
                                EXPECT_EQ(subgraph.GetEpName(), kCpuExecutionProvider);
                                ++sequence_nodes;
                              }
                            }
                          }
                          ASSERT_EQ(sequence_nodes, 2u);
                          std::vector<Ort::Value> values;
                          if (!valid) {
                            try {
                              values = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(),
                                                   outputs.data(), outputs.size());
                              FAIL() << "Invalid position was accepted at Run: " << position;
                            } catch (const Ort::Exception& ex) {
                              EXPECT_NE(std::string(ex.what()).find("Invalid sequence index"), std::string::npos) << ex.what();
                            }
                            return;
                          }
                          ASSERT_NO_THROW(values = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(),
                                                               outputs.data(), outputs.size()));
                          ASSERT_EQ(values.size(), 1u);
                          ASSERT_TRUE(values[0].IsTensor());
                          const auto info = values[0].GetTensorTypeAndShapeInfo();
                          ASSERT_EQ(info.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                          EXPECT_EQ(info.GetShape(), (std::vector<int64_t>{2, 3}));
                          ASSERT_EQ(info.GetElementCount(), 6u);
                          const int selected = static_cast<int>(position < 0 ? position + 3 : position);
                          for (size_t i = 0; i < 6; ++i) {
                            EXPECT_FLOAT_EQ(values[0].GetTensorData<float>()[i], static_cast<float>(10 * selected + i));
                          }
                        });
  }
}

template <typename PosType>
static void CheckSequenceAtStaticBoundaries(const ProviderOptions& options) {
  for (const PosType position : {PosType{-3}, PosType{-1}, PosType{0}, PosType{2}}) {
    SCOPED_TRACE(position);
    RunQnnModelTest(BuildSequenceAtTestCase<PosType>({2, 3}, 3, false, position), options, 11,
                    EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});
  }
}

// ---------------------------------------------------------------------------
// HTP-only fusion tests
// ---------------------------------------------------------------------------

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

// Basic positive index: N=3 tensors of shape [3,4], select index 1.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_PositiveIndex) {
  const std::filesystem::path json_dir = "SequenceAtFusion_PositiveIndex";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtTestCase<int64_t>({3, 4}, /*N=*/3, /*dynamic=*/false, /*pos=*/1LL),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 4);  // 3 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 1);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

// Negative index: N=3, position=-1 selects the last element.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_NegativeIndex) {
  const std::filesystem::path json_dir = "SequenceAtFusion_NegativeIndex";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtTestCase<int64_t>({3, 4}, /*N=*/3, /*dynamic=*/false, /*pos=*/-1LL),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 4);  // 3 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 1);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

// First boundary index with int32 position: N=4, position=0.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_FirstIndex_Int32) {
  const std::filesystem::path json_dir = "SequenceAtFusion_FirstIndex_Int32";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtTestCase<int32_t>({2, 5}, /*N=*/4, /*dynamic=*/false, /*pos=*/0),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 5);  // 4 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 1);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

// Last boundary index with int32 position: N=4, position=3.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_LastIndex_Int32) {
  const std::filesystem::path json_dir = "SequenceAtFusion_LastIndex_Int32";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtTestCase<int32_t>({2, 5}, /*N=*/4, /*dynamic=*/false, /*pos=*/3),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 5);  // 4 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 1);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_DynamicPosition_Int32) {
  CheckSequenceAtPositions<int32_t>(GetHTPProviderOptions(), PositionSource::Input);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_DynamicPosition_Int64) {
  CheckSequenceAtPositions<int64_t>(GetHTPProviderOptions(), PositionSource::Input);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_StaticBoundaries) {
  CheckSequenceAtStaticBoundaries<int32_t>(GetHTPProviderOptions());
  CheckSequenceAtStaticBoundaries<int64_t>(GetHTPProviderOptions());
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_StaticInvalidPositions) {
  CheckSequenceAtPositions<int32_t>(GetHTPProviderOptions(), PositionSource::Constant);
  CheckSequenceAtPositions<int64_t>(GetHTPProviderOptions(), PositionSource::Constant);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_OverridableInitializer) {
  CheckSequenceAtPositions<int64_t>(GetHTPProviderOptions(), PositionSource::OverridableInitializer);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_ComputedPosition) {
  CheckSequenceAtPositions<int32_t>(GetHTPProviderOptions(), PositionSource::Computed);
}

// Float16 element tensors: N=2, shape [4], position=0.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_Float16Elements) {
  const std::filesystem::path json_dir = "SequenceAtFusion_Float16Elements";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtFloat16TestCase({4}, /*N=*/2, /*pos=*/0LL),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 3);  // 2 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 1);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

// N=1 edge case: single-element sequence, position=0.
TEST_F(QnnHTPBackendTests, SequenceAtFusion_SingleElementSequence) {
  const std::filesystem::path json_dir = "SequenceAtFusion_SingleElementSequence";
  std::filesystem::remove_all(json_dir);
  ASSERT_TRUE(std::filesystem::create_directory(json_dir));
  auto cleanup = gsl::finally([&json_dir]() { std::filesystem::remove_all(json_dir); });

  ProviderOptions opts = GetHTPProviderOptions();
  opts["dump_json_qnn_graph"] = "1";
  opts["json_qnn_graph_dir"] = json_dir.string();

  RunQnnModelTest(
      BuildSequenceAtTestCase<int32_t>({2, 2}, /*N=*/1, /*dynamic=*/false, /*pos=*/0),
      opts,
      /*opset=*/11,
      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});

  if (::testing::Test::IsSkipped()) return;
  AssertOpInQnnGraph(json_dir, "Reshape", 2);  // 1 element + 1 output
  AssertOpInQnnGraph(json_dir, "Concat", 0);
  AssertOpInQnnGraph(json_dir, "Gather", 1);
}

TEST_F(QnnHTPBackendTests, SequenceAtFusion_ElementFromUpstreamOp) {
  auto build_fn = [](ModelTestBuilder& builder) {
    builder.MakeInput<float>("raw", {2, 3}, {-1.0f, 1.0f, 2.0f, -3.0f, 4.0f, 5.0f});
    builder.MakeInput<float>("elem_1", {2, 3}, {10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f});
    builder.AddNode("relu", "Relu", {"raw"}, {"elem_0"});
    builder.AddNode("seq_construct", "SequenceConstruct", {"elem_0", "elem_1"}, {"sequence"});
    builder.MakeScalarInitializer<int64_t>("position", 0);
    builder.MakeOutput<float>("output", {2, 3});
    builder.AddNode("seq_at", "SequenceAt", {"sequence", "position"}, {"output"});
  };
  RunQnnModelTest(build_fn, GetHTPProviderOptions(), 11,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-4f)});
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

TEST_F(QnnCPUBackendTests, SequenceAtFusion_DynamicPosition_Int32) {
  CheckSequenceAtPositions<int32_t>({{"backend_type", "cpu"}}, PositionSource::Input);
}

TEST_F(QnnCPUBackendTests, SequenceAtFusion_DynamicPosition_Int64) {
  CheckSequenceAtPositions<int64_t>({{"backend_type", "cpu"}}, PositionSource::Input);
}

TEST_F(QnnCPUBackendTests, SequenceAtFusion_StaticInvalidPositions) {
  CheckSequenceAtPositions<int32_t>({{"backend_type", "cpu"}}, PositionSource::Constant);
  CheckSequenceAtPositions<int64_t>({{"backend_type", "cpu"}}, PositionSource::Constant);
}

TEST_F(QnnCPUBackendTests, SequenceAtFusion_OverridableInitializer) {
  CheckSequenceAtPositions<int64_t>({{"backend_type", "cpu"}}, PositionSource::OverridableInitializer);
}

TEST_F(QnnCPUBackendTests, SequenceAtFusion_ComputedPosition) {
  CheckSequenceAtPositions<int32_t>({{"backend_type", "cpu"}}, PositionSource::Computed);
}

// ---------------------------------------------------------------------------
// CPU fallback test (no architecture guard — runs on all platforms)
//
// A SequenceAt node fed by a SequenceConstruct whose element tensors have
// *heterogeneous* shapes must NOT be assigned to QNN EP.  ORT must fall it
// back to CPU EP.
// ---------------------------------------------------------------------------

TEST_F(QnnCPUBackendTests, SequenceAtFusion_CpuFallback_HeterogeneousShapes) {
  ProviderOptions opts;
  opts["backend_type"] = "cpu";

  // Two elements: [2,3] and [3,3] — different shapes → fusion must be declined.
  auto build_fn = [](ModelTestBuilder& builder) -> void {
    auto input0_def = TestInputDef<float>({2, 3}, /*is_initializer=*/false, -1.0f, 1.0f);
    MakeTestInput(builder, "elem_0", input0_def);
    // Deliberately different shape for elem_1.
    auto input1_def = TestInputDef<float>({3, 3}, /*is_initializer=*/false, -1.0f, 1.0f);
    MakeTestInput(builder, "elem_1", input1_def);

    builder.AddNode("seq_construct", "SequenceConstruct", {"elem_0", "elem_1"}, {"sequence"});
    builder.MakeScalarInitializer<int64_t>("position", 0LL);
    builder.MakeOutput<float>("output", std::vector<int64_t>{2, 3});
    builder.AddNode("seq_at", "SequenceAt", {"sequence", "position"}, {"output"});
  };

  // The QNN EP does not support SequenceAt without the fusion (no standalone
  // SequenceAt op builder). With heterogeneous shapes the fusion is rejected,
  // so ExpectedEPNodeAssignment::None verifies the node falls back to CPU EP.
  RunQnnModelTest(build_fn, opts, /*opset=*/11,
                  EPVerificationParams{ExpectedEPNodeAssignment::None});
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
