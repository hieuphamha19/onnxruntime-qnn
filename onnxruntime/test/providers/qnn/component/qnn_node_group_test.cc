// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.h"
#include "core/providers/qnn/runtime/interfaces/graph_emitter_interface.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

// Shared infrastructure for node-group tests. Each test or derived fixture
// supplies its own graph, model settings, and backend callbacks.
class QnnUnit_NodeGroupTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    api_guard_ = std::make_unique<OrtGlobalApiOverride>(&ctx_.stub_ort_api);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
  }

  // These dependencies outlive graph/model objects owned by derived fixtures.
  OrtApiStubContext ctx_;
  std::unique_ptr<OrtGlobalApiOverride> api_guard_;
  Ort::Logger logger_{MakeNullLogger()};
  std::unique_ptr<StubBackendManager> backend_;
};

constexpr std::array<int64_t, 6> kTransposePerm{0, 1, 2, 4, 3, 5};

struct TransposeValidationMetadata {
  std::string param_name;
  std::vector<uint32_t> param_dims;
  std::vector<uint32_t> perm;
  std::vector<uint32_t> output_dims;
};

struct FusionValidationState {
  bool reject_transpose = false;
  bool reject_first_transpose = false;
  std::vector<std::string> op_types;
  std::vector<uint32_t> transpose_perm;
  std::vector<TransposeValidationMetadata> transposes;
};

FusionValidationState fusion_validation_state;

Qnn_ErrorHandle_t ValidateFusionOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  auto& state = fusion_validation_state;
  state.op_types.emplace_back(op_config.v1.typeName);
  if (state.op_types.back() == QNN_OP_TRANSPOSE) {
    EXPECT_EQ(op_config.v1.numOfParams, 1u);
    if (op_config.v1.numOfParams != 1) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& param = op_config.v1.params[0];
    EXPECT_EQ(param.paramType, QNN_PARAMTYPE_TENSOR);
    if (param.paramType != QNN_PARAMTYPE_TENSOR) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& buffer = qnn::GetQnnTensorClientBuf(param.tensorParam);
    EXPECT_NE(buffer.data, nullptr);
    EXPECT_EQ(buffer.dataSize % sizeof(uint32_t), 0u);
    if (buffer.data == nullptr || buffer.dataSize % sizeof(uint32_t) != 0) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    state.transpose_perm.resize(buffer.dataSize / sizeof(uint32_t));
    std::memcpy(state.transpose_perm.data(), buffer.data, buffer.dataSize);
    EXPECT_EQ(op_config.v1.numOfOutputs, 1u);
    if (op_config.v1.numOfOutputs != 1) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
    const auto& output = op_config.v1.outputTensors[0];
    const auto* param_dims = qnn::GetQnnTensorDims(param.tensorParam);
    const auto* output_dims = qnn::GetQnnTensorDims(output);
    state.transposes.push_back({qnn::GetQnnTensorName(param.tensorParam),
                                {param_dims, param_dims + qnn::GetQnnTensorRank(param.tensorParam)},
                                state.transpose_perm,
                                {output_dims, output_dims + qnn::GetQnnTensorRank(output)}});
    if (state.reject_transpose || (state.reject_first_transpose && state.transposes.size() == 1)) {
      return static_cast<Qnn_ErrorHandle_t>(1);
    }
  }
  return QNN_SUCCESS;
}

struct FusionValidationCase {
  bool reject_on_backend;
  bool reject_on_affinity;
  const char* name;
  bool accept_later_candidate = false;
};

class QnnUnit_NodeGroupFusionValidationTest : public QnnUnit_NodeGroupTest,
                                              public ::testing::WithParamInterface<FusionValidationCase> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      const auto& name = reinterpret_cast<const FakeValueInfo*>(vi)->name;
      *out = name == "shape1" || name == "shape2";
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    // This graph has one attribute: the rank-6 transpose permutation.
    ctx_.stub_ort_api.ReadOpAttr = [](const OrtOpAttr*, OrtOpAttrType type, void* buffer,
                                      size_t buffer_size, size_t* out_size) noexcept -> OrtStatus* {
      if (type != OrtOpAttrType::ORT_OP_ATTR_INTS) {
        return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Expected an integer-array attribute");
      }
      *out_size = sizeof(kTransposePerm);
      if (buffer != nullptr) {
        if (buffer_size < *out_size) {
          return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Attribute buffer is too small");
        }
        std::memcpy(buffer, kTransposePerm.data(), *out_size);
      }
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateFusionOp;
    fusion_validation_state = {};

    perm_attr_.name = "perm";
    perm_attr_.type = OrtOpAttrType::ORT_OP_ATTR_INTS;
    x_.consumers = {&graph_.nodes[0]};
    r1_.producer = &graph_.nodes[0];
    r1_.consumers = {&graph_.nodes[1]};
    t_.producer = &graph_.nodes[1];
    t_.consumers = {&graph_.nodes[2]};
    y_.producer = &graph_.nodes[2];

    inputs_.names = {"x"};
    inputs_.indices = {{"x", 0}};
    outputs_.names = {"y"};
    outputs_.indices = {{"y", 0}};
  }

  // Called after each test configures its graph, validation failures, and affinity.
  void InitializeFusionModel() {
    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
        "preexisting", QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32,
        qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{1})));
  }

  void CheckStandaloneTransposeRegistrations() {
    // Normal Transpose construction must register the original rank-6 tensors
    // and permutation under the names used by the rejected rank-5 fusion.
    ASSERT_TRUE(groups_[1]->AddToModelBuilder(*wrapper_, logger_).IsOK());
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));
    qnn::QnnParamWrapper perm_key(1, "transpose", QNN_OP_TRANSPOSE_PARAM_PERM,
                                  std::vector<uint32_t>{6}, std::vector<uint32_t>{0, 1, 2, 4, 3, 5});
    fusion_validation_state.reject_transpose = false;
    ASSERT_TRUE(wrapper_->CreateQnnNode("check_fallback", QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_TRANSPOSE,
                                        {"r1"}, {"t"}, {perm_key.GetParamTensorName()}, /*do_op_validation=*/true));
    EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{0, 1, 2, 4, 3, 5}));
  }

  // Rank6ToRank5Fusion drops the leading unit dimension from r1 and t.
  // The shape/permutation deliberately do not match SpaceToDepth or ChannelShuffle.
  FakeValueInfo x_{"x", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3, 4, 5, 6}};
  FakeValueInfo r1_{"r1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, 3, 4, 5, 6}};
  FakeValueInfo t_{"t", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, 3, 5, 4, 6}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3, 5, 4, 6}};
  FakeValueInfo shape1_{"shape1", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {6}};
  FakeValueInfo shape2_{"shape2", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {5}};
  FakeOpAttr perm_attr_;
  FakeGraph graph_{{
                       {"reshape1", "Reshape", "", 13, {&x_, &shape1_}, {&r1_}, {}, 0},
                       {"transpose", "Transpose", "", 13, {&r1_}, {&t_}, {{"perm", &perm_attr_}}, 1},
                       {"reshape2", "Reshape", "", 13, {&t_, &shape2_}, {&y_}, {}, 2},
                   },
                   {&x_},
                   {&y_},
                   {&shape1_, &shape2_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

TEST_P(QnnUnit_NodeGroupFusionValidationTest, GetQnnNodeGroups_ValidationRegistrationsFollowAcceptance) {
  const auto& test_case = GetParam();
  fusion_validation_state.reject_transpose = test_case.reject_on_backend;
  fusion_validation_state.reject_first_transpose = test_case.accept_later_candidate;
  if (test_case.reject_on_affinity) {
    settings_.op_affinity.SeedDefaultIfAbsent("Transpose", qnn::QnnBackendType::CPU);
  }
  if (test_case.accept_later_candidate) {
    // Moving the unit dimension makes ReshapeTransposeFusion a later match.
    x_.shape = {2, 1, 3, 4, 5, 6};
    // Rank6ToRank5Fusion keys its perm by node name; ReshapeTransposeFusion
    // keys it by output name. Use "t" for both so their parameter names collide.
    graph_.nodes[1].name = "t";
  }
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  ASSERT_TRUE(qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_).IsOK());
  EXPECT_TRUE(wrapper_->IsQnnTensorWrapperExist("preexisting"));

  if (test_case.accept_later_candidate) {
    // Both candidates start at reshape1 in the same TryQnnFusions invocation.
    EXPECT_EQ(fusion_validation_state.op_types,
              (std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE, QNN_OP_TRANSPOSE}));
    ASSERT_EQ(groups_.size(), 2u);
    EXPECT_EQ(groups_[0]->Type(), "ReshapeTransposeFusion");
    ASSERT_EQ(groups_[0]->GetNodeUnits().size(), 2u);
    EXPECT_EQ(groups_[0]->GetNodeUnits()[0], node_units_[0].get());
    EXPECT_EQ(groups_[0]->GetNodeUnits()[1], node_units_[1].get());
    EXPECT_EQ(groups_[1]->Type(), "OrtNodeUnit");
    EXPECT_EQ(groups_[1]->GetTargetNodeUnit(), node_units_[2].get());

    qnn::QnnParamWrapper perm_key(1, "t", QNN_OP_TRANSPOSE_PARAM_PERM,
                                  std::vector<uint32_t>{6}, std::vector<uint32_t>{1, 0, 2, 4, 3, 5});
    ASSERT_EQ(fusion_validation_state.transposes.size(), 2u);
    const auto& rejected = fusion_validation_state.transposes[0];
    const auto& accepted = fusion_validation_state.transposes[1];
    EXPECT_EQ(rejected.param_name, perm_key.GetParamTensorName());
    EXPECT_EQ(accepted.param_name, rejected.param_name);
    EXPECT_EQ(rejected.param_dims, (std::vector<uint32_t>{5}));
    EXPECT_EQ(accepted.param_dims, (std::vector<uint32_t>{6}));
    EXPECT_EQ(rejected.perm, (std::vector<uint32_t>{0, 1, 3, 2, 4}));
    EXPECT_EQ(accepted.perm, (std::vector<uint32_t>{1, 0, 2, 4, 3, 5}));
    EXPECT_EQ(rejected.output_dims, (std::vector<uint32_t>{2, 3, 5, 4, 6}));
    EXPECT_EQ(accepted.output_dims, (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));

    // Only the accepted candidate's x/t tensors and the preexisting tensor remain.
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 3u);
    EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("r1"));
    EXPECT_FALSE(wrapper_->IsQnnTensorWrapperExist("y"));
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("x"));
    ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("t"));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("x").GetTensorDims(), (std::vector<uint32_t>{2, 1, 3, 4, 5, 6}));
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("t").GetTensorDims(), (std::vector<uint32_t>{1, 2, 3, 5, 4, 6}));

    // Read the committed parameter through node validation after dispatch returns.
    ASSERT_TRUE(wrapper_->CreateQnnNode("check_accepted", QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_TRANSPOSE,
                                        {"x"}, {"t"}, {perm_key.GetParamTensorName()}, /*do_op_validation=*/true));
    EXPECT_EQ(fusion_validation_state.transposes.back().param_dims, (std::vector<uint32_t>{6}));
    EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{1, 0, 2, 4, 3, 5}));
    return;
  }

  const std::vector<std::string> expected_ops = test_case.reject_on_backend
                                                    ? std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE}
                                                    : std::vector<std::string>{QNN_OP_RESHAPE, QNN_OP_TRANSPOSE, QNN_OP_RESHAPE};
  EXPECT_EQ(fusion_validation_state.op_types, expected_ops);
  EXPECT_EQ(fusion_validation_state.transpose_perm, (std::vector<uint32_t>{0, 1, 3, 2, 4}));

  if (!test_case.reject_on_backend && !test_case.reject_on_affinity) {
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), "Rank6ToRank5Fusion");
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 5u);
    EXPECT_EQ(wrapper_->GetQnnTensorWrapper("r1").GetTensorDims(), (std::vector<uint32_t>{2, 3, 4, 5, 6}));
    return;
  }

  ASSERT_EQ(groups_.size(), 3u);
  for (const auto& group : groups_) {
    EXPECT_EQ(group->Type(), "OrtNodeUnit");
  }
  EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), 1u);
  ASSERT_NO_FATAL_FAILURE(CheckStandaloneTransposeRegistrations());
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_FusionValidation, QnnUnit_NodeGroupFusionValidationTest,
    ::testing::Values(FusionValidationCase{true, false, "BackendRejected"},
                      FusionValidationCase{false, false, "Accepted"},
                      FusionValidationCase{false, true, "AffinityRejected"},
                      FusionValidationCase{false, false, "FailedCandidateThenAccepted", true}),
    [](const ::testing::TestParamInfo<FusionValidationCase>& info) { return info.param.name; });

struct SequenceAtTensorMetadata {
  Qnn_TensorType_t type;
  Qnn_DataType_t data_type;
  std::vector<uint32_t> dims;
};

struct SequenceAtOpMetadata {
  std::string type;
  std::vector<SequenceAtTensorMetadata> inputs;
  std::vector<SequenceAtTensorMetadata> outputs;
  std::vector<Qnn_Scalar_t> scalars;
  int32_t normalized_position = -1;
};

struct SequenceAtValidationState {
  size_t reject_operation = 0;
  size_t graph_add_calls = 0;
  size_t tensor_create_calls = 0;
  std::vector<SequenceAtOpMetadata> operations;
};

SequenceAtValidationState sequence_at_validation_state;

Qnn_ErrorHandle_t ValidateSequenceAtOp(Qnn_BackendHandle_t, Qnn_OpConfig_t op_config) {
  SequenceAtOpMetadata operation;
  operation.type = op_config.v1.typeName;
  const auto capture_tensor = [](const Qnn_Tensor_t& tensor) {
    const auto* dims = qnn::GetQnnTensorDims(tensor);
    return SequenceAtTensorMetadata{qnn::GetQnnTensorType(tensor), qnn::GetQnnTensorDataType(tensor), {dims, dims + qnn::GetQnnTensorRank(tensor)}};
  };
  for (uint32_t i = 0; i < op_config.v1.numOfInputs; ++i) {
    operation.inputs.push_back(capture_tensor(op_config.v1.inputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfOutputs; ++i) {
    operation.outputs.push_back(capture_tensor(op_config.v1.outputTensors[i]));
  }
  for (uint32_t i = 0; i < op_config.v1.numOfParams; ++i) {
    EXPECT_EQ(op_config.v1.params[i].paramType, QNN_PARAMTYPE_SCALAR);
    if (op_config.v1.params[i].paramType == QNN_PARAMTYPE_SCALAR) {
      operation.scalars.push_back(op_config.v1.params[i].scalarParam);
    }
  }
  if (operation.type == QNN_OP_GATHER && op_config.v1.numOfInputs == 2) {
    const auto& index = op_config.v1.inputTensors[1];
    const auto& buffer = qnn::GetQnnTensorClientBuf(index);
    EXPECT_EQ(qnn::GetQnnTensorType(index), QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(buffer.dataSize, sizeof(int32_t));
    EXPECT_NE(buffer.data, nullptr);
    if (buffer.data != nullptr && buffer.dataSize == sizeof(int32_t)) {
      std::memcpy(&operation.normalized_position, buffer.data, sizeof(int32_t));
    }
  }
  auto& state = sequence_at_validation_state;
  state.operations.push_back(std::move(operation));
  return state.operations.size() == state.reject_operation ? static_cast<Qnn_ErrorHandle_t>(1) : QNN_SUCCESS;
}

struct SequenceAtValidationCase {
  const char* name;
  size_t reject_operation = 0;
  size_t element_count = 3;
  bool fp16 = false;
  bool graph_output = true;
};

class QnnUnit_SequenceAtFusionValidationTest : public QnnUnit_NodeGroupTest,
                                               public ::testing::WithParamInterface<SequenceAtValidationCase> {
 protected:
  void SetUp() override {
    QnnUnit_NodeGroupTest::SetUp();
    ctx_.stub_ort_api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->initializer_value != nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_IsGraphOutput = [](const OrtValueInfo* vi, bool* out) noexcept -> OrtStatus* {
      *out = reinterpret_cast<const FakeValueInfo*>(vi)->name == "y";
      return nullptr;
    };
    ctx_.stub_ort_api.Graph_GetModelPath = [](const OrtGraph*, const ORTCHAR_T** out) noexcept -> OrtStatus* {
      *out = ORT_TSTR("");
      return nullptr;
    };
    ctx_.stub_ort_api.ValueInfo_GetExternalInitializerInfo =
        [](const OrtValueInfo*, OrtExternalInitializerInfo** out) noexcept -> OrtStatus* {
      *out = nullptr;
      return nullptr;
    };
    ctx_.stub_ort_api.GetTensorData = [](const OrtValue* value, const void** out) noexcept -> OrtStatus* {
      const auto& fake_value = *reinterpret_cast<const FakeOrtValue*>(value);
      *out = fake_value.uint8_values.empty() ? static_cast<const void*>(fake_value.int_bytes)
                                             : static_cast<const void*>(fake_value.uint8_values.data());
      return nullptr;
    };
    backend_->BackendType() = qnn::QnnBackendType::HTP;
    backend_->QnnInterface().backendValidateOpConfig = ValidateSequenceAtOp;
    backend_->QnnInterface().graphCreate = [](Qnn_ContextHandle_t context, const char*,
                                              const QnnGraph_Config_t**, Qnn_GraphHandle_t* graph) -> Qnn_ErrorHandle_t {
      *graph = reinterpret_cast<Qnn_GraphHandle_t>(context);
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t {
      ++sequence_at_validation_state.graph_add_calls;
      return QNN_SUCCESS;
    };
    backend_->QnnInterface().tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t*) -> Qnn_ErrorHandle_t {
      ++sequence_at_validation_state.tensor_create_calls;
      return QNN_SUCCESS;
    };
    sequence_at_validation_state = {};
  }

  void InitializeFusionModel() {
    const auto& test_case = GetParam();
    const auto element_type = test_case.fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                                             : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    const auto qnn_type = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    for (auto* value : {&x0_, &x1_, &x2_, &sequence_, &y_}) {
      value->elem_type = element_type;
    }
    position_value_.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    const int64_t position = -1;
    std::memcpy(position_value_.int_bytes, &position, sizeof(position));
    position_.initializer_value = &position_value_;
    initializer_value_.elem_type = element_type;
    initializer_value_.shape = {2, 3};
    initializer_value_.uint8_values.resize(6 * (test_case.fp16 ? sizeof(uint16_t) : sizeof(float)));
    x1_.initializer_value = &initializer_value_;
    if (test_case.element_count == 1) {
      graph_.nodes[0].inputs.resize(1);
      graph_.inputs = {&x0_};
      graph_.initializers = {&position_};
    }
    if (!test_case.graph_output) {
      graph_.outputs.clear();
    } else {
      outputs_.names = {"y"};
      outputs_.indices = {{"y", 0}};
    }
    inputs_.names = {"x0"};
    inputs_.indices = {{"x0", 0}};
    sequence_.producer = &graph_.nodes[0];
    sequence_.consumers = {&graph_.nodes[1]};
    y_.producer = &graph_.nodes[1];
    for (const auto& node : graph_.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph_.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    graph_emitter_ = backend_->Get()->CreateGraphEmitter();
    ASSERT_TRUE(wrapper_->CreateQnnGraph(*graph_emitter_, reinterpret_cast<Qnn_ContextHandle_t>(&graph_),
                                         "sequence_at_validation"));
    ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
        "x0", QNN_TENSOR_TYPE_APP_WRITE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    if (test_case.element_count > 1) {
      // Simulate a tensor registered by an upstream producer in the same QNN partition.
      ASSERT_TRUE(wrapper_->AddTensorWrapper(qnn::QnnTensorWrapper(
          "x2", QNN_TENSOR_TYPE_NATIVE, qnn_type, qnn::QnnQuantParamsWrapper(), std::vector<uint32_t>{2, 3})));
    }
  }

  void CheckValidationConfiguration() {
    const auto& test_case = GetParam();
    const auto dtype = test_case.fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_FLOAT_32;
    const auto& operations = sequence_at_validation_state.operations;
    size_t index = 0;
    for (; index < test_case.element_count && index < operations.size(); ++index) {
      const auto& reshape = operations[index];
      EXPECT_EQ(reshape.type, QNN_OP_RESHAPE);
      ASSERT_EQ(reshape.inputs.size(), 1u);
      ASSERT_EQ(reshape.outputs.size(), 1u);
      EXPECT_EQ(reshape.inputs[0].dims, (std::vector<uint32_t>{2, 3}));
      const auto input_type = index == 0 ? QNN_TENSOR_TYPE_APP_WRITE
                                         : (index == 1 ? QNN_TENSOR_TYPE_STATIC : QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(reshape.inputs[0].type, input_type);
      EXPECT_EQ(reshape.inputs[0].data_type, dtype);
      EXPECT_EQ(reshape.outputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
      EXPECT_EQ(reshape.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(reshape.outputs[0].data_type, dtype);
    }
    if (index == operations.size()) return;
    if (test_case.element_count > 1) {
      const auto& concat = operations[index++];
      EXPECT_EQ(concat.type, QNN_OP_CONCAT);
      ASSERT_EQ(concat.inputs.size(), test_case.element_count);
      for (const auto& input : concat.inputs) {
        EXPECT_EQ(input.dims, (std::vector<uint32_t>{1, 2, 3}));
        EXPECT_EQ(input.type, QNN_TENSOR_TYPE_NATIVE);
        EXPECT_EQ(input.data_type, dtype);
      }
      ASSERT_EQ(concat.outputs.size(), 1u);
      EXPECT_EQ(concat.outputs[0].dims, (std::vector<uint32_t>{3, 2, 3}));
      EXPECT_EQ(concat.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
      EXPECT_EQ(concat.outputs[0].data_type, dtype);
      ASSERT_EQ(concat.scalars.size(), 1u);
      EXPECT_EQ(concat.scalars[0].dataType, QNN_DATATYPE_UINT_32);
      EXPECT_EQ(concat.scalars[0].uint32Value, 0u);
    }
    if (index == operations.size()) return;
    const auto& gather = operations[index++];
    EXPECT_EQ(gather.type, QNN_OP_GATHER);
    ASSERT_EQ(gather.inputs.size(), 2u);
    EXPECT_EQ(gather.inputs[0].dims,
              (std::vector<uint32_t>{static_cast<uint32_t>(test_case.element_count), 2, 3}));
    EXPECT_EQ(gather.inputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(gather.inputs[0].data_type, dtype);
    EXPECT_EQ(gather.inputs[1].dims, (std::vector<uint32_t>{1}));
    EXPECT_EQ(gather.inputs[1].type, QNN_TENSOR_TYPE_STATIC);
    EXPECT_EQ(gather.inputs[1].data_type, QNN_DATATYPE_INT_32);
    EXPECT_EQ(gather.normalized_position, static_cast<int32_t>(test_case.element_count - 1));
    ASSERT_EQ(gather.outputs.size(), 1u);
    EXPECT_EQ(gather.outputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
    EXPECT_EQ(gather.outputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(gather.outputs[0].data_type, dtype);
    ASSERT_EQ(gather.scalars.size(), 1u);
    EXPECT_EQ(gather.scalars[0].dataType, QNN_DATATYPE_INT_32);
    EXPECT_EQ(gather.scalars[0].int32Value, 0);
    if (index == operations.size()) return;
    const auto& output_reshape = operations[index++];
    EXPECT_EQ(output_reshape.type, QNN_OP_RESHAPE);
    ASSERT_EQ(output_reshape.inputs.size(), 1u);
    EXPECT_EQ(output_reshape.inputs[0].dims, (std::vector<uint32_t>{1, 2, 3}));
    EXPECT_EQ(output_reshape.inputs[0].type, QNN_TENSOR_TYPE_NATIVE);
    ASSERT_EQ(output_reshape.outputs.size(), 1u);
    EXPECT_EQ(output_reshape.outputs[0].dims, (std::vector<uint32_t>{2, 3}));
    EXPECT_EQ(output_reshape.outputs[0].type,
              test_case.graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
    EXPECT_EQ(output_reshape.outputs[0].data_type, dtype);
    EXPECT_EQ(index, operations.size());
  }

  void CheckParameterRollback() {
    sequence_at_validation_state.reject_operation = 0;
    for (bool concat : {true, false}) {
      Qnn_Scalar_t replacement_axis = QNN_SCALAR_INIT;
      replacement_axis.dataType = concat ? QNN_DATATYPE_UINT_32 : QNN_DATATYPE_INT_32;
      replacement_axis.uint32Value = 1;
      qnn::QnnParamWrapper replacement(concat ? 0 : 1, concat ? "construct_concat" : "at",
                                       concat ? QNN_OP_CONCAT_PARAM_AXIS : QNN_OP_GATHER_PARAM_AXIS,
                                       replacement_axis);
      const std::string key = replacement.GetParamTensorName();
      ASSERT_TRUE(wrapper_->AddParamWrapper(std::move(replacement)));
      ASSERT_TRUE(wrapper_->CreateQnnNode("check_rollback", QNN_OP_PACKAGE_NAME_QTI_AISW,
                                          concat ? QNN_OP_CONCAT : QNN_OP_GATHER,
                                          {}, {}, {key}, true));
      const auto& scalars = sequence_at_validation_state.operations.back().scalars;
      ASSERT_EQ(scalars.size(), 1u);
      EXPECT_EQ(scalars[0].uint32Value, 1u);
    }
  }

  FakeValueInfo x0_{"x0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x1_{"x1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo x2_{"x2", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo sequence_{"sequence", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeValueInfo position_{"position", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {}};
  FakeValueInfo y_{"y", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 3}};
  FakeOrtValue position_value_;
  FakeOrtValue initializer_value_;
  FakeGraph graph_{{
                       {"construct", "SequenceConstruct", "", 11, {&x0_, &x1_, &x2_}, {&sequence_}, {}, 0},
                       {"at", "SequenceAt", "", 11, {&sequence_, &position_}, {&y_}, {}, 1},
                   },
                   {&x0_, &x2_},
                   {&y_},
                   {&position_, &x1_}};
  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::IGraphEmitter> graph_emitter_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
};

TEST_P(QnnUnit_SequenceAtFusionValidationTest, ValidatesCompleteLoweringAndRollsBackRejection) {
  const auto& test_case = GetParam();
  sequence_at_validation_state.reject_operation = test_case.reject_operation;
  ASSERT_NO_FATAL_FAILURE(InitializeFusionModel());
  const size_t preexisting_count = wrapper_->GetModelTensorsMap().size();
  std::unique_ptr<qnn::IQnnNodeGroup> group;
  {
    qnn::QnnModelWrapper::FusionValidationGuard guard(*wrapper_);
    group = qnn::SequenceAtFusion::TryFusion(*wrapper_, *node_units_[0], node_unit_map_, {}, logger_);
    if (group) guard.Commit();
  }
  const size_t operation_count = test_case.element_count == 1 ? 3 : test_case.element_count + 3;
  EXPECT_EQ(sequence_at_validation_state.operations.size(),
            test_case.reject_operation ? test_case.reject_operation : operation_count);
  ASSERT_NO_FATAL_FAILURE(CheckValidationConfiguration());
  EXPECT_EQ(sequence_at_validation_state.graph_add_calls, 0u);
  EXPECT_EQ(sequence_at_validation_state.tensor_create_calls, 0u);
  EXPECT_FALSE(wrapper_->ComposeQnnGraph());
  ASSERT_TRUE(wrapper_->IsQnnTensorWrapperExist("x0"));
  EXPECT_EQ(wrapper_->GetQnnTensorWrapper("x0").GetTensorDims(), (std::vector<uint32_t>{2, 3}));
  if (test_case.reject_operation) {
    EXPECT_EQ(group, nullptr);
    EXPECT_EQ(wrapper_->GetModelTensorsMap().size(), preexisting_count);
    ASSERT_NO_FATAL_FAILURE(CheckParameterRollback());
    return;
  }
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->GetTargetNodeUnit(), node_units_[1].get());
  ASSERT_TRUE(group->AddToModelBuilder(*wrapper_, logger_).IsOK());
  ASSERT_TRUE(wrapper_->ComposeQnnGraph());
  EXPECT_EQ(sequence_at_validation_state.graph_add_calls, operation_count);
}

INSTANTIATE_TEST_SUITE_P(
    QnnUnit_SequenceAtValidation, QnnUnit_SequenceAtFusionValidationTest,
    ::testing::Values(SequenceAtValidationCase{"RejectFirstReshape", 1},
                      SequenceAtValidationCase{"RejectLaterReshape", 2},
                      SequenceAtValidationCase{"RejectConcat", 4},
                      SequenceAtValidationCase{"RejectGather", 5},
                      SequenceAtValidationCase{"RejectOutputReshape", 6},
                      SequenceAtValidationCase{"Accepted"},
                      SequenceAtValidationCase{"AcceptedSingleElement", 0, 1},
                      SequenceAtValidationCase{"AcceptedFp16", 0, 3, true},
                      SequenceAtValidationCase{"AcceptedInternalOutput", 0, 3, false, false}),
    [](const ::testing::TestParamInfo<SequenceAtValidationCase>& info) { return info.param.name; });

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
