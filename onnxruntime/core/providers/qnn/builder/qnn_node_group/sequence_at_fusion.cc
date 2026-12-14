// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_op_types.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.h"

#include <gsl/gsl>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/utils.h"

namespace onnxruntime {
namespace qnn {

// ---------------------------------------------------------------------------
// CreateOrValidateOnQnn – forward declaration and convenience macros
// ---------------------------------------------------------------------------

#define ValidateOnQnn(qmw, seq_construct_unit, seq_at_unit) \
  CreateOrValidateOnQnn((qmw), (seq_construct_unit), (seq_at_unit), true)
#define CreateOnQnn(qmw, seq_construct_unit, seq_at_unit) \
  CreateOrValidateOnQnn((qmw), (seq_construct_unit), (seq_at_unit), false)

static Ort::Status CreateOrValidateOnQnn(QnnModelWrapper& qmw,
                                         const OrtNodeUnit& seq_construct_unit,
                                         const OrtNodeUnit& seq_at_unit,
                                         bool validate);

// ---------------------------------------------------------------------------
// Helper: check whether an ONNX element data type is within the validated
// set for this fusion.
//
// Only types with passing HTP unit tests are listed here.  Other types that
// are theoretically supported by the underlying QNN ops (int8, uint8, int16,
// uint16, int32, int64, bool; GPU backend) should be added once test coverage
// is in place.  Types absent from the allowlist fall back to CPU EP.
// ---------------------------------------------------------------------------

static bool IsElementTypeSupported(ONNXTensorElementDataType etype) {
  switch (etype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:    // float32 — validated on HTP
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:  // float16 — validated on HTP
      return true;
    default:
      return false;
  }
}

static Ort::Status GetNormalizedPosition(QnnModelWrapper& qmw,
                                         const OrtNodeUnitIODef& pos_input,
                                         size_t sequence_length,
                                         int32_t& normalized_position) {
  RETURN_IF_NOT(sequence_length > 0 && sequence_length <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                "SequenceAtFusion: sequence length is outside the supported int32 range.");
  RETURN_IF_NOT(pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
                    pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                "SequenceAtFusion: position must have int32 or int64 type.");

  TensorInfo pos_info{};
  RETURN_IF_ERROR(qmw.GetTensorInfo(pos_input, pos_info));
  RETURN_IF_NOT(pos_info.is_initializer, "SequenceAtFusion: position must be a constant initializer.");

  std::vector<uint8_t> raw_bytes;
  RETURN_IF_ERROR(qmw.UnpackInitializerData(pos_info.initializer_tensor, raw_bytes));
  int64_t position = 0;
  if (pos_input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    RETURN_IF_NOT(raw_bytes.size() == sizeof(int64_t), "SequenceAtFusion: invalid int64 position initializer.");
    std::memcpy(&position, raw_bytes.data(), sizeof(int64_t));
  } else {
    RETURN_IF_NOT(raw_bytes.size() == sizeof(int32_t), "SequenceAtFusion: invalid int32 position initializer.");
    int32_t position32 = 0;
    std::memcpy(&position32, raw_bytes.data(), sizeof(int32_t));
    position = position32;
  }

  // Check the original value before normalization or narrowing.
  const int64_t length = static_cast<int64_t>(sequence_length);
  RETURN_IF_NOT(position >= -length && position < length, "SequenceAtFusion: static position is out of range.");
  if (position < 0) {
    position += length;
  }
  normalized_position = static_cast<int32_t>(position);
  return Ort::Status();
}

// ---------------------------------------------------------------------------
// TryFusion
// ---------------------------------------------------------------------------

std::unique_ptr<IQnnNodeGroup> SequenceAtFusion::TryFusion(
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& seq_construct_unit,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
    const Ort::Logger& logger) {
  ORT_UNUSED_PARAMETER(logger);

  // Step 1: confirm we are starting from a SequenceConstruct SingleNode.
  if (seq_construct_unit.OpType() != kOpSequenceConstruct ||
      seq_construct_unit.UnitType() != OrtNodeUnit::Type::SingleNode) {
    return nullptr;
  }

  // Step 2: Find the unique SequenceAt consumer of SequenceConstruct's sequence output.
  //
  // GetConsumers() on a sequence-typed ValueInfo is unreliable — the EP plugin API
  // only enumerates consumers of tensor-typed edges. The sequence output of
  // SequenceConstruct is seq(tensor(T)), so GetConsumers() silently returns an empty
  // list. Instead, get the sequence output name from the raw Node API and scan
  // node_to_node_unit for every node whose first raw input matches the sequence output.
  //
  // We require:
  //   (a) The sequence output is NOT a graph output — if it were, the graph or another
  //       EP segment is observing it as a sequence value that we would silently drop.
  //   (b) Exactly ONE consumer of the sequence output exists across the entire graph.
  //       Other sequence ops (SequenceLength, ConcatFromSequence, SequenceInsert, etc.)
  //       also take seq(tensor(T)) as input; if any of them co-consume the output, fusing
  //       SequenceConstruct away would leave them with a dangling edge QNN cannot produce.
  //   (c) That single consumer has op type "SequenceAt" and is a SingleNode unit.
  const Ort::ConstNode sc_node(&seq_construct_unit.GetNode());
  const auto sc_outputs = sc_node.GetOutputs();
  if (sc_outputs.size() != 1) {
    return nullptr;
  }
  const std::string seq_output_name = sc_outputs[0].GetName();

  // (a) Reject if the sequence tensor is itself a graph output.
  if (qnn_model_wrapper.IsGraphOutput(seq_output_name)) {
    return nullptr;
  }

  // (b)+(c) Exactly one consumer, must be SequenceAt.
  // FindUniqueSequenceConsumer uses raw GetInputs() to bypass GetConsumers()
  // which silently returns empty for seq(tensor(T)) edges.
  const OrtNodeUnit* seq_at_unit_ptr =
      FindUniqueSequenceConsumer(seq_output_name, kOpSequenceAt, node_to_node_unit);
  if (seq_at_unit_ptr == nullptr) {
    return nullptr;
  }

  // Step 3: make sure neither node unit is already claimed by another group.
  if (node_unit_to_qnn_node_group.count(&seq_construct_unit) != 0 ||
      node_unit_to_qnn_node_group.count(seq_at_unit_ptr) != 0) {
    return nullptr;
  }

  // Step 4: validate all N element-tensor inputs of SequenceConstruct.
  const auto& sc_inputs = seq_construct_unit.Inputs();
  const size_t N = sc_inputs.size();
  if (N == 0 || N > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return nullptr;
  }

  // All inputs must have an element type supported by QNN.
  for (size_t i = 0; i < N; ++i) {
    if (!IsElementTypeSupported(sc_inputs[i].type)) {
      return nullptr;
    }
  }

  // All inputs must share the same static shape.
  std::vector<uint32_t> elem_shape;
  if (!qnn_model_wrapper.GetOnnxShape(sc_inputs[0].shape, elem_shape)) {
    return nullptr;
  }
  for (size_t i = 1; i < N; ++i) {
    std::vector<uint32_t> shape_i;
    if (!qnn_model_wrapper.GetOnnxShape(sc_inputs[i].shape, shape_i)) {
      return nullptr;
    }
    if (shape_i != elem_shape) {
      return nullptr;
    }
  }

  // Step 5: validate position input of SequenceAt.
  // SequenceAt inputs: [input_sequence (seq), position (scalar int32/int64)].
  // The first input is the sequence-typed edge; the second is the position.
  const auto& sa_inputs = seq_at_unit_ptr->Inputs();
  if (sa_inputs.size() < 2) {
    return nullptr;
  }
  const auto& pos_input = sa_inputs[1];
  if (pos_input.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
      pos_input.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    return nullptr;
  }
  // Position must be a scalar (rank-0 tensor): shape must be statically known and empty.
  // Reject nullopt — an unknown shape would cause GetTensorInfo → GetOnnxShape to fail
  // inside CreateOrValidateOnQnn, producing a hard AddToModelBuilder error instead of a
  // graceful CPU fallback.  Reject non-empty shape — a non-scalar position is invalid
  // per ONNX spec.
  // Do NOT use GetOnnxShape here — it converts {} to {1} for QNN, which would
  // incorrectly flag a valid scalar as a non-scalar 1D tensor.
  if (!pos_input.shape.has_value() || !pos_input.shape->empty()) {
    return nullptr;
  }

  // Dynamic and overridable positions need the CPU kernel's runtime bounds check.
  int32_t normalized_position = 0;
  if (!GetNormalizedPosition(qnn_model_wrapper, pos_input, N, normalized_position).IsOK()) {
    return nullptr;
  }

  // Step 6: QNN op validation (CreateOrValidateOnQnn in validate=true mode).
  auto group = std::make_unique<SequenceAtFusion>(seq_construct_unit, *seq_at_unit_ptr);
  if (!group->IsSupported(qnn_model_wrapper, logger).IsOK()) {
    return nullptr;
  }
  return group;
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

SequenceAtFusion::SequenceAtFusion(const OrtNodeUnit& seq_construct_unit,
                                   const OrtNodeUnit& seq_at_unit)
    : node_units_{&seq_construct_unit, &seq_at_unit} {}

// ---------------------------------------------------------------------------
// IQnnNodeGroup interface
// ---------------------------------------------------------------------------

gsl::span<const OrtNodeUnit* const> SequenceAtFusion::GetNodeUnits() const {
  return gsl::span<const OrtNodeUnit* const>(node_units_.data(), node_units_.size());
}

const OrtNodeUnit* SequenceAtFusion::GetTargetNodeUnit() const {
  // Wait for all element producers before scheduling the fused SequenceAt output.
  return node_units_[1];
}

Ort::Status SequenceAtFusion::IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  ORT_UNUSED_PARAMETER(logger);
  return ValidateOnQnn(qmw, *node_units_[0], *node_units_[1]);
}

Ort::Status SequenceAtFusion::AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  ORT_UNUSED_PARAMETER(logger);
  return CreateOnQnn(qmw, *node_units_[0], *node_units_[1]);
}

// QNN Gather uses rank-1 indices; the final Reshape removes the extra leading dimension.
static Ort::Status CreateOrValidateOnQnn(QnnModelWrapper& qmw,
                                         const OrtNodeUnit& seq_construct_unit,
                                         const OrtNodeUnit& seq_at_unit,
                                         bool validate) {
  const auto& sc_inputs = seq_construct_unit.Inputs();
  const size_t N = sc_inputs.size();
  RETURN_IF_NOT(N > 0 && N <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                "SequenceAtFusion: sequence length is outside the supported int32 range.");

  // Retrieve element shape from the first input.
  std::vector<uint32_t> elem_shape;
  if (!qmw.GetOnnxShape(sc_inputs[0].shape, elem_shape)) {
    return MAKE_EP_FAIL("SequenceAtFusion: cannot get element shape.");
  }

  // SequenceAt inputs: [sequence (skipped), position].
  const auto& sa_inputs = seq_at_unit.Inputs();
  if (sa_inputs.size() < 2) {
    return MAKE_EP_FAIL("SequenceAtFusion: SequenceAt has fewer than 2 inputs.");
  }
  const OrtNodeUnitIODef& pos_input = sa_inputs[1];
  const auto& sa_outputs = seq_at_unit.Outputs();
  if (sa_outputs.empty()) {
    return MAKE_EP_FAIL("SequenceAtFusion: SequenceAt has no outputs.");
  }
  const OrtNodeUnitIODef& final_output = sa_outputs[0];

  // Retrieve element data type info from first SC input.
  TensorInfo elem_info{};
  auto elem_info_status = qmw.GetTensorInfo(sc_inputs[0], elem_info);
  if (!elem_info_status.IsOK()) return elem_info_status;

  // Unique name base derived from SequenceConstruct.
  const std::string base = utils::UniqueNameGenerator().New(seq_construct_unit);

  int32_t normalized_position = 0;
  RETURN_IF_ERROR(GetNormalizedPosition(qmw, pos_input, N, normalized_position));

  // Step 1: Register each element-tensor input as a QNN tensor.
  for (size_t i = 0; i < N; ++i) {
    if (!qmw.IsQnnTensorWrapperExist(sc_inputs[i].name)) {
      QnnTensorWrapper elem_tensor;
      auto s = qmw.MakeTensorWrapper(sc_inputs[i], elem_tensor);
      if (!s.IsOK()) return s;
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(elem_tensor)),
                    "SequenceAtFusion: failed to add element tensor.");
    }
  }

  const std::string pos32_name = base + "_pos_normalized";
  if (!qmw.IsQnnTensorWrapperExist(pos32_name)) {
    std::vector<uint8_t> data(sizeof(normalized_position));
    std::memcpy(data.data(), &normalized_position, sizeof(normalized_position));
    QnnTensorWrapper position_tensor(pos32_name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_INT_32,
                                     QnnQuantParamsWrapper(), std::vector<uint32_t>{1u}, std::move(data));
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(position_tensor)),
                  "SequenceAtFusion: failed to add normalized position tensor.");
  }

  // Step 3: Reshape each input to [1, d0..dk].
  std::vector<uint32_t> reshaped_shape;
  reshaped_shape.reserve(1 + elem_shape.size());
  reshaped_shape.push_back(1u);
  reshaped_shape.insert(reshaped_shape.end(), elem_shape.begin(), elem_shape.end());

  std::vector<std::string> reshape_names;
  reshape_names.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    const std::string reshape_out_name = base + "_seq_reshape_" + std::to_string(i);
    if (!qmw.IsQnnTensorWrapperExist(reshape_out_name)) {
      TensorInfo elem_info_i{};
      RETURN_IF_ERROR(qmw.GetTensorInfo(sc_inputs[i], elem_info_i));
      QnnTensorWrapper tw(reshape_out_name, QNN_TENSOR_TYPE_NATIVE,
                          elem_info_i.qnn_data_type, elem_info_i.quant_param.Copy(),
                          std::vector<uint32_t>(reshaped_shape));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(tw)),
                    "SequenceAtFusion: failed to add reshape output tensor.");
    }
    RETURN_IF_NOT(
        qmw.CreateQnnNode(
            utils::UniqueNameGenerator().New(base + "_reshape_" + std::to_string(i), QNN_OP_RESHAPE),
            QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_RESHAPE,
            {sc_inputs[i].name}, {reshape_out_name}, {}, validate),
        ("SequenceAtFusion: failed to create Reshape node for input " + std::to_string(i)).c_str());
    reshape_names.push_back(reshape_out_name);
  }

  // Concat requires at least two inputs; a single reshaped element is already the stack.
  std::string stacked_name = reshape_names[0];
  if (N > 1) {
    stacked_name = base + "_seq_stacked";
    std::vector<uint32_t> stacked_shape(reshaped_shape);
    stacked_shape[0] = static_cast<uint32_t>(N);
    if (!qmw.IsQnnTensorWrapperExist(stacked_name)) {
      QnnTensorWrapper stacked_tensor(stacked_name, QNN_TENSOR_TYPE_NATIVE,
                                      elem_info.qnn_data_type, elem_info.quant_param.Copy(),
                                      std::move(stacked_shape));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(stacked_tensor)),
                    "SequenceAtFusion: failed to add stacked tensor.");
    }

    Qnn_Scalar_t axis_scalar = QNN_SCALAR_INIT;
    axis_scalar.dataType = QNN_DATATYPE_UINT_32;
    axis_scalar.uint32Value = 0;
    QnnParamWrapper axis_param(seq_construct_unit.Index(), seq_construct_unit.Name() + "_concat",
                               QNN_OP_CONCAT_PARAM_AXIS, axis_scalar);
    const std::string param_name = axis_param.GetParamTensorName();
    RETURN_IF_NOT(qmw.AddParamWrapper(std::move(axis_param)),
                  "SequenceAtFusion: failed to add Concat axis param.");
    RETURN_IF_NOT(qmw.CreateQnnNode(utils::UniqueNameGenerator().New(base, QNN_OP_CONCAT),
                                    QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_CONCAT,
                                    std::move(reshape_names), {stacked_name}, {param_name}, validate),
                  "SequenceAtFusion: failed to create Concat node.");
  }

  // Step 5: Gather(stacked, pos32, axis=0) -> [1, d0..dk], then Reshape -> [d0..dk].
  //
  // QNN Gather requires rank-1 indices, so the output has an extra leading-1 dim
  // compared to what ONNX Gather with scalar index would produce. The trailing
  // Reshape squeezes it back to elem_shape.
  std::vector<uint32_t> gather_out_shape;
  gather_out_shape.push_back(1u);
  gather_out_shape.insert(gather_out_shape.end(), elem_shape.begin(), elem_shape.end());
  const std::string gather_out_name = base + "_gather_out";

  if (!qmw.IsQnnTensorWrapperExist(gather_out_name)) {
    TensorInfo gather_out_info{};
    auto s = qmw.GetTensorInfo(sc_inputs[0], gather_out_info);
    if (!s.IsOK()) return s;
    QnnTensorWrapper gather_tw(gather_out_name, QNN_TENSOR_TYPE_NATIVE,
                               gather_out_info.qnn_data_type, gather_out_info.quant_param.Copy(),
                               std::vector<uint32_t>(gather_out_shape));
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(gather_tw)),
                  "SequenceAtFusion: failed to add gather_out tensor.");
  }
  std::vector<std::string> gather_param_names;
  {
    Qnn_Scalar_t axis_scalar = QNN_SCALAR_INIT;
    axis_scalar.dataType = QNN_DATATYPE_INT_32;
    axis_scalar.int32Value = 0;
    QnnParamWrapper axis_param(seq_at_unit.Index(), seq_at_unit.Name(),
                               QNN_OP_GATHER_PARAM_AXIS, axis_scalar);
    const std::string param_name = axis_param.GetParamTensorName();
    RETURN_IF_NOT(qmw.AddParamWrapper(std::move(axis_param)),
                  "SequenceAtFusion: failed to add Gather axis param.");
    gather_param_names.push_back(param_name);
  }
  RETURN_IF_NOT(qmw.CreateQnnNode(utils::UniqueNameGenerator().New(seq_at_unit),
                                  QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_GATHER,
                                  {stacked_name, pos32_name},
                                  {gather_out_name}, std::move(gather_param_names), validate),
                "SequenceAtFusion: failed to create Gather node.");

  // Reshape [1, d0..dk] -> [d0..dk] to produce the registered SequenceAt output.
  // Use elem_info/elem_shape
  // from the SequenceConstruct inputs instead (validated homogeneous above).
  const bool is_graph_output = qmw.IsGraphOutput(final_output.name);
  Qnn_TensorType_t out_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
  if (!qmw.IsQnnTensorWrapperExist(final_output.name)) {
    QnnTensorWrapper out_tw(final_output.name, out_type,
                            elem_info.qnn_data_type, elem_info.quant_param.Copy(),
                            std::vector<uint32_t>(elem_shape));
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(out_tw)),
                  "SequenceAtFusion: failed to add final output tensor.");
  }
  RETURN_IF_NOT(
      qmw.CreateQnnNode(utils::UniqueNameGenerator().New(base + "_reshape_out", QNN_OP_RESHAPE),
                        QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_RESHAPE,
                        {gather_out_name}, {final_output.name}, {}, validate),
      "SequenceAtFusion: failed to create final Reshape node.");

  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
