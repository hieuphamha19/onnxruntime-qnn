// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_node_group/sequence_utils.h"

#include <cstring>
#include <limits>
#include <numeric>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_op_types.h"

namespace onnxruntime {
namespace qnn {

const OrtNodeUnit* FindUniqueSequenceConsumer(
    const std::string& seq_output_name,
    const std::string& required_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit) {
  // Count all raw-node consumers so QDQ-wrapped fan-out cannot look unique.
  const OrtNodeUnit* result = nullptr;
  size_t total_consumers = 0;
  for (const auto& [node_ptr, unit_ptr] : node_to_node_unit) {
    if (unit_ptr == nullptr) continue;
    const Ort::ConstNode candidate_node(node_ptr);
    bool consumes_sequence = false;
    for (const auto& inp : candidate_node.GetInputs()) {
      if (inp.GetName() == seq_output_name) {
        consumes_sequence = true;
        break;
      }
    }
    if (!consumes_sequence) continue;
    ++total_consumers;
    // Track the expected consumer only if it is a SingleNode with the right op type.
    if (unit_ptr->UnitType() == OrtNodeUnit::Type::SingleNode &&
        unit_ptr->OpType() == required_op_type) {
      result = unit_ptr;
    }
  }
  // Require one matching SingleNode consumer across the whole graph.
  return (total_consumers == 1 && result != nullptr) ? result : nullptr;
}

std::optional<SequenceFusionCandidate> TryResolveSequenceConstruct(
    QnnModelWrapper& qmw,
    const OrtNodeUnit& construct_unit,
    const std::string& terminal_op_type,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group) {
  if (construct_unit.OpType() != kOpSequenceConstruct ||
      construct_unit.UnitType() != OrtNodeUnit::Type::SingleNode) {
    return std::nullopt;
  }

  const auto outputs = Ort::ConstNode(&construct_unit.GetNode()).GetOutputs();
  if (outputs.size() != 1) {
    return std::nullopt;
  }
  const std::string sequence_name = outputs[0].GetName();
  if (qmw.IsGraphOutput(sequence_name)) {
    return std::nullopt;
  }

  const OrtNodeUnit* terminal_unit = FindUniqueSequenceConsumer(sequence_name, terminal_op_type, node_to_node_unit);
  if (terminal_unit == nullptr || node_unit_to_qnn_node_group.count(&construct_unit) != 0 ||
      node_unit_to_qnn_node_group.count(terminal_unit) != 0) {
    return std::nullopt;
  }

  SequenceFusionCandidate candidate;
  candidate.sequence.sources = construct_unit.Inputs();
  candidate.sequence.logical_order.resize(candidate.sequence.sources.size());
  std::iota(candidate.sequence.logical_order.begin(), candidate.sequence.logical_order.end(), SequenceState::SourceId{0});
  candidate.sequence.prefix_units.push_back(&construct_unit);
  candidate.terminal_unit = terminal_unit;
  return candidate;
}

Ort::Status GetNormalizedPosition(QnnModelWrapper& qmw,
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

}  // namespace qnn
}  // namespace onnxruntime
