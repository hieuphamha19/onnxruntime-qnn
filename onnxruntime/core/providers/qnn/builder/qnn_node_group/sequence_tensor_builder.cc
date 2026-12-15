// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_node_group/sequence_tensor_builder.h"

#include <utility>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_utils.h"

namespace onnxruntime {
namespace qnn {

Ort::Status RegisterSequenceInputs(QnnModelWrapper& qmw,
                                   const SequenceState& sequence,
                                   const char* error_message) {
  for (size_t i = 0; i < sequence.Length(); ++i) {
    const auto& input = sequence.Element(i);
    if (!qmw.IsQnnTensorWrapperExist(input.name)) {
      QnnTensorWrapper tensor;
      RETURN_IF_ERROR(qmw.MakeTensorWrapper(input, tensor));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(tensor)), error_message);
    }
  }
  return Ort::Status();
}

Qnn_TensorType_t GetSequenceOutputTensorType(const QnnModelWrapper& qmw, const std::string& output_name) {
  return qmw.IsGraphOutput(output_name) ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
}

}  // namespace qnn
}  // namespace onnxruntime
