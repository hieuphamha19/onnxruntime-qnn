// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "QnnTypes.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnModelWrapper;
struct SequenceState;

// Registers logical elements in order, preserving wrappers from upstream producers.
Ort::Status RegisterSequenceInputs(QnnModelWrapper& qmw,
                                   const SequenceState& sequence,
                                   const char* error_message);

Qnn_TensorType_t GetSequenceOutputTensorType(const QnnModelWrapper& qmw, const std::string& output_name);

}  // namespace qnn
}  // namespace onnxruntime
