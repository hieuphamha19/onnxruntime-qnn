// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Compile-time shape facts and rules with owned metadata, no callback-scoped ORT handles.
// This module stays independent of ort_api.h; qnn_shape_ort_adapter.h bridges the public ORT API.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gsl/span"

namespace onnxruntime {
namespace qnn {
namespace shape {

// ONNX TensorProto element type values; kept numeric to avoid an ORT/ONNX header dependency.
constexpr int32_t kDtypeUndefined = 0;
constexpr int32_t kDtypeInt32 = 6;
constexpr int32_t kDtypeInt64 = 7;

std::optional<int64_t> CheckedMul(int64_t a, int64_t b);

// One logical dimension. Capacity (upper_bound) is a separate proven fact, never the dimension value.
struct Dim {
  enum class Kind : uint8_t {
    kUnknown,   // Nothing proven.
    kExact,     // Compile-known value.
    kSymbolic,  // Named symbol not specialized to a compile-time value.
    kCount,     // Nonnegative runtime count identified by `symbol`, with an optional upper bound.
  };

  Kind kind = Kind::kUnknown;
  int64_t value = 0;
  std::string symbol;
  std::optional<int64_t> upper_bound;

  static Dim Unknown() { return Dim{}; }
  static Dim Exact(int64_t v) { return Dim{Kind::kExact, v, {}, std::nullopt}; }
  static Dim Symbolic(std::string name) { return Dim{Kind::kSymbolic, 0, std::move(name), std::nullopt}; }
  static Dim Count(std::string id, std::optional<int64_t> bound) {
    return Dim{Kind::kCount, 0, std::move(id), bound};
  }

  bool IsExact() const { return kind == Kind::kExact; }
  bool operator==(const Dim& other) const;
  bool operator!=(const Dim& other) const { return !(*this == other); }
  std::string ToString() const;
};

enum class Provenance : uint8_t {
  kDeclaration,  // Original ONNX/ORT value info.
  kGraphInput,   // External graph input used to derive the compiled input signature.
  kImmutableInitializer,
  kOverridableInitializer,
  kRule,       // Produced by a registered inference rule.
  kInherited,  // Imported from a validated full-graph snapshot during partition handoff.
};

// Contents of the padded region of a capacity-backed tensor (elements beyond the run-dependent count).
struct Padding {
  enum class Kind : uint8_t {
    kNone,         // No padded region.
    kFill,         // Every padded element equals `fill`.
    kUnspecified,  // Padded elements hold unspecified values and must not be read.
  };

  Kind kind = Kind::kNone;
  double fill = 0;

  static Padding Fill(double value) { return Padding{Kind::kFill, value}; }
  static Padding Unspecified() { return Padding{Kind::kUnspecified, 0}; }
  bool operator==(const Padding& other) const {
    return kind == other.kind && (kind != Kind::kFill || fill == other.fill);
  }
  bool operator!=(const Padding& other) const { return !(*this == other); }
};

// Logical facts for one value. Original declarations are kept beside inferred dimensions.
struct TensorFact {
  int32_t dtype = kDtypeUndefined;
  bool rank_known = false;
  std::vector<Dim> dims;
  // Original declaration (-1 for non-static) and symbol names, never rewritten.
  std::vector<int64_t> declared_dims;
  std::vector<std::string> declared_symbols;
  bool declared_rank_known = false;
  // Contents of shape/control tensors (for example Shape outputs). Distinct from `dims`.
  std::optional<std::vector<Dim>> values;
  // Qualified value expressions, never sample data. Count expressions can still vary at Run;
  // folding to literals additionally requires every value to be exact.
  bool values_immutable = false;
  // Tail semantics when a dim is a run-dependent count stored at its capacity.
  Padding padding;
  Provenance provenance = Provenance::kDeclaration;

  bool HasExactShape() const;
  std::optional<std::vector<int64_t>> ExactShape() const;
  // Product of exact dims or count upper bounds; nullopt if any dim is unbounded or on overflow.
  std::optional<int64_t> CapacityElementCount() const;
  std::string ShapeString() const;
};

// Graph-scoped value identity. Raw names alone are insufficient across nested graphs.
struct ValueId {
  std::string scope;
  std::string name;

  bool operator==(const ValueId& other) const { return scope == other.scope && name == other.name; }
  bool operator<(const ValueId& other) const {
    return scope != other.scope ? scope < other.scope : name < other.name;
  }
  std::string ToString() const { return scope + "::" + name; }
};

struct AttributeValue {
  std::optional<int64_t> i;
  std::optional<std::vector<int64_t>> ints;
  std::optional<std::string> s;
  std::optional<float> f;
  std::optional<std::vector<float>> floats;
};

struct InferenceNode {
  std::string name;
  std::string domain;
  std::string op_type;
  int since_version = 0;
  std::vector<std::string> inputs;   // Empty string means an omitted optional input.
  std::vector<std::string> outputs;  // Empty string means an omitted optional output.
  std::map<std::string, AttributeValue> attributes;
  // Standard inference must not silently omit unsupported tensor/graph attributes.
  bool attributes_complete = true;
  // Nested graph operators remain unresolved until their control flow is supported.
  bool has_subgraphs = false;
};

struct InferenceInitializer {
  std::string name;
  TensorFact fact;
  // Constant initializers may be folded; overridable ones (also graph inputs) must not be.
  bool immutable = false;
  std::optional<std::vector<int64_t>> int64_data;  // Small integer data only.
};

// Owned, handle-free description of one graph view used by inference.
struct InferenceGraph {
  std::string scope;
  std::vector<std::string> input_names;  // Non-initializer graph inputs, declaration order.
  std::vector<std::string> output_names;
  std::map<std::string, TensorFact> declared;  // Declared value info for inputs/outputs/intermediates.
  std::vector<InferenceInitializer> initializers;
  std::vector<InferenceNode> nodes;  // Core's stable topological order, including captured dependencies.
};

enum class InferenceSeverity : uint8_t {
  kInfo,
  kUnresolved,  // A fact could not be proven; left unknown.
  kMismatch,    // An inferred fact disagrees; the conflicting refinement is discarded.
  kConflict,    // Contradiction with inherited facts; fatal for initialization.
};

struct InferenceDiagnostic {
  InferenceSeverity severity = InferenceSeverity::kInfo;
  std::string value_or_node;
  std::string message;
};

// Merges `incoming` into `existing`; returns false (with a reason) on contradiction.
bool MergeFacts(TensorFact& existing, const TensorFact& incoming, std::string& reason);

class InferenceContext;

// Read-only view handed to rules. Rules must not create QNN nodes or execute operators.
class RuleContext {
 public:
  RuleContext(InferenceContext& ctx, const InferenceGraph& graph, const InferenceNode& node)
      : ctx_(ctx), graph_(graph), node_(node) {}

  const InferenceNode& Node() const { return node_; }
  const TensorFact* Input(size_t index) const;
  size_t NumInputs() const { return node_.inputs.size(); }
  std::optional<int64_t> GetInt(const std::string& name) const;
  std::optional<std::vector<int64_t>> GetInts(const std::string& name) const;
  void Diagnose(InferenceSeverity severity, const std::string& message);

 private:
  InferenceContext& ctx_;
  const InferenceGraph& graph_;
  const InferenceNode& node_;
};

// A rule supplies supplementary facts or leaves them unset. Returning false reports a mismatch
// and discards its outputs; compatible standard inference results remain available.
using InferenceRule = std::function<bool(RuleContext& ctx, std::vector<std::optional<TensorFact>>& outputs)>;

// Compile-only service for ordinary ONNX type/shape inference. Inputs/results are owned logical
// facts, not QNN capacities. Output dtypes come from Core, not a parallel per-op type table.
// A false result leaves the node unresolved and supplies a diagnostic.
using StandardInference = std::function<bool(const InferenceNode&,
                                             gsl::span<const std::optional<TensorFact>> inputs,
                                             gsl::span<const int32_t> output_dtypes,
                                             std::vector<std::optional<TensorFact>>& outputs,
                                             std::string& diagnostic)>;

class RuleRegistry {
 public:
  // Empty by default; callers may register domain/opset-specific supplementary rules.
  // Registers a rule for [since_min, since_max] of domain/op_type ("" is the ONNX domain).
  void Register(const std::string& domain, const std::string& op_type, int since_min, int since_max,
                InferenceRule rule);
  const InferenceRule* Find(const std::string& domain, const std::string& op_type, int since_version) const;

 private:
  struct Entry {
    int since_min;
    int since_max;
    InferenceRule rule;
  };
  std::map<std::pair<std::string, std::string>, std::vector<Entry>> rules_;
};

// Owned snapshot of logical facts; holds no graph handles and survives compile-context destruction.
struct InferenceSnapshot {
  std::map<ValueId, TensorFact> facts;

  const TensorFact* Find(const ValueId& id) const {
    auto it = facts.find(id);
    return it == facts.end() ? nullptr : &it->second;
  }
};

class InferenceContext {
 public:
  explicit InferenceContext(const RuleRegistry& registry, StandardInference standard_inference = {})
      : registry_(registry), standard_inference_(std::move(standard_inference)) {}

  // Merges inherited facts into the graph inputs before propagation. Inherited contradictions
  // return false; disagreements inside the graph retain declarations and report kMismatch.
  bool Build(const InferenceGraph& graph, const InferenceSnapshot* inherited = nullptr);

  void Invalidate();

  bool HasConflict() const { return has_conflict_; }
  const std::vector<InferenceDiagnostic>& Diagnostics() const { return diagnostics_; }
  std::string ConflictSummary() const;

  // Logical query; never returns capacity in place of a logical dimension.
  const TensorFact* GetFact(const std::string& name) const;
  const TensorFact* GetFact(const ValueId& id) const;
  const std::string& Scope() const { return root_scope_; }

  InferenceSnapshot Snapshot() const;

 private:
  friend class RuleContext;

  void InferGraph(const InferenceGraph& graph);
  void SetFact(const ValueId& id, const TensorFact& fact, const std::string& origin);
  void AddDiagnostic(InferenceSeverity severity, std::string value_or_node, std::string message);

  const RuleRegistry& registry_;
  StandardInference standard_inference_;  // Never copied to a snapshot or runtime contract.
  std::map<ValueId, TensorFact> facts_;
  std::vector<InferenceDiagnostic> diagnostics_;
  std::string root_scope_;
  bool has_conflict_ = false;
};

}  // namespace shape
}  // namespace qnn
}  // namespace onnxruntime
