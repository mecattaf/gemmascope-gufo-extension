// SPDX-License-Identifier: MIT
// Where the Gemma 3 forward pass reads its weights. The checkpoints this
// extension pins are Hugging Face safetensors (BF16): one model.safetensors
// (270M, 1B) or shards listed by model.safetensors.index.json (27B). The
// gemma4 extension's weights.cpp binds GGUF tensors instead; no GGUF source
// is built here (docs/STATUS.md, decisions).
#ifndef GUFO_MODELS_GEMMASCOPE_TENSOR_SOURCE_HPP_
#define GUFO_MODELS_GEMMASCOPE_TENSOR_SOURCE_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::gemmascope {

/// Element types a source converts to float32.
enum class StoredType : std::uint8_t { kF32, kF16, kBF16, kOther };

struct TensorInfo {
  std::string name;
  StoredType type{StoredType::kOther};
  std::string type_name;  ///< As the file spells it, such as "BF16".
  std::vector<std::uint64_t> shape;
  [[nodiscard]] std::uint64_t Elements() const noexcept;
};

/// Read-only access to named tensors. Reads are safe from several threads.
class TensorSource {
public:
  virtual ~TensorSource() = default;
  /// The tensor's header entry, or nullptr.
  [[nodiscard]] virtual const TensorInfo* Find(std::string_view name) const = 0;
  /// Every tensor name, sorted.
  [[nodiscard]] virtual std::vector<std::string> Names() const = 0;
  /// Elements [first, first + out.size()) of `name` in row-major order,
  /// converted to float32. Throws std::runtime_error for a missing tensor,
  /// an element type other than F32/F16/BF16, a range past the end, or a
  /// short read.
  virtual void Read(std::string_view name, std::uint64_t first,
                    std::span<float> out) const = 0;
};

/// Opens a Hugging Face checkpoint folder: `model.safetensors.index.json`
/// and the shards its weight_map names, else `model.safetensors`. Reads the
/// headers only (through <gufo/ext/safetensors.hpp>); tensor bytes are read
/// on demand. Returns nullptr with the reason in `error`.
[[nodiscard]] std::unique_ptr<TensorSource> OpenSafetensorsFolder(
    const std::filesystem::path& dir, std::string* error);

/// Opens one safetensors file (captures, fixtures).
[[nodiscard]] std::unique_ptr<TensorSource> OpenSafetensorsFile(
    const std::filesystem::path& file, std::string* error);

/// Tensors held in memory (tests and synthetic models): float32 values.
class MemoryTensorSource final : public TensorSource {
public:
  void Add(std::string name, std::vector<std::uint64_t> shape,
           std::vector<float> values);
  [[nodiscard]] const TensorInfo* Find(std::string_view name) const override;
  [[nodiscard]] std::vector<std::string> Names() const override;
  void Read(std::string_view name, std::uint64_t first,
            std::span<float> out) const override;

private:
  struct Entry {
    TensorInfo info;
    std::vector<float> values;
  };
  std::vector<Entry> entries_;
};

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_TENSOR_SOURCE_HPP_
