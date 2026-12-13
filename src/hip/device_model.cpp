// SPDX-License-Identifier: MIT
// Weight upload (device_model.hpp). The Uploader and the BF16 -> binary16
// pass follow franzmoca/gemma4-gufo-extension hip/device_model.cpp at
// a71716a (MIT, Francesco Moca; LICENSES/gemma4.txt).
#include "src/hip/device_model.hpp"

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>
#include <vector>

#include "src/device_plan.hpp"
#include "src/hip/gemv.hpp"
#include "src/reference.hpp"
#include "src/weight_map.hpp"

namespace gufo::models::gemmascope::rocm {
namespace {

constexpr std::size_t kTailMargin = kWeightTail;

/// The shard files, opened for Gufo's WeightUpload (which duplicates the
/// descriptors); closed on destruction.
struct OpenShards {
  std::vector<int> fds;
  std::vector<core::GgufMappedRegion> regions;
  ~OpenShards() {
    for (const int fd : fds)
      if (fd >= 0)
        (void)::close(fd);
  }
};

bool OpenFiles(const std::vector<std::filesystem::path>& files,
               OpenShards* out, std::string* error) {
  for (const auto& path : files) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      if (error)
        *error = "cannot open " + path.string();
      return false;
    }
    out->fds.push_back(fd);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      if (error)
        *error = "cannot stat " + path.string();
      return false;
    }
    core::GgufMappedRegion region;
    region.data = nullptr;  // only CopyMapped reads it; Copy reads the fd
    region.size = static_cast<std::size_t>(st.st_size);
    region.file_descriptor = fd;
    region.source_path = path;
    out->regions.push_back(region);
  }
  return true;
}

struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator& weights;
  const TensorSource& source;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::string* error;
  bool ok{true};
  /// BF16 tensors to rewrite as binary16 once uploaded.
  struct HalfConversion {
    void* data;
    std::size_t count;
    std::string name;
  };
  std::vector<HalfConversion> halves;

  void Fail(const std::string& message) {
    if (ok && error != nullptr)
      *error = message;
    ok = false;
  }

  void* Allocate(std::size_t size, const std::string& what) {
    void* ptr = nullptr;
    if (weights.Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + what + " (" +
           std::to_string(size) + " bytes)");
      return nullptr;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    return ptr;
  }

  /// A matrix as binary16: the stored bytes queued for upload, converted
  /// after Finish when they are BF16.
  const void* Matrix(const WeightEntry& e) {
    if (!ok)
      return nullptr;
    if (e.type != StoredType::kBF16 && e.type != StoredType::kF16) {
      Fail(e.name + " is " + e.type_name +
           "; the HIP executor uploads BF16 and F16 matrices");
      return nullptr;
    }
    const auto where = source.Locate(e.name);
    if (!where || where->bytes != e.StoredBytes()) {
      Fail("cannot locate the bytes of " + e.name);
      return nullptr;
    }
    void* ptr = Allocate(where->bytes, e.name);
    if (ptr == nullptr)
      return nullptr;
    if (!stager.Copy(where->file, where->offset, where->bytes, ptr, error)) {
      Fail("upload failed for " + e.name);
      return nullptr;
    }
    if (e.type == StoredType::kBF16)
      halves.push_back({ptr, static_cast<std::size_t>(e.Elements()), e.name});
    return ptr;
  }

  const float* Floats(const std::vector<float>& values, const std::string& what) {
    if (!ok)
      return nullptr;
    const std::size_t size = values.size() * sizeof(float);
    void* ptr = Allocate(size, what);
    if (ptr == nullptr)
      return nullptr;
    if (hipMemcpy(ptr, values.data(), size, hipMemcpyHostToDevice) !=
        hipSuccess) {
      Fail("upload failed for " + what);
      return nullptr;
    }
    return static_cast<const float*>(ptr);
  }

  /// An RMSNorm weight as float32 1 + w (Gemma3RMSNorm,
  /// modeling_gemma3.py:149), from the source's float32 reading.
  const float* Norm(const WeightEntry& e) {
    if (!ok)
      return nullptr;
    std::vector<float> values(static_cast<std::size_t>(e.Elements()));
    try {
      source.Read(e.name, 0, values);
    } catch (const std::exception& ex) {
      Fail(e.name + ": " + ex.what());
      return nullptr;
    }
    for (float& v : values)
      v = 1.0F + v;
    return Floats(values, e.name);
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* ptr : allocations_)
    (void)hipFree(ptr);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(const TextConfig& config,
                                                 const TensorSource& source,
                                                 std::string* error) {
  std::string why;
  const auto map = ResolveWeightMap(config, source, &why);
  if (!map) {
    if (error)
      *error = why;
    return nullptr;
  }
  OpenShards shards;
  if (!OpenFiles(source.Files(), &shards, error))
    return nullptr;
  if (shards.regions.empty()) {
    if (error)
      *error = "the weight source is not backed by files";
    return nullptr;
  }
  auto stager = hip::WeightUpload::Create(shards.regions, error);
  if (!stager)
    return nullptr;
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = config;
  m->layers_.resize(config.num_layers);
  // One placement for the load, decided from the bytes it will hold (the
  // 27B's shards also carry the vision tower, which is not uploaded).
  const hip::WeightAllocator placement(map->DeviceBytes());
  Uploader up{*stager, placement, source, m->allocations_, m->bytes_, error,
              true,    {}};
  for (const WeightEntry& e : map->entries) {
    if (e.layer < 0) {
      switch (e.role) {
        case WeightRole::kEmbed:
          m->embed_ = up.Matrix(e);
          break;
        case WeightRole::kLmHead:
          m->head_ = up.Matrix(e);
          break;
        case WeightRole::kFinalNorm:
          m->final_norm_ = up.Norm(e);
          break;
        default:
          up.Fail("unexpected model-level tensor " + e.name);
      }
      continue;
    }
    DeviceLayer& L = m->layers_[static_cast<std::size_t>(e.layer)];
    switch (e.role) {
      case WeightRole::kInputNorm: L.input_norm = up.Norm(e); break;
      case WeightRole::kQ: L.q = up.Matrix(e); break;
      case WeightRole::kK: L.k = up.Matrix(e); break;
      case WeightRole::kV: L.v = up.Matrix(e); break;
      case WeightRole::kQNorm: L.q_norm = up.Norm(e); break;
      case WeightRole::kKNorm: L.k_norm = up.Norm(e); break;
      case WeightRole::kO: L.o = up.Matrix(e); break;
      case WeightRole::kPostAttnNorm: L.post_attn_norm = up.Norm(e); break;
      case WeightRole::kPreFfnNorm: L.pre_ffn_norm = up.Norm(e); break;
      case WeightRole::kGate: L.gate = up.Matrix(e); break;
      case WeightRole::kUp: L.up = up.Matrix(e); break;
      case WeightRole::kDown: L.down = up.Matrix(e); break;
      case WeightRole::kPostFfnNorm: L.post_ffn_norm = up.Norm(e); break;
      default:
        up.Fail("unexpected per-layer tensor " + e.name);
    }
  }
  if (map->tied)
    m->head_ = m->embed_;
  m->inv_freq_full_ =
      up.Floats(RopeInverseFrequencies(config.rope_full, config.head_dim),
                "RoPE inverse frequencies (full)");
  m->inv_freq_sliding_ =
      up.Floats(RopeInverseFrequencies(config.rope_sliding, config.head_dim),
                "RoPE inverse frequencies (sliding)");
  if (!up.ok || !stager->Finish(error))
    return nullptr;
  if (!up.halves.empty()) {
    // Every BF16 weight from 2^-17 to 65504 in magnitude is a binary16 value;
    // one past the binary16 range would become infinite.
    std::uint32_t* overflow = nullptr;
    std::vector<std::uint32_t> counts(up.halves.size());
    bool converted =
        hip::AllocateDevice(&overflow, counts.size() * sizeof(std::uint32_t)) ==
            hipSuccess &&
        hipMemset(overflow, 0, counts.size() * sizeof(std::uint32_t)) ==
            hipSuccess;
    for (std::size_t i = 0; converted && i < up.halves.size(); ++i)
      ConvertBf16ToHalf(up.halves[i].data, up.halves[i].count, overflow + i,
                        nullptr);
    converted = converted && hipMemcpy(counts.data(), overflow,
                                       counts.size() * sizeof(std::uint32_t),
                                       hipMemcpyDeviceToHost) == hipSuccess;
    if (overflow != nullptr)
      (void)hipFree(overflow);
    if (!converted) {
      if (error)
        *error = "BF16 to binary16 weight conversion failed";
      return nullptr;
    }
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] != 0) {
        if (error)
          *error = "tensor " + up.halves[i].name + " has " +
                   std::to_string(counts[i]) +
                   " BF16 values outside the binary16 range";
        return nullptr;
      }
    }
  }
  const hipError_t status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error)
      *error = std::string("weight upload failed: ") + hipGetErrorString(status);
    return nullptr;
  }
  return m;
}

}  // namespace gufo::models::gemmascope::rocm
