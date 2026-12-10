// SPDX-License-Identifier: MIT
#include "src/tensor_source.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gufo::models::gemmascope {
namespace {

namespace st = gufo::safetensors;

StoredType ToStored(st::Dtype dtype) {
  switch (dtype) {
    case st::Dtype::kF32:
      return StoredType::kF32;
    case st::Dtype::kF16:
      return StoredType::kF16;
    case st::Dtype::kBF16:
      return StoredType::kBF16;
    default:
      return StoredType::kOther;
  }
}

std::size_t ElementBytes(StoredType type) {
  switch (type) {
    case StoredType::kF32:
      return 4;
    case StoredType::kF16:
    case StoredType::kBF16:
      return 2;
    default:
      return 0;
  }
}

float Bf16ToFloat(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
  float out;
  std::memcpy(&out, &wide, sizeof(out));
  return out;
}

float F16ToFloat(std::uint16_t bits) {
  _Float16 half;
  std::memcpy(&half, &bits, sizeof(half));
  return static_cast<float>(half);
}

/// Converts `count` little-endian elements of `type` at `bytes` to float.
void Convert(StoredType type, const unsigned char* bytes, std::size_t count,
             float* out) {
  switch (type) {
    case StoredType::kF32:
      std::memcpy(out, bytes, count * sizeof(float));
      return;
    case StoredType::kBF16:
      for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes + 2 * i, sizeof(bits));
        out[i] = Bf16ToFloat(bits);
      }
      return;
    case StoredType::kF16:
      for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes + 2 * i, sizeof(bits));
        out[i] = F16ToFloat(bits);
      }
      return;
    default:
      throw std::logic_error("unsupported element type");
  }
}

/// One open safetensors file, read with pread (no shared file offset, so
/// several threads may read at once).
class File {
public:
  explicit File(const std::filesystem::path& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0)
      throw std::runtime_error("cannot open " + path.string() + ": " +
                               std::strerror(errno));
  }
  ~File() {
    if (fd_ >= 0)
      ::close(fd_);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  void ReadAt(std::uint64_t offset, void* out, std::size_t bytes) const {
    auto* dst = static_cast<unsigned char*>(out);
    while (bytes > 0) {
      const ::ssize_t got =
          ::pread(fd_, dst, bytes, static_cast<::off_t>(offset));
      if (got < 0 && errno == EINTR)
        continue;
      if (got <= 0)
        throw std::runtime_error("short read in " + path_.string());
      dst += got;
      offset += static_cast<std::uint64_t>(got);
      bytes -= static_cast<std::size_t>(got);
    }
  }
  [[nodiscard]] std::uint64_t Size() const {
    const ::off_t end = ::lseek(fd_, 0, SEEK_END);
    if (end < 0)
      throw std::runtime_error("cannot size " + path_.string());
    return static_cast<std::uint64_t>(end);
  }
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  std::filesystem::path path_;
  int fd_{-1};
};

class SafetensorsFolder final : public TensorSource {
public:
  void AddFile(const std::filesystem::path& path) {
    auto file = std::make_unique<File>(path);
    const std::uint64_t size = file->Size();
    std::byte prefix[st::kLengthBytes];
    file->ReadAt(0, prefix, sizeof(prefix));
    const std::uint64_t length = st::HeaderLength(prefix, size);
    std::vector<std::byte> header(static_cast<std::size_t>(length));
    file->ReadAt(st::kLengthBytes, header.data(), header.size());
    const st::Header parsed = st::ParseHeader(header, size);
    const auto index = static_cast<std::uint32_t>(files_.size());
    for (const st::Tensor& t : parsed.tensors) {
      Entry entry;
      entry.info.name = t.name;
      entry.info.type = ToStored(t.dtype);
      entry.info.type_name = std::string(st::Name(t.dtype));
      entry.info.shape = t.shape;
      entry.file = index;
      entry.offset = parsed.payload_offset + t.begin;
      entry.bytes = t.end - t.begin;
      if (!entries_.emplace(t.name, std::move(entry)).second)
        throw std::runtime_error("tensor " + t.name + " appears twice (" +
                                 path.filename().string() + ")");
    }
    files_.push_back(std::move(file));
  }

  [[nodiscard]] const TensorInfo* Find(std::string_view name) const override {
    const auto it = entries_.find(std::string(name));
    return it == entries_.end() ? nullptr : &it->second.info;
  }

  [[nodiscard]] std::vector<std::string> Names() const override {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& [name, entry] : entries_)
      out.push_back(name);
    return out;
  }

  void Read(std::string_view name, std::uint64_t first,
            std::span<float> out) const override {
    const auto it = entries_.find(std::string(name));
    if (it == entries_.end())
      throw std::runtime_error("no tensor " + std::string(name));
    const Entry& e = it->second;
    const std::size_t width = ElementBytes(e.info.type);
    if (width == 0)
      throw std::runtime_error(std::string(name) + " is " + e.info.type_name +
                               "; only F32, F16 and BF16 are read");
    if (e.bytes != e.info.Elements() * width)
      throw std::runtime_error(std::string(name) + " has an unexpected extent");
    if (first + out.size() > e.info.Elements())
      throw std::runtime_error(std::string(name) + ": read past the end");
    // Read in pieces of at most 64 MiB to bound the staging buffer.
    constexpr std::size_t kPiece = std::size_t{64} << 20U;
    const std::size_t per_piece = std::max<std::size_t>(1, kPiece / width);
    std::vector<unsigned char> staging(std::min(out.size(), per_piece) * width);
    std::size_t done = 0;
    while (done < out.size()) {
      const std::size_t count = std::min(out.size() - done, per_piece);
      files_[e.file]->ReadAt(e.offset + (first + done) * width, staging.data(),
                             count * width);
      Convert(e.info.type, staging.data(), count, out.data() + done);
      done += count;
    }
  }

  [[nodiscard]] std::optional<TensorLocation> Locate(
      std::string_view name) const override {
    const auto it = entries_.find(std::string(name));
    if (it == entries_.end())
      return std::nullopt;
    return TensorLocation{it->second.file, it->second.offset, it->second.bytes};
  }

  [[nodiscard]] std::vector<std::filesystem::path> Files() const override {
    std::vector<std::filesystem::path> out;
    out.reserve(files_.size());
    for (const auto& file : files_)
      out.push_back(file->path());
    return out;
  }

private:
  struct Entry {
    TensorInfo info;
    std::uint32_t file{0};
    std::uint64_t offset{0};
    std::uint64_t bytes{0};
  };
  std::vector<std::unique_ptr<File>> files_;
  std::map<std::string, Entry> entries_;
};

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

/// A shard name from the index must stay inside the folder.
bool PlainFileName(const std::string& name) {
  return !name.empty() && name.find('/') == std::string::npos &&
         name.find('\\') == std::string::npos && name != "." && name != "..";
}

}  // namespace

std::uint64_t TensorInfo::Elements() const noexcept {
  std::uint64_t n = 1;
  for (const auto d : shape)
    n *= d;
  return n;
}

std::unique_ptr<TensorSource> OpenSafetensorsFolder(
    const std::filesystem::path& dir, std::string* error) {
  try {
    auto source = std::make_unique<SafetensorsFolder>();
    const auto index = dir / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(index)) {
      const json::Value root = json::parse(ReadText(index));
      const json::Value* map = root.find("weight_map");
      if (!map || !map->is_object() || map->members().empty())
        throw std::runtime_error(index.string() + " has no weight_map");
      std::map<std::string, std::vector<std::string>> shards;
      for (const auto& [tensor, shard] : map->members()) {
        if (!shard.is_string() || !PlainFileName(shard.str()))
          throw std::runtime_error("weight_map names a bad shard for " +
                                   tensor);
        shards[shard.str()].push_back(tensor);
      }
      for (const auto& [shard, tensors] : shards) {
        source->AddFile(dir / shard);
        for (const auto& tensor : tensors)
          if (!source->Find(tensor))
            throw std::runtime_error(shard + " lacks " + tensor +
                                     " (weight_map)");
      }
    } else {
      source->AddFile(dir / "model.safetensors");
    }
    return source;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

std::unique_ptr<TensorSource> OpenSafetensorsFile(
    const std::filesystem::path& file, std::string* error) {
  try {
    auto source = std::make_unique<SafetensorsFolder>();
    source->AddFile(file);
    return source;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

void MemoryTensorSource::Add(std::string name,
                             std::vector<std::uint64_t> shape,
                             std::vector<float> values) {
  Entry entry;
  entry.info.name = std::move(name);
  entry.info.type = StoredType::kF32;
  entry.info.type_name = "F32";
  entry.info.shape = std::move(shape);
  if (entry.info.Elements() != values.size())
    throw std::invalid_argument(entry.info.name + ": shape and values differ");
  entry.values = std::move(values);
  entries_.push_back(std::move(entry));
}

const TensorInfo* MemoryTensorSource::Find(std::string_view name) const {
  for (const Entry& e : entries_)
    if (e.info.name == name)
      return &e.info;
  return nullptr;
}

std::vector<std::string> MemoryTensorSource::Names() const {
  std::vector<std::string> out;
  for (const Entry& e : entries_)
    out.push_back(e.info.name);
  std::sort(out.begin(), out.end());
  return out;
}

void MemoryTensorSource::Read(std::string_view name, std::uint64_t first,
                              std::span<float> out) const {
  for (const Entry& e : entries_) {
    if (e.info.name != name)
      continue;
    if (first + out.size() > e.values.size())
      throw std::runtime_error(std::string(name) + ": read past the end");
    std::copy_n(e.values.begin() + static_cast<std::ptrdiff_t>(first),
                out.size(), out.begin());
    return;
  }
  throw std::runtime_error("no tensor " + std::string(name));
}

}  // namespace gufo::models::gemmascope
