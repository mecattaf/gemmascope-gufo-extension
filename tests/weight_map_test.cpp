// SPDX-License-Identifier: MIT
// The weight map (src/weight_map.hpp): Hugging Face tensor names resolved
// to executor slots, from headers only. Always: the tiny random Gemma 3
// fixture, the 270M and 27B configs, and refusals (a missing tensor, a wrong
// shape, an unread decoder tensor, a head the config ties). With
// GUFO_GEMMASCOPE_MODEL: the 270M checkpoint. With GUFO_GEMMASCOPE_27B_MODEL:
// the 27B's 12 shard headers (no tensor data is read; every located byte
// range must lie inside its shard). Exits 0 or 1; the external parts print
// SKIP lines when their variables are unset.
#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <set>

#include "src/config.hpp"
#include "src/device_plan.hpp"
#include "src/reference.hpp"
#include "src/tensor_source.hpp"
#include "src/weight_map.hpp"
#include "tests/support/check.hpp"

using namespace gufo::models::gemmascope;
using gemmascope_test::Expect;
using gemmascope_test::Fixtures;
using gemmascope_test::ReadText;

namespace {

TextConfig ConfigFixture(const char* name) {
  std::string why;
  auto c = ParseTextConfig(ReadText(Fixtures() / "configs" / name), &why);
  if (!c) {
    std::fprintf(stderr, "%s: %s\n", name, why.c_str());
    std::exit(1);
  }
  return *c;
}

std::uint64_t MatrixParams(const WeightMap& map) {
  std::uint64_t n = 0;
  for (const auto& e : map.entries)
    if (!e.norm())
      n += e.Elements();
  return n;
}

std::uint64_t NormParams(const WeightMap& map) {
  std::uint64_t n = 0;
  for (const auto& e : map.entries)
    if (e.norm())
      n += e.Elements();
  return n;
}

/// Every role sits where At() looks for it, in the documented order.
bool OrderHolds(const WeightMap& map) {
  for (std::uint32_t l = 0; l < map.num_layers; ++l)
    for (std::size_t r = 0; r < kLayerRoles; ++r) {
      const auto role = static_cast<WeightRole>(
          static_cast<std::size_t>(WeightRole::kInputNorm) + r);
      const WeightEntry& e = map.At(role, static_cast<std::int32_t>(l));
      if (e.role != role || e.layer != static_cast<std::int32_t>(l))
        return false;
    }
  return map.At(WeightRole::kEmbed).role == WeightRole::kEmbed &&
         map.At(WeightRole::kFinalNorm).role == WeightRole::kFinalNorm;
}

std::uint64_t FileSize(const std::filesystem::path& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 ? static_cast<std::uint64_t>(st.st_size)
                                     : 0;
}

/// Every entry located inside its file, with its stored byte count, and no
/// two entries overlapping.
bool LocationsHold(const WeightMap& map, const TensorSource& source,
                   std::string* why) {
  const auto files = source.Files();
  std::vector<std::uint64_t> sizes;
  for (const auto& f : files)
    sizes.push_back(FileSize(f));
  std::vector<std::tuple<std::uint32_t, std::uint64_t, std::uint64_t>> spans;
  for (const auto& e : map.entries) {
    const auto at = source.Locate(e.name);
    if (!at || at->file >= files.size()) {
      *why = "no location for " + e.name;
      return false;
    }
    if (at->bytes != e.StoredBytes() || at->offset + at->bytes > sizes[at->file]) {
      *why = e.name + " lies outside its file";
      return false;
    }
    spans.emplace_back(at->file, at->offset, at->offset + at->bytes);
  }
  std::sort(spans.begin(), spans.end());
  for (std::size_t i = 1; i < spans.size(); ++i)
    if (std::get<0>(spans[i]) == std::get<0>(spans[i - 1]) &&
        std::get<1>(spans[i]) < std::get<2>(spans[i - 1])) {
      *why = "two tensors overlap";
      return false;
    }
  return true;
}

void TinyFixture() {
  const auto dir = Fixtures() / "tiny_gemma3";
  std::string why;
  auto config = LoadTextConfig(dir, &why);
  auto source = config ? OpenSafetensorsFolder(dir, &why) : nullptr;
  Expect(source != nullptr, "tiny: fixture opens (" + why + ")");
  if (!source)
    return;
  auto map = ResolveWeightMap(*config, *source, &why);
  Expect(map.has_value(), "tiny: the weight map resolves (" + why + ")");
  if (!map)
    return;
  const std::size_t expected =
      (config->tie_word_embeddings ? 2 : 3) + config->num_layers * kLayerRoles;
  Expect(map->entries.size() == expected,
         "tiny: " + std::to_string(map->entries.size()) + " entries, " +
             std::to_string(expected) + " expected");
  Expect(map->unused.empty(), "tiny: every tensor of the file is read");
  Expect(OrderHolds(*map), "tiny: At() finds every role in every layer");
  Expect(LocationsHold(*map, *source, &why), "tiny: locations " + why);
  Expect(map->DeviceBytes() == 2 * MatrixParams(*map) + 4 * NormParams(*map),
         "tiny: device bytes are 2 per matrix value and 4 per norm value");
  Expect(MatrixParams(*map) + NormParams(*map) == TextParameterCount(*config),
         "tiny: the map counts TextParameterCount's parameters");

  // Refusals, on in-memory copies of the fixture's tensors.
  const auto copy = [&](const std::string& skip, const std::string& halve,
                        const std::string& extra) {
    auto bad = std::make_unique<MemoryTensorSource>();
    for (const auto& name : source->Names()) {
      if (name == skip)
        continue;
      const TensorInfo* info = source->Find(name);
      std::vector<std::uint64_t> shape = info->shape;
      if (name == halve)
        shape[0] /= 2;
      std::uint64_t n = 1;
      for (const auto d : shape)
        n *= d;
      bad->Add(name, shape, std::vector<float>(static_cast<std::size_t>(n)));
    }
    if (!extra.empty())
      bad->Add(extra, {4}, std::vector<float>(4));
    return bad;
  };
  const std::string p = config->WeightPrefix() + "layers.0.";
  {
    auto bad = copy(p + "self_attn.k_norm.weight", "", "");
    const bool refused = !ResolveWeightMap(*config, *bad, &why) &&
                         why.find("k_norm") != std::string::npos;
    Expect(refused, "refusal: a missing k_norm is named (" + why + ")");
  }
  {
    auto bad = copy("", p + "mlp.down_proj.weight", "");
    const bool refused = !ResolveWeightMap(*config, *bad, &why) &&
                         why.find("down_proj") != std::string::npos;
    Expect(refused, "refusal: a wrong down_proj shape is named (" + why + ")");
  }
  {
    auto bad = copy("", "", p + "self_attn.v_norm.weight");
    const bool refused = !ResolveWeightMap(*config, *bad, &why) &&
                         why.find("v_norm") != std::string::npos;
    Expect(refused,
           "refusal: a decoder tensor the map does not read is named (" + why +
               ")");
  }
  if (config->tie_word_embeddings) {
    auto bad = copy("", "", "lm_head.weight");
    const bool refused = !ResolveWeightMap(*config, *bad, &why) &&
                         why.find("lm_head") != std::string::npos;
    Expect(refused, "refusal: an lm_head beside a tied config (" + why + ")");
  }
}

void Configs() {
  {
    const TextConfig c = ConfigFixture("gemma-3-270m-it.config.json");
    const WeightMap map = ExpectedWeightMap(c);
    Expect(map.entries.size() == 2 + 18 * kLayerRoles && map.tied,
           "270M config: 236 tensors, tied head");
    Expect(MatrixParams(map) + NormParams(map) == TextParameterCount(c),
           "270M config: the map counts TextParameterCount's parameters");
    Expect(map.At(WeightRole::kQ, 0).name == "model.layers.0.self_attn.q_proj.weight" &&
               map.At(WeightRole::kQ, 0).shape ==
                   std::vector<std::uint64_t>{1024, 640},
           "270M config: q_proj is [4 x 256][640]");
    Expect(map.DeviceBytes() == 536308224,
           "270M config: 536,308,224 device bytes (" +
               std::to_string(map.DeviceBytes()) + ")");
  }
  {
    const TextConfig c = ConfigFixture("gemma-3-27b-it.unsloth-mirror.config.json");
    const WeightMap map = ExpectedWeightMap(c);
    Expect(map.entries.size() == 2 + 62 * kLayerRoles && map.tied,
           "27B config: 808 tensors, tied head");
    Expect(map.At(WeightRole::kEmbed).name ==
               "language_model.model.embed_tokens.weight",
           "27B config: multimodal prefix language_model.model.");
    Expect(map.At(WeightRole::kK, 61).shape ==
               std::vector<std::uint64_t>{2048, 5376},
           "27B config: k_proj is [16 x 128][5376]");
    Expect(map.At(WeightRole::kDown, 61).shape ==
               std::vector<std::uint64_t>{5376, 21504},
           "27B config: down_proj is [5376][21504]");
    Expect(MatrixParams(map) + NormParams(map) == TextParameterCount(c),
           "27B config: the map counts TextParameterCount's parameters (" +
               std::to_string(TextParameterCount(c)) + ")");
    Expect(map.DeviceBytes() == 54021401600ULL,
           "27B config: 54,021,401,600 device bytes (" +
               std::to_string(map.DeviceBytes()) + ")");
  }
}

void Checkpoint(const char* variable, std::size_t files_expected,
                std::size_t entries_expected, std::size_t unused_expected) {
  const char* value = std::getenv(variable);
  if (value == nullptr || *value == '\0' || !std::filesystem::is_directory(value)) {
    std::printf("SKIP  set %s to resolve its headers\n", variable);
    return;
  }
  const std::filesystem::path dir(value);
  std::string why;
  auto config = LoadTextConfig(dir, &why);
  auto source = config ? OpenSafetensorsFolder(dir, &why) : nullptr;
  Expect(source != nullptr, std::string(variable) + ": headers open (" + why + ")");
  if (!source)
    return;
  auto map = ResolveWeightMap(*config, *source, &why);
  Expect(map.has_value(), std::string(variable) + ": map resolves (" + why + ")");
  if (!map)
    return;
  Expect(source->Files().size() == files_expected,
         std::string(variable) + ": " + std::to_string(source->Files().size()) +
             " files");
  Expect(map->entries.size() == entries_expected,
         std::string(variable) + ": " + std::to_string(map->entries.size()) +
             " decoder tensors");
  bool bf16 = true;
  for (const auto& e : map->entries)
    bf16 = bf16 && e.type == StoredType::kBF16;
  Expect(bf16, std::string(variable) + ": every decoder tensor is BF16");
  Expect(map->unused.size() == unused_expected,
         std::string(variable) + ": " + std::to_string(map->unused.size()) +
             " tensors left unread");
  bool only_vision = true;
  for (const auto& name : map->unused)
    only_vision = only_vision && (name.starts_with("vision_tower.") ||
                                  name.starts_with("multi_modal_projector."));
  Expect(only_vision, std::string(variable) +
                          ": the unread tensors are the vision tower and projector");
  Expect(LocationsHold(*map, *source, &why),
         std::string(variable) + ": byte ranges inside their shards " + why);
  Expect(map->DeviceBytes() == ExpectedWeightMap(*config).DeviceBytes() &&
             map->StoredBytes() == map->DeviceBytes() - 2 * NormParams(*map),
         std::string(variable) + ": stored BF16 bytes match the planned bytes");
  DevicePlanInput in;
  in.config = *config;
  in.max_context = 8192;
  std::printf("INFO  %s plan at 8192 positions, 512-row prefill:\n%s",
              variable, PlanDevice(in).Table().c_str());
}

}  // namespace

int main() {
  TinyFixture();
  Configs();
  Checkpoint("GUFO_GEMMASCOPE_MODEL", 1, 236, 0);
  Checkpoint("GUFO_GEMMASCOPE_27B_MODEL", 12, 808, 1247 - 808);
  return gemmascope_test::Finish();
}
