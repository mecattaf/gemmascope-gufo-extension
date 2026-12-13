// SPDX-License-Identifier: MIT
#include "src/weight_map.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace gufo::models::gemmascope {
namespace {

std::string Shape(const std::vector<std::uint64_t>& shape) {
  std::string out;
  for (const auto d : shape)
    out += (out.empty() ? "" : "x") + std::to_string(d);
  return out.empty() ? "scalar" : out;
}

std::uint64_t ElementBytes(StoredType type) {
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

/// The Hugging Face suffix of a per-layer role.
const char* LayerSuffix(WeightRole role) {
  switch (role) {
    case WeightRole::kInputNorm:
      return "input_layernorm.weight";
    case WeightRole::kQ:
      return "self_attn.q_proj.weight";
    case WeightRole::kK:
      return "self_attn.k_proj.weight";
    case WeightRole::kV:
      return "self_attn.v_proj.weight";
    case WeightRole::kQNorm:
      return "self_attn.q_norm.weight";
    case WeightRole::kKNorm:
      return "self_attn.k_norm.weight";
    case WeightRole::kO:
      return "self_attn.o_proj.weight";
    case WeightRole::kPostAttnNorm:
      return "post_attention_layernorm.weight";
    case WeightRole::kPreFfnNorm:
      return "pre_feedforward_layernorm.weight";
    case WeightRole::kGate:
      return "mlp.gate_proj.weight";
    case WeightRole::kUp:
      return "mlp.up_proj.weight";
    case WeightRole::kDown:
      return "mlp.down_proj.weight";
    case WeightRole::kPostFfnNorm:
      return "post_feedforward_layernorm.weight";
    default:
      throw std::logic_error("not a per-layer role");
  }
}

}  // namespace

std::string_view RoleName(WeightRole role) noexcept {
  switch (role) {
    case WeightRole::kEmbed:
      return "embed";
    case WeightRole::kLmHead:
      return "lm_head";
    case WeightRole::kFinalNorm:
      return "final_norm";
    case WeightRole::kInputNorm:
      return "input_norm";
    case WeightRole::kQ:
      return "q";
    case WeightRole::kK:
      return "k";
    case WeightRole::kV:
      return "v";
    case WeightRole::kQNorm:
      return "q_norm";
    case WeightRole::kKNorm:
      return "k_norm";
    case WeightRole::kO:
      return "o";
    case WeightRole::kPostAttnNorm:
      return "post_attn_norm";
    case WeightRole::kPreFfnNorm:
      return "pre_ffn_norm";
    case WeightRole::kGate:
      return "gate";
    case WeightRole::kUp:
      return "up";
    case WeightRole::kDown:
      return "down";
    case WeightRole::kPostFfnNorm:
      return "post_ffn_norm";
  }
  return "?";
}

bool IsNormRole(WeightRole role) noexcept {
  switch (role) {
    case WeightRole::kFinalNorm:
    case WeightRole::kInputNorm:
    case WeightRole::kQNorm:
    case WeightRole::kKNorm:
    case WeightRole::kPostAttnNorm:
    case WeightRole::kPreFfnNorm:
    case WeightRole::kPostFfnNorm:
      return true;
    default:
      return false;
  }
}

std::uint64_t WeightEntry::Elements() const noexcept {
  std::uint64_t n = 1;
  for (const auto d : shape)
    n *= d;
  return n;
}

std::uint64_t WeightEntry::StoredBytes() const noexcept {
  return Elements() * ElementBytes(type);
}

std::uint64_t WeightEntry::DeviceBytes() const noexcept {
  return Elements() * (norm() ? 4 : 2);
}

const WeightEntry& WeightMap::At(WeightRole role, std::int32_t layer) const {
  if (layer < 0) {
    for (const WeightEntry& e : entries)
      if (e.layer < 0 && e.role == role)
        return e;
    throw std::out_of_range("no model-level " + std::string(RoleName(role)));
  }
  const std::size_t model_level = tied ? 2 : 3;
  const auto offset = static_cast<std::size_t>(role) -
                      static_cast<std::size_t>(WeightRole::kInputNorm);
  const std::size_t at =
      model_level + static_cast<std::size_t>(layer) * kLayerRoles + offset;
  if (layer >= static_cast<std::int32_t>(num_layers) ||
      offset >= kLayerRoles || at >= entries.size() ||
      entries[at].role != role || entries[at].layer != layer)
    throw std::out_of_range("no " + std::string(RoleName(role)) +
                            " in layer " + std::to_string(layer));
  return entries[at];
}

std::uint64_t WeightMap::StoredBytes() const noexcept {
  std::uint64_t total = 0;
  for (const WeightEntry& e : entries)
    total += e.StoredBytes();
  return total;
}

std::uint64_t WeightMap::DeviceBytes() const noexcept {
  std::uint64_t total = 0;
  for (const WeightEntry& e : entries)
    total += e.DeviceBytes();
  return total;
}

WeightMap ExpectedWeightMap(const TextConfig& c) {
  WeightMap map;
  map.tied = c.tie_word_embeddings;
  map.num_layers = c.num_layers;
  const std::string prefix = c.WeightPrefix();
  const std::uint64_t hidden = c.hidden_size;
  const std::uint64_t hd = c.head_dim;
  const std::uint64_t q = std::uint64_t{c.num_heads} * hd;
  const std::uint64_t kv = std::uint64_t{c.num_kv_heads} * hd;
  const std::uint64_t ffn = c.intermediate_size;
  const std::uint64_t vocab = c.vocab_size;
  const auto add = [&](std::string name, WeightRole role, std::int32_t layer,
                       std::vector<std::uint64_t> shape) {
    WeightEntry e;
    e.name = std::move(name);
    e.role = role;
    e.layer = layer;
    e.shape = std::move(shape);
    map.entries.push_back(std::move(e));
  };
  add(prefix + "embed_tokens.weight", WeightRole::kEmbed, -1, {vocab, hidden});
  if (!map.tied)
    add(c.multimodal ? "language_model.lm_head.weight" : "lm_head.weight",
        WeightRole::kLmHead, -1, {vocab, hidden});
  add(prefix + "norm.weight", WeightRole::kFinalNorm, -1, {hidden});
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const std::string p = prefix + "layers." + std::to_string(l) + ".";
    const auto layer = static_cast<std::int32_t>(l);
    const auto per = [&](WeightRole role, std::vector<std::uint64_t> shape) {
      add(p + LayerSuffix(role), role, layer, std::move(shape));
    };
    per(WeightRole::kInputNorm, {hidden});
    per(WeightRole::kQ, {q, hidden});
    per(WeightRole::kK, {kv, hidden});
    per(WeightRole::kV, {kv, hidden});
    per(WeightRole::kQNorm, {hd});
    per(WeightRole::kKNorm, {hd});
    per(WeightRole::kO, {hidden, q});
    per(WeightRole::kPostAttnNorm, {hidden});
    per(WeightRole::kPreFfnNorm, {hidden});
    per(WeightRole::kGate, {ffn, hidden});
    per(WeightRole::kUp, {ffn, hidden});
    per(WeightRole::kDown, {hidden, ffn});
    per(WeightRole::kPostFfnNorm, {hidden});
  }
  return map;
}

std::optional<WeightMap> ResolveWeightMap(const TextConfig& config,
                                          const TensorSource& source,
                                          std::string* error) {
  const auto fail = [&](std::string why) -> std::optional<WeightMap> {
    if (error)
      *error = std::move(why);
    return std::nullopt;
  };
  if (config.layer_types.size() != config.num_layers)
    return fail("layer_types does not list every layer");
  WeightMap map = ExpectedWeightMap(config);
  std::set<std::string> used;
  for (WeightEntry& e : map.entries) {
    const TensorInfo* info = source.Find(e.name);
    if (info == nullptr)
      return fail("the checkpoint has no " + e.name);
    if (info->shape != e.shape)
      return fail(e.name + " is " + Shape(info->shape) + ", expected " +
                  Shape(e.shape));
    if (info->type == StoredType::kOther)
      return fail(e.name + " is " + info->type_name +
                  "; the engines read F32, F16 and BF16");
    e.type = info->type;
    e.type_name = info->type_name;
    used.insert(e.name);
  }
  // An untied checkpoint that still ships lm_head.weight would be ignored
  // by a tied config; say so instead of silently using the embedding.
  if (map.tied) {
    for (const char* head :
         {"lm_head.weight", "language_model.lm_head.weight"})
      if (source.Find(head) != nullptr)
        return fail(std::string("config ties the head but the checkpoint has ") +
                    head);
  }
  for (const std::string& name : source.Names())
    if (!used.contains(name))
      map.unused.push_back(name);
  std::sort(map.unused.begin(), map.unused.end());
  // Text-decoder tensors the map does not name would be silently dropped.
  const std::string prefix = config.WeightPrefix();
  for (const std::string& name : map.unused)
    if (name.starts_with(prefix))
      return fail("the checkpoint has " + name +
                  ", which this Gemma 3 decoder does not use");
  return map;
}

}  // namespace gufo::models::gemmascope
