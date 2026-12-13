// SPDX-License-Identifier: MIT
// The SAE folders found under a root, loaded on first use.
#ifndef GUFO_MODELS_GEMMASCOPE_SAE_CATALOG_HPP_
#define GUFO_MODELS_GEMMASCOPE_SAE_CATALOG_HPP_

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/sae.hpp"

namespace gufo::models::gemmascope {

/// One SAE folder of the root: `<root>/<site>/layer_<L>_width_<W>_l0_<size>/`
/// holding config.json and params.safetensors.
struct CatalogEntry {
  SaeName name;
  SaeConfig config;
  std::filesystem::path folder;
  std::uintmax_t params_bytes{0};
};

class SaeCatalog {
public:
  /// Scans the site directories of `root` (resid_post, attn_out, mlp_out,
  /// transcoder). Skipped, each with its reason in `skipped`: folders whose
  /// name does not parse; a missing params.safetensors or config.json; a
  /// config.json that does not parse, whose width differs from the folder
  /// name, or whose hf_hook_point_in names another layer than the folder
  /// (or none). With `base`, also folders whose layer is outside the base
  /// and SAEs whose model_name is not the base's (TextConfig::BaseModelName,
  /// when the base is a size Gemma Scope 2 covers). Never loads parameters.
  [[nodiscard]] static SaeCatalog Scan(const std::filesystem::path& root,
                                       std::vector<std::string>* skipped,
                                       const TextConfig* base = nullptr);
  /// A catalog of SAEs already in memory (tests).
  void Add(CatalogEntry entry, std::shared_ptr<const Sae> loaded = nullptr);

  [[nodiscard]] const std::vector<CatalogEntry>& entries() const noexcept {
    return entries_;
  }
  [[nodiscard]] const CatalogEntry* Find(const SaeName& name) const noexcept;
  /// The parameters of `name`, read on first use. Throws std::runtime_error
  /// when the files cannot be read and std::out_of_range when the catalog has
  /// no such SAE.
  [[nodiscard]] std::shared_ptr<const Sae> Get(const SaeName& name) const;
  [[nodiscard]] bool Loaded(const SaeName& name) const;

private:
  struct Cache {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<const Sae>> loaded;
  };
  std::vector<CatalogEntry> entries_;
  // Behind a pointer so the catalog stays movable.
  std::unique_ptr<Cache> cache_ = std::make_unique<Cache>();
};

}  // namespace gufo::models::gemmascope

#endif  // GUFO_MODELS_GEMMASCOPE_SAE_CATALOG_HPP_
