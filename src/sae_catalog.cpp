// SPDX-License-Identifier: MIT
#include "src/sae_catalog.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace gufo::models::gemmascope {

SaeCatalog SaeCatalog::Scan(const std::filesystem::path& root,
                            std::vector<std::string>* skipped) {
  SaeCatalog catalog;
  std::error_code ec;
  for (const Site site : {Site::kResidPost, Site::kAttnOut, Site::kMlpOut,
                          Site::kTranscoder}) {
    const std::filesystem::path dir = root / std::string(SiteName(site));
    if (!std::filesystem::is_directory(dir, ec))
      continue;
    std::vector<std::filesystem::path> folders;
    for (const auto& item : std::filesystem::directory_iterator(dir, ec))
      if (item.is_directory(ec))
        folders.push_back(item.path());
    std::sort(folders.begin(), folders.end());
    for (const auto& folder : folders) {
      const std::string relative =
          std::string(SiteName(site)) + "/" + folder.filename().string();
      const auto name = ParseSaeFolder(relative);
      const auto note = [&](const std::string& why) {
        if (skipped)
          skipped->push_back(relative + ": " + why);
      };
      if (!name) {
        note("not a Gemma Scope 2 SAE folder name");
        continue;
      }
      const auto params = folder / "params.safetensors";
      if (!std::filesystem::is_regular_file(params, ec)) {
        note("no params.safetensors");
        continue;
      }
      std::ifstream in(folder / "config.json", std::ios::binary);
      if (!in) {
        note("no config.json");
        continue;
      }
      std::ostringstream text;
      text << in.rdbuf();
      std::string error;
      auto config = ParseSaeConfig(text.str(), &error);
      if (!config) {
        note(error);
        continue;
      }
      if (config->width != name->width) {
        note("config.json width differs from the folder name");
        continue;
      }
      CatalogEntry entry{*name, std::move(*config), folder,
                         std::filesystem::file_size(params, ec)};
      catalog.entries_.push_back(std::move(entry));
    }
  }
  return catalog;
}

void SaeCatalog::Add(CatalogEntry entry, std::shared_ptr<const Sae> loaded) {
  const std::string key = entry.name.Folder();
  entries_.push_back(std::move(entry));
  if (loaded) {
    const std::lock_guard lock(cache_->mutex);
    cache_->loaded[key] = std::move(loaded);
  }
}

const CatalogEntry* SaeCatalog::Find(const SaeName& name) const noexcept {
  for (const auto& entry : entries_)
    if (entry.name == name)
      return &entry;
  return nullptr;
}

std::shared_ptr<const Sae> SaeCatalog::Get(const SaeName& name) const {
  const CatalogEntry* entry = Find(name);
  if (!entry)
    throw std::out_of_range("no SAE " + name.Folder());
  const std::string key = name.Folder();
  const std::lock_guard lock(cache_->mutex);
  if (auto found = cache_->loaded.find(key); found != cache_->loaded.end())
    return found->second;
  std::string error;
  std::shared_ptr<const Sae> sae = Sae::Load(entry->folder, &error);
  if (!sae)
    throw std::runtime_error(error);
  cache_->loaded[key] = sae;
  return sae;
}

bool SaeCatalog::Loaded(const SaeName& name) const {
  const std::lock_guard lock(cache_->mutex);
  return cache_->loaded.count(name.Folder()) != 0;
}

}  // namespace gufo::models::gemmascope
