// SPDX-License-Identifier: MIT
// Registration as in ConjunctionCreature/pplx-decider-gufo-extension
// src/provider.cpp at e03b0ad (MIT, LICENSES/pplx-decider.txt).
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/gemmascope_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/probe.hpp"
#include "src/runner.hpp"

void gemmascope_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_gemmascope::kProvider_gemmascope_sae);
  registry.AddDecisionProvider({
      .id = "gemmascope-sae",
      .probe = &gufo::models::gemmascope::Probe,
      .resolve = &gufo::models::gemmascope::Resolve,
      .create = &gufo::models::gemmascope::CreateRunner,
  });
}
