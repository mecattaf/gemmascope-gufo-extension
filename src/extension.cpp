// SPDX-License-Identifier: MIT
#include <gufo/ext/registry.hpp>

// The decision provider registers from gufo_gemmascope_decision
// (gemmascope_provider_register, src/provider.cpp; extension.json
// providers[0].target), which every build has.
void gemmascope_register(gufo::ext::Registry& registry) { (void)registry; }
