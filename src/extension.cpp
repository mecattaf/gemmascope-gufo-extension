// SPDX-License-Identifier: MIT
#include <gufo/ext/registry.hpp>

// The decision provider registers from gufo_gemmascope_cpu
// (gemmascope_provider_register, src/provider.cpp), which every build has.
void gemmascope_register(gufo::ext::Registry& registry) { (void)registry; }
